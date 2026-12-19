from typing import Any, Literal, Protocol, TypedDict, cast

import torch
import torch.nn as nn

from xtuner.v1.config import GenerateConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8.config import Float8Config
from xtuner.v1.module import AttnOutputs, GatedDeltaNetConfig, KDAConfig, MHAConfig, MLAConfig, RMSNorm
from xtuner.v1.module.rope import RopeScalingConfig
from xtuner.v1.ops.act_fn import get_gated_act_fn
from xtuner.v1.utils import ForwardState

from ..linear import build_linear


class DenseDecoderLayerOutput(TypedDict):
    """Per-micro-batch outputs of one :class:`DenseDecoderLayer` forward.

    A dense layer only produces hidden states, but it reports them through the same keyed contract
    as :class:`~xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer` so that the two
    layer families stay interchangeable to their callers.
    """

    hidden_states: torch.Tensor


class DenseDecoderLayerMicroBatchOutput(TypedDict):
    """Outputs of one :class:`DenseDecoderLayer` forward over several micro-
    batches.

    Each field holds one entry per micro-batch, in input order.
    """

    hidden_states: list[torch.Tensor]


class DenseMLP(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        bias: bool = False,
        hidden_act: str,
        swiglu_limit: float | None = None,
        float8_cfg: Float8Config | None = None,
    ):
        super().__init__()
        self.gate_proj = build_linear(hidden_size, intermediate_size, bias=bias, float8_cfg=float8_cfg)
        self.up_proj = build_linear(hidden_size, intermediate_size, bias=bias, float8_cfg=float8_cfg)
        self.down_proj = build_linear(intermediate_size, hidden_size, bias=bias, float8_cfg=float8_cfg)
        self.act_fn = get_gated_act_fn(hidden_act, swiglu_limit)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x), self.up_proj(x)))


class _MuddAttention(Protocol):
    def __call__(
        self,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        seq_ctx: SequenceContext,
        mudd_inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> AttnOutputs: ...


class DenseDecoderLayer(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        intermediate_size: int,
        mlp_bias: bool = False,
        hidden_act: str,
        swiglu_limit: float | None = None,
        rms_norm_eps: float = 1e-6,
        rms_norm_type: Literal["default", "zero_centered"] = "default",
        attention_config: MLAConfig | MHAConfig | GatedDeltaNetConfig | KDAConfig | Any,
        rope_scaling_cfg: RopeScalingConfig | None = None,
        generate_config: GenerateConfig | None = None,
        float8_cfg: Float8Config | None = None,
        layer_type: Literal["full_attention", "sliding_attention"] | None = None,
        layer_idx: int = 0,
        mlp: nn.Module | None = None,
        input_layernorm: nn.Module | None = None,
        post_attention_layernorm: nn.Module | None = None,
        attention_output_norm: nn.Module | None = None,
        mlp_output_norm: nn.Module | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.self_attn = attention_config.build(
            hidden_size=hidden_size,
            layer_type=layer_type,
            layer_idx=layer_idx,
            rope_scaling_cfg=rope_scaling_cfg,
            generate_config=generate_config,
            float8_cfg=float8_cfg,
        )
        self.mlp = (
            mlp
            if mlp is not None
            else DenseMLP(
                hidden_size=hidden_size,
                intermediate_size=intermediate_size,
                bias=mlp_bias,
                hidden_act=hidden_act,
                swiglu_limit=swiglu_limit,
                float8_cfg=float8_cfg,
            )
        )
        self.input_layernorm = (
            input_layernorm
            if input_layernorm is not None
            else RMSNorm(hidden_size, eps=rms_norm_eps, type=rms_norm_type)
        )
        self.post_attention_layernorm = (
            post_attention_layernorm
            if post_attention_layernorm is not None
            else RMSNorm(hidden_size, eps=rms_norm_eps, type=rms_norm_type)
        )
        self.attention_output_norm = attention_output_norm if attention_output_norm is not None else nn.Identity()
        self.mlp_output_norm = mlp_output_norm if mlp_output_norm is not None else nn.Identity()

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]] | None,
        seq_ctx: SequenceContext | list[SequenceContext],
        mudd_streams: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> DenseDecoderLayerOutput | DenseDecoderLayerMicroBatchOutput:
        """Run equal-shaped training micro-batches in one layer invocation.

        Keeping the micro-batch loop inside the decoder layer lets outer FSDP and checkpointing
        materialize the layer only once, while each attention call keeps its own
        ``SequenceContext``.

        Args:
            hidden_states (torch.Tensor | list[torch.Tensor]): Input hidden states, one tensor per
                micro-batch.
            position_embeddings (tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]):
                Rotary position embeddings ``(cos, sin)``, aligned with ``hidden_states``.
            seq_ctx (SequenceContext | list[SequenceContext]): Sequence context, aligned with
                ``hidden_states``.
        Returns:
            DenseDecoderLayerOutput | DenseDecoderLayerMicroBatchOutput: Output hidden states. A
            single tensor for a single ``hidden_states`` tensor, a per-micro-batch list for a list
            of them.
        """
        if not isinstance(hidden_states, list):
            assert position_embeddings is None or (
                isinstance(position_embeddings, tuple) and len(position_embeddings) == 2
            )
            assert isinstance(seq_ctx, SequenceContext)
            return {
                "hidden_states": self._forward(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    seq_ctx=seq_ctx,
                    mudd_streams=mudd_streams,
                )
            }

        if mudd_streams is not None:
            raise NotImplementedError("MUDD does not support intra-layer micro-batching")
        assert isinstance(position_embeddings, list) and len(position_embeddings) == len(hidden_states)
        assert isinstance(seq_ctx, list) and len(seq_ctx) == len(hidden_states)
        assert all(hidden.shape == hidden_states[0].shape for hidden in hidden_states)
        return {
            "hidden_states": [
                self._forward(
                    hidden_states=hidden,
                    position_embeddings=position_embedding,
                    seq_ctx=context,
                )
                for hidden, position_embedding, context in zip(hidden_states, position_embeddings, seq_ctx)
            ]
        }

    def _forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        seq_ctx: SequenceContext,
        mudd_streams: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if mudd_streams is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
            mudd_inputs = None
        else:
            mudd_q, mudd_k, mudd_v, residual = mudd_streams
            mudd_inputs = (
                self.input_layernorm(mudd_q),
                self.input_layernorm(mudd_k),
                self.input_layernorm(mudd_v),
            )
            hidden_states = mudd_inputs[0]

        # Self Attention
        attention = cast(_MuddAttention, self.self_attn)
        attn_outputs: AttnOutputs
        if mudd_streams is None:
            attn_outputs = attention(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
            )
        else:
            attn_outputs = attention(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
                mudd_inputs=mudd_inputs,
            )
        hidden_states = attn_outputs["projected_output"]
        hidden_states = self.attention_output_norm(hidden_states)
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_output_norm(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states

    def prefilling(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
        past_key_values: list[list[torch.Tensor]],
    ) -> torch.Tensor:
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states = self.self_attn.prefilling(  # type: ignore
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            seq_ctx=seq_ctx,
            past_key_values=past_key_values,
        )
        hidden_states = self.attention_output_norm(hidden_states)
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_output_norm(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states

    def decoding(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
    ) -> torch.Tensor:
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states = self.self_attn.decoding(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            seq_ctx=seq_ctx,
            state=ForwardState.DECODING,  # type: ignore   # TODO: Fix outdated interface
        )
        hidden_states = self.attention_output_norm(hidden_states)
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_output_norm(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states

    def build_kv_cache(
        self, max_batch_size: int | None = None, max_length: int | None = None, block_size: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.self_attn.build_kv_cache(  # type: ignore
            max_batch_size=max_batch_size,
            max_length=max_length,
            block_size=block_size,
        )
