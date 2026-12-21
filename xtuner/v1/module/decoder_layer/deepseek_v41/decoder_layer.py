# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 decoder layer: single-pass mHC around a CSA² attention and an
MoE block.

The residual stream is ``hc_mult`` streams wide. Each site predicts its mixing coefficients once
from the streams entering it; the ``post``/``comb`` weights write the site's own sublayer output
back, while the ``pre`` weights are handed to the *next* site, which collapses with them. A layer
therefore receives the previous site's ``pre`` and returns its own for the next layer.

The cross-layer state travels the same way through
:class:`~xtuner.v1.module.attention.csa2.state.CSA2State`: in through ``csa2_state`` (main KV,
indexer keys, selection, Engram hash rows), out through the layer output. Only
:meth:`_pre_moe_forward` / :meth:`_post_moe_forward` / :meth:`_build_output` are overridden, so
the expert dispatch and combine pipeline of the base class runs unchanged and treats
:class:`_V41Residual` as an opaque payload.
"""

from typing import Any, Callable, NamedTuple, cast

import torch
from typing_extensions import override

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module import AttnOutputs, RouterResults
from xtuner.v1.module.attention.csa2.state import CSA2State
from xtuner.v1.module.decoder_layer.deepseek_v41 import reference
from xtuner.v1.module.decoder_layer.deepseek_v41.engram import DeepseekV41Engram, EngramConfig
from xtuner.v1.module.decoder_layer.deepseek_v41.hc import SinglePassHCConfig, hc_coefficients, hc_collapse
from xtuner.v1.module.decoder_layer.mhc import hc_post
from xtuner.v1.module.decoder_layer.moe_decoder_layer import (
    MoEDecoderLayer,
    MoEDecoderLayerOutput,
    _prepare_rollout_routed_experts_for_router,
)
from xtuner.v1.utils import ForwardState
from xtuner.v1.utils.dtensor import materialize_full
from xtuner.v1.utils.init_weight import init_params


class _V41Residual(NamedTuple):
    """Opaque payload the base class passes from ``_pre_moe_forward`` to
    ``_post_moe_forward``."""

    streams: torch.Tensor  # [batch, sequence, hc_mult, hidden_size], after the attention write-back
    post: torch.Tensor
    comb: torch.Tensor


class DeepseekV41DecoderLayerOutput(MoEDecoderLayerOutput):
    """Outputs of one :class:`DeepseekV41DecoderLayer` forward."""

    pre_mix: torch.Tensor  # FP32 [batch, sequence, hc_mult]: the next site collapses with it
    csa2_state: CSA2State  # main KV, index keys and selection the following layers consume
    dspark_feature: torch.Tensor | None  # optional [batch, sequence, hidden_size] pre-attention stream mean


def _register_hc_params(module: torch.nn.Module, *, site: str, hc_cfg: SinglePassHCConfig, hidden_size: int) -> None:
    width = (2 + hc_cfg.hc_mult) * hc_cfg.hc_mult
    # The coefficients are carried in FP32 across module boundaries; pin all three tensors so FSDP
    # never rounds them to the compute dtype.
    module.register_parameter(
        f"hc_{site}_fn",
        torch.nn.Parameter(torch.zeros(width, hc_cfg.hc_mult * hidden_size, dtype=torch.float32)),
    )
    module.register_parameter(f"hc_{site}_base", torch.nn.Parameter(torch.zeros(width, dtype=torch.float32)))
    module.register_parameter(f"hc_{site}_scale", torch.nn.Parameter(torch.ones(3, dtype=torch.float32)))
    names = (f"hc_{site}_fn", f"hc_{site}_base", f"hc_{site}_scale")
    setattr(module, "fp32_param_names", (*getattr(module, "fp32_param_names", ()), *names))


def _init_hc_params(module: torch.nn.Module, site: str, initializer_range: float) -> None:
    """Start from a random mixing projection, zero offsets and unit scales."""
    init_params(getattr(module, f"hc_{site}_fn"), lambda p: torch.nn.init.normal_(p, mean=0.0, std=initializer_range))
    init_params(getattr(module, f"hc_{site}_base"), torch.nn.init.zeros_)
    init_params(getattr(module, f"hc_{site}_scale"), torch.nn.init.ones_)


def _hc_params(module: torch.nn.Module, site: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Materialize one site's ``(fn, base, scale)`` as plain tensors."""
    tensors = [
        materialize_full(cast(torch.Tensor, getattr(module, f"hc_{site}_{s}")), name=f"hc_{site}_{s}")
        for s in ("fn", "base", "scale")
    ]
    return tensors[0], tensors[1], tensors[2]


class DeepseekV41DecoderLayer(MoEDecoderLayer):
    """One DeepSeek-V4.1 block: optional Engram, CSA² attention site, MoE site.

    Args:
        hc_cfg (SinglePassHCConfig): Single-pass mHC residual streams.
        engram_cfg (EngramConfig | None): Engram configuration; the layer builds a module only if
            ``layer_idx`` is one of its ``layer_ids``.
        initializer_range (float): Standard deviation of the initialized mixing projections.
    """

    # 主干和 DSpark 都会跨层传递 FP32 的 pre_mix。FSDP 若把它转成 BF16，层内再转回 FP32 也会丢精度。
    fsdp_cast_forward_inputs = False

    def __init__(
        self,
        *,
        hc_cfg: SinglePassHCConfig,
        engram_cfg: EngramConfig | None,
        initializer_range: float,
        reference_numerics: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.reference_numerics = reference_numerics
        self._hc_post = reference.hc_post if reference_numerics else hc_post
        self.hc_cfg = hc_cfg
        self.initializer_range = initializer_range
        _register_hc_params(self, site="attn", hc_cfg=hc_cfg, hidden_size=self.hidden_size)
        _register_hc_params(self, site="ffn", hc_cfg=hc_cfg, hidden_size=self.hidden_size)
        self.engram: DeepseekV41Engram | None = None
        if engram_cfg is not None and self.layer_idx in engram_cfg.layer_ids:
            self.engram = DeepseekV41Engram(
                self.hidden_size,
                hc_cfg.hc_mult,
                layer_idx=self.layer_idx,
                config=engram_cfg,
                rms_norm_eps=self.input_layernorm.variance_epsilon,
            )

    def init_weights(self) -> None:
        _init_hc_params(self, "attn", self.initializer_range)
        _init_hc_params(self, "ffn", self.initializer_range)

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        seq_ctx: SequenceContext | list[SequenceContext],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]],
        pre_mix: torch.Tensor | None = None,
        csa2_state: CSA2State | None = None,
        capture_dspark_feature: bool = False,
        detach_dspark_feature: bool = True,
    ) -> DeepseekV41DecoderLayerOutput:
        """Run one block.

        Args:
            hidden_states (torch.Tensor | list[torch.Tensor]): Residual streams of shape
                ``[batch, sequence, hc_mult, hidden_size]``.
            seq_ctx (SequenceContext | list[SequenceContext]): Sequence context of the packed row.
            position_embeddings (tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]):
                ``(cos, sin)`` of the shared calling convention; the CSA² attention does not use
                them.
            pre_mix (torch.Tensor | None): FP32 weights the attention site collapses with, left by
                the previous site. ``None`` selects the first stream only.
            csa2_state (CSA2State | None): Cross-layer state published by the preceding layers.
                An Engram layer reads its hash rows from it.

        Returns:
            DeepseekV41DecoderLayerOutput: Residual streams, router results, the ``pre`` weights
            the next site collapses with, and the CSA² state for the following layers.

        Intra-layer micro-batches raise ``NotImplementedError``; an Engram layer that gets no hash
        rows raises ``ValueError``.
        """
        if isinstance(hidden_states, list):
            raise NotImplementedError("DeepSeek-V4.1 does not support intra-layer micro-batches yet")
        assert isinstance(seq_ctx, SequenceContext)
        assert not isinstance(position_embeddings, list)
        if self.engram is not None and (csa2_state is None or csa2_state.engram_hash_ids is None):
            raise ValueError("An Engram block requires the Engram hash rows in the CSA2 state")
        attention_kwargs: dict[str, object] = {
            "pre_mix": pre_mix,
            "csa2_state": csa2_state,
            "capture_dspark_feature": capture_dspark_feature,
            "detach_dspark_feature": detach_dspark_feature,
        }
        return cast(
            DeepseekV41DecoderLayerOutput,
            self._forward(
                hidden_states=hidden_states,
                seq_ctx=seq_ctx,
                position_embeddings=position_embeddings,
                attention_kwargs=attention_kwargs,
            ),
        )

    @override
    def _pre_moe_forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        state: ForwardState,
        past_key_values: list[list[torch.Tensor]] | None = None,
        attention_kwargs: dict[str, object] | None = None,
    ) -> tuple[_V41Residual, torch.Tensor, RouterResults, dict[str, Any]]:
        assert state == ForwardState.TRAINING, "DeepSeek-V4.1 decoder layers only support training"
        kwargs = attention_kwargs or {}
        pre_mix = cast("torch.Tensor | None", kwargs.get("pre_mix"))
        csa2_state = cast("CSA2State | None", kwargs.get("csa2_state"))
        capture_dspark_feature = bool(kwargs.get("capture_dspark_feature", False))
        detach_dspark_feature = bool(kwargs.get("detach_dspark_feature", True))
        # Match the unsharded GEMM geometry. The width includes the holes between packed
        # documents. DSpark runs on replicated anchors and keeps its own projection sizes.
        projection_rows = None
        if self.reference_numerics and csa2_state is not None and csa2_state.shard is not None:
            projection_rows = csa2_state.shard.maps.length

        streams = hidden_states
        if self.engram is not None:
            assert csa2_state is not None and csa2_state.engram_hash_ids is not None
            # The tokens of an image take no part in an n-gram and get no Engram contribution.
            token_mask = csa2_state.token_valid
            if csa2_state.image_mask is not None:
                assert token_mask is not None
                token_mask = token_mask & ~csa2_state.image_mask
            streams = self.engram(
                streams,
                csa2_state.engram_hash_ids[:, :, self.engram.layer_hash_index],
                token_mask=token_mask,
            )

        dspark_feature: torch.Tensor | None = None
        if capture_dspark_feature:
            captured_streams = streams.detach() if detach_dspark_feature else streams
            dspark_feature = captured_streams.mean(dim=-2)

        # ---- attention site: collapse with the previous site's pre, write back with its own post/comb
        attn_mix = hc_coefficients(
            streams,
            *_hc_params(self, "attn"),
            hc_mult=self.hc_cfg.hc_mult,
            norm_eps=self.input_layernorm.variance_epsilon,
            iters=self.hc_cfg.hc_sinkhorn_iters,
            eps=self.hc_cfg.hc_eps,
            projection_block_size=projection_rows or self.hc_cfg.projection_block_size,
        )
        if pre_mix is None:
            pre_mix = torch.zeros(*streams.shape[:2], self.hc_cfg.hc_mult, dtype=torch.float32, device=streams.device)
            pre_mix[..., 0] = 1.0
        collapsed = hc_collapse(streams, pre_mix)
        attention_forward = cast(Callable[..., AttnOutputs], self.self_attn)
        attn_outputs: AttnOutputs = attention_forward(
            hidden_states=self.input_layernorm(collapsed),
            position_embeddings=position_embeddings,
            seq_ctx=seq_ctx,
            csa2_state=csa2_state,
            reference_numerics=self.reference_numerics,
        )
        streams = self._hc_post(attn_outputs["projected_output"], streams, attn_mix.post, attn_mix.comb)

        # ---- MoE site: collapse with the attention site's pre
        ffn_mix = hc_coefficients(
            streams,
            *_hc_params(self, "ffn"),
            hc_mult=self.hc_cfg.hc_mult,
            norm_eps=self.post_attention_layernorm.variance_epsilon,
            iters=self.hc_cfg.hc_sinkhorn_iters,
            eps=self.hc_cfg.hc_eps,
            projection_block_size=projection_rows or self.hc_cfg.projection_block_size,
        )
        hidden_states = self.post_attention_layernorm(hc_collapse(streams, attn_mix.pre))

        if seq_ctx.rollout_routed_experts is not None and self.layer_idx < seq_ctx.rollout_routed_experts.shape[1]:
            rollout_routed_experts = seq_ctx.rollout_routed_experts[:, self.layer_idx, :]
            rollout_routed_experts = _prepare_rollout_routed_experts_for_router(
                rollout_routed_experts,
                hidden_states,
                offload_rollout_routed_experts=seq_ctx.offload_rollout_routed_experts,
            )
        else:
            rollout_routed_experts = None
        # The tokens of an image pick their experts with a bias of their own.
        image_mask = None if csa2_state is None else csa2_state.image_mask
        router_results: RouterResults = self.gate(
            hidden_states, rollout_routed_experts, image_mask=image_mask, projection_block_size=projection_rows
        )

        # The MoE-site pre belongs to the next site; ride it out next to the attention outputs.
        outputs: dict[str, Any] = {
            **attn_outputs,
            "pre_mix": ffn_mix.pre,
            "dspark_feature": dspark_feature,
        }
        return _V41Residual(streams, ffn_mix.post, ffn_mix.comb), hidden_states, router_results, outputs

    @override
    def _post_moe_forward(
        self,
        combined_hidden_states: torch.Tensor,
        residual: torch.Tensor | _V41Residual,
        shared_experts_out: torch.Tensor | None,
    ) -> torch.Tensor:
        assert isinstance(residual, _V41Residual)
        if self.n_shared_experts > 0:
            assert shared_experts_out is not None
            combined_hidden_states = combined_hidden_states + shared_experts_out
        combined_hidden_states = combined_hidden_states * self.hidden_factor
        return self._hc_post(combined_hidden_states, residual.streams, residual.post, residual.comb)

    @override
    def _build_output(
        self,
        *,
        hidden_states: torch.Tensor,
        router_results: RouterResults,
        attn_outputs: AttnOutputs,
    ) -> DeepseekV41DecoderLayerOutput:
        output = super()._build_output(
            hidden_states=hidden_states, router_results=router_results, attn_outputs=attn_outputs
        )
        # The base type lists the shared keys only; the two DeepSeek-V4.1 keys ride along in the same dict.
        extra = cast(dict[str, Any], attn_outputs)
        return DeepseekV41DecoderLayerOutput(
            **output,
            pre_mix=cast(torch.Tensor, extra["pre_mix"]),
            csa2_state=cast(CSA2State, extra["csa2_state"]),
            dspark_feature=cast("torch.Tensor | None", extra.get("dspark_feature")),
        )
