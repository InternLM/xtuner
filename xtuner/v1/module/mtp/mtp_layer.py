"""Multi-Token Prediction (MTP) Layer implementation."""

from typing import Literal, TypedDict

import torch
import torch.nn as nn

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module_core.decoder_layer.contract import LayerForwardOutput
from xtuner.v1.module_core.linear import build_linear
from xtuner.v1.module_core.rms_norm import RMSNorm
from xtuner.v1.ops_core.base import OpBackendConfig


class MTPOutput(TypedDict):
    hidden_states: torch.Tensor
    router_logits: torch.Tensor | None
    router_weights: torch.Tensor | None
    router_topk_ids: torch.Tensor | None


class MTPMicroBatchOutput(TypedDict):
    hidden_states: list[torch.Tensor]
    router_logits: list[torch.Tensor | None] | None
    router_weights: list[torch.Tensor | None] | None
    router_topk_ids: list[torch.Tensor | None] | None


class MTPLayer(nn.Module):
    """Single Multi-Token Prediction (MTP) layer.

    MTP Layer wraps a standard decoder layer with MTP-specific preprocessing
    and postprocessing. The structure is:

        [enorm + hnorm + projection] → [DecoderLayer] → [final_layernorm]

    The k-th MTP layer predicts the (i+k)-th token by combining:
    1. Hidden states from the previous MTP layer (or main model)
    2. Embedding of the future token at position (i+k)

    Note: The decoder layer's internal normalization (input_layernorm) is preserved
    for simplicity and modularity. While this adds a small computational overhead,
    it allows MTP to work with any decoder layer implementation (Dense, MoE, etc.)
    without modification.

    Args:
        hidden_size (int): Hidden dimension size.
        rms_norm_eps (float): Epsilon for RMSNorm.
        rms_norm_type (str): Type of RMSNorm ("default" or "zero_centered").
        decoder_layer (nn.Module): A fully constructed decoder layer instance.
            This is typically a StandardDecoderLayer or any custom decoder layer
            that implements the standard forward signature.
        float8_cfg: Float8 configuration for the projection layer.

    Example:
        >>> from xtuner.v1.module_core.decoder_layer import StandardDecoderLayer
        >>> decoder_layer: StandardDecoderLayer = build_decoder_layer(...)
        >>> mtp_layer = MTPLayer(
        ...     hidden_size=512,
        ...     rms_norm_eps=1e-6,
        ...     rms_norm_type="default",
        ...     decoder_layer=decoder_layer,
        ... )
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        rms_norm_eps: float,
        rms_norm_type: Literal["default", "zero_centered"],
        decoder_layer: nn.Module,
        float8_cfg=None,
        op_cfg: OpBackendConfig | None = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size

        # MTP-specific preprocessing components
        self.enorm = RMSNorm(hidden_size, eps=rms_norm_eps, type=rms_norm_type, op_cfg=op_cfg)
        self.hnorm = RMSNorm(hidden_size, eps=rms_norm_eps, type=rms_norm_type, op_cfg=op_cfg)
        self.eh_proj = build_linear(
            hidden_size * 2,
            hidden_size,
            bias=False,
            float8_cfg=float8_cfg,
        )

        # Core decoder layer (Dense, MoE, or any custom implementation)
        self.decoder_layer = decoder_layer

        # MTP-specific postprocessing component
        self.final_layernorm = RMSNorm(hidden_size, eps=rms_norm_eps, type=rms_norm_type, op_cfg=op_cfg)

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        future_embeddings: torch.Tensor | list[torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]] | None,
        seq_ctx: SequenceContext | list[SequenceContext],
    ) -> MTPOutput | MTPMicroBatchOutput:
        """Forward pass through the MTP layer.

        Passing lists runs ``N`` micro-batches together
        (intra-layer micro-batching / domino EP). The per-microbatch preprocessing
        (enorm/hnorm/eh_proj) is run independently and a single underlying decoder forward is
        issued, so the inner MoE EP communication can be overlapped across micro-batches.

        Args:
            hidden_states (torch.Tensor | list[torch.Tensor]): Hidden states, one tensor per
                micro-batch.
            future_embeddings (torch.Tensor | list[torch.Tensor]): Embeddings of the future tokens,
                aligned with ``hidden_states``.
            position_embeddings (tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]):
                Rotary position embeddings ``(cos, sin)``, aligned with ``hidden_states``.
            seq_ctx (SequenceContext | list[SequenceContext]): Sequence context, aligned with
                ``hidden_states``.
        Returns:
            MTPOutput | MTPMicroBatchOutput: The wrapped decoder layer's
            outputs with the MTP final layernorm applied to the hidden states.
        """
        if not isinstance(hidden_states, list):
            assert isinstance(future_embeddings, torch.Tensor), (
                "future_embeddings should be a Tensor in single-microbatch mode"
            )
            assert isinstance(seq_ctx, SequenceContext), (
                "seq_ctx should be a SequenceContext instance in single-microbatch mode"
            )
            assert position_embeddings is None or (
                isinstance(position_embeddings, tuple) and len(position_embeddings) == 2
            ), "position_embeddings should be a (cos, sin) tuple or None in single-microbatch mode"
            return self._forward(
                hidden_states=hidden_states,
                future_embeddings=future_embeddings,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
            )

        assert isinstance(future_embeddings, list), (
            "future_embeddings should be a list aligned with hidden_states in multi-microbatch mode"
        )
        assert isinstance(seq_ctx, list), (
            "seq_ctx should be a list aligned with hidden_states in multi-microbatch mode"
        )
        assert position_embeddings is None or (
            isinstance(position_embeddings, list) and len(position_embeddings) == len(seq_ctx)
        ), "position_embeddings should be None or a list aligned with hidden_states in multi-microbatch mode"
        return self._micro_batch_forward(
            hidden_states_list=hidden_states,
            future_embeddings_list=future_embeddings,
            position_embeddings_list=position_embeddings,
            seq_ctx_list=seq_ctx,
        )

    def _forward(
        self,
        hidden_states: torch.Tensor,
        future_embeddings: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        seq_ctx: SequenceContext,
    ) -> MTPOutput:
        projected = self._preprocess(hidden_states=hidden_states, future_embeddings=future_embeddings)
        layer_results = self.decoder_layer(
            projected,
            position_embeddings=position_embeddings,
            seq_ctx=seq_ctx,
        )
        assert isinstance(layer_results, LayerForwardOutput)
        rr = layer_results.router_results
        r_logits = rr["logits"] if rr is not None else None
        r_weights = rr["router_weights"] if rr is not None else None
        r_topk_ids = rr["topk_ids"] if rr is not None else None
        return {
            "hidden_states": self.final_layernorm(layer_results.hidden_states),
            "router_logits": r_logits,
            "router_weights": r_weights,
            "router_topk_ids": r_topk_ids,
        }

    def _micro_batch_forward(
        self,
        *,
        hidden_states_list: list[torch.Tensor],
        future_embeddings_list: list[torch.Tensor],
        position_embeddings_list: list[tuple[torch.Tensor, torch.Tensor]] | None,
        seq_ctx_list: list[SequenceContext],
    ) -> MTPMicroBatchOutput:
        n = len(hidden_states_list)
        assert len(future_embeddings_list) == n and len(seq_ctx_list) == n, (
            "All per-microbatch inputs must share the same length"
        )
        assert position_embeddings_list is None or len(position_embeddings_list) == n, (
            "position_embeddings_list must be None or match micro-batch count"
        )

        # Run MTP preprocessing eagerly across all micro-batches so the underlying decoder
        # layer can overlap its EP communication in a single fused forward.
        projected_list = [
            self._preprocess(hidden_states=h, future_embeddings=e)
            for h, e in zip(hidden_states_list, future_embeddings_list)
        ]
        layer_results = self.decoder_layer(
            projected_list,
            position_embeddings=position_embeddings_list,
            seq_ctx=seq_ctx_list,
        )
        assert isinstance(layer_results, list) and all(isinstance(item, LayerForwardOutput) for item in layer_results)
        normed_list = [self.final_layernorm(item.hidden_states) for item in layer_results]
        rrs = [item.router_results for item in layer_results]
        logits_list = weights_list = ids_list = None
        if not all(rr is None for rr in rrs):
            logits_list = [rr["logits"] if rr is not None else None for rr in rrs]
            weights_list = [rr["router_weights"] if rr is not None else None for rr in rrs]
            ids_list = [rr["topk_ids"] if rr is not None else None for rr in rrs]
        return {
            "hidden_states": normed_list,
            "router_logits": logits_list,
            "router_weights": weights_list,
            "router_topk_ids": ids_list,
        }

    def _preprocess(
        self,
        *,
        hidden_states: torch.Tensor,
        future_embeddings: torch.Tensor,
    ) -> torch.Tensor:
        # Normalize embeddings and hidden states separately so both inputs share a numerical
        # range, then concatenate along the last dim and project back to ``hidden_size``.
        normalized_embedding = self.enorm(future_embeddings)
        normalized_hidden = self.hnorm(hidden_states)
        combined = torch.cat([normalized_embedding, normalized_hidden], dim=-1)
        return self.eh_proj(combined)
