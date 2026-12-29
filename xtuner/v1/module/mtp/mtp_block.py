"""Multi-Token Prediction (MTP) Block implementation."""

from collections.abc import Mapping, Sequence
from typing import Any, Callable, cast

import torch
import torch.distributed as dist
import torch.nn as nn

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import (
    BalancingLossContext,
    MTPE2ETVLossContext,
    MTPLossContext,
    ZLossContext,
)
from xtuner.v1.module_core.decoder_layer.contract import PositionEmbeddings
from xtuner.v1.module_core.decoder_layer.draft_head import DraftHead, DraftHeadOutput

from .config import MTPConfig
from .mtp_layer import MTPLayer, MTPMicroBatchOutput, MTPOutput
from .utils import local_packed_future_embeddings, roll_sequence_context


MTPDepthOutput = MTPOutput
"""One MTP depth produces the same keyed outputs as the decoder layer it
wraps."""

MTPInternalOutput = MTPOutput | MTPMicroBatchOutput


class MTPBlock(DraftHead):
    """Multi-Token Prediction (MTP) block containing multiple MTP layers.

    This block manages D sequential MTP layers, where each layer predicts
    a future token at increasing depths (i+1, i+2, ..., i+D).

    The k-th layer receives:
    - Hidden states from the (k-1)-th layer
    - Embeddings of tokens at position (i+k)

    This forms a sequential prediction chain where deeper layers build upon
    the predictions of shallower layers.

    Args:
        mtp_config (MTPConfig): MTP configuration.
        mtp_layers (list[MTPLayer]): List of MTP layers. Each layer should be a
            fully constructed MTPLayer instance. The number of layers determines
            the prediction depth (D).

    Example:
        >>> # Build MTP layers (typically done by Dense/MoE model)
        >>> mtp_layers = []
        >>> for i in range(2):
        ...     decoder_layer = build_decoder_layer(...)
        ...     mtp_layer = MTPLayer(
        ...         hidden_size=512,
        ...         rms_norm_eps=1e-6,
        ...         rms_norm_type="default",
        ...         decoder_layer=decoder_layer,
        ...     )
        ...     mtp_layers.append(mtp_layer)
        >>>
        >>> # Create MTP block
        >>> mtp_block = MTPBlock(mtp_config=config, mtp_layers=mtp_layers)
        >>>
        >>> # Single-microbatch forward
        >>> outputs = mtp_block(
        ...     h,
        ...     embed_tokens_fn=embed_fn,
        ...     position_embeddings=pos_emb,
        ...     seq_ctx=ctx,
        ... )
        >>> # outputs[0]: predictions for i+1
        >>> # outputs[1]: predictions for i+2
        >>>
        >>> # Multi-microbatch (domino EP) forward
        >>> outputs_per_mb = mtp_block(
        ...     [h0, h1],
        ...     embed_tokens_fn=embed_fn,
        ...     position_embeddings=[pos_emb_0, pos_emb_1],
        ...     seq_ctx=[ctx_0, ctx_1],
        ... )
        >>> # outputs_per_mb[mb_idx][depth_idx] -> MTPDepthOutput
    """

    def __init__(self, *, mtp_config: MTPConfig, mtp_layers: list[MTPLayer]):
        super().__init__()
        if not mtp_layers:
            raise ValueError("mtp_layers cannot be empty")

        if mtp_config.share_weights and len(mtp_layers) != 1:
            raise ValueError(f"share_weights mode requires exactly 1 MTP layer, got {len(mtp_layers)}")
        if not mtp_config.share_weights and len(mtp_layers) != mtp_config.num_layers:
            raise ValueError(f"Expected {mtp_config.num_layers} MTP layers, but got {len(mtp_layers)}")
        self.mtp_config = mtp_config
        self.layers = nn.ModuleList(mtp_layers)

    def iter_stages(self) -> Sequence[nn.Module]:
        return list(self.layers)

    def forward_draft(
        self,
        *,
        hidden_states: torch.Tensor | list[torch.Tensor],
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: dict[str, Any] | list[dict[str, Any]] | None,
        draft_context: Any,
        embed_tokens: nn.Module,
        target_norm: nn.Module,
        lm_head: nn.Module,
        rotary_emb: nn.Module | None,
        position_embeddings: PositionEmbeddings | list[PositionEmbeddings] | None,
        aux_loss: Any = None,
        return_router_logits: bool = False,
        return_router_weights: bool = False,
    ) -> DraftHeadOutput:
        """Run the sequential MTP draft head and combine per-depth losses."""
        del draft_context, rotary_emb
        if self.mtp_config.frozen or not _has_mtp_loss_ctx(loss_ctx):
            return DraftHeadOutput()
        scale = self.mtp_config.loss_scaling_factor
        if isinstance(seq_ctx, list):
            return self._forward_draft_domino(
                hidden_states=cast(list[torch.Tensor], hidden_states),
                seq_ctx_list=seq_ctx,
                loss_ctx_list=cast(list[dict[str, Any]], loss_ctx),
                embed_tokens=embed_tokens,
                target_norm=target_norm,
                lm_head=lm_head,
                position_embeddings=cast(list[PositionEmbeddings], position_embeddings),
                aux_loss=aux_loss,
                return_router_logits=return_router_logits,
                return_router_weights=return_router_weights,
                scale=scale,
            )

        assert isinstance(hidden_states, torch.Tensor)
        assert isinstance(position_embeddings, tuple) or position_embeddings is None
        return self._forward_draft_single(
            hidden_states=hidden_states,
            seq_ctx=seq_ctx,
            loss_ctx=cast(dict[str, Any], loss_ctx),
            embed_tokens=embed_tokens,
            target_norm=target_norm,
            lm_head=lm_head,
            position_embeddings=cast(PositionEmbeddings | None, position_embeddings),
            aux_loss=aux_loss,
            return_router_logits=return_router_logits,
            return_router_weights=return_router_weights,
            scale=scale,
        )

    def _forward_draft_single(
        self,
        *,
        hidden_states: torch.Tensor,
        seq_ctx: SequenceContext,
        loss_ctx: dict[str, Any],
        embed_tokens: nn.Module,
        target_norm: nn.Module,
        lm_head: nn.Module,
        position_embeddings: PositionEmbeddings | None,
        aux_loss: Any,
        return_router_logits: bool,
        return_router_weights: bool,
        scale: float,
    ) -> DraftHeadOutput:
        mtp_seq_ctx = seq_ctx.copy(
            input_ids=seq_ctx.input_ids.clone() if seq_ctx.input_ids is not None else None,
            position_ids=seq_ctx.position_ids.clone() if seq_ctx.position_ids is not None else seq_ctx.position_ids,
            inputs_embeds=seq_ctx.inputs_embeds.clone() if seq_ctx.inputs_embeds is not None else None,
        )
        balancing_ctx: BalancingLossContext | list[BalancingLossContext] | None = None
        z_ctx: ZLossContext | list[ZLossContext] | None = None
        num_tokens_global: torch.Tensor | None = None
        z_world_size = 1
        nonpad_indices: torch.Tensor | None = None
        non_pad_token = 0
        if aux_loss is not None:
            balancing_ctx, z_ctx = _extract_aux_loss_ctx(loss_ctx)
            assert mtp_seq_ctx.mask is not None
            nonpad_indices = torch.nonzero(mtp_seq_ctx.mask, as_tuple=True)[1]
            non_pad_token = int(nonpad_indices.numel())
            num_tokens_global, z_world_size = _z_loss_dist_token_count(z_ctx, non_pad_token, mtp_seq_ctx.mask.device)
        mtp_outputs = self(
            hidden_states,
            embed_tokens_fn=embed_tokens,
            position_embeddings=position_embeddings,
            seq_ctx=mtp_seq_ctx,
        )
        depth_outputs = cast(list[MTPDepthOutput], mtp_outputs)
        mtp_loss_ctx_list = loss_ctx.get("mtp") if isinstance(loss_ctx, Mapping) else None
        mtp_tv_loss_ctx = loss_ctx.get("mtp_e2e_tv") if isinstance(loss_ctx, Mapping) else None
        draft_hidden_states: list[torch.Tensor] = []
        r_logits: dict[str, torch.Tensor] = {}
        r_weights: dict[str, torch.Tensor] = {}
        for idx, mtp_hidden in enumerate(depth_outputs):
            if return_router_logits and mtp_hidden["router_logits"] is not None:
                r_logits[f"mtp_layer{idx}"] = cast(torch.Tensor, mtp_hidden["router_logits"])
            if return_router_weights and mtp_hidden["router_weights"] is not None:
                r_weights[f"mtp_layer{idx}"] = cast(torch.Tensor, mtp_hidden["router_weights"])
            mtp_hidden_states = cast(torch.Tensor, mtp_hidden["hidden_states"])
            if aux_loss is not None:
                assert nonpad_indices is not None
                selected_router_weights = (
                    cast(torch.Tensor, mtp_hidden["router_weights"])
                    .index_select(0, nonpad_indices)
                    .contiguous()
                    .float()
                )
                selected_router_logits = (
                    cast(torch.Tensor, mtp_hidden["router_logits"])
                    .index_select(0, nonpad_indices)
                    .contiguous()
                    .float()
                )
                selected_experts = (
                    cast(torch.Tensor, mtp_hidden["router_topk_ids"]).index_select(0, nonpad_indices).contiguous()
                )
                mtp_hidden_states = aux_loss.accumulate(
                    selected_router_weights=selected_router_weights,
                    selected_router_logits=selected_router_logits,
                    selected_experts=selected_experts,
                    hidden_states=mtp_hidden_states,
                    balancing_ctx=balancing_ctx,
                    z_ctx=z_ctx,
                    num_tokens_local=non_pad_token,
                    num_tokens_global=num_tokens_global,
                    world_size=z_world_size,
                    n_routed_experts=int(selected_router_weights.shape[-1]),
                    num_experts_per_tok=int(selected_experts.shape[-1]),
                )
            draft_hidden_states.append(mtp_hidden_states)
        mtp_loss: torch.Tensor | None = None
        if mtp_tv_loss_ctx is not None:
            mtp_loss, _ = lm_head(
                (target_norm(hidden_states), draft_hidden_states), cast(MTPE2ETVLossContext, mtp_tv_loss_ctx)
            )
        elif mtp_loss_ctx_list:
            mtp_loss = torch.tensor(0.0, device=hidden_states.device)
            for h, mtp_ctx in zip(draft_hidden_states, mtp_loss_ctx_list):
                mtp_l, _ = lm_head(h, cast(MTPLossContext, mtp_ctx))
                mtp_loss = mtp_loss + mtp_l
            mtp_loss = mtp_loss / len(mtp_loss_ctx_list)
        if mtp_loss is not None:
            mtp_loss = mtp_loss * scale
        return DraftHeadOutput(loss=mtp_loss, router_logits=r_logits or None, router_weights=r_weights or None)

    def _forward_draft_domino(
        self,
        *,
        hidden_states: list[torch.Tensor],
        seq_ctx_list: list[SequenceContext],
        loss_ctx_list: list[dict[str, Any]],
        embed_tokens: nn.Module,
        target_norm: nn.Module,
        lm_head: nn.Module,
        position_embeddings: list[PositionEmbeddings] | None,
        aux_loss: Any,
        return_router_logits: bool,
        return_router_weights: bool,
        scale: float,
    ) -> DraftHeadOutput:
        mtp_seq_ctx_list = [
            seq_ctx.copy(
                input_ids=seq_ctx.input_ids.clone() if seq_ctx.input_ids is not None else None,
                position_ids=seq_ctx.position_ids.clone()
                if seq_ctx.position_ids is not None
                else seq_ctx.position_ids,
                inputs_embeds=seq_ctx.inputs_embeds.clone() if seq_ctx.inputs_embeds is not None else None,
            )
            for seq_ctx in seq_ctx_list
        ]
        mtp_outputs_per_mb = cast(
            list[list[MTPDepthOutput]],
            self(
                hidden_states,
                embed_tokens_fn=embed_tokens,
                position_embeddings=position_embeddings,
                seq_ctx=mtp_seq_ctx_list,
            ),
        )
        depth_count = len(mtp_outputs_per_mb[0]) if mtp_outputs_per_mb else 0
        router_logits_by_depth: list[list[torch.Tensor]] = [[] for _ in range(depth_count)]
        router_weights_by_depth: list[list[torch.Tensor]] = [[] for _ in range(depth_count)]
        for _loss_ctx_dict, mtp_outputs in zip(loss_ctx_list, mtp_outputs_per_mb):
            for mtp_idx, mtp_hidden in enumerate(mtp_outputs):
                if return_router_logits and mtp_hidden["router_logits"] is not None:
                    router_logits_by_depth[mtp_idx].append(cast(torch.Tensor, mtp_hidden["router_logits"]))
                if return_router_weights and mtp_hidden["router_weights"] is not None:
                    router_weights_by_depth[mtp_idx].append(cast(torch.Tensor, mtp_hidden["router_weights"]))

        # F5.2: 在 lm_head 之前把各深度 aux_loss 挂到 mb0 必进反向图的草稿激活上，freeze_backbone 时梯度依然畅通
        if aux_loss is not None:
            cat_mask = torch.cat([cast(torch.Tensor, ctx.mask) for ctx in seq_ctx_list], dim=1)
            nonpad_indices = torch.nonzero(cat_mask, as_tuple=True)[1]
            non_pad_token = int(nonpad_indices.numel())
            balancing_ctx, z_ctx = _extract_aux_loss_ctx(loss_ctx_list)
            num_tokens_global, z_world_size = _z_loss_dist_token_count(z_ctx, non_pad_token, cat_mask.device)
            for mtp_idx in range(depth_count):
                cat_rw = torch.cat(
                    [cast(torch.Tensor, mb_outputs[mtp_idx]["router_weights"]) for mb_outputs in mtp_outputs_per_mb],
                    dim=0,
                )
                cat_rl = torch.cat(
                    [cast(torch.Tensor, mb_outputs[mtp_idx]["router_logits"]) for mb_outputs in mtp_outputs_per_mb],
                    dim=0,
                )
                cat_ids = torch.cat(
                    [cast(torch.Tensor, mb_outputs[mtp_idx]["router_topk_ids"]) for mb_outputs in mtp_outputs_per_mb],
                    dim=0,
                )
                mtp_outputs_per_mb[0][mtp_idx]["hidden_states"] = aux_loss.accumulate(
                    selected_router_weights=cat_rw.index_select(0, nonpad_indices).contiguous().float(),
                    selected_router_logits=cat_rl.index_select(0, nonpad_indices).contiguous().float(),
                    selected_experts=cat_ids.index_select(0, nonpad_indices).contiguous(),
                    hidden_states=cast(torch.Tensor, mtp_outputs_per_mb[0][mtp_idx]["hidden_states"]),
                    balancing_ctx=balancing_ctx,
                    z_ctx=z_ctx,
                    num_tokens_local=non_pad_token,
                    num_tokens_global=num_tokens_global,
                    world_size=z_world_size,
                    n_routed_experts=cat_rw.shape[-1],
                    num_experts_per_tok=cat_ids.shape[-1],
                )

        mtp_losses = torch.tensor(0.0, device=hidden_states[0].device)
        has_mtp_loss = False
        for micro_batch_idx, (loss_ctx_dict, mtp_outputs) in enumerate(zip(loss_ctx_list, mtp_outputs_per_mb)):
            mtp_loss_ctx_list = loss_ctx_dict.get("mtp") if isinstance(loss_ctx_dict, Mapping) else None
            mtp_tv_loss_ctx = loss_ctx_dict.get("mtp_e2e_tv") if isinstance(loss_ctx_dict, Mapping) else None
            if mtp_tv_loss_ctx is not None:
                target_hidden_states = target_norm(hidden_states[micro_batch_idx])
                draft_hidden_states = [cast(torch.Tensor, mtp_hidden["hidden_states"]) for mtp_hidden in mtp_outputs]
                mtp_loss, _ = lm_head(
                    (target_hidden_states, draft_hidden_states), cast(MTPE2ETVLossContext, mtp_tv_loss_ctx)
                )
                mtp_losses = mtp_losses + mtp_loss
                has_mtp_loss = True
            elif mtp_loss_ctx_list is not None:
                micro_batch_mtp_losses = torch.tensor(0.0, device=hidden_states[0].device)
                for mtp_hidden, mtp_ctx in zip(mtp_outputs, mtp_loss_ctx_list):
                    mtp_loss, _ = lm_head(
                        cast(torch.Tensor, mtp_hidden["hidden_states"]), cast(MTPLossContext, mtp_ctx)
                    )
                    micro_batch_mtp_losses = micro_batch_mtp_losses + mtp_loss
                mtp_losses = mtp_losses + micro_batch_mtp_losses / len(mtp_loss_ctx_list)
                has_mtp_loss = True

        r_logits = {
            f"mtp_layer{idx}": torch.stack([t.detach() for t in vals], dim=0).unsqueeze(0)
            for idx, vals in enumerate(router_logits_by_depth)
            if vals
        }
        r_weights = {
            f"mtp_layer{idx}": torch.stack([t.detach() for t in vals], dim=0).unsqueeze(0)
            for idx, vals in enumerate(router_weights_by_depth)
            if vals
        }
        if not has_mtp_loss:
            return DraftHeadOutput(loss=None, router_logits=r_logits or None, router_weights=r_weights or None)
        return DraftHeadOutput(
            loss=mtp_losses * scale,
            router_logits=r_logits or None,
            router_weights=r_weights or None,
        )

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        embed_tokens_fn: Callable[[torch.Tensor], torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]] | None,
        seq_ctx: SequenceContext | list[SequenceContext],
    ) -> list[MTPDepthOutput] | list[list[MTPDepthOutput]]:
        """Forward pass through all MTP layers.

        With a single hidden-state tensor it runs
        the regular per-microbatch path; with ``N`` hidden-state tensors it runs all
        micro-batches together at each MTP depth, so the inner MoE EP dispatch/combine of
        the wrapped decoder layer can be overlapped across micro-batches (domino EP).

        Args:
            hidden_states (torch.Tensor | list[torch.Tensor]): Hidden states from the main model,
                shape ``[batch, seq_len, hidden_size]`` each, one tensor per micro-batch.
            embed_tokens_fn (Callable): Function to embed tokens. Takes token IDs and returns
                embeddings. Should have signature ``embed_tokens_fn(token_ids: Tensor) -> Tensor``.
            position_embeddings (tuple | list[tuple]): Rotary position embeddings (cos, sin),
                aligned per-microbatch with ``hidden_states``.
            seq_ctx (SequenceContext | list[SequenceContext]): Sequence context per micro-batch.

        Returns:
            list[MTPDepthOutput] | list[list[MTPDepthOutput]]: For a single ``hidden_states``
            tensor, one entry per MTP depth ``D``, where ``outputs[k]`` is the prediction for
            token ``i+k+1``. For ``N`` micro-batches, ``outputs[mb_idx][depth_idx]``.
        """
        if not isinstance(hidden_states, list):
            assert isinstance(seq_ctx, SequenceContext), (
                "seq_ctx should be a SequenceContext instance in single-microbatch mode"
            )
            assert position_embeddings is None or (
                isinstance(position_embeddings, tuple) and len(position_embeddings) == 2
            ), "position_embeddings should be a (cos, sin) tuple or None in single-microbatch mode"
            return self._forward(
                hidden_states=hidden_states,
                embed_tokens_fn=embed_tokens_fn,
                position_embeddings=position_embeddings,
                seq_ctx=seq_ctx,
            )

        n = len(hidden_states)
        assert isinstance(seq_ctx, list) and len(seq_ctx) == n, (
            "seq_ctx should be a list aligned with hidden_states in multi-microbatch mode"
        )
        assert position_embeddings is None or (
            isinstance(position_embeddings, list) and len(position_embeddings) == n
        ), "position_embeddings should be None or a list aligned with hidden_states in multi-microbatch mode"
        return self._micro_batch_forward(
            hidden_states_list=hidden_states,
            embed_tokens_fn=embed_tokens_fn,
            position_embeddings_list=position_embeddings,
            seq_ctx_list=seq_ctx,
        )

    def _forward(
        self,
        *,
        hidden_states: torch.Tensor,
        embed_tokens_fn: Callable[[torch.Tensor], torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None,
        seq_ctx: SequenceContext,
    ) -> list[MTPDepthOutput]:
        """Forward pass through all MTP layers.

        Args:
            hidden_states (torch.Tensor): Hidden states from the main model,
                shape [batch, seq_len, hidden_size].
            embed_tokens_fn (Callable): Function to embed tokens. Takes token IDs
                and returns embeddings. Should have signature:
                    embed_tokens_fn(token_ids: Tensor) -> Tensor
            position_embeddings (tuple[torch.Tensor, torch.Tensor]): Rotary position
                embeddings (cos, sin).
            seq_ctx (SequenceContext): Sequence context containing input_ids, position_ids,
                attention mask, etc.

        Returns:
            list[MTPDepthOutput]: One entry per MTP depth.
                Length equals num_layers.
                - outputs[0]: Outputs for predicting token at position (i+1)
                - outputs[k]: Outputs for predicting token at position (i+k+1)
        """
        mtp_outputs: list[MTPDepthOutput] = []
        current_hidden_states = hidden_states.detach() if self.mtp_config.detach_mtp_inputs else hidden_states
        current_seq_ctx = seq_ctx
        raw_inputs_embeds = self._gather_future_embeddings(seq_ctx)
        previous_layer_results: MTPInternalOutput | None = None

        num_steps = self.mtp_config.num_layers
        for step in range(num_steps):
            layer = cast(MTPLayer, self.layers[0] if self.mtp_config.share_weights else self.layers[step])
            current_seq_ctx, future_embeddings = self._next_future_inputs(
                current_seq_ctx, embed_tokens_fn, depth=step + 1, raw_inputs_embeds=raw_inputs_embeds
            )

            if self.mtp_config.detach_mtp_inputs:
                future_embeddings = future_embeddings.detach()

            layer_results = cast(
                MTPOutput,
                self._call_decoder_layer(
                    layer,
                    current_hidden_states,
                    previous_layer_results=previous_layer_results,
                    future_embeddings=future_embeddings,
                    position_embeddings=position_embeddings,
                    seq_ctx=current_seq_ctx,
                ),
            )
            previous_layer_results = layer_results
            current_hidden_states = layer_results["hidden_states"]
            mtp_outputs.append(
                cast(
                    MTPDepthOutput,
                    {
                        "hidden_states": current_hidden_states,
                        "router_logits": layer_results.get("router_logits"),
                        "router_weights": layer_results.get("router_weights"),
                        "router_topk_ids": layer_results.get("router_topk_ids"),
                    },
                )
            )

        if raw_inputs_embeds is not None:
            # Each depth now owns its local future embeddings. Layer checkpoint
            # recomputation takes those explicitly and does not need the full gather.
            # Drop only the context cache; keep the embeddings' autograd edges intact.
            seq_ctx.clear_raw_inputs_embeds_cache()
        return mtp_outputs

    def _call_decoder_layer(
        self,
        layer: MTPLayer,
        hidden_states: torch.Tensor | list[torch.Tensor],
        *,
        previous_layer_results: MTPInternalOutput | None,
        future_embeddings: torch.Tensor | list[torch.Tensor],
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]] | None,
        seq_ctx: SequenceContext | list[SequenceContext],
    ) -> MTPInternalOutput:
        """Call one MTP decoder layer.

        Subclasses can consume model-specific fields from ``previous_layer_results`` while the
        generic MTP input and public output stay model-agnostic.
        """
        return layer(
            hidden_states,
            future_embeddings=future_embeddings,
            position_embeddings=position_embeddings,
            seq_ctx=seq_ctx,
        )

    def _micro_batch_forward(
        self,
        *,
        hidden_states_list: list[torch.Tensor],
        embed_tokens_fn: Callable[[torch.Tensor], torch.Tensor],
        position_embeddings_list: list[tuple[torch.Tensor, torch.Tensor]] | None,
        seq_ctx_list: list[SequenceContext],
    ) -> list[list[MTPDepthOutput]]:
        n = len(hidden_states_list)
        # Per-microbatch outputs accumulated across MTP depths; final outer/inner layout is
        # outputs_per_mb[mb_idx][depth_idx] to match the single-microbatch API shape.
        outputs_per_mb: list[list[MTPDepthOutput]] = [[] for _ in range(n)]
        current_hidden_states_list = list(hidden_states_list)
        current_seq_ctx_list = list(seq_ctx_list)
        raw_inputs_embeds_list = [self._gather_future_embeddings(ctx) for ctx in seq_ctx_list]
        previous_layer_results: MTPInternalOutput | None = None

        num_steps = self.mtp_config.num_layers
        for step in range(num_steps):
            layer = cast(MTPLayer, self.layers[0] if self.mtp_config.share_weights else self.layers[step])

            future_inputs = [
                self._next_future_inputs(ctx, embed_tokens_fn, depth=step + 1, raw_inputs_embeds=raw)
                for ctx, raw in zip(current_seq_ctx_list, raw_inputs_embeds_list)
            ]
            current_seq_ctx_list = [ctx for ctx, _ in future_inputs]
            future_embeddings_list = [embeds for _, embeds in future_inputs]

            layer_results = cast(
                MTPMicroBatchOutput,
                self._call_decoder_layer(
                    layer,
                    current_hidden_states_list,
                    previous_layer_results=previous_layer_results,
                    future_embeddings=future_embeddings_list,
                    position_embeddings=position_embeddings_list,
                    seq_ctx=current_seq_ctx_list,
                ),
            )
            previous_layer_results = layer_results

            for mb_idx in range(n):
                r_logits = layer_results.get("router_logits")
                r_weights = layer_results.get("router_weights")
                r_topk_ids = layer_results.get("router_topk_ids")
                outputs_per_mb[mb_idx].append(
                    cast(
                        MTPDepthOutput,
                        {
                            "hidden_states": layer_results["hidden_states"][mb_idx],
                            "router_logits": r_logits[mb_idx] if r_logits is not None else None,
                            "router_weights": r_weights[mb_idx] if r_weights is not None else None,
                            "router_topk_ids": r_topk_ids[mb_idx] if r_topk_ids is not None else None,
                        },
                    )
                )

            current_hidden_states_list = layer_results["hidden_states"]

        return outputs_per_mb

    def _gather_future_embeddings(self, seq_ctx: SequenceContext) -> torch.Tensor | None:
        if self.mtp_config.use_local_future_embeddings and seq_ctx.inputs_embeds is not None:
            # Preserve the existing gather semantics. Access once per microbatch;
            # the shared context retains one full base, never seven rolled bases.
            return seq_ctx.raw_inputs_embeds
        return None

    def _next_future_inputs(
        self,
        seq_ctx: SequenceContext,
        embed_tokens_fn: Callable[[torch.Tensor], torch.Tensor],
        *,
        depth: int,
        raw_inputs_embeds: torch.Tensor | None,
    ) -> tuple[SequenceContext, torch.Tensor]:
        if raw_inputs_embeds is None:
            rolled_ctx = roll_sequence_context(seq_ctx, shifts=-1)
            return rolled_ctx, self._embed_future(rolled_ctx, embed_tokens_fn)

        assert seq_ctx.inputs_embeds is not None
        mesh = seq_ctx.sequence_parallel_mesh
        shard_start = seq_ctx.shard_start if mesh is not None and mesh.size() > 1 else 0
        future = local_packed_future_embeddings(
            raw_inputs_embeds,
            seq_ctx.cu_seq_lens_q,
            depth=depth,
            shard_start=shard_start,
            shard_size=seq_ctx.inputs_embeds.shape[1],
        )
        # Decoder metadata (pack boundaries, positions, routing) is depth-invariant.
        # The shifted embedding is an explicit input, so the context stays shared.
        return seq_ctx, future

    @staticmethod
    def _embed_future(
        seq_ctx: SequenceContext,
        embed_tokens_fn: Callable[[torch.Tensor], torch.Tensor],
    ) -> torch.Tensor:
        if seq_ctx.inputs_embeds is None:
            return embed_tokens_fn(seq_ctx.input_ids)  # type: ignore[arg-type]
        return seq_ctx.inputs_embeds


def _has_mtp_loss_ctx(loss_ctx: Any) -> bool:
    if isinstance(loss_ctx, list):
        return any(
            isinstance(d, Mapping) and (d.get("mtp") is not None or d.get("mtp_e2e_tv") is not None) for d in loss_ctx
        )
    if isinstance(loss_ctx, Mapping):
        return loss_ctx.get("mtp") is not None or loss_ctx.get("mtp_e2e_tv") is not None
    return False


def _extract_aux_loss_ctx(
    loss_ctx: Any,
) -> tuple[list[BalancingLossContext] | BalancingLossContext | None, list[ZLossContext] | ZLossContext | None]:
    if loss_ctx is None:
        return None, None
    if isinstance(loss_ctx, list):
        balancing_ctx: list[BalancingLossContext] = []
        z_ctx: list[ZLossContext] = []
        for ctx in loss_ctx:
            if ctx is None:
                continue
            ctx_bal = ctx.get("balancing")
            if ctx_bal is not None:
                balancing_ctx.append(ctx_bal)
            ctx_z = ctx.get("z_loss")
            if ctx_z is not None:
                z_ctx.append(ctx_z)
        return (balancing_ctx or None), (z_ctx or None)
    return loss_ctx.get("balancing"), loss_ctx.get("z_loss")


def _z_loss_dist_token_count(
    z_ctx: list[ZLossContext] | ZLossContext | None,
    num_tokens_local: int,
    device: torch.device | str | int,
) -> tuple[torch.Tensor | None, int]:
    if z_ctx is None:
        return None, 1
    first = z_ctx[0] if isinstance(z_ctx, list) else z_ctx
    if not first.loss_cfg.z_loss_global_average or not dist.is_initialized():
        return None, 1
    n = torch.tensor(num_tokens_local, device=device, dtype=torch.int64)
    group = dist.group.WORLD
    assert group is not None
    dist.all_reduce(n, op=dist.ReduceOp.SUM, group=group)
    return n, dist.get_world_size()
