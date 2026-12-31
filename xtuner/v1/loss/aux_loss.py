from typing import Any

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict
from torch import distributed as dist
from torch.distributed._functional_collectives import all_reduce

from xtuner.v1.loss.moe_loss import BalancingLossContext, ZLossContext, all_reduce_autograd


class AuxLossScaler(torch.autograd.Function):
    """Inject an auxiliary loss into the main forward graph as a passthrough.

    ``apply(carrier, aux_loss)`` returns ``carrier`` unchanged in the forward, but registers
    ``aux_loss`` in autograd so that when the main loss backward traverses this node it injects
    ``ones_like(aux_loss)`` into the aux_loss subgraph. This triggers the per-layer aux_loss
    backward inline with the main backward at the corresponding layer, instead of holding all
    layers' aux_loss saved tensors alive until a global ``finalize`` node fires.

    Adapted from Megatron-LM's ``MoEAuxLossAutoScaler``.
    """

    @staticmethod
    def forward(ctx, output: torch.Tensor, aux_loss: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(aux_loss)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # type: ignore[override]
        (aux_loss,) = ctx.saved_tensors
        return grad_output, torch.ones_like(aux_loss)


class AuxLossConfig(BaseModel):
    """Configuration for layer-wise split MoE auxiliary loss."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    n_routed_experts: int | None = None
    num_experts_per_tok: int | None = None

    def build(
        self,
        *,
        n_routed_experts: int | None = None,
        num_experts_per_tok: int | None = None,
    ) -> "AuxLossContext":
        """Build a layer-wise MoE auxiliary loss context."""
        resolved_n_routed_experts = n_routed_experts if n_routed_experts is not None else self.n_routed_experts
        assert resolved_n_routed_experts is not None, "n_routed_experts must be provided either in config or build()."

        resolved_num_experts_per_tok = (
            num_experts_per_tok if num_experts_per_tok is not None else self.num_experts_per_tok
        )
        assert resolved_num_experts_per_tok is not None, (
            "num_experts_per_tok must be provided either in config or build()."
        )

        return AuxLossContext(
            AuxLossConfig(
                n_routed_experts=resolved_n_routed_experts,
                num_experts_per_tok=resolved_num_experts_per_tok,
            )
        )


class AuxLossContext(nn.Module):
    """Layer-wise split MoE auxiliary loss dispatcher.

    Owns the per-layer ``tokens_per_expert`` accumulator used both by logging / bias update and by
    ``BalancingLossContext.finalize``. Sub-context accumulators (router_weights_sum for balancing,
    logsum / token_count for z-loss) live inside their respective contexts.
    """

    def __init__(self, loss_cfg: AuxLossConfig):
        super().__init__()
        self.loss_cfg = loss_cfg
        n_routed_experts = self.loss_cfg.n_routed_experts
        num_experts_per_tok = self.loss_cfg.num_experts_per_tok
        assert n_routed_experts is not None, "n_routed_experts must be resolved before creating AuxLossContext."
        assert num_experts_per_tok is not None, "num_experts_per_tok must be resolved before creating AuxLossContext."
        self.n_routed_experts: int = n_routed_experts
        self.num_experts_per_tok: int = num_experts_per_tok
        self._local_load_logits_list: list[torch.Tensor] = []
        self._spec_per_call: list[tuple[int, int]] = []
        self.tokens_per_expert_by_spec: dict[tuple[int, int], torch.Tensor] = {}

    def accumulate(
        self,
        *,
        selected_router_weights: torch.Tensor,
        selected_router_logits: torch.Tensor,
        selected_experts: torch.Tensor,
        hidden_states: torch.Tensor,
        balancing_ctx: list[BalancingLossContext] | BalancingLossContext | None = None,
        z_ctx: list[ZLossContext] | ZLossContext | None = None,
        num_tokens_local: int = 0,
        num_tokens_global: torch.Tensor | None = None,
        world_size: int = 1,
        n_routed_experts: int | None = None,
        num_experts_per_tok: int | None = None,
    ) -> torch.Tensor:
        """Accumulate routing statistics for one layer and inject z-loss into
        the main graph.

        Args:
            selected_router_weights (torch.Tensor): Router weights with non-padding tokens already
                selected. Shape: ``(non_pad, n_routed_experts)``.
            selected_router_logits (torch.Tensor): Router logits with non-padding tokens already
                selected. Shape: ``(non_pad, n_routed_experts)``.
            selected_experts (torch.Tensor): Expert IDs assigned by the router, with non-padding
                tokens already selected. Shape: ``(non_pad, num_experts_per_tok)``.
            hidden_states (torch.Tensor): A carrier tensor on the main forward path. Z-loss is
                attached to it via :class:`AuxLossScaler` so that backward through the main loss
                releases this layer's logsumexp saved tensor inline.
            balancing_ctx (list[BalancingLossContext] | BalancingLossContext | None): Balancing loss
                context(s) to fan-out to. ``None`` to skip.
            z_ctx (list[ZLossContext] | ZLossContext | None): Z-loss context(s) to fan-out to.
                ``None`` to skip.
            num_tokens_local (int): Non-padding token count on this rank for the current forward.
                Required when any z-loss context is provided.
            num_tokens_global (torch.Tensor | None): All-reduced non-padding token count across
                ranks (int64 scalar). Pass ``None`` when ``z_loss_global_average`` is off or no
                process group is initialized.
            world_size (int): World size that produced ``num_tokens_global``.

        Returns:
            torch.Tensor: ``hidden_states`` augmented with the per-layer z-loss autograd hook.
            Identical in value to the input; the caller must replace its handle so the hook is
            preserved on the main forward graph.
        """
        # The router is the single source of truth for assignments: grouped or
        # rollout routing is not equivalent to another global Top-K over weights.
        # Keep the fixed output range explicit. CUDA bincount determines its
        # output size with a host-visible max and synchronizes the training
        # stream, which breaks compute/communication overlap.
        n_exp = n_routed_experts if n_routed_experts is not None else self.n_routed_experts
        top_k = num_experts_per_tok if num_experts_per_tok is not None else self.num_experts_per_tok
        tokens_per_expert_l = torch.histc(
            selected_experts.float(),
            bins=n_exp,
            min=0,
            max=n_exp,
        ).to(torch.long)
        self._local_load_logits_list.append(tokens_per_expert_l)
        self._spec_per_call.append((n_exp, top_k))

        for ctx in _as_list(balancing_ctx):
            ctx.accumulate(router_weights=selected_router_weights)

        for ctx in _as_list(z_ctx):
            z_loss_l = ctx.accumulate(
                router_logits=selected_router_logits,
                num_tokens_local=num_tokens_local,
                num_tokens_global=num_tokens_global,
                world_size=world_size,
            )
            hidden_states = AuxLossScaler.apply(hidden_states, z_loss_l)

        return hidden_states

    def finalize(
        self,
        *,
        balancing_ctx: list[BalancingLossContext] | BalancingLossContext | None,
        z_ctx: list[ZLossContext] | ZLossContext | None,
        non_pad_token: int,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
        """Finalize split auxiliary losses and expert counts from runtime
        state."""
        balancing_list = _as_list(balancing_ctx)
        spec_list, self._spec_per_call = self._spec_per_call, []
        buckets: dict[tuple[int, int], list[int]] = {}
        for idx, spec in enumerate(spec_list):
            buckets.setdefault(spec, []).append(idx)

        balancing_loss: torch.Tensor | None = None
        if len(buckets) <= 1:
            # Homogeneous fast path: identical to legacy [L, E] stacking and balancing finalize.
            tokens_per_expert_local, tokens_per_expert_global = self._cal_tokens_per_expert()
            if buckets:
                spec = next(iter(buckets))
                self.tokens_per_expert_by_spec = {spec: tokens_per_expert_global}
            if balancing_list:
                bucket_n_exp, bucket_top_k = (
                    next(iter(buckets)) if buckets else (self.n_routed_experts, self.num_experts_per_tok)
                )
                partials = [
                    ctx.finalize(
                        tokens_per_expert_local=tokens_per_expert_local,
                        tokens_per_expert_global=tokens_per_expert_global,
                        n_routed_experts=bucket_n_exp,
                        num_experts_per_tok=bucket_top_k,
                        non_pad_token=non_pad_token,
                    )
                    for ctx in balancing_list
                ]
                balancing_loss = partials[0] if len(partials) == 1 else torch.stack(partials).sum(dim=0)
        else:
            local_list, self._local_load_logits_list = self._local_load_logits_list, []
            tpe_local_by_spec: dict[tuple[int, int], torch.Tensor] = {}
            tpe_global_by_spec: dict[tuple[int, int], torch.Tensor] = {}
            for spec, indices in buckets.items():
                local_tpe = torch.stack([local_list[i] for i in indices], dim=0)
                tpe_local_by_spec[spec] = local_tpe
                if dist.is_initialized():
                    group = dist.group.WORLD
                    assert group is not None
                    tpe_global_by_spec[spec] = all_reduce(local_tpe, "sum", group)
                else:
                    tpe_global_by_spec[spec] = local_tpe

            self.tokens_per_expert_by_spec = tpe_global_by_spec
            primary_spec = next(iter(tpe_global_by_spec))
            tokens_per_expert_global = tpe_global_by_spec[primary_spec]

            if balancing_list:
                # Finalize each (E, k) bucket separately so heterogeneous expert widths never stack together.
                per_bucket_losses: list[torch.Tensor] = []
                for ctx in balancing_list:
                    sums_list, ctx.routing_weights_sum_list = ctx.routing_weights_sum_list, []
                    for (n_exp, top_k), indices in buckets.items():
                        per_bucket_losses.append(
                            _finalize_balancing_bucket(
                                ctx,
                                ([] if not sums_list else [sums_list[i] for i in indices]),
                                tpe_local_by_spec[(n_exp, top_k)],
                                tpe_global_by_spec[(n_exp, top_k)],
                                n_routed_experts=n_exp,
                                num_experts_per_tok=top_k,
                                non_pad_token=non_pad_token,
                            )
                        )
                balancing_loss = torch.stack(per_bucket_losses).sum(dim=0) if per_bucket_losses else None

        z_loss: torch.Tensor | None = None
        z_list = _as_list(z_ctx)
        if z_list:
            partials = [ctx.finalize() for ctx in z_list]
            z_loss = partials[0] if len(partials) == 1 else torch.stack(partials).sum(dim=0)

        return balancing_loss, z_loss, tokens_per_expert_global

    def _cal_tokens_per_expert(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Stack per-layer expert counts and produce both local and globally
        reduced views."""
        local_load_logits = self._local_load_logits_list
        self._local_load_logits_list = []

        if not local_load_logits:
            raise RuntimeError(
                "No MoE routing statistics were accumulated before finalize(). "
                "This usually means the model has no MoE layers or finalize() was called "
                "without a preceding accumulate()."
            )
        tokens_per_expert_local = torch.stack(local_load_logits, dim=0)
        if dist.is_initialized():
            group = dist.group.WORLD
            assert group is not None
            tokens_per_expert_global = all_reduce(tokens_per_expert_local, "sum", group)
        else:
            tokens_per_expert_global = tokens_per_expert_local
        return tokens_per_expert_local, tokens_per_expert_global


def _finalize_balancing_bucket(
    ctx: BalancingLossContext,
    routing_sums: list[torch.Tensor],
    tokens_local: torch.Tensor,
    tokens_global: torch.Tensor,
    *,
    n_routed_experts: int,
    num_experts_per_tok: int,
    non_pad_token: int,
) -> torch.Tensor:
    alpha = ctx.loss_cfg.balancing_loss_alpha
    if alpha == 0 or not routing_sums:
        return torch.tensor(0.0, device=tokens_local.device, dtype=torch.float32)
    local_gating_sum = torch.stack(routing_sums, dim=0)
    scale: torch.Tensor | float
    if ctx.loss_cfg.balancing_loss_global_average and dist.is_initialized():
        group = dist.group.WORLD
        assert group is not None
        tokens_global_sum = tokens_global.sum(-1)
        seqlen_global = tokens_global_sum // num_experts_per_tok
        routing_sum_global = all_reduce_autograd(local_gating_sum, "sum", group)
        routing_mean_global = routing_sum_global / seqlen_global.unsqueeze(-1)
        scale = n_routed_experts / tokens_global_sum
        tpe_for_loss = tokens_global
    else:
        valid_tokens = max(non_pad_token, 1)
        scale = n_routed_experts / (valid_tokens * num_experts_per_tok)
        routing_mean_global = local_gating_sum / valid_tokens
        tpe_for_loss = tokens_local
    loss = scale * (tpe_for_loss * routing_mean_global).sum(-1)
    return loss.sum() * alpha / ctx.batch_size


def extract_aux_loss_ctx(
    loss_ctx: Any,
) -> tuple[list[BalancingLossContext] | BalancingLossContext | None, list[ZLossContext] | ZLossContext | None]:
    """Extract balancing and z-loss contexts from a single mapping or list of
    micro-batch mappings."""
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


def z_loss_dist_token_count(
    z_ctx: list[ZLossContext] | ZLossContext | None,
    num_tokens_local: int,
    device: torch.device | str | int,
) -> tuple[torch.Tensor | None, int]:
    """Compute globally all-reduced non-pad token count when z-loss global
    averaging is enabled."""
    if z_ctx is None:
        return None, 1
    first = z_ctx[0] if isinstance(z_ctx, list) else z_ctx
    if not first.loss_cfg.z_loss_global_average or not dist.is_initialized():
        return None, 1
    n = torch.tensor(num_tokens_local, device=device, dtype=torch.int64)
    group = dist.group.WORLD
    assert group is not None
    n_global = all_reduce(n, "sum", group)
    return n_global, dist.get_world_size()


def _as_list(
    ctx: list | object | None,
) -> list:
    if ctx is None:
        return []
    if isinstance(ctx, list):
        return ctx
    return [ctx]
