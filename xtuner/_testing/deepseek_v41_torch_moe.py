# Copyright (c) OpenMMLab. All rights reserved.
"""Pure-torch stand-ins for XTuner's CUDA MoE token routing, for tests.

XTuner routes tokens to experts with CUDA permute kernels and grouped GEMM that have no CPU
implementation and no FP32 support. To test DeepSeek-V4.1's own modules on the CPU in FP32,
:func:`torch_moe_path` replaces ``MoEFFN.pre_dispatch`` and ``MoEFFN._run_tickets`` with a loop over
the experts in plain torch that uses the layer's own fused weights and configured activation, under
the arithmetic of the production path: the routing weight goes into the activation in FP32 and is
rounded once with it, and the experts' outputs are added in FP32 and rounded once. Everything else on
the path is production code: the attention site, the mHC handoff, the router, the shared expert and
write-back.

:func:`plain_routed_experts` is the other way round: an independent FP32 loop that a GPU test holds
against the production path, layer by layer, through :func:`routed_expert_records`.

The stand-ins do not test the dispatch and grouped-GEMM kernels themselves.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model_core.checkpointing import unwrap_checkpoint
from xtuner.v1.module_core.decoder_layer.contract import RouterResults
from xtuner.v1.module_core.decoder_layer.moe_ffn import DispatchTicket


def _local(value: torch.Tensor) -> torch.Tensor:
    """The local tensor of a replicated DTensor, or the value itself."""
    return value.to_local() if isinstance(value, DTensor) else value


def _fused_expert_weights(experts: Any, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The gate-then-up rows and the down rows of one expert in the fused storage."""
    intermediate, hidden = experts.intermediate_size, experts.hidden_size
    gate_up = experts.fused_w1w3.weight[expert * 2 * intermediate : (expert + 1) * 2 * intermediate]
    down = experts.fused_w2.weight[expert * hidden : (expert + 1) * hidden]
    return gate_up, down


def torch_routed_experts(layer: Any, hidden_states: torch.Tensor, router_results: RouterResults) -> torch.Tensor:
    """Apply every routed expert to the tokens its router slots selected, in plain torch.

    Args:
        layer (Any): Decoder layer or ``MoEFFN`` owning ``experts``.
        hidden_states (torch.Tensor): Router inputs of shape ``[..., hidden_size]``.
        router_results (RouterResults): Router results with ``topk_ids`` and ``topk_weights`` of shape
            ``[tokens, num_experts_per_tok]``.

    Returns:
        torch.Tensor: Combined expert outputs of the shape of ``hidden_states``.
    """
    tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
    topk_ids, topk_weights = router_results["topk_ids"], router_results["topk_weights"]
    experts = layer.experts
    combined = torch.zeros(tokens.shape, dtype=torch.float32, device=tokens.device)
    for expert in range(experts.num_routed_experts):
        token_index, slot = (topk_ids == expert).nonzero(as_tuple=True)
        if token_index.numel() == 0:
            continue
        gate_up, down = _fused_expert_weights(experts, expert)
        projected = F.linear(tokens[token_index], gate_up)
        activated = experts.moe_act.oracle_op()(projected, split_dim=-1, router_weights=topk_weights[token_index, slot])
        combined.index_add_(0, token_index, F.linear(activated, down).float())
    return combined.to(tokens.dtype).reshape(*hidden_states.shape)


def _pre_dispatch_with_torch_moe(
    self: Any,
    ffn_input: torch.Tensor,
    seq_ctx: SequenceContext | None = None,
    *,
    shared_input: torch.Tensor | None = None,
    layer_state: Any = None,
    route_step_idx: int | None = None,
    async_op: bool = True,
    **router_kwargs: Any,
) -> DispatchTicket:
    """Route without touching dispatcher kernels; ``_run_tickets_with_torch_moe`` consumes the ticket."""
    del layer_state, async_op
    rr = self.route(ffn_input, seq_ctx, route_step_idx=route_step_idx, **router_kwargs)
    return DispatchTicket(ffn_input=ffn_input, router_results=rr, pre_dispatched=None, shared_input=shared_input)


def _run_tickets_with_torch_moe(
    self: Any,
    tickets: list[DispatchTicket],
    *,
    async_op: bool,
    return_split: bool = False,
) -> list[Any]:
    """Run the pure-torch expert loop and shared expert for each ticket (single, Domino or MTP stage)."""
    del async_op
    outs: list[Any] = []
    for t in tickets:
        routed = torch_routed_experts(self, t.ffn_input, t.router_results)
        shared = self.shared_experts_forward(t.shared_input if t.shared_input is not None else t.ffn_input)
        if return_split:
            outs.append((routed, shared))
        else:
            combined = routed if shared is None else routed + shared
            if self.hidden_factor != 1.0:
                combined = combined * self.hidden_factor
            outs.append(combined)
    return outs


@contextmanager
def torch_moe_path() -> Iterator[None]:
    """Run DeepSeek-V4.1 MoE blocks with the pure-torch expert loop instead of the CUDA kernels.

    Both single-batch ``MoEFFN.forward`` and Domino ``forward_domino_moe_layer`` (as well as MTP
    stages calling ``MoEFFN``) go through ``pre_dispatch`` + ``_run_tickets`` and are covered unchanged.
    """
    from xtuner.v1.module_core.decoder_layer.moe_ffn import MoEFFN

    mlp_cls: Any = MoEFFN
    original_pre_dispatch = mlp_cls.pre_dispatch
    original_run_tickets = mlp_cls._run_tickets
    mlp_cls.pre_dispatch = _pre_dispatch_with_torch_moe
    mlp_cls._run_tickets = _run_tickets_with_torch_moe
    try:
        yield
    finally:
        mlp_cls.pre_dispatch = original_pre_dispatch
        mlp_cls._run_tickets = original_run_tickets


def plain_routed_experts(
    layer: Any, hidden_states: torch.Tensor, router_results: dict, *, reduce: bool = False
) -> torch.Tensor:
    """The combined routed output by an independent plain FP32 loop over the experts of this rank.

    Args:
        layer (Any): Decoder layer or ``MoEFFN`` owning ``experts``.
        hidden_states (torch.Tensor): What the router saw, of shape ``[batch, sequence, hidden]``.
        router_results (dict): The router's results.
        reduce (bool): Sum the partial outputs of all ranks (expert parallelism).

    Returns:
        torch.Tensor: The combined output of shape ``[tokens, hidden]`` in FP32.
    """
    experts = layer.experts
    hidden, intermediate = experts.hidden_size, experts.intermediate_size
    grouped = experts.fused_w1w3
    gate_up = _local(grouped.weight).view(-1, 2 * intermediate, hidden)
    down = _local(experts.fused_w2.weight).view(-1, hidden, intermediate)
    start = grouped.local_expert_start
    limit = experts.moe_act.keywords["limit"]
    ids, weights = _local(router_results["topk_ids"]), _local(router_results["topk_weights"])
    tokens = hidden_states.reshape(-1, hidden).float()
    out = torch.zeros(tokens.shape, dtype=torch.float32, device=tokens.device)
    for expert in torch.unique(ids).tolist():
        if not start <= expert < start + gate_up.shape[0]:
            continue
        token, slot = (ids == expert).nonzero(as_tuple=True)
        # One expert in FP32 at a time: the whole table of the release would be tens of GB.
        gate, up = (tokens[token] @ gate_up[expert - start].float().t()).chunk(2, dim=-1)
        act = F.silu(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)
        out.index_add_(0, token, (act @ down[expert - start].float().t()) * weights[token, slot].unsqueeze(-1))
    if reduce:
        dist.all_reduce(out)
    return out


@contextmanager
def routed_expert_records(model: Any) -> Iterator[dict[int, list]]:
    """Record what the router of every decoder layer of ``model`` saw and what its routed experts answered.

    Args:
        model (torch.nn.Module): The model whose layers to record.

    Yields:
        dict[int, list]: Filled by the forward: layer index to ``[hidden_states, router_results,
            combined]``, the router's input and results and the combined routed output.
    """
    records: dict[int, list] = {}
    restored = []
    try:
        all_layers = list(model.layers.values()) + list(getattr(model, "mtp", None) or ())
        for index, layer in enumerate(all_layers):
            target_layer: Any = unwrap_checkpoint(layer)
            mlp = target_layer.mlp
            original_mlp_forward = mlp.forward

            def mlp_forward(
                self_mlp: Any,
                ffn_input: torch.Tensor,
                seq_ctx: Any = None,
                *args: Any,
                return_split: bool = False,
                _index: int = index,
                _original: Any = original_mlp_forward,
                **kwargs: Any,
            ) -> Any:
                (routed, shared), rr = _original(ffn_input, seq_ctx, *args, return_split=True, **kwargs)
                records[_index] = [ffn_input, rr, routed]
                if return_split:
                    return (routed, shared), rr
                combined = routed if shared is None else routed + shared
                if self_mlp.hidden_factor != 1.0:
                    combined = combined * self_mlp.hidden_factor
                return combined, rr

            mlp.forward = mlp_forward.__get__(mlp)
            restored.append((mlp, original_mlp_forward))
        yield records
    finally:
        for mlp, original_mlp_forward in restored:
            mlp.forward = original_mlp_forward
