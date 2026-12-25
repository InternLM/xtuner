# Copyright (c) OpenMMLab. All rights reserved.
"""Pure-torch stand-ins for XTuner's CUDA MoE token routing, for tests.

XTuner routes tokens to experts with CUDA permute kernels and grouped GEMM that have no CPU
implementation and no FP32 support. To test DeepSeek-V4.1's own modules on the CPU in FP32,
:func:`torch_moe_path` replaces :meth:`MoEDecoderLayer._routed_experts` -- the dispatch, the experts
and the combine -- with a loop over the experts in plain torch that uses the layer's own fused
weights and configured activation, under the arithmetic of the production path: the routing weight
goes into the activation in FP32 and is rounded once with it, and the experts' outputs are added in
FP32 and rounded once. Everything else on the path is production code: the attention site, the mHC
coefficient handoff, the router, the shared expert and the write-back.

:func:`plain_routed_experts` is the other way round: an independent FP32 loop that a GPU test holds
against the production path, layer by layer, through :func:`routed_expert_records`.

The stand-ins do not test the dispatch and grouped-GEMM kernels themselves.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.nn import functional as F


def _local(value: torch.Tensor) -> torch.Tensor:
    """The local tensor of a replicated DTensor, or the value itself."""
    return value.to_local() if isinstance(value, DTensor) else value


def _fused_expert_weights(experts, expert: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The gate-then-up rows and the down rows of one expert in the fused
    storage."""
    # An expert's down rows are as many as the hidden size, the width it writes back to; its
    # columns are the intermediate size.
    intermediate, hidden = experts.intermediate_size, experts.hidden_size
    gate_up = experts.fused_w1w3.weight[expert * 2 * intermediate : (expert + 1) * 2 * intermediate]
    down = experts.fused_w2.weight[expert * hidden : (expert + 1) * hidden]
    return gate_up, down


def torch_routed_experts(layer: torch.nn.Module, hidden_states: torch.Tensor, router_results: dict) -> torch.Tensor:
    """Apply every routed expert to the tokens its router slots selected, in
    plain torch.

    The stand-in for :meth:`~xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEDecoderLayer._routed_experts`
    on one rank that holds every expert, with the arithmetic of the production path
    (:func:`~xtuner.v1.ops.act_fn.native_clamped_swiglu_fp32` and
    :func:`~xtuner.v1.ops.moe.cuda.permute_unpermute.token_unpermute_sum_fp32`): the routing weight
    of a (token, slot) multiplies the activation in FP32 before the down projection, and the
    experts' outputs of a token are added in FP32.

    Args:
        layer (torch.nn.Module): The decoder layer owning the experts.
        hidden_states (torch.Tensor): Router inputs of shape ``[..., hidden_size]``.
        router_results (dict): Router results with ``topk_ids`` and ``topk_weights`` of shape
            ``[tokens, num_experts_per_tok]``.

    Returns:
        torch.Tensor: Combined expert outputs of the shape of ``hidden_states``.
    """
    tokens = hidden_states.reshape(-1, hidden_states.shape[-1])
    topk_ids, topk_weights = router_results["topk_ids"], router_results["topk_weights"]
    experts = layer.experts
    combined = torch.zeros(tokens.shape, dtype=torch.float32, device=tokens.device)
    for expert in range(layer.n_routed_experts):
        token_index, slot = (topk_ids == expert).nonzero(as_tuple=True)
        if token_index.numel() == 0:
            continue
        gate_up, down = _fused_expert_weights(experts, expert)
        projected = F.linear(tokens[token_index], gate_up)
        activated = experts.moe_act(projected, split_dim=-1, router_weights=topk_weights[token_index, slot])
        combined.index_add_(0, token_index, F.linear(activated, down).float())
    return combined.to(tokens.dtype).reshape(*hidden_states.shape)


def _routed_experts_with_torch_moe(layer: torch.nn.Module, hidden_states: torch.Tensor, router_results: dict):
    return torch_routed_experts(layer, hidden_states, router_results)


@contextmanager
def torch_moe_path() -> Iterator[None]:
    """Run DeepSeek-V4.1 decoder layers with the pure-torch expert loop instead
    of the kernels.

    Yields:
        None: Inside the block every :class:`DeepseekV41DecoderLayer` answers ``_routed_experts``
            with the stand-in; the rest of the layer's forward is production code.
    """
    from xtuner.v1.module.decoder_layer.deepseek_v41.decoder_layer import DeepseekV41DecoderLayer

    original = DeepseekV41DecoderLayer._routed_experts
    DeepseekV41DecoderLayer._routed_experts = _routed_experts_with_torch_moe
    try:
        yield
    finally:
        DeepseekV41DecoderLayer._routed_experts = original


def plain_routed_experts(
    layer: torch.nn.Module, hidden_states: torch.Tensor, router_results: dict, *, reduce: bool = False
) -> torch.Tensor:
    """The combined routed output by a plain FP32 loop over the experts of this
    rank.

    Independent of the stand-in above and of the kernels: every expert's gate, up and down
    projections are plain matrix multiplications in FP32 on the stored weights, and the routing
    weight multiplies the expert's output. With ``reduce``, every rank holds every token and the
    experts are split by ID: the partial outputs of the ranks add up to the whole, and are summed.
    The loop covers what dispatch, grouped GEMM, activation and combine do together.

    Args:
        layer (torch.nn.Module): The decoder layer owning the experts.
        hidden_states (torch.Tensor): What the router saw, of shape ``[batch, sequence, hidden]``.
        router_results (dict): The router's results.
        reduce (bool): Sum the partial outputs of all ranks (expert parallelism).

    Returns:
        torch.Tensor: The combined output of shape ``[tokens, hidden]`` in FP32.
    """
    experts = layer.experts
    hidden, intermediate = layer.hidden_size, experts.intermediate_size
    grouped = experts.fused_w1w3
    gate_up = _local(grouped.weight).view(-1, 2 * intermediate, hidden)
    down = _local(experts.fused_w2.weight).view(-1, hidden, intermediate)
    start = grouped.local_expert_start
    limit = experts.moe_act.keywords["limit"]
    ids, weights = _local(router_results["topk_ids"]), _local(router_results["topk_weights"])
    tokens = hidden_states.reshape(-1, hidden).float()  # the router sees [batch, sequence, hidden]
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
def routed_expert_records(model: torch.nn.Module) -> Iterator[dict[int, list]]:
    """Record what the router of every decoder layer of ``model`` saw and what
    the layer's routed experts answered, while a forward runs.

    Args:
        model (torch.nn.Module): The model whose layers to record.

    Yields:
        dict[int, list]: Filled by the forward: layer index to ``[hidden_states, router_results,
            combined]``, the router's input and results and the combined output that the layer's
            dispatch, experts and combine produced, all as the layer saw them.
    """
    records: dict[int, list] = {}
    restored = []
    try:
        all_layers = list(model.layers.values()) + list(getattr(model, "mtp", None) or ())
        for index, layer in enumerate(all_layers):
            original_gate, original_post = layer.gate.forward, layer.dispatcher.combine_postprocess

            def gate_forward(
                self_gate,
                hidden_states,
                rollout_routed_experts=None,
                image_mask=None,
                _index=index,
                _original=original_gate,
                **gate_kwargs,
            ):
                result = _original(hidden_states, rollout_routed_experts, image_mask=image_mask, **gate_kwargs)
                records[_index] = [hidden_states, result, None]
                return result

            def combine_postprocess(*args, _index=index, _original=original_post, **kwargs):
                result = _original(*args, **kwargs)
                records[_index][2] = result["hidden_states"]
                return result

            layer.gate.forward = gate_forward.__get__(layer.gate)
            layer.dispatcher.combine_postprocess = combine_postprocess
            restored.append((layer, original_gate, original_post))
        yield records
    finally:
        for layer, original_gate, original_post in restored:
            layer.gate.forward = original_gate
            layer.dispatcher.combine_postprocess = original_post
