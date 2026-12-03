# Copyright (c) OpenMMLab. All rights reserved.
"""Pure-torch stand-in for XTuner's CUDA MoE token routing, for CPU tests.

XTuner routes tokens to experts with CUDA permute kernels and Triton grouped GEMM that have no
CPU implementation and no FP32 support. To test DeepSeek-V4.1's own modules on the CPU in FP32,
this context manager replaces the dispatch and expert-compute part of
``DeepseekV41DecoderLayer._forward`` with a loop over the experts in plain torch that uses the
layer's own fused weights and configured activation. Everything else on the path is production
code: the attention site, the mHC coefficient handoff, the router, the shared expert and the
write-back.

The stand-in does not test the dispatch and grouped-GEMM kernels themselves.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch

from xtuner.v1.utils import ForwardState


def torch_routed_experts(layer: torch.nn.Module, hidden_states: torch.Tensor, router_results: dict) -> torch.Tensor:
    """Apply every routed expert to the tokens its router slots selected.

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
    intermediate = experts.intermediate_size
    hidden_size = tokens.shape[-1]
    combined = torch.zeros_like(tokens)
    for expert in range(layer.n_routed_experts):
        token_index, slot = (topk_ids == expert).nonzero(as_tuple=True)
        if token_index.numel() == 0:
            continue
        # Fused storage per expert: gate rows then up rows for w1/w3, then the w2 rows.
        gate_up = experts.fused_w1w3.weight[expert * 2 * intermediate : (expert + 1) * 2 * intermediate]
        down = experts.fused_w2.weight[expert * hidden_size : (expert + 1) * hidden_size]
        activated = experts.moe_act(torch.nn.functional.linear(tokens[token_index], gate_up), split_dim=-1)
        output = torch.nn.functional.linear(activated, down)
        # The router weights are FP32; the production path scales in the expert dtype.
        weighted = (output * topk_weights[token_index, slot].unsqueeze(-1)).to(output.dtype)
        combined.index_add_(0, token_index, weighted)
    return combined.reshape(*hidden_states.shape[:-1], hidden_size)


def _forward_with_torch_moe(
    layer: torch.nn.Module,
    hidden_states: torch.Tensor,
    seq_ctx,
    position_embeddings,
    attention_kwargs: dict | None = None,
) -> dict:
    residual, hidden_states, router_results, attn_outputs = layer._pre_moe_forward(
        hidden_states=hidden_states,
        seq_ctx=seq_ctx,
        position_embeddings=position_embeddings,
        state=ForwardState.TRAINING,
        attention_kwargs=attention_kwargs,
    )
    combined = torch_routed_experts(layer, hidden_states, router_results)
    shared_experts_out = layer._shared_experts_forward(hidden_states=hidden_states) if layer.n_shared_experts else None
    hidden_states = layer._post_moe_forward(
        combined_hidden_states=combined, residual=residual, shared_experts_out=shared_experts_out
    )
    return layer._build_output(hidden_states=hidden_states, router_results=router_results, attn_outputs=attn_outputs)


@contextmanager
def torch_moe_path() -> Iterator[None]:
    """Run DeepSeek-V4.1 decoder layers with the pure-torch expert loop instead of the kernels.

    Yields:
        None: Inside the block every :class:`DeepseekV41DecoderLayer` forward uses the stand-in.
    """
    from xtuner.v1.module.decoder_layer.deepseek_v41.decoder_layer import DeepseekV41DecoderLayer

    original = DeepseekV41DecoderLayer._forward
    DeepseekV41DecoderLayer._forward = _forward_with_torch_moe
    try:
        yield
    finally:
        DeepseekV41DecoderLayer._forward = original
