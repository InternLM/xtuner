# Copyright (c) OpenMMLab. All rights reserved.
"""Optional arithmetic for comparing DeepSeek V4.1 training across different SP degrees."""

from functools import lru_cache

import torch
import torch.nn.functional as F

from xtuner.v1.ops.act_fn import native_clamped_swiglu_fp32


def rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float) -> torch.Tensor:
    """Keep normalization and the elementwise affine in FP32 until the output cast."""
    values = x.float()
    normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + epsilon)
    return (weight.float() * normalized).to(x.dtype)


def hc_post(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
    """Reduce the input streams before adding the sublayer contribution, with one rounding."""
    mixed = (comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(dim=2)
    return (post.unsqueeze(-1) * x.unsqueeze(-2) + mixed).to(residual.dtype)


@lru_cache(maxsize=1)
def _compiled_swiglu():
    return torch.compile(native_clamped_swiglu_fp32, fullgraph=True, dynamic=True)


def _shared(gate: torch.Tensor, up: torch.Tensor, limit: float) -> torch.Tensor:
    gate_fp32 = gate.float().clamp_max(limit)
    up_fp32 = up.float().clamp(-limit, limit)
    return (F.silu(gate_fp32) * up_fp32).to(gate.dtype)


@lru_cache(maxsize=1)
def _compiled_shared():
    return torch.compile(_shared, fullgraph=True, dynamic=True)


def shared_swiglu(gate: torch.Tensor, up: torch.Tensor, *, limit: float) -> torch.Tensor:
    """Fuse the FP32 forward and backward expressions on CUDA for the shared experts."""
    activate = _compiled_shared() if gate.is_cuda else _shared
    return activate(gate, up, limit)


class _RoutedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weights: torch.Tensor, limit: float) -> torch.Tensor:
        ctx.save_for_backward(x, weights)
        ctx.limit = limit
        return _compiled_swiglu()(x, limit=limit, router_weights=weights)

    @staticmethod
    def backward(ctx, grad: torch.Tensor):
        from .reference_triton import routed_backward

        x, weights = ctx.saved_tensors
        dx, dw = routed_backward(x, weights, grad.contiguous(), ctx.limit)
        return dx, dw, None


def swiglu(
    fused_x: torch.Tensor,
    split_dim: int = -1,
    *,
    limit: float,
    router_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fuse the FP32 activation and router product on CUDA, with a dynamic row count per expert."""
    if (
        fused_x.is_cuda
        and fused_x.ndim == 2
        and split_dim in (-1, 1)
        and router_weights is not None
        and torch.is_grad_enabled()
        and (fused_x.requires_grad or router_weights.requires_grad)
    ):
        return _RoutedSwiGLU.apply(fused_x.contiguous(), router_weights.contiguous(), limit)
    activate = _compiled_swiglu() if fused_x.is_cuda else native_clamped_swiglu_fp32
    return activate(fused_x, split_dim=split_dim, limit=limit, router_weights=router_weights)
