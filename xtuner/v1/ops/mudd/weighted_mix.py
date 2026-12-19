"""Training-safe multi-role MUDD mixing with explicit low-precision
rounding."""

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor


def weighted_mix(sources: tuple[Tensor, ...], weights: Tensor) -> tuple[Tensor, ...]:
    """Fuse source weighting and summation across all MUDD roles.

    Args:
        sources (tuple[Tensor, ...]): Contiguous, equally shaped source activations.
        weights (Tensor): Per-token weights with trailing role and source axes.

    Returns:
        tuple[Tensor, ...]: One contiguous activation tensor per role.
    """
    if (
        not sources[0].is_cuda
        or sources[0].dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or any(x.dtype != weights.dtype or not x.is_contiguous() for x in sources)
    ):
        return tuple(
            cast(Tensor, sum((x * weights[..., role, i : i + 1] for i, x in enumerate(sources))))
            for role in range(weights.shape[-2])
        )
    output = cast(Tensor, _WeightedMix.apply(weights, *sources))
    return tuple(output.unbind(0))


@triton.jit
def _mix_forward(
    sources, weights, output, H: tl.constexpr, R: tl.constexpr, S: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    role = tl.program_id(1)
    h = tl.arange(0, BLOCK)
    value = tl.full((BLOCK,), 0, tl.float32)
    for i in tl.static_range(S):
        x = tl.load(sources[i] + row * H + h, h < H, 0).to(tl.float32)
        w = tl.load(weights + (row * R + role) * S + i).to(tl.float32)
        product = (x * w).to(output.dtype.element_ty).to(tl.float32)
        value = (value + product).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + (role * N + row) * H + h, value, h < H)


@triton.jit
def _mix_source_backward(
    weights, grad, outputs, H: tl.constexpr, R: tl.constexpr, S: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    h = tl.arange(0, BLOCK)
    for i in tl.static_range(S):
        value = tl.full((BLOCK,), 0, tl.float32)
        # Autograd visits the role branches in reverse construction order.
        for step in tl.static_range(R):
            role = R - 1 - step
            dy = tl.load(grad + (role * N + row) * H + h, h < H, 0).to(tl.float32)
            w = tl.load(weights + (row * R + role) * S + i).to(tl.float32)
            product = (dy * w).to(grad.dtype.element_ty).to(tl.float32)
            value = (value + product).to(grad.dtype.element_ty).to(tl.float32)
        tl.store(outputs[i] + row * H + h, value, h < H)


@triton.jit
def _mix_weight_backward(
    sources, grad, dw, H: tl.constexpr, R: tl.constexpr, S: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    role = tl.program_id(1)
    h = tl.arange(0, BLOCK)
    dy = tl.load(grad + (role * N + row) * H + h, h < H, 0).to(tl.float32)
    for i in tl.static_range(S):
        x = tl.load(sources[i] + row * H + h, h < H, 0).to(tl.float32)
        product = (x * dy).to(grad.dtype.element_ty).to(tl.float32)
        tl.store(dw + (row * R + role) * S + i, tl.sum(product, 0))


@torch.library.custom_op("xtuner::mudd_weighted_mix", mutates_args=())
def _forward(sources: list[Tensor], weights: Tensor) -> Tensor:
    h, roles, count = sources[0].shape[-1], weights.shape[-2], len(sources)
    rows = sources[0].numel() // h
    output = sources[0].new_empty((roles, *sources[0].shape))
    _mix_forward[(rows, roles)](
        tuple(sources),
        weights.contiguous(),
        output,
        h,
        roles,
        count,
        rows,
        triton.next_power_of_2(h),
        enable_fp_fusion=False,
    )
    return output


@_forward.register_fake
def _forward_fake(sources: list[Tensor], weights: Tensor) -> Tensor:
    return sources[0].new_empty((weights.shape[-2], *sources[0].shape))


@torch.library.custom_op("xtuner::mudd_weighted_mix_backward", mutates_args=())
def _backward(sources: list[Tensor], weights: Tensor, grad: Tensor) -> tuple[list[Tensor], Tensor]:
    h, roles, count = sources[0].shape[-1], weights.shape[-2], len(sources)
    rows = sources[0].numel() // h
    dx = [torch.empty_like(x) for x in sources]
    dw = weights.new_empty(weights.shape)
    grad, weights = grad.contiguous(), weights.contiguous()
    _mix_source_backward[(rows,)](
        weights, grad, tuple(dx), h, roles, count, rows, triton.next_power_of_2(h), enable_fp_fusion=False
    )
    _mix_weight_backward[(rows, roles)](
        tuple(sources), grad, dw, h, roles, count, rows, triton.next_power_of_2(h), enable_fp_fusion=False
    )
    return dx, dw


@_backward.register_fake
def _backward_fake(sources: list[Tensor], weights: Tensor, grad: Tensor) -> tuple[list[Tensor], Tensor]:
    return [torch.empty_like(x) for x in sources], weights.new_empty(weights.shape)


class _WeightedMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, weights: Tensor, *sources: Tensor) -> Tensor:
        ctx.save_for_backward(weights, *sources)
        return _forward(list(sources), weights)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor, ...]:
        weights, *sources = ctx.saved_tensors
        dx, dw = _backward(sources, weights, grad)
        return (dw, *dx)
