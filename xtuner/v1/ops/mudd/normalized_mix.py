"""Fuse source RMS and MUDD mixing without retaining normalized activations.

Numerical status (2026-10-29): experimental, disabled by default.
MUDD source RMS + mix fusion failed compiled BF16 stack gradient validation, both alone
and combined with the other optimization. The unchanged per-tensor criterion was
||grad - reference||_2 <= 0.03 * ||reference||_2 + 1e-5. FP32 and BF16 eager
stack tests passed. FP32 probes showed larger errors in some new gradients, so
these failures cannot be dismissed as ordinary nondeterminism. Do not enable
by default until compiled BF16 numerical acceptance is resolved.

2026-10-30 revision: share source normalization across roles and fuse the full
source RMS derivative into mixing backward, with bounded FP32 gamma partials.
This revision still requires CUDA numerical and performance acceptance.
"""

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

from xtuner.v1.ops.mudd.rms_stats import rms_statistics
from xtuner.v1.ops.mudd.weighted_mix import weighted_mix
from xtuner.v1.ops.rms_norm.native_backward import rms_norm_native_backward


def normalized_weighted_mix(
    sources: tuple[Tensor, ...],
    weights: Tensor,
    scale: Tensor,
    eps: float,
    cached_statistics: tuple[Tensor, ...] = (),
) -> tuple[Tensor, ...]:
    """Normalize and mix raw sources with a complete training backward.

    Args:
        sources (tuple[Tensor, ...]): Raw sources sharing a channel scale and epsilon.
        weights (Tensor): Per-token role/source weights.
        scale (Tensor): Effective channel gamma, with its zero-centered offset already rounded.
        eps (float): Source RMS epsilon.
        cached_statistics (tuple[Tensor, ...]): Optional prefix of matching detached RMS statistics.

    Returns:
        tuple[Tensor, ...]: Contiguous mixed activations, one per role.
    """
    if len(cached_statistics) > len(sources):
        raise ValueError("Too many cached source statistics")
    if (
        not sources[0].is_cuda
        or sources[0].numel() == 0
        or sources[0].dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or scale.dtype != weights.dtype
        or any(x.dtype != weights.dtype or not x.is_contiguous() for x in sources)
    ):
        return weighted_mix(tuple(rms_norm_native_backward(x, scale, eps) for x in sources), weights)
    output = cast(Tensor, _NormalizedMix.apply(weights, scale, eps, cached_statistics, *sources))
    return tuple(output.unbind(0))


@triton.jit
def _forward_kernel(
    sources,
    statistics,
    weights,
    scale,
    output,
    H: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
    ROLES: tl.constexpr,
):
    # Tile channels instead of roles: each source is loaded and normalized once
    # for all roles. Small channel tiles bound the live accumulator footprint.
    row = tl.program_id(0)
    h = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    role = tl.arange(0, ROLES)
    gamma = tl.load(scale + h, h < H, 0).to(tl.float32)
    value = tl.full((ROLES, BLOCK), 0, tl.float32)
    for i in tl.static_range(S):
        x = tl.load(sources[i] + row * H + h, h < H, 0).to(tl.float32)
        inv = tl.load(statistics[i] + row)
        normalized = ((x * inv) * gamma).to(output.dtype.element_ty).to(tl.float32)
        w = tl.load(weights + (row * R + role) * S + i, role < R, 0).to(tl.float32)
        product = (normalized[None, :] * w[:, None]).to(output.dtype.element_ty).to(tl.float32)
        value = (value + product).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + (role[:, None] * N + row) * H + h[None, :], value, (role[:, None] < R) & (h[None, :] < H))


@triton.jit
def _source_backward(
    x_ptr,
    inv_ptr,
    weights,
    scale,
    grad,
    dx_ptr,
    dw,
    partial_scale,
    source: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    N: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    group = tl.program_id(0)
    h = tl.arange(0, BLOCK)
    gamma = tl.load(scale + h, h < H, 0).to(tl.float32)
    dgamma = tl.full((BLOCK,), 0, tl.float32)
    # Bounded FP32 partials, not an [N,H] normalized-gradient tensor. Groups
    # partition rows deterministically; no atomic gamma accumulation is used.
    for row in range(group, N, GROUPS):
        x = tl.load(x_ptr + row * H + h, h < H, 0).to(tl.float32)
        inv = tl.load(inv_ptr + row)
        normalized = ((x * inv) * gamma).to(grad.dtype.element_ty).to(tl.float32)
        dy_norm = tl.full((BLOCK,), 0, tl.float32)
        for step in tl.static_range(R):
            role = R - 1 - step
            dy = tl.load(grad + (role * N + row) * H + h, h < H, 0).to(tl.float32)
            w = tl.load(weights + (row * R + role) * S + source).to(tl.float32)
            product = (dy * w).to(grad.dtype.element_ty).to(tl.float32)
            dy_norm = (dy_norm + product).to(grad.dtype.element_ty).to(tl.float32)
            dw_product = (normalized * dy).to(grad.dtype.element_ty).to(tl.float32)
            tl.store(dw + (row * R + role) * S + source, tl.sum(dw_product, 0))
        # Full RMS derivative, including x -> inverse RMS. Keep the mixing
        # gradient in registers through the hidden-dimension reduction.
        scaled_grad = dy_norm * gamma
        correction = tl.sum(scaled_grad * x, 0) / H
        dx = inv * (scaled_grad - x * (inv * inv * correction))
        tl.store(dx_ptr + row * H + h, dx, h < H)
        dgamma += dy_norm * (x * inv)
    tl.store(partial_scale + (source * GROUPS + group) * H + h, dgamma, h < H)


@triton.jit
def _backward_kernel(
    sources,
    statistics,
    weights,
    scale,
    grad,
    outputs,
    dw,
    partial_scale,
    H: tl.constexpr,
    R: tl.constexpr,
    S: tl.constexpr,
    N: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Tuple pointers require static indexing. The grid still distributes the
    # sources across independent CTAs rather than serializing them in one CTA.
    source = tl.program_id(1)
    for i in tl.static_range(S):
        if source == i:
            _source_backward(
                sources[i],
                statistics[i],
                weights,
                scale,
                grad,
                outputs[i],
                dw,
                partial_scale,
                i,
                H,
                R,
                S,
                N,
                GROUPS,
                BLOCK,
            )


@triton.jit
def _scale_backward_kernel(
    partials,
    output,
    H: tl.constexpr,
    S: tl.constexpr,
    GROUPS: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    h = tl.program_id(0) * BLOCK_H + tl.arange(0, BLOCK_H)
    group = tl.arange(0, BLOCK_G)
    value = tl.full((BLOCK_H,), 0, tl.float32)
    for step in tl.static_range(S):
        source = S - 1 - step
        part = tl.load(
            partials + (source * GROUPS + group[:, None]) * H + h[None, :],
            (group[:, None] < GROUPS) & (h[None, :] < H),
            0,
        )
        # Native RMS backward returns one low-precision gamma gradient per
        # source; preserve that boundary and reverse-source accumulation order.
        contribution = tl.sum(part, 0).to(output.dtype.element_ty).to(tl.float32)
        value = (value + contribution).to(output.dtype.element_ty).to(tl.float32)
    tl.store(output + h, value, h < H)


@torch.library.custom_op("xtuner::mudd_normalized_mix", mutates_args=())
def _forward(sources: list[Tensor], statistics: list[Tensor], weights: Tensor, scale: Tensor) -> Tensor:
    h, roles, count = sources[0].shape[-1], weights.shape[-2], len(sources)
    rows = sources[0].numel() // h
    output = sources[0].new_empty((roles, *sources[0].shape))
    _forward_kernel[(rows, triton.cdiv(h, 256))](
        tuple(sources),
        tuple(statistics),
        weights.contiguous(),
        scale.contiguous(),
        output,
        h,
        roles,
        count,
        rows,
        256,
        triton.next_power_of_2(roles),
        enable_fp_fusion=False,
    )
    return output


@_forward.register_fake
def _forward_fake(sources: list[Tensor], statistics: list[Tensor], weights: Tensor, scale: Tensor) -> Tensor:
    return sources[0].new_empty((weights.shape[-2], *sources[0].shape))


@torch.library.custom_op("xtuner::mudd_normalized_mix_backward", mutates_args=())
def _backward(
    sources: list[Tensor],
    statistics: list[Tensor],
    weights: Tensor,
    scale: Tensor,
    grad: Tensor,
) -> tuple[list[Tensor], Tensor, Tensor]:
    h, roles, count = sources[0].shape[-1], weights.shape[-2], len(sources)
    rows = sources[0].numel() // h
    dx = [torch.empty_like(x) for x in sources]
    dw = weights.new_empty(weights.shape)
    dscale = torch.empty_like(scale)
    groups = min(128, rows)
    partial_scale = torch.empty((count, groups, h), device=scale.device, dtype=torch.float32)
    grad, weights = grad.contiguous(), weights.contiguous()
    _backward_kernel[(groups, count)](
        tuple(sources),
        tuple(statistics),
        weights,
        scale.contiguous(),
        grad,
        tuple(dx),
        dw,
        partial_scale,
        h,
        roles,
        count,
        rows,
        groups,
        triton.next_power_of_2(h),
        num_warps=8 if h >= 2048 else 4,
        enable_fp_fusion=False,
    )
    _scale_backward_kernel[(triton.cdiv(h, 32),)](
        partial_scale,
        dscale,
        h,
        count,
        groups,
        triton.next_power_of_2(groups),
        32,
        enable_fp_fusion=False,
    )
    return dx, dw, dscale


@_backward.register_fake
def _backward_fake(
    sources: list[Tensor],
    statistics: list[Tensor],
    weights: Tensor,
    scale: Tensor,
    grad: Tensor,
) -> tuple[list[Tensor], Tensor, Tensor]:
    return [torch.empty_like(x) for x in sources], weights.new_empty(weights.shape), torch.empty_like(scale)


class _NormalizedMix(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        weights: Tensor,
        scale: Tensor,
        eps: float,
        cached: tuple[Tensor, ...],
        *sources: Tensor,
    ) -> Tensor:
        stats = cached + tuple(rms_statistics(x, eps) for x in sources[len(cached) :])
        ctx.count = len(sources)
        ctx.save_for_backward(weights, scale, *sources, *stats)
        return _forward(list(sources), list(stats), weights, scale)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, ...]:
        weights, scale, *saved = ctx.saved_tensors
        sources, stats = saved[: ctx.count], saved[ctx.count :]
        dx, dw, dscale = _backward(sources, stats, weights, scale, grad)
        return (dw, dscale, None, None, *dx)
