"""Reuse Self-MUDD history RMS statistics without retaining full FP32 units.

Numerical status (2026-10-29): experimental, disabled by default.
Self-MUDD history RMS reuse failed compiled BF16 stack gradient validation, both alone
and combined with the other optimization. The unchanged per-tensor criterion was
||grad - reference||_2 <= 0.03 * ||reference||_2 + 1e-5. FP32 and BF16 eager
stack tests passed. FP32 probes showed larger errors in some new gradients, so
these failures cannot be dismissed as ordinary nondeterminism. Do not enable
by default until compiled BF16 numerical acceptance is resolved.

2026-10-30 revision: export the router RMS statistics for the current source;
Self-MUDD applies the cache inside normalized mixing instead of materializing
normalized history sources. CUDA validation of this revision is pending.
The model requires FUSED_MUDD_MIX=1 together with SELF_RMS_STATS=1; statistics
reuse never implicitly enables fusion.
"""

from typing import Any, cast

import torch
import triton
import triton.language as tl
from torch import Tensor

from xtuner.v1.ops.rms_norm.native_backward import _native_backward


def rms_statistics(x: Tensor, eps: float) -> Tensor:
    """Compute a compact, non-differentiable cache for the explicit RMS
    derivative.

    Args:
        x (Tensor): History source; the cache is valid only while this tensor is unchanged.
        eps (float): RMS epsilon shared by the consuming routes.

    Returns:
        Tensor: FP32 inverse RMS with a singleton channel dimension.
    """
    return _statistics(x.detach(), eps)


def rms_with_statistics(x: Tensor, weight: Tensor, rstd: Tensor) -> Tensor:
    """Normalize using cached statistics and the complete native RMS backward.

    Args:
        x (Tensor): Source activations.
        weight (Tensor): Effective per-route gamma, including the rounded zero-centered offset.
        rstd (Tensor): Cached FP32 inverse RMS.

    Returns:
        Tensor: Weighted RMS output with gradients for both x and weight.
    """
    return cast(Tensor, _CachedRMS.apply(x, weight, rstd))


def rms_norm_with_statistics(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    """Return RMS output and its detached statistics from the same
    normalization.

    The output has the complete RMS backward. Consumers of the returned rstd must also implement the complete
    derivative (as normalized_weighted_mix does); ordinary multiplication by the detached cache would be incorrect.
    """
    if not x.is_cuda or x.dtype not in (torch.float32, torch.float16, torch.bfloat16) or weight.dtype != x.dtype:
        accumulation = torch.float64 if x.dtype == torch.float64 else torch.float32
        value = x.to(accumulation)
        inv = torch.rsqrt(value.square().mean(-1, keepdim=True) + eps)
        return ((value * inv) * weight.to(accumulation)).to(x.dtype), inv.detach()
    return cast(tuple[Tensor, Tensor], _RMSWithStatistics.apply(x, weight, eps))


@torch.library.custom_op("xtuner::mudd_rms_with_statistics", mutates_args=())
def _forward_with_statistics(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    # Keep output and rstd together so compiling a consumer does not create a
    # second reduction to export the cache. This uses the existing native RMS.
    output, rstd = torch.ops.aten._fused_rms_norm.default(x, [x.shape[-1]], weight, eps)
    return output, rstd.reshape(*x.shape[:-1], 1)


@_forward_with_statistics.register_fake
def _forward_with_statistics_fake(x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    return torch.empty_like(x, memory_format=torch.contiguous_format), torch.empty(
        (*x.shape[:-1], 1),
        device=x.device,
        dtype=torch.float32,
    )


class _RMSWithStatistics(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, eps: float) -> tuple[Tensor, Tensor]:
        output, rstd = _forward_with_statistics(x, weight, eps)
        ctx.save_for_backward(x, weight, rstd)
        ctx.mark_non_differentiable(rstd)
        ctx.set_materialize_grads(False)
        return output, rstd

    @staticmethod
    def backward(ctx: Any, grad: Tensor | None, unused: Tensor | None) -> tuple[Tensor | None, Tensor | None, None]:
        if grad is None:
            return None, None, None
        x, weight, rstd = ctx.saved_tensors
        dx, dw = _native_backward(grad, x, rstd, weight, ctx.needs_input_grad[0], ctx.needs_input_grad[1])
        return dx, dw, None


@triton.jit
def _stats_kernel(x, inv, H: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    h = tl.arange(0, BLOCK)
    value = tl.load(x + row * H + h, h < H, 0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(value * value, 0) / H + EPS)
    tl.store(inv + row, rstd)


@triton.jit
def _apply_kernel(x, weight, inv, out, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    h = tl.arange(0, BLOCK)
    value = tl.load(x + row * H + h, h < H, 0).to(tl.float32)
    gamma = tl.load(weight + h, h < H, 0).to(tl.float32)
    rstd = tl.load(inv + row)
    tl.store(out + row * H + h, (value * rstd) * gamma, h < H)


@torch.library.custom_op("xtuner::mudd_rms_statistics", mutates_args=())
def _statistics(x: Tensor, eps: float) -> Tensor:
    if not x.is_cuda:
        return torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    h = x.shape[-1]
    output = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    _stats_kernel[(x.numel() // h,)](x.contiguous(), output, h, eps, triton.next_power_of_2(h), enable_fp_fusion=False)
    return output


@_statistics.register_fake
def _statistics_fake(x: Tensor, eps: float) -> Tensor:
    return torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)


@torch.library.custom_op("xtuner::mudd_rms_apply_statistics", mutates_args=())
def _apply(x: Tensor, weight: Tensor, rstd: Tensor) -> Tensor:
    if not x.is_cuda:
        return ((x.float() * rstd) * weight.float()).to(x.dtype)
    h = x.shape[-1]
    output = torch.empty_like(x, memory_format=torch.contiguous_format)
    _apply_kernel[(x.numel() // h,)](
        x.contiguous(), weight, rstd, output, h, triton.next_power_of_2(h), enable_fp_fusion=False
    )
    return output


@_apply.register_fake
def _apply_fake(x: Tensor, weight: Tensor, rstd: Tensor) -> Tensor:
    return torch.empty_like(x, memory_format=torch.contiguous_format)


class _CachedRMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Tensor, weight: Tensor, rstd: Tensor) -> Tensor:
        ctx.save_for_backward(x, weight, rstd)
        return _apply(x, weight, rstd)

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        x, weight, rstd = ctx.saved_tensors
        # This is the FULL RMS derivative, including x -> rstd. The cached scalar
        # is detached deliberately: propagating into it again would double-count.
        dx, dw = _native_backward(grad, x, rstd, weight, ctx.needs_input_grad[0], ctx.needs_input_grad[1])
        return dx, dw, None
