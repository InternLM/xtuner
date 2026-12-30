# Copyright (c) OpenMMLab. All rights reserved.
"""Modified from NVIDIA NeMo AutoModel ``deepseek_v41/quantization.py``,
Apache-2.0.

Straight-through quantize/dequantize of the DeepSeek-V4.1 KV and indexer caches.

The released DeepSeek-V4.1-Flash keeps quantize/dequantize boundaries in every forward: the sliding-window KV is FP8
E4M3 with power-of-two block scales, indexer queries and keys are MXFP4, and the shared main KV is NVFP4. Training runs
the same rounding (quantization-aware training) and passes the activation gradient through unchanged.
"""

from typing import Any, ClassVar, Literal

import torch
from torch.autograd.function import FunctionCtx
from torch.nn import functional as F

from xtuner.v1.ops.base import OpBackend


CacheQuantFormat = Literal["fp8", "mxfp4", "nvfp4"]

# E2M1 magnitude levels and the midpoints between them. A value exactly on a midpoint rounds to
# the even-indexed level.
_FP4_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_FP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _power_of_two_ceiling(value: torch.Tensor) -> torch.Tensor:
    bits = value.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 255
    increment = (bits & ((1 << 23) - 1)) != 0
    ceiling = ((exponent + increment.to(torch.int32)) << 23).view(torch.float32)
    # A NaN has the exponent 255: the carry of the shift lands in the sign bit, which would make the scale
    # -0.0 and with it every value of a diverged block 0.0.
    return torch.where(torch.isnan(value), value, ceiling)


def _round_groups(grouped: torch.Tensor, maximum: torch.Tensor, format: CacheQuantFormat) -> torch.Tensor:
    """Round one block of channel groups in ``float32``."""
    if format == "fp8":
        scale = _power_of_two_ceiling(maximum.clamp_min(1e-4) * (1 / 448))
        rounded = (grouped / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    else:
        if format == "nvfp4":
            # float8_e4m3fn has no infinity: a scale past 448 would be NaN for the whole block.
            scale = (maximum.clamp(6 * 2**-9, 6 * 448) / 6).to(torch.float8_e4m3fn).float()
        else:
            scale = _power_of_two_ceiling(maximum.clamp_min(6 * 2**-126) * (1 / 6))
        normalized = (grouped / scale).clamp(-6, 6)
        magnitude = normalized.abs()
        midpoints = torch.tensor(_FP4_MIDPOINTS, dtype=torch.float32, device=grouped.device)
        levels = torch.tensor(_FP4_LEVELS, dtype=torch.float32, device=grouped.device)
        lower = torch.bucketize(magnitude, midpoints)
        tie = magnitude == midpoints[lower.clamp_max(6)]
        selected = lower + (tie & (lower % 2 == 1)).to(lower.dtype)
        rounded = torch.copysign(levels[selected], normalized)
    return (rounded * scale).flatten(-2)


class _CacheQuantization(torch.autograd.Function):
    """Quantize cache values in the forward and pass the activation gradient
    through."""

    @staticmethod
    def forward(ctx: FunctionCtx, values: torch.Tensor, block_size: int, format: str) -> torch.Tensor:
        channels = values.shape[-1]
        padding = -channels % block_size
        if padding:
            # Scaled-down configurations only; the released shapes are multiples of the block size.
            values = F.pad(values, (0, padding))
        grouped = values.float().unflatten(-1, (-1, block_size))
        maximum = grouped.abs().amax(-1, keepdim=True)
        rounded = _round_groups(grouped, maximum, format)  # type: ignore[arg-type]
        return rounded[..., :channels].to(values.dtype)

    @staticmethod
    def backward(ctx: FunctionCtx, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        return gradient, None, None


def quantize_cache(values: torch.Tensor, *, format: CacheQuantFormat, block_size: int) -> torch.Tensor:
    """Apply the released model's quantize/dequantize cache representation.

    Args:
        values (torch.Tensor): Tensor of shape ``[..., channels]``. A final partial block is
            zero-padded internally for scaled-down configurations.
        format (Literal["fp8", "mxfp4", "nvfp4"]): ``"fp8"`` for the sliding-window KV,
            ``"mxfp4"`` for the indexer queries and keys, ``"nvfp4"`` for the shared main KV.
        block_size (int): Channels per scale: 32 for the window KV and the indexer, 16 for the
            main KV.

    Returns:
        torch.Tensor: Tensor of shape ``[..., channels]`` in the dtype of ``values``, with a
        straight-through gradient.
    """
    if format not in ("fp8", "mxfp4", "nvfp4") or block_size <= 0:
        raise ValueError("Cache quantization requires fp8/mxfp4/nvfp4 and a positive block_size")
    return _CacheQuantization.apply(values, block_size, format)


class _Fp8Ue8m0Quantization(torch.autograd.Function):
    """FP8 E4M3 + UE8M0 block quantization matching LMDeploy ``quant_fp8`` /
    ``fill_compressed_kv``."""

    @staticmethod
    def forward(
        ctx: FunctionCtx, values: torch.Tensor, block_size: int, scale_inv_min: float, amax_min: float
    ) -> torch.Tensor:
        if values.numel() == 0:
            return values
        channels = values.shape[-1]
        padding = -channels % block_size
        work = F.pad(values, (0, padding)) if padding else values
        grouped = work.float().unflatten(-1, (-1, block_size))
        amax = grouped.abs().amax(-1, keepdim=True)
        if amax_min > 0.0:
            amax = amax.clamp_min(amax_min)
        raw_scale = amax * (1.0 / 448.0)
        if scale_inv_min > 0.0:
            raw_scale = raw_scale.clamp_min(scale_inv_min)
        scale = _power_of_two_ceiling(raw_scale).clamp(2.0**-126, 2.0**127)
        rounded = ((grouped / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale).flatten(-2)
        return rounded[..., :channels].to(values.dtype)

    @staticmethod
    def backward(ctx: FunctionCtx, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        return gradient, None, None, None


def quantize_fp8_ue8m0(
    values: torch.Tensor,
    *,
    block_size: int = 128,
    scale_inv_min: float = 0.0,
    amax_min: float = 1e-6,
) -> torch.Tensor:
    """Straight-through FP8 E4M3 + UE8M0 quantization matching LMDeploy runtime
    kernels."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    return _Fp8Ue8m0Quantization.apply(values, block_size, scale_inv_min, amax_min)


class _Fp8PerBlockQuantization(torch.autograd.Function):
    """FP8 E4M3 per-block quantization with exact FP32 scale (``amax / 448.0``,
    ``round_scale=False``).

    Matches ``DeepEP.low_latency_dispatch(use_fp8=True, round_scale=False)`` and
    LMDeploy ``quant_fp8(..., scale_fmt=None)``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        values: torch.Tensor,
        block_size: int,
        amax_min: float,
        out_dtype: torch.dtype | None,
    ) -> torch.Tensor:
        ctx.in_dtype = values.dtype
        target_dtype = values.dtype if out_dtype is None else out_dtype
        if values.numel() == 0:
            return values.to(target_dtype)
        channels = values.shape[-1]
        padding = -channels % block_size
        work = F.pad(values, (0, padding)) if padding else values
        grouped = work.float().unflatten(-1, (-1, block_size))
        amax = grouped.abs().amax(-1, keepdim=True)
        if amax_min > 0.0:
            amax = amax.clamp_min(amax_min)
        scale = amax * (1.0 / 448.0)
        rscale = 448.0 / amax
        rounded = ((grouped * rscale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale).flatten(-2)
        return rounded[..., :channels].to(target_dtype)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        return gradient.to(ctx.in_dtype), None, None, None


def quantize_fp8_per_block(
    values: torch.Tensor,
    *,
    block_size: int = 128,
    amax_min: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Straight-through FP8 E4M3 quantization with exact FP32 per-block scale
    (non-UE8M0)."""
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    return _Fp8PerBlockQuantization.apply(values, block_size, amax_min, out_dtype)


def quantize_flashmla_kv_cache(
    values: torch.Tensor,
    *,
    nope_dim: int = 448,
    tile_size: int = 64,
) -> torch.Tensor:
    """Straight-through 584B FlashMLA V4/V4.1 KV cache quantization (NoPE FP8 +
    RoPE BF16)."""
    if nope_dim <= 0 or nope_dim >= values.shape[-1]:
        return quantize_fp8_ue8m0(values, block_size=tile_size, scale_inv_min=1e-4, amax_min=0.0)
    nope_q = quantize_fp8_ue8m0(values[..., :nope_dim], block_size=tile_size, scale_inv_min=1e-4, amax_min=0.0)
    return torch.cat((nope_q, values[..., nope_dim:]), dim=-1)


class CacheQuantOp(OpBackend):
    """Static ``OpBackend`` entry point over :func:`quantize_cache`."""

    name = "kv_cache_quant"
    supports_fullgraph_compile: ClassVar[bool] = False
    is_non_differentiable_selection: ClassVar[bool] = False

    def __call__(
        self, values: torch.Tensor, *, format: CacheQuantFormat = "fp8", block_size: int = 32
    ) -> torch.Tensor:
        return quantize_cache(values, format=format, block_size=block_size)

    def is_available(self, device: str = "cuda") -> bool:
        return True

    def require_available(self, device: str = "cuda") -> None:
        return None

    def oracle_op(self) -> "CacheQuantOp":
        return self


KV_CACHE_QUANT = CacheQuantOp()
