# Copyright (c) OpenMMLab. All rights reserved.
"""Modified from NVIDIA NeMo AutoModel ``deepseek_v41/quantization.py``,
Apache-2.0.

Straight-through quantize/dequantize of the DeepSeek-V4.1 KV and indexer caches.

The released DeepSeek-V4.1-Flash keeps quantize/dequantize boundaries in every forward: the sliding-window KV is FP8
E4M3 with power-of-two block scales, indexer queries and keys are MXFP4, and the shared main KV is NVFP4. Training runs
the same rounding (quantization-aware training) and passes the activation gradient through unchanged.

CUDA tensors run a single-pass register Triton kernel that matches the reference rounding bit for bit (including
``-0.0``, NaN, and odd channel widths): the FP8 scale is built with integer exponent arithmetic and an explicit NaN
guard, and the E2M1 magnitudes round through seven thresholds with tie-to-even plus an explicit sign bit instead of a
lookup table. Non-CUDA tensors keep the PyTorch implementation (used by CPU tests).
"""

from typing import Literal

import torch
from torch import Tensor
from torch.autograd.function import FunctionCtx
from torch.nn import functional as F


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - triton is present on the V4 GPU path
    _HAS_TRITON = False


CacheQuantFormat = Literal["fp8", "mxfp4", "nvfp4"]

_FORMAT_IDS: dict[str, int] = {"fp8": 0, "mxfp4": 1, "nvfp4": 2}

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
        if values.numel() == 0:
            return torch.empty_like(values, memory_format=torch.contiguous_format)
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


if _HAS_TRITON:

    @triton.jit
    def _e4m3_round_f32(x):
        """Round a float32 value to the nearest E4M3FN value (RN-even) and
        return it in float32.

        Values arrive after the reference clamp/saturate step; NaNs pass through. The
        normal range rounds the 23-bit mantissa to 3 bits with RN-even bit arithmetic,
        the subnormal range rounds to multiples of ``2^-9``, and the sign bit is
        restored explicitly so ``-0.0`` stays negative.
        """
        nan = x != x
        sign_mask = x.to(tl.int32, bitcast=True) & -2147483648
        mag = tl.abs(x)
        bits = mag.to(tl.int32, bitcast=True)
        # Normal range (>= 2^-6): drop the lower 20 mantissa bits with RN-even.
        normal_bits = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -1048576
        normal_val = normal_bits.to(tl.float32, bitcast=True)
        # Subnormal range: nearest multiple of 2^-9, ties to the even multiple.
        scaled = mag * 512.0  # 2^9
        floor_v = tl.floor(scaled)
        frac = scaled - floor_v
        odd = (floor_v.to(tl.int32) & 1) != 0
        round_up = (frac > 0.5) | ((frac == 0.5) & odd)
        sub_val = (floor_v + tl.where(round_up, 1.0, 0.0)) * 0.001953125  # 2^-9
        val = tl.where(mag >= 0.015625, normal_val, sub_val)  # 2^-6
        # Saturate at the largest finite E4M3FN value in case rounding carried past it.
        val = tl.where(val > 448.0, 448.0, val)
        signed = (val.to(tl.int32, bitcast=True) | sign_mask).to(tl.float32, bitcast=True)
        return tl.where(nan, x, signed)

    @triton.jit
    def _quantize_cache_kernel(
        x_ptr,
        out_ptr,
        channels,
        block_size: tl.constexpr,
        BLOCK: tl.constexpr,
        FMT: tl.constexpr,
    ):
        row = tl.program_id(0)
        blk = tl.program_id(1)
        lane = tl.arange(0, BLOCK)
        col = blk * block_size + lane
        mask = (lane < block_size) & (col < channels)
        base = row.to(tl.int64) * channels + col
        x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        # NaN-propagating block maximum (tl.max ignores NaN on hardware).
        abs_x = tl.abs(x)
        nan_mask = x != x
        has_nan = tl.sum(nan_mask.to(tl.int32), axis=0) > 0
        nan_sum = tl.sum(tl.where(nan_mask, abs_x, 0.0), axis=0)
        maximum = tl.where(has_nan, nan_sum, tl.max(abs_x, axis=0))
        if FMT == 0:
            # fp8 e4m3fn with a power-of-two block scale.
            m = tl.where(maximum < 1e-4, 1e-4, maximum)
            v = m * (1.0 / 448.0)
            bits = v.to(tl.int32, bitcast=True)
            exponent = (bits >> 23) & 255
            increment = (bits & ((1 << 23) - 1)) != 0
            exp_sum = tl.minimum(exponent + increment.to(tl.int32), 255)
            ceiling = (exp_sum << 23).to(tl.float32, bitcast=True)
            scale = tl.where(v != v, v, ceiling)
            q = tl.div_rn(x, scale)
            q = tl.where(q < -448.0, -448.0, q)
            q = tl.where(q > 448.0, 448.0, q)
            rounded = _e4m3_round_f32(q)
        else:
            if FMT == 2:
                # nvfp4: E4M3FN scale clamped to [6*2^-9, 6*448] and divided by 6.
                mc = tl.where(maximum < 0.01171875, 0.01171875, maximum)  # 6 * 2^-9
                mc = tl.where(mc > 2688.0, 2688.0, mc)  # 6 * 448
                scale = _e4m3_round_f32(tl.div_rn(mc, 6.0))
                normalized = tl.div_rn(x, scale)
            else:
                # mxfp4: power-of-two scale (exp_sum in [1, 253] for finite inputs, 255 for inf).
                min_mxfp4_max = 6.0 * 1.1754943508222875e-38  # 6 * 2^-126
                mc = tl.where(maximum < min_mxfp4_max, min_mxfp4_max, maximum)
                v = mc * (1.0 / 6.0)
                bits = v.to(tl.int32, bitcast=True)
                exponent = (bits >> 23) & 255
                increment = (bits & ((1 << 23) - 1)) != 0
                exp_sum = tl.minimum(exponent + increment.to(tl.int32), 255)
                ceiling = (exp_sum << 23).to(tl.float32, bitcast=True)
                scale = tl.where(v != v, v, ceiling)
                # Multiply by the exact power-of-two reciprocal 2^(127 - exp_sum) instead of
                # tl.div_rn (which emits div.rn.ftz.f32 and flushes subnormal blocks to zero).
                inv_scale = tl.where(
                    v != v,
                    v,
                    tl.where(exp_sum == 255, 0.0, ((254 - exp_sum) << 23).to(tl.float32, bitcast=True)),
                )
                normalized = x * inv_scale
            normalized = tl.where(normalized < -6.0, -6.0, normalized)
            normalized = tl.where(normalized > 6.0, 6.0, normalized)
            # Round the magnitude through the seven E2M1 midpoints with tie-to-even; `lower`
            # counts the midpoints strictly below the magnitude, matching torch.bucketize.
            mag = tl.abs(normalized)
            lower = (
                (mag > 0.25).to(tl.int32)
                + (mag > 0.75).to(tl.int32)
                + (mag > 1.25).to(tl.int32)
                + (mag > 1.75).to(tl.int32)
                + (mag > 2.5).to(tl.int32)
                + (mag > 3.5).to(tl.int32)
                + (mag > 5.0).to(tl.int32)
            )
            # Exact odd-index midpoints (0.75, 1.75, 3.5) round up to the next even level.
            tie = (mag == 0.75) | (mag == 1.75) | (mag == 3.5)
            # Match torch.bucketize(NaN, midpoints) == 7 (e.g. inf-only block -> +inf).
            selected = tl.where(mag != mag, 7, lower + tie.to(tl.int32))
            # Decode the E2M1 magnitude code (0..7) directly: subnormal half, or 1.mant * 2^(exp-1).
            is_sub = selected < 2
            sub_val = selected.to(tl.float32) * 0.5
            exp = ((selected >> 1) & 3) - 1
            mant = selected & 1
            power = tl.where(exp == 0, 1.0, tl.where(exp == 1, 2.0, 4.0))
            norm_val = (1.0 + mant.to(tl.float32) * 0.5) * power
            level = tl.where(is_sub, sub_val, norm_val)
            sign_mask = normalized.to(tl.int32, bitcast=True) & -2147483648
            rounded = (level.to(tl.int32, bitcast=True) | sign_mask).to(tl.float32, bitcast=True)
        res = rounded * scale
        tl.store(out_ptr + base, res.to(out_ptr.dtype.element_ty), mask=mask)

    def _quantize_cache_launch(values: Tensor, block_size: int, format_id: int) -> Tensor:
        """Run the single-pass Triton quantize/dequantize kernel on a CUDA
        tensor."""
        if values.numel() == 0:
            return torch.empty_like(values, memory_format=torch.contiguous_format)
        channels = values.shape[-1]
        blocks_per_row = (channels + block_size - 1) // block_size
        flat = values.contiguous().reshape(-1, channels)
        out = torch.empty_like(flat)
        block = triton.next_power_of_2(block_size)
        _quantize_cache_kernel[(flat.shape[0], blocks_per_row)](
            flat,
            out,
            channels,
            block_size=block_size,
            BLOCK=block,
            FMT=format_id,
            num_warps=1 if block <= 32 else 4,
        )
        return out.reshape(values.shape)

    @torch.library.custom_op("xtuner::quantize_cache_cuda", mutates_args=(), device_types="cuda")
    def _quantize_cache_cuda(values: Tensor, block_size: int, format_id: int) -> Tensor:
        return _quantize_cache_launch(values, block_size, format_id)

    @_quantize_cache_cuda.register_fake
    def _(values: Tensor, block_size: int, format_id: int) -> Tensor:
        return torch.empty_like(values, memory_format=torch.contiguous_format)

    def _setup_quantize_cache_context(ctx, inputs, output) -> None:
        del inputs, output

    def _quantize_cache_backward(ctx, gradient: Tensor):
        del ctx
        return gradient, None, None

    _quantize_cache_cuda.register_autograd(_quantize_cache_backward, setup_context=_setup_quantize_cache_context)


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
    if values.is_cuda and _HAS_TRITON:
        if not values.is_contiguous():
            values = values.contiguous()
        return _quantize_cache_cuda(values, block_size, _FORMAT_IDS[format])
    return _CacheQuantization.apply(values, block_size, format)
