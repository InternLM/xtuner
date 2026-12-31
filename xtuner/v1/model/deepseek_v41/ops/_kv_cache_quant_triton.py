# Copyright (c) OpenMMLab. All rights reserved.
"""Private Triton leaf for single-pass 0-bit KV cache quantize/dequantize."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch import Tensor


@triton.jit
def _e4m3_round_f32(x):
    """Round a float32 value to the nearest E4M3FN value (RN-even) and return
    it in float32.

    Values arrive after the reference clamp/saturate step; NaNs pass through. The normal range rounds
    the 23-bit mantissa to 3 bits with RN-even bit arithmetic, the subnormal range rounds to multiples of
    ``2^-9``, and the sign bit is restored explicitly so ``-0.0`` stays negative.
    """
    nan = x != x
    sign_mask = x.to(tl.int32, bitcast=True) & -2147483648
    mag = tl.abs(x)
    bits = mag.to(tl.int32, bitcast=True)
    normal_bits = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -1048576
    normal_val = normal_bits.to(tl.float32, bitcast=True)
    scaled = mag * 512.0  # 2^9
    floor_v = tl.floor(scaled)
    frac = scaled - floor_v
    odd = (floor_v.to(tl.int32) & 1) != 0
    round_up = (frac > 0.5) | ((frac == 0.5) & odd)
    sub_val = (floor_v + tl.where(round_up, 1.0, 0.0)) * 0.001953125  # 2^-9
    val = tl.where(mag >= 0.015625, normal_val, sub_val)  # 2^-6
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
    # tl.max on hardware ignores NaNs, so detect NaNs explicitly and propagate them to the whole block.
    abs_x = tl.abs(x)
    nan_mask = x != x
    has_nan = tl.sum(nan_mask.to(tl.int32), axis=0) > 0
    nan_sum = tl.sum(tl.where(nan_mask, abs_x, 0.0), axis=0)
    maximum = tl.where(has_nan, nan_sum, tl.max(abs_x, axis=0))
    if FMT == 0:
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
            # Multiply by the exact power-of-two reciprocal 2^(127 - exp_sum) instead of tl.div_rn
            # (which emits div.rn.ftz.f32 and flushes subnormal blocks to zero).
            inv_scale = tl.where(
                v != v,
                v,
                tl.where(exp_sum == 255, 0.0, ((254 - exp_sum) << 23).to(tl.float32, bitcast=True)),
            )
            normalized = x * inv_scale
        normalized = tl.where(normalized < -6.0, -6.0, normalized)
        normalized = tl.where(normalized > 6.0, 6.0, normalized)
        # Round magnitude through the seven E2M1 midpoints with tie-to-even; `lower` counts the
        # midpoints strictly below the magnitude, matching torch.bucketize.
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
        tie = (mag == 0.75) | (mag == 1.75) | (mag == 3.5)
        # Match torch.bucketize(NaN, midpoints) == 7 (e.g. inf-only block -> +/-inf).
        selected = tl.where(mag != mag, 7, lower + tie.to(tl.int32))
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
