# Copyright (c) OpenMMLab. All rights reserved.
"""Straight-through KV cache quantization of DeepSeek-V4.1, against hand-
written rounding."""

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import xtuner
from xtuner.v1.ops.kv_cache_quant import _CacheQuantization, quantize_cache


FP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _power_of_two_ceiling(value: float) -> float:
    """Smallest power of two that is not below ``value``, via ``frexp``."""
    mantissa, exponent = math.frexp(value)
    below = math.ldexp(1.0, exponent - 1)
    return below if value == below else math.ldexp(1.0, exponent)


def _blocks(values: torch.Tensor, block_size: int) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Zero-pad the channel axis to whole blocks and return ``[blocks,
    block_size]``."""
    padded = torch.nn.functional.pad(values.clone(), (0, -values.shape[-1] % block_size))
    return padded.reshape(-1, block_size), tuple(padded.shape)


def _naive_fp8(values: torch.Tensor, block_size: int) -> torch.Tensor:
    blocks, shape = _blocks(values, block_size)
    out = torch.empty_like(blocks)
    for row in range(blocks.shape[0]):
        block = blocks[row]
        amax = block.abs().max().item()
        scale = _power_of_two_ceiling(max(amax, 1e-4) / 448)
        out[row] = (block / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * scale
    return out.view(shape)[..., : values.shape[-1]]


def _naive_fp4(values: torch.Tensor, block_size: int, fmt: str) -> torch.Tensor:
    blocks, shape = _blocks(values, block_size)
    out = torch.empty_like(blocks)
    for row in range(blocks.shape[0]):
        block = blocks[row]
        amax = block.abs().max().item()
        if fmt == "nvfp4":
            scale = torch.tensor(min(max(amax, 6 * 2**-9), 6 * 448) / 6).to(torch.float8_e4m3fn).float().item()
        else:
            scale = _power_of_two_ceiling(max(amax, 6 * 2**-126) / 6)
        for offset, value in enumerate(block.tolist()):
            normalized = min(max(value / scale, -6.0), 6.0)
            distances = [abs(abs(normalized) - level) for level in FP4_LEVELS]
            closest = min(distances)
            nearest = [i for i, distance in enumerate(distances) if distance == closest]
            if len(nearest) > 1:
                # A value exactly between two levels goes to the even-indexed one.
                nearest = [i for i in nearest if i % 2 == 0]
            out[row][offset] = math.copysign(FP4_LEVELS[nearest[0]], normalized) * scale
    return out.view(shape)[..., : values.shape[-1]]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fp8_matches_naive_block_rounding(seed):
    torch.manual_seed(seed)
    values = torch.randn(4, 70) * torch.logspace(-6, 3, 70)
    quantized = quantize_cache(values, format="fp8", block_size=32)
    assert torch.equal(quantized, _naive_fp8(values, 32))


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fp4_matches_naive_level_rounding(fmt, seed):
    torch.manual_seed(seed)
    values = torch.randn(3, 50) * torch.logspace(-4, 2, 50)
    quantized = quantize_cache(values, format=fmt, block_size=16)
    assert torch.equal(quantized, _naive_fp4(values, 16, fmt))


def test_fp4_midpoints_round_to_even_levels():
    # A block of 16 channels whose largest magnitude is 6: the NVFP4 scale is exactly 1.
    magnitudes = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 6.0)
    values = torch.tensor([magnitudes])
    quantized = quantize_cache(values, format="nvfp4", block_size=16)
    expected = torch.tensor([[0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0, 6.0, 6.0]])
    assert torch.equal(quantized, expected)


def test_mxfp4_scale_is_a_power_of_two():
    # Largest magnitude 5: 5 / 6 rounds up to the power of two 1, so nothing clips.
    values = torch.tensor([[5.0] + [0.1] * 31])
    quantized = quantize_cache(values, format="mxfp4", block_size=32)
    assert quantized[0, 0].item() == 4.0  # nearest level to 5.0 / 1 is 4 or 6; 5.0 is their midpoint -> 4.0


def test_partial_block_is_padded_and_restored():
    torch.manual_seed(3)
    values = torch.randn(2, 2, 8)
    quantized = quantize_cache(values, format="fp8", block_size=32)
    assert quantized.shape == values.shape
    assert torch.equal(quantized, _naive_fp8(values, 32))


def test_gradient_passes_through_unchanged():
    values = torch.randn(5, 64, requires_grad=True)
    gradient = torch.randn(5, 64)
    quantize_cache(values, format="mxfp4", block_size=32).backward(gradient)
    assert torch.equal(values.grad, gradient)


def test_rejects_unknown_format_and_non_positive_block():
    values = torch.randn(1, 8)
    with pytest.raises(ValueError):
        quantize_cache(values, format="int8", block_size=32)
    with pytest.raises(ValueError):
        quantize_cache(values, format="fp8", block_size=0)


class TestOverflowAndNaN:
    """溢出的块和发散的块：输出要么有限，要么把 NaN 留下来，不能悄悄变成零。"""

    def test_nvfp4_stays_finite_beyond_the_largest_scale(self):
        # 一个通道 3000，超出 float8_e4m3fn 能表示的最大缩放（6 × 448 = 2688）：缩放封顶在 448，整块仍然有限。
        values = torch.tensor([[3000.0] + [1.0] * 15])
        quantized = quantize_cache(values, format="nvfp4", block_size=16)
        assert torch.isfinite(quantized).all()

    @pytest.mark.parametrize("fmt, block_size", [("fp8", 32), ("mxfp4", 32), ("nvfp4", 16)])
    def test_a_diverged_block_stays_nan(self, fmt, block_size):
        # 块里有一个 NaN：整块都是 NaN，别的块不受影响。
        values = torch.ones(2, block_size)
        values[1, 0] = float("nan")
        quantized = quantize_cache(values, format=fmt, block_size=block_size)
        assert torch.isnan(quantized[1]).all()
        assert torch.isfinite(quantized[0]).all()


def _bitwise_equal_or_both_nan(left: torch.Tensor, right: torch.Tensor) -> bool:
    both_nan = torch.isnan(left) & torch.isnan(right)
    int_dtype = torch.int16 if left.element_size() == 2 else torch.int32
    same_bits = left.view(int_dtype) == right.view(int_dtype)
    return bool((both_nan | same_bits).all().item())


def _special_inputs(device: str, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(20261228)
    base = (torch.randn((16, 320), generator=gen, dtype=torch.float32) * 3.5).to(dtype)
    specials = torch.tensor(
        [
            0.0,
            -0.0,
            0.25,
            -0.25,
            0.75,
            -0.75,
            1.25,
            -1.25,
            1.75,
            -1.75,
            2.5,
            -2.5,
            3.5,
            -3.5,
            5.0,
            -5.0,
            6.0,
            -6.0,
            448.0,
            -448.0,
            1e-8,
            -1e-8,
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
        dtype=torch.float32,
    ).to(dtype)
    base[0, : specials.numel()] = specials  # NaN + Inf block
    base[1, :22] = specials[:22]  # finite specials: +/-0.0, midpoints, +/-448, tiny magnitudes
    # Inf-only blocks without NaN (distinct from the NaN+Inf block above).
    base[2, :32] = 1.0
    base[2, 0] = float("inf")
    base[2, 1] = float("-inf")
    base[2, 32:64] = -1.0
    base[2, 32] = float("-inf")
    # All-subnormal block (< 2^-126) covering mxfp4 FTZ sensitivity.
    subnormals = torch.tensor([5.8774718e-39, -5.8774718e-39] + [1e-39 * (i + 1) for i in range(30)], dtype=torch.float32)
    base[3, :32] = subnormals.to(dtype)
    base = base.to(device)
    return base, base[:4, :100]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_quantize_cache_cuda_zero_bit_and_ste_grad(dtype: torch.dtype):
    base, odd = _special_inputs("cuda", dtype)
    int_dtype = torch.int16 if dtype == torch.bfloat16 else torch.int32
    for tensor, fmt, block_size in (
        (base, "fp8", 32),
        (base, "mxfp4", 32),
        (base, "nvfp4", 16),
        (odd, "fp8", 32),
        (odd, "mxfp4", 32),
        (odd, "nvfp4", 16),
    ):
        ref = _CacheQuantization.apply(tensor.detach().clone(), block_size, fmt)
        inp = tensor.detach().clone().requires_grad_(True)
        got = quantize_cache(inp, format=fmt, block_size=block_size)
        assert _bitwise_equal_or_both_nan(ref, got), (fmt, block_size, dtype)
        upstream = torch.randn_like(got)
        got.backward(upstream)
        assert inp.grad is not None and torch.equal(inp.grad.view(int_dtype), upstream.view(int_dtype))


def test_quantize_cache_triton_kernel_zero_bit_on_cpu_interpreter():
    """Run the CUDA-path Triton kernel through Triton's CPU interpreter."""
    import triton  # noqa: F401

    from xtuner.v1.ops import kv_cache_quant

    if not getattr(kv_cache_quant, "_HAS_TRITON", False) or not hasattr(kv_cache_quant, "_quantize_cache_launch"):
        pytest.skip("triton quantize kernel is unavailable")
    repo_root = Path(xtuner.__file__).resolve().parent.parent
    script = """
import torch
from xtuner.v1.ops.kv_cache_quant import _CacheQuantization, _quantize_cache_launch

specials = torch.tensor([0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5,
                         3.5, -3.5, 5.0, -5.0, 6.0, -6.0, 448.0, -448.0, 1e-8, -1e-8,
                         float("nan"), float("inf"), float("-inf")], dtype=torch.float32).to(torch.bfloat16)
gen = torch.Generator().manual_seed(7)
base = (torch.randn((3, 64), generator=gen) * 3.5).to(torch.bfloat16)
base[0, :specials.numel()] = specials
base[1, :22] = specials[:22]
base[2, :32] = 1.0
base[2, 0] = float("inf")
base[2, 1] = float("-inf")
odd = base[:3, :20]
for tensor, fmt_id, fmt, block in (
    (base, 0, "fp8", 32),
    (base, 1, "mxfp4", 32),
    (base, 2, "nvfp4", 16),
    (odd, 0, "fp8", 32),
    (odd, 1, "mxfp4", 32),
    (odd, 2, "nvfp4", 16),
):
    ref_out = _CacheQuantization.apply(tensor.clone(), block, fmt)
    got = _quantize_cache_launch(tensor.clone(), block, fmt_id)
    both_nan = torch.isnan(ref_out) & torch.isnan(got)
    same = (ref_out.view(torch.int16) == got.view(torch.int16)) | both_nan
    assert bool(same.all()), (fmt, block)
# Subnormal mxfp4 block (< 2^-126): test in fp32 because Triton 3.5's CPU interpreter flushes
# bf16 subnormals on store (CUDA hardware cvt.rn.bf16.f32 preserves them; covered by the CUDA test).
subnormals = torch.tensor(
    [[5.8774718e-39, -5.8774718e-39] + [1e-39 * (i + 1) for i in range(30)]], dtype=torch.float32
)
ref_sub = _CacheQuantization.apply(subnormals.clone(), 32, "mxfp4")
got_sub = _quantize_cache_launch(subnormals.clone(), 32, 1)
assert torch.equal(ref_sub.view(torch.int32), got_sub.view(torch.int32))
print("OK")
"""
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_quantize_cache_cuda_torch_compile_fullgraph():
    """Compiled fullgraph forward and STE backward work through the custom_op."""
    compiled = torch.compile(lambda x: quantize_cache(x, format="mxfp4", block_size=32), fullgraph=True)
    x = torch.randn((4, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = compiled(x)
    ref = _CacheQuantization.apply(x.detach(), 32, "mxfp4")
    assert _bitwise_equal_or_both_nan(ref, out)
    upstream = torch.randn_like(out)
    out.backward(upstream)
    assert x.grad is not None and torch.equal(x.grad.view(torch.int16), upstream.view(torch.int16))


@pytest.mark.parametrize("shape", [(1, 0, 32), (2, 0), (0, 0)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("fmt, block_size", [("fp8", 32), ("mxfp4", 32), ("nvfp4", 16)])
def test_empty_tensors_preserve_shape_dtype_and_ste_gradient(shape, dtype, fmt, block_size):
    """Zero-element inputs (0 tokens or 0 channels) early-return without
    RuntimeError and keep STE autograd."""
    from xtuner.v1.ops import kv_cache_quant

    values = torch.empty(shape, dtype=dtype, requires_grad=True)
    out = quantize_cache(values, format=fmt, block_size=block_size)
    assert out.shape == shape and out.dtype == dtype and out.is_contiguous()
    assert out.grad_fn is not None
    upstream = torch.empty_like(out)
    out.backward(upstream)
    assert values.grad is not None and values.grad.shape == shape and values.grad.dtype == dtype

    if getattr(kv_cache_quant, "_HAS_TRITON", False) and hasattr(kv_cache_quant, "_quantize_cache_launch"):
        launched = kv_cache_quant._quantize_cache_launch(values.detach(), block_size, kv_cache_quant._FORMAT_IDS[fmt])
        assert launched.shape == shape and launched.dtype == dtype and launched.is_contiguous()


def test_quantize_cache_cuda_fake_returns_contiguous_strides():
    """register_fake matches _quantize_cache_launch by always reporting
    contiguous strides."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from xtuner.v1.ops import kv_cache_quant

    if not getattr(kv_cache_quant, "_HAS_TRITON", False) or not hasattr(kv_cache_quant, "_quantize_cache_cuda"):
        pytest.skip("triton quantize custom_op is unavailable")

    with FakeTensorMode():
        non_contig = torch.empty((4, 32), dtype=torch.bfloat16, device="cuda").transpose(0, 1)
        assert not non_contig.is_contiguous()
        fake_out = kv_cache_quant._quantize_cache_cuda(non_contig, 32, 0)
        assert fake_out.shape == non_contig.shape
        assert fake_out.dtype == non_contig.dtype
        assert fake_out.is_contiguous()
        assert fake_out.stride() == (4, 1)

        empty_non_contig = torch.empty((0, 4, 16), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
        fake_empty = kv_cache_quant._quantize_cache_cuda(empty_non_contig, 16, 2)
        assert fake_empty.shape == empty_non_contig.shape
        assert fake_empty.is_contiguous()
