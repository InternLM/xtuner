# Copyright (c) OpenMMLab. All rights reserved.
"""Straight-through KV cache quantization of DeepSeek-V4.1, against hand-
written rounding.

- TestOverflowAndNaN
  - test_nvfp4_stays_finite_beyond_the_largest_scale
  - test_a_diverged_block_stays_nan
- TestTritonCacheQuantBackend
  - test_static_resolver_and_backend_contract
  - test_triton_kernel_zero_bit_on_cpu_interpreter
  - test_empty_tensors_and_launch_guard
  - test_custom_op_register_fake_contiguous_strides
  - test_special_values_zero_bit_and_ste_on_cuda
  - test_live_hf_oracle_and_dtype_fallback
  - test_cuda_torch_compile_fullgraph
"""

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.model.deepseek_v41.ops import (
    KV_CACHE_QUANT,
    TRITON_CACHE_QUANT,
    CacheQuantFormat,
    quantize_cache,
    resolve_cache_quant_op,
)
from xtuner.v1.model.deepseek_v41.ops.kv_cache_quant import _CacheQuantization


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
    view_dtype = {2: torch.int16, 4: torch.int32, 8: torch.int64}[left.element_size()]
    same_bits = left.contiguous().view(view_dtype) == right.contiguous().view(view_dtype)
    return bool((both_nan | same_bits).all())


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
            3000.0,
            float("nan"),
            float("inf"),
            float("-inf"),
        ],
        dtype=torch.float32,
    ).to(dtype)
    base[0, : specials.numel()] = specials  # NaN + Inf block
    base[1, :23] = specials[:23]  # finite specials (0..22): +/-0.0, midpoints, +/-448, tiny magnitudes
    assert torch.isfinite(base[1, :32]).all()
    # Inf-only blocks without NaN.
    base[2, :32] = 1.0
    base[2, 0] = float("inf")
    base[2, 1] = float("-inf")
    base[2, 32:64] = -1.0
    base[2, 32] = float("-inf")
    # All-subnormal block (< 2^-126) covering mxfp4 FTZ sensitivity.
    subnormals = torch.tensor(
        [5.8774718e-39, -5.8774718e-39] + [1e-39 * (i + 1) for i in range(30)], dtype=torch.float32
    )
    base[3, :32] = subnormals.to(dtype)
    base = base.to(device)
    return base, base[:4, :100]


class TestTritonCacheQuantBackend:
    """Triton kv_cache_quant 私有叶子、custom_op 与公开门面透明分派行为测试。"""

    def test_static_resolver_and_backend_contract(self) -> None:
        # 验证 KV_CACHE_QUANT 保持纯 Torch oracle，静态 match 解析器与 XTUNER_HF_IMPL 开关按契约分派
        assert KV_CACHE_QUANT.oracle_op() is KV_CACHE_QUANT
        assert TRITON_CACHE_QUANT.oracle_op() is KV_CACHE_QUANT
        assert TRITON_CACHE_QUANT.is_available("cpu") is False
        assert resolve_cache_quant_op("torch", device="cuda") is KV_CACHE_QUANT
        assert resolve_cache_quant_op("auto", device="cpu") is KV_CACHE_QUANT
        with patch.object(TRITON_CACHE_QUANT, "is_available", return_value=True):
            assert resolve_cache_quant_op("auto", device="cuda") is TRITON_CACHE_QUANT
        with patch.object(TRITON_CACHE_QUANT, "is_available", return_value=False):
            assert resolve_cache_quant_op("auto", device="cuda") is KV_CACHE_QUANT

        from xtuner.v1.model.deepseek_v41.ops import _kv_cache_quant_triton  # noqa: F401

        assert resolve_cache_quant_op("triton", device="cuda") is TRITON_CACHE_QUANT
        assert resolve_cache_quant_op(TRITON_CACHE_QUANT, device="cuda") is TRITON_CACHE_QUANT
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            assert resolve_cache_quant_op("triton", device="cuda") is KV_CACHE_QUANT
            assert resolve_cache_quant_op("triton", device="cuda", respect_hf_oracle=False) is TRITON_CACHE_QUANT
            assert resolve_cache_quant_op(TRITON_CACHE_QUANT, device="cuda") is KV_CACHE_QUANT
        with pytest.raises(RuntimeError, match="requires cuda"):
            TRITON_CACHE_QUANT.require_available("cpu")

    def test_triton_kernel_zero_bit_on_cpu_interpreter(self) -> None:
        # 验证 TRITON_INTERPRET=1 隔离子进程内真实 Triton kernel 对 fp8/mxfp4/nvfp4 特殊值与空张量 0-bit 一致
        repo_root = Path(__file__).resolve().parents[3]
        script = r"""
import torch
from xtuner.v1.model.deepseek_v41.ops import KV_CACHE_QUANT
from xtuner.v1.model.deepseek_v41.ops._kv_cache_quant_triton import _quantize_cache_launch

def bit_eq(a, b):
    both_nan = torch.isnan(a) & torch.isnan(b)
    dt = torch.int16 if a.element_size() == 2 else torch.int32
    return bool((((a.contiguous().view(dt) == b.contiguous().view(dt))) | both_nan).all())

specials = torch.tensor(
    [0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5,
     3.5, -3.5, 5.0, -5.0, 6.0, -6.0, 448.0, -448.0, 1e-8, -1e-8, 3000.0,
     float("nan"), float("inf"), float("-inf")], dtype=torch.float32
).to(torch.bfloat16)
gen = torch.Generator().manual_seed(7)
base = (torch.randn((4, 64), generator=gen) * 3.5).to(torch.bfloat16)
base[0, :specials.numel()] = specials
base[1, :23] = specials[:23]
assert torch.isfinite(base[1, :32]).all()
base[2, :32] = 1.0
base[2, 0] = float("inf")
base[2, 1] = float("-inf")
base[2, 32:64] = -1.0
base[2, 32] = float("-inf")
odd = base[:3, :50]
assert odd.shape[-1] % 16 != 0 and odd.shape[-1] % 32 != 0
for tensor, fmt_id, fmt, block in (
    (base, 0, "fp8", 32),
    (base, 1, "mxfp4", 32),
    (base, 2, "nvfp4", 16),
    (odd, 0, "fp8", 32),
    (odd, 1, "mxfp4", 32),
    (odd, 2, "nvfp4", 16),
):
    ref = KV_CACHE_QUANT(tensor.clone(), format=fmt, block_size=block)
    got = _quantize_cache_launch(tensor.clone(), block, fmt_id)
    assert bit_eq(ref, got), (fmt, block)

subnormals = torch.tensor(
    [[5.8774718e-39, -5.8774718e-39] + [1e-39 * (i + 1) for i in range(30)]], dtype=torch.float32
)
ref_sub = KV_CACHE_QUANT(subnormals.clone(), format="mxfp4", block_size=32)
got_sub = _quantize_cache_launch(subnormals.clone(), 32, 1)
assert torch.equal(ref_sub.view(torch.int32), got_sub.view(torch.int32))

for shape in ((1, 0, 32), (2, 0), (0, 0)):
    e = torch.empty(shape, dtype=torch.bfloat16).transpose(0, 1)
    out = _quantize_cache_launch(e, 32, 1)
    assert out.shape == e.shape and out.is_contiguous() and out.dtype == e.dtype
print("KV_QUANT_INTERPRET_OK")
"""
        env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
        env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=300)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "KV_QUANT_INTERPRET_OK" in result.stdout

    def test_empty_tensors_and_launch_guard(self) -> None:
        # 验证 (1,0,32)/(2,0)/(0,0) 空张量（含非连续视图）保持 shape/dtype/contiguous stride 与 STE grad_fn
        from xtuner.v1.model.deepseek_v41.ops import _kv_cache_quant_triton

        for shape in ((1, 0, 32), (2, 0), (0, 0)):
            for dtype in (torch.float32, torch.bfloat16):
                for fmt_raw, bs, fmt_id in (("fp8", 32, 0), ("mxfp4", 32, 1), ("nvfp4", 16, 2)):
                    fmt = cast(CacheQuantFormat, fmt_raw)
                    values = torch.empty(shape, dtype=dtype, requires_grad=True)
                    for op_fn in (
                        lambda v, f=fmt, b=bs: quantize_cache(v, format=f, block_size=b),
                        lambda v, f=fmt, b=bs: TRITON_CACHE_QUANT(v, format=f, block_size=b),
                    ):
                        out = op_fn(values)
                        assert out.shape == shape and out.dtype == dtype and out.is_contiguous()
                        assert out.stride() == torch.empty(shape).stride() and out.grad_fn is not None
                        out.backward(torch.empty_like(out))
                        assert values.grad is not None and values.grad.shape == shape
                        values.grad = None
                    empty_nc = torch.empty((4, 0, 32), dtype=dtype).transpose(0, 1)
                    out_nc = _kv_cache_quant_triton._quantize_cache_launch(empty_nc, bs, fmt_id)
                    assert out_nc.shape == empty_nc.shape and out_nc.is_contiguous() and out_nc.numel() == 0

    def test_custom_op_register_fake_contiguous_strides(self) -> None:
        # 验证 register_fake 对非连续与空非连续输入均返回 contiguous stride，与真实输出布局契约一致
        from torch._subclasses.fake_tensor import FakeTensorMode

        from xtuner.v1.model.deepseek_v41.ops import _kv_cache_quant_triton

        with FakeTensorMode():
            non_contig = torch.empty((4, 32), dtype=torch.bfloat16, device="cuda").transpose(0, 1)
            assert not non_contig.is_contiguous()
            fake_out = _kv_cache_quant_triton._quantize_cache_cuda(non_contig, 32, 0)
            assert fake_out.shape == non_contig.shape and fake_out.dtype == non_contig.dtype
            assert fake_out.is_contiguous() and fake_out.stride() == (4, 1)

            empty_nc = torch.empty((0, 4, 16), dtype=torch.bfloat16, device="cuda").transpose(1, 2)
            fake_empty = _kv_cache_quant_triton._quantize_cache_cuda(empty_nc, 16, 2)
            assert fake_empty.shape == empty_nc.shape and fake_empty.is_contiguous()

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_special_values_zero_bit_and_ste_on_cuda(self) -> None:
        # 验证真实 CUDA 上 quantize_cache 自动分派 Triton 核，对特殊值/奇数宽度/非连续输入 0-bit 且 STE 梯度直通
        from xtuner.v1.model.deepseek_v41.ops import _kv_cache_quant_triton

        TRITON_CACHE_QUANT.require_available("cuda")
        view_dtype = torch.int32
        for dtype in (torch.bfloat16, torch.float32, torch.float16):
            view_dtype = torch.int32 if dtype == torch.float32 else torch.int16
            base, odd = _special_inputs("cuda", dtype)
            assert odd.shape[-1] % 16 != 0 and odd.shape[-1] % 32 != 0
            non_contig = base[:8, :64].t()  # shape (64, 8), non-contiguous strides and partial block
            assert not non_contig.is_contiguous()
            for tensor, fmt, block_size in (
                (base, "fp8", 32),
                (base, "mxfp4", 32),
                (base, "nvfp4", 16),
                (odd, "fp8", 32),
                (odd, "mxfp4", 32),
                (odd, "nvfp4", 16),
                (non_contig, "mxfp4", 32),
            ):
                fmt_q = cast(CacheQuantFormat, fmt)
                ref = KV_CACHE_QUANT(tensor.detach().clone(), format=fmt_q, block_size=block_size)
                inp = tensor.detach().clone().requires_grad_(True)
                with patch.object(
                    _kv_cache_quant_triton,
                    "_quantize_cache_launch",
                    wraps=_kv_cache_quant_triton._quantize_cache_launch,
                ) as spy:
                    got = quantize_cache(inp, format=fmt_q, block_size=block_size)
                    assert spy.call_count == 1, "CUDA quantize_cache must dispatch to the Triton launch"
                assert got.is_contiguous()
                assert _bitwise_equal_or_both_nan(ref, got), (fmt, block_size, dtype)
                upstream = torch.randn_like(got)
                got.backward(upstream)
                assert inp.grad is not None
                assert torch.equal(inp.grad.contiguous().view(view_dtype), upstream.contiguous().view(view_dtype))

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_live_hf_oracle_and_dtype_fallback(self) -> None:
        # 验证 XTUNER_HF_IMPL=true 实时切回 Torch oracle 不触发 Triton launch，FP64 CUDA 输入同样回退 Torch
        from xtuner.v1.model.deepseek_v41.ops import _kv_cache_quant_triton

        x = torch.randn(4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ref = KV_CACHE_QUANT(x.detach(), format="mxfp4", block_size=32)
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            with patch.object(_kv_cache_quant_triton, "_quantize_cache_launch") as spy:
                got = quantize_cache(x, format="mxfp4", block_size=32)
                got_op = TRITON_CACHE_QUANT(x, format="mxfp4", block_size=32)
                assert spy.call_count == 0
        assert _bitwise_equal_or_both_nan(ref, got) and _bitwise_equal_or_both_nan(ref, got_op)

        x64 = torch.randn(2, 64, device="cuda", dtype=torch.float64, requires_grad=True)
        with patch.object(_kv_cache_quant_triton, "_quantize_cache_launch") as spy:
            y64 = TRITON_CACHE_QUANT(x64, format="mxfp4", block_size=32)
            y64_pub = quantize_cache(x64, format="mxfp4", block_size=32)
            assert spy.call_count == 0
        assert torch.allclose(y64, _CacheQuantization.apply(x64.detach(), 32, "mxfp4"))
        y64.backward(torch.ones_like(y64))
        assert x64.grad is not None
        assert _bitwise_equal_or_both_nan(y64, y64_pub)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_torch_compile_fullgraph(self) -> None:
        # 验证预热后 torch.compile(fullgraph=True) 前向与 eager 0-bit 一致、反向 STE 梯度逐位一致
        TRITON_CACHE_QUANT.require_available("cuda")
        compiled = torch.compile(lambda x: quantize_cache(x, format="mxfp4", block_size=32), fullgraph=True)
        x = torch.randn((4, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out = compiled(x)
        ref = KV_CACHE_QUANT(x.detach(), format="mxfp4", block_size=32)
        assert _bitwise_equal_or_both_nan(ref, out)
        upstream = torch.randn_like(out)
        out.backward(upstream)
        assert x.grad is not None and torch.equal(x.grad, upstream)
