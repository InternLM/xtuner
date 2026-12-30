# Copyright (c) OpenMMLab. All rights reserved.
"""Straight-through KV cache quantization of DeepSeek-V4.1, against hand-
written rounding."""

import math

import pytest
import torch

from xtuner.v1.model.deepseek_v41.ops import (
    quantize_cache,
    quantize_flashmla_kv_cache,
    quantize_fp8_per_block,
    quantize_fp8_ue8m0,
)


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


class TestLMDeploySM90CacheQuant:
    """LMDeploy SM90 FlashMLA 584B KV 与非 UE8M0 精确 FP32 块缩放 FP8 直通量化测试。"""

    def test_quantize_fp8_per_block_exact_scale_and_ste_grad(self):
        # quantize_fp8_per_block 使用 amax/448 精确 FP32 缩放而非 2 的幂次上取整，且梯度恒等直通
        x = torch.zeros((1, 128), dtype=torch.bfloat16)
        x[0, 0] = 300.0  # amax=300 -> exact scale=300/448≈0.66964，而 UE8M0 scale=1.0
        x[0, 1] = 1.75
        x.requires_grad_(True)
        q_exact = quantize_fp8_per_block(x, block_size=128, amax_min=1e-6, out_dtype=torch.float32)
        q_ue8m0 = quantize_fp8_ue8m0(x.detach(), block_size=128, amax_min=1e-6).float()
        assert abs(q_exact[0, 1].item() - (2.5 * (300.0 / 448.0))) < 1e-5
        assert q_ue8m0[0, 1].item() == 1.75
        q_exact.sum().backward()
        assert x.grad is not None and x.grad.dtype == torch.bfloat16
        torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)

    def test_quantize_flashmla_kv_cache_preserves_rope_tail_and_ste_grad(self):
        # 前 nope_dim=448 走 64 宽 UE8M0 FP8 量化，末尾 64 维 RoPE 保持原 BF16 逐 bit 不变且梯度直通
        torch.manual_seed(7)
        kv = torch.randn(1, 3, 512, dtype=torch.bfloat16, requires_grad=True)
        q_kv = quantize_flashmla_kv_cache(kv, nope_dim=448, tile_size=64)
        assert torch.equal(q_kv[..., 448:], kv[..., 448:])
        grad = torch.randn_like(q_kv)
        q_kv.backward(grad)
        assert kv.grad is not None and torch.equal(kv.grad, grad)
