"""L2 模型私有算子（DeepSeek-V4.1 ``ops/`` CacheQuantOp）``OpConformanceSuite`` 外部 Gold 锚定与 Gate 1~7 Good Tests。

- TestDeepSeekV41CacheQuantContract
  - test_cache_quant_is_op_backend_and_supports_all_formats  验证 CacheQuantOp 继承 OpBackend 且 fp8/mxfp4/nvfp4 与非法入参契约完整
- TestDeepSeekV41CacheQuantConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CPU 上验证 DeepSeek-V4.1 KV 缓存量化相对独立 FP64 参考锚点及 Gate 1~7 契约）
"""

from __future__ import annotations

import math

import pytest
import torch

from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite
from xtuner.v1.model.deepseek_v41.ops import KV_CACHE_QUANT, CacheQuantOp
from xtuner.v1.ops_core.base import OpBackend


def _make_kv_quant_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(17)
    values = (torch.randn(2, 64, device=device, dtype=torch.float32) * torch.logspace(-3, 2, 64, device=device)).to(
        dtype
    )
    return (values.requires_grad_(True),)


def _kv_quant_call(op: CacheQuantOp, ins: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return op(ins[0], format="mxfp4", block_size=32)


def _kv_quant_fp64_gold(values: torch.Tensor) -> torch.Tensor:
    """Independent FP64 FP4-E2M1 block rounder with straight-through gradient."""
    fp4_levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    magnitude = values.detach().to(device="cpu", dtype=torch.float64)
    channels = magnitude.shape[-1]
    rows = magnitude.reshape(-1, channels)
    rounded = torch.empty_like(rows)
    for row_idx in range(rows.shape[0]):
        for block_start in range(0, channels, 32):
            block = rows[row_idx, block_start : min(block_start + 32, channels)]
            amax = float(block.abs().max().item())
            _, exponent = math.frexp(max(amax, 6 * 2.0**-126) / 6.0)
            below = math.ldexp(1.0, exponent - 1)
            scale = below if max(amax, 6 * 2.0**-126) / 6.0 == below else math.ldexp(1.0, exponent)
            for offset, raw in enumerate(block.tolist()):
                normalized = min(max(raw / scale, -6.0), 6.0)
                distances = [abs(abs(normalized) - level) for level in fp4_levels]
                closest = min(distances)
                candidates = [i for i, d in enumerate(distances) if d == closest]
                if len(candidates) > 1:
                    candidates = [i for i in candidates if i % 2 == 0]
                rounded[row_idx, block_start + offset] = math.copysign(fp4_levels[candidates[0]], normalized) * scale
    quantized = rounded.reshape(values.shape).to(device=values.device)
    return values + (quantized - values.detach())


def _kv_quant_edge_inputs(device: str) -> list[tuple[str, tuple[torch.Tensor, ...]]]:
    cases: list[tuple[str, tuple[torch.Tensor, ...]]] = []
    for label, shape in (("partial_8", (1, 8)), ("exact_32", (1, 32)), ("two_blocks", (2, 70))):
        values = torch.randn(*shape, device=device, dtype=torch.float32, requires_grad=True)
        cases.append((label, (values,)))
    return cases


class TestDeepSeekV41CacheQuantContract:
    """验证 CacheQuantOp 遵守 L2 OpBackend 协议、三种缓存量化格式直通梯度及非法入参快速失败。"""

    def test_cache_quant_is_op_backend_and_supports_all_formats(self) -> None:
        # CacheQuantOp 继承 OpBackend，fp8/mxfp4/nvfp4 前向有限且反向直通输入梯度，非法参数抛 ValueError
        # 示例:
        #   values = [2, 32] fp32 -> fp8(block=32) / mxfp4(block=32) / nvfp4(block=16) 均有限且 grad == grad_out
        #   format="int4" 或 block_size=0 -> 立即抛 ValueError
        assert isinstance(KV_CACHE_QUANT, OpBackend)
        assert isinstance(KV_CACHE_QUANT, CacheQuantOp)
        assert KV_CACHE_QUANT.oracle_op() is KV_CACHE_QUANT
        assert KV_CACHE_QUANT.is_available("cpu") is True

        for fmt, block_size in (("fp8", 32), ("mxfp4", 32), ("nvfp4", 16)):
            x = torch.randn(2, 32, dtype=torch.float32, requires_grad=True)
            y = KV_CACHE_QUANT(x, format=fmt, block_size=block_size)  # type: ignore[arg-type]
            assert y.shape == x.shape and torch.isfinite(y).all()
            grad_out = torch.randn_like(y)
            y.backward(grad_out)
            assert x.grad is not None and torch.equal(x.grad, grad_out)

        with pytest.raises(ValueError, match="block_size"):
            KV_CACHE_QUANT(torch.randn(1, 16), format="fp8", block_size=0)
        with pytest.raises(ValueError, match="fp8/mxfp4/nvfp4"):
            KV_CACHE_QUANT(torch.randn(1, 16), format="int4", block_size=16)  # type: ignore[arg-type]


class TestDeepSeekV41CacheQuantConformance(OpConformanceSuite):
    """CPU 上验证 DeepSeek-V4.1 KV/索引缓存量化（CacheQuantOp）的 FP64 参考锚点与 Gate 1~7 契约。"""

    SPEC = OpConformanceSpec(
        name="deepseek_v41_kv_cache_quant_cpu",
        op=KV_CACHE_QUANT,
        make_inputs=_make_kv_quant_inputs,
        call_op=_kv_quant_call,
        fp64_math_gold_fn=_kv_quant_fp64_gold,
        fp64_rel_l2_tol=1e-6,
        dtypes=(torch.float32,),
        oracle_atol=0.0,
        oracle_rtol=0.0,
        make_edge_inputs=_kv_quant_edge_inputs,
    )
