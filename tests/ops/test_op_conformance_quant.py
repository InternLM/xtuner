"""WeightDequantizer 与 FP8Block128Dequantizer Good Tests（流式闭包、tail 块、CPU/Oracle
与 Triton 双路径）。

- TestQuantBehavior
  - test_protocol_companion_keys_and_alias  WeightDequantizer 运行时协议、companion_keys 与 FP8Block128DequantOp 别名
  - test_streaming_lazy_closure_never_fetches_unused  流式 get_tensor 闭包仅请求主键与 scale 键，不预加载无关张量
  - test_tail_scalar_scale_and_passthrough  非 128 倍数尾块、标量 scale、缺 scale 抛 KeyError/None 透传与 FP32 out_dtype
- TestFP8Block128DequantConformance
  - CPU 上对 FP8Block128Dequantizer 跑 O1b FP64 精确反量化 Gold、Gate 1~6（非微分选择算子用自定义 AC 校验）
- TestQuantGpuFastPath
  - GPU 上验证 Triton per_block_dequant_gemm 快路径与 CPU Oracle 逐位一致，XTUNER_HF_IMPL=true 切回 Oracle 路径
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch

from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite
from xtuner.v1.ops.quant import (
    FP8Block128Dequantizer,
    FP8Block128DequantOp,
    WeightDequantizer,
    resolve_dequantizer,
)


_KEY = "layer.weight"
_SCALE_KEY = f"{_KEY}_scale_inv"


def _deq_call(op, ins):
    w, s = ins
    return op.dequantize(_KEY, {_KEY: w, _SCALE_KEY: s}, device=w.device, out_dtype=torch.float32)


def _deq_fp64_gold(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    w64 = w.to(torch.float64)
    s64 = s.to(torch.float64)
    if s64.ndim == 0 or s64.numel() == 1:
        return w64 * s64.reshape(())
    m, n = w64.shape
    exp = s64.repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)[:m, :n]
    return w64 * exp


def _make_deq_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(88)
    w = (torch.randn(130, 260, device=device, dtype=torch.float32) * 2.0).to(torch.float8_e4m3fn)
    s = (torch.rand(2, 3, device=device, dtype=torch.float32) + 0.25).to(
        dtype if dtype.is_floating_point else torch.float32
    )
    return w, s


def _deq_edge_inputs(device: str):
    cases = []
    for label, shape in (("single_elem", (1, 1)), ("small_tail", (3, 5)), ("exact_block", (128, 128))):
        w = (torch.randn(*shape, device=device, dtype=torch.float32)).to(torch.float8_e4m3fn)
        sr = (shape[0] + 127) // 128
        sc = (shape[1] + 127) // 128
        s = torch.full((sr, sc), 0.5, device=device, dtype=torch.float32)
        cases.append((label, (w, s)))
    cases.append(
        (
            "scalar_scale",
            ((torch.randn(7, 9, device=device)).to(torch.float8_e4m3fn), torch.tensor(0.25, device=device)),
        )
    )
    return cases


def _deq_ac_check(spec: OpConformanceSpec) -> None:
    # 权重反量化是无梯度流式加载原语（is_non_differentiable_selection=True），AC 校验以重放计算结果一致为准
    w, s = _make_deq_inputs(torch.float32, spec.device)
    out1 = _deq_call(spec.op, (w, s))
    out2 = _deq_call(spec.op, (w, s))
    assert torch.equal(out1, out2)


class TestQuantBehavior:
    """验证 WeightDequantizer 协议、流式闭包按需拉取与 scale 边界处理。"""

    def test_protocol_companion_keys_and_alias(self) -> None:
        # 验证 FP8Block128DequantOp 是 FP8Block128Dequantizer 类别名且满足显式 WeightDequantizer ABC 与解析器
        from abc import ABC

        assert issubclass(WeightDequantizer, ABC)
        assert FP8Block128DequantOp is FP8Block128Dequantizer
        deq = resolve_dequantizer("fp8_block128")
        assert deq is resolve_dequantizer("auto")
        assert isinstance(deq, WeightDequantizer) and isinstance(deq, FP8Block128Dequantizer)
        present = {_KEY, _SCALE_KEY, "other"}
        assert deq.companion_keys(_KEY, present) == frozenset({_SCALE_KEY})
        assert deq.companion_keys(_KEY, {_KEY}) == frozenset()
        assert deq.name == "fp8_block128"

    def test_streaming_lazy_closure_never_fetches_unused(self) -> None:
        # 验证流式 get_tensor 闭包只访问权重与 scale 两个 key，不触碰同分片其他大权重
        w = torch.full((4, 4), 2.0, dtype=torch.float32).to(torch.float8_e4m3fn)
        store = {_KEY: w, _SCALE_KEY: torch.tensor([[3.0]]), "huge.other": torch.zeros(1024, 1024)}
        accessed = []

        def get_tensor(k: str):
            accessed.append(k)
            return store[k]

        out = resolve_dequantizer().dequantize(_KEY, get_tensor, device="cpu", out_dtype=torch.float32)
        assert torch.allclose(out, torch.full((4, 4), 6.0))
        assert accessed == [_KEY, _SCALE_KEY]

    def test_tail_scalar_scale_and_passthrough(self) -> None:
        # 验证非 128 倍数尾块、标量 scale 及缺失 scale（抛 KeyError 或返回 None）时的原样透传与 dtype 转换
        deq = FP8Block128Dequantizer()
        w_fp8 = torch.randn(131, 257).to(torch.float8_e4m3fn)
        s_tail = torch.full((2, 3), 0.5)
        out_tail = deq.dequantize(_KEY, {_KEY: w_fp8, _SCALE_KEY: s_tail}, out_dtype=torch.bfloat16)
        assert out_tail.shape == (131, 257) and out_tail.dtype == torch.bfloat16
        torch.testing.assert_close(out_tail.float(), w_fp8.float() * 0.5, atol=1e-2, rtol=1e-2)

        out_scalar = deq.dequantize(_KEY, {_KEY: w_fp8, _SCALE_KEY: torch.tensor(2.0)}, out_dtype=torch.float32)
        torch.testing.assert_close(out_scalar, w_fp8.float() * 2.0)

        bf16_w = torch.randn(5, 7, dtype=torch.bfloat16)
        pass1 = deq.dequantize(_KEY, {_KEY: bf16_w}, out_dtype=torch.float32)
        pass2 = deq.dequantize(_KEY, lambda k: bf16_w if k == _KEY else None, out_dtype=torch.bfloat16)
        assert pass1.dtype == torch.float32 and torch.equal(pass1, bf16_w.float())
        assert pass2.dtype == torch.bfloat16 and torch.equal(pass2, bf16_w)

    def test_out_dtype_none_preserves_default_dtype_and_rejects_malformed_2d_scale(self) -> None:
        # 验证 out_dtype=None 返回 torch.get_default_dtype()（含 BF16 默认 dtype 上下文），非 0-D 畸形 2D scale 抛 ValueError
        deq = FP8Block128Dequantizer()
        w = torch.ones(128, 128, dtype=torch.float32).to(torch.float8_e4m3fn)
        s = torch.full((1, 1), 0.5)
        store = {_KEY: w, _SCALE_KEY: s}
        assert deq.dequantize(_KEY, store, out_dtype=None).dtype == torch.get_default_dtype()
        prev_dt = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            assert deq.dequantize(_KEY, store, out_dtype=None).dtype == torch.bfloat16
        finally:
            torch.set_default_dtype(prev_dt)

        w_big = torch.ones(256, 256, dtype=torch.float32).to(torch.float8_e4m3fn)
        for bad_shape in ((1, 2), (1, 1), (2, 3)):
            bad_store = {_KEY: w_big, _SCALE_KEY: torch.full(bad_shape, 0.5)}
            with pytest.raises(ValueError, match="Block-128 scale"):
                deq.dequantize(_KEY, bad_store, out_dtype=torch.bfloat16)


class TestFP8Block128DequantConformance(OpConformanceSuite):
    """CPU 上验证 FP8Block128Dequantizer 的 FP64 精确反量化锚点与 Gate 1~7。"""

    SPEC = OpConformanceSpec(
        name="fp8_block128_dequant_cpu",
        op=FP8Block128Dequantizer(),
        make_inputs=_make_deq_inputs,
        call_op=_deq_call,
        fp64_math_gold_fn=_deq_fp64_gold,
        fp64_rel_l2_tol=1e-5,
        dtypes=(torch.float32,),
        oracle_atol=1e-5,
        oracle_rtol=1e-5,
        make_edge_inputs=_deq_edge_inputs,
        ac_check_fn=_deq_ac_check,
        resolve_with_env_fn=lambda: resolve_dequantizer("fp8_block128"),
        sp_check_fn=None,
    )


@pytest.mark.gpu
class TestQuantGpuFastPath:
    """验证 GPU Triton per_block_dequant_gemm 快路径与 CPU/Oracle 路径一致且可实时切换。"""

    def test_triton_gpu_matches_cpu_bitwise_and_hf_oracle_switch(self) -> None:
        # 验证 FP8 块 128（含非 128 倍数尾块）在 GPU Triton 快路径与 CPU 纯 Torch 结果在 FP32/BF16 下完全一致
        deq = FP8Block128Dequantizer()
        if not torch.cuda.is_available():
            assert deq.is_available("cpu") is True
            return
        for shape in ((128, 128), (130, 260), (255, 129)):
            w = (torch.randn(*shape) * 3).to(torch.float8_e4m3fn)
            sr, sc = (shape[0] + 127) // 128, (shape[1] + 127) // 128
            s = torch.rand(sr, sc) * 0.1 + 0.01
            store = {_KEY: w, _SCALE_KEY: s}
            cpu_out = deq.dequantize(_KEY, store, device="cpu", out_dtype=torch.bfloat16)
            gpu_out = deq.dequantize(_KEY, store, device="cuda", out_dtype=torch.bfloat16)
            assert gpu_out.device.type == "cuda" and torch.equal(cpu_out, gpu_out.cpu())
            with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
                oracle_gpu = deq.dequantize(_KEY, store, device="cuda", out_dtype=torch.bfloat16).cpu()
            assert torch.equal(cpu_out, oracle_gpu)

    def test_triton_out_dtype_none_keeps_default_dtype_without_fp32_upcast(self) -> None:
        # 验证 GPU Triton 快路径在 out_dtype=None 时直接保留默认输出 dtype（默认 BF16 上下文下不隐式上抛 FP32）
        deq = FP8Block128Dequantizer()
        if not torch.cuda.is_available():
            assert deq.is_available("cpu") is True
            return
        w = (torch.randn(128, 128) * 2).to(torch.float8_e4m3fn)
        s = torch.rand(1, 1) * 0.1 + 0.05
        store = {_KEY: w, _SCALE_KEY: s}
        out_default = deq.dequantize(_KEY, store, device="cuda", out_dtype=None)
        assert out_default.dtype == torch.get_default_dtype()
        prev_dt = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.bfloat16)
            out_bf16 = deq.dequantize(_KEY, store, device="cuda", out_dtype=None)
        finally:
            torch.set_default_dtype(prev_dt)
        assert out_bf16.dtype == torch.bfloat16
        torch.testing.assert_close(out_bf16, out_default.to(torch.bfloat16), atol=0.02, rtol=0.02)
