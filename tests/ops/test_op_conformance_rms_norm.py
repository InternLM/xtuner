"""RMSNorm L1 算子族与 `OpConformanceSuite` 一致性 Good Tests。

- TestRMSNormBehavior
  - test_torch_2d_fold_and_mixed_out_dtype  TorchRMSNormOp 保留单行 2D F.rms_norm 折叠并支持混合 dtype out_dtype
  - test_mixed_dtype_preserves_input_dtype  bf16 输入 + fp32 weight 时 TORCH_RMS_NORM 与 HF oracle RMSNorm 始终返回 bf16
  - test_zero_centered_oracle_and_fp32_cast_order  ZeroCenteredRMSNormOp 自决 Oracle 与 (1+w) FP32 精度顺序
  - test_bf16_oracle_single_rounding_vs_cast_before_affine  XTUNER_HF_IMPL=true 下 BF16 单次 FP32 舍入与 cast_before_affine 双次舍入 CPU/CUDA 一致
  - test_legacy_rms_norm_epsilon_and_fn_getters  legacy epsilon 关键字、get_rms_norm_fn 及 get_zero_centered_rms_norm_fn 兼容
- TestTorchRMSNormConformance
  - 在 CPU 上对 TorchRMSNormOp 执行 O1~O2 与 Gate 1~7（锚定 HF LlamaRMSNorm）
- TestZeroCenteredRMSNormConformance
  - 在 CPU 上对 ZeroCenteredRMSNormOp 执行全套门禁（对 HF Qwen3NextRMSNorm BF16/FP32 逐位 0.0 对齐）
- TestTritonRMSNormConformance
  - 在 GPU 上对 TritonRMSNormOp 执行候选核 vs Torch Oracle 的全套门禁与 Triton 缺失报错检查
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call

from transformers.models.llama.modeling_llama import LlamaRMSNorm
from transformers.models.qwen3_next.modeling_qwen3_next import Qwen3NextRMSNorm
from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite
from xtuner.v1.ops.rms_norm import (
    TORCH_RMS_NORM,
    TRITON_RMS_NORM,
    ZERO_CENTERED_RMS_NORM,
    TorchRMSNormOp,
    get_rms_norm_fn,
    get_zero_centered_rms_norm_fn,
    native_rms_norm,
    resolve_rms_norm_op,
    rms_norm,
    zero_centered_rms_norm,
)


def _norm_call(op, ins):
    return op(ins[0], ins[1], 1e-5 if op.name != "zero_centered" else 1e-6)


def _hf_llama_gold(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m = LlamaRMSNorm(w.numel(), eps=1e-5).to(device=x.device, dtype=x.dtype)
    return functional_call(m, {"weight": w}, (x,))


def _hf_qwen3next_gold(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m = Qwen3NextRMSNorm(w.numel(), eps=1e-6).to(device=x.device, dtype=x.dtype)
    return functional_call(m, {"weight": w}, (x,))


def _make_norm_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(42)
    x = torch.randn(2, 5, 16, device=device, dtype=dtype, requires_grad=True)
    w = (torch.randn(16, device=device, dtype=torch.float32) * 0.2).to(dtype).requires_grad_(True)
    return x, w


def _norm_edge_inputs(device: str, dtype: torch.dtype):
    out = []
    for label, shape in (("zero_rows", (0, 16)), ("one_row", (1, 16)), ("2d_odd", (7, 16)), ("3d_odd", (2, 3, 16))):
        x = torch.randn(*shape, device=device, dtype=dtype, requires_grad=True)
        w = torch.ones(16, device=device, dtype=dtype, requires_grad=True)
        out.append((label, (x, w)))
    return out


class TestRMSNormBehavior:
    """验证 RMSNorm 精度顺序、2D 折叠、Oracle 自决及 legacy 调用约定。"""

    def test_torch_2d_fold_and_mixed_out_dtype(self) -> None:
        # 验证 TorchRMSNormOp 与精确 1 行 2D F.rms_norm 逐位相同，混合输入/权重 dtype 时按 out_dtype 输出
        x = torch.randn(2, 7, 16, dtype=torch.bfloat16, requires_grad=True)
        w = torch.ones(16, dtype=torch.bfloat16, requires_grad=True)
        expected = F.rms_norm(x.reshape(-1, 16), (16,), w, 1e-6).view_as(x)
        assert torch.equal(TORCH_RMS_NORM(x, w, 1e-6), expected)

        x32 = torch.randn(3, 16, dtype=torch.float32, requires_grad=True)
        w16 = torch.ones(16, dtype=torch.bfloat16, requires_grad=True)
        out = TORCH_RMS_NORM(x32, w16, 1e-5, out_dtype=torch.bfloat16)
        assert out.dtype == torch.bfloat16 and out.shape == x32.shape

    def test_mixed_dtype_preserves_input_dtype(self) -> None:
        # 验证 bf16 输入配 fp32 weight 时 TORCH_RMS_NORM 与 HF oracle RMSNorm 都按 fp32 计算并返回 bf16
        from xtuner.v1.module_core.rms_norm import RMSNorm

        x = torch.randn(2, 5, 16, dtype=torch.bfloat16)
        w = torch.randn(16, dtype=torch.float32)
        xf = x.float()
        expected = (w * xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
        out = TORCH_RMS_NORM(x, w, 1e-5)
        assert out.dtype == torch.bfloat16 and out.shape == x.shape
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

        norm = RMSNorm(16, eps=1e-5).to(dtype=torch.float32)
        with torch.no_grad():
            norm.weight.copy_(w)
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
            out_hf = norm(x)
        assert out_hf.dtype == torch.bfloat16 and out_hf.shape == x.shape
        torch.testing.assert_close(out_hf, expected, rtol=1e-2, atol=1e-2)

    def test_zero_centered_oracle_and_fp32_cast_order(self) -> None:
        # 验证 ZeroCenteredRMSNormOp.oracle_op() 返回自身，且 resolve_rms_norm_op("zero_centered") 不被 HF_IMPL 改写
        assert ZERO_CENTERED_RMS_NORM.oracle_op() is ZERO_CENTERED_RMS_NORM
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
            assert resolve_rms_norm_op("zero_centered") is ZERO_CENTERED_RMS_NORM
            assert resolve_rms_norm_op("auto", device="cuda") is TORCH_RMS_NORM

    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    def test_bf16_oracle_single_rounding_vs_cast_before_affine(
        self, device: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 oracle 下 TorchRMSNormOp 对 BF16 显式 FP32 归一化并单次舍入，cast_before_affine=True 保持先 cast 再乘
        if device == "cuda" and not torch.cuda.is_available():
            assert TORCH_RMS_NORM.is_available("cpu") is True
            return
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        x, w = _make_norm_inputs(torch.bfloat16, device)
        xf = x.float()
        normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + 1e-5)
        single = (w.float() * normed).to(torch.bfloat16)
        double = (w * normed.to(torch.bfloat16)).to(torch.bfloat16)
        assert not torch.equal(single, double)
        out_single = TORCH_RMS_NORM(x, w, 1e-5)
        assert out_single.dtype == torch.bfloat16 and torch.equal(out_single, single)
        out_double = TorchRMSNormOp(cast_before_affine=True)(x, w, 1e-5)
        assert out_double.dtype == torch.bfloat16 and torch.equal(out_double, double)

        grad_out = (
            torch.linspace(-0.5, 0.5, steps=x.numel(), device=device, dtype=torch.float32)
            .reshape(x.shape)
            .to(torch.bfloat16)
        )
        x_ref, w_ref = x.detach().clone().requires_grad_(True), w.detach().clone().requires_grad_(True)
        xf_ref = x_ref.float()
        normed_ref = xf_ref * torch.rsqrt(xf_ref.square().mean(dim=-1, keepdim=True) + 1e-5)
        (w_ref.float() * normed_ref).to(torch.bfloat16).backward(grad_out)
        out_single.backward(grad_out)
        assert x.grad is not None and w.grad is not None
        assert torch.equal(x.grad, x_ref.grad) and torch.equal(w.grad, w_ref.grad)

    def test_legacy_rms_norm_epsilon_and_fn_getters(self) -> None:
        # 验证 legacy epsilon= 关键字调用与 fn getter 在 CPU 上行为一致
        x = torch.randn(4, 16, dtype=torch.float32)
        w = torch.ones(16, dtype=torch.float32)
        assert torch.equal(native_rms_norm(x, w, 1e-5), rms_norm(x, w, epsilon=1e-5))
        assert callable(get_rms_norm_fn()) and callable(get_zero_centered_rms_norm_fn())
        torch.testing.assert_close(get_rms_norm_fn()(x, w, 1e-5), rms_norm(x, w, 1e-5))
        assert torch.equal(zero_centered_rms_norm(x, w, epsilon=1e-5), get_zero_centered_rms_norm_fn()(x, w, 1e-5))


class TestTorchRMSNormConformance(OpConformanceSuite):
    """TorchRMSNormOp 的 CPU 一致性门禁（外部 Gold 为 HF LlamaRMSNorm）。"""

    SPEC = OpConformanceSpec(
        name="torch_rms_norm_cpu",
        op=TORCH_RMS_NORM,
        make_inputs=_make_norm_inputs,
        call_op=_norm_call,
        hf_submodule_gold_fn=_hf_llama_gold,
        hf_atol=1e-2,
        hf_rtol=1e-2,
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _norm_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_rms_norm_op("auto", device="cpu"),
    )

    def test_fp32_bitwise_matches_hf_llama(self) -> None:
        # 额外锁定 FP32 下 TorchRMSNormOp 与 HF LlamaRMSNorm 前反向逐位 0.0 差异
        x = torch.randn(3, 16, dtype=torch.float32, requires_grad=True)
        w = torch.randn(16, dtype=torch.float32).requires_grad_(True)
        from xtuner._testing.op_conformance import verify_oracle_fwd_bwd_parity

        verify_oracle_fwd_bwd_parity(
            lambda x_, w_: TORCH_RMS_NORM(x_, w_, 1e-5),
            lambda x_, w_: _hf_llama_gold(x_, w_),
            (x, w),
            atol=0.0,
            bitwise=True,
        )


class TestZeroCenteredRMSNormConformance(OpConformanceSuite):
    """ZeroCenteredRMSNormOp 的 CPU 一致性门禁（与 HF Qwen3NextRMSNorm 逐位一致）。"""

    SPEC = OpConformanceSpec(
        name="zero_centered_rms_norm_cpu",
        op=ZERO_CENTERED_RMS_NORM,
        make_inputs=_make_norm_inputs,
        call_op=lambda op, ins: op(ins[0], ins[1], 1e-6),
        hf_submodule_gold_fn=_hf_qwen3next_gold,
        hf_atol=0.0,
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _norm_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_rms_norm_op("zero_centered", device="cpu"),
    )


@pytest.mark.gpu
class TestTritonRMSNormConformance(OpConformanceSuite):
    """TritonRMSNormOp 的 GPU 一致性门禁（候选核 vs 锚定 TorchRMSNormOp）。"""

    SPEC = OpConformanceSpec(
        name="triton_rms_norm_cuda",
        op=TRITON_RMS_NORM,
        make_inputs=_make_norm_inputs,
        call_op=_norm_call,
        hf_submodule_gold_fn=_hf_llama_gold,
        hf_atol=1e-2,
        hf_rtol=1e-2,
        oracle_atol=2e-2,
        oracle_rtol=2e-2,
        fp32_atol=1e-4,
        device="cuda",
        make_edge_inputs=lambda dev: _norm_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_rms_norm_op("triton", device="cuda"),
        missing_dep_check_fn=None,
    )

    def test_triton_cpu_requirement_and_missing_dep_message(self) -> None:
        # 验证 TritonRMSNormOp 在非 CUDA 上 is_available 为 False 且 require_available 给出清晰 RuntimeError
        assert TRITON_RMS_NORM.is_available("cpu") is False
        with pytest.raises(RuntimeError):
            TRITON_RMS_NORM.require_available("cpu")
