# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek V4.1 参考数值路径的 SwiGLU 回归测试。

``TestDeepseekV41Activation``

- ``test_cpu_clamps`` 覆盖空专家、截断边界和梯度。
- ``test_triton_op_no_hot_path_cpu_fallback`` 验证 Triton 算子移除热路径设备回退，保留合法形状/无权重功能分流。
- ``test_gpu_router_gradient`` 核对 CUDA 尾块与路由权重的 FP32 导数。
"""

import os
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from xtuner.v1.ops.act_fn import (
    TRITON_CLAMPED_SWIGLU_FP32_ACT,
    ClampedSwiGLUFP32Op,
    TritonClampedSwiGLUFP32Op,
    resolve_act_op,
)


class TestDeepseekV41Activation:
    """核对共享专家、路由专家及路由权重的一阶梯度。"""

    @staticmethod
    def _evaluate(rows, width, device, dtype):
        torch.manual_seed(101)
        limit = 3.0
        x = torch.randn(rows, width * 2, device=device, dtype=dtype)
        if rows:
            x[0, :3] = torch.tensor([limit, -limit, limit + 1], device=device, dtype=dtype)
            x[0, width : width + 4] = torch.tensor([limit, -limit, limit + 1, -limit - 1], device=device, dtype=dtype)
        w = torch.rand(rows, device=device, dtype=torch.float32, requires_grad=True)
        x.requires_grad_()
        gate, up = x.chunk(2, dim=-1)
        expected = F.silu(gate.float().clamp(max=limit)) * up.float().clamp(min=-limit, max=limit)
        shared_op = resolve_act_op("clamped_swiglu_fp32", device=device, limit=limit, respect_hf_oracle=False)
        routed_op = resolve_act_op("clamped_swiglu_fp32", device=device, limit=limit, respect_hf_oracle=False)
        if device == "cuda" and TRITON_CLAMPED_SWIGLU_FP32_ACT.is_available("cuda"):
            assert isinstance(routed_op, TritonClampedSwiGLUFP32Op)
            assert isinstance(shared_op.oracle_op(), ClampedSwiGLUFP32Op)
        else:
            assert isinstance(routed_op, ClampedSwiGLUFP32Op)
        shared = shared_op.call_split(gate, up)
        routed = routed_op(x, router_weights=w)
        weighted = (expected * w[:, None]).to(dtype)
        tol = {"rtol": 0.01, "atol": 1e-6} if dtype == torch.bfloat16 else {"rtol": 1e-5, "atol": 1e-6}
        torch.testing.assert_close(shared, expected.to(dtype), **tol)
        torch.testing.assert_close(routed, weighted, **tol)
        grad = torch.randn_like(routed)
        actual = torch.autograd.grad((shared, routed), (x, w), (grad, grad))
        gold = torch.autograd.grad((expected.to(dtype), weighted), (x, w), (grad, grad))
        torch.testing.assert_close(actual[0], gold[0], **tol)
        torch.testing.assert_close(actual[1], gold[1], rtol=2e-5, atol=2e-5)

    @pytest.mark.parametrize(("rows", "width"), [(0, 17), (5, 513), (8, 2304)])
    def test_cpu_clamps(self, rows, width):
        # 同时覆盖空专家、上下边界和超过限制的梯度。
        self._evaluate(rows, width, "cpu", torch.float32)

    def test_triton_op_no_hot_path_cpu_fallback(self):
        # 验证 TritonClampedSwiGLUFP32Op 移除热路径动态设备回退（CPU 2D+权重直接报错），同时保留非 2D/无权重功能分流
        x_cpu = torch.randn(4, 32, dtype=torch.float32)
        w_cpu = torch.rand(4, dtype=torch.float32)
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "false"}):
            # 非 2D 与 router_weights=None 属于合法功能分流，走纯 PyTorch 参考
            assert TRITON_CLAMPED_SWIGLU_FP32_ACT(x_cpu, router_weights=None).shape == (4, 16)
            assert TRITON_CLAMPED_SWIGLU_FP32_ACT(x_cpu.unsqueeze(0), router_weights=None).shape == (1, 4, 16)
            # 2D CPU 张量 + router_weights 不再热路径静默回退 CPU（Triton 抛 ValueError/RuntimeError，未装则 require 报错）
            with pytest.raises((NotImplementedError, RuntimeError, ValueError)):
                TRITON_CLAMPED_SWIGLU_FP32_ACT(x_cpu, router_weights=w_cpu)
        # 开启 XTUNER_HF_IMPL=true 时仍实时切回纯 PyTorch oracle
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            out = TRITON_CLAMPED_SWIGLU_FP32_ACT(x_cpu, router_weights=w_cpu)
            assert out.shape == (4, 16) and torch.isfinite(out).all()

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    @pytest.mark.parametrize(("rows", "width"), [(0, 17), (5, 513), (7, 2304)])
    def test_gpu_router_gradient(self, rows, width):
        # 行尾和列尾都要正确掩码，跨多个分块的权重梯度必须保留 FP32。
        self._evaluate(rows, width, "cuda", torch.bfloat16)
