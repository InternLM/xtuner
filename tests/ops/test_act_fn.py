"""The float32 clamped SwiGLU of DeepSeek-V4.1 and the switch that selects it.

TestClampedSwigluFP32
    test_keeps_the_input_dtype_and_the_float32_result_in_bfloat16  bfloat16 输出是 float32 结果舍入一次
    test_clamps_the_gate_and_the_up                                  截断上下限
    test_is_the_native_formula_in_float32                            float32 输入下与原实现逐位相同
    test_differs_from_the_native_formula_in_bfloat16                 bfloat16 下与原实现不同
    test_router_weights_go_into_the_float32_product                  路由权重乘在 float32 的乘积里，梯度流到权重
    test_without_router_weights_nothing_changes                      不给路由权重时结果不变
    test_triton_clamped_swiglu_fp32_kernels_on_cpu_interpreter       Triton CPU 解释器校验融合/非融合前后向核与 NaN 传播
    test_triton_custom_ops_fake_and_compile_contracts                校验 custom_op register_fake、0 行与 fullgraph 编译
    test_triton_cuda_public_entrypoints_eager_and_compile            真 GPU 校验融合/非融合公开入口前反向对齐、oracle 回退与 fullgraph 编译

TestActFnSelection
    test_gated_act_fn_in_fp32_matches_the_fused_function             分开的两路投影与拼接版本逐位相同
    test_gated_act_fn_default_is_unchanged                           不开开关时保持原实现
    test_moe_act_fn_config_builds_the_fp32_variant                   路由专家的配置能选出 float32 版本
    test_moe_act_fn_config_requires_the_limit                        缺 clip_limit 时报错
    test_gated_act_fn_fp32_needs_the_limit                           分开投影的入口缺 clip_limit 时同样报错
"""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError

import xtuner
from xtuner.v1.module_core.decoder_layer.moe_components import MoEActFnConfig
from xtuner.v1.ops.act_fn import (
    TRITON_CLAMPED_SWIGLU_FP32_ACT,
    TritonClampedSwiGLUFP32Op,
    get_gated_act_fn,
    native_clamped_swiglu,
    native_clamped_swiglu_fp32,
    resolve_routed_clamped_swiglu,
)


LIMIT = 10.0


def _reference(fused_x: torch.Tensor) -> torch.Tensor:
    """The float32 computation written out: clamp, ``x * sigmoid(x)``, multiply, round once."""
    gate, up = torch.chunk(fused_x, 2, dim=-1)
    gate = gate.float().clamp(max=LIMIT)
    up = up.float().clamp(min=-LIMIT, max=LIMIT)
    return (gate * torch.sigmoid(gate) * up).to(fused_x.dtype)


class TestClampedSwigluFP32:
    """Float32 版本的 clamped SwiGLU：结果等于 float32 算完再舍入一次，截断生效。"""

    def test_keeps_the_input_dtype_and_the_float32_result_in_bfloat16(self):
        torch.manual_seed(11)
        fused_x = (torch.randn(65, 2 * 48) * 4).to(torch.bfloat16)
        out = native_clamped_swiglu_fp32(fused_x, split_dim=-1, limit=LIMIT)
        assert out.dtype == torch.bfloat16
        # One unit in the last place of bfloat16 at most: ``F.silu`` and ``x * sigmoid(x)`` may differ
        # in the last bit of float32, which a bfloat16 rounding boundary can turn into one ulp.
        torch.testing.assert_close(out.float(), _reference(fused_x).float(), rtol=2**-8, atol=0)

    def test_clamps_the_gate_and_the_up(self):
        fused_x = torch.tensor([[20.0, 20.0, -20.0, -20.0, 20.0, 3.0]])
        out = native_clamped_swiglu_fp32(fused_x, limit=LIMIT)
        gate, up = torch.chunk(fused_x, 2, dim=-1)
        expected = F.silu(gate.clamp(max=LIMIT)) * up.clamp(min=-LIMIT, max=LIMIT)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_is_the_native_formula_in_float32(self):
        torch.manual_seed(5)
        fused_x = torch.randn(33, 2 * 16) * 6
        out = native_clamped_swiglu_fp32(fused_x, limit=LIMIT)
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, native_clamped_swiglu(fused_x, limit=LIMIT), rtol=0, atol=0)

    def test_differs_from_the_native_formula_in_bfloat16(self):
        # In bfloat16 the native formula rounds ``silu`` and the product to eight mantissa bits each;
        # over a few thousand elements the two results are not the same tensor.
        torch.manual_seed(23)
        fused_x = (torch.randn(257, 2 * 64) * 3).to(torch.bfloat16)
        out = native_clamped_swiglu_fp32(fused_x, limit=LIMIT)
        assert not torch.equal(out, native_clamped_swiglu(fused_x, limit=LIMIT))

    def test_router_weights_go_into_the_float32_product(self):
        torch.manual_seed(7)
        fused_x = (torch.randn(9, 2 * 16) * 3).to(torch.bfloat16)
        # A leaf tensor, so the gradient lands on it.
        router_weights = (torch.rand(9, dtype=torch.float32) * 2).requires_grad_(True)
        out = native_clamped_swiglu_fp32(fused_x, limit=LIMIT, router_weights=router_weights)
        gate, up = torch.chunk(fused_x, 2, dim=-1)
        unweighted = F.silu(gate.float().clamp(max=LIMIT)) * up.float().clamp(min=-LIMIT, max=LIMIT)
        torch.testing.assert_close(out, (unweighted * router_weights[:, None]).to(torch.bfloat16), rtol=0, atol=0)
        # The gradient of the weights is the unweighted activation, summed over the intermediate dimension.
        out.float().sum().backward()
        torch.testing.assert_close(router_weights.grad, unweighted.detach().sum(dim=-1), rtol=1e-5, atol=0)

    def test_without_router_weights_nothing_changes(self):
        torch.manual_seed(7)
        fused_x = (torch.randn(9, 2 * 16) * 3).to(torch.bfloat16)
        without = native_clamped_swiglu_fp32(fused_x, limit=LIMIT)
        torch.testing.assert_close(
            native_clamped_swiglu_fp32(fused_x, limit=LIMIT, router_weights=None), without, rtol=0, atol=0
        )

    def test_triton_clamped_swiglu_fp32_kernels_on_cpu_interpreter(self):
        # 通过 Triton CPU 解释器直接跑前/反向两枚 Triton kernel，覆盖跨行列瓦片、限幅边界、
        # 有无 router_weights、仅求 grad_w、NaN 传播以及融合/非融合布局的数值与梯度对齐。
        if not TRITON_CLAMPED_SWIGLU_FP32_ACT.is_available("cuda"):
            pytest.skip("triton clamped_swiglu_fp32 kernels are unavailable")
        repo_root = Path(xtuner.__file__).resolve().parent.parent
        script = """
import torch
import triton
from xtuner.v1.ops.act_fn import get_gated_act_fn, native_clamped_swiglu_fp32
from xtuner.v1.ops.act_fn._clamped_swiglu_triton import (
    _CLAMPED_SWIGLU_COLS,
    _CLAMPED_SWIGLU_ROWS,
    _clamped_swiglu_fp32_bwd_kernel,
    _clamped_swiglu_fp32_fwd_kernel,
)

torch.manual_seed(29)
rows, width, limit = 7, 520, 10.0  # 跨 2 行瓦片 (4) 与 2 列瓦片 (512)
fwd_grid = (triton.cdiv(rows, _CLAMPED_SWIGLU_ROWS), triton.cdiv(width, _CLAMPED_SWIGLU_COLS))
bwd_grid = (triton.cdiv(rows, _CLAMPED_SWIGLU_ROWS),)

# 1) 融合布局 + router_weights（含限幅上/下界与严格越界值）
x_f32 = torch.randn(rows, 2 * width, dtype=torch.float32) * 8.0
x_f32[0, 0] = limit                 # gate == limit（梯度放行）
x_f32[0, 1] = limit + 5.0           # gate > limit（梯度归零）
x_f32[0, width + 0] = limit         # up == limit（梯度放行）
x_f32[0, width + 1] = -limit        # up == -limit（梯度放行）
x_f32[0, width + 2] = limit + 4.0   # up > limit（梯度归零）
x_f32[0, width + 3] = -limit - 4.0  # up < -limit（梯度归零）
w_f32 = torch.rand(rows, dtype=torch.float32) * 1.5
grad_out = torch.randn(rows, width, dtype=torch.float32)

ref_x = x_f32.clone().requires_grad_(True)
ref_w = w_f32.clone().requires_grad_(True)
ref_out = native_clamped_swiglu_fp32(ref_x, limit=limit, router_weights=ref_w)
ref_out.backward(grad_out)

out_triton = torch.empty(rows, width, dtype=torch.float32)
_clamped_swiglu_fp32_fwd_kernel[fwd_grid](
    x_f32, x_f32, w_f32, out_triton,
    2 * width, 2 * width, width, width,
    rows, width, limit,
    HAS_WEIGHTS=True, ROWS=_CLAMPED_SWIGLU_ROWS, COLS=_CLAMPED_SWIGLU_COLS,
)
torch.testing.assert_close(out_triton, ref_out.detach(), rtol=1e-6, atol=1e-6)

dx_triton = torch.empty_like(x_f32)
dw_triton = torch.empty_like(w_f32)
_clamped_swiglu_fp32_bwd_kernel[bwd_grid](
    x_f32, x_f32, w_f32, grad_out, dx_triton, dx_triton, dw_triton,
    2 * width, 2 * width, width, width,
    rows, limit, width=width,
    HAS_WEIGHTS=True, WRITE_GATE_GRAD=True, WRITE_UP_GRAD=True, WRITE_W_GRAD=True,
    ROWS=_CLAMPED_SWIGLU_ROWS, COLS=_CLAMPED_SWIGLU_COLS,
)
torch.testing.assert_close(dx_triton, ref_x.grad, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(dw_triton, ref_w.grad, rtol=1e-5, atol=1e-4)
assert dx_triton[0, 1].item() == 0.0
assert dx_triton[0, width + 2].item() == 0.0
assert dx_triton[0, width + 3].item() == 0.0

# 1b) 仅求 grad_w（WRITE_GATE_GRAD=False, WRITE_UP_GRAD=False）
dw_only = torch.empty_like(w_f32)
_clamped_swiglu_fp32_bwd_kernel[bwd_grid](
    x_f32, x_f32, w_f32, grad_out, grad_out, grad_out, dw_only,
    2 * width, 2 * width, width, width,
    rows, limit, width=width,
    HAS_WEIGHTS=True, WRITE_GATE_GRAD=False, WRITE_UP_GRAD=False, WRITE_W_GRAD=True,
    ROWS=_CLAMPED_SWIGLU_ROWS, COLS=_CLAMPED_SWIGLU_COLS,
)
assert torch.equal(dw_only, dw_triton)

# 2) 融合布局 BF16 + router_weights（CPU 解释器 fp32->bf16 按截断舍入，容差放宽至 1 ULP）
x_bf16 = x_f32.to(torch.bfloat16)
grad_bf16 = grad_out.to(torch.bfloat16)
ref_xb = x_bf16.clone().requires_grad_(True)
ref_wb = w_f32.clone().requires_grad_(True)
ref_ob = native_clamped_swiglu_fp32(ref_xb, limit=limit, router_weights=ref_wb)
ref_ob.backward(grad_bf16)

out_bf16 = torch.empty(rows, width, dtype=torch.bfloat16)
_clamped_swiglu_fp32_fwd_kernel[fwd_grid](
    x_bf16, x_bf16, w_f32, out_bf16,
    2 * width, 2 * width, width, width,
    rows, width, limit,
    HAS_WEIGHTS=True, ROWS=_CLAMPED_SWIGLU_ROWS, COLS=_CLAMPED_SWIGLU_COLS,
)
torch.testing.assert_close(out_bf16.float(), ref_ob.detach().float(), rtol=2**-7, atol=1e-2)

dx_bf16 = torch.empty_like(x_bf16)
dw_bf16 = torch.empty_like(w_f32)
_clamped_swiglu_fp32_bwd_kernel[bwd_grid](
    x_bf16, x_bf16, w_f32, grad_bf16, dx_bf16, dx_bf16, dw_bf16,
    2 * width, 2 * width, width, width,
    rows, limit, width=width,
    HAS_WEIGHTS=True, WRITE_GATE_GRAD=True, WRITE_UP_GRAD=True, WRITE_W_GRAD=True,
    ROWS=_CLAMPED_SWIGLU_ROWS, COLS=_CLAMPED_SWIGLU_COLS,
)
torch.testing.assert_close(dx_bf16.float(), ref_xb.grad.float(), rtol=2**-7, atol=1e-2)
torch.testing.assert_close(dw_bf16, ref_wb.grad, rtol=1e-4, atol=1e-3)
assert dx_bf16[0, 1].item() == 0.0 and dx_bf16[0, width + 2].item() == 0.0

# 3) 非融合布局（shared experts / MoEMLP，HAS_WEIGHTS=False）
gate_f32 = x_f32[:, :width].contiguous()
up_f32 = x_f32[:, width:].contiguous()
ref_g = gate_f32.clone().requires_grad_(True)
ref_u = up_f32.clone().requires_grad_(True)
ref_unfused = get_gated_act_fn("silu", limit, act_in_fp32=True)(ref_g, ref_u)
ref_unfused.backward(grad_out)

out_unfused = torch.empty(rows, width, dtype=torch.float32)
_clamped_swiglu_fp32_fwd_kernel[fwd_grid](
    gate_f32, up_f32, gate_f32, out_unfused,
    width, width, width, 0,
    rows, width, limit,
    HAS_WEIGHTS=False, ROWS=_CLAMPED_SWIGLU_ROWS, COLS=_CLAMPED_SWIGLU_COLS,
)
torch.testing.assert_close(out_unfused, ref_unfused.detach(), rtol=1e-6, atol=1e-6)

dg_triton = torch.empty_like(gate_f32)
du_triton = torch.empty_like(up_f32)
_clamped_swiglu_fp32_bwd_kernel[bwd_grid](
    gate_f32, up_f32, gate_f32, grad_out, dg_triton, du_triton, grad_out,
    width, width, width, 0,
    rows, limit, width=width,
    HAS_WEIGHTS=False, WRITE_GATE_GRAD=True, WRITE_UP_GRAD=True, WRITE_W_GRAD=False,
    ROWS=_CLAMPED_SWIGLU_ROWS, COLS=_CLAMPED_SWIGLU_COLS,
)
torch.testing.assert_close(dg_triton, ref_g.grad, rtol=1e-5, atol=1e-5)
torch.testing.assert_close(du_triton, ref_u.grad, rtol=1e-5, atol=1e-5)

# 4) NaN 传播契约：PropagateNan.ALL 确保 NaN 不被 tl.minimum/maximum 静默吞为 limit
nan_x = torch.tensor([[float("nan"), 10.0, 1.0, float("nan")], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
nan_w = torch.tensor([0.5, 0.5], dtype=torch.float32)
nan_out = torch.empty(2, 2, dtype=torch.float32)
_clamped_swiglu_fp32_fwd_kernel[(1, 1)](
    nan_x, nan_x, nan_w, nan_out,
    4, 4, 2, 2,
    2, 2, limit,
    HAS_WEIGHTS=True, ROWS=_CLAMPED_SWIGLU_ROWS, COLS=_CLAMPED_SWIGLU_COLS,
)
assert torch.isnan(nan_out[0, 0]) and torch.isnan(nan_out[0, 1])
assert torch.isfinite(nan_out[1]).all()
nan_dx = torch.empty_like(nan_x)
nan_dw = torch.empty_like(nan_w)
_clamped_swiglu_fp32_bwd_kernel[(1,)](
    nan_x, nan_x, nan_w, torch.ones(2, 2), nan_dx, nan_dx, nan_dw,
    4, 4, 2, 2,
    2, limit, width=2,
    HAS_WEIGHTS=True, WRITE_GATE_GRAD=True, WRITE_UP_GRAD=True, WRITE_W_GRAD=True,
    ROWS=_CLAMPED_SWIGLU_ROWS, COLS=_CLAMPED_SWIGLU_COLS,
)
assert nan_dx[0, 0].item() == 0.0 and nan_dx[0, 3].item() == 0.0 and torch.isnan(nan_dw[0])
print("OK")
"""
        env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
        env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=300
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "OK" in result.stdout

    def test_triton_custom_ops_fake_and_compile_contracts(self):
        # 校验 custom_op 的 Meta(register_fake) / register_autograd 契约（含 0 行、3D、1D+标量权重、可选 grad）
        # 以及 fullgraph=True 动态编译无 graph break。
        if not TRITON_CLAMPED_SWIGLU_FP32_ACT.is_available("cuda"):
            pytest.skip("triton clamped_swiglu_fp32 custom ops are unavailable")
        resolve_routed_clamped_swiglu()
        from xtuner.v1.ops.act_fn._clamped_swiglu_triton import (
            _clamped_swiglu_fp32_cuda as fused_op,
        )
        from xtuner.v1.ops.act_fn._clamped_swiglu_triton import (
            _clamped_swiglu_fp32_unfused_cuda as unfused_op,
        )

        # 2D + router_weights
        fx = torch.empty((12, 32), dtype=torch.bfloat16, device="meta", requires_grad=True)
        fw = torch.empty((12,), dtype=torch.float32, device="meta", requires_grad=True)
        out = fused_op(fx, fw, LIMIT)
        assert out.shape == (12, 16) and out.dtype == torch.bfloat16 and out.is_meta
        out.sum().backward()
        assert fx.grad is not None and fx.grad.shape == (12, 32)
        assert fw.grad is not None and fw.grad.shape == (12,)

        # 0 行输入（EP 空分片）
        fx0 = torch.empty((0, 32), dtype=torch.bfloat16, device="meta", requires_grad=True)
        fw0 = torch.empty((0,), dtype=torch.float32, device="meta", requires_grad=True)
        out0 = fused_op(fx0, fw0, LIMIT)
        assert out0.shape == (0, 16) and out0.grad_fn is not None
        out0.sum().backward()
        assert fx0.grad is not None and fx0.grad.shape == (0, 32)
        assert fw0.grad is not None and fw0.grad.shape == (0,)

        # 仅 router_weights.requires_grad=True & 无 router_weights
        fx_ng = torch.empty((6, 16), dtype=torch.bfloat16, device="meta", requires_grad=False)
        fw_g = torch.empty((6,), dtype=torch.float32, device="meta", requires_grad=True)
        out_w = fused_op(fx_ng, fw_g, LIMIT)
        out_w.sum().backward()
        assert fx_ng.grad is None and fw_g.grad is not None and fw_g.grad.shape == (6,)

        fx_nw = torch.empty((2, 5, 16), dtype=torch.bfloat16, device="meta", requires_grad=True)
        out_nw = fused_op(fx_nw, None, LIMIT)
        assert out_nw.shape == (2, 5, 8)
        out_nw.sum().backward()
        assert fx_nw.grad is not None and fx_nw.grad.shape == (2, 5, 16)

        # 1D + 0-d 标量权重
        fx1 = torch.empty((16,), dtype=torch.bfloat16, device="meta", requires_grad=True)
        fw1 = torch.empty((), dtype=torch.float32, device="meta", requires_grad=True)
        out1 = fused_op(fx1, fw1, LIMIT)
        assert out1.shape == (8,)
        out1.sum().backward()
        assert fx1.grad is not None and fw1.grad is not None and fw1.grad.shape == ()

        # 非融合（shared experts）及仅单路 requires_grad
        fg = torch.empty((2, 5, 16), dtype=torch.bfloat16, device="meta", requires_grad=True)
        fu = torch.empty((2, 5, 16), dtype=torch.bfloat16, device="meta", requires_grad=True)
        out_u = unfused_op(fg, fu, LIMIT)
        assert out_u.shape == (2, 5, 16) and out_u.dtype == torch.bfloat16
        out_u.sum().backward()
        assert fg.grad is not None and fg.grad.shape == (2, 5, 16)
        assert fu.grad is not None and fu.grad.shape == (2, 5, 16)

        fg_only = torch.empty((4, 16), dtype=torch.bfloat16, device="meta", requires_grad=True)
        fu_ng = torch.empty((4, 16), dtype=torch.bfloat16, device="meta", requires_grad=False)
        out_u2 = unfused_op(fg_only, fu_ng, LIMIT)
        out_u2.sum().backward()
        assert fg_only.grad is not None and fu_ng.grad is None

        compiled_fused = torch.compile(native_clamped_swiglu_fp32, fullgraph=True, dynamic=True)
        cx = torch.randn(8, 32, dtype=torch.float32, requires_grad=True)
        cw = torch.rand(8, dtype=torch.float32, requires_grad=True)
        out_c = compiled_fused(cx, limit=LIMIT, router_weights=cw)
        torch.testing.assert_close(
            out_c, native_clamped_swiglu_fp32(cx, limit=LIMIT, router_weights=cw), rtol=1e-6, atol=1e-6
        )
        out_c.sum().backward()

        compiled_unfused = torch.compile(get_gated_act_fn("silu", LIMIT, act_in_fp32=True), fullgraph=True, dynamic=True)
        cg = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
        cu = torch.randn(4, 16, dtype=torch.float32, requires_grad=True)
        out_cu = compiled_unfused(cg, cu)
        torch.testing.assert_close(
            out_cu, get_gated_act_fn("silu", LIMIT, act_in_fp32=True)(cg, cu), rtol=1e-6, atol=1e-6
        )
        out_cu.sum().backward()

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    def test_triton_cuda_public_entrypoints_eager_and_compile(self):
        # 通过真实公开入口在 CUDA 上实跑融合/非融合前反向、0 行空输入、非连续张量、限幅边界、
        # XTUNER_HF_IMPL 实时回退及 torch.compile(fullgraph=True, dynamic=True)。
        if not TRITON_CLAMPED_SWIGLU_FP32_ACT.is_available("cuda"):
            pytest.skip("triton clamped_swiglu_fp32 custom ops are unavailable")

        torch.manual_seed(41)
        rows, width = 7, 520  # 跨行/列 Triton 瓦片边界

        # 1) 融合入口 native_clamped_swiglu_fp32（BF16 + FP32 router_weights + 限幅边界）
        x_cpu = (torch.randn(rows, 2 * width, dtype=torch.float32) * 8.0).to(torch.bfloat16)
        x_cpu[0, 0] = LIMIT
        x_cpu[0, 1] = LIMIT + 5.0
        x_cpu[0, width + 2] = LIMIT + 4.0
        x_cpu[0, width + 3] = -LIMIT - 4.0
        w_cpu = torch.rand(rows, dtype=torch.float32) * 1.5
        grad_cpu = torch.randn(rows, width, dtype=torch.bfloat16)

        ref_x = x_cpu.clone().requires_grad_(True)
        ref_w = w_cpu.clone().requires_grad_(True)
        ref_out = native_clamped_swiglu_fp32(ref_x, limit=LIMIT, router_weights=ref_w)
        ref_out.backward(grad_cpu)

        x_cuda = x_cpu.cuda().requires_grad_(True)
        w_cuda = w_cpu.cuda().requires_grad_(True)
        out_cuda = native_clamped_swiglu_fp32(x_cuda, limit=LIMIT, router_weights=w_cuda)
        out_cuda.backward(grad_cpu.cuda())

        torch.testing.assert_close(out_cuda.cpu(), ref_out.detach(), rtol=2**-7, atol=1e-2)
        torch.testing.assert_close(x_cuda.grad.cpu(), ref_x.grad, rtol=2**-7, atol=1e-2)
        torch.testing.assert_close(w_cuda.grad.cpu(), ref_w.grad, rtol=1e-4, atol=1e-3)
        assert x_cuda.grad[0, 1].item() == 0.0
        assert x_cuda.grad[0, width + 2].item() == 0.0
        assert x_cuda.grad[0, width + 3].item() == 0.0

        # 1b) 无 router_weights + 3D 非连续输入 + 0 行空输入
        x3_cpu = torch.randn(2, 5, 2 * width, dtype=torch.bfloat16).transpose(0, 1)
        assert not x3_cpu.is_contiguous()
        x3_ref = x3_cpu.clone().requires_grad_(True)
        out3_ref = native_clamped_swiglu_fp32(x3_ref, limit=LIMIT)
        out3_ref.sum().backward()
        x3_cuda = x3_cpu.cuda().requires_grad_(True)
        out3_cuda = native_clamped_swiglu_fp32(x3_cuda, limit=LIMIT)
        out3_cuda.sum().backward()
        torch.testing.assert_close(out3_cuda.cpu(), out3_ref.detach(), rtol=2**-7, atol=1e-2)
        torch.testing.assert_close(x3_cuda.grad.cpu(), x3_ref.grad, rtol=2**-7, atol=1e-2)

        x0 = torch.empty((0, 2 * width), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w0 = torch.empty((0,), device="cuda", dtype=torch.float32, requires_grad=True)
        out0 = native_clamped_swiglu_fp32(x0, limit=LIMIT, router_weights=w0)
        assert out0.shape == (0, width)
        out0.sum().backward()
        assert x0.grad is not None and x0.grad.shape == (0, 2 * width)
        assert w0.grad is not None and w0.grad.shape == (0,)

        # 2) 非融合入口 get_gated_act_fn("silu", LIMIT, act_in_fp32=True) & TritonClampedSwiGLUFP32Op.call_split
        unfused_fn = get_gated_act_fn("silu", LIMIT, act_in_fp32=True)
        g_cpu = x_cpu[:, :width].contiguous()
        u_cpu = x_cpu[:, width:].contiguous()
        ref_g = g_cpu.clone().requires_grad_(True)
        ref_u = u_cpu.clone().requires_grad_(True)
        ref_unfused = unfused_fn(ref_g, ref_u)
        ref_unfused.backward(grad_cpu)

        g_cuda = g_cpu.cuda().requires_grad_(True)
        u_cuda = u_cpu.cuda().requires_grad_(True)
        out_unfused = unfused_fn(g_cuda, u_cuda)
        out_unfused.backward(grad_cpu.cuda())
        torch.testing.assert_close(out_unfused.cpu(), ref_unfused.detach(), rtol=2**-7, atol=1e-2)
        torch.testing.assert_close(g_cuda.grad.cpu(), ref_g.grad, rtol=2**-7, atol=1e-2)
        torch.testing.assert_close(u_cuda.grad.cpu(), ref_u.grad, rtol=2**-7, atol=1e-2)

        # XTUNER_HF_IMPL=true 实时切回 PyTorch oracle
        op = TritonClampedSwiGLUFP32Op(limit=LIMIT)
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            oracle_fused = op(x_cuda.detach(), router_weights=w_cuda.detach())
            oracle_split = op.call_split(g_cuda.detach(), u_cuda.detach())
        torch.testing.assert_close(oracle_fused.cpu(), ref_out.detach(), rtol=0, atol=0)
        torch.testing.assert_close(oracle_split.cpu(), ref_unfused.detach(), rtol=0, atol=0)

        # 3) 真 CUDA 上 torch.compile(fullgraph=True, dynamic=True) 无断图且与 Eager 一致
        compiled_fused = torch.compile(native_clamped_swiglu_fp32, fullgraph=True, dynamic=True)
        cx = x_cpu.cuda().requires_grad_(True)
        cw = w_cpu.cuda().requires_grad_(True)
        out_cf = compiled_fused(cx, limit=LIMIT, router_weights=cw)
        out_cf.backward(grad_cpu.cuda())
        torch.testing.assert_close(out_cf.detach(), out_cuda.detach(), rtol=0, atol=0)
        torch.testing.assert_close(cx.grad, x_cuda.grad, rtol=0, atol=0)
        torch.testing.assert_close(cw.grad, w_cuda.grad, rtol=0, atol=0)

        compiled_unfused = torch.compile(unfused_fn, fullgraph=True, dynamic=True)
        cg = g_cpu.cuda().requires_grad_(True)
        cu = u_cpu.cuda().requires_grad_(True)
        out_cu = compiled_unfused(cg, cu)
        out_cu.backward(grad_cpu.cuda())
        torch.testing.assert_close(out_cu.detach(), out_unfused.detach(), rtol=0, atol=0)
        torch.testing.assert_close(cg.grad, g_cuda.grad, rtol=0, atol=0)
        torch.testing.assert_close(cu.grad, u_cuda.grad, rtol=0, atol=0)

        # 4) 非连续转置输入在 torch.compile(fullgraph=True) 下与 fake 步长一致（前反向无 stride 冲突且与 Eager 0-bit 一致）
        tx_cpu = torch.randn(3, 5, 2 * width, dtype=torch.bfloat16).transpose(0, 1)
        tw_cpu = torch.rand(3, 5, dtype=torch.float32).transpose(0, 1)
        assert not tx_cpu.is_contiguous() and not tw_cpu.is_contiguous()
        tx_eag = tx_cpu.cuda().requires_grad_(True)
        tw_eag = tw_cpu.cuda().requires_grad_(True)
        out_te = native_clamped_swiglu_fp32(tx_eag, limit=LIMIT, router_weights=tw_eag)
        out_te.sum().backward()

        tx = tx_cpu.cuda().requires_grad_(True)
        tw = tw_cpu.cuda().requires_grad_(True)
        out_tc = compiled_fused(tx, limit=LIMIT, router_weights=tw)
        assert out_tc.is_contiguous()
        out_tc.sum().backward()
        torch.testing.assert_close(out_tc.detach(), out_te.detach(), rtol=0, atol=0)
        torch.testing.assert_close(tx.grad, tx_eag.grad, rtol=0, atol=0)
        torch.testing.assert_close(tw.grad, tw_eag.grad, rtol=0, atol=0)

        tg_eag = tx_cpu[..., :width].cuda().requires_grad_(True)
        tu_eag = tx_cpu[..., width:].cuda().requires_grad_(True)
        out_tue = unfused_fn(tg_eag, tu_eag)
        out_tue.sum().backward()

        tg = tx_cpu[..., :width].cuda().requires_grad_(True)
        tu = tx_cpu[..., width:].cuda().requires_grad_(True)
        out_tu = compiled_unfused(tg, tu)
        assert out_tu.is_contiguous()
        out_tu.sum().backward()
        torch.testing.assert_close(out_tu.detach(), out_tue.detach(), rtol=0, atol=0)
        torch.testing.assert_close(tg.grad, tg_eag.grad, rtol=0, atol=0)
        torch.testing.assert_close(tu.grad, tu_eag.grad, rtol=0, atol=0)

        # 5) NaN 传播契约：有效 gate/up 为 NaN 时不得被 tl.minimum/maximum 静默吞为有限值
        nan_x_cpu = torch.tensor(
            [[float("nan"), 10.0, 1.0, float("nan")], [1.0, 2.0, 3.0, 4.0]], dtype=torch.float32
        )
        nan_w_cpu = torch.tensor([0.5, 0.5], dtype=torch.float32)
        ref_nx = nan_x_cpu.clone().requires_grad_(True)
        ref_nw = nan_w_cpu.clone().requires_grad_(True)
        ref_nout = native_clamped_swiglu_fp32(ref_nx, limit=LIMIT, router_weights=ref_nw)
        ref_nout.sum().backward()

        nx = nan_x_cpu.cuda().requires_grad_(True)
        nw = nan_w_cpu.cuda().requires_grad_(True)
        nout = native_clamped_swiglu_fp32(nx, limit=LIMIT, router_weights=nw)
        nout.sum().backward()
        assert torch.isnan(nout[0, 0]) and torch.isnan(nout[0, 1])
        assert torch.equal(torch.isnan(nx.grad.cpu()), torch.isnan(ref_nx.grad))
        assert torch.equal(torch.isnan(nw.grad.cpu()), torch.isnan(ref_nw.grad))
        assert nx.grad[0, 0].item() == 0.0 and nx.grad[0, 3].item() == 0.0


class TestActFnSelection:
    """选出 float32 版本的三个入口：分开投影的激活函数、路由专家的配置。"""

    def test_gated_act_fn_in_fp32_matches_the_fused_function(self):
        torch.manual_seed(3)
        gate = (torch.randn(19, 24) * 5).to(torch.bfloat16)
        up = (torch.randn(19, 24) * 5).to(torch.bfloat16)
        out = get_gated_act_fn("silu", LIMIT, act_in_fp32=True)(gate, up)
        fused = native_clamped_swiglu_fp32(torch.cat([gate, up], dim=-1), limit=LIMIT)
        torch.testing.assert_close(out, fused, rtol=0, atol=0)

    def test_gated_act_fn_default_is_unchanged(self):
        torch.manual_seed(3)
        gate = (torch.randn(19, 24) * 5).to(torch.bfloat16)
        up = (torch.randn(19, 24) * 5).to(torch.bfloat16)
        out = get_gated_act_fn("silu", LIMIT)(gate, up)
        fused = native_clamped_swiglu(torch.cat([gate, up], dim=-1), limit=LIMIT)
        torch.testing.assert_close(out, fused, rtol=0, atol=0)

    def test_moe_act_fn_config_builds_the_fp32_variant(self):
        torch.manual_seed(3)
        fused_x = (torch.randn(19, 2 * 24) * 5).to(torch.bfloat16)
        out = MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=LIMIT).build()(fused_x, split_dim=-1)
        torch.testing.assert_close(out, native_clamped_swiglu_fp32(fused_x, limit=LIMIT), rtol=0, atol=0)

    def test_moe_act_fn_config_requires_the_limit(self):
        with pytest.raises(ValidationError):
            MoEActFnConfig(act_type="clamped_swiglu_fp32")

    def test_gated_act_fn_fp32_needs_the_limit(self):
        # Without a limit there is nothing to compute in float32: an error, not a silently ignored flag.
        with pytest.raises(ValueError, match="act_in_fp32 needs a swiglu_limit"):
            get_gated_act_fn("silu", None, act_in_fp32=True)
        assert get_gated_act_fn("silu", None) is not None
