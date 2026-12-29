"""FP8 TileWise-Activation / BlockWise-Weight Grouped GEMM L1 算子契约与一致性 Good Tests。

- TestFP8GroupGemmResolversAndContracts
  - test_float8_group_gemm_abc_and_concrete_subclasses  Float8GroupGemmOp 为 OpBackend ABC 子类，三个具体后端均显式继承
  - test_resolver_build_time_validation_and_hf_oracle  构建期拦截 deep_gemm、BF16 后端与缺失 adaptive_gemm；auto 安全回退 torch 并支持实时 oracle
- TestTorchFP8GroupGemmDualInputPaths
  - test_plain_bf16_and_float8_tensor_fwd_bwd_parity_on_cpu  CPU 上验证普通权重与 Float8Tensor/FSDP2 切片路径前反向及 0-token 专家梯度一致
  - test_zero_token_dispatch_preserves_autograd_and_zero_weight_grad  0-token 输入保持 grad_fn 连通与全零权重梯度
- TestTorchFP8GroupGemmConformance
  - 继承 OpConformanceSuite 全部 9 项门禁（CPU 上验证 TorchFloat8BlockGroupGemmOp 相对独立 FP64 块量化数学真值的 O1/O2 与 Gate 1~7）
- TestAdaptiveGemmFP8GroupGemmConformance
  - 继承 OpConformanceSuite 全部 9 项门禁（GPU 上验证 AdaptiveGemmFloat8GroupGemmOp 相对 FP64/Torch Oracle 的 O1/O2 与 Gate 1~7）
  - test_adaptive_gemm_matches_torch_fp8_oracle_fwd_and_bwd  验证普通权重、Float8Tensor 与兼容别名 fp8_gmm_weight_per_block_act_per_tile 前反向一致
"""

from __future__ import annotations

import os
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch

from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite
from xtuner.v1.float8.float8_gmm_tile_wise import (
    fp8_gmm_weight_per_block_act_per_tile,
    slice_weight,
    view_weight,
    weight_to_per_block_float8_dynamic,
)
from xtuner.v1.ops.moe import (
    ADAPTIVE_GEMM_DEP,
    ADAPTIVE_GEMM_FP8_GROUP_GEMM,
    DEEP_GEMM_FP8_GROUP_GEMM,
    TORCH_FP8_GROUP_GEMM,
    AdaptiveGemmFloat8GroupGemmOp,
    DeepGemmFloat8GroupGemmOp,
    Float8GroupGemmOp,
    TorchFloat8BlockGroupGemmOp,
    resolve_fp8_group_gemm_op,
)
from xtuner.v1.ops_core.base import OpBackend


def _make_fp8_gg_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(707)
    x = (torch.randn(20, 128, device=device, dtype=torch.float32) * 0.5).to(dtype).requires_grad_(True)
    w = (torch.randn(3, 128, 128, device=device, dtype=torch.float32) * 0.1).to(dtype).requires_grad_(True)
    tokens_per_expert = torch.tensor([8, 0, 12], device=device, dtype=torch.int64)
    return x, w, tokens_per_expert


def _fp64_block_fp8_group_gemm_gold(x: torch.Tensor, w: torch.Tensor, tokens_per_expert: torch.Tensor) -> torch.Tensor:
    """独立 FP64 规格参考：1x128 激活 tile + 128x128 权重 block FP8-E4M3 量化反量化 + STE 逐专家乘。"""
    block = 128
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    eps = 1e-12

    xd = x.double()
    wd = w.double()
    rows, din = xd.shape
    ne, dout, _ = wd.shape
    if rows == 0:
        return xd.new_empty((0, dout)) + xd.sum() * 0.0 + wd.sum() * 0.0

    # 1x128 激活 tile 量化反量化（带 STE 直通梯度）
    x_blocks = xd.view(rows, din // block, block)
    x_scale = (x_blocks.abs().amax(dim=-1, keepdim=True).clamp_min(eps) / fp8_max).float().double()
    x_deq = ((x_blocks / x_scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).double() * x_scale).reshape(
        rows, din
    )
    x_ste = xd + (x_deq - xd).detach()

    # 128x128 权重 block 量化反量化（带 STE 直通梯度）
    w_blocks = wd.view(ne, dout // block, block, din // block, block)
    w_scale = (w_blocks.abs().amax(dim=(2, 4), keepdim=True).clamp_min(eps) / fp8_max).float().double()
    w_deq = ((w_blocks / w_scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).double() * w_scale).reshape(
        ne, dout, din
    )
    w_ste = wd + (w_deq - wd).detach()

    outs: list[torch.Tensor] = []
    cursor = 0
    for e, cnt in enumerate(tokens_per_expert.detach().cpu().tolist()):
        c = int(cnt)
        if c > 0:
            outs.append(x_ste[cursor : cursor + c] @ w_ste[e].transpose(0, 1))
            cursor += c
    return torch.cat(outs, dim=0)


class TestFP8GroupGemmResolversAndContracts:
    """验证 Float8GroupGemmOp ABC 契约、构建期静态校验与 auto/HF oracle 解析行为。"""

    def test_float8_group_gemm_abc_and_concrete_subclasses(self) -> None:
        # 验证 Float8GroupGemmOp 为不可实例化 ABC 且三个具体实现均显式继承并指向 Torch oracle
        assert issubclass(Float8GroupGemmOp, OpBackend)
        with pytest.raises(TypeError):
            Float8GroupGemmOp()  # type: ignore[abstract]
        for cls, inst in (
            (TorchFloat8BlockGroupGemmOp, TORCH_FP8_GROUP_GEMM),
            (AdaptiveGemmFloat8GroupGemmOp, ADAPTIVE_GEMM_FP8_GROUP_GEMM),
            (DeepGemmFloat8GroupGemmOp, DEEP_GEMM_FP8_GROUP_GEMM),
        ):
            assert issubclass(cls, Float8GroupGemmOp)
            assert isinstance(inst, Float8GroupGemmOp)
            assert inst.oracle_op() is TORCH_FP8_GROUP_GEMM

    def test_resolver_build_time_validation_and_hf_oracle(self) -> None:
        # 验证构建期拦截 deep_gemm、BF16-only 后端与缺包/非 CUDA adaptive_gemm；auto 安全回退 torch
        # 示例:
        #   resolve_fp8_group_gemm_op("deep_gemm", device="cuda") -> RuntimeError (Stage 2 占位槽位)
        #   resolve_fp8_group_gemm_op("triton", device="cuda") -> RuntimeError (BF16-only 后端)
        #   resolve_fp8_group_gemm_op("auto", device="cpu") -> TORCH_FP8_GROUP_GEMM
        assert DEEP_GEMM_FP8_GROUP_GEMM.is_available("cuda") is False
        assert DEEP_GEMM_FP8_GROUP_GEMM.is_available("cpu") is False
        with pytest.raises(RuntimeError, match="Stage 3"):
            resolve_fp8_group_gemm_op("deep_gemm", device="cuda", respect_hf_oracle=False)

        for bf16_only in ("triton", "cutlass", "npu"):
            with pytest.raises(RuntimeError, match="BF16-only"):
                resolve_fp8_group_gemm_op(cast(Any, bf16_only), device="cuda", respect_hf_oracle=False)

        with pytest.raises(RuntimeError, match="cuda"):
            resolve_fp8_group_gemm_op("adaptive_gemm", device="cpu", respect_hf_oracle=False)

        # 屏蔽 adaptive_gemm：显式指定抛 RuntimeError，auto 回退 TORCH_FP8_GROUP_GEMM
        with patch.object(ADAPTIVE_GEMM_DEP, "_loaded", True), patch.object(ADAPTIVE_GEMM_DEP, "_module", None):
            assert ADAPTIVE_GEMM_FP8_GROUP_GEMM.is_available("cuda") is False
            with pytest.raises(RuntimeError, match="adaptive_gemm"):
                resolve_fp8_group_gemm_op("adaptive_gemm", device="cuda", respect_hf_oracle=False)
            assert resolve_fp8_group_gemm_op("auto", device="cuda", respect_hf_oracle=False) is TORCH_FP8_GROUP_GEMM

        # 模拟 adaptive_gemm 可用：CUDA 下 auto 选 ADAPTIVE_GEMM_FP8_GROUP_GEMM，XTUNER_HF_IMPL=true 切回 Torch oracle
        with (
            patch.object(ADAPTIVE_GEMM_DEP, "_loaded", True),
            patch.object(ADAPTIVE_GEMM_DEP, "_module", object()),
        ):
            with patch.dict(os.environ, {"XTUNER_HF_IMPL": "false"}):
                assert resolve_fp8_group_gemm_op("auto", device="cuda") is ADAPTIVE_GEMM_FP8_GROUP_GEMM
                assert resolve_fp8_group_gemm_op("auto", device="cpu") is TORCH_FP8_GROUP_GEMM
            with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
                assert resolve_fp8_group_gemm_op("adaptive_gemm", device="cuda") is TORCH_FP8_GROUP_GEMM
                assert (
                    resolve_fp8_group_gemm_op("adaptive_gemm", device="cuda", respect_hf_oracle=False)
                    is ADAPTIVE_GEMM_FP8_GROUP_GEMM
                )


class TestTorchFP8GroupGemmDualInputPaths:
    """验证 TorchFloat8BlockGroupGemmOp 对普通 BF16/FP32 与 Float8Tensor/FSDP2 双输入形态的前反向一致。"""

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_plain_bf16_and_float8_tensor_fwd_bwd_parity_on_cpu(self, dtype: torch.dtype) -> None:
        # 验证同一组权重经普通张量与 Float8Tensor(动态量化/FSDP2 slice+view)两条路径的前向与 (dx, dw) 梯度一致
        # 示例:
        #   tokens_per_expert = [5, 0, 7]（含 0-token 专家 1）
        #   plain path:  TORCH_FP8_GROUP_GEMM(x, w, tokens_per_expert)
        #   fp8 path:    TORCH_FP8_GROUP_GEMM(x, weight_to_per_block_float8_dynamic(w), tokens_per_expert)
        #   期望: 两路径输出逐位接近，dx/dw 均有限非零且专家 1 的 dw[1] 精确为 0
        torch.manual_seed(11)
        x_base = torch.randn(12, 128, dtype=dtype) * 0.5
        w_base = torch.randn(3, 128, 128, dtype=dtype) * 0.1
        counts = torch.tensor([5, 0, 7], dtype=torch.int64)
        grad_out = torch.randn(12, 128, dtype=dtype)

        x_plain = x_base.clone().requires_grad_(True)
        w_plain = w_base.clone().requires_grad_(True)
        y_plain = TORCH_FP8_GROUP_GEMM(x_plain, w_plain, counts)
        y_plain.backward(grad_out)

        x_fp8 = x_base.clone().requires_grad_(True)
        w_fp8_master = w_base.clone().requires_grad_(True)
        w_fp8 = weight_to_per_block_float8_dynamic.apply(w_fp8_master, torch.float8_e4m3fn, 128)
        y_fp8 = TORCH_FP8_GROUP_GEMM(x_fp8, w_fp8, counts)
        y_fp8.backward(grad_out)

        torch.testing.assert_close(y_fp8, y_plain, atol=1e-5, rtol=1e-5)
        assert x_plain.grad is not None and x_fp8.grad is not None
        assert w_plain.grad is not None and w_fp8_master.grad is not None
        torch.testing.assert_close(x_fp8.grad, x_plain.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(w_fp8_master.grad, w_plain.grad, atol=1e-5, rtol=1e-5)
        assert torch.all(w_fp8_master.grad[1] == 0)
        assert w_fp8_master.grad[0].abs().sum().item() > 0 and w_fp8_master.grad[2].abs().sum().item() > 0

        # 模拟 FSDP2 预填充扁平 Float8Tensor -> slice_weight -> view_weight 链路反向无 __torch_dispatch__ 异常
        w_padded = torch.cat([w_base.reshape(3 * 128, 128), torch.zeros(128, 128, dtype=dtype)], dim=0)
        w_padded_param = w_padded.clone().requires_grad_(True)
        w_padded_fp8 = weight_to_per_block_float8_dynamic.apply(
            w_padded_param.view(4, 128, 128), torch.float8_e4m3fn, 128
        )
        # 还原为 FSDP2 all-gather 后的 2D 扁平 Float8Tensor (512, 128) + scale (4, 1)
        flat_fp8 = type(w_padded_fp8)(
            w_padded_fp8._data.reshape(4 * 128, 128),
            w_padded_fp8._scale.reshape(4, 1),
            dtype,
            w_padded_fp8._scaling_granularity,
            w_padded_fp8._group_size,
        )
        flat_fp8.requires_grad_(True)
        sliced = slice_weight.apply(flat_fp8, (3, 128, 128))
        viewed = view_weight.apply(sliced, (3, 128, 128))
        x_fsdp = x_base.clone().requires_grad_(True)
        y_fsdp = TORCH_FP8_GROUP_GEMM(x_fsdp, viewed, counts)
        y_fsdp.backward(grad_out)
        torch.testing.assert_close(y_fsdp, y_plain, atol=1e-5, rtol=1e-5)
        assert flat_fp8.grad is not None and flat_fp8.grad.shape == (4 * 128, 128)
        assert torch.all(flat_fp8.grad[3 * 128 :] == 0)

    def test_zero_token_dispatch_preserves_autograd_and_zero_weight_grad(self) -> None:
        # 验证 0-token 调度时普通权重与 Float8Tensor 两条路径均返回 (0, dout)、带 grad_fn 且 dw 全零
        counts = torch.tensor([0, 0], dtype=torch.int64)
        for use_fp8_tensor in (False, True):
            x = torch.empty(0, 128, dtype=torch.bfloat16, requires_grad=True)
            w_master = torch.randn(2, 128, 128, dtype=torch.bfloat16, requires_grad=True)
            w_in = (
                weight_to_per_block_float8_dynamic.apply(w_master, torch.float8_e4m3fn, 128)
                if use_fp8_tensor
                else w_master
            )
            out = TORCH_FP8_GROUP_GEMM(x, w_in, counts)
            assert out.shape == (0, 128) and out.dtype == torch.bfloat16 and out.grad_fn is not None
            out.sum().backward()
            assert x.grad is not None and x.grad.shape == (0, 128)
            assert w_master.grad is not None and torch.all(w_master.grad == 0)


class TestTorchFP8GroupGemmConformance(OpConformanceSuite):
    """CPU 上验证 TorchFloat8BlockGroupGemmOp 的 FP64 块量化数学锚点与全部 Gate 1~7 不变量。"""

    SPEC = OpConformanceSpec(
        name="torch_fp8_group_gemm_cpu",
        op=TORCH_FP8_GROUP_GEMM,
        make_inputs=_make_fp8_gg_inputs,
        call_op=lambda op, ins: op(ins[0], ins[1], ins[2]),
        fp64_math_gold_fn=_fp64_block_fp8_group_gemm_gold,
        fp64_rel_l2_tol=2e-2,
        dtypes=(torch.bfloat16, torch.float32),
        oracle_atol=1e-4,
        oracle_rtol=1e-4,
        make_edge_inputs=lambda dev: [
            (
                "zero_total_rows",
                (
                    torch.empty(0, 128, device=dev, dtype=torch.bfloat16, requires_grad=True),
                    torch.randn(2, 128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True),
                    torch.tensor([0, 0], device=dev, dtype=torch.int64),
                ),
            ),
        ],
        resolve_with_env_fn=lambda: resolve_fp8_group_gemm_op("auto", device="cpu"),
    )


def _make_fp8_gg_gpu_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(707)
    x = (torch.randn(20, 128, device=device, dtype=torch.float32) * 0.2).to(dtype).requires_grad_(True)
    w = (torch.randn(3, 128, 128, device=device, dtype=torch.float32) * 0.1).to(dtype).requires_grad_(True)
    tokens_per_expert = torch.tensor([8, 0, 12], device=device, dtype=torch.int64)
    return x, w, tokens_per_expert


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not ADAPTIVE_GEMM_FP8_GROUP_GEMM.is_available("cuda"),
    reason="CUDA or adaptive_gemm unavailable",
)
class TestAdaptiveGemmFP8GroupGemmConformance(OpConformanceSuite):
    """GPU 上验证 AdaptiveGemmFloat8GroupGemmOp 的 OpConformanceSuite 门禁与双输入/兼容别名一致。"""

    SPEC = OpConformanceSpec(
        name="adaptive_gemm_fp8_group_gemm_cuda",
        op=ADAPTIVE_GEMM_FP8_GROUP_GEMM,
        make_inputs=_make_fp8_gg_gpu_inputs,
        call_op=lambda op, ins: op(ins[0], ins[1], ins[2]),
        fp64_math_gold_fn=_fp64_block_fp8_group_gemm_gold,
        fp64_rel_l2_tol=6e-2,
        dtypes=(torch.bfloat16,),
        device="cuda",
        oracle_atol=5e-2,
        oracle_rtol=5e-2,
        make_edge_inputs=lambda dev: [
            (
                "zero_total_rows",
                (
                    torch.empty(0, 128, device=dev, dtype=torch.bfloat16, requires_grad=True),
                    torch.randn(2, 128, 128, device=dev, dtype=torch.bfloat16, requires_grad=True),
                    torch.tensor([0, 0], device=dev, dtype=torch.int64),
                ),
            ),
        ],
        resolve_with_env_fn=lambda: resolve_fp8_group_gemm_op("adaptive_gemm", device="cuda"),
    )

    def test_adaptive_gemm_matches_torch_fp8_oracle_fwd_and_bwd(self) -> None:
        # 验证 CUDA 上 adaptive_gemm FP8 分组 GEMM 的前向与 (dx, dw) 梯度相对 Torch FP8 Oracle 在 FP8 量化容差内
        # 同时覆盖普通 BF16 权重输入、Float8Tensor 输入与兼容别名 fp8_gmm_weight_per_block_act_per_tile
        torch.manual_seed(909)
        x_base = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        w_base = torch.randn(3, 128, 128, device="cuda", dtype=torch.bfloat16) * 0.1
        counts = torch.tensor([14, 0, 18], device="cuda", dtype=torch.int64)
        grad_out = torch.randn(32, 128, device="cuda", dtype=torch.bfloat16) * 0.5

        x_ref = x_base.clone().requires_grad_(True)
        w_ref = w_base.clone().requires_grad_(True)
        y_ref = TORCH_FP8_GROUP_GEMM(x_ref, w_ref, counts)
        y_ref.backward(grad_out)

        for mode in ("plain", "fp8_wrapper", "legacy_fn"):
            x_c = x_base.clone().requires_grad_(True)
            w_c = w_base.clone().requires_grad_(True)
            if mode == "plain":
                y_c = ADAPTIVE_GEMM_FP8_GROUP_GEMM(x_c, w_c, counts)
            elif mode == "fp8_wrapper":
                w_in = weight_to_per_block_float8_dynamic.apply(w_c, torch.float8_e4m3fn, 128)
                y_c = ADAPTIVE_GEMM_FP8_GROUP_GEMM(x_c, w_in, counts)
            else:
                w_in = weight_to_per_block_float8_dynamic.apply(w_c, torch.float8_e4m3fn, 128)
                y_c = cast(torch.Tensor, fp8_gmm_weight_per_block_act_per_tile.apply(x_c, w_in, counts))
            y_c.backward(grad_out)

            assert y_c.shape == y_ref.shape and torch.isfinite(y_c).all()
            rel_fwd = ((y_c.float() - y_ref.float()).norm() / y_ref.float().norm().clamp_min(1e-6)).item()
            assert rel_fwd < 2e-2, f"fwd rel L2 drift {rel_fwd:.4g} too large (mode={mode})"
            assert x_c.grad is not None and x_ref.grad is not None and torch.isfinite(x_c.grad).all()
            assert w_c.grad is not None and w_ref.grad is not None and torch.isfinite(w_c.grad).all()
            rel_dx = (
                (x_c.grad.float() - x_ref.grad.float()).norm() / x_ref.grad.float().norm().clamp_min(1e-6)
            ).item()
            rel_dw = (
                (w_c.grad.float() - w_ref.grad.float()).norm() / w_ref.grad.float().norm().clamp_min(1e-6)
            ).item()
            assert rel_dx < 8e-2, f"dx rel L2 drift {rel_dx:.4g} too large (mode={mode})"
            assert rel_dw < 8e-2, f"dw rel L2 drift {rel_dw:.4g} too large (mode={mode})"
            assert torch.all(w_c.grad[1] == 0)
