"""Activation L1 算子族一致性 Good Tests（融合/分离双接口、单次舍入与外部 Gold 锚定）。

- TestActFnVariantsBehavior
  - test_fused_and_split_bitwise_for_all_gated  全部 gated 算子 __call__ 与 call_split 逐位相等
  - test_takes_router_weights_contract  takes_router_weights 与 MoEActFnConfig 语义对齐
  - test_clamped_fp32_single_rounding_and_rw_grad  ClampedSwiGLUFP32Op 单次 FP32 舍入、与旧函数逐位一致且梯度回传路由权重
  - test_unary_ops_match_hf_act2cls  SiLU/GELU/GELUTanh 与 HF ACT2CLS 逐位一致，ReLU2 平方公式正确
  - test_activation_keywords_expose_partial_parameters  带参激活 keywords 暴露 limit/alpha
  - test_clamped_fp32_resolver_and_triton_availability  clamped_swiglu_fp32 解析器按 oracle/device 选路且 Triton 后端 CPU 不可用
  - test_legacy_maps_and_resolve_act_params  legacy 映射表可调用及 resolve_act_op 参数化实例正确
- TestSwiGLUActConformance / TestClippedSwiGLUActConformance / TestClampedSwiGLUActConformance
  - CPU 上对 SwiGLUOp / ClippedSwiGLUOp / ClampedSwiGLUOp 跑 O1b FP64 数学 Gold 与 Gate 1~7
- TestClampedFP32ActConformance / TestSiTUActConformance / TestReLU2ActConformance
  - CPU 上对 ClampedSwiGLUFP32Op / SiTUOp / ReLU2Op 跑 O1b FP64 Gold（含 O2 百倍尖峰）+ Gate 1~7
- TestSiLUActConformance / TestGELUActConformance / TestGELUTanhActConformance
  - CPU 上对 SiLUOp / GELUOp / GELUTanhOp 跑 O1a HF ACT2CLS 逐位锚点 + Gate 1~7
- TestTritonClampedFP32ActConformance
  - GPU 上对 TritonClampedSwiGLUFP32Op 跑 O1b/O2、Gate 1~6（含 fullgraph 编译与 oracle 切换）、预热校验及 call_split / router_weights=None 一致性
"""

from __future__ import annotations

from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from transformers.activations import ACT2CLS
from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite, verify_oracle_fwd_bwd_parity
from xtuner.v1.module_core.decoder_layer.moe_components import MoEActFnConfig
from xtuner.v1.ops.act_fn import (
    CLAMPED_SWIGLU_ACT,
    CLAMPED_SWIGLU_FP32_ACT,
    CLIPPED_SWIGLU_ACT,
    GELU_ACT,
    GELU_TANH_ACT,
    RELU2_ACT,
    SILU_ACT,
    SITU_ACT,
    SWIGLU_ACT,
    TRITON_CLAMPED_SWIGLU_FP32_ACT,
    ClampedSwiGLUFP32Op,
    ClippedSwiGLUOp,
    SiTUOp,
    TritonClampedSwiGLUFP32Op,
    get_act_fn,
    native_clamped_swiglu_fp32,
    resolve_act_op,
)


def _make_act_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(31)
    x = torch.randn(10, 64, device=device, dtype=dtype, requires_grad=True)
    return (x,)


def _make_act_edge_inputs(device: str, dtype: torch.dtype):
    out = []
    for label, rows in (("zero_rows", 0), ("one_row", 1), ("odd_rows", 7)):
        x = torch.randn(rows, 32, device=device, dtype=dtype, requires_grad=True)
        out.append((label, (x,)))
    return out


class TestActFnVariantsBehavior:
    """验证激活算子的双调用接口、takes_router_weights 标志、精度路径与旧映射兼容。"""

    def test_fused_and_split_bitwise_for_all_gated(self) -> None:
        # 验证 5 个 gated 激活在 BF16/FP32 下融合 __call__ 与 call_split 输出逐位相等
        for op in (SWIGLU_ACT, CLIPPED_SWIGLU_ACT, CLAMPED_SWIGLU_ACT, CLAMPED_SWIGLU_FP32_ACT, SITU_ACT):
            for dtype in (torch.bfloat16, torch.float32):
                x = torch.randn(12, 48, dtype=dtype) * 3
                rw = torch.rand(12, dtype=torch.float32)
                fused = op(x, router_weights=rw)
                g, u = x.chunk(2, dim=-1)
                split = op.call_split(g, u, router_weights=rw)
                assert torch.equal(fused, split), f"{op.name} fused != split for {dtype}"

    def test_takes_router_weights_contract(self) -> None:
        # 验证 takes_router_weights 与模块层 MoEActFnConfig.takes_router_weights 定义一致
        assert CLAMPED_SWIGLU_FP32_ACT.takes_router_weights is True
        assert MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0).takes_router_weights is True
        for op in (SWIGLU_ACT, CLIPPED_SWIGLU_ACT, CLAMPED_SWIGLU_ACT, SITU_ACT):
            assert op.takes_router_weights is False
        assert MoEActFnConfig(act_type="swiglu").takes_router_weights is False

    def test_clamped_fp32_single_rounding_and_rw_grad(self) -> None:
        # 验证 ClampedSwiGLUFP32Op 在 BF16 下等于旧单次舍入函数且不同于逐次舍入版本，路由权重梯度完整
        x = (torch.randn(17, 32) * 4).to(torch.bfloat16).requires_grad_(True)
        rw = torch.rand(17).requires_grad_(True)
        out = CLAMPED_SWIGLU_FP32_ACT(x, router_weights=rw)
        ref = native_clamped_swiglu_fp32(x.detach(), limit=10.0, router_weights=rw.detach())
        assert torch.equal(out, ref)
        from xtuner.v1.ops.act_fn import native_clamped_swiglu

        assert not torch.equal(out, native_clamped_swiglu(x.detach()))
        out.float().sum().backward()
        assert rw.grad is not None and torch.isfinite(rw.grad).all() and x.grad is not None

    def test_unary_ops_match_hf_act2cls(self) -> None:
        # 验证 SiLU/GELU/GELUTanh 与 transformers ACT2CLS 官方激活逐位一致，ReLU2 公式为 relu(x)^2
        for dt in (torch.bfloat16, torch.float32):
            x = torch.randn(8, 16, dtype=dt)
            assert torch.equal(SILU_ACT(x), cast(Any, ACT2CLS["silu"])()(x))
            assert torch.equal(GELU_ACT(x), cast(Any, ACT2CLS["gelu"])()(x))
            assert torch.equal(GELU_TANH_ACT(x), cast(Any, ACT2CLS["gelu_pytorch_tanh"])()(x))
            torch.testing.assert_close(RELU2_ACT(x), F.relu(x).square(), atol=0, rtol=0)
        for op in (SILU_ACT, GELU_ACT, GELU_TANH_ACT, RELU2_ACT):
            assert op.is_gated is False

    def test_activation_keywords_expose_partial_parameters(self) -> None:
        # 验证带参数的激活暴露 keywords 供 DeepSeek-V4.1 CPU stand-in 读取 limit/alpha
        assert CLIPPED_SWIGLU_ACT.keywords == {"alpha": CLIPPED_SWIGLU_ACT.alpha, "limit": CLIPPED_SWIGLU_ACT.limit}
        from xtuner.v1.ops.act_fn import CLAMPED_SWIGLU_ACT

        assert CLAMPED_SWIGLU_ACT.keywords == {"limit": CLAMPED_SWIGLU_ACT.limit}
        assert CLAMPED_SWIGLU_FP32_ACT.keywords == {"limit": CLAMPED_SWIGLU_FP32_ACT.limit}
        assert TRITON_CLAMPED_SWIGLU_FP32_ACT.keywords == {"limit": TRITON_CLAMPED_SWIGLU_FP32_ACT.limit}

    def test_clamped_fp32_resolver_and_triton_availability(self, monkeypatch) -> None:
        # 验证 clamped_swiglu_fp32 解析器在 CPU/oracle 下回退纯 PyTorch，且 Triton 后端 CPU 不可用并报错
        assert TRITON_CLAMPED_SWIGLU_FP32_ACT.is_available("cpu") is False
        with pytest.raises(RuntimeError, match="cuda"):
            TRITON_CLAMPED_SWIGLU_FP32_ACT.require_available("cpu")
        assert TRITON_CLAMPED_SWIGLU_FP32_ACT.takes_router_weights is True
        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        cpu_op = resolve_act_op("clamped_swiglu_fp32", device="cpu", limit=3.0)
        assert type(cpu_op) is ClampedSwiGLUFP32Op and cpu_op.limit == 3.0
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
            oracle_op = resolve_act_op("clamped_swiglu_fp32", device="cuda", limit=3.0)
            assert type(oracle_op) is ClampedSwiGLUFP32Op and oracle_op.limit == 3.0

    def test_legacy_maps_and_resolve_act_params(self) -> None:
        # 验证 resolve_act_op 参数化实例字段及 use_hf_oracle 下返回纯 PyTorch 激活实现
        c = resolve_act_op("clipped_swiglu", alpha=2.0, limit=5.0)
        assert isinstance(c, ClippedSwiGLUOp) and c.alpha == 2.0 and c.limit == 5.0
        s = resolve_act_op("situ", beta=2.0, linear_beta=9.0)
        assert isinstance(s, SiTUOp) and s.beta == 2.0 and s.linear_beta == 9.0
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "1"}):
            assert resolve_act_op("swiglu", device="npu") is SWIGLU_ACT
        for key in ("swiglu", "gelu", "gelu_pytorch_tanh", "silu", "clamped_swiglu_fp32"):
            fn = get_act_fn(key)
            assert callable(fn)
        assert get_act_fn("gelu_pytorch_tanh")(torch.randn(4, 8)).shape == (4, 8)


class TestSwiGLUActConformance(OpConformanceSuite):
    """SwiGLUOp 的 CPU O1b FP64 锚点、FP64 gradcheck 与 Gate 1~7 门禁。"""

    SPEC = OpConformanceSpec(
        name="swiglu_cpu",
        op=SWIGLU_ACT,
        make_inputs=_make_act_inputs,
        call_op=lambda op, ins: op(ins[0]),
        fp64_math_gold_fn=lambda x: F.silu(x.chunk(2, dim=-1)[0]) * x.chunk(2, dim=-1)[1],
        run_gradcheck=True,
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _make_act_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_act_op("swiglu", device="cpu"),
    )


class TestClampedFP32ActConformance(OpConformanceSuite):
    """带 router_weights 的 ClampedSwiGLUFP32Op 在 BF16 下对 FP64 数学真值的单次舍入门禁。"""

    SPEC = OpConformanceSpec(
        name="clamped_swiglu_fp32_cpu",
        op=CLAMPED_SWIGLU_FP32_ACT,
        make_inputs=lambda dtype, dev: (
            torch.randn(16, 48, device=dev, dtype=dtype, requires_grad=True) * 3,
            torch.rand(16, device=dev, dtype=dtype, requires_grad=True),
        ),
        call_op=lambda op, ins: op(ins[0], router_weights=ins[1]),
        fp64_math_gold_fn=lambda f, rw: (
            F.silu(f.chunk(2, dim=-1)[0].clamp(max=10.0))
            * f.chunk(2, dim=-1)[1].clamp(min=-10.0, max=10.0)
            * rw.unsqueeze(-1)
        ),
        fp64_rel_l2_tol=2e-2,
        oracle_atol=1e-3,
        oracle_rtol=1e-3,
        make_edge_inputs=lambda dev: [
            (
                "zero_rows",
                (
                    torch.empty(0, 32, device=dev, dtype=torch.bfloat16, requires_grad=True),
                    torch.empty(0, device=dev, dtype=torch.bfloat16, requires_grad=True),
                ),
            ),
            (
                "one_row",
                (
                    torch.randn(1, 32, device=dev, dtype=torch.bfloat16, requires_grad=True),
                    torch.ones(1, device=dev, dtype=torch.bfloat16, requires_grad=True),
                ),
            ),
        ],
        resolve_with_env_fn=lambda: resolve_act_op("clamped_swiglu_fp32", device="cpu"),
    )


class TestSiTUActConformance(OpConformanceSuite):
    """SiTUOp 在 80x 百倍激活尖峰下对 FP64 tanh-SiLU 精确公式的门禁。"""

    SPEC = OpConformanceSpec(
        name="situ_cpu",
        op=SITU_ACT,
        make_inputs=_make_act_inputs,
        call_op=lambda op, ins: op(ins[0]),
        fp64_math_gold_fn=lambda x: (
            (4.0 * torch.tanh(x.chunk(2, dim=-1)[0] / 4.0) * torch.sigmoid(x.chunk(2, dim=-1)[0]))
            * (25.0 * torch.tanh(x.chunk(2, dim=-1)[1] / 25.0))
        ),
        fp64_rel_l2_tol=2e-2,
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _make_act_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_act_op("situ", device="cpu"),
    )


def _make_triton_clamped_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(0)
    # 513 * 2 = 1026 列宽非 512 整除，覆盖多 tile 与尾部掩码
    fused_x = (torch.randn(16, 1026, device=device, dtype=dtype) * 3).requires_grad_(True)
    router_weights = torch.rand(16, device=device, dtype=torch.float32, requires_grad=True)
    return fused_x, router_weights


def _make_triton_clamped_edges(device: str):
    dtype = torch.bfloat16
    return [
        (
            "zero_rows",
            (
                torch.empty(0, 34, device=device, dtype=dtype, requires_grad=True),
                torch.empty(0, device=device, dtype=torch.float32, requires_grad=True),
            ),
        ),
        (
            "one_row",
            (
                torch.randn(1, 34, device=device, dtype=dtype, requires_grad=True),
                torch.ones(1, device=device, dtype=torch.float32, requires_grad=True),
            ),
        ),
        (
            "odd_rows_tail_cols",
            (
                torch.randn(7, 1026, device=device, dtype=dtype, requires_grad=True),
                torch.rand(7, device=device, dtype=torch.float32, requires_grad=True),
            ),
        ),
    ]


def _triton_clamped_fp64_gold(fused_x: torch.Tensor, router_weights: torch.Tensor) -> torch.Tensor:
    gate, up = fused_x.chunk(2, dim=-1)
    return F.silu(gate.clamp(max=10.0)) * up.clamp(min=-10.0, max=10.0) * router_weights.unsqueeze(-1)


class TestClippedSwiGLUActConformance(OpConformanceSuite):
    """ClippedSwiGLUOp 的 CPU O1b FP64 锚点与 Gate 1~7 门禁。"""

    SPEC = OpConformanceSpec(
        name="clipped_swiglu_cpu",
        op=CLIPPED_SWIGLU_ACT,
        make_inputs=_make_act_inputs,
        call_op=lambda op, ins: op(ins[0]),
        fp64_math_gold_fn=lambda x: (
            (x.chunk(2, dim=-1)[1].clamp(min=-7.0, max=7.0) + 1.0)
            * x.chunk(2, dim=-1)[0].clamp(max=7.0)
            * torch.sigmoid(x.chunk(2, dim=-1)[0].clamp(max=7.0) * 1.702)
        ),
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _make_act_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_act_op("clipped_swiglu", device="cpu"),
    )


class TestClampedSwiGLUActConformance(OpConformanceSuite):
    """ClampedSwiGLUOp 的 CPU O1b FP64 锚点与 Gate 1~7 门禁。"""

    SPEC = OpConformanceSpec(
        name="clamped_swiglu_cpu",
        op=CLAMPED_SWIGLU_ACT,
        make_inputs=_make_act_inputs,
        call_op=lambda op, ins: op(ins[0]),
        fp64_math_gold_fn=lambda x: (
            F.silu(x.chunk(2, dim=-1)[0].clamp(max=10.0)) * x.chunk(2, dim=-1)[1].clamp(min=-10.0, max=10.0)
        ),
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _make_act_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_act_op("clamped_swiglu", device="cpu"),
    )


class TestReLU2ActConformance(OpConformanceSuite):
    """ReLU2Op 的 CPU O1b FP64 锚点与 Gate 1~7 门禁。"""

    SPEC = OpConformanceSpec(
        name="relu2_cpu",
        op=RELU2_ACT,
        make_inputs=_make_act_inputs,
        call_op=lambda op, ins: op(ins[0]),
        fp64_math_gold_fn=lambda x: F.relu(x).square(),
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _make_act_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_act_op("relu2", device="cpu"),
    )


class TestSiLUActConformance(OpConformanceSuite):
    """SiLUOp 的 CPU O1a HF ACT2CLS 逐位锚点与 Gate 1~7 门禁。"""

    SPEC = OpConformanceSpec(
        name="silu_cpu",
        op=SILU_ACT,
        make_inputs=_make_act_inputs,
        call_op=lambda op, ins: op(ins[0]),
        hf_submodule_gold_fn=lambda x: cast(Any, ACT2CLS["silu"])()(x),
        hf_atol=0.0,
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _make_act_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_act_op("silu", device="cpu"),
    )


class TestGELUActConformance(OpConformanceSuite):
    """GELUOp 的 CPU O1a HF ACT2CLS 逐位锚点与 Gate 1~7 门禁。"""

    SPEC = OpConformanceSpec(
        name="gelu_cpu",
        op=GELU_ACT,
        make_inputs=_make_act_inputs,
        call_op=lambda op, ins: op(ins[0]),
        hf_submodule_gold_fn=lambda x: cast(Any, ACT2CLS["gelu"])()(x),
        hf_atol=0.0,
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _make_act_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_act_op("gelu", device="cpu"),
    )


class TestGELUTanhActConformance(OpConformanceSuite):
    """GELUTanhOp 的 CPU O1a HF ACT2CLS 逐位锚点与 Gate 1~7 门禁。"""

    SPEC = OpConformanceSpec(
        name="gelu_tanh_cpu",
        op=GELU_TANH_ACT,
        make_inputs=_make_act_inputs,
        call_op=lambda op, ins: op(ins[0]),
        hf_submodule_gold_fn=lambda x: cast(Any, ACT2CLS["gelu_pytorch_tanh"])()(x),
        hf_atol=0.0,
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=lambda dev: _make_act_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_act_op("gelu_pytorch_tanh", device="cpu"),
    )


@pytest.mark.gpu
class TestTritonClampedFP32ActConformance(OpConformanceSuite):
    """TritonClampedSwiGLUFP32Op 的 GPU 外部 FP64 Gold、编译与 oracle 切换门禁。"""

    SPEC = OpConformanceSpec(
        name="triton_clamped_swiglu_fp32_cuda",
        op=TRITON_CLAMPED_SWIGLU_FP32_ACT,
        make_inputs=_make_triton_clamped_inputs,
        call_op=lambda op, ins: op(ins[0], router_weights=ins[1]),
        fp64_math_gold_fn=_triton_clamped_fp64_gold,
        dtypes=(torch.bfloat16, torch.float32),
        device="cuda",
        fp64_rel_l2_tol=2e-2,
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        fp32_atol=1e-4,
        make_edge_inputs=_make_triton_clamped_edges,
        resolve_with_env_fn=lambda: resolve_act_op("clamped_swiglu_fp32", device="cuda"),
    )

    def test_production_resolver_prewarms_triton_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证生产模式下 clamped_swiglu_fp32 解析器一并预热 routed/fused/unfused 三个 Triton custom_op 缓存
        if self._checked_device(self.SPEC) is None:
            return
        import xtuner.v1.ops.act_fn.triton_clamped_swiglu as triton_mod

        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        monkeypatch.setattr(triton_mod, "_routed_clamped_swiglu_impl", None)
        monkeypatch.setattr(triton_mod, "_fused_clamped_swiglu_impl", None)
        monkeypatch.setattr(triton_mod, "_unfused_clamped_swiglu_impl", None)
        op = resolve_act_op("clamped_swiglu_fp32", device="cuda", limit=4.0)
        assert isinstance(op, TritonClampedSwiGLUFP32Op) and op.limit == 4.0
        assert callable(triton_mod._routed_clamped_swiglu_impl)
        assert callable(triton_mod._fused_clamped_swiglu_impl)
        assert callable(triton_mod._unfused_clamped_swiglu_impl)

    def test_call_split_and_unweighted_fused_conformance(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 TritonClampedSwiGLUFP32Op.call_split 与 router_weights=None 融合路径与 PyTorch Oracle 前反向对齐，
        # 覆盖尾块、0 行、非连续转置、NaN 传播、XTUNER_HF_IMPL 实时切换及 fullgraph=True 动态编译。
        if self._checked_device(self.SPEC) is None:
            return
        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        op = resolve_act_op("clamped_swiglu_fp32", device="cuda", limit=10.0)
        assert isinstance(op, TritonClampedSwiGLUFP32Op)
        oracle = op.oracle_op()

        # 1) call_split (unfused gate, up) 与 router_weights=None 融合路径前反向对齐 Oracle
        for dtype, atol, rtol in ((torch.bfloat16, 1e-2, 1e-2), (torch.float32, 1e-4, 1e-4)):
            torch.manual_seed(77)
            fused = (torch.randn(7, 1026, device="cuda", dtype=dtype) * 4.0).requires_grad_(True)
            verify_oracle_fwd_bwd_parity(
                lambda x: op(x, router_weights=None),
                lambda x: oracle(x, router_weights=None),
                (fused,),
                atol=atol,
                rtol=rtol,
            )
            gate = (torch.randn(7, 513, device="cuda", dtype=dtype) * 4.0).requires_grad_(True)
            up = (torch.randn(7, 513, device="cuda", dtype=dtype) * 4.0).requires_grad_(True)
            verify_oracle_fwd_bwd_parity(
                lambda g, u: op.call_split(g, u),
                lambda g, u: oracle.call_split(g, u),
                (gate, up),
                atol=atol,
                rtol=rtol,
            )

        # 2) 0 行、3D 非连续转置输入与 fullgraph=True 动态编译
        compiled_fused = torch.compile(lambda x: op(x, router_weights=None), fullgraph=True, dynamic=True)
        compiled_split = torch.compile(lambda g, u: op.call_split(g, u), fullgraph=True, dynamic=True)
        x0 = torch.empty((0, 34), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        y0 = compiled_fused(x0)
        assert y0.shape == (0, 17) and y0.grad_fn is not None
        y0.sum().backward()
        assert x0.grad is not None and x0.grad.shape == (0, 34)

        g0 = torch.empty((0, 17), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        u0 = torch.empty((0, 17), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ys0 = compiled_split(g0, u0)
        assert ys0.shape == (0, 17) and ys0.grad_fn is not None
        ys0.sum().backward()
        assert g0.grad is not None and u0.grad is not None

        tx = torch.randn(2, 5, 1026, device="cuda", dtype=torch.bfloat16).transpose(0, 1).detach().requires_grad_(True)
        out_cf = compiled_fused(tx)
        out_ef = op(tx, router_weights=None)
        torch.testing.assert_close(out_cf, out_ef, atol=0, rtol=0)
        out_cf.sum().backward()

        tg = tx.detach()[..., :513].requires_grad_(True)
        tu = tx.detach()[..., 513:].requires_grad_(True)
        out_cs = compiled_split(tg, tu)
        out_es = op.call_split(tg, tu)
        torch.testing.assert_close(out_cs, out_es, atol=0, rtol=0)
        out_cs.sum().backward()

        # 3) NaN 传播不得被 clamp 静默吞掉
        nan_g = torch.tensor([[float("nan"), 2.0]], device="cuda", dtype=torch.float32, requires_grad=True)
        nan_u = torch.tensor([[1.0, float("nan")]], device="cuda", dtype=torch.float32, requires_grad=True)
        nan_out = op.call_split(nan_g, nan_u)
        assert torch.isnan(nan_out).all()
        nan_out.sum().backward()
        assert nan_g.grad is not None and nan_g.grad[0, 0].item() == 0.0
        assert nan_u.grad is not None and nan_u.grad[0, 1].item() == 0.0

        # 4) XTUNER_HF_IMPL=true 实时切回纯 PyTorch oracle 逐位一致
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
            g_live = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
            u_live = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
            assert torch.equal(op.call_split(g_live, u_live), oracle.call_split(g_live, u_live))
            fused_live = torch.cat([g_live, u_live], dim=-1)
            assert torch.equal(op(fused_live, router_weights=None), oracle(fused_live, router_weights=None))
