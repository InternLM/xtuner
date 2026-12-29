"""Stage 2 PR 2.1b `_base` 基础设施、静态解析器与导入安全性 Good Tests。

- TestOptionalDep
  - test_present_and_sys_modules_fast_path  已加载与已缓存模块的 is_available/require 快路径
  - test_missing_dep_crisp_error_and_hint  缺包时 is_available=False 且 require 抛出含 Install via: 的 RuntimeError
  - test_validator_failure_and_reset_cache  validator 校验失败缓存错误，reset_cache 后可恢复重新探测
  - test_cold_fullgraph_raises_and_prewarm_traces  fullgraph=True 冷访问报清晰错误，预热后 0 graph break 编译通过
- TestBaseAndConfig
  - test_use_hf_oracle_truthy_and_falsy_values  XTUNER_HF_IMPL 兼容 true/1/yes/on 且忽略大小写与空白
  - test_resolve_device_type_and_op_config  resolve_device_type 规范化及三态 Pydantic OpBackendConfig 序列化/冻结/禁额外字段
  - test_merge_op_choice_and_resolve_backend_choice  四级优先级合并且设置 group_gemm 不误伤 attn 本地配置
  - test_op_backend_runtime_protocol  七族代表后端均满足 runtime-checkable OpBackend 协议
- TestLegacyExportsAndResolvers
  - test_all_27_legacy_ops_exports_present  ops/__init__.py 27 个旧导出全部可访问
  - test_rotary_act_kda_gdn_legacy_exports  rotary 9 个、act_fn 13 个与统一卷积符号全部保留
  - test_explicit_backend_names_ignore_legacy_env_vars  显式后端名不受 XTUNER_USE_* 旧环境变量影响
  - test_bf16_group_gemm_rejects_fp8_backends  BF16 resolve_group_gemm_op 对 adaptive_gemm/deep_gemm 构建期报错
  - test_functional_dropout_without_import_time_lock  ops.others 纯函数式 dropout 与 OptionalDep("torch_npu") 隔离
  - test_hf_oracle_switch_preserves_self_owned_oracle  XTUNER_HF_IMPL=true 走自决 oracle_op 且不误伤 L2 私有语义与 zero_centered
  - test_legacy_callable_wrappers_on_cpu  legacy rms_norm/permute/unpermute/group_gemm 签名与代理 __name__ 契约
  - test_triton_kernel_warmup_prevents_cold_compile_error  冷全图编译报未预热错误，require_available/resolve 预热后可全图追踪
- TestImportSafetySubprocess
  - test_subprocess_blocks_all_optional_deps  sys.meta_path 屏蔽全部可选加速器包后导入 7 族包不崩且不初始化 CUDA
  - test_legacy_permute_fullgraph_no_graph_break  legacy ops.permute 在 torch.compile(fullgraph=True) 下零断图编译
- TestOptionalDepSingletonsAndSuiteContracts
  - test_optional_dep_singletons_shared  moe/act/attn/flash_attn 的重复依赖共享同一 OptionalDep 实例
  - test_suite_skips_unavailable_candidate_and_dedup_oracle  verify_external_gold_anchors 跳过不可用候选且不重复跑纯 Oracle
  - test_gradcheck_preserves_non_differentiable_float_inputs  run_gradcheck 保留浮点常量输入的 requires_grad=False
- TestGpuResolvers
  - test_fa3_env_live_toggle_in_auto  CUDA 上 XTUNER_USE_FA3 仅在 auto 实时生效而显式 FA2 忽略
  - test_cutlass_env_live_toggle_in_auto  XTUNER_USE_CUTLASS_GROUP_GEMM 实时切换 auto group_gemm 且数值一致
  - test_rms_norm_env_live_toggle_in_auto  XTUNER_USE_NATIVE_RMSNORM 实时切换 auto rms_norm 且 legacy 函数同步
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError

import xtuner.v1.ops as ops
from xtuner.v1.ops.act_fn import SWIGLU_ACT
from xtuner.v1.ops.attn import FLASH_ATTN_V2, FLASH_ATTN_V3, TORCH_EAGER_ATTN
from xtuner.v1.ops.causal_conv1d import TORCH_CAUSAL_CONV1D
from xtuner.v1.ops.moe import (
    CUTLASS_GROUP_GEMM,
    TORCH_FP8_GROUP_GEMM,
    TORCH_GROUP_GEMM,
    TORCH_MOE_PERMUTE,
    TRITON_GROUP_GEMM,
)
from xtuner.v1.ops.rms_norm import TORCH_RMS_NORM, TRITON_RMS_NORM, ZERO_CENTERED_RMS_NORM
from xtuner.v1.ops_core.base import (
    OpBackend,
    OpBackendConfig,
    OptionalDep,
    merge_op_choice,
    resolve_backend_choice,
    resolve_device_type,
    use_hf_oracle,
)


_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestOptionalDep:
    """验证 OptionalDep 懒加载、sys.modules 快路径、validator、缓存重置与 fullgraph 契约。"""

    def test_present_and_sys_modules_fast_path(self) -> None:
        # 验证已加载标准模块可直接 require，且注入 sys.modules 的模块无需磁盘导入即可命中
        dep = OptionalDep("math", install_hint="python stdlib")
        assert dep.is_available() and dep.require().sqrt(9.0) == 3.0

        fake_mod = ModuleType("fake_xtuner_optional_dep_for_test")
        dep2 = OptionalDep("fake_xtuner_optional_dep_for_test", install_hint="fake")
        with patch.dict(sys.modules, {"fake_xtuner_optional_dep_for_test": fake_mod}):
            assert dep2.is_available() and dep2.require() is fake_mod

    def test_missing_dep_crisp_error_and_hint(self) -> None:
        # 验证不存在包的 is_available 返回 False，require 报错同时包含包名与 Install via:
        dep = OptionalDep("definitely_missing_xtuner_pkg_12345", install_hint="pip install some-wheel")
        assert dep.is_available() is False
        with pytest.raises(RuntimeError, match="Install via: pip install some-wheel"):
            dep.require()

    def test_validator_failure_and_reset_cache(self) -> None:
        # 验证 validator 抛 RuntimeError 被视为不可用，reset_cache 清除缓存后可重新成功加载
        state = {"fail": True}

        def validator(mod):
            if state["fail"]:
                raise RuntimeError("bad version")

        dep = OptionalDep("math", install_hint="upgrade math", validator=validator)
        assert dep.is_available() is False
        with pytest.raises(RuntimeError, match="bad version"):
            dep.require()
        state["fail"] = False
        # 未 reset_cache 前仍命中失败缓存，reset 后重新探测通过
        assert dep.is_available() is False
        dep.reset_cache()
        assert dep.is_available() is True

    def test_cold_fullgraph_raises_and_prewarm_traces(self) -> None:
        # 验证未预热的 OptionalDep 在 fullgraph=True 内冷访问报含 fullgraph 的明确错误，预热后编译零断图
        # 从 sys.modules 临时移除真实模块制造冷访问，退出上下文后自动恢复
        with patch.dict(sys.modules):
            for m in list(sys.modules):
                if m == "unittest" or m.startswith("unittest."):
                    sys.modules.pop(m, None)
            cold_dep = OptionalDep("unittest", install_hint="stdlib unittest")

            def cold_fn(x):
                return x + (1.0 if cold_dep.is_available() else 0.0)

            try:
                torch.compile(cold_fn, fullgraph=True)(torch.ones(4))
            except Exception as exc:
                assert "fullgraph=True" in str(exc) or "OptionalDep" in str(exc)
            else:
                raise AssertionError("Expected cold OptionalDep inside fullgraph=True to raise RuntimeError")

        warm_dep = OptionalDep("math", install_hint="stdlib")
        assert warm_dep.is_available()
        _ = warm_dep.require()

        def warm_fn(x):
            if warm_dep.is_available():
                return x + 1.0
            return x

        compiled = torch.compile(warm_fn, fullgraph=True)
        assert torch.allclose(compiled(torch.ones(4)), torch.full((4,), 2.0))


class TestBaseAndConfig:
    """验证 use_hf_oracle、resolve_device_type、OpBackendConfig 与 OpBackend 协议。"""

    def test_use_hf_oracle_truthy_and_falsy_values(self) -> None:
        # 验证 XTUNER_HF_IMPL 实时读取 true/1/yes/on（含大小写与空白），false/0/空串为 False
        for val in ("true", "1", "yes", "on", "TRUE", " On ", "YeS"):
            with patch.dict(os.environ, {"XTUNER_HF_IMPL": val}):
                assert use_hf_oracle() is True
        for val in ("", "false", "0", "no", "off"):
            with patch.dict(os.environ, {"XTUNER_HF_IMPL": val}):
                assert use_hf_oracle() is False

    def test_resolve_device_type_and_op_config(self) -> None:
        # 验证设备规范化、三态 None 默认 Pydantic OpBackendConfig（extra=forbid, frozen=True）与 JSON 往返
        assert resolve_device_type("cuda:1") == "cuda"
        assert resolve_device_type(torch.device("cpu")) == "cpu"
        assert resolve_device_type(None) in ("cpu", "cuda", "npu")

        empty = OpBackendConfig()
        assert empty.model_dump(exclude_none=True) == {}
        assert empty.group_gemm is None and empty.attn is None and empty.attn_by_layer_type is None
        assert empty.attn_for("sliding_attention") is None

        cfg = OpBackendConfig(
            attn="flash_v2",
            attn_by_layer_type={"sliding_attention": "torch"},
            sparse_mla="flash_mla_cudnn",
            sparse_indexer="tilelang",
            topk_selector="deep_select",
            mhc="triton_post",
        )
        assert cfg.attn_for("sliding_attention") == "torch"
        assert cfg.attn_for("full_attention") == "flash_v2"
        assert cfg.attn_for(None) == "flash_v2"
        dumped = json.loads(json.dumps(cfg.model_dump(exclude_none=True)))
        assert OpBackendConfig.model_validate(dumped) == cfg

        with pytest.raises(ValidationError):
            OpBackendConfig(unknown_backend="torch")  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            cfg.attn = "torch"  # type: ignore[misc]

    def test_merge_op_choice_and_resolve_backend_choice(self) -> None:
        # 验证四级优先级合并：op_override > attn_by_layer_type > op_cfg > module_local > fallback
        # 示例:
        #   op_cfg=OpBackendConfig(group_gemm="torch"), module_local="flex" -> field="attn" 保持 "flex"
        #   op_cfg=OpBackendConfig(attn="flash_v2", attn_by_layer_type={"sliding_attention": "torch"})
        #     -> sliding 返回 "torch", full 返回 "flash_v2", op_override 压倒全部
        sentinel = object()
        assert (
            merge_op_choice(
                op_override=sentinel,
                by_layer_type_choice="torch",
                op_cfg_choice="flash_v2",
                module_local_choice="flex",
            )
            is sentinel
        )
        assert (
            merge_op_choice(by_layer_type_choice="torch", op_cfg_choice="flash_v2", module_local_choice="flex")
            == "torch"
        )
        assert merge_op_choice(op_cfg_choice="flash_v2", module_local_choice="flex") == "flash_v2"
        assert merge_op_choice(module_local_choice="flex") == "flex"
        assert merge_op_choice() == "auto"

        gg_only = OpBackendConfig(group_gemm="torch")
        assert (
            resolve_backend_choice(gg_only, "attn", layer_type="full_attention", module_local_choice="flex") == "flex"
        )
        assert resolve_backend_choice(gg_only, "group_gemm", module_local_choice="triton") == "torch"

        layered = OpBackendConfig(attn="flash_v2", attn_by_layer_type={"sliding_attention": "torch"})
        assert (
            resolve_backend_choice(layered, "attn", layer_type="sliding_attention", module_local_choice="flex")
            == "torch"
        )
        assert (
            resolve_backend_choice(layered, "attn", layer_type="full_attention", module_local_choice="flex")
            == "flash_v2"
        )
        assert (
            resolve_backend_choice(
                layered,
                "attn",
                op_override=TORCH_EAGER_ATTN,
                layer_type="sliding_attention",
                module_local_choice="flex",
            )
            is TORCH_EAGER_ATTN
        )
        assert resolve_backend_choice(None, "mhc", fallback="torch") == "torch"
        with pytest.raises(ValueError, match="Unknown OpBackendConfig"):
            resolve_backend_choice(layered, "not_a_field")

    def test_op_backend_runtime_protocol(self) -> None:
        # 验证各族 Oracle/薄壳实例均满足 OpBackend ABC 契约
        for backend in (
            TORCH_EAGER_ATTN,
            TORCH_RMS_NORM,
            SWIGLU_ACT,
            TORCH_MOE_PERMUTE,
            TORCH_GROUP_GEMM,
            TORCH_FP8_GROUP_GEMM,
            TORCH_CAUSAL_CONV1D,
        ):
            assert isinstance(backend, OpBackend)
            assert isinstance(backend.name, str)
            assert isinstance(backend.supports_fullgraph_compile, bool)
            assert isinstance(backend.is_non_differentiable_selection, bool)


class TestLegacyExportsAndResolvers:
    """验证全部存量导入路径与显式 match 解析器行为。"""

    def test_all_27_legacy_ops_exports_present(self) -> None:
        # 验证 ops/__init__.py 的 27 个历史导出全部存在且列入 __all__
        legacy_27 = [
            "all_to_all_single_autograd",
            "ulysses_all_to_all",
            "get_act_fn",
            "AttnOpOutputs",
            "attn_impl_mapping",
            "get_attn_impl_fn",
            "flash_attn_varlen_func",
            "group_gemm",
            "permute",
            "unpermute",
            "rms_norm",
            "zero_centered_rms_norm",
            "get_apply_rotary_emb",
            "DSATopKIndicesProtocol",
            "SparseMLAOutputs",
            "SparseMLAProtocol",
            "dsa_topk_indices",
            "get_dsa_topk_indices",
            "get_sparse_mla",
            "sparse_mla",
            "attn_column_parallel",
            "attn_row_parallel",
            "buffer_capture",
            "deep_ep_combine",
            "deep_ep_dispatch",
            "get_deepep_buffer",
            "get_low_latency_buffer",
        ]
        assert len(legacy_27) == 27
        for name in legacy_27:
            assert name in ops.__all__ and hasattr(ops, name), name

    def test_rotary_act_kda_gdn_legacy_exports(self) -> None:
        # 验证 rotary 9 项、act_fn 13 项、kda 与 gated_deltanet 卷积旧符号完整可导入
        import xtuner.v1.ops.act_fn as act_mod
        import xtuner.v1.ops.rotary_emb as rope_mod
        from xtuner.v1.ops.causal_conv1d.dao_cuda import CausalConv1dFn, causal_conv1d_fn
        from xtuner.v1.ops.causal_conv1d.fla_triton import CausalConv1dFunction, causal_conv1d

        rope9 = [
            "rotate_half",
            "repeat_kv",
            "ApplyRotaryEmbProtocol",
            "get_apply_rotary_emb",
            "apply_rotary_pos_emb_cuda",
            "apply_rotary_pos_emb_cuda_for_partial_rotary",
            "apply_rotary_pos_emb_sep_cuda",
            "apply_rotary_pos_emb_sep_npu",
            "apply_rotary_pos_emb_npu",
        ]
        act13 = [
            "native_swiglu",
            "npu_swiglu",
            "native_clipped_swiglu",
            "native_clamped_swiglu",
            "native_clamped_swiglu_fp32",
            "native_gelu",
            "npu_gelu",
            "npu_clipped_swiglu",
            "native_silu",
            "act_fn_type_map_cuda",
            "act_fn_type_map_npu",
            "get_act_fn",
            "get_gated_act_fn",
        ]
        assert all(hasattr(rope_mod, n) for n in rope9)
        assert all(hasattr(act_mod, n) for n in act13)
        assert callable(CausalConv1dFunction.apply) and callable(causal_conv1d)
        assert callable(CausalConv1dFn.apply) and callable(causal_conv1d_fn)

    def test_explicit_backend_names_ignore_legacy_env_vars(self) -> None:
        # 验证显式后端名解析忽略 XTUNER_USE_FA3 / CUTLASS / NATIVE_RMSNORM 旧环境变量
        with patch.dict(
            os.environ,
            {
                "XTUNER_USE_FA3": "1",
                "XTUNER_USE_CUTLASS_GROUP_GEMM": "1",
                "XTUNER_USE_NATIVE_RMSNORM": "0",
                "XTUNER_HF_IMPL": "false",
            },
        ):
            assert ops.resolve_attn_op("torch", device="cpu") is TORCH_EAGER_ATTN
            assert ops.resolve_rms_norm_op("torch", device="cpu") is TORCH_RMS_NORM
            assert ops.resolve_rms_norm_op("auto", device="cpu") is TORCH_RMS_NORM
            assert ops.resolve_group_gemm_op("torch", device="cpu") is TORCH_GROUP_GEMM
            assert ops.resolve_moe_permute_op("torch", device="cpu") is TORCH_MOE_PERMUTE

    def test_bf16_group_gemm_rejects_fp8_backends(self) -> None:
        # 验证 BF16 resolve_group_gemm_op 在 XTUNER_HF_IMPL=false/true 下均构建期拒绝 FP8/Stage-3 后端
        for env_val in ("false", "true"):
            with patch.dict(os.environ, {"XTUNER_HF_IMPL": env_val}):
                for fp8_backend in ("adaptive_gemm", "deep_gemm"):
                    with pytest.raises(RuntimeError, match="BF16 GroupedLinear"):
                        ops.resolve_group_gemm_op(cast(Any, fp8_backend), device="cpu")

    def test_functional_dropout_without_import_time_lock(self) -> None:
        # 验证 ops.others 导出纯函数式 dropout、消除导入期 dropout_fn 锁死并用 OptionalDep 隔离 torch_npu
        import xtuner.v1.ops.others as others_mod

        assert not hasattr(others_mod, "dropout_fn")
        assert isinstance(others_mod._NPU_EXT, OptionalDep) and others_mod._NPU_EXT.module_name == "torch_npu"
        x = torch.randn(4, 8, requires_grad=True)
        assert torch.equal(others_mod.dropout(x, p=0.5, training=False), x)
        out = others_mod.dropout(x, p=0.5, training=True)
        assert out.shape == x.shape and torch.isfinite(out).all()
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()

    def test_hf_oracle_switch_preserves_self_owned_oracle(self) -> None:
        # 验证对象直传解析在 XTUNER_HF_IMPL=true 时调用私有 op 自决 oracle_op，且 zero_centered 不被改成标准 RMSNorm
        class _PrivateOracle:
            name = "private_oracle"
            supports_fullgraph_compile = True
            is_non_differentiable_selection = False

            def is_available(self, device="cpu"):
                return True

            def require_available(self, device="cpu"):
                return

            def oracle_op(self):
                return self

        class _PrivateOp:
            name = "private_fast"
            supports_fullgraph_compile = True
            is_non_differentiable_selection = False

            def __init__(self):
                self._oracle = _PrivateOracle()

            def is_available(self, device="cpu"):
                return True

            def require_available(self, device="cpu"):
                return

            def oracle_op(self):
                return self._oracle

            def __call__(self, *args, **kwargs):
                raise NotImplementedError

        private = _PrivateOp()
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "false"}):
            assert ops.resolve_attn_op(cast(Any, private), device="cpu") is private
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            assert ops.resolve_attn_op(cast(Any, private), device="cpu") is private.oracle_op()
            assert ops.resolve_rms_norm_op("zero_centered") is ZERO_CENTERED_RMS_NORM
            assert ops.resolve_rms_norm_op("torch") is TORCH_RMS_NORM

    def test_legacy_callable_wrappers_on_cpu(self) -> None:
        # 验证 legacy rms_norm/permute/unpermute/group_gemm 在 CPU 上的签名兼容与数值正确
        x = torch.randn(3, 16)
        w = torch.ones(16)
        torch.testing.assert_close(ops.rms_norm(x, w, epsilon=1e-5), torch.nn.functional.rms_norm(x, (16,), w, 1e-5))
        torch.testing.assert_close(
            ops.zero_centered_rms_norm(x, torch.zeros(16), epsilon=1e-5),
            torch.nn.functional.rms_norm(x, (16,), torch.ones(16), 1e-5),
        )
        h = torch.arange(12, dtype=torch.float32).reshape(4, 3).requires_grad_(True)
        ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int32)
        ph, rm = ops.permute(h, ids)
        assert (
            ph.shape == (ids.numel(), h.size(1))
            and rm is not None
            and isinstance(getattr(ops.permute, "__name__"), str)
        )
        restored = ops.unpermute(ph, rm, probs=torch.ones(4, 2))
        assert restored.shape == (4, 3)
        restored.sum().backward()
        assert h.grad is not None

        gx = torch.randn(8, 6)
        gw = torch.randn(2, 5, 6)
        sp = torch.tensor([3, 5])
        torch.testing.assert_close(ops.group_gemm(gx, gw, sp), torch.cat([gx[:3] @ gw[0].T, gx[3:] @ gw[1].T]))

    def test_legacy_permute_fullgraph_no_graph_break(self) -> None:
        # 验证 legacy ops.permute 无 num_out_tokens 时走 cuda_token_permute_torch 且 fullgraph=True 零断图
        x = torch.randn(6, 8, requires_grad=True)
        ids = torch.tensor([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1], [1, 0]], dtype=torch.int32)
        compiled = torch.compile(lambda a, b: ops.permute(a, b)[0], fullgraph=True)
        out = compiled(x, ids)
        assert out.shape == (12, 8) and torch.isfinite(out).all()
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            out_hf = torch.compile(lambda a, b: ops.permute(a, b)[0], fullgraph=True)(x, ids)
        torch.testing.assert_close(out, out_hf, atol=0, rtol=0)

    def test_triton_kernel_warmup_prevents_cold_compile_error(self, monkeypatch) -> None:
        # 验证 Triton 分组 GEMM 冷全图编译报清晰未预热错误，经 require_available/auto resolver 预热缓存后可全图追踪
        import importlib

        group_gemm_mod = importlib.import_module("xtuner.v1.ops.moe.group_gemm")
        moe_ops_mod = importlib.import_module("xtuner.v1.ops.moe")
        from xtuner.v1.ops.moe.cuda import triton_kernels as triton_kernels_mod

        monkeypatch.setattr(triton_kernels_mod, "_KERNEL_CACHE", {})
        # 以真实标准库模块替换 OptionalDep 边界，保证无 triton 的 CPU 环境也能走到预热路径
        monkeypatch.setattr(group_gemm_mod, "_TRITON_EXT", OptionalDep("math", install_hint="stdlib math"))
        monkeypatch.delenv("XTUNER_USE_CUTLASS_GROUP_GEMM", raising=False)
        x = torch.ones(2, 4)
        w = torch.ones(2, 4, 4)
        sp = torch.tensor([1, 1], dtype=torch.long)

        def run_kernel(a: torch.Tensor, b: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
            return triton_kernels_mod.m_grouped_gemm(a, b, sizes, trans_b=True)

        with pytest.raises(Exception) as excinfo:
            torch.compile(run_kernel, fullgraph=True)(x, w, sp)
        assert "not warmed before torch.compile(fullgraph=True)" in str(excinfo.value)
        assert triton_kernels_mod._KERNEL_CACHE == {}

        TRITON_GROUP_GEMM.require_available("cuda")
        assert set(triton_kernels_mod._KERNEL_CACHE) == {"k_grouped_gemm", "m_grouped_gemm"}
        triton_kernels_mod._KERNEL_CACHE.clear()

        resolved = moe_ops_mod.resolve_group_gemm_op("auto", device="cuda")
        assert resolved is TRITON_GROUP_GEMM
        assert set(triton_kernels_mod._KERNEL_CACHE) == {"k_grouped_gemm", "m_grouped_gemm"}

        # 用纯 Torch 核模拟预热后的 Triton 实现，验证缓存命中路径在 fullgraph=True 下零断图且数值正确
        monkeypatch.setitem(
            triton_kernels_mod._KERNEL_CACHE,
            "m_grouped_gemm",
            lambda a, b, sizes, trans_b=True: a + b[0].sum(),
        )
        compiled = torch.compile(run_kernel, fullgraph=True)
        torch.testing.assert_close(compiled(x, w, sp), x + w[0].sum())


class TestOptionalDepSingletonsAndSuiteContracts:
    """验证跨模块 OptionalDep 单例共享与 OpConformanceSuite O1/Gate 1 边界契约。"""

    def test_optional_dep_singletons_shared(self) -> None:
        # 验证 moe 内 6 处 grouped_gemm、act_fn torch_npu、attn 与 flash_attn 的 FA2/FA3 均引用同一 OptionalDep 实例
        import importlib

        import xtuner.v1.ops.act_fn as act_pkg
        import xtuner.v1.ops.act_fn.npu as act_npu
        import xtuner.v1.ops.attn.fa2 as fa2_mod
        import xtuner.v1.ops.attn.fa3 as fa3_mod
        import xtuner.v1.ops.flash_attn as fa_pkg
        import xtuner.v1.ops.moe as moe_pkg
        import xtuner.v1.ops.moe.cuda as moe_cuda
        import xtuner.v1.ops.moe.cuda.group_gemm_cutlass as gg_cut
        import xtuner.v1.ops.moe.cuda.permute_unpermute as pu

        moe_gg = importlib.import_module("xtuner.v1.ops.moe.group_gemm")
        moe_perm = importlib.import_module("xtuner.v1.ops.moe.permute")

        assert fa_pkg._FA2_EXT is fa2_mod._FA2_EXT and fa_pkg._FA3_EXT is fa3_mod._FA3_EXT
        assert act_pkg._NPU_EXT is act_npu._NPU_EXT
        gg_dep = moe_pkg._GROUPED_GEMM_EXT
        assert moe_perm._GROUPED_GEMM_BACKEND is gg_dep
        assert moe_gg._GROUPED_GEMM_EXT is gg_dep
        assert moe_cuda._GROUPED_GEMM_EXT is gg_dep
        assert pu._GROUPED_GEMM_BACKEND is gg_dep
        assert gg_cut._GROUPED_GEMM_BACKEND is gg_dep

    def test_suite_skips_unavailable_candidate_and_dedup_oracle(self) -> None:
        # 验证 O1b 在候选后端不可用时仅校验 Oracle，且纯 Torch 自 Oracle spec 不会重复执行两次相同候选
        from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite

        calls = {"cand": 0}

        class _UnavailableOp:
            name = "unavail_stub"
            supports_fullgraph_compile = True
            is_non_differentiable_selection = False

            def is_available(self, device="cpu"):
                return False

            def require_available(self, device="cpu"):
                raise RuntimeError("unavailable")

            def oracle_op(self):
                return SWIGLU_ACT

        def count_cand_call(op, ins):
            if op is not SWIGLU_ACT:
                calls["cand"] += 1
            return op(ins[0])

        unavail_spec = OpConformanceSpec(
            name="unavail_cand",
            op=_UnavailableOp(),
            make_inputs=lambda dtype, dev: (torch.randn(4, 8, dtype=dtype, requires_grad=True),),
            call_op=count_cand_call,
            fp64_math_gold_fn=lambda x: torch.nn.functional.silu(x.chunk(2, -1)[0]) * x.chunk(2, -1)[1],
            dtypes=(torch.float32,),
        )

        class _Suite(OpConformanceSuite):
            SPEC = unavail_spec

        _Suite().test_o1_o2_external_gold_and_massive_activation_stress()
        assert calls["cand"] == 0

        pure_calls = {"n": 0}
        oracle = SWIGLU_ACT

        def count_pure_call(op, ins):
            pure_calls["n"] += 1
            return op(ins[0])

        pure_spec = OpConformanceSpec(
            name="pure_oracle_dedup",
            op=oracle,
            make_inputs=lambda dtype, dev: (torch.randn(4, 8, dtype=dtype, requires_grad=True),),
            call_op=count_pure_call,
            fp64_math_gold_fn=lambda x: torch.nn.functional.silu(x.chunk(2, -1)[0]) * x.chunk(2, -1)[1],
            dtypes=(torch.float32,),
        )

        class _PureSuite(OpConformanceSuite):
            SPEC = pure_spec

        _PureSuite().test_o1_o2_external_gold_and_massive_activation_stress()
        # 普通 + stress 两轮各仅执行 oracle 一次（不会 oracle/candidate 各跑一遍）
        assert pure_calls["n"] == 2

    def test_gradcheck_preserves_non_differentiable_float_inputs(self) -> None:
        # 验证 Gate 1 gradcheck 不把 requires_grad=False 的浮点常量输入强制改为 True
        from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite

        def make_gc_inputs(dtype, dev):
            x = torch.randn(3, 8, dtype=dtype, device=dev, requires_grad=True)
            scale = torch.full((4,), 1.25, dtype=dtype, device=dev)
            return x, scale

        spec = OpConformanceSpec(
            name="gradcheck_const_scale",
            op=SWIGLU_ACT,
            make_inputs=make_gc_inputs,
            call_op=lambda op, ins: op(ins[0]) * ins[1],
            fp64_math_gold_fn=lambda x, s: (torch.nn.functional.silu(x.chunk(2, -1)[0]) * x.chunk(2, -1)[1]) * s,
            dtypes=(torch.float64,),
            run_gradcheck=True,
        )

        class _GradSuite(OpConformanceSuite):
            SPEC = spec

        _GradSuite().test_gate1_candidate_vs_oracle_fwd_bwd_and_gradcheck()


class TestImportSafetySubprocess:
    """验证屏蔽全部可选第三方加速器包时的干净子进程导入安全性。"""

    def test_subprocess_blocks_all_optional_deps(self) -> None:
        # 在 sys.meta_path 拦截全部可选三方包后导入 ops 及 7 个 L1 族包、旧卷积模块，要求退出码 0 且不初始化 CUDA
        script = r"""
import sys
BLOCKED_ROOTS = {
    "flash_attn", "flash_attn_interface", "flash_mla", "triton", "cutlass", "cuda", "cudnn",
    "fla", "causal_conv1d", "causal_conv1d_cuda", "grouped_gemm", "deep_gemm", "deep_ep",
    "deep_ep_cpp", "deep_select", "tilelang", "lmdeploy", "torch_npu", "mindspeed",
}
class Blocker:
    def find_spec(self, fullname, path=None, target=None):
        root = fullname.split(".", 1)[0]
        if root in BLOCKED_ROOTS or fullname.startswith("fla.") or fullname.startswith("flash_attn."):
            raise ModuleNotFoundError("No module named " + fullname)
        return None

sys.meta_path.insert(0, Blocker())
import torch
import xtuner.v1.ops as ops
from xtuner.v1.ops.attn import FLASH_ATTN_V2
from xtuner.v1.ops.rms_norm import TRITON_RMS_NORM
from xtuner.v1.ops.causal_conv1d import FLA_CAUSAL_CONV1D, DAO_CAUSAL_CONV1D
from xtuner.v1.ops import rotary_emb as _re, act_fn as _af, moe as _moe, quant as _q
import importlib
importlib.import_module("xtuner.v1.ops.rotary_emb")
importlib.import_module("xtuner.v1.ops.act_fn")
importlib.import_module("xtuner.v1.ops.moe")
importlib.import_module("xtuner.v1.ops.quant")
importlib.import_module("xtuner.v1.ops.causal_conv1d.fla_triton")
importlib.import_module("xtuner.v1.ops.causal_conv1d.dao_cuda")

assert not torch.cuda.is_initialized(), "import initialized CUDA under blocked deps"
assert not FLASH_ATTN_V2.is_available("cuda")
assert not TRITON_RMS_NORM.is_available("cpu")
assert not FLA_CAUSAL_CONV1D.is_available("cuda")
assert not DAO_CAUSAL_CONV1D.is_available("cuda")
for obj in (ops.resolve_attn_op("auto"), ops.resolve_rms_norm_op("auto"), ops.resolve_rope_op("split_half"),
            ops.resolve_act_op("swiglu"), ops.resolve_moe_permute_op("auto"), ops.resolve_group_gemm_op("auto"),
            ops.resolve_causal_conv1d_op("auto"), ops.resolve_dequantizer("auto")):
    pass
print("SUBPROCESS_IMPORT_SAFE_OK")
"""
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(_REPO_ROOT), XTUNER_DETERMINISTIC="0")
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, env=env)
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "SUBPROCESS_IMPORT_SAFE_OK" in proc.stdout


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestGpuResolvers:
    """验证 CUDA 上三个 legacy 环境变量仅在 auto 解析实时生效。"""

    def test_fa3_env_live_toggle_in_auto(self) -> None:
        # 验证 auto 分支实时跟随 XTUNER_USE_FA3 切换 FA3/FA2，显式 flash_v2 不随变量改变
        if not FLASH_ATTN_V3.is_available("cuda") or not FLASH_ATTN_V2.is_available("cuda"):
            pytest.skip("FA2 and FA3 both required")
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "false", "XTUNER_USE_FA3": "1"}):
            assert ops.resolve_attn_op("auto", device="cuda") is FLASH_ATTN_V3
            assert ops.resolve_attn_op("flash_v2", device="cuda") is FLASH_ATTN_V2
        with patch.dict(os.environ, {"XTUNER_USE_FA3": "0"}):
            assert ops.resolve_attn_op("auto", device="cuda") is FLASH_ATTN_V2

    def test_cutlass_env_live_toggle_in_auto(self) -> None:
        # 验证 auto group_gemm 随 XTUNER_USE_CUTLASS_GROUP_GEMM 实时切换且两种后端数值一致
        from xtuner.v1.ops.moe import TORCH_GROUP_GEMM

        x = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(2, 16, 32, device="cuda", dtype=torch.bfloat16) * 0.1
        sp = torch.tensor([7, 9], device="cuda")
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "false", "XTUNER_USE_CUTLASS_GROUP_GEMM": "1"}):
            assert ops.resolve_group_gemm_op("auto", device="cuda") is CUTLASS_GROUP_GEMM
            y_cut = ops.group_gemm(x, w, sp)
        with patch.dict(os.environ, {"XTUNER_USE_CUTLASS_GROUP_GEMM": "0"}):
            assert ops.resolve_group_gemm_op("auto", device="cuda") is TRITON_GROUP_GEMM
            y_tri = ops.group_gemm(x, w, sp)
        torch.testing.assert_close(y_cut, TORCH_GROUP_GEMM(x, w, sp), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(y_tri, TORCH_GROUP_GEMM(x, w, sp), atol=1e-2, rtol=1e-2)

    def test_gpu_permute_and_fa_kwargs_q_live_resolution(self) -> None:
        # 验证 CUDA 张量经 legacy ops.permute 在 fullgraph=True 下无 .item() 断图，且 kwargs q 可推断 flash_attn_varlen_func 设备
        from xtuner.v1.ops.flash_attn import flash_attn_varlen_func

        x = torch.randn(8, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ids = torch.randint(0, 4, (8, 2), device="cuda", dtype=torch.int32)
        out = torch.compile(lambda a, b: ops.permute(a, b)[0], fullgraph=True)(x, ids)
        assert out.shape == (16, 16) and torch.isfinite(out).all()
        with pytest.raises(NotImplementedError, match="CPU Flash Attention"):
            flash_attn_varlen_func(
                q=torch.randn(4, 2, 16),
                k=torch.randn(4, 2, 16),
                v=torch.randn(4, 2, 16),
                cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
                cu_seqlens_k=torch.tensor([0, 4], dtype=torch.int32),
                max_seqlen_q=4,
                max_seqlen_k=4,
            )

    def test_rms_norm_env_live_toggle_in_auto(self) -> None:
        # 验证 auto rms_norm 随 XTUNER_USE_NATIVE_RMSNORM 实时切换，显式 torch 与 legacy rms_norm 签名正常
        x = torch.randn(4, 32, device="cuda", dtype=torch.bfloat16)
        w = torch.ones(32, device="cuda", dtype=torch.bfloat16)
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "false", "XTUNER_USE_NATIVE_RMSNORM": "0"}):
            assert ops.resolve_rms_norm_op("auto", device="cuda") is TRITON_RMS_NORM
            assert ops.resolve_rms_norm_op("torch", device="cuda") is TORCH_RMS_NORM
            y_tri = ops.rms_norm(x, w, epsilon=1e-5)
        with patch.dict(os.environ, {"XTUNER_USE_NATIVE_RMSNORM": "1"}):
            assert ops.resolve_rms_norm_op("auto", device="cuda") is TORCH_RMS_NORM
            y_nat = ops.rms_norm(x, w, epsilon=1e-5)
        torch.testing.assert_close(y_tri, y_nat, atol=1e-2, rtol=1e-2)
