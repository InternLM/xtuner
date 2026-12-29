"""Slice A1 ``ops_core`` 与静态 ``ops`` 包架构契约测试。

覆盖行为（两级）：
- TestOpsCorePurity
  - test_zero_forbidden_imports: ops_core 全文件（含函数体）零导入 ops/module/model/transformers/safetensors
  - test_zero_module_scope_optional_or_jit_leaf_imports: ops_core 公共模块顶层零可选加速器导入且叶子内核不被顶层引用
- TestStaticOpsExports
  - test_no_module_getattr_and_all_legacy_exports_static: ops 与 ops_core 无 __getattr__ 且 27 个历史导出全部静态存在
  - test_deleted_ops_shims_removed_and_canonical_ops_core_exports: ops.comm / ops.tensor_parallel shim 已删除抛 ModuleNotFoundError，规范 ops_core 导出可用
  - test_ops_sparse_mla_export_is_callable_and_all_symbols_accessible: ops.sparse_mla 为可调用函数且 __all__ 全符号可访问
- TestOpsCoreBlockedDepsSubprocess
  - test_blocked_deps_cpu_import_clean_and_lazy: 屏蔽 19 个可选依赖且无 CUDA 可见卡时顶层导入干净、不加载加速实现叶子
- TestCoreColdStartIsolation
  - test_core_packages_cold_start_without_hf_libs: 屏蔽 transformers/safetensors/huggingface_hub/deep_ep/deep_ep_cpp 后核心包与 deepep 冷启动导入成功
- TestHfOracleEnvHygiene
  - test_rms_norm_and_mha_do_not_mutate_xtuner_hf_impl_env: RMSNorm 与 MultiHeadAttention 构造/前向不篡改 XTUNER_HF_IMPL
- TestTensorParallelLazyDispatch
  - test_dispatchers_resolve_and_cache_on_first_call: attn_row/column_parallel 首次调用才解析后端并缓存转发
  - test_getters_stay_lazy_and_resolve_expected_device_backend: get_attn_*_parallel 保留原行为且按设备返回对应实现
"""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

import xtuner.v1.ops as ops
import xtuner.v1.ops_core as ops_core
from xtuner.v1.ops_core import tensor_parallel as tp_pkg
from xtuner.v1.ops_core.tensor_parallel.protocol import cpu_attn_row_parallel_forward, cpu_column_parallel_forward


_REPO_ROOT = Path(__file__).resolve().parents[2]
_OPS_CORE_DIR = _REPO_ROOT / "xtuner" / "v1" / "ops_core"

_OPTIONAL_DEP_ROOTS = frozenset(
    {
        "flash_attn",
        "flash_attn_interface",
        "flash_mla",
        "triton",
        "cutlass",
        "cuda",
        "cudnn",
        "fla",
        "causal_conv1d",
        "causal_conv1d_cuda",
        "grouped_gemm",
        "deep_gemm",
        "deep_ep",
        "deep_ep_cpp",
        "deep_select",
        "tilelang",
        "lmdeploy",
        "torch_npu",
        "mindspeed",
    }
)
_FORBIDDEN_XTUNER_SUBPKGS = frozenset({"ops", "module", "module_core", "model", "model_core", "model_hf"})
_LEGACY_27_EXPORTS = (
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
)


def _module_package(path: Path) -> str:
    parts = list(path.relative_to(_REPO_ROOT).with_suffix("").parts)
    return ".".join(parts[:-1])


def _is_module_scope_import(stmts: list[ast.stmt]) -> list[ast.Import | ast.ImportFrom]:
    found: list[ast.Import | ast.ImportFrom] = []
    for stmt in stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            found.append(stmt)
        elif isinstance(stmt, ast.If):
            found.extend(_is_module_scope_import(stmt.body))
            found.extend(_is_module_scope_import(stmt.orelse))
        elif isinstance(stmt, (ast.Try, ast.For, ast.While, ast.With)):
            body = getattr(stmt, "body", [])
            found.extend(_is_module_scope_import(body))
            found.extend(_is_module_scope_import(getattr(stmt, "orelse", [])))
            for handler in getattr(stmt, "handlers", []):
                found.extend(_is_module_scope_import(handler.body))
            found.extend(_is_module_scope_import(getattr(stmt, "finalbody", [])))
    return found


class TestOpsCorePurity:
    """验证 Rank 1 ops_core 包的导入纯度与可选依赖隔离。"""

    def test_zero_forbidden_imports(self) -> None:
        # 验证 ops_core 全部 .py 的任何作用域 import 均不指向 Rank2+/旧包或 transformers/safetensors
        offenders: list[str] = []
        for path in sorted(_OPS_CORE_DIR.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            pkg = _module_package(path)
            for node in ast.walk(tree):
                targets: list[str] = []
                if isinstance(node, ast.Import):
                    targets.extend(a.name for a in node.names)
                elif isinstance(node, ast.ImportFrom):
                    base = importlib.util.resolve_name("." * node.level + (node.module or ""), pkg)
                    targets.append(base)
                    targets.extend(f"{base}.{a.name}" for a in node.names)
                else:
                    continue
                for target in targets:
                    parts = target.split(".")
                    bad = parts[0] in {"transformers", "safetensors"} or (
                        parts[:2] == ["xtuner", "v1"] and len(parts) > 2 and parts[2] in _FORBIDDEN_XTUNER_SUBPKGS
                    )
                    if bad:
                        offenders.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno}: {target}")
        assert not offenders, "Forbidden imports in ops_core:\n" + "\n".join(offenders)

    def test_zero_module_scope_optional_or_jit_leaf_imports(self) -> None:
        # 验证 ops_core 公共模块顶层零 19 个可选加速器导入，且 _a2a_triton / _npu 叶子只被函数体内懒导入
        offenders: list[str] = []
        for path in sorted(_OPS_CORE_DIR.rglob("*.py")):
            is_jit_leaf = path.name.startswith("_") and path.name != "__init__.py"
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            pkg = _module_package(path)
            for node in _is_module_scope_import(tree.body):
                targets: list[str] = []
                if isinstance(node, ast.Import):
                    targets.extend(a.name for a in node.names)
                else:
                    base = importlib.util.resolve_name("." * node.level + (node.module or ""), pkg)
                    targets.append(base)
                    targets.extend(f"{base}.{a.name}" for a in node.names)
                for target in targets:
                    if not is_jit_leaf and target.split(".", 1)[0] in _OPTIONAL_DEP_ROOTS:
                        offenders.append(f"optional dep {target} at {path.name}:{node.lineno}")
                    if target.endswith("_a2a_triton") or target.endswith("tensor_parallel._npu"):
                        offenders.append(f"JIT/NPU leaf {target} at {path.name}:{node.lineno}")
        assert not offenders, "Module-scope optional/JIT-leaf imports in ops_core:\n" + "\n".join(offenders)


class TestStaticOpsExports:
    """验证 ops_core 与 ops 顶层 100% 静态导出及旧路径 shim 一致性。"""

    def test_no_module_getattr_and_all_legacy_exports_static(self) -> None:
        # 验证 ops 与 ops_core 均未定义模块级 __getattr__，27 个历史符号全部静态存在于 ops.__all__
        assert "__getattr__" not in vars(ops)
        assert "__getattr__" not in vars(ops_core)
        assert "__getattr__" not in vars(tp_pkg)
        assert len(set(_LEGACY_27_EXPORTS)) == 27
        for name in _LEGACY_27_EXPORTS:
            assert name in ops.__all__ and name in vars(ops), name
        for name in ops_core.__all__:
            assert name in vars(ops_core), name
        assert ops.OptionalDep is ops_core.OptionalDep
        assert ops.attn_row_parallel is ops_core.attn_row_parallel
        assert ops.attn_column_parallel is ops_core.attn_column_parallel

    def test_deleted_ops_shims_removed_and_canonical_ops_core_exports(self) -> None:
        # 验证已删除的 ops.comm / ops.tensor_parallel shim 抛 ModuleNotFoundError，规范 ops_core 导出可用且不加载私有叶子
        import importlib

        import xtuner.v1.ops_core.comm as canonical_comm
        import xtuner.v1.ops_core.tensor_parallel as canonical_tp

        assert canonical_comm.causal_halo_exchange is ops_core.causal_halo_exchange
        assert canonical_tp.attn_row_parallel is ops_core.attn_row_parallel
        for deleted_shim in ("xtuner.v1.ops.comm", "xtuner.v1.ops.tensor_parallel"):
            with pytest.raises(ModuleNotFoundError):
                importlib.import_module(deleted_shim)
        assert "xtuner.v1.ops_core.comm._a2a_triton" not in sys.modules
        assert "xtuner.v1.ops_core.tensor_parallel._npu" not in sys.modules

    def test_ops_sparse_mla_export_is_callable_and_all_symbols_accessible(self) -> None:
        # 验证 ops.sparse_mla 导出为可调用函数而非同名子模块，且 __all__ 每个符号均可访问
        import importlib

        sparse_mla_pkg = importlib.import_module("xtuner.v1.ops.sparse_mla")
        assert callable(ops.sparse_mla)
        assert ops.sparse_mla is sparse_mla_pkg.sparse_mla
        for name in ops.__all__:
            assert getattr(ops, name) is not None, name


class TestOpsCoreBlockedDepsSubprocess:
    """验证 blocked-deps 子进程中 ops_core / ops 导入安全且不提前解析设备后端。"""

    def test_blocked_deps_cpu_import_clean_and_lazy(self) -> None:
        # 在子进程屏蔽全部 19 个可选依赖并设 CUDA_VISIBLE_DEVICES=''，导入新核心包与旧包后断言零 CUDA 初始化、零加速叶子加载
        script = r"""
import importlib
import importlib.util
import sys

BLOCKED = {
    "flash_attn", "flash_attn_interface", "flash_mla", "triton", "cutlass", "cuda", "cudnn",
    "fla", "causal_conv1d", "causal_conv1d_cuda", "grouped_gemm", "deep_gemm", "deep_ep",
    "deep_ep_cpp", "deep_select", "tilelang", "lmdeploy", "torch_npu", "mindspeed",
}

class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ModuleNotFoundError("Blocked optional dependency: " + fullname)
        return None

_orig_find_spec = importlib.util.find_spec
def _safe_find_spec(name, package=None):
    if name.split(".", 1)[0] in BLOCKED:
        return None
    return _orig_find_spec(name, package)

importlib.util.find_spec = _safe_find_spec
sys.meta_path.insert(0, _Blocker())

import torch
for mod in (
    "xtuner.v1.ops_core",
    "xtuner.v1.ops_core.base",
    "xtuner.v1.ops_core.comm",
    "xtuner.v1.ops_core.tensor_parallel",
    "xtuner.v1.ops",
):
    importlib.import_module(mod)

for deleted_shim in ("xtuner.v1.ops.comm", "xtuner.v1.ops.tensor_parallel"):
    try:
        importlib.import_module(deleted_shim)
    except ModuleNotFoundError:
        pass
    else:
        raise AssertionError(deleted_shim + " shim must be deleted")

import xtuner.v1.ops as ops
import xtuner.v1.ops_core as ops_core
assert "__getattr__" not in vars(ops) and "__getattr__" not in vars(ops_core)
assert all(hasattr(ops, n) for n in ops.__all__)
for forbidden_loaded in (
    "xtuner.v1.ops_core.tensor_parallel.cuda",
    "xtuner.v1.ops_core.tensor_parallel._npu",
    "xtuner.v1.ops_core.comm._a2a_triton",
    "triton",
    "torch_npu",
):
    assert forbidden_loaded not in sys.modules, forbidden_loaded + " was imported at module load"
assert not torch.cuda.is_initialized(), "import initialized CUDA"
print("OPS_CORE_BLOCKED_IMPORT_OK")
"""
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            PYTHONPATH=str(_REPO_ROOT),
            PYTHONDONTWRITEBYTECODE="1",
            XTUNER_DETERMINISTIC="0",
        )
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, env=env)
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "OPS_CORE_BLOCKED_IMPORT_OK" in proc.stdout


class TestCoreColdStartIsolation:
    """验证 *_core 与 deepep 在屏蔽 HF 三包与 deep_ep 的全新子进程中可冷启动导入。"""

    def test_core_packages_cold_start_without_hf_libs(self) -> None:
        # 验证屏蔽 transformers/safetensors/huggingface_hub/deep_ep/deep_ep_cpp 后核心包与 deepep 导入成功且不加载被禁库
        script = r"""
import importlib
import importlib.util
import sys

BLOCKED = {"transformers", "safetensors", "huggingface_hub", "deep_ep", "deep_ep_cpp"}

class _Blocker:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in BLOCKED:
            raise ModuleNotFoundError("Blocked HF library: " + fullname)
        return None

_orig_find_spec = importlib.util.find_spec
def _safe_find_spec(name, package=None):
    if name.split(".", 1)[0] in BLOCKED:
        return None
    return _orig_find_spec(name, package)

importlib.util.find_spec = _safe_find_spec
sys.meta_path.insert(0, _Blocker())

for mod in (
    "xtuner.v1.ops_core",
    "xtuner.v1.module_core",
    "xtuner.v1.model_core",
    "xtuner.v1.model_core.base",
    "xtuner.v1.model_core.backbone",
    "xtuner.v1.model_core.moe",
    "xtuner.v1.model_core.fsdp_topology",
    "xtuner.v1.model_core.compile_resolver",
    "xtuner.v1.module_core.dispatcher.deepep",
):
    importlib.import_module(mod)

loaded = sorted(m for m in sys.modules if m.split(".", 1)[0] in BLOCKED)
assert not loaded, f"HF libraries loaded during core cold start: {loaded}"
print("CORE_COLD_START_OK")
"""
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            PYTHONPATH=str(_REPO_ROOT),
            PYTHONDONTWRITEBYTECODE="1",
            XTUNER_DETERMINISTIC="0",
        )
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120, env=env)
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "CORE_COLD_START_OK" in proc.stdout


class TestHfOracleEnvHygiene:
    """验证 RMSNorm 与 MultiHeadAttention 构造/前向不篡改进程级 XTUNER_HF_IMPL。"""

    @pytest.mark.parametrize("env_value", ["true", "false"])
    def test_rms_norm_and_mha_do_not_mutate_xtuner_hf_impl_env(
        self, monkeypatch: pytest.MonkeyPatch, env_value: str
    ) -> None:
        # 验证 env=true/false 下构造并运行 RMSNorm 与 MultiHeadAttention 时环境变量全程保持原值
        from xtuner.v1.data_proto import SequenceContext
        from xtuner.v1.module.attention import MHAConfig, MultiHeadAttention
        from xtuner.v1.module_core.rms_norm import RMSNorm

        monkeypatch.setenv("XTUNER_HF_IMPL", env_value)
        seen_env: list[str | None] = []

        class _RecordingRMSNormOp:
            name = "recording_rms_norm"
            supports_fullgraph_compile = True
            is_non_differentiable_selection = False

            def __init__(self, oracle: "_RecordingRMSNormOp | None" = None) -> None:
                self._oracle = oracle

            def is_available(self, device: str = "cuda") -> bool:
                return True

            def require_available(self, device: str = "cuda") -> None:
                seen_env.append(os.environ.get("XTUNER_HF_IMPL"))

            def oracle_op(self) -> "_RecordingRMSNormOp":
                return self._oracle if self._oracle is not None else self

            def __call__(self, x: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
                seen_env.append(os.environ.get("XTUNER_HF_IMPL"))
                return x

        class _RecordingAttnOp:
            name = "recording_attn"
            supports_fullgraph_compile = True
            is_non_differentiable_selection = False

            def __init__(self, oracle: "_RecordingAttnOp | None" = None) -> None:
                self._oracle = oracle

            def is_available(self, device: str = "cuda") -> bool:
                return True

            def require_available(self, device: str = "cuda") -> None:
                seen_env.append(os.environ.get("XTUNER_HF_IMPL"))

            def oracle_op(self) -> "_RecordingAttnOp":
                return self._oracle if self._oracle is not None else self

            def __call__(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
                seen_env.append(os.environ.get("XTUNER_HF_IMPL"))
                return {"raw_output": v.transpose(1, 2), "softmax_lse": None, "attn_logits": None}

        prod_rms_op = _RecordingRMSNormOp(_RecordingRMSNormOp())
        rms = RMSNorm(8, op_backend=cast(Any, prod_rms_op))
        assert rms.rms_norm_op is prod_rms_op
        _ = rms(torch.randn(2, 8))
        assert os.environ["XTUNER_HF_IMPL"] == env_value

        prod_attn_op = _RecordingAttnOp(_RecordingAttnOp())
        attn = MultiHeadAttention(
            MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, rope_style=None),
            hidden_size=16,
            attn_op_override=cast(Any, prod_attn_op),
        )
        assert attn.attn_op is prod_attn_op
        cu = cast(torch.IntTensor, torch.tensor([0, 2], dtype=torch.int32))
        seq_ctx = SequenceContext(
            input_ids=cast(torch.LongTensor, torch.zeros(1, 2, dtype=torch.long)),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=2,
            max_length_k=2,
        )
        out = attn(torch.randn(1, 2, 16), None, seq_ctx)
        assert out.projected_output.shape == (1, 2, 16)
        assert os.environ["XTUNER_HF_IMPL"] == env_value
        assert seen_env and all(val == env_value for val in seen_env), seen_env


class TestTensorParallelLazyDispatch:
    """验证 tensor_parallel 延迟首次调用解析与后端缓存转发行为。"""

    def test_dispatchers_resolve_and_cache_on_first_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 attn_row_parallel / attn_column_parallel 导入后未解析后端，首次调用各解析一次并在第二次调用复用缓存
        row_calls: list[tuple[Any, ...]] = []
        col_calls: list[tuple[Any, ...]] = []
        factories = {"row": 0, "col": 0}
        row_sentinel = object()
        col_sentinel: tuple[object, object, object] = (object(), object(), object())

        def fake_row_backend(*args: Any) -> object:
            row_calls.append(args)
            return row_sentinel

        def fake_col_backend(*args: Any) -> tuple[object, object, object]:
            col_calls.append(args)
            return col_sentinel

        def fake_get_row() -> Any:
            factories["row"] += 1
            return fake_row_backend

        def fake_get_col() -> Any:
            factories["col"] += 1
            return fake_col_backend

        monkeypatch.setattr(tp_pkg, "_ATTN_ROW_BACKEND", None)
        monkeypatch.setattr(tp_pkg, "_ATTN_COL_BACKEND", None)
        monkeypatch.setattr(tp_pkg, "get_attn_rowwise_parallel", fake_get_row)
        monkeypatch.setattr(tp_pkg, "get_attn_colwise_parallel", fake_get_col)
        assert factories == {"row": 0, "col": 0}

        x = torch.randn(4, 8)
        proj = nn.Linear(8, 8)
        mesh = cast(DeviceMesh, object())
        assert tp_pkg.attn_row_parallel(x, proj, mesh) is row_sentinel
        assert tp_pkg.attn_row_parallel(x + 1, proj, mesh) is row_sentinel
        assert tp_pkg.attn_column_parallel(x, proj, proj, proj, mesh) is col_sentinel
        assert tp_pkg.attn_column_parallel(x + 1, proj, proj, proj, mesh) is col_sentinel

        assert factories == {"row": 1, "col": 1}
        assert len(row_calls) == 2 and len(col_calls) == 2
        assert row_calls[1][0] is not x and torch.equal(row_calls[1][0], x + 1)
        assert col_calls[0] == (x, proj, proj, proj, mesh)

    def test_getters_stay_lazy_and_resolve_expected_device_backend(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 get_attn_*_parallel 在 CPU 设备返回 protocol CPU 占位函数、在 CUDA 设备按需返回 cuda.py 实现
        import xtuner.v1.utils as xt_utils

        monkeypatch.setattr(xt_utils, "get_device", lambda: "cpu")
        assert tp_pkg.get_attn_rowwise_parallel() is cpu_attn_row_parallel_forward
        assert tp_pkg.get_attn_colwise_parallel() is cpu_column_parallel_forward

        monkeypatch.setattr(xt_utils, "get_device", lambda: "cuda")
        from xtuner.v1.ops_core.tensor_parallel.cuda import attn_column_parallel_forward, attn_row_parallel_forward

        assert tp_pkg.get_attn_rowwise_parallel() is attn_row_parallel_forward
        assert tp_pkg.get_attn_colwise_parallel() is attn_column_parallel_forward
