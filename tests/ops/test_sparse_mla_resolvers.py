"""L1 sparse_mla static resolver and OpBackend availability contract CPU tests.

TestSparseMLAResolvers
    test_all_non_torch_backends_unavailable_on_cpu  全部 8 个 CUDA 非 torch 算子实例在 CPU 下不可用且 10 个后端名按显式设备预热
    test_ensure_runtime_helpers_call_concrete_singletons_once  ensure_* 在 env=false/true 下均只直接调用具体后端 require_available 一次
    test_ensure_runtime_helpers_fail_when_runtime_blocked_under_hf_oracle  XTUNER_HF_IMPL=true 下 ensure_* 仍传播运行时阻塞错误
    test_cuda_unavailable_returns_false_for_all_cuda_ops  CUDA 不可用时所有 CUDA 后端 is_available("cuda") 均为 False
    test_deep_select_is_available_tracks_deep_select_dep  TileLangDeepSelectDSAOp 的 is_available 与 _DEEP_SELECT_EXT 一致
    test_torch_backends_available_on_cpu  torch SparseMLA/DSAIndexer 后端在 CPU 可用且与解析器一致
"""

import importlib
from typing import Any
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.ops.sparse_mla import (
    DSAIndexerBackend,
    SparseMLABackend,
    ensure_cudnn_dsa_runtime_available,
    ensure_cute_dsl_runtime_available,
    ensure_deep_select_runtime_available,
    ensure_flash_mla_cudnn_runtime_available,
    ensure_flash_mla_runtime_available,
    ensure_tilelang_runtime_available,
)


sm = importlib.import_module("xtuner.v1.ops.sparse_mla")


_CUDA_SPARSE_MLA_OPS = (
    sm.TILELANG_SPARSE_MLA,
    sm.CUDNN_DSA_SPARSE_MLA,
    sm.FLASH_MLA_SPARSE_MLA,
    sm.FLASH_MLA_CUDNN_SPARSE_MLA,
)
_CUDA_DSA_INDEXER_OPS = (
    sm.TILELANG_DSA_INDEXER,
    sm.TILELANG_DEEP_SELECT_INDEXER,
    sm.DEEP_GEMM_FP8_INDEXER,
    sm.CUTE_DSL_INDEXER,
)
_ALL_CUDA_OPS = _CUDA_SPARSE_MLA_OPS + _CUDA_DSA_INDEXER_OPS

_SPARSE_MLA_BACKEND_OPS: dict[SparseMLABackend, Any] = {
    "tilelang": sm.TILELANG_SPARSE_MLA,
    "cudnn_dsa": sm.CUDNN_DSA_SPARSE_MLA,
    "flash_mla": sm.FLASH_MLA_SPARSE_MLA,
    "flash_mla_cudnn": sm.FLASH_MLA_CUDNN_SPARSE_MLA,
}
_DSA_INDEXER_BACKEND_OPS: dict[DSAIndexerBackend, Any] = {
    "tilelang": sm.TILELANG_DSA_INDEXER,
    "cudnn_dsa": sm.TILELANG_DSA_INDEXER,
    "flash_mla": sm.TILELANG_DSA_INDEXER,
    "tilelang_deepselect": sm.TILELANG_DEEP_SELECT_INDEXER,
    "deep_gemm_fp8": sm.DEEP_GEMM_FP8_INDEXER,
    "cute_dsl": sm.CUTE_DSL_INDEXER,
}
_ENSURE_RUNTIME_HELPERS: tuple[tuple[Any, Any, dict[str, Any], str], ...] = (
    (ensure_tilelang_runtime_available, sm.TILELANG_SPARSE_MLA, {}, "tilelang"),
    (ensure_cudnn_dsa_runtime_available, sm.CUDNN_DSA_SPARSE_MLA, {}, "cudnn_dsa"),
    (ensure_flash_mla_runtime_available, sm.FLASH_MLA_SPARSE_MLA, {}, "flash_mla"),
    (ensure_deep_select_runtime_available, sm.TILELANG_DEEP_SELECT_INDEXER, {}, "tilelang_deepselect"),
    (
        ensure_flash_mla_cudnn_runtime_available,
        sm.FLASH_MLA_CUDNN_SPARSE_MLA,
        {"attn_sink": True},
        "flash_mla_cudnn",
    ),
    (ensure_cute_dsl_runtime_available, sm.CUTE_DSL_INDEXER, {}, "cute_dsl"),
)
_ENSURE_RUNTIME_IDS = [entry[3] for entry in _ENSURE_RUNTIME_HELPERS]


class TestSparseMLAResolvers:
    """验证 sparse_mla / dsa_indexer OpBackend 的 is_available 与
    device/可选依赖契约一致。"""

    def test_all_non_torch_backends_unavailable_on_cpu(self) -> None:
        # 验证全部 8 个非 torch CUDA 算子实例在 CPU 下不可用，10 个后端名解析时调用 require_available("cpu") 且伪造别名已删除
        assert not hasattr(sm, "CUDNN_DSA_INDEXER")
        assert not hasattr(sm, "FLASH_MLA_INDEXER")
        assert len(_ALL_CUDA_OPS) == 8
        for op in _ALL_CUDA_OPS:
            assert op.is_available("cpu") is False, f"{op.name} must be unavailable on CPU"
            assert op.is_available("cpu:0") is False, f"{op.name} must be unavailable on cpu:0"
        for mb_name, expected_op in _SPARSE_MLA_BACKEND_OPS.items():
            with patch.object(expected_op, "require_available") as require:
                resolved = sm.resolve_sparse_mla_op(mb_name, device="cpu")
            assert resolved is expected_op
            require.assert_called_once_with("cpu")
        for dsa_name, expected_idx_op in _DSA_INDEXER_BACKEND_OPS.items():
            with patch.object(expected_idx_op, "require_available") as require:
                resolved_idx = sm.resolve_dsa_indexer_op(dsa_name, device="cpu")
            assert resolved_idx is expected_idx_op
            require.assert_called_once_with("cpu")

    @pytest.mark.parametrize("env_value", ["false", "true"])
    @pytest.mark.parametrize(("helper", "op", "kwargs", "_id"), _ENSURE_RUNTIME_HELPERS, ids=_ENSURE_RUNTIME_IDS)
    def test_ensure_runtime_helpers_call_concrete_singletons_once(
        self,
        monkeypatch: pytest.MonkeyPatch,
        env_value: str,
        helper: Any,
        op: Any,
        kwargs: dict[str, Any],
        _id: str,
    ) -> None:
        # 验证 env=false/true 下 ensure_* 均直接调用具体后端 require_available 一次并透传参数
        monkeypatch.setenv("XTUNER_HF_IMPL", env_value)
        calls: list[dict[str, Any]] = []

        def record(**received: Any) -> None:
            calls.append(received)

        monkeypatch.setattr(op, "require_available", record)
        helper(**kwargs)
        assert calls == [kwargs]

    @pytest.mark.parametrize(("helper", "op", "kwargs", "_id"), _ENSURE_RUNTIME_HELPERS, ids=_ENSURE_RUNTIME_IDS)
    def test_ensure_runtime_helpers_fail_when_runtime_blocked_under_hf_oracle(
        self, monkeypatch: pytest.MonkeyPatch, helper: Any, op: Any, kwargs: dict[str, Any], _id: str
    ) -> None:
        # 验证 XTUNER_HF_IMPL=true 时 ensure_* 仍直接调用具体后端并传播运行时阻塞错误而非切回 oracle
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")

        def blocked(**received: Any) -> None:
            raise RuntimeError(f"{op.name} runtime blocked")

        monkeypatch.setattr(op, "require_available", blocked)
        with pytest.raises(RuntimeError, match="runtime blocked"):
            helper(**kwargs)

    def test_cuda_unavailable_returns_false_for_all_cuda_ops(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 torch.cuda.is_available() 为 False 时即使 device="cuda" 也全部返回 False 而不抛异常
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        for op in _ALL_CUDA_OPS:
            assert op.is_available("cuda") is False

    def test_deep_select_is_available_tracks_deep_select_dep(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 deep_select 缺失时 TileLangDeepSelectDSAOp.is_available 为 False，而普通 TileLangDSAIndexerOp 不受影响
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(sm._TILELANG_EXT, "_loaded", True)
        monkeypatch.setattr(sm._TILELANG_EXT, "_module", object())
        tilelang_module = importlib.import_module("xtuner.v1.ops.sparse_mla.tilelang")
        monkeypatch.setattr(tilelang_module, "_tilelang_runtime_import_error", lambda: None)

        monkeypatch.setattr(sm._DEEP_SELECT_EXT, "_loaded", True)
        monkeypatch.setattr(sm._DEEP_SELECT_EXT, "_module", None)
        assert sm.TILELANG_DEEP_SELECT_INDEXER.is_available("cuda") is False
        with patch.object(sm.TILELANG_DEEP_SELECT_INDEXER, "require_available") as require:
            resolved = sm.resolve_dsa_indexer_op("tilelang_deepselect", device="cuda")
        assert resolved is sm.TILELANG_DEEP_SELECT_INDEXER
        require.assert_called_once_with("cuda")
        assert resolved.is_available("cuda") is False
        assert sm.TILELANG_DSA_INDEXER.is_available("cuda") is True

        monkeypatch.setattr(sm._DEEP_SELECT_EXT, "_module", object())
        assert sm.TILELANG_DEEP_SELECT_INDEXER.is_available("cuda") is True

    def test_torch_backends_available_on_cpu(self) -> None:
        # 验证 torch 参考后端在 CPU 上可用且解析器单例一致
        assert sm.TORCH_SPARSE_MLA.is_available("cpu") is True
        assert sm.TORCH_DSA_INDEXER.is_available("cpu") is True
        assert sm.resolve_sparse_mla_op("torch", device="cpu") is sm.TORCH_SPARSE_MLA
        assert sm.resolve_dsa_indexer_op("torch", device="cpu") is sm.TORCH_DSA_INDEXER
