# Copyright (c) OpenMMLab. All rights reserved.
"""L1 SparseMLA and DSA indexer ops with static ``match`` resolution and ``OptionalDep`` checks."""

from typing import assert_never

import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.ops_core.base import OptionalDep, resolve_device_type, use_hf_oracle

from .protocol import (
    DSAIndexerBackend,
    DSAIndexerOp,
    DSATopKIndicesProtocol,
    SparseMLABackend,
    SparseMLAOp,
    SparseMLAOutputs,
    SparseMLAProtocol,
)
from .pytorch import torch_dsa_topk_indices, torch_sparse_mla


_FLASH_MLA_EXT = OptionalDep("flash_mla", install_hint="Install flash_mla matching the CUDA toolkit")
_CUDNN_DSA_EXT = OptionalDep("cudnn.deepseek_sparse_attention", install_hint="pip install nvidia-cudnn-frontend")
_TILELANG_EXT = OptionalDep("tilelang", install_hint="pip install tilelang")
_DEEP_SELECT_EXT = OptionalDep(
    "deep_select", install_hint="Install DeepSelect from https://github.com/deepseek-ai/DeepSelect"
)
_CUTLASS_DSL_EXT = OptionalDep("cutlass", install_hint="pip install nvidia-cutlass-dsl==4.5.2")
_DEEP_GEMM_EXT = OptionalDep("deep_gemm", install_hint="Install DeepGEMM from https://github.com/deepseek-ai/DeepGEMM")


def _is_cuda_device(device: str) -> bool:
    return str(device).split(":", 1)[0] == "cuda" and torch.cuda.is_available()


def _require_tilelang_runtime() -> None:
    # 先用子进程探活隔离损坏的 C++ 扩展，再经 OptionalDep 预热宿主进程内模块
    from .tilelang import ensure_tilelang_runtime_available as _ensure

    _ensure()
    _TILELANG_EXT.require()


class TorchSparseMLAOp(SparseMLAOp):
    name = "torch"

    def oracle_op(self) -> "TorchSparseMLAOp":
        return self

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        scaling: float | None,
        value_dim: int | None = None,
        *,
        attn_sink: torch.Tensor | None = None,
    ) -> SparseMLAOutputs:
        return torch_sparse_mla(q, kv, indices, scaling=scaling, value_dim=value_dim, attn_sink=attn_sink)


class TileLangSparseMLAOp(SparseMLAOp):
    name = "tilelang"

    def is_available(self, device: str = "cuda") -> bool:
        from .tilelang import _tilelang_runtime_import_error

        return _is_cuda_device(device) and _TILELANG_EXT.is_available() and _tilelang_runtime_import_error() is None

    def require_available(self, device: str = "cuda", *, attn_sink: bool = False) -> None:
        _require_tilelang_runtime()

    def oracle_op(self) -> TorchSparseMLAOp:
        return TORCH_SPARSE_MLA

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        scaling: float | None,
        value_dim: int | None = None,
        *,
        attn_sink: torch.Tensor | None = None,
    ) -> SparseMLAOutputs:
        if attn_sink is not None:
            raise ValueError("tilelang SparseMLA backend does not support attn_sink")
        from .tilelang import tilelang_sparse_mla

        return tilelang_sparse_mla(q, kv, indices, scaling=scaling, value_dim=value_dim)


class CuDNNDSASparseMLAOp(SparseMLAOp):
    name = "cudnn_dsa"

    def is_available(self, device: str = "cuda") -> bool:
        return _is_cuda_device(device) and _CUDNN_DSA_EXT.is_available() and _FLASH_MLA_EXT.is_available()

    def require_available(self, device: str = "cuda", *, attn_sink: bool = False) -> None:
        from .cudnn_dsa import ensure_cudnn_dsa_runtime_available as _ensure

        _ensure()
        _CUDNN_DSA_EXT.require()
        _FLASH_MLA_EXT.require()

    def oracle_op(self) -> TorchSparseMLAOp:
        return TORCH_SPARSE_MLA

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        scaling: float | None,
        value_dim: int | None = None,
        *,
        attn_sink: torch.Tensor | None = None,
    ) -> SparseMLAOutputs:
        if attn_sink is not None:
            raise ValueError("cudnn_dsa SparseMLA backend does not support attn_sink; use flash_mla_cudnn")
        from .cudnn_dsa import cudnn_dsa_sparse_mla

        return cudnn_dsa_sparse_mla(q, kv, indices, scaling=scaling, value_dim=value_dim)


class FlashMLASparseMLAOp(SparseMLAOp):
    name = "flash_mla"

    def is_available(self, device: str = "cuda") -> bool:
        return _is_cuda_device(device) and _FLASH_MLA_EXT.is_available()

    def require_available(self, device: str = "cuda", *, attn_sink: bool = False) -> None:
        from .flash_mla import ensure_flash_mla_runtime_available as _ensure

        _ensure()
        _FLASH_MLA_EXT.require()

    def oracle_op(self) -> TorchSparseMLAOp:
        return TORCH_SPARSE_MLA

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        scaling: float | None,
        value_dim: int | None = None,
        *,
        attn_sink: torch.Tensor | None = None,
    ) -> SparseMLAOutputs:
        if attn_sink is not None:
            raise ValueError("flash_mla SparseMLA backend does not support attn_sink; use flash_mla_cudnn")
        from .flash_mla import flash_mla_sparse_mla

        return flash_mla_sparse_mla(q, kv, indices, scaling=scaling, value_dim=value_dim)


class FlashMLACuDNNSparseMLAOp(SparseMLAOp):
    name = "flash_mla_cudnn"

    def is_available(self, device: str = "cuda") -> bool:
        return _is_cuda_device(device) and _FLASH_MLA_EXT.is_available() and _CUDNN_DSA_EXT.is_available()

    def require_available(self, device: str = "cuda", *, attn_sink: bool = False) -> None:
        from .flash_mla_cudnn import ensure_flash_mla_cudnn_runtime_available as _ensure

        _ensure(attn_sink=attn_sink)
        _FLASH_MLA_EXT.require()
        _CUDNN_DSA_EXT.require()

    def oracle_op(self) -> TorchSparseMLAOp:
        return TORCH_SPARSE_MLA

    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        scaling: float | None,
        value_dim: int | None = None,
        *,
        attn_sink: torch.Tensor | None = None,
    ) -> SparseMLAOutputs:
        from .flash_mla_cudnn import flash_mla_cudnn_sparse_mla

        return flash_mla_cudnn_sparse_mla(q, kv, indices, scaling, value_dim, attn_sink=attn_sink)


class TorchDSAIndexerOp(DSAIndexerOp):
    name = "torch"
    is_non_differentiable_selection = True

    def oracle_op(self) -> "TorchDSAIndexerOp":
        return self

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        seq_ctx: SequenceContext,
        *,
        index_head_dim: int,
        index_topk: int,
        query_chunk_size: int | None = None,
    ) -> torch.Tensor:
        return torch_dsa_topk_indices(
            q,
            k,
            weights,
            seq_ctx,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            query_chunk_size=query_chunk_size,
        )


class TileLangDSAIndexerOp(DSAIndexerOp):
    name = "tilelang"
    is_non_differentiable_selection = True

    def __init__(self, backend: str = "tilelang") -> None:
        self.name = backend

    def is_available(self, device: str = "cuda") -> bool:
        from .tilelang import _tilelang_runtime_import_error

        return _is_cuda_device(device) and _TILELANG_EXT.is_available() and _tilelang_runtime_import_error() is None

    def require_available(self, device: str = "cuda") -> None:
        _require_tilelang_runtime()

    def oracle_op(self) -> TorchDSAIndexerOp:
        return TORCH_DSA_INDEXER

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        seq_ctx: SequenceContext,
        *,
        index_head_dim: int,
        index_topk: int,
        query_chunk_size: int | None = None,
    ) -> torch.Tensor:
        from .tilelang import tilelang_dsa_topk_indices

        return tilelang_dsa_topk_indices(
            q,
            k,
            weights,
            seq_ctx,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            query_chunk_size=query_chunk_size,
        )


class TileLangDeepSelectDSAOp(TileLangDSAIndexerOp):
    def __init__(self) -> None:
        super().__init__(backend="tilelang_deepselect")

    def is_available(self, device: str = "cuda") -> bool:
        return super().is_available(device) and _DEEP_SELECT_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        super().require_available(device)
        _DEEP_SELECT_EXT.require()

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        seq_ctx: SequenceContext,
        *,
        index_head_dim: int,
        index_topk: int,
        query_chunk_size: int | None = None,
    ) -> torch.Tensor:
        from .tilelang import tilelang_dsa_topk_indices

        return tilelang_dsa_topk_indices(
            q,
            k,
            weights,
            seq_ctx,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            query_chunk_size=query_chunk_size,
            selector="deep_select",
        )


class DeepGemmFP8DSAIndexerOp(DSAIndexerOp):
    name = "deep_gemm_fp8"
    is_non_differentiable_selection = True

    def is_available(self, device: str = "cuda") -> bool:
        return _is_cuda_device(device) and _DEEP_GEMM_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        _DEEP_GEMM_EXT.require()

    def oracle_op(self) -> TorchDSAIndexerOp:
        return TORCH_DSA_INDEXER

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        seq_ctx: SequenceContext,
        *,
        index_head_dim: int,
        index_topk: int,
        query_chunk_size: int | None = None,
    ) -> torch.Tensor:
        from ._lmdeploy_fp8_index import lmdeploy_fp8_dsa_topk_indices

        return lmdeploy_fp8_dsa_topk_indices(
            q,
            k,
            weights,
            seq_ctx,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            query_chunk_size=query_chunk_size,
        )


class CuteDSLDSAIndexerOp(DSAIndexerOp):
    name = "cute_dsl"
    is_non_differentiable_selection = True

    def is_available(self, device: str = "cuda") -> bool:
        return (
            _is_cuda_device(device)
            and _CUTLASS_DSL_EXT.is_available()
            and torch.cuda.get_device_capability() == (9, 0)
        )

    def require_available(self, device: str = "cuda") -> None:
        if not _CUTLASS_DSL_EXT.is_available():
            raise RuntimeError("CuTe DSL DSA indexer requires nvidia-cutlass-dsl==4.5.2.")
        from ._cute_dsl_indexer_topk import ensure_cute_dsl_runtime_available as _ensure

        _ensure()

    def oracle_op(self) -> TorchDSAIndexerOp:
        return TORCH_DSA_INDEXER

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        seq_ctx: SequenceContext,
        *,
        index_head_dim: int,
        index_topk: int,
        query_chunk_size: int | None = None,
    ) -> torch.Tensor:
        from ._cute_dsl_indexer_topk import cute_dsl_dsa_topk_indices

        return cute_dsl_dsa_topk_indices(
            q,
            k,
            weights,
            seq_ctx,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            query_chunk_size=query_chunk_size,
        )


TORCH_SPARSE_MLA = TorchSparseMLAOp()
TILELANG_SPARSE_MLA = TileLangSparseMLAOp()
CUDNN_DSA_SPARSE_MLA = CuDNNDSASparseMLAOp()
FLASH_MLA_SPARSE_MLA = FlashMLASparseMLAOp()
FLASH_MLA_CUDNN_SPARSE_MLA = FlashMLACuDNNSparseMLAOp()

TORCH_DSA_INDEXER = TorchDSAIndexerOp()
TILELANG_DSA_INDEXER = TileLangDSAIndexerOp()
TILELANG_DEEP_SELECT_INDEXER = TileLangDeepSelectDSAOp()
DEEP_GEMM_FP8_INDEXER = DeepGemmFP8DSAIndexerOp()
CUTE_DSL_INDEXER = CuteDSLDSAIndexerOp()


def resolve_sparse_mla_op(
    backend: SparseMLABackend | SparseMLAOp,
    *,
    device: str | torch.device | None = "auto",
) -> SparseMLAOp:
    dev = resolve_device_type(device)
    if not isinstance(backend, str):
        backend.require_available(dev)
        return backend.oracle_op() if use_hf_oracle() else backend
    if use_hf_oracle():
        return TORCH_SPARSE_MLA
    match backend:
        case "torch":
            return TORCH_SPARSE_MLA
        case "tilelang":
            TILELANG_SPARSE_MLA.require_available(dev)
            return TILELANG_SPARSE_MLA
        case "cudnn_dsa":
            CUDNN_DSA_SPARSE_MLA.require_available(dev)
            return CUDNN_DSA_SPARSE_MLA
        case "flash_mla":
            FLASH_MLA_SPARSE_MLA.require_available(dev)
            return FLASH_MLA_SPARSE_MLA
        case "flash_mla_cudnn":
            FLASH_MLA_CUDNN_SPARSE_MLA.require_available(dev)
            return FLASH_MLA_CUDNN_SPARSE_MLA
        case _:
            assert_never(backend)


def resolve_dsa_indexer_op(
    backend: DSAIndexerBackend | DSAIndexerOp,
    *,
    device: str | torch.device | None = "auto",
) -> DSAIndexerOp:
    dev = resolve_device_type(device)
    if not isinstance(backend, str):
        backend.require_available(dev)
        return backend.oracle_op() if use_hf_oracle() else backend
    if use_hf_oracle():
        return TORCH_DSA_INDEXER
    match backend:
        case "torch":
            return TORCH_DSA_INDEXER
        case "tilelang" | "cudnn_dsa" | "flash_mla":
            # 历史上 cudnn_dsa/flash_mla indexer 后端均复用 TileLang top-k 实现，不再保留伪造别名对象
            TILELANG_DSA_INDEXER.require_available(dev)
            return TILELANG_DSA_INDEXER
        case "tilelang_deepselect":
            TILELANG_DEEP_SELECT_INDEXER.require_available(dev)
            return TILELANG_DEEP_SELECT_INDEXER
        case "deep_gemm_fp8":
            DEEP_GEMM_FP8_INDEXER.require_available(dev)
            return DEEP_GEMM_FP8_INDEXER
        case "cute_dsl":
            CUTE_DSL_INDEXER.require_available(dev)
            return CUTE_DSL_INDEXER
        case _:
            assert_never(backend)


def get_sparse_mla(backend: SparseMLABackend) -> SparseMLAProtocol:
    return resolve_sparse_mla_op(backend)


def sparse_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    scaling: float | None,
    value_dim: int | None = None,
    backend: SparseMLABackend = "torch",
    *,
    attn_sink: torch.Tensor | None = None,
) -> SparseMLAOutputs:
    return resolve_sparse_mla_op(backend)(q, kv, indices, scaling=scaling, value_dim=value_dim, attn_sink=attn_sink)


def get_dsa_topk_indices(backend: DSAIndexerBackend) -> DSATopKIndicesProtocol:
    return resolve_dsa_indexer_op(backend)


def dsa_topk_indices(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    seq_ctx: SequenceContext,
    *,
    index_head_dim: int,
    index_topk: int,
    backend: DSAIndexerBackend = "torch",
    query_chunk_size: int | None = None,
) -> torch.Tensor:
    return resolve_dsa_indexer_op(backend)(
        q,
        k,
        weights,
        seq_ctx,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        query_chunk_size=query_chunk_size,
    )


def ensure_tilelang_runtime_available() -> None:
    TILELANG_SPARSE_MLA.require_available()


def ensure_cudnn_dsa_runtime_available() -> None:
    CUDNN_DSA_SPARSE_MLA.require_available()


def ensure_flash_mla_runtime_available() -> None:
    FLASH_MLA_SPARSE_MLA.require_available()


def ensure_deep_select_runtime_available() -> None:
    TILELANG_DEEP_SELECT_INDEXER.require_available()


def ensure_flash_mla_cudnn_runtime_available(attn_sink: bool = False) -> None:
    FLASH_MLA_CUDNN_SPARSE_MLA.require_available(attn_sink=attn_sink)


def ensure_cute_dsl_runtime_available() -> None:
    CUTE_DSL_INDEXER.require_available()


def sparse_mla_fwd_interface(*args, **kwargs):
    from ._tilelang_sparse_mla_fwd import sparse_mla_fwd_interface as _impl

    return _impl(*args, **kwargs)


def sparse_mla_bwd(*args, **kwargs):
    from ._tilelang_sparse_mla_bwd import sparse_mla_bwd as _impl

    return _impl(*args, **kwargs)


def indexer_fwd_interface(*args, **kwargs):
    from ._tilelang_indexer_fwd import indexer_fwd_interface as _impl

    return _impl(*args, **kwargs)


__all__ = [
    "DSAIndexerBackend",
    "DSAIndexerOp",
    "DSATopKIndicesProtocol",
    "SparseMLABackend",
    "SparseMLAOp",
    "SparseMLAOutputs",
    "SparseMLAProtocol",
    "TORCH_SPARSE_MLA",
    "TILELANG_SPARSE_MLA",
    "CUDNN_DSA_SPARSE_MLA",
    "FLASH_MLA_SPARSE_MLA",
    "FLASH_MLA_CUDNN_SPARSE_MLA",
    "TORCH_DSA_INDEXER",
    "TILELANG_DSA_INDEXER",
    "TILELANG_DEEP_SELECT_INDEXER",
    "DEEP_GEMM_FP8_INDEXER",
    "CUTE_DSL_INDEXER",
    "resolve_sparse_mla_op",
    "resolve_dsa_indexer_op",
    "dsa_topk_indices",
    "ensure_cudnn_dsa_runtime_available",
    "ensure_cute_dsl_runtime_available",
    "ensure_deep_select_runtime_available",
    "ensure_flash_mla_cudnn_runtime_available",
    "ensure_flash_mla_runtime_available",
    "ensure_tilelang_runtime_available",
    "get_dsa_topk_indices",
    "get_sparse_mla",
    "indexer_fwd_interface",
    "sparse_mla",
    "sparse_mla_bwd",
    "sparse_mla_fwd_interface",
    "torch_dsa_topk_indices",
    "torch_sparse_mla",
]


# Temporary C2..C6 bisect bridge: legacy pre-Stage-2 GLM-5.2/5.3 models still
# import the KPool indexer helpers until C7 purges the legacy trees.
import functools as _functools  # noqa: E402
from typing import Any as _Any, Literal as _Literal, Protocol as _Protocol  # noqa: E402


KPoolIndexerBackend = _Literal[
    "torch", "tilelang", "tilelang_deepselect", "tilelang_cooperative", "lmdeploy_fp8", "lmdeploy_bf16"
]


class KPoolTopKIndicesProtocol(_Protocol):
    def __call__(self, *args: _Any, **kwargs: _Any) -> torch.Tensor: ...


def get_kpool_topk_indices(backend: KPoolIndexerBackend) -> KPoolTopKIndicesProtocol:
    from .kpool import kpool_topk_indices, torch_kpool_topk_indices

    if backend == "torch":
        return torch_kpool_topk_indices
    if backend == "tilelang":
        return kpool_topk_indices
    if backend == "tilelang_deepselect":
        return _functools.partial(kpool_topk_indices, selector="deep_select")
    if backend == "tilelang_cooperative":
        return _functools.partial(kpool_topk_indices, scorer="cooperative")
    if backend == "lmdeploy_fp8":
        from .lmdeploy_kpool import lmdeploy_fp8_kpool_topk_indices

        return lmdeploy_fp8_kpool_topk_indices
    if backend == "lmdeploy_bf16":
        from .lmdeploy_kpool import lmdeploy_bf16_kpool_topk_indices

        return lmdeploy_bf16_kpool_topk_indices
    raise ValueError(f"Unsupported KPool indexer backend: {backend}")


def ensure_lmdeploy_kpool_runtime_available(precision: str) -> None:
    from .lmdeploy_kpool import ensure_lmdeploy_kpool_runtime_available as _impl

    _impl(precision)
