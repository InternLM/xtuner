# Copyright (c) OpenMMLab. All rights reserved.
import functools
import importlib.util

import torch

from xtuner.v1.data_proto import SequenceContext

from .kpool import kpool_topk_indices, torch_kpool_topk_indices
from .protocol import (
    DSAIndexerBackend,
    DSATopKIndicesProtocol,
    KPoolIndexerBackend,
    KPoolTopKIndicesProtocol,
    SparseMLABackend,
    SparseMLAOutputs,
    SparseMLAProtocol,
)
from .pytorch import torch_dsa_topk_indices, torch_sparse_mla


def get_kpool_topk_indices(backend: KPoolIndexerBackend) -> KPoolTopKIndicesProtocol:
    if backend == "torch":
        return torch_kpool_topk_indices
    if backend == "tilelang":
        return kpool_topk_indices
    if backend == "tilelang_deepselect":
        return functools.partial(kpool_topk_indices, selector="deep_select")
    if backend == "tilelang_cooperative":
        return functools.partial(kpool_topk_indices, scorer="cooperative")
    if backend == "lmdeploy_fp8":
        from .lmdeploy_kpool import lmdeploy_fp8_kpool_topk_indices

        return lmdeploy_fp8_kpool_topk_indices
    if backend == "lmdeploy_bf16":
        from .lmdeploy_kpool import lmdeploy_bf16_kpool_topk_indices

        return lmdeploy_bf16_kpool_topk_indices
    raise ValueError(f"Unsupported KPool indexer backend: {backend}")


def get_sparse_mla(backend: SparseMLABackend) -> SparseMLAProtocol:
    if backend == "torch":
        return torch_sparse_mla
    if backend == "tilelang":
        from .tilelang import tilelang_sparse_mla

        return tilelang_sparse_mla
    if backend == "cudnn_dsa":
        from .cudnn_dsa import cudnn_dsa_sparse_mla

        return cudnn_dsa_sparse_mla
    if backend == "flash_mla":
        from .flash_mla import flash_mla_sparse_mla

        return flash_mla_sparse_mla
    if backend == "flash_mla_cudnn":
        from .flash_mla_cudnn import flash_mla_cudnn_sparse_mla

        return flash_mla_cudnn_sparse_mla
    raise ValueError(f"Unsupported SparseMLA backend: {backend}")


def sparse_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    scaling: float | None,
    value_dim: int | None = None,
    backend: SparseMLABackend = "torch",
) -> SparseMLAOutputs:
    return get_sparse_mla(backend)(q, kv, indices, scaling=scaling, value_dim=value_dim)


def get_dsa_topk_indices(backend: DSAIndexerBackend) -> DSATopKIndicesProtocol:
    if backend == "torch":
        return torch_dsa_topk_indices
    if backend in ("tilelang", "cudnn_dsa", "flash_mla"):
        from .tilelang import tilelang_dsa_topk_indices

        return tilelang_dsa_topk_indices
    if backend == "tilelang_deepselect":
        from .tilelang import tilelang_dsa_topk_indices

        return functools.partial(tilelang_dsa_topk_indices, selector="deep_select")
    if backend == "deep_gemm_fp8":
        from .lmdeploy_fp8_index import lmdeploy_fp8_dsa_topk_indices

        return lmdeploy_fp8_dsa_topk_indices
    if backend == "cute_dsl":
        ensure_cute_dsl_runtime_available()
        from .cute_dsl_indexer_topk import cute_dsl_dsa_topk_indices

        return cute_dsl_dsa_topk_indices
    raise ValueError(f"Unsupported DSA indexer backend: {backend}")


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
    return get_dsa_topk_indices(backend)(
        q,
        k,
        weights,
        seq_ctx,
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        query_chunk_size=query_chunk_size,
    )


def ensure_tilelang_runtime_available() -> None:
    from .tilelang import ensure_tilelang_runtime_available as _impl

    return _impl()


def ensure_lmdeploy_kpool_runtime_available(precision: str) -> None:
    from .lmdeploy_kpool import ensure_lmdeploy_kpool_runtime_available as _impl

    _impl(precision)


def ensure_cudnn_dsa_runtime_available() -> None:
    from .cudnn_dsa import ensure_cudnn_dsa_runtime_available as _impl

    return _impl()


def ensure_flash_mla_runtime_available() -> None:
    from .flash_mla import ensure_flash_mla_runtime_available as _impl

    return _impl()


def ensure_deep_select_runtime_available() -> None:
    if importlib.util.find_spec("deep_select") is None:
        raise RuntimeError(
            "tilelang_deepselect DSA indexer requires DeepSelect (https://github.com/deepseek-ai/DeepSelect)."
        )


def ensure_flash_mla_cudnn_runtime_available(attn_sink: bool = False) -> None:
    """Say whether the flash_mla_cudnn backend can run on this machine.

    Args:
        attn_sink (bool): Whether the model passes an attention sink, which the installed FlashMLA has to take.
    """
    from .flash_mla_cudnn import ensure_flash_mla_cudnn_runtime_available as _impl

    return _impl(attn_sink)


def ensure_cute_dsl_runtime_available() -> None:
    if importlib.util.find_spec("cutlass") is None:
        raise RuntimeError("CuTe DSL DSA indexer requires nvidia-cutlass-dsl==4.5.2.")
    from .cute_dsl_indexer_topk import ensure_cute_dsl_runtime_available as _impl

    return _impl()


def sparse_mla_fwd_interface(*args, **kwargs):
    from .tilelang_sparse_mla_fwd import sparse_mla_fwd_interface as _impl

    return _impl(*args, **kwargs)


def sparse_mla_bwd(*args, **kwargs):
    from .tilelang_sparse_mla_bwd import sparse_mla_bwd as _impl

    return _impl(*args, **kwargs)


def indexer_fwd_interface(*args, **kwargs):
    from .tilelang_indexer_fwd import indexer_fwd_interface as _impl

    return _impl(*args, **kwargs)


__all__ = [
    "DSAIndexerBackend",
    "DSATopKIndicesProtocol",
    "KPoolIndexerBackend",
    "KPoolTopKIndicesProtocol",
    "SparseMLABackend",
    "SparseMLAOutputs",
    "SparseMLAProtocol",
    "dsa_topk_indices",
    "ensure_cudnn_dsa_runtime_available",
    "ensure_cute_dsl_runtime_available",
    "ensure_deep_select_runtime_available",
    "ensure_flash_mla_cudnn_runtime_available",
    "ensure_flash_mla_runtime_available",
    "ensure_lmdeploy_kpool_runtime_available",
    "ensure_tilelang_runtime_available",
    "get_dsa_topk_indices",
    "get_kpool_topk_indices",
    "get_sparse_mla",
    "indexer_fwd_interface",
    "kpool_topk_indices",
    "sparse_mla",
    "sparse_mla_bwd",
    "sparse_mla_fwd_interface",
    "torch_dsa_topk_indices",
    "torch_kpool_topk_indices",
    "torch_sparse_mla",
]
