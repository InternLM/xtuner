"""CUDA MoE kernel namespace (lazy wrappers without module-level __getattr__)."""

from __future__ import annotations

from typing import Any

from ..protocol import GROUPED_GEMM_BACKEND_DEP


_GROUPED_GEMM_EXT = GROUPED_GEMM_BACKEND_DEP


def triton_group_gemm(*args: Any, **kwargs: Any) -> Any:
    from .group_gemm import triton_group_gemm as _triton_group_gemm

    return _triton_group_gemm(*args, **kwargs)


def cutlass_group_gemm(*args: Any, **kwargs: Any) -> Any:
    from .group_gemm_cutlass import cutlass_group_gemm as _cutlass_group_gemm

    return _cutlass_group_gemm(*args, **kwargs)


def cutlass_import_exception() -> RuntimeError | None:
    return None if _GROUPED_GEMM_EXT.is_available() else RuntimeError("grouped_gemm is not available")


def cuda_token_permute(*args: Any, **kwargs: Any) -> Any:
    from .permute_unpermute import cuda_token_permute as _cuda_token_permute
    from .permute_unpermute import cuda_token_permute_torch

    fn = _cuda_token_permute if _GROUPED_GEMM_EXT.is_available() else cuda_token_permute_torch
    return fn(*args, **kwargs)


def cuda_token_unpermute(*args: Any, **kwargs: Any) -> Any:
    from .permute_unpermute import cuda_token_unpermute as _cuda_token_unpermute
    from .permute_unpermute import cuda_token_unpermute_torch

    fn = _cuda_token_unpermute if _GROUPED_GEMM_EXT.is_available() else cuda_token_unpermute_torch
    return fn(*args, **kwargs)


__all__ = [
    "cutlass_group_gemm",
    "cutlass_import_exception",
    "cuda_token_permute",
    "cuda_token_unpermute",
    "triton_group_gemm",
]
