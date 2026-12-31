# Copyright (c) OpenMMLab. All rights reserved.
"""Lazy Triton grouped-GEMM kernel namespace (kernels resolve once into
``_KERNEL_CACHE``)."""

from typing import Any

import torch
from packaging.version import Version

from xtuner.v1.utils.env_check import (
    check_torch_accelerator_available,
    check_triton_available,
    get_env_not_available_func,
)


_KERNEL_CACHE: dict[str, Any] = {}


def _resolve_kernels() -> None:
    if _KERNEL_CACHE:
        return
    if check_torch_accelerator_available() and check_triton_available():
        import triton

        triton_ver = Version(triton.__version__)
        if triton_ver >= Version("3.4.0"):
            from . import k_grouped_gemm_TMA_triton3_4 as _k34
            from . import m_grouped_gemm_TMA_triton3_4 as _m34

            _KERNEL_CACHE["k_grouped_gemm"] = _k34.k_grouped_gemm
            _KERNEL_CACHE["m_grouped_gemm"] = _m34.m_grouped_gemm
        elif triton_ver >= Version("3.2.0"):
            from . import k_grouped_gemm_TMA as _k32
            from . import m_grouped_gemm_TMA as _m32

            _KERNEL_CACHE["k_grouped_gemm"] = _k32.k_grouped_gemm
            _KERNEL_CACHE["m_grouped_gemm"] = _m32.m_grouped_gemm
        else:
            unavailable = get_env_not_available_func(["torch.accelerator", "triton"])
            _KERNEL_CACHE["k_grouped_gemm"] = unavailable
            _KERNEL_CACHE["m_grouped_gemm"] = unavailable
    else:
        unavailable = get_env_not_available_func(["torch.accelerator", "triton"])
        _KERNEL_CACHE["k_grouped_gemm"] = unavailable
        _KERNEL_CACHE["m_grouped_gemm"] = unavailable


def warmup_triton_kernels() -> None:
    """Resolve and cache the Triton grouped-GEMM kernels before any
    ``torch.compile`` graph."""
    _resolve_kernels()


def _get_kernel(name: str) -> Any:
    kernel = _KERNEL_CACHE.get(name)
    if kernel is None:
        # torch.compile 内首次触发会破坏全图追踪：要求编译外预热并写入 _KERNEL_CACHE。
        if torch.compiler.is_compiling():
            raise RuntimeError(
                f"triton grouped GEMM kernel {name!r} was not warmed before torch.compile(fullgraph=True); "
                "call warmup_triton_kernels / resolve_group_gemm_op / require_available outside compile first"
            )
        _resolve_kernels()
        kernel = _KERNEL_CACHE[name]
    return kernel


def k_grouped_gemm(*args: Any, **kwargs: Any) -> Any:
    return _get_kernel("k_grouped_gemm")(*args, **kwargs)


def m_grouped_gemm(*args: Any, **kwargs: Any) -> Any:
    return _get_kernel("m_grouped_gemm")(*args, **kwargs)


__all__ = ["k_grouped_gemm", "m_grouped_gemm", "warmup_triton_kernels"]
