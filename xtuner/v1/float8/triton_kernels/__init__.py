# Copyright (c) OpenMMLab. All rights reserved.
"""Lazy Float8 Triton kernel namespace (kernels resolve once into
``_KERNEL_CACHE``)."""

import sys
import types
from typing import Any

import torch

from xtuner.v1.utils.env_check import (
    check_torch_accelerator_available,
    check_triton_available,
    get_env_not_available_func,
)


_KERNEL_NAMES = (
    "per_block_dequant_gemm",
    "per_block_quant_gemm",
    "per_tile_quant",
    "trans_per_block_quant_gemm",
    "trans_per_tile_quant_gemm",
    "trans_per_block_quant_expand_128x",
    "trans_per_tile_quant_expand_128x",
)

_KERNEL_CACHE: dict[str, Any] = {}


def _resolve_kernels() -> None:
    if _KERNEL_CACHE:
        return
    if check_torch_accelerator_available() and check_triton_available():
        from .per_block_dequant_gemm import per_block_dequant_gemm as _per_block_dequant_gemm
        from .per_block_quant_gemm import per_block_quant_gemm as _per_block_quant_gemm
        from .per_tile_quant import per_tile_quant as _per_tile_quant
        from .trans_per_block_quant_gemm import trans_per_block_quant_gemm as _trans_per_block_quant_gemm
        from .trans_per_tile_quant_gemm import trans_per_tile_quant_gemm as _trans_per_tile_quant_gemm
        from .trans_quant_per_block import trans_per_block_quant_expand_128x as _trans_per_block_quant_expand_128x
        from .trans_quant_per_tile import trans_per_tile_quant_expand_128x as _trans_per_tile_quant_expand_128x

        _KERNEL_CACHE["per_block_dequant_gemm"] = _per_block_dequant_gemm
        _KERNEL_CACHE["per_block_quant_gemm"] = _per_block_quant_gemm
        _KERNEL_CACHE["per_tile_quant"] = _per_tile_quant
        _KERNEL_CACHE["trans_per_block_quant_gemm"] = _trans_per_block_quant_gemm
        _KERNEL_CACHE["trans_per_tile_quant_gemm"] = _trans_per_tile_quant_gemm
        _KERNEL_CACHE["trans_per_block_quant_expand_128x"] = _trans_per_block_quant_expand_128x
        _KERNEL_CACHE["trans_per_tile_quant_expand_128x"] = _trans_per_tile_quant_expand_128x
        # Re-bind package attributes directly to resolved callables after warmup for zero-overhead subsequent imports.
        pkg_globals = globals()
        for name, kernel in _KERNEL_CACHE.items():
            pkg_globals[name] = kernel
    else:
        unavailable = get_env_not_available_func(["torch.accelerator", "triton"])
        for name in _KERNEL_NAMES:
            _KERNEL_CACHE[name] = unavailable


def warmup_triton_kernels() -> None:
    """Resolve and cache the Float8 Triton kernels before any ``torch.compile``
    graph."""
    _resolve_kernels()


def _get_kernel(name: str) -> Any:
    kernel = _KERNEL_CACHE.get(name)
    if kernel is None:
        # torch.compile 内首次触发会破坏全图追踪：要求编译外预热并写入 _KERNEL_CACHE。
        if torch.compiler.is_compiling():
            raise RuntimeError(
                f"float8 triton kernel {name!r} was not warmed before torch.compile(fullgraph=True); "
                "call warmup_triton_kernels outside compile first"
            )
        _resolve_kernels()
        kernel = _KERNEL_CACHE[name]
    return kernel


def per_block_dequant_gemm(*args: Any, **kwargs: Any) -> Any:
    return _get_kernel("per_block_dequant_gemm")(*args, **kwargs)


def per_block_quant_gemm(*args: Any, **kwargs: Any) -> Any:
    return _get_kernel("per_block_quant_gemm")(*args, **kwargs)


def per_tile_quant(*args: Any, **kwargs: Any) -> Any:
    return _get_kernel("per_tile_quant")(*args, **kwargs)


def trans_per_block_quant_gemm(*args: Any, **kwargs: Any) -> Any:
    return _get_kernel("trans_per_block_quant_gemm")(*args, **kwargs)


def trans_per_tile_quant_gemm(*args: Any, **kwargs: Any) -> Any:
    return _get_kernel("trans_per_tile_quant_gemm")(*args, **kwargs)


def trans_per_block_quant_expand_128x(*args: Any, **kwargs: Any) -> Any:
    return _get_kernel("trans_per_block_quant_expand_128x")(*args, **kwargs)


def trans_per_tile_quant_expand_128x(*args: Any, **kwargs: Any) -> Any:
    return _get_kernel("trans_per_tile_quant_expand_128x")(*args, **kwargs)


__all__ = [
    "trans_per_block_quant_expand_128x",
    "trans_per_tile_quant_expand_128x",
    "per_block_quant_gemm",
    "per_tile_quant",
    "trans_per_block_quant_gemm",
    "trans_per_tile_quant_gemm",
    "per_block_dequant_gemm",
    "warmup_triton_kernels",
]


class _TritonKernelsModule(types.ModuleType):
    """Module subclass ignoring submodule attribute writes that would shadow
    same-named kernel callables."""

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _KERNEL_NAMES and isinstance(value, types.ModuleType):
            return
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _TritonKernelsModule
