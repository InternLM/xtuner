# Copyright (c) OpenMMLab. All rights reserved.
"""Modified from NVIDIA NeMo AutoModel ``deepseek_v41/quantization.py``,
Apache-2.0.

Straight-through quantize/dequantize of the DeepSeek-V4.1 KV and indexer caches.

The released DeepSeek-V4.1-Flash keeps quantize/dequantize boundaries in every forward: the sliding-window KV is FP8
E4M3 with power-of-two block scales, indexer queries and keys are MXFP4, and the shared main KV is NVFP4. Training runs
the same rounding (quantization-aware training) and passes the activation gradient through unchanged.

CUDA tensors run the single-pass Triton kernel in ``_kv_cache_quant_triton.py`` by default (0-bit identical to the
PyTorch rounding); ``KV_CACHE_QUANT`` stays the pure PyTorch oracle and ``XTUNER_HF_IMPL=true`` switches live to it.
"""

from collections.abc import Callable
from typing import ClassVar, Literal, assert_never

import torch
from torch.autograd.function import FunctionCtx
from torch.nn import functional as F

from xtuner.v1.ops.base import OpBackend, OptionalDep, use_hf_oracle


CacheQuantFormat = Literal["fp8", "mxfp4", "nvfp4"]
CacheQuantBackendName = Literal["auto", "torch", "triton"]

_TRITON_DEP = OptionalDep("triton", install_hint="pip install triton")
_TRITON_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_FORMAT_IDS: dict[CacheQuantFormat, int] = {"fp8": 0, "mxfp4": 1, "nvfp4": 2}
_triton_quantize_cache_impl: Callable[[torch.Tensor, int, int], torch.Tensor] | None = None

# E2M1 magnitude levels and the midpoints between them. A value exactly on a midpoint rounds to
# the even-indexed level.
_FP4_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_FP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _validate_cache_quant_args(format: str, block_size: int) -> None:
    if format not in ("fp8", "mxfp4", "nvfp4") or block_size <= 0:
        raise ValueError("Cache quantization requires fp8/mxfp4/nvfp4 and a positive block_size")


def _power_of_two_ceiling(value: torch.Tensor) -> torch.Tensor:
    bits = value.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 255
    increment = (bits & ((1 << 23) - 1)) != 0
    ceiling = ((exponent + increment.to(torch.int32)) << 23).view(torch.float32)
    # A NaN has the exponent 255: the carry of the shift lands in the sign bit, which would make the scale
    # -0.0 and with it every value of a diverged block 0.0.
    return torch.where(torch.isnan(value), value, ceiling)


def _round_groups(grouped: torch.Tensor, maximum: torch.Tensor, format: CacheQuantFormat) -> torch.Tensor:
    """Round one block of channel groups in ``float32``."""
    if format == "fp8":
        scale = _power_of_two_ceiling(maximum.clamp_min(1e-4) * (1 / 448))
        rounded = (grouped / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    else:
        if format == "nvfp4":
            # float8_e4m3fn has no infinity: a scale past 448 would be NaN for the whole block.
            scale = (maximum.clamp(6 * 2**-9, 6 * 448) / 6).to(torch.float8_e4m3fn).float()
        else:
            scale = _power_of_two_ceiling(maximum.clamp_min(6 * 2**-126) * (1 / 6))
        normalized = (grouped / scale).clamp(-6, 6)
        magnitude = normalized.abs()
        midpoints = torch.tensor(_FP4_MIDPOINTS, dtype=torch.float32, device=grouped.device)
        levels = torch.tensor(_FP4_LEVELS, dtype=torch.float32, device=grouped.device)
        lower = torch.bucketize(magnitude, midpoints)
        tie = magnitude == midpoints[lower.clamp_max(6)]
        selected = lower + (tie & (lower % 2 == 1)).to(lower.dtype)
        rounded = torch.copysign(levels[selected], normalized)
    return (rounded * scale).flatten(-2)


class _CacheQuantization(torch.autograd.Function):
    """Quantize cache values in the forward and pass the activation gradient
    through."""

    @staticmethod
    def forward(ctx: FunctionCtx, values: torch.Tensor, block_size: int, format: str) -> torch.Tensor:
        if values.numel() == 0:
            return torch.empty_like(values, memory_format=torch.contiguous_format)
        channels = values.shape[-1]
        padding = -channels % block_size
        if padding:
            # Scaled-down configurations only; the released shapes are multiples of the block size.
            values = F.pad(values, (0, padding))
        grouped = values.float().unflatten(-1, (-1, block_size))
        maximum = grouped.abs().amax(-1, keepdim=True)
        rounded = _round_groups(grouped, maximum, format)  # type: ignore[arg-type]
        return rounded[..., :channels].to(values.dtype)

    @staticmethod
    def backward(ctx: FunctionCtx, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        return gradient, None, None


def quantize_cache(values: torch.Tensor, *, format: CacheQuantFormat, block_size: int) -> torch.Tensor:
    """Apply the released model's quantize/dequantize cache representation.

    CUDA tensors in ``(bfloat16, float16, float32)`` transparently use the single-pass Triton kernel unless
    ``XTUNER_HF_IMPL=true`` is set; other tensors use the PyTorch reference with a straight-through gradient.

    Args:
        values (torch.Tensor): Tensor of shape ``[..., channels]``. A final partial block is
            zero-padded internally for scaled-down configurations.
        format (Literal["fp8", "mxfp4", "nvfp4"]): ``"fp8"`` for the sliding-window KV,
            ``"mxfp4"`` for the indexer queries and keys, ``"nvfp4"`` for the shared main KV.
        block_size (int): Channels per scale: 32 for the window KV and the indexer, 16 for the
            main KV.

    Returns:
        torch.Tensor: Tensor of shape ``[..., channels]`` in the dtype of ``values``, with a
        straight-through gradient.
    """
    _validate_cache_quant_args(format, block_size)
    if (
        not use_hf_oracle()
        and values.is_cuda
        and values.dtype in _TRITON_SUPPORTED_DTYPES
        and TRITON_CACHE_QUANT.is_available("cuda")
    ):
        return TRITON_CACHE_QUANT(values, format=format, block_size=block_size)
    return _CacheQuantization.apply(values, block_size, format)


class CacheQuantOp(OpBackend):
    """Static ``OpBackend`` entry point over the pure PyTorch cache
    quantization oracle."""

    name = "kv_cache_quant"
    supports_fullgraph_compile: ClassVar[bool] = False
    is_non_differentiable_selection: ClassVar[bool] = False

    def __call__(
        self, values: torch.Tensor, *, format: CacheQuantFormat = "fp8", block_size: int = 32
    ) -> torch.Tensor:
        _validate_cache_quant_args(format, block_size)
        return _CacheQuantization.apply(values, block_size, format)

    def is_available(self, device: str = "cuda") -> bool:
        return True

    def require_available(self, device: str = "cuda") -> None:
        return None

    def oracle_op(self) -> "CacheQuantOp":
        return self


KV_CACHE_QUANT = CacheQuantOp()


def resolve_triton_quantize_cache() -> Callable[[torch.Tensor, int, int], torch.Tensor]:
    """Pre-warm and cache ``xtuner::quantize_cache_cuda`` outside ``torch.compile``."""
    global _triton_quantize_cache_impl
    _TRITON_DEP.require()
    if _triton_quantize_cache_impl is not None:
        return _triton_quantize_cache_impl
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "TritonCacheQuantOp was accessed cold inside torch.compile(fullgraph=True). "
            "Call `TRITON_CACHE_QUANT.require_available('cuda')` outside compiled forward."
        )
    from . import _kv_cache_quant_triton

    _triton_quantize_cache_impl = _kv_cache_quant_triton._quantize_cache_cuda
    return _triton_quantize_cache_impl


class TritonCacheQuantOp(CacheQuantOp):
    """Single-pass CUDA Triton 0-bit cache quantizer with live
    ``use_hf_oracle()`` fallback."""

    name = "triton_kv_cache_quant"
    supports_fullgraph_compile: ClassVar[bool] = True

    def is_available(self, device: str = "cuda") -> bool:
        return str(device).split(":", 1)[0] == "cuda" and _TRITON_DEP.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if str(device).split(":", 1)[0] != "cuda":
            raise RuntimeError(f"TritonCacheQuantOp requires cuda, got {device!r}")
        resolve_triton_quantize_cache()

    def oracle_op(self) -> CacheQuantOp:
        return KV_CACHE_QUANT

    def __call__(
        self, values: torch.Tensor, *, format: CacheQuantFormat = "fp8", block_size: int = 32
    ) -> torch.Tensor:
        _validate_cache_quant_args(format, block_size)
        if use_hf_oracle() or not values.is_cuda or values.dtype not in _TRITON_SUPPORTED_DTYPES:
            return KV_CACHE_QUANT(values, format=format, block_size=block_size)
        impl = _triton_quantize_cache_impl or resolve_triton_quantize_cache()
        if not values.is_contiguous():
            values = values.contiguous()
        return impl(values, block_size, _FORMAT_IDS[format])


TRITON_CACHE_QUANT = TritonCacheQuantOp()


def resolve_cache_quant_op(
    backend: CacheQuantBackendName | CacheQuantOp = "auto",
    *,
    device: str = "cuda",
    respect_hf_oracle: bool = True,
) -> CacheQuantOp:
    """Static ``match`` resolver over :class:`CacheQuantOp` backends (zero
    global registry)."""
    hf_oracle = respect_hf_oracle and use_hf_oracle()
    if not isinstance(backend, str):
        backend.require_available(device)
        return backend.oracle_op() if hf_oracle else backend
    if hf_oracle:
        return KV_CACHE_QUANT
    match backend:
        case "torch":
            return KV_CACHE_QUANT
        case "triton":
            TRITON_CACHE_QUANT.require_available(device)
            return TRITON_CACHE_QUANT
        case "auto":
            if device == "cuda" and TRITON_CACHE_QUANT.is_available(device):
                return TRITON_CACHE_QUANT
            return KV_CACHE_QUANT
        case _ as unreachable:
            assert_never(unreachable)
