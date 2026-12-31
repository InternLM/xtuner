# Copyright (c) OpenMMLab. All rights reserved.
"""Import-safe public facade for the Triton clamped SwiGLU (lives in
``_clamped_swiglu_triton.py``)."""

from __future__ import annotations

from collections.abc import Callable

import torch

from xtuner.v1.ops.base import OptionalDep, use_hf_oracle

from .protocol import ActFnOp
from .torch import ClampedSwiGLUFP32Op


_TRITON_DEP = OptionalDep("triton", install_hint="pip install triton")
_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)

_routed_clamped_swiglu_impl: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None = None
_fused_clamped_swiglu_impl: Callable[[torch.Tensor, torch.Tensor | None, float], torch.Tensor] | None = None
_unfused_clamped_swiglu_impl: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None = None


def resolve_routed_clamped_swiglu() -> Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]:
    """Pre-warm and cache the Triton clamped-SwiGLU fused/unfused custom ops
    outside ``torch.compile``."""
    global _routed_clamped_swiglu_impl, _fused_clamped_swiglu_impl, _unfused_clamped_swiglu_impl
    _TRITON_DEP.require()
    if (
        _routed_clamped_swiglu_impl is not None
        and _fused_clamped_swiglu_impl is not None
        and _unfused_clamped_swiglu_impl is not None
    ):
        return _routed_clamped_swiglu_impl
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "TritonClampedSwiGLUFP32Op was accessed cold inside torch.compile(fullgraph=True). "
            "Resolve the op (e.g. `resolve_act_op('clamped_swiglu_fp32')` or `op.require_available('cuda')`) "
            "outside compiled forward."
        )
    from . import _clamped_swiglu_triton

    _routed_clamped_swiglu_impl = _clamped_swiglu_triton.routed_clamped_swiglu
    _fused_clamped_swiglu_impl = _clamped_swiglu_triton._clamped_swiglu_fp32_cuda
    _unfused_clamped_swiglu_impl = _clamped_swiglu_triton._clamped_swiglu_fp32_unfused_cuda
    return _routed_clamped_swiglu_impl


class TritonClampedSwiGLUFP32Op(ActFnOp):
    """Single-pass CUDA Triton FP32 clamped SwiGLU (fused + unfused
    ``call_split``); honors live ``XTUNER_HF_IMPL``."""

    name = "triton_clamped_swiglu_fp32"
    is_gated = True
    takes_router_weights = True
    supports_fullgraph_compile = True

    def __init__(self, limit: float = 10.0) -> None:
        self.limit = float(limit)
        self._oracle = ClampedSwiGLUFP32Op(limit=self.limit)

    @property
    def keywords(self) -> dict[str, float]:
        return {"limit": self.limit}

    def is_available(self, device: str = "cuda") -> bool:
        return device == "cuda" and _TRITON_DEP.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise RuntimeError(f"TritonClampedSwiGLUFP32Op requires cuda, got {device}")
        resolve_routed_clamped_swiglu()

    def oracle_op(self) -> ClampedSwiGLUFP32Op:
        return self._oracle

    def __call__(
        self,
        fused_x: torch.Tensor,
        *,
        split_dim: int = -1,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        norm_dim = split_dim if split_dim >= 0 else fused_x.ndim + split_dim
        # 实时响应 XTUNER_HF_IMPL；保留非法维度/不支持 dtype/CPU 无权重的功能分流，
        # 同时不静默回退带 router_weights 的 CPU 张量（暴露设备错配，由构建期静态解析决定后端）。
        if (
            use_hf_oracle()
            or fused_x.ndim < 1
            or norm_dim != fused_x.ndim - 1
            or fused_x.size(-1) % 2 != 0
            or fused_x.dtype not in _SUPPORTED_DTYPES
            or (router_weights is None and not fused_x.is_cuda)
            or (
                router_weights is not None
                and (
                    router_weights.shape != fused_x.shape[:-1]
                    or router_weights.dtype not in _SUPPORTED_DTYPES
                    or (fused_x.is_cuda and not router_weights.is_cuda)
                )
            )
        ):
            return self._oracle(fused_x, split_dim=split_dim, router_weights=router_weights)
        impl = _fused_clamped_swiglu_impl
        if impl is None:
            resolve_routed_clamped_swiglu()
            impl = _fused_clamped_swiglu_impl
            assert impl is not None
        return impl(fused_x, router_weights, self.limit)

    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            not use_hf_oracle()
            and up is not None
            and router_weights is None
            and gate_or_x.is_cuda
            and up.is_cuda
            and gate_or_x.ndim >= 1
            and gate_or_x.shape == up.shape
            and gate_or_x.dtype == up.dtype
            and gate_or_x.dtype in _SUPPORTED_DTYPES
        ):
            impl = _unfused_clamped_swiglu_impl
            if impl is None:
                resolve_routed_clamped_swiglu()
                impl = _unfused_clamped_swiglu_impl
                assert impl is not None
            return impl(gate_or_x, up, self.limit)
        return self._oracle.call_split(gate_or_x, up, router_weights=router_weights)


TRITON_CLAMPED_SWIGLU_FP32_ACT = TritonClampedSwiGLUFP32Op()
