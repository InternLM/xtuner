# Copyright (c) OpenMMLab. All rights reserved.
"""Import-safe public facade for the Triton clamped SwiGLU (lives in ``_clamped_swiglu_triton.py``)."""

from __future__ import annotations

from collections.abc import Callable

import torch

from xtuner.v1.ops_core.base import OptionalDep, use_hf_oracle

from .protocol import ActFnOp
from .torch import ClampedSwiGLUFP32Op


_TRITON_DEP = OptionalDep("triton", install_hint="pip install triton")
_routed_clamped_swiglu_impl: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor] | None = None


def resolve_routed_clamped_swiglu() -> Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor]:
    """Pre-warm and cache the Triton clamped-SwiGLU custom_op outside ``torch.compile``."""
    global _routed_clamped_swiglu_impl
    if _routed_clamped_swiglu_impl is not None:
        return _routed_clamped_swiglu_impl
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "TritonClampedSwiGLUFP32Op was accessed cold inside torch.compile(fullgraph=True). "
            "Resolve the op (e.g. `resolve_act_op('clamped_swiglu_fp32')` or `op.require_available('cuda')`) "
            "outside compiled forward."
        )
    _TRITON_DEP.require()
    from . import _clamped_swiglu_triton

    _routed_clamped_swiglu_impl = _clamped_swiglu_triton.routed_clamped_swiglu
    return _routed_clamped_swiglu_impl


class TritonClampedSwiGLUFP32Op(ActFnOp):
    """Fused CUDA Triton FP32 clamped SwiGLU with per-row routing weights; falls back to PyTorch under XTUNER_HF_IMPL."""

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
        if (
            use_hf_oracle()
            or router_weights is None
            or fused_x.ndim != 2
            or split_dim not in (-1, 1)
            or fused_x.device.type != "cuda"
            or router_weights.device.type != "cuda"
            or fused_x.dtype not in (torch.bfloat16, torch.float16, torch.float32)
            or not self.is_available("cuda")
        ):
            return self._oracle(fused_x, split_dim=split_dim, router_weights=router_weights)
        impl = _routed_clamped_swiglu_impl
        if impl is None:
            impl = resolve_routed_clamped_swiglu()
        return impl(fused_x, router_weights, self.limit)

    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._oracle.call_split(gate_or_x, up, router_weights=router_weights)


TRITON_CLAMPED_SWIGLU_FP32_ACT = TritonClampedSwiGLUFP32Op()
