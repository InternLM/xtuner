from __future__ import annotations

import torch
import torch.nn.functional as F

from xtuner.v1.ops_core.base import OptionalDep

from .protocol import ActFnOp
from .torch import GELU_ACT, GELU_TANH_ACT, SWIGLU_ACT, GELUOp, GELUTanhOp, SwiGLUOp, _maybe_scale_in_act


_NPU_EXT = OptionalDep(
    "torch_npu",
    install_hint="Install Ascend torch_npu matching the PyTorch version",
)


class NPUSwiGLUOp(ActFnOp):
    name = "npu_swiglu"
    is_gated = True
    takes_router_weights = False

    def is_available(self, device: str = "cuda") -> bool:
        return device == "npu" and _NPU_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "npu":
            raise RuntimeError(f"NPUSwiGLUOp requires npu, got {device}")
        _NPU_EXT.require()

    def oracle_op(self) -> SwiGLUOp:
        return SWIGLU_ACT

    def __call__(
        self,
        fused_x: torch.Tensor,
        *,
        split_dim: int = -1,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = _NPU_EXT.require().npu_swiglu(fused_x, dim=split_dim)
        return _maybe_scale_in_act(y, router_weights)

    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if up is None:
            raise ValueError("NPUSwiGLUOp.call_split requires `up` tensor")
        return _maybe_scale_in_act(F.silu(gate_or_x) * up, router_weights)


class _NPUGeluBase(ActFnOp):
    is_gated = False
    takes_router_weights = False
    _approximate: str | None = None

    def is_available(self, device: str = "cuda") -> bool:
        return device == "npu" and _NPU_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "npu":
            raise RuntimeError(f"{type(self).__name__} requires npu, got {device}")
        _NPU_EXT.require()

    def _apply(self, x: torch.Tensor) -> torch.Tensor:
        mod = _NPU_EXT.require()
        if self._approximate is not None:
            return mod.npu_gelu(x, approximate=self._approximate)
        return mod.npu_gelu(x)

    def __call__(
        self,
        fused_x: torch.Tensor,
        *,
        split_dim: int = -1,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = split_dim
        return _maybe_scale_in_act(self._apply(fused_x), router_weights)

    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if up is not None:
            raise ValueError(f"{type(self).__name__} is unary and expects `up=None`")
        return self(gate_or_x, router_weights=router_weights)


class NPUGELUOp(_NPUGeluBase):
    name = "npu_gelu"
    _approximate = None

    def oracle_op(self) -> GELUOp:
        return GELU_ACT


class NPUGELUTanhOp(_NPUGeluBase):
    name = "npu_gelu_pytorch_tanh"
    _approximate = "tanh"

    def oracle_op(self) -> GELUTanhOp:
        return GELU_TANH_ACT
