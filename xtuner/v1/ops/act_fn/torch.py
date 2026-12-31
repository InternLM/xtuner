from __future__ import annotations

import torch
import torch.nn.functional as F

from .protocol import ActFnOp


class _UnaryActFnBase(ActFnOp):
    is_gated = False
    takes_router_weights = False

    def _apply(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def oracle_op(self) -> _UnaryActFnBase:
        return self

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


class SwiGLUOp(ActFnOp):
    name = "swiglu"
    is_gated = True
    takes_router_weights = False

    def oracle_op(self) -> SwiGLUOp:
        return self

    def __call__(
        self,
        fused_x: torch.Tensor,
        *,
        split_dim: int = -1,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate, up = fused_x.chunk(2, dim=split_dim)
        return self.call_split(gate, up, router_weights=router_weights)

    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if up is None:
            raise ValueError("SwiGLUOp.call_split requires `up` tensor")
        return _maybe_scale_in_act(F.silu(gate_or_x) * up, router_weights)


class ClippedSwiGLUOp(ActFnOp):
    """GPT-OSS clipped SwiGLU: `(clamp(up) + 1) * clamp_max(gate) * sigmoid(alpha * clamp_max(gate))`."""

    name = "clipped_swiglu"
    is_gated = True
    takes_router_weights = False

    def __init__(self, alpha: float = 1.702, limit: float = 7.0) -> None:
        self.alpha = alpha
        self.limit = limit

    @property
    def keywords(self) -> dict[str, float]:
        return {"alpha": self.alpha, "limit": self.limit}

    def oracle_op(self) -> ClippedSwiGLUOp:
        return self

    def __call__(
        self,
        fused_x: torch.Tensor,
        *,
        split_dim: int = -1,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate, up = fused_x.chunk(2, dim=split_dim)
        return self.call_split(gate, up, router_weights=router_weights)

    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if up is None:
            raise ValueError("ClippedSwiGLUOp.call_split requires `up` tensor")
        g = gate_or_x.clamp(max=self.limit)
        u = up.clamp(min=-self.limit, max=self.limit)
        glu = g * torch.sigmoid(g * self.alpha)
        return _maybe_scale_in_act((u + 1) * glu, router_weights)


class ClampedSwiGLUOp(ActFnOp):
    """GLM-5.3 clamped SwiGLU computed in the activation dtype."""

    name = "clamped_swiglu"
    is_gated = True
    takes_router_weights = False

    def __init__(self, limit: float = 10.0) -> None:
        self.limit = limit

    @property
    def keywords(self) -> dict[str, float]:
        return {"limit": self.limit}

    def oracle_op(self) -> ClampedSwiGLUOp:
        return self

    def __call__(
        self,
        fused_x: torch.Tensor,
        *,
        split_dim: int = -1,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate, up = fused_x.chunk(2, dim=split_dim)
        return self.call_split(gate, up, router_weights=router_weights)

    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if up is None:
            raise ValueError("ClampedSwiGLUOp.call_split requires `up` tensor")
        y = F.silu(gate_or_x.clamp(max=self.limit)) * up.clamp(min=-self.limit, max=self.limit)
        return _maybe_scale_in_act(y, router_weights)


class ClampedSwiGLUFP32Op(ActFnOp):
    """Clamped SwiGLU in FP32 with optional router weights, rounded back
    ONCE."""

    name = "clamped_swiglu_fp32"
    is_gated = True
    takes_router_weights = True

    def __init__(self, limit: float = 10.0) -> None:
        self.limit = limit

    @property
    def keywords(self) -> dict[str, float]:
        return {"limit": self.limit}

    def oracle_op(self) -> ClampedSwiGLUFP32Op:
        return self

    def __call__(
        self,
        fused_x: torch.Tensor,
        *,
        split_dim: int = -1,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate, up = fused_x.chunk(2, dim=split_dim)
        return self.call_split(gate, up, router_weights=router_weights)

    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if up is None:
            raise ValueError("ClampedSwiGLUFP32Op.call_split requires `up` tensor")
        out_dtype = gate_or_x.dtype
        # 关键精度契约：gate/up/路由权重全部在 FP32 内完成乘法，最后仅舍入一次
        gate_f = gate_or_x.float().clamp(max=self.limit)
        up_f = up.float().clamp(min=-self.limit, max=self.limit)
        activated = F.silu(gate_f) * up_f
        if router_weights is not None:
            activated = activated * router_weights.to(torch.float32).unsqueeze(-1)
        return activated.to(out_dtype)


class ReLU2Op(ActFnOp):
    name = "relu2"
    is_gated = False
    takes_router_weights = False

    def oracle_op(self) -> ReLU2Op:
        return self

    def __call__(
        self,
        fused_x: torch.Tensor,
        *,
        split_dim: int = -1,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        _ = split_dim
        return _maybe_scale_in_act(F.relu(fused_x).square(), router_weights)

    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if up is not None:
            raise ValueError("Non-gated ReLU2Op expects `up=None`")
        return self(gate_or_x, router_weights=router_weights)


class SiTUOp(ActFnOp):
    """Capped tanh-SiLU activation (gated)."""

    name = "situ"
    is_gated = True
    takes_router_weights = False

    def __init__(self, beta: float = 4.0, linear_beta: float = 25.0) -> None:
        self.beta = beta
        self.linear_beta = linear_beta

    def oracle_op(self) -> SiTUOp:
        return self

    def __call__(
        self,
        fused_x: torch.Tensor,
        *,
        split_dim: int = -1,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        gate, up = fused_x.chunk(2, dim=split_dim)
        return self.call_split(gate, up, router_weights=router_weights)

    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if up is None:
            raise ValueError("SiTUOp.call_split requires `up` tensor")
        gf, uf = gate_or_x.float(), up.float()
        g_act = self.beta * torch.tanh(gf / self.beta) * torch.sigmoid(gf)
        u_act = self.linear_beta * torch.tanh(uf / self.linear_beta)
        return _maybe_scale_in_act((g_act * u_act).to(gate_or_x.dtype), router_weights)


class SiLUOp(_UnaryActFnBase):
    name = "silu"

    def _apply(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)


class GELUOp(_UnaryActFnBase):
    name = "gelu"

    def _apply(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x)


class GELUTanhOp(_UnaryActFnBase):
    name = "gelu_pytorch_tanh"

    def _apply(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x, approximate="tanh")


SWIGLU_ACT = SwiGLUOp()
CLIPPED_SWIGLU_ACT = ClippedSwiGLUOp()
CLAMPED_SWIGLU_ACT = ClampedSwiGLUOp()
CLAMPED_SWIGLU_FP32_ACT = ClampedSwiGLUFP32Op()
RELU2_ACT = ReLU2Op()
SITU_ACT = SiTUOp()
SILU_ACT = SiLUOp()
GELU_ACT = GELUOp()
GELU_TANH_ACT = GELUTanhOp()


def _maybe_scale_in_act(y: torch.Tensor, router_weights: torch.Tensor | None) -> torch.Tensor:
    if router_weights is None:
        return y
    return (y.float() * router_weights.float().unsqueeze(-1)).to(y.dtype)
