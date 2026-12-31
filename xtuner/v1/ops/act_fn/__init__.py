from __future__ import annotations

from functools import partial
from typing import Callable, assert_never

import torch
import torch.nn.functional as F
from torch.compiler import is_compiling as _is_compiling

from xtuner.v1.ops.base import ActFnName, resolve_device_type, use_hf_oracle

from .npu import _NPU_EXT, NPUGELUOp, NPUGELUTanhOp, NPUSwiGLUOp
from .protocol import ActFnOp
from .torch import (
    CLAMPED_SWIGLU_ACT,
    CLAMPED_SWIGLU_FP32_ACT,
    CLIPPED_SWIGLU_ACT,
    GELU_ACT,
    GELU_TANH_ACT,
    RELU2_ACT,
    SILU_ACT,
    SITU_ACT,
    SWIGLU_ACT,
    ClampedSwiGLUFP32Op,
    ClampedSwiGLUOp,
    ClippedSwiGLUOp,
    GELUOp,
    GELUTanhOp,
    ReLU2Op,
    SiLUOp,
    SiTUOp,
    SwiGLUOp,
)
from .triton_clamped_swiglu import (
    TRITON_CLAMPED_SWIGLU_FP32_ACT,
    TritonClampedSwiGLUFP32Op,
    resolve_routed_clamped_swiglu,
)


_NPU_SWIGLU_ACT = NPUSwiGLUOp()
_NPU_GELU_ACT = NPUGELUOp()
_NPU_GELU_TANH_ACT = NPUGELUTanhOp()


def native_swiglu(fused_x: torch.Tensor, split_dim: int = -1) -> torch.Tensor:
    return SWIGLU_ACT(fused_x, split_dim=split_dim)


def npu_swiglu(fused_x: torch.Tensor, split_dim: int = -1) -> torch.Tensor:
    return _NPU_SWIGLU_ACT(fused_x, split_dim=split_dim)


def native_clipped_swiglu(
    fused_x: torch.Tensor, split_dim: int = -1, alpha: float = 1.702, limit: float = 7
) -> torch.Tensor:
    return ClippedSwiGLUOp(alpha=alpha, limit=limit)(fused_x, split_dim=split_dim)


def native_clamped_swiglu(fused_x: torch.Tensor, split_dim: int = -1, limit: float = 10.0) -> torch.Tensor:
    """GLM-5.3 clamped SwiGLU in the input dtype."""
    return ClampedSwiGLUOp(limit=limit)(fused_x, split_dim=split_dim)


def native_clamped_swiglu_fp32(
    fused_x: torch.Tensor,
    split_dim: int = -1,
    limit: float = 10.0,
    router_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Clamped SwiGLU computed in float32 and rounded once (DeepSeek-V4
    reference)."""
    if fused_x.is_cuda and not use_hf_oracle() and TRITON_CLAMPED_SWIGLU_FP32_ACT.is_available("cuda"):
        return TritonClampedSwiGLUFP32Op(limit=limit)(fused_x, split_dim=split_dim, router_weights=router_weights)
    return ClampedSwiGLUFP32Op(limit=limit)(fused_x, split_dim=split_dim, router_weights=router_weights)


def _clamped_swiglu_fp32_split(gate: torch.Tensor, up: torch.Tensor, *, limit: float) -> torch.Tensor:
    if gate.is_cuda and up.is_cuda and not use_hf_oracle() and TRITON_CLAMPED_SWIGLU_FP32_ACT.is_available("cuda"):
        return TritonClampedSwiGLUFP32Op(limit=limit).call_split(gate, up)
    return ClampedSwiGLUFP32Op(limit=limit).call_split(gate, up)


def native_gelu(x: torch.Tensor, approximate: str | None = None) -> torch.Tensor:
    if approximate is not None:
        return F.gelu(x, approximate=approximate)
    return GELU_ACT(x)


def npu_gelu(x: torch.Tensor, approximate: str | None = None) -> torch.Tensor:
    mod = _NPU_EXT.require()
    if approximate is not None:
        return mod.npu_gelu(x, approximate=approximate)
    return mod.npu_gelu(x)


def npu_clipped_swiglu(
    fused_x: torch.Tensor, split_dim: int = -1, alpha: float = 1.702, limit: float = 7
) -> torch.Tensor:
    raise NotImplementedError


def native_silu(x: torch.Tensor) -> torch.Tensor:
    return SILU_ACT(x)


act_fn_type_map_cuda: dict[str, Callable[..., torch.Tensor]] = {
    "swiglu": native_swiglu,
    "clipped_swiglu": native_clipped_swiglu,
    "clamped_swiglu": native_clamped_swiglu,
    "clamped_swiglu_fp32": native_clamped_swiglu_fp32,
    "gelu": native_gelu,
    "gelu_pytorch_tanh": partial(native_gelu, approximate="tanh"),
    "silu": native_silu,
}
act_fn_type_map_npu: dict[str, Callable[..., torch.Tensor]] = {
    "swiglu": npu_swiglu,
    "clipped_swiglu": npu_clipped_swiglu,
    "clamped_swiglu": native_clamped_swiglu,
    "clamped_swiglu_fp32": native_clamped_swiglu_fp32,
    "gelu": npu_gelu,
    "gelu_pytorch_tanh": partial(npu_gelu, approximate="tanh"),
    "silu": native_silu,
}


def get_gated_act_fn(
    hidden_act: str, swiglu_limit: float | None = None, act_in_fp32: bool = False
) -> Callable[..., torch.Tensor]:
    """Build the gated activation for MLPs that keep gate/up in separate
    projections."""
    act_fn = get_act_fn(hidden_act)
    if swiglu_limit is None:
        if act_in_fp32:
            raise ValueError("act_in_fp32 needs a swiglu_limit: without one there is nothing to compute in float32")
        return lambda gate, up: act_fn(gate) * up
    if act_in_fp32:
        if hidden_act == "silu":
            if not _is_compiling() and TRITON_CLAMPED_SWIGLU_FP32_ACT.is_available("cuda"):
                resolve_routed_clamped_swiglu()
            return partial(_clamped_swiglu_fp32_split, limit=swiglu_limit)
        return lambda gate, up: (
            act_fn(gate.float().clamp(max=swiglu_limit)) * up.float().clamp(min=-swiglu_limit, max=swiglu_limit)
        ).to(gate.dtype)
    return lambda gate, up: act_fn(gate.clamp(max=swiglu_limit)) * up.clamp(min=-swiglu_limit, max=swiglu_limit)


def get_act_fn(act_type: str) -> Callable[..., torch.Tensor]:
    device = resolve_device_type(None)
    if device == "npu":
        return act_fn_type_map_npu[act_type]
    return act_fn_type_map_cuda[act_type]


def resolve_act_op(
    act: ActFnName | ActFnOp = "swiglu",
    *,
    device: str | torch.device | None = "auto",
    alpha: float | None = None,
    limit: float | None = None,
    beta: float | None = None,
    linear_beta: float | None = None,
    respect_hf_oracle: bool = True,
) -> ActFnOp:
    """Static `match` resolver for activation backends (supports parameterized
    overrides)."""
    dev = resolve_device_type(device)
    hf_oracle = respect_hf_oracle and use_hf_oracle()
    if not isinstance(act, str):
        act.require_available(dev)
        return act.oracle_op() if hf_oracle else act
    use_npu = dev == "npu" and not hf_oracle
    match act:
        case "swiglu":
            if use_npu and _NPU_SWIGLU_ACT.is_available("npu"):
                return _NPU_SWIGLU_ACT
            return SWIGLU_ACT
        case "clipped_swiglu":
            if alpha is not None or limit is not None:
                return ClippedSwiGLUOp(
                    alpha=1.702 if alpha is None else alpha,
                    limit=7.0 if limit is None else limit,
                )
            return CLIPPED_SWIGLU_ACT
        case "clamped_swiglu":
            if limit is not None:
                return ClampedSwiGLUOp(limit=limit)
            return CLAMPED_SWIGLU_ACT
        case "clamped_swiglu_fp32":
            resolved_limit = 10.0 if limit is None else limit
            if hf_oracle or dev != "cuda" or not TRITON_CLAMPED_SWIGLU_FP32_ACT.is_available("cuda"):
                return ClampedSwiGLUFP32Op(limit=resolved_limit)
            triton_op = TritonClampedSwiGLUFP32Op(limit=resolved_limit)
            triton_op.require_available("cuda")
            return triton_op
        case "relu2":
            return RELU2_ACT
        case "situ":
            if beta is not None or linear_beta is not None:
                return SiTUOp(
                    beta=4.0 if beta is None else beta,
                    linear_beta=25.0 if linear_beta is None else linear_beta,
                )
            return SITU_ACT
        case "silu":
            return SILU_ACT
        case "gelu":
            if use_npu and _NPU_GELU_ACT.is_available("npu"):
                return _NPU_GELU_ACT
            return GELU_ACT
        case "gelu_pytorch_tanh":
            if use_npu and _NPU_GELU_TANH_ACT.is_available("npu"):
                return _NPU_GELU_TANH_ACT
            return GELU_TANH_ACT
        case _:
            assert_never(act)


__all__ = [
    "ActFnOp",
    "SwiGLUOp",
    "ClippedSwiGLUOp",
    "ClampedSwiGLUOp",
    "ClampedSwiGLUFP32Op",
    "TritonClampedSwiGLUFP32Op",
    "TRITON_CLAMPED_SWIGLU_FP32_ACT",
    "resolve_routed_clamped_swiglu",
    "ReLU2Op",
    "SiTUOp",
    "SiLUOp",
    "GELUOp",
    "GELUTanhOp",
    "NPUSwiGLUOp",
    "NPUGELUOp",
    "NPUGELUTanhOp",
    "resolve_act_op",
    "native_swiglu",
    "npu_swiglu",
    "native_clipped_swiglu",
    "native_clamped_swiglu",
    "native_clamped_swiglu_fp32",
    "native_gelu",
    "npu_gelu",
    "npu_clipped_swiglu",
    "native_silu",
    "act_fn_type_map_cuda",
    "act_fn_type_map_npu",
    "get_act_fn",
    "get_gated_act_fn",
]
