from __future__ import annotations

from typing import assert_never

import torch

from xtuner.v1.ops_core.base import Conv1dBackendName, resolve_device_type, use_hf_oracle

from .dao_cuda import DaoCausalConv1dOp
from .fla_triton import FLACausalConv1dOp
from .protocol import CausalConv1dOp
from .torch import TORCH_CAUSAL_CONV1D, TorchCausalConv1dOp


FLA_CAUSAL_CONV1D = FLACausalConv1dOp()
DAO_CAUSAL_CONV1D = DaoCausalConv1dOp()


def resolve_causal_conv1d_op(
    backend: Conv1dBackendName | CausalConv1dOp = "auto",
    *,
    kernel_size: int = 4,
    device: str | torch.device | None = "auto",
    respect_hf_oracle: bool = True,
) -> CausalConv1dOp:
    dev = resolve_device_type(device)
    hf_oracle = respect_hf_oracle and use_hf_oracle()
    if not isinstance(backend, str):
        backend.require_available(dev)
        return backend.oracle_op() if hf_oracle else backend
    if backend == "dao_cuda" and not (2 <= kernel_size <= 4):
        raise ValueError(f"DaoCausalConv1dOp only supports 2 <= kernel_size <= 4, got {kernel_size}")
    if hf_oracle:
        return TORCH_CAUSAL_CONV1D
    match backend:
        case "torch":
            return TORCH_CAUSAL_CONV1D
        case "fla_triton":
            FLA_CAUSAL_CONV1D.require_available(dev)
            return FLA_CAUSAL_CONV1D
        case "dao_cuda":
            DAO_CAUSAL_CONV1D.require_available(dev)
            return DAO_CAUSAL_CONV1D
        case "auto":
            if dev == "cuda":
                if 2 <= kernel_size <= 4 and DAO_CAUSAL_CONV1D.is_available(dev):
                    return DAO_CAUSAL_CONV1D
                if FLA_CAUSAL_CONV1D.is_available(dev):
                    return FLA_CAUSAL_CONV1D
            return TORCH_CAUSAL_CONV1D
        case _:
            assert_never(backend)


__all__ = [
    "CausalConv1dOp",
    "TorchCausalConv1dOp",
    "FLACausalConv1dOp",
    "DaoCausalConv1dOp",
    "TORCH_CAUSAL_CONV1D",
    "FLA_CAUSAL_CONV1D",
    "DAO_CAUSAL_CONV1D",
    "resolve_causal_conv1d_op",
]
