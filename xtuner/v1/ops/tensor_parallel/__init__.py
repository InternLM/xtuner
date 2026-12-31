from typing import Tuple

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from .protocol import (
    AttnColwiseParallelProtocol,
    AttnRowwiseParallelProtocol,
    cpu_attn_row_parallel_forward,
    cpu_column_parallel_forward,
)


_ATTN_ROW_BACKEND: AttnRowwiseParallelProtocol | None = None
_ATTN_COL_BACKEND: AttnColwiseParallelProtocol | None = None


def get_attn_colwise_parallel() -> AttnColwiseParallelProtocol:
    from xtuner.v1.utils import get_device

    device = get_device()
    if device == "cpu":
        return cpu_column_parallel_forward

    elif device == "cuda":
        from .cuda import attn_column_parallel_forward

        return attn_column_parallel_forward
    elif device == "npu":
        from ._npu import attn_column_parallel_forward

        return attn_column_parallel_forward
    else:
        raise NotImplementedError


def get_attn_rowwise_parallel() -> AttnRowwiseParallelProtocol:
    from xtuner.v1.utils import get_device

    device = get_device()
    if device == "cpu":
        return cpu_attn_row_parallel_forward

    elif device == "cuda":
        from .cuda import attn_row_parallel_forward

        return attn_row_parallel_forward
    elif device == "npu":
        from ._npu import attn_row_parallel_forward

        return attn_row_parallel_forward
    else:
        raise NotImplementedError


def attn_row_parallel(attn_output: torch.Tensor, o_proj: nn.Linear, tp_mesh: DeviceMesh) -> torch.Tensor:
    """Resolve the rowwise TP backend on first call and cache it for subsequent
    calls."""
    global _ATTN_ROW_BACKEND
    if _ATTN_ROW_BACKEND is None:
        _ATTN_ROW_BACKEND = get_attn_rowwise_parallel()
    return _ATTN_ROW_BACKEND(attn_output, o_proj, tp_mesh)


def attn_column_parallel(
    hidden_states: torch.Tensor, q_proj: nn.Linear, k_proj: nn.Linear, v_proj: nn.Linear, tp_mesh: DeviceMesh
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve the colwise TP backend on first call and cache it for subsequent
    calls."""
    global _ATTN_COL_BACKEND
    if _ATTN_COL_BACKEND is None:
        _ATTN_COL_BACKEND = get_attn_colwise_parallel()
    return _ATTN_COL_BACKEND(hidden_states, q_proj, k_proj, v_proj, tp_mesh)


__all__ = [
    "AttnColwiseParallelProtocol",
    "AttnRowwiseParallelProtocol",
    "attn_column_parallel",
    "attn_row_parallel",
    "get_attn_colwise_parallel",
    "get_attn_rowwise_parallel",
]
