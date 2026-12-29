from __future__ import annotations

import torch.nn.functional as F
from torch import Tensor

from xtuner.v1.ops_core.base import OptionalDep


_NPU_EXT = OptionalDep(
    "torch_npu",
    install_hint="Install Ascend torch_npu matching the PyTorch version",
)


def native_dropout(input: Tensor, p: float = 0.5, training: bool = True, inplace: bool = False) -> Tensor:
    return F.dropout(input, p=p, training=training, inplace=inplace)


def npu_dropout(input: Tensor, p: float = 0.5, training: bool = True, inplace: bool = False) -> Tensor:
    if not training or p == 0.0:
        return input
    npu_mod = _NPU_EXT.require()
    return npu_mod._npu_dropout(input, p)[0]  # _npu_dropout returns a tuple


def dropout(input: Tensor, p: float = 0.5, training: bool = True, inplace: bool = False) -> Tensor:
    """Pure functional dropout dispatching by tensor device without import-time locking."""
    if input.device.type == "npu":
        return npu_dropout(input, p=p, training=training, inplace=inplace)
    return native_dropout(input, p=p, training=training, inplace=inplace)


def get_dropout():
    from xtuner.v1.utils import get_device

    if get_device() == "npu":
        return npu_dropout
    return native_dropout


__all__ = ["dropout", "native_dropout", "npu_dropout", "get_dropout"]
