from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol

import torch

from xtuner.v1.ops_core.base import OpBackend


class RMSNormProtocol(Protocol):
    def __call__(self, x: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor: ...


class RMSNormOp(OpBackend, ABC):
    """L1 RMSNorm backend contract."""

    @abstractmethod
    def oracle_op(self) -> RMSNormOp: ...

    @abstractmethod
    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor: ...
