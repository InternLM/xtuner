from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

import torch

from xtuner.v1.ops_core.base import OpBackend


class ActFnOp(OpBackend, ABC):
    """L1 activation backend contract (``OpBackend`` + fused/split callable)."""

    is_gated: ClassVar[bool]
    takes_router_weights: ClassVar[bool]

    @abstractmethod
    def oracle_op(self) -> ActFnOp: ...

    @abstractmethod
    def __call__(
        self,
        fused_x: torch.Tensor,
        *,
        split_dim: int = -1,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    @abstractmethod
    def call_split(
        self,
        gate_or_x: torch.Tensor,
        up: torch.Tensor | None = None,
        *,
        router_weights: torch.Tensor | None = None,
    ) -> torch.Tensor: ...
