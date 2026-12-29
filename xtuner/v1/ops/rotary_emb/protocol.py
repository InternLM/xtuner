from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, Tuple, runtime_checkable

import torch

from xtuner.v1.ops_core.base import OpBackend


class RoPEOp(OpBackend, ABC):
    """L1 RoPE backend contract."""

    @abstractmethod
    def oracle_op(self) -> RoPEOp: ...

    @abstractmethod
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]: ...


@runtime_checkable
class QueryScaleOp(Protocol):
    """Optional post-RoPE query scaling hook on `MHA` (e.g. `SSMax`)."""

    def __call__(self, q: torch.Tensor, cu_seqlens_q: torch.Tensor) -> torch.Tensor: ...


class ApplyRotaryEmbProtocol(Protocol):
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        unsqueeze_dim: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...
