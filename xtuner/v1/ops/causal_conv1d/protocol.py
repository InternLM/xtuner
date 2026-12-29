from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import torch

from xtuner.v1.ops_core.base import OpBackend


class CausalConv1dOp(OpBackend, ABC):
    """L1 causal depthwise conv backend contract."""

    @abstractmethod
    def oracle_op(self) -> CausalConv1dOp: ...

    @abstractmethod
    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: Literal["silu", "swish"] | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        halo_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor: ...
