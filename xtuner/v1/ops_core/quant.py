from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet

import torch


class WeightDequantizer(ABC):
    """Streaming checkpoint weight dequantizer contract shared by `model_core` and L1 quant backends."""

    name: str

    @abstractmethod
    def companion_keys(self, hf_key: str, present_keys: AbstractSet[str]) -> frozenset[str]: ...

    @abstractmethod
    def dequantize(
        self,
        hf_key: str,
        get_tensor: Callable[[str], torch.Tensor | None] | Mapping[str, torch.Tensor],
        *,
        device: torch.device | str = "cpu",
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor: ...
