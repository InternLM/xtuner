"""Rank-6 HF weight streaming service contract and shared save dtype allowlist
(D1/D3)."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterator, Mapping
from typing import Any

import torch
import torch.distributed as dist

from xtuner.v1.model.core.base import CheckpointService


__all__ = ["HFWeightStreamService"]

_SUPPORTED_HF_SAVE_DTYPES = (torch.float8_e4m3fn, torch.bfloat16, torch.float32)


class HFWeightStreamService(CheckpointService):
    """Rank-6 extension of ``CheckpointService`` for HF bucket/layer streaming
    and key queries."""

    @abstractmethod
    def export_hf_config_dict(
        self, report: Any | None = None, *, source_raw_config: Mapping[str, Any] | None = None
    ) -> dict[str, Any]: ...

    @abstractmethod
    def iter_hf_buckets(
        self,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str = "cuda",
        bucket_size: int | None = None,
        preserved_fused_shard_group: dist.ProcessGroup | None = None,
        target_fused_key_partition: tuple[int, int] | None = None,
        language_only: bool = False,
    ) -> Iterator[tuple[dict[str, torch.Tensor], bool]]: ...

    @abstractmethod
    def iter_layer_hf_batches(self, *, save_dtype: torch.dtype) -> Iterator[dict[str, torch.Tensor]]: ...

    @abstractmethod
    def exported_hf_keys(self) -> set[str]: ...

    @abstractmethod
    def has_fused_specs(self) -> bool: ...
