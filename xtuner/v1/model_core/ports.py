"""Pure structural checkpoint service contracts and export report value objects for ``model_core``."""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from collections.abc import Set as AbstractSet
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import torch
import torch.distributed as dist
import torch.nn as nn

from xtuner.v1.ops_core.quant import WeightDequantizer
from xtuner.v1.utils.load_spec import LoadSpec


if TYPE_CHECKING:
    from xtuner.v1.utils.loader import HFCheckpointLoader


HFConfigProtocol = Mapping[str, object]
ConfigQuantScope = Literal["root", "text_config", "vision_config", "audio_config"]


@dataclass(frozen=True)
class TowerExportReport:
    """Single-tower export provenance produced by the checkpoint service."""

    tower_name: str
    config_scope: ConfigQuantScope = "root"
    weight_map: dict[str, str] = field(default_factory=dict)
    quantized_keys: frozenset[str] = frozenset()
    paired_scale_keys: frozenset[str] = frozenset()
    dtypes: dict[str, str] = field(default_factory=dict)

    @property
    def has_quantized_weights(self) -> bool:
        return bool(self.quantized_keys or self.paired_scale_keys)


@dataclass(frozen=True)
class ExportedWeightReport:
    """Merged multi-tower export report and per-scope quantization provenance."""

    weight_map: dict[str, str] = field(default_factory=dict)
    quantized_keys_by_scope: dict[str, frozenset[str]] = field(default_factory=dict)
    paired_scale_keys_by_scope: dict[str, frozenset[str]] = field(default_factory=dict)
    dtypes: dict[str, str] = field(default_factory=dict)
    tower_reports: tuple[TowerExportReport, ...] = ()


class HeadLoadPlan(NamedTuple):
    allowed_missing: set[str]
    allowed_extra: set[str]


class CheckpointExtension(ABC):
    """Explicit additive hook contract for model-specific checkpoint extensions (e.g. external tables)."""

    def save_custom_param(
        self,
        param: torch.Tensor,
        spec: LoadSpec,
        *,
        hf_dir: Path,
        safetensors_prefix: str,
        save_dtype: torch.dtype,
    ) -> str | None:
        """Return relative safetensors filename if streamed directly, else ``None`` for default bucket save."""
        return None

    def extra_tolerated_keys(
        self,
        checkpoint_loader: HFCheckpointLoader,
        expected_keys: AbstractSet[str],
    ) -> AbstractSet[str]:
        """Return extra tolerated HF checkpoint keys unioned into ``HeadLoadPlan.allowed_extra``."""
        return frozenset()

    def load_custom_param(
        self,
        param: torch.Tensor,
        load_spec: LoadSpec,
        checkpoint_loader: HFCheckpointLoader,
    ) -> list[str] | None:
        """Return missing ``hf_key`` list (empty on success) if handled custom, else ``None`` for default load."""
        return None

    def decode_loaded_tensor(
        self,
        hf_key: str,
        tensor: torch.Tensor,
        checkpoint_loader: HFCheckpointLoader,
        *,
        rows: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        """Post-process a loaded HF tensor (e.g. companion scale dequantization); defaults to identity."""
        return tensor


class CheckpointService(ABC):
    """Checkpoint I/O service injected into ``BaseModel`` by the HF ACL layer."""

    load_spec_mapping: dict[str, LoadSpec]
    hf_weight_adapter: object | None
    raw_hf_config: dict[str, object] | None
    weight_dequantizer: WeightDequantizer

    @property
    def hf_path(self) -> Path | None: ...

    @property
    def head_policy(self) -> object: ...

    @head_policy.setter
    def head_policy(self, value: object) -> None: ...

    @abstractmethod
    def from_hf(
        self, hf_path: str | os.PathLike[str], strict: bool = True, *, load_device: torch.device | str | None = None
    ) -> tuple[set[str], set[str], set[str]]: ...

    @abstractmethod
    def save_hf(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> TowerExportReport | ExportedWeightReport: ...

    @abstractmethod
    def set_hf(self, hf_path: str | os.PathLike[str]) -> None: ...

    @abstractmethod
    def prepare_hf(self, hf_path: str | os.PathLike[str], strict: bool = True) -> object: ...

    @abstractmethod
    def materialize_prepared_hf(
        self, prepared: object, *, device: torch.device | str | None = None
    ) -> tuple[set[str], set[str], set[str]] | None: ...

    @abstractmethod
    def async_save_hf(
        self,
        hf_dir: str | os.PathLike[str],
        save_dtype: torch.dtype = torch.bfloat16,
        safetensors_prefix: str = "model",
    ) -> Future[Path]: ...

    @abstractmethod
    def destroy_async_hf_resources(self) -> None: ...

    @abstractmethod
    def init_load_spec(self) -> None: ...

    def on_weights_rematerialized(self) -> None:
        """Refresh checkpoint metadata after weights are rematerialized or resharded."""
        self.init_load_spec()

    @abstractmethod
    def ensure_load_spec_initialized(self) -> None: ...

    @abstractmethod
    def assert_load_spec_initialized(self) -> None: ...

    @abstractmethod
    def to_hf_key_list(self, runtime_name: str) -> list[str]: ...

    @abstractmethod
    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor: ...

    @abstractmethod
    def get_hf_param(
        self,
        params: list[tuple[torch.Tensor, LoadSpec]],
        dtype: torch.dtype,
        device: torch.device | str = "cpu",
        bucket_size: int | None = None,
        distributed_save: bool = False,
        preserved_fused_shard_group: dist.ProcessGroup | None = None,
        target_fused_key_partition: tuple[int, int] | None = None,
    ) -> Iterator[tuple[list[str], list[torch.Tensor]]]: ...

    @abstractmethod
    def read_hf_tensor(self, hf_key: str, checkpoint_loader: HFCheckpointLoader) -> torch.Tensor | None: ...

    @abstractmethod
    def read_hf_tensors(
        self, hf_keys: list[str], checkpoint_loader: HFCheckpointLoader, *, device: torch.device
    ) -> tuple[list[torch.Tensor], list[str]]: ...

    @abstractmethod
    def collect_full_state_dict(self, module: nn.Module) -> dict[str, torch.Tensor]: ...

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
    ) -> Iterator[tuple[dict[str, torch.Tensor], bool]]:
        """Yield ``(same_dtype_hf_state_dict, is_last_tower)`` buckets without exposing LoadSpec internals."""

    @abstractmethod
    def iter_layer_hf_batches(self, *, save_dtype: torch.dtype) -> Iterator[dict[str, torch.Tensor]]:
        """Yield per-layer then non-layer unsharded HF state_dicts using ``LoadSpec.global_hf_keys``."""


class ComposeCheckpointService(CheckpointService):
    """Multi-tower checkpoint service handling tower fan-out and merged index writes."""


__all__ = [
    "CheckpointExtension",
    "CheckpointService",
    "ComposeCheckpointService",
    "ConfigQuantScope",
    "ExportedWeightReport",
    "HFConfigProtocol",
    "HeadLoadPlan",
    "TowerExportReport",
]
