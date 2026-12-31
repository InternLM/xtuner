"""Shared HuggingFace anti-corruption layer (Rank 6) — 100% static public
exports."""

import os as _os
from collections.abc import Mapping as _Mapping

from xtuner.v1.model.core.base import (
    CheckpointExtension,
    CheckpointService,
    ComposeCheckpointService,
    ExportedWeightReport,
    TowerExportReport,
)
from xtuner.v1.model.core.types import HeadConfig, HFSaveCfg
from xtuner.v1.ops.base import WeightDequantizer
from xtuner.v1.ops.quant import FP8Block128Dequantizer, resolve_dequantizer

from .adapter import (
    AsyncHFResources,
    AsyncHFSaveHandle,
    ExpertLayout,
    HeadLoadPlan,
    HFHeadPolicy,
    HFWeightAdapter,
    MTPKeyRule,
    PreparedHFParams,
    StandardHFWeightAdapter,
)
from .checkpoint_io import (
    CheckpointIO,
    assert_dcp_dir_not_pre_3b_legacy,
    assert_dcp_not_pre_3b_legacy,
    bind_hf_checkpoint_io,
)
from .compose_io import (
    ComposeCheckpointIO,
    bind_compose_checkpoint_io,
)
from .save_buckets import (
    _apply_scoped_quantization_cleanup,
    export_hf_config_dict,
    update_weight_map_from_safetensors_index,
)
from .stream_service import HFWeightStreamService


def load_raw_hf_config(source: str | _os.PathLike[str] | bytes | _Mapping[str, object]) -> dict[str, object]:
    """Module-level alias of :meth:`CheckpointIO.load_raw_hf_config` (F4)."""
    return CheckpointIO.load_raw_hf_config(source)


__all__ = [
    "AsyncHFResources",
    "AsyncHFSaveHandle",
    "CheckpointExtension",
    "CheckpointIO",
    "CheckpointService",
    "ComposeCheckpointIO",
    "ComposeCheckpointService",
    "ExpertLayout",
    "ExportedWeightReport",
    "FP8Block128Dequantizer",
    "HFHeadPolicy",
    "HFWeightAdapter",
    "HFWeightStreamService",
    "HFSaveCfg",
    "HeadConfig",
    "HeadLoadPlan",
    "MTPKeyRule",
    "PreparedHFParams",
    "StandardHFWeightAdapter",
    "TowerExportReport",
    "WeightDequantizer",
    "assert_dcp_dir_not_pre_3b_legacy",
    "assert_dcp_not_pre_3b_legacy",
    "bind_compose_checkpoint_io",
    "bind_hf_checkpoint_io",
    "export_hf_config_dict",
    "load_raw_hf_config",
    "resolve_dequantizer",
    "update_weight_map_from_safetensors_index",
]
