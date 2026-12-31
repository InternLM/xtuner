"""Compatibility re-export shim for canonical ``xtuner.v1.model.core.base`` / ``model.core.types`` symbols."""

from xtuner.v1.model.core.base import (
    DEFAULT_FLOAT8_CFG,
    BaseModel,
    BatchForwardInfo,
    DataBatchInfo,
    HeadConfig,
    HFSaveCfg,
    ModelItem,
    ModelOutputs,
    TorchCompileOption,
    TransformerConfig,
    XTunerBaseModelConfig,
    is_float8_weight,
    reduce_replicated_grads,
)


__all__ = [
    "BaseModel",
    "TransformerConfig",
    "XTunerBaseModelConfig",
    "ModelOutputs",
    "TorchCompileOption",
    "DEFAULT_FLOAT8_CFG",
    "HeadConfig",
    "HFSaveCfg",
    "BatchForwardInfo",
    "DataBatchInfo",
    "ModelItem",
    "is_float8_weight",
    "reduce_replicated_grads",
]
