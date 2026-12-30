from xtuner.v1.module_core.decoder_layer.draft_head import DraftHead, DraftHeadConfig, DraftHeadOutput
from xtuner.v1.utils.log_info import ModelForwardExtraLogInfo

from .backbone import DecoderLayerDict, DTensorEmbedding, TransformerBackbone, merge_draft_output
from .base import BaseModel
from .checkpointing import (
    apply_activation_checkpointing,
    clean_checkpoint_fqn,
    is_checkpoint_replay,
    reuse_during_recompute,
    unwrap_checkpoint,
)
from .compile_resolver import LEGACY_COMPILE_TARGET_ALIASES, ModuleCompiler
from .compose import BaseComposeConfig, BaseComposeModel, TowerSpec
from .dense import Dense
from .fsdp_topology import FSDPBlockGroup, FSDPSharder, FSDPShardPlan, ParallelTopology, reduce_replicated_grads
from .moe import MOE_BLOCK_FORWARD, MoE
from .moe_runtime import DefaultEPExecutionRuntime, EPExecutionRuntime, MoERuntime, iter_moe_blocks, iter_moe_ffns
from .outputs import (
    BatchForwardInfo,
    DataBatchInfo,
    ModelItem,
    ModelOutputs,
    MoEBatchForwardInfo,
    MoELossContextDict,
    MoEModelOutputs,
)
from .ports import (
    CheckpointService,
    ComposeCheckpointService,
    ConfigQuantScope,
    ExportedWeightReport,
    HFConfigProtocol,
    TowerExportReport,
)
from .precision import FSDPCastPolicyModule, PrecisionPolicy
from .stack_hooks import StackHooks
from .types import (
    DEFAULT_FLOAT8_CFG,
    HeadConfig,
    HFSaveCfg,
    MoEConfig,
    PositionEmbeddings,
    TorchCompileOption,
    TransformerConfig,
    XTunerBaseModelConfig,
    is_float8_weight,
)
from .vision_sp import ImageFrameSharder, PatchSequenceSharder


__all__ = [
    "BaseComposeConfig",
    "BaseComposeModel",
    "BaseModel",
    "BatchForwardInfo",
    "CheckpointService",
    "ComposeCheckpointService",
    "ConfigQuantScope",
    "DEFAULT_FLOAT8_CFG",
    "DTensorEmbedding",
    "DataBatchInfo",
    "DecoderLayerDict",
    "DefaultEPExecutionRuntime",
    "Dense",
    "DraftHead",
    "DraftHeadConfig",
    "DraftHeadOutput",
    "EPExecutionRuntime",
    "ExportedWeightReport",
    "FSDPBlockGroup",
    "FSDPCastPolicyModule",
    "FSDPShardPlan",
    "FSDPSharder",
    "HFConfigProtocol",
    "HFSaveCfg",
    "HeadConfig",
    "ImageFrameSharder",
    "LEGACY_COMPILE_TARGET_ALIASES",
    "MOE_BLOCK_FORWARD",
    "ModelForwardExtraLogInfo",
    "ModelItem",
    "ModelOutputs",
    "MoE",
    "MoEBatchForwardInfo",
    "MoEConfig",
    "MoELossContextDict",
    "MoEModelOutputs",
    "MoERuntime",
    "ModuleCompiler",
    "ParallelTopology",
    "PatchSequenceSharder",
    "PositionEmbeddings",
    "PrecisionPolicy",
    "StackHooks",
    "TowerExportReport",
    "TowerSpec",
    "TorchCompileOption",
    "TransformerBackbone",
    "TransformerConfig",
    "XTunerBaseModelConfig",
    "apply_activation_checkpointing",
    "clean_checkpoint_fqn",
    "is_checkpoint_replay",
    "is_float8_weight",
    "iter_moe_blocks",
    "iter_moe_ffns",
    "merge_draft_output",
    "reduce_replicated_grads",
    "reuse_during_recompute",
    "unwrap_checkpoint",
]
