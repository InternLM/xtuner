# Copyright (c) OpenMMLab. All rights reserved.
"""Model-private modules of DeepSeek-V4.1 decoder layers."""

from xtuner.v1.module.decoder_layer.residual_connector import HCMix, SinglePassHC, SinglePassHCConfig

from .decoder_layer import DeepseekV41DecoderLayer, DeepseekV41LayerCtx, DeepseekV41LayerExtra
from .dspark import (
    DeepseekV41ConfidenceHead,
    DeepseekV41DSparkAttention,
    DeepseekV41DSparkBackboneOutput,
    DeepseekV41DSparkConfig,
    DeepseekV41DSparkForwardOutput,
    DeepseekV41DSparkHeadInputs,
    DeepseekV41DSparkLossConfig,
    DeepseekV41DSparkLossContext,
    DeepseekV41DSparkLossKwargs,
    DeepseekV41MarkovHead,
    DeepseekV41MTPConfig,
    DeepseekV41MTPStage,
    DeepseekV41MTPStageOutput,
)
from .engram import DeepseekV41Engram, EngramConfig, EngramNgramHash, EngramTable
from .engram_save import save_engram_rows
from .router import DeepseekV41Gate, DeepseekV41NoAuxRouter, DeepseekV41NoAuxRouterConfig
from .weight_dequant import dequantize_released_weight


__all__ = [
    "DeepseekV41DecoderLayer",
    "DeepseekV41LayerCtx",
    "DeepseekV41LayerExtra",
    "DeepseekV41Engram",
    "EngramConfig",
    "EngramNgramHash",
    "EngramTable",
    "HCMix",
    "SinglePassHC",
    "SinglePassHCConfig",
    "DeepseekV41Gate",
    "DeepseekV41NoAuxRouter",
    "DeepseekV41NoAuxRouterConfig",
    "DeepseekV41MTPConfig",
    "DeepseekV41DSparkConfig",
    "DeepseekV41DSparkBackboneOutput",
    "DeepseekV41MTPStageOutput",
    "DeepseekV41DSparkForwardOutput",
    "DeepseekV41DSparkHeadInputs",
    "DeepseekV41DSparkAttention",
    "DeepseekV41MarkovHead",
    "DeepseekV41ConfidenceHead",
    "DeepseekV41MTPStage",
    "DeepseekV41DSparkLossConfig",
    "DeepseekV41DSparkLossKwargs",
    "DeepseekV41DSparkLossContext",
    "dequantize_released_weight",
    "save_engram_rows",
]
