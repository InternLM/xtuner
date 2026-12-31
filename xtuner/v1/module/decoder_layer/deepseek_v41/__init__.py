# Copyright (c) OpenMMLab. All rights reserved.
"""Model-private modules of DeepSeek-V4.1 decoder layers."""

from xtuner.v1.module.decoder_layer.residual_connector import HCMix, SinglePassHCConfig

from .decoder_layer import DeepseekV41DecoderLayer, DeepseekV41LayerCtx, DeepseekV41LayerExtra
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
    "SinglePassHCConfig",
    "DeepseekV41Gate",
    "DeepseekV41NoAuxRouter",
    "DeepseekV41NoAuxRouterConfig",
    "dequantize_released_weight",
    "save_engram_rows",
]
