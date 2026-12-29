# Copyright (c) OpenMMLab. All rights reserved.
"""Thin compatibility shell ``MoE`` over :class:`TransformerBackbone`."""

import torch.nn as nn

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import AuxLossContext, BalancingLossConfig, BalancingLossContext, ZLossConfig
from xtuner.v1.model_core.backbone import TransformerBackbone
from xtuner.v1.model_core.base import DEFAULT_FLOAT8_CFG, TransformerConfig
from xtuner.v1.model_core.moe_runtime import iter_moe_blocks, iter_moe_ffns
from xtuner.v1.model_core.types import (
    MoEBatchForwardInfo,
    MoEConfig,
    MoELossContextDict,
    MoEModelOutputs,
)
from xtuner.v1.module_core.decoder_layer import MoEActFnConfig, MoEBlock, MoEFFN, MoEGate
from xtuner.v1.utils import get_device


DEVICE = get_device()
MOE_BLOCK_FORWARD = "xtuner.v1.module_core.grouped_linear.moe_block.MoEBlock.forward"

__all__ = [
    "BalancingLossConfig",
    "BalancingLossContext",
    "DEFAULT_FLOAT8_CFG",
    "MOE_BLOCK_FORWARD",
    "MoE",
    "MoEActFnConfig",
    "MoEBatchForwardInfo",
    "MoEBlock",
    "MoEConfig",
    "MoEFFN",
    "MoEGate",
    "MoELossContextDict",
    "MoEModelOutputs",
    "SequenceContext",
    "TransformerConfig",
    "ZLossConfig",
    "iter_moe_blocks",
    "iter_moe_ffns",
]


class MoE(TransformerBackbone):
    """Compatibility ``MoE`` subclass backed by ``TransformerBackbone``."""

    config: MoEConfig
    aux_loss: AuxLossContext
    replica_reduce_dtype = None

    __call__ = nn.Module.__call__
