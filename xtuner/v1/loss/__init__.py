from .aux_loss import AuxLossConfig, AuxLossContext
from .base_loss_ctx import BaseLossConfig, BaseLossContext, BaseLossKwargs
from .ce_loss import CELossConfig, CELossContext, LMHeadLossContext
from .chunk_loss import ChunkLoss
from .conceptlm_loss import ConceptLMLossConfig, ConceptLMLossContext
from .critic_loss import CriticLossConfig, CriticLossContext, CriticLossKwargs
from .moe_loss import (
    BalancingLossConfig,
    BalancingLossContext,
    BalancingLossKwargs,
    ZLossConfig,
    ZLossContext,
    ZLossKwargs,
)
from .mtp_loss import MTPE2ETVLossContext, MTPLossContext
from .rl_loss import LogProbConfig, LogProbContext, TopKLogProbConfig, TopKLogProbContext


__all__ = [
    "BalancingLossConfig",
    "BalancingLossContext",
    "BalancingLossKwargs",
    "AuxLossConfig",
    "AuxLossContext",
    "ZLossConfig",
    "ZLossContext",
    "ZLossKwargs",
    "CELossContext",
    "CELossConfig",
    "ConceptLMLossConfig",
    "ConceptLMLossContext",
    "ChunkLoss",
    "CriticLossConfig",
    "CriticLossContext",
    "CriticLossKwargs",
    "BaseLossConfig",
    "BaseLossContext",
    "BaseLossKwargs",
    "LMHeadLossContext",
    "MTPLossContext",
    "MTPE2ETVLossContext",
    "LogProbConfig",
    "LogProbContext",
    "TopKLogProbConfig",
    "TopKLogProbContext",
]

import torch

from xtuner.v1.utils import get_device


if get_device() == "cuda":
    from .liger_with_weights import LigerFusedLinearCrossEntropyLossWithWeights

    __all__.append("LigerFusedLinearCrossEntropyLossWithWeights")
