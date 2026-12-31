from typing import TYPE_CHECKING, Any

from .aux_loss import AuxLossConfig, AuxLossContext
from .base_loss_ctx import BaseLossConfig, BaseLossContext, BaseLossKwargs
from .ce_loss import CELossConfig, CELossContext, LMHeadLossContext
from .chunk_loss import ChunkLoss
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


if TYPE_CHECKING:
    from .liger_with_weights import LigerFusedLinearCrossEntropyLossWithWeights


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
    "LigerFusedLinearCrossEntropyLossWithWeights",
]


def __getattr__(name: str) -> Any:
    if name == "LigerFusedLinearCrossEntropyLossWithWeights":
        from xtuner.v1.utils import get_device

        if get_device() == "cuda":
            # 延迟导入 liger_with_weights，避免 GPU 节点冷启动 model.core 时经 liger_kernel -> peft 拉入 transformers/safetensors
            from .liger_with_weights import LigerFusedLinearCrossEntropyLossWithWeights

            globals()[name] = LigerFusedLinearCrossEntropyLossWithWeights
            return LigerFusedLinearCrossEntropyLossWithWeights
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
