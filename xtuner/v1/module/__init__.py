from xtuner.v1.module_core.dispatcher import NaiveDispatcher, TorchAll2AllDispatcher, build_dispatcher
from xtuner.v1.module_core.head import LMHead, ValueHead
from xtuner.v1.module_core.rms_norm import RMSNorm, RMSNormConfig

from .attention import (
    AttentionOutput,
    AttnOutputs,
    GatedDeltaNet,
    GatedDeltaNetConfig,
    KDAConfig,
    KimiDeltaAttention,
    MHAConfig,
    MLAConfig,
    MultiHeadAttention,
    MultiLatentAttention,
)
from .rope import (
    Qwen3VLTextRotaryEmbedding,
    RopeScalingConfig,
    RotaryEmbedding,
    get_rope_embedding,
)
from .router import GreedyRouter, GreedyRouterConfig, NoAuxRouter, NoAuxRouterConfig, RouterResults


# WARN: Optional dependency related module should never be imported here, such as `GroupedLinear`

__all__ = [
    "RMSNorm",
    "RMSNormConfig",
    "MultiHeadAttention",
    "MultiLatentAttention",
    "MHAConfig",
    "MLAConfig",
    "GatedDeltaNetConfig",
    "GatedDeltaNet",
    "KDAConfig",
    "KimiDeltaAttention",
    "AttentionOutput",
    "AttnOutputs",
    "RopeScalingConfig",
    "RotaryEmbedding",
    "TorchAll2AllDispatcher",
    "NaiveDispatcher",
    "build_dispatcher",
    "NoAuxRouter",
    "NoAuxRouterConfig",
    "GreedyRouter",
    "GreedyRouterConfig",
    "RouterResults",
    "LMHead",
    "ValueHead",
    "Qwen3VLTextRotaryEmbedding",
    "get_rope_embedding",
]
