import json
from pathlib import Path

from transformers import AutoConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig

from .base import DEFAULT_FLOAT8_CFG, BaseModel, TorchCompileOption, TransformerConfig, XTunerBaseModelConfig
from .compose.deepseek_v41 import DeepseekV41BaseConfig
from .compose.intern_s1 import InternS1BaseConfig, InternS1Config, InternS1MiniConfig
from .compose.internvl import (
    InternVL3P5Dense1BConfig,
    InternVL3P5Dense8BConfig,
    InternVL3P5MoE30BA3Config,
    InternVLBaseConfig,
)
from .compose.qwen3_5 import (
    Qwen3_5_VLDense4BConfig,
    Qwen3_5_VLDense27BConfig,
    Qwen3_5_VLMoE35BA3Config,
)
from .compose.qwen3_vl import (
    Qwen3VLDense2BConfig,
    Qwen3VLDense4BConfig,
    Qwen3VLDense8BConfig,
    Qwen3VLMoE30BA3Config,
    Qwen3VLMoE235BA22Config,
)
from .dense.dense import Dense
from .dense.qwen2 import Qwen2Dense7BConfig, Qwen2DenseConfig
from .dense.qwen3 import Qwen3Dense0P6BConfig, Qwen3Dense4BConfig, Qwen3Dense8BConfig, Qwen3DenseConfig
from .moe.deepseek_v3 import DeepSeekV3Config
from .moe.deepseek_v41 import DeepseekV41Config, DeepseekV41DSparkConfig, DeepseekV41MTPConfig
from .moe.glm52 import Glm52MoEConfig
from .moe.glm53 import Glm53TextMoEConfig
from .moe.gpt_oss import GptOss21BA3P6Config, GptOss117BA5P8Config, GptOssConfig
from .moe.moe import BalancingLossConfig, MoE, MoEConfig, MoEModelOutputs, ZLossConfig
from .moe.qwen3 import Qwen3MoE30BA3Config, Qwen3MoEConfig, Qwen3MoEFoPEConfig


model_mapping = {
    "qwen3-moe-30BA3": Qwen3MoE30BA3Config(),
    "qwen3-8B": Qwen3Dense8BConfig(),
    "qwen3-4B": Qwen3Dense4BConfig(),
    "intern-s1": InternS1Config(),
    "intern-s1-mini": InternS1MiniConfig(),
    "gpt-oss-20b": GptOss21BA3P6Config(),
    "gpt-oss-120b": GptOss117BA5P8Config(),
    "internvl-3.5-8b-hf": InternVL3P5Dense8BConfig(),
    "internvl-3.5-1b-hf": InternVL3P5Dense1BConfig(),
    "internvl-3.5-30b-a3b-hf": InternVL3P5MoE30BA3Config(),
    "qwen3.5-vl-4b": Qwen3_5_VLDense4BConfig(),
    "glm-5.2": Glm52MoEConfig(),
}


def get_model_config(model_alias: str):
    lower_key_mapping = {key.lower().replace("-", "_"): value for key, value in model_mapping.items()}
    return lower_key_mapping.get(model_alias.lower().replace("-", "_"))


def _checkpoint_model_type(model_path: Path) -> str | None:
    """Return ``model_type`` from a checkpoint's ``config.json`` without
    ``AutoConfig``."""
    config_file = Path(model_path) / "config.json"
    if not config_file.is_file():
        return None
    with open(config_file, encoding="utf-8") as file:
        return json.load(file).get("model_type")


def get_model_config_from_hf(model_path: Path, *, enable_mtp: bool = False):
    """Convert HuggingFace config to XTuner."""
    # DeepSeek-V4.1's `model_type` is unknown to the pinned transformers, so dispatch before AutoConfig.
    if _checkpoint_model_type(model_path) == "deepseek_v41":
        return DeepseekV41Config.from_hf(model_path, enable_mtp=enable_mtp)

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

    if cfg.model_type == "qwen3_moe":
        return Qwen3MoEConfig.from_hf(model_path)
    elif cfg.model_type == "qwen3_moe_fope":
        return Qwen3MoEFoPEConfig.from_hf(model_path)
    elif cfg.model_type == "qwen2":
        return Qwen2DenseConfig.from_hf(model_path)
    elif cfg.model_type == "qwen3":
        return Qwen3DenseConfig.from_hf(model_path)
    elif cfg.model_type == "gpt_oss":
        return GptOssConfig.from_hf(model_path)
    elif cfg.model_type == "deepseek_v3":
        return DeepSeekV3Config.from_hf(model_path)
    elif cfg.model_type == "glm_moe_dsa":
        return Glm52MoEConfig.from_hf(model_path)
    elif cfg.model_type == "glm5_next":
        # `glm5_next` is the VL compose config's model_type; the pure-text config dispatched
        # here only builds the language_model half (Glm53TextMoEConfig.from_hf reads the
        # nested text_config directly). The vision/projector halves are F2's own classes,
        # composed by Glm53BaseConfig for VL training -- get_model_config_from_hf only covers
        # the text-only SFT path (design doc F6 point 2).
        return Glm53TextMoEConfig.from_hf(model_path)
    else:
        raise ValueError(f"Unsupported model type: {cfg.model_type}")


__all__ = [
    "BaseModel",
    "TransformerConfig",
    "Qwen3DenseConfig",
    "Qwen3Dense0P6BConfig",
    "Qwen3Dense8BConfig",
    "Qwen3MoEConfig",
    "Qwen3MoE30BA3Config",
    "Glm52MoEConfig",
    "Glm53TextMoEConfig",
    "DeepseekV41Config",
    "DeepseekV41BaseConfig",
    "DeepseekV41MTPConfig",
    "DeepseekV41DSparkConfig",
    "InternS1Config",
    "InternS1MiniConfig",
    "InternS1BaseConfig",
    "GptOssConfig",
    "GptOss21BA3P6Config",
    "GptOss117BA5P8Config",
    "InternVLBaseConfig",
    "InternVL3P5Dense1BConfig",
    "InternVL3P5Dense8BConfig",
    "InternVL3P5MoE30BA3Config",
    "get_model_config",
    "get_model_config_from_hf",
    "MoE",
    "MoEConfig",
    "MoEModelOutputs",
    "BalancingLossConfig",
    "ZLossConfig",
    "GreedyRouterConfig",
    "Dense",
    "Qwen3VLMoE30BA3Config",
    "Qwen3VLDense2BConfig",
    "Qwen3VLDense4BConfig",
    "Qwen3VLDense8BConfig",
    "Qwen3VLMoE235BA22Config",
    "TorchCompileOption",
    "DEFAULT_FLOAT8_CFG",
    "XTunerBaseModelConfig",
    "Qwen3_5_VLMoE35BA3Config",
    "Qwen3_5_VLDense4BConfig",
    "Qwen3_5_VLDense27BConfig",
]
