"""Released model static re-exports (frozen set, D1) and lazy ``model_mapping``.

存量已发布模型保持可导入以兼容外部脚本；模型家族属性与 ``get_model_config_from_hf`` 在首次访问时按需导入，
避免仅导入 ``xtuner.v1.model`` 或 ``xtuner.v1.model.core`` 时拉入 HF 依赖或其余家族。新增模型只注册到
``xtuner.v1.model.registry`` 的静态 ``match``，不再写入本文件。
"""

import sys
from collections.abc import Iterator as _Iterator
from collections.abc import Mapping as _Mapping
from typing import TYPE_CHECKING, Any

from xtuner.v1.model.core.backbone import (
    BalancingLossConfig,
    Dense,
    MoE,
    MoEConfig,
    MoEModelOutputs,
    ZLossConfig,
)
from xtuner.v1.model.core.base import (
    DEFAULT_FLOAT8_CFG,
    BaseModel,
    TorchCompileOption,
    TransformerConfig,
    XTunerBaseModelConfig,
)
from xtuner.v1.module.router.greedy import GreedyRouterConfig


if TYPE_CHECKING:
    from xtuner.v1.model.deepseek_v3 import DeepSeekV3Config
    from xtuner.v1.model.deepseek_v41 import (
        DeepseekV41BaseConfig,
        DeepseekV41Config,
        DeepseekV41DSparkConfig,
        DeepseekV41MTPConfig,
    )
    from xtuner.v1.model.glm52 import Glm52MoEConfig
    from xtuner.v1.model.glm53 import Glm53TextMoEConfig
    from xtuner.v1.model.gpt_oss import GptOss21BA3P6Config, GptOss117BA5P8Config, GptOssConfig
    from xtuner.v1.model.intern_s1 import InternS1BaseConfig, InternS1Config, InternS1MiniConfig
    from xtuner.v1.model.internvl import (
        InternVL3P5Dense1BConfig,
        InternVL3P5Dense8BConfig,
        InternVL3P5MoE30BA3Config,
        InternVLBaseConfig,
    )
    from xtuner.v1.model.qwen2 import Qwen2Dense7BConfig, Qwen2DenseConfig
    from xtuner.v1.model.qwen3 import (
        Qwen3Dense0P6BConfig,
        Qwen3Dense4BConfig,
        Qwen3Dense8BConfig,
        Qwen3DenseConfig,
        Qwen3MoE30BA3Config,
        Qwen3MoEConfig,
        Qwen3MoEFoPEConfig,
    )
    from xtuner.v1.model.qwen3_5 import Qwen3_5_VLDense4BConfig, Qwen3_5_VLMoE35BA3Config
    from xtuner.v1.model.qwen3_vl import (
        Qwen3VLDense2BConfig,
        Qwen3VLDense4BConfig,
        Qwen3VLDense8BConfig,
        Qwen3VLMoE30BA3Config,
        Qwen3VLMoE235BA22Config,
    )
    from xtuner.v1.model.registry import get_model_config_from_hf


class _LazyModelMapping(_Mapping[str, XTunerBaseModelConfig]):
    """按索引懒实例化、每次返回独立新实例的只读 ``model_mapping`` 兼容代理。"""

    def __init__(self, config_names: _Mapping[str, str]) -> None:
        self._config_names = dict(config_names)

    def __getitem__(self, key: str) -> XTunerBaseModelConfig:
        if key not in self._config_names:
            raise KeyError(key)
        config_cls = getattr(sys.modules[__name__], self._config_names[key])
        return config_cls()

    def __iter__(self) -> _Iterator[str]:
        return iter(self._config_names)

    def __len__(self) -> int:
        return len(self._config_names)


model_mapping: _Mapping[str, XTunerBaseModelConfig] = _LazyModelMapping(
    {
        "qwen3-moe-30BA3": "Qwen3MoE30BA3Config",
        "qwen3-8B": "Qwen3Dense8BConfig",
        "qwen3-4B": "Qwen3Dense4BConfig",
        "intern-s1": "InternS1Config",
        "intern-s1-mini": "InternS1MiniConfig",
        "gpt-oss-20b": "GptOss21BA3P6Config",
        "gpt-oss-120b": "GptOss117BA5P8Config",
        "internvl-3.5-8b-hf": "InternVL3P5Dense8BConfig",
        "internvl-3.5-1b-hf": "InternVL3P5Dense1BConfig",
        "internvl-3.5-30b-a3b-hf": "InternVL3P5MoE30BA3Config",
        "qwen3.5-vl-4b": "Qwen3_5_VLDense4BConfig",
        "glm-5.2": "Glm52MoEConfig",
    }
)


def get_model_config(model_alias: str) -> Any:
    normalized = model_alias.lower().replace("-", "_")
    for key in model_mapping:
        if key.lower().replace("-", "_") == normalized:
            return model_mapping[key]
    return None


def __getattr__(name: str) -> Any:
    """标准 PEP 562 懒加载：静态 ``match`` 分支内导入冻结模型家族导出并缓存。"""
    match name:
        case "DeepSeekV3Config":
            from xtuner.v1.model.deepseek_v3 import DeepSeekV3Config

            value: Any = DeepSeekV3Config
        case "DeepseekV41BaseConfig":
            from xtuner.v1.model.deepseek_v41 import DeepseekV41BaseConfig

            value = DeepseekV41BaseConfig
        case "DeepseekV41Config":
            from xtuner.v1.model.deepseek_v41 import DeepseekV41Config

            value = DeepseekV41Config
        case "DeepseekV41DSparkConfig":
            from xtuner.v1.model.deepseek_v41 import DeepseekV41DSparkConfig

            value = DeepseekV41DSparkConfig
        case "DeepseekV41MTPConfig":
            from xtuner.v1.model.deepseek_v41 import DeepseekV41MTPConfig

            value = DeepseekV41MTPConfig
        case "Glm52MoEConfig":
            from xtuner.v1.model.glm52 import Glm52MoEConfig

            value = Glm52MoEConfig
        case "Glm53TextMoEConfig":
            from xtuner.v1.model.glm53 import Glm53TextMoEConfig

            value = Glm53TextMoEConfig
        case "GptOss21BA3P6Config":
            from xtuner.v1.model.gpt_oss import GptOss21BA3P6Config

            value = GptOss21BA3P6Config
        case "GptOss117BA5P8Config":
            from xtuner.v1.model.gpt_oss import GptOss117BA5P8Config

            value = GptOss117BA5P8Config
        case "GptOssConfig":
            from xtuner.v1.model.gpt_oss import GptOssConfig

            value = GptOssConfig
        case "InternS1BaseConfig":
            from xtuner.v1.model.intern_s1 import InternS1BaseConfig

            value = InternS1BaseConfig
        case "InternS1Config":
            from xtuner.v1.model.intern_s1 import InternS1Config

            value = InternS1Config
        case "InternS1MiniConfig":
            from xtuner.v1.model.intern_s1 import InternS1MiniConfig

            value = InternS1MiniConfig
        case "InternVL3P5Dense1BConfig":
            from xtuner.v1.model.internvl import InternVL3P5Dense1BConfig

            value = InternVL3P5Dense1BConfig
        case "InternVL3P5Dense8BConfig":
            from xtuner.v1.model.internvl import InternVL3P5Dense8BConfig

            value = InternVL3P5Dense8BConfig
        case "InternVL3P5MoE30BA3Config":
            from xtuner.v1.model.internvl import InternVL3P5MoE30BA3Config

            value = InternVL3P5MoE30BA3Config
        case "InternVLBaseConfig":
            from xtuner.v1.model.internvl import InternVLBaseConfig

            value = InternVLBaseConfig
        case "Qwen2Dense7BConfig":
            from xtuner.v1.model.qwen2 import Qwen2Dense7BConfig

            value = Qwen2Dense7BConfig
        case "Qwen2DenseConfig":
            from xtuner.v1.model.qwen2 import Qwen2DenseConfig

            value = Qwen2DenseConfig
        case "Qwen3Dense0P6BConfig":
            from xtuner.v1.model.qwen3 import Qwen3Dense0P6BConfig

            value = Qwen3Dense0P6BConfig
        case "Qwen3Dense4BConfig":
            from xtuner.v1.model.qwen3 import Qwen3Dense4BConfig

            value = Qwen3Dense4BConfig
        case "Qwen3Dense8BConfig":
            from xtuner.v1.model.qwen3 import Qwen3Dense8BConfig

            value = Qwen3Dense8BConfig
        case "Qwen3DenseConfig":
            from xtuner.v1.model.qwen3 import Qwen3DenseConfig

            value = Qwen3DenseConfig
        case "Qwen3MoE30BA3Config":
            from xtuner.v1.model.qwen3 import Qwen3MoE30BA3Config

            value = Qwen3MoE30BA3Config
        case "Qwen3MoEConfig":
            from xtuner.v1.model.qwen3 import Qwen3MoEConfig

            value = Qwen3MoEConfig
        case "Qwen3MoEFoPEConfig":
            from xtuner.v1.model.qwen3 import Qwen3MoEFoPEConfig

            value = Qwen3MoEFoPEConfig
        case "Qwen3_5_VLDense4BConfig":
            from xtuner.v1.model.qwen3_5 import Qwen3_5_VLDense4BConfig

            value = Qwen3_5_VLDense4BConfig
        case "Qwen3_5_VLMoE35BA3Config":
            from xtuner.v1.model.qwen3_5 import Qwen3_5_VLMoE35BA3Config

            value = Qwen3_5_VLMoE35BA3Config
        case "Qwen3VLDense2BConfig":
            from xtuner.v1.model.qwen3_vl import Qwen3VLDense2BConfig

            value = Qwen3VLDense2BConfig
        case "Qwen3VLDense4BConfig":
            from xtuner.v1.model.qwen3_vl import Qwen3VLDense4BConfig

            value = Qwen3VLDense4BConfig
        case "Qwen3VLDense8BConfig":
            from xtuner.v1.model.qwen3_vl import Qwen3VLDense8BConfig

            value = Qwen3VLDense8BConfig
        case "Qwen3VLMoE30BA3Config":
            from xtuner.v1.model.qwen3_vl import Qwen3VLMoE30BA3Config

            value = Qwen3VLMoE30BA3Config
        case "Qwen3VLMoE235BA22Config":
            from xtuner.v1.model.qwen3_vl import Qwen3VLMoE235BA22Config

            value = Qwen3VLMoE235BA22Config
        case "get_model_config_from_hf":
            from xtuner.v1.model.registry import get_model_config_from_hf

            value = get_model_config_from_hf
        case _:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


__all__ = [
    "BaseModel",
    "TransformerConfig",
    "get_model_config",
    "get_model_config_from_hf",
    "MoE",
    "MoEConfig",
    "MoEModelOutputs",
    "BalancingLossConfig",
    "ZLossConfig",
    "GreedyRouterConfig",
    "Dense",
    "TorchCompileOption",
    "DEFAULT_FLOAT8_CFG",
    "XTunerBaseModelConfig",
    "DeepSeekV3Config",
    "DeepseekV41BaseConfig",
    "DeepseekV41Config",
    "DeepseekV41DSparkConfig",
    "DeepseekV41MTPConfig",
    "Glm52MoEConfig",
    "Glm53TextMoEConfig",
    "GptOss21BA3P6Config",
    "GptOss117BA5P8Config",
    "GptOssConfig",
    "InternS1BaseConfig",
    "InternS1Config",
    "InternS1MiniConfig",
    "InternVL3P5Dense1BConfig",
    "InternVL3P5Dense8BConfig",
    "InternVL3P5MoE30BA3Config",
    "InternVLBaseConfig",
    "Qwen2Dense7BConfig",
    "Qwen2DenseConfig",
    "Qwen3Dense0P6BConfig",
    "Qwen3Dense4BConfig",
    "Qwen3Dense8BConfig",
    "Qwen3DenseConfig",
    "Qwen3MoE30BA3Config",
    "Qwen3MoEConfig",
    "Qwen3MoEFoPEConfig",
    "Qwen3_5_VLDense4BConfig",
    "Qwen3_5_VLMoE35BA3Config",
    "Qwen3VLDense2BConfig",
    "Qwen3VLDense4BConfig",
    "Qwen3VLDense8BConfig",
    "Qwen3VLMoE30BA3Config",
    "Qwen3VLMoE235BA22Config",
]
