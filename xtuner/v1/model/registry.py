"""Day-0 HF ``config.json`` -> XTuner Config 静态注册表（D2：静态 ``match`` + 分支内真实导入）。

严禁 ``AutoConfig``、``importlib.import_module``、``pydoc.locate`` 与字符串反射；
模块顶层零模型族导入，每个分支仅在命中对应 ``model_type`` 时按需导入目标家族 Config。
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from xtuner.v1.model.core.types import XTunerBaseModelConfig


def _load_raw_hf_config(
    model_path: str | os.PathLike[str] | bytes | Mapping[str, Any],
) -> tuple[dict[str, Any], Path | None]:
    # 延迟导入 CheckpointIO，确保冷启动导入 xtuner.v1.model.registry 时零 HF/safetensors/model.hf 加载
    from xtuner.v1.model.hf.checkpoint_io import CheckpointIO

    return CheckpointIO.load_raw_hf_config_with_dir(model_path)


def resolve_model_config_cls(model_type: str, raw_cfg: Mapping[str, Any] | None = None) -> type[XTunerBaseModelConfig]:
    """按 ``model_type`` 静态分发到对应家族 Config 类（分支内懒导入，IDE 可直接跳转）。

    ``deepseek_v41`` 依据 ``raw_cfg["vision_config"]`` 区分多模态 VLM 与纯文本配置。
    """
    match model_type:
        case "qwen2":
            from xtuner.v1.model.qwen2 import Qwen2DenseConfig

            return Qwen2DenseConfig
        case "qwen3":
            from xtuner.v1.model.qwen3 import Qwen3DenseConfig

            return Qwen3DenseConfig
        case "qwen3_moe":
            from xtuner.v1.model.qwen3 import Qwen3MoEConfig

            return Qwen3MoEConfig
        case "qwen3_moe_fope":
            from xtuner.v1.model.qwen3 import Qwen3MoEFoPEConfig

            return Qwen3MoEFoPEConfig
        case "qwen3_vl":
            from xtuner.v1.model.qwen3_vl import Qwen3VLBaseConfig

            return Qwen3VLBaseConfig
        case "qwen3_vl_moe":
            from xtuner.v1.model.qwen3_vl import Qwen3VLBaseConfig

            return Qwen3VLBaseConfig
        case "qwen3_5":
            from xtuner.v1.model.qwen3_5 import Qwen3_5_BaseConfig

            return Qwen3_5_BaseConfig
        case "qwen3_5_moe":
            from xtuner.v1.model.qwen3_5 import Qwen3_5_BaseConfig

            return Qwen3_5_BaseConfig
        case "deepseek_v3":
            from xtuner.v1.model.deepseek_v3 import DeepSeekV3Config

            return DeepSeekV3Config
        case "deepseek_v41":
            if isinstance(raw_cfg, Mapping) and isinstance(raw_cfg.get("vision_config"), Mapping):
                from xtuner.v1.model.deepseek_v41 import DeepseekV41BaseConfig

                return DeepseekV41BaseConfig
            from xtuner.v1.model.deepseek_v41 import DeepseekV41Config

            return DeepseekV41Config
        case "deepseek_v41_text":
            from xtuner.v1.model.deepseek_v41 import DeepseekV41Config

            return DeepseekV41Config
        case "gpt_oss":
            from xtuner.v1.model.gpt_oss import GptOssConfig

            return GptOssConfig
        case "glm_moe_dsa":
            from xtuner.v1.model.glm52 import Glm52MoEConfig

            return Glm52MoEConfig
        case "glm5_next":
            from xtuner.v1.model.glm53 import Glm53BaseConfig

            return Glm53BaseConfig
        case "glm5_next_text":
            from xtuner.v1.model.glm53 import Glm53TextMoEConfig

            return Glm53TextMoEConfig
        case "internvl":
            from xtuner.v1.model.internvl import InternVLBaseConfig

            return InternVLBaseConfig
        case "interns1":
            from xtuner.v1.model.intern_s1 import InternS1BaseConfig

            return InternS1BaseConfig
        case _:
            raise ValueError(f"Unsupported model type: {model_type}")


class ModelRegistry:
    """包装静态 ``match`` 解析函数的惰性注册表，拒绝字符串路径反射（D2）。"""

    def __init__(self, resolver: Callable[..., Any]) -> None:
        if isinstance(resolver, str) or not callable(resolver):
            raise TypeError("ModelRegistry requires a callable static resolver (string paths are forbidden)")
        self._resolver = resolver

    def resolve_config_cls(self, model_type: str, raw_cfg: Mapping[str, Any] | None = None) -> Any:
        params = inspect.signature(self._resolver).parameters
        accepts_raw_cfg = "raw_cfg" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        cfg_cls = self._resolver(model_type, raw_cfg=raw_cfg) if accepts_raw_cfg else self._resolver(model_type)
        if isinstance(cfg_cls, str) or not isinstance(cfg_cls, type):
            raise TypeError(f"Resolver must return a Config class via static import, got {cfg_cls!r}")
        return cfg_cls

    def get_model_config_from_hf(
        self,
        model_path: str | os.PathLike[str] | bytes | Mapping[str, Any],
        *,
        enable_mtp: bool = False,
        **kwargs: Any,
    ) -> Any:
        raw_cfg, source_dir = _load_raw_hf_config(model_path)
        text_cfg = raw_cfg.get("text_config")
        model_type = raw_cfg.get("model_type") or (
            text_cfg.get("model_type") if isinstance(text_cfg, Mapping) else None
        )
        if not isinstance(model_type, str) or not model_type:
            raise ValueError("HF config.json is missing required string field 'model_type'")
        cfg_cls = self.resolve_config_cls(model_type, raw_cfg=raw_cfg)

        # 兼容 pre-C1 enable_mtp 关键字参数：仅 from_hf 支持时下发，非 MTP 模型显式 enable_mtp=False 不传入
        params = inspect.signature(cfg_cls.from_hf).parameters
        accepts_mtp = "enable_mtp" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
        if not accepts_mtp and enable_mtp:
            raise TypeError(f"{cfg_cls.__name__}.from_hf does not support enable_mtp=True")
        call_kwargs: dict[str, Any] = dict(kwargs)
        if accepts_mtp:
            call_kwargs["enable_mtp"] = enable_mtp

        # 单次解析 JSON 结果与持久目录直接交给 from_hf；绝不写 /tmp 临时 config.json。
        return cfg_cls.from_hf(raw_cfg, source_dir=source_dir, **call_kwargs)


_default_registry = ModelRegistry(resolve_model_config_cls)


def get_model_config_from_hf(
    model_path: str | os.PathLike[str] | bytes | Mapping[str, Any],
    *,
    enable_mtp: bool = False,
    **kwargs: Any,
) -> Any:
    """Convert HF ``config.json`` (dir/file Path、str、JSON 文本或 Mapping) to its
    XTuner Config via static ``match``."""
    return _default_registry.get_model_config_from_hf(model_path, enable_mtp=enable_mtp, **kwargs)


__all__ = [
    "ModelRegistry",
    "get_model_config_from_hf",
    "resolve_model_config_cls",
]
