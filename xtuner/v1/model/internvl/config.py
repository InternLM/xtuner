from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from mmengine import is_installed
from pydantic import ConfigDict, model_validator
from typing_extensions import Self

from xtuner.v1.model.qwen3 import (
    Qwen3Dense0P6BConfig,
    Qwen3Dense8BConfig,
    Qwen3DenseConfig,
    Qwen3MoE30BA3Config,
    Qwen3MoEConfig,
)
from xtuner.v1.model_core import TransformerConfig, XTunerBaseModelConfig
from xtuner.v1.model_core.compose import BaseComposeConfig
from xtuner.v1.model_hf import CheckpointIO
from xtuner.v1.utils import get_device, get_logger, log_rank0


if TYPE_CHECKING:
    from .modeling import InternVLForConditionalGeneration
    from .projector import InternVLMultiModalProjector
    from .vision import InternVLVisionModel

logger = get_logger()

# 磁盘 safetensors 语言塔真实键名：language_model.model.* / language_model.lm_head.weight。
_INTERNVL_TEXT_HF_KEY_MAPPING: dict[str, str] = {
    r"^model\.": "language_model.model.",
    r"^lm_head\.": "language_model.lm_head.",
}


class InternVLVisionConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(
        title="Base model config for xtuner",
        extra="forbid",
    )
    num_channels: int = 3
    patch_size: tuple[int, int] = (14, 14)
    image_size: tuple[int, int] = (448, 448)
    hidden_size: int = 1024
    num_attention_heads: int = 16
    intermediate_size: int = 4096
    use_qk_norm: bool = False
    num_hidden_layers: int = 24
    hidden_act: str = "gelu"
    norm_type: str = "layer_norm"
    layer_norm_eps: float = 1e-6
    dropout: float = 0.0
    drop_path_rate: float = 0.0
    attention_bias: bool = True
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    initializer_factor: float = 0.1
    layer_scale_init_value: float = 0.1
    hidden_dropout_prob: float = 0.0
    projection_dropout: float = 0.0
    use_absolute_position_embeddings: bool = True
    use_mask_token: bool = False
    use_mean_pooling: bool = True
    attn_impl: Literal["flash_attention", "flex_attention", "eager_attention"] = "flash_attention"

    def model_post_init(self, _):
        if self.attn_impl == "flash_attention" and get_device() == "cuda":
            if not (is_installed("flash-attn") or is_installed("flash-attn-3")):
                log_rank0.warning("flash-attn is not installed, using `flex_attention` instead.")
                self.attn_impl = "flex_attention"
        return self

    def build(self) -> "InternVLVisionModel":
        from .vision import InternVLVisionModel

        return InternVLVisionModel(self)

    @property
    def hf_config(self):
        return None


class InternVLProjectorConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(extra="forbid")
    vision_hidden_size: int = 1024
    text_hidden_size: int = 4096
    downsample_ratio: float = 0.5
    hidden_act: str = "gelu"

    def build(self) -> "InternVLMultiModalProjector":
        from .projector import InternVLMultiModalProjector

        return InternVLMultiModalProjector(self)

    @property
    def hf_config(self):
        return None


class InternVLBaseConfig(BaseComposeConfig):
    model_config = ConfigDict(
        title="Base model config for xtuner",
        extra="forbid",
    )
    vision_config: InternVLVisionConfig
    projector_config: InternVLProjectorConfig
    text_config: TransformerConfig

    vision_feature_layer: int = -1
    downsample_ratio: float = 0.5
    dynamic_image_size: bool = True
    use_thumbnail: bool = True
    min_dynamic_patch: int = 1
    max_dynamic_patch: int = 12
    image_token_id: int = 151671
    freeze_vision: bool = False
    freeze_projector: bool = False
    freeze_language: bool = False

    def build(self) -> "InternVLForConditionalGeneration":
        from .modeling import InternVLForConditionalGeneration

        return InternVLForConditionalGeneration(self)

    @model_validator(mode="after")
    def _bind_single_source_text_hf_mapping(self) -> Self:
        if not self.text_config.hf_key_mapping:
            self.text_config.hf_key_mapping = dict(_INTERNVL_TEXT_HF_KEY_MAPPING)
        return self

    @classmethod
    def from_hf(
        cls,
        hf_path: str | Path | Mapping[str, Any],
        *,
        source_dir: Path | None = None,
    ) -> "InternVLBaseConfig":
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        vision = raw["vision_config"]
        text = raw["text_config"]
        patch_size = vision.get("patch_size", 14)
        image_size = vision.get("image_size", 448)
        patch_pair = (
            (int(patch_size[0]), int(patch_size[1]))
            if isinstance(patch_size, (list, tuple))
            else (int(patch_size), int(patch_size))
        )
        image_pair = (
            (int(image_size[0]), int(image_size[1]))
            if isinstance(image_size, (list, tuple))
            else (int(image_size), int(image_size))
        )
        vision_config = InternVLVisionConfig(
            num_channels=vision.get("num_channels", 3),
            patch_size=patch_pair,
            image_size=image_pair,
            hidden_size=vision["hidden_size"],
            num_attention_heads=vision["num_attention_heads"],
            intermediate_size=vision["intermediate_size"],
            use_qk_norm=bool(vision.get("use_qk_norm", False)),
            num_hidden_layers=vision["num_hidden_layers"],
            hidden_act=vision.get("hidden_act", "gelu"),
            norm_type=vision.get("norm_type", "layer_norm"),
            layer_norm_eps=vision.get("layer_norm_eps", 1e-6),
            dropout=vision.get("dropout", 0.0),
            drop_path_rate=vision.get("drop_path_rate", 0.0),
            attention_bias=bool(vision.get("attention_bias", True)),
            attention_dropout=vision.get("attention_dropout", 0.0),
            initializer_range=vision.get("initializer_range", 0.02),
            initializer_factor=vision.get("initializer_factor", 0.1),
            layer_scale_init_value=vision.get("layer_scale_init_value", 0.1),
            hidden_dropout_prob=vision.get("hidden_dropout_prob", 0.0),
            projection_dropout=vision.get("projection_dropout", 0.0),
            use_absolute_position_embeddings=bool(vision.get("use_absolute_position_embeddings", True)),
            use_mask_token=bool(vision.get("use_mask_token", False)),
            use_mean_pooling=bool(vision.get("use_mean_pooling", True)),
        )
        text_hidden_size = int(text["hidden_size"])
        projector_config = InternVLProjectorConfig(
            vision_hidden_size=vision["hidden_size"],
            text_hidden_size=text_hidden_size,
            downsample_ratio=float(raw.get("downsample_ratio", 0.5)),
            hidden_act=raw.get("projector_hidden_act", "gelu"),
        )
        is_moe = (
            text.get("model_type") == "qwen3_moe"
            or "num_experts" in text
            or "num_local_experts" in text
            or "n_routed_experts" in text
        )
        text_field_default = cls.model_fields["text_config"].default
        target_text_cls: Any = (
            type(text_field_default)
            if hasattr(text_field_default, "model_dump")
            else (Qwen3MoEConfig if is_moe else Qwen3DenseConfig)
        )
        text_config = cast(
            TransformerConfig,
            target_text_cls.from_hf(text, source_dir=source_dir).model_copy(
                update={"hf_key_mapping": dict(_INTERNVL_TEXT_HF_KEY_MAPPING)}
            ),
        )
        return cls(
            vision_config=vision_config,
            projector_config=projector_config,
            text_config=text_config,
            vision_feature_layer=int(raw.get("vision_feature_layer", -1)),
            downsample_ratio=float(raw.get("downsample_ratio", 0.5)),
            image_token_id=int(raw.get("image_token_id", 151671)),
        )

    @property
    def hf_config(self):
        # TODO(pppppM) Support saving HuggingFace format config
        log_rank0.warning(
            f"{type(self)} does not support conversion to HuggingFace config format. "
            "Only the original HuggingFace config will be retained in the saved HuggingFace format checkpoint. "
            f"If you have changed the default values in {type(self)}, it may cause the config in the saved "
            "HuggingFace format checkpoint to not match the weights."
        )
        return None


class InternVL3P5Dense8BConfig(InternVLBaseConfig):
    vision_config: InternVLVisionConfig = InternVLVisionConfig()
    projector_config: InternVLProjectorConfig = InternVLProjectorConfig()
    text_config: Qwen3Dense8BConfig = Qwen3Dense8BConfig(
        hf_key_mapping=dict(_INTERNVL_TEXT_HF_KEY_MAPPING),
    )


class InternVL3P5MoE30BA3Config(InternVLBaseConfig):
    vision_config: InternVLVisionConfig = InternVLVisionConfig()
    projector_config: InternVLProjectorConfig = InternVLProjectorConfig(text_hidden_size=2049)
    text_config: Qwen3MoE30BA3Config = Qwen3MoE30BA3Config(
        hf_key_mapping=dict(_INTERNVL_TEXT_HF_KEY_MAPPING),
    )


class InternVL3P5Dense1BConfig(InternVLBaseConfig):
    vision_config: InternVLVisionConfig = InternVLVisionConfig()
    projector_config: InternVLProjectorConfig = InternVLProjectorConfig(text_hidden_size=1024)
    text_config: Qwen3Dense0P6BConfig = Qwen3Dense0P6BConfig(
        hf_key_mapping=dict(_INTERNVL_TEXT_HF_KEY_MAPPING),
    )
