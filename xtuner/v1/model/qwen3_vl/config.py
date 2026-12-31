from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from mmengine import is_installed
from pydantic import ConfigDict
from typing_extensions import Self

from xtuner.v1.loss import BalancingLossConfig
from xtuner.v1.model.core import BaseComposeConfig, TransformerConfig, XTunerBaseModelConfig
from xtuner.v1.model.hf import CheckpointIO
from xtuner.v1.model.qwen3 import Qwen3MoE30BA3Config, Qwen3MoE235BA22Config
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.utils import get_device, get_logger, log_rank0

from .text_dense import (
    Qwen3VLTextDense2BConfig,
    Qwen3VLTextDense4BConfig,
    Qwen3VLTextDense8BConfig,
    Qwen3VLTextDenseConfig,
)
from .text_moe import Qwen3VLTextMoE30BA3Config, Qwen3VLTextMoE235BA22Config, Qwen3VLTextMoEConfig


if TYPE_CHECKING:
    from .modeling import Qwen3VLForConditionalGeneration
    from .projector import Qwen3VLProjector
    from .vision import Qwen3VLVisionModel

logger = get_logger()


class Qwen3VLVisionConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(
        title="Base model config for xtuner",
        extra="forbid",
    )
    in_channels: int = 3
    depth: int = 27
    hidden_size: int = 1152
    num_attention_heads: int = 16
    intermediate_size: int = 4304
    hidden_act: str = "gelu_pytorch_tanh"
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    num_position_embeddings: int = 2304
    deepstack_visual_indexes: list[int] = [8, 16, 24]
    initializer_range: float = 0.02
    attn_impl: Literal["flash_attention", "flex_attention", "eager_attention"] = "flash_attention"
    # TODO: `FSDPConfig` should be model-specific; temporarily keep
    # `fully_shard` here until per-submodule FSDP config is supported.
    fully_shard: bool = True

    def model_post_init(self, _):
        if self.attn_impl == "flash_attention" and get_device() == "cuda":
            if not (is_installed("flash-attn") or is_installed("flash-attn-3")):
                log_rank0.warning("flash-attn is not installed, using `flex_attention` instead.")
                self.attn_impl = "flex_attention"
        return self

    def build(self) -> "Qwen3VLVisionModel":
        from .vision import Qwen3VLVisionModel

        return Qwen3VLVisionModel(self)

    @property
    def hf_config(self):
        return None


class Qwen3VLProjectorConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(extra="forbid")
    vision_hidden_size: int = 1152
    text_hidden_size: int = 2048
    spatial_merge_size: int = 2
    deepstack_visual_indexes: list[int] = [8, 16, 24]
    # TODO: `FSDPConfig` should be model-specific; temporarily keep
    # `fully_shard` here until per-submodule FSDP config is supported.
    fully_shard: bool = True

    def build(self) -> "Qwen3VLProjector":
        from .projector import Qwen3VLProjector

        return Qwen3VLProjector(self)

    @property
    def hf_config(self):
        return None


class Qwen3VLBaseConfig(BaseComposeConfig):
    model_config = ConfigDict(
        title="Base model config for xtuner",
        extra="forbid",
    )
    vision_config: Qwen3VLVisionConfig
    projector_config: Qwen3VLProjectorConfig
    text_config: TransformerConfig

    image_token_id: int = 151655
    video_token_id: int = 151656
    vision_start_token_id: int = 151652
    vision_end_token_id: int = 151653
    freeze_vision: bool = False
    freeze_projector: bool = False
    freeze_language: bool = False
    # If true, skip the forward of vit+projector. Only enable when the whole training process is pure text task.
    only_llm_forward: bool = False

    def build(self) -> "Qwen3VLForConditionalGeneration":
        from .modeling import Qwen3VLForConditionalGeneration

        return Qwen3VLForConditionalGeneration(self)

    @classmethod
    def from_hf(
        cls,
        hf_path: str | Path | Mapping[str, Any],
        *,
        source_dir: Path | None = None,
    ) -> Self:
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        model_type = raw.get("model_type")
        if model_type not in ("qwen3_vl", "qwen3_vl_moe"):
            raise ValueError(f"Expected qwen3_vl or qwen3_vl_moe config, got model_type={model_type!r}")
        vision = raw["vision_config"]
        text = raw["text_config"]
        hidden_size = int(text["hidden_size"])
        num_attention_heads = int(text["num_attention_heads"])
        rope_raw = text.get("rope_parameters")
        if not isinstance(rope_raw, Mapping):
            rope_raw = text.get("rope_scaling") or {}
        rope_kwargs: dict[str, Any] = {
            field: rope_raw[field]
            for field in RopeParametersConfig.get_rope_scaling_field_names()
            if field in rope_raw
        }
        rope_kwargs["rope_theta"] = rope_raw.get("rope_theta", text.get("rope_theta", 10000.0))
        rope_kwargs["rope_type"] = (
            "mrope_interleaved"
            if rope_kwargs.get("mrope_section") is not None
            else rope_raw.get("rope_type", rope_raw.get("type", "default"))
        )
        rope_parameters_cfg = RopeParametersConfig(**rope_kwargs)
        use_sliding_window = bool(text.get("use_sliding_window", False))
        attention_cfg = MHAConfig(
            num_attention_heads=num_attention_heads,
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=text.get("head_dim") or (hidden_size // num_attention_heads),
            sliding_window=text.get("sliding_window") if use_sliding_window else None,
            qk_norm=True,
        )
        deepstack_visual_indexes = list(vision.get("deepstack_visual_indexes", []))
        vision_config = Qwen3VLVisionConfig(
            in_channels=vision.get("in_channels", 3),
            depth=vision.get("depth", 27),
            hidden_size=vision["hidden_size"],
            num_attention_heads=vision.get("num_attention_heads", vision.get("num_heads", 16)),
            intermediate_size=vision["intermediate_size"],
            hidden_act=vision.get("hidden_act", "gelu_pytorch_tanh"),
            patch_size=vision.get("patch_size", 16),
            spatial_merge_size=vision.get("spatial_merge_size", 2),
            temporal_patch_size=vision.get("temporal_patch_size", 2),
            num_position_embeddings=vision.get("num_position_embeddings", 2304),
            deepstack_visual_indexes=deepstack_visual_indexes,
            initializer_range=vision.get("initializer_range", 0.02),
        )
        projector_config = Qwen3VLProjectorConfig(
            vision_hidden_size=vision["hidden_size"],
            text_hidden_size=hidden_size,
            spatial_merge_size=vision.get("spatial_merge_size", 2),
            deepstack_visual_indexes=list(deepstack_visual_indexes),
        )
        shared_text_kwargs: dict[str, Any] = {
            "vocab_size": text["vocab_size"],
            "max_position_embeddings": text["max_position_embeddings"],
            "pad_token_id": text.get("pad_token_id"),
            "bos_token_id": text["bos_token_id"],
            "eos_token_id": text["eos_token_id"],
            "num_hidden_layers": text["num_hidden_layers"],
            "hidden_size": hidden_size,
            "intermediate_size": text.get("intermediate_size", 0),
            "rms_norm_eps": text["rms_norm_eps"],
            "rope_parameters_cfg": rope_parameters_cfg,
            "hidden_act": text.get("hidden_act", "silu"),
            "attention": attention_cfg,
            "use_sliding_window": use_sliding_window,
            "tie_word_embeddings": bool(text.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))),
        }
        if text.get("max_window_layers") is not None:
            shared_text_kwargs["max_window_layers"] = text["max_window_layers"]
        text_default = cls.model_fields["text_config"].default
        text_config_cls: Any
        if hasattr(text_default, "model_dump"):
            text_config_cls = type(text_default)
        elif model_type == "qwen3_vl_moe":
            text_config_cls = Qwen3VLTextMoEConfig
        else:
            text_config_cls = Qwen3VLTextDenseConfig
        if model_type == "qwen3_vl_moe":
            text_config: TransformerConfig = text_config_cls(
                **shared_text_kwargs,
                n_routed_experts=int(
                    text.get("num_experts", text.get("num_local_experts", text.get("n_routed_experts")))
                ),
                n_shared_experts=0,
                num_experts_per_tok=int(text["num_experts_per_tok"]),
                moe_intermediate_size=int(text["moe_intermediate_size"]),
                router=GreedyRouterConfig(
                    scoring_func="softmax",
                    norm_topk_prob=bool(text.get("norm_topk_prob", False)),
                    router_scaling_factor=1.0,
                ),
                balancing_loss_cfg=BalancingLossConfig(),
            )
        else:
            text_config = text_config_cls(**shared_text_kwargs)
        return cls(
            vision_config=vision_config,
            projector_config=projector_config,
            text_config=text_config,
            image_token_id=raw.get("image_token_id", 151655),
            video_token_id=raw.get("video_token_id", 151656),
            vision_start_token_id=raw.get("vision_start_token_id", 151652),
            vision_end_token_id=raw.get("vision_end_token_id", 151653),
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


class Qwen3VLMoE30BA3Config(Qwen3VLBaseConfig):
    vision_config: Qwen3VLVisionConfig = Qwen3VLVisionConfig()
    projector_config: Qwen3VLProjectorConfig = Qwen3VLProjectorConfig()
    text_config: Qwen3MoE30BA3Config = Qwen3VLTextMoE30BA3Config(
        max_position_embeddings=262144,
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=5000000.0,
            rope_type="mrope_interleaved",
            mrope_section=[24, 20, 20],
        ),
    )


class Qwen3VLMoE235BA22Config(Qwen3VLBaseConfig):
    vision_config: Qwen3VLVisionConfig = Qwen3VLVisionConfig()
    projector_config: Qwen3VLProjectorConfig = Qwen3VLProjectorConfig(text_hidden_size=4096)
    text_config: Qwen3MoE235BA22Config = Qwen3VLTextMoE235BA22Config(
        max_position_embeddings=262144,
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=5000000.0,
            rope_type="mrope_interleaved",
            mrope_section=[24, 20, 20],
        ),
    )


class Qwen3VLDense2BConfig(Qwen3VLBaseConfig):
    vision_config: Qwen3VLVisionConfig = Qwen3VLVisionConfig(
        depth=24, hidden_size=1024, intermediate_size=4096, deepstack_visual_indexes=[5, 11, 17]
    )
    projector_config: Qwen3VLProjectorConfig = Qwen3VLProjectorConfig(
        vision_hidden_size=1024, text_hidden_size=2048, deepstack_visual_indexes=[5, 11, 17]
    )
    text_config: Qwen3VLTextDense2BConfig = Qwen3VLTextDense2BConfig(
        max_position_embeddings=262144,
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=5000000.0,
            rope_type="mrope_interleaved",
            mrope_section=[24, 20, 20],
        ),
    )


class Qwen3VLDense4BConfig(Qwen3VLBaseConfig):
    vision_config: Qwen3VLVisionConfig = Qwen3VLVisionConfig(
        depth=24, hidden_size=1024, intermediate_size=4096, deepstack_visual_indexes=[5, 11, 17]
    )
    projector_config: Qwen3VLProjectorConfig = Qwen3VLProjectorConfig(
        vision_hidden_size=1024, text_hidden_size=2560, deepstack_visual_indexes=[5, 11, 17]
    )
    text_config: Qwen3VLTextDense4BConfig = Qwen3VLTextDense4BConfig(
        max_position_embeddings=262144,
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=5000000.0,
            rope_type="mrope_interleaved",
            mrope_section=[24, 20, 20],
        ),
    )


class Qwen3VLDense8BConfig(Qwen3VLBaseConfig):
    vision_config: Qwen3VLVisionConfig = Qwen3VLVisionConfig()
    projector_config: Qwen3VLProjectorConfig = Qwen3VLProjectorConfig(text_hidden_size=4096)
    text_config: Qwen3VLTextDense8BConfig = Qwen3VLTextDense8BConfig(
        max_position_embeddings=262144,
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=5000000.0,
            rope_type="mrope_interleaved",
            mrope_section=[24, 20, 20],
        ),
    )
