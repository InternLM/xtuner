from collections.abc import Mapping
from pathlib import Path
from typing import Any

from xtuner.v1.loss import BalancingLossConfig
from xtuner.v1.model.qwen3_vl import Qwen3VLBaseConfig, Qwen3VLProjectorConfig, Qwen3VLVisionConfig
from xtuner.v1.model_hf import CheckpointIO
from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig

from .text_dense import Qwen3_5_VLTextDense4BConfig, Qwen3_5_VLTextDenseConfig
from .text_moe import Qwen3_5_VLTextMoE35BA3BConfig, Qwen3_5_VLTextMoEConfig
from .text_moe_split import (
    Qwen3_5_VLTextMoE35BA3BSplitConfig,
    Qwen3_5_VLTextMoE397BA17BSplitConfig,
    Qwen3_5_VLTextMoESplitConfig,
)


class Qwen3_5_VisionConfig(Qwen3VLVisionConfig):
    deepstack_visual_indexes: list[int] = []


class Qwen3_5_ProjectorConfig(Qwen3VLProjectorConfig):
    deepstack_visual_indexes: list[int] = []


Qwen3_5TextConfig = Qwen3_5_VLTextDenseConfig | Qwen3_5_VLTextMoEConfig | Qwen3_5_VLTextMoESplitConfig


class Qwen3_5_BaseConfig(Qwen3VLBaseConfig):
    vision_config: Qwen3_5_VisionConfig
    projector_config: Qwen3_5_ProjectorConfig
    text_config: Qwen3_5TextConfig

    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_start_token_id: int = 248053
    vision_end_token_id: int = 248054

    @classmethod
    def from_hf(
        cls,
        hf_path: str | Path | Mapping[str, Any],
        *,
        source_dir: Path | None = None,
    ) -> "Qwen3_5_BaseConfig":
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        model_type = raw.get("model_type")
        if model_type not in ("qwen3_5", "qwen3_5_moe"):
            raise ValueError(f"Expected qwen3_5 or qwen3_5_moe config, got model_type={model_type!r}")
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
        vision_config = Qwen3_5_VisionConfig(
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
            deepstack_visual_indexes=list(vision.get("deepstack_visual_indexes", [])),
            initializer_range=vision.get("initializer_range", 0.02),
        )
        projector_config = Qwen3_5_ProjectorConfig(
            vision_hidden_size=vision["hidden_size"],
            text_hidden_size=hidden_size,
            spatial_merge_size=vision.get("spatial_merge_size", 2),
            deepstack_visual_indexes=[],
        )
        attention_cfg = MHAConfig(
            with_gate=bool(text.get("attn_output_gate", True)),
            num_attention_heads=num_attention_heads,
            num_key_value_heads=int(text["num_key_value_heads"]),
            head_dim=text.get("head_dim") or (hidden_size // num_attention_heads),
            rms_norm_eps=text["rms_norm_eps"],
            qk_norm=True,
            rms_norm_type="zero_centered",
            sliding_window=text.get("sliding_window") if use_sliding_window else None,
        )
        linear_attention_cfg = GatedDeltaNetConfig(
            num_value_heads=int(text["linear_num_value_heads"]),
            num_key_heads=int(text["linear_num_key_heads"]),
            key_head_dim=int(text["linear_key_head_dim"]),
            value_head_dim=int(text["linear_value_head_dim"]),
            conv_kernel_dim=int(text.get("linear_conv_kernel_dim", 4)),
            hidden_act=text.get("hidden_act", "silu"),
            rms_norm_eps=text["rms_norm_eps"],
        )
        shared_kwargs: dict[str, Any] = {
            "vocab_size": text["vocab_size"],
            "max_position_embeddings": text["max_position_embeddings"],
            "pad_token_id": text.get("pad_token_id"),
            "eos_token_id": text["eos_token_id"],
            "num_hidden_layers": text["num_hidden_layers"],
            "hidden_size": hidden_size,
            "rms_norm_eps": text["rms_norm_eps"],
            "hidden_act": text.get("hidden_act", "silu"),
            "attention": attention_cfg,
            "linear_attention": linear_attention_cfg,
            "use_sliding_window": use_sliding_window,
            "tie_word_embeddings": bool(text.get("tie_word_embeddings", raw.get("tie_word_embeddings", False))),
            "rope_parameters_cfg": rope_parameters_cfg,
        }
        text_default = cls.model_fields["text_config"].default
        if hasattr(text_default, "model_dump"):
            text_config_cls: type[Any] = type(text_default)
        elif model_type == "qwen3_5_moe":
            text_config_cls = Qwen3_5_VLTextMoEConfig
        else:
            text_config_cls = Qwen3_5_VLTextDenseConfig
        if model_type == "qwen3_5_moe":
            text_config: Any = text_config_cls(
                **shared_kwargs,
                intermediate_size=int(text.get("intermediate_size") or 0),
                n_routed_experts=int(
                    text.get("num_experts", text.get("num_local_experts", text.get("n_routed_experts")))
                ),
                n_shared_experts=int(
                    text.get("n_shared_experts", 1 if text.get("shared_expert_intermediate_size") else 0)
                ),
                num_experts_per_tok=int(text["num_experts_per_tok"]),
                moe_intermediate_size=int(text["moe_intermediate_size"]),
                router=GreedyRouterConfig(
                    scoring_func="softmax",
                    norm_topk_prob=bool(text.get("norm_topk_prob", True)),
                    router_scaling_factor=1.0,
                ),
                balancing_loss_cfg=BalancingLossConfig(),
            )
        else:
            text_config = text_config_cls(
                **shared_kwargs,
                intermediate_size=int(text["intermediate_size"]),
            )
        return cls(
            vision_config=vision_config,
            projector_config=projector_config,
            text_config=text_config,
            image_token_id=raw.get("image_token_id", 248056),
            video_token_id=raw.get("video_token_id", 248057),
            vision_start_token_id=raw.get("vision_start_token_id", 248053),
            vision_end_token_id=raw.get("vision_end_token_id", 248054),
        )


class Qwen3_5_VLMoE35BA3Config(Qwen3_5_BaseConfig):
    vision_config: Qwen3_5_VisionConfig = Qwen3_5_VisionConfig()
    projector_config: Qwen3_5_ProjectorConfig = Qwen3_5_ProjectorConfig()
    text_config: Qwen3_5_VLTextMoE35BA3BConfig = Qwen3_5_VLTextMoE35BA3BConfig()


class Qwen3_5_VLDense4BConfig(Qwen3_5_BaseConfig):
    vision_config: Qwen3_5_VisionConfig = Qwen3_5_VisionConfig(depth=24, hidden_size=1024, intermediate_size=4096)
    projector_config: Qwen3_5_ProjectorConfig = Qwen3_5_ProjectorConfig(vision_hidden_size=1024, text_hidden_size=2560)
    text_config: Qwen3_5_VLTextDense4BConfig = Qwen3_5_VLTextDense4BConfig()


class Qwen3_5_VLMoE35BA3SplitConfig(Qwen3_5_BaseConfig):
    vision_config: Qwen3_5_VisionConfig = Qwen3_5_VisionConfig()
    projector_config: Qwen3_5_ProjectorConfig = Qwen3_5_ProjectorConfig()
    text_config: Qwen3_5_VLTextMoE35BA3BSplitConfig = Qwen3_5_VLTextMoE35BA3BSplitConfig()


class Qwen3_5TimeSeriesMoE35BA3Config(Qwen3_5_VLMoE35BA3Config):
    time_series_encoder_path: str | None = None
    ts_token_id: int = 248093


class Qwen3_5_VLMoE397BA17SplitConfig(Qwen3_5_BaseConfig):
    vision_config: Qwen3_5_VisionConfig = Qwen3_5_VisionConfig(fully_shard=False)
    projector_config: Qwen3_5_ProjectorConfig = Qwen3_5_ProjectorConfig(text_hidden_size=4096, fully_shard=False)
    text_config: Qwen3_5_VLTextMoE397BA17BSplitConfig = Qwen3_5_VLTextMoE397BA17BSplitConfig()
