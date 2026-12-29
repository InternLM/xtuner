from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import torch
from pydantic import Field
from typing_extensions import Self

from xtuner.v1.model_core import Dense, TransformerConfig
from xtuner.v1.model_hf import (
    CheckpointIO,
    HFWeightAdapter,
    StandardHFWeightAdapter,
    WeightDequantizer,
    bind_hf_checkpoint_io,
)
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module_core.decoder_layer import DenseMLPConfig
from xtuner.v1.module_core.rms_norm import RMSNormConfig


if TYPE_CHECKING:
    from transformers.models.qwen3 import Qwen3Config as HFQwen3DenseConfig


__all__ = [
    "Qwen3Dense",
    "Qwen3DenseConfig",
    "Qwen3Dense8BConfig",
    "Qwen3Dense2BConfig",
    "Qwen3Dense4BConfig",
    "Qwen3Dense0P6BConfig",
]


class Qwen3Dense(Dense):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        hf_weight_adapter: HFWeightAdapter | None = None,
        weight_dequantizer: WeightDequantizer | None = None,
    ) -> None:
        if hf_weight_adapter is None:
            hf_weight_adapter = self._default_hf_weight_adapter(config)
        checkpoint_io = bind_hf_checkpoint_io(self, adapter=hf_weight_adapter, dequantizer=weight_dequantizer)
        super().__init__(config, checkpoint_io=checkpoint_io)

    def _default_hf_weight_adapter(self, config: TransformerConfig) -> StandardHFWeightAdapter:
        return StandardHFWeightAdapter(tie_word_embeddings=config.tie_word_embeddings)


class Qwen3DenseConfig(TransformerConfig):
    use_sliding_window: bool = False
    pad_token_id: int | None = None
    bos_token_id: int

    def build(self) -> Qwen3Dense:
        return Qwen3Dense(self)

    @classmethod
    def from_hf(cls, hf_path: str | Path | Mapping[str, Any], *, source_dir: Path | None = None) -> Self:
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        hidden_size = int(raw["hidden_size"])
        num_attention_heads = int(raw["num_attention_heads"])
        rope_parameters_cfg = RopeParametersConfig.from_hf_config(
            SimpleNamespace(
                rope_parameters=raw.get("rope_parameters"),
                rope_scaling=raw.get("rope_scaling"),
                rope_theta=raw.get("rope_theta"),
            )
        )
        use_sliding_window = bool(raw.get("use_sliding_window", False))
        kwargs: dict[str, Any] = {
            "vocab_size": raw["vocab_size"],
            "max_position_embeddings": raw["max_position_embeddings"],
            "pad_token_id": raw.get("pad_token_id"),
            "bos_token_id": raw["bos_token_id"],
            "eos_token_id": raw["eos_token_id"],
            "num_hidden_layers": raw["num_hidden_layers"],
            "hidden_size": hidden_size,
            "intermediate_size": raw["intermediate_size"],
            "rms_norm_eps": raw["rms_norm_eps"],
            "rope_parameters_cfg": rope_parameters_cfg,
            "hidden_act": raw.get("hidden_act", "silu"),
            "attention": MHAConfig(
                num_attention_heads=num_attention_heads,
                num_key_value_heads=cast(Any, raw["num_key_value_heads"]),
                head_dim=raw.get("head_dim") or (hidden_size // num_attention_heads),
                sliding_window=raw.get("sliding_window") if use_sliding_window else None,
                qk_norm=True,
            ),
            "use_sliding_window": use_sliding_window,
            "tie_word_embeddings": bool(raw.get("tie_word_embeddings", False)),
        }
        if raw.get("max_window_layers") is not None:
            kwargs["max_window_layers"] = raw["max_window_layers"]
        return cls(**kwargs)

    @property
    def hf_config(self) -> HFQwen3DenseConfig:
        """Check if the configuration can be saved in HuggingFace format."""
        from transformers.models.qwen3 import Qwen3Config as HFQwen3DenseConfig

        attn: Any = self.attention
        kwargs: dict[str, Any] = {
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "num_hidden_layers": self.num_hidden_layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "rms_norm_eps": self.rms_norm_eps,
            # this breaks old HF compatibility in save_hf
            "rope_parameters": self.rope_parameters,
            "hidden_act": self.hidden_act,
            "num_attention_heads": self.attention.num_attention_heads,
            "num_key_value_heads": attn.num_key_value_heads,
            "head_dim": self.attention.head_dim,
            "sliding_window": attn.sliding_window,
            "use_sliding_window": self.use_sliding_window,
            "tie_word_embeddings": self.tie_word_embeddings,
            "dtype": torch.bfloat16,
        }
        if self.max_window_layers is not None:
            kwargs["max_window_layers"] = self.max_window_layers
        return HFQwen3DenseConfig(**kwargs)


# TODO: Unify the config name style
class Qwen3Dense8BConfig(Qwen3DenseConfig):
    vocab_size: int = 151936
    max_position_embeddings: int = 40960
    eos_token_id: int = 151645
    bos_token_id: int = 151643
    num_hidden_layers: int = 36
    max_window_layers: int = 36
    hidden_size: int = 4096
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=12288, hidden_act="silu"))
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(rope_theta=1000000.0)
    )

    attention: MHAConfig = MHAConfig(
        num_attention_heads=32, num_key_value_heads=8, head_dim=128, qk_norm=True, sliding_window=1024
    )
    tie_word_embeddings: bool = False


class Qwen3Dense2BConfig(Qwen3DenseConfig):
    """Language-tower size used by Qwen3-VL-2B (not a standalone Qwen3-2B HF
    model)."""

    vocab_size: int = 151936
    max_position_embeddings: int = 262144
    eos_token_id: int = 151645
    bos_token_id: int = 151643
    num_hidden_layers: int = 28
    max_window_layers: int = 28
    hidden_size: int = 2048
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=6144, hidden_act="silu"))
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(rope_theta=5000000.0)
    )

    attention: MHAConfig = MHAConfig(
        num_attention_heads=16, num_key_value_heads=8, head_dim=128, qk_norm=True, sliding_window=None
    )
    tie_word_embeddings: bool = True


class Qwen3Dense4BConfig(Qwen3DenseConfig):
    vocab_size: int = 151936
    max_position_embeddings: int = 262144
    eos_token_id: int = 151645
    bos_token_id: int = 151643
    num_hidden_layers: int = 36
    max_window_layers: int = 36
    hidden_size: int = 2560
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=9728, hidden_act="silu"))
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(rope_theta=5000000.0)
    )

    attention: MHAConfig = MHAConfig(
        num_attention_heads=32, num_key_value_heads=8, head_dim=128, qk_norm=True, sliding_window=1024
    )
    tie_word_embeddings: bool = True


class Qwen3Dense0P6BConfig(Qwen3DenseConfig):
    vocab_size: int = 151936
    max_position_embeddings: int = 40960
    eos_token_id: int = 151645
    bos_token_id: int = 151643
    num_hidden_layers: int = 28
    max_window_layers: int = 28
    hidden_size: int = 1024
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=3072, hidden_act="silu"))
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(rope_theta=1000000.0)
    )

    attention: MHAConfig = MHAConfig(
        num_attention_heads=16, num_key_value_heads=8, head_dim=128, qk_norm=True, sliding_window=None
    )
    tie_word_embeddings: bool = False  # 官方的是 False
