from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import torch
from pydantic import Field
from typing_extensions import Self

from transformers.models.qwen3_moe import Qwen3MoeConfig as HFQwen3MoeConfig
from xtuner.v1.loss import BalancingLossConfig, ZLossConfig
from xtuner.v1.model_core import MoE, MoEConfig
from xtuner.v1.model_hf import (
    CheckpointIO,
    HFWeightAdapter,
    StandardHFWeightAdapter,
    WeightDequantizer,
    bind_hf_checkpoint_io,
)
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.module_core.decoder_layer import DenseMLPConfig, MoEFFNConfig
from xtuner.v1.module_core.rms_norm import RMSNormConfig


__all__ = [
    "Qwen3MoE",
    "Qwen3MoEConfig",
    "Qwen3MoE30BA3Config",
    "Qwen3MoE235BA22Config",
    "Qwen3MoEFoPEConfig",
]


class Qwen3MoE(MoE):
    def __init__(
        self,
        config: MoEConfig,
        *,
        hf_weight_adapter: HFWeightAdapter | None = None,
        weight_dequantizer: WeightDequantizer | None = None,
    ) -> None:
        if hf_weight_adapter is None:
            hf_weight_adapter = self._default_hf_weight_adapter(config)
        checkpoint_io = bind_hf_checkpoint_io(self, adapter=hf_weight_adapter, dequantizer=weight_dequantizer)
        super().__init__(config, checkpoint_io=checkpoint_io)

    def _default_hf_weight_adapter(self, config: MoEConfig) -> StandardHFWeightAdapter:
        return StandardHFWeightAdapter(
            expert_layout="per_expert_split",
            n_routed_experts=config.n_routed_experts,
            tie_word_embeddings=config.tie_word_embeddings,
        )

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.hf_weight_adapter, "hf_tensor_to_canonical", None)
        return fn(name, loaded_tensor) if callable(fn) else loaded_tensor

    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
        fn = getattr(self.hf_weight_adapter, "param_to_safetensor", None)
        return fn(safetensor, hf_param_name) if callable(fn) else safetensor


class Qwen3MoEConfig(MoEConfig):
    bos_token_id: int

    def build(self) -> Qwen3MoE:
        return Qwen3MoE(self)

    @classmethod
    def from_hf(cls, hf_path: str | Path | Mapping[str, Any], *, source_dir: Path | None = None) -> Self:
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        return cls._from_raw_config(raw)

    @classmethod
    def _from_raw_config(cls, raw: Mapping[str, Any]) -> Self:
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
            "pad_token_id": raw.get("pad_token_id", None),
            "bos_token_id": raw["bos_token_id"],
            "eos_token_id": raw["eos_token_id"],
            "num_hidden_layers": raw["num_hidden_layers"],
            "hidden_size": hidden_size,
            "intermediate_size": raw["intermediate_size"],
            "rms_norm_eps": raw["rms_norm_eps"],
            "model_type": raw.get("model_type", "qwen3_moe"),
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
            "n_routed_experts": raw.get("num_experts", raw.get("num_local_experts", raw.get("n_routed_experts"))),
            "n_shared_experts": 0,
            "num_experts_per_tok": raw["num_experts_per_tok"],
            "moe_intermediate_size": raw["moe_intermediate_size"],
            "router": GreedyRouterConfig(
                scoring_func="softmax",
                norm_topk_prob=bool(raw.get("norm_topk_prob", False)),
                router_scaling_factor=1.0,
            ),
            "balancing_loss_cfg": BalancingLossConfig(),
        }
        if raw.get("max_window_layers") is not None:
            kwargs["max_window_layers"] = raw["max_window_layers"]
        return cls(**kwargs)

    @property
    def hf_config(self) -> HFQwen3MoeConfig:
        """HuggingFace configuration."""
        assert isinstance(self.router, GreedyRouterConfig), "Only support saving GreedyRouter to HF Qwen3MoE format."
        attn: Any = self.attention
        kwargs: dict[str, Any] = {
            "architectures": ["Qwen3MoeForCausalLM"],
            "vocab_size": self.vocab_size,
            "max_position_embeddings": self.max_position_embeddings,
            "bos_token_id": self.bos_token_id,
            "eos_token_id": self.eos_token_id,
            "pad_token_id": self.pad_token_id,
            "num_hidden_layers": self.num_hidden_layers,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "moe_intermediate_size": self.moe_intermediate_size,
            "rms_norm_eps": self.rms_norm_eps,
            "model_type": self.model_type,
            "rope_parameters": self.rope_parameters,
            "hidden_act": self.hidden_act,
            "num_attention_heads": self.attention.num_attention_heads,
            "num_key_value_heads": attn.num_key_value_heads,
            "head_dim": self.attention.head_dim,
            "sliding_window": attn.sliding_window,
            "use_sliding_window": self.use_sliding_window,
            "tie_word_embeddings": self.tie_word_embeddings,
            "num_experts": self.n_routed_experts,
            "num_experts_per_tok": self.num_experts_per_tok,
            "norm_topk_prob": self.router.norm_topk_prob,
            "torch_dtype": torch.bfloat16,
        }
        if self.max_window_layers is not None:
            kwargs["max_window_layers"] = self.max_window_layers
        return HFQwen3MoeConfig(**kwargs)


class Qwen3MoE30BA3Config(Qwen3MoEConfig):
    vocab_size: int = 151936
    max_position_embeddings: int = 40960
    # Qwen3 Model(dense and moe)'s pad_token_id is not set, so we need to set it to None.
    # If this pad_token_id is not set, the embedding module will not act specially for pad token.
    # Note: Qwen3 Model's pad_token_id may be different from Qwen tokenizer's pad_token_id.
    pad_token_id: int | None = None
    eos_token_id: int = 151645
    bos_token_id: int = 151643
    num_hidden_layers: int = 48
    max_window_layers: int = 48
    hidden_size: int = 2048
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=6144, hidden_act="silu"))
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=768,
            n_routed_experts=128,
            n_shared_experts=0,
            num_experts_per_tok=8,
            hidden_act="silu",
            hidden_factor=1.0,
            router_config=GreedyRouterConfig(
                scoring_func="softmax",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
            ),
        )
    )
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(rope_theta=1000000.0)
    )
    attention: MHAConfig = MHAConfig(
        num_attention_heads=32, num_key_value_heads=4, head_dim=128, qk_norm=True, sliding_window=1024
    )
    tie_word_embeddings: bool = False
    first_k_dense_replace: int = 0
    balancing_loss_cfg: BalancingLossConfig | None = BalancingLossConfig()
    z_loss_cfg: ZLossConfig | None = None


class Qwen3MoE235BA22Config(Qwen3MoEConfig):
    vocab_size: int = 151936
    max_position_embeddings: int = 40960
    pad_token_id: int | None = None
    eos_token_id: int = 151645
    bos_token_id: int = 151643
    num_hidden_layers: int = 94
    max_window_layers: int = 94
    hidden_size: int = 4096
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=12288, hidden_act="silu"))
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=1536,
            n_routed_experts=128,
            n_shared_experts=0,
            num_experts_per_tok=8,
            hidden_act="silu",
            hidden_factor=1.0,
            router_config=GreedyRouterConfig(
                scoring_func="softmax",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
            ),
        )
    )
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(rope_theta=1000000.0)
    )
    attention: MHAConfig = MHAConfig(
        num_attention_heads=64, num_key_value_heads=4, head_dim=128, qk_norm=True, sliding_window=1024
    )
    tie_word_embeddings: bool = False
    first_k_dense_replace: int = 0
    balancing_loss_cfg: BalancingLossConfig | None = BalancingLossConfig()
    z_loss_cfg: ZLossConfig | None = None


class Qwen3MoEFoPEConfig(Qwen3MoEConfig):
    @classmethod
    def from_hf(cls, hf_path: str | Path | Mapping[str, Any], *, source_dir: Path | None = None) -> Self:
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        if raw.get("model_type") != "qwen3_moe_fope":
            raise ValueError(f"Expected qwen3_moe_fope config, got model_type={raw.get('model_type')!r}")
        return cls._from_raw_config(raw)

    @property
    def hf_config(self) -> Any:
        return None
