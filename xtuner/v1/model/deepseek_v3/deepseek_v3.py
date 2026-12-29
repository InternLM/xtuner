from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import torch
from pydantic import Field
from typing_extensions import Self

from xtuner.v1.loss import BalancingLossConfig, ZLossConfig
from xtuner.v1.model_core import MoE, MoEConfig
from xtuner.v1.model_hf import (
    CheckpointIO,
    HFWeightAdapter,
    MTPKeyRule,
    StandardHFWeightAdapter,
    WeightDequantizer,
    bind_hf_checkpoint_io,
)
from xtuner.v1.module.attention import MLAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.module_core.decoder_layer import DenseMLPConfig, MoEFFNConfig
from xtuner.v1.module_core.rms_norm import RMSNormConfig
from xtuner.v1.utils import get_logger


if TYPE_CHECKING:
    from transformers.models.deepseek_v3 import DeepseekV3Config as HFDeepseekV3Config


__all__ = ["DeepSeekV3", "DeepSeekV3Config"]

logger = get_logger()


class DeepSeekV3(MoE):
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
            literal_rewrites=((".router.e_score_correction_bias", ".e_score_correction_bias"),),
            mtp_rule=(
                MTPKeyRule("append_after_backbone", num_backbone_layers=config.num_hidden_layers)
                if config.mtp_config
                else None
            ),
        )


class DeepSeekV3Config(MoEConfig):
    vocab_size: int = 129280
    max_position_embeddings: int = 163840
    pad_token_id: int | None = None
    eos_token_id: int = 1
    num_hidden_layers: int = 61
    first_k_dense_replace: int = 3
    max_window_layers: int = 61
    hidden_size: int = 7168
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=18432, hidden_act="silu"))
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=2048,
            n_routed_experts=256,
            n_shared_experts=1,
            num_experts_per_tok=8,
            hidden_act="silu",
            hidden_factor=1.0,
            router_config=NoAuxRouterConfig(
                n_group=8,
                topk_group=4,
                scoring_func="sigmoid",
                norm_topk_prob=True,
                router_scaling_factor=2.5,
            ),
        )
    )
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(
            rope_theta=10000.0,
            rope_type="yarn",
            beta_fast=32,
            beta_slow=1,
            factor=40,
            mscale=1.0,
            mscale_all_dim=1.0,
            original_max_position_embeddings=4096,
        )
    )
    attention: MLAConfig = MLAConfig(
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=128,
        head_dim=64,
        num_attention_heads=128,
        qkv_bias=False,
        o_bias=False,
    )
    tie_word_embeddings: bool = False
    balancing_loss_cfg: BalancingLossConfig | None = BalancingLossConfig()
    z_loss_cfg: ZLossConfig | None = None

    def build(self) -> DeepSeekV3:
        return DeepSeekV3(self)

    @classmethod
    def from_hf(cls, hf_path: str | Path | Mapping[str, Any], *, source_dir: Path | None = None) -> Self:
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        default_rope_params = (
            cls.model_fields["rope_parameters_cfg"].get_default(call_default_factory=True).model_dump()
        )
        rope_parameters_cfg = RopeParametersConfig.from_hf_config(
            SimpleNamespace(
                rope_parameters=raw.get("rope_parameters"),
                rope_scaling=raw.get("rope_scaling"),
                rope_theta=raw.get("rope_theta"),
            ),
            default_rope_params,
        )
        kwargs: dict[str, Any] = {
            "vocab_size": raw["vocab_size"],
            "max_position_embeddings": raw["max_position_embeddings"],
            "pad_token_id": raw.get("pad_token_id"),
            "eos_token_id": raw["eos_token_id"],
            "num_hidden_layers": raw["num_hidden_layers"],
            "first_k_dense_replace": raw.get("first_k_dense_replace", 0),
            "max_window_layers": raw["num_hidden_layers"],
            "hidden_size": raw["hidden_size"],
            "intermediate_size": raw["intermediate_size"],
            "rms_norm_eps": raw["rms_norm_eps"],
            "rope_parameters_cfg": rope_parameters_cfg,
            "hidden_act": raw.get("hidden_act", "silu"),
            "attention": MLAConfig(
                kv_lora_rank=raw["kv_lora_rank"],
                q_lora_rank=raw["q_lora_rank"],
                qk_nope_head_dim=raw["qk_nope_head_dim"],
                qk_rope_head_dim=raw["qk_rope_head_dim"],
                v_head_dim=cast(Any, raw["v_head_dim"]),
                head_dim=raw["qk_rope_head_dim"],
                num_attention_heads=raw["num_attention_heads"],
                qkv_bias=bool(raw.get("attention_bias", False)),
                o_bias=bool(raw.get("attention_bias", False)),
            ),
            "tie_word_embeddings": bool(raw.get("tie_word_embeddings", False)),
            "n_routed_experts": raw["n_routed_experts"],
            "n_shared_experts": raw["n_shared_experts"],
            "num_experts_per_tok": raw["num_experts_per_tok"],
            "hidden_factor": 1.0,
            "moe_intermediate_size": raw["moe_intermediate_size"],
            "router": NoAuxRouterConfig(
                n_group=cast(Any, raw.get("n_group", 1)),
                topk_group=cast(Any, raw.get("topk_group", 1)),
                scoring_func=raw.get("scoring_func", "sigmoid"),
                norm_topk_prob=cast(Any, raw.get("norm_topk_prob", True)),
                router_scaling_factor=raw.get("routed_scaling_factor", 1.0),
            ),
            "balancing_loss_cfg": BalancingLossConfig(),
        }
        return cls(**kwargs)

    @property
    def hf_config(self) -> HFDeepseekV3Config:
        """HuggingFace configuration."""
        from transformers.models.deepseek_v3 import DeepseekV3Config as HFDeepseekV3Config

        assert isinstance(self.router, NoAuxRouterConfig), "Only support saving NoAuxRouter to HF DeepSeekV3 format."
        return HFDeepseekV3Config(  # type: ignore[call-arg]
            architectures=["DeepseekV3ForCausalLM"],
            vocab_size=self.vocab_size,
            max_position_embeddings=self.max_position_embeddings,
            eos_token_id=self.eos_token_id,
            pad_token_id=self.pad_token_id,
            num_hidden_layers=self.num_hidden_layers,
            first_k_dense_replace=self.first_k_dense_replace,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            moe_intermediate_size=self.moe_intermediate_size,
            rms_norm_eps=self.rms_norm_eps,
            # this breaks old HF compatibility in save_hf
            rope_parameters=self.rope_parameters,
            hidden_act=self.hidden_act,
            num_attention_heads=self.attention.num_attention_heads,
            kv_lora_rank=self.attention.kv_lora_rank,
            q_lora_rank=self.attention.q_lora_rank,
            qk_nope_head_dim=self.attention.qk_nope_head_dim,
            qk_rope_head_dim=self.attention.qk_rope_head_dim,
            v_head_dim=self.attention.v_head_dim,
            attention_bias=self.attention.qkv_bias or self.attention.o_bias,
            n_routed_experts=self.n_routed_experts,
            n_shared_experts=self.n_shared_experts,
            num_experts_per_tok=self.num_experts_per_tok,
            n_group=self.router.n_group,
            topk_group=self.router.topk_group,
            scoring_func=self.router.scoring_func,
            norm_topk_prob=self.router.norm_topk_prob,
            routed_scaling_factor=self.router.router_scaling_factor,
            tie_word_embeddings=self.tie_word_embeddings,
            dtype=torch.bfloat16,
        )
