# Copyright (c) OpenMMLab. All rights reserved.
"""GLM-5.3-Flash text model on StandardDecoderLayer + HyperConnection + Glm53StackHooks (NoPE)."""

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

import torch
from pydantic import Field, computed_field
from typing_extensions import Self, override

from xtuner.v1.loss import BalancingLossConfig
from xtuner.v1.model_core import MoE, MoEConfig, StackHooks
from xtuner.v1.model_hf import (
    CheckpointIO,
    HFWeightAdapter,
    MTPKeyRule,
    StandardHFWeightAdapter,
    WeightDequantizer,
    bind_hf_checkpoint_io,
)
from xtuner.v1.module.attention.kda import KDAConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.residual import HyperConnection, MHCConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.module_core.decoder_layer import DenseMLPConfig, MoEFFNConfig
from xtuner.v1.module_core.decoder_layer.moe_components import MoEActFnConfig
from xtuner.v1.module_core.decoder_layer.residual_connector import PlainResidual, ResidualConnector
from xtuner.v1.module_core.rms_norm import RMSNormConfig

from .nope_dsa_mla import NoPEDSAMLAConfig


class Glm53StackHooks(StackHooks[None, None]):
    """Expand/collapse the mHC residual streams around the backbone stack."""

    def __init__(self, mhc_cfg: MHCConfig | None) -> None:
        self.hc_mult = mhc_cfg.hc_mult if mhc_cfg is not None else None

    @override
    def before_stack(self, hidden_states: torch.Tensor, seq_ctx: Any) -> tuple[torch.Tensor, None, None]:
        # mHC 开启时主干内部持有 hc_mult 条残差流，进第一层前一次性扩流
        if self.hc_mult is not None:
            hidden_states = (
                hidden_states.unsqueeze(-2)
                .expand(*hidden_states.shape[:-1], self.hc_mult, hidden_states.shape[-1])
                .contiguous()
            )
        return hidden_states, None, None

    @override
    def after_stack(self, hidden_states: torch.Tensor, static_meta: None, carry: None) -> torch.Tensor:
        # after_stack 在 norm 与 MTP 之前执行：按流均值折叠回单流 [B, S, hidden_size]
        if self.hc_mult is not None:
            return hidden_states.mean(dim=-2)
        return hidden_states


class Glm53TextMoE(MoE):
    config: "Glm53TextMoEConfig"
    mtp_decoder_layer_type = "full_attention"
    mtp_require_share_weights = True

    def __init__(
        self,
        config: "Glm53TextMoEConfig",
        *,
        hf_weight_adapter: HFWeightAdapter | None = None,
        weight_dequantizer: WeightDequantizer | None = None,
    ) -> None:
        if hf_weight_adapter is None:
            hf_weight_adapter = StandardHFWeightAdapter(
                prefix="model.language_model.",
                expert_layout="per_expert_split",
                n_routed_experts=config.n_routed_experts,
                tie_word_embeddings=config.tie_word_embeddings,
                literal_rewrites=(
                    (".attn_residual.", ".hc_attn_"),
                    (".ffn_residual.", ".hc_ffn_"),
                    ("router.e_score_correction_bias", "e_score_correction_bias"),
                ),
                mtp_rule=MTPKeyRule("append_after_backbone", num_backbone_layers=config.num_hidden_layers),
                unprefixed_roots=("lm_head.",),
            )
        checkpoint_io = bind_hf_checkpoint_io(self, adapter=hf_weight_adapter, dequantizer=weight_dequantizer)
        super().__init__(config, checkpoint_io=checkpoint_io)

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.hf_weight_adapter, "hf_tensor_to_canonical", None)
        return fn(name, loaded_tensor) if callable(fn) else loaded_tensor

    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
        fn = getattr(self.hf_weight_adapter, "param_to_safetensor", None)
        return fn(safetensor, hf_param_name) if callable(fn) else safetensor

    @override
    def build_rotary_embedding(self, config: "Glm53TextMoEConfig") -> None:
        # 真 NoPE：KDA 与 NoPE-DSA 均不使用旋转位置编码
        return None

    @override
    def _build_stack_hooks(self) -> Glm53StackHooks:
        return Glm53StackHooks(self.config.mhc)

    @override
    def _build_layer_residuals(
        self, config: MoEConfig, layer_idx: int
    ) -> tuple[ResidualConnector | None, ResidualConnector | None]:
        assert isinstance(config, Glm53TextMoEConfig)
        if config.mhc is None or layer_idx >= config.num_hidden_layers:
            return PlainResidual(), PlainResidual()
        return (
            HyperConnection(
                config.hidden_size,
                mhc_cfg=config.mhc,
                norm_eps=config.rms_norm_eps,
                op_cfg=config.op_cfg,
            ),
            HyperConnection(
                config.hidden_size,
                mhc_cfg=config.mhc,
                norm_eps=config.rms_norm_eps,
                op_cfg=config.op_cfg,
            ),
        )


class Glm53TextMoEConfig(MoEConfig):
    model_type: str = "glm5_next_text"
    vocab_size: int = 154880
    max_position_embeddings: int = 1048576
    pad_token_id: int | None = 154820
    eos_token_id: int = 154820
    hf_eos_token_id: int | list[int] = Field(default_factory=lambda: [154820, 154827, 154829])
    num_hidden_layers: int = 45
    first_k_dense_replace: int = 3
    hidden_size: int = 4096
    norm_cfg: RMSNormConfig = Field(
        default_factory=lambda: RMSNormConfig(eps=1e-5, type="default", cast_before_affine=True)
    )
    mlp_cfg: DenseMLPConfig = Field(
        default_factory=lambda: DenseMLPConfig(intermediate_size=12288, hidden_act="silu", swiglu_limit=10.0)
    )
    # Clamped SwiGLU applies to *every* FFN: dense first-k layers and shared experts take it as
    # `swiglu_limit` (separate gate/up projections), the routed experts take it through
    # `moe_act_fn_cfg` (one fused gate_up projection). Both must be set -- HF clamps in
    # `Glm5NextTextMLP` and `Glm5NextTextExperts._apply_gate` alike.
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=2048,
            n_routed_experts=288,
            n_shared_experts=1,
            num_experts_per_tok=8,
            hidden_act="silu",
            hidden_factor=1.0,
            swiglu_limit=10.0,
            router_config=NoAuxRouterConfig(
                n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=2.5
            ),
            moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu", clip_limit=10.0),
            router_projection_block_size=0,
        )
    )

    # NoPE: KDA 本身不用 RoPE，NoPE-DSA 设 qk_rope_head_dim=0；Glm53TextMoE.build_rotary_embedding 返回 None。
    attention: NoPEDSAMLAConfig = NoPEDSAMLAConfig(
        num_attention_heads=64,
        head_dim=256,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=0,
        qk_nope_head_dim=256,
        v_head_dim=256,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        index_kpool=4,
    )
    linear_attention: KDAConfig | None = KDAConfig(num_heads=64, head_dim=128, gate_lower_bound=-5.0)

    tie_word_embeddings: bool = False
    # GLM-5.3 balances its MoE auxiliary-loss-free: `e_score_correction_bias` is updated after
    # every optimizer step (`MoE.update_moe_gate_bias`). HF only adds the aux loss under
    # `output_router_logits=True` (the checkpoint leaves it False) and AutoModel hardcodes
    # `aux_loss_coeff=0.0`, so the base default `BalancingLossConfig()` is overridden here --
    # otherwise SFT silently carries a 1e-3-weighted balancing loss whose softmax-over-logits
    # formula does not even match this sigmoid router. Pass a BalancingLossConfig explicitly
    # to opt back in.
    balancing_loss_cfg: BalancingLossConfig | None = None
    num_nextn_predict_layers: int | None = 1
    mtp_config: MTPConfig | None = MTPConfig(num_layers=1, share_weights=True)

    mhc: MHCConfig | None = MHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20)

    # FP32 compute/persistence 声明在参数所属模块：HyperConnection.fp32_param_names 与
    # `KimiDeltaAttention.fp32_param_names` 由 PrecisionPolicy 自动发现并钉住 FP32。

    @computed_field
    def num_key_value_heads(self) -> int:
        # NoPEDSAMLAConfig (absorbed MLA) has no separate KV-head count, same as GLM-5.2's
        # DSAMLAConfig; base TransformerConfig.num_key_value_heads reads self.attention.
        # num_key_value_heads, which doesn't exist on this attention config.
        return self.attention.num_attention_heads

    # checkpoint text_config.layer_types: "linear_attention" x34 + "deepseek_sparse_attention"
    # x11, pattern [KDA,KDA,KDA,DSA]*11 + KDA. "deepseek_sparse_attention" maps to XTuner's
    # generic "full_attention" bucket (build_layers dispatches on config.attention for it).
    glm53_layer_types: list[Literal["linear_attention", "deepseek_sparse_attention"]] = Field(
        default_factory=lambda: cast(
            list[Literal["linear_attention", "deepseek_sparse_attention"]],
            (["linear_attention"] * 3 + ["deepseek_sparse_attention"]) * 11 + ["linear_attention"],
        )
    )

    @property
    def layers_type(self) -> list[Literal["full_attention", "sliding_attention", "linear_attention"]]:  # type: ignore[override]
        return ["linear_attention" if t == "linear_attention" else "full_attention" for t in self.glm53_layer_types]

    def build(self) -> Glm53TextMoE:
        assert len(self.glm53_layer_types) == self.num_hidden_layers
        return Glm53TextMoE(self)

    def patch_hf_config_for_export(self, raw_cfg: dict[str, Any], report: Any) -> None:
        """Set ``num_nextn_predict_layers`` from the exported MTP layer keys."""
        target = raw_cfg.get("text_config", raw_cfg)
        if not isinstance(target, dict):
            return
        weight_map = getattr(report, "weight_map", {})
        has_draft = any(
            (match := re.search(r"(?:^|\.)layers\.(\d+)\.", key)) is not None
            and int(match.group(1)) >= self.num_hidden_layers
            for key in weight_map
        )
        if has_draft:
            num_layers = (
                self.mtp_config.num_layers if self.mtp_config is not None else (self.num_nextn_predict_layers or 1)
            )
        else:
            num_layers = 0
        target["num_nextn_predict_layers"] = num_layers

    @classmethod
    def from_hf(cls, hf_path: str | Path | Mapping[str, Any], *, source_dir: Path | None = None) -> Self:
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        text = raw.get("text_config", raw)
        if not isinstance(text, Mapping):
            raise ValueError("GLM-5.3 text config must be a JSON object")
        layer_types = cast(list[str], text["layer_types"])
        raw_eos_token_id = text.get("eos_token_id")
        if raw_eos_token_id is None:
            eos_token_id: Any = cast(Any, cls.model_fields["eos_token_id"].default)
            hf_eos_token_id: Any = cast(
                Any, cls.model_fields["hf_eos_token_id"].get_default(call_default_factory=True)
            )
        elif isinstance(raw_eos_token_id, list):
            eos_token_id = raw_eos_token_id[0]
            hf_eos_token_id = raw_eos_token_id
        else:
            eos_token_id = raw_eos_token_id
            hf_eos_token_id = raw_eos_token_id
        swiglu_limit = text.get("swiglu_limit", 10.0)
        linear_attn = text.get("linear_attn_config")
        if isinstance(linear_attn, Mapping):
            linear_num_heads = linear_attn["num_heads"]
            linear_head_dim = linear_attn["head_dim"]
            linear_conv_kernel_dim = linear_attn["short_conv_kernel_size"]
            linear_lower_bound = linear_attn["gate_lower_bound"]
        else:
            linear_num_heads = text.get("linear_num_heads", 64)
            linear_head_dim = text.get("linear_head_dim", 128)
            linear_conv_kernel_dim = text.get("linear_conv_kernel_dim", 4)
            linear_lower_bound = text.get("linear_lower_bound", -5.0)
            if linear_lower_bound is None:
                linear_lower_bound = -5.0
        num_nextn = text.get("num_nextn_predict_layers")
        first_k_dense_replace = text.get("first_k_dense_replace")
        if first_k_dense_replace is None:
            first_k_dense_replace = cls.model_fields["first_k_dense_replace"].default
        return cls(  # type: ignore[call-arg]
            vocab_size=text["vocab_size"],
            max_position_embeddings=text["max_position_embeddings"],
            pad_token_id=text.get("pad_token_id"),
            eos_token_id=cast(Any, eos_token_id),
            hf_eos_token_id=cast(Any, hf_eos_token_id),
            num_hidden_layers=text["num_hidden_layers"],
            first_k_dense_replace=first_k_dense_replace,
            hidden_size=text["hidden_size"],
            intermediate_size=text.get("intermediate_size", 0),
            rms_norm_eps=text["rms_norm_eps"],
            model_type=text.get("model_type", "glm5_next_text"),
            hidden_act=text.get("hidden_act", "silu"),
            swiglu_limit=swiglu_limit,
            moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu", clip_limit=swiglu_limit),
            attention=NoPEDSAMLAConfig(
                num_attention_heads=text["num_attention_heads"],
                head_dim=text["qk_head_dim"],
                kv_lora_rank=text["kv_lora_rank"],
                q_lora_rank=text["q_lora_rank"],
                qk_rope_head_dim=text["qk_rope_head_dim"],
                qk_nope_head_dim=text["qk_nope_head_dim"],
                v_head_dim=text["v_head_dim"],
                qkv_bias=bool(text.get("attention_bias", False)),
                o_bias=bool(text.get("attention_bias", False)),
                dropout=text.get("attention_dropout", 0.0),
                index_topk=text["index_topk"],
                index_head_dim=text["index_head_dim"],
                index_n_heads=text["index_n_heads"],
                index_kpool=text.get("index_kpool", 4),
                index_kpool_always_select_tail=bool(text.get("index_kpool_always_select_tail", True)),
                rms_norm_eps=text["rms_norm_eps"],
            ),
            linear_attention=KDAConfig(
                num_heads=linear_num_heads,
                head_dim=linear_head_dim,
                conv_kernel_size=linear_conv_kernel_dim,
                gate_lower_bound=linear_lower_bound,
                rms_norm_eps=text["rms_norm_eps"],
            ),
            glm53_layer_types=list(layer_types),  # type: ignore[arg-type]
            tie_word_embeddings=bool(text.get("tie_word_embeddings", False)),
            n_routed_experts=text["n_routed_experts"],
            n_shared_experts=text["n_shared_experts"],
            num_experts_per_tok=text["num_experts_per_tok"],
            hidden_factor=1.0,
            moe_intermediate_size=text["moe_intermediate_size"],
            router=NoAuxRouterConfig(
                n_group=text["n_group"],
                topk_group=text["topk_group"],
                scoring_func=text.get("scoring_func") or "sigmoid",
                norm_topk_prob=bool(text["norm_topk_prob"]),
                router_scaling_factor=text["routed_scaling_factor"],
            ),
            mhc=MHCConfig(
                hc_mult=text["hc_mult"],
                hc_eps=text["hc_eps"],
                hc_sinkhorn_iters=text["hc_sinkhorn_iters"],
            ),
            balancing_loss_cfg=None,
            num_nextn_predict_layers=num_nextn,
            mtp_config=MTPConfig(num_layers=num_nextn, share_weights=True) if num_nextn else None,
        )

    @property
    def hf_config(self):
        return None
