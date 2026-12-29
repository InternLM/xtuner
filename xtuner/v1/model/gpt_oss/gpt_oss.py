from collections.abc import Mapping
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import torch
import torch.nn as nn
from pydantic import Field, computed_field
from typing_extensions import Self, override

from transformers.models.gpt_oss import GptOssConfig as HFGptOssConfig
from xtuner.v1.loss import BalancingLossConfig
from xtuner.v1.model_core import MoE, MoEConfig
from xtuner.v1.model_hf import (
    CheckpointIO,
    HFWeightAdapter,
    WeightDequantizer,
    bind_hf_checkpoint_io,
)
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.module_core import MoEActFnConfig
from xtuner.v1.module_core.decoder_layer import DenseMLPConfig, MoEFFNConfig
from xtuner.v1.module_core.rms_norm import RMSNormConfig
from xtuner.v1.utils import get_device

from .ops import GPT_OSS_FLASH_SINK_ATTN
from .weight_adapter import GptOssWeightAdapter


__all__ = [
    "GptOss",
    "GptOssConfig",
    "GptOss21BA3P6Config",
    "GptOss117BA5P8Config",
]


class GptOss(MoE):
    def __init__(
        self,
        config: "GptOssConfig",
        *,
        hf_weight_adapter: HFWeightAdapter | None = None,
        weight_dequantizer: WeightDequantizer | None = None,
    ) -> None:
        if hf_weight_adapter is None:
            hf_weight_adapter = self._default_hf_weight_adapter(config)
        checkpoint_io = bind_hf_checkpoint_io(self, adapter=hf_weight_adapter, dequantizer=weight_dequantizer)
        super().__init__(config, checkpoint_io=checkpoint_io)

    def _default_hf_weight_adapter(self, config: MoEConfig) -> GptOssWeightAdapter:
        return GptOssWeightAdapter(
            n_routed_experts=config.n_routed_experts,
            tie_word_embeddings=config.tie_word_embeddings,
        )

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        fn = getattr(self.hf_weight_adapter, "hf_tensor_to_canonical", None)
        return fn(name, loaded_tensor) if callable(fn) else loaded_tensor

    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
        fn = getattr(self.hf_weight_adapter, "param_to_safetensor", None)
        return fn(safetensor, hf_param_name) if callable(fn) else safetensor

    @override
    @torch.no_grad()
    def init_weights(self) -> None:
        from xtuner.v1.utils import default_init_weights
        from xtuner.v1.utils.init_weight import init_params

        # default_init_weights 只认领 weight/bias，self_attn.sinks 在此按 HF 正态分布补齐并纳入已初始化集合
        initialized = default_init_weights(self)
        for name, module in self.named_modules():
            sinks = getattr(module, "sinks", None)
            if isinstance(sinks, nn.Parameter):
                init_params(sinks, partial(torch.nn.init.normal_, mean=0.0, std=0.02))
                initialized.add(self._clean_param_name(f"{name}.sinks"))
        missing = {self._clean_param_name(name) for name, _ in self.named_parameters()} - initialized
        if missing:
            raise RuntimeError(f"{missing} is not initialized")

    @override
    def _build_layer_attention(self, config: MoEConfig, layer_idx: int, layer_type: str) -> nn.Module:
        assert isinstance(config, GptOssConfig)
        attention_cfg = config.attention
        assert isinstance(attention_cfg, MHAConfig)
        has_explicit_attn_op_cfg = config.op_cfg is not None and config.op_cfg.attn_for(layer_type) is not None
        attn_op_override = (
            GPT_OSS_FLASH_SINK_ATTN
            if not has_explicit_attn_op_cfg
            and attention_cfg.with_sink
            and attention_cfg.attn_impl in ("flash_attention", "auto")
            and get_device() == "cuda"
            else None
        )
        return attention_cfg.build(
            hidden_size=config.hidden_size,
            layer_type=cast(Any, layer_type),
            layer_idx=layer_idx,
            rope_scaling_cfg=config.rope_scaling_cfg,
            generate_config=config.generate_config,
            float8_cfg=config.float8_cfg,
            op_cfg=config.op_cfg,
            attn_op_override=attn_op_override,
        )


class GptOssConfig(MoEConfig):
    attention: MHAConfig
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=0, hidden_act="silu"))
    # HF GPT-OSS computes router logits in the model dtype (BF16); keep production parity.
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=0,
            n_routed_experts=0,
            n_shared_experts=0,
            router_compute_dtype="native",
            gate_bias=True,
            moe_bias=True,
            moe_act_fn_cfg=MoEActFnConfig(act_type="clipped_swiglu", clip_alpha=1.702, clip_limit=7),
        )
    )
    tie_word_embeddings: bool = False
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(
            rope_theta=150000.0,
            rope_type="yarn",
            beta_fast=32.0,
            beta_slow=1.0,
            factor=32.0,
            original_max_position_embeddings=4096,
            truncate=False,
        )
    )

    @computed_field
    def layers_type(self) -> list[Literal["full_attention", "sliding_attention", "linear_attention"]]:
        return ["sliding_attention" if bool((i + 1) % 2) else "full_attention" for i in range(self.num_hidden_layers)]

    def build(self) -> GptOss:
        return GptOss(self)

    @classmethod
    def from_hf(cls, hf_path: str | Path | Mapping[str, Any], *, source_dir: Path | None = None) -> Self:
        raw, _ = CheckpointIO.load_raw_hf_config_with_dir(hf_path)
        rope_raw = raw.get("rope_parameters")
        if not isinstance(rope_raw, dict):
            rope_scaling = raw.get("rope_scaling")
            rope_raw = dict(rope_scaling) if isinstance(rope_scaling, dict) else {}
            if "rope_type" not in rope_raw and "type" in rope_raw:
                rope_raw["rope_type"] = rope_raw["type"]
            if raw.get("rope_theta") is not None:
                rope_raw.setdefault("rope_theta", raw["rope_theta"])
        rope_parameters_cfg = RopeParametersConfig.from_hf_config(
            SimpleNamespace(rope_parameters=rope_raw, rope_scaling=None, rope_theta=raw.get("rope_theta"))
        )
        config = cls(  # type: ignore[call-arg]
            vocab_size=raw["vocab_size"],
            max_position_embeddings=raw["max_position_embeddings"],
            pad_token_id=raw.get("pad_token_id"),
            eos_token_id=cast(Any, raw["eos_token_id"]),
            num_hidden_layers=raw["num_hidden_layers"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            moe_intermediate_size=raw["intermediate_size"],
            rms_norm_eps=raw["rms_norm_eps"],
            rope_parameters_cfg=cast(RopeParametersConfig, rope_parameters_cfg),
            hidden_act=raw.get("hidden_act", "silu"),
            attention=MHAConfig(
                num_attention_heads=raw["num_attention_heads"],
                num_key_value_heads=raw["num_key_value_heads"],
                head_dim=raw["head_dim"],
                rms_norm_eps=raw["rms_norm_eps"],
                sliding_window=raw.get("sliding_window", 128),
                with_sink=True,
                qkv_bias=True,
                o_bias=True,
            ),
            n_routed_experts=raw["num_local_experts"],
            num_experts_per_tok=raw["num_experts_per_tok"],
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", False)),
            router=GreedyRouterConfig(
                scoring_func="softmax",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
            ),
        )
        return config

    @property
    def hf_config(self) -> HFGptOssConfig:
        assert isinstance(self.router, GreedyRouterConfig), "Only support saving GreedyRouter to HF GptOss format."

        return HFGptOssConfig(  # type: ignore[call-arg]
            architectures=["GptOssForCausalLM"],
            layer_types=cast(Any, self.layers_type),
            vocab_size=self.vocab_size,
            max_position_embeddings=self.max_position_embeddings,
            pad_token_id=self.pad_token_id,
            eos_token_id=self.eos_token_id,
            num_hidden_layers=self.num_hidden_layers,
            hidden_size=self.hidden_size,
            intermediate_size=self.intermediate_size,
            rms_norm_eps=self.rms_norm_eps,
            # this breaks old HF compatibility in save_hf
            rope_parameters=self.rope_parameters,
            hidden_act=self.hidden_act,
            num_attention_heads=self.attention.num_attention_heads,
            num_key_value_heads=self.attention.num_key_value_heads,
            head_dim=self.attention.head_dim,
            sliding_window=self.attention.sliding_window,
            tie_word_embeddings=self.tie_word_embeddings,
            num_local_experts=self.n_routed_experts,
            num_experts_per_tok=self.num_experts_per_tok,
            norm_topk_prob=self.router.norm_topk_prob,
            qkv_bias=True,
            o_bias=True,
            dtype=torch.bfloat16,
            swiglu_limit=self.moe_act_fn_cfg.clip_limit,
        )


class GptOss21BA3P6Config(GptOssConfig):
    vocab_size: int = 201088
    max_position_embeddings: int = 131072
    pad_token_id: int = 199999
    eos_token_id: int = 200002
    num_hidden_layers: int = 24
    hidden_size: int = 2880
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-5, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=2880, hidden_act="silu"))
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=2880,
            n_routed_experts=32,
            num_experts_per_tok=4,
            hidden_act="silu",
            hidden_factor=1.0,
            router_config=GreedyRouterConfig(
                scoring_func="softmax",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
            ),
            router_compute_dtype="native",
            gate_bias=True,
            moe_bias=True,
            moe_act_fn_cfg=MoEActFnConfig(act_type="clipped_swiglu", clip_alpha=1.702, clip_limit=7),
        )
    )
    attention: MHAConfig = MHAConfig(
        with_sink=True,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=64,
        sliding_window=128,
        qkv_bias=True,
        o_bias=True,
        rms_norm_eps=1e-5,
    )
    balancing_loss_cfg: BalancingLossConfig | None = BalancingLossConfig()


class GptOss117BA5P8Config(GptOssConfig):
    vocab_size: int = 201088
    max_position_embeddings: int = 131072
    pad_token_id: int = 199999
    eos_token_id: int = 200002
    num_hidden_layers: int = 36
    hidden_size: int = 2880
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-5, type="default"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=2880, hidden_act="silu"))
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=2880,
            n_routed_experts=128,
            num_experts_per_tok=4,
            hidden_act="silu",
            hidden_factor=1.0,
            router_config=GreedyRouterConfig(
                scoring_func="softmax",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
            ),
            router_compute_dtype="native",
            gate_bias=True,
            moe_bias=True,
            moe_act_fn_cfg=MoEActFnConfig(act_type="clipped_swiglu", clip_alpha=1.702, clip_limit=7),
        )
    )
    attention: MHAConfig = MHAConfig(
        with_sink=True,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=64,
        sliding_window=128,
        qkv_bias=True,
        o_bias=True,
        rms_norm_eps=1e-5,
    )
    balancing_loss_cfg: BalancingLossConfig | None = BalancingLossConfig()
