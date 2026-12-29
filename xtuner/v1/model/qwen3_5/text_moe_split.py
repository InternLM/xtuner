from typing import Any, Literal, cast

from pydantic import Field, computed_field

from xtuner.v1.model_core import MoE, MoEConfig
from xtuner.v1.model_core.moe import BalancingLossConfig, ZLossConfig
from xtuner.v1.model_hf import MTPKeyRule, StandardHFWeightAdapter, WeightDequantizer, bind_hf_checkpoint_io
from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.module_core.decoder_layer import DenseMLPConfig, MoEFFNConfig
from xtuner.v1.module_core.rms_norm import RMSNormConfig

from .text_dense import make_qwen3_5_layer_rewrite


# Qwen3.5 series's hf model save experts with fused format. XTuner defines a split style model and model config
# to speedup the saving and loading progress.
# You can sue `xtuner/tools/model_converters/split_qwen3_5_moe_fused_experts.py` to convert the official weight
# to split format.
class Qwen3_5_VLTextMoESplit(MoE):
    mtp_decoder_layer_type: Literal["full_attention", "sliding_attention", "linear_attention"] | None = (
        "full_attention"
    )

    def __init__(
        self,
        config: MoEConfig,
        *,
        hf_weight_adapter: Any = None,
        weight_dequantizer: WeightDequantizer | None = None,
    ) -> None:
        if hf_weight_adapter is None:
            hf_weight_adapter = self._default_hf_weight_adapter(config)
        checkpoint_io = bind_hf_checkpoint_io(self, adapter=hf_weight_adapter, dequantizer=weight_dequantizer)
        super().__init__(config, checkpoint_io=checkpoint_io)

    def _default_hf_weight_adapter(self, config: MoEConfig) -> StandardHFWeightAdapter:
        return StandardHFWeightAdapter(
            prefix="model.language_model.",
            expert_layout="per_expert_split",
            expert_bias_layout="stacked_gate_up_down",
            n_routed_experts=config.n_routed_experts,
            tie_word_embeddings=config.tie_word_embeddings,
            literal_rewrites=((".mlp.shared_experts.", ".mlp.shared_expert."),),
            per_layer_rewrites=make_qwen3_5_layer_rewrite(cast(list[str], config.layers_type)),
            mtp_rule=MTPKeyRule(
                mode="mtp_prefix",
                mtp_n_routed_experts=config.n_routed_experts,
                mtp_expert_layout="per_expert_split",
            ),
        )


class Qwen3_5_VLTextMoESplitConfig(MoEConfig):
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="zero_centered"))
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=0,
            n_routed_experts=0,
            with_shared_expert_gate=True,
            router_compute_dtype="native",
        )
    )

    @computed_field
    def layers_type(self) -> list[Literal["full_attention", "linear_attention"]]:  # type: ignore[override]
        return ["linear_attention" if bool((i + 1) % 4) else "full_attention" for i in range(self.num_hidden_layers)]

    def build(self) -> Qwen3_5_VLTextMoESplit:
        return Qwen3_5_VLTextMoESplit(self)


class Qwen3_5_VLTextMoE35BA3BSplitConfig(Qwen3_5_VLTextMoESplitConfig):
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    pad_token_id: int | None = None
    eos_token_id: int = 248044
    num_hidden_layers: int = 40
    max_window_layers: int = 40
    hidden_size: int = 2048
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="zero_centered"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=0, hidden_act="silu"))
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=512,
            n_routed_experts=256,
            n_shared_experts=1,
            num_experts_per_tok=8,
            hidden_act="silu",
            hidden_factor=1.0,
            with_shared_expert_gate=True,
            router_compute_dtype="native",
            router_config=GreedyRouterConfig(
                scoring_func="softmax",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
            ),
        )
    )
    attention: MHAConfig = MHAConfig(
        with_gate=True,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        qk_norm=True,
        rms_norm_eps=1e-6,
        rms_norm_type="zero_centered",
        sliding_window=1024,
    )
    linear_attention: GatedDeltaNetConfig = GatedDeltaNetConfig(
        num_value_heads=32,
        num_key_heads=16,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )
    tie_word_embeddings: bool = False
    first_k_dense_replace: int = 0
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(
            rope_theta=10000000.0,
            rope_type="mrope_interleaved",
            mrope_section=[11, 11, 10],
            partial_rotary_factor=0.25,
        )
    )
    balancing_loss_cfg: BalancingLossConfig | None = BalancingLossConfig()
    z_loss_cfg: ZLossConfig | None = None


class Qwen3_5_VLTextMoE397BA17BSplitConfig(Qwen3_5_VLTextMoESplitConfig):
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    # Qwen3 Model(dense and moe)'s pad_token_id is not set, so we need to set it to None.
    # If this pad_token_id is not set, the embedding module will not act specially for pad token.
    # Note: Qwen3 Model's pad_token_id may be different from Qwen tokenizer's pad_token_id.
    pad_token_id: int | None = None
    eos_token_id: int = 248044
    num_hidden_layers: int = 60
    max_window_layers: int = 60
    hidden_size: int = 4096
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="zero_centered"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=0, hidden_act="silu"))
    moe_ffn_cfg: MoEFFNConfig = Field(
        default_factory=lambda: MoEFFNConfig(
            moe_intermediate_size=1024,
            n_routed_experts=512,
            n_shared_experts=1,
            num_experts_per_tok=10,
            hidden_act="silu",
            hidden_factor=1.0,
            with_shared_expert_gate=True,
            router_compute_dtype="native",
            router_config=GreedyRouterConfig(
                scoring_func="softmax",
                norm_topk_prob=True,
                router_scaling_factor=1.0,
            ),
        )
    )
    attention: MHAConfig = MHAConfig(
        with_gate=True,
        num_attention_heads=32,
        num_key_value_heads=2,
        head_dim=256,
        qk_norm=True,
        rms_norm_eps=1e-6,
        rms_norm_type="zero_centered",
        sliding_window=1024,
    )
    linear_attention: GatedDeltaNetConfig = GatedDeltaNetConfig(
        num_value_heads=64,
        num_key_heads=16,
        key_head_dim=128,
        value_head_dim=128,
        conv_kernel_dim=4,
        hidden_act="silu",
        rms_norm_eps=1e-6,
    )
    tie_word_embeddings: bool = False
    first_k_dense_replace: int = 0
    rope_parameters_cfg: RopeParametersConfig = RopeParametersConfig(
        rope_type="mrope_interleaved",
        mrope_section=[11, 11, 10],
        partial_rotary_factor=0.25,
        rope_theta=10000000,
    )
    balancing_loss_cfg: BalancingLossConfig | None = BalancingLossConfig()
    z_loss_cfg: ZLossConfig | None = None
