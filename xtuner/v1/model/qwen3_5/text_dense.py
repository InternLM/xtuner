from typing import Callable, Literal, cast

from pydantic import Field, computed_field
from typing_extensions import override

from xtuner.v1.model.qwen3_vl import Qwen3VLTextDense
from xtuner.v1.model_core import TransformerConfig
from xtuner.v1.model_hf import MTPKeyRule, StandardHFWeightAdapter
from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module_core.decoder_layer import DenseMLPConfig, DraftHeadConfig
from xtuner.v1.module_core.rms_norm import RMSNormConfig


def make_qwen3_5_layer_rewrite(layers_type: list[str]) -> Callable[[int, str], str]:
    def _rewrite(layer_idx: int, key: str) -> str:
        if layer_idx < len(layers_type) and layers_type[layer_idx] == "linear_attention":
            return key.replace(".self_attn.", ".linear_attn.")
        return key

    return _rewrite


class Qwen3_5_VLTextDense(Qwen3VLTextDense):
    mtp_decoder_layer_type: Literal["full_attention", "sliding_attention", "linear_attention"] | None = (
        "full_attention"
    )

    def _default_hf_weight_adapter(self, config: TransformerConfig) -> StandardHFWeightAdapter:
        return StandardHFWeightAdapter(
            tie_word_embeddings=config.tie_word_embeddings,
            per_layer_rewrites=make_qwen3_5_layer_rewrite(cast(list[str], config.layers_type)),
            mtp_rule=MTPKeyRule(mode="mtp_prefix"),
        )


class Qwen3_5_VLTextDenseConfig(TransformerConfig):
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="zero_centered"))
    # The dense text tower emits the standalone ``model.<...>`` layout; this remaps it
    # to the VLM's ``model.language_model.<...>`` namespace on both load and save.
    hf_key_mapping: dict[str, str] | None = {r"^model\.": "model.language_model."}

    @computed_field
    def layers_type(self) -> list[Literal["full_attention", "linear_attention"]]:  # type: ignore[override]
        # ``full_attention_interval`` == 4: every 4th layer (idx 3, 7, ...) is full
        # attention, the rest are linear (GatedDeltaNet).
        return ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(self.num_hidden_layers)]

    @override
    def validate_mtp_config(self, mtp_config: DraftHeadConfig) -> None:
        if not bool(getattr(mtp_config, "share_weights", False)) and int(getattr(mtp_config, "num_layers", 0)) > 1:
            raise ValueError("MTP layout requires a single physical MTP layer")

    def build(self) -> Qwen3_5_VLTextDense:
        return Qwen3_5_VLTextDense(self)


class Qwen3_5_VLTextDense4BConfig(Qwen3_5_VLTextDenseConfig):
    vocab_size: int = 248320
    max_position_embeddings: int = 262144
    pad_token_id: int | None = None
    eos_token_id: int = 248044
    num_hidden_layers: int = 32
    hidden_size: int = 2560
    norm_cfg: RMSNormConfig = Field(default_factory=lambda: RMSNormConfig(eps=1e-6, type="zero_centered"))
    mlp_cfg: DenseMLPConfig = Field(default_factory=lambda: DenseMLPConfig(intermediate_size=9216, hidden_act="silu"))
    tie_word_embeddings: bool = True
    attention: MHAConfig = MHAConfig(
        with_gate=True,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=256,
        qk_norm=True,
        rms_norm_eps=1e-6,
        rms_norm_type="zero_centered",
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
    rope_parameters_cfg: RopeParametersConfig = Field(
        default_factory=lambda: RopeParametersConfig(
            rope_theta=10000000.0,
            rope_type="mrope_interleaved",
            mrope_section=[11, 11, 10],
            partial_rotary_factor=0.25,
        )
    )
