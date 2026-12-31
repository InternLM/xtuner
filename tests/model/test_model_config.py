"""模型配置导出与 Split 文本适配器行为测试。

TestMaxWindowLayersNoneSave
    test_max_window_layers_none_save_hf  默认 max_window_layers=None 的 Qwen2/Qwen3 Dense/MoE 可正常 save_hf
TestQwen35SplitPrefix
    test_split_text_config_uses_single_language_prefix  Qwen3.5 Split 文本适配器仅带单层 model.language_model. 前缀
TestPresetNestedConfigDefaults
    test_preset_subclasses_use_nested_component_defaults_and_fold_flat_overrides  预置子类使用嵌套组件默认并兼容旧平铺覆盖
    test_glm53_text_config_builds_cast_before_affine_norms  GLM-5.3 model.norm 与 decoder 层 norm 均启用 cast_before_affine
"""

import json
import tempfile
from pathlib import Path
from typing import cast

import pytest
import torch

from xtuner.v1.loss.ce_loss import CELossConfig
from xtuner.v1.model.hf.checkpoint_io import CheckpointIO
from xtuner.v1.model.qwen2 import Qwen2DenseConfig
from xtuner.v1.model.qwen3 import Qwen3DenseConfig, Qwen3MoE30BA3Config, Qwen3MoEConfig
from xtuner.v1.model.qwen3_5.config import Qwen3_5_VLMoE35BA3SplitConfig, Qwen3_5_VLMoE397BA17SplitConfig
from xtuner.v1.model.qwen3_5.text_moe_split import Qwen3_5_VLTextMoESplitConfig
from xtuner.v1.module.attention import GatedDeltaNetConfig, MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig


def test_hf_config_has_torch_dtype():
    # 为了兼容lmdeploy等推理引擎, hf_config导出必须有dtype字段
    cfg = Qwen3MoE30BA3Config()
    with tempfile.TemporaryDirectory() as tmpdir:
        cfg.save_hf(tmpdir)
        hf_path = Path(tmpdir)
        hf_dict = json.load(open(hf_path / "config.json"))
        assert hf_dict["dtype"] == "bfloat16"


def _qwen2_dense_config() -> Qwen2DenseConfig:
    return Qwen2DenseConfig(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=8, qk_norm=False, qkv_bias=True),
        compile_cfg=False,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _qwen3_dense_config() -> Qwen3DenseConfig:
    return Qwen3DenseConfig(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=8, qk_norm=True),
        compile_cfg=False,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _qwen3_moe_config() -> Qwen3MoEConfig:
    return Qwen3MoEConfig(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        n_routed_experts=4,
        n_shared_experts=0,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(num_attention_heads=4, num_key_value_heads=2, head_dim=8, qk_norm=True),
        router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        compile_cfg=False,
        dispatcher=None,
        ep_size=1,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


def _qwen3_5_split_text_config() -> Qwen3_5_VLTextMoESplitConfig:
    return Qwen3_5_VLTextMoESplitConfig(
        vocab_size=64,
        max_position_embeddings=128,
        eos_token_id=2,
        num_hidden_layers=4,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        attention=MHAConfig(with_gate=True, num_attention_heads=4, num_key_value_heads=2, head_dim=16, qk_norm=True),
        linear_attention=GatedDeltaNetConfig(
            num_value_heads=4,
            num_key_heads=4,
            key_head_dim=16,
            value_head_dim=16,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        ),
        router=GreedyRouterConfig(scoring_func="softmax", norm_topk_prob=True, router_scaling_factor=1.0),
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=10000000.0, rope_type="mrope_interleaved", mrope_section=[2, 2, 2], partial_rotary_factor=0.5
        ),
        compile_cfg=False,
        dispatcher=None,
        ep_size=1,
        lm_loss_cfg=CELossConfig(mode="eager"),
    )


class TestMaxWindowLayersNoneSave:
    """默认 max_window_layers=None 的配置导出行为。"""

    @pytest.mark.parametrize(
        ("config_factory", "architecture"),
        [
            pytest.param(_qwen2_dense_config, "Qwen2ForCausalLM", id="qwen2-dense"),
            pytest.param(_qwen3_dense_config, "Qwen3ForCausalLM", id="qwen3-dense"),
            pytest.param(_qwen3_moe_config, "Qwen3MoeForCausalLM", id="qwen3-moe"),
        ],
    )
    def test_max_window_layers_none_save_hf(self, tmp_path: Path, config_factory, architecture: str) -> None:
        # 默认 max_window_layers=None 时构建并保存 HF 配置不触发 TypeError，且导出配置可经 from_hf 往返
        config = config_factory()
        assert config.max_window_layers is None

        config.build().save_hf(tmp_path)

        hf_dict = json.loads((tmp_path / "config.json").read_text())
        assert hf_dict["architectures"] == [architecture]
        round_tripped = type(config).from_hf(tmp_path)
        assert round_tripped.vocab_size == config.vocab_size
        assert round_tripped.num_hidden_layers == config.num_hidden_layers
        assert round_tripped.hidden_size == config.hidden_size
        assert round_tripped.max_window_layers == hf_dict.get("max_window_layers")


class TestQwen35SplitPrefix:
    """Qwen3.5 Split 文本塔的 HF 键前缀契约。"""

    def test_split_text_config_uses_single_language_prefix(self) -> None:
        # Split 文本适配器自带 model.language_model. 前缀且无双层前缀，组合配置不再用 hf_key_mapping 二次加前缀
        config = _qwen3_5_split_text_config()
        with torch.device("meta"):
            model = config.build()
        cio = cast(CheckpointIO, model.checkpoint_io)
        assert cio is not None
        keys = {key for spec in cio.load_spec_mapping.values() for key in spec.global_hf_keys}

        assert "model.language_model.layers.0.mlp.experts.0.gate_proj.weight" in keys
        assert "model.language_model.norm.weight" in keys
        assert "model.language_model.embed_tokens.weight" in keys
        assert "lm_head.weight" in keys
        assert not any("language_model.language_model." in key for key in keys)
        assert not any(key.startswith("model.layers.") for key in keys)
        assert Qwen3_5_VLMoE35BA3SplitConfig().text_config.hf_key_mapping is None
        assert Qwen3_5_VLMoE397BA17SplitConfig().text_config.hf_key_mapping is None


class TestPresetNestedConfigDefaults:
    """预置模型配置嵌套组件默认值与兼容覆盖行为。"""

    def test_preset_subclasses_use_nested_component_defaults_and_fold_flat_overrides(self) -> None:
        # 验证预置子类不再用平铺字段遮蔽父类属性，仍支持旧平铺 kwargs 覆盖且 Split 默认 native router
        from xtuner.v1.model.glm53 import Glm53TextMoEConfig
        from xtuner.v1.model.gpt_oss import GptOss21BA3P6Config
        from xtuner.v1.model.qwen3 import Qwen3Dense8BConfig, Qwen3MoE30BA3Config
        from xtuner.v1.model.qwen3_5 import Qwen3_5_VLTextMoE35BA3BSplitConfig

        for config_cls, flat_fields in (
            (Qwen3Dense8BConfig, ("intermediate_size", "rms_norm_eps", "hidden_act")),
            (
                Qwen3MoE30BA3Config,
                ("n_routed_experts", "moe_intermediate_size", "router", "router_compute_dtype"),
            ),
            (GptOss21BA3P6Config, ("router_compute_dtype", "gate_bias", "moe_act_fn_cfg")),
            (Glm53TextMoEConfig, ("swiglu_limit", "router", "router_projection_block_size")),
            (Qwen3_5_VLTextMoE35BA3BSplitConfig, ("router_compute_dtype", "with_shared_expert_gate")),
        ):
            assert not any(name in config_cls.model_fields for name in flat_fields), config_cls.__name__

        dense = Qwen3Dense8BConfig(intermediate_size=64, rms_norm_eps=1e-4)  # type: ignore[call-arg]
        assert (dense.intermediate_size, dense.mlp_cfg.intermediate_size, dense.rms_norm_eps) == (64, 64, 1e-4)
        moe = Qwen3MoE30BA3Config(n_routed_experts=8, router_compute_dtype="native")  # type: ignore[call-arg]
        assert (moe.n_routed_experts, moe.moe_ffn_cfg.n_routed_experts, moe.router_compute_dtype) == (8, 8, "native")
        gpt = GptOss21BA3P6Config()
        assert (gpt.n_routed_experts, gpt.moe_act_fn_cfg.act_type, gpt.router_compute_dtype) == (
            32,
            "clipped_swiglu",
            "native",
        )
        glm = Glm53TextMoEConfig()
        assert (glm.moe_ffn_cfg.swiglu_limit, glm.swiglu_limit, glm.norm_cfg.cast_before_affine) == (10.0, 10.0, True)
        split = Qwen3_5_VLTextMoE35BA3BSplitConfig()
        assert split.router_compute_dtype == "native" and split.with_shared_expert_gate
        assert _qwen3_5_split_text_config().router_compute_dtype == "native"

    def test_glm53_text_config_builds_cast_before_affine_norms(self) -> None:
        # 验证 Glm53TextMoEConfig.build 的 model.norm 与各 decoder 层前后 norm 均启用 cast_before_affine
        from unittest import mock

        from xtuner.v1.model.glm53 import Glm53TextMoEConfig
        from xtuner.v1.model.glm53.nope_dsa_mla import NoPEDSAMLAConfig
        from xtuner.v1.module.attention.kda import KDAConfig
        from xtuner.v1.module.residual.mhc import MHCConfig
        from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig

        config = Glm53TextMoEConfig(  # type: ignore[call-arg]
            compile_cfg=False,
            vocab_size=200,
            pad_token_id=0,
            eos_token_id=1,
            hf_eos_token_id=[1],
            num_hidden_layers=2,
            first_k_dense_replace=1,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=48,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            attention=NoPEDSAMLAConfig(
                num_attention_heads=4,
                head_dim=16,
                kv_lora_rank=24,
                q_lora_rank=16,
                qk_rope_head_dim=0,
                qk_nope_head_dim=8,
                v_head_dim=8,
                index_topk=4,
                index_head_dim=8,
                index_n_heads=2,
                index_kpool=2,
                sparse_mla_backend="torch",
                indexer_backend="torch",
            ),
            linear_attention=KDAConfig(num_heads=2, head_dim=16, gate_lower_bound=-5.0),
            glm53_layer_types=["linear_attention", "deepseek_sparse_attention"],
            mhc=MHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=4),
            router=NoAuxRouterConfig(
                n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0
            ),
            mtp_config=None,
            dispatcher="all2all",
            ep_size=1,
        )
        with mock.patch("torch.cuda.Stream"), torch.device("meta"):
            model = config.build()

        assert getattr(model.norm, "cast_before_affine", None) is True
        for layer in model.layers.values():
            assert getattr(layer.input_layernorm, "cast_before_affine", None) is True
            assert getattr(layer.post_attention_layernorm, "cast_before_affine", None) is True
