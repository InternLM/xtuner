"""跨模型家族 ``TransformerBackbone`` state_dict 不变量与去污染契约测试（写区跨家族集成测试）。

TestBackboneFamilyInvariants
  - test_state_dict_keys_invariant_across_model_families  8 个模型家族 state_dict 键集合稳定且 MTP 前缀符合约定
  - test_backbone_decontamination_layer_config_and_lazy_transformers_imports  backbone 无模型特判残留、Glm53 mHC/GptOss 配置与懒导入契约
"""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.model.core.backbone import TransformerBackbone
from xtuner.v1.model.qwen3 import Qwen3DenseConfig, Qwen3MoEConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig


def _build_meta(cfg: Any) -> Any:
    with patch("torch.cuda.Stream"), torch.device("meta"):
        return cfg.build()


def _tiny_configs() -> dict[str, Any]:
    from xtuner.v1.model.deepseek_v3 import DeepSeekV3Config
    from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
    from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
    from xtuner.v1.model.deepseek_v41.dspark import DeepseekV41MTPConfig
    from xtuner.v1.model.glm52 import Glm52MoEConfig
    from xtuner.v1.model.glm52.dsa_mla import DSAMLAConfig
    from xtuner.v1.model.glm53.nope_dsa_mla import NoPEDSAMLAConfig
    from xtuner.v1.model.glm53.text import Glm53TextMoEConfig
    from xtuner.v1.model.gpt_oss import GptOssConfig
    from xtuner.v1.model.qwen2 import Qwen2DenseConfig
    from xtuner.v1.module.attention import MLAConfig
    from xtuner.v1.module.rope import RopeParametersConfig
    from xtuner.v1.module.router import NoAuxRouterConfig

    base_mha = MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, qk_norm=True)
    mla = MLAConfig(
        num_attention_heads=2,
        head_dim=4,
        kv_lora_rank=8,
        q_lora_rank=8,
        qk_nope_head_dim=4,
        qk_rope_head_dim=4,
        v_head_dim=4,
    )
    noaux = NoAuxRouterConfig(
        n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0
    )
    greedy = GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True)
    cfg_csa2 = CSA2Config(
        num_attention_heads=2,
        head_dim=8,
        qk_rope_head_dim=4,
        q_lora_rank=8,
        o_lora_rank=8,
        o_groups=1,
        sliding_window=4,
        rms_norm_eps=1e-20,
        rope_theta=10000.0,
        rope_scaling=RopeParametersConfig(**DEFAULT_ROPE_SCALING),
        compress_ratios=[0, 0, 0],
        compress_rope_theta=160000.0,
        kv_source_layer_ids=[],
        index_source_layer_ids=[],
        index_n_heads=2,
        index_head_dim=8,
        index_topk=2,
        candidate_source_layer_id=-1,
        candidate_topk_blocks=2,
        candidate_block_size=2,
    )
    v41_kwargs: dict[str, Any] = dict(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-20,
        hidden_act="silu",
        swiglu_limit=10.0,
        attention=cfg_csa2,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        hidden_factor=1.0,
        router=NoAuxRouterConfig(
            n_group=1, topk_group=1, scoring_func="sqrtsoftplus", norm_topk_prob=True, router_scaling_factor=1.5
        ),
        engram=None,
        compile_cfg=False,
        mtp_config=None,
    )
    dense_small: dict[str, Any] = dict(
        vocab_size=64,
        max_position_embeddings=64,
        bos_token_id=1,
        eos_token_id=2,
        num_hidden_layers=2,
        hidden_size=16,
        intermediate_size=32,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        compile_cfg=False,
    )
    moe_small: dict[str, Any] = dict(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=0,
        eos_token_id=1,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        hidden_size=16,
        intermediate_size=32,
        moe_intermediate_size=16,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        compile_cfg=False,
    )
    glm_common: dict[str, Any] = dict(
        vocab_size=64,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
        num_hidden_layers=2,
        first_k_dense_replace=1,
        hidden_size=32,
        intermediate_size=32,
        moe_intermediate_size=32,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
    )
    gpt_common: dict[str, Any] = dict(
        vocab_size=64,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=32,
        moe_intermediate_size=32,
        rms_norm_eps=1e-5,
        hidden_act="silu",
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=0,
        router=greedy,
        compile_cfg=False,
    )
    return {
        "Qwen2": Qwen2DenseConfig(
            **dense_small,
            attention=MHAConfig(
                num_attention_heads=2, num_key_value_heads=2, head_dim=8, qk_norm=False, qkv_bias=True
            ),
        ),
        "Qwen3Dense": Qwen3DenseConfig(**dense_small, attention=base_mha),
        "Qwen3MoE": Qwen3MoEConfig(
            **{
                **dense_small,
                "pad_token_id": 0,
                "first_k_dense_replace": 1,  # type: ignore[call-arg]
                "moe_intermediate_size": 16,
            },
            attention=base_mha,
            n_routed_experts=4,
            n_shared_experts=1,
            num_experts_per_tok=2,
            router=greedy,
        ),
        "DeepSeekV3": DeepSeekV3Config(**moe_small, attention=mla, router=noaux),
        "Glm52": Glm52MoEConfig(
            **glm_common,
            hf_eos_token_id=[1, 2],
            rms_norm_eps=1e-5,
            hidden_act="silu",
            attention=DSAMLAConfig(
                num_attention_heads=2,
                head_dim=4,
                kv_lora_rank=16,
                q_lora_rank=16,
                qk_nope_head_dim=4,
                qk_rope_head_dim=4,
                v_head_dim=4,
                index_topk=4,
                index_head_dim=16,
                index_n_heads=2,
                indexer_types=["full", "full"],
                sparse_mla_backend="torch",
                indexer_backend="torch",
            ),
            router=noaux,
            mlp_layer_types=["dense", "sparse"],
            num_nextn_predict_layers=1,
            mtp_config=None,
            compile_cfg=False,
        ),
        "Glm53": Glm53TextMoEConfig(
            **glm_common,
            compile_cfg=False,
            hf_eos_token_id=[1],
            swiglu_limit=10.0,
            attention=NoPEDSAMLAConfig(
                num_attention_heads=2,
                head_dim=16,
                kv_lora_rank=16,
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
            linear_attention=None,
            router=NoAuxRouterConfig(
                n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0
            ),
            balancing_loss_cfg=None,
            z_loss_cfg=None,
            mhc=None,
            glm53_layer_types=["deepseek_sparse_attention"] * 2,
        ),
        "GptOss": GptOssConfig(
            **gpt_common,
            attention=MHAConfig(
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=16,
                with_sink=True,
                qkv_bias=True,
                o_bias=True,
                sliding_window=8,
            ),
        ),
        "DeepseekV41": DeepseekV41Config(**v41_kwargs),
        "DeepseekV41MTP": DeepseekV41Config(
            **v41_kwargs,
            dspark=DeepseekV41MTPConfig(
                num_layers=1,
                target_layer_ids=[0, 1],
                noise_token_id=63,
                n_routed_experts=2,
                num_experts_per_tok=2,
                anchor_seed=7,
            ),
        ),
    }


class TestBackboneFamilyInvariants:
    """多模型家族共有的 backbone 键布局与去污染不变量（家族写区测试）。"""

    def test_state_dict_keys_invariant_across_model_families(self):
        # 验证 8 个模型家族（含 DeepseekV41 text + MTP）重建 state_dict 键集合完全一致且关键路径无 FQN 漂移
        configs = _tiny_configs()
        models = {name: _build_meta(cfg) for name, cfg in configs.items()}
        dense_moe_first_layer = {
            "Qwen2",
            "Qwen3Dense",
            "Qwen3MoE",
            "DeepSeekV3",
            "Glm52",
            "Glm53",
        }
        expected_prefixes = ["embed_tokens.", "norm.", "lm_head.", "layers.0.", "layers.1."]
        for name, model in models.items():
            keys = set(model.state_dict().keys())
            assert keys == set(_build_meta(configs[name]).state_dict().keys())
            for prefix in expected_prefixes:
                assert any(k.startswith(prefix) for k in keys), (name, prefix)
            assert any(k.startswith("layers.0.self_attn.") for k in keys), name
            assert "layers.0.input_layernorm.weight" in keys and "layers.0.post_attention_layernorm.weight" in keys
            if name in dense_moe_first_layer:
                assert "layers.0.mlp.gate_proj.weight" in keys
                assert any(k.startswith("layers.0.mlp.up_proj.") for k in keys)
                assert any(k.startswith("layers.0.mlp.down_proj.") for k in keys)
            else:
                assert "layers.0.mlp.gate.weight" in keys
                assert any(k.startswith("layers.0.mlp.experts.fused_w1w3.") for k in keys)
            if name not in ("Qwen2", "Qwen3Dense"):
                assert "layers.1.mlp.gate.weight" in keys, name
                assert any(k.startswith("layers.1.mlp.experts.") for k in keys), name
        # DeepseekV41 MTP 阶段 keys 挂在 mtp.{i}.* 且与主干层同构子模块前缀
        v41_mtp_keys = set(models["DeepseekV41MTP"].state_dict().keys())
        assert any(k.startswith("mtp.0.self_attn.") for k in v41_mtp_keys)
        assert "mtp.0.mlp.gate.weight" in v41_mtp_keys
        assert any(k.startswith("mtp.0.mlp.experts.") for k in v41_mtp_keys)
        assert not any("_orig_mod" in k for k in v41_mtp_keys)

    def test_backbone_decontamination_layer_config_and_lazy_transformers_imports(self):
        # 验证 backbone 清除 Wave-4 双轨钩子与模型特判、Glm53 mHC norm_eps/MTP 校验、GptOss layer_config 覆盖与家族懒导入 transformers
        import ast
        from pathlib import Path

        from xtuner.v1.model.glm52 import dsa_mla as glm52_dsa_mod
        from xtuner.v1.model.glm53.text import Glm53TextMoE
        from xtuner.v1.model.gpt_oss import GptOss
        from xtuner.v1.model.gpt_oss.ops import GPT_OSS_FLASH_SINK_ATTN
        from xtuner.v1.module.decoder_layer import PlainResidual
        from xtuner.v1.module.residual import HyperConnection, MHCConfig
        from xtuner.v1.ops.base import OpBackendConfig

        for attr in (
            "_build_layer_attention",
            "_build_layer_ffn",
            "_build_layer_residuals",
            "_uses_custom_layer_hooks",
            "_build_custom_decoder_layer",
            "mtp_require_share_weights",
            "mtp_require_single_physical",
        ):
            assert not hasattr(TransformerBackbone, attr), attr
            assert not hasattr(Glm53TextMoE, attr), attr
            assert not hasattr(GptOss, attr), attr

        assert glm52_dsa_mod.DSAMultiLatentAttention.accepts_carry is True
        assert not hasattr(glm52_dsa_mod, "GLM52AttnOutputs")

        configs = _tiny_configs()
        glm53_cfg = configs["Glm53"].model_copy(
            update={
                "rms_norm_eps": 1e-5,
                "mhc": MHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=4),
                "mtp_config": MTPConfig(num_layers=1, share_weights=True),
            }
        )
        glm53_model = _build_meta(glm53_cfg)
        assert isinstance(glm53_model.layers["0"].attn_residual, HyperConnection)
        assert isinstance(glm53_model.layers["0"].mlp_residual, HyperConnection)
        assert glm53_model.layers["0"].attn_residual is not glm53_model.layers["0"].mlp_residual
        assert glm53_model.layers["0"].attn_residual.norm_eps == 1e-5
        assert glm53_model.layers["0"].mlp_residual.norm_eps == 1e-5
        mtp_layer0 = glm53_model.mtp_block.layers[0].decoder_layer
        assert isinstance(mtp_layer0.attn_residual, PlainResidual)
        assert isinstance(mtp_layer0.mlp_residual, PlainResidual)

        bad_glm53 = glm53_cfg.model_copy(update={"mtp_config": MTPConfig(num_layers=1, share_weights=False)})
        with pytest.raises(ValueError, match="shared physical MTP layer"):
            _build_meta(bad_glm53)

        gpt_cfg = configs["GptOss"]
        with patch("xtuner.v1.model.gpt_oss.gpt_oss.get_device", return_value="cuda"):
            lc_default = gpt_cfg.layer_config(0, "full_attention", is_moe=True)
            assert lc_default.attn_kwargs == {"attn_op_override": GPT_OSS_FLASH_SINK_ATTN}
            gpt_override = gpt_cfg.model_copy(update={"op_cfg": OpBackendConfig(attn="torch")})
            lc_override = gpt_override.layer_config(0, "full_attention", is_moe=True)
            assert lc_override.attn_kwargs is None

        repo_root = Path(__file__).resolve().parents[2]
        for rel in (
            "xtuner/v1/model/qwen2/qwen2.py",
            "xtuner/v1/model/qwen3/dense.py",
            "xtuner/v1/model/qwen3/moe.py",
            "xtuner/v1/model/deepseek_v3/deepseek_v3.py",
            "xtuner/v1/model/gpt_oss/gpt_oss.py",
        ):
            tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"), filename=rel)
            for node in tree.body:
                if isinstance(node, ast.Import):
                    assert all(a.name.split(".")[0] != "transformers" for a in node.names), rel
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert node.module.split(".")[0] != "transformers", rel
        for key in ("Qwen2", "Qwen3Dense", "Qwen3MoE", "DeepSeekV3", "GptOss"):
            assert configs[key].hf_config is not None, key
