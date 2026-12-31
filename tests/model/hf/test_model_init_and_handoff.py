"""顶层 ``model/__init__.py`` 惰性导出、VLM ``from_hf`` 解析、InternVL Critic 路由与 D15
外部兼容导入测试。

- TestF2F3CoreVerificationVlmRoutingAndInternVLCritic
  - test_registry_routes_glm5_next_and_deepseek_v41_vlm_and_text_configs glm5_next/glm5_next_text 与 deepseek_v41（VL/纯文本）/deepseek_v41_text 路由到预期 Config
  - test_is_hf_model_path_pure_json_validation_without_transformers 纯 JSON 校验 Day-0 model_type 且运行期零 transformers 导入，异常场景返回 (False, exc)
  - test_internvl_actor_save_hf_loads_into_critic_strict InternVL Actor 保存键落到真实 language_model 前缀，Critic(value_head) 严格加载零 unexpected/missing 且无 MethodType 猴子补丁
- TestVLMConfigFromHFParsing
  - test_vlm_base_and_preset_subclass_from_hf 4 个 VLM 家族 BaseConfig 与 preset 子类 .from_hf 均正常构造并保留具体 text_config 子类
- TestModelInitLazyD2
  - test_model_init_ast_pep562_match_and_no_eager_instantiation model/__init__.py 使用标准 PEP 562 静态 match、零 importlib/__class__/AutoConfig 且顶层零 Config() 实例化
  - test_model_mapping_lazy_and_get_model_config_contract model_mapping 每次返回独立新实例、外部修改互不串扰且 get_model_config 归一化不变
  - test_model_init_frozen_exports_and_delegation model/__init__.py 导出集冻结（47 项 __all__：33 项家族导出 + 14 项核心/注册符号）且 get_model_config_from_hf 直接委托 registry
- TestExternalHandoffD15
  - test_five_read_only_handoff_import_paths dsv41-alignment-handoff 全部 5 条只读外部导入路径在 CPU 干净可用
- TestF14SingleBaseModelAndHandoffBridges
  - test_single_base_model_identity_and_isinstance, test_preserved_gpt_oss_and_dsv41_compat_imports
- TestFamilyPresetD4Contracts
  - test_family_preset_subclasses_fold_and_layer_config 具体家族预置 Config 的 D4 嵌套折叠与 layer_config 契约
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

import xtuner.v1.model as model_pkg
from xtuner.v1.model import model_mapping
from xtuner.v1.model.core.types import HeadConfig
from xtuner.v1.model.deepseek_v41 import DeepseekV41BaseConfig, DeepseekV41Config
from xtuner.v1.model.glm53 import Glm53BaseConfig, Glm53TextMoEConfig
from xtuner.v1.model.intern_s1 import (
    InternS1BaseConfig,
    InternS1Config,
    InternS1MiniConfig,
)
from xtuner.v1.model.internvl import (
    InternVL3P5Dense1BConfig,
    InternVL3P5Dense8BConfig,
    InternVL3P5MoE30BA3Config,
    InternVLBaseConfig,
)
from xtuner.v1.model.qwen3 import (
    Qwen3Dense0P6BConfig,
    Qwen3Dense8BConfig,
    Qwen3DenseConfig,
    Qwen3MoE30BA3Config,
    Qwen3MoE235BA22Config,
)
from xtuner.v1.model.qwen3_5 import Qwen3_5_BaseConfig, Qwen3_5_VLDense4BConfig, Qwen3_5_VLMoE35BA3Config
from xtuner.v1.model.qwen3_5.text_dense import Qwen3_5_VLTextDense4BConfig, Qwen3_5_VLTextDenseConfig
from xtuner.v1.model.qwen3_5.text_moe import Qwen3_5_VLTextMoE35BA3BConfig
from xtuner.v1.model.qwen3_vl import (
    Qwen3VLBaseConfig,
    Qwen3VLDense2BConfig,
    Qwen3VLDense4BConfig,
    Qwen3VLDense8BConfig,
    Qwen3VLMoE30BA3Config,
    Qwen3VLMoE235BA22Config,
)
from xtuner.v1.model.qwen3_vl.text_dense import (
    Qwen3VLTextDense2BConfig,
    Qwen3VLTextDense4BConfig,
    Qwen3VLTextDense8BConfig,
    Qwen3VLTextDenseConfig,
)
from xtuner.v1.model.qwen3_vl.text_moe import Qwen3VLTextMoE30BA3Config, Qwen3VLTextMoE235BA22Config
from xtuner.v1.model.registry import get_model_config_from_hf, resolve_model_config_cls
from xtuner.v1.utils.misc import is_hf_model_path


ROOT = Path(__file__).resolve().parents[3]


def _tiny_dsv41_raw(vocab_size: int = 64) -> dict[str, Any]:
    return {
        "model_type": "deepseek_v41",
        "pad_token_id": 2,
        "eos_token_id": 1,
        "text_config": {
            "vocab_size": vocab_size,
            "max_position_embeddings": 64,
            "num_hidden_layers": 6,
            "hidden_size": 16,
            "moe_intermediate_size": 16,
            "rms_norm_eps": 1e-20,
            "swiglu_limit": 10.0,
            "num_attention_heads": 2,
            "head_dim": 8,
            "qk_rope_head_dim": 4,
            "q_lora_rank": 8,
            "o_lora_rank": 8,
            "o_groups": 1,
            "sliding_window": 128,
            "rope_theta": 10000.0,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 16,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 65536,
            },
            "compress_ratios": [0, 0, 2, 2, 1, 1],
            "compress_rope_theta": 160000.0,
            "kv_source_layer_ids": [2, 4],
            "index_source_layer_ids": [2, 4, 5],
            "index_n_heads": 2,
            "index_head_dim": 8,
            "index_topk": 2,
            "candidate_source_layer_id": 4,
            "candidate_topk_blocks": 2,
            "candidate_block_size": 2,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus",
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "tie_word_embeddings": False,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "initializer_range": 0.02,
        },
    }


def _tiny_qwen3_vl_raw(model_type: str = "qwen3_vl") -> dict[str, Any]:
    raw: dict[str, Any] = {
        "model_type": model_type,
        "image_token_id": 151655,
        "video_token_id": 151656,
        "vision_start_token_id": 151652,
        "vision_end_token_id": 151653,
        "vision_config": {
            "depth": 2,
            "hidden_size": 16,
            "num_heads": 2,
            "intermediate_size": 32,
            "hidden_act": "gelu_pytorch_tanh",
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [1],
        },
        "text_config": {
            "vocab_size": 64,
            "max_position_embeddings": 128,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "num_hidden_layers": 2,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "head_dim": 4,
            "rope_theta": 5000000.0,
            "rope_scaling": {"rope_type": "default", "mrope_section": [2, 2, 2]},
        },
    }
    if model_type == "qwen3_vl_moe":
        raw["text_config"].update(
            {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 8, "norm_topk_prob": True}
        )
    return raw


def _tiny_qwen3_5_raw(model_type: str = "qwen3_5_moe") -> dict[str, Any]:
    raw: dict[str, Any] = {
        "model_type": model_type,
        "image_token_id": 248056,
        "video_token_id": 248057,
        "vision_start_token_id": 248053,
        "vision_end_token_id": 248054,
        "vision_config": {
            "depth": 2,
            "hidden_size": 16,
            "num_heads": 2,
            "intermediate_size": 32,
            "hidden_act": "gelu_pytorch_tanh",
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 16,
            "deepstack_visual_indexes": [],
        },
        "text_config": {
            "vocab_size": 64,
            "max_position_embeddings": 128,
            "eos_token_id": 2,
            "num_hidden_layers": 4,
            "hidden_size": 16,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 4,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "attn_output_gate": True,
            "linear_num_value_heads": 4,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 4,
            "linear_value_head_dim": 4,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 8,
            "shared_expert_intermediate_size": 8,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "rope_type": "default",
                "mrope_section": [2, 2, 2],
                "partial_rotary_factor": 0.25,
            },
        },
    }
    if model_type == "qwen3_5":
        raw["text_config"].update({"intermediate_size": 32, "tie_word_embeddings": True})
        for key in ("num_experts", "num_experts_per_tok", "moe_intermediate_size", "shared_expert_intermediate_size"):
            raw["text_config"].pop(key, None)
    return raw


def _tiny_intern_raw(model_type: str, *, moe: bool = False) -> dict[str, Any]:
    text: dict[str, Any] = {
        "model_type": "qwen3",
        "vocab_size": 64,
        "max_position_embeddings": 128,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "num_hidden_layers": 2,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "head_dim": 4,
        "rope_theta": 1000000.0,
    }
    if moe:
        text.update(
            {
                "model_type": "qwen3_moe",
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 8,
                "norm_topk_prob": True,
            }
        )
    return {
        "model_type": model_type,
        "image_token_id": 151671,
        "downsample_ratio": 0.5,
        "projector_hidden_act": "gelu",
        "vision_feature_layer": -1,
        "vision_config": {
            "num_channels": 3,
            "patch_size": 14,
            "image_size": 16,
            "hidden_size": 16,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "hidden_act": "gelu",
            "norm_type": "layer_norm",
            "attention_bias": True,
        },
        "text_config": text,
    }


FROZEN_MODEL_INIT_ALL = [
    "BaseModel",
    "TransformerConfig",
    "get_model_config",
    "get_model_config_from_hf",
    "MoE",
    "MoEConfig",
    "MoEModelOutputs",
    "BalancingLossConfig",
    "ZLossConfig",
    "GreedyRouterConfig",
    "Dense",
    "TorchCompileOption",
    "DEFAULT_FLOAT8_CFG",
    "XTunerBaseModelConfig",
    "DeepSeekV3Config",
    "DeepseekV41BaseConfig",
    "DeepseekV41Config",
    "DeepseekV41DSparkConfig",
    "DeepseekV41MTPConfig",
    "Glm52MoEConfig",
    "Glm53TextMoEConfig",
    "GptOss21BA3P6Config",
    "GptOss117BA5P8Config",
    "GptOssConfig",
    "InternS1BaseConfig",
    "InternS1Config",
    "InternS1MiniConfig",
    "InternVL3P5Dense1BConfig",
    "InternVL3P5Dense8BConfig",
    "InternVL3P5MoE30BA3Config",
    "InternVLBaseConfig",
    "Qwen2Dense7BConfig",
    "Qwen2DenseConfig",
    "Qwen3Dense0P6BConfig",
    "Qwen3Dense4BConfig",
    "Qwen3Dense8BConfig",
    "Qwen3DenseConfig",
    "Qwen3MoE30BA3Config",
    "Qwen3MoEConfig",
    "Qwen3MoEFoPEConfig",
    "Qwen3_5_VLDense4BConfig",
    "Qwen3_5_VLMoE35BA3Config",
    "Qwen3VLDense2BConfig",
    "Qwen3VLDense4BConfig",
    "Qwen3VLDense8BConfig",
    "Qwen3VLMoE30BA3Config",
    "Qwen3VLMoE235BA22Config",
]


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = "/tmp"
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


class TestExternalHandoffD15:
    """`dsv41-alignment-handoff` 5 条只读外部导入路径零破坏契约（D15）。"""

    def test_five_read_only_handoff_import_paths(self) -> None:
        # 逐条执行 dsv41-alignment-handoff 中 5 处真实 import 语句并校验导出符号非空可用
        from xtuner._testing.deepseek_v41_torch_moe import torch_moe_path
        from xtuner.v1.datasets.mllm_tokenize_fn.deepseek_v41_vl_tokenize_fn import (
            DeepseekV41VLTokenizeFunction,
        )
        from xtuner.v1.engine.train_engine import TrainEngine
        from xtuner.v1.model import DeepseekV41Config, get_model_config_from_hf
        from xtuner.v1.model.compose.deepseek_v41 import DeepseekV41BaseConfig

        symbols = (
            DeepseekV41BaseConfig,
            DeepseekV41Config,
            get_model_config_from_hf,
            torch_moe_path,
            TrainEngine,
            DeepseekV41VLTokenizeFunction,
        )
        assert all(sym is not None for sym in symbols)
        assert callable(torch_moe_path)


class TestF2F3CoreVerificationVlmRoutingAndInternVLCritic:
    """Core Verification #2: VLM registry routing, pure-JSON HF path check and
    InternVL Critic strict load."""

    def test_registry_routes_glm5_next_and_deepseek_v41_vlm_and_text_configs(self) -> None:
        # 验证 glm5_next/glm5_next_text 与 deepseek_v41（VL/纯文本）/deepseek_v41_text 路由到预期 Config
        assert resolve_model_config_cls("glm5_next") is Glm53BaseConfig
        assert resolve_model_config_cls("glm5_next_text") is Glm53TextMoEConfig
        assert resolve_model_config_cls("deepseek_v41_text") is DeepseekV41Config

        dsv41_text_raw = _tiny_dsv41_raw(64)
        dsv41_vl_raw = _tiny_dsv41_raw(64)
        dsv41_vl_raw["vision_config"] = {
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 32,
            "patch_size": 14,
            "rope_theta": 10000.0,
            "downsample_ratio": 2,
        }
        assert resolve_model_config_cls("deepseek_v41", raw_cfg=dsv41_text_raw) is DeepseekV41Config
        assert resolve_model_config_cls("deepseek_v41", raw_cfg=dsv41_vl_raw) is DeepseekV41BaseConfig
        assert isinstance(get_model_config_from_hf(dsv41_text_raw), DeepseekV41Config)
        assert isinstance(get_model_config_from_hf(dsv41_vl_raw), DeepseekV41BaseConfig)

        glm53_vl_raw = {
            "model_type": "glm5_next",
            "vision_config": {
                "depth": 1,
                "hidden_size": 16,
                "num_heads": 2,
                "intermediate_size": 32,
                "out_hidden_size": 16,
                "projection_intermediate_size": 32,
                "in_channels": 3,
                "patch_size": 14,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
            },
            "text_config": {
                "model_type": "glm5_next_text",
                "vocab_size": 64,
                "max_position_embeddings": 64,
                "num_hidden_layers": 2,
                "hidden_size": 16,
                "intermediate_size": 32,
                "rms_norm_eps": 1e-5,
                "layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention"],
                "first_k_dense_replace": 1,
                "num_attention_heads": 64,
                "qk_head_dim": 8,
                "kv_lora_rank": 16,
                "q_lora_rank": 16,
                "qk_rope_head_dim": 0,
                "qk_nope_head_dim": 8,
                "v_head_dim": 8,
                "index_topk": 16,
                "index_head_dim": 8,
                "index_n_heads": 2,
                "index_kpool": 2,
                "n_routed_experts": 4,
                "n_shared_experts": 1,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 16,
                "n_group": 1,
                "topk_group": 1,
                "norm_topk_prob": True,
                "routed_scaling_factor": 1.0,
                "hc_mult": 4,
                "hc_eps": 1e-6,
                "hc_sinkhorn_iters": 20,
                "num_nextn_predict_layers": 0,
                "linear_attn_config": {
                    "num_heads": 2,
                    "head_dim": 16,
                    "short_conv_kernel_size": 4,
                    "gate_lower_bound": -5.0,
                },
            },
        }
        assert resolve_model_config_cls("glm5_next", raw_cfg=glm53_vl_raw) is Glm53BaseConfig
        parsed_glm = get_model_config_from_hf(glm53_vl_raw)
        assert isinstance(parsed_glm, Glm53BaseConfig)
        assert isinstance(parsed_glm.text_config, Glm53TextMoEConfig)
        parsed_glm_text = get_model_config_from_hf(
            {"model_type": "glm5_next_text", "text_config": glm53_vl_raw["text_config"]}
        )
        assert isinstance(parsed_glm_text, Glm53TextMoEConfig)

    def test_is_hf_model_path_pure_json_validation_without_transformers(self, tmp_path: Path) -> None:
        # 验证 is_hf_model_path 仅读本地 JSON 校验 Day-0 model_type（零 transformers 导入），缺失/非法 JSON/缺失 model_type 返回 (False, exc)
        day0_dir = tmp_path / "day0"
        day0_dir.mkdir()
        (day0_dir / "config.json").write_text(
            json.dumps({"model_type": "custom_day0_unknown_model"}), encoding="utf-8"
        )
        assert is_hf_model_path(day0_dir) == (True, None)
        assert is_hf_model_path(str(day0_dir)) == (True, None)

        nested_dir = tmp_path / "nested"
        nested_dir.mkdir()
        (nested_dir / "config.json").write_text(
            json.dumps({"text_config": {"model_type": "nested_day0_text"}}), encoding="utf-8"
        )
        assert is_hf_model_path(nested_dir) == (True, None)

        missing_dir = tmp_path / "missing"
        ok, err = is_hf_model_path(missing_dir)
        assert ok is False and isinstance(err, FileNotFoundError)

        no_config_dir = tmp_path / "no_config"
        no_config_dir.mkdir()
        ok, err = is_hf_model_path(no_config_dir)
        assert ok is False and isinstance(err, FileNotFoundError)

        invalid_json_dir = tmp_path / "invalid_json"
        invalid_json_dir.mkdir()
        (invalid_json_dir / "config.json").write_text("{not json", encoding="utf-8")
        ok, err = is_hf_model_path(invalid_json_dir)
        assert ok is False and isinstance(err, ValueError)

        non_dict_dir = tmp_path / "non_dict"
        non_dict_dir.mkdir()
        (non_dict_dir / "config.json").write_text(json.dumps([1, 2, 3]), encoding="utf-8")
        ok, err = is_hf_model_path(non_dict_dir)
        assert ok is False and isinstance(err, ValueError)

        for raw_cfg in ({}, {"model_type": ""}, {"model_type": 123}, {"text_config": {"model_type": ""}}):
            missing_type_dir = tmp_path / f"missing_type_{abs(hash(json.dumps(raw_cfg, sort_keys=True)))}"
            missing_type_dir.mkdir()
            (missing_type_dir / "config.json").write_text(json.dumps(raw_cfg), encoding="utf-8")
            ok, err = is_hf_model_path(missing_type_dir)
            assert ok is False and isinstance(err, ValueError)

        # 子进程屏蔽 transformers 导入，证明 Day-0 model_type 校验全程零 transformers 依赖
        script = r"""
import importlib.abc
import sys

class _BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, _BlockTransformers())
from xtuner.v1.utils.misc import is_hf_model_path

ok, err = is_hf_model_path(sys.argv[1])
assert ok is True and err is None, (ok, err)
assert not any(name == "transformers" or name.startswith("transformers.") for name in sys.modules)
"""
        proc = subprocess.run(
            [sys.executable, "-c", script, str(day0_dir)],
            cwd=str(ROOT),
            env=_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"is_hf_model_path transformers-free check failed:\n{proc.stdout}\n{proc.stderr}"

    def test_internvl_actor_save_hf_loads_into_critic_strict(self, tmp_path: Path) -> None:
        # 验证 InternVL Actor 保存键落到真实 language_model 前缀，Critic(value_head) 严格加载零 unexpected/missing 且无 MethodType 猴子补丁
        expected_mapping = {
            r"^model\.": "language_model.model.",
            r"^lm_head\.": "language_model.lm_head.",
        }
        raw = _tiny_intern_raw("internvl")
        actor_cfg = InternVLBaseConfig.from_hf(raw)
        assert actor_cfg.text_config.hf_key_mapping == expected_mapping
        for preset in (InternVL3P5Dense1BConfig(), InternVL3P5Dense8BConfig(), InternVL3P5MoE30BA3Config()):
            assert preset.text_config.hf_key_mapping == expected_mapping

        actor_dir = tmp_path / "internvl_actor"
        actor_dir.mkdir()
        (actor_dir / "config.json").write_text(json.dumps(raw), encoding="utf-8")
        actor = actor_cfg.build()
        assert "to_hf_key_list" not in vars(actor.language_model)
        assert actor.language_model.checkpoint_io is not None
        assert actor.language_model.checkpoint_io.to_hf_key_list.__func__.__name__ == "to_hf_key_list"
        actor.set_hf(actor_dir)
        actor.save_hf(actor_dir)

        weight_map = json.loads((actor_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
        assert "language_model.lm_head.weight" in weight_map
        assert "language_model.model.embed_tokens.weight" in weight_map
        assert any(key.startswith("vision_tower.") for key in weight_map)
        assert any(key.startswith("multi_modal_projector.") for key in weight_map)
        assert not any(key.startswith("model.language_model.") for key in weight_map)

        critic_cfg = actor_cfg.model_copy(
            update={
                "text_config": actor_cfg.text_config.model_copy(update={"head_config": HeadConfig(type="value_head")})
            }
        )
        critic = critic_cfg.build()
        loaded, unloaded, missing = critic.from_hf(actor_dir, strict=True)
        assert not unloaded and not missing
        assert critic.language_model.lm_head.out_features == 1
        assert "language_model.language_model.model.embed_tokens.weight" not in loaded
        assert "language_model.embed_tokens.weight" in loaded
        assert "language_model.lm_head.weight" not in loaded
        assert any(key.startswith("vision_tower.") for key in loaded)
        assert any(key.startswith("multi_modal_projector.") for key in loaded)


class TestVLMConfigFromHFParsing:
    """4 个 VLM 家族的 BaseConfig 与 preset 子类 ``from_hf`` 解析行为。"""

    def test_vlm_base_and_preset_subclass_from_hf(self) -> None:
        # 验证 4 个 VLM 家族 BaseConfig 与各 preset 子类 .from_hf 均构造成功并保留对应的具体 text_config 子类
        cases: list[tuple[type[Any], dict[str, Any], type[Any]]] = [
            (Qwen3VLBaseConfig, _tiny_qwen3_vl_raw("qwen3_vl"), Qwen3VLTextDenseConfig),
            (Qwen3VLDense2BConfig, _tiny_qwen3_vl_raw("qwen3_vl"), Qwen3VLTextDense2BConfig),
            (Qwen3VLDense4BConfig, _tiny_qwen3_vl_raw("qwen3_vl"), Qwen3VLTextDense4BConfig),
            (Qwen3VLDense8BConfig, _tiny_qwen3_vl_raw("qwen3_vl"), Qwen3VLTextDense8BConfig),
            (Qwen3VLMoE30BA3Config, _tiny_qwen3_vl_raw("qwen3_vl_moe"), Qwen3VLTextMoE30BA3Config),
            (Qwen3VLMoE235BA22Config, _tiny_qwen3_vl_raw("qwen3_vl_moe"), Qwen3VLTextMoE235BA22Config),
            (Qwen3_5_BaseConfig, _tiny_qwen3_5_raw("qwen3_5"), Qwen3_5_VLTextDenseConfig),
            (Qwen3_5_VLDense4BConfig, _tiny_qwen3_5_raw("qwen3_5"), Qwen3_5_VLTextDense4BConfig),
            (Qwen3_5_VLMoE35BA3Config, _tiny_qwen3_5_raw("qwen3_5_moe"), Qwen3_5_VLTextMoE35BA3BConfig),
            (InternS1BaseConfig, _tiny_intern_raw("interns1"), Qwen3DenseConfig),
            (InternS1MiniConfig, _tiny_intern_raw("interns1"), Qwen3Dense8BConfig),
            (InternS1Config, _tiny_intern_raw("interns1", moe=True), Qwen3MoE235BA22Config),
            (InternVLBaseConfig, _tiny_intern_raw("internvl"), Qwen3DenseConfig),
            (InternVL3P5Dense1BConfig, _tiny_intern_raw("internvl"), Qwen3Dense0P6BConfig),
            (InternVL3P5Dense8BConfig, _tiny_intern_raw("internvl"), Qwen3Dense8BConfig),
            (InternVL3P5MoE30BA3Config, _tiny_intern_raw("internvl", moe=True), Qwen3MoE30BA3Config),
        ]
        for config_cls, raw, expected_text_cls in cases:
            cfg = config_cls.from_hf(raw)
            assert type(cfg) is config_cls
            assert type(cfg.text_config) is expected_text_cls
            assert cfg.text_config.hidden_size == 16
            if raw["model_type"] in ("interns1", "internvl"):
                assert cfg.vision_config.image_size == (16, 16)
                assert cfg.vision_config.patch_size == (14, 14)
                if raw["model_type"] == "interns1":
                    assert cfg.text_config.hf_key_mapping == {r"^model\.": "model.language_model."}
                else:
                    assert cfg.text_config.hf_key_mapping == {
                        r"^model\.": "language_model.model.",
                        r"^lm_head\.": "language_model.lm_head.",
                    }
            else:
                assert cfg.vision_config.hidden_size == 16


class TestModelInitLazyD2:
    """`model/__init__.py` 标准 PEP 562 静态 ``match`` 冻结导出与 `model_mapping`
    惰性兼容契约（D1/D2）。"""

    def test_model_init_ast_pep562_match_and_no_eager_instantiation(self) -> None:
        # 验证 model/__init__.py 使用标准 PEP 562 静态 match、零 importlib/__class__/AutoConfig 且顶层无任何 Config(...) 实例化调用
        src = (ROOT / "xtuner/v1/model/__init__.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        assert "AutoConfig" not in src
        assert "importlib" not in src
        assert "__class__" not in src

        getattr_defs = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "__getattr__"]
        assert len(getattr_defs) == 1
        assert any(isinstance(node, ast.Match) for node in ast.walk(getattr_defs[0]))
        assert callable(getattr(model_pkg, "__getattr__", None))
        with pytest.raises(AttributeError):
            _ = getattr(model_pkg, "NonExistentModelConfig")

        for stmt in tree.body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
                value = stmt.value
                assert value is not None
                for call in ast.walk(value):
                    if isinstance(call, ast.Call):
                        func_name = (
                            call.func.id
                            if isinstance(call.func, ast.Name)
                            else call.func.attr
                            if isinstance(call.func, ast.Attribute)
                            else ""
                        )
                        assert not func_name.endswith("Config"), f"eager Config call at module scope: {func_name}"

    def test_model_mapping_lazy_and_get_model_config_contract(self) -> None:
        # 验证 model_mapping 为惰性只读 Mapping、键集合与 get_model_config 归一化/未知 None 行为与原版一致
        expected_keys = {
            "qwen3-moe-30BA3",
            "qwen3-8B",
            "qwen3-4B",
            "intern-s1",
            "intern-s1-mini",
            "gpt-oss-20b",
            "gpt-oss-120b",
            "internvl-3.5-8b-hf",
            "internvl-3.5-1b-hf",
            "internvl-3.5-30b-a3b-hf",
            "qwen3.5-vl-4b",
            "glm-5.2",
        }
        assert isinstance(model_mapping, dict) is False
        assert set(model_mapping.keys()) == expected_keys
        assert set(iter(model_mapping)) == expected_keys
        assert len(model_mapping) == len(expected_keys)
        assert "qwen3-8B" in model_mapping and "missing" not in model_mapping
        with pytest.raises(KeyError):
            _ = model_mapping["missing"]
        with pytest.raises(TypeError):
            model_mapping["qwen3-8B"] = Qwen3DenseConfig  # type: ignore[index]

        cfg1 = model_mapping["qwen3-8B"]
        cfg2 = model_mapping["qwen3-8B"]
        assert isinstance(cfg1, Qwen3DenseConfig) and isinstance(cfg2, Qwen3DenseConfig)
        assert cfg1 == cfg2 and cfg1 is not cfg2

        original_max_pos = cfg2.max_position_embeddings
        cfg1.max_position_embeddings = original_max_pos + 1
        next_lookup = model_mapping["qwen3-8B"]
        assert isinstance(next_lookup, Qwen3DenseConfig)
        assert cfg1 != next_lookup
        assert next_lookup.max_position_embeddings == original_max_pos

        cfg_alias = model_pkg.get_model_config("QWEN3_8B")
        assert isinstance(cfg_alias, Qwen3DenseConfig)
        assert cfg_alias == cfg2 and cfg_alias is not cfg2
        cfg_alias.max_position_embeddings = original_max_pos + 2
        assert model_pkg.get_model_config("qwen3-8B").max_position_embeddings == original_max_pos
        assert model_pkg.get_model_config("qwen3-moe-30ba3") == model_mapping["qwen3-moe-30BA3"]
        assert model_pkg.get_model_config("deepseek-v4.1-flash") is None
        assert model_pkg.get_model_config("nonexistent-alias") is None

    def test_model_init_frozen_exports_and_delegation(self) -> None:
        # 验证 model/__init__.py __all__ 与冻结发布集合完全一致、全部可通过 PEP 562 访问且委托函数与 registry 同一对象
        assert model_pkg.__all__ == FROZEN_MODEL_INIT_ALL
        for name in model_pkg.__all__:
            assert hasattr(model_pkg, name), name
        assert model_pkg.get_model_config_from_hf is get_model_config_from_hf
        assert "Qwen3MoE235BA22Config" not in vars(model_pkg)
        assert "AutoConfig" not in vars(model_pkg)


class TestF14SingleBaseModelAndHandoffBridges:
    """F14 单一 ``BaseModel`` 类对象身份与 pre-8A / dsv41 兼容导入桥契约测试。"""

    def test_single_base_model_identity_and_isinstance(self) -> None:
        # 验证 model.base 与 model.core.base 是同一 BaseModel 类对象且实例 isinstance 为 True
        import xtuner.v1.model.base as legacy_base
        from xtuner.v1.model.core import base as core_base
        from xtuner.v1.module.attention import MHAConfig

        assert legacy_base.BaseModel is core_base.BaseModel
        cfg = Qwen3DenseConfig(  # type: ignore[call-arg]
            vocab_size=16,
            max_position_embeddings=32,
            bos_token_id=1,
            eos_token_id=2,
            num_hidden_layers=1,
            hidden_size=16,
            intermediate_size=32,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            attention=MHAConfig(num_attention_heads=2, num_key_value_heads=2, head_dim=8, attn_impl="eager_attention"),
            compile_cfg=False,
        )
        with torch.device("meta"):
            model = cfg.build()
        assert isinstance(model, legacy_base.BaseModel)
        assert isinstance(model, core_base.BaseModel)

    def test_preserved_gpt_oss_and_dsv41_compat_imports(self) -> None:
        # 验证 gpt_oss 单文件兼容垫片与 dsv41 只读 handoff 两处桥导入均可解析且符号有效
        from xtuner.v1.model.compose.deepseek_v41 import DeepseekV41BaseConfig
        from xtuner.v1.model.moe.gpt_oss import GptOss21BA3P6Config

        assert GptOss21BA3P6Config().num_hidden_layers == 24
        assert DeepseekV41BaseConfig is not None


class TestFamilyPresetD4Contracts:
    """具体模型家族预置 Config 的 D4 嵌套折叠与 layer_config 公开行为测试。"""

    def test_family_preset_subclasses_fold_and_layer_config(self) -> None:
        # 验证 Qwen3Dense8B/Qwen3MoE30BA3/DeepseekV41/Glm53TextMoE 预置子类折叠默认到嵌套配置且 layer_config 一致
        from xtuner.v1.module.decoder_layer import StandardDecoderLayerConfig

        dense = Qwen3Dense8BConfig()
        assert dense.mlp_cfg.intermediate_size == dense.intermediate_size == 12288
        assert dense.norm_cfg.eps == dense.rms_norm_eps == 1e-6
        assert dense.to_dense_mlp_config() == dense.mlp_cfg.model_copy(update={"hidden_size": dense.hidden_size})
        assert dense.to_rms_norm_config() == dense.norm_cfg.model_copy(update={"hidden_size": dense.hidden_size})
        dense_layer_cfg = dense.layer_config(0, "full_attention")
        assert isinstance(dense_layer_cfg, StandardDecoderLayerConfig)
        assert dense_layer_cfg.attention is dense.attention
        assert dense_layer_cfg.mlp_cfg == dense.to_dense_mlp_config()
        assert dense_layer_cfg.moe_ffn_cfg is None

        moe = Qwen3MoE30BA3Config()
        assert moe.moe_ffn_cfg.n_routed_experts == moe.n_routed_experts == 128
        assert moe.moe_ffn_cfg.moe_intermediate_size == moe.moe_intermediate_size == 768
        assert moe.moe_ffn_cfg.router_config is moe.router
        assert moe.to_moe_ffn_config() == moe.moe_ffn_cfg.model_copy(update={"hidden_size": moe.hidden_size})
        moe_layer_cfg = moe.layer_config(0, "full_attention")
        assert moe_layer_cfg.moe_ffn_cfg == moe.to_moe_ffn_config() and moe_layer_cfg.mlp_cfg is None

        v41 = DeepseekV41Config()
        assert v41.norm_cfg.eps == v41.rms_norm_eps == 1e-20
        assert v41.mlp_cfg.intermediate_size == v41.intermediate_size == 2304
        assert v41.moe_ffn_cfg.moe_intermediate_size == 2304 and v41.moe_ffn_cfg.n_routed_experts == 384
        assert v41.moe_ffn_cfg.swiglu_limit == v41.swiglu_limit == 10.0
        assert v41.moe_ffn_cfg.moe_act_fn_cfg is v41.moe_act_fn_cfg
        glm53 = Glm53TextMoEConfig()
        assert glm53.moe_ffn_cfg.router_config is glm53.router
        assert glm53.moe_ffn_cfg.swiglu_limit == glm53.swiglu_limit == 10.0
        assert glm53.to_rms_norm_config().cast_before_affine is True
        glm53_layer_cfg = glm53.layer_config(0, "full_attention", is_moe=False)
        assert glm53_layer_cfg.norm_cfg == glm53.to_rms_norm_config()
        assert glm53_layer_cfg.norm_cfg.cast_before_affine is True
