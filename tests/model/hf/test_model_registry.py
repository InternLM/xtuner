"""``xtuner/v1/model/registry.py`` 静态 ``match`` 按需导入、输入形态路由与 AST 卫生契约测试。

- TestModelRegistryD2
  - test_fresh_process_on_demand_import_isolation 新子进程仅导入 model.registry 时零 HF/零家族加载，解析 qwen3 只加载单家族
  - test_model_registry_string_reflection_rejected_and_synthetic_new_family_lazy ModelRegistry 拒绝字符串反射且新模型分支按需导入
  - test_registry_path_str_dict_and_enable_mtp_resolution Path/str/dict/JSON 输入均解析到预期 Config 且透传 enable_mtp
  - test_enable_mtp_keyword_compat_on_non_mtp_models 非 MTP 模型显式 enable_mtp=False 兼容、enable_mtp=True 抛明确 TypeError
  - test_custom_named_json_config_file_staged 非 config.json 命名的自定义 JSON 文件（含带空白 str 路径）直接解析并保留父目录
  - test_four_vlm_model_types_from_hf 4 个 VLM model_type 均经真实 from_hf 解析（registry 零 NotImplementedError）
  - test_v41_engram_fail_fast_and_custom_json_build DeepseekV4.1 Engram 无持久目录/显式 tokenizer_path 即时报错，自定义 JSON 可构建
  - test_every_supported_model_type_resolves_expected_class registry 支持的全部 model_type 均解析到预期 Config 类
  - test_registry_ast_static_match_hygiene model_registry.py AST 零顶层家族导入、零 AutoConfig/importlib/pydoc、静态 match 分支内单家族导入
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from tokenizers import Tokenizer, models

import xtuner.v1.model as model_pkg
import xtuner.v1.model.registry as registry_pkg
from transformers import PreTrainedTokenizerFast
from transformers.models.qwen2 import Qwen2Config as HFQwen2Config
from transformers.models.qwen3 import Qwen3Config as HFQwen3Config
from transformers.models.qwen3_moe import Qwen3MoeConfig as HFQwen3MoeConfig
from xtuner.v1.model.deepseek_v3 import DeepSeekV3Config
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
from xtuner.v1.model.glm52 import Glm52MoEConfig
from xtuner.v1.model.glm53 import Glm53BaseConfig, Glm53TextMoEConfig
from xtuner.v1.model.gpt_oss import GptOssConfig
from xtuner.v1.model.intern_s1 import (
    InternS1BaseConfig,
)
from xtuner.v1.model.internvl import (
    InternVLBaseConfig,
)
from xtuner.v1.model.qwen2 import Qwen2DenseConfig
from xtuner.v1.model.qwen3 import (
    Qwen3DenseConfig,
    Qwen3MoEConfig,
    Qwen3MoEFoPEConfig,
)
from xtuner.v1.model.qwen3_5 import (
    Qwen3_5_BaseConfig,
)
from xtuner.v1.model.qwen3_vl import (
    Qwen3VLBaseConfig,
)
from xtuner.v1.model.registry import ModelRegistry, get_model_config_from_hf, resolve_model_config_cls


ROOT = Path(__file__).resolve().parents[3]


def _tiny_dsv41_raw(vocab_size: int = 64, *, with_engram: bool = False, with_mtp: bool = False) -> dict[str, Any]:
    text: dict[str, Any] = {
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
        "engram_max_ngram_size": 4,
        "engram_vocab_size": 11,
        "engram_n_heads": 2,
        "engram_head_dim": 4,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": 6,
        "initializer_range": 0.02,
    }
    if with_engram:
        text.update({"engram_layer_ids": [1], "engram_num_embeddings": [113]})
    if with_mtp:
        text.update(
            {
                "compress_ratios": [*text["compress_ratios"], 0, 0, 0],
                "num_nextn_predict_layers": 3,
                "dspark_block_size": 5,
                "dspark_noise_token_id": max(vocab_size - 1, 0),
                "dspark_target_layer_ids": [3, 4, 5],
                "dspark_markov_rank": 4,
                "dspark_n_routed_experts": 2,
                "dspark_num_experts_per_tok": 2,
            }
        )
    return {"model_type": "deepseek_v41", "pad_token_id": 2, "eos_token_id": 1, "text_config": text}


def _tiny_wordlevel_tokenizer() -> PreTrainedTokenizerFast:
    vocab = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="[UNK]")), unk_token="[UNK]"
    )


def _write_tiny_dsv41_dir(
    directory: Path, *, vocab_size: int = 64, with_engram: bool = False, with_mtp: bool = False
) -> Path:
    directory.mkdir(parents=True)
    (directory / "config.json").write_text(
        json.dumps(_tiny_dsv41_raw(vocab_size, with_engram=with_engram, with_mtp=with_mtp)),
        encoding="utf-8",
    )
    _tiny_wordlevel_tokenizer().save_pretrained(directory)
    return directory


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["TMPDIR"] = "/tmp"
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


EXPECTED_MODEL_TYPE_TO_CONFIG = {
    "qwen2": Qwen2DenseConfig,
    "qwen3": Qwen3DenseConfig,
    "qwen3_moe": Qwen3MoEConfig,
    "qwen3_moe_fope": Qwen3MoEFoPEConfig,
    "qwen3_vl": Qwen3VLBaseConfig,
    "qwen3_vl_moe": Qwen3VLBaseConfig,
    "qwen3_5": Qwen3_5_BaseConfig,
    "qwen3_5_moe": Qwen3_5_BaseConfig,
    "deepseek_v3": DeepSeekV3Config,
    "deepseek_v41": DeepseekV41Config,
    "deepseek_v41_text": DeepseekV41Config,
    "gpt_oss": GptOssConfig,
    "glm_moe_dsa": Glm52MoEConfig,
    "glm5_next": Glm53BaseConfig,
    "glm5_next_text": Glm53TextMoEConfig,
    "internvl": InternVLBaseConfig,
    "interns1": InternS1BaseConfig,
}

LEGACY_SUPPORTED_MODEL_TYPES = {
    "deepseek_v41",
    "qwen3_moe",
    "qwen3_moe_fope",
    "qwen2",
    "qwen3",
    "gpt_oss",
    "deepseek_v3",
    "glm_moe_dsa",
    "glm5_next",
}


class TestModelRegistryD2:
    """D2 静态 ``match`` registry 的按需导入、输入形态与字符串反射隔离行为。"""

    def test_fresh_process_on_demand_import_isolation(self, tmp_path: Path) -> None:
        # 验证新子进程导入 model.registry 时零 transformers/safetensors/model.hf/家族加载，解析 qwen3 不加载其余 10 族与 fla
        script = r"""
import importlib.abc
import sys

class _BlockFla(importlib.abc.MetaPathFinder):
    # 屏蔽可选依赖 fla，等价于未安装环境：验证解析 qwen3 不硬依赖 fla 且不加载它。
    def find_spec(self, fullname, path, target=None):
        if fullname == "fla" or fullname.startswith("fla."):
            raise ImportError(f"blocked optional dependency {fullname}")
        return None

sys.meta_path.insert(0, _BlockFla())
from xtuner.v1.model.registry import resolve_model_config_cls

ALL_FAMILIES = (
    "qwen2", "qwen3", "qwen3_vl", "qwen3_5", "deepseek_v3", "deepseek_v41",
    "gpt_oss", "glm52", "glm53", "intern_s1", "internvl",
)
OTHER_FAMILIES = tuple(f for f in ALL_FAMILIES if f != "qwen3")

for forbidden in ("transformers", "safetensors", "huggingface_hub", "xtuner.v1.model.hf"):
    assert forbidden not in sys.modules, f"importing model.registry eagerly loaded {forbidden}"
loaded_before = {
    name for name in sys.modules
    if any(name == f"xtuner.v1.model.{f}" or name.startswith(f"xtuner.v1.model.{f}.") for f in ALL_FAMILIES)
}
assert loaded_before == set(), f"importing model.registry eagerly loaded families: {sorted(loaded_before)}"

def family_modules():
    return {
        name for name in sys.modules
        if any(name == f"xtuner.v1.model.{f}" or name.startswith(f"xtuner.v1.model.{f}.") for f in OTHER_FAMILIES)
    }

cls = resolve_model_config_cls("qwen3")
assert cls.__name__ == "Qwen3DenseConfig"
assert "xtuner.v1.model.qwen3" in sys.modules
assert family_modules() == set(), f"resolving qwen3 loaded sibling families: {sorted(family_modules())}"
fla_modules = {name for name in sys.modules if name == "fla" or name.startswith("fla.")}
assert fla_modules == set(), f"resolving qwen3 loaded fla: {sorted(fla_modules)}"
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(ROOT),
            env=_subprocess_env(),
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert proc.returncode == 0, f"fresh-process D2 check failed:\n{proc.stdout}\n{proc.stderr}"

        # 旧入口 get_model_config_from_hf 仍通过 Path/str/dict 工作
        ckpt_dir = tmp_path / "qwen2_ckpt"
        ckpt_dir.mkdir()
        raw_qwen2 = HFQwen2Config(
            bos_token_id=1,
            eos_token_id=2,
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        ).to_dict()
        (ckpt_dir / "config.json").write_text(json.dumps(raw_qwen2), encoding="utf-8")
        cfg = get_model_config_from_hf(ckpt_dir)
        assert isinstance(cfg, Qwen2DenseConfig) and cfg.hidden_size == 32

    def test_model_registry_string_reflection_rejected_and_synthetic_new_family_lazy(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 ModelRegistry 拒绝字符串路径/字符串返回值，且未写入 __init__.py 的新模型分支绝不连带导入其他新模型包
        (tmp_path / "synthetic_new_family_a.py").write_text("class ConfigA:\n    pass\n", encoding="utf-8")
        (tmp_path / "synthetic_new_family_b.py").write_text("class ConfigB:\n    pass\n", encoding="utf-8")
        monkeypatch.syspath_prepend(str(tmp_path))
        sys.modules.pop("synthetic_new_family_a", None)
        sys.modules.pop("synthetic_new_family_b", None)

        def resolver(model_type: str):
            match model_type:
                case "synthetic_day0_a":
                    from synthetic_new_family_a import ConfigA

                    return ConfigA
                case "synthetic_day0_b":
                    from synthetic_new_family_b import ConfigB

                    return ConfigB
                case _:
                    raise ValueError(f"Unsupported model type: {model_type}")

        registry = ModelRegistry(resolver)
        assert "synthetic_new_family_a" not in sys.modules
        assert "synthetic_new_family_b" not in sys.modules

        cls_a = registry.resolve_config_cls("synthetic_day0_a")
        assert cls_a.__name__ == "ConfigA" and cls_a.__module__ == "synthetic_new_family_a"
        assert "synthetic_new_family_a" in sys.modules
        assert "synthetic_new_family_b" not in sys.modules

        cls_b = registry.resolve_config_cls("synthetic_day0_b")
        assert cls_b.__name__ == "ConfigB" and cls_b.__module__ == "synthetic_new_family_b"
        assert "synthetic_new_family_b" in sys.modules

        with pytest.raises(TypeError):
            ModelRegistry("xtuner.v1.model.qwen2:Qwen2DenseConfig")  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ModelRegistry(lambda _: "xtuner.v1.model.qwen2:Qwen2DenseConfig").resolve_config_cls("qwen2")
        with pytest.raises(TypeError):
            ModelRegistry(lambda _: 123).resolve_config_cls("qwen2")

    def test_registry_path_str_dict_and_enable_mtp_resolution(self, tmp_path: Path) -> None:
        # 验证 Path 目录/文件、str 目录/JSON 文本、dict 输入及 deepseek_v41 enable_mtp 透传均走真实 from_hf 生效
        qwen2_dir = tmp_path / "qwen2"
        qwen2_dir.mkdir()
        raw_qwen2 = HFQwen2Config(
            bos_token_id=1,
            eos_token_id=2,
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        ).to_dict()
        (qwen2_dir / "config.json").write_text(json.dumps(raw_qwen2), encoding="utf-8")

        for source in (qwen2_dir, qwen2_dir / "config.json", str(qwen2_dir), str(qwen2_dir / "config.json")):
            cfg = get_model_config_from_hf(source)
            assert isinstance(cfg, Qwen2DenseConfig) and cfg.hidden_size == 32

        dict_cfg = get_model_config_from_hf(raw_qwen2)
        json_str_cfg = get_model_config_from_hf(json.dumps(raw_qwen2))
        assert isinstance(dict_cfg, Qwen2DenseConfig) and isinstance(json_str_cfg, Qwen2DenseConfig)
        assert dict_cfg.hidden_size == 32 and json_str_cfg.hidden_size == 32

        raw_qwen3 = HFQwen3Config(
            bos_token_id=1,
            eos_token_id=2,
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        ).to_dict()
        assert isinstance(get_model_config_from_hf(raw_qwen3), Qwen3DenseConfig)
        raw_qwen3_moe = HFQwen3MoeConfig(
            bos_token_id=1,
            eos_token_id=2,
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=16,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
        ).to_dict()
        raw_qwen3_moe["head_dim"] = 8
        raw_qwen3_moe["max_window_layers"] = 2
        assert isinstance(get_model_config_from_hf(raw_qwen3_moe), Qwen3MoEConfig)

        raw_dsv41 = _tiny_dsv41_raw(64, with_engram=False, with_mtp=True)
        dsv41_dir = tmp_path / "dsv41"
        dsv41_dir.mkdir()
        (dsv41_dir / "config.json").write_text(json.dumps(raw_dsv41), encoding="utf-8")
        base_cfg = get_model_config_from_hf(dsv41_dir)
        mtp_cfg = get_model_config_from_hf(dsv41_dir, enable_mtp=True)
        mtp_dict_cfg = get_model_config_from_hf(raw_dsv41, enable_mtp=True)
        assert isinstance(base_cfg, DeepseekV41Config) and base_cfg.dspark is None
        assert isinstance(mtp_cfg, DeepseekV41Config) and mtp_cfg.dspark is not None and mtp_cfg.dspark.num_layers == 3
        assert isinstance(mtp_dict_cfg, DeepseekV41Config) and mtp_dict_cfg.dspark is not None
        assert model_pkg.get_model_config_from_hf is registry_pkg.get_model_config_from_hf

        with pytest.raises(ValueError, match="Unsupported model type"):
            get_model_config_from_hf({"model_type": "nonexistent_day0_model_xyz"})
        with pytest.raises(ValueError, match="model_type"):
            get_model_config_from_hf({"hidden_size": 32})

    def test_enable_mtp_keyword_compat_on_non_mtp_models(self, tmp_path: Path) -> None:
        # 验证非 MTP 模型显式传 enable_mtp=False 与 pre-C1 行为一致正常返回，传 enable_mtp=True 抛明确 TypeError
        qwen2_dir = tmp_path / "qwen2_mtp_kw"
        qwen2_dir.mkdir()
        raw_qwen2 = HFQwen2Config(
            bos_token_id=1,
            eos_token_id=2,
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        ).to_dict()
        (qwen2_dir / "config.json").write_text(json.dumps(raw_qwen2), encoding="utf-8")

        assert isinstance(get_model_config_from_hf(qwen2_dir, enable_mtp=False), Qwen2DenseConfig)
        assert isinstance(get_model_config_from_hf(str(qwen2_dir), enable_mtp=False), Qwen2DenseConfig)
        assert isinstance(get_model_config_from_hf(raw_qwen2, enable_mtp=False), Qwen2DenseConfig)
        assert isinstance(model_pkg.get_model_config_from_hf(qwen2_dir, enable_mtp=False), Qwen2DenseConfig)
        assert isinstance(
            ModelRegistry(resolve_model_config_cls).get_model_config_from_hf(qwen2_dir), Qwen2DenseConfig
        )

        with pytest.raises(TypeError) as exc_info:
            get_model_config_from_hf(qwen2_dir, enable_mtp=True)
        assert str(exc_info.value) == "Qwen2DenseConfig.from_hf does not support enable_mtp=True"
        with pytest.raises(TypeError, match="does not support enable_mtp=True"):
            model_pkg.get_model_config_from_hf(raw_qwen2, enable_mtp=True)

    def test_custom_named_json_config_file_staged(self, tmp_path: Path) -> None:
        # 验证非 config.json 命名的自定义 JSON 文件（含前后空白 str 路径与 deepseek_v41 enable_mtp）直接解析
        custom_dir = tmp_path / "custom"
        custom_dir.mkdir()
        raw_qwen2 = HFQwen2Config(
            bos_token_id=1,
            eos_token_id=2,
            vocab_size=128,
            hidden_size=48,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
        ).to_dict()
        custom_json = custom_dir / "my_qwen2.json"
        custom_json.write_text(json.dumps(raw_qwen2), encoding="utf-8")

        for source in (custom_json, str(custom_json), f"  {custom_json}  "):
            cfg = get_model_config_from_hf(source)
            assert isinstance(cfg, Qwen2DenseConfig) and cfg.hidden_size == 48

        custom_dsv41 = tmp_path / "custom_v41.json"
        custom_dsv41.write_text(json.dumps(_tiny_dsv41_raw(64, with_engram=False, with_mtp=True)), encoding="utf-8")
        v41_cfg = get_model_config_from_hf(custom_dsv41, enable_mtp=True)
        assert isinstance(v41_cfg, DeepseekV41Config) and v41_cfg.dspark is not None

    def test_four_vlm_model_types_from_hf(self) -> None:
        # 验证 4 个 VLM model_type 均经真实 from_hf 解析（无 NotImplementedError）并带回视觉/投影/文本配置
        qwen3_vl_raw = {
            "model_type": "qwen3_vl",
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
        cfg = get_model_config_from_hf(qwen3_vl_raw)
        assert isinstance(cfg, Qwen3VLBaseConfig)
        assert cfg.vision_config.depth == 2 and cfg.text_config.hidden_size == 16
        assert cfg.text_config.rope_parameters_cfg is not None
        assert cfg.text_config.rope_parameters_cfg.rope_type == "mrope_interleaved"  # type: ignore[attr-defined]
        assert cfg.projector_config.text_hidden_size == 16

        qwen3_vl_moe_raw = json.loads(json.dumps(qwen3_vl_raw))
        qwen3_vl_moe_raw["model_type"] = "qwen3_vl_moe"
        qwen3_vl_moe_raw["text_config"].update(
            {"num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 8, "norm_topk_prob": True}
        )
        assert isinstance(get_model_config_from_hf(qwen3_vl_moe_raw), Qwen3VLBaseConfig)

        qwen3_5_raw = {
            "model_type": "qwen3_5_moe",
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
        cfg35 = get_model_config_from_hf(qwen3_5_raw)
        assert isinstance(cfg35, Qwen3_5_BaseConfig)
        assert cfg35.projector_config.deepstack_visual_indexes == []
        linear_attention = cfg35.text_config.linear_attention
        assert linear_attention is not None and getattr(linear_attention, "conv_kernel_dim", None) == 4
        rope_cfg = cfg35.text_config.rope_parameters_cfg
        assert rope_cfg is not None and rope_cfg.rope_type == "mrope_interleaved"  # type: ignore[attr-defined]

        intern_vision = {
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
        }
        intern_text = {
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
        for model_type, config_key in (("interns1", "InternS1BaseConfig"), ("internvl", "InternVLBaseConfig")):
            raw = {
                "model_type": model_type,
                "image_token_id": 151671,
                "downsample_ratio": 0.5,
                "projector_hidden_act": "gelu",
                "vision_feature_layer": -1,
                "vision_config": intern_vision,
                "text_config": intern_text,
            }
            parsed = get_model_config_from_hf(raw)
            assert type(parsed).__name__ == config_key
            assert parsed.vision_config.image_size == (16, 16)
            assert parsed.vision_config.patch_size == (14, 14)
            if model_type == "interns1":
                assert parsed.text_config.hf_key_mapping == {r"^model\.": "model.language_model."}
            else:
                assert parsed.text_config.hf_key_mapping == {
                    r"^model\.": "language_model.model.",
                    r"^lm_head\.": "language_model.lm_head.",
                }

    def test_v41_engram_fail_fast_and_custom_json_build(self, tmp_path: Path) -> None:
        # 验证 DeepseekV4.1 带 Engram 时 raw dict 立即失败，自定义 JSON 文件按父目录解析 tokenizer 并可 build
        raw = _tiny_dsv41_raw(64, with_engram=True, with_mtp=False)
        with pytest.raises(
            ValueError,
            match="DeepseekV41Config with engram_layer_ids requires a persistent checkpoint directory or explicit tokenizer_path",
        ):
            get_model_config_from_hf(raw)

        directory = _write_tiny_dsv41_dir(tmp_path / "ckpt", vocab_size=64, with_engram=True, with_mtp=False)
        custom_json = directory / "custom_v41.json"
        custom_json.write_text(json.dumps(raw), encoding="utf-8")
        cfg = get_model_config_from_hf(custom_json)
        assert isinstance(cfg, DeepseekV41Config) and cfg.engram is not None
        assert cfg.engram.tokenizer_path == str(directory)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("torch.cuda.Stream", lambda *args, **kwargs: None)
            model = cfg.build()
        assert model is not None

        explicit = get_model_config_from_hf(raw, tokenizer_path=str(directory))
        assert explicit.engram is not None and explicit.engram.tokenizer_path == str(directory)
        assert _tiny_wordlevel_tokenizer() is not None

    def test_every_supported_model_type_resolves_expected_class(self) -> None:
        # 验证 registry 全部支持的 model_type 均解析到预期 Config 类且 100% 覆盖原 get_model_config_from_hf 支持集合
        assert LEGACY_SUPPORTED_MODEL_TYPES <= set(EXPECTED_MODEL_TYPE_TO_CONFIG)
        registry = ModelRegistry(resolve_model_config_cls)
        for model_type, expected_cls in EXPECTED_MODEL_TYPE_TO_CONFIG.items():
            assert resolve_model_config_cls(model_type) is expected_cls, model_type
            assert registry.resolve_config_cls(model_type) is expected_cls, model_type

    def test_registry_ast_static_match_hygiene(self) -> None:
        # 验证 model/registry.py 顶层零模型族/model.hf 导入、零 AutoConfig/importlib/pydoc/字符串反射且静态 match 各分支仅导入单一目标家族
        tree = ast.parse((ROOT / "xtuner/v1/model/registry.py").read_text(encoding="utf-8"))

        for top_node in tree.body:
            if isinstance(top_node, ast.ImportFrom):
                mod = top_node.module or ""
                if mod == "xtuner.v1.model" or mod.startswith("xtuner.v1.model."):
                    assert mod == "xtuner.v1.model.core" or mod.startswith("xtuner.v1.model.core."), mod
                assert top_node.names and all(a.name != "AutoConfig" for a in top_node.names)
            elif isinstance(top_node, ast.Import):
                for alias in top_node.names:
                    if alias.name == "xtuner.v1.model" or alias.name.startswith("xtuner.v1.model."):
                        assert alias.name == "xtuner.v1.model.core" or alias.name.startswith(
                            "xtuner.v1.model.core."
                        ), alias.name
                    assert not alias.name.startswith(("importlib", "pydoc"))

        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id not in ("AutoConfig", "importlib", "pydoc", "__getattr__")
            if isinstance(node, ast.Attribute):
                assert node.attr != "import_module"
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert not re.fullmatch(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+:[A-Za-z_]\w*", node.value)

        matches = [n for n in ast.walk(tree) if isinstance(n, ast.Match)]
        assert len(matches) == 1, "expected exactly one static match model_type: in registry.py"
        match_node = matches[0]
        assert isinstance(match_node.subject, ast.Name) and match_node.subject.id == "model_type"

        covered_model_types: set[str] = set()
        for case in match_node.cases:
            imports = [n for n in ast.walk(case) if isinstance(n, ast.ImportFrom)]
            case_values = {
                n.value.value
                for n in ast.walk(case.pattern)
                if isinstance(n, ast.MatchValue)
                and isinstance(n.value, ast.Constant)
                and isinstance(n.value.value, str)
            }
            if not case_values:
                # 兜底分支：拒绝未知 model_type，不做任何导入
                assert not imports
                assert any(isinstance(n, ast.Raise) for n in ast.walk(case))
                continue
            covered_model_types.update(case_values)
            families = set()
            for imp in imports:
                assert imp.level == 0 and imp.module and imp.module.startswith("xtuner.v1.model.")
                assert all(a.name != "AutoConfig" for a in imp.names)
                families.add(imp.module.split(".")[3])
            assert len(families) == 1, f"case mixes multiple families: {families}"
        assert covered_model_types == set(EXPECTED_MODEL_TYPE_TO_CONFIG)
