"""``model_hf`` 单遍导出报告、作用域量化清理、家族 config 导出钩子与 stacked_3d_in_out 往返测试。

- TestF2ExportReportAndScopedQuantCleanup
  - test_mhc_scale FP32 hc_attn.scale / hc_ffn.scale 普通浮点参数不触发 quantization_config 误保留
  - test_paired_companion_scale_retains_quantization 真实成对 (base_weight, companion_scale) 报告保留量化配置
  - test_tower_keys collect_merged_hf_keys 保持各塔原名且跨塔重复键拒绝
  - test_vision_only_quantized_tower_scoped_cleanup 仅视觉塔量化导出时只清 text_config 量化配置并保留 vision_config
  - test_compose_save_hf_merged_report_and_duplicate_rejection ComposeCheckpointIO.save_hf 单份索引与重复键拦截
  - test_compose_export_hf_config_dict_cleans_quant_before_save_hf 首次 save_hf 前导出 config 也清理各作用域陈旧量化配置
- TestD6ConfigExportHooksAndRawHF
  - test_glm52_glm53_standard_minimal_hf_configs_parse Glm52/Glm53 解析标准 transformers 最小 HF dict 不报 KeyError
  - test_patch_hf_config_for_export_family_hooks Glm52/Glm53/V41 钩子按草稿权重更新 num_nextn_predict_layers 并清理 dspark_* 字段
  - test_export_hf_config_dict_and_saved_config_apply_patches standalone 与 Compose CheckpointIO 导出/保存 config 均内存调用真实钩子
- TestF9StandardAdapterStacked3DInOut
  - test_standard_adapter_stacked_3d_in_out_roundtrip 非对称 [E,H,2I]/[E,I,H] 原生 in_out 布局精确往返且 Qwen3VLTextMoE 直接用共享适配器
  - test_invalid_expert_layout_rejected 已移除的 stacked_3d_separate 与未知 expert_layout 在构造期抛 ValueError
- TestAsyncSaveContract
  - test_async_save_has_no_getattr_magic checkpoint_io 模块与 CheckpointIO 类均无 __getattr__ 魔法
"""

from __future__ import annotations

import ast
import contextlib
import json
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file
from test_hf_bindings_and_bijection import _build_compose, _TinyBackbone

import xtuner.v1.model_hf as model_hf_pkg
from xtuner.v1.model_core.base import BaseModel as CoreBaseModel
from xtuner.v1.model_core.compose import BaseComposeModel, TowerSpec
from xtuner.v1.model_core.types import XTunerBaseModelConfig
from xtuner.v1.model_hf import (
    CheckpointIO,
    ComposeCheckpointIO,
    ExportedWeightReport,
    StandardHFWeightAdapter,
    TowerExportReport,
    bind_compose_checkpoint_io,
    bind_hf_checkpoint_io,
)
from xtuner.v1.module.mtp import MTPConfig


ROOT = Path(__file__).resolve().parents[2]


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


class _ConfigHookTower(CoreBaseModel):
    """带真实家族 Config 的最小单参数塔，用于验证 CheckpointIO 导出配置钩子。"""

    def __init__(self, config: Any, *, prefix: str) -> None:
        super().__init__(config, checkpoint_io=None)
        self._hf_prefix = prefix
        self.proj = nn.Linear(4, 4, bias=False)

    def _model_hf_keys(self, key: str) -> list[str]:
        return [f"{self._hf_prefix}{key}"]


class _ConfigHookCompose(BaseComposeModel):
    """带真实 Compose Config 与单塔的最小组合模型，用于验证 ComposeCheckpointIO 配置钩子。"""

    def __init__(self, config: Any, tower: _ConfigHookTower) -> None:
        CoreBaseModel.__init__(self, config, checkpoint_io=None)
        self._tower = tower

    def named_towers(self) -> tuple[TowerSpec, ...]:
        return (
            TowerSpec("language_model", self._tower, "model-language", is_language=True, config_scope="text_config"),
        )


@contextlib.contextmanager
def _forbid_config_disk_reread():
    """Assert exported config is patched in memory without reading target config.json back."""
    original_read_text = Path.read_text

    def guarded_read_text(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "config.json":
            raise AssertionError("export must patch config.json in memory without disk re-read")
        return original_read_text(self, *args, **kwargs)

    with patch.object(Path, "read_text", guarded_read_text):
        yield


class TestF2ExportReportAndScopedQuantCleanup:
    """F2 单遍导出报告、mHC scale 防误判与多塔作用域量化清理。"""

    def test_mhc_scale(self, tmp_path: Path) -> None:
        # 验证 FP32 hc_attn.scale / hc_ffn.scale 作为常规模型参数导出时 paired_scale_keys 为空且清除陈旧 FP8 配置
        class _MHCModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
                self.hc_attn = nn.Module()
                self.hc_attn.scale = nn.Parameter(torch.ones(4, dtype=torch.float32))
                self.hc_ffn = nn.Module()
                self.hc_ffn.scale = nn.Parameter(torch.ones(4, dtype=torch.float32))
                self.body = nn.Linear(8, 8, bias=False)

        raw_cfg = {
            "model_type": "tiny_mhc",
            "quantization_config": {"quant_method": "fp8", "fmt": "e4m3"},
            "text_config": {"quantization_config": {"quant_method": "fp8"}},
        }
        model = _MHCModel()
        cio = CheckpointIO(
            model,
            hf_weight_adapter=StandardHFWeightAdapter(prefix="model."),
            raw_hf_config=raw_cfg,
            config_scope="text_config",
        )
        model.bind_checkpoint_io(cio)

        report = model.save_hf(tmp_path / "out")
        assert isinstance(report, TowerExportReport)
        assert report.paired_scale_keys == frozenset() and not report.has_quantized_weights
        assert (
            report.dtypes["model.hc_attn.scale"] in ("torch.float32", "torch.bfloat16")
            and report.quantized_keys == frozenset()
        )
        # 报告与磁盘实际导出张量完全一致（单遍真实导出记录）
        disk_tensors = load_file(str(tmp_path / "out" / report.weight_map["model.hc_attn.scale"]))
        assert set(report.weight_map.keys()) == set(disk_tensors.keys())

        cfg = json.loads((tmp_path / "out" / "config.json").read_text(encoding="utf-8"))
        assert "quantization_config" not in cfg
        assert "quantization_config" not in cfg.get("text_config", {})
        exported_cfg = model_hf_pkg.export_hf_config_dict(raw_cfg, report)
        assert "quantization_config" not in exported_cfg

    def test_paired_companion_scale_retains_quantization(self, tmp_path: Path) -> None:
        # 验证存在成对 (base_weight, companion_scale) 的真实报告在导出 config 中保留量化配置
        paired_rep = TowerExportReport(
            tower_name="text",
            config_scope="text_config",
            weight_map={"model.body.weight": "s.safetensors", "model.body.scale": "s.safetensors"},
            quantized_keys=frozenset({"model.body.weight"}),
            paired_scale_keys=frozenset({"model.body.scale"}),
        )
        raw_cfg = {"text_config": {"quantization_config": {"quant_method": "fp8"}}}
        from xtuner.v1.model_hf.checkpoint_io import _apply_scoped_quantization_cleanup

        cleaned = _apply_scoped_quantization_cleanup(dict(raw_cfg), paired_rep)
        assert cleaned["text_config"]["quantization_config"] == {"quant_method": "fp8"}

        # 仅有名字含 .scale 但缺基底配对的杂散键不被视为量化导出
        unpaired_rep = TowerExportReport(
            tower_name="text",
            config_scope="text_config",
            weight_map={"model.hc_attn.scale": "s.safetensors"},
            paired_scale_keys=frozenset(),
        )
        # TowerExportReport.paired_scale_keys 由服务计算；直接验证 build_tower_export_report 只匹配成对键
        model = _TinyBackbone()
        cio = bind_hf_checkpoint_io(model, adapter=StandardHFWeightAdapter(prefix="model."))
        model.hc_attn = nn.Module()
        model.hc_attn.scale = nn.Parameter(torch.ones(2, dtype=torch.float32))
        cio.init_load_spec()
        built = cio.build_tower_export_report(["model.hc_attn.scale", "model.other.scale"])
        assert built.paired_scale_keys == frozenset()
        _ = unpaired_rep

    def test_tower_keys(self) -> None:
        # 验证多塔 collect_merged_hf_keys 保留各塔真实 HF 前缀且跨塔重名抛 ValueError
        compose = _build_compose(vision_prefix="model.visual.")
        merged = compose.collect_merged_hf_keys()
        assert "model.visual.blocks.0.weight" in merged
        assert all(v in ("language_model", "vision_tower", "multi_modal_projector") for v in merged.values())
        assert all("model-vision." not in k for k in merged)

        bad = _build_compose(vision_prefix="model.language_model.")
        with pytest.raises(ValueError, match="Duplicate HF weight key"):
            bad.collect_merged_hf_keys()

    def test_vision_only_quantized_tower_scoped_cleanup(self) -> None:
        # 验证仅视觉塔有成对量化权重时 _apply_scoped_quantization_cleanup 删 text_config 而留 vision_config
        compose = _build_compose(vision_quant={"quant_method": "fp8"})
        raw_cfg = {
            "quantization_config": {"quant_method": "fp8"},
            "text_config": {"quantization_config": {"quant_method": "fp8"}},
            "vision_config": {"quantization_config": {"quant_method": "fp8"}},
        }
        compose_cio = compose._require_checkpoint_io()
        assert isinstance(compose_cio, ComposeCheckpointIO)

        # 直接构造视觉塔有成对量化记录、文本塔纯 BF16 的报告
        text_rep = TowerExportReport(tower_name="language_model", config_scope="text_config")
        vision_rep = TowerExportReport(
            tower_name="vision_tower",
            config_scope="vision_config",
            quantized_keys=frozenset({"model.visual.blocks.0.weight"}),
            paired_scale_keys=frozenset({"model.visual.blocks.0.scale"}),
        )
        merged_report = ExportedWeightReport(
            weight_map={"model.visual.blocks.0.weight": "a.safetensors"},
            quantized_keys_by_scope={"vision_config": vision_rep.quantized_keys},
            paired_scale_keys_by_scope={"vision_config": vision_rep.paired_scale_keys},
            tower_reports=(text_rep, vision_rep),
        )
        out_cfg = compose_cio.export_hf_config_dict(merged_report, source_raw_config=raw_cfg)
        assert "quantization_config" not in out_cfg["text_config"]
        assert "quantization_config" not in out_cfg
        assert out_cfg["vision_config"]["quantization_config"] == {"quant_method": "fp8"}

    def test_compose_save_hf_merged_report_and_duplicate_rejection(self, tmp_path: Path) -> None:
        # 验证 bind_compose_checkpoint_io 绑定后 ComposeCheckpointIO.save_hf 合并各塔报告并写单份 index.json
        compose = _build_compose()
        compose_cio = bind_compose_checkpoint_io(compose, raw_hf_config={"model_type": "tiny_vlm"})
        assert compose._require_checkpoint_io() is compose_cio

        out_dir = tmp_path / "compose_ckpt"
        report = compose.save_hf(out_dir)
        assert isinstance(report, ExportedWeightReport)
        index = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        assert index["weight_map"] == report.weight_map
        assert len(report.tower_reports) == 3
        for hk in (
            "model.language_model.blocks.0.weight",
            "model.visual.blocks.0.weight",
            "model.aligner.blocks.0.weight",
        ):
            assert hk in report.weight_map

        # 跨塔导出相同 HF 键时 save_hf 拦截且不静默覆盖
        dup_compose = _build_compose(vision_prefix="model.language_model.")
        with pytest.raises(ValueError, match="Duplicate HF weight key"):
            dup_compose.save_hf(tmp_path / "dup_ckpt")

    def test_compose_export_hf_config_dict_cleans_quant_before_save_hf(self) -> None:
        # 验证 Compose 从未 save_hf 时导出 config 也按计划权重清理各作用域陈旧 quantization_config
        raw_cfg = {
            "model_type": "tiny_vlm",
            "quantization_config": {"quant_method": "fp8"},
            "text_config": {"quantization_config": {"quant_method": "fp8"}},
            "vision_config": {"quantization_config": {"quant_method": "fp8"}},
        }
        compose = _build_compose()
        compose_cio = bind_compose_checkpoint_io(compose, raw_hf_config=raw_cfg)
        assert compose_cio.last_export_report is None
        cleaned = compose_cio.export_hf_config_dict()
        assert cleaned["model_type"] == "tiny_vlm"
        assert "quantization_config" not in cleaned
        assert "quantization_config" not in cleaned["text_config"]
        assert "quantization_config" not in cleaned["vision_config"]
        assert raw_cfg["quantization_config"] == {"quant_method": "fp8"}


class TestD6ConfigExportHooksAndRawHF:
    """D6 ``patch_hf_config_for_export``、导出 config 写盘与标准最小 HF config 解析行为。"""

    def test_glm52_glm53_standard_minimal_hf_configs_parse(self) -> None:
        # 验证 Glm52MoEConfig/Glm53TextMoEConfig 可解析标准 transformers save_pretrained 最小 dict（缺 scoring_func/扁 linear 键）
        from transformers import Glm5NextTextConfig
        from transformers.models.glm_moe_dsa import GlmMoeDsaConfig
        from xtuner.v1.model.glm52 import Glm52MoEConfig
        from xtuner.v1.model.glm53 import Glm53TextMoEConfig

        glm52 = Glm52MoEConfig.from_hf(GlmMoeDsaConfig().to_dict())
        assert glm52.router.scoring_func == "sigmoid"
        assert glm52.index_share_for_mtp_iteration is True
        assert glm52.mtp_config is None

        glm53_raw = Glm5NextTextConfig().to_dict()
        glm53 = Glm53TextMoEConfig.from_hf(glm53_raw)
        assert glm53.router.scoring_func == "sigmoid"
        assert glm53.first_k_dense_replace == 3
        assert glm53.eos_token_id == 154820
        assert glm53.linear_attention is not None
        assert glm53.linear_attention.num_heads == 64
        assert glm53.linear_attention.head_dim == 128
        assert glm53.linear_attention.conv_kernel_size == 4
        assert glm53.linear_attention.gate_lower_bound == -5.0

        # 同时兼容持久化 checkpoint 的嵌套 linear_attn_config 形态
        nested = json.loads(json.dumps(glm53_raw))
        for key in ("linear_num_heads", "linear_head_dim", "linear_conv_kernel_dim", "linear_lower_bound"):
            nested.pop(key, None)
        nested["linear_attn_config"] = {
            "num_heads": 16,
            "head_dim": 64,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -2.0,
        }
        glm53_nested = Glm53TextMoEConfig.from_hf(nested)
        assert glm53_nested.linear_attention is not None
        assert glm53_nested.linear_attention.num_heads == 16
        assert glm53_nested.linear_attention.head_dim == 64
        assert glm53_nested.linear_attention.gate_lower_bound == -2.0

    def test_patch_hf_config_for_export_family_hooks(self) -> None:
        # 验证 Glm52/Glm53/V41 配置钩子在有/无草稿权重时准确更新 num_nextn_predict_layers 并清理 dspark_* 字段
        from transformers.models.glm_moe_dsa import GlmMoeDsaConfig
        from xtuner.v1.model.deepseek_v41 import DeepseekV41BaseConfig, DeepseekV41Config
        from xtuner.v1.model.glm52 import Glm52MoEConfig
        from xtuner.v1.model.glm53 import Glm53BaseConfig, Glm53TextMoEConfig

        glm52_cfg = Glm52MoEConfig.from_hf(GlmMoeDsaConfig().to_dict())
        disabled_raw = {"num_nextn_predict_layers": 2, "keep": 42}
        glm52_cfg.patch_hf_config_for_export(
            disabled_raw, TowerExportReport(tower_name="language_model", weight_map={"model.layers.0.weight": "shard"})
        )
        assert disabled_raw == {"num_nextn_predict_layers": 0, "keep": 42}

        draft_cfg = glm52_cfg.model_copy(update={"mtp_config": MTPConfig(num_layers=2, share_weights=True)})
        draft_raw = {"num_nextn_predict_layers": 0, "keep": 42}
        draft_cfg.patch_hf_config_for_export(
            draft_raw,
            TowerExportReport(
                tower_name="language_model",
                weight_map={f"model.layers.{draft_cfg.num_hidden_layers}.norm.weight": "shard"},
            ),
        )
        assert draft_raw == {"num_nextn_predict_layers": 2, "keep": 42}

        glm53_text_cfg = Glm53TextMoEConfig()
        glm53_raw = {"text_config": {"num_nextn_predict_layers": 1, "keep": 5}, "vision_config": {"keep": 1}}
        glm53_text_cfg.patch_hf_config_for_export(
            glm53_raw,
            TowerExportReport(
                tower_name="language_model",
                weight_map={"model.language_model.layers.0.weight": "shard"},
            ),
        )
        assert glm53_raw["text_config"] == {"num_nextn_predict_layers": 0, "keep": 5}
        assert glm53_raw["vision_config"] == {"keep": 1}

        glm53_draft_raw = {"text_config": {"num_nextn_predict_layers": 0, "keep": 5}}
        glm53_text_cfg.patch_hf_config_for_export(
            glm53_draft_raw,
            TowerExportReport(
                tower_name="language_model",
                weight_map={f"model.language_model.layers.{glm53_text_cfg.num_hidden_layers}.norm.weight": "shard"},
            ),
        )
        assert glm53_draft_raw["text_config"]["num_nextn_predict_layers"] == 1

        glm53_base_cfg = Glm53BaseConfig()
        glm53_base_raw = {"text_config": {"num_nextn_predict_layers": 1}, "vision_config": {"keep": 1}}
        glm53_base_cfg.patch_hf_config_for_export(
            glm53_base_raw,
            TowerExportReport(
                tower_name="language_model",
                weight_map={"model.language_model.layers.0.weight": "shard"},
            ),
        )
        assert glm53_base_raw == {"text_config": {"num_nextn_predict_layers": 0}, "vision_config": {"keep": 1}}

        v41_cfg = DeepseekV41Config.from_hf(_tiny_dsv41_raw(64))
        v41_raw = {
            "model_type": "deepseek_v41",
            "text_config": {
                "num_nextn_predict_layers": 3,
                "dspark_block_size": 5,
                "dspark_target_layer_ids": [1, 2],
                "keep": 42,
            },
            "vision_config": {"hidden_size": 16},
        }
        v41_cfg.patch_hf_config_for_export(
            v41_raw,
            TowerExportReport(tower_name="language_model", weight_map={"layers.0.attn.weight": "shard"}),
        )
        assert v41_raw == {
            "model_type": "deepseek_v41",
            "text_config": {"num_nextn_predict_layers": 0, "keep": 42},
            "vision_config": {"hidden_size": 16},
        }

        v41_draft_raw = {
            "model_type": "deepseek_v41",
            "text_config": {"num_nextn_predict_layers": 0, "dspark_block_size": 5, "keep": 42},
        }
        v41_cfg.patch_hf_config_for_export(
            v41_draft_raw,
            TowerExportReport(
                tower_name="language_model",
                weight_map={"mtp.0.norm.weight": "shard", "mtp.1.norm.weight": "shard"},
            ),
        )
        assert v41_draft_raw["text_config"] == {
            "num_nextn_predict_layers": 2,
            "dspark_block_size": 5,
            "keep": 42,
        }

        v41_base_cfg = DeepseekV41BaseConfig(text_config=v41_cfg)
        v41_base_raw = json.loads(json.dumps(v41_raw))
        v41_base_raw["text_config"]["num_nextn_predict_layers"] = 3
        v41_base_raw["text_config"]["dspark_target_layer_ids"] = [1, 2]
        v41_base_cfg.patch_hf_config_for_export(
            v41_base_raw,
            TowerExportReport(tower_name="language_model", weight_map={"layers.0.attn.weight": "shard"}),
        )
        assert v41_base_raw["text_config"] == {"num_nextn_predict_layers": 0, "keep": 42}
        assert v41_base_raw["vision_config"] == {"hidden_size": 16}

    def test_export_hf_config_dict_and_saved_config_apply_patches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 standalone CheckpointIO 与 ComposeCheckpointIO 的 export_hf_config_dict/save_hf 均在写 config.json 前内存调用真实家族钩子
        from transformers.models.glm_moe_dsa import GlmMoeDsaConfig
        from xtuner.v1.model.deepseek_v41 import DeepseekV41BaseConfig, DeepseekV41Config
        from xtuner.v1.model.glm52 import Glm52MoEConfig
        from xtuner.v1.model.glm53 import Glm53BaseConfig, Glm53TextMoEConfig

        def save_and_check_standalone(
            config_cls: Any,
            config: Any,
            raw: dict[str, Any],
            prefix: str,
            expected_key: str,
            expected_text_config: dict[str, Any] | None,
            expected_root: dict[str, Any] | None,
        ) -> None:
            tower = _ConfigHookTower(config.model_copy(update={"compile_cfg": False}), prefix=prefix)
            cio = bind_hf_checkpoint_io(
                tower,
                adapter=StandardHFWeightAdapter(prefix=prefix),
                raw_hf_config=raw,
            )
            cio.init_load_spec()
            out = tmp_path / f"standalone_{config_cls.__name__}"
            with monkeypatch.context(), _forbid_config_disk_reread():
                exported = cio.export_hf_config_dict(source_raw_config=raw)
                check_cfg(exported, expected_key, expected_text_config, expected_root)
                tower.save_hf(out)
            saved = json.loads((out / "config.json").read_text(encoding="utf-8"))
            check_cfg(saved, expected_key, expected_text_config, expected_root)

        def check_cfg(
            cfg: dict[str, Any],
            expected_key: str,
            expected_text_config: dict[str, Any] | None,
            expected_root: dict[str, Any] | None,
        ) -> None:
            if expected_text_config is not None:
                assert cfg["text_config"] == expected_text_config
            if expected_root is not None:
                for key, value in expected_root.items():
                    assert cfg.get(key) == value, (expected_key, key, cfg)

        glm52_cfg = Glm52MoEConfig.from_hf(GlmMoeDsaConfig().to_dict())
        save_and_check_standalone(
            Glm52MoEConfig,
            glm52_cfg,
            {"model_type": "glm_moe_dsa", "num_nextn_predict_layers": 2},
            "model.",
            "glm52",
            None,
            {"num_nextn_predict_layers": 0},
        )

        save_and_check_standalone(
            Glm53TextMoEConfig,
            Glm53TextMoEConfig(),
            {
                "model_type": "glm5_next_text",
                "text_config": {"num_nextn_predict_layers": 1, "keep": 5},
            },
            "model.language_model.",
            "glm53_text",
            {"num_nextn_predict_layers": 0, "keep": 5},
            None,
        )
        v41_cfg = DeepseekV41Config.from_hf(_tiny_dsv41_raw(64))
        save_and_check_standalone(
            DeepseekV41Config,
            v41_cfg,
            {
                "model_type": "deepseek_v41",
                "text_config": {
                    "num_nextn_predict_layers": 3,
                    "dspark_block_size": 5,
                    "dspark_target_layer_ids": [1, 2],
                    "keep": 42,
                },
            },
            "model.language_model.",
            "deepseek_v41",
            {"num_nextn_predict_layers": 0, "keep": 42},
            None,
        )

        def save_and_check_compose(
            compose_cfg: Any,
            tower_cfg: Any,
            raw: dict[str, Any],
            name: str,
            expected_text_config: dict[str, Any],
            expected_vision_config: dict[str, Any] | None = None,
        ) -> None:
            tower = _ConfigHookTower(
                tower_cfg.model_copy(update={"compile_cfg": False}), prefix="model.language_model."
            )
            tower_cio = bind_hf_checkpoint_io(
                tower,
                adapter=StandardHFWeightAdapter(prefix="model.language_model."),
                raw_hf_config=raw,
            )
            tower_cio.init_load_spec()
            compose = _ConfigHookCompose(compose_cfg.model_copy(update={"compile_cfg": False}), tower)
            compose_cio = bind_compose_checkpoint_io(compose, raw_hf_config=raw)
            out = tmp_path / f"compose_{name}"
            with monkeypatch.context(), _forbid_config_disk_reread():
                exported = compose_cio.export_hf_config_dict(source_raw_config=raw)
                assert exported["text_config"] == expected_text_config
                compose.save_hf(out)
            saved = json.loads((out / "config.json").read_text(encoding="utf-8"))
            assert saved["text_config"] == expected_text_config
            if expected_vision_config is not None:
                assert exported["vision_config"] == expected_vision_config
                assert saved["vision_config"] == expected_vision_config

        save_and_check_compose(
            Glm53BaseConfig(),
            Glm53TextMoEConfig(),
            {
                "model_type": "glm5_next",
                "text_config": {"num_nextn_predict_layers": 1, "keep": 5},
                "vision_config": {"keep": 1},
            },
            "glm53_base",
            {"num_nextn_predict_layers": 0, "keep": 5},
            {"keep": 1},
        )
        save_and_check_compose(
            DeepseekV41BaseConfig(text_config=v41_cfg),
            v41_cfg,
            {
                "model_type": "deepseek_v41",
                "text_config": {
                    "num_nextn_predict_layers": 3,
                    "dspark_block_size": 5,
                    "dspark_target_layer_ids": [1, 2],
                    "keep": 42,
                },
                "vision_config": {"hidden_size": 16},
            },
            "deepseek_v41_base",
            {"num_nextn_predict_layers": 0, "keep": 42},
            {"hidden_size": 16},
        )


class TestF9StandardAdapterStacked3DInOut:
    """F9 共享适配器原生 stacked_3d_in_out 布局与 Qwen3-VL 直接复用。"""

    def test_standard_adapter_stacked_3d_in_out_roundtrip(self) -> None:
        # 验证 stacked_3d_in_out 非对称 [E,H,2I]/[E,I,H] 精确往返且 Qwen3VLTextMoE 直接使用 StandardHFWeightAdapter
        adapter = StandardHFWeightAdapter(
            prefix="model.language_model.",
            expert_layout="stacked_3d_in_out",
            n_routed_experts=2,
        )
        assert adapter.to_hf_key_list("layers.0.mlp.experts.fused_w1w3.weight") == [
            "model.language_model.layers.0.mlp.experts.gate_up_proj"
        ]
        assert adapter.to_hf_key_list("layers.0.mlp.experts.fused_w2.weight") == [
            "model.language_model.layers.0.mlp.experts.down_proj"
        ]

        gate_up_hf = torch.arange(2 * 3 * 8, dtype=torch.float32).reshape(2, 3, 8)
        gate_up_canonical = adapter.hf_tensor_to_canonical("layers.0.mlp.experts.fused_w1w3.weight", gate_up_hf)
        assert gate_up_canonical.shape == (16, 3)
        assert torch.equal(gate_up_canonical, gate_up_hf.transpose(1, 2).flatten(0, 1))
        gate_up_saved = adapter.param_to_safetensor(
            gate_up_canonical, "model.language_model.layers.0.mlp.experts.gate_up_proj"
        )
        assert gate_up_saved.shape == (2, 3, 8)
        assert torch.equal(gate_up_saved, gate_up_hf)

        down_hf = torch.arange(2 * 4 * 3, dtype=torch.float32).reshape(2, 4, 3) + 100
        down_canonical = adapter.hf_tensor_to_canonical("layers.0.mlp.experts.fused_w2.weight", down_hf)
        assert down_canonical.shape == (6, 4)
        assert torch.equal(down_canonical, down_hf.transpose(1, 2).flatten(0, 1))
        down_saved = adapter.param_to_safetensor(down_canonical, "model.language_model.layers.0.mlp.experts.down_proj")
        assert down_saved.shape == (2, 4, 3)
        assert torch.equal(down_saved, down_hf)

        from xtuner.v1.model.qwen3 import Qwen3MoEConfig
        from xtuner.v1.model.qwen3_vl.text_moe import Qwen3VLTextMoE
        from xtuner.v1.module.attention import MHAConfig
        from xtuner.v1.module.router import GreedyRouterConfig

        cfg = Qwen3MoEConfig(  # type: ignore[call-arg]
            vocab_size=64,
            max_position_embeddings=64,
            pad_token_id=0,
            bos_token_id=0,
            eos_token_id=1,
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            attention=MHAConfig(
                num_attention_heads=2, num_key_value_heads=2, head_dim=16, attn_impl="eager_attention"
            ),
            n_routed_experts=2,
            n_shared_experts=0,
            num_experts_per_tok=1,
            moe_intermediate_size=16,
            first_k_dense_replace=1,
            router=GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
            balancing_loss_cfg=None,
            z_loss_cfg=None,
            compile_cfg=False,
            mtp_config=None,
        )
        model = Qwen3VLTextMoE(cfg)
        model_adapter = model._require_checkpoint_io().hf_weight_adapter
        assert type(model_adapter) is StandardHFWeightAdapter
        assert model_adapter.expert_layout == "stacked_3d_in_out"
        assert model_adapter.prefix == "model.language_model."

    def test_invalid_expert_layout_rejected(self) -> None:
        # 验证已移除的 stacked_3d_separate 与未知 expert_layout 在构造期立即抛 ValueError
        from xtuner.v1.model_hf import MTPKeyRule

        with pytest.raises(ValueError, match="stacked_3d_separate"):
            StandardHFWeightAdapter(expert_layout=cast(Any, "stacked_3d_separate"))
        with pytest.raises(ValueError, match="unknown_layout"):
            StandardHFWeightAdapter(expert_layout=cast(Any, "unknown_layout"))
        with pytest.raises(ValueError, match="bad_mtp_layout"):
            MTPKeyRule(mode="mtp_prefix", mtp_expert_layout=cast(Any, "bad_mtp_layout"))


class TestAsyncSaveContract:
    """``model_hf.checkpoint_io`` 无 ``__getattr__`` 反射魔法契约测试。"""

    def test_async_save_has_no_getattr_magic(self) -> None:
        # checkpoint_io 模块与 CheckpointIO 类均不定义 __getattr__ 魔法
        import xtuner.v1.model_hf.checkpoint_io as checkpoint_io_mod

        tree = ast.parse((ROOT / "xtuner/v1/model_hf/checkpoint_io.py").read_text(encoding="utf-8"))
        assert not any(isinstance(node, ast.FunctionDef) and node.name == "__getattr__" for node in ast.walk(tree))
        assert "__getattr__" not in checkpoint_io_mod.__dict__
        assert "__getattr__" not in vars(checkpoint_io_mod.CheckpointIO)
