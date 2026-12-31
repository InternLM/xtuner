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
- TestF4CheckpointIOAndSequenceContextContracts
  - test_has_logical_rows_trims_padding_in_get_hf_param_and_iter_hf_buckets HasLogicalRows 在 get_hf_param 与 iter_hf_buckets 裁掉尾部对齐 padding
  - test_has_logical_rows_prepare_and_materialize_zero_padding HasLogicalRows 补零表经 from_hf 与 prepare/materialize 均只写有效行并清零尾部 padding
  - test_get_hf_param_preserves_float32_and_iter_layer_batches_respects_fp32_policy get_hf_param 保留请求 FP32 且 iter_layer_hf_batches 遵守 fp32_param_names
  - test_destroy_async_hf_resources_uses_public_child_api destroy_async_hf_resources 经公开子塔接口清理缓存而非触及双层私有属性
  - test_sequence_context_local_raw_input_ids_property SequenceContext.local_raw_input_ids 公开只读返回本地原始 input_ids
- TestCheckpointServiceNarrowQueries
  - test_exported_hf_keys_mapped_fallback_and_load_spec exported_hf_keys 未初始化时按映射纯读且初始化后与 load_spec 一致
  - test_has_fused_specs_and_compose_narrow_queries has_fused_specs 识别真实融合 LoadSpec 且 ComposeCheckpointIO 汇总各塔窄查询
  - test_no_load_spec_reflection_backdoors_in_callers HFWeightStreamService 声明流式窄方法且调用方不反射穿透内部字段
  - test_rank5_checkpoint_service_purity_and_rank6_stream_service Rank5 CheckpointService 不含 5 个流式方法而 HFWeightStreamService 声明并由单/多塔 CIO 实现
  - test_weight_iterator_rejects_non_stream_checkpoint_service WeightIterator 绑定纯 Rank-5 CheckpointService 或未绑服务时抛 RuntimeError
- TestF4ComposeCompileCfgIsolation
  - test_compose_compile_cfg_empty_dict_case3a 父级 compile_cfg={} 时 Compose 与各塔 compile_cfg 均为空且不改动输入子配置
  - test_parent_compile_cfg_overrides_child_defaults 父级 _compile_cfg 与显式子塔编译字典冲突时父级优先且不改动子配置
- TestD3SaveDTypeAndF6ComposeSave
  - test_save_hf_float32_and_invalid_dtype save_hf float32 落盘为 FP32 且非法 int32 抛 ValueError
  - test_async_save_float32_invalid_dtype_and_single_source_guard async_save_hf float32 落盘 FP32、int32 在建目录前抛 ValueError 且单塔无源仍拒绝
  - test_compose_without_config_source_sync_and_async_index 无配置源多塔同步/异步保存均写匹配 index 与分片且不写 config.json
  - test_compose_tower_hf_config_only_omits_config_json 仅子塔 config.hf_config 非 None 而根为 None 时同步/异步均省略 config.json 且 index 一致
  - test_compose_from_hf_preserves_aux_files_and_config_priority from_hf 后 save_hf/async_save_hf 保留附属文件与 config.json 且配置源严格根优先
  - test_compose_configless_from_hf_resave_omits_config_json 无配置源 checkpoint 经 from_hf 再保存仍不写空 config.json 且权重索引一致
  - test_hf_aux_copy_guards_missing_and_file_hf_path 不存在 _hf_path 不拷贝兄弟文件/自嵌套且文件 _hf_path 正常拷贝兄弟附属文件
  - test_hf_aux_copy_handles_nested_and_inplace_targets 目标为直接子目录/嵌套 runs/ckpt/原地目录时均保留附属文件且零递归与 SameFileError
  - test_compose_configless_aux_files_copied 无 config.json 源目录的附属文件在无配置源时仍随 save_hf/async_save_hf 拷贝且不写 config.json
  - test_iter_layer_hf_batches_rejects_custom_extension_table 自定义扩展大表在 iter_layer_hf_batches 首批前拒绝而 uses_custom_load=False 扩展正常流式导出
"""

from __future__ import annotations

import ast
import contextlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from pydantic import ConfigDict
from safetensors.torch import load_file, save_file
from test_hf_bindings_and_bijection import _build_compose, _TinyBackbone

import xtuner.v1.model.hf as model_hf_pkg
from xtuner.v1.model.core.base import (
    BaseModel as CoreBaseModel,
)
from xtuner.v1.model.core.base import (
    CheckpointExtension,
    CheckpointService,
    ComposeCheckpointService,
)
from xtuner.v1.model.core.compose import BaseComposeConfig, BaseComposeModel, TowerSpec
from xtuner.v1.model.core.runtime_compile import clear_compiled_method_cache
from xtuner.v1.model.core.types import XTunerBaseModelConfig
from xtuner.v1.model.hf import (
    CheckpointIO,
    ComposeCheckpointIO,
    ExportedWeightReport,
    HFWeightStreamService,
    StandardHFWeightAdapter,
    TowerExportReport,
    bind_compose_checkpoint_io,
    bind_hf_checkpoint_io,
)
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.rl.weight_update.weight_iterator import WeightIterator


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


class _ConfigHookTower(CoreBaseModel):
    """带真实家族 Config 的最小单参数塔，用于验证 CheckpointIO 导出配置钩子。"""

    def __init__(self, config: Any, *, prefix: str) -> None:
        super().__init__(config, checkpoint_io=None)
        self._hf_prefix = prefix
        self.proj = nn.Linear(4, 4, bias=False)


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
    """Assert exported config is patched in memory without reading target
    config.json back."""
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
        from xtuner.v1.model.hf.checkpoint_io import _apply_scoped_quantization_cleanup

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
        model_adapter = cast(CheckpointIO, model._require_checkpoint_io()).hf_weight_adapter
        assert type(model_adapter) is StandardHFWeightAdapter
        assert model_adapter.expert_layout == "stacked_3d_in_out"
        assert model_adapter.prefix == "model.language_model."

    def test_invalid_expert_layout_rejected(self) -> None:
        # 验证已移除的 stacked_3d_separate 与未知 expert_layout 在构造期立即抛 ValueError
        from xtuner.v1.model.hf import MTPKeyRule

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
        import xtuner.v1.model.hf.checkpoint_io as checkpoint_io_mod

        tree = ast.parse((ROOT / "xtuner/v1/model/hf/checkpoint_io.py").read_text(encoding="utf-8"))
        assert not any(isinstance(node, ast.FunctionDef) and node.name == "__getattr__" for node in ast.walk(tree))
        assert "__getattr__" not in checkpoint_io_mod.__dict__
        assert "__getattr__" not in vars(checkpoint_io_mod.CheckpointIO)


class TestF4CheckpointIOAndSequenceContextContracts:
    """F4 / F9.3 / F9.4：HasLogicalRows 裁剪、FP32 导出保真、公开异步清理与 SequenceContext
    只读属性测试。"""

    def test_has_logical_rows_trims_padding_in_get_hf_param_and_iter_hf_buckets(self) -> None:
        # 回归 F4.1：实现 HasLogicalRows 的补零子模块在 init_load_spec 写入 origin_shape，
        # get_hf_param 与 iter_hf_buckets 自动裁掉尾部 padding 行（不泄露 999.0 脏值）。
        # 示例:
        #   storage=(10, 4), dcp_logical_rows={"weight": 7}, rows[7:10]=999 -> 导出 (7, 4) 且精确等于 rows[:7]
        class _PaddedTable(nn.Module):
            def __init__(self, logical_rows: int, storage_rows: int, dim: int) -> None:
                super().__init__()
                self._logical_rows = logical_rows
                data = torch.arange(storage_rows * dim, dtype=torch.float32).reshape(storage_rows, dim)
                data[logical_rows:] = 999.0
                self.weight = nn.Parameter(data)

            def dcp_logical_rows(self) -> dict[str, int]:
                return {"weight": self._logical_rows}

        class _PaddedModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
                self.table = _PaddedTable(logical_rows=7, storage_rows=10, dim=4)

        model = _PaddedModel()
        cio = bind_hf_checkpoint_io(model, adapter=StandardHFWeightAdapter(prefix="model."))
        cio.init_load_spec()
        spec = cio.load_spec_mapping["table.weight"]
        assert spec.origin_shape == (7, 4)

        expected = model.table.weight.detach()[:7]
        got = list(cio.get_hf_param([(model.table.weight, spec)], dtype=torch.float32, device="cpu"))
        assert len(got) == 1 and got[0][0] == ["model.table.weight"]
        assert got[0][1][0].shape == (7, 4)
        assert torch.equal(got[0][1][0], expected)

        buckets = list(cio.iter_hf_buckets(dtype=torch.float32, device="cpu"))
        assert len(buckets) == 1
        assert buckets[0][0]["model.table.weight"].shape == (7, 4)
        assert torch.equal(buckets[0][0]["model.table.weight"], expected)

    def test_has_logical_rows_prepare_and_materialize_zero_padding(self, tmp_path: Path) -> None:
        # 回归 I3/F4.2：非自定义 HasLogicalRows 表（逻辑 7 行 / 存储 10 行）经 from_hf 与
        # prepare_hf + materialize_prepared_hf 均只写有效行、清零尾部 padding 并触发 on_weights_materialized。
        class _PaddedTable(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = nn.Parameter(torch.full((10, 4), 777.0))

            def dcp_logical_rows(self) -> dict[str, int]:
                return {"weight": 7}

        class _PaddedModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
                self.table = _PaddedTable()
                self.materialized_hooks = 0

            def on_weights_materialized(self) -> None:
                self.materialized_hooks += 1

        ckpt = tmp_path / "ckpt"
        ckpt.mkdir()
        (ckpt / "config.json").write_text('{"model_type": "tiny"}', encoding="utf-8")
        expected_rows = torch.arange(28, dtype=torch.float32).reshape(7, 4)
        save_file({"model.table.weight": expected_rows}, ckpt / "model.safetensors")

        model = _PaddedModel()
        bind_hf_checkpoint_io(model, adapter=StandardHFWeightAdapter(prefix="model."))
        _, unloaded, missing = model.from_hf(ckpt, strict=True, load_device="cpu")
        assert not unloaded and not missing and model.materialized_hooks == 1
        assert torch.equal(model.table.weight[:7], expected_rows)
        assert model.table.weight[7:].count_nonzero() == 0

        model.table.weight.data.fill_(888.0)
        prepared = model.prepare_hf(ckpt, strict=True)
        model.materialize_prepared_hf(prepared, device="cpu")
        assert model.materialized_hooks == 2
        assert torch.equal(model.table.weight[:7], expected_rows)
        assert model.table.weight[7:].count_nonzero() == 0

    def test_get_hf_param_preserves_float32_and_iter_layer_batches_respects_fp32_policy(self) -> None:
        # 回归 F4.3：get_hf_param(..., dtype=torch.float32) 保留调用方请求的 FP32，
        # iter_layer_hf_batches 按 precision.save_dtype 保留 fp32_param_names 为 FP32 而非硬编码 .bfloat16()。
        class _Layer(nn.Module):
            fp32_param_names = ("norm_scale",)

            def __init__(self) -> None:
                super().__init__()
                self.norm_scale = nn.Parameter(torch.ones(4, dtype=torch.float32))
                self.proj = nn.Linear(4, 4, bias=False)

        class _LayeredModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
                self.layers = nn.ModuleDict({"0": _Layer()})

        model = _LayeredModel()
        cio = bind_hf_checkpoint_io(model, adapter=StandardHFWeightAdapter(prefix="model."))
        cio.init_load_spec()
        proj_spec = cio.load_spec_mapping["layers.0.proj.weight"]

        fp32_res = list(
            cio.get_hf_param([(model.layers["0"].proj.weight, proj_spec)], dtype=torch.float32, device="cpu")
        )
        assert fp32_res[0][1][0].dtype == torch.float32

        bf16_res = list(
            cio.get_hf_param([(model.layers["0"].proj.weight, proj_spec)], dtype=torch.bfloat16, device="cpu")
        )
        assert bf16_res[0][1][0].dtype == torch.bfloat16

        batches = list(cio.iter_layer_hf_batches(save_dtype=torch.bfloat16))
        merged = {k: v for batch in batches for k, v in batch.items()}
        assert merged["model.layers.0.norm_scale"].dtype == torch.float32
        assert merged["model.layers.0.proj.weight"].dtype == torch.bfloat16

    def test_destroy_async_hf_resources_uses_public_child_api(self) -> None:
        # 回归 F9.3：ComposeCheckpointIO.destroy_async_hf_resources 通过子塔公开 destroy_async_hf_resources 清空缓存。
        compose = _build_compose()
        child_io = compose.language_model._require_checkpoint_io()
        child_io._async_hf_tensor_cache["dummy"] = torch.zeros(2)
        assert child_io._async_hf_tensor_cache
        compose.destroy_async_hf_resources()
        assert not child_io._async_hf_tensor_cache

    def test_sequence_context_local_raw_input_ids_property(self) -> None:
        # 回归 F9.4：SequenceContext.local_raw_input_ids 公开只读返回本地缓存原始 input_ids，不触发 SP 集合通信且禁止写入。
        from xtuner.v1.data_proto import SequenceContext

        ids = cast(torch.LongTensor, torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")
        assert seq_ctx.local_raw_input_ids is None
        cached = seq_ctx.copy(raw_input_ids=ids)
        assert cached.local_raw_input_ids is not None
        assert torch.equal(cached.local_raw_input_ids, ids)
        with pytest.raises(AttributeError):
            cached.local_raw_input_ids = ids  # type: ignore[misc]


class TestCheckpointServiceNarrowQueries:
    """Rank-6 HFWeightStreamService 窄查询与 Rank-5 CheckpointService 端口分层测试。"""

    def test_exported_hf_keys_mapped_fallback_and_load_spec(self) -> None:
        # 未初始化 load_spec 时按 state_dict + hf_key_mapping 纯读返回真实导出键且不触发初始化；初始化后返回 global_hf_keys 并集
        model = _TinyBackbone()
        cio = bind_hf_checkpoint_io(
            model,
            adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()),
            hf_key_mapping={r"^model\.proj\.weight$": "model.mapped_proj.weight"},
        )
        assert isinstance(cio, CheckpointService)
        pre_keys = cio.exported_hf_keys()
        assert "model.mapped_proj.weight" in pre_keys and "model.proj.weight" not in pre_keys
        assert cio.load_spec_mapping == {}

        cio.init_load_spec()
        expected = {hk for spec in cio.load_spec_mapping.values() for hk in spec.global_hf_keys}
        assert "model.mapped_proj.weight" in expected
        assert cio.exported_hf_keys() == expected
        assert cio.has_fused_specs() is False

    def test_has_fused_specs_and_compose_narrow_queries(self) -> None:
        # 真实 StandardHFWeightAdapter fused_w1 展开为 2 个 HF 键 -> has_fused_specs 为 True；ComposeCheckpointIO 汇总各塔窄查询
        fused_model = _TinyBackbone()
        layer = nn.Module()
        layer.fused_w1 = nn.Linear(2, 4, bias=False)
        fused_model.layers = nn.ModuleDict({"0": layer})
        fused_cio = bind_hf_checkpoint_io(
            fused_model,
            adapter=StandardHFWeightAdapter(prefix="model.", n_routed_experts=2, expert_layout="per_expert_split"),
        )
        assert fused_cio.has_fused_specs() is True
        fused_keys = fused_cio.exported_hf_keys()
        assert any("0.up_proj.weight" in k for k in fused_keys) and any("1.up_proj.weight" in k for k in fused_keys)

        compose = _build_compose()
        compose_cio = compose._require_checkpoint_io()
        assert isinstance(compose_cio, ComposeCheckpointIO)
        assert compose_cio.exported_hf_keys() == set(compose.collect_merged_hf_keys())
        compose_cio.ensure_load_spec_initialized()
        tower_keys: set[str] = set()
        for spec in compose.named_towers():
            assert spec.module is not None and spec.module.checkpoint_io is not None
            tower_keys |= spec.module.checkpoint_io.exported_hf_keys()
        assert compose_cio.exported_hf_keys() == tower_keys == set(compose.collect_merged_hf_keys())
        assert compose_cio.has_fused_specs() is False

    def test_no_load_spec_reflection_backdoors_in_callers(self) -> None:
        # 结构红线：HFWeightStreamService 声明流式窄方法，compose.py 与 weight_iterator.py 不再反射或直读内部字段
        assert {"exported_hf_keys", "has_fused_specs"} <= HFWeightStreamService.__abstractmethods__
        compose_src = (ROOT / "xtuner/v1/model/core/compose.py").read_text(encoding="utf-8")
        wi_src = (ROOT / "xtuner/v1/rl/weight_update/weight_iterator.py").read_text(encoding="utf-8")
        assert "getattr(cio" not in compose_src and "load_spec_mapping" not in compose_src
        assert "exported_hf_keys" not in compose_src
        assert "to_hf_key_list" not in compose_src
        assert "load_spec_mapping" not in wi_src and "ensure_load_spec_initialized" not in wi_src

    def test_rank5_checkpoint_service_purity_and_rank6_stream_service(self) -> None:
        # 验证 Rank-5 CheckpointService 不含 5 个流式方法，Rank-6 HFWeightStreamService 声明并由单/多塔 CheckpointIO 实现
        stream_methods = {
            "export_hf_config_dict",
            "iter_hf_buckets",
            "iter_layer_hf_batches",
            "exported_hf_keys",
            "has_fused_specs",
        }
        assert stream_methods.isdisjoint(CheckpointService.__dict__)
        assert stream_methods.isdisjoint(CheckpointService.__abstractmethods__)
        assert stream_methods.isdisjoint(ComposeCheckpointService.__dict__)
        assert stream_methods <= HFWeightStreamService.__abstractmethods__
        assert issubclass(HFWeightStreamService, CheckpointService)
        assert issubclass(CheckpointIO, HFWeightStreamService)
        assert issubclass(ComposeCheckpointIO, HFWeightStreamService)

        single = _TinyBackbone()
        single_io = bind_hf_checkpoint_io(single, adapter=StandardHFWeightAdapter(prefix="model."))
        assert isinstance(single_io, HFWeightStreamService) and isinstance(single_io, CheckpointService)
        compose = _build_compose()
        compose_io = compose._require_checkpoint_io()
        assert isinstance(compose_io, ComposeCheckpointService)
        assert isinstance(compose_io, HFWeightStreamService)
        merged = compose.collect_merged_hf_keys()
        assert merged and set(merged) == compose_io.exported_hf_keys()
        assert set(merged.values()) <= {spec.name for spec in compose.named_towers()}

    def test_weight_iterator_rejects_non_stream_checkpoint_service(self) -> None:
        # 验证 WeightIterator 公开批次入口拒绝仅实现 Rank-5 生命周期端口的 CheckpointService 以及未绑定端口
        class _Rank5LifecycleService(CheckpointService):
            @property
            def hf_path(self) -> Path | None:
                return None

            def from_hf(self, hf_path: Any, strict: bool = True, *, load_device: Any = None):
                return set(), set(), set()

            def save_hf(self, hf_dir: Any, save_dtype: Any = torch.bfloat16, safetensors_prefix: str = "model"):
                return TowerExportReport(tower_name="rank5")

            def set_hf(self, hf_path: Any) -> None:
                return None

            def prepare_hf(self, hf_path: Any, strict: bool = True) -> object:
                return {}

            def materialize_prepared_hf(self, prepared: object, *, device: Any = None):
                return None

            def async_save_hf(self, hf_dir: Any, save_dtype: Any = torch.bfloat16, safetensors_prefix: str = "model"):
                raise NotImplementedError

            def destroy_async_hf_resources(self) -> None:
                return None

            def on_weights_rematerialized(self) -> None:
                return None

        def make_iterator(model: CoreBaseModel) -> WeightIterator:
            return WeightIterator(
                config=SimpleNamespace(model_cfg=model.config, update_weight_bucket_size_in_gb=1),
                engine=SimpleNamespace(model=model),
                rollout_info=cast(
                    Any, SimpleNamespace(transport_type="ipc", backend="pytorch", ep=1, rollout_config=None)
                ),
                global_hf_keys_mapping_cache={},
            )

        model = _TinyBackbone()
        bare_service = _Rank5LifecycleService()
        model.bind_checkpoint_io(bare_service)
        wi = make_iterator(model)
        with pytest.raises(RuntimeError, match="HFWeightStreamService"):
            _ = [b for group in wi.iter_batch_groups() for b in group]
        with pytest.raises(RuntimeError, match="HFWeightStreamService"):
            list(wi.iter_layer_batches())

        unbound = _TinyBackbone()
        with pytest.raises(RuntimeError, match="HFWeightStreamService"):
            list(make_iterator(unbound).iter_hf_batches())

        # 绑定真实 Rank-6 CheckpointIO 后同一公开入口正常导出 HF 桶
        bound = _TinyBackbone()
        bind_hf_checkpoint_io(bound, adapter=StandardHFWeightAdapter(prefix="model."))
        buckets = [b for group in make_iterator(bound).iter_batch_groups() for b in group if not b.finished]
        exported = {k for b in buckets for k in b.state_dict}
        assert {"model.proj.weight", "lm_head.weight"} <= exported


class _CompileTargetTower(CoreBaseModel):
    """default_compile_cfg 非空的最小塔，用于验证父级 compile_cfg 对子塔默认项的收口。"""

    def __init__(self, config: XTunerBaseModelConfig) -> None:
        super().__init__(config, checkpoint_io=None)
        self.proj = nn.Linear(4, 4, bias=False)

    def proj_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)

    @property
    def default_compile_cfg(self) -> dict[str, Any]:
        return {f"{__name__}.{type(self).__name__}.proj_forward": {}}


class _CompileTargetTowerConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(extra="forbid")

    def build(self) -> _CompileTargetTower:
        return _CompileTargetTower(self)


class _CompileComposeConfig(BaseComposeConfig):
    model_config = ConfigDict(extra="forbid")
    vision_config: _CompileTargetTowerConfig
    projector_config: _CompileTargetTowerConfig
    text_config: _CompileTargetTowerConfig


class TestF4ComposeCompileCfgIsolation:
    """F4 Compose 父级 compile_cfg 隔离与子塔默认值不泄漏测试。"""

    def test_compose_compile_cfg_empty_dict_case3a(self) -> None:
        # 验证父级 compile_cfg={} 时 Compose 与各塔 compile_cfg 均为空，且子塔 config 的 compile_cfg 未被原地改写
        text_cfg = _CompileTargetTowerConfig()
        vision_cfg = _CompileTargetTowerConfig()
        proj_cfg = _CompileTargetTowerConfig()
        cfg = _CompileComposeConfig(
            compile_cfg={}, text_config=text_cfg, vision_config=vision_cfg, projector_config=proj_cfg
        )
        model = BaseComposeModel(cfg)
        assert text_cfg.compile_cfg is None and vision_cfg.compile_cfg is None and proj_cfg.compile_cfg is None
        assert model.compile_cfg == {}
        assert model.language_model.compile_cfg == {}
        assert model.vision_tower is not None and model.vision_tower.compile_cfg == {}
        assert model.multi_modal_projector is not None and model.multi_modal_projector.compile_cfg == {}

    def test_parent_compile_cfg_overrides_child_defaults(self) -> None:
        # 验证父级显式 _compile_cfg 与子塔编译字典同名键冲突时父级优先，且不改动调用方传入的子配置字典
        target = f"{__name__}.{_CompileTargetTower.__name__}.proj_forward"
        text_cfg = _CompileTargetTowerConfig(compile_cfg={target: {"fullgraph": True}})
        cfg = _CompileComposeConfig(
            compile_cfg={target: {"fullgraph": False}},
            text_config=text_cfg,
            vision_config=_CompileTargetTowerConfig(compile_cfg=False),
            projector_config=_CompileTargetTowerConfig(compile_cfg=False),
        )
        try:
            model = BaseComposeModel(cfg)
            assert model.compile_cfg == {target: {"fullgraph": False}}
            assert model.language_model.compile_cfg == {target: {"fullgraph": True}}
            assert text_cfg.compile_cfg == {target: {"fullgraph": True}}
        finally:
            clear_compiled_method_cache()


@pytest.fixture(scope="module")
def _compose_save_artifact_dirs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """一次子进程产出各 F6 配置源场景的真实同步/异步落盘目录，供多个只读行为测试分别断言。"""
    work = tmp_path_factory.mktemp("f6_compose_saves")
    script = r"""
import sys
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn as nn
from pydantic import ConfigDict
from xtuner.v1.model.core.base import BaseModel as CoreBaseModel
from xtuner.v1.model.core.compose import BaseComposeConfig, BaseComposeModel
from xtuner.v1.model.core.types import XTunerBaseModelConfig
from xtuner.v1.model.hf import StandardHFWeightAdapter, bind_compose_checkpoint_io, bind_hf_checkpoint_io

work = Path(sys.argv[1])
torch.manual_seed(7)
dist.init_process_group("gloo", init_method=f"file://{work / 'pg_compose'}", rank=0, world_size=1)
try:
    class Tower(CoreBaseModel):
        def __init__(self, cfg):
            super().__init__(cfg, checkpoint_io=None)
            self.proj = nn.Linear(4, 4, bias=False)

    class TowerCfg(XTunerBaseModelConfig):
        model_config = ConfigDict(extra="forbid")
        hf_prefix: str = "model."
        raw: dict | None = None
        cfg_dict: dict | None = None
        @property
        def hf_config(self):
            return self.cfg_dict
        def build(self):
            t = Tower(self)
            bind_hf_checkpoint_io(
                t,
                adapter=StandardHFWeightAdapter(prefix=self.hf_prefix, unprefixed_roots=()),
                raw_hf_config=self.raw,
            )
            return t

    class ComposeCfg(BaseComposeConfig):
        model_config = ConfigDict(extra="forbid")
        vision_config: TowerCfg
        projector_config: TowerCfg
        text_config: TowerCfg

    def make_compose(text_raw=None, root_raw=None, text_cfg_dict=None):
        cfg = ComposeCfg(
            compile_cfg=False,
            text_config=TowerCfg(hf_prefix="model.language_model.", raw=text_raw, cfg_dict=text_cfg_dict),
            vision_config=TowerCfg(hf_prefix="model.visual."),
            projector_config=TowerCfg(hf_prefix="model.aligner."),
        )
        comp = BaseComposeModel(cfg)
        assert comp.checkpoint_io is None and comp.config.hf_config is None
        cio = bind_compose_checkpoint_io(comp, raw_hf_config=root_raw)
        return comp

    def save_both(comp, stem):
        try:
            comp.save_hf(work / f"{stem}_sync", save_dtype=torch.bfloat16)
            comp.async_save_hf(work / f"{stem}_async", save_dtype=torch.bfloat16).result(timeout=60)
        finally:
            comp.destroy_async_hf_resources()

    # 1) 源目录含 config.json + tokenizer/preprocessor 附属文件，from_hf 后保存须完整保留
    src = make_compose(root_raw={"model_type": "tiny_vlm", "keep": 1})
    src.save_hf(work / "src_hf", save_dtype=torch.bfloat16)
    (work / "src_hf" / "tokenizer.json").write_text('{"tokenizer": "keep-me"}', encoding="utf-8")
    (work / "src_hf" / "preprocessor_config.json").write_text('{"size": 28}', encoding="utf-8")
    loaded = make_compose()
    loaded.from_hf(work / "src_hf", strict=True, load_device="cpu")
    assert loaded._require_checkpoint_io()._has_hf_config_source()
    save_both(loaded, "loaded")

    # 2) 无任何配置源从零保存 -> from_hf 加载该无配置目录 -> 再保存仍无配置源
    no_cfg = make_compose()
    assert not no_cfg._require_checkpoint_io()._has_hf_config_source()
    save_both(no_cfg, "no_cfg")
    reloaded = make_compose()
    reloaded.from_hf(work / "no_cfg_sync", strict=True, load_device="cpu")
    assert not reloaded._require_checkpoint_io()._has_hf_config_source()
    save_both(reloaded, "resaved")

    # 3) 仅子塔 config.hf_config 非 None（根 hf_config 与所有 raw_hf_config 均为 None）不得写出文本塔 config.json
    tower_cfg_only = make_compose(text_cfg_dict={"model_type": "tiny_text_only_lm"})
    assert tower_cfg_only.language_model.config.hf_config is not None
    assert not tower_cfg_only._require_checkpoint_io()._has_hf_config_source()
    save_both(tower_cfg_only, "tower_cfg_only")

    # 4) 仅子塔 raw_hf_config 提供配置源时仍写 config.json；根配置源优先级高于子塔 raw_hf_config
    tower_raw = make_compose(text_raw={"model_type": "from_text_tower_raw"})
    assert tower_raw._require_checkpoint_io()._has_hf_config_source()
    save_both(tower_raw, "tower_raw")
    prio = make_compose(text_raw={"model_type": "from_text_tower_raw"}, root_raw={"model_type": "root_raw_wins"})
    assert prio._require_checkpoint_io().export_hf_config_dict()["model_type"] == "root_raw_wins"
    assert prio._require_checkpoint_io().export_hf_config_dict(source_raw_config={"model_type": "explicit"})["model_type"] == "explicit"

    # 5) 无 config.json 但含 tokenizer.json 的源目录：from_hf 后无配置源仍拷贝附属文件且不写 config.json
    cfgless_aux_src = work / "cfgless_aux_src"
    no_cfg.save_hf(cfgless_aux_src, save_dtype=torch.bfloat16)
    (cfgless_aux_src / "tokenizer.json").write_text('{"tok": "aux-only"}', encoding="utf-8")
    aux_loaded = make_compose()
    aux_loaded.from_hf(cfgless_aux_src, strict=True, load_device="cpu")
    assert not aux_loaded._require_checkpoint_io()._has_hf_config_source()
    save_both(aux_loaded, "cfgless_aux_out")
finally:
    if dist.is_initialized():
        dist.destroy_process_group()
print("COMPOSE_F6_OK")
"""
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "TMPDIR": "/tmp",
        "PYTHONPATH": str(ROOT),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", script, str(work)],
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "COMPOSE_F6_OK" in proc.stdout
    return work


def _assert_matching_index_and_shards(dir_a: Path, dir_b: Path) -> dict[str, str]:
    index_a = json.loads((dir_a / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    index_b = json.loads((dir_b / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    assert index_a and index_a == index_b
    for shard in set(index_a.values()):
        tensors_a = load_file(str(dir_a / shard))
        tensors_b = load_file(str(dir_b / shard))
        assert tensors_a.keys() == tensors_b.keys()
        for key in tensors_a:
            torch.testing.assert_close(tensors_a[key], tensors_b[key], rtol=0, atol=0)
    return index_a


class TestD3SaveDTypeAndF6ComposeSave:
    """D3 save_dtype 白名单与 F6 多塔无配置源保存 / 扩展大表防 OOM 测试。"""

    def test_save_hf_float32_and_invalid_dtype(self, tmp_path: Path) -> None:
        # 验证 save_hf(save_dtype=float32) 落盘张量全为 FP32，非法 save_dtype=int32 抛显式 ValueError
        model = _TinyBackbone()
        bind_hf_checkpoint_io(
            model, adapter=StandardHFWeightAdapter(prefix="model."), raw_hf_config={"model_type": "tiny"}
        )
        out = tmp_path / "fp32_sync"
        report = model.save_hf(out, save_dtype=torch.float32)
        shard_files = set(report.weight_map.values())
        assert shard_files and (out / "config.json").is_file()
        loaded = {f: load_file(str(out / f)) for f in shard_files}
        tensors = {k: t for d in loaded.values() for k, t in d.items()}
        assert "model.proj.weight" in tensors
        assert all(t.dtype == torch.float32 for t in tensors.values())
        torch.testing.assert_close(tensors["model.proj.weight"], model.proj.weight.detach(), rtol=0, atol=0)

        with pytest.raises(ValueError, match="save_dtype"):
            model.save_hf(tmp_path / "bad_sync", save_dtype=torch.int32)

    def test_async_save_float32_invalid_dtype_and_single_source_guard(self, tmp_path: Path) -> None:
        # 验证 async_save_hf float32 落盘为 FP32、int32 在创建 incomplete 目录前抛 ValueError，且单塔无配置源仍拒绝
        script = r"""
import sys
from pathlib import Path
import torch
import torch.distributed as dist
from xtuner.v1.model.core.base import BaseModel as CoreBaseModel
from xtuner.v1.model.core.types import XTunerBaseModelConfig
import torch.nn as nn
from xtuner.v1.model.hf import StandardHFWeightAdapter, bind_hf_checkpoint_io

work = Path(sys.argv[1])
dist.init_process_group("gloo", init_method=f"file://{work / 'pg_init'}", rank=0, world_size=1)
try:
    class M(CoreBaseModel):
        def __init__(self):
            super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
            self.proj = nn.Linear(4, 4, bias=False)

    m = M()
    bind_hf_checkpoint_io(m, adapter=StandardHFWeightAdapter(prefix="model."), raw_hf_config={"model_type": "tiny"})
    try:
        m.async_save_hf(work / "fp32_async", save_dtype=torch.float32).result(timeout=60)
        try:
            m.async_save_hf(work / "bad_async", save_dtype=torch.int32)
        except ValueError:
            pass
        else:
            raise AssertionError("async_save_hf must raise ValueError for int32")
        assert not (work / ".bad_async.incomplete").exists(), "int32 must fail before creating .incomplete dir"
    finally:
        m.destroy_async_hf_resources()

    no_cfg = M()
    bind_hf_checkpoint_io(no_cfg, adapter=StandardHFWeightAdapter(prefix="model."))
    try:
        for fn in (
            lambda: no_cfg.save_hf(work / "no_src_sync", save_dtype=torch.float32),
            lambda: no_cfg.async_save_hf(work / "no_src_async", save_dtype=torch.float32),
        ):
            try:
                fn()
            except NotImplementedError:
                pass
            else:
                raise AssertionError("single-tower save without HF config source must raise NotImplementedError")
    finally:
        no_cfg.destroy_async_hf_resources()
finally:
    if dist.is_initialized():
        dist.destroy_process_group()
print("ASYNC_D3_OK")
"""
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "TMPDIR": "/tmp",
            "PYTHONPATH": str(ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        proc = subprocess.run(
            [sys.executable, "-c", script, str(tmp_path)],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "ASYNC_D3_OK" in proc.stdout

        async_dir = tmp_path / "fp32_async"
        index = json.loads((async_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        assert index["weight_map"]
        tensors = {
            k: t for shard in set(index["weight_map"].values()) for k, t in load_file(str(async_dir / shard)).items()
        }
        assert tensors and all(t.dtype == torch.float32 for t in tensors.values())

    def test_compose_without_config_source_sync_and_async_index(self, _compose_save_artifact_dirs: Path) -> None:
        # 验证从零构建无任何配置源的多塔模型同步/异步保存均写匹配 index+分片且不写 config.json
        root = _compose_save_artifact_dirs
        sync_dir, async_dir = root / "no_cfg_sync", root / "no_cfg_async"
        _assert_matching_index_and_shards(sync_dir, async_dir)
        assert not (sync_dir / "config.json").exists() and not (async_dir / "config.json").exists()

    def test_compose_tower_hf_config_only_omits_config_json(self, _compose_save_artifact_dirs: Path) -> None:
        # 验证仅子塔 config.hf_config 非 None（根 hf_config 为 None）时同步/异步均省略 config.json 且 index+分片一致
        root = _compose_save_artifact_dirs
        sync_dir, async_dir = root / "tower_cfg_only_sync", root / "tower_cfg_only_async"
        _assert_matching_index_and_shards(sync_dir, async_dir)
        assert not (sync_dir / "config.json").exists() and not (async_dir / "config.json").exists()
        # 无任何根配置时子塔 raw_hf_config 仍作为兜底配置源写出 config.json
        for tag in ("sync", "async"):
            cfg = json.loads((root / f"tower_raw_{tag}/config.json").read_text(encoding="utf-8"))
            assert cfg["model_type"] == "from_text_tower_raw"

    def test_compose_from_hf_preserves_aux_files_and_config_priority(self, _compose_save_artifact_dirs: Path) -> None:
        # 验证 from_hf 含附属文件的源目录后 save_hf 与 async_save_hf 均保留 tokenizer/preprocessor、config.json、分片与 index
        root = _compose_save_artifact_dirs
        for name in ("tokenizer.json", "preprocessor_config.json"):
            expected_bytes = (root / "src_hf" / name).read_bytes()
            for tag in ("sync", "async"):
                out = root / f"loaded_{tag}"
                assert (out / name).read_bytes() == expected_bytes
                assert (out / "config.json").is_file() and (out / "model.safetensors.index.json").is_file()
                cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
                assert cfg["model_type"] == "tiny_vlm" and cfg.get("keep") == 1
        index_src = json.loads((root / "src_hf/model.safetensors.index.json").read_text(encoding="utf-8"))[
            "weight_map"
        ]
        index_loaded = json.loads((root / "loaded_sync/model.safetensors.index.json").read_text(encoding="utf-8"))[
            "weight_map"
        ]
        assert index_loaded == index_src
        _assert_matching_index_and_shards(root / "src_hf", root / "loaded_sync")
        _assert_matching_index_and_shards(root / "loaded_sync", root / "loaded_async")

    def test_compose_configless_from_hf_resave_omits_config_json(self, _compose_save_artifact_dirs: Path) -> None:
        # 验证无 config.json 的 checkpoint 经 from_hf 加载后再 save_hf/async_save_hf 不会写出空 {} config.json
        root = _compose_save_artifact_dirs
        for tag in ("sync", "async"):
            out = root / f"resaved_{tag}"
            assert (out / "model.safetensors.index.json").is_file()
            assert not (out / "config.json").exists()
        _assert_matching_index_and_shards(root / "no_cfg_sync", root / "resaved_sync")
        _assert_matching_index_and_shards(root / "no_cfg_sync", root / "resaved_async")

    def test_hf_aux_copy_guards_missing_and_file_hf_path(self, tmp_path: Path) -> None:
        # 验证 _hf_path 不存在时不拷贝父目录兄弟文件也不把 out_ckpt 自嵌套复制，而 _hf_path 为 config.json 文件时正常拷贝同级附属文件
        src_dir = tmp_path / "src_with_siblings"
        src_dir.mkdir()
        (src_dir / "unrelated.json").write_text('{"sibling": "do-not-copy"}', encoding="utf-8")
        (src_dir / "tokenizer.json").write_text('{"tok": "sibling-tok"}', encoding="utf-8")

        missing_model = _TinyBackbone()
        bind_hf_checkpoint_io(
            missing_model, adapter=StandardHFWeightAdapter(prefix="model."), raw_hf_config={"model_type": "tiny"}
        )
        missing_model.set_hf(src_dir / "missing_subdir")
        out_ckpt = src_dir / "out_ckpt"
        missing_model.save_hf(out_ckpt)
        assert (out_ckpt / "config.json").is_file() and (out_ckpt / "model.safetensors.index.json").is_file()
        assert not (out_ckpt / "unrelated.json").exists() and not (out_ckpt / "tokenizer.json").exists()
        assert not (out_ckpt / "out_ckpt").exists()

        file_src = tmp_path / "src_file_hf"
        file_src.mkdir()
        (file_src / "config.json").write_text('{"model_type": "tiny_file_cfg"}', encoding="utf-8")
        (file_src / "tokenizer.json").write_text('{"tok": "file-parent-tok"}', encoding="utf-8")
        (file_src / "preprocessor_config.json").write_text('{"size": 16}', encoding="utf-8")

        file_model = _TinyBackbone()
        bind_hf_checkpoint_io(file_model, adapter=StandardHFWeightAdapter(prefix="model."))
        file_model.set_hf(file_src / "config.json")
        file_out = tmp_path / "file_out"
        file_model.save_hf(file_out)
        cfg = json.loads((file_out / "config.json").read_text(encoding="utf-8"))
        assert cfg["model_type"] == "tiny_file_cfg"
        assert (file_out / "tokenizer.json").read_bytes() == (file_src / "tokenizer.json").read_bytes()
        assert (file_out / "preprocessor_config.json").read_bytes() == (
            file_src / "preprocessor_config.json"
        ).read_bytes()
        assert (file_out / "model.safetensors.index.json").is_file()

    def test_hf_aux_copy_handles_nested_and_inplace_targets(self, tmp_path: Path) -> None:
        # 验证保存目标为源目录直接子目录、嵌套子目录 runs/ckpt 或原地目录时均保留附属文件且无递归复制/SameFileError
        aux_payloads = {
            "tokenizer.json": b'{"tok": "keep-intact"}',
            "preprocessor_config.json": b'{"size": 32}',
        }
        for case in ("direct", "nested", "inplace"):
            src = tmp_path / f"{case}_src"
            src.mkdir()
            for name, payload in aux_payloads.items():
                (src / name).write_bytes(payload)
            model = _TinyBackbone()
            bind_hf_checkpoint_io(
                model, adapter=StandardHFWeightAdapter(prefix="model."), raw_hf_config={"model_type": "tiny"}
            )
            model.set_hf(src)
            if case == "direct":
                out = src / "ckpt"
            elif case == "nested":
                (src / "runs").mkdir()
                out = src / "runs" / "ckpt"
            else:
                (src / "config.json").write_text('{"model_type": "inplace_cfg"}', encoding="utf-8")
                model.set_hf(src)
                out = src
            model.save_hf(out)
            for name, payload in aux_payloads.items():
                assert (out / name).read_bytes() == payload
            assert (out / "model.safetensors.index.json").is_file()
            assert json.loads((out / "config.json").read_text(encoding="utf-8"))
            if case != "inplace":
                assert not (out / "ckpt").exists()
            if case == "nested":
                assert not (out / "runs").exists()

    def test_compose_configless_aux_files_copied(self, _compose_save_artifact_dirs: Path) -> None:
        # 验证无配置源源目录中的 tokenizer.json 在 save_hf 与 async_save_hf 中仍拷贝且不写 config.json
        root = _compose_save_artifact_dirs
        for tag in ("sync", "async"):
            out = root / f"cfgless_aux_out_{tag}"
            assert (out / "tokenizer.json").read_bytes() == (root / "cfgless_aux_src/tokenizer.json").read_bytes()
            assert not (out / "config.json").exists()
            _assert_matching_index_and_shards(root / "cfgless_aux_src", out)

    def test_iter_layer_hf_batches_rejects_custom_extension_table(self) -> None:
        # 验证自定义扩展参数在 iter_layer_hf_batches 首批前抛 NotImplementedError，而 uses_custom_load=False 的扩展正常导出
        class _TableExtension(CheckpointExtension):
            def uses_custom_load(self, param: torch.Tensor, load_spec: Any) -> bool:
                return load_spec.name == "big_table.weight"

        class _TableModel(CoreBaseModel):
            def __init__(self) -> None:
                super().__init__(XTunerBaseModelConfig(compile_cfg=False), checkpoint_io=None)
                self.layers = nn.ModuleDict({"0": nn.Linear(4, 4, bias=False)})
                self.big_table = nn.Embedding(16, 4)

        model = _TableModel()
        cio = bind_hf_checkpoint_io(
            model,
            adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()),
            extension=_TableExtension(),
        )
        batches = cio.iter_layer_hf_batches(save_dtype=torch.bfloat16)
        with pytest.raises(NotImplementedError, match="big_table.weight"):
            next(batches)

        # 显式绑定 uses_custom_load 恒为 False 的扩展时仍正常逐层流式导出全部参数
        plain_model = _TableModel()
        plain_cio = bind_hf_checkpoint_io(
            plain_model,
            adapter=StandardHFWeightAdapter(prefix="model.", unprefixed_roots=()),
            extension=CheckpointExtension(),
        )
        merged = {
            k: v for batch in plain_cio.iter_layer_hf_batches(save_dtype=torch.bfloat16) for k, v in batch.items()
        }
        assert "model.big_table.weight" in merged and "model.layers.0.weight" in merged
