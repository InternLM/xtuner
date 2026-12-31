# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for the DeepSeek-V4.1-Flash native DSpark parallel drafter (``mtp.0``
.. ``mtp.2``).

TestDSparkConfig:
    test_dspark_config_validation_and_from_hf  模型默认关闭草稿，显式启用时读取并验证原生配置
    test_dspark_hf_keys_and_fp32_pinning  检查草稿层权重映射和需要保留 FP32 的参数
    test_muon_routes_mixed_expert_counts_and_markov_head  核对混合专家数、Markov 查表和两个输出投影的更新规则
    test_hf_oracle_aligns_norms_in_fp32  XTUNER_HF_IMPL=true 下主干与草稿 RMSNorm 均按 FP32 单次舍入并移除死属性
    test_hf_oracle_overrides_projection_block_size  XTUNER_HF_IMPL=true 下固定 projection_block_size 允许构建且被 oracle 覆盖
    test_markov_and_confidence_leaves_init_once  Markov/Confidence 叶子权重按非默认 initializer_range 由 default_init_weights 各初始化一次
TestDSparkLoading:
    test_quantized_and_unquantized_mtp_checkpoints_load_strictly  严格加载量化与未量化的三层草稿权重
    test_missing_mtp_scale_or_unknown_mtp_key_fails_strict_load  拒绝缺少缩放张量或包含未知草稿权重的检查点
TestDSparkAttention:
    test_sdpa_matches_eager_in_fp32_and_bf16  对照两种精度下的 SDPA 与直接计算
    test_swa_multi_anchor_mask_and_packed_doc_isolation  滑动窗口只允许读取当前文档与当前草稿块
    test_confidence_head_stop_gradient  校验置信头的梯度截断开关
    test_stage_missing_pre_mix_folds_stream_zero  草稿段 pre_mix=None 时按第 0 流独热折叠，与显式独热输入一致
    test_stage_self_attn_hook_fires_before_mlp_pre_hook  草稿段 self_attn forward hook 先于 mlp forward pre-hook 触发
TestDSparkTraining:
    test_anchor_budget  动态预算受行上限、文档数和可监督位置限制
    test_anchor_budget_overflow  文档超过行上限时按种子公平抽取且不越界
    test_standalone_anchor_budget  独立前向与 SFT 使用相同的有效锚点和监督范围
    test_anchor_span_coverage  同一预算先覆盖文档，再尽量覆盖不同的连续监督片段
    test_anchor_sampling_replays_global_rows  每行单独采样，恢复和显式锚点不依赖采样调用顺序
    test_uneven_rows_preserve_loss_arithmetic  有效位置数不同时核对全局均值与参考回放的逐行加权梯度
    test_joint_detached_attached_and_frozen_backbone_training  检查目标特征的梯度开关与仅训练草稿时的更新
    test_captured_targets_cleared_after_forward_and_errors  正常与异常前向后 StackHooks 均不残留捕获的目标特征
    test_activation_checkpointing_matches_uncheckpointed_mtp  重计算前后草稿损失和梯度一致
TestDSparkSequenceParallel:
    test_bf16_fsdp_preserves_fp32_pre_mix  层间混合系数保留 FP32，主干和草稿隐藏状态仍使用 BF16
    test_fsdp2_bf16_tied_fp32_lm_head_and_dspark_entry_dtype_alignment  tie_head=True + fp32_lm_head=True + DSpark 在 FSDP2 BF16 下对齐入口/噪声嵌入 dtype，loss 有限且 embed_tokens 收到非零 FP32 梯度
    test_fsdp2_and_sequence_parallel_match_single_rank_in_fp32  分片和序列并行恢复的 FP32 结果与单进程一致
TestAutoModelDSparkParity:
    test_single_and_packed_forward_loss_and_gradients_match_automodel  对照参考实现的单文档及打包样本前向、损失和梯度
    test_released_mtp_tensors_dequantize_bitwise_equal_to_automodel  抽取发布权重对照 FP8 和 FP4 反量化
TestMTPWeightSkipGuard:
    test_corrupt_mtp_checkpoint_missing_keys_fails_instead_of_skipping  含部分 mtp.* 键但缺 scale 或其他 mtp.* 键时必须抛 AssertionError 而非跳过
    test_explicit_mtp_weights_backbone_only_crop_fails_instead_of_skipping  显式指定 MTP_WEIGHTS 指向纯主干裁剪权重时必须抛 AssertionError，未显式指定且无 mtp.* 键才允许跳过
TestDSparkGPU:
    test_reference_shared_experts_round_alike  主干和草稿层的共享专家在 BF16 舍入边界上使用相同激活
    test_gpu_production_mtp_experts_and_save_reload  使用正式专家算子验证草稿权重保存和严格重载
TestDSparkExpertParallel:
    test_multi_gpu_fsdp2_ep_and_real_muon_step_with_mtp  多卡分片与专家并行下执行真实 Muon 更新
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import weakref
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh

from tests.model.deepseek_v41._helpers.deepseek_v41_automodel import (
    automodel_deepseek_v41_available,
    load_automodel_deepseek_v41,
)
from tests.model.deepseek_v41._helpers.deepseek_v41_checkpoint import (
    released_directory,
    released_from_xtuner,
)
from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import (
    plain_routed_experts,
    routed_expert_records,
    torch_moe_path,
)
from xtuner.v1.config import FSDPConfig, MuonConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.datasets.collator import sft_llm_collator
from xtuner.v1.model import get_model_config_from_hf
from xtuner.v1.model.core.base import HeadConfig
from xtuner.v1.model.core.runtime_compile import clean_checkpoint_fqn, unwrap_checkpoint
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config, DeepseekV41DSparkConfig, DeepseekV41MTPConfig
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.dspark import (
    DeepseekV41DSparkHeadInputs,
    build_dspark_attention_mask,
    build_dspark_position_ids,
    derive_packing_and_loss_mask,
    sample_anchor_positions,
)
from xtuner.v1.model.deepseek_v41.weight_dequant import dequantize_released_weight
from xtuner.v1.module import RMSNorm
from xtuner.v1.ops.act_fn import ClampedSwiGLUFP32Op


VOCAB = 32
FP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
LOGITS_MAX_RELATIVE_L2 = 1e-4
GRADIENT_MAX_RELATIVE_L2 = 1e-4
GRADIENT_NORM_FLOOR = 1e-5
ROUTED_EXPERTS_MAX_RELATIVE_L2 = 3e-2

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
needs_automodel = pytest.mark.skipif(
    not automodel_deepseek_v41_available(),
    reason="AutoModel DeepSeek-V4.1 reference is not importable",
)

TINY_MTP_ATTENTION: dict = dict(
    num_attention_heads=2,
    head_dim=8,
    qk_rope_head_dim=4,
    q_lora_rank=8,
    o_lora_rank=8,
    o_groups=1,
    sliding_window=4,
    rms_norm_eps=1e-20,
    rope_theta=10000.0,
    rope_scaling=DEFAULT_ROPE_SCALING,
    compress_ratios=[0, 0, 2, 2, 1, 1, 0, 0, 0],
    compress_rope_theta=160000.0,
    kv_source_layer_ids=[2, 4],
    index_source_layer_ids=[2, 4, 5],
    index_n_heads=2,
    index_head_dim=8,
    index_topk=2,
    candidate_source_layer_id=4,
    candidate_topk_blocks=2,
    candidate_block_size=2,
)


def tiny_dspark_cfg(**overrides) -> DeepseekV41MTPConfig:
    fields: dict[str, Any] = dict(
        num_layers=3,
        block_size=5,
        noise_token_id=VOCAB - 1,
        target_layer_ids=[3, 4, 5],
        markov_rank=4,
        n_routed_experts=2,
        num_experts_per_tok=2,
        num_anchors=2,
        attn_backend="eager",
        anchor_seed=7,
    )
    fields.update(overrides)
    return DeepseekV41MTPConfig(**fields)


def tiny_mtp_config(**overrides) -> DeepseekV41Config:
    values: dict[str, Any] = dict(
        vocab_size=VOCAB,
        max_position_embeddings=64,
        pad_token_id=2,
        eos_token_id=1,
        num_hidden_layers=6,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-20,
        attention=CSA2Config(**TINY_MTP_ATTENTION),
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        engram=None,
        dspark=tiny_dspark_cfg(),
    )
    values.update(overrides)
    return DeepseekV41Config(**values)


def build_model(config: DeepseekV41Config | None = None, device: str = "cpu"):
    with patch("torch.cuda.Stream"):
        model = (config or tiny_mtp_config()).build()
    model.to(device)
    model.init_weights()
    return model


@contextmanager
def cpu_runtime_devices():
    """Keep loss/model default ``DEVICE`` constants on CPU when GPUs are
    visible."""
    targets = (
        "xtuner.v1.loss.ce_loss.DEVICE",
        "xtuner.v1.loss.moe_loss.DEVICE",
        "xtuner.v1.model.core.base.DEVICE",
        "xtuner.v1.model.core.backbone.DEVICE",
        "xtuner.v1.model.core.fsdp.DEVICE",
        "xtuner.v1.model.core.types.DEVICE",
        "xtuner.v1.model.deepseek_v41.text.DEVICE",
        "xtuner.v1.model.deepseek_v41.dspark.DEVICE",
        "xtuner.v1.model.deepseek_v41.dspark_loss.DEVICE",
    )
    with ExitStack() as stack:
        for target in targets:
            stack.enter_context(patch(target, "cpu"))
        yield


def load_on_cpu(model, source):
    with (
        patch("xtuner.v1.model.hf.checkpoint_io.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
        patch("torch.accelerator.synchronize", lambda *_args, **_kwargs: None),
    ):
        return model.from_hf(source, strict=True)


def decoded_elementwise(checkpoint: dict[str, torch.Tensor], key: str) -> torch.Tensor:
    scale_key = key.removesuffix(".weight") + ".scale"
    stored = checkpoint[key]
    if scale_key not in checkpoint:
        return stored.to(torch.bfloat16)
    scale = checkpoint[scale_key].to(torch.float32)
    if stored.dtype == torch.int8:
        rows, columns = stored.shape[0], stored.shape[1] * 2
        out = torch.zeros(rows, columns)
        for r in range(rows):
            for c in range(columns):
                code = (int(stored[r, c // 2]) >> (4 * (c % 2))) & 0xF
                out[r, c] = (-1.0 if code & 8 else 1.0) * FP4_LEVELS[code & 7] * scale[r, c // 32]
        return out.to(torch.bfloat16)
    rows, columns = stored.shape
    row_block = 1 if scale.shape[0] == rows else 32
    out = torch.zeros(rows, columns)
    for r in range(rows):
        for c in range(columns):
            out[r, c] = stored[r, c].to(torch.float32) * scale[r // row_block, c // 32]
    return out.to(torch.bfloat16)


def relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a, e = actual.detach().float().flatten(), expected.detach().float().flatten()
    return float((a - e).norm() / e.norm().clamp_min(1e-12))


# --------------------------------------------------------------------------- config, keys & Muon


class TestDSparkConfig:
    """Validate native draft configurations, tensor names and Muon groups."""

    def test_dspark_config_validation_and_from_hf(self, tmp_path: Path) -> None:
        # 模型默认关闭草稿，显式启用时读取并验证原生配置。
        assert DeepseekV41DSparkConfig is DeepseekV41MTPConfig
        directory = released_directory(tmp_path / "released", vocab_size=9, with_engram=True, with_mtp=True)

        # Default from_hf keeps dspark disabled for backward compatibility with backbone-only crops.
        cfg_no_mtp = get_model_config_from_hf(directory)
        assert cfg_no_mtp.dspark is None

        cfg_mtp = get_model_config_from_hf(directory, enable_mtp=True)
        assert cfg_mtp.dspark is not None
        assert cfg_mtp.dspark.num_layers == 3
        assert cfg_mtp.dspark.block_size == 5
        assert cfg_mtp.dspark.target_layer_ids == [3, 4, 5]
        assert cfg_mtp.dspark.markov_rank == 4
        assert cfg_mtp.dspark.n_routed_experts == 2
        assert cfg_mtp.dspark.num_experts_per_tok == 2

        # Schedule validation: missing trailing draft compress_ratios or non-zero draft ratio fails.
        short_attn = CSA2Config(**{**TINY_MTP_ATTENTION, "compress_ratios": [0, 0, 2, 2, 1, 1]})
        with pytest.raises(ValueError, match="compress_ratios"):
            tiny_mtp_config(attention=short_attn).build()

        nonzero_draft_attn = CSA2Config(**{**TINY_MTP_ATTENTION, "compress_ratios": [0, 0, 2, 2, 1, 1, 0, 1, 0]})
        with pytest.raises(ValueError, match="compress_ratio=0"):
            tiny_mtp_config(attention=nonzero_draft_attn).build()

        with pytest.raises(ValueError, match="strictly increasing"):
            tiny_mtp_config(dspark=tiny_dspark_cfg(target_layer_ids=[4, 3])).build()

        with pytest.raises(ValueError, match="out of range"):
            tiny_mtp_config(dspark=tiny_dspark_cfg(target_layer_ids=[0, 6])).build()

        with pytest.raises(ValueError, match="divisible by ep_size"):
            tiny_mtp_config(ep_size=4, dspark=tiny_dspark_cfg(n_routed_experts=2)).build()

        with pytest.raises(ValueError, match="noise_token_id"):
            tiny_mtp_config(dspark=tiny_dspark_cfg(noise_token_id=VOCAB)).build()

        with pytest.raises(ValueError, match="value_head"):
            tiny_mtp_config(head_config=HeadConfig(type="value_head")).build()

    def test_dspark_hf_keys_and_fp32_pinning(self) -> None:
        # 检查草稿层权重映射和需要保留 FP32 的参数。
        model = build_model()
        assert model.mtp is not None and len(model.mtp) == 3

        hf_keys = [key for name in model.state_dict() for key in model.checkpoint_io.to_hf_key_list(name)]
        assert len(hf_keys) == len(set(hf_keys))
        key_set = set(hf_keys)

        for expected in (
            "mtp.0.main_proj.weight",
            "mtp.0.main_norm.weight",
            "mtp.0.attn_norm.weight",
            "mtp.0.ffn_norm.weight",
            "mtp.0.hc_attn_fn",
            "mtp.0.hc_ffn_scale",
            "mtp.0.attn.attn_sink",
            "mtp.0.attn.wq_a.weight",
            "mtp.0.attn.wo_a.weight",
            "mtp.0.ffn.gate.weight",
            "mtp.0.ffn.gate.bias",
            "mtp.0.ffn.shared_experts.w1.weight",
            "mtp.0.ffn.experts.0.w1.weight",
            "mtp.0.ffn.experts.1.w2.weight",
            "mtp.2.norm.weight",
            "mtp.2.markov_head.embed.weight",
            "mtp.2.markov_head.head.weight",
            "mtp.2.confidence_head.proj.weight",
        ):
            assert expected in key_set, expected

        assert not any(key.startswith("mtp.1.main_") for key in key_set)
        assert not any(key.startswith("mtp.0.norm") or key.startswith("mtp.0.markov_head") for key in key_set)
        assert "mtp.0.ffn.experts.2.w1.weight" not in key_set

        # F13: 真实 nn.Module 草稿头直接挂载于 self.mtp，state_dict / named_parameters 键名零漂移。
        from xtuner.v1.module.decoder_layer.draft_head import DraftHead

        assert isinstance(model.mtp, torch.nn.ModuleList) and isinstance(model.mtp, DraftHead)
        assert model.get_draft_head() is model.mtp
        assert model.mtp.iter_stages() == list(model.mtp)
        assert {f"mtp.{key}" for key in model.mtp.state_dict()} == {
            key for key in model.state_dict() if key.startswith("mtp.")
        }
        # F9: Engram/FP8 私有钩子全部经显式 CheckpointExtension 派发，DeepseekV41 不再暴露反射钩子。
        from xtuner.v1.model.deepseek_v41.engram_io import DeepseekV41CheckpointExtension
        from xtuner.v1.model.deepseek_v41.text import DeepseekV41

        assert isinstance(model._require_checkpoint_io().extension, DeepseekV41CheckpointExtension)
        for hook_name in (
            "_prepare_hf_save_params",
            "_prepare_head_load",
            "_load_hf_param",
            "_read_hf_tensor",
            "save_custom_param",
            "extra_tolerated_keys",
            "load_custom_param",
            "decode_loaded_tensor",
        ):
            assert hook_name not in DeepseekV41.__dict__, hook_name

        pinned = model.precision.param_names
        assert "mtp.0.self_attn.attn_sink" in pinned
        assert "mtp.0.attn_hc.fn" in pinned
        assert "mtp.2.mlp_hc.scale" in pinned
        assert "mtp.2.confidence_head.proj.weight" in pinned
        assert cast(Any, model.mtp[-1]).confidence_head.proj.weight.dtype == torch.float32

        # Meta-device construction + to_empty + init_weights leaves every MTP parameter & buffer finite.
        with patch("torch.cuda.Stream"), torch.device("meta"):
            meta_model = tiny_mtp_config().build()
        assert all(p.is_meta for p in meta_model.parameters())
        meta_model.to_empty(device="cpu")
        meta_model.init_weights()
        for state_name, state_tensor in meta_model.state_dict().items():
            assert not state_tensor.is_meta and bool(torch.isfinite(state_tensor).all()), state_name

    def test_muon_routes_mixed_expert_counts_and_markov_head(self) -> None:
        # 主干和草稿按各自专家数分组；Markov 查表走 embedding、词表头走 lm_head、置信度投影走 adamw，均不进 Muon。
        model = build_model()
        with patch("xtuner.v1.config.optim.Muon") as muon_cls, patch("xtuner.v1.config.optim.dist"):
            MuonConfig(
                moe_gate_up_joint=False,
                embed_lr=2e-5,
                embed_weight_decay=0.0,
                lm_head_lr=3e-5,
                lm_head_weight_decay=0.01,
                adamw_params_lr=4e-5,
                adamw_params_weight_decay=0.02,
            ).build(model)
        groups = {id(p): group for group in muon_cls.call_args.args[0] for p in group["params"]}

        # Backbone has 4 routed experts -> fused_w1w3 gets 8, fused_w2 gets 4.
        assert groups[id(model.layers["0"].experts.fused_w1w3.weight)]["num_experts"] == 8
        assert groups[id(model.layers["0"].experts.fused_w2.weight)]["num_experts"] == 4
        # DSpark has 2 routed experts -> fused_w1w3 gets 4, fused_w2 gets 2.
        assert groups[id(model.mtp[0].experts.fused_w1w3.weight)]["num_experts"] == 4
        assert groups[id(model.mtp[0].experts.fused_w2.weight)]["num_experts"] == 2

        assert "algorithm" not in groups[id(model.mtp[0].main_proj.weight)]
        assert "num_experts" not in groups[id(model.mtp[0].main_proj.weight)]
        lookup = groups[id(model.mtp[2].markov_head.embed.weight)]
        assert lookup["algorithm"] == "adamw" and lookup["lr"] == 2e-5 and lookup["weight_decay"] == 0.0
        head = groups[id(model.mtp[2].markov_head.head.weight)]
        assert head["algorithm"] == "adamw" and head["lr"] == 3e-5 and head["weight_decay"] == 0.01
        confidence = groups[id(model.mtp[2].confidence_head.proj.weight)]
        assert confidence["algorithm"] == "adamw" and confidence["lr"] == 4e-5 and confidence["weight_decay"] == 0.02

        # Draft-only training (`freeze_backbone=True`) builds Muon groups with only `mtp.*` parameters.
        frozen_backbone_model = build_model(tiny_mtp_config(freeze_backbone=True))
        with patch("xtuner.v1.config.optim.Muon") as muon_cls_frozen, patch("xtuner.v1.config.optim.dist"):
            MuonConfig(moe_gate_up_joint=True).build(frozen_backbone_model)
        frozen_groups = {id(p): group for group in muon_cls_frozen.call_args.args[0] for p in group["params"]}
        assert id(frozen_backbone_model.layers["0"].experts.fused_w1w3.weight) not in frozen_groups
        assert frozen_groups[id(frozen_backbone_model.mtp[0].experts.fused_w1w3.weight)]["num_experts"] == 2

    def test_markov_and_confidence_leaves_init_once(self) -> None:
        # 移除容器 init_weights 后，Markov/Confidence 叶子权重按非默认 initializer_range=0.05 各初始化一次且标准差正确。
        with patch("torch.cuda.Stream"), torch.device("meta"):
            model: Any = tiny_mtp_config(initializer_range=0.05).build()
        model.to_empty(device="cpu")
        target_ids = {
            id(model.mtp[2].markov_head.embed.weight): "markov_embed",
            id(model.mtp[2].markov_head.head.weight): "markov_head",
            id(model.mtp[2].confidence_head.proj.weight): "confidence_proj",
        }
        counts: dict[str, int] = dict.fromkeys(target_ids.values(), 0)
        stds: dict[str, list[float]] = {name: [] for name in target_ids.values()}
        real_normal = torch.nn.init.normal_

        def counting_normal(tensor: torch.Tensor, mean: float = 0.0, std: float = 1.0, **kwargs: Any):
            if id(tensor) in target_ids:
                name = target_ids[id(tensor)]
                counts[name] += 1
                stds[name].append(std)
            return real_normal(tensor, mean=mean, std=std, **kwargs)

        with patch("torch.nn.init.normal_", side_effect=counting_normal):
            model.init_weights()
        assert counts == {"markov_embed": 1, "markov_head": 1, "confidence_proj": 1}
        for name, values in stds.items():
            assert values == [0.05], (name, values)

    def test_hf_oracle_aligns_norms_in_fp32(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # XTUNER_HF_IMPL=true 下主干 final norm 与草稿 RMSNorm 均按 FP32 归一化后单次舍入，且无 rms_norm 死属性。
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        model: Any = build_model(tiny_mtp_config())
        model = model.to(torch.bfloat16)
        norms = [
            (name, mod) for name, mod in model.named_modules() if isinstance(mod, RMSNorm) and not mod.zero_centered
        ]
        names = {name for name, _ in norms}
        expected_norms = {"norm", "mtp.0.main_norm", "mtp.2.norm"}
        for idx in range(3):
            expected_norms.update({f"mtp.{idx}.self_attn.q_norm", f"mtp.{idx}.self_attn.kv_norm"})
        assert expected_norms <= names
        assert norms and all(not hasattr(mod, "rms_norm_fn") for _, mod in norms)

        x = torch.randn(1, 8, model.config.hidden_size, dtype=torch.bfloat16)
        for name, norm in (
            ("norm", model.norm),
            ("mtp.0.main_norm", model.mtp[0].main_norm),
            ("mtp.2.norm", model.mtp[2].norm),
        ):
            assert norm is not None
            xf = x.float()
            normed = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + norm.variance_epsilon)
            expected = (norm.weight.float() * normed).to(torch.bfloat16)
            torch.testing.assert_close(norm(x), expected, atol=0, rtol=0, msg=name)

    def test_hf_oracle_overrides_projection_block_size(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # XTUNER_HF_IMPL=true 下固定 projection_block_size 允许构建且前向被 oracle 覆盖为 0 行分块。
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        base = tiny_mtp_config()
        cfg = base.model_copy(
            update={
                "hc": base.hc.model_copy(update={"projection_block_size": 8}),
                "moe_ffn_cfg": base.moe_ffn_cfg.model_copy(update={"router_projection_block_size": 8}),
            }
        )
        model = build_model(cfg)
        assert model.config.hc.projection_block_size == 8
        assert model.config.moe_ffn_cfg.router_projection_block_size == 8

        import xtuner.v1.model.deepseek_v41.router as router_mod
        import xtuner.v1.module.decoder_layer.moe_components as moe_comp_mod
        import xtuner.v1.module.residual.hyper_connection as hc_mod

        recorded: list[int] = []
        for mod, attr in (
            (hc_mod, "fp32_linear"),
            (router_mod, "fp32_linear"),
            (moe_comp_mod, "fp32_linear"),
        ):
            original = getattr(mod, attr)

            def _record(*args: Any, _original=original, **kwargs: Any) -> torch.Tensor:
                recorded.append(int(kwargs["block_size"]))
                return _original(*args, **kwargs)

            monkeypatch.setattr(mod, attr, _record)

        batch = _packed_sft_batch(pack_max_length=20)
        with cpu_runtime_devices(), torch_moe_path():
            loss_ctx = model.build_loss_ctx_batch(batch)[0]
            out = model(batch[0]["seq_ctx"], loss_ctx)
        assert recorded and all(block == 0 for block in recorded)
        assert torch.isfinite(out.loss) and torch.isfinite(out.mtp_loss)


# --------------------------------------------------------------------------- strict checkpoint I/O


class TestDSparkLoading:
    """Strict loading of the native checkpoint layout."""

    def test_quantized_and_unquantized_mtp_checkpoints_load_strictly(self, tmp_path: Path) -> None:
        # 严格加载量化与未量化的三层草稿权重。
        for mode, quantized in (("quantized", True), ("plain", False)):
            directory = released_directory(tmp_path / mode, vocab_size=9, with_engram=True, with_mtp=True)
            source = build_model(DeepseekV41Config.from_hf(directory, enable_mtp=True))
            checkpoint = released_from_xtuner(source, quantized=quantized)
            if quantized:
                assert "mtp.0.main_proj.scale" in checkpoint
                assert "mtp.0.ffn.experts.0.w1.scale" in checkpoint
                assert checkpoint["mtp.0.ffn.experts.0.w1.weight"].dtype == torch.int8
            assert "mtp.0.ffn.gate.bias_vl" in checkpoint
            save_file(checkpoint, directory / "model.safetensors")

            loaded = build_model(DeepseekV41Config.from_hf(directory, enable_mtp=True))
            _, unloaded, missing = load_on_cpu(loaded, directory)
            assert not unloaded and not missing

            for name, parameter in loaded.state_dict().items():
                if name.startswith("engram_hash."):
                    continue
                keys = loaded.checkpoint_io.to_hf_key_list(name)
                pieces = [decoded_elementwise(checkpoint, k) for k in keys]
                expected = pieces[0] if len(pieces) == 1 else torch.cat([p.reshape(p.shape[0], -1) for p in pieces])
                assert torch.equal(
                    parameter.reshape(parameter.shape[0], -1).to(torch.bfloat16),
                    expected.reshape(expected.shape[0], -1),
                ), name

            # Backbone-only load (`enable_mtp=False`) on the exact same checkpoint must also succeed strictly.
            backbone_only = build_model(DeepseekV41Config.from_hf(directory, enable_mtp=False))
            _, b_unloaded, b_missing = load_on_cpu(backbone_only, directory)
            assert not b_unloaded and not b_missing

    def test_missing_mtp_scale_or_unknown_mtp_key_fails_strict_load(self, tmp_path: Path) -> None:
        # 拒绝缺少缩放张量或包含未知草稿权重的检查点。
        directory = released_directory(tmp_path / "strict", vocab_size=9, with_engram=False, with_mtp=True)
        source = build_model(DeepseekV41Config.from_hf(directory, enable_mtp=True))
        checkpoint = released_from_xtuner(source, quantized=True)

        missing_scale = dict(checkpoint)
        del missing_scale["mtp.0.main_proj.scale"]
        save_file(missing_scale, directory / "model.safetensors")
        target = build_model(DeepseekV41Config.from_hf(directory, enable_mtp=True))
        with pytest.raises(ValueError, match="mtp.0.main_proj.weight has no scale tensor"):
            load_on_cpu(target, directory)

        # 只接收会被反量化权重实际读取的尺度，不能把任意同名 scale 当作已加载。
        unused_scale = {**checkpoint, "mtp.0.main_norm.scale": torch.ones(1)}
        save_file(unused_scale, directory / "model.safetensors")
        with pytest.raises(RuntimeError, match="mtp.0.main_norm.scale"):
            load_on_cpu(target, directory)

        unknown_mtp = dict(checkpoint)
        unknown_mtp["mtp.1.main_proj.weight"] = torch.zeros(16, 48, dtype=torch.bfloat16)
        save_file(unknown_mtp, directory / "model.safetensors")
        target2 = build_model(DeepseekV41Config.from_hf(directory, enable_mtp=True))
        with pytest.raises(RuntimeError, match="mtp.1.main_proj.weight"):
            load_on_cpu(target2, directory)


# --------------------------------------------------------------------------- attention, masks & heads


class TestDSparkAttention:
    """Draft attention, packed documents and confidence gradients."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_sdpa_matches_eager_in_fp32_and_bf16(self, dtype: torch.dtype) -> None:
        # 对照两种精度下的 SDPA 与直接计算。
        torch.manual_seed(23)
        eager = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(attn_backend="eager"))).eval()
        sdpa = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(attn_backend="sdpa"))).eval()
        sdpa.load_state_dict(eager.state_dict())

        for model in (eager, sdpa):
            pinned = model.precision.param_names
            for name, param in model.named_parameters():
                if name not in pinned:
                    param.data = param.data.to(dtype)

        context_seq, draft_seq = 6, 5
        noise = torch.randn(1, draft_seq, 16, dtype=dtype)
        target = torch.randn(1, context_seq, 48, dtype=dtype)
        positions = torch.tensor([[0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6]])
        mask = torch.zeros(1, 1, draft_seq, context_seq + draft_seq, dtype=dtype)
        mask[..., 0] = -torch.inf

        with torch_moe_path():
            out_eager = eager.forward_dspark_backbone(noise, target, position_ids=positions, attention_mask=mask)
            out_sdpa = sdpa.forward_dspark_backbone(noise, target, position_ids=positions, attention_mask=mask)

        tol = (1e-5, 1e-6) if dtype == torch.float32 else (1e-2, 1e-2)
        torch.testing.assert_close(
            out_sdpa.normalized_hidden_states, out_eager.normalized_hidden_states, rtol=tol[0], atol=tol[1]
        )

    def test_swa_multi_anchor_mask_and_packed_doc_isolation(self) -> None:
        # 滑动窗口只允许读取当前文档与当前草稿块。
        anchors = torch.tensor([[1, 6]])
        keep = torch.tensor([[True, True]])
        doc_pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
        doc_ids = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]])

        positions = build_dspark_position_ids(anchors, context_sequence=8, block_size=5, context_position_ids=doc_pos)
        assert positions.tolist() == [[0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6]]

        mask = build_dspark_attention_mask(
            anchors,
            keep,
            context_sequence=8,
            block_size=5,
            sliding_window=4,
            dtype=torch.float32,
            context_doc_ids_tensor=doc_ids,
        )
        visible = mask[0, 0] == 0
        # Block 0 (anchor=1 in doc 0): sees only context key 0 + own block [8..13).
        assert visible[0, :8].tolist() == [True, False, False, False, False, False, False, False]
        assert visible[0, 8:13].all() and not visible[0, 13:].any()
        # Block 1 (anchor=6 in doc 1): window [2, 6) intersects doc 1 [4, 8) -> sees only keys 4, 5 + own block [13..18).
        assert visible[5, :8].tolist() == [False, False, False, False, True, True, False, False]
        assert visible[5, 13:18].all() and not visible[5, 8:13].any()

    @pytest.mark.parametrize("stop_gradient", [False, True])
    def test_confidence_head_stop_gradient(self, stop_gradient: bool) -> None:
        # 校验置信头的梯度截断开关。
        torch.manual_seed(19)
        model = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(confidence_head_stop_gradient=stop_gradient)))
        noise = torch.randn(1, 5, 16, requires_grad=True)
        target = torch.randn(1, 6, 48)
        positions = torch.tensor([[0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6]])
        mask = torch.zeros(1, 1, 5, 11)
        prev_ids = torch.tensor([[1, 2, 3, 4, 5]])

        with torch_moe_path():
            out = model.forward_dspark_backbone(
                noise,
                target,
                position_ids=positions,
                attention_mask=mask,
                previous_token_ids=prev_ids,
            )
        assert out.confidence_pred is not None
        out.confidence_pred.square().mean().backward()

        final = model.mtp[-1]
        assert final.confidence_head.proj.weight.grad is not None
        upstream_grads = [
            noise.grad,
            model.mtp[0].main_proj.weight.grad,
            model.mtp[0].experts.fused_w1w3.weight.grad,
            final.norm.weight.grad,
            final.markov_head.embed.weight.grad,
        ]
        if stop_gradient:
            assert all(g is None for g in upstream_grads)
        else:
            assert all(g is not None for g in upstream_grads)

    def test_stage_missing_pre_mix_folds_stream_zero(self) -> None:
        # pre_mix=None 等价于显式传入第 0 流独热权重，而不退回本站预测的 next_pre。
        torch.manual_seed(7)
        with cpu_runtime_devices(), torch_moe_path(), torch.no_grad():
            model = build_model(tiny_mtp_config()).eval()
            stage = model.mtp[0]
            hc_mult = model.config.hc.hc_mult
            streams = torch.randn(1, 5, hc_mult, 16)
            target = torch.randn(1, 6, 48)
            positions = torch.tensor([[0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6]])
            mask = torch.zeros(1, 1, 5, 11)
            one_hot = torch.zeros(1, 5, hc_mult, dtype=torch.float32)
            one_hot[..., 0] = 1.0
            uniform = torch.full_like(one_hot, 1.0 / hc_mult)

            out_none = stage(streams, None, target, position_ids=positions, attention_mask=mask)
            out_one = stage(streams, one_hot, target, position_ids=positions, attention_mask=mask)
            out_uniform = stage(streams, uniform, target, position_ids=positions, attention_mask=mask)

        assert torch.equal(out_none.streams, out_one.streams)
        assert torch.equal(out_none.pre_mix, out_one.pre_mix)
        assert not torch.equal(out_uniform.streams, out_one.streams)

    def test_stage_self_attn_hook_fires_before_mlp_pre_hook(self) -> None:
        # self.mlp 线性内联直调，确保 self_attn forward hook 先于 mlp forward pre-hook 触发（零回调反转）。
        torch.manual_seed(11)
        with cpu_runtime_devices(), torch_moe_path(), torch.no_grad():
            model = build_model(tiny_mtp_config()).eval()
            stage = model.mtp[0]
            events: list[str] = []

            def on_attn_done(module: torch.nn.Module, args: tuple[Any, ...], output: Any) -> None:
                events.append("self_attn_done")

            def on_mlp_pre(module: torch.nn.Module, args: tuple[Any, ...]) -> None:
                events.append("mlp_pre")

            with ExitStack() as stack:
                stack.enter_context(stage.self_attn.register_forward_hook(on_attn_done))
                stack.enter_context(stage.mlp.register_forward_pre_hook(on_mlp_pre))
                streams = torch.randn(1, 5, model.config.hc.hc_mult, 16)
                target = torch.randn(1, 6, 48)
                positions = torch.tensor([[0, 1, 2, 3, 4, 5, 2, 3, 4, 5, 6]])
                mask = torch.zeros(1, 1, 5, 11)
                out = stage(streams, None, target, position_ids=positions, attention_mask=mask)

        assert events == ["self_attn_done", "mlp_pre"]
        assert out.streams.shape == streams.shape


# --------------------------------------------------------------------------- XTuner training modes


def _packed_sft_batch(pack_max_length: int = 20):
    doc1: Any = {
        "input_ids": [1, 3, 4, 5, 6, 7, 8, 9],
        "labels": [-100, -100, 4, 5, 6, 7, 8, 9],
        "num_tokens": 8,
    }
    doc2: Any = {
        "input_ids": [1, 10, 11, 12, 13, 14, 15],
        "labels": [-100, -100, -100, 12, 13, 14, 15],
        "num_tokens": 7,
    }
    return sft_llm_collator(
        [[doc1, doc2]], pack_max_length=pack_max_length, padding_token_idx=2, pack_to_max_length=True
    )


class TestDSparkTraining:
    """Joint training and draft-only optimization."""

    @pytest.mark.parametrize(("stride", "count"), [(1, 5), (3, 3), (1024, 2)])
    def test_anchor_budget(self, stride: int, count: int) -> None:
        # 移位后两个文档分别有 5 和 2 个候选位置，另一行无监督，校验有效名额和归一化。
        with cpu_runtime_devices():
            cfg = tiny_dspark_cfg(num_anchors=5, tokens_per_anchor=stride, anchor_mode="dynamic")
            model = build_model(tiny_mtp_config(dspark=cfg))
            row = _packed_sft_batch()[0]
            empty = dict(row, loss_mask=torch.zeros_like(row["shifted_labels"]), global_row_index=1)
            active = dict(row, global_row_index=0)
            first, second = model.build_loss_ctx_batch([active, empty])
            data = first["dspark"].loss_kwargs
            unused = second["dspark"].loss_kwargs
            kept = data.anchor_positions[data.block_keep_mask]
            assert data.anchor_positions.shape == (1, 5)
            assert kept.numel() == count
            assert (kept[1:] > kept[:-1]).all()
            assert set(kept.tolist()) <= {2, 3, 4, 5, 6, 11, 12}
            assert kept[0] < 8 <= kept[-1]
            assert not data.eval_mask[~data.block_keep_mask].any()
            assert not unused.eval_mask.any() and not unused.block_keep_mask.any()
            assert data.global_denominator == data.eval_mask.sum()
            replay = model.build_loss_ctx_batch([empty, active])[1]["dspark"].loss_kwargs
            assert torch.equal(replay.anchor_positions, data.anchor_positions)
            forced = dict(active, anchor_positions=torch.tensor([[3, 4, 5, 6]]))
            actual = model.build_loss_ctx_batch([forced])[0]["dspark"].loss_kwargs
            assert torch.equal(actual.anchor_positions, forced["anchor_positions"])

    def test_anchor_budget_overflow(self) -> None:
        # 名额不足时，三个长短不同的文档都应有机会入选，同一行不能重复占用同一文档的首轮名额。
        remaining = torch.tensor([19 - i for i in range(20)] + [1, 0, 1, 0]).expand(128, -1)
        anchors, keep = sample_anchor_positions(
            seq_len=24,
            loss_mask=torch.ones_like(remaining),
            num_anchors=2,
            tokens_per_anchor=128,
            device=torch.device("cpu"),
            doc_remaining=remaining,
            generator=torch.Generator().manual_seed(101),
        )
        docs = (anchors >= 20).long() + (anchors >= 22).long()
        assert keep.all() and (docs[:, 0] != docs[:, 1]).all()
        assert set(docs.flatten().tolist()) == {0, 1, 2}
        assert not torch.isin(anchors, torch.tensor([19, 21, 23])).any()
        with pytest.raises(ValueError, match="tokens_per_anchor"):
            tiny_dspark_cfg(tokens_per_anchor=0)

    @pytest.mark.parametrize("prioritize_spans", [False, True])
    def test_standalone_anchor_budget(self, prioritize_spans: bool) -> None:
        # 单独调用草稿模型也应按行预算采样，不能因为入口不同回退到均匀抽满。
        with cpu_runtime_devices(), torch_moe_path(), torch.no_grad():
            cfg = tiny_dspark_cfg(
                num_anchors=3 if prioritize_spans else 5,
                tokens_per_anchor=None if prioritize_spans else 1024,
                anchor_mode="dynamic",
                prioritize_spans=prioritize_spans,
            )
            model = build_model(tiny_mtp_config(dspark=cfg))
            row = dict(_packed_sft_batch()[0], global_row_index=9)
            if prioritize_spans:
                row["shifted_labels"][0, 3] = -100
            expected = model.build_loss_ctx_batch([row])[0]["dspark"].loss_kwargs
            ctx = row["seq_ctx"]
            ids, mask, positions, remaining, _ = derive_packing_and_loss_mask(ctx, row["shifted_labels"])
            actual = model.forward_dspark(
                ids,
                torch.randn(1, ids.size(1), 48),
                mask,
                position_ids=positions,
                seq_lens=ctx.cu_seq_lens_q.diff().unsqueeze(0),
                doc_remaining=remaining,
                global_row_index=9,
            )
            assert expected.block_keep_mask.sum() == (3 if prioritize_spans else 2)
            assert torch.equal(actual.block_keep_mask, expected.block_keep_mask)
            assert torch.equal(actual.target_ids, expected.target_ids)
            assert torch.equal(actual.eval_mask, expected.eval_mask)

    @pytest.mark.parametrize(("stride", "count"), [(None, 4), (2, 3), (1024, 2)])
    def test_anchor_span_coverage(self, stride: int | None, count: int) -> None:
        # 每篇文档各有两个不连续的监督段。即使名额只能覆盖部分片段，也应保留两篇文档。
        with cpu_runtime_devices():
            cfg = tiny_dspark_cfg(
                num_anchors=4, tokens_per_anchor=stride, prioritize_spans=True, anchor_mode="dynamic"
            )
            model = build_model(tiny_mtp_config(dspark=cfg))
            row = _packed_sft_batch()[0]
            mask = torch.tensor([[0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0]])
            rows = [dict(row, loss_mask=mask, global_row_index=i) for i in range(8)]
            spans = ({1, 2, 3}, {6}, {9}, {12})
            for ctx in model.build_loss_ctx_batch(rows):
                data = ctx["dspark"].loss_kwargs
                kept = set(data.anchor_positions[data.block_keep_mask].tolist())
                assert len(kept) == count == sum(bool(kept & span) for span in spans)
                assert min(kept) < 8 <= max(kept)
                assert not data.eval_mask[~data.block_keep_mask].any()
                assert mask[0, data.safe_label_indices[data.eval_mask]].all()

    def test_anchor_sampling_replays_global_rows(self) -> None:
        # 相同组包在不同全局行独立抽样，恢复时复现原锚点，固定模式和外部指定位置保持不变。
        with cpu_runtime_devices():
            model = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(anchor_mode="dynamic")))
            row = _packed_sft_batch()[0]

            def sample(*indices):
                batch = [dict(row, global_row_index=i) for i in indices]
                return torch.cat(
                    [ctx["dspark"].loss_kwargs.anchor_positions for ctx in model.build_loss_ctx_batch(batch)]
                )

            before = torch.get_rng_state()
            anchors = sample(0, 1, 8, 9)
            assert torch.equal(torch.get_rng_state(), before)
            assert not torch.equal(anchors[0], anchors[1])
            assert not torch.equal(anchors[:2], anchors[2:])
            assert torch.equal(sample(9, 8), anchors[[3, 2]])
            with pytest.raises(ValueError, match="global_row_index"):
                model.build_loss_ctx_batch([row])
            (ctx,) = model.build_loss_ctx_batch([dict(row, anchor_positions=anchors[1:2])])
            assert torch.equal(ctx["dspark"].loss_kwargs.anchor_positions, anchors[1:2])

            model.config.dspark.anchor_mode = "fixed"
            assert torch.equal(sample(8, 9), anchors[:1].expand(2, -1))

    @pytest.mark.parametrize("hf_oracle", [False, True])
    def test_uneven_rows_preserve_loss_arithmetic(self, hf_oracle: bool, monkeypatch: pytest.MonkeyPatch) -> None:
        # 7 行各 80 个有效位置，另一行有 78 个。两种等价的平均方式在 FP32 反向舍入时会不同。
        monkeypatch.setenv("XTUNER_HF_IMPL", "true" if hf_oracle else "false")
        with cpu_runtime_devices():
            model = build_model(
                tiny_mtp_config(dspark=tiny_dspark_cfg(num_anchors=16, l1_loss_alpha=0, confidence_head_alpha=0))
            )
            batch = [_packed_sft_batch()[0] for _ in range(8)]
            for item in batch:
                item["anchor_positions"] = torch.full((1, 16), 1, dtype=torch.long)
                item["loss_mask"] = torch.ones_like(item["shifted_labels"], dtype=torch.float32)
            batch[1]["anchor_positions"][0, 0] = 4
            ctx = model.build_loss_ctx_batch(batch)[0]["dspark"]
            assert ctx.loss_kwargs.loss_weight_mask.sum().item() == 80
            assert ctx.loss_kwargs.global_denominator.item() == 638
            logits = torch.zeros(1, 16, 5, VOCAB, requires_grad=True)
            inputs = DeepseekV41DSparkHeadInputs(torch.zeros(1, 16, 5, 1), logits, None, None)
            loss, _ = ctx.forward(inputs, torch.zeros(VOCAB, 1))
            total = torch.nn.functional.cross_entropy(
                logits.flatten(0, 2), ctx.loss_kwargs.target_ids.flatten(), reduction="none"
            ).sum()
            expected = total / 80 * ((80 + 1e-6) / (638 + 1e-6)) if hf_oracle else total / 638
            torch.testing.assert_close(loss, expected, rtol=0, atol=0)
            actual_grad = torch.autograd.grad(loss, logits)[0]
            expected_grad = torch.autograd.grad(expected, logits)[0]
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_joint_detached_attached_and_frozen_backbone_training(self) -> None:
        # 检查目标特征的梯度开关与仅训练草稿时的更新。
        batch = _packed_sft_batch(pack_max_length=20)
        seq_ctx = batch[0]["seq_ctx"]

        with cpu_runtime_devices():
            # 1. Joint training with default detach_target_features=True: mtp_loss alone does not touch backbone.
            # PyTorch 2.9 AOTAutograd 的 donated_buffer 与 backward(retain_graph=True) 梯度探针冲突，此处显式关编译。
            torch.manual_seed(0)
            joint_model = build_model(
                tiny_mtp_config(dspark=tiny_dspark_cfg(detach_target_features=True), compile_cfg=False)
            )
            loss_ctx_list = joint_model.build_loss_ctx_batch(batch)
            with torch_moe_path():
                outputs = joint_model(seq_ctx, loss_ctx_list[0])
            assert outputs.loss is not None and outputs.mtp_loss is not None
            assert "dspark_accept_rate" in outputs.extra_info and "dspark_tau" in outputs.extra_info

            outputs.mtp_loss.backward(retain_graph=True)
            assert all(p.grad is None for p in joint_model.layers.parameters())
            assert joint_model.mtp[0].main_proj.weight.grad is not None
            assert joint_model.mtp[2].markov_head.head.weight.grad is not None
            assert joint_model.mtp[2].confidence_head.proj.weight.grad is not None

            joint_model.zero_grad()
            (outputs.loss + outputs.mtp_loss).backward()
            assert joint_model.layers["0"].experts.fused_w1w3.weight.grad is not None
            assert joint_model.mtp[0].experts.fused_w1w3.weight.grad is not None

            # 2. detach_target_features=False: mtp_loss backpropagates into captured target layers [3, 4, 5].
            torch.manual_seed(0)
            attached_model = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(detach_target_features=False)))
            loss_ctx_attached = attached_model.build_loss_ctx_batch(batch)
            with torch_moe_path():
                out_attached = attached_model(seq_ctx, loss_ctx_attached[0])
            out_attached.mtp_loss.backward()
            assert attached_model.layers["3"].experts.fused_w1w3.weight.grad is not None

            # 3. freeze_backbone=True: backbone runs under no_grad, optimizer step lowers mtp_loss cleanly.
            torch.manual_seed(0)
            draft_only = build_model(tiny_mtp_config(freeze_backbone=True, dspark=tiny_dspark_cfg(anchor_seed=11)))
            assert not any(p.requires_grad for p in draft_only.layers.parameters())
            loss_ctx_draft = draft_only.build_loss_ctx_batch(batch)
            with torch_moe_path():
                out_before = draft_only(seq_ctx, loss_ctx_draft[0])
            assert not out_before.loss.requires_grad
            assert out_before.mtp_loss.requires_grad
            (out_before.loss + out_before.mtp_loss).backward()
            assert all(p.grad is None for p in draft_only.layers.parameters())
            for name, param in draft_only.mtp.named_parameters():
                if param.requires_grad:
                    assert param.grad is not None and torch.isfinite(param.grad).all(), name
            opt = torch.optim.AdamW([p for _, p in draft_only.trainable_parameters()], lr=1e-2)
            opt.step()
            opt.zero_grad()
            loss_ctx_after = draft_only.build_loss_ctx_batch(batch)
            with torch_moe_path():
                out_after = draft_only(seq_ctx, loss_ctx_after[0])
            assert float(out_after.mtp_loss.detach()) < float(out_before.mtp_loss.detach())

    def test_captured_targets_cleared_after_forward_and_errors(self) -> None:
        # detach_target_features=False 时，主干不在实例上留存 carry，前向结束或中途抛错后捕获特征被回收。
        batch = _packed_sft_batch(pack_max_length=20)
        seq_ctx = batch[0]["seq_ctx"]
        with cpu_runtime_devices(), torch_moe_path():
            torch.manual_seed(0)
            model = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(detach_target_features=False)))
            loss_ctx = model.build_loss_ctx_batch(batch)[0]
            hooks = model.stack_hooks

            seen_ids: set[int] = set()
            target_refs: list[weakref.ref[torch.Tensor]] = []
            orig_on_layer_end = hooks.on_layer_end

            def spy_on_layer_end(*args: Any, **kwargs: Any) -> Any:
                hidden, next_carry = orig_on_layer_end(*args, **kwargs)
                stack_acc = args[5] if len(args) > 5 else kwargs.get("stack_acc")
                if stack_acc is not None:
                    for tensor in stack_acc.dspark_targets.values():
                        if tensor is not None and id(tensor) not in seen_ids:
                            seen_ids.add(id(tensor))
                            target_refs.append(weakref.ref(tensor))
                return hidden, next_carry

            # 直接赋值普通函数而非 MagicMock，避免 mock 的 call_args_list 自身持有 carry/layer_out 干扰弱引用回收。
            hooks.on_layer_end = spy_on_layer_end  # type: ignore[method-assign]
            try:
                out = model(seq_ctx, loss_ctx)
                assert not hasattr(model, "_last_stack_static_carry")
                assert len(target_refs) == 3
                expected_mtp = out.mtp_loss.detach().clone()
                out.mtp_loss.backward()
                del out
                gc.collect()
                assert all(ref() is None for ref in target_refs)

                target_refs.clear()
                seen_ids.clear()
                with patch.object(model.norm, "forward", side_effect=RuntimeError("boom")):
                    with pytest.raises(RuntimeError, match="boom"):
                        model(seq_ctx, loss_ctx)
                assert not hasattr(model, "_last_stack_static_carry")
                assert len(target_refs) == 3
                gc.collect()
                assert all(ref() is None for ref in target_refs)
            finally:
                hooks.on_layer_end = orig_on_layer_end

            out_retry = model(seq_ctx, loss_ctx)
            torch.testing.assert_close(out_retry.mtp_loss, expected_mtp, rtol=0, atol=0)

    def test_activation_checkpointing_matches_uncheckpointed_mtp(self) -> None:
        # 重计算前后草稿损失和梯度一致。
        from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing

        batch = _packed_sft_batch(pack_max_length=18)
        seq_ctx = batch[0]["seq_ctx"]

        torch.manual_seed(5)
        eager_model = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(anchor_seed=13)))
        ckpt_model = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(anchor_seed=13)))
        ckpt_model.load_state_dict(eager_model.state_dict())
        fsdp_cfg = FSDPConfig(recompute_ratio=1.0, torch_compile=False)
        ckpt_model.fsdp_config = fsdp_cfg
        for group in ckpt_model.fsdp_block_groups(fsdp_cfg):
            if isinstance(group.blocks, torch.nn.ModuleDict):
                for idx in list(group.blocks.keys()):
                    group.blocks[idx] = apply_activation_checkpointing(group.blocks[idx])
            elif isinstance(group.blocks, torch.nn.ModuleList):
                for mtp_idx in range(len(group.blocks)):
                    group.blocks[mtp_idx] = apply_activation_checkpointing(group.blocks[mtp_idx])

        with cpu_runtime_devices(), torch_moe_path():
            out_eager = eager_model(seq_ctx, eager_model.build_loss_ctx_batch(batch)[0])
            (out_eager.loss + out_eager.mtp_loss).backward()

            out_ckpt = ckpt_model(seq_ctx, ckpt_model.build_loss_ctx_batch(batch)[0])
            (out_ckpt.loss + out_ckpt.mtp_loss).backward()

        torch.testing.assert_close(out_ckpt.mtp_loss, out_eager.mtp_loss, rtol=1e-6, atol=1e-6)
        ckpt_grads = {
            clean_checkpoint_fqn(name): p.grad for name, p in ckpt_model.named_parameters() if p.grad is not None
        }
        for name, p in eager_model.named_parameters():
            if p.grad is not None:
                torch.testing.assert_close(ckpt_grads[name], p.grad, rtol=1e-5, atol=1e-6, msg=name)


# --------------------------------------------------------------------------- FSDP2 + SP=2 CPU gloo


def _check_router_counts(model, output) -> None:
    # 直接调用模型时也要读完训练器通常会消费的异步路由统计。
    counts = output.tokens_per_expert_global
    assert counts.shape == (len(model.layers), model.config.n_routed_experts)
    assert (counts.sum(dim=-1) > 0).all()


def _sp_fsdp_worker(rank: int, world_size: int, store_path: str, out_path: str, hf_oracle: bool = False) -> None:
    torch.set_num_threads(1)
    os.environ["XTUNER_HF_IMPL"] = "true" if hf_oracle else "false"
    dist.init_process_group(
        backend="gloo",
        store=dist.FileStore(store_path, world_size),
        rank=rank,
        world_size=world_size,
    )
    try:
        torch.manual_seed(42)
        sp_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("sp",))
        cfg = tiny_mtp_config(
            dspark=tiny_dspark_cfg(
                anchor_seed=29, anchor_mode="fixed" if hf_oracle else "dynamic", detach_target_features=False
            ),
        )
        model = build_model(cfg, device="cpu")
        state_file = f"{out_path}.init.pt"
        if rank == 0:
            torch.save(model.state_dict(), state_file)
        dist.barrier()
        model.load_state_dict(torch.load(state_file, weights_only=True))

        fsdp_cfg = FSDPConfig(
            param_dtype=torch.float32,
            reduce_dtype=torch.float32,
            recompute_ratio=1.0,
            torch_compile=False,
        )
        with cpu_runtime_devices():
            model.fully_shard(fsdp_cfg)

            batch = _packed_sft_batch(pack_max_length=16)
            batch[0]["global_row_index"] = 8
            loss_ctx_list = model.build_loss_ctx_batch(batch, sp_mesh=sp_mesh)
            shard_seq_ctx = batch[0]["seq_ctx"].split(sp_mesh)
            with torch_moe_path():
                outputs = model(shard_seq_ctx, loss_ctx_list[0])
                _check_router_counts(model, outputs)
                total = outputs.loss + outputs.mtp_loss
                total.backward()
            model.scale_and_reduce_grad()

        full_grads: dict[str, torch.Tensor] = {}
        for name, param in model.named_parameters():
            if param.grad is not None:
                clean = model._clean_param_name(name)
                grad = param.grad.full_tensor() if hasattr(param.grad, "full_tensor") else param.grad
                full_grads[clean] = grad.detach().cpu().clone()

        if rank == 0:
            torch.save(
                {
                    "loss": outputs.loss.detach().cpu(),
                    "mtp_loss": outputs.mtp_loss.detach().cpu(),
                    "grads": full_grads,
                },
                out_path,
            )
    finally:
        dist.destroy_process_group()


class TestDSparkSequenceParallel:
    """检查混合精度以及分片后的主干和草稿输出。"""

    @pytest.mark.parametrize("recompute_ratio", [0.0, 1.0])
    def test_bf16_fsdp_preserves_fp32_pre_mix(self, tmp_path: Path, recompute_ratio: float) -> None:
        # 在 FSDP 输入转换之后读取实际系数，验证有无重计算时跨层传值都不会降精度。
        dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "mix_store"), 1), rank=0, world_size=1)
        try:
            with cpu_runtime_devices(), torch_moe_path(), ExitStack() as hooks:
                model = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(attn_backend="sdpa")))
                model.fully_shard(
                    FSDPConfig(
                        param_dtype=torch.bfloat16,
                        reduce_dtype=torch.float32,
                        recompute_ratio=recompute_ratio,
                        torch_compile=False,
                    )
                )
                dtypes = []

                def observe(module, args, kwargs):
                    if kwargs.get("carry") is not None:
                        mix = kwargs["carry"].pre_mix
                    else:
                        mix = kwargs["pre_mix"] if "pre_mix" in kwargs else args[1]
                    if mix is not None:
                        dtypes.append((args[0].dtype, mix.dtype))

                for layer in [*model.layers.values(), *model.mtp]:
                    block = unwrap_checkpoint(layer)
                    hooks.enter_context(block.register_forward_pre_hook(observe, with_kwargs=True))
                attention = torch.nn.functional.scaled_dot_product_attention
                sdpa = hooks.enter_context(
                    patch.object(torch.nn.functional, "scaled_dot_product_attention", wraps=attention)
                )
                batch = _packed_sft_batch(pack_max_length=16)
                output = model(batch[0]["seq_ctx"], model.build_loss_ctx_batch(batch)[0])
                _check_router_counts(model, output)
                assert dtypes == [(torch.bfloat16, torch.float32)] * (len(model.layers) - 1 + len(model.mtp))
                assert len(sdpa.call_args_list) == len(model.mtp)
                for call in sdpa.call_args_list:
                    assert [x.dtype for x in call.args[:3]] == [torch.bfloat16] * 3
                    assert call.kwargs["attn_mask"].dtype == torch.float32
                (output.loss + output.mtp_loss).backward()
        finally:
            dist.destroy_process_group()

    def test_fsdp2_bf16_tied_fp32_lm_head_and_dspark_entry_dtype_alignment(self, tmp_path: Path) -> None:
        # 验证 F1：tie_head=True + fp32_lm_head=True 绑定 FP32 embed_tokens 与 DSpark 在 FSDP2 BF16 (fsdp_cast_forward_inputs=False)
        # 下前反向均无 dtype 冲突、loss/mtp_loss 有限、embed_tokens 收到非零梯度，且外部 FP32 inputs_embeds 入口同样对齐。
        dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "f1_store"), 1), rank=0, world_size=1)
        try:
            with cpu_runtime_devices(), torch_moe_path():
                cfg = tiny_mtp_config(
                    tie_word_embeddings=True,
                    dspark=tiny_dspark_cfg(attn_backend="sdpa", anchor_seed=19),
                )
                model = build_model(cfg)
                model.fully_shard(
                    FSDPConfig(
                        param_dtype=torch.bfloat16,
                        reduce_dtype=torch.float32,
                        fp32_lm_head=True,
                        recompute_ratio=0.0,
                        torch_compile=False,
                    )
                )
                assert model.embed_tokens.weight is model.lm_head.weight
                assert model.embed_tokens.weight.dtype == torch.float32

                # 1) token_ids 路径：FP32 tied embed_tokens + DSpark noise_embeddings 均在进入 BF16 层前对齐。
                batch = _packed_sft_batch(pack_max_length=16)
                loss_ctx = model.build_loss_ctx_batch(batch)[0]
                out = model(batch[0]["seq_ctx"], loss_ctx)
                assert out.loss is not None and torch.isfinite(out.loss).all()
                assert out.mtp_loss is not None and torch.isfinite(out.mtp_loss).all()
                (out.loss + out.mtp_loss).backward()
                grad = model.embed_tokens.weight.grad
                assert grad is not None
                grad_full = grad.full_tensor() if hasattr(grad, "full_tensor") else grad
                assert torch.isfinite(grad_full).all() and grad_full.norm().item() > 0

                # 2) 外部 FP32 inputs_embeds 路径同样对齐 BF16 且保留梯度回流。
                model.zero_grad(set_to_none=True)
                fp32_embeds = torch.randn(1, 16, cfg.hidden_size, dtype=torch.float32, requires_grad=True)
                emb_seq_ctx = batch[0]["seq_ctx"].copy(inputs_embeds=fp32_embeds)
                out_emb = model(emb_seq_ctx, model.build_loss_ctx_batch(batch)[0])
                assert out_emb.loss is not None and torch.isfinite(out_emb.loss).all()
                assert out_emb.mtp_loss is not None and torch.isfinite(out_emb.mtp_loss).all()
                (out_emb.loss + out_emb.mtp_loss).backward()
                assert fp32_embeds.grad is not None and torch.isfinite(fp32_embeds.grad).all()
                assert fp32_embeds.grad.norm().item() > 0
        finally:
            dist.destroy_process_group()

    @pytest.mark.parametrize("hf_oracle", [False, True])
    def test_fsdp2_and_sequence_parallel_match_single_rank_in_fp32(
        self, tmp_path: Path, hf_oracle: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 常规及参考路径下，分片和序列并行恢复的 FP32 结果与单进程一致。
        monkeypatch.setenv("XTUNER_HF_IMPL", "true" if hf_oracle else "false")
        world_size = 2
        store_path = str(tmp_path / "gloo_store")
        out_path = str(tmp_path / "sp_result.pt")
        repo_root = str(Path(__file__).resolve().parents[3])
        worker_env = {**os.environ, "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")}
        procs = [
            subprocess.Popen(
                [
                    sys.executable,
                    __file__,
                    "sp_worker",
                    str(rank),
                    str(world_size),
                    store_path,
                    out_path,
                    str(int(hf_oracle)),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=worker_env,
            )
            for rank in range(world_size)
        ]
        try:
            stderrs = [p.communicate(timeout=180)[1] for p in procs]
        except subprocess.TimeoutExpired:
            for p in procs:
                p.kill()
            raise
        assert [p.returncode for p in procs] == [0] * world_size, stderrs

        sp_res = torch.load(out_path, weights_only=True)
        init_state = torch.load(f"{out_path}.init.pt", weights_only=True)

        torch.set_num_threads(1)
        single = build_model(
            tiny_mtp_config(
                # 参考回放保持基础种子，训练对照则重放第 8 行的种子。
                dspark=tiny_dspark_cfg(anchor_seed=29 if hf_oracle else 29 + 8, detach_target_features=False),
            ),
            device="cpu",
        )
        single.load_state_dict(init_state)
        batch = _packed_sft_batch(pack_max_length=16)
        with cpu_runtime_devices():
            loss_ctx_single = single.build_loss_ctx_batch(batch, sp_mesh=None)
            with torch_moe_path():
                out_single = single(batch[0]["seq_ctx"], loss_ctx_single[0])
                (out_single.loss + out_single.mtp_loss).backward()

        torch.testing.assert_close(sp_res["loss"], out_single.loss.detach(), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(sp_res["mtp_loss"], out_single.mtp_loss.detach(), rtol=1e-5, atol=1e-5)
        for name, param in single.named_parameters():
            if param.grad is None:
                continue
            actual, expected = sp_res["grads"][name], param.grad.detach()
            denom = max(float(expected.norm()), GRADIENT_NORM_FLOOR)
            diff = float((actual - expected).norm()) / denom
            assert diff <= 2e-4, f"{name}: diff={diff:.3e} (norm={float(expected.norm()):.3e})"


if __name__ == "__main__" and len(sys.argv) in (6, 7) and sys.argv[1] == "sp_worker":
    _sp_fsdp_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6:] == ["1"])


# --------------------------------------------------------------------------- AutoModel parity


def _reference_target_features(
    ref_target: Any,
    input_ids: torch.Tensor,
    *,
    doc_lengths: list[int] | None = None,
) -> SimpleNamespace:
    """Capture AutoModel's DSpark target features and final norm output per
    packed document."""
    target_layer_ids = [3, 4, 5]
    modules = ref_target.get_dspark_target_feature_modules(target_layer_ids)
    lengths = doc_lengths or [input_ids.shape[1]]
    features, lasts = [], []
    start = 0
    for length in lengths:
        end = start + length
        fd: dict[int, torch.Tensor] = {}
        handles = [
            mod.register_forward_pre_hook(lambda _m, args, _lid=lid: fd.__setitem__(_lid, args[0].mean(dim=2)))
            for lid, mod in zip(target_layer_ids, modules, strict=True)
        ]
        last: list[torch.Tensor] = []
        handles.append(ref_target.model.norm.register_forward_hook(lambda _m, _args, out: last.append(out)))
        try:
            with torch.no_grad():
                ref_target.model(
                    input_ids[:, start:end],
                    position_ids=torch.arange(length).unsqueeze(0),
                    attention_mask=torch.ones_like(input_ids[:, start:end]),
                )
        finally:
            for handle in handles:
                handle.remove()
        features.append(torch.cat([fd[lid] for lid in target_layer_ids], dim=-1))
        lasts.append(last[0])
        start = end
    return SimpleNamespace(
        target_hidden_states=torch.cat(features, dim=1),
        target_last_hidden_states=torch.cat(lasts, dim=1),
    )


@needs_automodel
class TestAutoModelDSparkParity:
    """FP32 forward, loss, and parameter-gradient parity against NVIDIA NeMo
    AutoModel."""

    def _build_pair(self, *, detach_target: bool = True):
        from nemo_automodel.components.models.common import BackendConfig

        ref = load_automodel_deepseek_v41()
        backend = BackendConfig(
            attn="eager",
            linear="torch",
            rms_norm="torch_fp32",
            experts="torch_mm",
            dispatcher="torch",
        )
        text_cfg = ref.config.DeepseekV41TextConfig(
            vocab_size=VOCAB,
            hidden_size=16,
            moe_intermediate_size=16,
            num_hidden_layers=6,
            num_attention_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            q_lora_rank=8,
            o_lora_rank=8,
            o_groups=1,
            sliding_window=4,
            n_routed_experts=4,
            num_experts_per_tok=2,
            compress_ratios=[0, 0, 2, 2, 1, 1, 0, 0, 0],
            kv_source_layer_ids=[2, 4],
            index_source_layer_ids=[2, 4, 5],
            index_n_heads=2,
            index_head_dim=8,
            index_topk=2,
            candidate_source_layer_id=4,
            candidate_topk_blocks=2,
            candidate_block_size=2,
            engram_layer_ids=[],
            engram_num_embeddings=[],
            num_nextn_predict_layers=3,
            dspark_block_size=5,
            dspark_noise_token_id=VOCAB - 1,
            dspark_target_layer_ids=[3, 4, 5],
            dspark_markov_rank=4,
            dspark_n_routed_experts=2,
            dspark_num_experts_per_tok=2,
            dtype="float32",
        )
        top_cfg = ref.config.DeepseekV41Config(
            text_config=text_cfg,
            vision_config=ref.config.DeepseekV41VisionConfig(num_hidden_layers=0),
        )
        torch.manual_seed(101)
        ref_target = ref.model.DeepseekV41ForCausalLM(top_cfg, backend=backend)
        ref_target.initialize_weights(torch.device("cpu"), dtype=torch.float32)

        ref_draft = ref.dspark.DeepseekV41DSparkModel(
            text_cfg,
            backend,
            num_anchors=2,
            enable_confidence_head=True,
            confidence_head_stop_gradient=False,
        )
        ref_draft.initialize_embeddings_and_head(
            embed_tokens=ref_target.get_input_embeddings(),
            lm_head=ref_target.get_output_embeddings(),
            freeze=True,
        )

        # Export both AutoModel target and AutoModel DSpark into released HF tensor names (FP32).
        hf_tensors = {}
        target_adapter = ref.state_dict_adapter.DeepseekV41StateDictAdapter(
            top_cfg, ref_target.moe_config, backend, dtype=torch.float32
        )
        hf_tensors.update(target_adapter.to_hf(ref_target.state_dict()))
        draft_hf = ref_draft.state_dict_adapter.to_hf(ref_draft.state_dict())
        for k, v in draft_hf.items():
            if k.startswith("mtp."):
                hf_tensors[k] = v

        xt_cfg = tiny_mtp_config(
            dspark=tiny_dspark_cfg(
                num_anchors=2,
                attn_backend="eager",
                detach_target_features=detach_target,
                detach_embed_and_head=True,
            ),
        )
        xt_model = build_model(xt_cfg)
        with torch.no_grad():
            for name, param in xt_model.state_dict().items():
                keys = xt_model.checkpoint_io.to_hf_key_list(name)
                pieces = [hf_tensors[k].to(param.dtype) for k in keys]
                merged = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
                param.copy_(merged)

        return ref, ref_target, ref_draft, xt_model

    @pytest.mark.parametrize("hf_oracle", [False, True])
    def test_single_and_packed_forward_loss_and_gradients_match_automodel(
        self, hf_oracle: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 对照 AutoModel 的单文档及打包样本前向、损失和梯度。
        monkeypatch.setenv("XTUNER_HF_IMPL", "true" if hf_oracle else "false")
        ref, ref_target, ref_draft, xt_model = self._build_pair()
        ref_target.eval()

        # Case 1: Single unpacked sequence with fixed anchors.
        raw_ids = torch.tensor([[1, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]])
        raw_labels = torch.tensor([[-100, -100, -100, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]])
        input_ids = raw_ids[:, :-1]
        loss_mask = (raw_labels[:, :-1] != -100).float()
        anchors = torch.tensor([[3, 6]])
        keep_mask = torch.tensor([[True, True]])

        ref_batch = _reference_target_features(ref_target, input_ids)
        seq_ctx = SequenceContext.from_input_ids((cast("torch.LongTensor", input_ids),), device="cpu")
        data_batch = [
            {
                "seq_ctx": seq_ctx,
                "shifted_labels": raw_labels[:, 1:],
                "anchor_positions": anchors,
                "block_keep_mask": keep_mask,
            }
        ]
        with cpu_runtime_devices():
            loss_ctx_list = xt_model.build_loss_ctx_batch(data_batch)
            with torch_moe_path():
                xt_out = xt_model(seq_ctx, loss_ctx_list[0])
                xt_dspark_out = xt_model.forward_dspark(
                    input_ids,
                    ref_batch.target_hidden_states,
                    loss_mask,
                    target_last_hidden_states=ref_batch.target_last_hidden_states,
                    anchor_positions=anchors,
                    block_keep_mask=keep_mask,
                )

        with patch.object(ref.dspark, "sample_anchor_positions", return_value=(anchors, keep_mask)):
            ref_dspark_out = ref_draft(
                input_ids=input_ids,
                target_hidden_states=ref_batch.target_hidden_states,
                loss_mask=loss_mask,
                target_last_hidden_states=ref_batch.target_last_hidden_states,
            )

        assert relative_l2(xt_dspark_out.draft_logits, ref_dspark_out.draft_logits) <= LOGITS_MAX_RELATIVE_L2
        torch.testing.assert_close(xt_dspark_out.confidence_pred, ref_dspark_out.confidence_pred, rtol=1e-5, atol=1e-5)
        assert torch.equal(xt_dspark_out.eval_mask, ref_dspark_out.eval_mask)
        assert torch.equal(xt_dspark_out.target_ids, ref_dspark_out.target_ids)

        ref_loss, ref_terms = ref.dspark_loss.compute_dspark_loss(
            outputs=ref_dspark_out,
            loss_decay_gamma=None,
            ce_loss_alpha=1.0,
            l1_loss_alpha=1.0,
            confidence_head_alpha=1.0,
            return_terms=True,
        )
        torch.testing.assert_close(xt_out.mtp_loss, ref_loss, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(xt_out.extra_info["dspark_ce_loss"], ref_terms["ce_loss"], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(xt_out.extra_info["dspark_l1_loss"], ref_terms["l1_loss"], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            xt_out.extra_info["dspark_confidence_loss"], ref_terms["confidence_loss"], rtol=1e-5, atol=1e-5
        )

        xt_model.zero_grad()
        ref_draft.zero_grad()
        xt_out.mtp_loss.backward()
        ref_loss.backward()

        ref_grad_hf = ref_draft.state_dict_adapter.to_hf(
            {name: p.grad for name, p in ref_draft.named_parameters() if p.grad is not None}
        )
        for name, param in xt_model.named_parameters():
            if not name.startswith("mtp.") or param.grad is None:
                continue
            keys = xt_model.checkpoint_io.to_hf_key_list(name)
            pieces = [ref_grad_hf[k] for k in keys]
            expected_grad = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
            denom = max(float(expected_grad.norm()), GRADIENT_NORM_FLOOR)
            err = float((param.grad - expected_grad).norm()) / denom
            assert err <= GRADIENT_MAX_RELATIVE_L2, f"{name}: rel_err={err:.3e}"

        # Case 2: Packed multi-document row starting off compression boundaries (lengths 5 and 7).
        xt_model.zero_grad()
        ref_draft.zero_grad()
        packed_ids = torch.tensor([[1, 3, 4, 5, 6, 1, 10, 11, 12, 13, 14, 15]])
        packed_shifted = torch.tensor([[-100, 4, 5, 6, -100, -100, 11, 12, 13, 14, 15, 20]])
        packed_loss_mask = torch.tensor([[0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]])
        packed_pos = torch.tensor([[0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5, 6]])
        seq_lens = torch.tensor([[5, 7]])
        doc_remaining = torch.tensor([[4, 3, 2, 1, 0, 6, 5, 4, 3, 2, 1, 0]])
        packed_anchors = torch.tensor([[2, 7]])
        packed_keep = torch.tensor([[True, True]])

        ref_packed_batch = _reference_target_features(ref_target, packed_ids, doc_lengths=[5, 7])
        cu_seq_lens = torch.tensor([0, 5, 12], dtype=torch.int32)
        packed_ctx = SequenceContext(
            input_ids=cast("torch.LongTensor", packed_ids),
            position_ids=cast("torch.LongTensor", packed_pos),
            cu_seq_lens_q=cast("torch.IntTensor", cu_seq_lens),
            cu_seq_lens_k=cast("torch.IntTensor", cu_seq_lens),
            cu_seq_lens_q_cpu=cast("torch.IntTensor", cu_seq_lens),
            max_length_q=7,
            max_length_k=7,
            num_padding=0,
            device="cpu",
        )
        packed_batch = [
            {
                "seq_ctx": packed_ctx,
                "shifted_labels": packed_shifted,
                "anchor_positions": packed_anchors,
                "block_keep_mask": packed_keep,
            }
        ]
        with cpu_runtime_devices():
            packed_loss_ctx = xt_model.build_loss_ctx_batch(packed_batch)[0]
            with torch_moe_path():
                xt_packed_out = xt_model(packed_ctx, packed_loss_ctx)
                xt_packed_dspark = xt_model.forward_dspark(
                    packed_ids,
                    ref_packed_batch.target_hidden_states,
                    packed_loss_mask,
                    target_last_hidden_states=ref_packed_batch.target_last_hidden_states,
                    position_ids=packed_pos,
                    seq_lens=seq_lens,
                    doc_remaining=doc_remaining,
                    anchor_positions=packed_anchors,
                    block_keep_mask=packed_keep,
                )

        # Reference packed forward through AutoModel's own backbone stages, head and loss.
        block_size = 5
        offsets = torch.arange(1, block_size + 1).view(1, 1, -1)
        label_indices = packed_anchors.unsqueeze(-1) + offsets
        safe_label_indices = label_indices.clamp(max=packed_ids.shape[1] - 1)
        target_ids = packed_ids.gather(1, safe_label_indices.reshape(1, -1)).view(1, 2, block_size)
        prev_ids = torch.cat((packed_ids.gather(1, packed_anchors).unsqueeze(-1), target_ids[:, :, :-1]), dim=-1)
        draft_pos = (
            packed_pos.gather(1, packed_anchors).unsqueeze(-1) + torch.arange(block_size).view(1, 1, -1)
        ).flatten(1)
        ref_pos = torch.cat((packed_pos, draft_pos), dim=1)
        doc_ids = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]])
        q_block = torch.arange(10).view(-1, 1) // block_size
        key_index = torch.arange(22).view(1, -1)
        anchor_q = packed_anchors[0].repeat_interleave(block_size).view(-1, 1)
        doc_q = doc_ids[0].gather(0, packed_anchors[0]).repeat_interleave(block_size).view(-1, 1)
        doc_k = doc_ids[0, key_index.clamp(max=11)].view(1, -1)
        ctx_vis = (key_index < 12) & (key_index < anchor_q) & (key_index >= anchor_q - 4) & (doc_k == doc_q)
        own_blk = (key_index >= 12) & ((key_index - 12) // block_size == q_block)
        ref_mask = torch.where(ctx_vis | own_blk, 0.0, float("-inf")).view(1, 1, 10, 22)
        ref_eval_mask = ref.dspark.build_eval_mask(
            seq_len=12,
            loss_mask=packed_loss_mask,
            label_indices=label_indices,
            safe_label_indices=safe_label_indices,
            block_keep_mask=packed_keep,
            doc_remaining=doc_remaining,
            anchor_positions=packed_anchors,
        )
        ref_draft.zero_grad()
        noise_emb = ref.dspark.create_noise_embed(
            ref_draft.embed_tokens,
            packed_ids,
            packed_anchors,
            packed_keep,
            mask_token_id=ref_draft.config.dspark_noise_token_id,
            block_size=block_size,
        )
        ref_bb = ref.dspark.DeepseekV41DSparkBackbone.forward(
            ref_draft,
            noise_emb,
            ref_packed_batch.target_hidden_states,
            position_ids=ref_pos,
            attention_mask=ref_mask,
            previous_token_ids=prev_ids.reshape(1, -1),
            enable_confidence_head=True,
            confidence_head_stop_gradient=False,
        )
        ref_draft_logits = (
            ref_draft.compute_logits(ref_bb.normalized_hidden_states.reshape(1, 2, block_size, -1))
            + ref_bb.transition_logits.reshape(1, 2, block_size, -1).float()
        )
        pred_idx = (safe_label_indices - 1).clamp(min=0)
        aligned_h = torch.gather(
            ref_packed_batch.target_last_hidden_states.unsqueeze(1).expand(-1, 2, -1, -1),
            2,
            pred_idx.unsqueeze(-1).expand(-1, -1, -1, ref_packed_batch.target_last_hidden_states.shape[-1]),
        )
        with torch.no_grad():
            ref_aligned_logits = ref_draft.compute_logits(aligned_h)

        ref_packed_dspark = ref.dspark.DSparkForwardOutput(
            draft_logits=ref_draft_logits,
            target_ids=target_ids,
            eval_mask=ref_eval_mask,
            block_keep_mask=packed_keep,
            confidence_pred=ref_bb.confidence_pred.reshape(1, 2, block_size),
            aligned_target_logits=ref_aligned_logits,
        )
        assert relative_l2(xt_packed_dspark.draft_logits, ref_packed_dspark.draft_logits) <= LOGITS_MAX_RELATIVE_L2
        assert torch.equal(xt_packed_dspark.target_ids, ref_packed_dspark.target_ids)
        assert torch.equal(xt_packed_dspark.eval_mask, ref_packed_dspark.eval_mask)
        ref_packed_loss = ref.dspark_loss.compute_dspark_loss(
            outputs=ref_packed_dspark,
            loss_decay_gamma=None,
            ce_loss_alpha=1.0,
            l1_loss_alpha=1.0,
            confidence_head_alpha=1.0,
        )
        torch.testing.assert_close(xt_packed_out.mtp_loss, ref_packed_loss, rtol=1e-5, atol=1e-5)
        assert torch.equal(xt_packed_dspark.target_ids, ref_packed_dspark.target_ids)
        assert torch.equal(xt_packed_dspark.eval_mask, ref_packed_dspark.eval_mask)
        xt_packed_out.mtp_loss.backward()
        ref_packed_loss.backward()

        ref_packed_grad_hf = ref_draft.state_dict_adapter.to_hf(
            {name: p.grad for name, p in ref_draft.named_parameters() if p.grad is not None}
        )
        for name, param in xt_model.named_parameters():
            if not name.startswith("mtp.") or param.grad is None:
                continue
            keys = xt_model.checkpoint_io.to_hf_key_list(name)
            pieces = [ref_packed_grad_hf[k] for k in keys]
            expected_grad = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
            denom = max(float(expected_grad.norm()), GRADIENT_NORM_FLOOR)
            err = float((param.grad - expected_grad).norm()) / denom
            assert err <= GRADIENT_MAX_RELATIVE_L2, f"packed {name}: rel_err={err:.3e}"

    def test_released_mtp_tensors_dequantize_bitwise_equal_to_automodel(self) -> None:
        # 抽取发布权重对照 FP8 和 FP4 反量化；仅未显式指定 MTP 权重且为纯主干裁剪时跳过，残损 MTP 必须报错。
        mtp_weights_env = os.environ.get("XTUNER_TEST_DEEPSEEK_V41_MTP_WEIGHTS")
        weights_dir = mtp_weights_env or os.environ.get("XTUNER_TEST_DEEPSEEK_V41_WEIGHTS")
        if not weights_dir or (not mtp_weights_env and not Path(weights_dir).is_dir()):
            pytest.skip("XTUNER_TEST_DEEPSEEK_V41_MTP_WEIGHTS / XTUNER_TEST_DEEPSEEK_V41_WEIGHTS is not set")
        assert weights_dir is not None
        root = Path(weights_dir)
        assert root.is_dir(), f"MTP weights directory does not exist: {root}"
        weight_map = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        sample_keys = (
            "mtp.0.main_proj.weight",
            "mtp.0.attn.wq_a.weight",
            "mtp.0.attn.wo_a.weight",
            "mtp.0.ffn.shared_experts.w1.weight",
            "mtp.0.ffn.experts.0.w1.weight",
            "mtp.2.ffn.experts.127.w2.weight",
        )
        missing_keys = [
            k for key in sample_keys for k in (key, key.removesuffix(".weight") + ".scale") if k not in weight_map
        ]
        # 回执：未显式指定 MTP_WEIGHTS 且 weight_map 完全不含 mtp.* 键，证明是纯主干裁剪权重，允许跳过。
        if not mtp_weights_env and not any(k.startswith("mtp.") for k in weight_map):
            pytest.skip(f"{weights_dir} does not contain MTP weights")
        # 回执：已显式指定 MTP_WEIGHTS 或 weight_map 含 mtp.* 键，任何预期键缺失均为残损权重，必须失败报红。
        assert not missing_keys, f"MTP checkpoint at {weights_dir} is missing expected keys: {missing_keys}"
        ref = load_automodel_deepseek_v41()
        for key in sample_keys:
            scale_key = key.removesuffix(".weight") + ".scale"
            with safe_open(root / weight_map[key], framework="pt", device="cpu") as f_w:
                weight = f_w.get_tensor(key)
            with safe_open(root / weight_map[scale_key], framework="pt", device="cpu") as f_s:
                scale = f_s.get_tensor(scale_key)
            actual = dequantize_released_weight(weight, scale)
            expected = ref.state_dict_adapter.dequantize_checkpoint_weight(weight, scale)
            assert torch.equal(actual, expected), key


class TestMTPWeightSkipGuard:
    """MTP 反量化抽检区分纯主干裁剪跳过与残损 MTP 缺键报错的契约测试。"""

    @staticmethod
    def _write_weight_map(root: Path, weight_map: dict[str, str]) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

    @staticmethod
    def _forbid_automodel_load(monkeypatch: pytest.MonkeyPatch) -> None:
        def _unexpected_load() -> Any:
            raise RuntimeError("AutoModel must not be loaded before MTP missing-key assertion")

        mod = sys.modules[TestAutoModelDSparkParity.__module__]
        monkeypatch.setattr(mod, "load_automodel_deepseek_v41", _unexpected_load)

    def test_corrupt_mtp_checkpoint_missing_keys_fails_instead_of_skipping(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 已含部分 mtp.* 键但缺 .scale 或缺其他预期 mtp.* 键时，无论显式/回退权重路径均抛 AssertionError 而非 skip
        self._forbid_automodel_load(monkeypatch)
        complete_keys = [
            k
            for key in (
                "mtp.0.main_proj.weight",
                "mtp.0.attn.wq_a.weight",
                "mtp.0.attn.wo_a.weight",
                "mtp.0.ffn.shared_experts.w1.weight",
                "mtp.0.ffn.experts.0.w1.weight",
                "mtp.2.ffn.experts.127.w2.weight",
            )
            for k in (key, key.removesuffix(".weight") + ".scale")
        ]
        cases = {
            "missing_scale_on_present_weight": {"mtp.0.main_proj.weight": "shard-1.safetensors"},
            "missing_other_mtp_key": {
                k: "shard-1.safetensors" for k in complete_keys if k != "mtp.2.ffn.experts.127.w2.scale"
            },
        }
        inst = TestAutoModelDSparkParity()
        for label, weight_map in cases.items():
            ckpt_dir = tmp_path / label
            self._write_weight_map(ckpt_dir, weight_map)
            for explicit in (False, True):
                monkeypatch.delenv("XTUNER_TEST_DEEPSEEK_V41_MTP_WEIGHTS", raising=False)
                monkeypatch.setenv("XTUNER_TEST_DEEPSEEK_V41_WEIGHTS", str(ckpt_dir))
                if explicit:
                    monkeypatch.setenv("XTUNER_TEST_DEEPSEEK_V41_MTP_WEIGHTS", str(ckpt_dir))
                with pytest.raises(AssertionError, match="is missing expected keys"):
                    inst.test_released_mtp_tensors_dequantize_bitwise_equal_to_automodel()

    def test_explicit_mtp_weights_backbone_only_crop_fails_instead_of_skipping(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 纯主干裁剪权重在显式指定 MTP_WEIGHTS 时必须 AssertionError，仅未显式指定且无 mtp.* 键时才 pytest.skip
        self._forbid_automodel_load(monkeypatch)
        crop_dir = tmp_path / "backbone_only"
        self._write_weight_map(crop_dir, {"model.layers.0.self_attn.q_proj.weight": "shard-1.safetensors"})
        inst = TestAutoModelDSparkParity()

        monkeypatch.setenv("XTUNER_TEST_DEEPSEEK_V41_WEIGHTS", str(crop_dir))
        monkeypatch.delenv("XTUNER_TEST_DEEPSEEK_V41_MTP_WEIGHTS", raising=False)
        with pytest.raises(pytest.skip.Exception):
            inst.test_released_mtp_tensors_dequantize_bitwise_equal_to_automodel()

        monkeypatch.setenv("XTUNER_TEST_DEEPSEEK_V41_MTP_WEIGHTS", str(crop_dir))
        with pytest.raises(AssertionError, match="is missing expected keys"):
            inst.test_released_mtp_tensors_dequantize_bitwise_equal_to_automodel()


# --------------------------------------------------------------------------- GPU production path


class TestDSparkGPU:
    """Production CUDA kernels and checkpoint round trip."""

    @pytest.mark.gpu
    @needs_gpu
    @torch.no_grad()
    def test_reference_shared_experts_round_alike(self) -> None:
        # 两个输入在 BF16 中均可精确表示，激活结果非常接近两个相邻 BF16 值的中点。
        model = build_model(tiny_mtp_config(freeze_backbone=True))
        gate = torch.full((1, 2, 16), 0.0004444122314453125, device="cuda", dtype=torch.bfloat16)
        up = torch.full_like(gate, 0.490234375)
        expected = ClampedSwiGLUFP32Op(limit=model.config.swiglu_limit).call_split(gate, up)
        for block in [*model.layers.values(), *model.mtp]:
            actual = block.shared_experts.act_fn(gate, up)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    @pytest.mark.gpu
    @needs_gpu
    def test_gpu_production_mtp_experts_and_save_reload(self, tmp_path: Path) -> None:
        # 使用正式专家算子验证草稿权重保存和严格重载。
        torch.manual_seed(0)
        model = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(attn_backend="sdpa")), device="cuda")
        pinned = model.precision.param_names
        for name, param in model.named_parameters():
            if name not in pinned:
                param.data = param.data.to(torch.bfloat16)

        batch = _packed_sft_batch(pack_max_length=16)
        loss_ctx = model.build_loss_ctx_batch(batch)[0]
        seq_ctx = batch[0]["seq_ctx"].to("cuda")
        with routed_expert_records(model) as records:
            outputs = model(seq_ctx, loss_ctx)

        assert len(records) == len(model.layers) + len(model.mtp)
        all_layers = list(model.layers.values()) + list(model.mtp)
        for idx, layer in enumerate(all_layers):
            hidden_states, router_results, combined = records[idx]
            plain = plain_routed_experts(layer, hidden_states, router_results)
            combined_flat = combined.reshape(-1, combined.shape[-1]).float()
            rel = (combined_flat - plain).flatten(1).norm(dim=-1) / plain.flatten(1).norm(dim=-1).clamp_min(1e-12)
            assert float(rel.detach().max()) <= ROUTED_EXPERTS_MAX_RELATIVE_L2, f"stage {idx} exceeded tolerance"

        (outputs.loss + outputs.mtp_loss).backward()
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None and torch.isfinite(param.grad).all(), name

        source_dir = released_directory(tmp_path / "src", vocab_size=VOCAB, with_engram=False, with_mtp=True)
        saved_dir = tmp_path / "saved"
        model.set_hf(source_dir)
        model.save_hf(saved_dir)

        reloaded = build_model(tiny_mtp_config(dspark=tiny_dspark_cfg(attn_backend="sdpa")), device="cpu")
        _, unloaded, missing = reloaded.from_hf(saved_dir, strict=True)
        assert not unloaded and not missing
        # Confidence head weight is pinned FP32 -> saved and reloaded as exact FP32.
        assert torch.equal(
            model.state_dict()["mtp.2.confidence_head.proj.weight"].cpu(),
            reloaded.state_dict()["mtp.2.confidence_head.proj.weight"],
        )


def _ep_fsdp_muon_gpu_worker(rank: int, world_size: int, store_path: str, out_dir: str) -> None:
    torch.cuda.set_device(rank)
    dist.init_process_group(
        backend="nccl",
        store=dist.FileStore(store_path, world_size),
        rank=rank,
        world_size=world_size,
    )
    try:
        for freeze_backbone in (False, True):
            torch.manual_seed(77)
            cfg = tiny_mtp_config(
                ep_size=world_size,
                dispatcher="all2all",
                freeze_backbone=freeze_backbone,
                dspark=tiny_dspark_cfg(
                    n_routed_experts=world_size * 2,
                    num_experts_per_tok=2,
                    attn_backend="sdpa",
                    anchor_seed=31,
                ),
            )
            model: Any = cfg.build().to("cuda")
            model.init_weights()
            fsdp_cfg = FSDPConfig(
                ep_size=world_size,
                recompute_ratio=1.0,
                torch_compile=False,
            )
            model.fully_shard(fsdp_cfg)

            optim_cfg = MuonConfig(
                lr=1e-3,
                clip_grad_mode="all",
                split_fused_projections=False,
                moe_gate_up_joint=True,
                embed_weight_decay=0.0,
                lm_head_weight_decay=0.0,
            )
            optimizer = optim_cfg.build(model)

            batch = _packed_sft_batch(pack_max_length=16)
            loss_ctx_0 = model.build_loss_ctx_batch(batch)[0]
            seq_ctx = batch[0]["seq_ctx"].to("cuda")
            out_0 = model(seq_ctx, loss_ctx_0)
            assert out_0.loss is not None and out_0.mtp_loss is not None
            _check_router_counts(model, out_0)
            total_0 = out_0.loss + out_0.mtp_loss
            total_0.backward()
            model.scale_and_reduce_grad()
            # 目标特征全部分离后，重计算仍须保留三个草稿阶段的梯度。
            for name, param in model.mtp.named_parameters():
                if param.requires_grad:
                    assert param.grad is not None, name
            if freeze_backbone:
                assert all(param.grad is None for param in model.layers.parameters())
            grads = [p.grad for _, p in model.trainable_parameters() if p.grad is not None]
            grad_norm, _ = model.cal_grad_norm(grads)
            assert torch.isfinite(grad_norm) and grad_norm > 0, f"freeze_backbone={freeze_backbone} {grad_norm=}"
            optimizer.step()
            optimizer.zero_grad()

            loss_ctx_1 = model.build_loss_ctx_batch(batch)[0]
            out_1 = model(seq_ctx, loss_ctx_1)
            _check_router_counts(model, out_1)
            assert out_1.mtp_loss is not None and torch.isfinite(out_1.mtp_loss)

            if not freeze_backbone:
                src_dir = Path(out_dir) / "hf_src"
                saved_dir = Path(out_dir) / "hf_saved"
                if rank == 0:
                    released_directory(src_dir, vocab_size=VOCAB, with_engram=False, with_mtp=True)
                dist.barrier()
                model.set_hf(src_dir)
                model.save_hf(saved_dir)
                dist.barrier()
        if rank == 0:
            (Path(out_dir) / "ok.txt").write_text("passed")
    finally:
        dist.destroy_process_group()


class TestDSparkExpertParallel:
    """Multi-GPU expert parallelism and optimizer update."""

    @pytest.mark.gpu
    @pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires at least 2 GPUs")
    def test_multi_gpu_fsdp2_ep_and_real_muon_step_with_mtp(self, tmp_path: Path) -> None:
        # 多卡分片与专家并行下执行真实 Muon 更新。
        world_size = 2
        store_path = str(tmp_path / "nccl_store")
        out_dir = tmp_path / "ep_out"
        out_dir.mkdir()
        repo_root = str(Path(__file__).resolve().parents[3])
        worker_env = {**os.environ, "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")}
        procs = [
            subprocess.Popen(
                [sys.executable, __file__, "ep_gpu_worker", str(rank), str(world_size), store_path, str(out_dir)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=worker_env,
            )
            for rank in range(world_size)
        ]
        try:
            stderrs = [p.communicate(timeout=240)[1] for p in procs]
        except subprocess.TimeoutExpired:
            for p in procs:
                p.kill()
            raise
        assert [p.returncode for p in procs] == [0] * world_size, stderrs
        assert (out_dir / "ok.txt").read_text() == "passed"

        reloaded = build_model(
            tiny_mtp_config(dspark=tiny_dspark_cfg(n_routed_experts=4, num_experts_per_tok=2, attn_backend="sdpa")),
            device="cpu",
        )
        _, unloaded, missing = load_on_cpu(reloaded, out_dir / "hf_saved")
        assert not unloaded and not missing


if __name__ == "__main__" and len(sys.argv) == 6 and sys.argv[1] == "ep_gpu_worker":
    _ep_fsdp_muon_gpu_worker(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])
