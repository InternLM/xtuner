# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 vision-language SFT with the native DSpark drafter.

TestDSparkVisionLanguage:
    test_image_conditioned_training: Joint, frozen-target and draft-only gradients on an image row.
    test_image_spans_are_not_draft_tokens: Text-only anchor and target selection under dense supervision.
    test_checkpoint_round_trip: Opt-in loading, stage metadata and FP32 vision router biases.
    test_sft_config: SFT options and the fully frozen target in draft-only mode.
"""

import json
from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from xtuner._testing.deepseek_v41_checkpoint import released_raw
from xtuner._testing.deepseek_v41_torch_moe import torch_moe_path
from xtuner.v1.model.compose.deepseek_v41 import DeepseekV41BaseConfig
from xtuner.v1.utils import IGNORE_INDEX, Config

from .test_deepseek_v41_mtp import cpu_runtime_devices, tiny_mtp_config
from .test_deepseek_v41_vision import load_on_cpu, save_on_cpu
from .test_deepseek_v41_vision_language import (
    WITH_TWO_IMAGES,
    build,
    image_row,
    vision_language_config,
    write_checkpoint,
)


@pytest.fixture
def checkpoint(tmp_path: Path) -> Path:
    model = build(vision_language_config(tiny_mtp_config(vocab_size=64), compile_cfg=False))
    for idx, stage in enumerate(model.language_model.mtp):
        stage.gate.router.e_score_correction_bias_vl.fill_(idx + 0.123456)
    directory = write_checkpoint(model, tmp_path / "model")
    config = directory / "config.json"
    raw = json.loads(config.read_text())
    text = released_raw(64, with_engram=False, with_mtp=True)["text_config"]
    text["dspark_noise_token_id"] = model.config.text_config.dspark.noise_token_id
    raw["text_config"] = text
    config.write_text(json.dumps(raw))
    return directory


class TestDSparkVisionLanguage:
    """The composed model keeps image features and draft weights on their respective training paths."""

    @pytest.mark.parametrize(("freeze_text", "freeze_vision"), [(False, False), (True, False), (True, True)])
    def test_image_conditioned_training(self, freeze_text: bool, freeze_vision: bool) -> None:
        # 只监督末尾回答，检查草稿损失、主干冻结和视觉梯度。
        torch.manual_seed(123)
        cfg = vision_language_config(tiny_mtp_config(vocab_size=64, freeze_backbone=freeze_text), compile_cfg=False)
        cfg.freeze_vision = cfg.freeze_projector = freeze_vision
        row = image_row([WITH_TWO_IMAGES])
        labels = torch.full_like(row.input_ids, IGNORE_INDEX)
        labels[:, -5:-1] = row.input_ids[:, -4:]
        batch = [{"seq_ctx": row, "shifted_labels": labels}]
        with cpu_runtime_devices(), torch_moe_path():
            model = build(cfg)
            (ctx,) = model.build_loss_ctx_batch(batch)
            out = model(row, ctx)
            assert torch.isfinite(out.mtp_loss) and out.mtp_loss.item() > 0
            assert out.loss.requires_grad == (not freeze_text or not freeze_vision)
            (out.loss + out.mtp_loss).backward()
        for module, trainable in (
            *((stage, True) for stage in model.language_model.mtp),
            (model.language_model.layers, not freeze_text),
            (model.vision_tower, not freeze_vision),
            (model.multi_modal_projector, not freeze_vision),
        ):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            assert all(torch.isfinite(g).all() for g in grads)
            assert any(g.count_nonzero() for g in grads) == trainable

    @pytest.mark.parametrize("explicit", [False, True])
    def test_image_spans_are_not_draft_tokens(self, explicit: bool) -> None:
        # 即使标签覆盖整行，图片及其边界也不能成为草稿锚点或监督目标。
        row = image_row([WITH_TWO_IMAGES])
        cfg = vision_language_config(tiny_mtp_config(vocab_size=64), compile_cfg=False)
        cfg.text_config.dspark.num_anchors = row.input_ids.numel()
        batch = [{"seq_ctx": row, "shifted_labels": row.input_ids.roll(-1, dims=1)}]
        if explicit:
            batch[0]["anchor_positions"] = torch.arange(row.input_ids.numel() - 1).unsqueeze(0)
            batch[0]["loss_mask"] = torch.ones_like(row.input_ids)
        with cpu_runtime_devices():
            (ctx,) = build(cfg).build_loss_ctx_batch(batch)
        kwargs = ctx["dspark"].loss_kwargs
        kept = kwargs.anchor_positions[kwargs.block_keep_mask]
        targets = kwargs.safe_label_indices[kwargs.eval_mask]
        assert kept.numel() > 0 and targets.numel() > 0
        assert not row.mm_token_type_ids[0, kept].any()
        assert not row.mm_token_type_ids[0, targets].any()

    def test_checkpoint_round_trip(self, checkpoint: Path, tmp_path: Path) -> None:
        # 关闭草稿时仍可加载完整发布权重，开启时每层图像路由偏置随合并索引保存。
        target_only = build(DeepseekV41BaseConfig.from_hf(checkpoint))
        assert target_only.language_model.mtp is None
        load_on_cpu(target_only, checkpoint, strict=True)
        model = build(DeepseekV41BaseConfig.from_hf(checkpoint, enable_mtp=True))
        load_on_cpu(model, checkpoint, strict=True)
        model._to_device_dtype(dtype=torch.bfloat16)
        saved = tmp_path / "export"
        dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1)
        try:
            save_on_cpu(model, saved)
        finally:
            dist.destroy_process_group()
        cfg = DeepseekV41BaseConfig.from_hf(saved, enable_mtp=True)
        assert cfg.text_config.dspark == model.config.text_config.dspark
        reloaded = build(cfg)
        load_on_cpu(reloaded, saved, strict=True)
        index = json.loads((saved / "model.safetensors.index.json").read_text())["weight_map"]
        for idx, stage in enumerate(reloaded.language_model.mtp):
            assert f"mtp.{idx}.ffn.gate.bias_vl" in index
            actual = stage.gate.router.e_score_correction_bias_vl
            assert actual.dtype == torch.float32
            assert torch.equal(actual, torch.full_like(actual, idx + 0.123456))

    def test_sft_config(self, checkpoint: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # 草稿单训冻结视觉塔和投影器，不能通过冻结整个语言模型误冻草稿层。
        monkeypatch.setenv("DEEPSEEK_V41_MODEL_PATH", str(checkpoint))
        monkeypatch.setenv("VL_DATA_PATH", "tiny.jsonl")
        monkeypatch.setenv("EP_SIZE", "1")
        monkeypatch.setenv("ENABLE_MTP", "1")
        monkeypatch.setenv("FREEZE_BACKBONE", "1")
        monkeypatch.setenv("MTP_NUM_ANCHORS", "3")
        path = Path(__file__).resolve().parents[2] / "examples/v1/config/sft_deepseek_v41_vl.py"
        cfg = Config.fromfile(path)["trainer"].model_cfg
        assert cfg.freeze_vision and cfg.freeze_projector and not cfg.freeze_language
        assert cfg.text_config.freeze_backbone and cfg.text_config.dspark.num_anchors == 3
        monkeypatch.setenv("ENABLE_MTP", "0")
        with pytest.raises(ValueError, match="FREEZE_BACKBONE"):
            Config.fromfile(path)
