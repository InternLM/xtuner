# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 vision-language SFT with the native DSpark drafter.

TestDSparkVisionLanguage:
    test_image_conditioned_training: Joint, frozen-target and draft-only gradients on an image row.
    test_collated_image_row: Native token_types collated into ModalityId and markers keep draft targets on text.
    test_image_spans_are_not_draft_tokens: Text-only anchor and target selection under dense supervision.
    test_image_row_without_mm_types_fails_fast: Image rows missing mm_token_type_ids raise ValueError.
    test_checkpoint_round_trip: Opt-in loading, stage metadata and FP32 vision router biases.
    test_sft_config: SFT options and the fully frozen target in draft-only mode.
    test_tiny_launchers: Standalone text and VL scripts, configuration, rank-zero backups and per-node logs.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tests.model.deepseek_v41._helpers.deepseek_v41_checkpoint import released_raw
from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path
from xtuner.v1.data_proto.messages.deepseek_v41_chat import TEXT, V41ImageMarkersExtra
from xtuner.v1.datasets import DeepseekV41VLTokenizeFnConfig
from xtuner.v1.datasets.collator import deepseek_v41_vl_sft_collator
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.model.deepseek_v41 import DeepseekV41BaseConfig
from xtuner.v1.utils import IGNORE_INDEX, Config

from .test_deepseek_v41_mtp import cpu_runtime_devices, tiny_mtp_config
from .test_deepseek_v41_vision import VISION, load_on_cpu, patches, save_on_cpu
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
    """The composed model keeps image features and draft weights on their
    respective training paths."""

    @pytest.mark.parametrize(("freeze_text", "freeze_vision"), [(False, False), (True, False), (True, True)])
    def test_image_conditioned_training(self, freeze_text: bool, freeze_vision: bool) -> None:
        # 只监督末尾回答，检查草稿损失、主干冻结和视觉梯度。
        torch.manual_seed(123)
        cfg = vision_language_config(tiny_mtp_config(vocab_size=64, freeze_backbone=freeze_text), compile_cfg=False)
        cfg.freeze_vision = cfg.freeze_projector = freeze_vision
        row = image_row([WITH_TWO_IMAGES])
        assert row.input_ids is not None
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

    @pytest.mark.parametrize(
        ("explicit", "stride", "spans"), [(False, None, False), (False, 3, False), (False, 3, True), (True, 3, True)]
    )
    def test_image_spans_are_not_draft_tokens(self, explicit: bool, stride: int | None, spans: bool) -> None:
        # 即使标签覆盖整行，图片及其边界也不能成为草稿锚点或监督目标。
        row = image_row([WITH_TWO_IMAGES])
        cfg = vision_language_config(tiny_mtp_config(vocab_size=64), compile_cfg=False)
        assert row.input_ids is not None and row.mm_token_type_ids is not None and cfg.text_config.dspark is not None
        dspark_cfg = cfg.text_config.dspark
        dspark_cfg.num_anchors = row.input_ids.numel()
        dspark_cfg.tokens_per_anchor = stride
        dspark_cfg.prioritize_spans = spans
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

    @pytest.mark.parametrize("explicit", [False, True])
    def test_collated_image_row(self, explicit: bool) -> None:
        # 原生 -1..3 token_types 经真实 collator 拆成 ModalityId 与 v41_image_markers 后，草稿锚点与目标须同时剔除图像段和尾部 padding。
        ids = [5, 6, 63, 63, 63, 63, 7, 8, 9, 10, 11]
        item: Any = {
            "input_ids": ids,
            "labels": ids.copy(),
            "num_tokens": len(ids),
            "num_imgs": [1],
            "num_img_tokens": [4],
            "pixel_values": patches(2, 2, seed=1),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "token_types": torch.tensor([[-1, -1, 0, 1, 2, 3, -1, -1, -1, -1, -1]], dtype=torch.long),
        }
        batch = deepseek_v41_vl_sft_collator(
            [[item]], 12, 2, 63, VISION["downsample_ratio"], media_dtype=torch.float32
        )
        row = batch[0]["seq_ctx"]
        assert row.mm_token_type_ids is not None and row.input_ids is not None
        assert set(row.mm_token_type_ids.unique().tolist()) == {0, 1}
        assert row.num_padding == 2
        extra = row.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert extra is not None
        assert set(extra.unsharded_markers.unique().tolist()) == {TEXT, 0, 1, 2, 3}
        data_item: dict[str, Any] = dict(batch[0])
        if explicit:
            data_item["anchor_positions"] = torch.arange(12).unsqueeze(0)
            data_item["loss_mask"] = torch.ones_like(row.input_ids)
        cfg = vision_language_config(tiny_mtp_config(vocab_size=64), compile_cfg=False)
        assert cfg.text_config.dspark is not None
        cfg.text_config.dspark.num_anchors = 12
        with cpu_runtime_devices(), torch_moe_path():
            model = build(cfg)
            state = model.language_model.build_row_state(row, None)
            assert state.image_mask is not None
            assert state.image_mask.nonzero()[:, 1].tolist() == [2, 3, 4, 5]
            (ctx,) = model.build_loss_ctx_batch([data_item])
            assert ctx["dspark"] is not None
            kwargs = ctx["dspark"].loss_kwargs
            for selected in (
                kwargs.anchor_positions[kwargs.block_keep_mask],
                kwargs.safe_label_indices[kwargs.eval_mask],
            ):
                assert selected.numel() > 0
                assert ((selected < 2) | ((selected >= 6) & (selected < 10))).all()
            out = model(row, ctx)
            assert out.loss is not None and out.mtp_loss is not None
            assert torch.isfinite(out.loss) and torch.isfinite(out.mtp_loss)

    def test_image_row_without_mm_types_fails_fast(self) -> None:
        # 带图行缺 mm_token_type_ids 时（无论来自 pixel_values、image_grid_thw 还是非 TEXT 图像 markers）立即报错；纯文本行不受影响。
        cfg = vision_language_config(tiny_mtp_config(vocab_size=64), compile_cfg=False)
        row = image_row([WITH_TWO_IMAGES])
        assert row.input_ids is not None and row.pixel_values is not None
        seq_len = row.input_ids.shape[-1]
        labels = row.input_ids.roll(-1, dims=1)

        missing_types = row.copy(mm_token_type_ids=None)
        with cpu_runtime_devices(), pytest.raises(ValueError, match="mm_token_type_ids"):
            build(cfg).build_loss_ctx_batch([{"seq_ctx": missing_types, "shifted_labels": labels}])

        # 仅 image_grid_thw 存在（markers 全为 TEXT、无 pixel_values 与 mm_token_type_ids）也必须拦截。
        grid_only = image_row([WITH_TWO_IMAGES]).copy(
            mm_token_type_ids=None,
            pixel_values=None,
            extras={"v41_image_markers": V41ImageMarkersExtra(torch.full((1, seq_len), TEXT, dtype=torch.long))},
        )
        with cpu_runtime_devices(), pytest.raises(ValueError, match="mm_token_type_ids"):
            build(cfg).build_loss_ctx_batch([{"seq_ctx": grid_only, "shifted_labels": labels}])

        # 仅 v41_image_markers 含非 TEXT（>=0）标记（无 pixel_values、image_grid_thw、mm_token_type_ids）也必须拦截。
        marker_only = image_row([WITH_TWO_IMAGES]).copy(mm_token_type_ids=None, pixel_values=None, image_grid_thw=None)
        with cpu_runtime_devices(), pytest.raises(ValueError, match="mm_token_type_ids"):
            build(cfg).build_loss_ctx_batch([{"seq_ctx": marker_only, "shifted_labels": labels}])

        text_only = image_row([[("text", 16)]]).copy(mm_token_type_ids=None)
        extra = text_only.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert text_only.input_ids is not None and extra is not None
        assert text_only.pixel_values is None and text_only.image_grid_thw is None
        assert bool((extra.unsharded_markers == TEXT).all())
        with cpu_runtime_devices():
            ctx = build(cfg).build_loss_ctx_batch(
                [{"seq_ctx": text_only, "shifted_labels": text_only.input_ids.roll(-1, dims=1)}]
            )
        assert ctx[0] is not None and ctx[0]["dspark"] is not None

    def test_checkpoint_round_trip(self, checkpoint: Path, tmp_path: Path) -> None:
        # 关闭草稿时仍可加载完整发布权重，开启时每层图像路由偏置随合并索引保存。
        target_only = build(DeepseekV41BaseConfig.from_hf(checkpoint))
        assert target_only.language_model.mtp is None
        load_on_cpu(target_only, checkpoint, strict=True)
        model = build(DeepseekV41BaseConfig.from_hf(checkpoint, enable_mtp=True))
        load_on_cpu(model, checkpoint, strict=True)
        model._to_device_dtype(dtype=torch.bfloat16)
        saved = tmp_path / "export"
        async_saved = tmp_path / "async_export"
        dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1)
        try:
            save_on_cpu(model, saved)
            try:
                assert model.async_save_hf(async_saved).result(timeout=60) == async_saved
            finally:
                model.destroy_async_hf_resources()
        finally:
            dist.destroy_process_group()
        for export_dir in (saved, async_saved):
            cfg = DeepseekV41BaseConfig.from_hf(export_dir, enable_mtp=True)
            assert cfg.text_config.dspark == model.config.text_config.dspark
            reloaded = build(cfg)
            load_on_cpu(reloaded, export_dir, strict=True)
            index = json.loads((export_dir / "model.safetensors.index.json").read_text())["weight_map"]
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
        monkeypatch.setenv("MTP_ANCHOR_MODE", "fixed")
        path = Path(__file__).resolve().parents[3] / "examples/v1/config/sft_deepseek_v41_vl.py"
        cfg = Config.fromfile(path)["trainer"].model_cfg
        assert cfg.freeze_vision and cfg.freeze_projector and not cfg.freeze_language
        assert cfg.text_config.freeze_backbone and cfg.text_config.dspark.num_anchors == 3
        assert cfg.text_config.dspark.anchor_mode == "fixed"
        monkeypatch.setenv("ENABLE_MTP", "0")
        with pytest.raises(ValueError, match="FREEZE_BACKBONE"):
            Config.fromfile(path)

    @pytest.mark.parametrize("vl", [False, True])
    @pytest.mark.parametrize("node_rank", [0, 1])
    def test_tiny_launchers(self, tmp_path: Path, checkpoint: Path, vl: bool, node_rank: int) -> None:
        # 在只包含对应脚本和配置的目录中启动，只替换外部 torchrun。
        root = Path(__file__).resolve().parents[3]
        stem = "sft_deepseek_v41_vl" if vl else "sft_deepseek_v41"
        checkout = tmp_path / "standalone example"
        script = checkout / f"examples/v1/scripts/{stem}_tiny.sh"
        config = checkout / f"examples/v1/config/{stem}.py"
        for file in (script, config):
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes((root / file.relative_to(checkout)).read_bytes())
        run = tmp_path / "training logs"
        torchrun = tmp_path / "torchrun"
        torchrun.write_text(
            '#!/usr/bin/env bash\necho "training log"\nprintf "%s\\0" "$@" > "$WORK_DIR/args"\nenv -0 > "$WORK_DIR/settings"\n'
        )
        torchrun.chmod(0o755)
        data = str(tmp_path / "samples.jsonl")
        env = {
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "WORK_DIR": str(run),
            "DEEPSEEK_V41_MODEL_PATH": str(checkpoint),
            "VL_DATA_PATH" if vl else "ALPACA_PATH": data,
            "EP_SIZE": "2",
            # This two-head fixture uses the portable CSA² backend. FlashMLA needs multiples of 64 heads.
            "SPARSE_ATTN_BACKEND": "torch",
        }
        if node_rank:
            env.update(NNODES="2", MASTER_ADDR="node0", NODE_RANK="1", MTP_ANCHOR_MODE="fixed", MTP_ANCHOR_SEED="9")
            if "pack_length_buckets" in DataloaderConfig.model_fields:
                env["PACK_LENGTH_BUCKETS"] = "16384,32768"
            env.update(MTP_TOKENS_PER_ANCHOR="1024", MTP_PRIORITIZE_SPANS="1")
            if vl and "max_pixels" in DeepseekV41VLTokenizeFnConfig.model_fields:
                env.update(VL_MIN_PIXELS="7056", VL_MAX_PIXELS="262144", VL_MAX_IMAGE_TOKENS="128", CACHE_TAG="custom")
        proc = subprocess.run(
            ["bash", str(script)], cwd=tmp_path, env=env, check=True, timeout=15, capture_output=True, text=True
        )
        assert f"WORK_DIR={run}" in proc.stdout
        args = (run / "args").read_text().split("\0")[:-1]
        assert args[-3:] == ["xtuner/v1/train/cli/sft.py", "--config", f"examples/v1/config/{stem}.py"]
        assert args[args.index("--nnodes") + 1] == ("2" if node_rank else "1")
        assert args[args.index("--node-rank") + 1] == str(node_rank)
        assert args[args.index("--master-addr") + 1] == ("node0" if node_rank else "127.0.0.1")
        for file in (script, config):
            backup = run / file.name
            if node_rank:
                assert not backup.exists()
            else:
                assert backup.read_bytes() == file.read_bytes()
        (log,) = run.glob(f"training_log_*_{node_rank}.txt")
        assert log.read_text().strip() == "training log"
        settings = dict(s.split("=", 1) for s in (run / "settings").read_text().split("\0") if s)
        assert settings["PYTHONPATH"] == str(checkout)
        with patch.dict(os.environ, settings, clear=True):
            trainer = Config.fromfile(checkout / args[-1])["trainer"]
        text = trainer.model_cfg.text_config if vl else trainer.model_cfg
        assert text.freeze_backbone and text.dspark.num_anchors == 16
        assert not hasattr(text, "reference" + "_numerics")
        assert text.dspark.anchor_seed == (9 if node_rank else 101)
        assert text.dspark.anchor_mode == ("fixed" if node_rank else "dynamic")
        assert text.dspark.tokens_per_anchor == (1024 if node_rank else None)
        assert text.dspark.prioritize_spans is bool(node_rank)
        assert trainer.sp_size == trainer.global_batch_size == 8 and trainer.total_step == 20
        assert trainer.fsdp_cfg.ep_size == text.ep_size == 2 and trainer.debug_skip_save
        assert trainer.fsdp_cfg.reduce_dtype == torch.float32 and trainer.fsdp_cfg.fp32_lm_head
        assert trainer.optim_cfg.weight_decay == 0.01 and trainer.optim_cfg.swap_optimizer
        width = 32768 if "PACK_LENGTH_BUCKETS" in env else (16384 if vl else 4096)
        if "pack_length_buckets" in DataloaderConfig.model_fields:
            assert trainer.dataloader_cfg.pack_length_buckets == ([16384, 32768] if node_rank else None)
        else:
            with patch.dict(os.environ, {**settings, "PACK_LENGTH_BUCKETS": "16384,32768"}, clear=True):
                with pytest.raises(ValueError, match="PACK_LENGTH_BUCKETS"):
                    Config.fromfile(checkout / args[-1])
        assert trainer.dataloader_cfg.pack_max_length == width
        entry = trainer.dataloader_cfg.dataset_config_list[0]
        assert entry["dataset"].anno_path == data
        assert entry["tokenize_fn"].max_length == width
        if vl:
            # 默认按像素限制单图面积，显式的像素和视觉 token 预算应分别传到分词配置。
            tokenize = entry["tokenize_fn"]
            if "max_pixels" in DeepseekV41VLTokenizeFnConfig.model_fields:
                assert tokenize.literal_special_tokens
                assert tokenize.max_pixels == (262144 if node_rank else 1048576)
                assert tokenize.min_pixels == (7056 if node_rank else None)
                assert tokenize.max_image_tokens == (128 if node_rank else None)
                assert entry["dataset"].cache_tag == ("custom" if node_rank else "deepseek_v41_vl_16384")
            else:
                with patch.dict(os.environ, {**settings, "VL_MAX_PIXELS": "262144"}, clear=True):
                    with pytest.raises(ValueError, match="VL_MAX_PIXELS"):
                        Config.fromfile(checkout / args[-1])
            assert trainer.model_cfg.freeze_vision and trainer.model_cfg.freeze_projector
            assert trainer.model_cfg.vision_config.attn_impl == "flash_attention"
