# Copyright (c) OpenMMLab. All rights reserved.
"""Strict loading of DeepSeek-V4.1 checkpoints in the released layouts, without
the reference or the released weights.

A tiny XTuner model with random weights is stored the way the release stores it, under the released
names, next to tensors of the parts XTuner does not build. The model must then load it strictly and hold
exactly what an independent decoding of the stored tensors says: the decoding here walks one element at a
time and shares no code with ``xtuner.v1.model.deepseek_v41``. The same checks against the reference
decoding live in ``test_deepseek_v41_reference_parity.py``; that file is skipped wherever the
reference is not installed, this one is not.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.model.deepseek_v41._helpers.deepseek_v41_checkpoint import released_directory, released_from_xtuner
from tests.model.deepseek_v41._helpers.deepseek_v41_vision_checkpoint import released_vision_raw
from xtuner.v1.config import FSDPConfig
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
from xtuner.v1.utils import Config


# The tiny released configuration has a 9-token vocabulary with Engram on (see released_raw).
VOCAB = 9
FP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def build(config, device="cpu"):
    with patch("torch.cuda.Stream"):
        model = config.build()
    model.to(device)
    model.init_weights()
    return model


def load_on_cpu(model, source):
    """Load a checkpoint into a model that lives on the CPU.

    Nothing is
    patched: without an accelerator the base class takes its own CPU path,
    and with one its profiling and its wait for the accelerator run as they
    are.
    """
    return model.from_hf(source, strict=True)


def decoded(checkpoint, key):
    """What a model must hold for one released-name tensor, decoded element by
    element.

    FP8 goes with a power-of-two scale per block of rows (32, or 1 for an Engram table) and 32 columns; packed FP4 goes
    with one scale per row and 32 columns, the even column in the low nibble.
    """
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


def checkpoint_of(tmp_path, *, quantized=True):
    """A checkpoint directory with random weights stored the way the release
    stores them; the XTuner model they came from; and the stored tensors."""
    directory = released_directory(tmp_path / "released", vocab_size=VOCAB, with_engram=True)
    source = build(DeepseekV41Config.from_hf(directory))
    checkpoint = released_from_xtuner(source, quantized=quantized)
    save_file(checkpoint, directory / "model.safetensors")
    return directory, source, checkpoint


def expected_value(checkpoint, keys):
    pieces = [decoded(checkpoint, key) for key in keys]
    return pieces[0] if len(pieces) == 1 else torch.cat([piece.reshape(piece.shape[0], -1) for piece in pieces])


def test_quantized_checkpoint_loads_strictly_and_intact(tmp_path):
    """Every value of a checkpoint in the released formats reaches the XTuner
    parameter it stands for; the tensors of the parts XTuner does not build are
    accepted under strict loading."""
    directory, source, checkpoint = checkpoint_of(tmp_path)
    assert any(key.endswith(".scale") for key in checkpoint)
    assert "vision.blocks.0.attn.wo.weight" in checkpoint and "mtp.0.ffn.experts.0.w1.scale" in checkpoint
    mine = build(DeepseekV41Config.from_hf(directory))
    _, unloaded, missing = load_on_cpu(mine, directory)
    assert not unloaded and not missing, (unloaded, missing)
    compared = 0
    for name, parameter in mine.state_dict().items():
        if name.startswith("engram_hash."):
            continue
        keys = mine.checkpoint_io.to_hf_key_list(name)
        expected = expected_value(checkpoint, keys)
        assert torch.equal(
            parameter.reshape(parameter.shape[0], -1).to(torch.bfloat16), expected.reshape(expected.shape[0], -1)
        ), name
        compared += 1
    assert compared == len([name for name in mine.state_dict() if not name.startswith("engram_hash.")])
    # The weights really went through the stored formats: the loaded model is the source model within
    # what the formats keep.
    for name, parameter in source.state_dict().items():
        if name.startswith("engram_hash."):
            continue
        stored = parameter.to(torch.bfloat16)
        assert torch.allclose(mine.state_dict()[name].float(), stored.float(), rtol=0.1, atol=0.1), name


def test_a_scale_that_is_missing_is_an_error(tmp_path):
    """A quantized weight whose scale tensor is missing is an error, not a
    silently misread weight."""
    directory, _, checkpoint = checkpoint_of(tmp_path)
    del checkpoint["layers.2.attn.wq_a.scale"]
    save_file(checkpoint, directory / "model.safetensors")
    mine = build(DeepseekV41Config.from_hf(directory))
    with pytest.raises(ValueError, match="layers.2.attn.wq_a.weight has no scale tensor"):
        load_on_cpu(mine, directory)


def test_a_tensor_nobody_knows_fails_the_strict_load(tmp_path):
    """Only the tensors of the parts XTuner does not build are tolerated;
    anything else in the checkpoint is an error under strict loading."""
    directory, _, checkpoint = checkpoint_of(tmp_path)
    checkpoint["layers.2.attn.wq_unknown.weight"] = torch.zeros(8, 16, dtype=torch.bfloat16)
    save_file(checkpoint, directory / "model.safetensors")
    mine = build(DeepseekV41Config.from_hf(directory))
    with pytest.raises(RuntimeError, match="wq_unknown"):
        load_on_cpu(mine, directory)


def test_an_orphan_scale_fails_the_strict_load(tmp_path):
    """A scale of a weight that is not quantized is not tolerated: the scales strict loading
    accepts are the scales of the weights the model expects to be quantized, and nothing else."""
    directory, _, checkpoint = checkpoint_of(tmp_path)
    checkpoint["norm.scale"] = torch.zeros(1, 2, dtype=torch.bfloat16)
    save_file(checkpoint, directory / "model.safetensors")
    mine = build(DeepseekV41Config.from_hf(directory))
    with pytest.raises(RuntimeError, match="norm.scale"):
        load_on_cpu(mine, directory)


def test_unquantized_layout_loads_intact(tmp_path):
    """A checkpoint of plain tensors under the released names loads the same
    way.

    This is the
    layout a fine-tuned model is saved in: no scales, and the parts XTuner does not build may
    still be present.
    """
    directory, _, checkpoint = checkpoint_of(tmp_path, quantized=False)
    assert not any(key.endswith(".scale") for key in checkpoint)
    mine = build(DeepseekV41Config.from_hf(directory))
    _, unloaded, missing = load_on_cpu(mine, directory)
    assert not unloaded and not missing, (unloaded, missing)
    for name, parameter in mine.state_dict().items():
        if name.startswith("engram_hash."):
            continue
        expected = expected_value(checkpoint, mine.checkpoint_io.to_hf_key_list(name))
        assert torch.equal(
            parameter.reshape(parameter.shape[0], -1).to(torch.bfloat16), expected.reshape(expected.shape[0], -1)
        ), name


def test_a_load_rebuilds_the_hash_buffers_left_as_uninitialized_memory(tmp_path):
    """``to_empty`` leaves the buffers of a module as uninitialized memory and the checkpoint has
    nothing for the ones of the Engram hash: the load that follows rebuilds them."""
    directory, source, _ = checkpoint_of(tmp_path)
    model = build(DeepseekV41Config.from_hf(directory))
    expected = {name: buffer.clone() for name, buffer in source.engram_hash.named_buffers()}
    assert expected and set(expected) == {name for name, _ in model.engram_hash.named_buffers()}
    model.to_empty(device="cpu")  # what a materialization on another device does, to every buffer
    for _, buffer in model.engram_hash.named_buffers():
        buffer.fill_(-12345)
    load_on_cpu(model, directory)
    for name, buffer in model.engram_hash.named_buffers():
        assert torch.equal(buffer, expected[name]), name


def test_prepare_and_materialize_hf_decodes_quantized_and_rebuilds_hash_buffers(tmp_path):
    # 回归 F4.2：两阶段 prepare_hf + materialize_prepared_hf 正确解码发布量化权重，并通过
    # on_weights_materialized() 重建 to_empty 后的 Engram 哈希缓冲区。
    directory, source, checkpoint = checkpoint_of(tmp_path)
    model = build(DeepseekV41Config.from_hf(directory))
    expected_hash = {name: buffer.clone() for name, buffer in source.engram_hash.named_buffers()}
    model.to_empty(device="cpu")
    for _, buffer in model.engram_hash.named_buffers():
        buffer.fill_(-12345)

    prepared = model.prepare_hf(directory, strict=True)
    model.materialize_prepared_hf(prepared, device="cpu")

    for name, buffer in model.engram_hash.named_buffers():
        assert torch.equal(buffer, expected_hash[name]), name
    for name, parameter in model.state_dict().items():
        if name.startswith("engram_hash."):
            continue
        keys = model.checkpoint_io.to_hf_key_list(name)
        expected = expected_value(checkpoint, keys)
        assert torch.equal(
            parameter.reshape(parameter.shape[0], -1).to(torch.bfloat16), expected.reshape(expected.shape[0], -1)
        ), name


def test_save_hf_fp8_keeps_engram_table_bf16(tmp_path):
    # 回归 F4.3：带 Engram 表的模型以 save_dtype=torch.float8_e4m3fn 导出时不抛 KeyError，
    # 且 Engram 嵌入表与普通词嵌入一致保持 BF16 落盘。
    directory, source, _ = checkpoint_of(tmp_path, quantized=False)
    source.set_hf(directory)
    out_dir = tmp_path / "saved_fp8"
    source.save_hf(out_dir, save_dtype=torch.float8_e4m3fn)

    index = json.loads((out_dir / "model.safetensors.index.json").read_text())["weight_map"]
    engram_keys = [k for k in index if ".engram.embed.weight" in k]
    assert engram_keys
    for key in engram_keys:
        with safe_open(out_dir / index[key], framework="pt") as file:
            tensor = file.get_tensor(key)
            assert tensor.dtype == torch.bfloat16, (key, tensor.dtype)


def test_cpu_offload_is_refused_for_the_split_engram_tables(tmp_path):
    """The Engram tables are split outside FSDP and stay on the device, which CPU offload cannot
    move: refused before anything is sharded."""
    model = build(DeepseekV41Config.from_hf(checkpoint_of(tmp_path)[0]))
    with pytest.raises(NotImplementedError, match="CPU offload"):
        model.fully_shard(FSDPConfig(cpu_offload=True, torch_compile=False))


class TestSFTResume:
    """The SFT examples recover training state and retain the frozen HF
    weights."""

    @pytest.mark.parametrize("with_images", [False, True])
    def test_sft_resume_keeps_source_for_frozen_rows(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, with_images: bool
    ) -> None:
        # 两个入口都从训练快照恢复优化器和数据进度，从原始权重加载冻结表。
        source = released_directory(tmp_path / "release", vocab_size=VOCAB, with_engram=True)
        filename = "sft_deepseek_v41_vl.py" if with_images else "sft_deepseek_v41.py"
        if with_images:
            path = source / "config.json"
            raw = json.loads(path.read_text())
            path.write_text(json.dumps(released_vision_raw({}, raw["text_config"]["hidden_size"]) | raw))
        config = Path(__file__).resolve().parents[3] / "examples/v1/config" / filename
        checkpoint = str(tmp_path / "snapshot-step-2")
        for key in ("CHECKPOINT_INTERVAL", "HF_INTERVAL", "DEBUG_SKIP_SAVE"):
            monkeypatch.delenv(key, raising=False)
        env = {
            "DEEPSEEK_V41_MODEL_PATH": str(source),
            "VL_DATA_PATH" if with_images else "ALPACA_PATH": str(tmp_path / "data.jsonl"),
            "WORK_DIR": str(tmp_path),
            "SNAPSHOT_INTERVAL": "2",
            "AUTO_RESUME": "0",
            "RESUME_FROM": "",
            "FREEZE_ENGRAM_TABLES": "1",
            "OPTIMIZER": "muon",
        }
        with patch.dict("os.environ", env):
            trainer = Config.fromfile(config)["trainer"]
        assert trainer.hf_interval == 0 and not trainer.debug_skip_save
        assert trainer.snapshot_interval == 2 and trainer.checkpoint_interval is None

        with patch.dict("os.environ", {**env, "RESUME_FROM": checkpoint, "HF_INTERVAL": "6"}):
            trainer = Config.fromfile(config)["trainer"]
        assert trainer.snapshot_interval == 2 and trainer.checkpoint_interval is None
        assert trainer.hf_interval == 6 and not trainer.debug_skip_save
        text = trainer.model_cfg.text_config if with_images else trainer.model_cfg
        assert not trainer.auto_resume and text.freeze_engram_tables
        assert Path(trainer.load_from) == source and Path(trainer.tokenizer_path) == source
        resume = trainer.load_checkpoint_cfg
        assert resume.checkpoint_path == checkpoint
        assert resume.load_optimizer_states and resume.load_optimizer_args
        assert resume.load_scheduler and resume.load_dataset

        with patch.dict("os.environ", {**env, "AUTO_RESUME": "1", "CHECKPOINT_INTERVAL": "4"}):
            trainer = Config.fromfile(config)["trainer"]
        assert trainer.auto_resume and trainer.load_checkpoint_cfg.checkpoint_path is None
        assert trainer.snapshot_interval == 2 and trainer.checkpoint_interval == 4
        with (
            patch.dict("os.environ", {**env, "AUTO_RESUME": "1", "RESUME_FROM": checkpoint}),
            pytest.raises(ValueError, match="RESUME_FROM or AUTO_RESUME"),
        ):
            Config.fromfile(config)
