# Copyright (c) OpenMMLab. All rights reserved.
"""Engram tables split by rows over the ranks, against whole tables.

The release has two tables of 384 million rows. Split, each rank keeps a contiguous range of rows and
answers the lookups of every rank through all-to-all.

TestHFExportConfig:
    test_match_saved_keys_without_modifying_source: Quantization and draft metadata follow the export.
    test_orphan_scale_and_incomplete_draft: Ignore orphan scales and reject gaps in draft stages.
TestTwoHopLookup:
    test_two_hop_lookup: Four Gloo ranks check two-hop and owner FSDP routing, gradients and resume.
TestEngramSave:
    test_header_covers_the_entire_released_table: Byte offsets for a full-size BF16 table.
    test_writes_partial_rows_and_noncontiguous_sources: Load streamed strided rows with safetensors.

* CPU, one process: the checkpoint loader reads a range of rows.
* CPU, three fresh interpreters over gloo: a split table and a model with split tables give the
  outputs and the gradients of whole ones. A released table loads by row. Text and VL models
  export their tables through both HF save paths and load the results strictly, and FSDP DCP
  resume is checked after an optimizer step. gloo has
  ``all_to_all_single`` as well, so the code is the one the GPUs run and only the backend differs.
* GPU, ``XTUNER_TEST_WORLD_SIZE`` processes (``gpu`` mark): the tables under FSDP and NCCL,
  without and with expert parallelism.
"""

import json
import os
import struct
import subprocess
import sys
import unittest
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from transformers import PreTrainedTokenizerFast
from xtuner._testing import DeterministicDDPTestCase
from xtuner._testing.deepseek_v41_torch_moe import torch_moe_path
from xtuner.v1.config import AdamWConfig, FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model import DeepseekV41Config
from xtuner.v1.model.base import DEVICE_MODULE
from xtuner.v1.model.compose.deepseek_v41 import (
    DeepseekV41AlignerConfig,
    DeepseekV41BaseConfig,
    DeepseekV41VisionConfig,
)
from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.module.decoder_layer.deepseek_v41 import dequantize_released_weight, engram, engram_save
from xtuner.v1.module.decoder_layer.deepseek_v41.engram import (
    EngramConfig,
    EngramTable,
    compressed_token_map,
    shard_row_range,
)
from xtuner.v1.utils.loader import HFCheckpointLoader


TABLE_KEY = "layers.1.engram.embed.weight"
TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


def _tiny_engram_config(**overrides):
    values: dict[str, Any] = {
        "layer_ids": [1],
        "num_embeddings": [113],  # not a multiple of three or of eight
        "max_ngram_size": 4,
        "vocab_size": 11,
        "n_heads": 2,
        "head_dim": 4,
        "pad_token_id": 2,
        "compressed_vocab_size": 6,
        "token_map": _token_map(),
    }
    values.update(overrides)
    return EngramConfig(**values)


def _tiny_config(shard_rows=True, lookup_group_size=None, fsdp_shard_table=False):
    return DeepseekV41Config(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=2,
        eos_token_id=1,
        num_hidden_layers=6,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-20,
        attention=CSA2Config(
            num_attention_heads=2,
            head_dim=8,
            qk_rope_head_dim=4,
            q_lora_rank=8,
            o_lora_rank=8,
            o_groups=1,
            sliding_window=128,
            rms_norm_eps=1e-20,
            rope_theta=10000.0,
            rope_scaling=DEFAULT_ROPE_SCALING,
            compress_ratios=[0, 0, 2, 2, 1, 1],
            compress_rope_theta=160000.0,
            kv_source_layer_ids=[2, 4],
            index_source_layer_ids=[2, 4, 5],
            index_n_heads=2,
            index_head_dim=8,
            index_topk=2,
            candidate_source_layer_id=4,
            candidate_topk_blocks=2,
            candidate_block_size=2,
        ),
        # Eight experts: expert parallelism over eight ranks needs as many.
        n_routed_experts=8,
        n_shared_experts=1,
        num_experts_per_tok=2,
        engram=_tiny_engram_config(
            shard_rows=shard_rows, lookup_group_size=lookup_group_size, fsdp_shard_table=fsdp_shard_table
        ),
    )


def _token_map():
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(TOKENS, unk_token="[UNK]")), unk_token="[UNK]"
    )
    return list(compressed_token_map(tokenizer)[0])


def _build(config):
    """A whole model on the CPU, initialized from the seed of the caller."""
    with patch("torch.cuda.Stream"):
        model = config.build()
    model.to("cpu")
    model.init_weights()
    return model


def _split_model(config, mesh: DeviceMesh):
    """A model whose Engram table is split over ``mesh``, on the CPU,
    initialized."""
    with patch("torch.cuda.Stream"):
        model = config.build()
    model._shard_engram_tables("cpu")
    model.to_empty(device="cpu")
    model.init_weights()
    # The model builds a mesh of its own over the ranks of ``mesh``; it is not the same object.
    assert model.engram_mesh is not None and model.engram_mesh.size() == mesh.size()
    assert model.layers["1"].engram.embed.weight.device_mesh is model.engram_mesh
    return model


def _seq_ctx(seed, device):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, len(TOKENS), (1, 12), generator=generator)  # every ID has a token map entry
    return SequenceContext.from_input_ids((ids,), device=device), ids.to(device)


def _cross_entropy(logits, ids):
    logits = _plain(logits)
    return F.cross_entropy(logits[0, :-1].float(), ids[0, 1:])


def _plain(value):
    """The local tensor of a replicated DTensor, or the value itself."""
    return value.to_local() if isinstance(value, DTensor) else value


def _encode_table(matrix):
    """Store a table the way the release does: FP8 with one power-of-two scale per 32 columns of a
    row."""
    padded = F.pad(matrix.float(), (0, -matrix.shape[1] % 32))
    groups = padded.unflatten(-1, (-1, 32))
    scale = torch.exp2(torch.ceil(torch.log2(groups.abs().amax(-1, keepdim=True).clamp_min(1e-30) / 448)))
    weight = (groups / scale).to(torch.float8_e4m3fn).flatten(-2)[:, : matrix.shape[1]].contiguous()
    return weight, scale.flatten(-2).to(torch.float8_e8m0fnu)


def _released_table(directory, rows=10):
    """A checkpoint directory with one table of ``rows`` rows in the released
    format."""
    directory.mkdir(exist_ok=True)
    torch.manual_seed(1)
    weight, scale = _encode_table(torch.randn(rows, 5))
    save_file({"table.weight": weight, "table.scale": scale}, str(directory / "model.safetensors"))
    return weight, scale


# --------------------------------------------------------------------------- loader (CPU, one process)


def test_the_loader_reads_a_range_of_rows(tmp_path):
    weight, scale = _released_table(tmp_path)
    loader = HFCheckpointLoader(str(tmp_path))
    assert torch.equal(loader.load_rows("table.weight", 3, 7), weight[3:7])
    assert torch.equal(loader.load_rows("table.scale", 3, 7), scale[3:7])
    assert loader.load_rows("table.weight", 10, 10).shape == (0, 5)
    assert loader.load_rows("missing.weight", 0, 3) is None
    # 超出范围的行号明确报错，不是回绕到末尾或者悄悄少给。
    for start, end in ((7, 3), (-1, 3), (0, 11)):
        with pytest.raises(ValueError, match="outside its shape"):
            loader.load_rows("table.weight", start, end)


def test_rows_cannot_be_read_from_a_bin_checkpoint(tmp_path):
    index = {"weight_map": {"table.weight": "pytorch_model-00001-of-00001.bin"}}
    (tmp_path / "model.bin.index.json").write_text(json.dumps(index))
    loader = HFCheckpointLoader(str(tmp_path))
    with pytest.raises(ValueError, match="cannot be read on their own"):
        loader.load_rows("table.weight", 0, 3)


class TestHFExportConfig:
    """Exported configuration follows the weight index."""

    @pytest.mark.parametrize("nested", [True, False])
    @pytest.mark.parametrize("scale", [None, "embed.scale", "embed.weight_scale_inv"])
    def test_match_saved_keys_without_modifying_source(self, tmp_path: Path, nested: bool, scale: str | None) -> None:
        # 导出的量化与草稿配置匹配权重，源文件保持原样。
        source, target = tmp_path / "source", tmp_path / "target"
        source.mkdir()
        target.mkdir()
        text = {"num_nextn_predict_layers": 3, "dspark_target_layer_ids": [3, 4, 5], "keep": 42}
        raw: dict[str, Any] = {"model_type": "deepseek_v41", "quantization_config": {"quant_method": "fp8"}}
        if nested:
            raw.update(text_config={**text, "quantization_config": raw["quantization_config"]})
        else:
            raw.update(text)
        path = source / "config.json"
        path.write_text(json.dumps(raw))
        model = _build(_tiny_config())
        model.set_hf(source)
        files = {"embed.weight": "model.safetensors"}
        if scale:
            files[scale] = "model.safetensors"
        model._write_hf_index_and_config(target, files)
        out = json.loads((target / "config.json").read_text())
        config = out.get("text_config", out)
        assert config["num_nextn_predict_layers"] == 0 and "dspark_target_layer_ids" not in config
        assert config["keep"] == 42
        assert ("quantization_config" in out) == (scale is not None)
        assert ("quantization_config" in config) == (scale is not None)

        files.update({f"mtp.{i}.norm.weight": "model.safetensors" for i in range(3)})
        model._write_hf_index_and_config(target, files)
        out = json.loads((target / "config.json").read_text())
        config = out.get("text_config", out)
        assert config["num_nextn_predict_layers"] == 3
        assert config["dspark_target_layer_ids"] == [3, 4, 5]
        assert json.loads(path.read_text()) == raw

    def test_orphan_scale_and_incomplete_draft(self, tmp_path: Path) -> None:
        # 孤立缩放项不能保留量化声明，草稿层号必须连续。
        source, target = tmp_path / "source", tmp_path / "target"
        source.mkdir()
        target.mkdir()
        raw = {"model_type": "deepseek_v41", "num_nextn_predict_layers": 3, "quantization_config": {}}
        (source / "config.json").write_text(json.dumps(raw))
        model = _build(_tiny_config())
        model.set_hf(source)
        files = {"layers.0.attn.scale": "model.safetensors", "mtp.0.norm.weight": "model.safetensors"}
        model._write_hf_index_and_config(target, files)
        out = json.loads((target / "config.json").read_text())
        assert out["num_nextn_predict_layers"] == 1 and "quantization_config" not in out
        files["mtp.2.norm.weight"] = "model.safetensors"
        with pytest.raises(ValueError, match="contiguous"):
            model._write_hf_index_and_config(target, files)


class TestEngramSave:
    """A streamed table is a standard safetensors file."""

    def test_header_covers_the_entire_released_table(self) -> None:
        # 只构造文件头，验证完整发布表的字节偏移。
        rows, width = 384006168, 256
        header = engram_save._safetensors_header(TABLE_KEY, rows, width, torch.bfloat16)
        assert struct.unpack("<Q", header[:8]) == (len(header) - 8,)
        assert len(header) % 8 == 0
        assert json.loads(header[8:]) == {
            TABLE_KEY: {"dtype": "BF16", "shape": [rows, width], "data_offsets": [0, rows * width * 2]}
        }

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("bucket_size", [1, 41])
    def test_writes_partial_rows_and_noncontiguous_sources(
        self, tmp_path: Path, dtype: torch.dtype, bucket_size: int
    ) -> None:
        # 不同分块大小下，非连续行数据都能由标准读取器还原。
        path = tmp_path / "table.safetensors"
        header = engram_save._safetensors_header(TABLE_KEY, 11, 5, dtype)
        table = torch.arange(55, dtype=torch.float32).view(5, 11).T / 7
        assert not table.is_contiguous()
        path.write_bytes(header + bytes(table.numel() * dtype.itemsize))
        for start, end in ((4, 8), (8, 11), (0, 4)):
            engram_save._write_rows(path, header, start, table[start:end], dtype, bucket_size)
        with safe_open(path, framework="pt") as file:
            assert file.get_tensor(TABLE_KEY).dtype == dtype
            assert torch.equal(file.get_tensor(TABLE_KEY), table.to(dtype))


# --------------------------------------------------------------------------- three processes over gloo (CPU)


def _check_split_table(mesh: DeviceMesh):
    """A split table answers with the rows a whole table has and leaves the
    gradient of a whole one."""
    rank, world_size = mesh.get_local_rank(), mesh.size()
    assert rank is not None
    torch.manual_seed(0)
    whole = torch.randn(37, 5)
    table = EngramTable(37, 5)
    with torch.no_grad():
        table.weight.copy_(whole)
    table.shard_rows(mesh)
    weight = table.weight
    start, end = shard_row_range(rank, 37, world_size)
    assert isinstance(weight, DTensor) and weight.placements == (Shard(0),)
    assert tuple(weight.shape) == (37, 5) and weight.to_local().shape == (end - start, 5)
    # The layout the rest of XTuner assumes for a `Shard(0)` is the one the rows were registered with.
    assert torch.equal(weight.to_local(), whole[start:end])
    assert torch.equal(weight.full_tensor(), whole)

    generator = torch.Generator().manual_seed(100 + rank)
    rows = torch.randint(0, 37, (3, 4 + rank), generator=generator)  # the last rank asks for the most
    upstream = torch.randn(3, 4 + rank, 5, generator=generator)
    for dtype in (torch.float32, torch.bfloat16):
        table.weight.grad = None
        looked_up = table(rows, dtype=dtype)
        assert looked_up.dtype == dtype and torch.equal(looked_up, whole[rows].to(dtype))
        looked_up.backward(upstream.to(dtype))
        # The gradient of the mean loss over the ranks, from a whole table on this rank.
        reference = whole.clone().requires_grad_()
        F.embedding(rows, reference).to(dtype).backward(upstream.to(dtype))
        assert reference.grad is not None
        expected = reference.grad / world_size
        dist.all_reduce(expected, op=dist.ReduceOp.SUM)
        gradient = table.weight.grad
        assert isinstance(gradient, DTensor) and gradient.placements == (Shard(0),)
        torch.testing.assert_close(gradient.full_tensor(), expected, rtol=1e-5, atol=1e-6)
        assert torch.equal(gradient.to_local(), gradient.full_tensor()[start:end])

    frozen = EngramTable(37, 5)
    frozen.requires_grad_(False)
    frozen.shard_rows(mesh, dtype=torch.bfloat16)
    assert frozen.weight.dtype == torch.bfloat16 and frozen(rows).dtype == torch.bfloat16
    assert not frozen(rows).requires_grad


def _check_model_with_split_tables(mesh: DeviceMesh, lookup_group_size=None, *, shard_owners=False):
    """Inside a model, a split table gives the loss and the table gradient of a
    whole one."""
    rank, world_size = mesh.get_local_rank(), mesh.size()
    assert rank is not None
    torch.manual_seed(0)
    whole = _build(_tiny_config())
    torch.manual_seed(0)
    split = _split_model(_tiny_config(lookup_group_size=lookup_group_size, fsdp_shard_table=shard_owners), mesh)
    table = split.layers["1"].engram.embed
    if shard_owners:
        assert table.weight.device_mesh.shape == (2, 2)
        rank = (rank % 2) * 2 + rank // 2  # Local owner first, then the FSDP shard.
    else:
        assert table.weight.device_mesh.ndim == 1 and table.weight.placements == (Shard(0),)
    if lookup_group_size is None or shard_owners:
        assert table.lookup_mesh is None
    else:
        assert table.lookup_mesh.shape == (world_size // lookup_group_size, lookup_group_size)
    start, end = shard_row_range(rank, table.num_embeddings, world_size)
    with torch.no_grad():
        for name, parameter in whole.named_parameters():
            target = split.get_parameter(name)
            if isinstance(target, DTensor):
                assert name == TABLE_KEY
                target.to_local()[: end - start].copy_(parameter[start:end])
            else:
                target.copy_(parameter)

    ctx, ids = _seq_ctx(seed=rank, device="cpu")
    with torch_moe_path():
        whole_loss = _cross_entropy(whole(ctx, None).logits, ids)
        split_loss = _cross_entropy(split(ctx, None).logits, ids)
    assert torch.equal(split_loss, whole_loss)
    whole_loss.backward()
    split_loss.backward()
    with torch.no_grad():
        expected = whole.layers["1"].engram.embed.weight.grad / world_size
        dist.all_reduce(expected, op=dist.ReduceOp.SUM)
        gradient = table.weight.grad
        assert isinstance(gradient, DTensor) and gradient.placements == table.weight.placements
        torch.testing.assert_close(gradient.full_tensor()[: table.num_embeddings], expected, rtol=1e-5, atol=1e-6)

        # A shard on the mesh of the table: the gradient norm reduces it over that mesh.
        norm, grouped = split.cal_grad_norm([gradient])
        assert float(_plain(norm)) > 0 and torch.isfinite(_plain(norm))
        assert [key[0] for key in grouped] == [split.engram_mesh]


def _check_released_table_is_loaded_by_rows(mesh: DeviceMesh, checkpoint: Path, *, shard_owners=False):
    """Each rank reads its own rows of a released table, and nothing reads the
    table whole."""
    rank, world_size = mesh.get_local_rank(), mesh.size()
    assert rank is not None
    torch.manual_seed(0)
    config = _tiny_config()
    if shard_owners:
        config = _tiny_config(lookup_group_size=2, fsdp_shard_table=True)
        config.freeze_engram_tables = True
        rank = (rank % 2) * 2 + rank // 2
    model = _split_model(config, mesh)
    table = model.layers["1"].engram.embed
    start, end = shard_row_range(rank, table.num_embeddings, world_size)
    with safe_open(checkpoint / "model.safetensors", framework="pt") as file:
        released = dequantize_released_weight(
            file.get_tensor(TABLE_KEY), file.get_tensor(TABLE_KEY.removesuffix(".weight") + ".scale"), rowwise=True
        )
    whole_reads = []
    load = HFCheckpointLoader.load

    def guarded(self, key):
        if key.startswith(TABLE_KEY.removesuffix(".weight")):
            whole_reads.append(key)
        return load(self, key)

    with (
        patch.object(HFCheckpointLoader, "load", guarded),
        patch("xtuner.v1.model.base.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
        patch("torch.accelerator.synchronize", lambda *_args, **_kwargs: None),
    ):
        loaded, _, _ = model.from_hf(checkpoint, strict=False)
    assert TABLE_KEY in loaded and not whole_reads
    assert torch.equal(table.weight.to_local()[: end - start], released[start:end].to(torch.float32))
    if shard_owners:
        rows = torch.tensor([112, 0, 30, 57, 58])
        values = table(rows)
        assert not values.requires_grad and torch.equal(values, released[rows].float())


def _check_a_table_split_by_something_else_is_refused(mesh: DeviceMesh):
    """A table whose weight was split over the ranks by something else than
    ``shard_rows``, as FSDP splits a parameter, is refused at its lookup
    instead of read wrong."""
    rank, world_size = mesh.get_local_rank(), mesh.size()
    torch.manual_seed(0)
    rows = torch.arange(12)
    whole = torch.randn(12, 4)
    start, end = shard_row_range(rank, 12, world_size)
    weight = DTensor.from_local(
        whole[start:end].clone(),
        device_mesh=mesh,
        placements=(Shard(0),),
        run_check=False,
        shape=torch.Size((12, 4)),
        stride=(4, 1),
    )
    table = EngramTable(12, 4)
    table.register_parameter("weight", nn.Parameter(weight))
    assert table.is_sharded
    try:
        table(rows)
    except RuntimeError as error:
        assert "`shard_rows`" in str(error), str(error)
    else:
        raise AssertionError("a table split by something else than `shard_rows` was read")
    # Split by `shard_rows`, the same rows are read.
    table = EngramTable(12, 4)
    with torch.no_grad():
        table.weight.copy_(whole)
    table.shard_rows(mesh)
    assert torch.equal(cast(DTensor, table.weight).to_local(), whole[start:end])
    torch.testing.assert_close(table(rows), whole[rows], rtol=0, atol=0)


def _check_a_table_initialized_after_its_split(mesh: DeviceMesh):
    # 先切分、后从零初始化的表，每个 rank 手里的行要和整表初始化留在那些位置的行相同：从零训练时
    # 表的内容不随切分变化。块取得比表小，让一个 rank 的行从一块的中间开始。
    rank, world_size = mesh.get_local_rank(), mesh.size()
    assert rank is not None
    with patch.object(engram, "_ROWS_PER_BLOCK", 16, create=True):
        torch.manual_seed(7)
        whole = EngramTable(113, 4, initializer_range=0.5)
        whole.init_weights()
        torch.manual_seed(7)
        table = EngramTable(113, 4, initializer_range=0.5)
        table.shard_rows(mesh)
        table.init_weights()
    start, end = shard_row_range(rank, 113, world_size)
    assert torch.equal(cast(DTensor, table.weight).to_local(), whole.weight[start:end])


def _check_a_failed_split_is_retried(mesh: DeviceMesh):
    # 切到一半失败不该留下"已切分"的标记：重试要把剩下的表切完，而不是静默跳过。
    with patch("torch.cuda.Stream"):
        model = _tiny_config().build()
    table = model.layers["1"].engram.embed

    def failing(*args, **kwargs):
        raise RuntimeError("cut short")

    with patch.object(table, "shard_rows", failing):
        with pytest.raises(RuntimeError, match="cut short"):
            model._shard_engram_tables("cpu")
    assert not model.engram_tables_split and not table.is_sharded
    model._shard_engram_tables("cpu")
    assert table.is_sharded and model.engram_tables_split
    assert table.weight.device_mesh.size() == mesh.size()


def _check_hf_save_by_rows(mesh: DeviceMesh, source: Path) -> None:
    # The full table is deliberately tiny. Fail on the *operation* that tried to allocate 183 GiB
    # in the original save path, without requiring any GPU or large checkpoint in CI.
    torch.manual_seed(2)
    model = _split_model(_tiny_config(), mesh)
    model.set_hf(source)
    table = model.get_parameter(TABLE_KEY)
    start, end = shard_row_range(mesh.get_local_rank(), table.shape[0], mesh.size())
    expected = torch.arange(table.numel(), dtype=torch.float32).reshape(table.shape) / 17
    with torch.no_grad():
        table.to_local().copy_(expected[start:end])
    target = source.parent / "saved"
    with (
        patch("xtuner.v1.model.base.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
        patch.object(DEVICE_MODULE, "empty_cache", create=True),
        patch("torch.accelerator.synchronize", lambda *_args, **_kwargs: None),
        patch.object(engram_save, "_MAX_CHUNK_BYTES", 24),  # three BF16 rows per write
        patch.object(model, "_make_hf_save_item", wraps=model._make_hf_save_item) as bucket,
    ):
        model.save_hf(target, safetensors_prefix="model-language")
        assert bucket.call_count and all(call.args[1].name != TABLE_KEY for call in bucket.call_args_list), (
            "The sharded Engram table must never enter the full-tensor gather"
        )
        index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
        assert "embed.weight" in index and index[TABLE_KEY].startswith("model-language-")
        assert TABLE_KEY.removesuffix(".weight") + ".scale" not in index
        with safe_open(target / index[TABLE_KEY], framework="pt") as file:
            assert file.keys() == [TABLE_KEY]
            assert torch.equal(file.get_tensor(TABLE_KEY), expected.bfloat16())
        restored = _split_model(_tiny_config(), mesh)
        _, unloaded, missing = restored.from_hf(target, strict=True)
        assert not unloaded and not missing
        assert torch.equal(restored.get_parameter(TABLE_KEY).to_local(), expected[start:end].bfloat16())
        whole = _build(_tiny_config())
        _, unloaded, missing = whole.from_hf(target, strict=True)
        assert not unloaded and not missing
        assert torch.equal(whole.get_parameter(TABLE_KEY), expected.bfloat16())

        # The async staging path must stream the same rows and leave no table in the pinned cache.
        async_target = source.parent / "async"
        try:
            assert model.async_save_hf(async_target).result(timeout=60) == async_target
            assert (("root", "hf"), ("name", TABLE_KEY)) not in model._async_hf_tensor_cache
            for saved in (target, async_target):
                raw = json.loads((saved / "config.json").read_text())
                assert "quantization_config" not in raw
                assert raw["text_config"] == {"num_nextn_predict_layers": 0}
            loader = HFCheckpointLoader(str(async_target))
            loaded_rows = loader.load_rows(TABLE_KEY, start, end)
            assert loaded_rows is not None and torch.equal(loaded_rows, expected[start:end].bfloat16())
        finally:
            model.destroy_async_hf_resources()

        # A single failed rank must prevent publication, and every rank must learn of the failure.
        previous = target / index[TABLE_KEY]
        fail = patch.object(engram_save, "_write_rows", side_effect=OSError("disk full"))
        with fail if dist.get_rank() == 1 else nullcontext(), pytest.raises(RuntimeError, match="rank 1: .*disk full"):
            engram_save.save_engram_rows(previous, TABLE_KEY, table, torch.float32, 24)
        dist.barrier()
        assert not list(target.glob("*.tmp"))
        with safe_open(previous, framework="pt") as file:
            assert file.get_tensor(TABLE_KEY).dtype == torch.bfloat16
            assert torch.equal(file.get_tensor(TABLE_KEY), expected.bfloat16())


def _check_composed_hf_save(source: Path) -> None:
    # Two frozen tables on the language side must coexist with the tower and the projector.
    text = _tiny_config()
    text.engram = _tiny_engram_config(layer_ids=[1, 4], num_embeddings=[113, 265])
    text.freeze_engram_tables = True
    config = DeepseekV41BaseConfig(
        text_config=text,
        vision_config=DeepseekV41VisionConfig(
            num_hidden_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            intermediate_size=32,
            patch_size=7,
            attn_impl="eager_attention",
            fully_shard=False,
            compile_cfg=False,
        ),
        projector_config=DeepseekV41AlignerConfig(
            vision_hidden_size=16, out_hidden_size=text.hidden_size, fully_shard=False
        ),
    )
    torch.manual_seed(3)
    with patch("torch.cuda.Stream"):
        model = config.build()
    language = model.language_model
    language.fsdp_config = FSDPConfig(param_dtype=torch.bfloat16)
    language._shard_engram_tables("cpu")
    model.to_empty(device="cpu")
    model.init_weights()
    for part in (model, language, model.vision_tower, model.multi_modal_projector):
        part.set_hf(source)
    tables = {name: param for name, param in language.named_parameters() if name.endswith(".engram.embed.weight")}
    assert len(tables) == 2
    for i, table in enumerate(tables.values()):
        assert not table.requires_grad and table.dtype == torch.bfloat16
        cast(DTensor, table).to_local().fill_(10 * i + dist.get_rank() + 1)
    with (
        patch("xtuner.v1.model.base.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
        patch.object(DEVICE_MODULE, "empty_cache", create=True),
        patch("torch.accelerator.synchronize", lambda *_args, **_kwargs: None),
    ):
        for asynchronous in (False, True):
            target = source.parent / ("vl_async" if asynchronous else "vl")
            if asynchronous:
                try:
                    assert model.async_save_hf(target).result(timeout=60) == target
                finally:
                    model.destroy_async_hf_resources()
            else:
                model.save_hf(target)
            index = json.loads((target / "model.safetensors.index.json").read_text())["weight_map"]
            raw = json.loads((target / "config.json").read_text())
            assert "quantization_config" not in raw
            assert raw["text_config"] == {"num_nextn_predict_layers": 0}
            assert raw["vision_config"] == {"hidden_size": 16}
            assert index["vision.patch_embed.proj.weight"].startswith("model-vision-")
            assert index["aligner.w1.weight"].startswith("model-projector-")
            assert len({index[key] for key in tables}) == 2
            for key, table in tables.items():
                assert index[key].startswith("model-language-")
                start, end = shard_row_range(dist.get_rank(), table.shape[0], dist.get_world_size())
                with safe_open(target / index[key], framework="pt") as file:
                    assert torch.equal(file.get_slice(key)[start:end], cast(DTensor, table).to_local())
            whole = _build(config)
            whole.from_hf(target, strict=True)
            for key, table in tables.items():
                assert torch.equal(whole.language_model.get_parameter(key), table.full_tensor())


def _check_fsdp_resume(source: Path, *, shard_owners=False) -> None:
    # Exercise the training engine after FSDP wrapping. A deterministic gradient avoids the
    # CUDA-only expert dispatcher and makes the first update after DCP reload reproducible.
    from xtuner.v1.engine.train_engine import TrainEngine

    config = _tiny_config(lookup_group_size=2, fsdp_shard_table=True) if shard_owners else _tiny_config()
    config.compile_cfg = False
    with (
        patch("torch.cuda.Stream"),
        patch("torch.accelerator.synchronize", lambda *_args, **_kwargs: None),
        patch.object(DEVICE_MODULE, "empty_cache", create=True),
        patch("xtuner.v1.model.base.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
        patch("xtuner.v1.engine.train_engine.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
    ):
        engine = TrainEngine(config, AdamWConfig(lr=0.01, foreach=False), FSDPConfig(torch_compile=False))
        model = cast(Any, engine.model)
        model.init_weights()
        model.set_hf(source)
        table = model._engram_tables()[0].weight
        assert isinstance(table, DTensor)
        if shard_owners:
            assert table.device_mesh.shape == (2, 2)
        else:
            assert table.placements == (Shard(0),)

        def update(gradient: float) -> None:
            engine.optimizer.zero_grad()
            for parameter in model.parameters():
                if parameter.requires_grad:
                    parameter.grad = torch.full_like(parameter, gradient)
            engine.optimizer.step()

        update(0.25)
        before = table.to_local().detach().clone()
        if shard_owners:
            unpadded = table.full_tensor()[:113].bfloat16()
        state = engine.optimizer.state[table]
        moments = {k: _plain(state[k]).clone() for k in ("exp_avg", "exp_avg_sq", "step")}
        dcp, hf = source.parent / "dcp", source.parent / "fsdp_hf"
        engine.save_hf(hf)
        engine.save_dcp(dcp)
        update(-0.5)
        expected = table.to_local().detach().clone()
        assert not torch.equal(before, expected)
        engine.load_dcp(dcp)
        assert torch.equal(table.to_local(), before)
        for key, moment in moments.items():
            assert torch.equal(_plain(engine.optimizer.state[table][key]), moment), key
        update(-0.5)
        assert torch.equal(table.to_local(), expected)
        model.from_hf(hf, strict=True)
        if shard_owners:
            with safe_open(next(hf.glob("*-engram-1.safetensors")), framework="pt") as file:
                assert torch.equal(file.get_tensor(TABLE_KEY), unpadded)
            # The optimizer above also updated padding, which HF omits.
            if dist.get_rank() == 3:
                before[-3:].zero_()
        assert torch.equal(table.to_local(), before.bfloat16())


def _check_two_hop(mesh: DeviceMesh):
    """Exercise uneven shards, including a rank with no local requests that owns requested rows."""
    with pytest.raises(ValueError, match="lookup_group_size"):
        _split_model(_tiny_config(lookup_group_size=3), mesh)
    with pytest.raises(ValueError, match="lookup_group_size"):
        _split_model(_tiny_config(shard_rows=False, lookup_group_size=2), mesh)
    _check_model_with_split_tables(mesh, lookup_group_size=2)
    model = _split_model(_tiny_config(lookup_group_size=2), mesh)
    table = model.layers["1"].engram.embed
    whole = table.weight.full_tensor().detach()
    rank = mesh.get_local_rank()
    last = whole.size(0) - 1
    for ids in ([last, 0, last, 30, 60] if rank == 0 else [], [last, rank, 0] * (rank + 1), []):
        rows = torch.tensor(ids, dtype=torch.long)
        table.weight.grad = None
        values = table(rows, dtype=torch.bfloat16)
        assert values.dtype == torch.bfloat16 and torch.equal(values, whole[rows].bfloat16())
        # 同一行大、小梯度相加，若在 BF16 中累加会丢掉小项。
        upstream = torch.arange(values.numel()).reshape_as(values).bfloat16() + rank
        if rows.numel():
            upstream[0] = 4096
        with patch.object(dist, "all_to_all_single", wraps=dist.all_to_all_single) as exchange:
            values.backward(upstream)
        assert [call.args[1].dtype for call in exchange.call_args_list] == [torch.bfloat16, torch.bfloat16]
        expected = torch.zeros_like(whole).index_add_(0, rows, upstream.to(whole.dtype))
        dist.all_reduce(expected)
        assert torch.equal(table.weight.grad.full_tensor(), expected / mesh.size())


def _check_fsdp_owners(mesh, source):
    """Exchange IDs locally and unshard each owner across the two groups."""
    with pytest.raises(ValueError, match="lookup_group_size"):
        _split_model(_tiny_config(fsdp_shard_table=True), mesh)
    _check_model_with_split_tables(mesh, lookup_group_size=2, shard_owners=True)
    torch.manual_seed(123)
    model = _split_model(_tiny_config(lookup_group_size=2, fsdp_shard_table=True), mesh)
    table = model.layers["1"].engram.embed
    rank = dist.get_rank()
    assert table.weight.device_mesh.shape == (2, 2)
    assert table.weight.to_local().shape == (29, 4)
    whole = EngramTable(113, 4)
    whole.init_weights()
    assert torch.equal(table.weight.full_tensor()[:113], whole.weight)
    for ids in ([112, 0, 60, 58, 58, rank], [1, 112] if rank == 1 else []):
        rows = torch.tensor(ids, dtype=torch.long)
        table.weight.grad = None
        values = table(rows)
        assert torch.equal(values, whole.weight[rows])
        upstream = torch.arange(values.numel()).reshape_as(values).float() + rank
        values.backward(upstream)
        expected = torch.zeros(116, 4).index_add_(0, rows, upstream)
        dist.all_reduce(expected)
        assert torch.equal(table.weight.grad.full_tensor(), expected / mesh.size())
        assert table.weight.to_local().shape == (29, 4)
    # 重复命中同一行时先以 FP32 累加，未收到请求的 owner 也必须正常返回零梯度。
    config = _tiny_config(lookup_group_size=2, fsdp_shard_table=True)
    config.engram.fp32_row_accumulation = True
    table = _split_model(config, mesh).layers["1"].engram.embed
    table.bfloat16()
    rows = torch.zeros(513, dtype=torch.long)
    values = table(rows)
    assert values.dtype == torch.bfloat16
    values.sum().backward()
    expected = torch.zeros(116, 4, dtype=torch.bfloat16)
    expected[0] = 513
    assert torch.equal(table.weight.grad.full_tensor(), expected)
    _check_released_table_is_loaded_by_rows(mesh, source, shard_owners=True)
    _check_fsdp_resume(source, shard_owners=True)


def _run_on_cpu(rank, world_size, store, released, output):
    """Run the row-sharding or two-hop checks in a fresh process."""
    # A rank that fails leaves the others waiting in a collective: they give up after the timeout.
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        if world_size == 4:
            _check_two_hop(mesh)
            _check_fsdp_owners(mesh, Path(released))
        else:
            _check_a_table_split_by_something_else_is_refused(mesh)
            _check_split_table(mesh)
            _check_a_table_initialized_after_its_split(mesh)
            _check_model_with_split_tables(mesh)
            _check_released_table_is_loaded_by_rows(mesh, Path(released))
            _check_a_failed_split_is_retried(mesh)
            _check_hf_save_by_rows(mesh, Path(released))
            _check_composed_hf_save(Path(released))
            _check_fsdp_resume(Path(released))
        dist.barrier()
        if rank == 0:
            Path(output).write_text("ok")
    finally:
        dist.destroy_process_group()


def test_split_tables_match_whole_tables_in_three_processes(tmp_path):
    _run_processes(tmp_path, _make_checkpoint(tmp_path), world_size=3)


def _make_checkpoint(tmp_path):
    released = tmp_path / "released"
    released.mkdir()
    torch.manual_seed(3)
    weight, scale = _encode_table(torch.randn(113, 4))
    scale_key = TABLE_KEY.removesuffix(".weight") + ".scale"
    save_file({TABLE_KEY: weight, scale_key: scale}, str(released / "model.safetensors"))
    config = {
        "model_type": "deepseek_v41",
        "quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"},
        "text_config": {"num_nextn_predict_layers": 3, "dspark_block_size": 5},
        "vision_config": {"hidden_size": 16},
    }
    (released / "config.json").write_text(json.dumps(config))
    return released


class TestTwoHopLookup:
    """Check lookup routing independently of parameter sharding."""

    def test_two_hop_lookup(self, tmp_path):
        # 两组各两个进程，校验两阶段查表和组间 FSDP 的梯度、导出及续训。
        _run_processes(tmp_path, _make_checkpoint(tmp_path), world_size=4)


def _run_processes(tmp_path, released, world_size):
    store, output = tmp_path / "store", tmp_path / "output"
    # Each process is a fresh interpreter: a process forked after earlier tests already used torch's
    # threads can be left waiting on one of their locks.
    processes = [
        subprocess.Popen(
            [sys.executable, __file__, str(rank), str(world_size), str(store), str(released), str(output)],
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(world_size)
    ]
    try:
        outcomes = [process.communicate(timeout=900)[1] for process in processes]
    except subprocess.TimeoutExpired:
        for process in processes:
            process.kill()
        raise
    assert [process.returncode for process in processes] == [0] * world_size, "\n".join(outcomes)
    assert output.read_text() == "ok"


if __name__ == "__main__" and len(sys.argv) == 6:
    # A process of the test above:
    # `python test_deepseek_v41_engram_rows.py RANK WORLD_SIZE STORE RELEASED OUTPUT`.
    _run_on_cpu(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5])


# --------------------------------------------------------------------------- eight GPUs: FSDP and NCCL


def _loss_and_table_gradient(split, ep_size, hooks):
    """Loss of one rank's batch under FSDP, the table gradient, and what the
    table was asked."""
    rank, world_size = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)
    config = _tiny_config(shard_rows=split)
    config.ep_size = ep_size
    with torch.device("meta"):
        model = config.build()
    model.fully_shard(
        fsdp_config=FSDPConfig(
            param_dtype=torch.bfloat16, reduce_dtype=torch.float32, torch_compile=False, ep_size=ep_size
        )
    )
    # 块取得比表小：从零填出来的切分表跨了好几块，下面拿它的损失和整表的比。
    with patch.object(engram, "_ROWS_PER_BLOCK", 16, create=True):
        model.init_weights()
    table = model.layers["1"].engram.embed
    weight = table.weight
    start, end = shard_row_range(rank, table.num_embeddings, world_size)
    if split:
        assert isinstance(weight, DTensor) and weight.placements == (Shard(0),)
        assert weight.device_mesh is model.engram_mesh and weight.device_mesh.size() == world_size
        # FSDP left the table alone: the master dtype survived a BF16 forward.
        assert weight.dtype == torch.float32 and weight.to_local().shape == (end - start, table.embedding_dim)
    seen: dict[str, torch.Tensor] = {}
    handles = []
    if hooks:
        handles = [
            table.register_forward_hook(lambda module, args, output: seen.update(rows=args[0].detach().clone())),
            table.register_full_backward_hook(
                lambda module, grad_input, grad_output: seen.update(upstream=grad_output[0].detach())
            ),
        ]
    ctx, ids = _seq_ctx(seed=rank, device="cuda")
    loss = _cross_entropy(model(ctx, None).logits, ids)
    loss.backward()
    for handle in handles:
        handle.remove()
    gradient = weight.grad
    assert isinstance(gradient, DTensor)
    return model, float(loss), gradient, seen


@pytest.mark.gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2")),
    "needs the GPUs of XTUNER_TEST_WORLD_SIZE",
)
class TestEngramRowsUnderFSDP(DeterministicDDPTestCase):
    """A split table under FSDP gives the loss of a whole one, and the gradient
    of the formula."""

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def _check(self, ep_size):
        self.create_pg("cuda")
        rank, world_size = dist.get_rank(), dist.get_world_size()
        whole_model, whole_loss, _, _ = _loss_and_table_gradient(False, ep_size, hooks=False)
        del whole_model
        model, loss, gradient, seen = _loss_and_table_gradient(True, ep_size, hooks=True)
        # The rows a lookup returns are the rows a whole table has; nothing else changes.
        self.assertEqual(loss, whole_loss)

        # The table gradient is the mean over the ranks of the row gradients of every rank.
        table = model.layers["1"].engram.embed
        head_dim = table.embedding_dim
        expected = torch.zeros(table.num_embeddings, head_dim, dtype=torch.float32, device="cuda")
        expected.index_add_(0, seen["rows"].reshape(-1), seen["upstream"].reshape(-1, head_dim).float())
        dist.all_reduce(expected, group=model.engram_mesh.get_group())
        expected /= world_size
        assert gradient.placements == (Shard(0),) and gradient.device_mesh is model.engram_mesh
        torch.testing.assert_close(gradient.full_tensor().float(), expected, rtol=1e-5, atol=1e-7)
        start, end = shard_row_range(rank, table.num_embeddings, world_size)
        assert torch.equal(gradient.to_local(), gradient.full_tensor()[start:end])

        # The table gradient is a shard on a mesh of its own inside the gradient norm ...
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        norm, grouped = model.cal_grad_norm(gradients)
        assert float(_plain(norm)) > 0 and torch.isfinite(_plain(norm))
        assert any(mesh is model.engram_mesh for mesh, _ in grouped)
        # ... and the table is a parameter like the others for the optimizer: SGD takes one step of
        # its own gradient.
        with torch.no_grad():
            rows_before, rows_gradient = table.weight.to_local().clone(), gradient.to_local().clone()
        torch.optim.SGD(model.parameters(), lr=1e-3).step()
        torch.testing.assert_close(table.weight.to_local(), rows_before - 1e-3 * rows_gradient, rtol=1e-5, atol=1e-7)
        dist.barrier()

    def test_split_table_under_fsdp(self):
        self._check(ep_size=1)

    def test_split_table_under_fsdp_and_expert_parallelism(self):
        self._check(ep_size=int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2")))
