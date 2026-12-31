# Copyright (c) OpenMMLab. All rights reserved.
"""Soft packing at multiple sequence lengths.

TestLengthBuckets:
    test_packing_and_global_batches: Complete documents, homogeneous batches and DP-independent order.
    test_planned_width: Keep the assigned width when a document is replaced at runtime.
    test_resume: Restore mid-epoch and at the epoch boundary, including worker prefetch.
    test_invalid_settings: Reject incompatible packing settings before loading any data.
    test_overflow: Refuse a document that would otherwise be truncated by the collator.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from xtuner.tools.token_stats import summarize_packing
from xtuner.v1.datasets import DataloaderConfig, DatasetConfig, PretrainTokenizeFunctionConfig
from xtuner.v1.train.toy_tokenizer import UTF8ByteTokenizer


def _config(tmp_path: Path, lengths: list[int], **kwargs) -> DataloaderConfig:
    path = tmp_path / "samples.jsonl"
    path.write_text("".join(json.dumps({"content": chr(65 + i) * n}) + "\n" for i, n in enumerate(lengths)))
    return DataloaderConfig(
        dataset_config_list=[
            {
                "dataset": DatasetConfig(anno_path=str(path)),
                "tokenize_fn": PretrainTokenizeFunctionConfig(add_eos_token=False),
            }
        ],
        pack_max_length=32,
        pack_length_buckets=[16, 32],
        pack_workers=1,
        **kwargs,
    )


def _loader(config: DataloaderConfig, dp: int = 1, rank: int = 0):
    mesh = SimpleNamespace(size=lambda: dp, get_local_rank=lambda: rank) if dp > 1 else None
    return config.build(UTF8ByteTokenizer(), dp_mesh=mesh, global_batch_size=2, micro_batch_size=2 // dp, seed=42)


def _batches(loader):
    return [
        tuple((row["seq_ctx"].input_ids.tolist()[0], row["shifted_labels"].tolist()[0]) for row in batch)
        for batch in loader
    ]


class TestLengthBuckets:
    """Exercise the public JSONL loader, packer, sampler and SFT collator."""

    @pytest.mark.parametrize("round_up", [True, False])
    def test_packing_and_global_batches(self, tmp_path: Path, round_up: bool):
        # 两个桶各五行，两个 DP 分片交错还原后应与单副本相同，补齐或丢尾只能在本桶内发生。
        lengths = [8] * 4 + [16] * 3 + [17, 20, 24, 30, 32]
        config = _config(tmp_path, lengths, round_up=round_up)
        loader = _loader(config)
        docs = [item for pack in loader.dataset for item in pack]
        assert sorted((doc["input_ids"][0] - 65, doc["num_tokens"]) for doc in docs) == list(enumerate(lengths))
        assert len(loader.dataset) == 10
        stats, _ = summarize_packing(loader.dataset, config)
        assert stats["collator_truncated_tokens"] == stats["collator_dropped_tokens"] == 0
        assert stats["padding_tokens"] == 5 * (16 + 32) - sum(lengths) + 10

        single = _batches(loader)
        shards = [_batches(_loader(config, 2, rank)) for rank in range(2)]
        assert single == [left + right for left, right in zip(*shards, strict=True)]
        widths = []
        for batch in single:
            width = len(batch[0][0])
            widths.append(width)
            for ids, labels in batch:
                assert len(ids) == len(labels) == width
                assert all((lengths[token - 65] > 16) == (width == 32) for token in ids if token)
                assert labels[-1] == -100
        assert sorted(widths) == ([16, 16, 16, 32, 32, 32] if round_up else [16, 16, 32, 32])

    def test_planned_width(self, tmp_path: Path):
        # 长样本在运行时被更短的占位样本替换，仍要按原桶宽补齐并屏蔽填充位置。
        config = _config(tmp_path, [8, 24])
        loader = _loader(config)
        short, long = sorted(loader.dataset, key=lambda row: row[0]["num_tokens"])
        long[:] = short
        (batch,) = loader.collate_fn([long])
        assert batch["seq_ctx"].input_ids.shape == (1, 32)
        assert batch["seq_ctx"].num_padding == 25
        assert batch["shifted_labels"][:, 7:].eq(-100).all()
        with pytest.raises(ValueError, match="multiple pack length buckets"):
            loader.collate_fn([short, long])
        with pytest.raises(ValueError, match="micro_batch_size"):
            config.build(UTF8ByteTokenizer(), dp_mesh=None, global_batch_size=4, micro_batch_size=3, seed=42)

    def test_resume(self, tmp_path: Path):
        # 断点只记录实际交付的批次，恢复后不重放已消费的行，整轮末尾由训练器推进下一轮。
        config = _config(tmp_path, [11, 16, 17, 31, 32], num_workers=1)
        loader = _loader(config)
        loader.set_epoch(3)
        epoch = iter(loader)
        next(epoch)
        saved = loader.get_state_dict()
        remaining = _batches(epoch)
        restored = _loader(config)
        restored.load_state_dict(saved)
        assert _batches(restored) == remaining
        restored.load_state_dict(loader.get_state_dict())
        assert list(restored) == []
        loader.set_epoch(4)
        restored.set_epoch(4)
        assert _batches(restored) == _batches(loader)
        # 上限未改变也不能用新分桶边界重放旧游标。
        changed = config.model_copy(update={"pack_length_buckets": [15, 32]})
        with pytest.raises(ValueError, match="pack_length_buckets"):
            _loader(changed).load_state_dict(saved)

    @pytest.mark.parametrize(
        "settings",
        [
            {"pack_length_buckets": [16, 16, 32]},
            {"pack_length_buckets": [32, 16]},
            {"pack_length_buckets": [0, 32]},
            {"pack_length_buckets": [8, 16]},
            {"pack_length_buckets": []},
            {"pack_level": "hard"},
            {"pack_to_max_length": False},
        ],
    )
    def test_invalid_settings(self, settings: dict):
        # 桶宽必须递增、与最终包长一致，且不能走切分文档的硬组包路径。
        with pytest.raises(ValueError, match="pack_length_buckets"):
            DataloaderConfig(**{"pack_max_length": 32, "pack_length_buckets": [16, 32], **settings})

    def test_overflow(self, tmp_path: Path):
        # 若分词器保留了超出最大桶的样本，在组包时报告，避免悄悄截断。
        with pytest.raises(ValueError, match="largest pack length bucket"):
            _loader(_config(tmp_path, [16, 33]))
