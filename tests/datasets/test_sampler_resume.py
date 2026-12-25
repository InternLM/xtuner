# Copyright (c) OpenMMLab. All rights reserved.
"""Resuming finite SFT datasets.

TestSamplerResume:
    test_epoch_end: Resume the last delivered batch with and without prefetch, including legacy checkpoints.
    test_epoch_transition: Distinguish the old end from the new start across changes in batch padding.
    test_bucket_transition: Keep the first batch after switching epochs in the length-bucket sampler.
    test_start_and_middle: Preserve the first batch and the in-epoch suffix.
    test_advance_after_resume: Advance after the last delivery without polling the restored iterator again.
"""

import json
from pathlib import Path

import pytest

from xtuner.v1.datasets import DataloaderConfig, DatasetConfig, PretrainTokenizeFunctionConfig
from xtuner.v1.datasets.dataloader import Dataloader
from xtuner.v1.train.toy_tokenizer import UTF8ByteTokenizer


def _config(tmp_path: Path, grouped: bool, workers: int = 0, round_up: bool = True) -> DataloaderConfig:
    data = tmp_path / "train.jsonl"
    data.write_text("".join(json.dumps({"content": chr(65 + i) * (18 + i)}) + "\n" for i in range(9)))
    return DataloaderConfig(
        dataset_config_list=[
            {
                "dataset": DatasetConfig(anno_path=str(data)),
                "tokenize_fn": PretrainTokenizeFunctionConfig(add_eos_token=False),
            }
        ],
        pack_max_length=32,
        pack_workers=1,
        num_workers=workers,
        group_by_length=grouped,
        round_up=round_up,
    )


def _loader(config: DataloaderConfig, batch: int = 2) -> Dataloader:
    return config.build(UTF8ByteTokenizer(), dp_mesh=None, global_batch_size=batch, micro_batch_size=batch, seed=42)


def _batch_ids(batch: list) -> list:
    return [row["seq_ctx"].input_ids.tolist() for row in batch]


def _batches(loader: Dataloader) -> list:
    return [_batch_ids(batch) for batch in loader]


class TestSamplerResume:
    """Check sampler progress through the public packed dataloader."""

    @pytest.mark.parametrize("grouped", [True, False])
    @pytest.mark.parametrize(("workers", "round_up"), [(0, True), (1, False)])
    def test_epoch_end(self, tmp_path: Path, grouped: bool, workers: int, round_up: bool) -> None:
        # 最后一批交付后立即存盘，恢复后应先耗尽旧轮，下一轮的数据顺序与连续训练一致。
        config = _config(tmp_path, grouped, workers, round_up)
        loader = _loader(config)
        first = _batches(loader)
        loader.set_epoch(2)
        batches = iter(loader)
        for _ in range(len(loader)):
            next(batches)
        state = loader.get_state_dict()
        assert state["sampler"]["step"] == state["sampler"]["total_size"] > 0
        assert state["total_consumed_samples"] == 2 * state["sampler"]["total_size"]
        assert next(batches, None) is None
        loader.set_epoch(3)
        expected = _batches(loader)
        assert expected != first

        for step in (state["sampler"]["total_size"], 0):
            # 旧版 checkpoint 在整轮边界保存了 step=0，读取时不应修改调用方的快照。
            state["sampler"]["step"] = step
            resumed = _loader(config)
            resumed.load_state_dict(state)
            assert state["sampler"]["step"] == step
            assert next(iter(resumed), None) is None
            resumed.set_epoch(3)
            assert _batches(resumed) == expected

    @pytest.mark.parametrize("grouped", [True, False])
    @pytest.mark.parametrize(("old", "new"), [(2, 2), (2, 4), (4, 2)])
    def test_epoch_transition(self, tmp_path: Path, grouped: bool, old: int, new: int) -> None:
        # 同一累计交付数，切换轮次前后必须分别恢复到旧轮末尾和新轮首批。
        config = _config(tmp_path, grouped)
        loader = _loader(config, old)
        _batches(loader)
        end = loader.get_state_dict()
        loader.set_epoch(1)
        start = loader.get_state_dict()
        assert end["total_consumed_samples"] == start["total_consumed_samples"]
        reference = _loader(config, new)
        reference.set_epoch(1)
        expected = _batches(reference)
        assert expected
        for step in (end["sampler"]["total_size"], 0):
            end["sampler"]["step"] = step
            resumed = _loader(config, new)
            resumed.load_state_dict(end)
            assert next(iter(resumed), None) is None
            resumed.set_epoch(1)
            assert _batches(resumed) == expected
        # 切轮后尚未取样，再次保存和恢复也必须保留首批。
        resumed = _loader(config, new)
        resumed.load_state_dict(start)
        resumed.load_state_dict(resumed.get_state_dict())
        assert _batches(resumed) == expected
        saved = resumed.get_state_dict()
        assert saved["sampler"]["step"] == saved["sampler"]["total_size"]
        assert saved["total_consumed_samples"] == start["total_consumed_samples"] + len(expected) * new

    def test_bucket_transition(self, tmp_path: Path) -> None:
        # 分桶时旧轮末尾和下一轮开头可以有相同的累计样本数，但不能跳过新轮。
        config = _config(tmp_path, grouped=True)
        config.pack_length_buckets = [24, 32]
        loader = _loader(config)
        _batches(loader)
        old_end = loader.get_state_dict()
        loader.set_epoch(1)
        new_start = loader.get_state_dict()
        expected = _batches(loader)
        assert expected

        restored = _loader(config)
        restored.load_state_dict(old_end)
        assert next(iter(restored), None) is None
        restored.load_state_dict(new_start)
        assert _batches(restored) == expected

    @pytest.mark.parametrize("grouped", [True, False])
    def test_start_and_middle(self, tmp_path: Path, grouped: bool) -> None:
        # 首批前的零偏移必须保留，轮中恢复只返回尚未交付的数据。
        config = _config(tmp_path, grouped)
        loader = _loader(config)
        start = loader.get_state_dict()
        batches = iter(loader)
        next(batches)
        middle = loader.get_state_dict()
        expected = _batches(_loader(config))
        for offset, state in enumerate((start, middle)):
            resumed = _loader(config)
            resumed.load_state_dict(state)
            assert _batches(resumed) == expected[offset:]

    @pytest.mark.parametrize("grouped", [True, False])
    def test_advance_after_resume(self, tmp_path: Path, grouped: bool) -> None:
        # 轮中恢复时保留同一轮的偏移，最后一批交付后立即切轮则必须清零。
        config = _config(tmp_path, grouped)
        loader = _loader(config)
        batches = iter(loader)
        next(batches)
        resumed = _loader(config)
        resumed.load_state_dict(loader.get_state_dict())
        resumed.set_epoch(0)
        tail = iter(resumed)
        for batch in batches:
            assert _batch_ids(next(tail)) == _batch_ids(batch)

        loader.set_epoch(1)
        expected = _batches(loader)
        resumed.set_epoch(1)
        start = resumed.get_state_dict()
        assert _batches(resumed) == expected
        restored = _loader(config)
        restored.load_state_dict(start)
        assert _batches(restored) == expected
