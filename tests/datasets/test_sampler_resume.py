# Copyright (c) OpenMMLab. All rights reserved.
"""Resuming finite SFT datasets.

TestSamplerResume:
    test_epoch_end: Resume the last delivered batch with and without prefetch, including legacy checkpoints.
    test_start_and_middle: Preserve the first batch and the in-epoch suffix.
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


def _loader(config: DataloaderConfig) -> Dataloader:
    return config.build(UTF8ByteTokenizer(), dp_mesh=None, global_batch_size=2, micro_batch_size=2, seed=42)


def _batches(loader: Dataloader) -> list:
    return [[row["seq_ctx"].input_ids.tolist() for row in batch] for batch in loader]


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
