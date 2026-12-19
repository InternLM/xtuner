"""CPU checks for NCP attention balancing, data membership and resume."""

import json
import os
from pathlib import Path
import runpy
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch.utils.data import ConcatDataset

from xtuner.v1.datasets.attention_balanced_sampler import AttentionBalancedSampler
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.datasets.ncp_packed import NCPPackedDataset, _NpyVector
from xtuner.v1.datasets.sampler import ParallelSampler


class Mesh:
    def __init__(self, rank, size=4):
        self.rank, self._size = rank, size

    def get_local_rank(self):
        return self.rank

    def size(self):
        return self._size


def make_dataset(path, rows=37):
    path.mkdir()
    lengths = [[16], [8, 8], [4] * 4, [2] * 8, [1] * 16]
    docs = [lengths[i % len(lengths)] for i in range(rows)]
    tokens = np.tile(np.arange(17, dtype=np.int32), (rows, 1))
    tokens[:, 0] = np.arange(rows) + 100
    offsets, values = [0], []
    positions = []
    for row in docs:
        values.extend([0, *np.cumsum(row).tolist()])
        offsets.append(len(values))
        row_positions = [pos for length in row for pos in range(length)] + [0]
        positions.append(row_positions)
    arrays = {
        "token_ids.npy": tokens, "target_ids.npy": tokens,
        "position_ids.npy": np.asarray(positions, dtype=np.int32),
        "loss_mask.npy": np.ones((rows, 16), dtype=np.uint8),
        "max_seqlen.npy": np.array([max(row) for row in docs], dtype=np.int32),
        "cu_seqlens_offsets.npy": np.array(offsets, dtype=np.int64),
        "cu_seqlens_values.npy": np.array(values, dtype=np.int32),
    }
    for name, values in arrays.items():
        np.save(path / name, values)
    (path / "manifest.json").write_text(json.dumps({
        "format": "conceptlm_offline_packed_numeric_npy", "sequence_length": 16,
        "rows": rows, "arrays": {name: [name] for name in arrays},
    }))
    return NCPPackedDataset(path), np.array([sum(n * n for n in row) for row in docs])


def samplers(cls, dataset, *, shuffle=False, round_up=False, epoch=0, dp=4):
    result = [cls(dataset, global_batch_size=16, dp_mesh=Mesh(rank, dp),
                  shuffle=shuffle, round_up=round_up, seed=42) for rank in range(dp)]
    for sampler in result:
        sampler.set_epoch(epoch)
    return result


def global_order(samplers):
    return np.array([list(s) for s in samplers]).T.reshape(-1)


def test_costs_only_read_metadata_and_are_cached(tmp_path):
    dataset, expected = make_dataset(tmp_path / "data", rows=4101)
    assert dataset._attention_costs is None
    # Multiple 4096-row blocks; no token/label reads or mmap are required.
    for parts in (dataset.token_parts, dataset.target_parts, dataset.position_parts, dataset.loss_parts):
        for part in parts:
            part.row = lambda _: pytest.fail("balancing read a token array")
    np.testing.assert_array_equal(dataset.attention_costs, expected)
    dataset.cu_values.range = lambda *_: pytest.fail("metadata was not cached")
    np.testing.assert_array_equal(dataset.attention_costs, expected)


def test_256k_cost_does_not_overflow_int32(tmp_path):
    np.save(tmp_path / "cu.npy", np.array([0, 262144, 0, 131072, 262144], dtype=np.int32))
    dataset = object.__new__(NCPPackedDataset)
    dataset._len, dataset.sequence_length, dataset._attention_costs = 2, 262144, None
    dataset.cu_offsets = np.array([0, 2, 5])
    dataset.cu_values = _NpyVector(tmp_path / "cu.npy")
    np.testing.assert_array_equal(dataset.attention_costs, [262144 ** 2, 2 * 131072 ** 2])


@pytest.mark.parametrize("shuffle", [False, True])
@pytest.mark.parametrize("round_up", [False, True])
def test_step_membership_coverage_and_proxy_improve(tmp_path, shuffle, round_up):
    dataset, costs = make_dataset(tmp_path / "data")
    ordinary = global_order(samplers(ParallelSampler, dataset, shuffle=shuffle, round_up=round_up))
    balanced = global_order(samplers(AttentionBalancedSampler, dataset, shuffle=shuffle, round_up=round_up))
    assert len(ordinary) == len(balanced)
    # No cross-step movement, no added/dropped samples beyond existing tail policy.
    np.testing.assert_array_equal(np.sort(ordinary.reshape(-1, 16), axis=1),
                                  np.sort(balanced.reshape(-1, 16), axis=1))
    before = costs[ordinary].reshape(-1, 4).max(axis=1).sum()
    after = costs[balanced].reshape(-1, 4).max(axis=1).sum()
    assert after < before
    again = global_order(samplers(AttentionBalancedSampler, dataset, shuffle=shuffle, round_up=round_up))
    np.testing.assert_array_equal(balanced, again)


@pytest.mark.parametrize("consumed", [4, 16, 32])
def test_resume_reproduces_exact_suffix(tmp_path, consumed):
    dataset, _ = make_dataset(tmp_path / "data", rows=64)
    for rank, original in enumerate(samplers(AttentionBalancedSampler, dataset, shuffle=True, epoch=2)):
        order = list(original)
        state = original.get_state_dict(consumed)
        resumed = samplers(AttentionBalancedSampler, dataset, shuffle=True)[rank]
        resumed.load_state_dict(state)
        assert list(resumed) == order[consumed // 4:]
        # Exhaustion resets the consumed offset, but preserves this epoch's ordering.
        assert list(resumed) == order


def test_resume_rejects_policy_and_layout_changes(tmp_path):
    dataset, _ = make_dataset(tmp_path / "data", rows=64)
    ordinary = samplers(ParallelSampler, dataset)[0]
    balanced = samplers(AttentionBalancedSampler, dataset)[0]
    with pytest.raises(ValueError, match="balanc"):
        ordinary.load_state_dict(balanced.get_state_dict(16))
    with pytest.raises(ValueError, match="mismatch"):
        balanced.load_state_dict(ordinary.get_state_dict(16))
    for field, value in [("seed", 9), ("global_batch_size", 32), ("world_size", 8), ("round_up", True)]:
        state = balanced.get_state_dict(16)
        state[field] = value
        with pytest.raises(ValueError, match=field):
            balanced.load_state_dict(state)


def test_concat_and_sp_peers(tmp_path):
    a, ac = make_dataset(tmp_path / "a", rows=17)
    b, bc = make_dataset(tmp_path / "b", rows=15)
    dataset = ConcatDataset([a, b])
    peers = samplers(AttentionBalancedSampler, dataset)
    order = global_order(peers)
    assert sorted(order.tolist()) == list(range(32))
    assert all(np.array_equal(s._costs, np.concatenate([ac, bc])) for s in peers)
    # SP peers use the same DP local rank, regardless of global/SP rank.
    assert list(samplers(AttentionBalancedSampler, dataset)[2]) == list(peers[2])


def test_single_dp_leaves_order_and_metadata_untouched(tmp_path):
    dataset, _ = make_dataset(tmp_path / "data")
    balanced = samplers(AttentionBalancedSampler, dataset, dp=1)[0]
    assert list(balanced) == list(range(32))
    assert dataset._attention_costs is None


def test_default_off_preserves_original_shuffle_and_reads_no_costs(tmp_path):
    dataset, _ = make_dataset(tmp_path / "data")
    order = global_order(samplers(ParallelSampler, dataset, shuffle=True, epoch=3))
    expected = torch.randperm(37, generator=torch.Generator().manual_seed(45)).numpy()[:32]
    np.testing.assert_array_equal(order, expected)
    assert dataset._attention_costs is None


def test_dataloader_switch_and_collated_contents(tmp_path):
    dataset, _ = make_dataset(tmp_path / "data", rows=32)
    for enabled in [False, True]:
        cfg = DataloaderConfig(dataset_config_list=[], pack_level="none", pack_max_length=16,
                               collator="ncp_packed_collator", shuffle=False, round_up=False,
                               dp_attention_balance=enabled)
        with patch("xtuner.v1.datasets.config.build_datasets", return_value=[dataset]):
            loader = cfg.build(tokenizer=None, dp_mesh=Mesh(0), global_batch_size=16, micro_batch_size=4, seed=42)
        assert type(loader.sampler) is (AttentionBalancedSampler if enabled else ParallelSampler)
        order = list(loader.sampler)
        batches = list(loader)
        for item, index in zip([item for batch in batches for item in batch], order):
            original = dataset[index]
            assert item["seq_ctx"].input_ids[0].tolist() == original["input_ids"][:-1]
            assert item["shifted_labels"][0].tolist() == original["labels"][1:]
            assert item["seq_ctx"].cu_seq_lens_q.tolist() == original["cu_seqlens"]
        if not enabled:
            assert dataset._attention_costs is None


def test_incompatible_packing_is_rejected():
    with pytest.raises(ValueError, match="dp_attention_balance requires"):
        DataloaderConfig(dp_attention_balance=True)


@pytest.mark.parametrize("stage", [1, 2])
def test_recipe_enables_attention_balance(monkeypatch, tmp_path, stage):
    monkeypatch.setenv("NCP_STAGE", str(stage))
    monkeypatch.setenv("NCP_MODEL_PATH", str(tmp_path / "checkpoint"))
    monkeypatch.setenv("NCP_PACK_PATH", str(tmp_path / "pack"))
    monkeypatch.setenv("WORK_DIR", "/tmp/xtuner-sampler-test")
    monkeypatch.setenv("TOTAL_STEP", "6")
    monkeypatch.setenv("MUON_CPU_PREFLIGHT", "1")
    recipe = Path(__file__).resolve().parents[2] / "examples/v1/config/ncp_dense_9b_muon_s1s2.py"
    # Recipe evaluation writes stage defaults into os.environ.
    with patch.dict(os.environ):
        for name in (
            "SEQUENCE_LENGTH",
            "SP_SIZE",
            "WORLD_SIZE",
            "GLOBAL_BATCH_SIZE",
            "HSDP_SHARDING_SIZE",
            "MICRO_BATCH_SIZE",
            "PHASE_STEPS",
        ):
            os.environ.pop(name, None)
        trainer = runpy.run_path(str(recipe))["trainer"]
    assert trainer.dataloader_cfg.dp_attention_balance is True
