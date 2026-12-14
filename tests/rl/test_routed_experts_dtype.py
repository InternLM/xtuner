from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import ray
import torch

from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.module.decoder_layer.moe_decoder_layer import _prepare_rollout_routed_experts_for_router
from xtuner.v1.rl.trainer.train_batch import (
    _rollout_routed_experts_storage_dtype,
    resolve_pack_refs,
)


class _FakeSPMesh:
    def __init__(self, size: int, rank: int) -> None:
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._rank

    def get_group(self):
        return self


def _fake_ref(tag: int) -> ray.ObjectRef:
    return ray.ObjectRef(tag.to_bytes(28, "little"))


def _make_seq_ctx(seq_len: int, rollout_routed_experts=None, *, sharded: bool = False) -> SequenceContext:
    input_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    ctx = SequenceContext.from_input_ids((input_ids,), device="cpu")
    ctx.rollout_routed_experts = rollout_routed_experts
    ctx._rollout_routed_experts_sharded = sharded
    return ctx


def _language_cfg(*, n_routed_experts: int):
    return SimpleNamespace(
        n_routed_experts=n_routed_experts,
        num_hidden_layers=2,
        num_experts_per_tok=2,
    )


@pytest.mark.parametrize("n_routed_experts", [256, 257, 65536])
def test_rollout_routed_experts_use_uint16_storage(n_routed_experts: int):
    assert _rollout_routed_experts_storage_dtype(n_routed_experts) == torch.uint16


def test_rollout_routed_experts_fall_back_to_long_above_uint16_capacity():
    assert _rollout_routed_experts_storage_dtype(65537) == torch.long


@pytest.mark.parametrize("bad_value", [-1, 65536])
@pytest.mark.parametrize("sp_mesh", [None, _FakeSPMesh(size=2, rank=0)])
def test_rollout_routed_experts_reject_uint16_overflow(bad_value: int, sp_mesh: _FakeSPMesh | None):
    # Place the out-of-range ID at token 1 (outside rank 0's local SP shard [0, 1))
    # so all SP ranks fail consistently on invalid routed-expert IDs.
    route_ref = _fake_ref(1)
    routed_experts = np.array(
        [
            [[0, 1], [2, 3]],
            [[bad_value, 1], [2, 3]],
        ],
        dtype=np.int64,
    )
    seq_ctx = _make_seq_ctx(2, rollout_routed_experts=[route_ref])

    with (
        patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=[routed_experts]),
        pytest.raises(ValueError, match="cannot be represented as uint16"),
    ):
        resolve_pack_refs(seq_ctx, model_cfg=_language_cfg(n_routed_experts=65536), pack_max_length=2, sp_mesh=sp_mesh)


def test_training_worker_keeps_ray_routes_and_padding_in_uint16():
    route_ref = _fake_ref(1)
    routed_experts = np.array(
        [
            [[0, 255], [256, 65535]],
            [[10, 20], [30, 40]],
        ],
        dtype=np.uint16,
    )
    padding_marker = torch.empty((1, 1, 1), dtype=torch.long)
    seq_ctx = SimpleNamespace(
        input_ids=torch.zeros((1, 3), dtype=torch.long),
        pixel_values=None,
        rollout_routed_experts=[route_ref, padding_marker],
    )

    with patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=[routed_experts]):
        resolve_pack_refs(seq_ctx, model_cfg=_language_cfg(n_routed_experts=65536), pack_max_length=3)

    assert seq_ctx.rollout_routed_experts.dtype == torch.uint16
    assert seq_ctx.rollout_routed_experts.shape == (3, 2, 2)
    torch.testing.assert_close(
        seq_ctx.rollout_routed_experts[:2].long(),
        torch.tensor(routed_experts.astype(np.int64), dtype=torch.long),
    )


def test_training_worker_uses_uint16_for_full_padding_batch():
    seq_ctx = SimpleNamespace(
        input_ids=torch.zeros((1, 2), dtype=torch.long),
        pixel_values=None,
        rollout_routed_experts=torch.empty(0),
    )

    resolve_pack_refs(seq_ctx, model_cfg=_language_cfg(n_routed_experts=257), pack_max_length=2)

    assert seq_ctx.rollout_routed_experts.dtype == torch.uint16
    assert seq_ctx.rollout_routed_experts.shape == (2, 2, 2)


def test_training_worker_preserves_long_fallback():
    route_ref = _fake_ref(1)
    routed_experts = np.array(
        [
            [[65536, 0], [1, 2]],
            [[3, 4], [5, 65536]],
        ],
        dtype=np.int64,
    )
    seq_ctx = SimpleNamespace(
        input_ids=torch.zeros((1, 2), dtype=torch.long),
        pixel_values=None,
        rollout_routed_experts=[route_ref],
    )

    with patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=[routed_experts]):
        resolve_pack_refs(seq_ctx, model_cfg=_language_cfg(n_routed_experts=65537), pack_max_length=2)

    assert seq_ctx.rollout_routed_experts.dtype == torch.long
    assert seq_ctx.rollout_routed_experts.shape == (2, 2, 2)
    torch.testing.assert_close(seq_ctx.rollout_routed_experts, torch.tensor(routed_experts, dtype=torch.long))


@pytest.mark.parametrize("offload_rollout_routed_experts", [False, True])
def test_uint16_layer_slice_is_converted_to_router_index_dtype(offload_rollout_routed_experts: bool):
    stored_routes = torch.tensor(
        [
            [[0, 255], [256, 65535]],
            [[1, 2], [3, 4]],
        ],
        dtype=torch.uint16,
    )
    layer_slice = stored_routes[:, 1, :]
    assert not layer_slice.is_contiguous()

    router_routes = _prepare_rollout_routed_experts_for_router(
        layer_slice,
        torch.zeros((2, 4)),
        offload_rollout_routed_experts=offload_rollout_routed_experts,
    )

    assert router_routes.dtype == torch.long
    torch.testing.assert_close(router_routes, torch.tensor([[256, 65535], [3, 4]], dtype=torch.long))
    routing_weights = torch.zeros((2, 65536))
    routing_weights.gather(dim=1, index=router_routes)


@pytest.mark.parametrize("sp_size", [4, 5])
def test_resolve_pack_refs_mixed_pack_sp_shard_parity(sp_size: int):
    # total_len=7: single ObjectRef (2 tokens, read-only uint16) +
    # multi-turn list[ObjectRef] (1-row leading chunk dropped + 3-row chunk) +
    # padding tensor (2 tokens).
    # sp_size=4 exercises partial tail zero-pad on rank 3;
    # sp_size=5 additionally exercises trailing rank with shard_start >= total_len.
    total_len = 7
    n_routed_experts = 64
    ref_single = _fake_ref(1)
    ref_turn0 = _fake_ref(2)
    ref_turn1 = _fake_ref(3)

    single_arr = np.array(
        [
            [[1, 2], [3, 4]],
            [[5, 6], [7, 8]],
        ],
        dtype=np.uint16,
    )
    single_arr.setflags(write=False)
    turn0_arr = np.array([[[60, 61], [62, 63]]], dtype=np.uint16)
    turn1_arr = np.array(
        [
            [[10, 11], [12, 13]],
            [[14, 15], [16, 17]],
            [[18, 19], [20, 21]],
        ],
        dtype=np.int64,
    )
    ref_map = {ref_single: single_arr, ref_turn0: turn0_arr, ref_turn1: turn1_arr}
    pad_marker = torch.zeros((2, 1, 1), dtype=torch.long)
    raw_entries = [ref_single, [ref_turn0, ref_turn1], pad_marker]

    def _fake_ray_get(refs):
        return [ref_map[r] for r in refs]

    model_cfg = _language_cfg(n_routed_experts=n_routed_experts)

    unsharded_ctx = _make_seq_ctx(total_len, rollout_routed_experts=list(raw_entries))
    with patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=_fake_ray_get):
        resolve_pack_refs(unsharded_ctx, model_cfg=model_cfg, pack_max_length=total_len, sp_mesh=None)
    assert unsharded_ctx._rollout_routed_experts_sharded is False
    assert unsharded_ctx.rollout_routed_experts.shape == (total_len, 2, 2)

    shard_size = (total_len + sp_size - 1) // sp_size
    with (
        patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=_fake_ray_get),
        patch("xtuner.v1.data_proto.utils.dist.get_rank", side_effect=lambda group: group.get_local_rank()),
    ):
        for rank in range(sp_size):
            sp_mesh = _FakeSPMesh(size=sp_size, rank=rank)
            sharded_ctx = _make_seq_ctx(total_len, rollout_routed_experts=list(raw_entries))
            resolve_pack_refs(sharded_ctx, model_cfg=model_cfg, pack_max_length=total_len, sp_mesh=sp_mesh)

            assert sharded_ctx._rollout_routed_experts_sharded is True
            assert sharded_ctx.rollout_routed_experts.dtype == torch.uint16
            assert sharded_ctx.rollout_routed_experts.shape == (shard_size, 2, 2)

            ref_split = unsharded_ctx.copy().split(sp_mesh)
            pre_sharded_split = sharded_ctx.copy().to("cpu").split(sp_mesh)
            assert pre_sharded_split._rollout_routed_experts_sharded is True
            assert pre_sharded_split.rollout_routed_experts is sharded_ctx.rollout_routed_experts

            shard_start = rank * shard_size
            for local_idx in range(shard_size):
                global_idx = shard_start + local_idx
                actual = pre_sharded_split.rollout_routed_experts[local_idx].long()
                expected = ref_split.rollout_routed_experts[local_idx].long()
                if global_idx < 5:
                    torch.testing.assert_close(actual, expected)
                elif global_idx < total_len:
                    assert (actual >= 0).all() and (actual < n_routed_experts).all()
                else:
                    torch.testing.assert_close(actual, torch.zeros_like(actual))


def test_resolve_pack_refs_bare_padding_sp_shard():
    pack_max_length = 5
    sp_size = 4
    n_routed_experts = 32
    shard_size = (pack_max_length + sp_size - 1) // sp_size
    model_cfg = _language_cfg(n_routed_experts=n_routed_experts)

    for rank in range(sp_size):
        sp_mesh = _FakeSPMesh(size=sp_size, rank=rank)
        seq_ctx = _make_seq_ctx(pack_max_length, rollout_routed_experts=torch.empty(0))
        resolve_pack_refs(seq_ctx, model_cfg=model_cfg, pack_max_length=pack_max_length, sp_mesh=sp_mesh)

        assert seq_ctx._rollout_routed_experts_sharded is True
        assert seq_ctx.rollout_routed_experts.dtype == torch.uint16
        assert seq_ctx.rollout_routed_experts.shape == (shard_size, 2, 2)

        shard_start = rank * shard_size
        for local_idx in range(shard_size):
            global_idx = shard_start + local_idx
            row = seq_ctx.rollout_routed_experts[local_idx].long()
            if global_idx < pack_max_length:
                assert (row >= 0).all() and (row < n_routed_experts).all()
            else:
                torch.testing.assert_close(row, torch.zeros_like(row))


def test_resolve_pack_refs_sp_size_one_unsharded():
    route_ref = _fake_ref(1)
    routed_experts = np.array(
        [
            [[0, 1], [2, 3]],
            [[4, 5], [6, 7]],
        ],
        dtype=np.uint16,
    )
    seq_ctx = _make_seq_ctx(2, rollout_routed_experts=[route_ref])
    sp_mesh = _FakeSPMesh(size=1, rank=0)

    with patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=[routed_experts]):
        resolve_pack_refs(seq_ctx, model_cfg=_language_cfg(n_routed_experts=64), pack_max_length=2, sp_mesh=sp_mesh)

    assert seq_ctx._rollout_routed_experts_sharded is False
    assert seq_ctx.rollout_routed_experts.shape == (2, 2, 2)
    torch.testing.assert_close(
        seq_ctx.rollout_routed_experts.long(),
        torch.tensor(routed_experts.astype(np.int64), dtype=torch.long),
    )


def test_sequence_context_pre_sharded_routed_experts_lifecycle():
    sp_mesh = _FakeSPMesh(size=2, rank=0)
    full_experts = torch.arange(4 * 2 * 2, dtype=torch.int64).to(torch.uint16).reshape(4, 2, 2)
    shard_experts = full_experts[:2].clone()

    # copy() preserves flag; overriding rollout_routed_experts resets flag to False.
    sharded_ctx = _make_seq_ctx(4, rollout_routed_experts=shard_experts, sharded=True)
    assert sharded_ctx.copy()._rollout_routed_experts_sharded is True
    assert sharded_ctx.copy(rollout_routed_experts=None)._rollout_routed_experts_sharded is False
    assert sharded_ctx.copy(rollout_routed_experts=full_experts)._rollout_routed_experts_sharded is False

    # SequenceContext(**ctx.data) preserves flag through split(sp_mesh).
    rebuilt_ctx = SequenceContext(**sharded_ctx.data)
    assert rebuilt_ctx._rollout_routed_experts_sharded is True
    with patch("xtuner.v1.data_proto.utils.dist.get_rank", side_effect=lambda group: group.get_local_rank()):
        rebuilt_split = rebuilt_ctx.split(sp_mesh)
    assert rebuilt_split._rollout_routed_experts_sharded is True
    assert rebuilt_split.rollout_routed_experts is shard_experts

    # SequenceContext.cat rejects pre-sharded contexts.
    with pytest.raises(AssertionError):
        SequenceContext.cat([sharded_ctx])

    # split() does not mutate self.rollout_routed_experts in-place.
    unsharded_ctx = _make_seq_ctx(4, rollout_routed_experts=full_experts, sharded=False)
    with patch("xtuner.v1.data_proto.utils.dist.get_rank", side_effect=lambda group: group.get_local_rank()):
        unsharded_split = unsharded_ctx.split(sp_mesh)
    assert unsharded_ctx.rollout_routed_experts is full_experts
    assert unsharded_ctx.rollout_routed_experts.shape == (4, 2, 2)
    assert unsharded_split.rollout_routed_experts.shape == (2, 2, 2)
    assert unsharded_split._rollout_routed_experts_sharded is True

    # Mismatched pre-sharded length raises AssertionError in split().
    bad_sharded_ctx = _make_seq_ctx(4, rollout_routed_experts=full_experts[:3], sharded=True)
    with (
        patch("xtuner.v1.data_proto.utils.dist.get_rank", side_effect=lambda group: group.get_local_rank()),
        pytest.raises(AssertionError, match="Pre-sharded rollout_routed_experts"),
    ):
        bad_sharded_ctx.split(sp_mesh)
