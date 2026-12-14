from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import ray
import torch

from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.module.decoder_layer.moe_decoder_layer import _prepare_rollout_routed_experts_for_router
from xtuner.v1.rl.trainer.critic_worker import CriticWorker
from xtuner.v1.rl.trainer.train_batch import (
    _rollout_routed_experts_storage_dtype,
    resolve_pack_refs,
)


@pytest.mark.parametrize("n_routed_experts", [256, 257, 65536])
def test_rollout_routed_experts_use_uint16_storage(n_routed_experts: int):
    assert _rollout_routed_experts_storage_dtype(n_routed_experts) == torch.uint16


def test_rollout_routed_experts_fall_back_to_long_above_uint16_capacity():
    assert _rollout_routed_experts_storage_dtype(65537) == torch.long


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


def _make_seq_ctx(
    seq_len: int,
    rollout_routed_experts=None,
    *,
    sp_meta: tuple[int, int] | None = None,
) -> SequenceContext:
    input_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    ctx = SequenceContext.from_input_ids((input_ids,), device="cpu")
    ctx.set_rollout_routed_experts(rollout_routed_experts, sp_meta=sp_meta)
    return ctx


@pytest.mark.parametrize("bad_value", [-1, 65536])
@pytest.mark.parametrize("sp_mesh", [None, _FakeSPMesh(size=2, rank=0)])
def test_rollout_routed_experts_reject_uint16_overflow(bad_value: int, sp_mesh: _FakeSPMesh | None):
    # Put bad_value at token 1 (outside rank 0's shard [0, 1)) to verify rank-consistent validation.
    routed_experts = np.array([[[0, 1], [2, 3]], [[bad_value, 1], [2, 3]]], dtype=np.int64)
    seq_ctx = _make_seq_ctx(2, rollout_routed_experts=[_fake_ref(1)])
    with (
        patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=[routed_experts]),
        pytest.raises(ValueError, match="cannot be represented as uint16"),
    ):
        resolve_pack_refs(seq_ctx, model_cfg=_language_cfg(n_routed_experts=65536), pack_max_length=2, sp_mesh=sp_mesh)


def _language_cfg(*, n_routed_experts: int):
    return SimpleNamespace(
        n_routed_experts=n_routed_experts,
        num_hidden_layers=2,
        num_experts_per_tok=2,
    )


@pytest.mark.parametrize("sp_mesh", [None, _FakeSPMesh(size=1, rank=0)])
def test_training_worker_keeps_ray_routes_and_padding_in_uint16(sp_mesh: _FakeSPMesh | None):
    route_ref = ray.ObjectRef(bytes(28))
    routed_experts = np.array([[[0, 255], [256, 65535]]], dtype=np.uint16)
    padding_marker = torch.empty(1)
    seq_ctx = _make_seq_ctx(2, rollout_routed_experts=[route_ref, padding_marker])

    with patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=[routed_experts]):
        resolve_pack_refs(seq_ctx, model_cfg=_language_cfg(n_routed_experts=65536), pack_max_length=2, sp_mesh=sp_mesh)

    assert seq_ctx._rollout_routed_experts_sp_meta is None
    assert seq_ctx.rollout_routed_experts.dtype == torch.uint16
    torch.testing.assert_close(
        seq_ctx.rollout_routed_experts[0].long(),
        torch.tensor([[0, 255], [256, 65535]], dtype=torch.long),
    )


@pytest.mark.parametrize("sp_size", [1, 4])
def test_training_worker_uses_uint16_for_full_padding_batch(sp_size: int):
    pack_max_length, n_routed_experts = 5, 257
    shard_size = (pack_max_length + sp_size - 1) // sp_size
    for rank in range(sp_size):
        seq_ctx = _make_seq_ctx(pack_max_length, rollout_routed_experts=torch.empty(0))
        sp_mesh = _FakeSPMesh(size=sp_size, rank=rank) if sp_size > 1 else None
        resolve_pack_refs(
            seq_ctx,
            model_cfg=_language_cfg(n_routed_experts=n_routed_experts),
            pack_max_length=pack_max_length,
            sp_mesh=sp_mesh,
        )
        assert seq_ctx._rollout_routed_experts_sp_meta == ((sp_size, rank) if sp_size > 1 else None)
        assert seq_ctx.rollout_routed_experts.dtype == torch.uint16
        assert seq_ctx.rollout_routed_experts.shape == (shard_size, 2, 2)
        valid = max(0, min(shard_size, pack_max_length - rank * shard_size))
        rows = seq_ctx.rollout_routed_experts.long()
        assert (rows[:valid] >= 0).all() and (rows[:valid] < n_routed_experts).all()
        assert (rows[valid:] == 0).all()


def test_training_worker_preserves_long_fallback():
    route_ref = ray.ObjectRef(bytes(28))
    routed_experts = np.array([[[65536, 0], [1, 2]]], dtype=np.int64)
    seq_ctx = _make_seq_ctx(1, rollout_routed_experts=[route_ref])

    with patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=[routed_experts]):
        resolve_pack_refs(seq_ctx, model_cfg=_language_cfg(n_routed_experts=65537), pack_max_length=1)

    assert seq_ctx.rollout_routed_experts.dtype == torch.long
    assert seq_ctx.rollout_routed_experts[0, 0, 0].item() == 65536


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
    # total_len=7: single ref (2 read-only uint16) + multi-turn (1 dropped + 3 int64) + pad (2).
    # sp_size=4 tests partial tail zero-pad; sp_size=5 also tests shard_start >= total_len.
    total_len, n_routed_experts = 7, 64
    refs = [_fake_ref(1), _fake_ref(2), _fake_ref(3)]
    single_arr = np.arange(1, 9, dtype=np.uint16).reshape(2, 2, 2)
    single_arr.setflags(write=False)
    ref_map = {
        refs[0]: single_arr,
        refs[1]: np.full((1, 2, 2), 60, dtype=np.uint16),
        refs[2]: np.arange(10, 22, dtype=np.int64).reshape(3, 2, 2),
    }
    raw_entries = [refs[0], [refs[1], refs[2]], torch.zeros((2, 1, 1), dtype=torch.long)]
    model_cfg = _language_cfg(n_routed_experts=n_routed_experts)
    shard_size = (total_len + sp_size - 1) // sp_size

    with (
        patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=lambda rs: [ref_map[r] for r in rs]),
        patch("xtuner.v1.data_proto.utils.dist.get_rank", side_effect=lambda group: group.get_local_rank()),
    ):
        unsharded_ctx = _make_seq_ctx(total_len, rollout_routed_experts=list(raw_entries))
        resolve_pack_refs(unsharded_ctx, model_cfg=model_cfg, pack_max_length=total_len, sp_mesh=None)
        assert unsharded_ctx._rollout_routed_experts_sp_meta is None
        assert unsharded_ctx.rollout_routed_experts.shape == (total_len, 2, 2)

        for rank in range(sp_size):
            sp_mesh = _FakeSPMesh(size=sp_size, rank=rank)
            sharded_ctx = _make_seq_ctx(total_len, rollout_routed_experts=list(raw_entries))
            resolve_pack_refs(sharded_ctx, model_cfg=model_cfg, pack_max_length=total_len, sp_mesh=sp_mesh)
            assert sharded_ctx._rollout_routed_experts_sp_meta == (sp_size, rank)
            assert sharded_ctx.rollout_routed_experts.dtype == torch.uint16
            assert sharded_ctx.rollout_routed_experts.shape == (shard_size, 2, 2)

            ref_split = unsharded_ctx.copy().split(sp_mesh)
            pre_split = sharded_ctx.copy().to("cpu").split(sp_mesh)
            assert pre_split._rollout_routed_experts_sp_meta == (sp_size, rank)
            assert pre_split.rollout_routed_experts is sharded_ctx.rollout_routed_experts

            start = rank * shard_size
            actual = pre_split.rollout_routed_experts.long()
            expected = ref_split.rollout_routed_experts.long()
            n_real = max(0, min(shard_size, 5 - start))
            n_valid = max(0, min(shard_size, total_len - start))
            torch.testing.assert_close(actual[:n_real], expected[:n_real])
            assert (actual[n_real:n_valid] >= 0).all() and (actual[n_real:n_valid] < n_routed_experts).all()
            assert (actual[n_valid:] == 0).all()


def test_sequence_context_pre_sharded_routed_experts_lifecycle():
    sp_mesh = _FakeSPMesh(size=2, rank=0)
    full_experts = torch.arange(16, dtype=torch.int64).to(torch.uint16).reshape(4, 2, 2)
    shard_experts = full_experts[:2].clone()
    sharded_ctx = _make_seq_ctx(4, rollout_routed_experts=shard_experts, sp_meta=(2, 0))

    # copy() preserves sp_meta; overriding rollout_routed_experts resets sp_meta to None.
    assert sharded_ctx.copy()._rollout_routed_experts_sp_meta == (2, 0)
    assert sharded_ctx.copy(rollout_routed_experts=None)._rollout_routed_experts_sp_meta is None
    assert sharded_ctx.copy(rollout_routed_experts=full_experts)._rollout_routed_experts_sp_meta is None
    with pytest.raises(AssertionError):
        SequenceContext.cat([sharded_ctx])
    with pytest.raises(AssertionError, match="requires a matching sequence_parallel_mesh"):
        sharded_ctx.copy().split(None)

    with patch("xtuner.v1.data_proto.utils.dist.get_rank", side_effect=lambda group: group.get_local_rank()):
        # SequenceContext(**ctx.data) preserves sp_meta through split(sp_mesh).
        rebuilt_ctx = SequenceContext(**sharded_ctx.data)
        assert rebuilt_ctx._rollout_routed_experts_sp_meta == (2, 0)
        rebuilt_split = rebuilt_ctx.split(sp_mesh)
        assert rebuilt_split._rollout_routed_experts_sp_meta == (2, 0)
        assert rebuilt_split.rollout_routed_experts is shard_experts

        # Mismatched sp_rank or sp_size raises AssertionError instead of silently mis-routing.
        with pytest.raises(AssertionError, match="SP meta"):
            sharded_ctx.copy().split(_FakeSPMesh(size=2, rank=1))
        with pytest.raises(AssertionError, match="SP meta"):
            sharded_ctx.copy().split(_FakeSPMesh(size=4, rank=0))

        # split() does not mutate self.rollout_routed_experts in-place; sp_size=1 leaves sp_meta=None.
        unsharded_ctx = _make_seq_ctx(4, rollout_routed_experts=full_experts)
        assert unsharded_ctx.copy().split(_FakeSPMesh(size=1, rank=0))._rollout_routed_experts_sp_meta is None
        unsharded_split = unsharded_ctx.split(sp_mesh)
        assert unsharded_ctx.rollout_routed_experts is full_experts
        assert unsharded_split.rollout_routed_experts.shape == (2, 2, 2)
        assert unsharded_split._rollout_routed_experts_sp_meta == (2, 0)

        # Mismatched pre-sharded length raises AssertionError in split().
        bad_ctx = _make_seq_ctx(4, rollout_routed_experts=full_experts[:3], sp_meta=(2, 0))
        with pytest.raises(AssertionError, match="Pre-sharded rollout_routed_experts"):
            bad_ctx.split(sp_mesh)

    # Dense resolve_pack_refs and CriticWorker._resolve_refs clear both experts and sp_meta.
    dense_ctx = _make_seq_ctx(4, rollout_routed_experts=shard_experts, sp_meta=(2, 0))
    resolve_pack_refs(dense_ctx, model_cfg=_language_cfg(n_routed_experts=0), pack_max_length=4, sp_mesh=sp_mesh)
    assert dense_ctx.rollout_routed_experts is None
    assert dense_ctx._rollout_routed_experts_sp_meta is None
    assert dense_ctx.split(None) is dense_ctx

    critic = CriticWorker.__new__(CriticWorker)
    critic_ctx = _make_seq_ctx(4, rollout_routed_experts=shard_experts, sp_meta=(2, 0))
    critic._resolve_refs(critic_ctx)
    assert critic_ctx.rollout_routed_experts is None
    assert critic_ctx._rollout_routed_experts_sp_meta is None
