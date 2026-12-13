"""Routed-expert storage dtypes and PackSpec-gated resolution.

Covered behavior:
- test_rollout_routed_experts_use_uint16_storage / fall_back_to_long_above_uint16_capacity: 紧凑存储 dtype
- test_rollout_routed_experts_reject_uint16_overflow: 越界 ID 直接报错
- test_rollout_routed_experts_keep_uint16_through_train_batch: 真实 TrainBatch 拼接保持 uint16
- test_empty_pack_uses_uint16_dummy_routes: 全 padding pack 的 dummy routes 使用紧凑 dtype
- test_rollout_routed_experts_fall_back_to_long_in_train_batch: 超出 uint16 容量时回退 long
- test_pack_spec_resolves_routed_experts_only_when_requested: PackSpec 开关与 offload 标记
"""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import ray
import torch

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.module.decoder_layer.moe_decoder_layer import _prepare_rollout_routed_experts_for_router
from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import (
    PackSpec,
    TrainBatch,
    _as_rollout_routed_experts_tensor,
    _rollout_routed_experts_storage_dtype,
)


@pytest.mark.parametrize("n_routed_experts", [256, 257, 65536])
def test_rollout_routed_experts_use_uint16_storage(n_routed_experts: int):
    assert _rollout_routed_experts_storage_dtype(n_routed_experts) == torch.uint16


def test_rollout_routed_experts_fall_back_to_long_above_uint16_capacity():
    assert _rollout_routed_experts_storage_dtype(65537) == torch.long


@pytest.mark.parametrize("expert_ids", [np.array([-1], dtype=np.int64), np.array([65536], dtype=np.int64)])
def test_rollout_routed_experts_reject_uint16_overflow(expert_ids: np.ndarray):
    with pytest.raises(ValueError, match="cannot be represented as uint16"):
        _as_rollout_routed_experts_tensor(expert_ids, n_routed_experts=65536)


def _language_cfg(*, n_routed_experts: int):
    return SimpleNamespace(
        n_routed_experts=n_routed_experts,
        num_hidden_layers=2,
        num_experts_per_tok=2,
    )


def _state(input_ids: list[int], *, routed_experts: list) -> RolloutState:
    state = RolloutState(message=[], prompt_ids=input_ids[:1], response_ids=input_ids[1:])
    state.set_training_fields(
        input_ids=input_ids,
        labels=[-100] + input_ids[1:],
        logprobs=None,
    )
    state.routed_experts = routed_experts
    return state


def _batch(states: list[RolloutState], *, n_routed_experts: int, pack_max_length: int) -> TrainBatch:
    return TrainBatch(
        states,
        RankPlan(global_indices=tuple(range(len(states))), steps=((tuple(range(len(states))),),)),
        {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": True},
        DistillationTrainerAdapter(None),
        pack_max_length=pack_max_length,
        model_cfg=_language_cfg(n_routed_experts=n_routed_experts),  # type: ignore[arg-type]
        teacher_loss_keys=[],
        distillation_config=None,
    )


def test_rollout_routed_experts_keep_uint16_through_train_batch():
    # 行为:真实 TrainBatch 解析 Ray route ref 并按样本拼接后保持 uint16 紧凑存储,
    # 尾部 padding 段使用同 dtype 的 dummy route。
    route_ref = ray.ObjectRef(bytes(28))
    routes = np.array([[[0, 255], [256, 65535]], [[1, 2], [3, 4]]], dtype=np.uint16)
    batch = _batch([_state([5, 6], routed_experts=[route_ref])], n_routed_experts=65536, pack_max_length=3)

    with patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=routes):
        (pack,) = list(
            batch.iter_packs(
                [(0,)],
                PackSpec(need_visual=False, need_routed_experts=True, device="cpu"),
            )
        )

    routed_experts = pack.seq_ctx.rollout_routed_experts
    assert routed_experts.dtype == torch.uint16
    assert routed_experts.shape == (3, 2, 2)
    torch.testing.assert_close(routed_experts[0].long(), torch.tensor([[1, 2], [3, 4]], dtype=torch.long))


def test_empty_pack_uses_uint16_dummy_routes():
    # 行为:全 padding pack 的 dummy routes 使用与 n_routed_experts 匹配的紧凑 dtype。
    batch = _batch([], n_routed_experts=257, pack_max_length=2)

    (pack,) = list(batch.iter_packs([()], PackSpec(need_visual=False, need_routed_experts=True, device="cpu")))

    routed_experts = pack.seq_ctx.rollout_routed_experts
    assert routed_experts.dtype == torch.uint16
    assert routed_experts.shape == (2, 2, 2)


def test_rollout_routed_experts_fall_back_to_long_in_train_batch():
    # 行为:expert id 超出 uint16 容量时回退 long,且数值原样保留。
    route_ref = ray.ObjectRef(bytes(28))
    routes = np.array([[[0, 0], [0, 0]], [[65536, 0], [1, 2]]], dtype=np.int64)
    batch = _batch([_state([5, 6], routed_experts=[route_ref])], n_routed_experts=65537, pack_max_length=1)

    with patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=routes):
        (pack,) = list(
            batch.iter_packs(
                [(0,)],
                PackSpec(need_visual=False, need_routed_experts=True, device="cpu"),
            )
        )

    routed_experts = pack.seq_ctx.rollout_routed_experts
    assert routed_experts.dtype == torch.long
    assert routed_experts[0, 0, 0].item() == 65536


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


def test_pack_spec_resolves_routed_experts_only_when_requested():
    # 行为：need_routed_experts 决定 PackSpec 物化时是否解析 MoE 路由；offload 标记透传。
    route_ref = ray.ObjectRef(bytes(28))
    batch = _batch([_state([10, 11, 20, 21, 22], routed_experts=[route_ref])], n_routed_experts=8, pack_max_length=6)

    # The sample route array covers the shifted input ids plus the trimmed first row.
    full_routes = np.arange(20, dtype=np.uint16).reshape(5, 2, 2)
    with patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=full_routes):
        (resolved,) = list(
            batch.iter_packs(
                [(0,)],
                PackSpec(
                    need_visual=False,
                    need_routed_experts=True,
                    offload_rollout_routed_experts=True,
                    device="cpu",
                ),
            )
        )
    assert resolved.seq_ctx.rollout_routed_experts.shape == (6, 2, 2)
    assert resolved.seq_ctx.rollout_routed_experts.dtype == torch.uint16
    assert resolved.seq_ctx.rollout_routed_experts[:4, 0, 0].tolist() == [4, 8, 12, 16]
    assert resolved.seq_ctx.offload_rollout_routed_experts

    (dropped,) = list(
        batch.iter_packs(
            [(0,)],
            PackSpec(need_visual=False, need_routed_experts=False, device="cpu"),
        )
    )
    assert dropped.seq_ctx.rollout_routed_experts is None
