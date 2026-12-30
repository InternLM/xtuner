"""SP rank-0-only routed-expert resolution and tree-pack broadcast over Gloo."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import ray
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.ops.tree_packing import pack_samples_to_tree
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch


def _fake_ref(tag: int) -> ray.ObjectRef:
    return ray.ObjectRef(tag.to_bytes(28, "little"))


def _state(tokens: list[int], response: list[int], route_ref: ray.ObjectRef) -> RolloutState:
    labels = [-100] * (len(tokens) - len(response)) + response
    state = RolloutState(message=[], prompt_ids=tokens[: len(tokens) - len(response)], response_ids=response)
    state.set_training_fields(input_ids=tokens, labels=labels, logprobs=[0.0] * len(tokens))
    state.routed_experts = route_ref
    return state


def _sp_tree_broadcast_worker(rank: int, world_size: int, store_file: str) -> None:
    dist.init_process_group("gloo", init_method=f"file://{store_file}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "sp"))
        dp_rank, sp_mesh = mesh["dp"].get_local_rank(), mesh["sp"]
        sp_rank = sp_mesh.get_local_rank()
        prompt = list(range(3, 63))
        responses = (list(range(100, 110)), list(range(200, 210)))
        rng = np.random.default_rng(100 + dp_rank)
        prompt_raw = rng.integers(0, 8, size=(len(prompt), 2, 2), dtype=np.uint16)
        local_store: dict[ray.ObjectRef, np.ndarray] = {}
        states = []
        aligned_routes = []
        for index, response in enumerate(responses):
            tokens = prompt + response
            raw = rng.integers(0, 8, size=(len(tokens) - 1, 2, 2), dtype=np.uint16)
            raw[: len(prompt)] = prompt_raw
            ref = _fake_ref(dp_rank * 10 + index + 1)
            local_store[ref] = raw
            aligned_routes.append(raw)
            states.append(_state(tokens, response, ref))

        r3_calls: list[list[ray.ObjectRef]] = []

        def fake_ray_get(refs):
            if any(ref in local_store for ref in refs):
                assert sp_rank == 0, f"sp_rank={sp_rank} must not ray.get rollout routed experts"
                r3_calls.append(list(refs))
            return [local_store[ref] for ref in refs]

        attrs = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": [],
            "has_routed_experts": True,
            "tree_packing": True,
        }
        batch = TrainBatch(
            states,
            RankPlan(global_indices=(0, 1), steps=(((0, 1),),)),
            attrs,
            DistillationTrainerAdapter(None),
            pack_max_length=128,
            model_cfg=SimpleNamespace(n_routed_experts=8, num_hidden_layers=2, num_experts_per_tok=2),
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1, 0.2])
        spec = PackSpec(
            need_visual=False,
            need_routed_experts=True,
            sp_mesh=sp_mesh,
            device="cpu",
            dynamic_tree_pad_align=128,
        )
        with patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=fake_ray_get):
            (pack,) = list(batch.iter_packs([(0, 1)], spec))
        assert len(r3_calls) == (1 if sp_rank == 0 else 0), (sp_rank, len(r3_calls))
        ctx = pack.seq_ctx
        assert ctx.tree_meta is not None
        assert ctx.input_ids.shape == (1, 64)
        r3 = ctx.rollout_routed_experts
        assert r3 is not None and r3.shape == (64, 2, 2) and r3.dtype == torch.uint16

        # Reconstruct the full pack shards across the SP group and compare with a direct tree pack.
        wire = r3.contiguous().reshape(-1).view(torch.uint8)
        gathered = [torch.empty_like(wire) for _ in range(2)]
        dist.all_gather(gathered, wire, group=sp_mesh.get_group())
        full_r3 = torch.cat(gathered, dim=0).view(torch.uint16).reshape(128, 2, 2)
        tokens_a = prompt + responses[0]
        tokens_b = prompt + responses[1]
        full_tokens = [torch.tensor(tokens_a, dtype=torch.int64), torch.tensor(tokens_b, dtype=torch.int64)]
        full_labels = [
            torch.tensor([-100] + states[0].labels[1:], dtype=torch.int64),
            torch.tensor([-100] + states[1].labels[1:], dtype=torch.int64),
        ]
        direct = pack_samples_to_tree(
            full_tokens,
            full_labels,
            128,
            advantages_list=[0.1, 0.2],
            routed_experts_list=[torch.from_numpy(raw) for raw in aligned_routes],
            loss_reduction="token",
        )
        assert ctx.tree_meta.num_real_tokens == direct.num_real_tokens
        real = full_r3[: direct.num_real_tokens].long()
        assert torch.equal(real, direct.routed_experts[: direct.num_real_tokens].long())

        # Linear pack under SP resolves routes once on rank 0 and broadcasts the real rows.
        linear_state = _state(prompt + responses[0], responses[0], _fake_ref(1000 + dp_rank))
        linear_raw = aligned_routes[0]
        local_store[linear_state.routed_experts] = linear_raw
        linear_batch = TrainBatch(
            [linear_state],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": [],
                "has_routed_experts": True,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=128,
            model_cfg=SimpleNamespace(n_routed_experts=8, num_hidden_layers=2, num_experts_per_tok=2),
            teacher_loss_keys=[],
            distillation_config=None,
        )
        linear_batch.set_advantages([0.1])
        linear_spec = PackSpec(need_visual=False, need_routed_experts=True, sp_mesh=sp_mesh, device="cpu")
        r3_calls.clear()
        with patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=fake_ray_get):
            (linear_pack,) = list(linear_batch.iter_packs([(0,)], linear_spec))
        assert len(r3_calls) == (1 if sp_rank == 0 else 0)
        linear_r3 = linear_pack.seq_ctx.rollout_routed_experts
        assert linear_r3.shape == (64, 2, 2) and linear_r3.dtype == torch.uint16
        real_start = sp_rank * 64
        real_end = min(real_start + 64, len(linear_raw))
        if real_start < real_end:
            expected_real = torch.from_numpy(linear_raw[real_start:real_end])
            assert torch.equal(linear_r3[: real_end - real_start], expected_real)
    finally:
        dist.destroy_process_group()


def test_sp_tree_pack_broadcast_rank0_only_routed_experts(tmp_path):
    mp.spawn(
        _sp_tree_broadcast_worker,
        args=(4, str(tmp_path / "sp_tree_broadcast_store")),
        nprocs=4,
        join=True,
    )


def _sp_mm_tree_broadcast_worker(rank: int, world_size: int, store_file: str) -> None:
    from xtuner.v1.rl.trainer.train_batch import _SliceObjectRef

    dist.init_process_group("gloo", init_method=f"file://{store_file}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "sp"))
        dp_rank, sp_mesh = mesh["dp"].get_local_rank(), mesh["sp"]
        sp_rank = sp_mesh.get_local_rank()
        IMG, VID = 55, 56
        model_cfg = SimpleNamespace(
            image_token_id=IMG,
            video_token_id=VID,
            vision_config=SimpleNamespace(spatial_merge_size=2),
            n_routed_experts=8,
            num_hidden_layers=2,
            num_experts_per_tok=2,
        )
        prompt = [1, IMG, IMG, IMG, IMG, 2, IMG, IMG, IMG, IMG, 3]
        responses = ([20, 21], [30, 31])
        pixel_ref = _fake_ref(dp_rank * 100 + 1)
        r3_refs = [_fake_ref(dp_rank * 100 + 2), _fake_ref(dp_rank * 100 + 3)]
        pixel_data = torch.arange(32 * 3, dtype=torch.float32).reshape(32, 3)
        rng = np.random.default_rng(200 + dp_rank)
        prompt_routes = rng.integers(0, 8, size=(10, 2, 2), dtype=np.uint16)
        route_a = np.concatenate([prompt_routes, rng.integers(0, 8, size=(2, 2, 2), dtype=np.uint16)], axis=0)
        route_b = np.concatenate([prompt_routes.copy(), rng.integers(0, 8, size=(2, 2, 2), dtype=np.uint16)], axis=0)
        route_b[4] = (route_b[4] + 1) % 8  # mid-image R3 divergence inside span [1, 5)

        local_store: dict[ray.ObjectRef, object] = {
            pixel_ref: pixel_data,
            r3_refs[0]: route_a,
            r3_refs[1]: route_b,
        }
        mm_refs = {pixel_ref}
        r3_set = set(r3_refs)
        mm_calls: list[list[ray.ObjectRef]] = []
        r3_calls: list[list[ray.ObjectRef]] = []

        def fake_ray_get(refs):
            if any(ref in mm_refs for ref in refs):
                assert sp_rank == 0, f"sp_rank={sp_rank} must not ray.get pixel refs"
                mm_calls.append(list(refs))
            if any(ref in r3_set for ref in refs):
                assert sp_rank == 0, f"sp_rank={sp_rank} must not ray.get routed_experts refs"
                r3_calls.append(list(refs))
            return [local_store[ref] for ref in refs]

        mm_info = {
            "pixel_values": pixel_ref,
            "image_grid_thw": np.array([[1, 4, 4], [1, 4, 4]], dtype=np.int64),
            "num_img_tokens": [16, 16],
            "mm_token_type_ids": np.array([[0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0]], dtype=np.int64),
        }
        states = []
        for index, response in enumerate(responses):
            tokens = prompt + response
            labels = [-100] * len(prompt) + response
            state = RolloutState(message=[], prompt_ids=prompt, response_ids=response, mm_info=mm_info)
            state.set_training_fields(input_ids=tokens, labels=labels, logprobs=[0.0] * len(tokens))
            state.routed_experts = r3_refs[index]
            states.append(state)

        attrs = {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": [],
            "has_routed_experts": True,
            "tree_packing": True,
        }
        batch = TrainBatch(
            states,
            RankPlan(global_indices=(0, 1), steps=(((0, 1),),)),
            attrs,
            DistillationTrainerAdapter(None),
            pack_max_length=23,
            model_cfg=model_cfg,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([0.1, 0.2])
        spec = PackSpec(need_visual=True, need_routed_experts=True, sp_mesh=sp_mesh, device="cpu")
        with patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=fake_ray_get):
            (pack,) = list(batch.iter_packs([(0, 1)], spec))

        assert len(mm_calls) == (1 if sp_rank == 0 else 0), (sp_rank, mm_calls)
        assert len(r3_calls) == (1 if sp_rank == 0 else 0), (sp_rank, r3_calls)
        if sp_rank == 0:
            assert len(mm_calls[0]) == 1 and mm_calls[0][0] == pixel_ref
            assert len(r3_calls[0]) == 2

        ctx = pack.seq_ctx
        assert ctx.tree_meta is not None and ctx.tree_meta.num_real_tokens == 23
        assert ctx.pixel_values is not None and isinstance(ctx.pixel_values, torch.Tensor)
        assert ctx.pixel_values.shape == (32, 3)
        assert torch.equal(ctx.pixel_values, pixel_data)
        assert ctx.image_grid_thw is not None and ctx.image_grid_thw.tolist() == [[1, 4, 4], [1, 4, 4]]
        assert ctx.visual_feature_indices is not None
        assert ctx.visual_feature_indices.tolist() == list(range(8)) * 2
        assert int((ctx.mm_token_type_ids == 1).sum().item()) == 8
        assert all(not isinstance(value, (ray.ObjectRef, _SliceObjectRef)) for value in vars(ctx).values())
        r3 = ctx.rollout_routed_experts
        assert r3 is not None and r3.dtype == torch.uint16 and r3.shape == (12, 2, 2)

        # Reconstruct global rows across the SP group and compare with direct tree materialization.
        wire = r3.contiguous().reshape(-1).view(torch.uint8)
        gathered = [torch.empty_like(wire) for _ in range(2)]
        dist.all_gather(gathered, wire, group=sp_mesh.get_group())
        full_r3 = torch.cat(gathered, dim=0).view(torch.uint16).reshape(24, 2, 2)
        tokens_a = prompt + list(responses[0])
        tokens_b = prompt + list(responses[1])
        direct = pack_samples_to_tree(
            [torch.tensor(tokens_a), torch.tensor(tokens_b)],
            [
                torch.tensor([-100] * len(prompt) + list(responses[0])),
                torch.tensor([-100] * len(prompt) + list(responses[1])),
            ],
            23,
            advantages_list=[0.1, 0.2],
            routed_experts_list=[torch.from_numpy(route_a), torch.from_numpy(route_b)],
            image_spans_list=[[(1, 5, "img0"), (6, 10, "img1")], [(1, 5, "img0"), (6, 10, "img1")]],
            mm_token_type_ids_list=[
                torch.tensor([[0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0]]),
                torch.tensor([[0, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0]]),
            ],
            loss_reduction="token",
        )
        assert direct.tree_meta.num_real_tokens == 23
        assert len(direct.surviving_images) == 4
        assert torch.equal(full_r3[:23].long(), direct.routed_experts[:23].long())
    finally:
        dist.destroy_process_group()


def test_sp_mm_tree_pack_visual_feature_indices_slice_refs_and_uint16_routes(tmp_path):
    mp.spawn(
        _sp_mm_tree_broadcast_worker,
        args=(4, str(tmp_path / "sp_mm_tree_broadcast_store")),
        nprocs=4,
        join=True,
    )
