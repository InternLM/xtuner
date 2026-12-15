"""Focused tests for bf16 Ray pixel storage and SP rank-0-only ref resolution."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import ray
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.rl.trainer.train_batch import resolve_mm_inputs, resolve_pack_refs
from xtuner.v1.rl.utils.ray_utils import put_to_ray


def _fake_ref(tag: int) -> ray.ObjectRef:
    return ray.ObjectRef(tag.to_bytes(28, "little"))


def _make_seq_ctx(seq_len: int, *, pixel_values=None, pixel_values_videos=None, rollout_routed_experts=None):
    input_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
    ctx = SequenceContext.from_input_ids((input_ids,), device="cpu")
    ctx.pixel_values = pixel_values
    ctx.pixel_values_videos = pixel_values_videos
    if rollout_routed_experts is not None:
        ctx.set_rollout_routed_experts(rollout_routed_experts)
    return ctx


def test_put_to_ray_stores_float32_pixels_as_bfloat16_and_preserves_other_dtypes(monkeypatch) -> None:
    store: dict[ray.ObjectRef, object] = {}

    def fake_put(value):
        ref = ray.ObjectRef.from_random()
        store[ref] = value
        return ref

    monkeypatch.setattr(ray, "put", fake_put)

    # Read-only float32 numpy array + non-contiguous float32 torch tensor -> contiguous CPU bfloat16.
    img_np = np.linspace(-3.5, 4.25, 12, dtype=np.float32).reshape(4, 3)
    img_np.setflags(write=False)
    vid_t = torch.linspace(-1.0, 2.0, 24, dtype=torch.float32).reshape(3, 8).t()
    assert not vid_t.is_contiguous()

    state = RolloutState(
        message=[],
        mm_info={
            "pixel_values": img_np,
            "pixel_values_videos": vid_t,
            "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
        },
    )
    put_to_ray(state)
    img_ref = state.mm_info["pixel_values"]
    vid_ref = state.mm_info["pixel_values_videos"]
    assert isinstance(img_ref, ray.ObjectRef) and isinstance(vid_ref, ray.ObjectRef)
    # Second call must be a no-op for already-put ObjectRefs.
    put_to_ray(state)
    assert len(store) == 2

    stored_img = store[img_ref]
    stored_vid = store[vid_ref]
    assert isinstance(stored_img, torch.Tensor) and stored_img.dtype == torch.bfloat16 and stored_img.is_contiguous()
    assert isinstance(stored_vid, torch.Tensor) and stored_vid.dtype == torch.bfloat16 and stored_vid.is_contiguous()
    assert stored_img.device.type == "cpu" and stored_vid.device.type == "cpu"
    torch.testing.assert_close(stored_img, torch.from_numpy(img_np.copy()).to(torch.bfloat16))
    torch.testing.assert_close(stored_vid, vid_t.to(torch.bfloat16))

    # Non-float32 payloads (fp16 / bf16 / uint8) are stored untouched.
    fp16_t = torch.ones((2, 3), dtype=torch.float16)
    u8_np = np.ones((2, 3), dtype=np.uint8)
    other_state = RolloutState(message=[], mm_info={"pixel_values": fp16_t, "pixel_values_videos": u8_np})
    put_to_ray(other_state)
    assert store[other_state.mm_info["pixel_values"]] is fp16_t
    assert store[other_state.mm_info["pixel_values_videos"]] is u8_np

    # Opt-out via pixel_dtype=None preserves float32.
    fp32_t = torch.ones((2, 3), dtype=torch.float32)
    optout_state = RolloutState(message=[], mm_info={"pixel_values": fp32_t})
    put_to_ray(optout_state, pixel_dtype=None)
    assert store[optout_state.mm_info["pixel_values"]] is fp32_t


def _sp_resolve_worker(rank: int, world_size: int, store_file: str) -> None:
    dist.init_process_group(backend="gloo", init_method=f"file://{store_file}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "sp"))
        dp_rank = mesh["dp"].get_local_rank()
        sp_mesh = mesh["sp"]
        sp_rank = sp_mesh.get_local_rank()

        # 1) resolve_mm_inputs: distinct per-DP payloads exercise DP=1 (non-zero global src_rank=2).
        img_a = torch.arange(dp_rank * 100, dp_rank * 100 + 7 * 5, dtype=torch.float32).reshape(7, 5).to(torch.bfloat16)
        img_b = (
            torch.arange(dp_rank * 100 + 50, dp_rank * 100 + 50 + 10 * 5, dtype=torch.float32)
            .reshape(10, 5)
            .to(torch.bfloat16)
        )
        vid_a = torch.arange(dp_rank * 200, dp_rank * 200 + 9 * 4, dtype=torch.float32).reshape(9, 4).to(torch.bfloat16)
        ref_img_a, ref_img_b, ref_vid_a = (
            _fake_ref(dp_rank * 10 + 1),
            _fake_ref(dp_rank * 10 + 2),
            _fake_ref(dp_rank * 10 + 3),
        )
        local_store: dict[ray.ObjectRef, object] = {ref_img_a: img_a, ref_img_b: img_b, ref_vid_a: vid_a}

        ray_get_calls = 0

        def fake_ray_get(refs):
            nonlocal ray_get_calls
            assert sp_rank == 0, f"sp_rank={sp_rank} must not call ray.get"
            ray_get_calls += 1
            return [local_store[r] for r in refs]

        ctx_mm = _make_seq_ctx(4, pixel_values=[ref_img_a, ref_img_b], pixel_values_videos=[ref_vid_a])
        with patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=fake_ray_get):
            resolve_mm_inputs(ctx_mm, sp_mesh=sp_mesh)

        assert ray_get_calls == (2 if sp_rank == 0 else 0)
        expected_img = torch.cat([img_a, img_b], dim=0)
        assert isinstance(ctx_mm.pixel_values, torch.Tensor)
        assert ctx_mm.pixel_values.device.type == "cpu" and ctx_mm.pixel_values.dtype == torch.bfloat16
        assert ctx_mm.pixel_values.equal(expected_img)
        assert isinstance(ctx_mm.pixel_values_videos, torch.Tensor)
        assert ctx_mm.pixel_values_videos.device.type == "cpu" and ctx_mm.pixel_values_videos.dtype == torch.bfloat16
        assert ctx_mm.pixel_values_videos.equal(vid_a)

        # 2) resolve_pack_refs (uint16): high-bit expert IDs (>= 32768), multi-turn drop, padding, tail zero-pad.
        r0 = np.array(
            [
                [[0 + dp_rank, 32768], [40000, 65535]],
                [[10 + dp_rank, 32769], [50000, 65534]],
            ],
            dtype=np.uint16,
        )
        mt_c0 = np.array(
            [
                [[99, 99], [99, 99]],  # dropped duplicate leading row
                [[100 + dp_rank, 33000], [41000, 60000]],
                [[101 + dp_rank, 33001], [41001, 60001]],
            ],
            dtype=np.uint16,
        )
        mt_c1 = np.array([[[102 + dp_rank, 33002], [41002, 60002]]], dtype=np.uint16)
        pix = torch.full((6, 4), float(dp_rank + 1), dtype=torch.bfloat16)

        ref_r0 = _fake_ref(dp_rank * 100 + 1)
        ref_mt0 = _fake_ref(dp_rank * 100 + 2)
        ref_mt1 = _fake_ref(dp_rank * 100 + 3)
        ref_pix = _fake_ref(dp_rank * 100 + 4)
        local_store.update({ref_r0: r0, ref_mt0: mt_c0, ref_mt1: mt_c1, ref_pix: pix})

        # Entries: r0 (2) + [mt_c0, mt_c1] (3) + padding (2) = 7 tokens -> shard_size = 4, tail slot 7 zero-padded.
        ctx_u16 = _make_seq_ctx(
            7,
            pixel_values=[ref_pix],
            rollout_routed_experts=[ref_r0, [ref_mt0, ref_mt1], torch.empty(2)],
        )
        cfg_u16 = SimpleNamespace(n_routed_experts=65536, num_hidden_layers=2, num_experts_per_tok=2)
        with patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=fake_ray_get):
            resolve_pack_refs(ctx_u16, model_cfg=cfg_u16, pack_max_length=7, sp_mesh=sp_mesh)

        assert ray_get_calls == (4 if sp_rank == 0 else 0)
        assert ctx_u16.pixel_values.equal(pix)
        assert ctx_u16._rollout_routed_experts_sp_meta == (2, sp_rank)
        assert ctx_u16.rollout_routed_experts.dtype == torch.uint16
        assert ctx_u16.rollout_routed_experts.device.type == "cpu"
        assert ctx_u16.rollout_routed_experts.shape == (4, 2, 2)

        expected_real = torch.from_numpy(np.concatenate([r0, mt_c0[1:], mt_c1], axis=0))
        if sp_rank == 0:
            assert ctx_u16.rollout_routed_experts.equal(expected_real[:4])
        else:
            assert ctx_u16.rollout_routed_experts[0].equal(expected_real[4])
            assert (ctx_u16.rollout_routed_experts[1:3].long() < 65536).all()
            assert (ctx_u16.rollout_routed_experts[3].long() == 0).all()

        split_ctx = ctx_u16.split(sequence_parallel_mesh=sp_mesh)
        assert split_ctx.rollout_routed_experts is ctx_u16.rollout_routed_experts

        # 3) resolve_pack_refs (torch.long fallback when n_routed_experts > 65536).
        r_long = np.array([[[65536 + dp_rank, 1], [2, 3]], [[70000 + dp_rank, 4], [5, 6]]], dtype=np.int64)
        ref_long = _fake_ref(dp_rank * 100 + 5)
        local_store[ref_long] = r_long
        ctx_long = _make_seq_ctx(2, rollout_routed_experts=[ref_long])
        cfg_long = SimpleNamespace(n_routed_experts=70010, num_hidden_layers=2, num_experts_per_tok=2)
        with patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=fake_ray_get):
            resolve_pack_refs(ctx_long, model_cfg=cfg_long, pack_max_length=2, sp_mesh=sp_mesh)

        assert ray_get_calls == (5 if sp_rank == 0 else 0)
        assert ctx_long.rollout_routed_experts.dtype == torch.long
        assert ctx_long.rollout_routed_experts.shape == (1, 2, 2)
        assert ctx_long.rollout_routed_experts.equal(torch.from_numpy(r_long[sp_rank : sp_rank + 1]))
    finally:
        dist.destroy_process_group()


def test_sp_rank0_only_resolve_mm_inputs_and_routed_experts(tmp_path: Path) -> None:
    store_file = str(tmp_path / "sp_resolve_dist_store")
    mp.spawn(_sp_resolve_worker, args=(4, store_file), nprocs=4, join=True)
