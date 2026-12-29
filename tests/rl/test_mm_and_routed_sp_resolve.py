"""多模态像素运输精度配置与 SP rank-0-only 解析公开行为测试。

- TestMediaDtypeRayStorage
  - test_put_to_ray_casts_floating_pixels_to_media_dtype
  - test_sampler_config_controls_ray_media_dtype
  - test_trial_agent_loop_media_dtype_flows_into_trace_storage
- TestSPRank0ResolveMMInputs
  - test_unsupported_backend_falls_back_to_local_ray_get
  - test_supported_backends_use_sp_broadcast
  - test_sp_rank0_only_resolve_mm_inputs
"""

import base64
import io
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import ray
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from mini_agent import SequenceLimits
from PIL import Image
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import (
    TrialAgentLoopConfig,
    materialize_training_segments,
)
from xtuner.v1.rl.agent_loop_manager.sampler import Sampler, SamplerConfig
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch, resolve_mm_inputs
from xtuner.v1.rl.utils.ray_utils import put_to_ray


def _fake_ref(tag: int) -> ray.ObjectRef:
    return ray.ObjectRef(tag.to_bytes(28, "little"))


def _install_fake_ray_put(monkeypatch) -> dict[ray.ObjectRef, object]:
    store: dict[ray.ObjectRef, object] = {}

    def fake_put(value):
        ref = ray.ObjectRef.from_random()
        store[ref] = value
        return ref

    monkeypatch.setattr(ray, "put", fake_put)
    # Exercise the no-Ray trace storage fallback deterministically.
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    return store


def _make_seq_ctx(seq_len: int, *, pixel_values=None, pixel_values_videos=None):
    ctx = SequenceContext.from_input_ids((torch.arange(seq_len, dtype=torch.long).unsqueeze(0),), device="cpu")
    ctx.pixel_values = pixel_values
    ctx.pixel_values_videos = pixel_values_videos
    return ctx


def _tiny_png_data_uri() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color=(120, 60, 200)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class _StubImageProcessor:
    merge_size = 2

    def __call__(self, images, return_tensors="pt"):
        del images, return_tensors
        return {
            "pixel_values": torch.linspace(-1.0, 1.0, 4 * 6, dtype=torch.float32).reshape(4, 6),
            "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.int64),
        }


class _StubProcessor:
    image_token_id = 99
    video_token_id = 98
    vision_start_token_id = None

    def __init__(self) -> None:
        self.image_processor = _StubImageProcessor()

    def create_mm_token_type_ids(self) -> None:
        pass


class _DummyTrialConfig(TrialConfig):
    def build(self, ctx):
        raise NotImplementedError


class TestMediaDtypeRayStorage:
    """覆盖 RL 路径 media_dtype 配置解析与 Ray 存储转换行为。"""

    def test_put_to_ray_casts_floating_pixels_to_media_dtype(self, monkeypatch) -> None:
        # 验证 put_to_ray 按 media_dtype 统一转换浮点像素（含只读/负步长/非连续）、保留匹配与非浮点输入并拒绝非法 dtype。
        store = _install_fake_ray_put(monkeypatch)

        img_np = np.linspace(-3.5, 4.25, 12, dtype=np.float32).reshape(4, 3)
        img_np.setflags(write=False)
        vid_t = torch.linspace(-1.0, 2.0, 24, dtype=torch.float32).reshape(3, 8).t()
        state = RolloutState(
            message=[],
            mm_info={
                "pixel_values": img_np,
                "pixel_values_videos": vid_t,
                "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
            },
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            put_to_ray(state)
        assert not caught
        img_ref, vid_ref = state.mm_info["pixel_values"], state.mm_info["pixel_values_videos"]
        assert isinstance(img_ref, ray.ObjectRef) and isinstance(vid_ref, ray.ObjectRef)
        put_to_ray(state)
        assert len(store) == 2

        stored_img, stored_vid = store[img_ref], store[vid_ref]
        assert (
            isinstance(stored_img, torch.Tensor) and stored_img.dtype == torch.bfloat16 and stored_img.is_contiguous()
        )
        assert (
            isinstance(stored_vid, torch.Tensor) and stored_vid.dtype == torch.bfloat16 and stored_vid.is_contiguous()
        )
        assert stored_img.device.type == "cpu" and stored_vid.device.type == "cpu"
        torch.testing.assert_close(stored_img, torch.from_numpy(img_np.copy()).to(torch.bfloat16))
        torch.testing.assert_close(stored_vid, vid_t.to(torch.bfloat16))

        # 浮点统一对齐 media_dtype；同 dtype 非连续 tensor 规范为连续；非浮点 uint8 原样保留。
        non_contig_bf16 = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).t()
        u8_np = np.ones((2, 3), dtype=np.uint8)
        other_state = RolloutState(
            message=[],
            mm_info={"pixel_values": torch.ones((2, 3), dtype=torch.float16), "pixel_values_videos": u8_np},
        )
        put_to_ray(other_state)
        assert store[other_state.mm_info["pixel_values"]].dtype == torch.bfloat16
        assert store[other_state.mm_info["pixel_values_videos"]] is u8_np
        nc_state = RolloutState(message=[], mm_info={"pixel_values": non_contig_bf16})
        put_to_ray(nc_state)
        assert store[nc_state.mm_info["pixel_values"]].is_contiguous()

        # 可写负步长 NumPy 视图（arr[::-1] / arr[::-1][:2]）可安全转换到连续 CPU bfloat16。
        neg_base = np.linspace(-2.0, 2.0, 12, dtype=np.float32).reshape(4, 3)
        neg_state = RolloutState(
            message=[], mm_info={"pixel_values": neg_base[::-1], "pixel_values_videos": neg_base[::-1][:2]}
        )
        put_to_ray(neg_state)
        stored_neg = store[neg_state.mm_info["pixel_values"]]
        assert (
            isinstance(stored_neg, torch.Tensor) and stored_neg.dtype == torch.bfloat16 and stored_neg.is_contiguous()
        )
        assert stored_neg.device.type == "cpu"
        torch.testing.assert_close(stored_neg, torch.from_numpy(neg_base[::-1].copy()).to(torch.bfloat16))
        torch.testing.assert_close(
            store[neg_state.mm_info["pixel_values_videos"]],
            torch.from_numpy(neg_base[::-1][:2].copy()).to(torch.bfloat16),
        )

        # media_dtype=fp32 保留 fp32（零拷贝共享内存）；fp16 转 fp16；None 完整关闭转换。
        fp32_np, fp32_t = np.ones((2, 3), dtype=np.float32), torch.ones((2, 3), dtype=torch.float32)
        fp32_state = RolloutState(message=[], mm_info={"pixel_values": fp32_np, "pixel_values_videos": fp32_t})
        put_to_ray(fp32_state, media_dtype=torch.float32)
        stored_fp32_np = store[fp32_state.mm_info["pixel_values"]]
        assert isinstance(stored_fp32_np, torch.Tensor) and stored_fp32_np.dtype == torch.float32
        assert stored_fp32_np.data_ptr() == fp32_np.ctypes.data
        stored_fp32_t = store[fp32_state.mm_info["pixel_values_videos"]]
        assert stored_fp32_t.dtype == torch.float32 and stored_fp32_t.data_ptr() == fp32_t.data_ptr()

        fp16_state = RolloutState(message=[], mm_info={"pixel_values": fp32_np})
        put_to_ray(fp16_state, media_dtype=torch.float16)
        assert store[fp16_state.mm_info["pixel_values"]].dtype == torch.float16

        optout_state = RolloutState(message=[], mm_info={"pixel_values": fp32_t})
        put_to_ray(optout_state, media_dtype=None)
        assert store[optout_state.mm_info["pixel_values"]] is fp32_t

    def test_sampler_config_controls_ray_media_dtype(self, monkeypatch) -> None:
        # 验证 SamplerConfig 支持与 SFT 一致的 media_dtype 配置并透传至 Sampler 入 Ray 路径。
        store = _install_fake_ray_put(monkeypatch)
        dummy_dl_cfg = DataloaderConfig.model_construct()

        assert SamplerConfig(dataloader_cfg=dummy_dl_cfg, prompt_repeat_k=2).media_dtype == torch.bfloat16
        fp32_cfg = SamplerConfig(dataloader_cfg=dummy_dl_cfg, prompt_repeat_k=2, media_dtype=torch.float32)
        assert fp32_cfg.media_dtype == torch.float32
        assert (
            SamplerConfig(dataloader_cfg=dummy_dl_cfg, prompt_repeat_k=1, media_dtype=torch.float16).media_dtype
            == torch.float16
        )
        assert SamplerConfig(dataloader_cfg=dummy_dl_cfg, prompt_repeat_k=1, media_dtype=None).media_dtype is None

        class _SingleItemLoader:
            def __init__(self, pixels: np.ndarray) -> None:
                self._pixels = pixels

            def __iter__(self):
                yield [RolloutState(message=[], mm_info={"pixel_values": self._pixels})]

            def set_epoch(self, epoch: int) -> None:
                del epoch

        raw_pixels = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(4, 3)
        bf16_group = Sampler(
            _SingleItemLoader(raw_pixels), prompt_repeat_k=2, replay_buffer=None
        ).sample_from_dataloader()  # type: ignore[arg-type]
        assert store[bf16_group[0].mm_info["pixel_values"]].dtype == torch.bfloat16

        fp32_group = Sampler(
            _SingleItemLoader(raw_pixels),
            prompt_repeat_k=2,
            replay_buffer=None,
            media_dtype=fp32_cfg.media_dtype,  # type: ignore[arg-type]
        ).sample_from_dataloader()
        fp32_stored = store[fp32_group[0].mm_info["pixel_values"]]
        assert isinstance(fp32_stored, torch.Tensor) and fp32_stored.dtype == torch.float32

    def test_trial_agent_loop_media_dtype_flows_into_trace_storage(self, monkeypatch, tmp_path: Path) -> None:
        # 验证 TrialAgentLoopConfig.media_dtype 配置解析并控制轨迹多模态图像入 Ray 精度。
        store = _install_fake_ray_put(monkeypatch)
        base_kwargs = dict(
            hf_checkpoint="dummy/ckpt",
            trial_cfg=_DummyTrialConfig(),
            model_name="dummy",
            model_url="http://127.0.0.1:8000/v1",
            work_dir=tmp_path,
            limits=SequenceLimits(context=64, pack=64, max_output=16),
        )
        default_cfg = TrialAgentLoopConfig(**base_kwargs)
        fp32_cfg = TrialAgentLoopConfig(**base_kwargs, media_dtype=torch.float32)
        assert default_cfg.media_dtype == torch.bfloat16
        assert fp32_cfg.media_dtype == torch.float32

        trace_item = {
            "image_data": [_tiny_png_data_uri()],
            "input_ids": [1, 99, 2, 3],
            "labels": [-100, -100, 2, 3],
            "logprobs": [0.0, 0.0, -0.1, -0.2],
            "prompt_ids": [1, 99],
            "response_ids": [2, 3],
            "response_model_steps": [0, 0],
            "request_ids": ["req-1"],
            "routed_experts": None,
            "finish_reason": "stop",
        }
        processor = _StubProcessor()
        bf16_parts = materialize_training_segments(
            RolloutState(message=[], session_id=1),
            [trace_item],
            score=1.0,
            terminal="Submitted",
            pack=64,
            processor=processor,
            media_dtype=default_cfg.media_dtype,
        )
        fp32_parts = materialize_training_segments(
            RolloutState(message=[], session_id=2),
            [trace_item],
            score=1.0,
            terminal="Submitted",
            pack=64,
            processor=processor,
            media_dtype=fp32_cfg.media_dtype,
        )
        assert isinstance(bf16_parts, list) and store[bf16_parts[0].mm_info["pixel_values"]].dtype == torch.bfloat16
        assert isinstance(fp32_parts, list) and store[fp32_parts[0].mm_info["pixel_values"]].dtype == torch.float32


def _sp_resolve_worker(rank: int, world_size: int, store_file: str) -> None:
    dist.init_process_group(backend="gloo", init_method=f"file://{store_file}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "sp"))
        dp_rank, sp_mesh = mesh["dp"].get_local_rank(), mesh["sp"]
        sp_rank = sp_mesh.get_local_rank()

        img_a = torch.arange(dp_rank * 100, dp_rank * 100 + 35, dtype=torch.float32).reshape(7, 5).to(torch.bfloat16)
        img_b = (
            torch.arange(dp_rank * 100 + 50, dp_rank * 100 + 100, dtype=torch.float32)
            .reshape(10, 5)
            .to(torch.bfloat16)
        )
        vid_a = torch.arange(dp_rank * 200, dp_rank * 200 + 36, dtype=torch.float32).reshape(9, 4).to(torch.bfloat16)
        ref_img_a, ref_img_b, ref_vid_a = (
            _fake_ref(dp_rank * 10 + 1),
            _fake_ref(dp_rank * 10 + 2),
            _fake_ref(dp_rank * 10 + 3),
        )
        local_store: dict[ray.ObjectRef, object] = {ref_img_a: img_a, ref_img_b: img_b, ref_vid_a: vid_a}
        mm_refs = {ref_img_a, ref_img_b, ref_vid_a}
        r3_refs: set[ray.ObjectRef] = set()
        mm_ray_get_calls = 0
        r3_ray_get_calls = 0
        fetched_mm_refs: list[list[ray.ObjectRef]] = []

        def fake_ray_get(refs):
            nonlocal mm_ray_get_calls, r3_ray_get_calls
            if any(r in mm_refs for r in refs):
                assert sp_rank == 0, f"sp_rank={sp_rank} must not call ray.get for multimodal pixel refs"
                mm_ray_get_calls += 1
                fetched_mm_refs.append(list(refs))
            if any(r in r3_refs for r in refs):
                assert sp_rank == 0, f"sp_rank={sp_rank} must not call ray.get for routed_experts refs"
                r3_ray_get_calls += 1
            return [local_store[r] for r in refs]

        # 1) resolve_mm_inputs: 多 DP 组隔离验证（DP=1 使用非零全局 src_rank=2），无重复走单 Tensor 广播，有重复走唯一单块广播。
        import xtuner.v1.rl.trainer.train_batch as tb

        real_bc = tb.broadcast_batch
        captured_payloads: list[object] = []

        def spy_broadcast(payload, group):
            if sp_rank == 0:
                captured_payloads.append(payload)
            return real_bc(payload, group)

        ctx_mm = _make_seq_ctx(4, pixel_values=[ref_img_a, ref_img_b], pixel_values_videos=[ref_vid_a])
        with (
            patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=fake_ray_get),
            patch.object(tb, "broadcast_batch", side_effect=spy_broadcast),
        ):
            resolve_mm_inputs(ctx_mm, sp_mesh=sp_mesh)
        assert mm_ray_get_calls == (2 if sp_rank == 0 else 0)
        assert ctx_mm.pixel_values.device.type == "cpu" and ctx_mm.pixel_values.dtype == torch.bfloat16
        assert ctx_mm.pixel_values.equal(torch.cat([img_a, img_b], dim=0))
        assert ctx_mm.pixel_values_videos.equal(vid_a)
        if sp_rank == 0:
            assert isinstance(captured_payloads[0], torch.Tensor)

        # 1b) 重复 ref（含同 ID 不同 ObjectRef 包装实例）：仅 rank 0 拉唯一 ref，单块 unique_cat 广播并按原序还原。
        captured_payloads.clear()
        fetched_mm_refs.clear()
        ref_img_a_alias = ray.ObjectRef(ref_img_a.binary())
        ctx_dedup = _make_seq_ctx(4, pixel_values=[ref_img_a, ref_img_b, ref_img_a_alias, ref_img_a, ref_img_b])
        with (
            patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=fake_ray_get),
            patch.object(tb, "broadcast_batch", side_effect=spy_broadcast),
        ):
            resolve_mm_inputs(ctx_dedup, sp_mesh=sp_mesh)
        assert ctx_dedup.pixel_values.equal(torch.cat([img_a, img_b, img_a, img_a, img_b], dim=0))
        if sp_rank == 0:
            assert fetched_mm_refs == [[ref_img_a, ref_img_b]]
            unique_cat, row_counts, order = captured_payloads[0]  # type: ignore[misc]
            assert row_counts == [7, 10] and order == [0, 1, 0, 0, 1]
            assert isinstance(unique_cat, torch.Tensor) and unique_cat.nbytes == (7 + 10) * 5 * 2
            assert unique_cat.equal(torch.cat([img_a, img_b], dim=0))
        else:
            assert fetched_mm_refs == []

        # 1c) _SliceObjectRef（多图单 ObjectRef 按 surviving patch 切片）：仅 rank 0 拉取底层 ref 一次，按切片还原。
        from xtuner.v1.rl.trainer.train_batch import _SliceObjectRef

        captured_payloads.clear()
        fetched_mm_refs.clear()
        ctx_sliced = _make_seq_ctx(
            4,
            pixel_values=[
                _SliceObjectRef(ref_img_a, 0, 3),
                _SliceObjectRef(ref_img_b, 2, 6),
                _SliceObjectRef(ref_img_a, 3, 7),
            ],
        )
        with (
            patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=fake_ray_get),
            patch.object(tb, "broadcast_batch", side_effect=spy_broadcast),
        ):
            resolve_mm_inputs(ctx_sliced, sp_mesh=sp_mesh)
        assert ctx_sliced.pixel_values.equal(torch.cat([img_a[0:3], img_b[2:6], img_a[3:7]], dim=0))
        if sp_rank == 0:
            assert fetched_mm_refs == [[ref_img_a, ref_img_b]]
            unique_cat_s, row_counts_s, order_s = captured_payloads[0]  # type: ignore[misc]
            assert row_counts_s == [7, 10] and order_s == [(0, 0, 3), (1, 2, 6), (0, 3, 7)]
            assert unique_cat_s.equal(torch.cat([img_a, img_b], dim=0))
        else:
            assert fetched_mm_refs == []

        # 2) TrainBatch.iter_packs: 像素走 SP rank 0 广播，routed_experts 在 split 后按本地 SP 区间预分片。
        r0 = np.array([[[dp_rank, 32768], [40000, 65535]], [[10 + dp_rank, 32769], [50000, 65534]]], dtype=np.uint16)
        pix = torch.full((6, 4), float(dp_rank + 1), dtype=torch.bfloat16)
        ref_r0, ref_pix = _fake_ref(1000 + dp_rank * 10 + 1), _fake_ref(1000 + dp_rank * 10 + 2)
        mm_refs.add(ref_pix)
        r3_refs.add(ref_r0)
        local_store.update({ref_r0: r0, ref_pix: pix})

        state = RolloutState(message=[], prompt_ids=[1], response_ids=[2, 3], mm_info={"pixel_values": ref_pix})
        state.set_training_fields(input_ids=[1, 2, 3], labels=[-100, 2, 3], logprobs=None)
        state.routed_experts = ref_r0
        cfg = SimpleNamespace(n_routed_experts=65536, num_hidden_layers=2, num_experts_per_tok=2)
        batch = TrainBatch(
            [state],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": True},
            DistillationTrainerAdapter(None),
            pack_max_length=2,
            model_cfg=cfg,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        spec = PackSpec(need_visual=True, need_routed_experts=True, sp_mesh=sp_mesh, device="cpu")
        with patch("xtuner.v1.rl.trainer.train_batch.ray.get", side_effect=fake_ray_get):
            ready_pack = next(batch.iter_packs([(0,)], spec))
        assert mm_ray_get_calls == (5 if sp_rank == 0 else 0)
        assert r3_ray_get_calls == (1 if sp_rank == 0 else 0)
        assert ready_pack.seq_ctx.pixel_values.equal(pix)
        assert ready_pack.seq_ctx.rollout_routed_experts.equal(torch.from_numpy(r0[sp_rank : sp_rank + 1]))
        assert ready_pack.seq_ctx.input_ids.shape[1] == 1
        assert ready_pack.seq_ctx.global_seq_len == 2

        # 3) Leader 异常（ray.get 抛错或空 ref 列表）经 metadata 通道同步至 follower，防止阻塞。
        for ctx_bad, patch_kwargs, expected_leader_err in [
            (_make_seq_ctx(2, pixel_values=[ref_pix]), {"side_effect": ValueError("ray fetch boom")}, ValueError),
            (_make_seq_ctx(2, pixel_values=[]), {"return_value": []}, ValueError),
        ]:
            with patch("xtuner.v1.rl.trainer.train_batch.ray.get", **patch_kwargs):
                try:
                    resolve_mm_inputs(ctx_bad, sp_mesh=sp_mesh)
                except Exception as exc:
                    if sp_rank == 0:
                        assert isinstance(exc, expected_leader_err)
                    else:
                        assert isinstance(exc, RuntimeError) and "SP rank 0 failed to resolve pixel_values" in str(exc)
                else:
                    raise AssertionError(f"sp_rank={sp_rank} expected exception on leader failure")
    finally:
        dist.destroy_process_group()


class TestSPRank0ResolveMMInputs:
    """覆盖 SP 组内仅 rank 0 拉取多模态 Ray ObjectRef、后端回退与异常传播行为。"""

    @pytest.mark.parametrize("backend", ["hccl", "npu:hccl", "cpu:gloo,npu:hccl", "mpi"])
    def test_unsupported_backend_falls_back_to_local_ray_get(self, monkeypatch, backend: str) -> None:
        # 验证 HCCL 等不受 broadcast_batch 支持的通信后端一致回退为各 rank 本地 ray.get。
        fake_mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: MagicMock(spec=dist.ProcessGroup))
        pix, ref = torch.full((4, 3), 1.5, dtype=torch.bfloat16), _fake_ref(77)
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_backend", lambda group: backend)

        ctx = _make_seq_ctx(2, pixel_values=[ref])
        with (
            patch("xtuner.v1.rl.trainer.train_batch.ray.get", return_value=[pix]) as mock_ray_get,
            patch("xtuner.v1.rl.trainer.train_batch.broadcast_batch") as mock_bc,
        ):
            resolve_mm_inputs(ctx, sp_mesh=fake_mesh)  # type: ignore[arg-type]

        mock_bc.assert_not_called()
        mock_ray_get.assert_called_once_with([ref])
        assert ctx.pixel_values.equal(pix)

    @pytest.mark.parametrize("backend", ["nccl", "gloo", "cpu:gloo", "cpu:gloo,cuda:nccl"])
    def test_supported_backends_use_sp_broadcast(self, monkeypatch, backend: str) -> None:
        # 验证 nccl/gloo 及复合后端字符串（如 cpu:gloo,cuda:nccl）正常走 SP 广播路径。
        fake_group = MagicMock(spec=dist.ProcessGroup)
        fake_mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: fake_group)
        pix, ref = torch.full((4, 3), 2.5, dtype=torch.bfloat16), _fake_ref(78)
        monkeypatch.setattr(dist, "is_available", lambda: True)
        monkeypatch.setattr(dist, "is_initialized", lambda: True)
        monkeypatch.setattr(dist, "get_backend", lambda group: backend)
        monkeypatch.setattr(dist, "get_rank", lambda group: 1)

        ctx = _make_seq_ctx(2, pixel_values=[ref])
        with (
            patch("xtuner.v1.rl.trainer.train_batch.ray.get") as mock_ray_get,
            patch("xtuner.v1.rl.trainer.train_batch.broadcast_batch", return_value=(pix, 0, False)) as mock_bc,
        ):
            resolve_mm_inputs(ctx, sp_mesh=fake_mesh)  # type: ignore[arg-type]

        mock_ray_get.assert_not_called()
        mock_bc.assert_called_once_with(None, fake_group)
        assert ctx.pixel_values is pix

    def test_sp_rank0_only_resolve_mm_inputs(self, tmp_path: Path) -> None:
        # 验证 dp=2, sp=2 分布式场景下仅 sp_rank=0 调用 ray.get、各 rank 还原一致且 leader 异常不会导致 follower 阻塞。
        mp.spawn(_sp_resolve_worker, args=(4, str(tmp_path / "sp_resolve_dist_store")), nprocs=4, join=True)
