"""Single-image Ray ObjectRef dedup, shared-ref lifecycle, and cache scope tests."""

import base64
import io
import pickle
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import ray
import torch
from PIL import Image

from xtuner.v1.data_proto.rl_data import RolloutState, discard_rollout_state, free_rollout_state_refs
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.rl.agent_loop.trial_agent_loop import multimodal as mm_mod
from xtuner.v1.rl.agent_loop.trial_agent_loop.multimodal import (
    _SingleImageCache,
    attach_trace_multimodal_inputs,
    image_training_info,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import materialize_training_segments
from xtuner.v1.rl.trainer.train_batch import get_train_seq_ctx, resolve_mm_inputs
from xtuner.v1.rl.utils.ray_utils import free_object_refs, put_to_ray
from xtuner.v1.train.rl_trainer import BaseRLTrainer


_IMAGE_ROWS = 4
_IMAGE_COLS = 3


def _image_uri(red: int) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (red, 0, 0)).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class _ColorImageProcessor:
    merge_size = 2

    def __init__(self) -> None:
        self.calls: list[int] = []

    def __call__(self, *, images, return_tensors):
        assert return_tensors == "pt"
        self.calls.append(len(images))
        pvs = [torch.full((_IMAGE_ROWS, _IMAGE_COLS), float(img.getpixel((0, 0))[0])) for img in images]
        return {
            "pixel_values": torch.cat(pvs, dim=0),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * len(images), dtype=torch.int64),
        }


class _TestProcessor:
    image_token_id = 99
    video_token_id = 98
    vision_start_token_id = None

    def __init__(self, *, use_3d: bool = False) -> None:
        self.image_processor = _ColorImageProcessor()
        if use_3d:
            self.vision_start_token_id = 10

    def create_mm_token_type_ids(self, ids):
        return [[int(tok == self.image_token_id) for tok in ids[0]]]


def _trace_item(uris: list[str], *, use_3d: bool = False) -> dict:
    prompt_ids = ([10, 99, 11] if use_3d else [99, 7]) * len(uris) + [8]
    return {
        "prompt_ids": prompt_ids,
        "response_ids": [20],
        "input_ids": [*prompt_ids, 20],
        "labels": [-100] * len(prompt_ids) + [20],
        "logprobs": [0.0] * len(prompt_ids) + [-0.2],
        "routed_experts": None,
        "response_model_steps": [1],
        "request_ids": ["r0"],
        "finish_reason": "stop",
        "image_data": list(uris),
    }


def _expected_rows(values: list[int], dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.cat(
        [torch.full((_IMAGE_ROWS, _IMAGE_COLS), float(v), dtype=torch.float32).to(dtype) for v in values],
        dim=0,
    )


def _sample_ctx(part: RolloutState, item: dict) -> SequenceContext:
    return get_train_seq_ctx(
        torch.tensor(item["input_ids"][:-1], dtype=torch.long).unsqueeze(0),
        part.position_ids,
        part.mm_info,
        prompt_length=len(item["prompt_ids"]),
    )


class _FakeRaySession:
    def __init__(self) -> None:
        self.store: dict[ray.ObjectRef, object] = {}
        self.get_calls: list[list[ray.ObjectRef]] = []

    def put(self, value):
        ref = ray.ObjectRef.from_random()
        self.store[ref] = value
        return ref

    def get(self, refs):
        refs = list(refs)
        self.get_calls.append(refs)
        return [self.store[ref] for ref in refs]


@pytest.fixture
def fake_ray_session(monkeypatch):
    session = _FakeRaySession()
    monkeypatch.setattr(ray, "put", session.put)
    monkeypatch.setattr(ray, "get", session.get)
    monkeypatch.setattr(ray, "is_initialized", lambda: True)
    ctx = MagicMock()
    ctx.get_session_name.return_value = "test-session"
    ctx.get_job_id.return_value = "job-1"
    monkeypatch.setattr(ray, "get_runtime_context", lambda: ctx)
    mm_mod._process_single_image_cached.cache_clear()
    yield session
    mm_mod._process_single_image_cached.cache_clear()


@contextmanager
def _local_ray(*, clear_on_exit: bool = True):
    assert not ray.is_initialized()
    ray.init(
        address="local",
        num_cpus=1,
        num_gpus=0,
        include_dashboard=False,
        _temp_dir=f"/tmp/ray-mm-{uuid.uuid4().hex[:8]}",
        log_to_driver=False,
    )
    try:
        yield
    finally:
        if clear_on_exit:
            mm_mod._process_single_image_cached.cache_clear()
        if ray.is_initialized():
            ray.shutdown()


@pytest.mark.parametrize("use_3d", [False, True])
def test_multi_and_repeated_images_match_numpy_baseline(fake_ray_session, use_3d) -> None:
    # 行为：Ray 路径按单图缓存 bf16 ref 并按序复用同图 ref，像素/网格/位置与 numpy 路径逐 bit 一致。
    proc = _TestProcessor(use_3d=use_3d)
    uris = [_image_uri(10), _image_uri(20), _image_uri(10)]
    item = _trace_item(uris, use_3d=use_3d)
    part = RolloutState(message=[])
    attach_trace_multimodal_inputs(part, item, proc)

    assert part.mm_info_shared is True
    refs = part.mm_info["pixel_values"]
    assert isinstance(refs, list) and len(refs) == 3 and refs[0] == refs[2] and refs[0] != refs[1]
    assert len(fake_ray_session.store) == 2 and proc.image_processor.calls == [1, 1]

    baseline_info, baseline_pos = image_training_info(proc, uris, item["prompt_ids"])
    assert isinstance(baseline_info["pixel_values"], np.ndarray)
    np.testing.assert_array_equal(part.mm_info["image_grid_thw"], baseline_info["image_grid_thw"])
    assert part.mm_info["num_img_tokens"] == baseline_info["num_img_tokens"]
    if use_3d:
        np.testing.assert_array_equal(part.position_ids, baseline_pos)
        assert "mm_token_type_ids" not in part.mm_info
    else:
        assert part.position_ids is None
        np.testing.assert_array_equal(part.mm_info["mm_token_type_ids"], baseline_info["mm_token_type_ids"])

    ctx = _sample_ctx(part, item)
    resolve_mm_inputs(ctx)
    assert fake_ray_session.get_calls == [[refs[0], refs[1]]]
    expected = torch.from_numpy(baseline_info["pixel_values"]).to(torch.bfloat16)
    assert ctx.pixel_values.dtype == torch.bfloat16 and ctx.pixel_values.device.type == "cpu"
    assert torch.equal(ctx.pixel_values, expected)


def test_shared_group_g8_cache_reuse_mixed_pack_and_clear(fake_ray_session) -> None:
    # 行为：G=8 共享 4 参考图 + 各 2 新图仅 put 20 次；支持混排纯文本 pack、唯一 ref 拉取与 cache_clear 重算。
    proc = _TestProcessor()
    shared_values = [10, 11, 12, 13]
    shared_uris = [_image_uri(v) for v in shared_values]
    new_values = [[20 + i * 2, 21 + i * 2] for i in range(8)]
    parts, items = [], []
    for i in range(8):
        item = _trace_item(shared_uris + [_image_uri(v) for v in new_values[i]])
        part = RolloutState(message=[])
        attach_trace_multimodal_inputs(part, item, proc)
        parts.append(part)
        items.append(item)

    assert len(fake_ray_session.store) == 20 and len(proc.image_processor.calls) == 20
    shared_refs = parts[0].mm_info["pixel_values"][:4]
    assert all(part.mm_info_shared and part.mm_info["pixel_values"][:4] == shared_refs for part in parts)
    unique_refs = shared_refs + [ref for part in parts for ref in part.mm_info["pixel_values"][4:]]
    assert len(set(unique_refs)) == 20

    # 混入纯文本样本，确认像素展平、唯一 ref 拉取与模态标记补齐同时成立。
    text_ctx = get_train_seq_ctx(torch.tensor([[50, 51, 52, 53]], dtype=torch.long), None, None, prompt_length=4)
    ctxs = [_sample_ctx(part, item) for part, item in zip(parts, items)]
    packed = SequenceContext.cat([ctxs[0], text_ctx, *ctxs[1:]])
    resolve_mm_inputs(packed)
    assert fake_ray_session.get_calls == [unique_refs]
    expected = torch.cat([_expected_rows(shared_values + new_values[i]) for i in range(8)], dim=0)
    assert torch.equal(packed.pixel_values, expected)
    assert packed.mm_token_type_ids is not None and packed.mm_token_type_ids.shape == packed.input_ids.shape
    assert int(packed.mm_token_type_ids.sum()) == 8 * 6

    # 清空 _IMAGE_CACHE 不影响 ref 缓存命中；cache_clear 后重新解码并 put 新 ref。
    mm_mod._IMAGE_CACHE.clear()
    hit = RolloutState(message=[])
    attach_trace_multimodal_inputs(hit, _trace_item([shared_uris[0]]), proc)
    assert hit.mm_info["pixel_values"] == [shared_refs[0]] and len(fake_ray_session.store) == 20

    mm_mod._process_single_image_cached.cache_clear()
    miss = RolloutState(message=[])
    attach_trace_multimodal_inputs(miss, _trace_item([shared_uris[0]]), proc)
    assert miss.mm_info["pixel_values"][0] != shared_refs[0] and len(fake_ray_session.store) == 21


def test_sequence_context_cat_and_put_to_ray_support_mixed_ref_lists(fake_ray_session) -> None:
    # 行为：SequenceContext.cat 兼容单 ref 与 list[ObjectRef] 混排；put_to_ray 对 list[ObjectRef] 幂等跳过。
    ref_a, ref_b = ray.ObjectRef.from_random(), ray.ObjectRef.from_random()
    first = SequenceContext.from_input_ids((torch.ones(1, 2, dtype=torch.long),), device="cpu")
    first.pixel_values = [ref_a, ref_a]
    second = SequenceContext.from_input_ids((torch.ones(1, 3, dtype=torch.long),), device="cpu")
    second.pixel_values = ref_b
    packed = SequenceContext.cat([first, second])
    assert packed.pixel_values == [ref_a, ref_a, ref_b]

    state = RolloutState(
        message=[],
        mm_info={"pixel_values": [ref_a, ref_b], "pixel_values_videos": np.ones((2, 2), dtype=np.float32)},
    )
    put_to_ray(state)
    assert state.mm_info["pixel_values"] == [ref_a, ref_b]
    assert len(fake_ray_session.store) == 1
    stored_video = next(iter(fake_ray_session.store.values()))
    assert isinstance(stored_video, torch.Tensor) and stored_video.dtype == torch.bfloat16


def test_shared_lifecycle_materialize_failure_and_legacy_pickle(fake_ray_session, monkeypatch) -> None:
    # 行为：共享 mm_info 解绑不 free、普通列表照常释放、materialize 失败不伤兄弟缓存、旧 pickle 兜底 False。
    ref_a, ref_b, routed_ref = (ray.ObjectRef((i + 1).to_bytes(28, "little")) for i in range(3))
    freed: list[ray.ObjectRef] = []
    monkeypatch.setattr("xtuner.v1.rl.utils.ray_utils.free_object_refs", lambda refs: freed.extend(refs))

    shared = RolloutState(
        message=[], mm_info={"pixel_values": [ref_a, ref_b]}, mm_info_shared=True, routed_experts=routed_ref
    )
    free_rollout_state_refs(shared)
    assert shared.mm_info is None and shared.mm_info_shared is False and freed == [routed_ref]

    freed.clear()
    free_rollout_state_refs(RolloutState(message=[], mm_info={"pixel_values": [ref_a, ref_b]}))
    assert freed == [ref_a, ref_b]

    # 第二段校验失败清理前序分段时，不释放共享 ref，后续兄弟可直接命中缓存。
    freed.clear()
    proc = _TestProcessor()
    uri = _image_uri(65)
    valid = _trace_item([uri])
    bad = {**valid, "prompt_ids": [10, 11], "input_ids": [10, 11, 20], "labels": [-100, -100, 20]}
    with pytest.raises(ValueError, match="token count"):
        materialize_training_segments(
            RolloutState(message=[]), [valid, bad], score=1.0, terminal="Submitted", pack=64, processor=proc
        )
    assert freed == [] and len(fake_ray_session.store) == 1
    sibling = RolloutState(message=[])
    attach_trace_multimodal_inputs(sibling, valid, proc)
    assert len(fake_ray_session.store) == 1
    assert fake_ray_session.get(sibling.mm_info["pixel_values"])[0].shape == (_IMAGE_ROWS, _IMAGE_COLS)

    # 旧版 pickle 缺失 mm_info_shared 时反序列化默认 False，随后可走普通清理；新版 pickle 保留 True。
    orig = RolloutState(message=[], mm_info={"pixel_values": np.ones((2, 2), dtype=np.float32)}, mm_info_shared=True)
    assert pickle.loads(pickle.dumps(orig)).mm_info_shared is True

    raw_state = orig.__getstate__()
    raw_state["__dict__"].pop("mm_info_shared")
    legacy = RolloutState.__new__(RolloutState)
    legacy.__setstate__(raw_state)
    legacy = pickle.loads(pickle.dumps(legacy))
    assert legacy.mm_info_shared is False
    free_rollout_state_refs(legacy)


def test_cache_scope_isolation_for_session_job_and_media_dtype(fake_ray_session, monkeypatch) -> None:
    # 行为：同 processor/同图切换 session、job_id 或 media_dtype（bf16/fp32/None）均隔离缓存键与存储类型。
    state = {"session": "cluster-a", "job": "01000000"}

    class _FakeCtx:
        def get_session_name(self) -> str:
            return state["session"]

        def get_job_id(self) -> str:
            return state["job"]

    monkeypatch.setattr(ray, "get_runtime_context", lambda: _FakeCtx())

    proc = _TestProcessor()
    item = _trace_item([_image_uri(77)])

    def _attach(media_dtype):
        part = RolloutState(message=[])
        attach_trace_multimodal_inputs(part, item, proc, media_dtype=media_dtype)
        return part.mm_info["pixel_values"][0]

    ref_bf16 = _attach(torch.bfloat16)
    ref_fp32 = _attach(torch.float32)
    ref_raw = _attach(None)
    assert len({ref_bf16, ref_fp32, ref_raw}) == 3
    assert (
        isinstance(fake_ray_session.store[ref_bf16], torch.Tensor)
        and fake_ray_session.store[ref_bf16].dtype == torch.bfloat16
    )
    assert (
        isinstance(fake_ray_session.store[ref_fp32], torch.Tensor)
        and fake_ray_session.store[ref_fp32].dtype == torch.float32
    )
    assert (
        isinstance(fake_ray_session.store[ref_raw], np.ndarray) and fake_ray_session.store[ref_raw].dtype == np.float32
    )

    # 同集群换 job_id（重连原外部集群）与换 session_name 均必须重新 put。
    state["job"] = "02000000"
    ref_new_job = _attach(torch.bfloat16)
    assert ref_new_job != ref_bf16

    state["session"] = "cluster-b"
    ref_new_session = _attach(torch.bfloat16)
    assert ref_new_session not in {ref_bf16, ref_new_job}


def test_object_ref_cache_byte_budget_lru_and_single_flight(fake_ray_session, monkeypatch) -> None:
    # 行为：ObjectRef 缓存按字节预算 LRU 淘汰、不双写 _IMAGE_CACHE，并按同 key 单飞避免并发重复 ray.put。
    proc = _TestProcessor()
    monkeypatch.setattr(mm_mod, "_OBJECT_REF_CACHE", _SingleImageCache(max_bytes=100, max_entries=16))
    uris = [_image_uri(80 + i) for i in range(3)]
    for uri in uris:
        attach_trace_multimodal_inputs(RolloutState(message=[]), _trace_item([uri]), proc)
    assert len(fake_ray_session.store) == 3

    attach_trace_multimodal_inputs(RolloutState(message=[]), _trace_item([uris[1]]), proc)
    assert len(fake_ray_session.store) == 3  # uris[1] still cached
    attach_trace_multimodal_inputs(RolloutState(message=[]), _trace_item([uris[0]]), proc)
    assert len(fake_ray_session.store) == 4 and len(proc.image_processor.calls) == 4
    assert mm_mod._IMAGE_CACHE._current_bytes == 0

    started, release = threading.Event(), threading.Event()

    class _GatedProcessor(_ColorImageProcessor):
        def __call__(self, *, images, return_tensors):
            started.set()
            assert release.wait(timeout=5)
            return super().__call__(images=images, return_tensors=return_tensors)

    gated = _GatedProcessor()
    monkeypatch.setattr(mm_mod, "_OBJECT_REF_CACHE", _SingleImageCache(max_bytes=1024 * 1024, max_entries=16))
    uri = _image_uri(90)
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [
            pool.submit(
                mm_mod._single_image_ray_ref_cached,
                gated,
                uri,
                session_key=("test-session", "job-1"),
                media_dtype=torch.bfloat16,
            )
            for _ in range(8)
        ]
        assert started.wait(timeout=5)
        release.set()
        results = [f.result(timeout=5) for f in futs]
    assert gated.calls == [1] and len({r[0] for r in results}) == 1 and len(fake_ray_session.store) == 5


def test_ray_restart_does_not_reuse_stale_session_refs() -> None:
    # 行为：真实 Ray 重启后不会复用旧会话失效 ref，新 ref 可正常 ray.get。
    mm_mod._process_single_image_cached.cache_clear()
    proc = _TestProcessor()
    item = _trace_item([_image_uri(95)])
    expected = torch.full((_IMAGE_ROWS, _IMAGE_COLS), 95.0, dtype=torch.bfloat16)

    with _local_ray(clear_on_exit=False):
        first = RolloutState(message=[])
        attach_trace_multimodal_inputs(first, item, proc)
        ref1 = first.mm_info["pixel_values"][0]
        assert torch.equal(ray.get(ref1), expected)
        session1 = mm_mod._ray_session_key()

    with _local_ray():
        session2 = mm_mod._ray_session_key()
        assert session2 != session1
        second = RolloutState(message=[])
        attach_trace_multimodal_inputs(second, item, proc)
        ref2 = second.mm_info["pixel_values"][0]
        assert ref2 != ref1 and torch.equal(ray.get(ref2), expected)


def test_shared_refs_survive_discard_release_and_cache_clear() -> None:
    # 行为：真实 Ray 下单条 discard/free 与 trainer release 不伤共享 ref，cache_clear 清空缓存记账。
    mm_mod._process_single_image_cached.cache_clear()
    with _local_ray():
        proc = _TestProcessor()
        shared_uri = _image_uri(60)
        item1, item2 = _trace_item([shared_uri, _image_uri(61)]), _trace_item([shared_uri, _image_uri(62)])
        part1, part2 = RolloutState(message=[]), RolloutState(message=[])
        attach_trace_multimodal_inputs(part1, item1, proc)
        attach_trace_multimodal_inputs(part2, item2, proc)
        shared_ref, unique_ref = part1.mm_info["pixel_values"]
        assert part2.mm_info["pixel_values"][0] == shared_ref
        expected_shared = torch.full((_IMAGE_ROWS, _IMAGE_COLS), 60.0, dtype=torch.bfloat16)

        with patch("xtuner.v1.rl.utils.ray_utils.ray._private.internal_api.free") as free_mock:
            free_rollout_state_refs(part1)
        free_mock.assert_not_called()
        assert part1.mm_info is None and part1.mm_info_shared is False
        assert torch.equal(ray.get(part2.mm_info["pixel_values"][0]), expected_shared)

        discard_rollout_state(part2)
        assert part2.mm_info is None and part2.mm_info_shared is False
        assert torch.equal(ray.get(shared_ref), expected_shared)

        part3 = RolloutState(message=[])
        attach_trace_multimodal_inputs(part3, item1, proc)
        assert part3.mm_info["pixel_values"] == [shared_ref, unique_ref]

        trainer = BaseRLTrainer.__new__(BaseRLTrainer)
        trainer.logger = MagicMock()
        routed_ref = ray.put(torch.zeros(2, dtype=torch.long))
        part3.routed_experts = routed_ref
        freed: list[ray.ObjectRef] = []

        def spy_free(refs):
            freed.extend(refs)
            free_object_refs(refs)

        with (
            patch.object(BaseRLTrainer, "_release_trace_sessions", return_value=set()),
            patch("xtuner.v1.train.rl_trainer.free_object_refs", side_effect=spy_free),
        ):
            trainer._release_train_batch_resources([[part3]])
        assert part3.mm_info is None and part3.mm_info_shared is False and freed == [routed_ref]
        assert torch.equal(ray.get(shared_ref), expected_shared)
        assert torch.equal(ray.get(unique_ref), torch.full((_IMAGE_ROWS, _IMAGE_COLS), 61.0, dtype=torch.bfloat16))

        mm_mod._process_single_image_cached.cache_clear()
        assert not mm_mod._IMAGE_CACHE._entries and mm_mod._IMAGE_CACHE._current_bytes == 0
        assert not mm_mod._OBJECT_REF_CACHE._entries and mm_mod._OBJECT_REF_CACHE._current_bytes == 0
        assert not mm_mod._OBJECT_REF_CACHE._finalizers
