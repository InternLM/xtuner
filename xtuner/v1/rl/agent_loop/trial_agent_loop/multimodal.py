"""Training replay helpers converting traced embedded images into multimodal
tensors and Ray refs."""

from __future__ import annotations

import hashlib
import threading
import weakref
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping
from contextlib import closing
from typing import Any, Generic, TypeVar

import numpy as np
import ray
import torch
from PIL.ImageOps import exif_transpose

from xtuner.v1.data_proto.rl_data import MultimodalInfo, RolloutState
from xtuner.v1.datasets.mllm_tokenize_fn.image_data_uri import load_image_data_uri
from xtuner.v1.datasets.mllm_tokenize_fn.qwenvl_rope2d import get_rope_index_3
from xtuner.v1.rl.rollout.multimodal import image_token_spans
from xtuner.v1.rl.utils.ray_utils import convert_media_payload, put_to_ray


_IMAGE_CACHE_MAX_BYTES = 512 * 1024 * 1024
_IMAGE_CACHE_MAX_ENTRIES = 128

_ImageResult = tuple[np.ndarray, np.ndarray]
_ImageRefResult = tuple[ray.ObjectRef, np.ndarray, int]
_CacheValue = TypeVar("_CacheValue", _ImageResult, _ImageRefResult)
_CacheKey = tuple[Any, ...]


class _InFlight(Generic[_CacheValue]):
    __slots__ = ("event", "result", "error")

    def __init__(self) -> None:
        self.event = threading.Event()
        self.result: _CacheValue | None = None
        self.error: BaseException | None = None


class _SingleImageCache(Generic[_CacheValue]):
    """Thread-safe, byte-budgeted LRU cache with per-key single-flight."""

    def __init__(
        self, *, max_bytes: int = _IMAGE_CACHE_MAX_BYTES, max_entries: int = _IMAGE_CACHE_MAX_ENTRIES
    ) -> None:
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._entries: OrderedDict[_CacheKey, tuple[_CacheValue, int]] = OrderedDict()
        self._current_bytes = 0
        self._inflight: dict[_CacheKey, _InFlight[_CacheValue]] = {}
        self._finalizers: dict[int, weakref.finalize] = {}
        self._dead_procs: deque[int] = deque()

    def _drain_dead_locked(self) -> None:
        while self._dead_procs:
            proc_id = self._dead_procs.popleft()
            self._finalizers.pop(proc_id, None)
            for key in [k for k in self._entries if k[0] == proc_id]:
                _, evicted_bytes = self._entries.pop(key)
                self._current_bytes -= evicted_bytes

    def get_or_compute(
        self,
        image_processor: Any,
        uri: str,
        compute: Callable[[], _CacheValue],
        *,
        scope: tuple[Any, ...] = (),
    ) -> _CacheValue:
        try:
            weakref.ref(image_processor)
        except TypeError:
            return compute()
        proc_id = id(image_processor)
        key: _CacheKey = (proc_id, *scope, hashlib.blake2b(uri.encode("utf-8"), digest_size=16).digest())
        with self._lock:
            self._drain_dead_locked()
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                return cached[0]
            flight = self._inflight.get(key)
            if flight is None:
                flight = _InFlight()
                self._inflight[key] = flight
                leader = True
            else:
                leader = False

        if not leader:
            flight.event.wait()
            if flight.error is not None:
                raise flight.error
            assert flight.result is not None
            return flight.result

        try:
            result = compute()
            payload_bytes = result[2] if len(result) == 3 else result[0].nbytes
            nbytes = int(payload_bytes + result[1].nbytes)
        except BaseException as exc:
            flight.error = exc
            with self._lock:
                self._drain_dead_locked()
                self._inflight.pop(key, None)
            flight.event.set()
            raise

        flight.result = result
        with self._lock:
            self._drain_dead_locked()
            self._inflight.pop(key, None)
            if nbytes <= self.max_bytes and self.max_entries > 0:
                self._put_locked(image_processor, proc_id, key, result, nbytes)
        flight.event.set()
        return result

    def _put_locked(
        self, image_processor: Any, proc_id: int, key: _CacheKey, result: _CacheValue, nbytes: int
    ) -> None:
        old = self._entries.pop(key, None)
        if old is not None:
            self._current_bytes -= old[1]
        self._entries[key] = (result, nbytes)
        self._current_bytes += nbytes
        if proc_id not in self._finalizers:
            self._finalizers[proc_id] = weakref.finalize(image_processor, self._dead_procs.append, proc_id)
        while len(self._entries) > self.max_entries or self._current_bytes > self.max_bytes:
            _, (_, evicted_bytes) = self._entries.popitem(last=False)
            self._current_bytes -= evicted_bytes

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._current_bytes = 0
            for finalizer in self._finalizers.values():
                finalizer.detach()
            self._finalizers.clear()
            self._dead_procs.clear()


_IMAGE_CACHE: _SingleImageCache[_ImageResult] = _SingleImageCache()
_OBJECT_REF_CACHE: _SingleImageCache[_ImageRefResult] = _SingleImageCache()


def _process_single_image_uncached(image_processor: Any, uri: str) -> _ImageResult:
    with closing(load_image_data_uri(uri)) as source, closing(exif_transpose(source)) as image:
        media = image_processor(images=[image], return_tensors="pt")
    return media["pixel_values"].detach().cpu().numpy(), media["image_grid_thw"].detach().cpu().numpy()


def _process_single_image_cached(image_processor: Any, uri: str) -> _ImageResult:
    return _IMAGE_CACHE.get_or_compute(
        image_processor, uri, lambda: _process_single_image_uncached(image_processor, uri)
    )


def _clear_image_caches() -> None:
    _IMAGE_CACHE.clear()
    _OBJECT_REF_CACHE.clear()


_process_single_image_cached.cache_clear = _clear_image_caches  # type: ignore[attr-defined]


def _ray_session_key() -> tuple[str, str]:
    ctx = ray.get_runtime_context()
    return ctx.get_session_name(), ctx.get_job_id()


def _single_image_ray_ref_cached(
    image_processor: Any, uri: str, *, session_key: tuple[str, str], media_dtype: torch.dtype | None
) -> _ImageRefResult:
    def _compute() -> _ImageRefResult:
        pixel_values, grid = _process_single_image_uncached(image_processor, uri)
        payload = convert_media_payload(pixel_values, media_dtype)
        return ray.put(payload), grid, int(payload.nbytes)

    return _OBJECT_REF_CACHE.get_or_compute(image_processor, uri, _compute, scope=(session_key, media_dtype))


def _process_images_cached(image_processor: Any, images: list[str]) -> _ImageResult:
    if len(images) == 1:
        return _process_single_image_cached(image_processor, images[0])
    entries = [_process_single_image_cached(image_processor, uri) for uri in images]
    return (
        np.concatenate([pv for pv, _ in entries], axis=0),
        np.concatenate([grid for _, grid in entries], axis=0),
    )


def image_training_info(
    processor: Any,
    images: list[str],
    input_ids: list[int],
    *,
    session_key: tuple[str, str] | None = None,
    media_dtype: torch.dtype | None = torch.bfloat16,
) -> tuple[MultimodalInfo, np.ndarray | None]:
    """Build image inputs and optional MRoPE positions without retokenizing
    generated text.

    Requires an HF processor exposing ``image_token_id`` and ``image_processor`` (with ``merge_size``), and
    ``video_token_id`` whenever ``vision_start_token_id`` is set. When ``session_key`` is provided, images are cached
    individually as Ray ``ObjectRef`` values in ``media_dtype`` instead of concatenated NumPy arrays.
    """
    if processor is None:
        raise ValueError("Image training traces require a multimodal HF processor")
    pixel_values: np.ndarray | list[ray.ObjectRef]
    if session_key is None:
        pixel_values, grid = _process_images_cached(processor.image_processor, images)
    else:
        entries = [
            _single_image_ray_ref_cached(
                processor.image_processor, uri, session_key=session_key, media_dtype=media_dtype
            )
            for uri in images
        ]
        pixel_values = [ref for ref, _, _ in entries]
        grid = np.concatenate([g for _, g, _ in entries], axis=0)
    patches = grid.prod(axis=-1)
    merge = processor.image_processor.merge_size**2
    expected = int((patches // merge).sum())
    if input_ids.count(processor.image_token_id) != expected:
        raise ValueError("Image token count differs between the inference prompt and HF training processor")
    spans = image_token_spans(input_ids, processor.image_token_id, len(images))
    actual_counts = [end - start for start, end in spans]
    expected_counts = (patches // merge).tolist()
    # 总数已对齐，仍须逐图核对区间，避免不同图片的占位数互相抵消。
    if actual_counts != expected_counts:
        raise ValueError(
            f"Image per-image token counts differ between inference {actual_counts} and HF processor {expected_counts}"
        )
    info: MultimodalInfo = {
        "pixel_values": pixel_values,
        "image_grid_thw": grid,
        "num_img_tokens": patches.tolist(),
    }
    position_ids = None
    vision_start_id = getattr(processor, "vision_start_token_id", None)
    if vision_start_id is not None:
        if any(start == 0 or input_ids[start - 1] != vision_start_id for start, _ in spans):
            raise ValueError("Invalid image vision-start boundary")
        position_ids = get_rope_index_3(
            torch.tensor([input_ids]),
            image_grid_thw=torch.as_tensor(grid),
            spatial_merge_size=processor.image_processor.merge_size,
            image_token_id=processor.image_token_id,
            video_token_id=processor.video_token_id,
            vision_start_token_id=vision_start_id,
        ).numpy()
    elif hasattr(processor, "create_mm_token_type_ids"):
        # Pure-image traces build mm_token_type_ids strictly as 0/1 so an unclosed
        # <|begin_of_video|> hallucinated in model output cannot flip tool images to video (2).
        info["mm_token_type_ids"] = np.asarray(
            [[int(tok == processor.image_token_id) for tok in input_ids]],
            dtype=np.int64,
        )
    return info, position_ids


def attach_trace_multimodal_inputs(
    part: RolloutState,
    item: Mapping[str, Any],
    processor: Any = None,
    *,
    media_dtype: torch.dtype | None = torch.bfloat16,
) -> None:
    """Clear source prompt media metadata and rebuild training media inputs
    from a settled trace."""
    part.mm_info = None
    part.mm_info_shared = False
    part.position_ids = None
    part.extra_fields.pop("image_data", None)
    part.extra_fields.pop("image_processor_kwargs", None)
    part.extra_fields.pop("image_token_id", None)
    part.extra_fields.pop("train_prompt_ids", None)
    images = item.get("image_data")
    if not images:
        return
    part.extra_fields["image_data"] = list(images)
    part.extra_fields["train_prompt_ids"] = list(item["prompt_ids"])
    # 轨迹标记了后缀图片区间，按 TrainBatch 移位后的输入重建图片与位置。
    image_input_ids = item["input_ids"][:-1] if item.get("image_data_in_response") else item["prompt_ids"]
    session_key = _ray_session_key() if ray.is_initialized() else None
    part.mm_info, part.position_ids = image_training_info(
        processor, images, image_input_ids, session_key=session_key, media_dtype=media_dtype
    )
    part.mm_info_shared = session_key is not None
    part.extra_fields["image_token_id"] = processor.image_token_id
    if session_key is None:
        put_to_ray(part, media_dtype=media_dtype)
