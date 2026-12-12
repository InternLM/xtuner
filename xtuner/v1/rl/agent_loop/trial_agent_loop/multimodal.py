"""Training replay helpers converting traced embedded images into multimodal
tensors and Ray refs."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from contextlib import closing
from typing import Any

import numpy as np
import ray
import torch
from PIL.ImageOps import exif_transpose

from xtuner.v1.data_proto.rl_data import MultimodalInfo, RolloutState
from xtuner.v1.datasets.mllm_tokenize_fn.image_data_uri import load_image_data_uri
from xtuner.v1.datasets.mllm_tokenize_fn.qwenvl_rope2d import get_rope_index_3
from xtuner.v1.rl.rollout.multimodal import image_token_spans
from xtuner.v1.rl.utils.ray_utils import put_to_ray


@functools.lru_cache(maxsize=128)
def _process_single_image_cached(image_processor: Any, uri: str) -> tuple[np.ndarray, np.ndarray]:
    with closing(load_image_data_uri(uri)) as source, closing(exif_transpose(source)) as image:
        media = image_processor(images=[image], return_tensors="pt")
    return media["pixel_values"].detach().cpu().numpy(), media["image_grid_thw"].detach().cpu().numpy()


def _process_images_cached(image_processor: Any, images: list[str]) -> tuple[np.ndarray, np.ndarray]:
    if len(images) == 1:
        return _process_single_image_cached(image_processor, images[0])
    entries = [_process_single_image_cached(image_processor, uri) for uri in images]
    return (
        np.concatenate([pv for pv, _ in entries], axis=0),
        np.concatenate([grid for _, grid in entries], axis=0),
    )


def image_training_info(
    processor: Any, images: list[str], input_ids: list[int]
) -> tuple[MultimodalInfo, np.ndarray | None]:
    """Build image inputs and optional MRoPE positions without retokenizing
    generated text.

    Requires an HF processor exposing ``image_token_id`` and ``image_processor`` (with ``merge_size``), and
    ``video_token_id`` whenever ``vision_start_token_id`` is set.
    """
    if processor is None:
        raise ValueError("Image training traces require a multimodal HF processor")
    pixel_values, grid = _process_images_cached(processor.image_processor, images)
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
        info["mm_token_type_ids"] = np.asarray(processor.create_mm_token_type_ids([input_ids]))
    return info, position_ids


def attach_trace_multimodal_inputs(part: RolloutState, item: Mapping[str, Any], processor: Any = None) -> None:
    """Clear source prompt media metadata and rebuild training media inputs
    from a settled trace."""
    prev_mm_info = part.mm_info
    prev_position_ids = part.position_ids
    prev_train_prompt_ids = part.extra_fields.get("train_prompt_ids")
    prev_image_data = part.extra_fields.get("image_data")
    part.mm_info = None
    part.position_ids = None
    part.extra_fields.pop("image_data", None)
    part.extra_fields.pop("image_processor_kwargs", None)
    part.extra_fields.pop("train_prompt_ids", None)
    images = item.get("image_data")
    if not images:
        return
    part.extra_fields["image_data"] = list(images)
    part.extra_fields["train_prompt_ids"] = list(item["prompt_ids"])
    if (
        not item.get("image_data_in_response")
        and prev_mm_info
        and prev_mm_info.get("pixel_values") is not None
        and not any(isinstance(v, ray.ObjectRef) for v in prev_mm_info.values())
        and prev_train_prompt_ids == item["prompt_ids"]
        and isinstance(prev_image_data, list)
        and prev_image_data == list(images)
    ):
        part.mm_info = prev_mm_info.copy()
        part.position_ids = prev_position_ids
        put_to_ray(part)
        return
    # 轨迹标记了后缀图片区间，按 TrainBatch 移位后的输入重建图片与位置。
    image_input_ids = item["input_ids"][:-1] if item.get("image_data_in_response") else item["prompt_ids"]
    part.mm_info, part.position_ids = image_training_info(processor, images, image_input_ids)
    put_to_ray(part)
