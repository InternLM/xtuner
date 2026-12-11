"""Training replay helpers converting traced embedded images into multimodal tensors and Ray refs."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack, closing
from typing import Any

import numpy as np
import torch
from PIL.ImageOps import exif_transpose

from xtuner.v1.data_proto.rl_data import MultimodalInfo, RolloutState
from xtuner.v1.datasets.mllm_tokenize_fn.image_data_uri import load_image_data_uri
from xtuner.v1.datasets.mllm_tokenize_fn.qwenvl_rope2d import get_rope_index_3
from xtuner.v1.rl.rollout.multimodal import image_token_spans
from xtuner.v1.rl.utils.ray_utils import put_to_ray


def image_training_info(
    processor: Any, images: list[str], input_ids: list[int]
) -> tuple[MultimodalInfo, np.ndarray | None]:
    """Build image inputs and optional MRoPE positions without retokenizing generated text.

    Requires an HF processor exposing ``image_token_id`` and ``image_processor`` (with ``merge_size``),
    and ``video_token_id`` whenever ``vision_start_token_id`` is set.
    """
    if processor is None:
        raise ValueError("Image training traces require a multimodal HF processor")
    with ExitStack() as stack:
        decoded = []
        for image in images:
            with closing(load_image_data_uri(image)) as source:
                decoded.append(stack.enter_context(closing(exif_transpose(source))))
        media = processor.image_processor(images=decoded, return_tensors="pt")
    grid = media["image_grid_thw"]
    patches = grid.prod(dim=-1)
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
        "pixel_values": media["pixel_values"].detach().cpu().numpy(),
        "image_grid_thw": grid.detach().cpu().numpy(),
        "num_img_tokens": patches.tolist(),
    }
    position_ids = None
    if getattr(processor, "vision_start_token_id", None) is not None:
        position_ids = get_rope_index_3(
            torch.tensor([input_ids]),
            image_grid_thw=torch.as_tensor(info["image_grid_thw"]),
            spatial_merge_size=processor.image_processor.merge_size,
            image_token_id=processor.image_token_id,
            video_token_id=processor.video_token_id,
            vision_start_token_id=processor.vision_start_token_id,
        ).numpy()
    elif hasattr(processor, "create_mm_token_type_ids"):
        info["mm_token_type_ids"] = np.asarray(processor.create_mm_token_type_ids([input_ids]))
    return info, position_ids


def attach_trace_multimodal_inputs(part: RolloutState, item: Mapping[str, Any], processor: Any = None) -> None:
    """Clear source prompt media metadata and rebuild training media inputs from a settled trace."""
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
    # 轨迹标记了后缀图片区间，按 TrainBatch 移位后的输入重建图片与位置。
    image_input_ids = item["input_ids"][:-1] if item.get("image_data_in_response") else item["prompt_ids"]
    part.mm_info, part.position_ids = image_training_info(processor, images, image_input_ids)
    put_to_ray(part)
