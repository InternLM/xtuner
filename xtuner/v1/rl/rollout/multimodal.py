"""Embedded image inputs shared by sandbox tracing and training replay."""

import hashlib
import json
from contextlib import ExitStack, closing
from typing import Any

import numpy as np
import torch
from PIL.ImageOps import exif_transpose

from xtuner.v1.datasets.mllm_tokenize_fn.image_data_uri import load_image_data_uri
from xtuner.v1.datasets.mllm_tokenize_fn.qwenvl_rope2d import get_rope_index_3


def collect_image_data(messages: list[dict]) -> list[str]:
    images = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("Training trace messages must be objects")
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                raise ValueError("Training trace content blocks must be objects")
            if block.get("type") == "image_url":
                image = block.get("image_url")
                url = image.get("url") if isinstance(image, dict) else None
                # shortcut: traced sandbox images must be embedded; snapshot external URLs before adding URL support.
                if not isinstance(url, str) or not url.startswith("data:image/"):
                    raise ValueError("Training traces require embedded image data URIs")
                images.append(url)
            elif block.get("type") in {"image", "video", "video_url"}:
                raise ValueError("Training traces require OpenAI image_url blocks (images only)")
    return images


def image_trace_metadata(messages: list[dict]) -> tuple[list[dict], list[str]]:
    """Preserve transcript comparisons and include per-image options in the media identity."""
    transcript, image_keys = [], []
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            blocks = []
            for block in content:
                if block.get("type") == "image_url":
                    key = hashlib.sha256(json.dumps(block, sort_keys=True).encode()).hexdigest()
                    image_keys.append(key)
                    block = {**block, "image_url": {**block["image_url"], "url": f"sha256:{key}"}}
                blocks.append(block)
            message = {**message, "content": blocks}
        transcript.append(message)
    return transcript, image_keys


def image_token_spans(prompt_ids: list[int], image_token_id: int, image_count: int) -> list[tuple[int, int]]:
    spans = []
    start = None
    for index, token_id in enumerate(prompt_ids):
        if token_id == image_token_id:
            if start is None:
                start = index
        elif start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(prompt_ids)))
    # shortcut: one contiguous placeholder run per image, until the backend returns explicit image spans.
    if len(spans) != image_count:
        raise ValueError(
            f"Cannot align native multimodal image token spans: found {len(spans)} spans for {image_count} images"
        )
    return spans


def image_training_info(processor: Any, images: list[str], input_ids: list[int]) -> tuple[dict, np.ndarray | None]:
    """Build image inputs and optional positions without retokenizing generated text."""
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
    info = {
        "pixel_values": media["pixel_values"].detach().cpu().numpy(),
        "image_grid_thw": grid.detach().cpu().numpy(),
        "num_img_tokens": patches.tolist(),
    }
    if hasattr(processor, "create_mm_token_type_ids"):
        info["mm_token_type_ids"] = np.asarray(processor.create_mm_token_type_ids([input_ids]))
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
    return info, position_ids
