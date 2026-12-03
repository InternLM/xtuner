"""Embedded image inputs shared by sandbox tracing and training replay."""

from typing import Any

import numpy as np
import torch
from PIL.ImageOps import exif_transpose

from xtuner.v1.datasets.mllm_tokenize_fn.image_data_uri import load_image_data_uri
from xtuner.v1.datasets.mllm_tokenize_fn.qwenvl_rope2d import get_rope_index_3


def collect_image_data(messages: list[dict]) -> list[str]:
    images = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            if block.get("type") == "image_url":
                url = block["image_url"]["url"]
                # shortcut: traced sandbox images must be embedded; snapshot external URLs before adding URL support.
                if not isinstance(url, str) or not url.startswith("data:image/"):
                    raise ValueError("Training traces require embedded image data URIs")
                images.append(url)
            elif block.get("type") in {"image", "video", "video_url"}:
                raise ValueError("Training traces require OpenAI image_url blocks (images only)")
    return images


def image_training_info(processor: Any, images: list[str], input_ids: list[int]) -> tuple[dict, np.ndarray | None]:
    """Build image inputs and optional positions without retokenizing generated text."""
    if processor is None:
        raise ValueError("Image training traces require a multimodal HF processor")
    decoded = [exif_transpose(load_image_data_uri(image)) for image in images]
    try:
        media = processor.image_processor(images=decoded, return_tensors="pt")
    finally:
        for image in decoded:
            image.close()
    grid = media["image_grid_thw"]
    patches = grid.prod(dim=-1)
    merge = processor.image_processor.merge_size**2
    expected = int((patches // merge).sum())
    if input_ids.count(processor.image_token_id) != expected:
        raise ValueError("Image token count differs between the inference prompt and HF training processor")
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
