"""Embedded image inputs shared by sandbox tracing and training replay."""

from typing import Any

import numpy as np
from PIL.ImageOps import exif_transpose

from xtuner.v1.datasets.mllm_tokenize_fn.image_data_uri import load_image_data_uri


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


def image_training_info(processor: Any, images: list[str], input_ids: list[int]) -> dict:
    """Use the loaded HF image processor without retokenizing generated
    text."""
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
    return info
