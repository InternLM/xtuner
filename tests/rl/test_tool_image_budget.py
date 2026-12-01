"""Tool image preprocessing follows the same budget as rollout requests."""

import base64
import io
import os

import numpy as np
import pytest
from PIL import Image

from transformers import AutoProcessor
from xtuner.v1.rl.agent_loop.multi_turn_tool_agent_loop import process_tool_image


@pytest.mark.parametrize("family", ["glm", "qwen"])
def test_real_tool_image_budget(family):
    env = "GLM_5_3_FLASH_PATH" if family == "glm" else "QWEN3_5_MOE_PATH"
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} to run the real processor test")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    image = Image.new("RGB", (64, 64), "blue")
    data = io.BytesIO()
    image.save(data, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    if family == "glm":
        options = {"min_image_tokens": 4, "max_image_tokens": 16}
        hf_options = options
    else:
        options = {"min_pixels": 4096, "max_pixels": 4096}
        hf_options = {"size": {"shortest_edge": 4096, "longest_edge": 4096}}
    original = processor.image_processor.to_dict()
    expected = processor.image_processor(images=[image], return_tensors="pt", **hf_options)
    pixels, grid, count = process_tool_image(processor, processor.image_processor.merge_size**2, uri, options)
    np.testing.assert_array_equal(grid, expected["image_grid_thw"][0].numpy())
    np.testing.assert_array_equal(pixels, expected["pixel_values"].numpy())
    assert count == int(np.prod(grid)) // processor.image_processor.merge_size**2
    assert processor.image_processor.to_dict() == original
