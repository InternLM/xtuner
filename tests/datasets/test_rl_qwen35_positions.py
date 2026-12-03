"""Qwen RL prompt positions agree with the Transformers model implementation."""

import os
from types import MethodType, SimpleNamespace

import pytest
import torch
from PIL import Image

from xtuner.v1.datasets.rl_tokenize_fn.qwen3_vl_tokenize_fn import RLQwen3VLTokenizeFnConfig
from xtuner.v1.utils.processing_utils import load_tokenizer


@pytest.mark.parametrize("with_image", [False, True])
def test_rl_prompt_positions_match_hf(tmp_path, with_image):
    Qwen3_5MoeModel = pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe").Qwen3_5MoeModel
    model = os.environ.get("QWEN3_5_MOE_PATH")
    if not model:
        pytest.skip("QWEN3_5_MOE_PATH is not configured")
    tokenizer = load_tokenizer(model, local_files_only=True, trust_remote_code=True)
    fn = RLQwen3VLTokenizeFnConfig(
        processor_path=model,
        chat_template="qwen3.5-vl",
        add_generation_prompt=True,
        ignore_multimodal_info=False,
    ).build(tokenizer)
    fn.state = "runtime"
    content = [{"type": "text", "text": "What is shown?"}]
    if with_image:
        image = tmp_path / "image.png"
        Image.new("RGB", (32, 32), color="red").save(image)
        content.insert(0, {"type": "image", "image": {"url": str(image), "image_wh": [32, 32]}})
    state = fn({"prompt": [{"role": "user", "content": content}], "data_source": "test"})
    ids = torch.tensor([state.extra_fields["train_prompt_ids"]])
    grid = state.mm_info.get("image_grid_thw") if state.mm_info else None
    stub = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
    stub.get_vision_position_ids = MethodType(Qwen3_5MoeModel.get_vision_position_ids, stub)
    expected, _ = Qwen3_5MoeModel.get_rope_index(
        stub,
        input_ids=ids,
        mm_token_type_ids=(ids == fn.img_context_token_id).long(),
        image_grid_thw=torch.as_tensor(grid) if grid is not None else None,
    )
    torch.testing.assert_close(torch.as_tensor(state.position_ids), expected)
