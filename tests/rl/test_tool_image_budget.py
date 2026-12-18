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


@pytest.mark.parametrize("family", ["glm", "qwen"])
def test_real_multiple_tool_images(family):
    import asyncio
    from types import SimpleNamespace

    import torch

    from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
    from xtuner.v1.rl.agent_loop.multi_turn_tool_agent_loop import MultiTurnToolAgentLoopConfig, ToolResult
    from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
    from xtuner.v1.rl.trainer.pack import RankPlan
    from xtuner.v1.rl.trainer.train_batch import TrainBatch

    env = "GLM_5_3_FLASH_PATH" if family == "glm" else "QWEN3_5_MOE_PATH"
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} to run the real processor test")
    uris = []
    for size, color in [((64, 64), "red"), ((96, 64), "green"), ((64, 128), "blue")]:
        data = io.BytesIO()
        Image.new("RGB", size, color).save(data, format="PNG")
        uris.append("data:image/png;base64," + base64.b64encode(data.getvalue()).decode())

    class Tools:
        def call(self, name, args):
            return ToolResult(text="Three images:", image_data=uris)

        def close(self):
            pass

    class Config(MultiTurnToolAgentLoopConfig):
        def build_tool_executor_factory(self):
            return lambda state: Tools()

    loop = Config(
        hf_checkpoint=path,
        model_family="glm53" if family == "glm" else "qwen35_vl",
        sample_params=SampleParams(max_tokens=4096),
        max_turns=3,
    ).build_local(rollout_controller=None)
    call_text = "<tool_call>render</tool_call>" if family == "glm" else '<tool_call>{"name":"render"}</tool_call>'
    call = loop.tokenizer.encode(call_text, add_special_tokens=False)
    answer = loop.tokenizer.encode("Done.", add_special_tokens=False)
    requests = []

    class Generate:
        async def remote(self, state):
            requests.append(state)
            ids = call if len(requests) == 1 else answer
            return state.model_copy(
                update={
                    "status": Status.COMPLETED,
                    "response_ids": ids,
                    "logprobs": [-0.1] * len(ids),
                    "finish_reason": "stop",
                }
            )

    loop.rollout_ctl = SimpleNamespace(generate=Generate())
    prompt = loop.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Describe the tool images."}],
        add_generation_prompt=True,
        return_dict=False,
    )
    state = RolloutState(message=[], prompt_ids=prompt)
    options = (
        {"min_image_tokens": 4, "max_image_tokens": 16}
        if family == "glm"
        else {"min_pixels": 4096, "max_pixels": 16384}
    )
    state.extra_fields["image_processor_kwargs"] = options
    if family == "qwen":
        state.position_ids = np.tile(np.arange(len(prompt)), (3, 1, 1))
    out = asyncio.run(loop.generate_group([state]))[0]
    assert out.status == Status.COMPLETED, out.error_msg
    assert requests[1].extra_fields["image_data"] == uris
    assert [x["image_data"] for x in out.extra_fields["agent_tool_images"]] == uris
    expected = [process_tool_image(loop.processor, loop._merge_unit, uri, options) for uri in uris]
    np.testing.assert_array_equal(out.mm_info["pixel_values"], np.concatenate([x[0] for x in expected]))
    np.testing.assert_array_equal(out.mm_info["image_grid_thw"], np.stack([x[1] for x in expected]))
    assert out.input_ids.count(loop._image_token_id) == sum(x[2] for x in expected)
    assert [x for x in out.labels if x != -100] == call + answer
    batch = TrainBatch(
        [out],
        RankPlan(global_indices=(0,), steps=(((0,),),)),
        {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": False},
        DistillationTrainerAdapter(None),
        pack_max_length=len(out.input_ids) - 1,
        model_cfg=SimpleNamespace(),
        teacher_loss_keys=[],
        distillation_config=None,
    )
    batch.set_advantages([1.0])
    ctx = batch.materialize((0,)).full_data["seq_ctx"]
    np.testing.assert_array_equal(np.asarray(ctx.pixel_values[0]), out.mm_info["pixel_values"])
    if family == "glm":
        expected_flags = loop.processor.create_mm_token_type_ids([out.input_ids[:-1]])
        np.testing.assert_array_equal(ctx.mm_token_type_ids.numpy(), expected_flags)
    else:
        from types import MethodType

        from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeModel

        stub = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
        stub.get_vision_position_ids = MethodType(Qwen3_5MoeModel.get_vision_position_ids, stub)
        ids = torch.tensor([out.input_ids[:-1]])
        positions, _ = Qwen3_5MoeModel.get_rope_index(
            stub,
            input_ids=ids,
            mm_token_type_ids=(ids == loop._image_token_id).long(),
            image_grid_thw=torch.as_tensor(out.mm_info["image_grid_thw"]),
        )
        torch.testing.assert_close(ctx.position_ids, positions)


@pytest.mark.parametrize("family", ["glm", "qwen"])
@pytest.mark.parametrize("calls", [1, 2])
def test_real_grouped_observations_match_official_template(family, calls):
    from xtuner.v1.rl.agent_loop.multi_turn_tool_agent_loop import (
        PROFILES,
        MultiTurnToolAgentLoop,
        ToolResult,
        _TrajectoryBuffer,
    )

    env = "GLM_5_3_FLASH_PATH" if family == "glm" else "QWEN3_5_MOE_PATH"
    path = os.environ.get(env)
    if not path:
        pytest.skip(f"Set {env} to run the real template test")
    processor = AutoProcessor.from_pretrained(path, local_files_only=True, trust_remote_code=True)
    tokenizer = processor.tokenizer
    loop = object.__new__(MultiTurnToolAgentLoop)
    loop.tokenizer, loop.processor = tokenizer, processor
    loop._fmt = PROFILES["glm53" if family == "glm" else "qwen35_vl"]
    loop._image_token_id = processor.image_token_id
    loop._merge_unit = processor.image_processor.merge_size**2
    loop.final_turn_hint, loop.max_turns, loop.max_total_tokens = False, 4, None
    data = io.BytesIO()
    Image.new("RGB", (64, 64), "blue").save(data, format="PNG")
    uri = "data:image/png;base64," + base64.b64encode(data.getvalue()).decode()
    history = [
        {"role": "user", "content": "Question"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": f"id{i}", "function": {"name": f"render{i}", "arguments": {}}} for i in range(calls)
            ],
        },
    ]

    def render(messages, generation):
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation)
        return tokenizer.encode(text, add_special_tokens=False)

    prefix = render(history, False)
    if family == "qwen":
        stop = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
        assert prefix[-len(stop) :] == stop
        prefix = prefix[: -len(stop)]
    messages = history + [
        {
            "role": "tool",
            "tool_call_id": f"id{i}",
            "content": [
                {"type": "text", "text": str(i) + ("\n" if family == "qwen" else "")},
                {"type": "image_url", "image_url": {"url": uri}},
            ],
        }
        for i in range(calls)
    ]
    expected = render(messages, True)
    assert expected[: len(prefix)] == prefix
    options = (
        {"min_image_tokens": 4, "max_image_tokens": 16}
        if family == "glm"
        else {"min_pixels": 4096, "max_pixels": 16384}
    )
    buf = _TrajectoryBuffer(
        train_prompt=[], cumulative=[], prompt_image_data=[], forced_queue=[], image_processor_kwargs=options
    )
    for i in range(calls):
        loop._append_tool_result(
            buf,
            f"render{i}",
            {},
            ToolResult(str(i), image_data=uri),
            1,
            first_in_turn=i == 0,
            last_in_turn=i == calls - 1,
        )
    assert buf.cumulative == expected[len(prefix) :], (
        tokenizer.decode(buf.cumulative),
        tokenizer.decode(expected[len(prefix) :]),
    )
