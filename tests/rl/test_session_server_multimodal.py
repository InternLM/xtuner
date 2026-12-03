"""Native multimodal prompts retain backend tokens and replayable image data."""

import asyncio
import base64
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import httpx
import pytest
import ray
import torch
from PIL import Image

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import materialize_training_segments
from xtuner.v1.rl.distillation import (
    DistillationTrainerAdapter,
    RolloutTeacherClient,
    RolloutTeacherConfig,
    TeacherTargetConfig,
)
from xtuner.v1.rl.rollout.multimodal import collect_image_data, image_training_info
from xtuner.v1.rl.rollout.session_server import FMT_ANTHROPIC, FMT_OPENAI, SessionServer
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch, get_train_seq_ctx, resolve_mm_inputs


@pytest.fixture(scope="module")
def cpu_ray():
    ray.init(
        address="local",
        num_cpus=1,
        num_gpus=0,
        include_dashboard=False,
        _temp_dir="/tmp/ray-native-images-" + uuid4().hex[:8],
        log_to_driver=False,
    )
    yield
    ray.shutdown()


def image_uri(color="red"):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def request(images):
    return {
        "session_id": "s",
        "model": "test",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "read"},
                    *[{"type": "image_url", "image_url": {"url": image}} for image in images],
                ],
            }
        ],
    }


def server():
    obj = SessionServer.__new__(SessionServer)
    obj.tokenizer = Mock()
    obj.stop_word = "<eos>"
    obj.enable_return_routed_experts = False
    return obj


class ImageProcessor:
    merge_size = 2

    def __call__(self, *, images, return_tensors):
        return {
            "pixel_values": torch.ones((4 * len(images), 3)),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * len(images)),
        }


def test_request_keeps_images_and_strips_incompatible_offsets():
    obj = server()
    original = {**request([image_uri()]), "input_ids": [7], "routed_experts_start_len": 100}
    forwarded = asyncio.run(obj.on_request(original, FMT_OPENAI))
    assert forwarded["messages"] == original["messages"]
    assert "input_ids" not in forwarded and "routed_experts_start_len" not in forwarded
    assert forwarded["return_token_ids"] and forwarded["return_logprob"]
    obj.tokenizer.apply_chat_template.assert_not_called()


@pytest.mark.parametrize("fmt", [FMT_OPENAI, FMT_ANTHROPIC])
def test_native_snapshots_preserve_actual_tokens_and_each_branch_images(fmt, cpu_ray):
    obj = server()
    obj.store = RolloutTraceStore.remote()
    for i, images in enumerate(([image_uri()], [image_uri(), image_uri("blue")], [image_uri()])):
        req = request(images)
        if fmt == FMT_ANTHROPIC:
            obj.__dict__["_merge_anthropic_system"] = False
            req["max_tokens"] = 10
            req["messages"][0]["content"] = [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": image.split(",", 1)[1]},
                }
                for image in images
            ]
        prompt = [10, *[99] * len(images), 11]
        output = [20 + i]
        fields = {"output_ids": output, "output_token_logprobs": [[-0.25, output[0]]]}
        if fmt == FMT_OPENAI:
            response = {
                "prompt_token_ids": prompt,
                "choices": [
                    {
                        **fields,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "rendered differently"},
                    }
                ],
            }
        else:
            response = {
                **fields,
                "prompt_token_ids": prompt,
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "rendered differently"}],
            }
        rid = f"r{i}"
        asyncio.run(obj.on_response(response, fmt, req, lease=SimpleNamespace(request_id=rid, model_step=i)))
        obj.tokenizer.encode.assert_not_called()
    exported = ray.get(obj.store.export_session.remote("s", ["r0", "r1", "r2"]))
    ray.kill(obj.store)
    by_id = {part["request_ids"][0]: part for part in exported}
    for i, part in enumerate((by_id["r0"], by_id["r1"], by_id["r2"])):
        assert len(part["image_data"]) == (1, 2, 1)[i]
        assert part["prompt_ids"] == [10, *[99] * (1, 2, 1)[i], 11]
        assert part["input_ids"] == part["prompt_ids"] + [20 + i]
        assert part["labels"] == [-100] * len(part["prompt_ids"]) + [20 + i]
        assert part["logprobs"][-1] == -0.25
        assert part["response_model_steps"] == [i]


def test_missing_backend_prompt_ids_fails_before_commit():
    obj = server()
    response = {"choices": [{"message": {"role": "assistant", "content": "ok"}, "output_ids": [1]}]}
    with pytest.raises(RuntimeError, match="actual prompt_token_ids"):
        asyncio.run(obj.on_response(response, FMT_OPENAI, request([image_uri()])))


@pytest.mark.parametrize("qwen_positions", [False, True])
def test_replay_builds_training_pixels_without_retokenizing(qwen_positions, monkeypatch):
    monkeypatch.setenv("XTUNER_USE_LMDEPLOY", "1")
    monkeypatch.setenv("XTUNER_USE_SGLANG", "0")
    monkeypatch.setenv("XTUNER_USE_VLLM", "0")
    proc = SimpleNamespace(
        image_token_id=99,
        image_processor=ImageProcessor(),
        create_mm_token_type_ids=lambda ids: [[int(x == 99) for x in ids[0]]],
    )
    if qwen_positions:
        proc.vision_start_token_id = 10
        proc.video_token_id = 98
    data = {
        "prompt_ids": [10, 99, 11],
        "response_ids": [20, 21, 22],
        "input_ids": [10, 99, 11, 20, 21, 22],
        "labels": [-100, -100, -100, 20, 21, 22],
        "logprobs": [0.0, 0.0, 0.0, -0.3, -0.3, -0.3],
        "routed_experts": None,
        "response_model_steps": [2, 2, 2],
        "request_ids": ["r"],
        "finish_reason": "stop",
        "image_data": [image_uri()],
    }
    monkeypatch.setattr(ray, "put", lambda value: value)
    source = RolloutState(message=[], extra_fields={"train_prompt_ids": [10, 11]})
    state = materialize_training_segments(source, [data], score=1.0, terminal="Submitted", pack=128, processor=proc)[0]
    assert state.mm_info["pixel_values"].shape == (4, 3)
    assert state.extra_fields["train_prompt_ids"] == data["prompt_ids"]
    assert state.train_meta.prompt_length == len(data["prompt_ids"])
    batch = TrainBatch(
        [state],
        RankPlan(global_indices=(0,), steps=(((0,),),)),
        {
            "rollout_idx": 0,
            "use_3d_position_ids": qwen_positions,
            "pack_loss_keys": [],
            "has_routed_experts": False,
        },
        DistillationTrainerAdapter(None),
        pack_max_length=8,
        model_cfg=SimpleNamespace(),
        teacher_loss_keys=[],
        distillation_config=None,
    )
    seq_ctx = batch.materialize((0,)).full_data["seq_ctx"]
    assert state.mm_info["mm_token_type_ids"].tolist() == [[0, 1, 0]]
    assert seq_ctx.mm_token_type_ids.tolist() == [[0, 1, 0, 0, 0, 0, 0, 0]]
    assert state.extra_fields["image_data"] == data["image_data"]
    if qwen_positions:
        assert state.position_ids.shape == (3, 1, 3)
        assert state.train_meta.position_layout == "mrope_3d"
    else:
        assert state.position_ids is None
        assert state.train_meta.position_layout == "1d"

    def respond(request):
        payload = json.loads(request.content)
        assert payload["input_ids"] == data["input_ids"]
        assert payload["logprob_start_len"] == len(data["prompt_ids"]) - 1
        return httpx.Response(
            200,
            json={
                "meta_info": {
                    "prompt_tokens": len(data["input_ids"]),
                    "input_token_logprobs": [[-0.5, 20], [-0.6, 21], [-0.7, 22]],
                }
            },
        )

    async def score():
        client = RolloutTeacherClient(
            RolloutTeacherConfig(
                name="test",
                endpoints=["http://teacher.test"],
                enable_prefix_caching=True,
                max_retry_per_sample=0,
            ),
            TeacherTargetConfig(mode="sampled_token"),
        )
        await client.aclose()
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client._client:
            return await client.compute_logprobs(state)

    asyncio.run(score())
    assert state.teacher_targets is not None
    assert state.teacher_targets.tokens == data["response_ids"]
    assert state.teacher_targets.logprobs == [-0.5, -0.6, -0.7]
    store = {}

    def put(value):
        ref = ray.ObjectRef.from_random()
        store[ref] = value
        return ref

    monkeypatch.setattr(ray, "put", put)
    monkeypatch.setattr(ray, "get", lambda refs: [store[ref] for ref in refs])
    parts = materialize_training_segments(
        RolloutState(message=[]), [data], score=1.0, terminal="Submitted", pack=128, processor=proc
    )
    assert isinstance(parts[0].mm_info["pixel_values"], ray.ObjectRef)
    ctx = get_train_seq_ctx(
        torch.tensor([parts[0].input_ids[:-1]]),
        parts[0].position_ids,
        multimodal_train_info=parts[0].mm_info,
        prompt_length=parts[0].train_meta.prompt_length,
    )
    packed = SequenceContext.cat([ctx, ctx])
    resolve_mm_inputs(packed)
    torch.testing.assert_close(packed.pixel_values, torch.from_numpy(state.mm_info["pixel_values"]).repeat(2, 1))
    with pytest.raises(ValueError, match="token count"):
        image_training_info(proc, data["image_data"], [10, 11, 20])
    with pytest.raises(ValueError, match="require a multimodal HF processor"):
        materialize_training_segments(
            RolloutState(message=[]), [data], score=1.0, terminal="Submitted", pack=128, processor=None
        )


def test_text_retry_does_not_inherit_image_fields():
    original_images = [image_uri()]
    original_mm_info = {"mm_token_type_ids": torch.tensor([[0, 1, 0]]).numpy()}
    state = RolloutState(message=[], mm_info=original_mm_info, extra_fields={"image_data": original_images})
    trace = {
        "prompt_ids": [10, 11],
        "response_ids": [20, 21],
        "input_ids": [10, 11, 20, 21],
        "labels": [-100, -100, 20, 21],
        "logprobs": [0.0, 0.0, -0.3, -0.3],
        "routed_experts": None,
        "response_model_steps": [2, 2],
        "request_ids": ["r"],
        "finish_reason": "stop",
    }
    parts = materialize_training_segments(state, [trace], score=1.0, terminal="Submitted", pack=128)
    assert parts[0].mm_info is None and "image_data" not in parts[0].extra_fields
    assert state.mm_info["mm_token_type_ids"].tolist() == [[0, 1, 0]]
    assert state.extra_fields["image_data"] == original_images


def test_external_images_are_not_silently_exported_as_sandbox_paths():
    with pytest.raises(ValueError, match="embedded"):
        collect_image_data(request(["file:///workspace/image.png"])["messages"])


def test_prompt_ids_are_hidden_from_unrequested_client_metadata():
    obj = server()
    for fmt in (FMT_OPENAI, FMT_ANTHROPIC):
        clean = obj._build_data_cleaner(
            fmt, orig_return_logprob=False, orig_return_token_ids=False, orig_return_routed_experts=False
        )
        payload = {"prompt_token_ids": [99]}
        assert clean(payload) and "prompt_token_ids" not in payload
