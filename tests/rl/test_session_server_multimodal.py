"""Native multimodal prompts retain backend tokens and replayable image data."""

import asyncio
import base64
import io
import json
import socket
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
import ray
import torch
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from PIL import Image
from test_session_finish_integration import cpu_ray_and_tokenizer, get_store, session_actor  # noqa: F401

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
from xtuner.v1.rl.rollout.session_server import FMT_ANTHROPIC, FMT_OPENAI, SessionServer, SessionServerActor
from xtuner.v1.rl.rollout.trace_store import TokenizedSegment
from xtuner.v1.rl.rollout.worker import RolloutConfig, RolloutWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch, get_train_seq_ctx, resolve_mm_inputs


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
def test_native_snapshots_preserve_actual_tokens_and_each_branch_images(fmt, cpu_ray_and_tokenizer):  # noqa: F811
    async def scenario():
        image_history = [[image_uri()], [image_uri(), image_uri("blue")], [image_uri()]]
        path = "/v1/chat/completions" if fmt == FMT_OPENAI else "/v1/messages"
        calls = []

        async def backend(request):
            body = await request.json()
            assert body["messages"] == sent_messages[len(calls)]
            assert "input_ids" not in body and "routed_experts_start_len" not in body
            assert body["return_token_ids"] and body["return_logprob"] and body["return_routed_experts"]
            index = len(calls)
            calls.append(body)
            prompt = [10, *[token for _ in image_history[index] for token in (99, 11)]]
            output = [20 + index]
            routes = [[[row + 1]] for row in range(len(prompt))]
            fields = {
                "output_ids": output,
                "output_token_logprobs": [[-0.25, output[0]]],
                "routed_experts": routes,
            }
            if fmt == FMT_OPENAI:
                response = {
                    "choices": [
                        {
                            **fields,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": "rendered differently"},
                        }
                    ]
                }
            else:
                response = {
                    **fields,
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "rendered differently"}],
                }
            return web.json_response({"id": "external-id", "prompt_token_ids": prompt, **response})

        app = web.Application()
        app.router.add_post(path, backend)
        sid = f"native-{fmt}"
        step = 7
        sent_messages = []
        async with (
            TestServer(app) as upstream,
            session_actor(
                str(upstream.make_url("/")),
                cpu_ray_and_tokenizer,
                model_step=step,
                enable_return_routed_experts=True,
                supports_routed_experts_start_len=True,
            ) as (actor, url),
            ClientSession(trust_env=False) as client,
        ):
            request_ids = []
            for images in image_history:
                req = {**request(images), "session_id": sid, "input_ids": [7], "routed_experts_start_len": 100}
                if fmt == FMT_ANTHROPIC:
                    req["max_tokens"] = 10
                    req["messages"][0]["content"] = [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": image.split(",", 1)[1]},
                        }
                        for image in images
                    ]
                sent_messages.append(req["messages"])
                async with client.post(url + path, json=req) as response:
                    assert response.status == 200, await response.text()
                    reply = await response.json()
                assert "prompt_token_ids" not in reply
                request_ids.append(reply["id"])

            await actor.finish_agent_session.remote(sid, 2)
            store = get_store()
            exported, stats = await store.export_session.remote(
                sid, request_ids, require_routed_experts=True, return_stats=True
            )
            assert await store.release_sessions.remote([sid]) == [sid]
            assert stats["supervised_tokens"] == len(image_history)
            by_id = {part["request_ids"][0]: part for part in exported}
            for i, (rid, images) in enumerate(zip(request_ids, image_history)):
                part = by_id[rid]
                assert part["image_data"] == images
                assert part["prompt_ids"] == [10, *[token for _ in images for token in (99, 11)]]
                assert part["input_ids"] == part["prompt_ids"] + [20 + i]
                assert part["labels"] == [-100] * len(part["prompt_ids"]) + [20 + i]
                assert part["logprobs"] == [0.0] * len(part["prompt_ids"]) + [-0.25]
                assert part["response_model_steps"] == [step]
                routes = np.concatenate([await ref for ref in part["routed_experts"]])
                np.testing.assert_array_equal(routes[:, 0, 0], np.arange(len(part["input_ids"])))
                processor = SimpleNamespace(image_token_id=99, image_processor=ImageProcessor())
                states = materialize_training_segments(
                    RolloutState(message=[]), [part], score=1.0, terminal="Submitted", pack=128, processor=processor
                )
                batch = TrainBatch(
                    states,
                    RankPlan(global_indices=(0,), steps=(((0,),),)),
                    {
                        "rollout_idx": 0,
                        "use_3d_position_ids": False,
                        "pack_loss_keys": ["rollout_logprobs"],
                        "has_routed_experts": True,
                    },
                    DistillationTrainerAdapter(None),
                    pack_max_length=len(part["input_ids"]) - 1,
                    model_cfg=SimpleNamespace(),
                    teacher_loss_keys=[],
                    distillation_config=None,
                )
                pack = batch.materialize((0,)).full_data
                assert pack["seq_ctx"].input_ids.tolist() == [part["prompt_ids"]]
                assert pack["shifted_labels"].tolist() == [part["labels"][1:]]
                assert pack["rollout_logprobs"].tolist() == [part["logprobs"][1:]]
                resolve_mm_inputs(pack["seq_ctx"])
                assert pack["seq_ctx"].pixel_values.shape == (4 * len(images), 3)

    asyncio.run(scenario())


@pytest.fixture
def prefix_server(cpu_ray_and_tokenizer):  # noqa: F811
    obj = server()
    obj.multimodal_trace_image_token_id = 99
    obj.store = get_store()
    yield obj
    ray.get(obj.store.release_all.remote())


def commit_turn(obj, rid, prompt, output, req, *, step=0, routes=None):
    message = {"role": "assistant", "content": f"reply {rid}"}
    choice = {
        "output_ids": output,
        "output_token_logprobs": [[-0.25, token] for token in output],
        "finish_reason": "stop",
        "message": message,
    }
    if routes is not None:
        choice["routed_experts"] = routes
    response = {"prompt_token_ids": prompt, "choices": [choice]}
    asyncio.run(obj.on_response(response, FMT_OPENAI, req, lease=SimpleNamespace(request_id=rid, model_step=step)))
    return message


def test_multimodal_prefix_opt_in_defaults_off():
    assert RolloutConfig.model_fields["enable_multimodal_trace_prefix"].default is False
    assert server().multimodal_trace_image_token_id is None


@pytest.mark.parametrize(
    ("leases", "model_config", "error"),
    [
        (None, {"image_token_id": 99}, "request leases"),
        (True, {}, "image_token_id"),
        (True, {"image_token_id": True}, "image_token_id"),
        (True, {"image_token_id": -1}, "image_token_id"),
    ],
)
def test_multimodal_prefix_worker_requires_leases_and_image_token(tmp_path, leases, model_config, error):
    (tmp_path / "config.json").write_text(json.dumps(model_config))
    worker = SimpleNamespace(
        config=SimpleNamespace(
            enable_multimodal_trace_prefix=True, cross_weight_update_rollout=leases, model_path=tmp_path
        ),
        server_launch_spec=SimpleNamespace(accepts_rollout_requests=True),
        session_server_actor=None,
    )
    with pytest.raises(ValueError, match=error):
        RolloutWorker._start_session_server(worker)


def test_multimodal_prefix_http_shares_named_store_and_preserves_rollback(cpu_ray_and_tokenizer):  # noqa: F811
    async def scenario():
        red, blue = image_uri(), image_uri("blue")
        first_prompt = [10, 99, 11]
        second_prompt = [*first_prompt, 20, 12, 99, 13]
        prompts = iter((first_prompt, second_prompt, [*second_prompt, 24, 14]))
        calls = []

        async def backend(request):
            calls.append(await request.json())
            token = 19 + len(calls)
            return web.json_response(
                {
                    "id": "backend-id",
                    "prompt_token_ids": next(prompts),
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": f"reply {token}"},
                            "finish_reason": "stop",
                            "output_ids": [token],
                            "output_token_logprobs": [[-0.25, token]],
                        }
                    ],
                }
            )

        path = "/v1/chat/completions"
        app = web.Application()
        app.router.add_post(path, backend)
        req = {**request([red]), "session_id": "prefix-rollback"}
        async with (
            TestServer(app) as upstream,
            session_actor(
                str(upstream.make_url("/")), cpu_ray_and_tokenizer, model_step=7, multimodal_trace_image_token_id=99
            ) as (first_actor, first_url),
            session_actor(
                str(upstream.make_url("/")), cpu_ray_and_tokenizer, model_step=8, multimodal_trace_image_token_id=99
            ) as (second_actor, second_url),
            ClientSession(trust_env=False) as client,
        ):
            async with client.post(first_url + path, json=req) as resp:
                assert resp.status == 200, await resp.text()
                first = await resp.json()
            req["messages"].extend([first["choices"][0]["message"], request([blue])["messages"][0]])
            async with client.post(second_url + path, json=req) as resp:
                assert resp.status == 200, await resp.text()
                second = await resp.json()
            req["messages"].extend(
                [{"role": "assistant", "content": "edited second reply"}, {"role": "user", "content": "continue"}]
            )
            async with client.post(second_url + path, json=req) as resp:
                assert resp.status == 200, await resp.text()
                third = await resp.json()

            sid = req["session_id"]
            await first_actor.finish_agent_session.remote(sid, 2)
            await second_actor.finish_agent_session.remote(sid, 2)
            store = get_store()
            observed = [first["id"], second["id"], third["id"]]
            branches = await store.export_session.remote(sid, observed)
            assert [part["request_ids"] for part in branches] == [[first["id"], rid] for rid in observed[1:]]
            [part], stats = await store.export_session.remote(
                sid, observed, enable_last_assistant_rollback=True, return_stats=True
            )
            assert part["request_ids"] == [first["id"], third["id"]]
            assert part["prompt_ids"] == first_prompt
            assert part["response_ids"] == [20, 12, 99, 13, 24, 14, 22]
            assert part["response_model_steps"] == [7, 8, 8, 8, 8, 8, 8]
            assert part["image_data"] == [red, blue]
            assert stats["rollback_dropped_request_ids"] == [second["id"]]
            assert stats["observed_generated_tokens"] == 3
            assert stats["supervised_tokens"] == 2
            assert await store.release_sessions.remote([sid]) == [sid]

    asyncio.run(scenario())


def test_multimodal_prefix_exports_three_turns_with_route_and_image_deltas(prefix_server):
    obj = prefix_server
    obj.enable_return_routed_experts = True
    red, blue = image_uri(), image_uri("blue")
    req = request([red])
    prompt0 = [10, 99, 11]
    prompt1 = [*prompt0, 20, 12, 99, 13]
    prompt2 = [*prompt1, 21, 14]
    r0, r1, r2 = (
        np.arange(len(prompt)).reshape(-1, 1, 1) + base
        for prompt, base in ((prompt0, 100), (prompt1, 200), (prompt2, 300))
    )
    msg0 = commit_turn(obj, "r0", prompt0, [20], req, step=1, routes=r0)
    req["messages"].extend([msg0, request([blue])["messages"][0]])
    msg1 = commit_turn(obj, "r1", prompt1, [21], req, step=2, routes=r1)
    req["messages"].extend([msg1, {"role": "tool", "content": "next result"}])
    commit_turn(obj, "r2", prompt2, [22], req, step=3, routes=r2)

    [trace] = ray.get(obj.store.export_session.remote("s", ["r0", "r1", "r2"], require_routed_experts=True))
    assert trace["request_ids"] == ["r0", "r1", "r2"]
    assert trace["prompt_ids"] == prompt0
    assert trace["input_ids"] == [*prompt2, 22]
    assert trace["response_ids"] == [20, 12, 99, 13, 21, 14, 22]
    assert trace["response_model_steps"] == [1, 2, 2, 2, 2, 3, 3]
    assert trace["labels"] == [-100] * len(prompt0) + [20, -100, -100, -100, 21, -100, 22]
    assert trace["logprobs"] == [0.0] * len(prompt0) + [-0.25, 0, 0, 0, -0.25, 0, -0.25]
    assert trace["image_data"] == [red, blue]
    assert trace["image_data_in_response"]
    assert trace["finish_reason"] == "stop"
    processor = SimpleNamespace(
        image_token_id=99,
        image_processor=ImageProcessor(),
        create_mm_token_type_ids=lambda ids: [[int(token == 99) for token in ids[0]]],
    )
    [part] = materialize_training_segments(
        RolloutState(message=[]), [trace], score=1.0, terminal="Submitted", pack=128, processor=processor
    )
    assert part.train_meta.prompt_length == len(prompt0)
    assert part.train_meta.supervised_tokens == 3
    ctx = get_train_seq_ctx(
        torch.tensor([prompt2]), part.position_ids, part.mm_info, prompt_length=part.train_meta.prompt_length
    )
    packed = SequenceContext.cat([ctx])
    resolve_mm_inputs(packed)
    assert packed.mm_token_type_ids.tolist() == [[0, 1, 0, 0, 0, 1, 0, 0, 0]]
    assert packed.pixel_values.shape == (8, 3)
    route_refs = trace["routed_experts"]
    assert [part.ravel().tolist() for part in ray.get(route_refs)] == [
        [0, 100, 101],
        [102],
        [203, 204, 205],
        [206],
        [307],
        [308],
    ]
    partial = ray.get(obj.store.export_partial_training_trace.remote("s"))
    assert partial["input_ids"] == trace["input_ids"]
    assert ray.get(obj.store.release_sessions.remote(["s"])) == ["s"]
    assert ray.get(obj.store.export_partial_training_trace.remote("s"))["input_ids"] == []
    assert ray.get(route_refs[-1]).item() == 308


def test_multimodal_partial_lcp_branches_at_last_complete_response(prefix_server):
    obj = prefix_server
    req = request([image_uri()])
    initial = [10, 99, 11]
    shared = [*initial, 20]
    commit_turn(obj, "r0", initial, [20], req)
    commit_turn(obj, "r1", [*shared, 12], [21, 22], req)
    commit_turn(obj, "r2", [*shared, 12, 21, 23], [24], req)

    traces = ray.get(obj.store.export_session.remote("s", ["r0", "r1", "r2"]))
    assert [trace["request_ids"] for trace in traces] == [["r0", "r1"], ["r0", "r2"]]
    assert [trace["input_ids"] for trace in traces] == [[*shared, 12, 21, 22], [*shared, 12, 21, 23, 24]]
    assert [trace["labels"][3:] for trace in traces] == [[20, -100, 21, 22], [-100, -100, -100, -100, 24]]


def test_multimodal_same_prompt_retry_keeps_both_responses_and_rejects_duplicate_request(prefix_server):
    obj = prefix_server
    req = request([image_uri()])
    prompt = [10, 99, 11]
    commit_turn(obj, "r0", prompt, [20], req, step=1)
    commit_turn(obj, "r1", prompt, [21], req, step=2)
    with pytest.raises(ValueError, match="Conflicting trace write"):
        commit_turn(obj, "r0", [*prompt, 21, 12], [22], req, step=3)
    traces = ray.get(obj.store.export_session.remote("s", ["r0", "r1"]))
    assert [trace["request_ids"] for trace in traces] == [["r0"], ["r1"]]
    assert [trace["input_ids"] for trace in traces] == [[*prompt, 20], [*prompt, 21]]
    assert ray.get(obj.store.export_partial_training_trace.remote("s"))["input_ids"] == [*prompt, 21]


def test_multimodal_prefix_can_commit_response_without_prompt_delta(prefix_server):
    obj = prefix_server
    req = request([image_uri()])
    prompt = [10, 99, 11]
    commit_turn(obj, "r0", prompt, [20], req)
    commit_turn(obj, "r1", [*prompt, 20], [21], req)
    [trace] = ray.get(obj.store.export_session.remote("s", ["r0", "r1"]))
    assert trace["request_ids"] == ["r0", "r1"]
    assert trace["labels"] == [-100, -100, -100, 20, 21]
    assert len(ray.get(obj.store.keys.remote("s"))) == 3


def test_multimodal_identical_sampled_retries_do_not_guess_ancestor_provenance(prefix_server):
    obj = prefix_server
    req = request([image_uri()])
    prompt = [10, 99, 11]
    commit_turn(obj, "r0", prompt, [20], req, step=1)
    commit_turn(obj, "r1", prompt, [20], req, step=2)
    commit_turn(obj, "r2", [*prompt, 20, 12], [21], req, step=3)
    traces = ray.get(obj.store.export_session.remote("s", ["r0", "r1", "r2"]))
    assert [trace["request_ids"] for trace in traces] == [["r0"], ["r1"], ["r2"]]
    assert [trace["response_model_steps"] for trace in traces] == [[1], [2], [3]]


@pytest.mark.parametrize("new_images", [("blue",), ("blue", "red")])
def test_multimodal_same_tokens_with_changed_image_placement_do_not_reuse(prefix_server, new_images):
    obj = prefix_server
    prompt = [10, 99, 11]
    commit_turn(obj, "r0", prompt, [20], request([image_uri()]))
    images = [image_uri(color) for color in new_images]
    next_prompt = [*prompt, 20, 12, *([99, 13] if len(images) > 1 else [])]
    commit_turn(obj, "r1", next_prompt, [21], request(images))
    first, second = ray.get(obj.store.export_session.remote("s", ["r0", "r1"]))
    assert first["request_ids"] == ["r0"] and second["request_ids"] == ["r1"]
    assert first["image_data"] == [image_uri()] and second["image_data"] == images
    assert second["labels"] == [-100] * len(next_prompt) + [21]


def test_multimodal_prefix_is_session_local(prefix_server):
    obj = prefix_server
    req = request([image_uri()])
    prompt = [10, 99, 11]
    commit_turn(obj, "r0", prompt, [20], req)
    second_prompt = [*prompt, 20, 12]
    commit_turn(obj, "r0", second_prompt, [21], {**req, "session_id": "other"})
    [first] = ray.get(obj.store.export_session.remote("s", ["r0"]))
    [second] = ray.get(obj.store.export_session.remote("other", ["r0"]))
    assert first["input_ids"] == [*prompt, 20]
    assert second["prompt_ids"] == second_prompt
    assert second["labels"] == [-100] * len(second_prompt) + [21]


def test_multimodal_unmatched_image_spans_fail_before_trace_commit(prefix_server):
    obj = prefix_server
    req = request([image_uri(), image_uri("blue")])
    with pytest.raises(ValueError, match="image token spans"):
        commit_turn(obj, "r0", [10, 99, 99, 11], [20], req)
    assert ray.get(obj.store.list_sessions.remote()) == []


def test_multimodal_address_collision_preserves_existing_text_trace(prefix_server):
    obj = prefix_server
    key = "native-mm-prefix:"
    ray.get(obj.store.insert.remote("s", key, TokenizedSegment(text=key, token_ids=[10])))
    with pytest.raises(ValueError, match="Conflicting trace write"):
        commit_turn(obj, "r0", [10, 99, 11], [20], request([image_uri()]))
    assert ray.get(obj.store.keys.remote("s")) == [key]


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
    source = RolloutState(
        message=[], extra_fields={"train_prompt_ids": [10, 11], "image_processor_kwargs": {"max_pixels": 42}}
    )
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
        assert payload["image_data"] == data["image_data"]
        assert "mm_processor_kwargs" not in payload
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
    state = RolloutState(
        message=[],
        mm_info=original_mm_info,
        position_ids=np.zeros((3, 1, 3)),
        extra_fields={"image_data": original_images, "train_prompt_ids": [10, 99, 11]},
    )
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
    assert parts[0].mm_info is None
    assert parts[0].position_ids is None
    assert "image_data" not in parts[0].extra_fields
    assert "train_prompt_ids" not in parts[0].extra_fields
    assert parts[0].train_meta.prompt_length == len(trace["prompt_ids"])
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


@pytest.mark.parametrize("counts", [(8, 4), (4, 8)])
def test_image_training_info_checks_each_image_span(counts):
    processor = SimpleNamespace(
        image_token_id=99,
        image_processor=Mock(
            merge_size=2,
            return_value={
                "pixel_values": torch.ones((48, 3)),
                "image_grid_thw": torch.tensor([[1, 4, 8], [1, 4, 4]]),
            },
        ),
    )
    images = [image_uri(), image_uri("blue")]
    input_ids = [10, *[99] * counts[0], 11, *[99] * counts[1], 12]
    assert input_ids.count(99) == 12
    if counts == (4, 8):
        with pytest.raises(ValueError, match="per-image token counts.*4, 8.*8, 4"):
            image_training_info(processor, images, input_ids)
    else:
        info, positions = image_training_info(processor, images, input_ids)
        assert info["num_img_tokens"] == [32, 16]
        assert info["image_grid_thw"].tolist() == [[1, 4, 8], [1, 4, 4]]
        assert positions is None


def anthropic_stream_sse(prompt, output, routes=None, *, text="ok", include_prompt_ids=True):
    """SSE body shaped like the patched LMDeploy ``/v1/messages`` adapter.

    ``prompt_token_ids`` rides the ``message_start`` event top level (emitted
    once), ``output_ids`` / ``output_token_logprobs`` ride
    ``content_block_delta``, and ``routed_experts`` rides ``message_delta``.
    """
    start = {
        "type": "message_start",
        "message": {
            "id": "msg_backend",
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": "test",
            "usage": {"input_tokens": len(prompt), "output_tokens": 0},
        },
    }
    if include_prompt_ids:
        start["prompt_token_ids"] = prompt
    if routes is not None and hasattr(routes, "tolist"):
        routes = routes.tolist()
    events = [
        ("message_start", start),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
                "output_ids": output,
                "output_token_logprobs": [[-0.25, token] for token in output],
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": len(output)},
                "routed_experts": routes,
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]
    return "".join(f"event: {name}\ndata: {json.dumps(payload)}\n\n" for name, payload in events).encode()


def anthropic_request(images):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "read"},
                *[
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": image.split(",", 1)[1]},
                    }
                    for image in images
                ],
            ],
        }
    ]
    return {"session_id": "s", "model": "test", "max_tokens": 16, "messages": messages}


@asynccontextmanager
async def ungated_session_actor(backend_url, tokenizer_path, **options):
    """Serve a SessionServer without the cross-weight request gate.

    The gate itself still rejects streamed traced generation, so streaming
    turns are only reachable through a gate-less server.
    """
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    actor = ray.remote(num_cpus=0, num_gpus=0, max_restarts=0)(SessionServerActor).remote(
        backend_url, tokenizer_path, "127.0.0.1", port, 10, **options
    )
    url = await actor.start.remote()
    try:
        yield url
    finally:
        await actor.stop.remote()
        ray.kill(actor, no_restart=True)


def commit_stream_turn(obj, rid, prompt, output, req, *, step=0, routes=None, text="ok"):
    """Trace one streamed turn: aggregate adapter-shaped SSE, then commit."""
    response = SessionServer._parse_stream_response(anthropic_stream_sse(prompt, output, routes, text=text), FMT_ANTHROPIC)
    asyncio.run(obj.on_response(response, FMT_ANTHROPIC, req, lease=SimpleNamespace(request_id=rid, model_step=step)))


def test_anthropic_stream_aggregator_recovers_prompt_token_ids():
    payload = SessionServer._parse_stream_response(
        anthropic_stream_sse([10, 99, 11], [20], [[[1]], [[2]], [[3]]]), FMT_ANTHROPIC
    )

    assert payload["prompt_token_ids"] == [10, 99, 11]
    assert payload["output_ids"] == [20]
    assert payload["output_token_logprobs"] == [[-0.25, 20]]
    assert payload["routed_experts"] == [[[1]], [[2]], [[3]]]
    assert payload["stop_reason"] == "end_turn"
    assert payload["content"] == [{"type": "text", "text": "ok"}]


def test_anthropic_stream_aggregator_leaves_prompt_token_ids_absent_when_unsent():
    payload = SessionServer._parse_stream_response(
        anthropic_stream_sse([10, 99, 11], [20], include_prompt_ids=False), FMT_ANTHROPIC
    )

    assert payload["prompt_token_ids"] is None


def test_openai_stream_aggregator_recovers_prompt_token_ids():
    chunks = [
        {
            "id": "chatcmpl-backend",
            "model": "test",
            "prompt_token_ids": [10, 99, 11],
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        },
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "ok"},
                    "output_ids": [20],
                    "output_token_logprobs": [[-0.25, 20]],
                    "finish_reason": None,
                }
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]
    raw = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"

    payload = SessionServer._parse_stream_response(raw.encode(), FMT_OPENAI)

    assert payload["prompt_token_ids"] == [10, 99, 11]
    assert payload["choices"][0]["output_ids"] == [20]
    assert payload["choices"][0]["output_token_logprobs"] == [[-0.25, 20]]
    assert payload["choices"][0]["finish_reason"] == "stop"


def test_request_with_images_allows_stream_generation():
    obj = server()
    forwarded = asyncio.run(obj.on_request({**request([image_uri()]), "stream": True}, FMT_OPENAI))

    assert forwarded["stream"] is True
    assert forwarded["return_token_ids"] and forwarded["return_logprob"]


def test_streamed_multimodal_turn_without_prompt_ids_fails_before_commit(prefix_server):
    obj = prefix_server
    response = SessionServer._parse_stream_response(
        anthropic_stream_sse([10, 99, 11], [20], include_prompt_ids=False), FMT_ANTHROPIC
    )
    with pytest.raises(RuntimeError, match="actual prompt_token_ids"):
        asyncio.run(
            obj.on_response(
                response, FMT_ANTHROPIC, anthropic_request([image_uri()]), lease=SimpleNamespace(request_id="r0", model_step=0)
            )
        )
    assert ray.get(obj.store.list_sessions.remote()) == []


def test_anthropic_stream_multimodal_trace_commits(cpu_ray_and_tokenizer):  # noqa: F811
    async def scenario():
        image = image_uri()
        prompt = [10, 99, 11]
        output = [20]
        forwarded_bodies = []

        async def backend(request):
            forwarded_bodies.append(await request.json())
            return web.Response(
                status=200,
                headers={"Content-Type": "text/event-stream"},
                body=anthropic_stream_sse(prompt, output, [[[1]], [[2]], [[3]]]),
            )

        app = web.Application()
        app.router.add_post("/v1/messages", backend)
        sid = "stream-mm"
        # Claude Code shape: a tool_result block whose content carries a
        # base64 image, sent with stream=True.
        req = {
            "session_id": sid,
            "model": "test",
            "max_tokens": 16,
            "stream": True,
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "toolu_1", "name": "view", "input": {"target": "/x.png"}}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "toolu_1",
                            "content": [
                                {
                                    "type": "image",
                                    "source": {"type": "base64", "media_type": "image/png", "data": image.split(",", 1)[1]},
                                },
                                {"type": "text", "text": "screenshot"},
                            ],
                        }
                    ],
                },
            ],
        }
        async with (
            TestServer(app) as upstream,
            ungated_session_actor(
                str(upstream.make_url("/")), cpu_ray_and_tokenizer, enable_return_routed_experts=True
            ) as url,
            ClientSession(trust_env=False) as client,
        ):
            async with client.post(url + "/v1/messages", json=req) as response:
                assert response.status == 200, await response.text()
                assert response.content_type == "text/event-stream"
                body = (await response.read()).decode()

        # The whole turn is relayed, and [DONE] is only appended after the
        # trace commit succeeded — a failed trace would emit an error event.
        assert "event: message_start" in body and "event: message_stop" in body
        assert body.rstrip().endswith("data: [DONE]")
        assert "event: error" not in body and "SessionServer" not in body
        # The client never asked for token IDs, so extensions stay stripped.
        assert "prompt_token_ids" not in body

        forwarded = forwarded_bodies[0]
        assert forwarded["stream"] is True
        assert forwarded["return_token_ids"] and forwarded["return_logprob"] and forwarded["return_routed_experts"]
        assert forwarded["messages"] == req["messages"]

        store = get_store()
        keys = sorted(await store.keys.remote(sid), key=len)
        assert len(keys) == 2 and keys[0].startswith("native-mm:")
        _, nodes = await store.search.remote(sid, keys[1])
        prompt_segment, response_segment = (node.value for node in nodes)
        assert prompt_segment.token_ids == prompt
        assert prompt_segment.image_data == [image]
        assert response_segment.token_ids == output
        assert response_segment.logprobs == [-0.25]
        np.testing.assert_array_equal(ray.get(response_segment.expert_key), [[[3]]])
        assert await store.release_sessions.remote([sid]) == [sid]

    asyncio.run(scenario())


def test_multimodal_prefix_stream_turns_commit_delta_images(prefix_server):
    obj = prefix_server
    obj.enable_return_routed_experts = True
    red, blue = image_uri(), image_uri("blue")
    req = anthropic_request([red])
    prompt0 = [10, 99, 11]
    prompt1 = [*prompt0, 20, 12, 99, 13]
    r0 = np.arange(3).reshape(-1, 1, 1) + 100
    r1 = np.arange(7).reshape(-1, 1, 1) + 200
    commit_stream_turn(obj, "r0", prompt0, [20], req, step=1, routes=r0)
    req["messages"].append({"role": "assistant", "content": [{"type": "text", "text": "ok"}]})
    req["messages"].extend(anthropic_request([blue])["messages"])
    # The second streamed turn matches the first prompt and only commits the
    # delta tokens plus the new image (delta_images=1).
    commit_stream_turn(obj, "r1", prompt1, [21], req, step=2, routes=r1)

    [trace] = ray.get(obj.store.export_session.remote("s", ["r0", "r1"]))
    assert trace["request_ids"] == ["r0", "r1"]
    assert trace["prompt_ids"] == prompt0
    assert trace["input_ids"] == [*prompt1, 21]
    assert trace["labels"] == [-100] * len(prompt0) + [20, -100, -100, -100, 21]
    assert trace["logprobs"] == [0.0] * len(prompt0) + [-0.25, 0, 0, 0, -0.25]
    assert trace["image_data"] == [red, blue]
    assert ray.get(obj.store.release_sessions.remote(["s"])) == ["s"]
