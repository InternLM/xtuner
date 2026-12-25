"""Real SessionServer, Ray trace store and controller control-plane calls."""

import asyncio
import socket
from contextlib import asynccontextmanager
from uuid import uuid4

import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TaskInput
from xtuner.v1.rl.rollout.controller import ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS, RolloutController
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from xtuner.v1.rl.rollout.session_server import SessionServerActor
from xtuner.v1.rl.rollout.trace_store import get_store
from xtuner.v1.rl.rollout.worker import RolloutWorkerInitResult
from xtuner.v1.rl.rollout.worker_registry import RolloutWorkerRegistry
from xtuner.v1.rl.trace import get_trace_env_vars


@pytest.fixture(scope="module")
def cpu_ray_and_tokenizer(tmp_path_factory):
    path = tmp_path_factory.mktemp("session-tokenizer")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "ok": 2}, unk_token="<unk>")),
        unk_token="<unk>",
        eos_token="<eos>",
    )
    tokenizer.chat_template = "{% for message in messages %}<{{message['role']}}>{{message['content'] or ''}}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
    tokenizer.save_pretrained(path)
    ray.init(
        address="local",
        num_cpus=2,
        num_gpus=0,
        include_dashboard=False,
        _temp_dir="/tmp/ray-session-" + uuid4().hex[:8],
        log_to_driver=False,
    )
    # The driver owns this shared service; stopping a model SessionServer must
    # not also kill the trace actor it happened to create first.
    get_store()
    yield str(path)
    ray.shutdown()
    # The module caches a process-local actor handle; this fixture owns the
    # cluster whose lifetime has just ended.
    from xtuner.v1.rl.rollout import trace_store

    trace_store._handle_cache = None


@asynccontextmanager
async def session_actor(backend_url, tokenizer, *, request_timeout=2, model_step=0, **options):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    trace_env = get_trace_env_vars()
    runtime_env = {"env_vars": trace_env} if trace_env else None
    actor = ray.remote(num_cpus=0, num_gpus=0, max_restarts=0, runtime_env=runtime_env)(SessionServerActor).remote(
        backend_url,
        tokenizer,
        "127.0.0.1",
        port,
        request_timeout,
        cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(wait_timeout=2),
        **options,
    )
    url = await actor.start.remote()
    await actor.seal_requests.remote(1)
    await actor.install_request_version.remote(1, model_step)
    await actor.reopen_requests.remote(1)
    try:
        yield actor, url
    finally:
        await actor.stop.remote()
        ray.kill(actor, no_restart=True)


def controller_for(server, url):
    @ray.remote(num_cpus=0, num_gpus=0)
    class ExternalModelWorker:
        def get_session_server(self):
            return server

    worker = ExternalModelWorker.remote()
    process = RolloutServerProcess(0, (0,), (0,))
    registry = RolloutWorkerRegistry(rollout_topology=RolloutTopology((RolloutEngine((0,), "unused", (process,)),)))
    registry.register_started_servers(
        init_results=[RolloutWorkerInitResult(0, "external-model", url)], workers_by_rank=[worker]
    )
    # Provisioning GPUs belongs to the external model fixture; the actual
    # registry, controller method, server actor and trace store remain real.
    controller = RolloutController.__new__(RolloutController)
    controller.registry, controller.proxy_manager = registry, None
    return controller, worker


def test_controller_finish_waits_for_backend_and_trace_before_retiring_http(cpu_ray_and_tokenizer):
    async def scenario():
        seen, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def backend(request):
            calls.append(await request.json())
            seen.set()
            await release.wait()
            return web.json_response(
                {
                    "id": "backend-id",
                    "model": "test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                            "output_ids": [2],
                            "output_token_logprobs": [[-0.25, 2]],
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")).rstrip("/"), cpu_ray_and_tokenizer) as (actor, url),
        ):
            controller, worker = controller_for(actor, url)
            await worker.get_session_server.remote()
            async with ClientSession(trust_env=False) as client:
                pending = asyncio.create_task(
                    client.post(
                        url + "/v1/chat/completions",
                        json={
                            "model": "test",
                            "session_id": "attempt",
                            "messages": [{"role": "user", "content": "hi"}],
                            "max_tokens": 8,
                        },
                    )
                )
                try:
                    await asyncio.wait_for(seen.wait(), 15)
                    finishing = asyncio.create_task(controller.finish_agent_session("attempt", 2))
                    await asyncio.sleep(0.05)
                    assert not finishing.done()
                    release.set()
                    response = await pending
                    payload = await response.json()
                    assert response.status == 200
                    await finishing
                    trace = await get_store().export_training_trace.remote(
                        "attempt",
                        messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                        expected_request_ids=[payload["id"]],
                    )
                    assert trace["response_ids"] == [2]
                    assert trace["logprobs"][-1] == -0.25
                    assert trace["response_model_steps"] == [0]
                    late = await client.post(
                        url + "/v1/chat/completions",
                        json={
                            "model": "test",
                            "session_id": "attempt",
                            "messages": [{"role": "user", "content": "late"}],
                        },
                    )
                    assert late.status == 410
                    assert len(calls) == 1
                finally:
                    release.set()
                    await asyncio.gather(pending, return_exceptions=True)
                    ray.kill(worker, no_restart=True)

    asyncio.run(scenario())


def test_controller_cannot_confirm_settlement_without_any_session_server(cpu_ray_and_tokenizer):
    async def scenario():
        controller, worker = controller_for(None, "no-session-server")
        await worker.get_session_server.remote()
        try:
            with pytest.raises(RuntimeError, match="MODEL_UNSETTLED"):
                await controller.finish_agent_session("attempt", 1)
        finally:
            ray.kill(worker, no_restart=True)

    asyncio.run(scenario())


def test_http_commits_different_text_branches_and_exports_observed_trie_paths(cpu_ray_and_tokenizer):
    async def scenario():
        calls = []

        async def backend(request):
            calls.append(await request.json())
            token = 2 + len(calls)
            return web.json_response(
                {
                    "id": "backend-id",
                    "model": "test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": chr(96 + len(calls))},
                            "finish_reason": "length" if len(calls) == 1 else "stop",
                            "output_ids": [token],
                            "output_token_logprobs": [[-0.25, token]],
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")).rstrip("/"), cpu_ray_and_tokenizer) as (actor, url),
            ClientSession(trust_env=False) as client,
        ):
            body = {"model": "test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
            ids = []
            for _ in range(2):
                response = await client.post(url + "/sessions/branches/v1/chat/completions", json=body)
                assert response.status == 200, await response.text()
                ids.append((await response.json())["id"])
                if len(ids) == 1:
                    first = await get_store().export_session.remote("branches", ids)
                    assert first[0]["finish_reason"] == "length"
            # Resume the first branch: cached sampled token 3 must survive,
            # rather than choosing the later branch or retokenizing "a".
            body["messages"] += [{"role": "assistant", "content": "a"}, {"role": "user", "content": "again"}]
            response = await client.post(url + "/sessions/branches/v1/chat/completions", json=body)
            assert response.status == 200, await response.text()
            ids.append((await response.json())["id"])
            await actor.finish_agent_session.remote("branches", 2)
            traces = await get_store().export_session.remote("branches", ids)
            assert isinstance(traces, list), traces
            # P0-a 1 TurnNode = 1 次生成：同 prompt 独立采样 id1 为根兄弟，不再共享 prompt-only ancestor。
            assert [trace["request_ids"] for trace in traces] == [[ids[0], ids[2]], [ids[1]]]
            assert traces[0]["input_ids"][-1] == 5
            assert 3 in calls[2]["input_ids"]
            assert traces[1]["response_ids"] == [4]
            assert traces[0]["finish_reason"] == "stop"
            assert traces[0]["logprobs"][-1] == -0.25
            await get_store().release_sessions.remote(["branches"])

    asyncio.run(scenario())


def test_http_same_full_text_writes_coexist_as_independent_siblings(cpu_ray_and_tokenizer):
    async def scenario():
        calls = []

        async def backend(request):
            calls.append(await request.json())
            token = 2 + len(calls)
            return web.json_response(
                {
                    "id": "backend-id",
                    "model": "test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                            "output_ids": [token],
                            "output_token_logprobs": [[-0.25, token]],
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")), cpu_ray_and_tokenizer) as (actor, url),
            ClientSession(trust_env=False) as client,
        ):
            body = {"model": "test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
            first = await client.post(url + "/sessions/conflict/v1/chat/completions", json=body)
            assert first.status == 200, await first.text()
            rid = (await first.json())["id"]
            second = await client.post(url + "/sessions/conflict/v1/chat/completions", json=body)
            assert second.status == 200, await second.text()
            rid2 = (await second.json())["id"]
            await actor.finish_agent_session.remote("conflict", 2)
            traces = await get_store().export_session.remote("conflict", [rid, rid2])
            assert len(traces) == 2
            assert [trace["request_ids"] for trace in traces] == [[rid], [rid2]]
            assert [trace["response_ids"] for trace in traces] == [[3], [4]]
            assert len(calls) == 2
            await get_store().release_sessions.remote(["conflict"])

    asyncio.run(scenario())


def test_http_empty_response_keeps_real_input_and_no_supervised_tokens(cpu_ray_and_tokenizer):
    async def scenario():
        calls = []

        async def backend(request):
            calls.append(await request.json())
            return web.json_response(
                {
                    "id": "backend-id",
                    "model": "test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": ""},
                            "finish_reason": "stop",
                            "output_ids": [],
                            "output_token_logprobs": [],
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")), cpu_ray_and_tokenizer) as (actor, url),
            ClientSession(trust_env=False) as client,
        ):
            body = {"model": "test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
            response = await client.post(url + "/sessions/empty-turn/v1/chat/completions", json=body)
            assert response.status == 200, await response.text()
            rid = (await response.json())["id"]
            # Independent sample at the same full text becomes a sibling empty turn.
            repeated = await client.post(url + "/sessions/empty-turn/v1/chat/completions", json=body)
            assert repeated.status == 200, await repeated.text()
            rid2 = (await repeated.json())["id"]
            await actor.finish_agent_session.remote("empty-turn", 2)
            traces = await get_store().export_session.remote("empty-turn", [rid, rid2])
            assert len(traces) == 2
            assert [trace["request_ids"] for trace in traces] == [[rid], [rid2]]
            for trace, call in zip(traces, calls):
                assert trace["input_ids"] == call["input_ids"]
                assert trace["prompt_ids"] == call["input_ids"]
                assert trace["response_ids"] == trace["response_model_steps"] == []
                assert all(label == -100 for label in trace["labels"])
            assert len(calls) == 2
            await get_store().release_sessions.remote(["empty-turn"])

    asyncio.run(scenario())


@pytest.mark.parametrize("template", [{}, {"enable_thinking": False}, {"enable_thinking": True}])
def test_bridge_template_controls_real_tokens_and_preserves_multiturn_trace(cpu_ray_and_tokenizer, tmp_path, template):
    from mini_agent import HarnessLimits, HarnessSpec, ModelSettings, SequenceLimits, WorkerRequest
    from mini_agent.bridge import SessionBridge
    from tokenizers.pre_tokenizers import Whitespace

    tokenizer = Tokenizer(
        WordLevel({"<unk>": 0, "<eos>": 1, "ok": 2, "THINK": 3, "PLAIN": 4, "raw1": 5, "raw2": 6}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>")
    tokenizer.chat_template = (
        "{{ 'PLAIN' if enable_thinking is defined and not enable_thinking else 'THINK' }} "
        "{% for m in messages %}<{{ m['role'] }}>{{ m['content'] or '' }}{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    tokenizer.save_pretrained(tmp_path)

    async def scenario():
        calls = []

        async def backend(request):
            calls.append(await request.json())
            token = 4 + len(calls)
            return web.json_response(
                {
                    "id": "backend-id",
                    "object": "chat.completion",
                    "model": "test",
                    "created": 0,
                    "usage": {"prompt_tokens": len(calls[-1]["input_ids"]), "completion_tokens": 1},
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "output_ids": [token],
                            "output_token_logprobs": [[-0.25, token]],
                            "message": {"role": "assistant", "content": "ok"},
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        sid = "template-" + uuid4().hex
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")), str(tmp_path)) as (actor, url),
        ):
            request = WorkerRequest(
                str(tmp_path),
                "solve",
                HarnessSpec("mini_swe"),
                ModelSettings(url, sid, "test", {}, SequenceLimits(4096, 4096, 100), template=template),
                HarnessLimits(30, 5),
            )
            messages = [{"role": "user", "content": "hi"}]
            try:
                async with SessionBridge(request, "chat") as bridge:
                    first = await bridge.generate({"messages": messages})
                    history = [*messages, first["choices"][0]["message"]]
                    second_messages = [*history, {"role": "user", "content": "again"}]
                    second = await bridge.generate({"messages": second_messages})
                expected = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=False, **template
                )
                assert calls[0]["input_ids"] == expected
                assert expected[0] == (4 if template.get("enable_thinking") is False else 3)
                completed_text = tokenizer.apply_chat_template(history, tokenize=False, **template).rstrip()
                next_text = tokenizer.apply_chat_template(
                    second_messages, tokenize=False, add_generation_prompt=True, **template
                )
                delta = tokenizer.encode(next_text[len(completed_text) :], add_special_tokens=False)
                # The rendered "ok" token differs from the actual sampled token 5.
                # A cache miss or retokenized response would lose that provenance.
                assert calls[1]["input_ids"] == [*expected, 5, *delta]
                await actor.finish_agent_session.remote(sid, 5)
                traces = await get_store().export_session.remote(sid, [first["id"], second["id"]])
                assert len(traces) == 1
                assert traces[0]["input_ids"] == [*calls[1]["input_ids"], 6]
                assert [label for label in traces[0]["labels"] if label != -100] == [5, 6]
                assert [prob for prob in traces[0]["logprobs"] if prob] == [-0.25, -0.25]
            finally:
                await get_store().release_sessions.remote([sid])

    asyncio.run(scenario())


def test_same_session_concurrent_generation_is_rejected_before_sampling(cpu_ray_and_tokenizer):
    async def scenario():
        seen = [asyncio.Event(), asyncio.Event()]
        release = [asyncio.Event(), asyncio.Event()]
        calls = []

        async def backend(request):
            index = len(calls)
            calls.append(await request.json())
            seen[index].set()
            await release[index].wait()
            return web.json_response(
                {
                    "id": "backend",
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                            "output_ids": [20 + index],
                            "output_token_logprobs": [[-0.25, 20 + index]],
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")).rstrip("/"), cpu_ray_and_tokenizer) as (actor, url),
            ClientSession(trust_env=False) as client,
        ):
            body = {"model": "test", "messages": [{"role": "user", "content": "hi"}]}
            first = asyncio.create_task(client.post(url + "/sessions/race/v1/chat/completions", json=body))
            await asyncio.wait_for(seen[0].wait(), 10)
            body["messages"] += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "again"}]
            second = asyncio.create_task(client.post(url + "/sessions/race/v1/chat/completions", json=body))
            try:
                response = await second
                assert response.status == 500
                assert not seen[1].is_set()
                release[0].set()
                response = await first
                assert response.status == 200, await response.text()
                first_id = (await response.json())["id"]
                await actor.finish_agent_session.remote("race", 2)
                traces = await get_store().export_session.remote("race", [first_id])
                assert len(traces) == 1
                assert traces[0]["input_ids"][:-1] == calls[0]["input_ids"]
                assert traces[0]["request_ids"] == [first_id]
            finally:
                for event in release:
                    event.set()
                await asyncio.gather(first, second, return_exceptions=True)
                await get_store().release_sessions.remote(["race"])

    asyncio.run(scenario())


@pytest.mark.parametrize("target", ["router", "server"])
def test_session_prefix_is_normalized_and_mismatched_body_cannot_start_generation(cpu_ray_and_tokenizer, target):
    from xtuner.v1.rl.rollout.affinity_router import SessionAffinityRouter

    async def scenario():
        calls = []

        async def backend(request):
            calls.append((request.path, await request.json(), request.query_string))
            return web.json_response(
                {
                    "id": "backend-id",
                    "model": "test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                            "output_ids": [2],
                            "output_token_logprobs": [[-0.25, 2]],
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")).rstrip("/"), cpu_ray_and_tokenizer) as (actor, url),
        ):
            router = SessionAffinityRouter("127.0.0.1")
            router.replace_backends([url])
            base = router.url if target == "router" else url
            sid = "prefix-" + target
            body = {"model": "test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
            try:
                async with ClientSession(trust_env=False) as client:
                    mismatch = await client.post(
                        base + f"/sessions/{sid}/v1/chat/completions", json={**body, "session_id": "other-session"}
                    )
                    assert mismatch.status == 400
                    assert calls == []
                    response = await client.post(base + f"/sessions/{sid}/v1/chat/completions?tag=a&tag=b", json=body)
                    assert response.status == 200, await response.text()
                    reply = await response.json()
                    trace = await get_store().export_training_trace.remote(
                        sid,
                        messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                        expected_request_ids=[reply["id"]],
                    )
                    assert trace["response_ids"] == [2]
                    assert calls[0][0] == "/v1/chat/completions"
                    assert "session_id" not in calls[0][1]
                    assert calls[0][2] == "tag=a&tag=b"
                    await actor.finish_agent_session.remote(sid, 1)
                    late = await client.post(base + f"/sessions/{sid}/v1/chat/completions", json=body)
                    assert late.status == 410
                    assert len(calls) == 1
            finally:
                router.close()

    asyncio.run(scenario())


def test_attempt_context_bounds_the_entire_model_settlement_rpc(cpu_ray_and_tokenizer, tmp_path):
    from mini_agent import ModelSettings, SequenceLimits

    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, TrialContext

    async def scenario():
        @ray.remote(num_cpus=0, num_gpus=0)
        class UnresponsiveControlPlane:
            async def finish_agent_session(self, session_id, timeout):
                await asyncio.sleep(10)

        actor = UnresponsiveControlPlane.remote()
        ctx = TrialContext(
            TaskInput(("test", "settlement"), "settle", {}),
            "attempt",
            tmp_path,
            Budgets(request=0.02),
            ModelSettings("http://unused", "attempt", "test", {}, SequenceLimits(100, 100, 10)),
            actor,
        )
        try:
            with pytest.raises(RuntimeError, match="MODEL_UNSETTLED"):
                await asyncio.wait_for(ctx.finish_session(), 0.5)
        finally:
            ray.kill(actor, no_restart=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("pending_backend", [False, True])
def test_real_cpu_trial_stops_tools_and_settles_model_before_private_grader_upload(
    cpu_ray_and_tokenizer, tmp_path, isolated_worker_python, pending_backend
):
    import json
    import sys
    from pathlib import Path

    from mini_agent import Failure, HarnessSpec, ModelSettings, SequenceLimits
    from sandbox_http_fixture import SandboxPlatform
    from test_sandbox_runtime_v3 import platform_server

    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import RESULT_DIR, WORKSPACE, SandboxRuntimeConfig, cmd
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, TaskInput, TrialContext
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.execution import execute_trial
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig

    async def scenario():
        calls = []
        stop_backend = asyncio.Event()

        async def backend(request):
            calls.append(await request.json())
            if calls[-1]["max_tokens"] == 17:
                await stop_backend.wait()
                return web.Response()
            command = "printf confirmed > marker" if len(calls) == 1 else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
            return web.json_response(
                {
                    "id": "backend-id",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "test",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "working",
                                "tool_calls": [
                                    {
                                        "id": f"call-{len(calls)}",
                                        "type": "function",
                                        "function": {"name": "bash", "arguments": json.dumps({"command": command})},
                                    }
                                ],
                            },
                            "finish_reason": "tool_calls",
                            "output_ids": [2],
                            "output_token_logprobs": [[-0.25, 2]],
                        }
                    ],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(
                str(upstream.make_url("")).rstrip("/"), cpu_ray_and_tokenizer, defer_forward_timeouts=True
            ) as (server, url),
        ):
            _, worker = controller_for(server, url)
            await worker.get_session_server.remote()

            @ray.remote(num_cpus=0, num_gpus=0, concurrency_groups=ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS)
            class ExistingModelController(RolloutController):
                def __init__(self):
                    process = RolloutServerProcess(0, (0,), (0,))
                    self.registry = RolloutWorkerRegistry(
                        rollout_topology=RolloutTopology((RolloutEngine((0,), "unused", (process,)),))
                    )
                    self.registry.register_started_servers(
                        init_results=[RolloutWorkerInitResult(0, "external-model", url)], workers_by_rank=[worker]
                    )
                    self.proxy_manager = None

            controller = ExistingModelController.remote()
            await controller.retire_route_sessions.remote([])
            sid = "complete-cpu-trial-" + uuid4().hex
            events = []

            async def on_upload(path):
                if path.endswith("/private-verifier.py"):
                    status = await server.request_status.remote()
                    assert status["active"] == []
                    async with ClientSession(trust_env=False) as client:
                        late = await client.post(
                            url + "/v1/chat/completions",
                            json={
                                "model": "test",
                                "session_id": sid,
                                "messages": [{"role": "user", "content": "late"}],
                            },
                        )
                        assert late.status == 410
                    events.append("private-upload-after-model-settlement")

            platform = SandboxPlatform(tmp_path / "platform", on_upload=on_upload)

            async def platform_with_late_turn(request):
                if (
                    pending_backend
                    and request.path.endswith("/files/download")
                    and request.query.get("path", "").endswith("/result.json")
                ):
                    # The public worker report already exists. An in-flight turn on the same SID must block grading.
                    async with ClientSession(trust_env=False) as client:
                        async with client.post(
                            url + "/v1/chat/completions",
                            json={
                                "model": "test",
                                "session_id": sid,
                                "messages": [{"role": "user", "content": "late turn"}],
                                "max_tokens": 17,
                            },
                        ) as late:
                            assert late.status == 504
                return await platform(request)

            key, verifier = tmp_path / "key", tmp_path / "verifier.py"
            key.write_text("external-test-key")
            verifier.write_text(
                "from pathlib import Path\nimport sys\nassert (Path(sys.argv[1])/'marker').read_text() == 'confirmed'\n(Path(sys.argv[2])/'reward').write_text('1')\n"
            )
            workspace = tmp_path / "workspace"
            workspace.mkdir()
            plugins = Path(__file__).resolve().parents[2] / "plugins"

            def decode(evidence, options):
                return (
                    1.0
                    if evidence.return_code == 0 and evidence.files == {"reward": b"1"}
                    else Failure("GRADE_BAD", "grade", "missing result")
                )

            try:
                async with platform_server(platform_with_late_turn) as endpoint:
                    cfg = SandboxTrialConfig(
                        runtime=SandboxRuntimeConfig(
                            endpoint=endpoint,
                            project="test",
                            credential_file=str(key),
                            harness=HarnessSpec(
                                "mini_swe",
                                python=isolated_worker_python,
                                options={"prompt_profile": "mini"},
                                env={"PYTHONPATH": str(plugins)},
                            ),
                            max_turns=5,
                        ),
                        decode_grade=decode,
                    )
                    task = TaskInput(
                        ("test", "complete"),
                        "Write marker then submit.",
                        {
                            "sandboxes": {"main": {"image": "test"}},
                            "prepare": {"main": {"workspace": str(workspace)}},
                            "services": [],
                            "run_agent": {"sandbox": "main"},
                            "verify": {
                                "sandbox": "main",
                                "command": cmd(
                                    sys.executable,
                                    "private-verifier.py",
                                    WORKSPACE,
                                    RESULT_DIR,
                                    files={"private-verifier.py": str(verifier)},
                                ),
                                "outputs": ["reward"],
                            },
                            "grade_options": {},
                        },
                    )
                    ctx = TrialContext(
                        task,
                        sid,
                        tmp_path / "attempt",
                        Budgets(attempt=30, agent=20, request=10, verifier=5, cleanup=2),
                        ModelSettings(url, sid, "test", {}, SequenceLimits(4096, 4096, 100)),
                        controller,
                    )
                    outcome = await asyncio.wait_for(
                        execute_trial(cfg, ctx, dispatch_mode="ray_task", trial_cpus=0.5), 30
                    )
                    if pending_backend:
                        assert isinstance(outcome, Failure) and outcome.code == "MODEL_UNSETTLED", outcome
                        status = await server.request_status.remote()
                        assert not status["active"] and sid in status["pending_backend"]
                        assert len(calls) == 3
                    else:
                        assert not isinstance(outcome, Failure), outcome
                        assert outcome.score == 1 and outcome.terminal == "Complete"
                        assert len(outcome.observed_request_ids) == len(calls) == 2
                    trace = await get_store().export_partial_training_trace.remote(sid)
                    assert [label for label in trace["labels"] if label != -100] == [2, 2]
                    assert [lp for lp, label in zip(trace["logprobs"], trace["labels"]) if label != -100] == [
                        -0.25,
                        -0.25,
                    ]
                assert platform.deleted
                assert events == ([] if pending_backend else ["private-upload-after-model-settlement"])
            finally:
                stop_backend.set()
                await get_store().release_sessions.remote([sid])
                ray.kill(controller, no_restart=True)
                ray.kill(worker, no_restart=True)

    asyncio.run(scenario())


def test_native_anthropic_lease_commits_length_and_retires_before_further_generation(cpu_ray_and_tokenizer):
    async def scenario():
        calls = []

        async def backend(request):
            calls.append(await request.json())
            return web.json_response(
                {
                    "id": "native-backend",
                    "type": "message",
                    "role": "assistant",
                    "model": "test",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "max_tokens",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 2, "output_tokens": 1},
                    "output_ids": [2],
                    "output_token_logprobs": [[-0.25, 2]],
                }
            )

        app = web.Application()
        app.router.add_post("/v1/messages", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")).rstrip("/"), cpu_ray_and_tokenizer) as (actor, url),
            ClientSession(trust_env=False) as client,
        ):
            response = await client.post(
                url + "/sessions/anthropic/v1/messages",
                json={"model": "test", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}]},
            )
            assert response.status == 200, await response.text()
            reply = await response.json()
            await actor.finish_agent_session.remote("anthropic", 2)
            traces = await get_store().export_session.remote("anthropic", [reply["id"]])
            assert traces[0]["response_ids"] == [2]
            assert traces[0]["logprobs"][-1] == -0.25
            assert traces[0]["finish_reason"] == "length"
            assert traces[0]["response_model_steps"] == [0]
            late = await client.post(
                url + "/sessions/anthropic/v1/messages",
                json={"model": "test", "max_tokens": 8, "messages": [{"role": "user", "content": "late"}]},
            )
            assert late.status == 410
            assert len(calls) == 1

    asyncio.run(scenario())


def test_native_anthropic_context_rejection_is_safely_settled(cpu_ray_and_tokenizer):
    from http import HTTPStatus

    from lmdeploy.serve.anthropic.errors import create_error_response

    async def scenario():
        # Use the installed upstream's actual native wire error, not a guessed body.
        native = create_error_response(
            HTTPStatus.BAD_REQUEST, "Input length (100) must be smaller than the model context length (100)."
        )

        async def backend(request):
            return web.Response(status=native.status_code, body=native.body, content_type="application/json")

        app = web.Application()
        app.router.add_post("/v1/messages", backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")).rstrip("/"), cpu_ray_and_tokenizer) as (actor, url),
            ClientSession(trust_env=False) as client,
        ):
            response = await client.post(
                url + "/sessions/native-rejected/v1/messages",
                json={"model": "test", "max_tokens": 8, "messages": [{"role": "user", "content": "long"}]},
            )
            assert response.status == 400
            await actor.finish_agent_session.remote("native-rejected", 2)
            assert (await actor.request_status.remote())["active"] == []
            await get_store().release_sessions.remote(["native-rejected"])

    asyncio.run(scenario())


def test_multi_worker_finish_waits_for_all_workers_before_finalizing_store(cpu_ray_and_tokenizer):
    # 行为：2 台共享同一 Store 的 Worker 并发 finish_agent_session 时，空闲 Worker 不得提前封口 Store；
    # 在途 Turn 1（0 节点空会话）与 Turn 2（已有节点）均完整落盘导出、finalize_session 仅 1 次且迟到请求返 410。
    from xtuner.v1.rl.rollout import trace_store as trace_store_module
    from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore

    base_store_cls = RolloutTraceStore.__ray_metadata__.modified_class

    class CountingTraceStore(base_store_cls):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._finalize_log = []

        def finalize_session(self, session_id: str) -> None:
            forest = self.forests.get(session_id)
            self._finalize_log.append((session_id, len(forest.nodes) if forest is not None else 0))
            super().finalize_session(session_id)

        def get_finalize_log(self, session_id: str) -> list:
            return [item for item in self._finalize_log if item[0] == session_id]

    class _SessionServerRemote:
        def __init__(self, server):
            self._server = server

        def remote(self):
            async def _get():
                return self._server

            return _get()

    class LocalModelWorkerHandle:
        def __init__(self, server):
            self.get_session_server = _SessionServerRemote(server)

    # 复用模块级 Ray 集群：仅临时替换命名 Store 供新启动的 SessionServer 与本进程 get_existing_store 解析。
    ray.kill(get_store(), no_restart=True)
    store_cls = ray.remote(num_cpus=0, num_gpus=0)(CountingTraceStore)
    store = store_cls.options(
        name=trace_store_module._STORE_NAME,
        namespace=trace_store_module._STORE_NAMESPACE,
        max_restarts=0,
    ).remote()
    trace_store_module._handle_cache = None
    trace_store_module._matcher_cache = None
    try:

        async def scenario():
            cases = {
                turn: {
                    "turn": turn,
                    "sid": f"multi-worker-turn-{turn}",
                    "seen": asyncio.Event(),
                    "release": asyncio.Event(),
                    "calls": [],
                }
                for turn in (1, 2)
            }
            current: dict = {}

            async def backend(request):
                body = await request.json()
                entry = current["entry"]
                entry["calls"].append(body)
                if len(entry["calls"]) == entry["turn"]:
                    # 本轮在途请求卡住后端直到测试放行，复现跨 Worker 排空窗口。
                    entry["seen"].set()
                    await entry["release"].wait()
                    output_ids = [11]
                else:
                    output_ids = [10]
                return web.json_response(
                    {
                        "id": "backend-id",
                        "model": "test",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "ok"},
                                "finish_reason": "stop",
                                "output_ids": output_ids,
                                "output_token_logprobs": [[-0.25, tid] for tid in output_ids],
                            }
                        ],
                    }
                )

            app = web.Application()
            app.router.add_post("/v1/chat/completions", backend)
            async with TestServer(app) as upstream, ClientSession(trust_env=False) as client:
                base_url = str(upstream.make_url("")).rstrip("/")
                handles = [None, None]
                urls = [None, None]
                ready = [asyncio.Event(), asyncio.Event()]
                stop = asyncio.Event()

                async def serve_one(index: int):
                    try:
                        async with session_actor(base_url, cpu_ray_and_tokenizer, request_timeout=15) as (
                            actor,
                            url,
                        ):
                            handles[index] = actor
                            urls[index] = url
                            ready[index].set()
                            await stop.wait()
                    except BaseException:
                        ready[index].set()
                        raise

                async def store_ready():
                    await store.get_matcher_name.remote()

                # 并行拉起 CountingTraceStore 与两台 SessionServerActor，避免 3 次串行冷启叠加。
                tasks = [asyncio.create_task(serve_one(0)), asyncio.create_task(serve_one(1))]
                try:
                    await asyncio.gather(store_ready(), ready[0].wait(), ready[1].wait())
                    for t in tasks:
                        if t.done():
                            t.result()

                    url0, url1 = urls[0], urls[1]
                    workers = [
                        LocalModelWorkerHandle(handles[0]),
                        LocalModelWorkerHandle(handles[1]),
                    ]
                    process0 = RolloutServerProcess(0, (0,), (0,))
                    process1 = RolloutServerProcess(1, (1,), (1,))
                    topology = RolloutTopology(
                        (
                            RolloutEngine((0,), "unused-0", (process0,)),
                            RolloutEngine((1,), "unused-1", (process1,)),
                        )
                    )
                    registry = RolloutWorkerRegistry(rollout_topology=topology)
                    registry.register_started_servers(
                        init_results=[
                            RolloutWorkerInitResult(0, "external-0", url0),
                            RolloutWorkerInitResult(1, "external-1", url1),
                        ],
                        workers_by_rank=workers,
                    )
                    controller = RolloutController.__new__(RolloutController)
                    controller.registry, controller.proxy_manager = registry, None

                    for turn in (1, 2):
                        entry = cases[turn]
                        current["entry"] = entry
                        sid = entry["sid"]
                        first_id = None
                        if turn == 2:
                            first_resp = await client.post(
                                url0 + "/v1/chat/completions",
                                json={
                                    "model": "test",
                                    "session_id": sid,
                                    "messages": [{"role": "user", "content": "hi"}],
                                    "max_tokens": 8,
                                },
                            )
                            assert first_resp.status == 200, await first_resp.text()
                            first_id = (await first_resp.json())["id"]

                        in_flight_messages = [{"role": "user", "content": "hi"}]
                        if turn == 2:
                            in_flight_messages += [
                                {"role": "assistant", "content": "ok"},
                                {"role": "user", "content": "next"},
                            ]
                        pending = asyncio.create_task(
                            client.post(
                                url0 + "/v1/chat/completions",
                                json={
                                    "model": "test",
                                    "session_id": sid,
                                    "messages": in_flight_messages,
                                    "max_tokens": 8,
                                },
                            )
                        )
                        await asyncio.wait_for(entry["seen"].wait(), 10)
                        finishing = asyncio.create_task(controller.finish_agent_session(sid, 5.0))
                        await asyncio.sleep(0.05)
                        assert not finishing.done()

                        entry["release"].set()
                        response = await asyncio.wait_for(pending, 10)
                        assert response.status == 200, await response.text()
                        in_flight_id = (await response.json())["id"]
                        await asyncio.wait_for(finishing, 10)

                        expected_ids = [in_flight_id] if turn == 1 else [first_id, in_flight_id]
                        traces = await store.export_session.remote(sid, expected_ids)
                        assert isinstance(traces, list), traces
                        assert len(traces) == 1
                        assert traces[0]["request_ids"] == expected_ids
                        assert [token for token in traces[0]["labels"] if token != -100] == (
                            [11] if turn == 1 else [10, 11]
                        )
                        # finalize 恰好由 Controller 在全集群排空后调用 1 次，且当时全部节点均已落盘。
                        assert await store.get_finalize_log.remote(sid) == [(sid, turn)]

                        for url in (url0, url1):
                            late = await client.post(
                                url + "/v1/chat/completions",
                                json={
                                    "model": "test",
                                    "session_id": sid,
                                    "messages": [{"role": "user", "content": "late"}],
                                },
                            )
                            assert late.status == 410
                        assert len(entry["calls"]) == turn
                finally:
                    for entry in cases.values():
                        entry["release"].set()
                    stop.set()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    await store.release_all.remote()

        asyncio.run(scenario())
    finally:
        # 还原默认命名 Store 与进程句柄缓存，不关闭模块级 Ray 集群，保证任意测试顺序下均无残留。
        ray.kill(store, no_restart=True)
        RolloutTraceStore.options(
            name=trace_store_module._STORE_NAME, namespace=trace_store_module._STORE_NAMESPACE
        ).remote()
        trace_store_module._handle_cache = None
        trace_store_module._matcher_cache = None
        ray.get(get_store().get_matcher_name.remote())
