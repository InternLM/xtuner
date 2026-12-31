"""Exercise the ordinary pause/offload lifecycle over loopback HTTP on CPU."""

import asyncio
import inspect
import json
import logging
from contextlib import AsyncExitStack
from types import SimpleNamespace

import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast
from xtuner.v1.rl.rollout import controller as controller_module
from xtuner.v1.rl.rollout.controller import RolloutController, RolloutRequestState
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.health_manager import RolloutHealthManager
from xtuner.v1.rl.rollout.lmdeploy import LMDeployWorker
from xtuner.v1.rl.rollout.rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from xtuner.v1.rl.rollout.session_server import SessionServerActor
from xtuner.v1.rl.rollout.trace_store import get_existing_store, get_store
from xtuner.v1.rl.rollout.worker import RolloutWorkerInitResult
from xtuner.v1.rl.rollout.worker_registry import RolloutWorkerRegistry


@pytest.fixture(scope="module")
def trace_store_and_tokenizer(tmp_path_factory):
    ray.init(address="local", num_cpus=1, num_gpus=0, include_dashboard=False, log_to_driver=False)
    try:
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "ok": 1}, unk_token="[UNK]")),
            unk_token="[UNK]",
            chat_template=(
                "{% for msg in messages %}{{ msg.role }}:{{ msg.content }}\n{% endfor %}"
                "{% if add_generation_prompt %}assistant:{% endif %}"
            ),
        )
        path = tmp_path_factory.mktemp("timeout-tokenizer")
        tokenizer.save_pretrained(path)
        yield get_store(), str(path)
    finally:
        ray.shutdown()
        get_existing_store()


class InProcessActor:
    """Replace Ray's transport while calling each real control method."""

    def __init__(self, target):
        self.target = target
        self.loop = asyncio.get_running_loop()

    def __getattr__(self, name):
        method = getattr(self.target, name)

        async def invoke(*args, **kwargs):
            if inspect.iscoroutinefunction(method):
                return await method(*args, **kwargs)
            return await asyncio.to_thread(method, *args, **kwargs)

        return SimpleNamespace(
            remote=lambda *args, **kwargs: asyncio.run_coroutine_threadsafe(invoke(*args, **kwargs), self.loop)
        )


def make_controller(settings, workers, server_urls, backend_urls):
    controller = RolloutController.__new__(RolloutController)
    controller.config = SimpleNamespace(
        cross_weight_update_rollout=settings,
        health_check_interval_seconds=1,
        health_check_timeout_seconds=1,
        health_check_failure_threshold=0,
    )
    controller.registry = RolloutWorkerRegistry(
        rollout_topology=RolloutTopology(
            tuple(
                RolloutEngine((rank,), str(rank), (RolloutServerProcess(rank, (rank,), (rank,)),))
                for rank in range(len(workers))
            )
        )
    )
    controller.registry.register_started_servers(
        init_results=tuple(
            RolloutWorkerInitResult(rank, backend, server)
            for rank, (backend, server) in enumerate(zip(backend_urls, server_urls, strict=True))
        ),
        workers_by_rank=workers,
    )
    controller.health_manager = RolloutHealthManager(controller.config, controller.registry)
    controller.logger = logging.getLogger(__name__)
    controller._request_state = RolloutRequestState()
    return controller


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("healthy_rank", "fail_offload", "offload_kwargs", "sleep_query"),
    [
        (0, False, {}, {"level": "2"}),
        (1, False, {"preserve_weights": True}, {"level": "1"}),
        (1, True, {"weight_version": "committed"}, {"level": "1", "weight_version": "committed"}),
    ],
)
async def test_forward_timeout_waits_for_ordinary_offload(
    trace_store_and_tokenizer, monkeypatch, healthy_rank, fail_offload, offload_kwargs, sleep_query
):
    store, tokenizer = trace_store_and_tokenizer
    settings = CrossWeightUpdateRolloutConfig(wait_timeout=5, freeze_timeout=5, drain_timeout=5)
    events = []
    healthy_started = asyncio.Event()
    finish_healthy = asyncio.Event()
    stop_timed_out = asyncio.Event()
    timed_out_stopped = asyncio.Event()
    sleep_started = [asyncio.Event(), asyncio.Event()]
    finish_sleep = asyncio.Event()
    pending_tasks = []

    async def run_timed_out_generation():
        await stop_timed_out.wait()
        timed_out_stopped.set()

    def handler(rank):
        async def serve(request):
            if request.path == "/abort_request":
                events.append(("pause", rank))
                return web.Response()
            if request.path == "/sleep":
                assert dict(request.query) == sleep_query
                events.append(("offload", rank))
                sleep_started[rank].set()
                if rank == 1:
                    await finish_sleep.wait()
                    if fail_offload:
                        return web.Response(status=503)
                else:
                    stop_timed_out.set()
                    await asyncio.wait_for(timed_out_stopped.wait(), 5)
                return web.Response()
            if request.path == "/wakeup":
                events.append((request.query.getall("tags")[0], rank))
                return web.Response()

            assert request.path == "/v1/chat/completions"
            body = await request.json()
            if body["max_tokens"] == 17:
                # Inference owns its lifetime even if the asynchronous HTTP handler is cancelled.
                generation = asyncio.create_task(run_timed_out_generation())
                pending_tasks.append(generation)
                await asyncio.shield(generation)
            if body["max_tokens"] == 18:
                healthy_started.set()
                await finish_healthy.wait()
            return web.json_response(
                {
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                            "output_ids": [1],
                            "output_token_logprobs": [[-0.2, 1]],
                        }
                    ]
                }
            )

        return serve

    monkeypatch.setattr(
        controller_module, "ray", SimpleNamespace(get=lambda refs, timeout: [ref.result(timeout) for ref in refs])
    )
    async with AsyncExitStack() as stack:
        servers, workers, server_urls, backend_urls = [], [], [], []
        for rank in range(2):
            backend_app = web.Application()
            backend_app.router.add_post("/{path:.*}", handler(rank))
            backend = await stack.enter_async_context(TestServer(backend_app))
            backend_url = str(backend.make_url("")).rstrip("/")
            server = SessionServerActor(
                backend_url,
                tokenizer,
                "127.0.0.1",
                0,
                2,
                cross_weight_update_rollout=settings,
                defer_forward_timeouts=True,
            )
            await server.start()
            stack.push_async_callback(server.stop)
            server_url = f"http://127.0.0.1:{server.server._runner.addresses[0][1]}"
            worker = LMDeployWorker.__new__(LMDeployWorker)
            worker.server_url = backend_url
            worker.session_server_actor = InProcessActor(server)
            worker.receive_abort_request = asyncio.Event()
            worker.api_keys = ""
            worker.endpoints = {"sleep": "sleep", "wake_up": "wakeup"}
            servers.append(server)
            workers.append(InProcessActor(worker))
            server_urls.append(server_url)
            backend_urls.append(backend_url)

        controller = make_controller(settings, workers, server_urls, backend_urls)
        client = await stack.enter_async_context(ClientSession())

        async def post(rank, sid, content, max_tokens=16):
            async with client.post(
                server_urls[rank] + "/v1/chat/completions",
                json={
                    "model": "test",
                    "session_id": sid,
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": max_tokens,
                },
            ) as response:
                return response.status, await response.text()

        async def wait_for_seal():
            while any(state["open"] for state in await asyncio.gather(*(s.request_status() for s in servers))):
                await asyncio.sleep(0.005)

        try:
            await asyncio.to_thread(controller.pause_generation)
            await asyncio.to_thread(controller.continue_generation, 0)
            events.clear()
            prior_status, prior_body = await post(0, "timed-out", "prior")
            assert prior_status == 200
            status, _ = await post(0, "timed-out", "timed out", 17)
            assert status == 504
            state = await servers[0].request_status()
            assert state["active"] == [] and state["failures"] == {}
            assert state["pending_backend"]["timed-out"].startswith("chatcmpl-")
            assert (await post(0, "timed-out", "too early"))[0] == 409

            healthy = asyncio.create_task(post(healthy_rank, "healthy", "healthy", 18))
            pending_tasks.append(healthy)
            await asyncio.wait_for(healthy_started.wait(), 5)
            pause = asyncio.create_task(asyncio.to_thread(controller.pause_generation))
            pending_tasks.append(pause)
            await asyncio.wait_for(wait_for_seal(), timeout=5)

            assert events == []
            with pytest.raises(RuntimeError, match="must be paused"):
                await asyncio.to_thread(controller.offload)
            finish_healthy.set()
            healthy_status, healthy_body = await healthy
            assert healthy_status == 200
            await pause
            assert sorted(events) == [("pause", 0), ("pause", 1)]
            healthy_trace = await store.export_training_trace.remote(
                "healthy",
                messages=[{"role": "user", "content": "healthy"}, {"role": "assistant", "content": "ok"}],
                expected_request_ids=[json.loads(healthy_body)["id"]],
            )
            assert healthy_trace["response_model_steps"] == [0]

            with pytest.raises(RuntimeError, match="confirmed offload"):
                await asyncio.to_thread(controller.continue_generation, 0)
            offload = asyncio.create_task(asyncio.to_thread(controller.offload, **offload_kwargs))
            pending_tasks.append(offload)
            await asyncio.wait_for(asyncio.gather(*(event.wait() for event in sleep_started)), 5)
            await asyncio.wait_for(timed_out_stopped.wait(), 5)
            assert (await servers[0].request_status())["pending_backend"] == state["pending_backend"]
            finish_sleep.set()

            if fail_offload:
                with pytest.raises(RuntimeError, match="LMDeploy offload failed: HTTP 503"):
                    await offload
                with pytest.raises(RuntimeError, match="must be offloaded"):
                    await asyncio.to_thread(controller.onload_weights)
                with pytest.raises(RuntimeError, match="confirmed offload"):
                    await asyncio.to_thread(controller.continue_generation, 0)
                snapshots = await asyncio.gather(*(s.request_status() for s in servers))
                assert all(not snapshot["open"] and snapshot["model_step"] == 0 for snapshot in snapshots)
                assert snapshots[0]["pending_backend"] == state["pending_backend"]
                return

            await offload
            assert timed_out_stopped.is_set()
            assert (await servers[0].request_status())["pending_backend"] == {}
            prior_trace = await store.export_training_trace.remote(
                "timed-out",
                messages=[{"role": "user", "content": "prior"}, {"role": "assistant", "content": "ok"}],
                expected_request_ids=[json.loads(prior_body)["id"]],
            )
            assert prior_trace["response_model_steps"] == [0]
            with pytest.raises(RuntimeError, match="confirmed offload and onload"):
                await asyncio.to_thread(controller.continue_generation, 1)
            await asyncio.to_thread(controller.onload_weights)
            with pytest.raises(RuntimeError, match="confirmed offload and onload"):
                await asyncio.to_thread(controller.continue_generation, 1)
            await asyncio.to_thread(controller.onload_kvcache)
            await asyncio.to_thread(controller.continue_generation, 1)
            new_status, new_body = await post(0, "timed-out", "after offload")
            assert new_status == 200
            new_trace = await store.export_training_trace.remote(
                "timed-out",
                messages=[{"role": "user", "content": "after offload"}, {"role": "assistant", "content": "ok"}],
                expected_request_ids=[json.loads(new_body)["id"]],
            )
            assert new_trace["response_model_steps"] == [1]
        finally:
            finish_healthy.set()
            stop_timed_out.set()
            finish_sleep.set()
            await asyncio.gather(*pending_tasks, return_exceptions=True)
            await store.release_sessions.remote(["timed-out", "healthy"])
