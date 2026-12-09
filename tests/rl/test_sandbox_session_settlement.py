"""CPU integration for the legacy Sandbox runner's model-session handoff."""

import asyncio
import socket
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.agent_in_sandbox_loop import AgentInSandboxLoopConfig
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.judger import Judger
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.runner import Runner
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.sandbox import SandboxPool, SandboxStage
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.schemas import AgentRolloutItem, RolloutError, SandboxSpec
from xtuner.v1.rl.agent_loop_manager import AgentLoopManagerConfig, AsyncProduceStrategyConfig, TaskSpecConfig
from xtuner.v1.rl.rollout import trace_store
from xtuner.v1.rl.rollout.controller import RolloutController
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.proxy_manager import RolloutProxyManager
from xtuner.v1.rl.rollout.request_gate import ModelSessionUnsettledError
from xtuner.v1.rl.rollout.rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from xtuner.v1.rl.rollout.session_server import SessionServerActor
from xtuner.v1.rl.rollout.worker import RolloutWorkerInitResult
from xtuner.v1.rl.rollout.worker_registry import RolloutWorkerRegistry
from xtuner.v1.train.rl_trainer import BaseRLTrainerConfig


@pytest.fixture(scope="module")
def cpu_rollout(tmp_path_factory):
    path = tmp_path_factory.mktemp("settlement-tokenizer")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "<eos>": 1, "ok": 2}, unk_token="<unk>")),
        unk_token="<unk>",
        eos_token="<eos>",
    )
    tokenizer.chat_template = (
        "{% for m in messages %}<{{m.role}}>{{m.content}}{% endfor %}"
        "{% if add_generation_prompt %}<assistant>{% endif %}"
    )
    tokenizer.save_pretrained(path)
    ray.init(
        address="local",
        num_cpus=2,
        num_gpus=0,
        include_dashboard=False,
        _temp_dir="/tmp/xtuner-settlement-ray-" + uuid4().hex[:8],
        log_to_driver=False,
    )
    try:
        ray.get(trace_store.get_store().list_sessions.remote(), timeout=30)
        yield path
    finally:
        ray.shutdown()
        trace_store._handle_cache = None


class _ExternalSandbox:
    def __init__(self):
        self.released = asyncio.Event()

    def __deepcopy__(self, memo):
        return self

    async def create(self, *args, **kwargs):
        return self, "external-sandbox"

    async def health_check(self):
        return {"ok": True}

    async def delete(self, env_id):
        assert env_id == "external-sandbox"
        self.released.set()

    async def aclose(self):
        pass


@asynccontextmanager
async def _rollout(tokenizer, *, gated=True, proxy=True, entry_count=1, request_timeout=15):
    seen, release = asyncio.Event(), asyncio.Event()
    requests = []
    registrations = []

    async def model(request):
        body = await request.json()
        name = request.headers.get("X-Test-Request")
        requests.append(name)
        if name == "held":
            seen.set()
            await release.wait()
        return web.json_response(
            {
                "id": "engine-id",
                "model": "student",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "error" if name == "unknown" else "stop",
                        "output_ids": [2],
                        "output_token_logprobs": [[-0.25, 2]],
                        "routed_experts": [[[1]]] * len(body["input_ids"]),
                    }
                ],
            }
        )

    async def proxy_admin(request):
        if request.path.endswith("/new"):
            registrations.append((await request.json())["api_base"])
        return web.json_response({})

    async def stop(server):
        try:
            await server.stop.remote()
        finally:
            ray.kill(server)

    app = web.Application()
    app.router.add_post("/v1/chat/completions", model)
    app.router.add_post("/v1/models/{action}", proxy_admin)
    async with AsyncExitStack() as stack:
        upstream = await stack.enter_async_context(TestServer(app))
        backend_url = str(upstream.make_url("")).rstrip("/")
        settings = (
            CrossWeightUpdateRolloutConfig(wait_timeout=15, freeze_timeout=5, drain_timeout=10) if gated else None
        )
        servers, urls, workers = [], [], []
        topology = RolloutTopology(
            tuple(
                RolloutEngine((i,), f"engine-{i}", (RolloutServerProcess(i, (i,), (i,)),)) for i in range(entry_count)
            )
        )
        registry = RolloutWorkerRegistry(rollout_topology=topology)
        for _ in range(entry_count):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            server = ray.remote(num_cpus=0, num_gpus=0)(SessionServerActor).remote(
                backend_url,
                str(tokenizer),
                "127.0.0.1",
                port,
                request_timeout,
                True,
                cross_weight_update_rollout=settings,
            )
            stack.push_async_callback(stop, server)
            urls.append(await server.start.remote())
            servers.append(server)
            if gated:
                await server.seal_requests.remote(1)
                await server.install_request_version.remote(1, 7)
                await server.reopen_requests.remote(1)

            async def get_session_server(server=server):
                return server

            workers.append(SimpleNamespace(get_session_server=SimpleNamespace(remote=get_session_server)))

        registry.register_started_servers(
            init_results=[RolloutWorkerInitResult(i, f"model-{i}", url) for i, url in enumerate(urls)],
            workers_by_rank=workers,
        )
        controller = RolloutController.__new__(RolloutController)
        controller.config = SimpleNamespace(
            cross_weight_update_rollout=settings,
            model_name="student",
            routed_proxy_url=backend_url,
            routed_proxy_admin_url=backend_url,
            worker_log_dir=None,
            session_affinity=True,
        )
        controller.registry = registry
        controller.proxy_manager = RolloutProxyManager(controller.config) if proxy else None
        if controller.proxy_manager is not None:
            stack.push_async_callback(asyncio.to_thread, controller.proxy_manager.close)
            await asyncio.to_thread(controller.register_active_workers_to_proxy)

        # Use local transport for the controller and model workers. HTTP routing, the gate, SessionServerActors
        # and their shared trace store are real; only external model and sandbox calls are simulated.
        handle = SimpleNamespace(finish_agent_session=SimpleNamespace(remote=controller.finish_agent_session))
        try:
            yield SimpleNamespace(
                sid=uuid4().int,
                controller=controller,
                handle=handle,
                servers=servers,
                urls=urls,
                public_url=registrations[0] if proxy else urls[0],
                seen=seen,
                release=release,
                calls=requests,
            )
        finally:
            release.set()


def _sample(tmp_path, sid, infer, validate):
    provider = _ExternalSandbox()
    runner = Runner(
        pool=SandboxPool(
            provider=provider,
            specs={"main": SandboxSpec(image="fake", user="cpu-test")},
            creates_per_sec=None,
            health_poll_interval_sec=0,
        ),
        infer=SandboxStage(post=[infer]),
        validate=Judger(name="test", stage=SandboxStage(post=[validate])),
    )
    item = AgentRolloutItem(id="task", data_source="test", instruction="test", task_root=tmp_path, pipeline=runner)
    state = RolloutState(message=[], session_id=sid, prompt_ids=[0], extra_fields={"rollout_item": item})
    return state, provider


async def _chat(client, url, sid, *, name="main"):
    async with client.post(
        url + "/v1/chat/completions",
        json={"model": "student", "session_id": str(sid), "messages": [{"role": "user", "content": name}]},
        headers={"X-Test-Request": name},
    ) as response:
        return response.status, await response.json()


async def _record_turn(client, url, item):
    status, body = await _chat(client, url, item.uid)
    assert status == 200, body
    message = body["choices"][0]["message"]
    item.artifacts.update(
        response_message=message,
        messages=[
            {"messages": [{"role": "user", "content": "main"}, message], "tools": None, "request_ids": [body["id"]]}
        ],
    )


@pytest.mark.asyncio
async def test_sandbox_settles_before_grading_and_strict_trace_export(cpu_rollout, tmp_path):
    async with _rollout(cpu_rollout, entry_count=2) as env, ClientSession() as client:
        ready, finish_infer, graded = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def infer(_, item, record):
            await _record_turn(client, env.public_url, item)
            ready.set()
            await finish_infer.wait()

        async def validate(_, item, record):
            for url in [env.public_url, *env.urls]:
                assert (await _chat(client, url, item.uid, name="late"))[0] == 410
            record.score = 1.0
            graded.set()

        state, provider = _sample(tmp_path, env.sid, infer, validate)
        loop = AgentInSandboxLoopConfig(hf_checkpoint=str(cpu_rollout), require_turn_provenance=True).build_local(
            env.handle
        )
        sample = asyncio.create_task(loop.generate_sample(state))
        pending = queued = None
        try:
            await asyncio.wait_for(ready.wait(), 10)
            pending = asyncio.create_task(_chat(client, env.public_url, env.sid, name="held"))
            await asyncio.wait_for(env.seen.wait(), 5)
            for server in env.servers:
                await server.seal_requests.remote(2)
            queued = asyncio.create_task(_chat(client, env.urls[1], env.sid, name="queued"))
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(asyncio.shield(queued), 0.05)
            finish_infer.set()
            assert (await asyncio.wait_for(queued, 5))[0] == 410
            assert not graded.is_set()
            assert not sample.done()

            env.release.set()
            assert (await pending)[0] == 200
            (result,) = await asyncio.wait_for(sample, 10)
            assert graded.is_set()
            assert provider.released.is_set()
            assert result.status is Status.COMPLETED, result.error_msg
            assert result.response_ids == [2]
            assert result.logprobs[-1] == -0.25
            assert result.response_model_steps == [7]
            assert result.reward == {"score": 1.0}
            assert env.calls == ["main", "held"]
        finally:
            env.release.set()
            finish_infer.set()
            await asyncio.gather(
                *(task for task in (sample, pending, queued) if task is not None), return_exceptions=True
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True], ids=["entry-timeout", "cancelled"])
async def test_sandbox_finishes_session_after_original_sandbox_cleanup(cpu_rollout, tmp_path, cancel):
    async with _rollout(cpu_rollout, proxy=False) as env, ClientSession() as client:
        ready, stop_infer = asyncio.Event(), asyncio.Event()

        async def infer(_, item, record):
            await _record_turn(client, env.public_url, item)
            ready.set()
            await stop_infer.wait()
            record.error = RolloutError(category="timeout", message="fake CLI timeout")
            raise TimeoutError("fake CLI timeout")

        async def validate(*_):
            pytest.fail("The judger ran on a failed or cancelled inference")

        state, provider = _sample(tmp_path, env.sid, infer, validate)
        loop = AgentInSandboxLoopConfig(
            hf_checkpoint=str(cpu_rollout), require_turn_provenance=True, train_on_timeout=True
        ).build_local(env.handle)
        sample = asyncio.create_task(loop.generate_sample(state))
        pending = None
        try:
            await asyncio.wait_for(ready.wait(), 10)
            pending = asyncio.create_task(_chat(client, env.public_url, env.sid, name="held"))
            await asyncio.wait_for(env.seen.wait(), 5)
            if cancel:
                sample.cancel()
            else:
                stop_infer.set()
            await asyncio.wait_for(provider.released.wait(), 5)
            assert not sample.done()
            env.release.set()
            assert (await pending)[0] == 200
            if cancel:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(sample, 10)
            else:
                (result,) = await asyncio.wait_for(sample, 10)
                assert result.status is Status.FAILED and result.input_ids is None
                assert "fake CLI timeout" in result.error_msg
            assert (await _chat(client, env.public_url, env.sid, name="late"))[0] == 410
        finally:
            stop_infer.set()
            env.release.set()
            await asyncio.gather(*(task for task in (sample, pending) if task is not None), return_exceptions=True)


@pytest.mark.asyncio
async def test_finish_does_not_treat_lease_failure_or_timeout_as_settled(cpu_rollout):
    async with _rollout(cpu_rollout, proxy=False) as env, ClientSession() as client:
        pending = asyncio.create_task(_chat(client, env.public_url, env.sid, name="held"))
        try:
            await asyncio.wait_for(env.seen.wait(), 5)
            with pytest.raises(ModelSessionUnsettledError, match=f"session {env.sid} did not drain"):
                await env.controller.finish_agent_session(str(env.sid), timeout=0.2)
            assert (await _chat(client, env.public_url, env.sid, name="late"))[0] == 410
        finally:
            env.release.set()
            await pending
        await env.controller.finish_agent_session(str(env.sid))

        assert (await _chat(client, env.public_url, "unknown-terminal", name="unknown"))[0] == 500
        with pytest.raises(ModelSessionUnsettledError, match="backend_or_trace_unsettled"):
            await env.controller.finish_agent_session("unknown-terminal", timeout=5)
        await env.servers[0].seal_requests.remote(2)
        with pytest.raises(RuntimeError, match="Unsettled requests prevent weight update"):
            await env.servers[0].drain_requests.remote(1)


@pytest.mark.asyncio
async def test_finish_is_a_noop_when_cross_weight_gate_is_disabled(cpu_rollout):
    async with _rollout(cpu_rollout, gated=False) as env, ClientSession() as client:
        assert (await _chat(client, env.public_url, env.sid))[0] == 200
        await env.controller.finish_agent_session(str(env.sid))
        assert (await _chat(client, env.public_url, env.sid, name="still-open"))[0] == 200


@pytest.mark.asyncio
async def test_forward_timeout_prevents_grading(cpu_rollout, tmp_path):
    async with _rollout(cpu_rollout, proxy=False, request_timeout=0.5) as env, ClientSession() as client:

        async def infer(_, item, record):
            await _record_turn(client, env.public_url, item)
            assert (await _chat(client, env.public_url, item.uid, name="held"))[0] >= 500

        async def validate(*_):
            pytest.fail("An unknown backend outcome cannot release grading")

        state, provider = _sample(tmp_path, env.sid, infer, validate)
        loop = AgentInSandboxLoopConfig(hf_checkpoint=str(cpu_rollout), require_turn_provenance=True).build_local(
            env.handle
        )
        with pytest.raises(ModelSessionUnsettledError, match="backend_or_trace_unsettled"):
            await asyncio.wait_for(loop.generate_sample(state), 10)
        assert provider.released.is_set()
        assert (await _chat(client, env.public_url, env.sid, name="late"))[0] == 410


@pytest.mark.parametrize(
    ("train_on_timeout", "tail_trigger", "error"),
    [(True, -1, "disable train_on_timeout"), (False, 0, "disable expired rerollout"), (False, -1, None)],
)
def test_cross_weight_config_requires_single_use_complete_sessions(train_on_timeout, tail_trigger, error):
    task = TaskSpecConfig.model_construct(
        agent_loop_config=AgentInSandboxLoopConfig(
            hf_checkpoint="tokenizer", require_turn_provenance=True, train_on_timeout=train_on_timeout
        ),
        produce_strategy_config=AsyncProduceStrategyConfig(tail_batch_trigger_size=tail_trigger),
    )
    # Only exercise trainer validation. Model weights and dataloader initialization are outside this contract.
    config = BaseRLTrainerConfig.model_construct(
        agent_loop_manager_cfg=AgentLoopManagerConfig(tasks=task),
        rollout_config=SimpleNamespace(
            cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(), health_check_failure_threshold=0
        ),
        enable_evaluate=False,
        total_train_steps=1,
    )
    if error is None:
        BaseRLTrainerConfig.model_validate(config)
    else:
        with pytest.raises(ValueError, match=error):
            BaseRLTrainerConfig.model_validate(config)
