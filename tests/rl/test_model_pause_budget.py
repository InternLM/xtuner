"""Real worker/Bridge/SessionServer admission with independent platform RPC budget."""

import asyncio
import json
from pathlib import Path

import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from mini_agent import Failure, HarnessSpec, ModelSettings, SequenceLimits
from sandbox_http_fixture import SandboxPlatform
from test_sandbox_runtime_v3 import platform_server
from test_session_finish_integration import (  # noqa: F401
    ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS,
    RolloutController,
    RolloutEngine,
    RolloutServerProcess,
    RolloutTopology,
    RolloutWorkerInitResult,
    RolloutWorkerRegistry,
    controller_for,
    cpu_ray_and_tokenizer,
    get_store,
    session_actor,
)

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxRuntimeConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, ResourceSpec, TaskInput, TrialContext


@pytest.mark.parametrize("model_budget", [None, 6])
def test_model_can_wait_for_publication_beyond_platform_rpc_budget(
    cpu_ray_and_tokenizer,  # noqa: F811
    tmp_path,
    model_budget,
    isolated_worker_python,  # noqa: F811
):  # noqa: F811
    async def scenario():
        arrived = asyncio.Event()
        calls = []

        async def model(request):
            calls.append(await request.json())
            return web.json_response(
                {
                    "id": "external-model",
                    "model": "test",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "ok",
                                "tool_calls": [
                                    {
                                        "id": "submit",
                                        "type": "function",
                                        "function": {
                                            "name": "bash",
                                            "arguments": json.dumps(
                                                {"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"}
                                            ),
                                        },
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

        backend_app = web.Application()
        backend_app.router.add_post("/v1/chat/completions", model)
        async with (
            TestServer(backend_app) as upstream,
            session_actor(str(upstream.make_url("")).rstrip("/"), cpu_ray_and_tokenizer) as (server, url),
        ):
            _, worker = controller_for(server, url)

            @ray.remote(num_cpus=0, num_gpus=0, concurrency_groups=ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS)
            class ExistingController(RolloutController):
                def __init__(self):
                    process = RolloutServerProcess(0, (0,), (0,))
                    self.registry = RolloutWorkerRegistry(
                        rollout_topology=RolloutTopology((RolloutEngine((0,), "unused", (process,)),))
                    )
                    self.registry.register_started_servers(
                        init_results=[RolloutWorkerInitResult(0, "external-model", url, session_server=server)],
                        workers_by_rank=[worker],
                    )
                    self.proxy_manager = None

            controller = ExistingController.remote()
            await controller.retire_route_sessions.remote([])

            async def proxy(request):
                body = await request.json()
                arrived.set()
                async with ClientSession(trust_env=False) as client:
                    response = await client.post(url + request.path, json=body)
                    return web.Response(
                        body=await response.read(), status=response.status, content_type="application/json"
                    )

            proxy_app = web.Application()
            proxy_app.router.add_post("/v1/chat/completions", proxy)
            platform = SandboxPlatform(tmp_path / "platform")
            key = tmp_path / "key"
            key.write_text("external-platform-key")
            workspace = tmp_path / "workspace"
            workspace.mkdir()
            try:
                async with TestServer(proxy_app) as routed, platform_server(platform) as endpoint:
                    ctx = TrialContext(
                        TaskInput(("test", "pause"), "wait", {}),
                        "paused-model",
                        tmp_path / "attempt",
                        Budgets(attempt=25, agent=20, request=1, model_request=model_budget, cleanup=3),
                        ModelSettings(
                            str(routed.make_url("")).rstrip("/"),
                            "paused-model",
                            "test",
                            {},
                            SequenceLimits(4096, 4096, 100),
                        ),
                        controller,
                    )
                    async with SandboxRuntime(
                        SandboxRuntimeConfig(
                            endpoint=endpoint,
                            project="test",
                            credential_file=str(key),
                            harness=HarnessSpec(
                                "mini_swe",
                                python=isolated_worker_python,
                                options={"prompt_profile": "mini"},
                                env={"PYTHONPATH": str(Path(__file__).resolve().parents[2] / "plugins")},
                            ),
                            max_turns=1,
                            tool_user=None,
                            tool_env={},
                        ),
                        ctx,
                        ResourceSpec(),
                    ) as runtime:
                        resource = await runtime.acquire("main", image="external-test-image")
                        prepared = await runtime.prepare(resource, workspace=str(workspace), setup=None)
                        await server.seal_requests.remote(2)
                        pending = asyncio.create_task(runtime.run_agent(prepared, instruction="Submit the task."))
                        try:
                            await asyncio.wait_for(arrived.wait(), 15)
                            # Start the pause clock only after the real Bridge
                            # posts through the external proxy, as in production.
                            await asyncio.sleep(1.2)
                            assert calls == []
                            assert not (await server.request_status.remote())["open"]
                            if model_budget is None:
                                result = await asyncio.wait_for(pending, 15)
                                assert isinstance(result, Failure) and result.code == "MODEL_REQUEST_FAILED"
                                assert "TimeoutError" in result.detail
                                assert calls == []
                            else:
                                await server.install_request_version.remote(2, 1)
                                await server.reopen_requests.remote(2)
                                result = await asyncio.wait_for(pending, 15)
                                assert not isinstance(result, Failure), result
                                assert result.report.terminal == "Complete"
                                assert len(result.report.observed_request_ids) == len(calls) == 1
                                trace = await get_store().export_session.remote(
                                    "paused-model", result.report.observed_request_ids
                                )
                                assert trace[0]["response_model_steps"] == [1]
                        finally:
                            if not pending.done():
                                pending.cancel()
                            await asyncio.gather(pending, return_exceptions=True)
                            await ctx.finish_session()
                            await get_store().release_sessions.remote(["paused-model"])
                    assert platform.deleted
            finally:
                ray.kill(controller, no_restart=True)
                ray.kill(worker, no_restart=True)

    asyncio.run(scenario())
