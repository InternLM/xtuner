"""Public sampler integration with real CPU Trials, native mini-swe and TITO."""

import asyncio

import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from test_session_finish_integration import (  # noqa: F401
    RolloutController,
    RolloutEngine,
    RolloutServerProcess,
    RolloutTopology,
    RolloutWorkerInitResult,
    RolloutWorkerRegistry,
    controller_for,
    get_store,
    session_actor,
)


pytest_plugins = ["test_session_finish_integration"]


@pytest.mark.parametrize("mode", ["sample", "group", "pack", "same_reward", "queued", "length", "context"])
def test_loop_assembles_real_cpu_trial_and_hands_off_trace_before_release(cpu_ray_and_tokenizer, tmp_path, mode):
    import json
    import sys
    from pathlib import Path

    from mini_agent import Failure, HarnessSpec, ModelSettings, SequenceLimits
    from sandbox_http_fixture import SandboxPlatform
    from test_sandbox_runtime_v3 import platform_server

    from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
    from xtuner.v1.rl.agent_loop.sandbox_agent_loop import (
        RESULT_DIR,
        WORKSPACE,
        AttemptCtx,
        Budgets,
        SandboxAgentLoopConfig,
        SandboxConfig,
        SandboxRunnerConfig,
        TaskInput,
        cmd,
    )

    async def scenario():
        calls = []
        turns = {}

        async def backend(request):
            calls.append(await request.json())
            if mode == "context" and len(calls) == 2:
                return web.json_response(
                    {
                        "object": "error",
                        "type": "invalid_request_error",
                        "code": 400,
                        "message": "Input length (4096) must be smaller than the model context length (4096).",
                    },
                    status=400,
                )
            seed = calls[-1]["seed"]
            turns[seed] = turns.get(seed, 0) + 1
            value = "confirmed" if seed == 42 or mode == "same_reward" else "incorrect"
            command = f"printf {value} > marker" if turns[seed] == 1 else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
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
                            "finish_reason": "length" if mode == "length" and len(calls) == 2 else "tool_calls",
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
            session_actor(str(upstream.make_url("")).rstrip("/"), cpu_ray_and_tokenizer) as (server, url),
        ):
            _, worker = controller_for(server, url)
            await worker.get_session_server.remote()

            @ray.remote(num_cpus=0, num_gpus=0, concurrency_groups={"generate": 1})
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
            sid = "complete-cpu-trial"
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
            key, verifier = tmp_path / "key", tmp_path / "verifier.py"
            key.write_text("external-test-key")
            verifier.write_text(
                "from pathlib import Path\nimport sys\n(Path(sys.argv[2])/'reward').write_text('1' if (Path(sys.argv[1])/'marker').read_text() == 'confirmed' else '0')\n"
            )
            workspace = tmp_path / "workspace"
            workspace.mkdir()
            plugins = Path(__file__).resolve().parents[2] / "plugins"

            def decode(evidence, options):
                return (
                    float(evidence.files["reward"])
                    if evidence.return_code == 0 and evidence.files.get("reward") in (b"0", b"1")
                    else Failure("GRADE_BAD", "grade", "missing result")
                )

            try:
                async with platform_server(platform) as endpoint:
                    cfg = SandboxRunnerConfig(
                        sandbox=SandboxConfig(endpoint=endpoint, project="test", credential_file=str(key)),
                        harness=HarnessSpec(
                            "mini_swe",
                            python=sys.executable,
                            options={"prompt_profile": "default"},
                            env={"PYTHONPATH": str(plugins)},
                        ),
                        max_turns=5,
                        decode_grade=decode,
                    )
                    task = TaskInput(
                        ("test", "complete"),
                        "Write marker then submit.",
                        {
                            "services": [],
                            "main": {
                                "image": "test",
                                "workspace": str(workspace),
                                "public_bundle": None,
                                "setup": None,
                            },
                            "verifier": {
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
                    ctx = AttemptCtx(
                        sid,
                        tmp_path / "attempt",
                        Budgets(attempt=30, agent=20, request=10, verifier=5, cleanup=2),
                        ModelSettings(url, sid, "test", {}, SequenceLimits(4096, 4096, 100)),
                        controller,
                    )
                    loop = SandboxAgentLoopConfig(
                        hf_checkpoint=cpu_ray_and_tokenizer,
                        runner_cfg=cfg,
                        model_name="test",
                        model_url=url,
                        work_dir=tmp_path / "loop",
                        limits=SequenceLimits(4096, 1 if mode == "pack" else 4096, 100),
                        budgets=ctx.budgets,
                        sample_params=SampleParams(max_tokens=100, sampling_seed=42),
                        dispatch_mode="ray_task",
                        trial_cpus=0.5,
                        max_concurrent_samples=1,
                    ).build(controller)
                    state = RolloutState(
                        group_id=1,
                        rollout_id=0,
                        message=[{"role": "user", "content": task.instruction}],
                        extra_fields={"task": task.to_dict()},
                        session_id=123,
                    )
                    # The new loop owns session identity, not a fixed Runner-level SID.
                    sid = "123"
                    if mode == "queued":
                        loop.config.trial_cpus = 3  # More credits than this real CPU cluster owns.
                        loop.config.budgets = Budgets(attempt=0.05, request=10)
                    if mode in {"group", "same_reward"}:
                        other = state.model_copy(deep=True, update={"session_id": 124, "rollout_id": 1})
                        group = await asyncio.wait_for(loop.generate_group([state, other]), 90)
                        assert len(group) == 2
                        if mode == "same_reward":
                            assert all(item.status == Status.FILTERED and item.train_meta is None for item in group)
                            assert not await get_store().list_sessions.remote()
                            return
                        assert {item.reward["score"] for item in group} == {0, 1}
                        assert all(item.status == Status.COMPLETED for item in group)
                        ready = group[0]
                    else:
                        ready = await asyncio.wait_for(loop.generate_sample(state), 45)
                    if mode in {"pack", "queued"}:
                        assert ready.status == Status.FAILED
                        assert ready.reward is None
                        assert ("SEQUENCE_LIMIT" if mode == "pack" else "ATTEMPT_TIMEOUT") in ready.error_msg
                        assert not await get_store().list_sessions.remote()
                        assert len(calls) == (2 if mode == "pack" else 0)
                        if mode == "queued":
                            assert not platform.calls
                        return
                    assert ready.status == Status.COMPLETED, ready.error_msg
                    assert ready.reward == {"score": 1}
                    assert ready.response_model_steps == [0] * len(ready.response_ids)
                    expected_count = 1 if mode == "context" else 2
                    assert [label for label in ready.labels if label != -100] == [2] * expected_count
                    assert [lp for lp, label in zip(ready.logprobs, ready.labels) if label != -100] == [
                        -0.25
                    ] * expected_count
                    assert ready.train_meta.supervised_tokens == expected_count
                    assert ready.extra_fields["agent_terminal"] == (
                        "ContextLimit" if mode == "context" else "Submitted"
                    )
                    assert ready.finish_reason == ("length" if mode in {"length", "context"} else "stop")
                    assert len(ready.extra_fields["request_ids"]) == expected_count
                    assert len(calls) == (4 if mode == "group" else 2)
                    assert sid not in await get_store().list_sessions.remote()
                assert platform.deleted
                assert events == ["private-upload-after-model-settlement"] * (2 if mode == "group" else 1)
            finally:
                ray.kill(controller, no_restart=True)
                ray.kill(worker, no_restart=True)

    asyncio.run(scenario())
