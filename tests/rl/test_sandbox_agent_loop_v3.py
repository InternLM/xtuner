"""Public sampler integration with real CPU Trials, native mini-swe and
TITO."""

import asyncio

import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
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


@pytest.mark.parametrize(
    "mode",
    [
        "sample",
        "zero",
        "group",
        "partial_grade",
        "too_few",
        "create_rejected",
        "create_unknown",
        "create_limited",
        "cleanup_failed",
        "cancelled",
        "model_error",
        "pack",
        "same_reward",
        "same_reward_allowed",
        "batch_judge",
        "invalid_group",
        "teacher_failed",
        "all_failed",
        "min_attempts",
        "queued",
        "length",
        "context",
        "sample_off",
        "model_error_off",
        "cancelled_off",
    ],
)
def test_loop_assembles_real_cpu_trial_and_hands_off_trace_before_release(  # noqa: F811
    cpu_ray_and_tokenizer,  # noqa: F811
    tmp_path,
    mode,
    isolated_worker_python,  # noqa: F811
    monkeypatch,
):  # noqa: F811
    import json
    import shlex
    import sys
    from pathlib import Path

    from mini_agent import Failure, HarnessSpec, ModelSettings, SequenceLimits
    from sandbox_http_fixture import SandboxPlatform
    from test_sandbox_runtime_v3 import platform_server

    from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
    from xtuner.v1.rl.agent_loop.trial_agent_loop import TrialAgentLoopConfig
    from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import RESULT_DIR, WORKSPACE, SandboxRuntimeConfig, cmd
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, TaskInput, TrialContext
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig

    journal = not mode.endswith("_off")
    mode = mode.removesuffix("_off")
    if mode == "teacher_failed":
        monkeypatch.setenv("XTUNER_USE_LMDEPLOY", "1")
        monkeypatch.setenv("XTUNER_USE_SGLANG", "0")
        monkeypatch.setenv("XTUNER_USE_VLLM", "0")

    async def scenario():
        calls = []
        create_calls = []
        turns = {}
        judge_calls = []
        teacher_calls = []

        async def backend(request):
            calls.append(await request.json())
            if mode == "model_error":
                return web.json_response(
                    {"object": "error", "message": "external model failed", "code": 400}, status=400
                )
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
            value = (
                "confirmed"
                if mode != "zero" and (seed == 42 or mode in {"same_reward", "same_reward_allowed", "batch_judge"})
                else "incorrect"
            )
            if (mode in {"partial_grade", "batch_judge"} and seed == 44) or mode == "all_failed":
                value = "missing"
            if mode == "too_few" and seed == 43:
                value = "missing"
            command = f"printf {value} > marker" if turns[seed] == 1 else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
            if mode == "zero" and turns[seed] == 1:
                command = 'test "$MINI_AGENT_TEST_RESOURCE_ENV" = 2 && ' + command
                command += " && " + shlex.join([sys.executable, "-c", "print('HEAD-'+'x'*20000+'-TAIL')"])
            if mode == "cancelled":
                command = "touch cancel.started; sleep 2"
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

        async def batch_reward(request):
            payloads = await request.json()
            judge_calls.append(payloads)
            assert len(payloads) == 2 and all(payload["status"] == "completed" for payload in payloads)
            return web.json_response([{"score": 0}, {"score": 1}])

        async def teacher_unavailable(request):
            teacher_calls.append(await request.json())
            return web.Response(status=503)

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        app.router.add_post("/judge", batch_reward)
        app.router.add_post("/generate", teacher_unavailable)
        async with (
            TestServer(app) as upstream,
            session_actor(
                str(upstream.make_url("")).rstrip("/"),
                cpu_ray_and_tokenizer,
                **(
                    {"observation_dir": str(tmp_path / "loop" / "observability"), "run_id": "test"}
                    if journal and mode in {"zero", "model_error"}
                    else {}
                ),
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
            sid = "complete-cpu-trial"
            events = []
            loop = None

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

            async def sandbox_api(request):
                if (
                    mode in {"create_rejected", "create_unknown", "create_limited"}
                    and request.method == "POST"
                    and request.path == "/v1/sandboxes"
                ):
                    create_calls.append(request.path)
                    return web.Response(
                        status={"create_rejected": 400, "create_unknown": 503, "create_limited": 429}[mode],
                        text="fixture project quota" if mode == "create_limited" else None,
                    )
                if mode == "cleanup_failed" and request.method == "DELETE":
                    return web.Response(status=503)
                return await platform(request)

            key, verifier = tmp_path / "key", tmp_path / "verifier.py"
            key.write_text("external-test-key")
            verifier.write_text(
                "from pathlib import Path\nimport sys\n"
                "marker = (Path(sys.argv[1])/'marker').read_text()\n"
                "if marker == 'missing': sys.exit(0)\n"
                "(Path(sys.argv[2])/'reward').write_text('1' if marker == 'confirmed' else '0')\n"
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
                async with platform_server(sandbox_api) as endpoint:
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
                            tool_env={"MINI_AGENT_TEST_RESOURCE_ENV": "2"} if mode == "zero" else {},
                            max_turns=5,
                        ),
                        decode_grade=decode,
                    )
                    task = TaskInput(
                        ("test", "complete"),
                        "Write marker then submit.",
                        {
                            "services": [],
                            "sandboxes": {"main": {"image": "test"}},
                            "prepare": {
                                "main": {
                                    "workspace": str(workspace),
                                    "public_bundle": None,
                                    "setup": None,
                                }
                            },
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
                    judger = teacher_config = None
                    if mode == "batch_judge":
                        from xtuner.v1.rl.judger import Judger

                        class HTTPBatchJudger(Judger):
                            async def judge_payload(self, payload):
                                payload = [{**item, "status": item["status"].value} for item in payload]
                                async with ClientSession(trust_env=False) as client:
                                    response = await client.post(upstream.make_url("/judge"), json=payload)
                                    response.raise_for_status()
                                    return await response.json()

                        judger = HTTPBatchJudger()
                    if mode == "teacher_failed":
                        from xtuner.v1.rl.distillation.config import (
                            RolloutTeacherConfig,
                            RolloutTeacherScorerConfig,
                            TeacherTargetConfig,
                        )

                        teacher_config = RolloutTeacherScorerConfig(
                            teachers=[
                                RolloutTeacherConfig(
                                    name="test", endpoints=[str(upstream.make_url(""))], max_retry_per_sample=0
                                )
                            ],
                            data_source_teacher_map={"test": "test"},
                            target_config=TeacherTargetConfig(mode="sampled_token"),
                        )
                    loop = TrialAgentLoopConfig(
                        hf_checkpoint=cpu_ray_and_tokenizer,
                        trial_cfg=cfg,
                        model_name="test",
                        model_url=url,
                        work_dir=tmp_path / "loop",
                        limits=SequenceLimits(4096, 1 if mode == "pack" else 4096, 100),
                        budgets=ctx.budgets,
                        sample_params=SampleParams(max_tokens=100, sampling_seed=42),
                        dispatch_mode="ray_task",
                        trial_cpus=0.5,
                        max_concurrent_samples=1,
                        min_valid_attempts=3 if mode == "min_attempts" else 2,
                        require_reward_variation=mode != "same_reward_allowed",
                        enable_batch_judge=mode == "batch_judge",
                        observability=journal,
                    ).build(
                        controller,
                        judger=judger,
                        is_valid_sample_fn=(lambda group: mode != "invalid_group")
                        if mode in {"invalid_group", "teacher_failed"}
                        else None,
                        rollout_teacher_scorer_config=teacher_config,
                    )
                    state = RolloutState(
                        group_id=1,
                        rollout_id=0,
                        message=[{"role": "user", "content": task.instruction}],
                        extra_fields={"task": task.to_dict(), "origin_data_source": "test"},
                        session_id=123,
                    )
                    # The new loop owns session identity, not a fixed Runner-level SID.
                    sid = "123"
                    if mode == "model_error":
                        from xtuner.v1.rl.observability import read_report

                        with pytest.raises(Exception, match="MODEL_UNSETTLED"):
                            await asyncio.wait_for(loop.generate_sample(state), 45)
                        if not journal:
                            assert platform.deleted and not events
                            return
                        report = read_report(tmp_path / "loop")
                        assert report["execution"]["attempts"]["failed"] == 1
                        assert report["attempts"]["123"]["error"]["code"] == "MODEL_UNSETTLED"
                        assert report["solution"]["before_admission"]["scored"] == 0
                        assert report["model"]["requests"]["failed"] == 1
                        assert report["resources"]["cleanup"]["attempts"]["confirmed"] == 1
                        assert not events
                        return
                    if mode == "queued":
                        loop.config.trial_cpus = 3  # More credits than this real CPU cluster owns.
                        loop.config.budgets = Budgets(attempt=0.05, request=10)
                    if mode == "cancelled":
                        from xtuner.v1.rl.observability import read_report

                        owner = asyncio.create_task(loop.generate_sample(state))
                        async with asyncio.timeout(35):
                            while not (workspace / "cancel.started").exists():
                                if owner.done():
                                    await owner
                                await asyncio.sleep(0.02)
                        owner.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await owner
                        if journal:
                            report = read_report(tmp_path / "loop")
                            assert report["execution"]["attempts"]["cancelled"] == 1
                            assert report["execution"]["attempts"]["finished"] == 1
                            assert report["coverage"]["duplicate_terminals"] == 0
                            assert report["resources"]["cleanup"]["attempts"]["confirmed"] == 1
                        assert not events and platform.deleted
                        # This HTTP fixture acknowledges deletion without an OS
                        # container. Actual descendant reaping is exercised by
                        # the native worker process tests, including SIGTERM.
                        assert not await get_store().list_sessions.remote()
                        return
                    if mode in {
                        "group",
                        "same_reward",
                        "partial_grade",
                        "too_few",
                        "same_reward_allowed",
                        "batch_judge",
                        "invalid_group",
                        "teacher_failed",
                        "all_failed",
                        "min_attempts",
                    }:
                        other = state.model_copy(deep=True, update={"session_id": 124, "rollout_id": 1})
                        inputs = [state, other]
                        if mode in {"partial_grade", "batch_judge"}:
                            inputs.append(state.model_copy(deep=True, update={"session_id": 125, "rollout_id": 2}))
                        group = await asyncio.wait_for(loop.generate_group(inputs), 90)
                        assert len(group) == (1 if mode == "too_few" else 2)
                        if mode in {"invalid_group", "teacher_failed", "all_failed", "min_attempts"}:
                            from xtuner.v1.rl.observability import read_report

                            expected_status = (
                                Status.FAILED if mode in {"teacher_failed", "all_failed"} else Status.FILTERED
                            )
                            assert all(item.status == expected_status and item.train_meta is None for item in group)
                            assert {item.session_id for item in group} == {123, 124}
                            report = read_report(tmp_path / "loop")
                            reason = {
                                "invalid_group": "filtered",
                                "teacher_failed": "failed",
                                "all_failed": "RESULT_MISSING",
                                "min_attempts": "too_few_attempts",
                            }[mode]
                            assert report["admission"]["group"] == {
                                "accepted": 0,
                                "rejected": 2,
                                "reasons": {reason: 2},
                            }
                            if mode == "all_failed":
                                assert all(
                                    item.reward is None and "RESULT_MISSING" in item.error_msg for item in group
                                )
                                assert report["execution"]["attempts"]["failed"] == 2
                            else:
                                assert {item.reward["score"] for item in group} == {0, 1}
                                assert report["execution"]["attempts"]["completed"] == 2
                            if mode == "teacher_failed":
                                assert len(teacher_calls) == 2
                                assert all("Teacher 'test'" in item.error_msg for item in group)
                            assert platform.deleted and not await get_store().list_sessions.remote()
                            return
                        if mode == "same_reward_allowed":
                            assert all(
                                item.status == Status.COMPLETED and item.train_meta is not None for item in group
                            )
                            assert {item.reward["score"] for item in group} == {1}
                            assert not await get_store().list_sessions.remote()
                            return
                        if mode == "batch_judge":
                            from xtuner.v1.rl.observability import read_report

                            assert len(judge_calls) == 1
                            assert {item.reward["score"] for item in group} == {0, 1}
                            assert all(
                                item.status == Status.COMPLETED and item.train_meta is not None for item in group
                            )
                            report = read_report(tmp_path / "loop")
                            assert report["execution"]["attempts"]["started"] == 3
                            assert report["execution"]["attempts"]["completed"] == 2
                            assert report["execution"]["attempts"]["failed"] == 1
                            assert report["solution"]["before_admission"] == {"scored": 2, "solved": 2, "rate": 1}
                            assert report["admission"]["group"] == {
                                "accepted": 2,
                                "rejected": 1,
                                "reasons": {"accepted": 2, "RESULT_MISSING": 1},
                            }
                            assert len(events) == 3 and platform.deleted
                            assert not await get_store().list_sessions.remote()
                            return
                        if mode == "partial_grade":
                            from xtuner.v1.rl.observability import read_report

                            assert {item.reward["score"] for item in group} == {0, 1}
                            report = read_report(tmp_path / "loop")
                            assert report["execution"]["attempts"]["started"] == 3
                            assert report["execution"]["attempts"]["completed"] == 2
                            assert report["execution"]["attempts"]["failed"] == 1
                            assert report["solution"]["before_admission"] == {"scored": 2, "solved": 1, "rate": 0.5}
                            assert report["admission"]["group"] == {
                                "accepted": 2,
                                "rejected": 1,
                                "reasons": {"accepted": 2, "RESULT_MISSING": 1},
                            }
                            assert report["attempts"]["125"]["error"] == {
                                "code": "RESULT_MISSING",
                                "phase": "job",
                                "detail": "reward",
                            }
                            assert report["coverage"]["duplicate_terminals"] == 0
                            assert report["resources"]["cleanup"]["attempts"]["confirmed"] == 3
                            assert platform.deleted
                            assert not await get_store().list_sessions.remote()
                            return
                        if mode in {"same_reward", "too_few"}:
                            from xtuner.v1.rl.observability import read_report

                            assert all(item.status == Status.FILTERED and item.train_meta is None for item in group)
                            report = read_report(tmp_path / "loop")
                            assert report["admission"]["group"] == {
                                "accepted": 0,
                                "rejected": 2,
                                "reasons": {"same_reward": 2}
                                if mode == "same_reward"
                                else {
                                    "too_few_attempts": 1,
                                    "RESULT_MISSING": 1,
                                },
                            }
                            assert not await get_store().list_sessions.remote()
                            return
                        assert {item.reward["score"] for item in group} == {0, 1}
                        assert all(item.status == Status.COMPLETED for item in group)
                        ready = group[0]
                    else:
                        parts = await asyncio.wait_for(loop.generate_sample(state), 45)
                        assert len(parts) == 1
                        ready = parts[0]
                    if mode == "create_limited":
                        from xtuner.v1.rl.observability import read_report

                        assert ready.status == Status.FAILED and ready.reward is None
                        assert ready.extra_fields["agent_failure"] == {
                            "code": "RESOURCE_RATE_LIMITED",
                            "phase": "create",
                            "detail": "429: fixture project quota",
                        }
                        other = state.model_copy(deep=True, update={"session_id": 124, "rollout_id": 1})
                        await asyncio.wait_for(loop.generate_sample(other), 45)
                        report = read_report(tmp_path / "loop")
                        assert len(create_calls) == 2  # new Attempts; never replay either POST
                        assert report["execution"]["attempts"]["failed"] == 2
                        assert report["resources"]["cleanup"]["resources"]["unknown_creates"] == 0
                        wait = report["timing"]["dispatch/rate_limit_backoff"]
                        assert wait["count"] == 2 and wait["min_s"] >= 5
                        return
                    if mode in {"create_rejected", "create_unknown"}:
                        from xtuner.v1.rl.observability import read_report

                        assert ready.status == Status.FAILED and ready.reward is None
                        report = read_report(tmp_path / "loop")
                        assert report["execution"]["attempts"]["failed"] == 1
                        assert report["solution"]["before_admission"]["scored"] == 0
                        expected = {
                            "known": 0,
                            "failed": int(mode == "create_rejected"),
                            "unknown": int(mode == "create_unknown"),
                            "in_flight": 0,
                        }
                        assert report["resources"]["creation"]["operations"] == expected
                        assert report["resources"]["creation"]["by_image"]["test"]["operations"] == expected
                        assert report["resources"]["creation"]["failure_rate"] == (
                            1.0 if mode == "create_rejected" else None
                        )
                        assert report["resources"]["cleanup"]["resources"]["unknown_creates"] == expected["unknown"]
                        assert ("400" if mode == "create_rejected" else "503") in ready.error_msg
                        assert not calls and not platform.deleted
                        return
                    if mode in {"pack", "queued"}:
                        from xtuner.v1.rl.observability import read_report

                        assert ready.status == Status.FAILED
                        assert ready.reward is None
                        assert ("SEQUENCE_LIMIT" if mode == "pack" else "ATTEMPT_TIMEOUT") in ready.error_msg
                        assert not await get_store().list_sessions.remote()
                        assert len(calls) == (2 if mode == "pack" else 0)
                        if mode == "queued":
                            assert not platform.calls
                        report = read_report(tmp_path / "loop")
                        assert report["execution"]["attempts"]["finished"] == 1
                        assert report["coverage"]["duplicate_terminals"] == 0
                        if mode == "pack":
                            assert report["execution"]["attempts"]["completed"] == 1
                            assert report["attempts"]["123"]["score"] == 1
                            assert report["attempts"]["123"]["admission"]["trace"]["reason"] == "SEQUENCE_LIMIT"
                        else:
                            assert report["execution"]["attempts"]["timeout"] == 1
                            assert report["attempts"]["123"]["ray_task_id"]
                        return
                    if mode == "cleanup_failed":
                        from xtuner.v1.rl.observability import read_report

                        report = read_report(tmp_path / "loop")
                        assert ready.status == Status.COMPLETED and ready.reward == {"score": 1}
                        assert report["execution"]["attempts"]["completed"] == 1
                        assert report["resources"]["cleanup"]["attempts"]["incomplete"] == 1
                        assert report["resources"]["cleanup"]["resources"]["remaining"] == 1
                        assert report["attempts"]["123"]["cleanup"]["remaining_ids"] == ["owned-main"]
                        return
                    assert ready.status == Status.COMPLETED, ready.error_msg
                    assert ready.reward == {"score": 0 if mode == "zero" else 1}
                    assert ready.response_model_steps.tolist() == [0] * len(ready.response_ids)
                    expected_requests = 1 if mode == "context" else 2
                    expected_supervised = 1 if mode in {"context", "length"} else 2
                    assert [label for label in ready.labels if label != -100] == [2] * expected_supervised
                    assert [lp for lp, label in zip(ready.logprobs, ready.labels) if label != -100] == [
                        -0.25
                    ] * expected_supervised
                    assert ready.train_meta.supervised_tokens == expected_supervised
                    assert ready.extra_fields["agent_terminal"] == (
                        "ContextLimit" if mode == "context" else "Complete"
                    )
                    assert ready.finish_reason == ("length" if mode in {"length", "context"} else "stop")
                    assert len(ready.extra_fields["request_ids"]) == expected_requests
                    assert len(calls) == (4 if mode == "group" else 2)
                    assert sid not in await get_store().list_sessions.remote()
                    if mode == "zero":
                        from xtuner.v1.rl.observability import read_report

                        report = read_report(tmp_path / "loop")
                        assert report["execution"]["attempts"]["started"] == 1
                        assert report["execution"]["attempts"]["finished"] == 1
                        assert report["execution"]["attempts"]["completed"] == 1
                        assert report["solution"]["before_admission"] == {"scored": 1, "solved": 0, "rate": 0.0}
                        assert report["coverage"]["duplicate_terminals"] == 0
                        assert report["resources"]["cleanup"]["attempts"]["confirmed"] == 1
                        attempt = report["attempts"]["123"]
                        assert attempt["task_key"] == ["test", "complete"]
                        assert attempt["group_id"] == 1
                        assert attempt["score"] == 0
                        assert attempt["agent_terminal"] == "Complete"
                        assert attempt["ray_task_id"]
                        assert attempt["resources"][0]["sandbox_id"]
                        assert attempt["request_ids"]
                        grader = next(job for job in attempt["jobs"].values() if job["kind"] == "grader")
                        assert Path(grader["artifact_paths"]["reward"]).read_bytes() == b"0"
                        assert grader["artifact_errors"] == {}
                        assert "sandbox/acquire" in report["timing"]
                        assert "model/settle" in report["timing"]
                        assert "trace/export" in report["timing"]
                        assert "worker/tools/stop" in report["timing"]
                        # The fixture intentionally sends one late request to
                        # prove the private-grading barrier rejects it.
                        assert report["model"]["requests"] == {
                            "completed": 2,
                            "failed": 0,
                            "cancelled": 0,
                            "rejected": 1,
                        }
                        assert report["model"]["admitted_requests"] == 2
                        assert report["model"]["generated_tokens"] == 2
                        assert report["model"]["by_version"] == {"0": 2}
                        assert "model/gate_wait" in report["timing"]
                assert platform.deleted
                assert events == ["private-upload-after-model-settlement"] * (2 if mode == "group" else 1)
            finally:
                if not journal:
                    assert not (tmp_path / "loop" / "observability").exists()
                if loop is not None:
                    await loop._teacher_scorer.aclose()
                ray.kill(controller, no_restart=True)
                ray.kill(worker, no_restart=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("mask_truncated_turns", [True, False])
def test_export_session_forwards_trace_options(mask_truncated_turns):
    # 行为：_export_trace_session 将 require_routed_experts 与 mask_truncated_turns 配置原样透传给 TraceStore。
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialResult
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import TrialAgentLoop

    loop = TrialAgentLoop.__new__(TrialAgentLoop)
    loop.require_routed_experts = True
    loop.config = SimpleNamespace(
        mode="train",
        train_on_timeout=False,
        enable_last_assistant_rollback=False,
        mask_truncated_turns=mask_truncated_turns,
    )
    remote = AsyncMock(return_value=[])
    loop.trace_store = SimpleNamespace(export_session=SimpleNamespace(remote=remote))
    ctx = SimpleNamespace(session_id="sid")
    session = SimpleNamespace(stats=None, confirmed_sid=None)

    result = asyncio.run(loop._export_trace_session(TrialResult(0.0, observed_request_ids=[]), ctx, session))
    assert result == []
    assert remote.await_args.kwargs["require_routed_experts"] is True
    assert remote.await_args.kwargs["mask_truncated_turns"] is mask_truncated_turns
