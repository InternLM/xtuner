"""CPU smoke with real Ray Trials, the mini-swe worker, HTTP and OTLP/gRPC."""

import asyncio
import json
import logging
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from mini_agent import Failure, HarnessSpec, SequenceLimits, WorkerRequest
from sandbox_http_fixture import SandboxPlatform
from test_sandbox_runtime_v3 import platform_server
from test_session_finish_integration import controller_for, cpu_ray_and_tokenizer, session_actor  # noqa: F401

from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
from xtuner.v1.rl.agent_loop.trial_agent_loop import TrialAgentLoopConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    RESULT_DIR,
    TASK_DIR,
    WORKSPACE,
    SandboxRuntimeConfig,
    cmd,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, TaskInput
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig
from xtuner.v1.rl.observability import Observation, read_report
from xtuner.v1.rl.rollout.affinity_router import SessionAffinityRouter
from xtuner.v1.rl.rollout.controller import ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS, RolloutController
from xtuner.v1.rl.rollout.rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from xtuner.v1.rl.rollout.trace_store import get_store
from xtuner.v1.rl.rollout.worker import RolloutWorkerInitResult
from xtuner.v1.rl.rollout.worker_registry import RolloutWorkerRegistry
from xtuner.v1.rl.trace import TraceConfig, close_trace, configure_trace, get_trace_env_vars
from xtuner.v1.rl.utils import CPUResourceManager, CPUResourcesConfig, set_cpu_resource_manager


def _attributes(span):
    return {item.key: getattr(item.value, item.value.WhichOneof("value")) for item in span.attributes}


def _assert_trace(spans, sid, records, *, journal):
    relevant = [span for span in spans if _attributes(span).get("xtuner.session_id") == sid]
    by_name = {span.name: span for span in relevant}
    root, trial, agent = (by_name[name] for name in ("trial/attempt", "trial/run", "agent/run"))
    assert not root.parent_span_id
    assert trial.parent_span_id == by_name["dispatch/total"].span_id
    assert agent.parent_span_id == trial.span_id
    assert {span.trace_id for span in relevant} == {root.trace_id}
    assert [event.name for event in root.events] == ["trace_exported", "admission_decided"]
    requests = [span for span in relevant if span.name == "model/request"]
    assert len(requests) == len({span.span_id for span in requests}) == 2
    assert {span.parent_span_id for span in requests} == {agent.span_id}
    assert {span.parent_span_id for span in relevant if span.name == "model/gate_wait"} == {
        span.span_id for span in requests
    }
    for request in requests:
        attrs = _attributes(request)
        assert attrs["model.version"] == 7
        assert attrs["model.gate_wait_s"] >= 0
        assert attrs["prompt.tokens"] > 0 and attrs["completion.tokens"] == 1
        assert attrs["xtuner.status"] == "completed"
        assert [item.string_value for item in attrs["xtuner.span_name_path"].values][-2:] == [
            "agent/run",
            "model/request",
        ]
    verify = [span for span in relevant if span.name == "verification/run"]
    assert len(verify) == 1
    verification = [
        event
        for event in records
        if event.get("session_id") == sid and event["data"].get("phase") == "verification/run"
    ]
    if journal:
        assert Counter(row["event"] for row in verification) == {"phase_started": 1, "phase_finished": 1}
        assert {row["data"]["span_id"] for row in verification} == {
            _attributes(verify[0])["xtuner.observation_span_id"]
        }
    else:
        assert not verification
    assert not verify[0].events
    print(
        f"SID {sid}: trace={root.trace_id.hex()} trial={trial.span_id.hex()} agent={agent.span_id.hex()} "
        f"model={[span.span_id.hex() for span in requests]} gate_version=7"
    )
    return root, trial


def test_real_ray_rollout_otlp(cpu_ray_and_tokenizer, isolated_worker_python, tmp_path, monkeypatch, caplog):  # noqa: F811
    pytest.importorskip("opentelemetry.exporter.otlp.proto.grpc.trace_exporter")
    import grpc
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2_grpc import (
        TraceServiceServicer,
        add_TraceServiceServicer_to_server,
    )

    sampling_ratio = os.environ.get("XTUNER_TEST_ROLLOUT_SAMPLE_RATIO", "1.0")
    journal = os.environ.get("XTUNER_TEST_ROLLOUT_JOURNAL", "1") == "1"
    sampled = float(sampling_ratio) == 1
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "parentbased_traceidratio")
    monkeypatch.setenv("OTEL_TRACES_SAMPLER_ARG", sampling_ratio)
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "50")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_TIMEOUT", "0.25")
    caplog.set_level(logging.WARNING, logger="opentelemetry.exporter.otlp.proto.grpc.exporter")

    exported = []

    class Receiver(TraceServiceServicer):
        def Export(self, request, context):
            exported.extend(
                span for resource in request.resource_spans for scope in resource.scope_spans for span in scope.spans
            )
            return ExportTraceServiceResponse()

    async def scenario(receiver):
        directory = tmp_path / "observability"
        platforms = {}
        calls = Counter()
        first_turns = asyncio.Event()
        key = tmp_path / "sandbox-key"
        key.write_text("test-sandbox-key")

        async def platform(request):
            if request.method == "POST" and request.path == "/v1/sandboxes":
                handle = f"sandbox-{len(platforms)}"
                platforms[handle] = SandboxPlatform(tmp_path / handle)
                return web.json_response({"id": handle})
            return await platforms[request.path.split("/")[3]](request)

        async def backend(request):
            body = await request.json()
            seed = body.get("seed")
            calls[seed] += 1
            if calls[42] and calls[43]:
                first_turns.set()
            if seed in {42, 43} and calls[seed] == 1:
                await asyncio.wait_for(first_turns.wait(), 15)
            command = (
                "printf smoke-private-command > marker"
                if calls[seed] == 1
                else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
            )
            return web.json_response(
                {
                    "id": "backend-id",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "smoke",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "smoke-private-response",
                                "tool_calls": [
                                    {
                                        "id": f"call-{seed}-{calls[seed]}",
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

        def state_for(sid):
            workspace = tmp_path / f"workspace-{sid}"
            workspace.mkdir()
            task = TaskInput(
                ("swe", str(sid)),
                "smoke-private-prompt",
                {
                    "services": [],
                    "sandboxes": {"main": {"image": "swe-cpu-fixture"}},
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
                            "/bin/sh",
                            "-c",
                            f'cat "$1/marker" >/dev/null && printf {int(sid != 102)} > "$2/reward"; exit {7 if sid == 104 else 0}',
                            "smoke-private-verifier",
                            WORKSPACE,
                            RESULT_DIR,
                        ),
                        "outputs": ["reward"],
                    },
                    "grade_options": {},
                },
            )
            if os.environ.get("XTUNER_TEST_SEPARATE_GRADER") == "1":
                # Exercise the same real Ray/worker/SessionServer chain through both deletion barriers.
                task.data.clear()
                task.data.update(
                    {
                        "sandboxes": {
                            name: {"image": "math-cpu-fixture", "release": "after_last_use"}
                            for name in ("solver", "judge")
                        },
                        "prepare": {"solver": {"workspace": str(workspace)}},
                        "services": [],
                        "run_agent": {"sandbox": "solver", "outputs": {"candidate": "marker"}},
                        "verify": {
                            "sandbox": "judge",
                            "inputs": {"submission": "candidate"},
                            "command": cmd(
                                "/bin/sh",
                                "-c",
                                f'cat "$1/submission" >/dev/null && printf {int(sid != 102)} > "$2/reward"; exit {7 if sid == 104 else 0}',
                                "smoke-private-verifier",
                                TASK_DIR,
                                RESULT_DIR,
                            ),
                            "outputs": ["reward"],
                        },
                        "grade_options": {},
                    }
                )
            return RolloutState(
                group_id=17,
                rollout_id=sid - 101,
                session_id=sid,
                message=[{"role": "user", "content": task.instruction}],
                extra_fields={"task": task.to_dict()},
            )

        def grade(evidence, options):
            assert Path(__import__("xtuner").__file__).resolve().is_relative_to(Path.cwd())
            assert os.environ["OTEL_TRACES_SAMPLER"] == "parentbased_traceidratio"
            assert os.environ["OTEL_TRACES_SAMPLER_ARG"] == sampling_ratio
            if evidence.return_code != 0:
                return Failure("VERIFIER_EXIT", "verifier", str(evidence.return_code))
            return float(evidence.files["reward"])

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        async with (
            platform_server(platform) as endpoint,
            TestServer(app) as upstream,
            session_actor(
                str(upstream.make_url("")).rstrip("/"),
                cpu_ray_and_tokenizer,
                request_timeout=25,
                model_step=7,
                observation_dir=str(directory) if journal else None,
                run_id="smoke",
            ) as (model_server, model_url),
        ):
            router = SessionAffinityRouter("127.0.0.1")
            _, worker = controller_for(model_server, model_url)

            @ray.remote(num_cpus=0, num_gpus=0, concurrency_groups=ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS)
            class Controller(RolloutController):
                def __init__(self, worker, url, model_server):
                    process = RolloutServerProcess(0, (0,), (0,))
                    self.registry = RolloutWorkerRegistry(
                        rollout_topology=RolloutTopology((RolloutEngine((0,), "unused", (process,)),))
                    )
                    self.registry.register_started_servers(
                        init_results=[RolloutWorkerInitResult(0, "external-model", url, session_server=model_server)],
                        workers_by_rank=[worker],
                    )
                    self.proxy_manager = None

            controller = Controller.remote(worker, model_url, model_server)
            loop = None
            try:
                router.replace_backends([model_url])
                set_cpu_resource_manager(CPUResourceManager(accelerator_placement_groups=None))
                loop = TrialAgentLoopConfig(
                    hf_checkpoint=cpu_ray_and_tokenizer,
                    cpu_resources=CPUResourcesConfig(num_cpus_per_worker=0.5),
                    trial_cfg=SandboxTrialConfig(
                        runtime=SandboxRuntimeConfig(
                            endpoint=endpoint,
                            project="test",
                            credential_file=str(key),
                            harness=HarnessSpec(
                                "mini_swe", python=isolated_worker_python, options={"prompt_profile": "mini"}
                            ),
                            require_clean_exit=True,
                        ),
                        decode_grade=grade,
                    ),
                    model_name="smoke",
                    model_url=router.url,
                    work_dir=tmp_path,
                    limits=SequenceLimits(4096, 4096, 100),
                    budgets=Budgets(attempt=120, agent=90, request=40, verifier=10, cleanup=5),
                    sample_params=SampleParams(max_tokens=100, sampling_seed=42),
                    dispatch_mode="ray_task",
                    trial_cpus=0.5,
                    max_concurrent_samples=2,
                    observability=journal,
                ).build(controller)
                result = await asyncio.wait_for(loop.generate_group.remote([state_for(101), state_for(102)]), 150)
                assert {row.session_id: row.reward["score"] for row in result} == {101: 1, 102: 0}
                assert all(row.status == Status.COMPLETED and row.train_meta.supervised_tokens == 2 for row in result)
                assert all(row.response_model_steps == [7] * len(row.response_ids) for row in result)
                assert calls == {42: 2, 43: 2}
                assert len(platforms) == (4 if os.environ.get("XTUNER_TEST_SEPARATE_GRADER") == "1" else 2) and all(
                    value.deleted for value in platforms.values()
                )
                assert not await get_store().list_sessions.remote()
                for path in tmp_path.glob("sandbox-*/private/jobs/*/request.json"):
                    worker_request = WorkerRequest.from_json(path.read_text())
                    assert {"traceparent", "baggage"} <= worker_request.trace_carrier.keys()
                    flags = worker_request.trace_carrier["traceparent"].split("-")[-1]
                    assert flags == ("01" if sampled else "00")
                assert len(list(tmp_path.glob("sandbox-*/private/jobs/*/request.json"))) == 2

                async with ClientSession(trust_env=False) as client:
                    response = await client.post(
                        router.url + "/v1/chat/completions",
                        json={
                            "session_id": "legacy",
                            "model": "smoke",
                            "messages": [{"role": "user", "content": "legacy"}],
                        },
                    )
                    assert response.status == 200
                    legacy_id = (await response.json())["id"]
                await model_server.finish_agent_session.remote("legacy", 10)
                await get_store().release_sessions.remote(["legacy"])

                error = RuntimeError("smoke-private-exception-payload")
                with pytest.raises(RuntimeError) as caught:
                    with Observation(None, {"session_id": "failure"}).phase(
                        "verification/run", command="smoke-private-command"
                    ):
                        raise error
                assert caught.value is error
                records = [
                    json.loads(line)
                    for path in directory.glob("events.*.jsonl")
                    for line in path.read_text().splitlines()
                ]
                if journal:
                    report = read_report(directory)
                    assert report["solution"]["before_admission"] == {"scored": 2, "solved": 1, "rate": 0.5}
                    assert report["resources"]["cleanup"]["attempts"]["confirmed"] == 2
                    assert report["model"]["by_version"] == {"7": 5}
                    assert report["admission"]["group"]["accepted"] == 2
                    legacy = read_report(directory, session_id="legacy")
                    assert legacy["attempts"]["legacy"]["model_request_ids"] == [legacy_id]
                    (group_timing,) = [
                        row
                        for row in records
                        if row["event"] == "phase_finished" and row["data"].get("phase") == "admission/group"
                    ]
                    assert group_timing["group_id"] == 17 and "session_id" not in group_timing
                else:
                    assert not directory.exists()

                # A real grader failure must still settle the original worker, model and both boxes.
                (failed,) = await asyncio.wait_for(loop.generate_sample.remote(state_for(104)), 150)
                assert failed.status == Status.FAILED and failed.reward is None
                assert failed.extra_fields["agent_failure"]["code"] == "VERIFIER_EXIT"
                assert not await get_store().list_sessions.remote()
                assert all(value.deleted for value in platforms.values())

                if not sampled:
                    await asyncio.sleep(0.26)
                    assert not exported
                    print(f"Unselected roots: {len(records)} JSONL events, zero exported spans")
                    return
                async with asyncio.timeout(15):
                    while True:
                        span_keys = Counter(
                            (_attributes(span).get("xtuner.session_id"), span.name) for span in exported
                        )
                        if (
                            all(
                                # 跨进程 OTLP 批次独立抵达，等齐待验证的回执才检查父子关系。
                                span_keys[str(sid), "trial/attempt"] == 1
                                and span_keys[str(sid), "trial/run"] == 1
                                and span_keys[str(sid), "agent/run"] == 1
                                and span_keys[str(sid), "model/request"] == 2
                                and span_keys[str(sid), "model/gate_wait"] == 2
                                and span_keys[str(sid), "verification/run"] == 1
                                for sid in (101, 102)
                            )
                            and span_keys["legacy", "model/request"]
                            and span_keys["failure", "verification/run"]
                            and span_keys["104", "trial/attempt"] == 1
                            and span_keys["104", "model/request"] == 2
                        ):
                            break
                        await asyncio.sleep(0.05)
                failed_spans = [span for span in exported if _attributes(span).get("xtuner.session_id") == "104"]
                failed_by_name = {span.name: span for span in failed_spans}
                assert len({span.trace_id for span in failed_spans}) == 1
                assert failed_by_name["trial/run"].parent_span_id == failed_by_name["dispatch/total"].span_id
                assert failed_by_name["agent/run"].parent_span_id == failed_by_name["trial/run"].span_id
                assert len([span for span in failed_spans if span.name == "verification/run"]) == 1
                assert {span.parent_span_id for span in failed_spans if span.name == "model/request"} == {
                    failed_by_name["agent/run"].span_id
                }

                first, first_trial = _assert_trace(exported, "101", records, journal=journal)
                second, second_trial = _assert_trace(exported, "102", records, journal=journal)
                assert first.trace_id != second.trace_id
                assert max(first_trial.start_time_unix_nano, second_trial.start_time_unix_nano) < min(
                    first_trial.end_time_unix_nano, second_trial.end_time_unix_nano
                )
                assert next(
                    span for span in exported if _attributes(span).get("xtuner.session_id") == "legacy"
                ).trace_id
                legacy_request = next(
                    span
                    for span in exported
                    if _attributes(span).get("xtuner.session_id") == "legacy" and span.name == "model/request"
                )
                assert not legacy_request.parent_span_id
                failure = next(span for span in exported if _attributes(span).get("xtuner.session_id") == "failure")
                assert _attributes(failure)["error.type"] == "RuntimeError"
                assert not failure.status.message
                assert all(b"smoke-private" not in span.SerializeToString() for span in exported)

                # Removing the real receiver must leave the next real Attempt and the diagnostic caller intact.
                assert receiver.stop(0).wait(2)
                for _ in range(8):
                    with Observation(None, {"session_id": "outage"}).phase("verification/run"):
                        await asyncio.sleep(0.06)
                (outage_result,) = await asyncio.wait_for(loop.generate_sample.remote(state_for(103)), 150)
                assert outage_result.status == Status.COMPLETED and outage_result.reward == {"score": 1}
                assert len(platforms) == (8 if os.environ.get("XTUNER_TEST_SEPARATE_GRADER") == "1" else 4) and all(
                    value.deleted for value in platforms.values()
                )
                assert not await get_store().list_sessions.remote()
                warnings = [
                    row for row in caplog.records if row.name == "opentelemetry.exporter.otlp.proto.grpc.exporter"
                ]
                assert len(warnings) == 1 and "UNAVAILABLE" in warnings[0].getMessage()
            finally:
                router.close()
                if loop is not None:
                    ray.kill(loop, no_restart=True)
                ray.kill(controller, no_restart=True)
                ray.kill(worker, no_restart=True)
                set_cpu_resource_manager(None)

    with ThreadPoolExecutor(max_workers=2) as threads:
        receiver = grpc.server(threads)
        port = receiver.add_insecure_port("127.0.0.1:0")
        add_TraceServiceServicer_to_server(Receiver(), receiver)
        receiver.start()
        try:
            configure_trace(
                TraceConfig(enabled=True, enable_rollout_trace=True, external_otlp_endpoint=f"127.0.0.1:{port}")
            )
            assert get_trace_env_vars()["OTEL_TRACES_SAMPLER_ARG"] == sampling_ratio
            asyncio.run(scenario(receiver))
        finally:
            started = time.monotonic()
            close_trace()
            assert time.monotonic() - started < 3
            assert receiver.stop(0).wait(2)
