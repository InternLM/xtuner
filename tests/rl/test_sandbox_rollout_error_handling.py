"""CPU sample production through real Sandbox, model, Store and producer boundaries."""

import asyncio
import errno
import json
import logging
import os
import sys
import traceback
from builtins import BaseExceptionGroup
from contextlib import asynccontextmanager
from dataclasses import replace
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import ray
from aiohttp import web
from mini_agent import AgentReport, Failure, HarnessSpec, encode_worker_result
from ray.actor import ActorMethod
from sandbox_http_fixture import SandboxPlatform
from test_attempt_execution import model_session, ship_runner, wait_for_file  # noqa: F401
from test_sample_ownership import ObservedState, assert_discarded, clear_observer, gate_rpc  # noqa: F401
from test_sandbox_runtime_v3 import context, platform_server
from test_segmented_agent_loop import (  # noqa: F401
    ForkRunner,
    cpu_ray_and_tokenizer,
    get_store,
    services,
    ship_test_runners,
    state,
)
from test_timeout_eval_loop import TimedRunner, ship_timed_runner  # noqa: F401

from xtuner.v1.data_proto.rl_data import Status, discard_rollout_state
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.jobs import Job
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    RESULT_DIR,
    PreparedWorkspace,
    ResourceHandle,
    SandboxConfig,
    WorkerCrashError,
    cmd,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, TaskInput, TrialResult
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.execution import execute_trial
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrial, SandboxTrialConfig
from xtuner.v1.rl.agent_loop_manager import (
    AsyncProduceStrategyConfig,
    DisaggAsyncProduceStrategyConfig,
    DisaggProduceContext,
    DisaggProduceProgress,
    ProduceContext,
    ProduceProgress,
    SyncProduceStrategyConfig,
)
from xtuner.v1.rl.agent_loop_manager.produce_utils import _TaskRunner, build_production_progress, take_train_batch
from xtuner.v1.rl.agent_loop_manager.sampler import Sampler, SamplerConfig
from xtuner.v1.rl.observability import read_report
from xtuner.v1.rl.replay_buffer import FIFOReplayPolicy, NaiveStorage, ReplayBuffer
from xtuner.v1.utils import get_logger


pytestmark = pytest.mark.usefixtures("cpu_ray_and_tokenizer")


class UnexpectedTrialError(Exception):
    pass


class UnexpectedCleanupError(Exception):
    pass


class ScenarioTrial(SandboxTrial):
    """Real SandboxTrial shell with task-specific fault injection and model work."""

    async def run_task(self, task, sandbox):
        (self.ctx.output_dir / "trial-process.json").write_text(
            json.dumps({"pid": os.getpid(), "fail_fast": self.ctx.fail_fast, "gpu": ray.get_gpu_ids()})
        )
        resource = await sandbox.acquire("main", image="test-image")
        if isinstance(resource, Failure):
            return resource
        scenario = task.data["scenario"]
        if scenario == "slow_business_error":
            if failure_release := task.data.get("failure_release"):
                await wait_for_file(Path(failure_release))
            else:
                await asyncio.sleep(0.1)
        if scenario in {"business_error", "slow_business_error"}:
            raise UnexpectedTrialError("grade decoder did not recognize the result fields")
        if scenario == "wait":
            (self.ctx.output_dir / "waiting").touch()
            await asyncio.Event().wait()
        if scenario == "score":
            return TrialResult(1)
        if scenario == "timeout":
            return await TimedRunner(self.cfg, self.ctx).run()
        if scenario == "crash":
            return await sandbox.run_agent(PreparedWorkspace(resource, task.data["workspace"]), task.instruction)
        if scenario in {"grade", "grader_timeout"}:
            evidence = await sandbox.verify(
                resource,
                command=cmd(
                    sys.executable,
                    "-c",
                    "from pathlib import Path; import sys; (Path(sys.argv[1])/'grade').write_text('incomplete')",
                    RESULT_DIR,
                ),
                outputs=["grade"],
                workspace=task.data["workspace"],
            )
            if isinstance(evidence, Failure):
                return evidence
            assert evidence.return_code == 0 and evidence.files == {"grade": b"incomplete"}
            return Failure("VERIFIER_INCOMPLETE", "grade", "grader output has no score")
        if scenario == "slow":
            await asyncio.sleep(0.3)
        return await ForkRunner(self.cfg, self.ctx).run()


class ScenarioConfig(SandboxTrialConfig):
    def build(self, ctx):
        return ScenarioTrial(self, ctx)


@pytest.fixture(scope="module", autouse=True)
def ship_scenarios():
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    yield
    ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])


class LifecyclePlatform:
    """Local HTTP control plane with one distinct receipt per creation POST."""

    def __init__(self, *, create_status=200, delete_status=204):
        self.create_status = create_status
        self.delete_status = delete_status
        self.ids = count(1)
        self.deleted = set()
        self.deleting = asyncio.Event()
        self.release_delete = asyncio.Event()
        self.release_delete.set()

    async def __call__(self, request):
        if request.path.endswith("/ping"):
            return web.json_response({"ok": True})
        if request.method == "POST":
            if self.create_status != 200:
                return web.Response(status=self.create_status)
            return web.json_response({"id": f"sandbox-{next(self.ids)}"})
        sandbox_id = request.path.rsplit("/", 1)[-1]
        if request.method == "DELETE":
            self.deleting.set()
            await self.release_delete.wait()
            if self.delete_status == 204:
                self.deleted.add(sandbox_id)
            return web.Response(status=self.delete_status)
        return web.Response(status=404) if sandbox_id in self.deleted else web.json_response({"state": "running"})


@asynccontextmanager
async def sandbox_config(tmp_path, platform, *, native=False, harness=None):
    key = tmp_path / "platform.key"
    key.write_text("credential-not-for-logs")
    async with platform_server(platform) as endpoint:
        yield ScenarioConfig(
            sandbox=SandboxConfig(
                endpoint=endpoint,
                project="test",
                credential_file=str(key),
                command_mode="native" if native else "detached",
            ),
            harness=harness or HarnessSpec("mini_swe"),
        )


def attempt(sid=21, scenario="normal", **data):
    source = state(sid)
    source.extra_fields["task"]["data"].update(scenario=scenario, **data)
    return source


def failure_code(parts):
    assert len(parts) == 1
    assert parts[0].status == Status.FAILED and parts[0].reward is None
    return parts[0].extra_fields["agent_failure"]["code"]


def error_record(caplog, phase):
    (record,) = [r for r in caplog.records if getattr(r, "production_exception", {}).get("phase") == phase]
    assert record.levelno == logging.ERROR and record.exc_info[2] is not None
    return record.production_exception


def disk_fault(monkeypatch, match, exception):
    write = Path.write_text

    def write_text(path, *args, **kwargs):
        if match(path):
            raise exception
        return write(path, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)


def error_leaves(exc):
    if isinstance(exc, BaseExceptionGroup):
        return [item for cause in exc.exceptions for item in error_leaves(cause)]
    return [exc]


@pytest.mark.parametrize("stop_error", [False, True])
@pytest.mark.parametrize("fail_fast", [False, True])
@pytest.mark.parametrize("fatal_present", [False, True])
def test_host_cancellation_keeps_worker_fatal_and_original_stop_error(
    tmp_path, isolated_worker_python, monkeypatch, stop_error, fail_fast, fatal_present
):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        running, stopped, reading_fatal, release_fatal = (asyncio.Event() for _ in range(4))
        starts = []

        async def provider(request):
            if request.method == "POST" and request.path.endswith("/command"):
                command = await request.json()
                if command.get("background"):
                    starts.append(command)
                    return web.Response(text='data: {"type":"init","text":"worker-id"}\n\n')
            if "/command/status/" in request.path:
                running.set()
                return web.json_response({"running": not stopped.is_set(), "exit_code": 143})
            if request.method == "DELETE" and request.path.endswith("/command"):
                stopped.set()
                return web.Response(status=204)
            if request.path.endswith("/files/download") and request.query["path"].endswith("worker-fatal.txt"):
                assert stopped.is_set()  # The original Job's stop precedes diagnostic handoff.
                reading_fatal.set()
                await release_fatal.wait()
                return (
                    web.Response(body=b"AgentStopUnconfirmed: worker tool cleanup was not confirmed")
                    if fatal_present
                    else web.Response(status=404)
                )
            return await platform(request)

        send = httpx.AsyncClient.send

        async def exchange(client, request, *args, **kwargs):
            response = await send(client, request, *args, **kwargs)
            if stop_error and request.method == "DELETE" and request.url.path.endswith("/command"):
                raise UnexpectedCleanupError("original native stop failed")
            return response

        monkeypatch.setattr(httpx.AsyncClient, "send", exchange)
        async with sandbox_config(
            tmp_path, provider, native=True, harness=HarnessSpec("mini_swe", python=isolated_worker_python)
        ) as cfg:
            ctx = replace(
                context(tmp_path / "attempt", request=3),
                task=TaskInput(("test", "worker-cancel"), "cancel", {"scenario": "crash", "workspace": str(tmp_path)}),
                fail_fast=fail_fast,
            )
            owner = asyncio.create_task(cfg.build(ctx).run())
            try:
                await asyncio.wait_for(running.wait(), 5)
                owner.cancel("host execution cancellation")
                await asyncio.wait_for(reading_fatal.wait(), 5)
                owner.cancel("host diagnostic wait cancellation")
                release_fatal.set()
                with pytest.raises(BaseExceptionGroup) as caught:
                    await owner
                errors = error_leaves(caught.value)
                cancels = [str(error) for error in errors if isinstance(error, asyncio.CancelledError)]
                assert cancels == ["host execution cancellation", "host diagnostic wait cancellation"]
                assert any("AgentStopUnconfirmed" in str(error) for error in errors) is fatal_present
                assert any(isinstance(error, UnexpectedCleanupError) for error in errors) is stop_error
                diagnostics = list((tmp_path / "attempt").glob("worker-*.fatal.txt"))
                assert len(diagnostics) == int(fatal_present)
                if fatal_present:
                    assert "AgentStopUnconfirmed" in diagnostics[0].read_text()
                assert len(starts) == 1 and platform.deleted
            finally:
                release_fatal.set()
                if not owner.done():
                    owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("fail_fast", [False, True])
@pytest.mark.parametrize("source", ["inner", "host"])
def test_host_preserves_inner_timeout_before_agent_budget(
    tmp_path, isolated_worker_python, monkeypatch, fail_fast, source
):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        stopped = False
        log_reads = []

        class FailedLogDecode(httpx.Response):
            @property
            def text(self):
                raise TimeoutError("inner log decoder timed out before Agent budget")

        async def provider(request):
            nonlocal stopped
            if request.method == "POST" and request.path.endswith("/command"):
                command = await request.json()
                if command.get("background"):
                    return web.Response(text='data: {"type":"init","text":"worker-id"}\n\n')
            if "/command/status/" in request.path:
                return web.json_response(
                    {"running": source == "host" and not stopped, "exit_code": 143 if stopped else 0}
                )
            if request.path.endswith("/logs"):
                return web.Response(text="original terminal logs")
            if request.method == "DELETE" and request.path.endswith("/command"):
                stopped = True
                return web.Response(status=204)
            return await platform(request)

        send = httpx.AsyncClient.send

        async def exchange(client, request, *args, **kwargs):
            response = await send(client, request, *args, **kwargs)
            if source == "inner" and request.url.path.endswith("/logs"):
                # The RPC completed; this external decoder fails outside its
                # known SANDBOX_IO conversion, before either Agent timer expires.
                log_reads.append(request.url.path)
                return FailedLogDecode(response.status_code, content=response.content, request=request)
            return response

        monkeypatch.setattr(httpx.AsyncClient, "send", exchange)
        async with sandbox_config(
            tmp_path, provider, native=True, harness=HarnessSpec("mini_swe", python=isolated_worker_python)
        ) as cfg:
            ctx = replace(
                context(tmp_path / "attempt", agent=3 if source == "host" else 30),
                task=TaskInput(("test", "inner-timeout"), "run", {"scenario": "crash", "workspace": str(tmp_path)}),
                fail_fast=fail_fast,
            )
            if source == "host":
                failure = await cfg.build(ctx).run()
                assert isinstance(failure, Failure) and failure.code == "AGENT_TIMEOUT"
            elif fail_fast:
                with pytest.raises(TimeoutError, match="inner log decoder"):
                    await cfg.build(ctx).run()
            else:
                failure = await cfg.build(ctx).run()
                assert isinstance(failure, Failure) and failure.code == "TRIAL_EXECUTION_EXCEPTION"
                assert "inner log decoder" in failure.detail
            assert platform.deleted
            assert stopped if source == "host" else len(log_reads) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("fail_fast", [False, True])
@pytest.mark.parametrize("fatal_present", [False, True])
def test_cancellation_during_worker_report_still_collects_fatal(
    tmp_path, isolated_worker_python, fail_fast, fatal_present
):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        reading, recovering, release = (asyncio.Event() for _ in range(3))
        reads = []

        async def provider(request):
            if request.method == "POST" and request.path.endswith("/command"):
                command = await request.json()
                if command.get("background"):
                    return web.Response(text='data: {"type":"init","text":"worker-id"}\n\n')
            if "/command/status/" in request.path:
                return web.json_response({"running": False, "exit_code": 1})
            if request.path.endswith("/logs"):
                return web.Response(text="worker exited after a tool cleanup failure")
            if request.path.endswith("/files/download") and request.query["path"].endswith("worker-fatal.txt"):
                reads.append(request.path)
                (reading if len(reads) == 1 else recovering).set()
                await release.wait()
                return (
                    web.Response(body=b"AgentStopUnconfirmed: worker report contains an independent cleanup error")
                    if fatal_present
                    else web.Response(status=404)
                )
            return await platform(request)

        async with sandbox_config(
            tmp_path, provider, native=True, harness=HarnessSpec("mini_swe", python=isolated_worker_python)
        ) as cfg:
            ctx = replace(
                context(tmp_path / "attempt", request=3),
                task=TaskInput(("test", "report-cancel"), "read", {"scenario": "crash", "workspace": str(tmp_path)}),
                fail_fast=fail_fast,
            )
            owner = asyncio.create_task(cfg.build(ctx).run())
            try:
                await asyncio.wait_for(reading.wait(), 5)
                owner.cancel("report read cancellation")
                await asyncio.wait_for(recovering.wait(), 5)
                owner.cancel("diagnostic recovery cancellation")
                release.set()
                with pytest.raises(BaseExceptionGroup) as caught:
                    await owner
                errors = error_leaves(caught.value)
                assert [str(e) for e in errors if isinstance(e, asyncio.CancelledError)] == [
                    "report read cancellation",
                    "diagnostic recovery cancellation",
                ]
                assert any(isinstance(e, WorkerCrashError) for e in errors)
                (diagnostic,) = (tmp_path / "attempt").glob("worker-*.fatal.txt")
                diagnostic_text = diagnostic.read_text()
                assert "exit=1" in diagnostic_text and platform.deleted
                expected = "AgentStopUnconfirmed" if fatal_present else "tool cleanup failure"
                assert expected in diagnostic_text
            finally:
                release.set()
                if not owner.done():
                    owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.parametrize("missing_receipt", ["tools", "model"])
def test_private_verifier_waits_for_tools_and_model_receipts(
    tmp_path,
    isolated_worker_python,
    cpu_ray_and_tokenizer,  # noqa: F811
    missing_receipt,
):
    async def scenario():
        uploaded = []

        async def on_upload(path):
            uploaded.append(path)

        platform = SandboxPlatform(tmp_path / "platform", on_upload=on_upload)
        release = asyncio.Event()
        private = tmp_path / "private-verifier.py"
        private.write_text("raise AssertionError('private verifier must not start')")
        (tmp_path / "workspace").mkdir()
        task = TaskInput(
            ("test", "private-barrier"),
            "run",
            {
                "sandboxes": {"main": {"image": "test"}},
                "prepare": {"main": {"workspace": str(tmp_path / "workspace")}},
                "services": [],
                "run_agent": {"sandbox": "main"},
                "verify": {
                    "sandbox": "main",
                    "command": cmd(sys.executable, "private-verifier.py", files={"private-verifier.py": str(private)}),
                    "outputs": [],
                },
                "grade_options": {},
            },
        )

        async def provider(request):
            if request.method == "POST" and request.path.endswith("/command"):
                command = await request.json()
                if command.get("background"):
                    return web.Response(text='data: {"type":"init","text":"worker-id"}\n\n')
            if "/command/status/" in request.path:
                return web.json_response({"running": False, "exit_code": 0})
            if request.path.endswith("/logs"):
                return web.Response(text="")
            if request.path.endswith("/files/download") and request.query["path"].endswith("result.json"):
                result = (
                    Failure("AGENT_STOP_UNCONFIRMED", "stop", "external worker has no tool-stop receipt")
                    if missing_receipt == "tools"
                    else AgentReport("Submitted", None, [])
                )
                return web.Response(body=encode_worker_result(result))
            return await platform(request)

        async with (
            model_session(
                tmp_path / "attempt",
                cpu_ray_and_tokenizer,
                task=task,
                request_budget=2,
                release=release,
            ) as (ctx, server, probe, arrived),
            sandbox_config(
                tmp_path, provider, native=True, harness=HarnessSpec("mini_swe", python=isolated_worker_python)
            ) as scenario_cfg,
        ):
            cfg = SandboxTrialConfig(
                sandbox=scenario_cfg.sandbox, harness=scenario_cfg.harness, decode_grade=lambda *_: 1
            )
            pending = asyncio.create_task(probe("original pending model request"))
            try:
                await asyncio.wait_for(arrived.wait(), 5)
                result = await cfg.build(ctx).run()
                assert isinstance(result, Failure)
                assert result.code == (
                    "AGENT_STOP_UNCONFIRMED" if missing_receipt == "tools" else "TRIAL_EXECUTION_EXCEPTION"
                )
                if missing_receipt == "model":
                    assert "MODEL_UNSETTLED" in result.detail
                assert not any(path.endswith("private-verifier.py") for path in uploaded)
                assert len((await server.request_status.remote())["active"]) == 1 and platform.deleted
            finally:
                release.set()
                response = await pending
                await response.read()

    asyncio.run(scenario())


def test_known_business_failures_are_not_reclassified(tmp_path):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        async with services(tmp_path) as rig, sandbox_config(tmp_path, platform) as cfg:
            loop, config = rig.build(trial_cfg=cfg, fail_fast=True, observability=False)
            grade = await loop.generate_sample(attempt(scenario="grade", workspace=str(tmp_path)))
            assert failure_code(grade) == "VERIFIER_INCOMPLETE"
            assert platform.deleted

            async def reject_before_admission(_):
                return web.Response(text="model admission refused the request", status=503)

            async with platform_server(reject_before_admission) as model_url:
                config.model_url = model_url
                result = await loop.generate_sample(attempt(22))
            assert failure_code(result) == "MODEL_REQUEST_FAILED"
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


@pytest.mark.parametrize("dispatch_mode", ["local", "ray_task"])
@pytest.mark.parametrize("fail_fast", [False, True])
def test_trial_exception_isolated_or_raised_on_real_execution(
    tmp_path,
    caplog,
    dispatch_mode,
    fail_fast,
):
    async def scenario():
        platform = LifecyclePlatform()
        async with services(tmp_path) as rig, sandbox_config(tmp_path, platform) as cfg:
            loop, _ = rig.build(trial_cfg=cfg, dispatch_mode=dispatch_mode, fail_fast=fail_fast, observability=False)
            source = attempt(scenario="business_error")
            source.extra_fields["task"]["instruction"] = "private instruction must not enter the diagnostic fields"
            source.extra_fields["producer_model_step"] = 7
            if fail_fast:
                with pytest.raises(Exception, match="grade decoder") as error:
                    await loop.generate_sample(source)
                if dispatch_mode == "local":
                    assert isinstance(error.value, UnexpectedTrialError)
                    assert traceback.extract_tb(error.value.__traceback__)[-1].name == "run_task"
                else:
                    assert isinstance(error.value, ray.exceptions.RayTaskError)
                    assert "UnexpectedTrialError" in str(error.value) and "in run_task" in str(error.value)
            else:
                assert failure_code(await loop.generate_sample(source)) == "TRIAL_EXECUTION_EXCEPTION"
            first = json.loads((tmp_path / "attempts/21/trial-process.json").read_text())
            assert first["fail_fast"] is fail_fast and not first["gpu"]
            assert (first["pid"] == os.getpid()) is (dispatch_mode == "local")
            assert platform.deleted == {"sandbox-1"}
            if dispatch_mode == "local":
                diagnostic = error_record(caplog, "trial/run")
                assert diagnostic["sid"] == "21" and diagnostic["task"] == ("test", "one")
                assert diagnostic["model"] == "test" and diagnostic["producer_model_step"] == 7
                assert diagnostic["reproduction"]["sampling_seed"] == 42
                assert "private instruction" not in caplog.text and "credential-not-for-logs" not in caplog.text

            parts = await loop.generate_sample(attempt(22))
            assert len(parts) == 2 and all(part.reward == {"score": 1} for part in parts)
            assert platform.deleted == {"sandbox-1", "sandbox-2"}
            assert not await get_store().list_sessions.remote()
            for part in parts:
                discard_rollout_state(part)

    asyncio.run(scenario())


@pytest.mark.parametrize("sandbox_disposition", ["deleted", "ttl", "unknown"])
@pytest.mark.parametrize("fail_fast", [False, True])
def test_cleanup_exception_checks_real_creation_and_deletion_evidence(
    tmp_path,
    monkeypatch,
    caplog,
    sandbox_disposition,
    fail_fast,
):
    async def scenario():
        platform = LifecyclePlatform(
            create_status=503 if sandbox_disposition == "unknown" else 200,
            delete_status=503 if sandbox_disposition == "ttl" else 204,
        )
        async with services(tmp_path) as rig, sandbox_config(tmp_path, platform) as cfg:
            loop, _ = rig.build(
                trial_cfg=cfg,
                fail_fast=fail_fast,
                observability=False,
                budgets=Budgets(attempt=20, request=3, cleanup=0.2),
            )
            if fail_fast or sandbox_disposition == "unknown":
                with pytest.raises(UnexpectedCleanupError, match="cleanup report formatting"):
                    await loop.generate_sample(attempt(scenario="score"))
            else:
                assert failure_code(await loop.generate_sample(attempt(scenario="score"))) == "TRIAL_CLEANUP_EXCEPTION"
                assert "original_outcome=TrialResult(score=1" in caplog.text
            proof = error_record(caplog, "sandbox/cleanup")["isolation"]
            assert proof["ledger_complete"] and proof["local_work_settled"]
            (op,) = proof["registered_ops"]
            if sandbox_disposition == "deleted":
                assert proof["deleted_ops"] == {op: "sandbox-1"} and platform.deleted == {"sandbox-1"}
            elif sandbox_disposition == "ttl":
                assert proof["ttl_ops"] == {op: "sandbox-1"} and not proof["deleted_ops"]
            else:
                assert proof["unaccounted_ops"] == [op]
            platform.create_status = 200
            platform.delete_status = 204
            parts = await loop.generate_sample(attempt(22))
            assert all(part.status == Status.COMPLETED for part in parts)
            assert not await get_store().list_sessions.remote()

    caplog.set_level(logging.INFO)
    disk_fault(
        monkeypatch,
        lambda path: path.name == "cleanup.json" and path.parent.name == "21",
        UnexpectedCleanupError("cleanup report formatting"),
    )
    asyncio.run(scenario())


def test_cleanup_exception_blocks_recovery_of_a_real_partial_timeout(tmp_path, monkeypatch, caplog):
    async def scenario():
        platform = LifecyclePlatform()
        async with services(tmp_path) as rig, sandbox_config(tmp_path, platform) as cfg:
            loop, _ = rig.build(trial_cfg=cfg, train_on_timeout=True, budgets=Budgets(attempt=20, agent=2, request=3))
            result = await loop.generate_sample(attempt(scenario="timeout"))
            assert len(rig.model_calls) == 3
            assert failure_code(result) == "TRIAL_CLEANUP_EXCEPTION"
            assert "original_outcome=Failure(code='AGENT_TIMEOUT'" in caplog.text
            assert "timeout" not in read_report(tmp_path)["admission"]
            assert not await get_store().list_sessions.remote()
            parts = await loop.generate_sample(attempt(22))
            assert len(parts) == 2 and all(part.status == Status.COMPLETED for part in parts)

    caplog.set_level(logging.INFO)
    disk_fault(
        monkeypatch,
        lambda path: path.name == "cleanup.json" and path.parent.name == "21",
        UnexpectedCleanupError("cleanup report formatting"),
    )
    asyncio.run(scenario())


@pytest.mark.parametrize("fail_fast", [False, True])
def test_cleanup_cannot_mask_an_unsettled_original_model_request(
    tmp_path,
    cpu_ray_and_tokenizer,  # noqa: F811
    monkeypatch,
    caplog,
    fail_fast,
):
    async def scenario():
        release = asyncio.Event()
        platform = LifecyclePlatform()
        async with (
            model_session(
                tmp_path,
                cpu_ray_and_tokenizer,
                task=TaskInput(("test", "settle"), "one", {"scenario": "score"}),
                request_budget=0.3,
                release=release,
            ) as (ctx, server, probe, arrived),
            sandbox_config(tmp_path, platform) as cfg,
        ):
            pending = asyncio.create_task(probe("original model request"))
            try:
                await asyncio.wait_for(arrived.wait(), 5)
                with pytest.raises(Exception) as caught:
                    await execute_trial(cfg, replace(ctx, fail_fast=fail_fast), dispatch_mode="local", trial_cpus=1)
                errors = error_leaves(caught.value)
                assert any("MODEL_UNSETTLED" in str(exc) for exc in errors), errors
                assert any(isinstance(exc, UnexpectedCleanupError) for exc in errors) is fail_fast
                assert platform.deleted == {"sandbox-1"}
                assert len((await server.request_status.remote())["active"]) == 1
                assert error_record(caplog, "model/settle")["isolation"] == {"model_session": "unconfirmed"}
            finally:
                release.set()
                response = await pending
                assert response.status == 200
                await response.read()

    disk_fault(
        monkeypatch, lambda path: path.name == "cleanup.json", UnexpectedCleanupError("cleanup report formatting")
    )
    asyncio.run(scenario())


@pytest.mark.parametrize("fail_fast", [False, True])
def test_repeated_cancellation_waits_for_deletion_receipt_and_preserves_cleanup_error(
    tmp_path,
    monkeypatch,
    fail_fast,
):
    async def scenario():
        platform = LifecyclePlatform()
        platform.release_delete.clear()
        async with services(tmp_path) as rig, sandbox_config(tmp_path, platform) as cfg:
            loop, _ = rig.build(trial_cfg=cfg, fail_fast=fail_fast, observability=False)
            owner = asyncio.create_task(loop.generate_sample(attempt(scenario="wait")))
            try:
                await asyncio.wait_for(wait_for_file(tmp_path / "attempts/21/waiting"), 5)
                owner.cancel("first")
                await asyncio.wait_for(platform.deleting.wait(), 5)
                owner.cancel("second")
                await asyncio.sleep(0)
                assert not owner.done() and not platform.deleted
                platform.release_delete.set()
                with pytest.raises(BaseExceptionGroup) as caught:
                    await owner
                errors = error_leaves(caught.value)
                assert {str(exc) for exc in errors if isinstance(exc, asyncio.CancelledError)} >= {"first", "second"}
                assert any(isinstance(exc, UnexpectedCleanupError) for exc in errors) is fail_fast
                assert platform.deleted == {"sandbox-1"}
                assert not await get_store().list_sessions.remote()
            finally:
                platform.release_delete.set()
                await asyncio.gather(owner, return_exceptions=True)

    disk_fault(
        monkeypatch, lambda path: path.name == "cleanup.json", UnexpectedCleanupError("cleanup report formatting")
    )
    asyncio.run(scenario())


def test_grader_timeout_then_stop_unconfirmed_keeps_both_job_causes(tmp_path, caplog):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        starts, interrupts = [], []

        async def provider(request):
            if request.method == "POST" and request.path.endswith("/command"):
                command = await request.json()
                if command.get("background"):
                    starts.append(command)
                    return web.Response(
                        text='data: {"type":"init","text":"grader-native-id","timestamp":0}\n\n',
                        content_type="text/event-stream",
                    )
            if "/command/status/" in request.path:
                return web.json_response({"running": True})
            if request.method == "DELETE" and request.path.endswith("/command"):
                interrupts.append(request.query["id"])
                return web.Response(status=204)
            return await platform(request)

        async with services(tmp_path) as rig, sandbox_config(tmp_path, provider, native=True) as cfg:
            loop, _ = rig.build(
                trial_cfg=cfg, observability=False, budgets=Budgets(attempt=25, request=2, verifier=0.3)
            )
            finished = await loop.generate_sample(attempt(scenario="grader_timeout", workspace=str(tmp_path)))
            assert failure_code(finished) == "STOP_UNCONFIRMED"
            assert len(starts) == 1 and interrupts == ["grader-native-id"] and platform.deleted
            detail = finished[0].extra_fields["agent_failure"]["detail"]
            (row,) = [
                r.message for r in caplog.records if "JOB_TIMEOUT" in r.message and "STOP_UNCONFIRMED" in r.message
            ]
            assert f"job={detail}" in row and "sid=21" in row and "native_command_id=grader-native-id" in row
            assert row.index("JOB_TIMEOUT") < row.index("STOP_UNCONFIRMED")

    asyncio.run(scenario())


@pytest.mark.parametrize("execution", ["ok", "failure", "exception", "cancelled"])
@pytest.mark.parametrize("stop", ["ok", "failure", "exception"])
@pytest.mark.parametrize("repeat_cancel", [0, 1, 2])
def test_command_owner_matrix(tmp_path, execution, stop, repeat_cancel):
    """Inject job outcomes at the Job contract while running the real Trial owner."""

    class MatrixJob(Job):
        async def start(self, *args, **kwargs):
            if execution == "failure":
                return Failure("JOB_TIMEOUT", "job", "execution")
            if execution == "exception":
                raise KeyError("execution")
            if execution == "cancelled":
                raise asyncio.CancelledError("execution")
            return None

        async def wait(self, timeout):
            self.return_code = 0
            return 0

        async def stop_on_exit(self, timeout):
            entered.set()
            await release.wait()
            completed.set()
            if stop == "failure":
                return Failure("STOP_UNCONFIRMED", "stop", "stop")
            if stop == "exception":
                raise ValueError("stop")
            return None

    class MatrixTrial(SandboxTrial):
        async def run_task(self, task, sandbox):
            job = MatrixJob(
                "matrix",
                ResourceHandle("main", "sandbox", "", "test"),
                "grader",
                "/unused",
                sandbox.client,
                self.ctx.budgets,
                self.ctx.output_dir,
            )
            owner = asyncio.create_task(sandbox._run_job(job, ("test",), cwd=".", env={}, timeout=2, outputs=()))
            await entered.wait()
            for index in range(repeat_cancel):
                owner.cancel(f"deferred-{index}")
                await asyncio.sleep(0)
                assert not owner.done()
            release.set()

            expected_errors = []
            if execution == "exception":
                expected_errors.append((KeyError, "execution"))
            if execution == "cancelled":
                expected_errors.append((asyncio.CancelledError, "execution"))
            if repeat_cancel:
                expected_errors.append((asyncio.CancelledError, "deferred-0"))
            if stop == "exception":
                expected_errors.append((ValueError, "stop"))
            if expected_errors:
                with pytest.raises(BaseException) as raised:
                    await owner
                assert [(type(error), error.args[0]) for error in error_leaves(raised.value)] == expected_errors
            else:
                outcome = await owner
                expected = (
                    Failure("STOP_UNCONFIRMED", "stop", "stop")
                    if stop == "failure"
                    else Failure("JOB_TIMEOUT", "job", "execution")
                    if execution == "failure"
                    else (0, {})
                )
                assert outcome == expected
            assert completed.is_set()
            return TrialResult(1)

    class MatrixConfig(ScenarioConfig):
        def build(self, ctx):
            return MatrixTrial(self, ctx)

    async def no_model_requests(*args):
        return None

    async def scenario():
        async with sandbox_config(tmp_path, LifecyclePlatform()) as config:
            cfg = MatrixConfig(**config.model_dump())
            ctx = replace(
                context(tmp_path / "attempt"),
                fail_fast=True,
                rollout_ctl=SimpleNamespace(finish_agent_session=SimpleNamespace(remote=no_model_requests)),
            )
            assert await execute_trial(cfg, ctx, dispatch_mode="local", trial_cpus=1) == TrialResult(1)

    entered, release, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()
    asyncio.run(scenario())


@pytest.mark.parametrize("intersection", ["cancel_then_stop_error", "execution_error_then_cancel"])
def test_trial_preserves_command_control_signal_and_independent_error(tmp_path, monkeypatch, intersection):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        running, stopping, release, stopped = (asyncio.Event() for _ in range(4))
        starts, interrupts = [], []

        async def provider(request):
            if request.method == "POST" and request.path.endswith("/command"):
                command = await request.json()
                if command.get("background"):
                    starts.append(command)
                    return web.Response(text='data: {"type":"init","text":"native-id"}\n\n')
            if "/command/status/" in request.path:
                running.set()
                return web.json_response(
                    {"running": not stopped.is_set(), **({"exit_code": 137} if stopped.is_set() else {})}
                )
            if request.method == "DELETE" and request.path.endswith("/command"):
                interrupts.append(request.query["id"])
                stopping.set()
                await release.wait()
                stopped.set()
                return web.Response(status=204)
            return await platform(request)

        send = httpx.AsyncClient.send

        async def exchange(client, request, *args, **kwargs):
            response = await send(client, request, *args, **kwargs)
            if (
                intersection == "cancel_then_stop_error"
                and request.method == "DELETE"
                and request.url.path.endswith("/command")
            ):
                raise UnexpectedCleanupError("native stop failed after acknowledgement")
            if (
                intersection == "execution_error_then_cancel"
                and "/command/status/" in request.url.path
                and not stopping.is_set()
            ):
                raise UnexpectedTrialError("native execution failed")
            return response

        monkeypatch.setattr(httpx.AsyncClient, "send", exchange)
        async with sandbox_config(tmp_path, provider, native=True) as cfg:
            owner = asyncio.create_task(
                cfg.build(
                    replace(
                        context(tmp_path / "attempt", verifier=20),
                        task=TaskInput(
                            ("test", "command"), "verify", {"scenario": "grader_timeout", "workspace": str(tmp_path)}
                        ),
                    )
                ).run()
            )
            try:
                if intersection == "cancel_then_stop_error":
                    await asyncio.wait_for(running.wait(), 3)
                    owner.cancel("execution cancellation")
                await asyncio.wait_for(stopping.wait(), 3)
                if intersection == "execution_error_then_cancel":
                    owner.cancel("stop wait cancellation")
                release.set()
                with pytest.raises(BaseExceptionGroup) as caught:
                    await owner
                errors = error_leaves(caught.value)
                assert any(isinstance(error, asyncio.CancelledError) for error in errors)
                expected = UnexpectedCleanupError if intersection == "cancel_then_stop_error" else UnexpectedTrialError
                assert any(isinstance(error, expected) for error in errors)
                assert stopped.is_set() and platform.deleted and interrupts == ["native-id"] and len(starts) == 1
            finally:
                release.set()
                await asyncio.gather(owner, return_exceptions=True)

    asyncio.run(scenario())


@pytest.mark.usefixtures("clear_observer")
@pytest.mark.parametrize("fail_fast", [False, True])
@pytest.mark.parametrize("fault", ["valid", "pack", "conversion"])
@pytest.mark.parametrize("acknowledged", [False, True])
def test_exported_session_release_receipt_is_required_before_delivery(
    tmp_path, monkeypatch, fail_fast, fault, acknowledged
):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, config = rig.build(fail_fast=fail_fast)
            if fault == "pack":
                config.limits = replace(config.limits, pack=1)
            submit = ActorMethod.remote
            released = []

            async def exchange(method, *args, **kwargs):
                result = await submit(method, *args, **kwargs)
                if method._method_name == "export_session" and fault == "conversion":
                    traces = result[0] if kwargs.get("return_stats") else result
                    traces[1]["labels"] = [-100]
                if method._method_name == "release_sessions":
                    released.extend(result)
                    return result if acknowledged else []
                return result

            def remote(method, *args, **kwargs):
                if method._actor is loop.trace_store and method._method_name in {"export_session", "release_sessions"}:
                    return exchange(method, *args, **kwargs)
                return submit(method, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(ActorMethod, "remote", remote)
                source = ObservedState(**state(21).model_dump())
                if not acknowledged:
                    with pytest.raises(RuntimeError, match="did not acknowledge release of exported session 21"):
                        await loop.generate_sample(source)
                elif fault == "conversion" and fail_fast:
                    with pytest.raises(ValueError):
                        await loop.generate_sample(source)
                else:
                    parts = await loop.generate_sample(source)
                    if fault == "valid":
                        assert all(part.status == Status.COMPLETED for part in parts)
                        for part in parts:
                            discard_rollout_state(part)
                    else:
                        assert parts[0].status == Status.FAILED
            assert released == ["21"]
            assert not await get_store().list_sessions.remote()
            assert read_report(tmp_path)["attempts"]["21"]["score"] == 1
            if ObservedState.parts:
                assert_discarded()

    asyncio.run(scenario())


@pytest.mark.parametrize("fail_fast", [False, True])
def test_export_confirmation_survives_an_error_before_export_helper_returns(tmp_path, monkeypatch, fail_fast):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = rig.build(fail_fast=fail_fast)
            submit, serialize = ActorMethod.remote, json.dumps
            exported_sids, released_sids = [], []
            observation_failed = False

            async def exchange(method, *args, **kwargs):
                result = await submit(method, *args, **kwargs)
                if method._method_name == "export_session":
                    traces = result[0] if kwargs.get("return_stats") else result
                    assert isinstance(traces, list) and traces
                    exported_sids.append(args[0])
                    return result
                released_sids.extend(result)
                return []  # The real Store released it; the external reply lost the acknowledgement.

            def remote(method, *args, **kwargs):
                if method._actor is loop.trace_store and method._method_name in {"export_session", "release_sessions"}:
                    return exchange(method, *args, **kwargs)
                return submit(method, *args, **kwargs)

            def dumps(value, *args, **kwargs):
                nonlocal observation_failed
                if (
                    isinstance(value, dict)
                    and value.get("event") == "phase_finished"
                    and value.get("data", {}).get("phase") == "trace/export"
                ):
                    observation_failed = True
                    raise RuntimeError("export observation failed after the Store reply")
                return serialize(value, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(ActorMethod, "remote", remote)
                patch.setattr(json, "dumps", dumps)
                with pytest.raises(RuntimeError, match="did not acknowledge release of exported session 21"):
                    await loop.generate_sample(state(21))
            assert observation_failed and exported_sids == released_sids == ["21"]
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


def modify_export(monkeypatch, method, *, fault):
    """Corrupt only the Ray transport, keeping real Store and conversion code."""
    submit = ActorMethod.remote

    async def exchange(actual, *args, **kwargs):
        if fault == "export":
            return await submit(actual, args[0], [[]], **kwargs)
        result = await submit(actual, *args, **kwargs)
        traces = result[0] if kwargs.get("return_stats") else result
        traces[1]["labels"] = [-100]
        return result

    def remote(actual, *args, **kwargs):
        if actual._actor is method._actor and actual._method_name == method._method_name:
            return exchange(actual, *args, **kwargs)
        return submit(actual, *args, **kwargs)

    monkeypatch.setattr(ActorMethod, "remote", remote)


@pytest.mark.usefixtures("clear_observer")
@pytest.mark.parametrize("fail_fast", [False, True])
@pytest.mark.parametrize("fault", ["export", "conversion", "release"])
def test_store_and_segment_ownership_after_scoring(
    tmp_path,
    monkeypatch,
    caplog,
    fail_fast,
    fault,
):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = rig.build(fail_fast=fail_fast)
            source = ObservedState(**state(21).model_dump())
            with monkeypatch.context() as patch:
                if fault == "release":
                    gate = gate_rpc(patch, loop.trace_store.release_sessions, corrupt=True)
                    gate.release.set()
                else:
                    modify_export(patch, loop.trace_store.export_session, fault=fault)
                if fail_fast or fault == "release":
                    error = ValueError if fault == "conversion" else TypeError
                    with pytest.raises(error):
                        await loop.generate_sample(source)
                else:
                    assert failure_code(await loop.generate_sample(source)) == f"TRACE_{fault.upper()}_EXCEPTION"
            report = read_report(tmp_path)
            assert report["attempts"]["21"]["score"] == 1
            assert error_record(caplog, f"trace/{fault}")["sid"] == "21"
            if fault != "export":
                assert len(ObservedState.parts) == 2
                assert_discarded()
            if fault == "release":
                assert await get_store().list_sessions.remote() == ["21"]
                await get_store().release_sessions.remote(["21"])
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


@pytest.mark.parametrize("fail_fast", [False, True])
def test_worker_crash_preserves_exit_and_stderr_when_diagnostics_cannot_be_written(
    tmp_path,
    isolated_worker_python,
    monkeypatch,
    caplog,
    fail_fast,
):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        harness = HarnessSpec("fixture_missing_harness", python=isolated_worker_python)
        async with services(tmp_path) as rig, sandbox_config(tmp_path, platform, harness=harness) as cfg:
            loop, _ = rig.build(trial_cfg=cfg, fail_fast=fail_fast, observability=False)
            source = attempt(scenario="crash", workspace=str(tmp_path))
            if fail_fast:
                with pytest.raises(RuntimeError, match="WORKER_CRASH .*exit=1") as raised:
                    await loop.generate_sample(source)
                assert "fixture_missing_harness" in str(raised.value) and "; see " not in str(raised.value)
            else:
                assert failure_code(await loop.generate_sample(source)) == "WORKER_CRASH"
                assert "; see " not in source.error_msg
            assert "Worker diagnostic write failed sid=21" in caplog.text
            assert "Job diagnostic write failed sid=21" in caplog.text and "rc=1" in caplog.text
            assert "Sandbox cleanup diagnostic write failed sid=21" in caplog.text
            assert "exit=1" in caplog.text and "No module named 'fixture_missing_harness'" in caplog.text
            assert "disk full" in caplog.text and platform.deleted
            assert not list((tmp_path / "attempts/21").glob("worker-*.fatal.txt"))

    disk_fault(
        monkeypatch,
        lambda path: path.parent.name == "21" and path.name.endswith((".fatal.txt", ".json.tmp", "cleanup.json")),
        OSError(errno.ENOSPC, "disk full"),
    )
    asyncio.run(scenario())


@pytest.mark.parametrize("fault", ["execution", "cleanup", "conversion", "worker"])
def test_legacy_worker_crash_switch_does_not_expand_to_other_failures(
    tmp_path, monkeypatch, isolated_worker_python, fault
):
    async def scenario():
        platform = SandboxPlatform(tmp_path / "platform")
        harness = HarnessSpec("fixture_missing_harness", python=isolated_worker_python) if fault == "worker" else None
        async with services(tmp_path) as rig, sandbox_config(tmp_path, platform, harness=harness) as cfg:
            cfg.fail_fast_on_worker_crash = True
            loop, _ = rig.build(trial_cfg=cfg, fail_fast=False, observability=False)
            if fault == "cleanup":
                disk_fault(
                    monkeypatch, lambda path: path.name == "cleanup.json", UnexpectedCleanupError("report failed")
                )
            if fault == "conversion":
                modify_export(monkeypatch, loop.trace_store.export_session, fault="conversion")
            if fault == "worker":
                with pytest.raises(RuntimeError, match="WORKER_CRASH"):
                    await loop.generate_sample(attempt(scenario="crash", workspace=str(tmp_path)))
            else:
                scenario_name, code = {
                    "execution": ("business_error", "TRIAL_EXECUTION_EXCEPTION"),
                    "cleanup": ("score", "TRIAL_CLEANUP_EXCEPTION"),
                    "conversion": ("normal", "TRACE_CONVERSION_EXCEPTION"),
                }[fault]
                assert failure_code(await loop.generate_sample(attempt(scenario=scenario_name))) == code
            assert platform.deleted and not await get_store().list_sessions.remote()

    asyncio.run(scenario())


@pytest.mark.usefixtures("clear_observer")
@pytest.mark.parametrize("fail_fast", [False, True])
@pytest.mark.parametrize("train_on_timeout", [False, True])
@pytest.mark.parametrize("damaged", [False, True])
def test_timeout_training_and_evaluation_matrix(
    tmp_path,
    monkeypatch,
    fail_fast,
    train_on_timeout,
    damaged,
):
    async def scenario():
        async with services(tmp_path, r3=True) as rig, sandbox_config(tmp_path, LifecyclePlatform()) as cfg:
            loop, _ = rig.build(
                trial_cfg=cfg,
                fail_fast=fail_fast,
                train_on_timeout=train_on_timeout,
                timeout_reward=-0.25,
                budgets=Budgets(attempt=20, agent=2, request=5),
            )
            source = ObservedState(**attempt(scenario="timeout").model_dump())
            with monkeypatch.context() as patch:
                if damaged:
                    modify_export(patch, loop.trace_store.export_session, fault="conversion")
                if train_on_timeout and fail_fast and damaged:
                    with pytest.raises(ValueError, match="labels length mismatch"):
                        await loop.generate_sample(source)
                else:
                    result = await loop.generate_sample(source)
                    if train_on_timeout and not damaged:
                        assert len(result) == 2 and all(part.reward == {"score": -0.25} for part in result)
                        assert all(part.finish_reason == "timeout" for part in result)
                    else:
                        assert failure_code(result) == "AGENT_TIMEOUT"
            report = read_report(tmp_path)
            assert report["attempts"]["21"]["score"] is None
            if train_on_timeout and damaged:
                assert len(ObservedState.parts) == 2
                assert_discarded()
                if not fail_fast:
                    assert report["admission"]["timeout"]["reasons"] == {"TRACE_CONVERSION_EXCEPTION": 1}
            assert not await get_store().list_sessions.remote()

            eval_loop, _ = rig.build(
                trial_cfg=cfg,
                mode="eval",
                fail_fast=fail_fast,
                train_on_timeout=train_on_timeout,
                budgets=Budgets(attempt=20, agent=2, request=5),
            )
            gate = gate_rpc(monkeypatch, eval_loop.trace_store.export_session, corrupt=True)
            gate.release.set()
            eval_parts = await eval_loop.generate_group([attempt(22, "score"), attempt(23, "timeout")])
            assert len(eval_parts) == 2 and eval_parts[0].reward == {"score": 1}
            assert failure_code(eval_parts[1:]) == "AGENT_TIMEOUT"
            assert not gate.submissions and not await get_store().list_sessions.remote()
            assert read_report(tmp_path)["execution"]["attempts"]["started"] == 3

    asyncio.run(scenario())


@pytest.mark.parametrize("strategy_name", ["sync", "async", "disagg"])
@pytest.mark.parametrize("scenario", ["refill", "discard_limit", "time_limit", "slow_pending"])
def test_producer_stops_only_after_no_progress_and_settled_groups(
    tmp_path,
    caplog,
    strategy_name,
    scenario,
):
    async def run_producer():
        platform = LifecyclePlatform()
        async with services(tmp_path) as rig, sandbox_config(tmp_path, platform) as cfg:
            loop, config = rig.build(
                trial_cfg=cfg,
                observability=False,
                require_reward_variation=False,
                no_progress_budget={
                    "max_consecutive_discards": 1 if scenario == "slow_pending" else 2,
                    "max_active_seconds": 0.001 if scenario == "time_limit" else 60,
                },
            )
            fake_inputs = {
                "refill": ["business_error", "normal"],
                "discard_limit": ["business_error"] * 2,
                "time_limit": ["business_error"],
                "slow_pending": ["slow", "business_error", "normal"],
            }[scenario]
            # Fixed data-loader inputs are the only stand-in; the real Sampler
            # assigns identities and the real strategy owns and admits groups.
            buffer = ReplayBuffer(FIFOReplayPolicy(), NaiveStorage())
            sampler = Sampler([[attempt(scenario=name)] for name in fake_inputs], 2, buffer)
            production = build_production_progress(config)
            batch_size = 2 if scenario == "slow_pending" else 1
            task_name = "sandbox-task"
            targets = {task_name: batch_size}
            kwargs = dict(
                agent_loop=loop,
                sampler=sampler,
                replay_buffer=buffer,
                task_name=task_name,
                task_batch_size=batch_size,
                model_step=0,
                train_step=1,
                production_progress=production,
                expired_groups_retryable=False,
            )
            if strategy_name == "disagg":
                progress = DisaggProduceProgress.build([task_name])
                progress.target_samples.update(targets)
                strategy = DisaggAsyncProduceStrategyConfig().build()
                ctx = DisaggProduceContext(progress=progress, **kwargs)
            else:
                progress = ProduceProgress.build(task_names=[task_name], target_samples=targets)
                strategy = (
                    SyncProduceStrategyConfig().build()
                    if strategy_name == "sync"
                    else AsyncProduceStrategyConfig().build()
                )
                ctx = ProduceContext(progress=progress, **kwargs)
            try:
                if scenario in {"discard_limit", "time_limit"}:
                    with pytest.raises(RuntimeError, match=r"ROLLOUT_NO_PROGRESS.*TRIAL_EXECUTION_EXCEPTION") as error:
                        await strategy.produce_batch(ctx)
                    assert "failed_attempt_rates={'trial': 1.0}" in str(error.value)
                    for sid in (tmp_path / "attempts").iterdir():
                        assert f"sid={sid.name}," in str(error.value)
                    assert await buffer.count(task_name, Status.COMPLETED) == 0
                else:
                    await strategy.produce_batch(ctx)
                    messages = []
                    logger = get_logger()
                    sink = logger.add(messages.append, format="{message}", level="INFO")
                    try:
                        result = await take_train_batch(
                            task_runners=[
                                _TaskRunner(task_name, loop, strategy, sampler, production_progress=production)
                            ],
                            replay_buffer=buffer,
                            logger=logger,
                            manager_name="smoke",
                            task_batch_sizes=targets,
                            progress=progress,
                            current_train_step=1,
                        )
                    finally:
                        logger.remove(sink)
                    assert len(result.rollout_states) == batch_size
                    assert any(
                        f"task={task_name} attempts=" in message
                        and "failed_attempt_rates={'trial':" in message
                        and "last_batch_at=" in message
                        for message in messages
                    )
                assert len(platform.deleted) == len(fake_inputs) * 2
                assert not await get_store().list_sessions.remote()
            finally:
                await strategy.close()

    caplog.set_level(logging.INFO)
    asyncio.run(run_producer())


def test_sampler_rejects_zero_repeats():
    from pydantic import ValidationError

    from xtuner.v1.datasets.config import DataloaderConfig

    with pytest.raises(ValidationError, match="prompt_repeat_k"):
        SamplerConfig(dataloader_cfg=DataloaderConfig(), prompt_repeat_k=0)


@pytest.mark.parametrize("disagg", [False, True])
def test_empty_generated_group_never_resets_discard_budget(tmp_path, disagg):
    async def scenario():
        async with services(tmp_path) as rig:
            loop, config = rig.build(no_progress_budget={"max_consecutive_discards": 1})
            buffer = ReplayBuffer(FIFOReplayPolicy(), NaiveStorage())
            production = build_production_progress(config)
            source = attempt()
            source.status = Status.FAILED
            production.record_group(production.take_group([source]), rejected="failed")
            kwargs = dict(
                agent_loop=loop,
                # Exercise the real Sampler -> Loop -> producer path even when
                # a low-level caller bypasses SamplerConfig's validation.
                sampler=Sampler([[attempt()]], 0, buffer),
                replay_buffer=buffer,
                task_name="empty",
                task_batch_size=1,
                model_step=0,
                train_step=1,
                production_progress=production,
            )
            ctx = (
                DisaggProduceContext(progress=DisaggProduceProgress.build(["empty"]), **kwargs)
                if disagg
                else ProduceContext(
                    progress=ProduceProgress.build(task_names=["empty"], target_samples={"empty": 1}), **kwargs
                )
            )
            with pytest.raises(ValueError, match="empty rollout group"):
                await ctx.produce_group()
            assert production.consecutive_discards == 1
            assert await buffer.count("empty", Status.COMPLETED) == 0
            with pytest.raises(RuntimeError, match="ROLLOUT_NO_PROGRESS"):
                ctx.can_refill(0)

    asyncio.run(scenario())


@pytest.mark.parametrize("disagg", [False, True])
def test_real_manager_keeps_per_task_budget_across_scheduling_windows(tmp_path, disagg):
    from xtuner.v1.datasets.config import DataloaderConfig
    from xtuner.v1.rl.agent_loop_manager import AgentLoopManagerConfig, DisaggAgentLoopManagerConfig

    class RowsSamplerConfig(SamplerConfig):
        rows: list
        consumed: int = 0

        def build(self, tokenizer, replay_buffer):
            # Only replace the external input source; use the real sampler and SID allocation.
            sampler = Sampler(
                [[self.rows[0]]] * self.consumed + [[row] for row in self.rows], self.prompt_repeat_k, replay_buffer
            )
            # Deterministic SIDs are sampler-local. Start the two external input
            # streams at distinct public sample positions, as after a resume.
            for _ in range(self.consumed):
                sampler.sample_from_dataloader()
            return sampler

    @ray.remote(num_cpus=0)
    class FixedCpuBackend:
        def __init__(self, controller):
            self.controller = controller

        async def finish_agent_session(self, sid, budget):
            return await self.controller.finish_agent_session.remote(sid, budget)

        async def continue_generation(self, model_step):
            # This external CPU model serves fixed weights throughout both windows.
            return None

        async def pause_generation(self, preserve_weights=False):
            return None

        def set_enable_partial_rollout(self, enabled):
            self.enable_partial_rollout = enabled

    async def scenario():
        platform = LifecyclePlatform()
        async with services(tmp_path) as rig, sandbox_config(tmp_path, platform) as cfg:
            loop, config = rig.build(
                trial_cfg=cfg,
                observability=False,
                require_reward_variation=False,
                no_progress_budget={"max_consecutive_discards": 2},
            )
            control = FixedCpuBackend.remote(loop.rollout_ctl)
            failure_release = tmp_path / "first-window-consumed"
            buffer = ReplayBuffer(FIFOReplayPolicy(), NaiveStorage())
            strategy = (
                DisaggAsyncProduceStrategyConfig(over_sample_threshold=0, max_staleness=6)
                if disagg
                else AsyncProduceStrategyConfig(over_sample_threshold=0, max_staleness=6)
            )
            manager_cfg = (DisaggAgentLoopManagerConfig if disagg else AgentLoopManagerConfig)(
                tasks=[
                    dict(
                        task_name=name,
                        agent_loop_config=config,
                        produce_strategy_config=strategy,
                        sampler_config=RowsSamplerConfig(
                            dataloader_cfg=DataloaderConfig(),
                            prompt_repeat_k=2,
                            rows=[
                                attempt(scenario=value, failure_release=str(failure_release)) for value in scenarios
                            ],
                            consumed=10 if name == "good" else 0,
                        ),
                    )
                    for name, scenarios in (
                        ("bad", ["normal", "slow_business_error", "slow_business_error"]),
                        ("good", ["normal", "normal"]),
                    )
                ]
            )
            manager = manager_cfg.build(rollout_controller=control, tokenizer=None, replay_buffer=buffer)
            producer = None
            try:
                if disagg:
                    producer = asyncio.create_task(manager.produce_loop(2))
                    first = await asyncio.wait_for(manager.get_batch(2, 1), 10)
                else:
                    first = await manager.produce_batch(2, 1, model_step=0)
                assert len(first.rollout_states) == 2
                for group in first.rollout_states:
                    for sample in group:
                        discard_rollout_state(sample)
                # Disagg may already have entered its next production window;
                # consume the first batch before allowing that window's failures.
                failure_release.touch()
                with pytest.raises(RuntimeError, match=r"ROLLOUT_NO_PROGRESS task=bad.*consecutive_discards=2"):
                    if disagg:
                        await asyncio.wait_for(producer, 10)
                    else:
                        await manager.produce_batch(2, 2, model_step=0)
                bad, good = (task.production_progress for task in manager.task_runners)
                assert bad.attempts == 6 and bad.consecutive_discards == 2
                assert good.attempts == 4 and good.consecutive_discards == 0
                assert not await get_store().list_sessions.remote()
            finally:
                if producer is not None:
                    manager.shutdown()
                    await asyncio.gather(producer, return_exceptions=True)
                close_result = await asyncio.gather(manager.close(), return_exceptions=True)
                assert all(value is None or "ROLLOUT_NO_PROGRESS" in str(value) for value in close_result)
                for task in manager.task_runners:
                    await task.agent_loop._teacher_scorer.aclose()
                ray.kill(control, no_restart=True)

    asyncio.run(scenario())
