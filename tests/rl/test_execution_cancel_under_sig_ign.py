"""Regression tests for cooperative ray.cancel when Ray workers inherit
SIGINT=SIG_IGN.

Non-interactive background `ray start ... &` shells set SIGINT=SIG_IGN per POSIX.
These CPU-only tests launch a real local Ray cluster with SIGINT=SIG_IGN and verify
that both `trial_agent_loop.trial.execution.run_trial` and
`sandbox_agent_loop.trial_ray._execute_item` cancel promptly without interrupting
async sandbox cleanup or leaking signal handlers.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import signal
import sys
import time
import types
from pathlib import Path
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import ray
from mini_agent import Failure, ModelSettings, SequenceLimits

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    Budgets,
    TaskInput,
    Trial,
    TrialConfig,
    TrialContext,
    TrialResult,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.execution import (
    _await_terminal,
    execute_trial,
    run_trial,
)
from xtuner.v1.rl.agent_loop_manager import AsyncProduceStrategy, ProduceContext, ProduceProgress, SamplerConfig
from xtuner.v1.rl.replay_buffer import AsyncReplayBufferConfig
from xtuner.v1.rl.rollout.request_gate import RequestGate, SessionRetiredError
from xtuner.v1.rl.utils.async_utils import is_ray_task_canceled, run_ray_task_coroutine


REPO_ROOT = Path(__file__).resolve().parents[2]


async def _wait_for_file(path: Path, timeout_s: float = 30.0, *, task: asyncio.Task[Any] | None = None) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            return
        if task is not None and task.done():
            task.result()
        await asyncio.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for marker file {path}")


@ray.remote(num_cpus=0.1, num_gpus=0, max_retries=0)
def _probe_worker_sigint() -> dict[str, Any]:
    handler = signal.getsignal(signal.SIGINT)
    return {
        "pid": os.getpid(),
        "is_sig_ign": handler is signal.SIG_IGN,
        "handler_repr": repr(handler),
    }


@ray.remote(num_cpus=0.5, num_gpus=0, max_retries=0)
def _run_coroutine_and_report_sigint(ready_path: str, restore_path: str) -> None:
    before = signal.getsignal(signal.SIGINT)

    async def body() -> None:
        Path(ready_path).write_text(json.dumps({"pid": os.getpid()}))
        await asyncio.Event().wait()

    caught_keyboard_interrupt = False
    try:
        run_ray_task_coroutine(body, poll_interval_s=0.1)
    except KeyboardInterrupt:
        caught_keyboard_interrupt = True
        raise
    finally:
        after = signal.getsignal(signal.SIGINT)
        Path(restore_path).write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "before_is_sig_ign": before is signal.SIG_IGN,
                    "after_is_sig_ign": after is signal.SIG_IGN,
                    "caught_keyboard_interrupt": caught_keyboard_interrupt,
                }
            )
        )


@ray.remote(num_cpus=0, num_gpus=0)
class _FakeRolloutCtlActor:
    def __init__(self, cleanup_marker_path: str) -> None:
        self._cleanup_marker_path = Path(cleanup_marker_path)
        self._records: list[dict[str, Any]] = []

    async def finish_agent_session(self, session_id: str, timeout: float) -> None:
        self._records.append(
            {
                "session_id": session_id,
                "timeout": timeout,
                "cleanup_marker_existed": self._cleanup_marker_path.exists(),
                "ts": time.time(),
            }
        )

    def get_records(self) -> list[dict[str, Any]]:
        return list(self._records)


@ray.remote(num_cpus=0, num_gpus=0)
class _FakeRequestGateActor:
    def __init__(self, wait_timeout: float) -> None:
        self._gate = RequestGate(wait_timeout=wait_timeout)
        self._request_task: asyncio.Task[None] | None = None
        self._request_entered = asyncio.Event()
        self._request_outcome: str | None = None

    async def seal(self, epoch: int) -> None:
        await self._gate.seal(epoch)

    async def start_blocked_request(self, session_id: str) -> None:
        async def _waiter() -> None:
            self._request_entered.set()
            try:
                async with self._gate.request(session_id):
                    self._request_outcome = "admitted"
            except SessionRetiredError:
                self._request_outcome = "SessionRetiredError"
            except BaseException as exc:
                self._request_outcome = f"{type(exc).__name__}:{exc}"

        self._request_task = asyncio.create_task(_waiter())
        await self._request_entered.wait()
        # Yield briefly so the waiter parks inside RequestGate._condition.wait_for.
        await asyncio.sleep(0.05)

    async def finish_agent_session(self, session_id: str, timeout: float) -> None:
        await self._gate.finish_agent_session(session_id, timeout)

    async def wait_request_outcome(self, timeout_s: float = 2.0) -> str | None:
        assert self._request_task is not None
        await asyncio.wait_for(self._request_task, timeout=timeout_s)
        return self._request_outcome

    def snapshot(self) -> dict[str, Any]:
        return self._gate.snapshot()


class _FakeSandboxRuntime:
    def __init__(
        self,
        *,
        ready_marker: Path,
        cleanup_marker: Path,
        cleanup_started_marker: Path | None = None,
        cleanup_delay_s: float = 0.3,
    ) -> None:
        self._ready_marker = ready_marker
        self._cleanup_marker = cleanup_marker
        self._cleanup_started_marker = cleanup_started_marker
        self._cleanup_delay_s = cleanup_delay_s

    async def __aenter__(self) -> _FakeSandboxRuntime:
        self._ready_marker.parent.mkdir(parents=True, exist_ok=True)
        self._ready_marker.write_text(json.dumps({"pid": os.getpid(), "ts": time.time()}))
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._cleanup_started_marker is not None:
            self._cleanup_started_marker.write_text(json.dumps({"ts": time.time()}))
        await asyncio.sleep(self._cleanup_delay_s)
        self._cleanup_marker.write_text(
            json.dumps({"cleaned": True, "exc_type": exc_type.__name__ if exc_type else None, "ts": time.time()})
        )


class _FakeTrial(Trial):
    cfg: _FakeTrialConfig

    async def run(self) -> TrialResult | Failure:
        runtime = _FakeSandboxRuntime(
            ready_marker=Path(self.cfg.ready_marker),
            cleanup_marker=Path(self.cfg.cleanup_marker),
            cleanup_started_marker=Path(self.cfg.cleanup_started_marker) if self.cfg.cleanup_started_marker else None,
            cleanup_delay_s=self.cfg.cleanup_delay_s,
        )
        async with runtime:
            await asyncio.Event().wait()
        return TrialResult(score=1.0)


class _FakeTrialConfig(TrialConfig):
    ready_marker: str
    cleanup_marker: str
    cleanup_started_marker: str | None = None
    cleanup_delay_s: float = 0.3

    def build(self, ctx: TrialContext) -> Trial:
        return _FakeTrial(self, ctx)


@ray.remote(num_cpus=0.5, num_gpus=0, max_retries=0)
def _invoke_run_trial_after_pre_entry_cancel(
    pre_entry_marker: str,
    trial_cfg: TrialConfig,
    ctx: TrialContext,
    started_path: str,
) -> TrialResult | Failure:
    # Verify the worker really holds SIGINT=SIG_IGN before run_trial starts.
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    Path(pre_entry_marker).write_text(json.dumps({"pid": os.getpid(), "sigint_is_sig_ign": True}))
    # Wait for ray.cancel(ref, force=False) while SIGINT is SIG_IGN: CPython
    # silently drops PyErr_SetInterrupt(), leaving only CoreWorker.is_canceled=True.
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and not is_ray_task_canceled():
        time.sleep(0.02)
    assert is_ray_task_canceled(), "Expected ray.cancel to set is_canceled under SIG_IGN"
    return run_trial._function(trial_cfg, ctx, None, started_path)


class _FakePipelineRunner:
    async def run(self, item: Any) -> Any:
        ready_path = Path(item.metadata["ready_path"])
        cleanup_path = Path(item.metadata["cleanup_path"])
        try:
            ready_path.write_text(json.dumps({"pid": os.getpid()}))
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0.2)
            cleanup_path.write_text(json.dumps({"cleaned": True, "ts": time.time()}))
        return item


_FAKE_PIPELINE_RUNNER = _FakePipelineRunner()


@ray.remote(num_cpus=0.5, num_gpus=0, max_retries=0)
def _run_trial_ray_execute_item(item_data: dict[str, Any]) -> dict[str, Any]:
    assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
    installed_stubs: list[str] = []
    if importlib.util.find_spec("lagent") is None:
        lagent_pkg = types.ModuleType("lagent")
        lagent_pkg.__path__ = []
        utils_pkg = types.ModuleType("lagent.utils")
        utils_pkg.__path__ = []
        utils_pkg.create_object = lambda cfg: cfg  # type: ignore[attr-defined]
        rate_limiter_mod = types.ModuleType("lagent.utils.rate_limiter")
        rate_limiter_mod.get_shared_async_token_bucket = lambda *a, **k: None  # type: ignore[attr-defined]
        for name, mod in (
            ("lagent", lagent_pkg),
            ("lagent.utils", utils_pkg),
            ("lagent.utils.rate_limiter", rate_limiter_mod),
        ):
            if name not in sys.modules:
                sys.modules[name] = mod
                installed_stubs.append(name)
    try:
        from xtuner.v1.rl.agent_loop.sandbox_agent_loop import trial_ray

        return trial_ray._execute_item(item_data)
    finally:
        for name in installed_stubs:
            sys.modules.pop(name, None)


def _make_trial_context(output_dir: Path, session_id: str, rollout_ctl: Any) -> TrialContext:
    return TrialContext(
        task=TaskInput(("test", "sig-ign"), "cancel test", {}),
        session_id=session_id,
        output_dir=output_dir,
        budgets=Budgets(attempt=30.0, agent=20.0, request=5.0, verifier=5.0, cleanup=5.0),
        model=ModelSettings("http://127.0.0.1:1", session_id, "test-model", {}, SequenceLimits(128, 128, 4)),
        rollout_ctl=rollout_ctl,
    )


def _make_rollout_state(uid: int) -> RolloutState:
    return RolloutState(
        rollout_id=uid,
        group_id=uid,
        message=[{"role": "user", "content": f"prompt {uid}"}],
        prompt_ids=[uid],
        tokens=[uid],
        response="",
        response_ids=[],
        finish_reason="stop",
        reward=None,
        seq_staleness=0,
        status=Status.COMPLETED,
        extra_fields={},
    )


@pytest.fixture(scope="module")
def sig_ign_ray_cluster():
    """Start an isolated local Ray instance while SIGINT=SIG_IGN so raylet and
    all spawned Ray workers inherit SIGINT=SIG_IGN just like non-interactive
    `ray start --block &`."""
    if ray.is_initialized():
        ray.shutdown()

    temp_dir = f"/tmp/ray-sigign-{uuid4().hex[:8]}"
    prev_pythonpath = os.environ.get("PYTHONPATH")
    extra_paths = [str(REPO_ROOT), str(REPO_ROOT / "plugins"), str(Path(__file__).resolve().parent)]
    if prev_pythonpath:
        extra_paths.append(prev_pythonpath)
    os.environ["PYTHONPATH"] = os.pathsep.join(extra_paths)

    prev_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        ray.init(
            address="local",
            num_cpus=2,
            num_gpus=0,
            include_dashboard=False,
            object_store_memory=100_000_000,
            _temp_dir=temp_dir,
            log_to_driver=False,
        )
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        if prev_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = prev_pythonpath

    try:
        probe = ray.get(_probe_worker_sigint.remote(), timeout=15.0)
        assert probe["is_sig_ign"], f"Expected Ray worker to inherit SIGINT=SIG_IGN, got {probe}"
        yield
    finally:
        if ray.is_initialized():
            ray.shutdown()
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_run_trial_cancels_cleanly_under_sig_ign_and_runs_cleanup(sig_ign_ray_cluster, tmp_path: Path) -> None:
    async def scenario() -> None:
        probe = await _probe_worker_sigint.remote()
        assert probe["is_sig_ign"], f"Worker did not inherit SIG_IGN: {probe}"

        ready_marker = tmp_path / "ready.json"
        cleanup_marker = tmp_path / "cleanup.json"
        ctl = cast(Any, _FakeRolloutCtlActor).remote(str(cleanup_marker))
        try:
            cfg = _FakeTrialConfig(
                ready_marker=str(ready_marker),
                cleanup_marker=str(cleanup_marker),
                cleanup_delay_s=0.3,
            )
            ctx = _make_trial_context(tmp_path / "attempt", "sess-sigign-1", ctl)

            task = asyncio.create_task(execute_trial(cfg, ctx, dispatch_mode="ray_task", trial_cpus=0.5))
            await _wait_for_file(ready_marker, task=task)

            t0 = time.monotonic()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=3.0)
            elapsed = time.monotonic() - t0
            assert elapsed < 3.0

            assert cleanup_marker.exists(), "SandboxRuntime.__aexit__ cleanup marker was not written"
            cleanup_data = json.loads(cleanup_marker.read_text())
            assert cleanup_data["cleaned"] is True
            assert cleanup_data["exc_type"] == "CancelledError"

            records = await ctl.get_records.remote()
            assert len(records) == 1
            assert records[0]["session_id"] == "sess-sigign-1"
            assert records[0]["cleanup_marker_existed"] is True

            # Verify SIGINT is restored to SIG_IGN after cooperative cancel with zero handler leak.
            restore_ready = tmp_path / "restore_ready.json"
            restore_report = tmp_path / "restore_report.json"
            restore_ref = _run_coroutine_and_report_sigint.remote(str(restore_ready), str(restore_report))
            await _wait_for_file(restore_ready)
            ray.cancel(restore_ref, force=False, recursive=False)
            with pytest.raises(ray.exceptions.RayTaskError) as exc_info:
                await asyncio.wait_for(asyncio.wrap_future(restore_ref.future()), timeout=3.0)
            assert type(exc_info.value.cause) is ray.exceptions.TaskCancelledError
            report = json.loads(restore_report.read_text())
            assert report["before_is_sig_ign"] is True
            assert report["after_is_sig_ign"] is True
            assert report["caught_keyboard_interrupt"] is True

            post_probe = await _probe_worker_sigint.remote()
            assert post_probe["is_sig_ign"], f"Worker SIGINT leaked after cancellation: {post_probe}"
        finally:
            ray.kill(ctl, no_restart=True)

    asyncio.run(scenario())


def test_run_trial_duplicate_cancel_does_not_abort_cleanup(sig_ign_ray_cluster, tmp_path: Path) -> None:
    async def scenario() -> None:
        ready_marker = tmp_path / "dup_ready.json"
        cleanup_started = tmp_path / "dup_cleanup_started.json"
        cleanup_marker = tmp_path / "dup_cleanup.json"
        ctl = cast(Any, _FakeRolloutCtlActor).remote(str(cleanup_marker))
        try:
            cfg = _FakeTrialConfig(
                ready_marker=str(ready_marker),
                cleanup_started_marker=str(cleanup_started),
                cleanup_marker=str(cleanup_marker),
                cleanup_delay_s=0.5,
            )
            ctx = _make_trial_context(tmp_path / "attempt_dup", "sess-sigign-dup", ctl)
            ref = run_trial.options(num_cpus=0.5).remote(cfg, ctx)
            waiter = asyncio.create_task(_await_terminal(ref))
            await _wait_for_file(ready_marker, task=waiter)

            # First cancel via _await_terminal triggers ray.cancel(ref, force=False).
            waiter.cancel()
            await _wait_for_file(cleanup_started)

            # Second ray.cancel while __aexit__ is sleeping must be absorbed by single-shot guard.
            ray.cancel(ref, force=False, recursive=False)

            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiter, timeout=3.0)

            assert cleanup_marker.exists(), "Duplicate ray.cancel aborted async cleanup"
            assert json.loads(cleanup_marker.read_text())["cleaned"] is True

            with pytest.raises(ray.exceptions.RayTaskError) as exc_info:
                ray.get(ref, timeout=2.0)
            cause = exc_info.value.cause
            assert type(cause) is ray.exceptions.TaskCancelledError
            assert cause.task_id == ref.task_id()
        finally:
            ray.kill(ctl, no_restart=True)

    asyncio.run(scenario())


def test_run_trial_pre_entry_cancel_skips_sandbox_creation(sig_ign_ray_cluster, tmp_path: Path) -> None:
    async def scenario() -> None:
        pre_entry_marker = tmp_path / "pre_entry_marker.json"
        ready_marker = tmp_path / "pre_entry_ready.json"
        cleanup_marker = tmp_path / "pre_entry_cleanup.json"
        started_path = tmp_path / "attempt_pre" / "trial.started"
        ctl = cast(Any, _FakeRolloutCtlActor).remote(str(cleanup_marker))
        try:
            cfg = _FakeTrialConfig(
                ready_marker=str(ready_marker),
                cleanup_marker=str(cleanup_marker),
            )
            ctx = _make_trial_context(tmp_path / "attempt_pre", "sess-sigign-pre", ctl)
            ref = _invoke_run_trial_after_pre_entry_cancel.remote(
                str(pre_entry_marker),
                cfg,
                ctx,
                str(started_path),
            )
            waiter = asyncio.create_task(_await_terminal(ref, started_path))

            await _wait_for_file(pre_entry_marker)
            info = json.loads(pre_entry_marker.read_text())
            assert info["sigint_is_sig_ign"] is True

            # Deliver ray.cancel before run_trial installs on_sigint: SIG_IGN
            # swallows PyErr_SetInterrupt(), leaving only is_ray_task_canceled()==True.
            t0 = time.monotonic()
            waiter.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(waiter, timeout=2.0)
            assert time.monotonic() - t0 < 2.0

            assert not started_path.exists(), "Pre-entry cancel should not write started_path"
            assert not ready_marker.exists(), "Pre-entry cancel should not build or run Trial"

            with pytest.raises(ray.exceptions.RayTaskError) as exc_info:
                ray.get(ref, timeout=2.0)
            cause = exc_info.value.cause
            assert type(cause) is ray.exceptions.TaskCancelledError
            assert cause.task_id == ref.task_id()
        finally:
            ray.kill(ctl, no_restart=True)

    asyncio.run(scenario())


def test_manager_close_with_sealed_request_gate_and_retained_live_tasks(sig_ign_ray_cluster, tmp_path: Path) -> None:
    async def scenario() -> None:
        sid = "sess-sealed-gate"
        ready_marker = tmp_path / "gate_ready.json"
        cleanup_marker = tmp_path / "gate_cleanup.json"
        gate_actor = cast(Any, _FakeRequestGateActor).remote(wait_timeout=3600.0)
        try:
            await gate_actor.seal.remote(1)
            await gate_actor.start_blocked_request.remote(sid)

            replay_buffer = AsyncReplayBufferConfig().build()
            dataloader_cfg = MagicMock()
            dataloader = MagicMock()
            dataloader.__iter__.return_value = iter([[_make_rollout_state(0)], [_make_rollout_state(1)]])
            dataloader_cfg.build.return_value = dataloader
            sampler = SamplerConfig.model_construct(dataloader_cfg=dataloader_cfg).build(MagicMock(), replay_buffer)

            trial_cfg = _FakeTrialConfig(
                ready_marker=str(ready_marker),
                cleanup_marker=str(cleanup_marker),
                cleanup_delay_s=0.25,
            )
            trial_ctx = _make_trial_context(tmp_path / "attempt_gate", sid, gate_actor)

            agent_loop = MagicMock()
            agent_loop.rollout_ctl.continue_generation.remote = AsyncMock(return_value=None)
            agent_loop.rollout_ctl.pause_generation.remote = AsyncMock(return_value=None)
            agent_loop.rollout_ctl.get_weight_update_targets.remote = AsyncMock(return_value=())
            agent_loop.is_valid_sample_fn = None

            async def generate_group(group: list[RolloutState], **kwargs: Any) -> list[RolloutState]:
                if group[0].group_id == 0:
                    await asyncio.sleep(0.15)
                    for sample in group:
                        sample.status = Status.COMPLETED
                        sample.response = "fast-group"
                        sample.seq_staleness = 0
                    return group
                await execute_trial(trial_cfg, trial_ctx, dispatch_mode="ray_task", trial_cpus=0.5)
                return group

            agent_loop.generate_group = generate_group

            def should_continue(completed_count: int, batch_size: int, **kwargs: Any) -> bool:
                return completed_count < batch_size

            strategy = AsyncProduceStrategy(
                over_sample_threshold=1.0,
                enable_partial_rollout=False,
                tail_batch_trigger_size=-1,
                max_pending_tasks=2,
                max_staleness=0,
                max_token_staleness=None,
                sync_weights_interval=1,
                should_continue_fn=should_continue,
                retain_live_tasks=True,
            )
            progress = ProduceProgress.build(task_names=["tb"], target_samples={"tb": 1})
            progress.next_consumer_step = 0
            produce_ctx = ProduceContext(
                agent_loop=agent_loop,
                sampler=sampler,
                replay_buffer=replay_buffer,
                task_batch_size=1,
                task_name="tb",
                train_step=0,
                model_step=0,
                progress=progress,
                stale_threshold=strategy.stale_threshold,
                token_stale_threshold=strategy.token_stale_threshold,
                expired_groups_retryable=False,
            )

            await strategy.produce_batch(produce_ctx)
            assert strategy.pending_task_count() == 1
            await _wait_for_file(ready_marker)

            t0 = time.monotonic()
            await asyncio.wait_for(strategy.close(), timeout=3.0)
            elapsed = time.monotonic() - t0
            assert elapsed < 3.0
            assert strategy.pending_task_count() == 0

            assert cleanup_marker.exists(), "Retained live task did not run sandbox DELETE cleanup on close()"
            assert json.loads(cleanup_marker.read_text())["cleaned"] is True

            request_outcome = await gate_actor.wait_request_outcome.remote(2.0)
            assert request_outcome == "SessionRetiredError"
            snapshot = await gate_actor.snapshot.remote()
            assert snapshot["failures"] == {}
        finally:
            ray.kill(gate_actor, no_restart=True)

    asyncio.run(scenario())


def test_trial_ray_execute_item_cancels_cleanly_under_sig_ign(sig_ign_ray_cluster, tmp_path: Path) -> None:
    async def scenario() -> None:
        ready_path = tmp_path / "trial_ray_ready.json"
        cleanup_path = tmp_path / "trial_ray_cleanup.json"
        item_data = {
            "id": "sig-ign-trial-ray",
            "data_source": "test",
            "instruction": "cancel under sig_ign",
            "uid": 99,
            "pipeline": f"{__name__}._FAKE_PIPELINE_RUNNER",
            "metadata": {"ready_path": str(ready_path), "cleanup_path": str(cleanup_path)},
        }

        ref = _run_trial_ray_execute_item.remote(item_data)
        await _wait_for_file(ready_path)

        t0 = time.monotonic()
        ray.cancel(ref, force=False, recursive=False)
        with pytest.raises(ray.exceptions.RayTaskError) as exc_info:
            await asyncio.wait_for(asyncio.wrap_future(ref.future()), timeout=3.0)
        assert time.monotonic() - t0 < 3.0
        cause = exc_info.value.cause
        assert type(cause) is ray.exceptions.TaskCancelledError
        assert cause.task_id == ref.task_id()

        assert cleanup_path.exists(), "trial_ray._execute_item did not complete async cleanup on cancel"
        assert json.loads(cleanup_path.read_text())["cleaned"] is True

    asyncio.run(scenario())
