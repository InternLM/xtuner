"""Real CPU Ray execution, placement, cancellation and no replay."""

import asyncio
import json
import os
import sys
from builtins import BaseExceptionGroup
from uuid import uuid4

import pytest
import ray
from mini_agent import ModelSettings, SequenceLimits
from ray.util import get_current_placement_group

from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    Budgets,
    TaskInput,
    Trial,
    TrialConfig,
    TrialContext,
    TrialResult,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.execution import start_trial


class RecordingRunner(Trial):
    def __init__(self, cfg, ctx):
        super().__init__(cfg, ctx)
        self.mode = cfg.mode

    async def run(self):
        task, ctx = self.ctx.task, self.ctx
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        with (ctx.output_dir / "starts").open("a") as stream:
            stream.write("started\n")
        (ctx.output_dir / "started.json").write_text(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "gpus": ray.get_runtime_context().get_accelerator_ids().get("GPU", []),
                    "placement_group": get_current_placement_group() is not None,
                }
            )
        )
        if self.mode == "crash":
            os._exit(17)
        try:
            if self.mode == "wait":
                await asyncio.Event().wait()
            return TrialResult(0.5, observed_request_ids=["server-turn"])
        finally:
            await asyncio.sleep(0.2)
            (ctx.output_dir / "cleaned").write_text(task.instruction)


class RecordingConfig(TrialConfig):
    mode: str = "complete"

    def build(self, ctx):
        return RecordingRunner(self, ctx)


@pytest.fixture(scope="module")
def cpu_ray():
    # Ship the test Runner by value; production code is imported normally in
    # the independent worker, including declarative Pydantic configs.
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    ray.init(
        address="local",
        num_cpus=2,
        num_gpus=0,
        include_dashboard=False,
        _temp_dir="/tmp/ray-mini-agent-" + uuid4().hex[:8],
        log_to_driver=False,
    )
    yield
    ray.shutdown()
    ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])


def context(path, task):
    return TrialContext(
        task,
        "attempt-1",
        path,
        Budgets(attempt=10),
        ModelSettings("http://model", "attempt-1", "test", {}, SequenceLimits(100, 100, 10)),
        None,
    )


def test_full_attempt_runs_on_independent_cpu_worker(cpu_ray, tmp_path):
    async def scenario():
        outcome = await start_trial(
            RecordingConfig(),
            context(tmp_path, task=TaskInput(("test", "1"), "real worker", {})),
            dispatch_mode="ray_task",
            trial_cpus=0.5,
        )
        assert outcome == TrialResult(0.5, observed_request_ids=["server-turn"])
        info = json.loads((tmp_path / "started.json").read_text())
        assert info["pid"] != os.getpid()
        assert info["gpus"] == []
        assert info["placement_group"] is False
        assert (tmp_path / "cleaned").read_text() == "real worker"
        assert (tmp_path / "starts").read_text().splitlines() == ["started"]

    asyncio.run(scenario())


def test_repeated_cancel_waits_for_original_cpu_trials_finally(cpu_ray, tmp_path):
    async def scenario():
        owner = start_trial(
            RecordingConfig(mode="wait"), context(tmp_path, task=TaskInput(("test", "1"), "cleanup", {}))
        )
        async with asyncio.timeout(15):
            while not (tmp_path / "started.json").exists():
                await asyncio.sleep(0.02)
        owner.cancel()
        await asyncio.sleep(0.05)
        owner.cancel()
        with pytest.raises(BaseExceptionGroup) as caught:
            await asyncio.wait_for(owner, 10)
        assert len(caught.value.exceptions) == 2
        assert all(isinstance(error, asyncio.CancelledError) for error in caught.value.exceptions)
        assert (tmp_path / "cleaned").read_text() == "cleanup"
        assert (tmp_path / "starts").read_text().splitlines() == ["started"]

    asyncio.run(scenario())


def test_cancel_before_owner_starts_does_not_launch_an_orphan_trial(cpu_ray, tmp_path):
    async def scenario():
        await start_trial(RecordingConfig(), context(tmp_path / "warm", task=TaskInput(("test", "warm"), "warm", {})))
        owner = start_trial(RecordingConfig(), context(tmp_path, task=TaskInput(("test", "1"), "never start", {})))
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
        await asyncio.sleep(0.5)
        assert not (tmp_path / "starts").exists()

    asyncio.run(scenario())


def test_queue_timeout_cancels_pending_trial_without_starting_it(cpu_ray, tmp_path):
    async def scenario():
        from ray.util.placement_group import placement_group, remove_placement_group

        reserved = placement_group([{"CPU": 2}], strategy="PACK")
        await asyncio.wait_for(reserved.ready(), 10)
        try:
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.2):
                    await start_trial(
                        RecordingConfig(), context(tmp_path, task=TaskInput(("test", "1"), "queued", {}))
                    )
        finally:
            remove_placement_group(reserved)
        await asyncio.sleep(0.4)
        assert not (tmp_path / "starts").exists()

    asyncio.run(scenario())


def test_worker_crash_is_reported_without_automatic_task_replay(cpu_ray, tmp_path):
    async def scenario():
        with pytest.raises(ray.exceptions.WorkerCrashedError):
            await start_trial(
                RecordingConfig(mode="crash"), context(tmp_path, task=TaskInput(("test", "1"), "crash", {}))
            )
        assert (tmp_path / "starts").read_text().splitlines() == ["started"]

    asyncio.run(scenario())


@ray.remote(num_cpus=1, max_restarts=0)
class PlacementDriver:
    async def run(self, cfg, ctx):
        (ctx.output_dir / "parent-started").write_text("parent has entered its PG")
        return await start_trial(cfg, ctx, trial_cpus=1)


def test_trial_escapes_a_fully_occupied_parent_placement_group(cpu_ray, tmp_path):
    from ray.util.placement_group import placement_group, remove_placement_group
    from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

    group = placement_group([{"CPU": 1}], strategy="PACK")
    ray.get(group.ready(), timeout=10)
    actor = PlacementDriver.options(
        scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=group,
            placement_group_capture_child_tasks=True,
        )
    ).remote()
    try:
        outcome = ray.get(
            actor.run.remote(RecordingConfig(), context(tmp_path, TaskInput(("test", "1"), "outside group", {}))),
            timeout=45,
        )
        assert outcome.score == 0.5
        assert json.loads((tmp_path / "started.json").read_text())["placement_group"] is False
    finally:
        ray.kill(actor, no_restart=True)
        remove_placement_group(group)
