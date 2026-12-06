"""One reusable config binds independent inputs in the actual executing loop."""

import asyncio
import json
import os
import sys

import pytest
import ray
from mini_agent import ModelSettings, SequenceLimits
from test_attempt_ray import cpu_ray  # noqa: F401

from xtuner.v1.rl.agent_loop.trial_agent_loop.trial import (
    Budgets,
    ResourceSpec,
    TaskInput,
    Trial,
    TrialConfig,
    TrialContext,
    TrialResult,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.execution import start_trial


class InputTrial(Trial):
    def __init__(self, cfg, ctx):
        super().__init__(cfg, ctx)
        self.build_loop = asyncio.get_running_loop()
        self.build_pid = os.getpid()

    async def run(self):
        ctx = self.ctx
        # A constructor outside the executing loop/process cannot satisfy this.
        assert self.build_loop is asyncio.get_running_loop()
        assert self.build_pid == os.getpid()
        await asyncio.sleep(0.01)
        ctx.output_dir.mkdir(exist_ok=True)
        (ctx.output_dir / "input.json").write_text(
            json.dumps(
                {
                    "task": ctx.task.to_dict(),
                    "sid": ctx.session_id,
                    "model_sid": ctx.model.session_id,
                    "sampling": ctx.model.sampling,
                    "output_dir": str(ctx.output_dir),
                    "resources": self.cfg.resolve_task_resources(ctx.task.resources).to_dict(),
                    "pid": self.build_pid,
                }
            )
        )
        return TrialResult(ctx.task.data["score"], observed_request_ids=[ctx.session_id + "-turn"])


class InputConfig(TrialConfig):
    def build(self, ctx):
        return InputTrial(self, ctx)


@pytest.mark.parametrize("dispatch_mode", ["local", "ray_task"])
def test_reused_config_keeps_each_context_independent(cpu_ray, tmp_path, dispatch_mode):  # noqa: F811
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])

    async def scenario():
        cfg = InputConfig(default_resources=ResourceSpec(cpus=2, memory_mb=1024))
        before = cfg.model_dump()
        contexts = [
            TrialContext(
                task=TaskInput(("test", str(index)), f"solve-{index}", {"score": index}, ResourceSpec(cpus=index + 3)),
                session_id=f"sid-{index}",
                output_dir=tmp_path / f"trial-{index}",
                budgets=Budgets(attempt=10),
                model=ModelSettings(
                    "http://unused",
                    f"sid-{index}",
                    "model",
                    {"sampling_seed": index + 42},
                    SequenceLimits(100, 100, 10),
                ),
                rollout_ctl=None,
            )
            for index in range(2)
        ]
        results = await asyncio.gather(
            *(start_trial(cfg, ctx, dispatch_mode=dispatch_mode, trial_cpus=0.5) for ctx in contexts)
        )
        assert results == [TrialResult(index, observed_request_ids=[f"sid-{index}-turn"]) for index in range(2)]
        assert cfg.model_dump() == before
        for index, ctx in enumerate(contexts):
            record = json.loads((ctx.output_dir / "input.json").read_text())
            assert record["task"] == ctx.task.to_dict()
            assert record["sid"] == record["model_sid"] == ctx.session_id
            assert record["sampling"] == {"sampling_seed": index + 42}
            assert record["output_dir"] == str(ctx.output_dir)
            assert record["resources"] == {"cpus": index + 3, "memory_mb": 1024, "storage_mb": None}
            assert (record["pid"] == os.getpid()) is (dispatch_mode == "local")

    try:
        asyncio.run(scenario())
    finally:
        ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])
