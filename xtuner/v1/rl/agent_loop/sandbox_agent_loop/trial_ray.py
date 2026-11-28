"""Execute a complete sandbox Runner in a CPU Ray task.

The parent retains trace assembly, model services and route retirement. Workers
must have the pipeline's imports, environment and task paths through the Ray job
runtime environment; live Runner/client instances cannot cross this interface.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import nullcontext
from functools import partial
from typing import TYPE_CHECKING, Callable, Literal

import ray
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from xtuner.v1.rl.observability import Observation, current_observation

from .schemas import AgentRolloutItem


if TYPE_CHECKING:
    from mini_agent import Failure

    from .attempt import AttemptCtx, AttemptOutcome, AttemptRunnerConfig, TaskInput


async def _run_local(item: AgentRolloutItem) -> AgentRolloutItem:
    runner = item.pipeline
    if isinstance(runner, (str, dict)):
        from .agent_in_sandbox_loop import _resolve_runner

        runner = _resolve_runner(runner, str(item.uid))
    if runner is None:
        raise ValueError("AgentRolloutItem.pipeline is required.")
    return await runner.run(item)


def _execute_item(item_data: dict) -> dict:
    # A synchronous Ray task occupies one worker while asyncio.run gives this
    # invocation its own event loop. Construct all stateful clients in that loop.
    item = AgentRolloutItem.model_validate(item_data)

    async def run():
        loop = asyncio.get_running_loop()
        wakeup = None

        def wake():
            nonlocal wakeup
            wakeup = loop.call_later(1, wake)

        # Ray interrupts this synchronous worker with KeyboardInterrupt. A loop
        # waiting indefinitely in select otherwise cannot service that signal.
        wake()
        try:
            return await _run_local(item)
        finally:
            wakeup.cancel()

    return asyncio.run(run()).model_dump(mode="python")


_remote_item = ray.remote(num_cpus=1, num_gpus=0, max_retries=0, retry_exceptions=False)(_execute_item)


async def _await_terminal(ref) -> dict:
    future = asyncio.ensure_future(ref)
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        try:
            ray.cancel(ref, force=False, recursive=False)
        except Exception:
            logging.getLogger(__name__).exception("Trial cancel request failed; waiting for original task termination")
        # Keep the parent's route lease until Runner.finally has completed.
        # Repeated parent cancellation must not abandon the original worker.
        while not future.done():
            try:
                await asyncio.shield(future)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not future.cancelled():
            # Retrieve the remote cancellation/error, preserving parent cancel.
            future.exception()
        raise


async def _run_ray(item: AgentRolloutItem, *, num_cpus: float) -> AgentRolloutItem:
    if not isinstance(item.pipeline, (str, dict)):
        raise TypeError("ray_task requires a pipeline import path or declarative config, not a live Runner.")
    ref = _remote_item.options(
        num_cpus=num_cpus,
        scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=None, placement_group_capture_child_tasks=False
        ),
    ).remote(item.model_dump(mode="python"))
    return AgentRolloutItem.model_validate(await _await_terminal(ref))


def build_trial_executor(mode: Literal["local", "ray_task"], num_cpus: float = 1) -> Callable:
    """Select execution once; both adapters accept and return AgentRolloutItem.

    Ray CPU credits must be available outside the model placement group. The
    default local adapter also supports existing preconstructed Runner objects.
    Cooperative cancellation waits for cleanup without force-killing workers;
    abrupt worker/node failure cannot guarantee remote sandbox deletion.
    """
    if mode == "local":
        return _run_local
    if mode == "ray_task":
        if num_cpus <= 0:
            raise ValueError("trial_cpus must be positive")
        return partial(_run_ray, num_cpus=num_cpus)
    raise ValueError(f"Unknown Trial dispatch mode: {mode!r}")


def run_trial(
    runner_cfg: AttemptRunnerConfig, task: TaskInput, ctx: AttemptCtx, observation: dict | None = None
) -> AttemptOutcome | Failure:
    """Construct stateful Runner/client objects inside this CPU worker's loop."""

    async def run() -> AttemptOutcome | Failure:
        loop = asyncio.get_running_loop()
        wakeup: asyncio.TimerHandle | None = None

        def wake() -> None:
            nonlocal wakeup
            wakeup = loop.call_later(1, wake)

        wake()
        try:
            obs = Observation.from_dict(observation) if observation else None
            with obs.activate(role="trial") if obs else nullcontext():
                if obs:
                    current_observation().emit(
                        "trial_started",
                        ray_task_id=ray.get_runtime_context().get_task_id(),
                        ray_node_id=ray.get_runtime_context().get_node_id(),
                    )
                return await runner_cfg.build().run(task, ctx)
        finally:
            assert wakeup is not None
            wakeup.cancel()

    return asyncio.run(run())


_remote_attempt = ray.remote(num_cpus=1, num_gpus=0, max_retries=0, retry_exceptions=False)(run_trial)


async def dispatch_attempt(
    runner_cfg: AttemptRunnerConfig,
    task: TaskInput,
    ctx: AttemptCtx,
    *,
    dispatch_mode: Literal["local", "ray_task"] = "ray_task",
    trial_cpus: float = 1,
) -> AttemptOutcome | Failure:
    """Execute once and retain the original Ray task until cooperative cleanup ends.

    The caller owns the Attempt duration, including queue time, and the final
    model settlement. No live Runner, HTTP client or parent callback is shipped.
    """
    if dispatch_mode == "local":
        return await runner_cfg.build().run(task, ctx)
    if dispatch_mode != "ray_task" or trial_cpus <= 0:
        raise ValueError("ray_task dispatch requires positive trial_cpus")
    observation = current_observation()
    ref = _remote_attempt.options(
        num_cpus=trial_cpus,
        scheduling_strategy=PlacementGroupSchedulingStrategy(
            placement_group=None,
            placement_group_capture_child_tasks=False,
        ),
    ).remote(runner_cfg, task, ctx, observation.to_dict() if observation else None)
    if observation:
        observation.emit(
            "trial_submitted", ray_task_id=ref.task_id().hex(), ray_job_id=ray.get_runtime_context().get_job_id()
        )
    return await _await_terminal(ref)
