"""One original CPU Trial; the parent owns its lifetime and model settlement."""

from __future__ import annotations

import asyncio
import logging
from builtins import BaseExceptionGroup
from contextlib import nullcontext
from typing import Literal, cast

import ray
from mini_agent import Failure
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from xtuner.v1.rl.mini_agent_loop.attempt import AttemptCtx, AttemptOutcome, AttemptRunnerConfig, TaskInput
from xtuner.v1.rl.observability import Observation, current_observation, observed_phase
from xtuner.v1.rl.utils.async_utils import finish_owned


async def _await_terminal(ref) -> AttemptOutcome | Failure:
    future = asyncio.ensure_future(ref)
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError:
        cancel_trial(ref)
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


@ray.remote(num_cpus=1, num_gpus=0, max_retries=0, retry_exceptions=False)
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

        # A synchronous Ray worker needs periodic select wakeups to service
        # cooperative KeyboardInterrupt cancellation while its loop is idle.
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


def start_trial(
    runner_cfg: AttemptRunnerConfig,
    task: TaskInput,
    ctx: AttemptCtx,
    *,
    dispatch_mode: Literal["local", "ray_task"] = "ray_task",
    trial_cpus: float = 1,
) -> asyncio.Task[AttemptOutcome | Failure]:
    """Start once, retaining an owner that waits for the original task's finally.

    Runner/client construction stays inside the executing loop. Ray CPU credits
    stay outside the model placement group; no live clients or callbacks cross
    the process boundary. The Ray waiter owns its original ObjectRef even when
    cancelled, so cancelling this Task cannot abandon the remote cleanup.
    """
    if dispatch_mode == "local":

        async def run_local():
            return await runner_cfg.build().run(task, ctx)

        return asyncio.create_task(run_local())
    if dispatch_mode != "ray_task" or trial_cpus <= 0:
        raise ValueError("ray_task dispatch requires positive trial_cpus")

    async def run_ray():
        observation = current_observation()
        ref = run_trial.options(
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

    # Submission happens inside the owned Task: a cancellation before its first
    # execution cannot submit remote work without entering its terminal waiter.
    return asyncio.create_task(run_ray())


def cancel_trial(original: asyncio.Future | ray.ObjectRef) -> None:
    """Request cooperative cancellation of the original execution, never replay.

    A Ray ObjectRef waiter and remote task have different lifetimes. The owner
    still waits for the terminal state after this request, including when the
    request itself fails; no force kill substitutes for resource cleanup.
    """
    if isinstance(original, ray.ObjectRef):
        try:
            ray.cancel(original, force=False, recursive=False)
        except Exception:
            logging.getLogger(__name__).exception("Trial cancel request failed; waiting for original task termination")
    else:
        original.cancel()


async def settle_attempt(work: asyncio.Task, ctx: AttemptCtx, dispatch_mode: Literal["local", "ray_task"]):
    """Retain both execution and model settlement through repeated cancellation.

    Local model settlement runs concurrently to unblock pending requests. Ray
    must first finish the original remote Trial and its finally before the
    parent performs fallback route retirement. Neither path drops true errors.
    """
    if dispatch_mode == "local":
        model_close = asyncio.create_task(ctx.finish_session())
        work_result = await finish_owned(work)
    else:  # start_trial has already validated ray_task dispatch.
        work_result = await finish_owned(work)
        model_close = asyncio.create_task(ctx.finish_session())

    model_result = await finish_owned(model_close)
    return work_result, model_result


def resolve_attempt_result(work_result, model_result, outer_error, timeout_result) -> AttemptOutcome | Failure:
    """Keep deferred caller cancellation distinct from the original work outcome."""
    work_value, work_wait_cancel = work_result
    # finish_session succeeds with None; its first result is otherwise an error.
    model_error, model_wait_cancel = model_result

    work_error = work_value if isinstance(work_value, BaseException) else None
    cancellation_expected = timeout_result is not None or outer_error is not None
    if cancellation_expected and isinstance(work_error, asyncio.CancelledError):
        # Timeout/caller interruption already records this requested work cancel.
        # Deferred waiter cancellation and true cleanup errors remain distinct.
        work_error = None

    errors = [
        error
        for error in (outer_error, work_wait_cancel, model_error, model_wait_cancel, work_error)
        if isinstance(error, BaseException)
    ]
    if errors:
        raise errors[0] if len(errors) == 1 else BaseExceptionGroup("attempt cleanup failed", errors)
    return timeout_result if timeout_result is not None else cast(AttemptOutcome | Failure, work_value)


@observed_phase("dispatch/total", failure=Failure)
async def execute_attempt(
    runner_cfg: AttemptRunnerConfig,
    task: TaskInput,
    ctx: AttemptCtx,
    *,
    dispatch_mode: Literal["local", "ray_task"],
    trial_cpus: float,
) -> AttemptOutcome | Failure:
    """Submit, wait once, settle original owners, then resolve the Attempt result."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + ctx.budgets.attempt
    work = start_trial(runner_cfg, task, ctx, dispatch_mode=dispatch_mode, trial_cpus=trial_cpus)
    timeout_result = None
    outer_error = None
    try:
        # Submission, Ray queueing and execution share the original deadline.
        done, _ = await asyncio.wait({work}, timeout=max(0, deadline - loop.time()))
        if work not in done:
            timeout_result = Failure("ATTEMPT_TIMEOUT", "attempt", ctx.session_id)
    except BaseException as exc:
        outer_error = exc
    finally:
        if not work.done():
            cancel_trial(work)
        work_result, model_result = await settle_attempt(work, ctx, dispatch_mode)
    return resolve_attempt_result(work_result, model_result, outer_error, timeout_result)
