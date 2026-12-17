"""One original CPU Trial; the parent owns its lifetime and model
settlement."""

from __future__ import annotations

import asyncio
import logging
from builtins import BaseExceptionGroup
from contextlib import nullcontext
from pathlib import Path
from typing import Literal, cast
from uuid import uuid4

import ray
from mini_agent import Failure
from ray.util.scheduling_strategies import PlacementGroupSchedulingStrategy

from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialConfig, TrialContext, TrialResult
from xtuner.v1.rl.observability import Observation, current_observation, observe_phase, otel
from xtuner.v1.rl.trace import get_trace_env_vars
from xtuner.v1.rl.utils.async_utils import finish_owned, is_ray_task_canceled, run_ray_task_coroutine


async def _await_terminal(ref, started_path: Path | None = None) -> TrialResult | Failure:
    future = asyncio.ensure_future(ref)
    try:
        return await asyncio.shield(future)
    except asyncio.CancelledError as interrupted:
        cancel_trial(ref)
        # Keep the parent's route lease until Runner.finally has completed.
        outcome, deferred = await finish_owned(future)
        cancellation = outcome.cause if isinstance(outcome, ray.exceptions.RayTaskError) else outcome
        requested_cancel = (
            type(cancellation) is ray.exceptions.TaskCancelledError
            and isinstance(ref, ray.ObjectRef)
            # Python reports an explicit cancellation of this task after unwinding
            # its finally. Other RayTaskError causes still belong to cleanup.
            and cancellation.task_id == ref.task_id()
        )
        receipt_error = None
        if type(outcome) is ray.exceptions.TaskCancelledError and outcome.task_id is None and started_path is not None:
            # Ray also uses C++ TASK_CANCELLED when a cancelled worker dies.
            # Only a task that never crossed the shared start gate can treat
            # that ambiguous receipt as safe queued cancellation.
            try:
                started_path.stat()
            except FileNotFoundError:
                requested_cancel = True
            except OSError as exc:
                receipt_error = exc
        remote_error = None
        if not requested_cancel and not isinstance(outcome, (TrialResult, Failure)):
            remote_error = (
                outcome if isinstance(outcome, BaseException) else RuntimeError("Invalid remote Trial result")
            )
        # A cancellation receipt for this exact task is expected. Remote cleanup
        # errors and worker loss still prevent the parent from declaring timeout safe.
        errors = [error for error in (interrupted, deferred, remote_error, receipt_error) if error is not None]
        raise errors[0] if len(errors) == 1 else BaseExceptionGroup("remote trial cancellation and cleanup", errors)


@ray.remote(num_cpus=1, num_gpus=0, max_retries=0, retry_exceptions=False)
def run_trial(
    trial_cfg: TrialConfig, ctx: TrialContext, observation: dict | None = None, started_path: str | None = None
) -> TrialResult | Failure:
    """Construct stateful Runner/client objects inside this CPU worker's
    loop."""
    # Fast-exit before touching started_path or creating any sandbox if canceled while queued/unpickling.
    if is_ray_task_canceled():
        raise KeyboardInterrupt()

    if started_path is not None:
        path = Path(started_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # The attempt output is shared with the parent. Publish before building
        # or running the Trial: absence then proves no business work started.
        path.write_text(str(ray.get_runtime_context().get_task_id()))

    async def run() -> TrialResult | Failure:
        with (
            Observation.from_dict(observation).activate(role="trial", parent_carrier=observation.get("carrier"))
            if observation
            else nullcontext()
        ) as active:
            if active:
                active.emit(
                    "trial_started",
                    ray_task_id=ray.get_runtime_context().get_task_id(),
                    ray_node_id=ray.get_runtime_context().get_node_id(),
                )
            return await trial_cfg.build(ctx).run()

    return run_ray_task_coroutine(run)


def start_trial(
    trial_cfg: TrialConfig,
    ctx: TrialContext,
    *,
    dispatch_mode: Literal["local", "ray_task"] = "ray_task",
    trial_cpus: float = 1,
) -> asyncio.Task[TrialResult | Failure]:
    """Start once, retaining an owner that waits for the original task's
    finally.

    Runner/client construction stays inside the executing loop. Ray CPU credits stay outside the model placement group;
    no live clients or callbacks cross the process boundary. The Ray waiter owns its original ObjectRef even when
    cancelled, so cancelling this Task cannot abandon the remote cleanup.
    """
    if dispatch_mode == "local":

        async def run_local():
            return await trial_cfg.build(ctx).run()

        return asyncio.create_task(run_local())
    if dispatch_mode != "ray_task" or trial_cpus <= 0:
        raise ValueError("ray_task dispatch requires positive trial_cpus")

    async def run_ray():
        observation = current_observation()
        payload = observation.to_dict() if observation else None
        options = {}
        if payload is not None and otel.enabled():
            # Capture the active parent at submission. The sample reference carries durable identity.
            carrier = otel.current_carrier()
            if carrier:
                payload["carrier"] = carrier
            options["runtime_env"] = {"env_vars": get_trace_env_vars()}
        started_path = (ctx.output_dir / f"trial-{uuid4().hex}.started").resolve()
        ref = run_trial.options(
            num_cpus=trial_cpus,
            scheduling_strategy=PlacementGroupSchedulingStrategy(
                placement_group=None,
                placement_group_capture_child_tasks=False,
            ),
            **options,
        ).remote(trial_cfg, ctx, payload, str(started_path))
        if observation:
            observation.emit(
                "trial_submitted", ray_task_id=ref.task_id().hex(), ray_job_id=ray.get_runtime_context().get_job_id()
            )
        return await _await_terminal(ref, started_path)

    # Submission happens inside the owned Task: a cancellation before its first
    # execution cannot submit remote work without entering its terminal waiter.
    return asyncio.create_task(run_ray())


def cancel_trial(original: asyncio.Future | ray.ObjectRef) -> None:
    """Request cooperative cancellation of the original execution, never
    replay.

    A Ray ObjectRef waiter and remote task have different lifetimes. The owner still waits for the terminal state after
    this request, including when the request itself fails; no force kill substitutes for resource cleanup.
    """
    if isinstance(original, ray.ObjectRef):
        try:
            ray.cancel(original, force=False, recursive=False)
        except Exception:
            logging.getLogger(__name__).exception("Trial cancel request failed; waiting for original task termination")
    else:
        original.cancel()


async def settle_trial(work: asyncio.Task, ctx: TrialContext, dispatch_mode: Literal["local", "ray_task"]):
    """Retain both execution and model settlement through repeated
    cancellation.

    Local model settlement runs concurrently to unblock pending requests. Ray must first finish the original remote
    Trial and its finally before the parent performs fallback route retirement. An Attempt whose Worker gate already
    returned MODEL_UNSETTLED has spent its one settlement budget, so the Driver reuses that failure instead of waiting
    a second full budget. Neither path drops true errors.
    """
    if dispatch_mode == "local" and not work.done():
        model_close = asyncio.create_task(ctx.settle_session())
        work_result = await finish_owned(work)
        return work_result, await finish_owned(model_close)

    work_result = await finish_owned(work)
    work_value = work_result[0]
    if isinstance(work_value, Failure) and work_value.code == "MODEL_UNSETTLED" and work_value.phase == "model/settle":
        # Worker 判分前闸门已走完完整结算预算并确认未决（路由与门控已退休），Driver 直接复用，省掉第二个预算。
        return work_result, (work_value, None)
    model_result = await finish_owned(asyncio.create_task(ctx.settle_session()))
    return work_result, model_result


def resolve_trial_result(work_result, model_result, outer_error, timeout_result) -> TrialResult | Failure:
    """Keep deferred caller cancellation distinct from the original work
    outcome."""
    work_value, work_wait_cancel = work_result
    model_value, model_wait_cancel = model_result
    work_error = work_value if isinstance(work_value, BaseException) else None
    cancellation_expected = timeout_result is not None or outer_error is not None
    if cancellation_expected and isinstance(work_error, asyncio.CancelledError):
        # Timeout/caller interruption already records this requested work cancel.
        # Deferred waiter cancellation and true cleanup errors remain distinct.
        work_error = None

    # 只剩第 3 层硬故障、fail_fast=True 的第 2 层异常或外部取消；有异常一律原样上抛。
    errors = [
        error
        for error in (outer_error, work_wait_cancel, model_value, model_wait_cancel, work_error)
        if isinstance(error, BaseException)
    ]
    if errors:
        raise errors[0] if len(errors) == 1 else BaseExceptionGroup("attempt cleanup failed", errors)
    # 无硬故障时，模型未结算优先于任何业务成绩或超时恢复，绝不放行脏轨迹入训。
    if isinstance(model_value, Failure):
        return model_value
    return timeout_result if timeout_result is not None else cast(TrialResult | Failure, work_value)


@observe_phase("dispatch/total", failure=Failure)
async def execute_trial(
    trial_cfg: TrialConfig,
    ctx: TrialContext,
    *,
    dispatch_mode: Literal["local", "ray_task"],
    trial_cpus: float,
) -> TrialResult | Failure:
    """Submit, wait once, settle original owners, then resolve the Attempt
    result."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + ctx.budgets.attempt
    work = start_trial(trial_cfg, ctx, dispatch_mode=dispatch_mode, trial_cpus=trial_cpus)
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
        work_result, model_result = await settle_trial(work, ctx, dispatch_mode)
    return resolve_trial_result(work_result, model_result, outer_error, timeout_result)
