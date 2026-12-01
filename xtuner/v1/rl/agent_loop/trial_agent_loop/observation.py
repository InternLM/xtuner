"""V3 adapter: preserve execution facts before trace admission can replace a result."""

from __future__ import annotations

import functools
from collections.abc import Callable, Coroutine
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

from mini_agent import Failure

from xtuner.v1.rl.observability import (
    Observation,
    TrialObservation,
    current_observation,
    current_trial_observation,
    exception_fields,
)


if TYPE_CHECKING:
    from xtuner.v1.data_proto.rl_data import RolloutState
    from xtuner.v1.rl.agent_loop.trial_agent_loop import TrialAgentLoop

SampleFn = TypeVar("SampleFn", bound="Callable[..., Coroutine[Any, Any, list[RolloutState]]]")


def observe_trial(fn: SampleFn) -> SampleFn:
    @functools.wraps(fn)
    async def run(self: TrialAgentLoop, rollout_state: RolloutState, **kwargs) -> list[RolloutState]:
        state = rollout_state
        if state.session_id is None or not self.config.observability:
            return await fn(self, state, **kwargs)
        identity = {
            "run_id": self.config.model_name,
            "session_id": str(state.session_id),
            "task_key": list(state.extra_fields["task"]["key"]),
            "group_id": state.group_id,
            "rollout_id": state.rollout_id,
            "task_name": state.task_name,
            "dispatch_mode": self.config.dispatch_mode,
            "producer_step": state.extra_fields.get("producer_future_step"),
        }
        observation = Observation(self.config.work_dir / "observability", identity)
        state.extra_fields["rollout_observation"] = observation.to_dict()
        with TrialObservation(observation) as trial_observation:
            trial_observation.sample["diagnostic_dir"] = str(self.config.work_dir / "attempts" / str(state.session_id))
            result = await fn(self, state, **kwargs)
            first = result[0]
            trial_observation.sample.update(sample_status=first.status.value, sample_error=first.error_msg)
        return result

    return cast(SampleFn, run)


def record_execution_result(outcome) -> None:
    trial_observation = current_trial_observation()
    if trial_observation is None:
        return
    if isinstance(outcome, Failure):
        trial_observation.result = {
            "status": "timeout" if outcome.code.endswith("TIMEOUT") else "failed",
            "error": asdict(outcome),
            "score": None,
        }
    else:
        trial_observation.result = {
            "status": "completed",
            "score": outcome.score,
            "agent_terminal": outcome.terminal,
            "error": None,
        }


def decode_worker_observation(metadata: dict) -> list[dict] | None:
    """Validate optional timing metadata without changing the core worker report."""
    phases = metadata.get("phases")
    if (
        metadata.get("schema_version") != 1
        or not isinstance(phases, list)
        or any(
            not isinstance(item, dict)
            or not isinstance(item.get("phase"), str)
            or type(item.get("duration_s")) not in (int, float)
            for item in phases
        )
    ):
        return None
    return phases


def record_worker_observation(metadata: dict | None, *, job_id: str, sandbox_id: str) -> None:
    """Project optional worker timings separately from the validated business report."""
    observation = current_observation()
    if observation is None:
        return
    if metadata is None:
        observation.emit("worker_observation_missing", job_id=job_id, reason="not_in_result")
        return
    phases = decode_worker_observation(metadata)
    if phases is None:
        observation.emit("worker_observation_missing", job_id=job_id, reason="invalid_metadata")
        return
    for item in phases:
        observation.emit(
            "phase_finished",
            **{k: item[k] for k in ("phase", "duration_s", "status", "error", "inclusive") if k in item},
            attributes={"source": "worker_report", "job_id": job_id, "sandbox_id": sandbox_id},
        )


def record_artifact(output_dir: Path, job, name: str, content: bytes) -> None:
    """Retain each downloaded file without changing the job's business result."""
    if current_observation() is None:
        return
    directory = output_dir / f"job-{job.id}.artifacts"
    index = len(job.artifact_paths) + len(job.artifact_errors)
    path = directory / f"{index}-{Path(name).name}"
    try:
        directory.mkdir(exist_ok=True)
        path.write_bytes(content)
        job.artifact_paths[name] = str(path)
    except OSError as exc:
        job.artifact_errors[name] = f"{type(exc).__name__}: {exc}"


def record_job_finished(output_dir: Path, job, error) -> None:
    observation = current_observation()
    if observation is None:
        return
    paths = {
        name + "_path": str(path) if path.is_file() else None
        for name, path in {
            "stdout": output_dir / f"job-{job.id}.stdout",
            "stderr": output_dir / f"job-{job.id}.stderr",
            "diagnostic": output_dir / f"job-{job.id}.json",
        }.items()
    }
    observation.emit(
        "job_finished",
        job_id=job.id,
        kind=job.kind,
        sandbox_id=job.resource.id,
        native_command_id=job.command_id,
        return_code=job.return_code,
        error=error,
        artifact_paths=job.artifact_paths,
        artifact_errors=job.artifact_errors,
        **paths,
    )


def observe_job(fn):
    @functools.wraps(fn)
    async def run(self, job, *args, **kwargs):
        observation = current_observation()
        if observation is None:
            return await fn(self, job, *args, **kwargs)
        identity = {"job_id": job.id, "kind": job.kind, "sandbox_id": job.resource.id}
        observation.emit("job_started", **identity)
        result, error = None, None
        try:
            with observation.phase("job/" + job.kind, **identity) as span:
                result = await fn(self, job, *args, **kwargs)
                if isinstance(result, Failure):
                    span.fail(result)
                    error = asdict(result)
                return result
        except BaseException as exc:
            error = exception_fields(exc)
            raise
        finally:
            record_job_finished(self.ctx.output_dir, job, error)

    return run
