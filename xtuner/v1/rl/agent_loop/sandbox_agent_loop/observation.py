"""V3 adapter: preserve execution facts before trace admission can replace a result."""

from __future__ import annotations

import functools
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

from mini_agent import Failure

from xtuner.v1.rl.observability import Attempt, Observation, current_attempt, current_observation, exception_fields


def observe_attempt(fn):
    @functools.wraps(fn)
    async def run(self, rollout_state, **kwargs):
        state = rollout_state
        if not getattr(self.config, "observability", True):
            return await fn(self, state, **kwargs)
        if state.session_id is None:
            state.session_id = uuid4().int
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
        with Attempt(observation) as attempt:
            attempt.sample["diagnostic_dir"] = str(self.config.work_dir / "attempts" / str(state.session_id))
            result = await fn(self, state, **kwargs)
            attempt.sample.update(sample_status=result.status.value, sample_error=result.error_msg)
            return result

    return run


def execution_result(outcome) -> None:
    attempt = current_attempt()
    if attempt is None:
        return
    if isinstance(outcome, Failure):
        attempt.result = {
            "status": "timeout" if outcome.code.endswith("TIMEOUT") else "failed",
            "error": asdict(outcome),
            "score": None,
        }
    else:
        attempt.result = {
            "status": "completed",
            "score": outcome.score,
            "agent_terminal": outcome.terminal,
            "error": None,
        }


def observe_job(fn):
    @functools.wraps(fn)
    async def run(self, job, *args, **kwargs):
        observation = current_observation()
        if observation is None:
            return await fn(self, job, *args, **kwargs)
        identity = {"job_id": job.id, "kind": job.kind, "sandbox_id": job.resource.id}
        observation.emit("job_started", **identity)
        result, error = None, None
        artifact_paths, artifact_errors = {}, {}
        try:
            with observation.phase("job/" + job.kind, **identity) as span:
                result = await fn(self, job, *args, **kwargs)
                if isinstance(result, Failure):
                    span.fail(result)
                    error = asdict(result)
                elif isinstance(result, tuple):
                    # Decoding may reject this evidence after the container is
                    # deleted. Retain already downloaded bytes without more RPCs.
                    directory = self.ctx.output_dir / f"job-{job.id}.artifacts"
                    for index, (name, content) in enumerate(result[1].items()):
                        path = directory / f"{index}-{Path(name).name}"
                        try:
                            directory.mkdir(exist_ok=True)
                            path.write_bytes(content)
                            artifact_paths[name] = str(path)
                        except OSError as exc:
                            # Optional diagnostics must not replace a job result.
                            artifact_errors[name] = f"{type(exc).__name__}: {exc}"
                return result
        except BaseException as exc:
            error = exception_fields(exc)
            raise
        finally:
            paths = {
                name + "_path": str(path) if path.is_file() else None
                for name, path in {
                    "stdout": self.ctx.output_dir / f"job-{job.id}.stdout",
                    "stderr": self.ctx.output_dir / f"job-{job.id}.stderr",
                    "diagnostic": self.ctx.output_dir / f"job-{job.id}.json",
                }.items()
            }
            observation.emit(
                "job_finished",
                **identity,
                native_command_id=job.native.command_id if job.native else None,
                return_code=result[0] if isinstance(result, tuple) else None,
                error=error,
                artifact_paths=artifact_paths,
                artifact_errors=artifact_errors,
                **paths,
            )

    return run
