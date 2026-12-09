"""V3 adapter: preserve execution facts before trace admission can replace a result."""

from __future__ import annotations

import functools
from dataclasses import asdict
from pathlib import Path

from mini_agent import Failure

from xtuner.v1.rl.observability import (
    current_observation,
    exception_fields,
)


def decode_worker_observation(metadata: dict) -> list[dict] | None:
    """Validate optional timing metadata without changing the core worker
    report."""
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
    """Project optional worker timings separately from the validated business
    report."""
    observation = current_observation()
    if observation is None or observation.directory is None:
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
    """Retain each downloaded file without changing the job's business
    result."""
    observation = current_observation()
    if observation is None or observation.directory is None:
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
    if observation is None or observation.directory is None:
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
        if observation is None or observation.directory is None:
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
