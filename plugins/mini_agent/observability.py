"""Optional stdlib-only worker timings, carried beside the unchanged report."""

from __future__ import annotations

import contextvars
import functools
import json
import os
import time
from contextlib import contextmanager


_phases: contextvars.ContextVar[list[dict] | None] = contextvars.ContextVar("worker_phases", default=None)


@contextmanager
def phase(name: str):
    records = _phases.get()
    if records is None:
        yield
        return
    started = time.perf_counter()
    error = None
    try:
        yield
    except BaseException as exc:
        error = {"type": type(exc).__name__, "detail": str(exc)}
        raise
    finally:
        records.append(
            {
                "phase": name,
                "duration_s": time.perf_counter() - started,
                "status": "completed"
                if error is None
                else "cancelled"
                if error["type"] == "CancelledError"
                else "failed",
                "error": error,
                "inclusive": True,
            }
        )


def worker_metrics() -> dict | None:
    records = _phases.get()
    return {"schema_version": 1, "phases": list(records)} if records is not None else None


def observe_worker(fn):
    @functools.wraps(fn)
    async def run(*args, **kwargs):
        if os.environ.get("MINI_AGENT_OBSERVABILITY") != "1":
            return await fn(*args, **kwargs)
        token = _phases.set([])
        try:
            with phase("worker/run"):
                return await fn(*args, **kwargs)
        finally:
            # A cancelled worker may have no result envelope. Its native command
            # output still contains the stop timings for post-mortem diagnosis.
            print("MINI_AGENT_OBSERVATION " + json.dumps(worker_metrics(), separators=(",", ":")), flush=True)
            _phases.reset(token)

    return run
