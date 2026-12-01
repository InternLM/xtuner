"""Process-local journals and serializable correlation context; no Ray dependency."""

from __future__ import annotations

import atexit
import contextvars
import functools
import json
import logging
import os
import socket
import time
from builtins import BaseExceptionGroup
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator
from uuid import uuid4


_files: dict[tuple[str, int], Any] = {}
_write_errors: set[str] = set()
_writer_id = uuid4().hex[:12]
_active: contextvars.ContextVar[Observation | None] = contextvars.ContextVar("rollout_observation", default=None)
_attempt: contextvars.ContextVar[TrialObservation | None] = contextvars.ContextVar("rollout_attempt", default=None)
_span: contextvars.ContextVar[Span | None] = contextvars.ContextVar("rollout_span", default=None)


def _close_journals() -> None:
    for stream in _files.values():
        stream.close()
    _files.clear()


atexit.register(_close_journals)


def exception_fields(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, BaseExceptionGroup):
        children = [exception_fields(item) for item in exc.exceptions]
        return {
            "type": type(exc).__name__,
            "code": "EXCEPTION_GROUP",
            "phase": "attempt",
            "detail": str(exc),
            "causes": children,
        }
    name = type(exc).__name__
    code = "MODEL_UNSETTLED" if str(exc).startswith("MODEL_UNSETTLED") else name
    return {"type": name, "code": code, "phase": "attempt", "detail": str(exc)}


@dataclass(frozen=True)
class Observation:
    directory: Path
    identity: dict[str, Any]
    role: str = "parent"

    def to_dict(self) -> dict[str, Any]:
        return {"directory": str(self.directory), "identity": self.identity, "role": self.role}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Observation:
        return cls(Path(value["directory"]), value["identity"], value.get("role", "parent"))

    @contextmanager
    def activate(self, *, role: str | None = None, **identity: Any) -> Iterator[Observation]:
        current = replace(self, identity={**self.identity, **identity}, role=role or self.role)
        token = _active.set(current)
        try:
            yield current
        finally:
            _active.reset(token)

    def emit(self, event: str, **data: Any) -> None:
        record = {
            "schema_version": 1,
            "event": event,
            "event_id": uuid4().hex,
            "time": time.time(),
            **self.identity,
            "producer": {"role": self.role, "host": socket.gethostname(), "pid": os.getpid()},
            "data": data,
        }
        key = (str(self.directory), os.getpid())
        try:
            line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            if key not in _files:
                self.directory.mkdir(parents=True, exist_ok=True)
                path = self.directory / f"events.{socket.gethostname()}.{os.getpid()}.{_writer_id}.jsonl"
                _files[key] = path.open("a", encoding="utf-8", buffering=1)
            # Each process has a separate file. Line buffering persists records
            # without depending on Ray's deduplicated terminal output.
            _files[key].write(line)
        except (TypeError, ValueError, OSError) as exc:
            if key[0] not in _write_errors:
                _write_errors.add(key[0])
                logging.getLogger(__name__).warning(
                    "Rollout observation journal failed (%s): %s", type(exc).__name__, self.directory
                )

    def phase(self, name: str, **attributes: Any) -> Span:
        return Span(self, name, attributes)


class Span:
    def __init__(self, observation: Observation, name: str, attributes: dict[str, Any]):
        self.observation, self.name, self.attributes = observation, name, attributes
        self.id = uuid4().hex
        self.error: dict[str, Any] | None = None
        self.status = "completed"

    def __enter__(self) -> Span:
        self.started = time.perf_counter()
        parent = _span.get()
        self.parent = parent.id if parent else None
        self.token = _span.set(self)
        try:
            self.observation.emit(
                "phase_started",
                phase=self.name,
                span_id=self.id,
                parent_span_id=self.parent,
                attributes=self.attributes,
                inclusive=True,
            )
        except BaseException:
            _span.reset(self.token)
            raise
        return self

    def fail(self, error: Any, *, status: str = "failed") -> None:
        self.status = "timeout" if error.code.endswith("TIMEOUT") else status
        self.error = {"code": error.code, "phase": error.phase, "detail": error.detail}

    def __exit__(self, kind, exc, tb) -> bool:
        if exc is not None:
            self.status = {
                "CancelledError": "cancelled",
                "KeyboardInterrupt": "cancelled",
                "TimeoutError": "timeout",
                "SessionRetiredError": "rejected",
            }.get(type(exc).__name__, "failed")
            self.error = exception_fields(exc)
            self.error["phase"] = self.name
        try:
            self.observation.emit(
                "phase_finished",
                phase=self.name,
                span_id=self.id,
                parent_span_id=self.parent,
                attributes=self.attributes,
                inclusive=True,
                duration_s=time.perf_counter() - self.started,
                status=self.status,
                error=self.error,
            )
        finally:
            _span.reset(self.token)
        return False


def current_observation() -> Observation | None:
    return _active.get()


def current_phase() -> Span | None:
    return _span.get()


def observe_phase(name: str, *, failure: type | None = None, states: bool = False) -> Callable:
    """Instrument a phase at its existing owner, including returned Failure values."""

    def decorate(fn):
        @functools.wraps(fn)
        async def run(*args, **kwargs):
            observation = current_observation()
            if observation is None and states:
                ref = next(
                    (
                        state.extra_fields["rollout_observation"]
                        for state in args[1]
                        if "rollout_observation" in state.extra_fields
                    ),
                    None,
                )
                observation = Observation.from_dict(ref) if ref else None
            if observation is None:
                return await fn(*args, **kwargs)
            with observation.phase(name) as span:
                result = await fn(*args, **kwargs)
                if failure is not None and isinstance(result, failure):
                    span.fail(result)
                return result

        return run

    return decorate


class TrialObservation:
    """Record one parent terminal; own no Trial resources or admission policy.

    Existing attempt_* facts remain distinct from execution-side trial_* events.
    """

    def __init__(self, observation: Observation):
        self.observation = observation
        self.result: dict[str, Any] | None = None
        self.sample: dict[str, Any] = {}

    def __enter__(self) -> TrialObservation:
        self.started = time.perf_counter()
        self.active_token = _active.set(self.observation)
        self.attempt_token = _attempt.set(self)
        try:
            self.observation.emit("attempt_started")
        except BaseException:
            _attempt.reset(self.attempt_token)
            _active.reset(self.active_token)
            raise
        return self

    def __exit__(self, kind, exc, tb) -> bool:
        if self.result is None:
            status = "unknown"
            if exc is not None:
                name = type(exc).__name__
                status = {
                    "CancelledError": "cancelled",
                    "KeyboardInterrupt": "cancelled",
                    "TimeoutError": "timeout",
                    "NodeDiedError": "node_lost",
                    "WorkerCrashedError": "worker_lost",
                }.get(name, "failed")
            self.result = {"status": status, "error": exception_fields(exc) if exc is not None else None}
        try:
            self.observation.emit(
                "attempt_finished", **self.result, **self.sample, duration_s=time.perf_counter() - self.started
            )
        finally:
            _attempt.reset(self.attempt_token)
            _active.reset(self.active_token)
        return False


def current_trial_observation() -> TrialObservation | None:
    return _attempt.get()


def record_admission_decision(states, *, stage: str, accepted: bool, reason: str, **attributes: Any) -> None:
    """Persist one decision per SID, before states or segments can be discarded."""
    by_session = {}
    for state in states:
        ref = state.extra_fields.get("rollout_observation")
        if ref is not None and state.session_id is not None:
            by_session.setdefault(str(state.session_id), (ref, []))[1].append(state)
    for ref, parts in by_session.values():
        versions = [value for part in parts for value in (part.response_model_steps or [])]
        if versions:
            # Expiry clears response fields. Keep only small correlation
            # metadata in extra_fields, independently of training tensors.
            ref["trace"] = {"model_version_min": min(versions), "model_version_max": max(versions)}
        Observation.from_dict(ref).emit(
            "admission_decided",
            stage=stage,
            accepted=accepted,
            reason=reason,
            segments=len(parts),
            model_version_min=ref.get("trace", {}).get("model_version_min"),
            model_version_max=ref.get("trace", {}).get("model_version_max"),
            **attributes,
        )
