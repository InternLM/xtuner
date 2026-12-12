"""Process-local journals and serializable correlation context; no Ray
dependency."""

from __future__ import annotations

import atexit
import contextvars
import functools
import json
import logging
import os
import socket
import sys
import threading
import time
from builtins import BaseExceptionGroup
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, Literal
from uuid import uuid4

from . import otel


_files: dict[tuple[str, int], Any] = {}
_write_errors: set[str] = set()
_write_lock = threading.Lock()
_writer_id = uuid4().hex[:12]
_active: contextvars.ContextVar[Observation | None] = contextvars.ContextVar("rollout_observation", default=None)
_span: contextvars.ContextVar[Span | None] = contextvars.ContextVar("rollout_span", default=None)
_parent_carrier: contextvars.ContextVar[Mapping[str, str] | None] = contextvars.ContextVar(
    "rollout_parent_carrier", default=None
)


def _close_journals() -> None:
    with _write_lock:
        for stream in _files.values():
            stream.close()
        _files.clear()


atexit.register(_close_journals)


def exception_fields(exc: BaseException) -> dict[str, Any]:
    name = type(exc).__name__
    try:
        detail = str(exc)
    except Exception:
        detail = name
    if isinstance(exc, BaseExceptionGroup):
        return {
            "type": name,
            "code": "EXCEPTION_GROUP",
            "phase": "attempt",
            "detail": detail,
            "causes": [exception_fields(item) for item in exc.exceptions],
        }
    code = "MODEL_UNSETTLED" if detail.startswith("MODEL_UNSETTLED") else name
    return {"type": name, "code": code, "phase": "attempt", "detail": detail}


@dataclass(frozen=True)
class Observation:
    directory: Path | None
    identity: dict[str, Any]
    role: str = "parent"

    def to_dict(self) -> dict[str, Any]:
        directory = str(self.directory) if self.directory is not None else None
        return {"directory": directory, "identity": self.identity, "role": self.role}

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Observation:
        directory = value["directory"]
        return cls(Path(directory) if directory is not None else None, value["identity"], value.get("role", "parent"))

    @contextmanager
    def activate(
        self, *, role: str | None = None, parent_carrier: Mapping[str, str] | None = None, **identity: Any
    ) -> Iterator[Observation]:
        current = (
            replace(self, identity={**self.identity, **identity}, role=role or self.role) if role or identity else self
        )
        token = _active.set(current)
        carrier_token = _parent_carrier.set(parent_carrier)
        try:
            yield current
        finally:
            _parent_carrier.reset(carrier_token)
            _active.reset(token)

    def emit(self, event: str, **data: Any) -> None:
        if self.directory is not None:
            self._write(event, data, self.directory)
        if otel.accepts_event(event, self.identity):
            otel.emit(event, data)

    def _write(self, event: str, data: dict[str, Any], directory: Path) -> None:
        record = {
            "schema_version": 1,
            "event": event,
            "event_id": uuid4().hex,
            "time": time.time(),
            **self.identity,
            "producer": {"role": self.role, "host": socket.gethostname(), "pid": os.getpid()},
            "data": data,
        }
        key = (str(directory), os.getpid())
        try:
            line = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
            with _write_lock:
                if key not in _files:
                    directory.mkdir(parents=True, exist_ok=True)
                    path = directory / f"events.{socket.gethostname()}.{os.getpid()}.{_writer_id}.jsonl"
                    _files[key] = path.open("a", encoding="utf-8", buffering=1)
                # Each process has a separate file. Line buffering persists records
                # without depending on Ray's deduplicated terminal output.
                _files[key].write(line)
        except (TypeError, ValueError, OSError) as exc:
            should_warn = False
            with _write_lock:
                if key[0] not in _write_errors:
                    _write_errors.add(key[0])
                    should_warn = True
            if should_warn:
                logging.getLogger(__name__).warning(
                    "Rollout observation journal failed (%s): %s", type(exc).__name__, directory
                )

    def phase(self, name: str, **attributes: Any) -> Span:
        return Span(self, name, attributes)


class Span:
    def __init__(self, observation: Observation, name: str, attributes: dict[str, Any], *, journal: bool = True):
        self.observation, self.name, self.attributes = observation, name, attributes
        self.id = uuid4().hex if journal and observation.directory is not None else None
        self.error: dict[str, Any] | None = None
        self.status = "completed"

    def __enter__(self) -> Span:
        self.started = time.perf_counter()
        self.otel_scope = None
        if otel.selected(self.name):
            parent_carrier = _parent_carrier.get() if _active.get() is self.observation else None
            if parent_carrier is not None:
                # The first selected phase restores the remote parent; nested phases inherit the current span.
                _parent_carrier.set(None)
            self.otel_scope = otel.phase(self, parent_carrier=parent_carrier)
            self.otel_scope.__enter__()
        self.token = None
        if self.id is None:
            return self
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
            self._close(*sys.exc_info())
            raise
        return self

    def fail(self, error: Any, *, status: str = "failed") -> None:
        self.status = "timeout" if error.code.endswith("TIMEOUT") else status
        self.error = {"code": error.code, "phase": error.phase, "detail": error.detail}

    def __exit__(self, kind, exc, tb) -> Literal[False]:
        try:
            if exc is not None:
                self.status = {
                    "CancelledError": "cancelled",
                    "KeyboardInterrupt": "cancelled",
                    "TimeoutError": "timeout",
                    "SessionRetiredError": "rejected",
                }.get(type(exc).__name__, "failed")
                self.error = exception_fields(exc)
                self.error["phase"] = self.name
            if self.id is not None:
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
            self._close(kind, exc, tb)
        return False

    def _close(self, kind, exc, tb) -> None:
        try:
            if self.otel_scope is not None:
                self.otel_scope.__exit__(kind, exc, tb)
        finally:
            if self.token is not None:
                _span.reset(self.token)


def current_observation() -> Observation | None:
    return _active.get()


def current_phase() -> Span | None:
    return _span.get()


def observe_phase(name: str, *, failure: type | None = None) -> Callable:
    """Instrument a phase at its existing owner, including returned Failure
    values."""

    def decorate(fn):
        @functools.wraps(fn)
        async def run(*args, **kwargs):
            observation = current_observation()
            if observation is None:
                return await fn(*args, **kwargs)
            with observation.phase(name) as span:
                result = await fn(*args, **kwargs)
                if failure is not None and isinstance(result, failure):
                    span.fail(result)
                return result

        return run

    return decorate
