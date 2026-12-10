"""Model request accounting observes the gate's evidence without changing
it."""

from __future__ import annotations

import contextvars
import time
from contextlib import ExitStack
from typing import Any, Literal

from . import otel
from .events import Observation, Span, exception_fields


_request: contextvars.ContextVar[ModelRequest | None] = contextvars.ContextVar("observed_model_request", default=None)


class ModelRequest:
    def __init__(self, observation: Observation):
        self.observation = observation
        self.data: dict[str, Any] = {
            "request_id": None,
            "model_version": None,
            "backend_ended": None,
            "trace_committed": False,
            "input_tokens": None,
            "generated_tokens": None,
            "http_status": None,
            "error": None,
        }

    def __enter__(self) -> ModelRequest:
        self.started = time.perf_counter()
        with ExitStack() as scope:
            scope.callback(_request.reset, _request.set(self))
            # The journal already records the full request as a single model_request.
            self.span = (
                scope.enter_context(Span(self.observation, "model/request", {}, journal=False))
                if otel.enabled()
                else None
            )
            self.wait: Span | None = self.observation.phase("model/gate_wait")
            self.wait.__enter__()
            self.scope = scope.pop_all()
        return self

    def admitted(self, request_id: str, version: int) -> None:
        self.data.update(request_id=request_id, model_version=version)
        self._end_wait()

    def _end_wait(self, kind=None, exc=None, tb=None) -> None:
        wait, self.wait = self.wait, None
        if wait is not None:
            if self.data["request_id"] is not None:
                wait.attributes.update(request_id=self.data["request_id"], model_version=self.data["model_version"])
            if self.span is not None:
                self.span.attributes["gate_wait_s"] = time.perf_counter() - wait.started
            wait.__exit__(kind, exc, tb)

    def __exit__(self, kind, exc, tb) -> Literal[False]:
        try:
            self._end_wait(kind, exc, tb)
            status = "completed" if self.data["trace_committed"] else "failed"
            if exc is not None:
                status = {"CancelledError": "cancelled", "SessionRetiredError": "rejected"}.get(
                    type(exc).__name__, "failed"
                )
                self.data["error"] = {
                    **exception_fields(exc),
                    "phase": "model/gate_wait" if self.data["request_id"] is None else "model/request",
                }
            if self.span is not None:
                self.span.status = status
                self.span.error = self.data["error"]
                self.span.attributes.update(self.data)
            self.observation.emit(
                "model_request", status=status, duration_s=time.perf_counter() - self.started, **self.data
            )
        finally:
            self.scope.__exit__(kind, exc, tb)
        return False


def current_model_request() -> ModelRequest | None:
    return _request.get()
