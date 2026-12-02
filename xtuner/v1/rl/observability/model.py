"""Model request accounting observes the gate's evidence without changing it."""

from __future__ import annotations

import contextvars
import time
from typing import Any

from .events import Observation, exception_fields


_request: contextvars.ContextVar[ModelRequest | None] = contextvars.ContextVar("observed_model_request", default=None)


class ModelRequest:
    def __init__(self, observation: Observation | None):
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
        self.token = _request.set(self)
        self.wait = self.observation.phase("model/gate_wait") if self.observation else None
        if self.wait:
            self.wait.__enter__()
        return self

    def admitted(self, request_id: str, version: int) -> None:
        self.data.update(request_id=request_id, model_version=version)
        if self.wait:
            self.wait.attributes.update(request_id=request_id, model_version=version)
            self.wait.__exit__(None, None, None)
            self.wait = None

    def __exit__(self, kind, exc, tb) -> bool:
        if self.wait:
            self.wait.__exit__(kind, exc, tb)
        status = "completed" if self.data["trace_committed"] else "failed"
        if exc is not None:
            status = {"CancelledError": "cancelled", "SessionRetiredError": "rejected"}.get(
                type(exc).__name__, "failed"
            )
            self.data["error"] = {
                **exception_fields(exc),
                "phase": "model/gate_wait" if self.data["request_id"] is None else "model/request",
            }
        if self.observation:
            self.observation.emit(
                "model_request", status=status, duration_s=time.perf_counter() - self.started, **self.data
            )
        _request.reset(self.token)
        return False


def current_model_request() -> ModelRequest | None:
    return _request.get()
