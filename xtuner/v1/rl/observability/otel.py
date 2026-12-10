"""Project selected rollout observations through the common OTel API."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import time
from collections.abc import Mapping
from contextlib import contextmanager
from types import TracebackType
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote_plus

from xtuner.v1.rl import trace


if TYPE_CHECKING:
    from .events import Span


_PHASES = {
    "trial/attempt",
    "dispatch/total",
    "trial/run",
    "sandbox/acquire",
    "service/ready",
    "workspace/prepare",
    "agent/run",
    "tools/stop",
    "model/settle",
    "verification/run",
    "sandbox/cleanup",
    "trace/export",
    "model/request",
    "model/gate_wait",
    "admission/sample",
    "admission/group",
    "admission/producer",
}
_IDENTITY = {
    "run_id": "xtuner.run_id",
    "session_id": "xtuner.session_id",
    "group_id": "xtuner.group_id",
    "rollout_id": "xtuner.rollout_id",
    "task_name": "xtuner.task_name",
    "producer_step": "xtuner.producer_future_step",
}
_ATTRIBUTES = {
    "execution_status": "xtuner.execution_status",
    "sample_status": "xtuner.sample_status",
    "score": "reward.score",
    "agent_terminal": "agent.terminal",
    "request_id": "model.request_id",
    "model_version": "model.version",
    "backend_ended": "model.backend_ended",
    "trace_committed": "model.trace_committed",
    "input_tokens": "prompt.tokens",
    "generated_tokens": "completion.tokens",
    "http_status": "http.status_code",
    "gate_wait_s": "model.gate_wait_s",
}
_EVENT_FIELDS = {
    "admission_decided": ("stage", "accepted", "reason", "segments", "model_version_min", "model_version_max"),
    "trace_exported": (
        "segments",
        "trace_input_tokens",
        "supervised_tokens",
        "model_version_min",
        "model_version_max",
    ),
}
_active_identity: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "rollout_otel_identity", default=None
)
_next_warning = 0.0


def _warn(operation: str, error: Exception) -> None:
    global _next_warning
    now = time.monotonic()
    if now >= _next_warning:
        _next_warning = now + 60
        logging.getLogger(__name__).warning("Rollout OTel %s failed (%s)", operation, type(error).__name__)


def enabled() -> bool:
    try:
        return trace.is_rollout_trace_enabled()
    except Exception as error:
        _warn("initialization", error)
        return False


def selected(name: str) -> bool:
    return name in _PHASES and enabled()


def current_carrier() -> dict[str, str]:
    if not enabled():
        return {}
    try:
        return filter_carrier(trace.inject_trace_context())
    except Exception as error:
        _warn("context injection", error)
        return {}


def filter_carrier(headers: Mapping[str, str]) -> dict[str, str]:
    try:
        from mini_agent.protocol import allowed_w3c_headers

        return allowed_w3c_headers(headers)
    except Exception as error:
        _warn("context filtering", error)
        return {}


def accepts_event(event: str, identity: Mapping[str, Any]) -> bool:
    # An admission after the Attempt may still be journaled by SID.
    active = _active_identity.get()
    return event in _EVENT_FIELDS and active is not None and active == identity


def emit(event: str, data: Mapping[str, Any]) -> None:
    try:
        trace.trace_event(
            event, {key: data[key] for key in _EVENT_FIELDS[event] if type(data.get(key)) in (str, bool, int, float)}
        )
    except Exception as error:
        _warn("event export", error)


def _project(data: Mapping[str, Any], keys: Mapping[str, str]) -> dict[str, Any]:
    return {target: data[key] for key, target in keys.items() if type(data.get(key)) in (str, bool, int, float)}


@contextmanager
def phase(span: Span, *, parent_carrier: Mapping[str, str] | None):
    identity = span.observation.identity
    try:
        if parent_carrier and "baggage" in parent_carrier:
            # HTTP callers can provide baggage too. Only known rollout phases can appear in the exported path.
            parent_carrier = dict(parent_carrier)
            baggage = parent_carrier.pop("baggage")
            try:
                path = json.loads(unquote_plus(baggage.partition("=")[2]))
            except (ValueError, RecursionError):
                path = None
            if isinstance(path, list) and all(isinstance(name, str) and name in _PHASES for name in path):
                parent_carrier["baggage"] = baggage

        attributes = {"xtuner.stage": span.name, **_project(identity, _IDENTITY)}
        attributes.update(_project(span.attributes, _ATTRIBUTES))
        if span.id is not None:
            attributes["xtuner.observation_span_id"] = span.id
        scope = trace.trace_span(
            span.name, attributes=attributes, parent_carrier=parent_carrier, exception_mode="type_only"
        )
        scope.__enter__()
    except Exception as error:
        _warn("span start", error)
        yield
        return

    token = _active_identity.set(identity)
    exc_info: tuple[type[BaseException], BaseException, TracebackType] | tuple[None, None, None] = (None, None, None)
    try:
        yield
    except BaseException:
        exc_info = sys.exc_info()
        raise
    finally:
        try:
            attributes = {"xtuner.status": span.status, **_project(span.attributes, _ATTRIBUTES)}
            if span.error is not None:
                attributes["error.code"] = span.error["code"]
            trace.set_trace_attributes(attributes)
        except Exception as error:
            _warn("span attributes", error)
        finally:
            try:
                scope.__exit__(*exc_info)
            except Exception as error:
                _warn("span end", error)
            finally:
                _active_identity.reset(token)
