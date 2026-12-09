"""Sandbox HTTP accounting: bounded route labels, headers only, no bodies or secrets."""

from __future__ import annotations

import contextvars
import functools
import re
import time
from collections import Counter
from urllib.parse import urlsplit
from uuid import uuid4

from .events import current_observation, current_phase


_scope: contextvars.ContextVar[SandboxHttpScope | None] = contextvars.ContextVar("sandbox_http_scope", default=None)


class SandboxHttpScope:
    def __init__(self, observation):
        self.observation = observation
        self.pending = {}
        self.operations = {}

    def __enter__(self):
        self.token = _scope.set(self)
        return self

    def record(self, metadata, status, elapsed):
        target = self.operations.setdefault(
            metadata["operation"],
            {
                "status_counts": Counter(),
                "response_headers_count": 0,
                "response_headers_total_s": 0.0,
                "response_headers_max_s": 0.0,
            },
        )
        target["status_counts"][str(status) if status is not None else "no_response"] += 1
        if elapsed is not None:
            target["response_headers_count"] += 1
            target["response_headers_total_s"] += elapsed
            target["response_headers_max_s"] = max(target["response_headers_max_s"], elapsed)

    def __exit__(self, kind, exc, tb):
        for metadata in self.pending.values():
            self.record(metadata, None, None)
        self.observation.emit("sandbox_http_summary", operations=self.operations)
        _scope.reset(self.token)
        return False


async def _on_request(request):
    observation = current_observation()
    if observation is None or observation.directory is None:
        return
    path = urlsplit(str(request.url)).path
    sandbox = re.search(r"/v1/sandboxes/([^/]+)", path)
    command = re.search(r"/command/(?:status/)?([^/]+)(?:/(?:logs|interrupt))?$", path)
    path = re.sub(r"(/v1/sandboxes)/[^/]+", r"\1/{sandbox_id}", path)
    path = re.sub(r"(/command/status)/[^/]+", r"\1/{command_id}", path)
    path = re.sub(r"/command/[^/]+/(logs|interrupt)", r"/command/{command_id}/\1", path)
    phase = current_phase()
    scope = _scope.get()
    metadata = {
        "operation": request.method + " " + path,
        "started": time.perf_counter(),
        "phase": phase.name if phase else None,
        "span_id": phase.id if phase else None,
        "sandbox_id": sandbox.group(1) if sandbox else None,
        "native_command_id": command.group(1) if command else None,
        "local_request_id": uuid4().hex,
        "observation": observation,
        "scope": scope,
    }
    request.extensions["xtuner_sandbox_observation"] = metadata
    if scope:
        scope.pending[metadata["local_request_id"]] = metadata


async def _on_response(response):
    metadata = response.request.extensions.pop("xtuner_sandbox_observation", None)
    if metadata is None:
        return
    elapsed = time.perf_counter() - metadata["started"]
    scope = metadata["scope"]
    if scope:
        scope.pending.pop(metadata["local_request_id"])
        scope.record(metadata, response.status_code, elapsed)
    if response.status_code >= 400:
        metadata["observation"].emit(
            "sandbox_http_response",
            operation=metadata["operation"],
            status=response.status_code,
            phase=metadata["phase"],
            span_id=metadata["span_id"],
            sandbox_id=metadata["sandbox_id"],
            native_command_id=metadata["native_command_id"],
            local_request_id=metadata["local_request_id"],
            request_id=response.headers.get("x-request-id"),
            retry_after=response.headers.get("retry-after"),
            response_headers_s=elapsed,
        )


HTTP_EVENT_HOOKS = {"request": [_on_request], "response": [_on_response]}


def observe_sandbox_http(fn):
    @functools.wraps(fn)
    async def run(*args, **kwargs):
        observation = current_observation()
        if observation is None or observation.directory is None:
            return await fn(*args, **kwargs)
        with SandboxHttpScope(observation):
            return await fn(*args, **kwargs)

    return run


def record_command_status(sandbox_id, command_id, kind, status):
    observation = current_observation()
    if observation is None or observation.directory is None:
        return
    phase = current_phase()
    fields = {
        key: value if value is None or isinstance(value, (str, int, bool)) else type(value).__name__
        for key, value in status.items()
        if key
        in {"running", "exit_code", "status", "state", "pid", "started_at", "finished_at", "exitCode", "returnCode"}
    }
    observation.emit(
        "sandbox_command_status",
        kind=kind,
        sandbox_id=sandbox_id,
        native_command_id=command_id,
        phase=phase.name if phase else None,
        response_keys=sorted(status),
        observed_fields=fields,
    )
