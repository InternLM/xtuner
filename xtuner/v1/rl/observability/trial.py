"""Attempt results and per-SID training admission."""

from __future__ import annotations

import contextvars
import time
from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Literal

from . import otel
from .events import Observation, Span, exception_fields


if TYPE_CHECKING:
    from xtuner.v1.data_proto.rl_data import RolloutState


_attempt: contextvars.ContextVar[TrialObservation | None] = contextvars.ContextVar("rollout_attempt", default=None)


class TrialObservation:
    """Record one terminal for the parent Attempt across execution and sample
    conversion."""

    def __init__(self, observation: Observation):
        self.observation = observation
        self.result: dict[str, Any] | None = None
        self.sample: dict[str, Any] = {}

    def __enter__(self) -> TrialObservation:
        self.started = time.perf_counter()
        with ExitStack() as scope:
            scope.enter_context(self.observation.activate(parent_carrier={}))
            scope.callback(_attempt.reset, _attempt.set(self))
            # attempt_started/finished already account for this interval in the journal.
            self.span = (
                scope.enter_context(Span(self.observation, "trial/attempt", {}, journal=False))
                if otel.enabled()
                else None
            )
            self.observation.emit("attempt_started")
            self.scope = scope.pop_all()
        return self

    def __exit__(self, kind, exc, tb) -> Literal[False]:
        try:
            if self.result is None:
                status = "unknown"
                if exc is not None:
                    status = {
                        "CancelledError": "cancelled",
                        "KeyboardInterrupt": "cancelled",
                        "TimeoutError": "timeout",
                        "NodeDiedError": "node_lost",
                        "WorkerCrashedError": "worker_lost",
                    }.get(type(exc).__name__, "failed")
                self.result = {"status": status, "error": exception_fields(exc) if exc is not None else None}
            if self.span is not None:
                self.span.status = self.result["status"]
                self.span.error = self.result.get("error")
                self.span.attributes.update(
                    execution_status=self.result["status"],
                    score=self.result.get("score"),
                    agent_terminal=self.result.get("agent_terminal"),
                    sample_status=self.sample.get("sample_status"),
                )
            self.observation.emit(
                "attempt_finished", **self.result, **self.sample, duration_s=time.perf_counter() - self.started
            )
        finally:
            self.scope.__exit__(kind, exc, tb)
        return False


def current_trial_observation() -> TrialObservation | None:
    return _attempt.get()


def record_execution_result(outcome) -> None:
    attempt = current_trial_observation()
    if attempt is None:
        return
    from mini_agent import Failure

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


def record_admission_decision(
    states: Iterable[RolloutState], *, stage: str, accepted: bool, reason: str, **attributes: Any
) -> None:
    """Persist at most one decision per (SID, stage) before states or segments
    can be discarded.

    The admission pipeline evaluates a SID more than once (trace conversion, two retention passes and the group
    policy). The observation reference is shared by every copy of the attempt, so recording the decided stages there
    keeps the journal exact without touching the training tensors.
    """
    by_session: dict[str, tuple[dict[str, Any], list[RolloutState]]] = {}
    for state in states:
        ref = state.extra_fields.get("rollout_observation")
        if ref is not None and state.session_id is not None:
            by_session.setdefault(str(state.session_id), (ref, []))[1].append(state)
    for ref, parts in by_session.values():
        decided_stages = ref.setdefault("admission_stages", [])
        if stage in decided_stages:
            continue
        decided_stages.append(stage)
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
