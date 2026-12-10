"""Attempt results and per-SID training admission."""

from __future__ import annotations

import contextvars
import time
from collections.abc import Iterable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Literal

from . import otel
from .events import Observation, Span, exception_fields


if TYPE_CHECKING:
    from xtuner.v1.data_proto.rl_data import RolloutState


_attempt: contextvars.ContextVar[TrialObservation | None] = contextvars.ContextVar("rollout_attempt", default=None)


class AdmissionJournal:
    """Deduplicate admission decisions for one ``generate_group`` lifecycle.

    The journal lives only for the duration of a group and is intentionally not stored on ``RolloutState``:
    ``extra_fields`` is persisted and may be deep-copied by downstream hooks, which would either leak runtime
    bookkeeping into the rollout payload or silently split the deduplication state.
    """

    def __init__(self) -> None:
        self._decisions: dict[tuple[str, str], tuple[bool, str]] = {}

    def decide(self, session_id: str, stage: str, accepted: bool, reason: str) -> bool:
        """Return whether this ``(SID, stage)`` decision still needs to be
        emitted.

        Args:
            session_id (str): Session identifier shared by every segment of an Attempt.
            stage (str): Admission stage name.
            accepted (bool): Whether the stage accepted the Attempt.
            reason (str): Human-readable decision reason.

        Returns:
            bool: ``True`` for the first decision of a key, ``False`` for an identical replay.
        """
        key = (session_id, stage)
        decision = (accepted, reason)
        previous = self._decisions.get(key)
        if previous is None:
            self._decisions[key] = decision
            return True
        if previous != decision:
            raise ValueError(
                f"conflicting admission decisions for session {session_id} at stage {stage}: {previous} != {decision}"
            )
        return False


_admission_journal: contextvars.ContextVar[AdmissionJournal | None] = contextvars.ContextVar(
    "rollout_admission_journal", default=None
)


@contextmanager
def admission_journal() -> Iterator[AdmissionJournal]:
    """Scope admission deduplication to one ``generate_group`` call."""
    journal = AdmissionJournal()
    token = _admission_journal.set(journal)
    try:
        yield journal
    finally:
        _admission_journal.reset(token)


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
    """Persist at most one decision per (SID, stage) within the active journal.

    The admission pipeline evaluates a SID more than once (trace conversion, retention passes and the group policy).
    Deduplication is scoped to the current ``generate_group`` lifecycle and never written into
    ``RolloutState.extra_fields``, so deep-copied states still share the same decision journal. A repeated decision
    must match the first ``(accepted, reason)`` exactly; a conflicting replay raises ``ValueError`` instead of
    being silently ignored.
    """
    journal = _admission_journal.get()
    by_session: dict[str, tuple[dict[str, Any], list[RolloutState]]] = {}
    for state in states:
        ref = state.extra_fields.get("rollout_observation")
        if ref is not None and state.session_id is not None:
            by_session.setdefault(str(state.session_id), (ref, []))[1].append(state)
    for session_id, (ref, parts) in by_session.items():
        if journal is not None and not journal.decide(session_id, stage, accepted, reason):
            continue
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
