"""Decisions and diagnostics for failed sample production, independent of tracing."""

from __future__ import annotations

import logging
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field


if TYPE_CHECKING:
    from xtuner.v1.data_proto.rl_data import RolloutState
    from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TrialContext


logger = logging.getLogger(__name__)
PRODUCTION_GROUP_FIELD = "trial_production_group"
PRODUCER_MODEL_STEP_FIELD = "producer_model_step"


def record_production_exception(
    exc: Exception,
    *,
    phase: str,
    ctx: TrialContext,
    isolation: dict[str, Any],
    command_ids: dict[str, str | None] | None = None,
    request_ids: list[str] | None = None,
    exported: list | None = None,
) -> None:
    # Only emit known identifiers for reproduction. Prompts, task data, URLs and
    # credentials can contain private materials and are not part of this record.
    request_ids = list(request_ids or ())
    versions: set[int] = set()
    for part in exported if isinstance(exported, list) else ():
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("response_model_steps"), list):
            versions.update(step for step in part["response_model_steps"] if type(step) is int)
        if isinstance(part.get("request_ids"), list):
            request_ids.extend(rid for rid in part["request_ids"] if isinstance(rid, str))
    fields = {
        "sid": ctx.session_id,
        "phase": phase,
        "task": ctx.task.key,
        "model": ctx.model.name,
        "producer_model_step": ctx.producer_model_step,
        "response_model_steps": sorted(versions),
        "command_ids": command_ids or {},
        "request_ids": list(dict.fromkeys(request_ids)),
        "reproduction": {"sampling_seed": ctx.model.sampling.get("sampling_seed"), "output_dir": str(ctx.output_dir)},
        "isolation": isolation,
    }
    logger.error(
        "Rollout production exception %s",
        fields,
        extra={"production_exception": fields},
        exc_info=(type(exc), exc, exc.__traceback__),
    )


class NoProgressBudget(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    max_consecutive_discards: int = Field(default=128, gt=0)
    max_active_seconds: float = Field(default=12 * 3600, gt=0, allow_inf_nan=False)


@dataclass(frozen=True)
class ProductionFailure:
    sid: int | None
    phase: str
    code: str


@dataclass(frozen=True)
class ProductionGroup:
    attempts: int
    sid: int | None
    failures: list[ProductionFailure]

    @classmethod
    def from_samples(cls, samples: list[RolloutState]) -> ProductionGroup:
        # TITO siblings share a SID. Capture failures before group admission
        # removes rejected attempts, including across a Ray result boundary.
        attempts: dict[int | None, RolloutState] = {}
        for sample in samples:
            attempts.setdefault(sample.session_id, sample)
        failures = [
            ProductionFailure(sid, failure["phase"], failure["code"])
            for sid, sample in attempts.items()
            if (failure := sample.extra_fields.get("agent_failure"))
        ]
        return cls(len(attempts), samples[0].session_id if samples else None, failures)


class ProductionProgress:
    """Per-task ledger shared by the producer's consecutive scheduling windows."""

    def __init__(self, budget: NoProgressBudget) -> None:
        self.budget = budget
        self.attempts = 0
        self.failures_by_phase: Counter[str] = Counter()
        self.consecutive_discards = 0
        self.recent_failures: deque[ProductionFailure] = deque(maxlen=5)
        self.last_batch_at: float | None = None
        self._active_groups = 0
        self._active_since = 0.0
        self._active_seconds = 0.0

    def start_group(self) -> None:
        if not self._active_groups:
            self._active_since = time.monotonic()
        self._active_groups += 1

    def finish_group(self) -> None:
        self._active_groups -= 1
        if not self._active_groups:
            self._active_seconds += time.monotonic() - self._active_since

    def take_group(self, samples: list[RolloutState]) -> ProductionGroup:
        summary = None
        for sample in samples:
            summary = sample.extra_fields.pop(PRODUCTION_GROUP_FIELD, None) or summary
        return summary if summary is not None else ProductionGroup.from_samples(samples)

    def record_group(self, group: ProductionGroup, *, rejected: str | None = None) -> None:
        self.attempts += group.attempts
        self.failures_by_phase.update(failure.phase for failure in group.failures)
        if rejected is None:
            self.consecutive_discards = 0
        else:
            self.consecutive_discards += 1
            if not group.failures and group.attempts:
                self.failures_by_phase["producer"] += group.attempts
            self.recent_failures.extend(group.failures or [ProductionFailure(group.sid, "producer", rejected)])

    def can_refill(self, *, task_name: str, pending: int) -> bool:
        elapsed = self._active_seconds
        if self._active_groups:
            elapsed += time.monotonic() - self._active_since
        exhausted = self.consecutive_discards >= self.budget.max_consecutive_discards or (
            self.consecutive_discards > 0 and elapsed >= self.budget.max_active_seconds
        )
        if not exhausted:
            return True
        # Let the original groups settle and use any trainable results they
        # deliver before deciding whether the producer must stop.
        if pending:
            return False
        message = (
            f"ROLLOUT_NO_PROGRESS task={task_name} active_seconds={elapsed:.2f} "
            f"consecutive_discards={self.consecutive_discards} last_batch_at={self.last_batch_at} "
            f"failed_attempt_rates={self._failure_rates()} recent_failures={list(self.recent_failures)}"
        )
        logger.error(message)
        raise RuntimeError(message)

    def record_batch(self, task_name: str, *, batch_logger: logging.Logger) -> None:
        self.last_batch_at = time.time()
        batch_logger.info(
            f"Rollout production task={task_name} attempts={self.attempts} "
            f"failed_attempt_rates={self._failure_rates()} consecutive_discards={self.consecutive_discards} "
            f"last_batch_at={self.last_batch_at}"
        )
        self.consecutive_discards = 0
        self.recent_failures.clear()
        self._active_seconds = 0.0
        self._active_since = time.monotonic()

    def _failure_rates(self) -> dict[str, float]:
        return {phase: count / self.attempts for phase, count in self.failures_by_phase.items()}
