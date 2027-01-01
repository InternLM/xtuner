"""Bounded whole-trial retries and single-flight reads of a settled trace."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Literal
from uuid import NAMESPACE_OID, uuid4, uuid5

from mini_agent import Failure
from pydantic import BaseModel, ConfigDict, Field
from ray.exceptions import ObjectLostError

from xtuner.v1.rl.observability import Observation, current_observation
from xtuner.v1.rl.utils.async_utils import finish_owned
from xtuner.v1.utils import XTUNER_DETERMINISTIC


class TrialRetryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    mode: Literal["observe", "enforce"]
    max_trial_retries: int = Field(default=3, ge=0, strict=True)
    max_collection_retries: int = Field(default=2, ge=0, strict=True)
    collection_timeout_s: float = Field(default=1800, gt=0)
    wait_window_s: float = Field(default=120, gt=0)
    total_timeout_s: float = Field(gt=0)
    backoff_s: float = Field(default=1, ge=0)
    grader_outputs: tuple[str, ...] = ()


@dataclass(frozen=True)
class SettledFailure(Failure):
    """Produced only by the sandbox owner after all releases are confirmed."""

    grader_output: str | None = None

    def eligible(self, policy: TrialRetryConfig) -> bool:
        if self.grader_output is not None:
            return self.code == "RESULT_MISSING" and self.grader_output in policy.grader_outputs
        return (self.code, self.phase) in {
            ("RESOURCE_RATE_LIMITED", "create"),
            ("SANDBOX_NOT_READY", "create"),
            ("SANDBOX_TERMINATED", "monitor"),
            ("SANDBOX_IO", "http"),
            ("AGENT_TIMEOUT", "prepare"),
            ("JOB_TIMEOUT", "verifier"),
        }


async def run_attempts(source, execute, policy: TrialRetryConfig, *, cooldown: float):
    """Never mutate a previously executed attempt or retain its model data."""
    deadline = time.monotonic() + policy.total_timeout_s
    failures = []
    for index in range(policy.max_trial_retries + 1):
        state = source.clone_for_attempt(
            group_id=source.group_id,
            rollout_id=source.rollout_id,
            session_id=source.session_id
            if not index
            else (uuid5(NAMESPACE_OID, f"{source.session_id}/{index}").int if XTUNER_DETERMINISTIC else uuid4().int),
        )
        state.extra_fields["attempt_index"] = index
        parts = await execute(state)
        first = parts[0]
        failure = first.extra_fields.get("agent_failure", {})
        eligible = first.extra_fields.pop("trial_retryable", False)
        ref = first.extra_fields.get("rollout_observation")
        obs = Observation.from_dict(ref) if ref else None
        if not failure:
            break
        code = failure["code"]
        failures.append(
            dict(
                attempt_index=index,
                session_id=str(state.session_id),
                code=code,
                phase=failure["phase"],
                eligible=eligible,
            )
        )
        # 429 已在原 gate 内冷却，只等待退避的剩余部分。
        delay = min(30.0, policy.backoff_s * 2 ** min(index, 10))
        if code == "RESOURCE_RATE_LIMITED":
            delay = max(0.0, delay - cooldown)
        reason = (
            "not_retryable"
            if not eligible
            else "observe"
            if policy.mode == "observe"
            else "exhausted"
            if index >= policy.max_trial_retries
            else "deadline"
            if time.monotonic() + delay >= deadline
            else "retry"
        )
        if obs:
            obs.emit("retry_decided", scope="trial", code=code, eligible=eligible, reason=reason)
        if reason != "retry":
            first.extra_fields["trial_resolution"] = reason
            break
        if obs:
            obs.emit("retry_scheduled", scope="trial", code=code, delay_s=delay)
        await asyncio.sleep(delay)
        if time.monotonic() >= deadline:
            first.extra_fields["trial_resolution"] = "deadline"
            break
    if failures:
        for part in parts:
            part.extra_fields["trial_failures"] = failures
    return parts


async def collect_trace(submit, policy: TrialRetryConfig):
    """Only a completed lost return object may trigger another read."""
    obs = current_observation()
    deadline = time.monotonic() + policy.collection_timeout_s
    for index in range(policy.max_collection_retries + 1):
        if obs:
            obs.emit("collection_started", collect_index=index)
        started = time.monotonic()
        status = "interrupted"
        try:
            pending = asyncio.ensure_future(submit(index))
            try:
                while not pending.done():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        # 超时不释放仍在使用的会话，等待原只读请求退出。
                        outcome, cancel = await finish_owned(pending)
                        if cancel is not None:
                            raise cancel
                        if isinstance(outcome, BaseException):
                            raise outcome
                        status = "deadline"
                        return Failure("COLLECTION_DEADLINE", "trace", "trace read deadline exceeded")
                    await asyncio.wait({pending}, timeout=min(remaining, policy.wait_window_s))
                    if not pending.done() and obs:
                        obs.emit("collection_wait", collect_index=index)
            except asyncio.CancelledError as cancel:
                outcome, _ = await finish_owned(pending)
                if isinstance(outcome, Exception):
                    raise BaseExceptionGroup("trace read and cancellation", [cancel, outcome]) from None
                raise
            try:
                value = pending.result()
            except ObjectLostError:
                status = "return_lost"
                delay = min(30.0, policy.backoff_s * 2 ** min(index, 10))
                if obs:
                    obs.emit("retry_decided", scope="collection", collect_index=index, code=status)
                if index >= policy.max_collection_retries or time.monotonic() + delay >= deadline:
                    raise
                if obs:
                    obs.emit("retry_scheduled", scope="collection", collect_index=index, code=status, delay_s=delay)
            else:
                status = "rejected" if isinstance(value, Failure) else "completed"
                return value
        finally:
            if obs:
                obs.emit(
                    "collection_finished", collect_index=index, status=status, duration_s=time.monotonic() - started
                )
        await asyncio.sleep(delay)
        if time.monotonic() >= deadline:
            return Failure("COLLECTION_DEADLINE", "trace", "collection backoff exhausted")
