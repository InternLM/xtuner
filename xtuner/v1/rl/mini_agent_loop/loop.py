"""Trial orchestration and training admission for sandbox Agents."""

from __future__ import annotations

import asyncio
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from logging import Logger
from pathlib import Path
from typing import Any, Literal, TypedDict, cast
from uuid import uuid4

from mini_agent import Failure, ModelSettings, SequenceLimits
from pydantic import Field

from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status, discard_rollout_state, get_group_status
from xtuner.v1.rl.agent_loop.agent_loop import AgentLoop, AgentLoopConfig, maybe_filter_invalid_sample
from xtuner.v1.rl.judger import Judger
from xtuner.v1.rl.mini_agent_loop.attempt import (
    AttemptCtx,
    AttemptOutcome,
    AttemptRunnerConfig,
    Budgets,
    SerializedTaskInput,
    TaskInput,
)
from xtuner.v1.rl.mini_agent_loop.observation import execution_result, observe_attempt
from xtuner.v1.rl.observability import admission, current_observation, observed_phase
from xtuner.v1.rl.rollout.controller import RolloutControllerProxy
from xtuner.v1.rl.rollout.trace_store import get_store, release_and_discard_rollout_groups
from xtuner.v1.rl.utils import await_owned_operation

from .execution import execute_attempt


class TraceData(TypedDict):
    input_ids: list[int]
    labels: list[int]
    logprobs: list[float]
    prompt_ids: list[int]
    response_ids: list[int]
    response_model_steps: list[int]
    request_ids: list[str]
    routed_experts: Any
    finish_reason: Literal["stop", "length"]


class SandboxAgentLoopConfig(AgentLoopConfig):
    """在既有 AgentLoopConfig 上增补声明式 runner_cfg 与会话预算字段（不再强绑沙箱/Harness 私有配置）。"""

    requires_rollout_proxy: bool = True
    supports_expired_rerollout: Literal[False] = False  # A settled Attempt permanently retires its SID.
    require_turn_provenance: Literal[True] = True  # Always strict; advertises the existing Trainer capability.
    enable_last_assistant_rollback: bool = False  # 保留既有默认；mini-swe 正式配方显式开启。
    dispatch_mode: Literal["local", "ray_task"] = "local"  # 保持公共默认；正式实验配方显式选 ray_task。
    trial_cpus: float = Field(default=1, gt=0)  # 模型 placement group 之外的 CPU 额度。
    runner_cfg: AttemptRunnerConfig
    model_name: str
    model_url: str
    model_api_key_file: str | None = None
    model_template: dict[str, str | int | float | bool | None] = {}
    work_dir: Path
    limits: SequenceLimits
    budgets: Budgets = Budgets()
    max_concurrent_samples: int = Field(default=64, gt=0)
    min_valid_attempts: int = Field(default=2, ge=2)
    require_reward_variation: bool = True
    observability: bool = True
    rate_limit_backoff_s: float = Field(default=5.0, gt=0)

    def build_local(
        self,
        rollout_controller: RolloutControllerProxy | None = None,
        judger: Judger | None = None,
        logger: Logger | None = None,
    ) -> SandboxAgentLoop:
        return SandboxAgentLoop(self, rollout_controller, judger, logger)


class SandboxAgentLoop(AgentLoop):
    """继承既有 AgentLoop，统一接管并发控制、Attempt 总超时、模型会话结算与真实轨迹组装。"""

    def __init__(
        self,
        config: SandboxAgentLoopConfig,
        rollout_ctl: RolloutControllerProxy | None,
        judger: Judger | None = None,
        logger: Logger | None = None,
    ) -> None:
        super().__init__(
            rollout_ctl,
            config.sample_params,
            config.hf_checkpoint,
            judger,
            logger,
            enable_batch_judge=config.enable_batch_judge,
        )
        self.config: SandboxAgentLoopConfig = config
        self._semaphore: asyncio.Semaphore = asyncio.Semaphore(config.max_concurrent_samples)
        self.trace_store = get_store()
        # 此处只保存声明式配置；每次 Trial 在实际执行进程的事件循环内构建 Runner/client。

    @observe_attempt
    async def generate_sample(
        self,
        rollout_state: RolloutState,
        *,
        enable_partial_rollout: bool = False,
    ) -> RolloutState:
        async with self._semaphore:
            raw_task: SerializedTaskInput = cast(SerializedTaskInput, rollout_state.extra_fields["task"])
            task: TaskInput = TaskInput.from_dict(raw_task)
            if rollout_state.session_id is None:
                rollout_state.session_id = uuid4().int
            sid: str = str(rollout_state.session_id)

            params: SampleParams = self.sample_params.model_copy(deep=True)
            if params.sampling_seed is not None:
                params.sampling_seed += rollout_state.rollout_id
            rollout_state.sample_params = params

            sampling_cfg: dict = params.model_dump()
            ctx = AttemptCtx(
                session_id=sid,
                output_dir=self.config.work_dir / "attempts" / sid,
                budgets=self.config.budgets,
                model=ModelSettings(
                    url=self.config.model_url,
                    session_id=sid,
                    name=self.config.model_name,
                    sampling=sampling_cfg,
                    sequence_limits=self.config.limits,
                    template=dict(self.config.model_template),
                    api_key_file=self.config.model_api_key_file,
                ),
                rollout_ctl=self.rollout_ctl,
            )
            ctx.output_dir.mkdir(parents=True, exist_ok=True)

            outcome: AttemptOutcome | Failure | None = None
            fatal_err: BaseException | None = None
            segments: list[RolloutState] = []
            try:
                outcome = await execute_attempt(
                    self.config.runner_cfg,
                    task,
                    ctx,
                    dispatch_mode=self.config.dispatch_mode,
                    trial_cpus=self.config.trial_cpus,
                )
                # Preserve execution and score before a trace/pack rejection can
                # turn the returned training sample into a Failure.
                execution_result(outcome)
                if isinstance(outcome, AttemptOutcome):
                    exported: list[TraceData] | Failure = await self._export_trace(sid, outcome.observed_request_ids)
                    if isinstance(exported, Failure):
                        outcome = exported
                    else:
                        ready = materialize_training_segments(
                            rollout_state, outcome, exported, pack=self.config.limits.pack
                        )
                        if isinstance(ready, Failure):
                            outcome = ready
                        else:
                            segments = ready
            except BaseException as exc:
                fatal_err = exc
            finally:
                # Construct RolloutStates first so they own shared R3 refs before
                # the first await that can release the Store's last reference.
                await await_owned_operation(self.trace_store.release_sessions.remote([sid]))

            if fatal_err is not None or isinstance(outcome, Failure):
                for part in segments:
                    discard_rollout_state(part)
                if fatal_err is not None:
                    raise fatal_err
                assert isinstance(outcome, Failure)
                apply_attempt_failure(rollout_state, outcome)
                if outcome.code == "RESOURCE_RATE_LIMITED":
                    # The original Trial and all owned resources are already
                    # settled. Retain this sample's concurrency slot during the
                    # cooldown so immediate replenishment cannot flood create.
                    observation = current_observation()
                    with observation.phase("dispatch/rate_limit_backoff") if observation else nullcontext():
                        await asyncio.sleep(self.config.rate_limit_backoff_s)
                return rollout_state

            first: RolloutState = segments[0]
            first.extra_fields["agent_segments"] = segments[1:]
            admission(segments, stage="trace", accepted=True, reason="accepted")
            return first

    async def _export_trace(self, sid: str, request_ids: list[str] | None) -> list[TraceData] | Failure:
        observation = current_observation()
        with observation.phase("trace/export") if observation else nullcontext() as span:
            exported = await self.trace_store.export_session.remote(
                sid, request_ids, enable_last_assistant_rollback=self.config.enable_last_assistant_rollback
            )
            if isinstance(exported, Failure) and span is not None:
                span.fail(exported)
        if observation and not isinstance(exported, Failure):
            versions = [version for part in exported for version in part["response_model_steps"]]
            observation.emit(
                "trace_exported",
                observed_request_ids=request_ids,
                request_ids=list(dict.fromkeys(rid for part in exported for rid in part["request_ids"])),
                segments=len(exported),
                trace_input_tokens=sum(len(part["input_ids"]) for part in exported),
                supervised_tokens=sum(sum(label != -100 for label in part["labels"]) for part in exported),
                model_version_min=min(versions) if versions else None,
                model_version_max=max(versions) if versions else None,
            )
        return exported

    async def generate_group(
        self,
        rollout_state: list[RolloutState],
        *,
        enable_partial_rollout: bool = False,
    ) -> list[RolloutState]:
        tasks: list[asyncio.Task[list[RolloutState]]] = []
        owned: list[RolloutState] = []
        handed_off: bool = False

        async def _run_one(state: RolloutState) -> list[RolloutState]:
            ready = await self.generate_sample(state, enable_partial_rollout=enable_partial_rollout)
            parts: list[RolloutState] = [ready, *ready.extra_fields.pop("agent_segments", [])]
            owned.extend(parts)
            if self.is_valid_sample_fn is None:
                for idx, part in enumerate(parts):
                    if part.status == Status.COMPLETED and part.train_meta.supervised_tokens > 0:
                        parts[idx] = await self._teacher_scorer.on_sample_ready(part)
            return parts

        try:
            async with asyncio.TaskGroup() as group:
                for state in rollout_state:
                    tasks.append(group.create_task(_run_one(state)))
            samples: list[RolloutState] = [part for t in tasks for part in t.result()]
            samples = await self._filter_trainable_attempts(samples, check_group=False)
            if self.judger is not None and self.enable_batch_judge and get_group_status(samples) == Status.COMPLETED:
                samples = await self.run_judger(samples)
            samples = maybe_filter_invalid_sample(samples, self.is_valid_sample_fn, self.logger)
            samples = await self._teacher_scorer.on_group_ready(samples)
            samples = await self._filter_trainable_attempts(samples, check_group=True)
            handed_off = True
            return samples
        finally:
            if not handed_off:
                await await_owned_operation(release_and_discard_rollout_groups([rollout_state, owned]))

    @observed_phase("admission/group", states=True)
    async def _filter_trainable_attempts(
        self, samples: list[RolloutState], *, check_group: bool = True
    ) -> list[RolloutState]:
        decision = assess_attempt_admission(
            samples,
            check_group=check_group,
            min_valid_attempts=self.config.min_valid_attempts,
            require_reward_variation=self.config.require_reward_variation,
        )
        return await apply_admission_decision(samples, decision, check_group=check_group)


def materialize_training_segments(
    source: RolloutState,
    outcome: AttemptOutcome,
    exported: list[TraceData],
    *,
    pack: int,
) -> list[RolloutState] | Failure:
    """Transfer real routing refs to samples before the Store can release its last ref."""
    if any(len(item["input_ids"]) > pack for item in exported):
        return Failure("SEQUENCE_LIMIT", "trace", f"trace exceeds pack={pack}")
    source.reward = {"score": outcome.score}
    source.extra_fields["agent_session_id"] = source.session_id
    source.extra_fields["agent_terminal"] = outcome.terminal
    segments = [
        _trace_to_state(source, item, idx, len(exported), attempt_terminal=outcome.terminal)
        for idx, item in enumerate(exported)
    ]
    return segments


def apply_attempt_failure(state: RolloutState, failure: Failure) -> None:
    """A Failure has no score; retain its cause separately from legal zero rewards."""
    state.status = Status.FAILED
    state.reward = None
    state.error_msg = f"{failure.code}/{failure.phase}: {failure.detail}"
    state.extra_fields["agent_failure"] = asdict(failure)
    admission([state], stage="trace", accepted=False, reason=failure.code)


@dataclass
class _AttemptAdmission:
    by_session: dict[int, list[RolloutState]]
    valid_sids: set[int]
    reject_reason: str | None


def assess_attempt_admission(
    samples: list[RolloutState],
    *,
    check_group: bool,
    min_valid_attempts: int,
    require_reward_variation: bool,
) -> _AttemptAdmission:
    """Count independent SIDs, never TITO leaves, for validity and reward variation."""
    by_session: dict[int, list[RolloutState]] = {}
    for s in samples:
        assert s.session_id is not None
        by_session.setdefault(s.session_id, []).append(s)

    valid_sids: set[int] = {
        sid
        for sid, parts in by_session.items()
        if all(p.status == Status.COMPLETED for p in parts) and any(p.train_meta.supervised_tokens > 0 for p in parts)
    }
    # Admission and its observation must use the same rejection decision.
    reject_reason: str | None = None
    if not valid_sids:
        reject_reason = "no_trainable_attempt"
    elif check_group:
        if len(valid_sids) < min_valid_attempts:
            reject_reason = "too_few_attempts"
        elif require_reward_variation:
            if len({by_session[sid][0].reward["score"] for sid in valid_sids}) < 2:
                reject_reason = "same_reward"
    return _AttemptAdmission(by_session, valid_sids, reject_reason)


async def apply_admission_decision(
    samples: list[RolloutState], decision: _AttemptAdmission, *, check_group: bool
) -> list[RolloutState]:
    """Use the same decision for observations, placeholders and route-ref release.

    The first pass drops untrainable Attempts before scoring; the second checks
    the resulting group. Rejected Attempts retain their real terminal causes,
    and released Store-owned routing refs are disconnected before discard.
    """
    by_session, valid_sids, reject_reason = decision.by_session, decision.valid_sids, decision.reject_reason
    for sid, parts in by_session.items():
        if sid not in valid_sids:
            reason = parts[0].extra_fields.get("agent_failure", {}).get("code")
            reason = reason or (
                "no_supervised_tokens" if all(p.status == Status.COMPLETED for p in parts) else parts[0].status.value
            )
        elif reject_reason is not None:
            reason = reject_reason
        else:
            reason = "accepted"
        accepted = reason == "accepted"
        # A failed member is removed before the final group check. Persist
        # its own cause here so the retained group cannot hide that Attempt.
        admission(parts, stage="group" if check_group or not accepted else "sample", accepted=accepted, reason=reason)
    if reject_reason is not None:
        status: Status = Status.FAILED if all(s.status == Status.FAILED for s in samples) else Status.FILTERED
        placeholders: list[RolloutState] = [
            RolloutState(
                message=parts[0].message,
                group_id=parts[0].group_id,
                rollout_id=parts[0].rollout_id,
                session_id=sid,
                task_name=parts[0].task_name,
                status=status,
                error_msg=parts[0].error_msg,
                reward=parts[0].reward,
                extra_fields={k: v for k, v in parts[0].extra_fields.items() if k != "agent_segments"},
            )
            for sid, parts in by_session.items()
        ]
        await await_owned_operation(release_and_discard_rollout_groups([samples]))
        return placeholders

    dropped: list[RolloutState] = [s for s in samples if s.session_id not in valid_sids]
    await await_owned_operation(release_and_discard_rollout_groups([dropped]))
    kept: list[RolloutState] = []
    for sid, parts in by_session.items():
        if sid not in valid_sids:
            continue
        for part in parts:
            if part.train_meta.supervised_tokens > 0:
                kept.append(part)
            else:
                discard_rollout_state(part)
    return kept


_OVERLONG_ATTEMPT_TERMINALS: frozenset[str] = frozenset(
    {
        "ContextLimit",
    }
)


def _trace_to_state(
    source: RolloutState,
    data: TraceData,
    index: int,
    count: int,
    *,
    attempt_terminal: str,
) -> RolloutState:
    state: RolloutState = source.model_copy(deep=False)
    state.extra_fields = dict(source.extra_fields)
    state.status = Status.COMPLETED
    # 轨迹触及上下文上限或叶分支末轮被 LMDeploy 以 length 截断时保留 "length"，确保 OverlongRLOO 真实生效。
    is_overlong: bool = attempt_terminal in _OVERLONG_ATTEMPT_TERMINALS or data["finish_reason"] == "length"
    state.finish_reason = "length" if is_overlong else "stop"
    state.prompt_ids = data["prompt_ids"]
    state.response_ids = data["response_ids"]
    state.response_model_steps = data["response_model_steps"]
    state.routed_experts = data["routed_experts"]
    state.routed_experts_shared = True
    state.extra_fields.update(
        agent_trace_segment_index=index,
        agent_trace_segment_count=count,
        request_ids=data["request_ids"],
    )
    state.set_training_fields(input_ids=data["input_ids"], labels=data["labels"], logprobs=data["logprobs"])
    return state
