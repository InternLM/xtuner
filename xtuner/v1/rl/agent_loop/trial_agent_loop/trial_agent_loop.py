"""Trial orchestration and training admission for sandbox Agents."""

from __future__ import annotations

import asyncio
import json
from builtins import BaseExceptionGroup, ExceptionGroup
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from logging import Logger
from math import isfinite
from pathlib import Path
from typing import Any, Literal, NotRequired, TypeAlias, TypedDict, cast

import torch
from mini_agent import Failure, ModelSettings, SequenceLimits
from mini_agent.protocol import SamplingParams
from pydantic import Field, model_validator

from xtuner.v1.data_proto.rl_data import (
    RolloutState,
    SampleParams,
    Status,
    TrainMeta,
    discard_rollout_state,
    get_group_status,
)
from xtuner.v1.rl.agent_loop.agent_loop import (
    AgentLoopConfig,
    BaseAgentLoop,
    GLMToolProtocolMode,
    ToolProtocolRewardGate,
    apply_glm_tool_protocol,
    maybe_filter_invalid_sample,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.observation import observe_trial
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    Budgets,
    SerializedTaskInput,
    TaskInput,
    TrialConfig,
    TrialContext,
    TrialResult,
    TrialTerminal,
    resolve_task_budgets,
)
from xtuner.v1.rl.judger import Judger, RemoteJudger
from xtuner.v1.rl.observability import (
    Observation,
    current_observation,
    otel,
    record_admission_decision,
    record_execution_result,
)
from xtuner.v1.rl.rollout.controller import RolloutControllerProxy
from xtuner.v1.rl.rollout.trace_store import TraceExportStats, get_store, release_and_discard_rollout_groups
from xtuner.v1.rl.tool_protocol import (
    GLMToolDetector,
    ToolProtocolDetector,
    ToolTurn,
    build_tool_protocol_detector,
)
from xtuner.v1.rl.utils import await_owned_operation
from xtuner.v1.rl.utils.async_utils import finish_owned

from .error_handling import record_production_exception
from .multimodal import attach_trace_multimodal_inputs
from .protocol_segments import apply_trajectory_format_gate, plan_session_protocol_segments  # noqa: F401
from .trial.execution import execute_trial


class TraceData(TypedDict):
    tool_turns: NotRequired[list[ToolTurn]]
    image_data: NotRequired[list[str]]
    image_data_in_response: NotRequired[bool]
    protocol_malformed_turns: NotRequired[int]
    protocol_path_malformed_turns: NotRequired[int]
    protocol_audited_turns: NotRequired[int]
    protocol_violations: NotRequired[dict[str, int]]
    protocol_think_proto_tag_turns: NotRequired[int]
    protocol_empty_param_turns: NotRequired[int]
    protocol_truncated_heredoc_turns: NotRequired[int]
    session_audited_turns: NotRequired[int]
    session_malformed_turns: NotRequired[int]
    session_protocol_violations: NotRequired[dict[str, int]]
    session_think_proto_tag_turns: NotRequired[int]
    session_empty_param_turns: NotRequired[int]
    session_truncated_heredoc_turns: NotRequired[int]
    proto_token_class: NotRequired[list[int] | None]
    any_turn_truncated: NotRequired[bool]
    truncated_turn_count: NotRequired[int]
    input_ids: list[int]
    labels: list[int]
    logprobs: list[float]
    prompt_ids: list[int]
    response_ids: list[int]
    response_model_steps: list[int]
    request_ids: list[str]
    routed_experts: Any
    finish_reason: Literal["stop", "length"]


RolloutTerminal: TypeAlias = TrialTerminal | Literal["OutputTokenLimit", "SandboxOOM"]


@dataclass(frozen=True)
class _Recovery:
    failure: Failure
    terminal: RolloutTerminal
    score: float
    stage: str
    reason: str
    reward_source: str | None = None


@dataclass
class _TraceSession:
    # Release retains this fact even if export's observation or error handling raises.
    confirmed_sid: bool = False
    stats: TraceExportStats | None = None
    recovery: _Recovery | None = None


class TrialAgentLoopConfig(AgentLoopConfig[list[RolloutState]]):
    """在既有 AgentLoopConfig 上增补声明式 trial_cfg 与会话预算字段（不再强绑沙箱/Harness 私有配置）。"""

    requires_rollout_proxy: bool = True
    mode: Literal["train", "eval"] = "train"
    save_eval_trajectory: bool = False
    fail_fast: bool = False
    train_on_timeout: bool = False
    train_on_output_limit: bool = False
    train_on_sandbox_oom: bool = False
    glm_tool_protocol_mode: GLMToolProtocolMode = "off"
    timeout_reward: float = Field(default=0.0, allow_inf_nan=False)
    supports_expired_rerollout: Literal[False] = False  # A settled Attempt permanently retires its SID.
    require_turn_provenance: Literal[True] = True  # Always strict; advertises the existing Trainer capability.
    enable_last_assistant_rollback: bool = False  # 保留既有默认；mini-swe 正式配方显式开启。
    mask_truncated_turns: bool = True  # 默认将 finish_reason=="length" 的单轮标签掩码为 -100；依赖截断叶施加惩罚的场景（如 OverlongRLOO）可显式传 False。
    mask_truncated_turns_skip_malformed: bool = False
    tool_protocol_family: Literal["none", "glm", "qwen3_5"] = "none"
    tool_protocol_reward_gate: ToolProtocolRewardGate = "off"
    tool_protocol_malformed_reward: float = Field(default=0.0, allow_inf_nan=False)
    tool_protocol_gate_include_rolled_back: bool = True
    dispatch_mode: Literal["local", "ray_task"] = "local"  # 保持公共默认；正式实验配方显式选 ray_task。
    trial_cpus: float = Field(default=1, gt=0)  # 模型 placement group 之外的 CPU 额度。
    trial_cfg: TrialConfig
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
    media_dtype: torch.dtype | None = torch.bfloat16

    @model_validator(mode="after")
    def validate_single_admission_owner(self):
        # 多个actor会各建一个闸门，局部计数不能合成同一作业的并发上限。
        if (
            self.cpu_resources is not None
            and self.cpu_resources.num_workers > 1
            and self.trial_cfg.build_admission_gate(self.max_concurrent_samples) is not None
        ):
            raise ValueError("Adaptive sandbox admission requires a single AgentLoop instance")
        return self

    def build_local(
        self,
        rollout_controller: RolloutControllerProxy | None = None,
        judger: Judger | None = None,
        logger: Logger | None = None,
    ) -> TrialAgentLoop:
        return TrialAgentLoop(self, rollout_controller, judger, logger)


class TrialAgentLoop(BaseAgentLoop[list[RolloutState]]):
    """返回一次 Attempt 的全部分段，接管并发、总超时、会话结算及真实轨迹组装。"""

    tool_protocol_detector: ToolProtocolDetector | None = None

    def __init__(
        self,
        config: TrialAgentLoopConfig,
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
        self.config: TrialAgentLoopConfig = config
        self.tool_detector = (
            GLMToolDetector(self.tokenizer)
            if config.glm_tool_protocol_mode != "off" and config.mode == "train"
            else None
        )
        self.tool_protocol_detector = (
            build_tool_protocol_detector(config.tool_protocol_family, self.tokenizer)
            if config.tool_protocol_family == "qwen3_5" and config.mode == "train"
            else None
        )
        self._semaphore: asyncio.Semaphore = asyncio.Semaphore(config.max_concurrent_samples)
        self._admission = config.trial_cfg.build_admission_gate(config.max_concurrent_samples)
        if self._admission is not None:
            self._admission.logger = self.logger
            self._admission.context["run_id"] = config.model_name
        self.trace_store = get_store()
        # 准入闸门只留在宿主；Trial配置仍为声明式，执行端自行构建Runner/client。

    @observe_trial
    async def generate_sample(
        self,
        rollout_state: RolloutState,
        *,
        enable_partial_rollout: bool = False,
    ) -> list[RolloutState]:
        if rollout_state.session_id is None:
            raise ValueError("TrialAgentLoop requires session_id")
        gate = self._admission
        async with gate.acquire() if gate is not None else self._semaphore:
            raw_task: SerializedTaskInput = cast(SerializedTaskInput, rollout_state.extra_fields["task"])
            task: TaskInput = TaskInput.from_dict(raw_task)
            sid: str = str(rollout_state.session_id)

            params: SampleParams = self.sample_params.model_copy(deep=True)
            if params.sampling_seed is not None:
                params.sampling_seed += cast(int, rollout_state.rollout_id)
            rollout_state.sample_params = params

            sampling_cfg = cast(SamplingParams, params.model_dump())
            ctx = TrialContext(
                task=task,
                session_id=sid,
                output_dir=self.config.work_dir / "attempts" / sid,
                budgets=resolve_task_budgets(self.config.budgets, task.data),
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
                fail_fast=self.config.fail_fast,
                judger=RemoteJudger(self.judger.actor, self.judger.get_judger_name())
                if isinstance(self.judger, RemoteJudger) and not self.enable_batch_judge
                else None,
            )
            ctx.output_dir.mkdir(parents=True, exist_ok=True)

            execution_outcome: TrialResult | Failure | None = None
            training_result: list[RolloutState] | Failure = []
            trace_session = _TraceSession()
            try:
                try:
                    execution_outcome = await execute_trial(
                        self.config.trial_cfg,
                        ctx,
                        dispatch_mode=self.config.dispatch_mode,
                        trial_cpus=self.config.trial_cpus,
                    )
                    # Execution owns model settlement (including route retirement).
                    # Record its original score before training conversion can fail.
                    record_execution_result(execution_outcome)
                    if self.config.mode == "eval" and self.config.save_eval_trajectory:
                        # 原始结果已记录。等诊断导出结束再释放会话，取消仍由外层处理。
                        await await_owned_operation(
                            self._save_eval_trajectory(rollout_state, execution_outcome, ctx, trace_session)
                        )
                    exported = await self._export_trace_session(execution_outcome, ctx, trace_session)
                    if isinstance(exported, list) and any(item.get("image_data") for item in exported):
                        build_task: asyncio.Future[Any] = asyncio.create_task(
                            asyncio.to_thread(
                                self._build_rollout_states,
                                rollout_state,
                                execution_outcome,
                                ctx,
                                exported,
                                trace_session,
                            )
                        )
                        outcome, deferred_cancel = await finish_owned(build_task)
                        if isinstance(outcome, BaseException):
                            if deferred_cancel is not None:
                                raise BaseExceptionGroup(
                                    "training settlement failed during cancellation",
                                    [deferred_cancel, outcome],
                                )
                            raise outcome
                        training_result = outcome
                        if deferred_cancel is not None:
                            raise deferred_cancel
                    else:
                        training_result = self._build_rollout_states(
                            rollout_state, execution_outcome, ctx, exported, trace_session
                        )
                finally:
                    # A completed list owns its R3 refs before this first release
                    # await; conversion still owns any list it has not returned.
                    await self._release_trace_session(
                        ctx,
                        expect_session=trace_session.confirmed_sid,
                        discard=execution_outcome is None
                        or (isinstance(execution_outcome, Failure) and execution_outcome.code == "MODEL_UNSETTLED"),
                    )

                if gate is not None and isinstance(execution_outcome, TrialResult):
                    gate.on_success()
                if isinstance(training_result, Failure):
                    apply_trial_failure(rollout_state, training_result)
                    if self.config.mode == "train":
                        record_admission_decision(
                            [rollout_state], stage="trace", accepted=False, reason=training_result.code
                        )
                    if training_result.code == "RESOURCE_RATE_LIMITED":
                        if gate is not None:
                            gate.on_rate_limited()
                        # Trial and Store are settled; keep the original slot
                        # during cooldown to avoid flooding resource creation.
                        observation = current_observation()
                        with observation.phase("dispatch/rate_limit_backoff") if observation else nullcontext():
                            await asyncio.sleep(self.config.rate_limit_backoff_s)
                    return [rollout_state]

                assert training_result, "successful Attempt must export at least one training segment"
                if self.config.mode == "train":
                    if (recovery := trace_session.recovery) is not None:
                        record_admission_decision(
                            training_result,
                            stage=recovery.stage,
                            accepted=True,
                            reason=recovery.reason,
                            training_score=recovery.score,
                            execution_failure=asdict(recovery.failure),
                        )
                    record_admission_decision(training_result, stage="trace", accepted=True, reason="accepted")
                return training_result
            except BaseException:
                # Until return, this layer owns the complete list, including when
                # Store release or admission raises, or cancellation is deferred.
                if isinstance(training_result, list):
                    try:
                        _discard_training_segments(training_result)
                    except _TrainingSegmentCleanupError as exc:
                        record_production_exception(
                            exc, phase="trace/discard", ctx=ctx, isolation={"local_segments": "unconfirmed"}
                        )
                        raise
                raise

    async def _save_eval_trajectory(
        self,
        state: RolloutState,
        result: TrialResult | Failure,
        ctx: TrialContext,
        session: _TraceSession,
    ) -> None:
        """Persist diagnostic segments without admitting them for training."""
        try:
            exported: list[TraceData] | Failure
            if isinstance(result, Failure) and result.code == "MODEL_UNSETTLED":
                # 模型尚未结算，仍在写入的片段不能视为完整轨迹。
                exported = result
            else:
                request_ids = result.observed_request_ids if isinstance(result, TrialResult) else None
                exported = await self.trace_store.export_session.remote(
                    ctx.session_id,
                    request_ids,
                    enable_last_assistant_rollback=self.config.enable_last_assistant_rollback,
                    mask_truncated_turns=self.config.mask_truncated_turns,
                )
                session.confirmed_sid = isinstance(exported, list)
            if isinstance(exported, Failure):
                self.logger.warning("No eval trajectory for sid=%s (%s)", ctx.session_id, exported.code)
            await asyncio.to_thread(self._write_eval_trajectory, state, result, ctx, exported)
        except Exception as exc:
            # 仅诊断产物失败，不能覆盖原始成绩或改变已有的释放责任。
            self.logger.warning("Eval trajectory not saved for sid=%s (%s)", ctx.session_id, type(exc).__name__)

    def _write_eval_trajectory(
        self,
        state: RolloutState,
        result: TrialResult | Failure,
        ctx: TrialContext,
        exported: list[TraceData] | Failure,
    ) -> None:
        payload = {
            "task_id": ctx.task.key[1],
            "task_key": ctx.task.key,
            "group_id": state.group_id,
            "rollout_id": state.rollout_id,
            "session_id": ctx.session_id,
            "reward": result.score if isinstance(result, TrialResult) else None,
            "terminal": result.terminal if isinstance(result, TrialResult) else None,
            "failure": asdict(result) if isinstance(result, Failure) else None,
            "export_failure": asdict(exported) if isinstance(exported, Failure) else None,
            "segments": []
            if isinstance(exported, Failure)
            else [
                {
                    "input_ids": part["input_ids"],
                    "prompt_len": len(part["prompt_ids"]),
                    "response_ids": part["response_ids"],
                    "text": self.tokenizer.decode(part["input_ids"], skip_special_tokens=False),
                    "finish_reason": part["finish_reason"],
                    "request_ids": part["request_ids"],
                    "num_images": len(part.get("image_data", [])),
                }
                for part in exported
            ],
        }
        dst = ctx.output_dir / "trajectory.json"
        tmp = dst.with_suffix(".json.tmp")
        try:
            with tmp.open("x", encoding="utf-8") as stream:
                json.dump(payload, stream, ensure_ascii=False)
            tmp.replace(dst)
        finally:
            tmp.unlink(missing_ok=True)

    async def _export_trace_session(
        self,
        execution_outcome: TrialResult | Failure,
        ctx: TrialContext,
        session: _TraceSession,
    ) -> list[TraceData] | Failure | None:
        if self.config.mode == "eval":
            return None
        request_ids: list[str] | None
        if isinstance(execution_outcome, Failure):
            # 模型已结算，只有明确开启的失败码允许导出服务端已提交的轨迹。
            if execution_outcome.code == "AGENT_TIMEOUT" and self.config.train_on_timeout:
                session.recovery = _Recovery(
                    execution_outcome, "AgentTimeout", self.config.timeout_reward, "timeout", "agent_timeout_recovered"
                )
                if not isfinite(self.config.timeout_reward):
                    return Failure("INVALID_TIMEOUT_REWARD", "trace", "timeout_reward must be finite")
            elif execution_outcome.code == "HARNESS_MAX_OUTPUT_TOKENS" and self.config.train_on_output_limit:
                session.recovery = _Recovery(
                    execution_outcome,
                    "OutputTokenLimit",
                    0.0,
                    "budget",
                    "output_token_limit_zero",
                    reward_source="agent_budget_zero",
                )
            elif execution_outcome.code == "SANDBOX_OOM" and self.config.train_on_sandbox_oom:
                session.recovery = _Recovery(
                    execution_outcome,
                    "SandboxOOM",
                    0.0,
                    "sandbox_oom",
                    "sandbox_oom_zero",
                    reward_source="sandbox_oom_zero",
                )
            else:
                return None
            request_ids = None
        else:
            request_ids = execution_outcome.observed_request_ids
        observation = current_observation()
        exported: list[TraceData] | Failure
        try:
            with observation.phase("trace/export") if observation else nullcontext() as span:
                result = await self.trace_store.export_session.remote(
                    ctx.session_id,
                    request_ids,
                    enable_last_assistant_rollback=self.config.enable_last_assistant_rollback,
                    mask_truncated_turns=self.config.mask_truncated_turns,
                    mask_truncated_turns_skip_malformed=getattr(
                        self.config, "mask_truncated_turns_skip_malformed", False
                    ),
                    require_routed_experts=self.require_routed_experts,
                    return_stats=observation is not None,
                    **(
                        {"include_tool_turns": True}
                        if self.tool_detector is not None
                        or self.tool_protocol_detector is not None
                        or getattr(self.config, "tool_protocol_family", "none") == "qwen3_5"
                        else {}
                    ),
                )
                if isinstance(result, tuple):
                    exported, session.stats = result
                else:
                    exported = result
                # Record Store existence before any observation or conversion can fail.
                session.confirmed_sid = isinstance(exported, list)
                if isinstance(exported, Failure) and span is not None:
                    span.fail(exported)
            return exported
        except Exception as exc:
            record_production_exception(
                exc,
                phase="trace/export",
                ctx=ctx,
                request_ids=request_ids,
                isolation={"model_session": "settled", "local_segments": "none", "store_release": "pending"},
            )
            if ctx.fail_fast:
                raise
            return Failure("TRACE_EXPORT_EXCEPTION", "trace", str(exc))

    async def _release_trace_session(self, ctx: TrialContext, *, expect_session: bool, discard: bool = False) -> None:
        sid = ctx.session_id
        deferred = None
        try:
            release_ref = (
                self.trace_store.release_sessions.remote([sid], discard=True)
                if discard
                else self.trace_store.release_sessions.remote([sid])
            )
            released, deferred = await finish_owned(asyncio.ensure_future(release_ref))
            if isinstance(released, BaseException):
                raise released
            if expect_session and released != [sid]:
                raise RuntimeError(f"Trace Store did not acknowledge release of exported session {sid}")
        except Exception as exc:
            # A query for an absent SID cannot certify release: the Store
            # removes it from its index before releasing the backing data.
            record_production_exception(
                exc, phase="trace/release", ctx=ctx, isolation={"store_release": "unconfirmed"}
            )
            if deferred is not None:
                raise BaseExceptionGroup("trace release failed during cancellation", [deferred, exc]) from None
            raise
        if deferred is not None:
            raise deferred

    def _build_rollout_states(
        self,
        state: RolloutState,
        execution_outcome: TrialResult | Failure,
        ctx: TrialContext,
        exported: list[TraceData] | Failure | None,
        session: _TraceSession,
    ) -> list[RolloutState] | Failure:
        # Evaluation consumes execution truth, independently of training traces,
        # pack limits and failure recovery policy. Settlement and Store cleanup are shared.
        if self.config.mode == "eval":
            if isinstance(execution_outcome, Failure):
                return execution_outcome
            state.status = Status.COMPLETED
            state.reward = {"score": execution_outcome.score}
            state.finish_reason = _finish_reason_for(execution_outcome.terminal)
            state.extra_fields.update(agent_session_id=state.session_id, agent_terminal=execution_outcome.terminal)
            return [state]

        export_stats = session.stats
        recovery = session.recovery
        if isinstance(execution_outcome, Failure):
            if recovery is None:
                return execution_outcome
            score = recovery.score
            terminal = recovery.terminal
            request_ids = None  # Only server-committed requests; never invent client observations.
        else:
            score = execution_outcome.score
            terminal = execution_outcome.terminal
            request_ids = execution_outcome.observed_request_ids
        observation = current_observation()
        assert exported is not None, "training conversion requires the original Store export"
        parts: list[RolloutState] | Failure
        if isinstance(exported, Failure):
            parts = exported
        else:
            try:
                if observation:
                    supervised = sum(len(part["labels"]) - part["labels"].count(-100) for part in exported)
                    event_stats: dict[str, Any] = {"supervised_tokens": supervised}
                    if export_stats is not None and supervised == export_stats["supervised_tokens"]:
                        observed = export_stats["observed_generated_tokens"]
                        event_stats.update(
                            export_stats, supervision_retention_ratio=supervised / observed if observed else None
                        )
                    elif export_stats is not None:
                        # 标签不一致由原转换流程处理，观测不替代其错误和收尾。
                        self.logger.warning(
                            "Trace export stats mismatch for %s: Store supervised=%s, exported supervised=%s",
                            ctx.session_id,
                            export_stats["supervised_tokens"],
                            supervised,
                        )
                    versions = [version for part in exported for version in part["response_model_steps"]]
                    observation.emit(
                        "trace_exported",
                        observed_request_ids=request_ids,
                        request_ids=list(dict.fromkeys(rid for part in exported for rid in part["request_ids"])),
                        segments=len(exported),
                        trace_input_tokens=sum(len(part["input_ids"]) for part in exported),
                        model_version_min=min(versions) if versions else None,
                        model_version_max=max(versions) if versions else None,
                        **event_stats,
                    )
                parts = materialize_training_segments(
                    state,
                    exported,
                    score=score,
                    terminal=terminal,
                    pack=self.config.limits.pack,
                    recovery=recovery,
                    processor=self.processor,
                    tool_detector=self.tool_detector,
                    mask_glm_tool_errors=self.config.glm_tool_protocol_mode == "mask",
                    media_dtype=self.config.media_dtype,
                    tool_protocol_family=getattr(self.config, "tool_protocol_family", "none"),
                    tool_protocol_reward_gate=getattr(self.config, "tool_protocol_reward_gate", "off"),
                    tool_protocol_malformed_reward=getattr(self.config, "tool_protocol_malformed_reward", 0.0),
                    tool_protocol_gate_include_rolled_back=getattr(
                        self.config, "tool_protocol_gate_include_rolled_back", True
                    ),
                    tool_protocol_detector=self.tool_protocol_detector,
                    tokenizer=self.tokenizer,
                    session_audited_turns=export_stats.get("session_audited_turns") if export_stats else None,
                    session_think_proto_tag_turns=(
                        export_stats.get("session_think_proto_tag_turns") if export_stats else None
                    ),
                    session_empty_param_turns=export_stats.get("session_empty_param_turns") if export_stats else None,
                    session_truncated_heredoc_turns=(
                        export_stats.get("session_truncated_heredoc_turns") if export_stats else None
                    ),
                )
            except Exception as exc:
                settled = not isinstance(exc, _TrainingSegmentCleanupError)
                record_production_exception(
                    exc,
                    phase="trace/conversion",
                    ctx=ctx,
                    request_ids=request_ids,
                    exported=exported,
                    isolation={
                        "model_session": "settled",
                        "local_segments": "discarded" if settled else "unconfirmed",
                        "store_release": "pending",
                    },
                )
                if ctx.fail_fast or not settled:
                    raise
                parts = Failure("TRACE_CONVERSION_EXCEPTION", "trace", str(exc))
        if isinstance(parts, Failure) and recovery is not None:
            record_admission_decision(
                [state], stage=recovery.stage, accepted=False, reason=parts.code, detail=parts.detail
            )
            return recovery.failure
        return parts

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
            parts = await self.generate_sample(state, enable_partial_rollout=enable_partial_rollout)
            # Own every segment before Teacher can raise or be cancelled.
            owned.extend(parts)
            if self.config.mode == "eval":
                return parts
            for idx, part in enumerate(parts):
                if part.status != Status.COMPLETED:
                    continue
                assert part.train_meta is not None  # Completed segments own their training fields.
                if part.train_meta.supervised_tokens > 0:
                    parts[idx] = await self._teacher_scorer.on_sample_ready(part)
            return parts

        try:
            async with asyncio.TaskGroup() as group:
                for state in rollout_state:
                    tasks.append(group.create_task(_run_one(state)))
            samples: list[RolloutState] = [part for t in tasks for part in t.result()]
            if self.config.mode == "eval":
                handed_off = True
                return samples
            observation = None
            if rollout_state and (self.config.observability or otel.enabled()):
                directory = self.config.work_dir / "observability" if self.config.observability else None
                group = rollout_state[0]
                observation = Observation(
                    directory,
                    {"run_id": self.config.model_name, "group_id": group.group_id, "task_name": group.task_name},
                )
            with observation.phase("admission/sample") if observation else nullcontext():
                samples = await self._retain_trainable_trials(samples)
            if self.judger is not None and self.enable_batch_judge and get_group_status(samples) == Status.COMPLETED:
                samples = await self.run_judger(samples)
            samples = maybe_filter_invalid_sample(samples, self.is_valid_sample_fn, self.logger)
            samples = await self._teacher_scorer.on_group_ready(samples)
            # Postprocessing can fail or filter a previously trainable Attempt.
            with observation.phase("admission/sample") if observation else nullcontext():
                samples = await self._retain_trainable_trials(samples)
            with observation.phase("admission/group") if observation else nullcontext():
                samples = await self._filter_training_group(samples)
            handed_off = True
            return samples
        finally:
            if not handed_off:
                await await_owned_operation(release_and_discard_rollout_groups([rollout_state, owned]))

    async def _retain_trainable_trials(self, samples: list[RolloutState]) -> list[RolloutState]:
        """Keep complete SIDs with supervision; retain terminal placeholders
        when none survive."""
        by_session: dict[int, list[RolloutState]] = {}
        for sample in samples:
            assert sample.session_id is not None
            by_session.setdefault(sample.session_id, []).append(sample)

        kept: list[RolloutState] = []
        rejected: list[RolloutState] = []
        unsupervised: list[RolloutState] = []
        for parts in by_session.values():
            first = parts[0]
            if any(part.status != Status.COMPLETED for part in parts):
                record_admission_decision(
                    parts,
                    stage="group",
                    accepted=False,
                    reason=first.extra_fields.get("agent_failure", {}).get("code") or first.status.value,
                )
                rejected.extend(parts)
                continue
            # 完成训练转换的片段已经带有训练元数据。
            part_tokens = [(part, cast(TrainMeta, part.train_meta).supervised_tokens) for part in parts]
            if not any(tokens > 0 for _, tokens in part_tokens):
                record_admission_decision(parts, stage="group", accepted=False, reason="no_supervised_tokens")
                rejected.extend(parts)
                continue
            record_admission_decision(parts, stage="sample", accepted=True, reason="accepted")
            kept.extend(part for part, tokens in part_tokens if tokens > 0)
            unsupervised.extend(part for part, tokens in part_tokens if tokens == 0)

        if not kept:
            return await _discard_training_group(samples)
        await await_owned_operation(release_and_discard_rollout_groups([rejected]))
        # These leaves share their SID with surviving leaves: discard their
        # own refs without retiring the surviving Attempt's session.
        for part in unsupervised:
            discard_rollout_state(part)
        return kept

    async def _filter_training_group(self, samples: list[RolloutState]) -> list[RolloutState]:
        """Check group policy after member filtering and all score/state
        changes."""
        if get_group_status(samples) != Status.COMPLETED:
            return samples
        # A SID may have several TITO leaves; count it and its reward once.
        attempts: dict[int, RolloutState] = {}
        for sample in samples:
            assert sample.session_id is not None
            attempts.setdefault(sample.session_id, sample)
        if len(attempts) < self.config.min_valid_attempts:
            record_admission_decision(samples, stage="group", accepted=False, reason="too_few_attempts")
            return await _discard_training_group(samples)
        if (
            self.config.require_reward_variation
            and len({cast(dict[str, Any], part.reward)["score"] for part in attempts.values()}) < 2
        ):
            record_admission_decision(samples, stage="group", accepted=False, reason="same_reward")
            return await _discard_training_group(samples)
        record_admission_decision(samples, stage="group", accepted=True, reason="accepted")
        return samples


def _finish_reason_for(terminal: RolloutTerminal, *, trace_truncated: bool = False) -> str:
    """Map an Agent terminal to the rollout finish reason shared by train and
    eval."""
    if terminal == "FormatError":
        return "parse_error"
    if terminal == "AgentTimeout":
        return "timeout"
    if terminal in _OVERLONG_ATTEMPT_TERMINALS or trace_truncated:
        return "length"
    return "stop"


def materialize_training_segments(
    source: RolloutState,
    exported: list[TraceData],
    *,
    score: float,
    terminal: RolloutTerminal,
    pack: int,
    recovery: _Recovery | None = None,
    processor: Any = None,
    tool_detector: GLMToolDetector | None = None,
    mask_glm_tool_errors: bool = False,
    media_dtype: torch.dtype | None = torch.bfloat16,
    tool_protocol_family: Literal["none", "glm", "qwen3_5"] = "none",
    tool_protocol_reward_gate: ToolProtocolRewardGate = "off",
    tool_protocol_malformed_reward: float = 0.0,
    tool_protocol_gate_include_rolled_back: bool = True,
    tool_protocol_detector: ToolProtocolDetector | None = None,
    tokenizer: Any = None,
    session_audited_turns: int | None = None,
    session_think_proto_tag_turns: int | None = None,
    session_empty_param_turns: int | None = None,
    session_truncated_heredoc_turns: int | None = None,
) -> list[RolloutState] | Failure:
    """Transfer real routing refs to samples before the Store can release its
    last ref."""
    if mask_glm_tool_errors and not isinstance(tool_detector, GLMToolDetector):
        raise ValueError("mask_glm_tool_errors=True requires tool_detector")
    if not exported:
        return Failure("TRACE_INCOMPLETE", "trace", "no committed training segments")
    if any(len(item["input_ids"]) > pack for item in exported):
        return Failure("SEQUENCE_LIMIT", "trace", f"trace exceeds pack={pack}")

    protocol_plans = plan_session_protocol_segments(
        exported,
        score=score,
        tool_protocol_family=tool_protocol_family,
        tool_protocol_reward_gate=tool_protocol_reward_gate,
        tool_protocol_malformed_reward=tool_protocol_malformed_reward,
        tool_protocol_gate_include_rolled_back=tool_protocol_gate_include_rolled_back,
        tool_protocol_detector=tool_protocol_detector,
        tokenizer=tokenizer,
        session_audited_turns=session_audited_turns,
        session_think_proto_tag_turns=session_think_proto_tag_turns,
        session_empty_param_turns=session_empty_param_turns,
        session_truncated_heredoc_turns=session_truncated_heredoc_turns,
    )

    source.reward = {"score": protocol_plans[0].gated_reward if protocol_plans else score}
    source.extra_fields["agent_session_id"] = source.session_id
    source.extra_fields["agent_terminal"] = terminal
    segments: list[RolloutState] = []
    supervised_tokens = 0
    handed_off = False
    try:
        for index, (item, plan) in enumerate(zip(exported, protocol_plans)):
            part = source.model_copy(deep=False)
            part.mm_info = None
            part.mm_info_shared = False
            part.position_ids = None
            part.routed_experts = None
            part.routed_experts_shared = False
            part.proto_token_class = None
            part.proto_boundary_adv_scale = 1.0
            part.proto_is_clean_traj = True
            part.extra_fields = dict(source.extra_fields)
            # Register before attaching refs and validating fields: both the
            # current half-built part and previous parts belong to this scope.
            segments.append(part)
            part.routed_experts_shared = True
            part.routed_experts = item["routed_experts"]
            part.status = Status.COMPLETED
            # Preserve the terminal consumed by OverlongRLOO for every leaf.
            part.finish_reason = _finish_reason_for(terminal, trace_truncated=item["finish_reason"] == "length")
            part.prompt_ids = item["prompt_ids"]
            part.response_ids = item["response_ids"]
            part.response_model_steps = item["response_model_steps"]
            if len(item["response_model_steps"]) != len(item["response_ids"]):
                raise ValueError("Trace response_model_steps length does not match response_ids")
            part.extra_fields.update(
                agent_trace_segment_index=index,
                agent_trace_segment_count=len(exported),
                request_ids=item["request_ids"],
            )
            if recovery is not None:
                if recovery.reward_source is None:
                    part.extra_fields.update(agent_status="timeout", agent_timeout=asdict(recovery.failure))
                else:
                    part.extra_fields.update(
                        reward_source=recovery.reward_source,
                        verifier_present=False,
                        recovered_failure=asdict(recovery.failure),
                    )
            attach_trace_multimodal_inputs(part, item, processor, media_dtype=media_dtype)
            part.set_training_fields(input_ids=item["input_ids"], labels=item["labels"], logprobs=item["logprobs"])
            assert part.train_meta is not None
            part.reward = {"score": plan.gated_reward}
            part.proto_token_class = list(plan.proto_token_class) if plan.proto_token_class is not None else None
            part.proto_is_clean_traj = plan.proto_is_clean_traj
            if plan.tool_protocol_payload is not None:
                part.extra_fields["tool_protocol"] = plan.tool_protocol_payload
            # 在工具协议 mask 之前累计原始监督量，避免将全被工具 mask 清空的正常轨迹误判为 TRACE_INCOMPLETE。
            supervised_tokens += part.train_meta.supervised_tokens
            if isinstance(tool_detector, GLMToolDetector):
                apply_glm_tool_protocol(
                    part,
                    tool_turns=item["tool_turns"],
                    tool_detector=tool_detector,
                    mask_errors=mask_glm_tool_errors,
                )
        if recovery is not None and supervised_tokens == 0:
            return Failure("TRACE_INCOMPLETE", "trace", f"{recovery.stage} trace has no supervised tokens")
        handed_off = True
        return segments
    finally:
        if not handed_off:
            _discard_training_segments(segments)


class _TrainingSegmentCleanupError(ExceptionGroup):
    """An incomplete discard cannot be isolated as a malformed trace."""


def _discard_training_segments(segments: list[RolloutState]) -> None:
    errors: list[Exception] = []
    for part in segments:
        try:
            discard_rollout_state(part)
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise _TrainingSegmentCleanupError("Training segment discard failed", errors)


def apply_trial_failure(state: RolloutState, failure: Failure) -> None:
    """A Failure has no score; retain its cause separately from legal zero
    rewards."""
    state.status = Status.FAILED
    state.reward = None
    state.error_msg = f"{failure.code}/{failure.phase}: {failure.detail}"
    state.extra_fields["agent_failure"] = asdict(failure)


async def _discard_training_group(samples: list[RolloutState]) -> list[RolloutState]:
    """Preserve one terminal placeholder per SID before releasing all training
    refs."""
    status = Status.FAILED if all(sample.status == Status.FAILED for sample in samples) else Status.FILTERED
    placeholders: dict[int, RolloutState] = {}
    for sample in samples:
        sid = sample.session_id
        assert sid is not None
        if sid in placeholders:
            continue
        placeholders[sid] = RolloutState(
            message=sample.message,
            group_id=sample.group_id,
            rollout_id=sample.rollout_id,
            session_id=sid,
            task_name=sample.task_name,
            status=status,
            error_msg=sample.error_msg,
            reward=sample.reward,
            extra_fields=dict(sample.extra_fields),
        )
    await await_owned_operation(release_and_discard_rollout_groups([samples]))
    return list(placeholders.values())


_OVERLONG_ATTEMPT_TERMINALS: frozenset[str] = frozenset(
    {
        "ContextLimit",
        "MaxTurns",
        "OutputTokenLimit",
    }
)
