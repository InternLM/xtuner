from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Generic, Literal, TypeAlias, cast, overload

import numpy as np
import ray
import torch
from pydantic import BaseModel, ConfigDict
from ray.actor import ActorClass, ActorProxy
from ray.util.placement_group import PlacementGroup
from typing_extensions import TypeVar

from xtuner.v1.data_proto.rl_data import (
    RolloutState,
    SampleParams,
    Status,
    discard_rollout_state,
    get_group_status,
)
from xtuner.v1.rl.judger import Judger
from xtuner.v1.rl.repetition import ReasoningRepetitionConfig
from xtuner.v1.rl.rollout import RolloutController
from xtuner.v1.rl.rollout.constants import AGENT_LOOP_RAY_GENERATE_MAX_CONCURRENCY
from xtuner.v1.rl.rollout.trace_store import release_and_discard_rollout_groups
from xtuner.v1.rl.tool_protocol import GLMToolDetector, ToolTurn
from xtuner.v1.rl.trace import get_trace_env_vars
from xtuner.v1.rl.trace.rollout_api import (
    trace_rollout_endpoint,
)
from xtuner.v1.rl.utils import (
    JUDGER_PAUSE_JUDGE_TASK_TIMEOUT_S,
    CPUActorLauncher,
    CPUResourcesConfig,
    await_cancellable_tasks,
    await_owned_operation,
    cancel_and_drain,
    create_task,
    register_cpu_resources,
)
from xtuner.v1.utils import get_logger, ray_method
from xtuner.v1.utils.processing_utils import load_processor, load_tokenizer


if TYPE_CHECKING:
    from xtuner.v1.rl.distillation import RolloutTeacherScorer, RolloutTeacherScorerConfig

AGENT_LOOP_CONCURRENCY_GROUP_GENERATE = "generate"
GLMToolProtocolMode: TypeAlias = Literal["off", "audit", "mask"]
IsValidSampleFn: TypeAlias = Callable[[list[RolloutState]], bool]
SampleT = TypeVar("SampleT", RolloutState, list[RolloutState], default=RolloutState)


def apply_glm_tool_protocol(
    part: RolloutState,
    *,
    tool_turns: list[ToolTurn],
    tool_detector: GLMToolDetector,
    mask_errors: bool,
) -> None:
    if part.input_ids is None or part.labels is None or part.response_ids is None or part.train_meta is None:
        raise ValueError("GLM tool auditing requires training fields and response_ids")
    audit = tool_detector.inspect(part.input_ids.tolist(), tool_turns)
    if audit.length != len(part.labels):
        raise ValueError("GLM tool audit length does not match training labels")
    labels = part.labels
    seq_len = len(labels)
    for start, end in audit.turns:
        if not 1 <= start < end <= seq_len:
            raise ValueError(f"Invalid GLM tool turn span: ({start}, {end}) for length {seq_len}")
    audited_tokens = sum(1 for start, end in audit.turns for pos in range(start, end) if labels[pos] != -100)
    error_positions: set[int] = set()
    reason_positions: dict[str, set[int]] = {}
    for start, end, reason, _ in audit.errors:
        if not 1 <= start < end <= seq_len:
            raise ValueError(f"Invalid GLM tool error span: ({start}, {end}) for length {seq_len}")
        for pos in range(start, end):
            if labels[pos] != -100:
                error_positions.add(pos)
                reason_positions.setdefault(reason, set()).add(pos)

    # 所有错误位都能映射到回复后缀后，才改写标签并发布审计结果。
    keep: list[bool] | None = None
    if mask_errors and error_positions:
        resp_len = len(part.response_ids)
        resp_offset = seq_len - resp_len
        keep = [True] * resp_len
        for pos in error_positions:
            idx = pos - resp_offset
            if not 0 <= idx < resp_len:
                raise ValueError(
                    f"GLM tool error position {pos} falls outside response suffix [{resp_offset}, {seq_len})"
                )
            keep[idx] = False

    before_supervised = part.train_meta.supervised_tokens
    if keep is not None:
        part.apply_response_mask(keep)
    masked_error_tokens = before_supervised - part.train_meta.supervised_tokens
    if mask_errors:
        assert masked_error_tokens == len(error_positions)
    part.extra_fields["glm_tool_audit"] = asdict(audit)
    part.extra_fields["glm_tool_protocol_stats"] = {
        "audited_tokens": audited_tokens,
        "student_error_tokens": len(error_positions),
        "masked_error_tokens": masked_error_tokens,
        "error_tokens_by_reason": {reason: len(positions) for reason, positions in reason_positions.items()},
    }


def maybe_filter_invalid_sample(
    group: list[RolloutState],
    is_valid_sample_fn: IsValidSampleFn | None,
    logger,
) -> list[RolloutState]:
    """Apply task-specific group validation after generation and judging.

    Teacher scoring may run before this helper when no validity check is configured. When a validity check is
    configured, call this helper before sending the completed group to the Teacher.
    """
    if get_group_status(group) != Status.COMPLETED:
        return group
    if is_valid_sample_fn is None or is_valid_sample_fn(group):
        return group

    for state in group:
        state.status = Status.FILTERED
    group_id = group[0].group_id if group else None
    rollout_ids = [state.rollout_id for state in group]
    logger.info(f"Filtered invalid rollout group: group_id={group_id}, rollout_ids={rollout_ids}.")
    return group


class AgentLoopConfig(ABC, BaseModel, Generic[SampleT]):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    hf_checkpoint: str
    sample_params: SampleParams | None = None
    cpu_resources: CPUResourcesConfig | None = None
    enable_batch_judge: bool = False
    requires_rollout_proxy: bool = False
    reasoning_repetition: ReasoningRepetitionConfig | None = None

    def build(
        self,
        rollout_controller,
        judger: Judger | None = None,
        logger=None,
        *,
        is_valid_sample_fn: IsValidSampleFn | None = None,
        rollout_teacher_scorer_config: RolloutTeacherScorerConfig | None = None,
        require_routed_experts: bool = False,
    ) -> AgentLoopSpec[SampleT]:
        from xtuner.v1.rl.distillation import RolloutTeacherScorer

        if self.cpu_resources is None:
            agent_loop = self.build_local(
                rollout_controller=rollout_controller,
                judger=judger,
                logger=logger,
            )
            agent_loop.is_valid_sample_fn = is_valid_sample_fn
            agent_loop.require_routed_experts = require_routed_experts
            agent_loop._set_teacher_scorer(
                rollout_teacher_scorer_config.build(
                    defers_to_filter=is_valid_sample_fn is not None,
                    image_token_id=getattr(agent_loop.processor, "image_token_id", None),
                )
                if rollout_teacher_scorer_config is not None
                else RolloutTeacherScorer.disabled(),
            )
            return agent_loop

        concurrency = AGENT_LOOP_RAY_GENERATE_MAX_CONCURRENCY

        register_cpu_resources(
            name=f"agent_loop:{self.__class__.__name__}",
            cpu_resources=self.cpu_resources,
        )

        if self.cpu_resources.num_workers > 1:
            return self._build_router(
                rollout_controller=rollout_controller,
                cpu_resources=self.cpu_resources,
                concurrency=concurrency,
                judger=judger,
                logger=logger,
                is_valid_sample_fn=is_valid_sample_fn,
                rollout_teacher_scorer_config=rollout_teacher_scorer_config,
                require_routed_experts=require_routed_experts,
            )
        return self._build_ray_actor(
            rollout_controller=rollout_controller,
            cpu_resources=self.cpu_resources,
            concurrency=concurrency,
            judger=judger,
            logger=logger,
            is_valid_sample_fn=is_valid_sample_fn,
            rollout_teacher_scorer_config=rollout_teacher_scorer_config,
            require_routed_experts=require_routed_experts,
        )

    @abstractmethod
    def build_local(
        self,
        rollout_controller,
        judger: Judger | None = None,
        logger=None,
    ) -> BaseAgentLoop[SampleT]: ...

    @staticmethod
    def _ray_actor_class(concurrency: int):
        options: dict[str, Any] = {"concurrency_groups": {AGENT_LOOP_CONCURRENCY_GROUP_GENERATE: concurrency}}
        trace_env = get_trace_env_vars()
        if trace_env:
            options["runtime_env"] = {"env_vars": trace_env}
        return ray.remote(**options)(AgentLoopActor)

    def _build_ray_actor(
        self,
        rollout_controller: RolloutController,
        cpu_resources: CPUResourcesConfig,
        concurrency: int,
        pg: PlacementGroup | None = None,
        judger: Judger | None = None,
        logger=None,
        is_valid_sample_fn: IsValidSampleFn | None = None,
        rollout_teacher_scorer_config: RolloutTeacherScorerConfig | None = None,
        require_routed_experts: bool = False,
    ) -> RayAgentLoopProxy[SampleT]:
        return cast(
            "RayAgentLoopProxy[SampleT]",
            CPUActorLauncher.build_actor(
                self._ray_actor_class(concurrency),
                self,
                rollout_controller,
                judger,
                pg=pg,
                bundle_idx=0,
                actor_num_cpus=cpu_resources.num_cpus_per_worker,
                actor_memory=cpu_resources.cpu_memory_per_worker,
                capture_child_tasks=True,
                is_valid_sample_fn=is_valid_sample_fn,
                rollout_teacher_scorer_config=rollout_teacher_scorer_config,
                require_routed_experts=require_routed_experts,
            ),
        )

    def _build_ray_actors(
        self,
        rollout_controller: RolloutController,
        cpu_resources: CPUResourcesConfig,
        concurrency: int,
        pg: PlacementGroup | None = None,
        judger: Judger | None = None,
        logger=None,
        start_bundle_idx: int = 0,
        is_valid_sample_fn: IsValidSampleFn | None = None,
        rollout_teacher_scorer_config: RolloutTeacherScorerConfig | None = None,
        require_routed_experts: bool = False,
    ) -> list[RayAgentLoopProxy[SampleT]]:
        return cast(
            list["RayAgentLoopProxy[SampleT]"],
            CPUActorLauncher.build_actors(
                self._ray_actor_class(concurrency),
                self,
                rollout_controller,
                judger,
                pg=pg,
                start_bundle_idx=start_bundle_idx,
                num_workers=cpu_resources.num_workers,
                actor_num_cpus_per_worker=cpu_resources.num_cpus_per_worker,
                actor_memory_per_worker=cpu_resources.cpu_memory_per_worker,
                capture_child_tasks=True,
                is_valid_sample_fn=is_valid_sample_fn,
                rollout_teacher_scorer_config=rollout_teacher_scorer_config,
                require_routed_experts=require_routed_experts,
            ),
        )

    def _build_router(
        self,
        rollout_controller: RolloutController,
        cpu_resources: CPUResourcesConfig,
        concurrency: int,
        pg: PlacementGroup | None = None,
        judger: Judger | None = None,
        logger=None,
        start_bundle_idx: int = 0,
        is_valid_sample_fn: IsValidSampleFn | None = None,
        rollout_teacher_scorer_config: RolloutTeacherScorerConfig | None = None,
        require_routed_experts: bool = False,
    ) -> RouterAgentLoop[SampleT]:
        return RouterAgentLoop(
            workers=self._build_ray_actors(
                rollout_controller=rollout_controller,
                cpu_resources=cpu_resources,
                concurrency=concurrency,
                pg=pg,
                judger=judger,
                logger=logger,
                start_bundle_idx=start_bundle_idx,
                is_valid_sample_fn=is_valid_sample_fn,
                rollout_teacher_scorer_config=rollout_teacher_scorer_config,
                require_routed_experts=require_routed_experts,
            ),
            rollout_ctl=rollout_controller,
        )


class BaseAgentLoop(ABC, Generic[SampleT]):
    """Common services with an explicit per-Attempt result type.

    Each loop owns its group orchestration. Single-sample loops reuse AgentLoop; segmented loops return lists without
    changing that contract.
    """

    require_routed_experts: bool = False
    glm_tool_protocol_mode: GLMToolProtocolMode = "off"
    tool_detector: GLMToolDetector | None = None

    def __init__(
        self,
        rollout_ctl: RolloutController | None,
        sample_params: SampleParams | None,
        hf_checkpoint: str,
        judger: Judger | None = None,
        logger=None,
        enable_batch_judge: bool = False,
    ) -> None:
        from xtuner.v1.rl.distillation import RolloutTeacherScorer

        self.rollout_ctl = rollout_ctl
        self.hf_checkpoint = hf_checkpoint
        self.tokenizer = load_tokenizer(hf_checkpoint, trust_remote_code=True)
        self.processor = load_processor(hf_checkpoint, trust_remote_code=True)
        self.sample_params: SampleParams = sample_params if sample_params is not None else SampleParams()
        self.judger = judger
        self.enable_batch_judge = enable_batch_judge
        self.is_valid_sample_fn: IsValidSampleFn | None = None
        self.require_routed_experts: bool = False
        if logger is None:
            self.logger = get_logger()
        else:
            self.logger = logger
        self._judger_pause_event = asyncio.Event()
        self._teacher_scorer = RolloutTeacherScorer.disabled()

    def _set_teacher_scorer(self, teacher_scorer: RolloutTeacherScorer) -> None:
        self._teacher_scorer = teacher_scorer

    def apply_trace_glm_tool_protocol(self, state: RolloutState, tool_turns: list[ToolTurn]) -> None:
        if state.input_ids is None or state.labels is None:
            raise ValueError("GLM tool auditing requires trace input_ids and labels")
        state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        if self.tool_detector is None:
            return
        apply_glm_tool_protocol(
            state,
            tool_turns=tool_turns,
            tool_detector=self.tool_detector,
            mask_errors=self.glm_tool_protocol_mode == "mask",
        )

    @abstractmethod
    async def generate_sample(
        self, rollout_state: RolloutState, *, enable_partial_rollout: bool = False
    ) -> SampleT: ...

    @abstractmethod
    async def generate_group(
        self, rollout_state: list[RolloutState], *, enable_partial_rollout: bool = False
    ) -> list[RolloutState]: ...

    def canonicalize_train_fields(self, group: list[RolloutState]) -> list[RolloutState]:
        """Build full, unshifted training fields and write lightweight
        metadata.

        Already assembled sequences are preserved. A construction error marks that sample failed so the producer can
        discard its group without aborting the produce window.
        """
        for state in group:
            if state.status != Status.COMPLETED:
                continue
            try:
                if state.input_ids is None:
                    if not state.response:
                        raise ValueError("response must be non-empty")
                    prompt_ids_raw = state.extra_fields.get("train_prompt_ids")
                    if prompt_ids_raw is None:
                        prompt_ids_raw = state.prompt_ids
                    assert prompt_ids_raw is not None and len(prompt_ids_raw) > 0, (
                        f"Prompt ids cannot be None or empty in data: {state}"
                    )
                    prompt_ids = np.asarray(prompt_ids_raw, dtype=np.int32).reshape(-1)
                    if state.response_ids is not None:
                        resp_ids_raw = state.response_ids
                        if isinstance(resp_ids_raw, torch.Tensor):
                            response_ids = resp_ids_raw.detach().cpu().numpy().reshape(-1).astype(np.int32, copy=False)
                        else:
                            response_ids = np.asarray(resp_ids_raw, dtype=np.int32).reshape(-1)
                    else:
                        assert state.response is not None, "response item cannot be None"
                        response_ids = (
                            self.tokenizer(state.response, return_tensors="pt")["input_ids"]
                            .detach()
                            .cpu()
                            .numpy()
                            .reshape(-1)
                            .astype(np.int32, copy=False)
                        )
                    if len(response_ids) == 0:
                        raise ValueError("response_ids must be non-empty")
                    # 归一化写回：Tensor / tokenizer 兜底结果统一落为 1D int32 ndarray，后续消费者零分支。
                    state.response_ids = response_ids

                    if state.logprobs is not None:
                        assert len(state.logprobs) == len(response_ids), (
                            f"{len(state.logprobs)} vs {len(response_ids)}, data: {state}"
                        )
                        # 只有 response 部分有 logprobs, 前面补 0 对齐全序列
                        state.logprobs = np.concatenate([np.zeros(len(prompt_ids), dtype=np.float32), state.logprobs])

                    # 返回的 routed_experts 不包括 eos 的值，实际上也不需要，训练输入会去掉最后一位
                    state.input_ids = np.concatenate([prompt_ids, response_ids])
                    state.labels = np.concatenate([np.full(len(prompt_ids), -100, dtype=np.int32), response_ids])
                # 训练字段与摘要只通过 state 入口发布；已组装的全序列样本也在这里校验并生成 TrainMeta。
                if state.input_ids is None or state.labels is None:
                    raise ValueError("Training input_ids and labels must be full and aligned")
                state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
            except Exception as exc:
                self.logger.error(f"Canonicalize train fields failed for rollout_id={state.rollout_id}: {exc}")
                state.status = Status.FAILED
                state.error_msg = f"canonicalize_train_fields failed: {exc}"
        return group

    @overload
    async def run_judger(self, rollout_state: RolloutState) -> RolloutState: ...

    @overload
    async def run_judger(self, rollout_state: list[RolloutState]) -> list[RolloutState]: ...

    @trace_rollout_endpoint("judger.run")
    async def run_judger(self, rollout_state: RolloutState | list[RolloutState]) -> RolloutState | list[RolloutState]:
        assert self.judger is not None
        if isinstance(rollout_state, list):
            judge_task = create_task(self.judger.batch_judge(rollout_state))
        else:
            judge_task = create_task(self.judger.judge(rollout_state))
        pause_task = create_task(self._judger_pause_event.wait())
        try:
            done, _ = await asyncio.wait({judge_task, pause_task}, return_when=asyncio.FIRST_COMPLETED)
            if judge_task in done:
                return await judge_task
            try:
                return await asyncio.wait_for(
                    asyncio.shield(judge_task),
                    timeout=JUDGER_PAUSE_JUDGE_TASK_TIMEOUT_S,
                )
            except asyncio.TimeoutError:
                await cancel_and_drain([judge_task])
                for sample in rollout_state if isinstance(rollout_state, list) else [rollout_state]:
                    sample.status = Status.ABORTED
                    sample.finish_reason = "abort"
                    sample.reward = None
                return rollout_state
        except asyncio.CancelledError:
            await cancel_and_drain([judge_task])
            for sample in rollout_state if isinstance(rollout_state, list) else [rollout_state]:
                sample.status = Status.ABORTED
                sample.finish_reason = "abort"
                sample.reward = None
            return rollout_state
        finally:
            await cancel_and_drain([pause_task])

    async def pause(self) -> None:
        self._judger_pause_event.set()
        try:
            rollout_ctl = self.rollout_ctl
            if rollout_ctl is None:
                return
            await cast(Any, rollout_ctl.abort_workers).remote()
        finally:
            self._judger_pause_event.clear()


class AgentLoop(BaseAgentLoop[RolloutState]):
    """Default group orchestration for single-sample loops."""

    async def generate_group(self, rollout_state: list[RolloutState], **kwargs) -> list[RolloutState]:
        """Generate one rollout group.

        Warning:
            Subclasses overriding this method must preserve the Teacher/Judger/filter
            ordering described here. Without a validity check, Teacher scoring should
            start as soon as each sample finishes generation. With a validity check,
            only a completed group that passes filtering should be sent to the Teacher.
        """

        async def generate_one(state: RolloutState) -> RolloutState:
            state.sample_params = self.sample_params
            state = await self.generate_sample(state, **kwargs)
            state = await self._teacher_scorer.on_sample_ready(state)
            return state

        group = list(await asyncio.gather(*(create_task(generate_one(state)) for state in rollout_state)))
        if self.judger is not None and self.enable_batch_judge:
            if all(sample.status == Status.COMPLETED for sample in group):
                group = await self.run_judger(group)

        group = maybe_filter_invalid_sample(group, self.is_valid_sample_fn, self.logger)
        group = await self._teacher_scorer.on_group_ready(group)
        return self.canonicalize_train_fields(group)

    async def _score_trace_sample(self, state: RolloutState) -> RolloutState:
        if state.train_meta is None or state.train_meta.supervised_tokens > 0:
            return await self._teacher_scorer.on_sample_ready(state)
        return state

    async def _finish_trace_group(
        self, samples: list[RolloutState], mode: Literal["train", "eval"], min_valid_attempts: int | None = None
    ) -> list[RolloutState]:
        """Admit trace samples before task validation and deferred Teacher
        scoring."""
        if mode == "train":
            kept, dropped = [], []
            failed = 0
            for sample in samples:
                if sample.status == Status.FAILED:
                    failed += 1
                    dropped.append(sample)
                elif (
                    sample.status == Status.COMPLETED
                    and sample.train_meta is not None
                    and sample.train_meta.supervised_tokens == 0
                ):
                    dropped.append(sample)
                else:
                    kept.append(sample)

            reason = None
            if not kept:
                # 仅执行失败时保留原始失败回执，已完成但无监督的组按过滤处理。
                if failed == len(samples):
                    return samples
                reason = "no_supervised_tokens"
            elif min_valid_attempts is not None:
                attempts = {sample.extra_fields.get("agent_session_id") for sample in kept}
                if len(attempts) < min_valid_attempts:
                    reason = (
                        f"valid_independent_attempts<{min_valid_attempts} "
                        f"(valid={len(attempts)}, dropped_failed={failed})"
                    )
            if reason is not None:
                for sample in samples:
                    sample.status = Status.FILTERED
                    sample.extra_fields["filter_reason"] = reason
                return samples

            if dropped:
                kept_by_session: dict[int, RolloutState] = {}
                for sample in kept:
                    if sample.session_id is not None and sample.session_id not in kept_by_session:
                        kept_by_session[sample.session_id] = sample
                to_release = []
                for sample in dropped:
                    survivor = kept_by_session.get(sample.session_id) if sample.session_id is not None else None
                    if survivor is not None:
                        # 同一会话仍有留存分段，先移交会话级日志产物，再解除被剔除分段的引用。
                        for key in ("agent_artifacts", "agent_trace_selection"):
                            if key in sample.extra_fields:
                                survivor.extra_fields.setdefault(key, sample.extra_fields[key])
                        sample.routed_experts = None
                        discard_rollout_state(sample)
                    else:
                        to_release.append(sample)
                if to_release:
                    await await_owned_operation(release_and_discard_rollout_groups([to_release]))
            samples = kept

        samples = maybe_filter_invalid_sample(samples, self.is_valid_sample_fn, self.logger)
        samples = await self._teacher_scorer.on_group_ready(samples)
        return self.canonicalize_train_fields(samples)


class RouterAgentLoop(Generic[SampleT]):
    def __init__(self, workers: list[RayAgentLoopProxy[SampleT]], rollout_ctl: RolloutController):
        self.workers: list[RayAgentLoopProxy[SampleT]] = workers
        self.rollout_ctl = rollout_ctl
        self._worker_loads: dict[RayAgentLoopProxy[SampleT], int] = dict.fromkeys(workers, 0)
        self._rr_index = 0
        self._lock = asyncio.Lock()

    async def _pick_worker(self) -> RayAgentLoopProxy[SampleT]:
        async with self._lock:
            min_load = min(self._worker_loads.values())
            candidates = [worker for worker in self.workers if self._worker_loads[worker] == min_load]
            worker = candidates[self._rr_index % len(candidates)]
            self._rr_index = (self._rr_index + 1) % len(self.workers)
            self._worker_loads[worker] += 1
            return worker

    async def _release_worker(self, worker: RayAgentLoopProxy[SampleT]) -> None:
        async with self._lock:
            self._worker_loads[worker] -= 1

    async def generate_sample(self, rollout_state: RolloutState, **kwargs) -> SampleT:
        worker = await self._pick_worker()
        try:
            return await worker.generate_sample.remote(rollout_state, **kwargs)
        finally:
            await self._release_worker(worker)

    async def generate_group(self, rollout_state: list[RolloutState], **kwargs) -> list[RolloutState]:
        worker = await self._pick_worker()
        try:
            # Cancel the actual worker call, and wait for its terminal state before releasing the worker slot.
            (result,) = await await_cancellable_tasks([worker.generate_group.remote(rollout_state, **kwargs)])
            return result
        finally:
            await await_owned_operation(self._release_worker(worker))

    def get_worker_status(self) -> dict[str, int]:
        return {str(worker): load for worker, load in self._worker_loads.items()}

    async def pause(self) -> None:
        await asyncio.gather(
            *(worker.pause.remote() for worker in self.workers),
        )


async def get_agent_loop_rollout_ctl(agent_loop: AgentLoopSpec[Any]) -> RolloutController:
    rollout_ctl = getattr(agent_loop, "rollout_ctl", None)
    if rollout_ctl is not None:
        return rollout_ctl

    get_rollout_ctl = getattr(agent_loop, "get_rollout_ctl", None)
    if get_rollout_ctl is None or not hasattr(get_rollout_ctl, "remote"):
        raise AttributeError(f"Agent loop {type(agent_loop)} does not expose rollout_ctl or get_rollout_ctl().")
    return await get_rollout_ctl.remote()


class AgentLoopActor(Generic[SampleT]):
    def __init__(
        self,
        agent_loop_config: AgentLoopConfig[SampleT],
        rollout_controller: RolloutController,
        judger: Judger | None = None,
        logger=None,
        is_valid_sample_fn: IsValidSampleFn | None = None,
        *,
        rollout_teacher_scorer_config: RolloutTeacherScorerConfig | None = None,
        require_routed_experts: bool = False,
    ):
        from xtuner.v1.rl.distillation import RolloutTeacherScorer

        self.agent_loop: BaseAgentLoop[SampleT] = agent_loop_config.build_local(
            rollout_controller=rollout_controller,
            judger=judger,
            logger=logger,
        )
        self.agent_loop.is_valid_sample_fn = is_valid_sample_fn
        self.agent_loop.require_routed_experts = require_routed_experts
        self.agent_loop._set_teacher_scorer(
            rollout_teacher_scorer_config.build(
                defers_to_filter=is_valid_sample_fn is not None,
                image_token_id=getattr(self.agent_loop.processor, "image_token_id", None),
            )
            if rollout_teacher_scorer_config is not None
            else RolloutTeacherScorer.disabled(),
        )

    @ray_method(concurrency_group=AGENT_LOOP_CONCURRENCY_GROUP_GENERATE)
    async def generate_sample(self, rollout_state: RolloutState, *, enable_partial_rollout: bool = False) -> SampleT:
        return await self.agent_loop.generate_sample(rollout_state, enable_partial_rollout=enable_partial_rollout)

    @ray_method(concurrency_group=AGENT_LOOP_CONCURRENCY_GROUP_GENERATE)
    async def generate_group(
        self, rollout_state: list[RolloutState], *, enable_partial_rollout: bool = False
    ) -> list[RolloutState]:
        return await self.agent_loop.generate_group(rollout_state, enable_partial_rollout=enable_partial_rollout)

    @ray_method
    async def get_rollout_ctl(self):
        return self.agent_loop.rollout_ctl

    @ray_method
    async def pause(self) -> None:
        return await self.agent_loop.pause()


RayAgentLoop = cast(
    ActorClass[AgentLoopActor[Any]],
    ray.remote(
        concurrency_groups={
            AGENT_LOOP_CONCURRENCY_GROUP_GENERATE: 1000,
        },
    )(AgentLoopActor),
)
RayAgentLoopProxy: TypeAlias = ActorProxy[AgentLoopActor[SampleT]]
AgentLoopSpec: TypeAlias = BaseAgentLoop[SampleT] | RayAgentLoopProxy[SampleT] | RouterAgentLoop[SampleT]
