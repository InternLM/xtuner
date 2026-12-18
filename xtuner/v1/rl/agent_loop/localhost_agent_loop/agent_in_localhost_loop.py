from __future__ import annotations

import asyncio
import copy
import importlib
import traceback
import uuid
from typing import Any, Literal, cast

from lagent.utils import create_object, ctx_session_id

from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.schemas import (
    AgentRolloutItem,
    RolloutStatus,
)
from xtuner.v1.rl.judger import Judger
from xtuner.v1.rl.rollout import RolloutController
from xtuner.v1.rl.rollout.chat_template import canonicalize_messages_for_chat_template
from xtuner.v1.rl.rollout.trace_store import get_store
from xtuner.v1.rl.tool_protocol import GLMToolDetector
from xtuner.v1.rl.utils import await_cancellable_tasks, await_owned_operation

from ..agent_loop import (
    AgentLoop,
    AgentLoopConfig,
    GLMToolProtocolMode,
    apply_glm_tool_protocol,
    maybe_filter_invalid_sample,
)


def _import_from_path(path: str) -> Any:
    module_name, _, attr = path.rpartition(".")
    if not module_name or not attr:
        raise ValueError(f"Invalid import path: {path!r}. Expected 'module.attr'.")
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def _resolve_runner(pipeline: Any) -> Any:
    if isinstance(pipeline, str):
        pipeline = _import_from_path(pipeline)
    if isinstance(pipeline, dict):
        return create_object(copy.deepcopy(pipeline))
    return pipeline


def _drop_failed_train_samples(samples: list[RolloutState], mode: Literal["train", "eval"]) -> list[RolloutState]:
    if mode != "train":
        return samples
    filtered = [sample for sample in samples if sample.status != Status.FAILED]
    return filtered or samples


def _is_trace_key_mismatch(exc: Exception) -> bool:
    return "does not match any trace key" in str(exc)


def _load_eval_trace_segment(artifacts: dict[str, Any]) -> tuple[list[dict[str, Any]], Any]:
    trace = artifacts.get("messages") or []
    if not isinstance(trace, list) or not trace:
        return [], None
    segment = trace[-1]
    if not isinstance(segment, dict) or "messages" not in segment:
        return [], None
    messages = segment.get("messages") or []
    if not isinstance(messages, list):
        return [], None
    if not all(isinstance(message, dict) for message in messages):
        return [], None
    return messages, segment.get("tools")


def _count_tool_calls(messages: list[dict[str, Any]]) -> int:
    """Number of tool calls across the assistant messages (parallel calls count
    individually)."""
    return sum(
        len(message["tool_calls"])
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("tool_calls"), list)
    )


def _extract_reward_payload(item: AgentRolloutItem) -> dict[str, Any] | None:
    for record in item.judgers.values():
        reward = record.metadata.get("reward")
        if isinstance(reward, dict):
            payload = dict(reward)
            if item.reward is not None:
                payload.setdefault("score", item.reward)
            return payload
    if item.reward is not None:
        return {"score": item.reward}
    return None


class AgentInLocalhostLoopConfig(AgentLoopConfig):
    """Run a localhost agent runner from ``RolloutState.extra_fields``."""

    max_concurrent_samples: int | None = None
    sample_timeout_s: float | None = None
    mode: Literal["train", "eval"] = "train"
    glm_tool_protocol_mode: GLMToolProtocolMode = "off"
    requires_rollout_proxy: bool = True
    require_turn_provenance: bool = False
    retire_route_on_completion: bool = False

    def build_local(
        self,
        rollout_controller: RolloutController | None = None,
        judger: Judger | None = None,
        logger=None,
    ) -> AgentInLocalhostLoop:
        return AgentInLocalhostLoop(
            rollout_ctl=rollout_controller,
            sample_params=self.sample_params,
            hf_checkpoint=self.hf_checkpoint,
            judger=judger,
            logger=logger,
            max_concurrent_samples=self.max_concurrent_samples,
            sample_timeout_s=self.sample_timeout_s,
            mode=self.mode,
            glm_tool_protocol_mode=self.glm_tool_protocol_mode,
            require_turn_provenance=self.require_turn_provenance,
            retire_route_on_completion=self.retire_route_on_completion,
        )


class AgentInLocalhostLoop(AgentLoop):
    """AgentLoop adapter for localhost_agent_loop runners."""

    require_turn_provenance: bool = False
    retire_route_on_completion: bool = False
    tool_detector: GLMToolDetector | None = None

    def __init__(
        self,
        rollout_ctl: RolloutController | None = None,
        sample_params: SampleParams | None = None,
        hf_checkpoint: str | None = None,
        judger: Judger | None = None,
        logger=None,
        max_concurrent_samples: int | None = None,
        sample_timeout_s: float | None = None,
        mode: Literal["train", "eval"] = "train",
        require_turn_provenance: bool = False,
        retire_route_on_completion: bool = False,
        glm_tool_protocol_mode: GLMToolProtocolMode = "off",
    ):
        if hf_checkpoint is None:
            raise ValueError("hf_checkpoint must be provided for AgentInLocalhostLoop.")
        if retire_route_on_completion and rollout_ctl is None:
            raise ValueError("retire_route_on_completion=True requires rollout_ctl.")
        super().__init__(rollout_ctl, sample_params, hf_checkpoint, judger, logger)
        self.max_concurrent_samples = max_concurrent_samples
        self.sample_timeout_s = sample_timeout_s
        self._sample_semaphore = asyncio.Semaphore(max_concurrent_samples) if max_concurrent_samples else None
        self.mode = mode
        self.glm_tool_protocol_mode: GLMToolProtocolMode = glm_tool_protocol_mode
        self.tool_detector = (
            GLMToolDetector(self.tokenizer) if glm_tool_protocol_mode != "off" and mode == "train" else None
        )
        self.require_turn_provenance = require_turn_provenance
        self.retire_route_on_completion = retire_route_on_completion

    async def generate_group(self, rollout_state: list[RolloutState], **kwargs) -> list[RolloutState]:
        async def generate_one(state: RolloutState) -> RolloutState:
            if self._sample_semaphore is None:
                state = await self.generate_sample(state, **kwargs)
            else:
                async with self._sample_semaphore:
                    state = await self.generate_sample(state, **kwargs)
            state = await self._teacher_scorer.on_sample_ready(state)
            return state

        for state in rollout_state:
            state.sample_params = self.sample_params
        # Wait for every Runner cleanup before completing group cancellation or failure.
        samples = await await_cancellable_tasks(generate_one(state) for state in rollout_state)
        samples = _drop_failed_train_samples(samples, self.mode)
        samples = maybe_filter_invalid_sample(samples, self.is_valid_sample_fn, self.logger)
        samples = await self._teacher_scorer.on_group_ready(samples)
        return self.canonicalize_train_fields(samples)

    def canonicalize_train_fields(self, group: list[RolloutState]) -> list[RolloutState]:
        """Validate trace-backed full sequences and skip eval-only states."""
        full_sequence_states = [
            state for state in group if state.status == Status.COMPLETED and state.input_ids is not None
        ]
        super().canonicalize_train_fields(full_sequence_states)
        return group

    async def generate_sample(self, rollout_state: RolloutState, **kwargs) -> RolloutState:
        try:
            if self.sample_timeout_s is not None and self.sample_timeout_s > 0:
                return await asyncio.wait_for(
                    self._generate_sample_impl(rollout_state),
                    timeout=self.sample_timeout_s,
                )
            return await self._generate_sample_impl(rollout_state)
        except asyncio.TimeoutError:
            self.logger.warning(
                f"[AgentInLocalhostLoop] sample timed out after {self.sample_timeout_s:.1f}s "
                f"(rollout_id={rollout_state.rollout_id}, group_id={rollout_state.group_id})."
            )
            return self._fail_rollout_state(
                rollout_state,
                finish_reason="timeout",
                error_msg=f"TimeoutError: localhost agent sample exceeded {self.sample_timeout_s:.1f}s",
                agent_status="timeout",
            )
        except Exception as exc:
            if self.mode == "train" and _is_trace_key_mismatch(exc):
                raise
            self.logger.error(f"[AgentInLocalhostLoop] failed: {exc}\n{traceback.format_exc()}")
            return self._fail_rollout_state(
                rollout_state,
                finish_reason="error",
                error_msg=f"{type(exc).__name__}: {exc}",
                agent_status="exception",
            )
        finally:
            # Retire HTTP ownership after completion/cancellation; training consumers still own the trace.
            if self.retire_route_on_completion and rollout_state.session_id is not None:
                assert self.rollout_ctl is not None
                await await_owned_operation(
                    cast(Any, self.rollout_ctl.retire_route_sessions).remote([str(rollout_state.session_id)])
                )

    async def _generate_sample_impl(self, rollout_state: RolloutState) -> RolloutState:
        item = rollout_state.extra_fields["rollout_item"].model_copy(deep=True)
        if rollout_state.session_id is None:
            rollout_state.session_id = uuid.uuid4().int
        item.uid = rollout_state.session_id
        item.group_id = rollout_state.group_id
        result = await self._run_item(item)
        await self._fill_rollout_state(rollout_state, result)
        return rollout_state

    def _fail_rollout_state(
        self,
        rollout_state: RolloutState,
        *,
        finish_reason: str,
        error_msg: str,
        agent_status: str,
    ) -> RolloutState:
        rollout_state.status = Status.COMPLETED if self.mode == "eval" else Status.FAILED
        rollout_state.finish_reason = finish_reason
        if self.mode == "eval":
            rollout_state.reward = {"score": 0.0}
            rollout_state.response = ""
            rollout_state.extra_fields["agent_status"] = agent_status
        rollout_state.error_msg = error_msg
        return rollout_state

    async def _run_item(self, item: AgentRolloutItem) -> AgentRolloutItem:
        runner = _resolve_runner(item.pipeline)
        if runner is None:
            raise ValueError("AgentRolloutItem.pipeline is required.")
        with ctx_session_id.set(str(item.uid)):
            return await runner.run(item)

    async def _fill_rollout_state(self, rollout_state: RolloutState, item: AgentRolloutItem) -> None:
        if self.mode == "eval":
            self._fill_eval_rollout_state(rollout_state, item)
            return

        # prompt_ids 切片只对纯文本 trace 成立；train_prompt_ids（VLM 扩充版 prompt）一旦存在，
        # trace input_ids 与 prompt_ids 的长度约定即失效，宁可快速失败也不静默产出错位训练字段。
        assert "train_prompt_ids" not in rollout_state.extra_fields, (
            f"Agentic trace rollout does not support multimodal samples, rollout_id={rollout_state.rollout_id}"
        )

        response_message = item.artifacts.get("response_message") or {}
        rollout_state.status = Status.COMPLETED if item.status == RolloutStatus.COMPLETED else Status.FAILED
        rollout_state.finish_reason = str(
            response_message.get("finish_reason") or ("stop" if item.status == RolloutStatus.COMPLETED else "error")
        )
        rollout_state.reward = _extract_reward_payload(item)
        rollout_state.extra_fields["agent_status"] = item.status.value
        rollout_state.extra_fields["agent_artifacts"] = item.artifacts
        rollout_state.extra_fields["agent_judgers"] = {
            name: record.model_dump(mode="json") for name, record in item.judgers.items()
        }
        messages, tools = _load_eval_trace_segment(item.artifacts)
        if messages:
            rollout_state.extra_fields["agent_messages"] = messages
            rollout_state.extra_fields["agent_tools"] = tools
            rollout_state.extra_fields["agent_tool_calls"] = _count_tool_calls(messages)
        finish_info = response_message.get("finish_info")
        if isinstance(finish_info, dict) and finish_info:
            rollout_state.extra_fields["agent_finish_info"] = finish_info
        if item.error is not None:
            rollout_state.error_msg = f"{item.error.stage}/{item.error.category}: {item.error.message}"
        if item.status != RolloutStatus.COMPLETED:
            return

        segment = item.artifacts["messages"][-1]
        expected_request_ids: list[str] | None = None
        if self.require_turn_provenance:
            raw_request_ids = segment.get("request_ids")
            if (
                not isinstance(raw_request_ids, list)
                or not raw_request_ids
                or not all(isinstance(rid, str) and rid for rid in raw_request_ids)
            ):
                raise ValueError(
                    "require_turn_provenance=True requires segment['request_ids'] to be a non-empty list[str]."
                )
            expected_request_ids = raw_request_ids

        text = self.tokenizer.apply_chat_template(
            canonicalize_messages_for_chat_template(segment["messages"]),
            tools=segment["tools"],
            tokenize=False,
            add_generation_prompt=False,
        )
        prompt_text = text[:-1] if text.endswith("\n") else text
        data = await get_store().export_training_trace.remote(
            str(rollout_state.session_id),
            prompt_text,
            expected_request_ids=expected_request_ids,
            require_routed_experts=self.require_routed_experts,
            include_tool_turns=self.tool_detector is not None,
        )

        rollout_state.input_ids = data["input_ids"]
        rollout_state.labels = data["labels"]
        # prompt_ids/response_ids 都取自 trace（会话初始 prompt 段 + 其后的连续后缀），
        # 恢复 input_ids == prompt_ids + response_ids，不依赖 dataset 侧 prompt_ids。
        rollout_state.prompt_ids = list(data["prompt_ids"])
        rollout_state.response_ids = list(data["response_ids"])
        if self.require_turn_provenance:
            rollout_state.response_model_steps = data["response_model_steps"]
            rollout_state.extra_fields["request_ids"] = data["request_ids"]
        rollout_state.logprobs = data["logprobs"]
        rollout_state.routed_experts = data["routed_experts"]
        rollout_state.routed_experts_shared = data["routed_experts_shared"]
        if self.tool_detector is not None:
            rollout_state.set_training_fields(
                input_ids=rollout_state.input_ids, labels=rollout_state.labels, logprobs=rollout_state.logprobs
            )
            apply_glm_tool_protocol(
                rollout_state,
                tool_turns=data["tool_turns"],
                tool_detector=self.tool_detector,
                mask_errors=self.glm_tool_protocol_mode == "mask",
            )
        content = response_message.get("content")
        rollout_state.response = content if isinstance(content, str) else (str(content) if content is not None else "")

    def _fill_eval_rollout_state(self, rollout_state: RolloutState, item: AgentRolloutItem) -> None:
        is_success = item.status == RolloutStatus.COMPLETED
        response_message = item.artifacts.get("response_message") or {}
        rollout_state.status = Status.COMPLETED
        rollout_state.finish_reason = str(response_message.get("finish_reason") or ("stop" if is_success else "error"))
        rollout_state.reward = {"score": item.reward if is_success and item.reward is not None else 0.0}
        rollout_state.input_ids = None
        rollout_state.labels = None
        rollout_state.response_ids = None
        rollout_state.logprobs = None
        rollout_state.routed_experts = None
        rollout_state.response_model_steps = None
        rollout_state.extra_fields["agent_status"] = item.status.value
        if item.error is not None:
            rollout_state.error_msg = f"{item.error.stage}/{item.error.category}: {item.error.message}"

        messages, tools = _load_eval_trace_segment(item.artifacts)
        content = response_message.get("content")
        rollout_state.response = content if isinstance(content, str) else (str(content) if content is not None else "")
        if messages:
            rollout_state.extra_fields["agent_messages"] = messages
            rollout_state.extra_fields["agent_tools"] = tools
            rollout_state.extra_fields["agent_tool_calls"] = _count_tool_calls(messages)
        finish_info = response_message.get("finish_info")
        if isinstance(finish_info, dict) and finish_info:
            rollout_state.extra_fields["agent_finish_info"] = finish_info


__all__ = ["AgentInLocalhostLoop", "AgentInLocalhostLoopConfig"]
