from __future__ import annotations

import asyncio
import copy
import hashlib
import importlib
import json
import traceback
import uuid
from typing import Any, Literal, TypedDict, cast

from lagent.utils import create_object
from pydantic import Field

from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status, discard_rollout_state
from xtuner.v1.rl.judger import Judger
from xtuner.v1.rl.rollout import RolloutController
from xtuner.v1.rl.tool_protocol import GLMToolDetector
from xtuner.v1.rl.utils import await_cancellable_tasks, await_owned_operation

from ...rollout.chat_template import canonicalize_messages_for_chat_template
from ...rollout.trace_store import get_store, release_and_discard_rollout_groups
from ..agent_loop import (
    AgentLoop,
    AgentLoopConfig,
    GLMToolProtocolMode,
    apply_glm_tool_protocol,
    maybe_filter_invalid_sample,
)
from .schemas import AgentRolloutItem, RolloutStatus
from .trial_ray import build_trial_executor


_MISSING = object()
_TIMEOUT_ERROR_CATEGORIES = ["timeout"]


def _import_from_path(path: str) -> Any:
    module_name, _, attr = path.rpartition(".")
    if not module_name or not attr:
        raise ValueError(f"Invalid import path: {path!r}. Expected 'module.attr'.")
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def _inject_session_id(runner_cfg: dict[str, Any], session_id: str) -> None:
    for entry in runner_cfg.get("infer", {}).get("entries", []):
        if isinstance(entry, dict) and entry.get("name") == "start_agent_daemon":
            entry.setdefault("env", {})["XTUNER_SESSION_ID"] = session_id


def _resolve_runner(pipeline: Any, session_id: str) -> Any:
    if isinstance(pipeline, str):
        pipeline = _import_from_path(pipeline)
    if isinstance(pipeline, dict):
        runner_cfg = copy.deepcopy(pipeline)
        _inject_session_id(runner_cfg, session_id)
        return create_object(runner_cfg)
    return pipeline


def _drop_failed_train_samples(
    samples: list[RolloutState], mode: Literal["train", "eval"], min_valid_attempts: int | None = None
) -> list[RolloutState]:
    """Drop failed training attempts; optionally require independent survivors.

    - mixed group: failed attempts dropped; remaining valid attempts train.
    - fewer than min_valid_attempts valid independent attempts (distinct
      agent_session_id): whole group marked FILTERED with a recorded reason,
      so it never reaches replay/advantage/policy loss.
    - all attempts failed: statuses kept as FAILED so the group is counted
      and discarded as failed, not silently re-labelled.
    """
    if mode != "train":
        return samples
    filtered = [sample for sample in samples if sample.status != Status.FAILED]
    if len(filtered) == len(samples):
        return samples
    if not filtered:
        return samples
    if min_valid_attempts is None:
        return filtered
    valid_attempts = {sample.extra_fields.get("agent_session_id") for sample in filtered}
    if len(valid_attempts) < min_valid_attempts:
        for sample in samples:
            sample.status = Status.FILTERED
            sample.extra_fields["filter_reason"] = (
                f"valid_independent_attempts<{min_valid_attempts} "
                f"(valid={len(valid_attempts)}, dropped_failed={len(samples) - len(filtered)})"
            )
        return samples
    return filtered


def _validate_trace_segment(
    segment: dict[str, Any],
    *,
    require_tools: bool = False,
) -> tuple[list[dict[str, Any]], Any]:
    if "messages" not in segment:
        raise ValueError("Agent messages trace segment must contain messages.")
    messages = segment["messages"]
    tools = segment.get("tools", _MISSING)
    if not isinstance(messages, list):
        raise TypeError("Agent messages trace must be a list.")
    if not all(isinstance(message, dict) for message in messages):
        raise TypeError("Agent messages trace must contain only dict messages.")
    if require_tools and tools is _MISSING:
        raise ValueError("Agent messages trace segment must contain tools.")
    return messages, None if tools is _MISSING else tools


def _trim_to_last_assistant_turn(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            return messages[: index + 1]
    return []


class TraceRecord(TypedDict):
    messages: list[dict[str, Any]]
    tools: Any
    # Older Agent recorders do not emit request ids; the loader normalizes them to an empty list.
    request_ids: list[str]


def _load_train_trace_segments(
    artifacts: dict[str, Any], *, require_turn_provenance: bool = False
) -> list[TraceRecord]:
    trace = _load_messages_artifact(artifacts)
    if not trace:
        raise ValueError("Agent artifacts must contain at least one messages trace segment.")
    segments: list[TraceRecord] = []
    for segment in trace:
        if not isinstance(segment, dict):
            raise TypeError("Agent messages trace segment must be a dict.")
        messages, tools = _validate_trace_segment(segment, require_tools=True)
        messages = _trim_to_last_assistant_turn(messages)
        if not messages:
            continue
        if require_turn_provenance and any(old["messages"] == messages and old["tools"] == tools for old in segments):
            # A cancelled retry may relocate the same turn; provenance still requires one unique record.
            raise ValueError("Provenance requires a unique messages/tools record")
        segments.append({"messages": messages, "tools": tools, "request_ids": segment.get("request_ids", [])})
    return segments


def _trace_arguments_key(arguments: Any) -> tuple[bool, str]:
    """Normalize complete JSON objects for comparison, never repair a failed
    call."""

    def unique_object(pairs):
        result = {}
        for name, value in pairs:
            if name in result:
                raise ValueError("Duplicate tool argument key")
            result[name] = value
        return result

    try:
        value = {} if arguments is None or arguments == "" else arguments
        if isinstance(value, str):
            value = json.loads(value, object_pairs_hook=unique_object)
        if isinstance(value, dict):
            return True, json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        pass
    return False, json.dumps(arguments, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _trace_message_key(message: dict[str, Any], *, ignore_reasoning: bool = False) -> str:
    """Project semantic fields; only terminal echo comparison ignores
    reasoning."""
    fields: tuple[str, ...] = ("role", "content", "tool_calls", "tool_call_id", "name")
    if not ignore_reasoning:
        fields += ("reasoning_content", "reasoning")
    projected = {name: message[name] for name in fields if message.get(name) is not None}
    content = projected.get("content")
    if isinstance(content, list) and all(
        isinstance(block, dict) and block.get("type") == "text" and set(block) <= {"type", "text", "cache_control"}
        for block in content
    ):
        content = "".join(block.get("text", "") for block in content)
    if content is None or isinstance(content, str) and not content.strip():
        projected.pop("content", None)
    else:
        projected["content"] = content
    calls = projected.get("tool_calls")
    if calls is None or calls == []:
        projected.pop("tool_calls", None)
    elif isinstance(calls, list):
        normalized = []
        for call in calls:
            if not isinstance(call, dict):
                normalized.append(call)
                continue
            item = {name: call[name] for name in ("id", "type", "function") if call.get(name) is not None}
            function = item.get("function")
            if isinstance(function, dict):
                item["function"] = {
                    "name": function.get("name"),
                    "arguments": _trace_arguments_key(function.get("arguments")),
                }
            normalized.append(item)
        projected["tool_calls"] = normalized
    return json.dumps(projected, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _trace_tool_signatures(message: dict[str, Any]) -> set[tuple[str, str]]:
    """Identify valid actions by name and arguments, independently of wire
    IDs."""
    signatures = set()
    calls = message.get("tool_calls")
    for call in calls if isinstance(calls, list) else []:
        if not isinstance(call, dict) or call.get("type", "function") != "function":
            continue
        function = call.get("function")
        if not isinstance(function, dict) or not isinstance(function.get("name"), str) or not function["name"]:
            continue
        valid, arguments = _trace_arguments_key(function.get("arguments"))
        if valid:
            signatures.add((function["name"], arguments))
    return signatures


def _select_train_trace_segments(
    segments: list[TraceRecord], *, enabled: bool = False
) -> tuple[list[TraceRecord], dict[str, Any]]:
    """Omit uniquely replaced terminal branches without changing trace records.

    Records are in recorder observation order within one completed Agent. Preserve ambiguous siblings and actions still
    echoed anywhere in later history; splitting or repairing an action is not a complete withdrawal.
    """
    retracted: list[dict[str, int]] = []
    removed: set[int] = set()
    if enabled:
        terminal_by_prefix: dict[tuple[str, int, str], list[int]] = {}
        prefixes: list[tuple[str, list[str]]] = []
        terminal_keys = []
        terminal_actions = []
        for index, record in enumerate(segments):
            messages = record["messages"]
            tools_key = json.dumps(record["tools"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            hashes = [""]
            for message in messages:
                hashes.append(hashlib.sha256((hashes[-1] + "\0" + _trace_message_key(message)).encode()).hexdigest())
            prefixes.append((tools_key, hashes))
            terminal_keys.append(_trace_message_key(messages[-1], ignore_reasoning=True))
            terminal_actions.append(_trace_tool_signatures(messages[-1]))
            terminal_by_prefix.setdefault((tools_key, len(messages) - 1, hashes[-2]), []).append(index)

        for new_index, record in enumerate(segments):
            messages = record["messages"]
            tools_key, hashes = prefixes[new_index]
            # Last positions avoid building a quadratic list of suffix sets.
            last_action_positions = {}
            for position, message in enumerate(messages[:-1]):
                if message.get("role") == "assistant":
                    for signature in _trace_tool_signatures(message):
                        last_action_positions[signature] = position
            for position in range(1, len(messages) - 1):
                candidates = terminal_by_prefix.get((tools_key, position, hashes[position]), [])
                if len(candidates) != 1:
                    continue
                old_index = candidates[0]
                if old_index >= new_index or old_index in removed:
                    continue
                if terminal_keys[old_index] == _trace_message_key(messages[position], ignore_reasoning=True):
                    continue
                # Includes position itself, excludes the final new generation.
                if any(last_action_positions.get(action, -1) >= position for action in terminal_actions[old_index]):
                    continue
                removed.add(old_index)
                retracted.append(
                    {
                        "segment_index": old_index,
                        "replacement_segment_index": new_index,
                        "shared_prefix_messages": position,
                    }
                )
    retained = [index for index in range(len(segments)) if index not in removed]
    return [segments[index] for index in retained], {
        "enabled": enabled,
        "input_segment_count": len(segments),
        "retained_segment_indices": retained,
        "retracted": retracted,
    }


def _load_eval_trace_segment(artifacts: dict[str, Any]) -> tuple[list[dict[str, Any]], Any]:
    trace = _load_messages_artifact(artifacts, required=False)
    if not trace:
        return [], None
    segment = trace[-1]
    if not isinstance(segment, dict):
        raise TypeError("Agent messages trace segment must be a dict.")
    messages = segment.get("messages") or []
    tools = segment.get("tools")
    if not isinstance(messages, list):
        raise TypeError("Agent messages trace must be a list.")
    if not all(isinstance(message, dict) for message in messages):
        raise TypeError("Agent messages trace must contain only dict messages.")
    return messages, tools


def _load_messages_artifact(artifacts: dict[str, Any], *, required: bool = True) -> list[dict[str, Any]] | None:
    if "messages" not in artifacts:
        if required:
            raise ValueError("Agent artifacts must contain 'messages'.")
        return None
    trace = artifacts["messages"]
    if not isinstance(trace, list):
        raise TypeError("Agent artifact 'messages' must be a list.")
    return trace


def _response_message(artifacts: dict[str, Any], *, required: bool) -> dict[str, Any]:
    if "response_message" not in artifacts:
        if required:
            raise KeyError("Agent artifacts must contain 'response_message'.")
        return {}
    response_message = artifacts["response_message"]
    if not isinstance(response_message, dict):
        raise TypeError("Agent artifact 'response_message' must be a dict.")
    return response_message


def _response_text(response_message: dict[str, Any]) -> str:
    content = response_message.get("content")
    if content is None:
        return ""
    if not isinstance(content, str):
        raise TypeError("Agent response_message['content'] must be a string.")
    return content


def _finish_info(response_message: dict[str, Any]) -> dict[str, Any] | None:
    finish_info = response_message.get("finish_info")
    if finish_info is None:
        return None
    if not isinstance(finish_info, dict):
        raise TypeError("Agent response_message['finish_info'] must be a dict.")
    return finish_info or None


def _to_json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, ensure_ascii=False, default=str))


def _selected_agent(item: AgentRolloutItem) -> dict[str, Any] | None:
    if item.infer.agent is None:
        return None
    return item.infer.agent.model_dump(mode="json")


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


class AgentInSandboxLoopConfig(AgentLoopConfig):
    """Run a sandbox agent runner from ``RolloutState.extra_fields``.

    The tb2-rl tokenize function stores an :class:`AgentRolloutItem` in
    ``rollout_state.extra_fields["rollout_item"]``.  This loop executes that
    item's sandbox pipeline, then converts the resulting task reward and agent
    transcript back into the standard ``RolloutState`` fields consumed by the
    replay buffer/trainer.

    ``dispatch_mode="ray_task"`` moves the complete Runner (sandbox creation,
    preparation, Agent execution, judging and cleanup) to a CPU Ray worker with
    a separate event loop. ``local`` preserves existing execution by default.
    ``trial_cpus`` reserves Ray CPU credits per running Trial outside model
    placement groups; it does not reserve physical cores or enlarge the cluster.
    Provision enough unreserved credits for the intended concurrency. Workers
    need pipeline imports, environment and task paths through the Ray job/actor
    runtime environment; later parent ``os.environ`` changes are not forwarded.
    Pipelines in Ray mode must be declarative configs or import paths to configs,
    not preconstructed clients. No GPU is requested and automatic task replay is
    disabled. Cancellation waits for cooperative Runner cleanup; worker/node
    failure still requires external sandbox recovery.

    ``train_on_timeout`` keeps rollouts that failed with an entry timeout as
    ``COMPLETED`` samples built from their finished turns, using
    ``timeout_reward`` as the fixed reward. The training benefit depends on the
    group still having at least two reward-bearing samples; otherwise the
    group-relative advantage is zero for the kept sample.
    """

    dispatch_mode: Literal["local", "ray_task"] = "local"
    trial_cpus: float = Field(default=1, gt=0)
    max_concurrent_samples: int | None = None
    train_on_timeout: bool = False
    timeout_reward: float = -1.0
    mode: Literal["train", "eval"] = "train"
    glm_tool_protocol_mode: GLMToolProtocolMode = "off"
    requires_rollout_proxy: bool = True
    require_turn_provenance: bool = False
    retire_route_on_completion: bool = False
    # Optional recipe policy; ordinary sandbox filtering keeps upstream semantics.
    min_valid_attempts: int | None = Field(default=None, ge=1)
    enable_last_assistant_rollback: bool = False

    def build_local(
        self, rollout_controller: RolloutController | None = None, judger: Judger | None = None, logger=None
    ) -> AgentInSandboxLoop:
        return AgentInSandboxLoop(
            rollout_ctl=rollout_controller,
            hf_checkpoint=self.hf_checkpoint,
            sample_params=self.sample_params,
            judger=judger,
            logger=logger,
            max_concurrent_samples=self.max_concurrent_samples,
            train_on_timeout=self.train_on_timeout,
            timeout_reward=self.timeout_reward,
            mode=self.mode,
            glm_tool_protocol_mode=self.glm_tool_protocol_mode,
            require_turn_provenance=self.require_turn_provenance,
            retire_route_on_completion=self.retire_route_on_completion,
            min_valid_attempts=self.min_valid_attempts,
            dispatch_mode=self.dispatch_mode,
            trial_cpus=self.trial_cpus,
            enable_last_assistant_rollback=self.enable_last_assistant_rollback,
        )


class AgentInSandboxLoop(AgentLoop):
    require_turn_provenance: bool = False
    retire_route_on_completion: bool = False
    tool_detector: GLMToolDetector | None = None

    def __init__(
        self,
        rollout_ctl: RolloutController | None = None,
        hf_checkpoint: str | None = None,
        sample_params: SampleParams | None = None,
        judger: Judger | None = None,
        logger=None,
        max_concurrent_samples: int | None = None,
        train_on_timeout: bool = False,
        timeout_reward: float = -1.0,
        mode: Literal["train", "eval"] = "train",
        require_turn_provenance: bool = False,
        retire_route_on_completion: bool = False,
        min_valid_attempts: int | None = None,
        dispatch_mode: Literal["local", "ray_task"] = "local",
        trial_cpus: float = 1,
        enable_last_assistant_rollback: bool = False,
        glm_tool_protocol_mode: GLMToolProtocolMode = "off",
    ):
        if hf_checkpoint is None:
            raise ValueError("hf_checkpoint must be provided for AgentInSandboxLoop.")
        super().__init__(rollout_ctl, sample_params, hf_checkpoint, judger, logger)
        self.max_concurrent_samples = max_concurrent_samples
        self.train_on_timeout = train_on_timeout
        self.timeout_reward = timeout_reward
        self._sample_semaphore = asyncio.Semaphore(max_concurrent_samples) if max_concurrent_samples else None
        self.mode = mode
        self.glm_tool_protocol_mode: GLMToolProtocolMode = glm_tool_protocol_mode
        self.tool_detector = (
            GLMToolDetector(self.tokenizer) if glm_tool_protocol_mode != "off" and mode == "train" else None
        )
        self.require_turn_provenance = require_turn_provenance
        self.retire_route_on_completion = retire_route_on_completion
        if min_valid_attempts is not None and min_valid_attempts < 1:
            raise ValueError("min_valid_attempts must be positive")
        self.min_valid_attempts = min_valid_attempts
        self._execute_trial = build_trial_executor(dispatch_mode, trial_cpus)
        self.enable_last_assistant_rollback = enable_last_assistant_rollback

    async def generate_group(self, rollout_state: list[RolloutState], **kwargs) -> list[RolloutState]:
        async def generate_one(state: RolloutState) -> list[RolloutState]:
            if self._sample_semaphore is None:
                samples = await self.generate_sample(state)
            else:
                async with self._sample_semaphore:
                    samples = await self.generate_sample(state)
            return [await self._teacher_scorer.on_sample_ready(sample) for sample in samples]

        for state in rollout_state:
            state.sample_params = self.sample_params
        # Cancellation must reach every sample and wait for all Runner.finally cleanups before this group ends.
        sample_groups = await await_cancellable_tasks(generate_one(state) for state in rollout_state)
        samples = [sample for sample_group in sample_groups for sample in sample_group]
        kept = _drop_failed_train_samples(samples, self.mode, self.min_valid_attempts)
        if kept is not samples:
            kept_sessions = {sample.session_id for sample in kept if sample.session_id is not None}
            dropped = []
            for sample in samples:
                if sample.status != Status.FAILED:
                    continue
                if sample.session_id in kept_sessions:
                    # 该 SID 的 trace 仍有持有者，只解除失败样本的 routed-expert 引用。
                    sample.routed_experts = None
                    discard_rollout_state(sample)
                else:
                    dropped.append(sample)
            # Only sessions with no surviving owner can leave the trace store here.
            if dropped:
                await await_owned_operation(release_and_discard_rollout_groups([dropped]))
        samples = maybe_filter_invalid_sample(kept, self.is_valid_sample_fn, self.logger)
        samples = await self._teacher_scorer.on_group_ready(samples)
        return self.canonicalize_train_fields(samples)

    def canonicalize_train_fields(self, group: list[RolloutState]) -> list[RolloutState]:
        """Validate trace-backed full sequences and skip eval-only states."""
        full_sequence_states = [
            state for state in group if state.status == Status.COMPLETED and state.input_ids is not None
        ]
        super().canonicalize_train_fields(full_sequence_states)
        return group

    # NOTE: A single sandbox session may yield multiple trainable segments, so this returns a list
    # rather than the base class's single RolloutState. The base contract is never exercised for
    # this loop (generate_group is the only entry point), so we override the return type here.
    async def generate_sample(  # type: ignore[override]
        self, rollout_state: RolloutState, **kwargs
    ) -> list[RolloutState]:
        try:
            rollout_item = rollout_state.extra_fields["rollout_item"].model_copy(deep=True)
            if rollout_state.session_id is None:
                rollout_state.session_id = uuid.uuid4().int
            rollout_item.uid = rollout_state.session_id
            rollout_item.group_id = rollout_state.group_id
            result = await self._run_item(rollout_item)
            return await self._build_rollout_states(rollout_state, result)
        except Exception as exc:
            rollout_state.status = Status.COMPLETED if self.mode == "eval" else Status.FAILED
            rollout_state.finish_reason = "error"
            if self.mode == "eval":
                rollout_state.reward = {"score": 0.0}
                rollout_state.response = ""
                rollout_state.extra_fields["agent_status"] = "exception"
            rollout_state.error_msg = f"{type(exc).__name__}: {exc}"
            self.logger.error(f"[AgentInSandboxLoop] failed: {exc}\n{traceback.format_exc()}")
            return [rollout_state]
        finally:
            # This loop returns terminal Agent executions, never partial continuations. Retire HTTP ownership after
            # runner completion/cancellation, independently of later filtering or replay consumption; the trace stays
            # owned by completed segments and training consumers.
            if (
                self.retire_route_on_completion
                and self.rollout_ctl is not None
                and rollout_state.session_id is not None
            ):
                await cast(Any, self.rollout_ctl.retire_route_sessions).remote([str(rollout_state.session_id)])

    async def _run_item(self, item: AgentRolloutItem) -> AgentRolloutItem:
        return await self._execute_trial(item)

    async def _build_rollout_states(self, rollout_state: RolloutState, item: AgentRolloutItem) -> list[RolloutState]:
        if self.mode == "eval":
            self._fill_eval_rollout_state(rollout_state, item)
            return [rollout_state]

        # agentic trace 只保存模型实际消费的纯文本 token；train_prompt_ids（VLM 扩充版
        # prompt）一旦存在，trace input_ids 无法与多模态 prompt 对齐，宁可快速失败也不
        # 静默产出错位训练字段。
        assert "train_prompt_ids" not in rollout_state.extra_fields, (
            f"Agentic trace rollout does not support multimodal samples, rollout_id={rollout_state.rollout_id}"
        )

        response_message = _response_message(item.artifacts, required=item.status == RolloutStatus.COMPLETED)
        rollout_state.status = Status.COMPLETED if item.status == RolloutStatus.COMPLETED else Status.FAILED
        rollout_state.finish_reason = str(
            response_message.get("finish_reason") or ("stop" if item.status == RolloutStatus.COMPLETED else "error")
        )
        rollout_state.reward = _extract_reward_payload(item)
        rollout_state.extra_fields["origin_data_source"] = item.data_source
        rollout_state.extra_fields["agent_status"] = item.status.value
        rollout_state.extra_fields["agent_sandbox_env_id"] = item.infer.sandbox_env_id
        selected_agent = _selected_agent(item)
        if selected_agent is not None:
            rollout_state.extra_fields["agent_name"] = selected_agent.get("name")
            rollout_state.extra_fields["agent_selected"] = _to_json_safe(selected_agent)
        rollout_state.extra_fields["agent_judgers"] = {
            name: record.model_dump(mode="json") for name, record in item.judgers.items()
        }
        finish_info = _finish_info(response_message)
        if finish_info:
            rollout_state.extra_fields["agent_finish_info"] = finish_info
        if item.error is not None:
            rollout_state.error_msg = f"{item.error.stage}/{item.error.category}: {item.error.message}"
        if item.status != RolloutStatus.COMPLETED:
            rollout_state.extra_fields["agent_artifacts"] = _to_json_safe(item.artifacts)
            timeout_state = await self._try_keep_timeout_sample(rollout_state, item)
            return [timeout_state or rollout_state]

        segments = _load_train_trace_segments(item.artifacts, require_turn_provenance=self.require_turn_provenance)
        segments, trace_selection = _select_train_trace_segments(segments, enabled=self.enable_last_assistant_rollback)
        if not segments:
            raise ValueError("Agent artifacts must contain at least one trainable messages trace.")

        rollout_states: list[RolloutState] = []
        trace_store = get_store()
        for segment_index, record in enumerate(segments):
            messages, tools = record["messages"], record["tools"]
            segment_state = rollout_state.model_copy(deep=True)
            segment_state.extra_fields["agent_messages"] = messages
            segment_state.extra_fields["agent_tools"] = tools
            segment_state.extra_fields["agent_tool_calls"] = _count_tool_calls(messages)
            segment_state.extra_fields["agent_trace_segment_index"] = segment_index
            segment_state.extra_fields["agent_trace_segment_count"] = len(segments)
            segment_state.extra_fields["agent_session_id"] = rollout_state.session_id

            text = self.tokenizer.apply_chat_template(
                canonicalize_messages_for_chat_template(messages),
                tools=tools,
                tokenize=False,
                add_generation_prompt=False,
            )
            prompt_text = text[:-1] if text.endswith("\n") else text
            data = await trace_store.export_training_trace.remote(
                str(rollout_state.session_id),
                prompt_text,
                expected_request_ids=record["request_ids"] if self.require_turn_provenance else None,
                require_routed_experts=self.require_routed_experts,
                include_tool_turns=self.tool_detector is not None,
            )
            segment_state.input_ids = data["input_ids"]
            segment_state.labels = data["labels"]
            # prompt_ids/response_ids both come from the trace: the session's initial prompt
            # segment and the contiguous suffix after it (tool-result tokens included), so
            # input_ids == prompt_ids + response_ids holds. Dataset-side prompt_ids is not used
            # because agent requests render with system/tools.
            segment_state.prompt_ids = list(data["prompt_ids"])
            segment_state.response_ids = list(data["response_ids"])
            if self.require_turn_provenance:
                # The trace owns the real prompt and a complete suffix version per token, including tool/history
                # positions the model did not generate in this window.
                segment_state.response_model_steps = data["response_model_steps"]
                segment_state.extra_fields["request_ids"] = data["request_ids"]
            segment_state.logprobs = data["logprobs"]
            # ``routed_experts`` is a per-node list for a MoE trace or ``None`` for a dense one; trace_store's
            # ``_resolve_routed_experts`` already enforces the all-or-nothing invariant (a trace mixing MoE turns with
            # missing-expert turns raises there and the sample is dropped as FAILED), so we pass it through as-is.
            # TODO(incomplete): a MoE run that produced routed experts for *no* node collapses to ``None`` here and is
            # indistinguishable from a dense trace; catching that would need the MoE-vs-dense signal the loop lacks
            # (session_server gates on ``enable_return_routed_experts``).
            segment_state.routed_experts = data["routed_experts"]
            segment_state.routed_experts_shared = data.get("routed_experts_shared", False)
            if self.tool_detector is not None:
                segment_state.set_training_fields(
                    input_ids=segment_state.input_ids, labels=segment_state.labels, logprobs=segment_state.logprobs
                )
                apply_glm_tool_protocol(
                    segment_state,
                    tool_turns=data["tool_turns"],
                    tool_detector=self.tool_detector,
                    mask_errors=self.glm_tool_protocol_mode == "mask",
                )
            if segment_state.response_ids:
                segment_state.response = self.tokenizer.decode(segment_state.response_ids)
            else:
                segment_state.response = _response_text(response_message)
            rollout_states.append(segment_state)

        rollout_states[0].extra_fields["agent_artifacts"] = _to_json_safe(item.artifacts)
        rollout_states[0].extra_fields["agent_trace_selection"] = trace_selection
        return rollout_states

    async def _fill_timeout_rollout_state(self, rollout_state: RolloutState) -> RolloutState:
        """Mark a timed-out sample trainable using its finished turns.

        Marks the sample ``COMPLETED`` with ``finish_reason`` ``"timeout"`` and
        a fixed reward. The caller falls back to the regular FAILED handling
        when no trainable turn exists.

        Args:
            rollout_state (RolloutState): The timed-out rollout state.

        Returns:
            RolloutState: The rollout state filled with the partial trace.
        """
        if rollout_state.session_id is None:
            raise ValueError("session_id is missing on the timed-out sample")
        data = await get_store().export_partial_training_trace.remote(
            str(rollout_state.session_id), include_tool_turns=self.tool_detector is not None
        )
        input_ids = data["input_ids"]
        labels = data["labels"]
        if len(input_ids) < 2 or all(label == -100 for label in labels):
            raise ValueError("partial trace carries no trainable token")

        rollout_state.input_ids = input_ids
        rollout_state.labels = labels
        # 与正常路径一致：prompt_ids/response_ids 都取自 trace（会话初始 prompt 段 + 其后的
        # 连续后缀），恢复 input_ids == prompt_ids + response_ids，不依赖 dataset 侧渲染。
        rollout_state.prompt_ids = list(data["prompt_ids"])
        rollout_state.response_ids = list(data["response_ids"])
        rollout_state.logprobs = data["logprobs"]
        rollout_state.routed_experts = data["routed_experts"]
        rollout_state.routed_experts_shared = data.get("routed_experts_shared", False)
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
        rollout_state.response = (
            self.tokenizer.decode(rollout_state.response_ids) if rollout_state.response_ids else ""
        )
        rollout_state.extra_fields["agent_session_id"] = rollout_state.session_id
        # Trace-side count is source-of-truth: it only counts the turns actually
        # exported (and trained). ``None`` means legacy nodes without the field.
        rollout_state.extra_fields["agent_tool_calls"] = data.get("tool_call_count")
        rollout_state.status = Status.COMPLETED
        rollout_state.finish_reason = "timeout"
        rollout_state.reward = {"score": self.timeout_reward}
        return rollout_state

    async def _try_keep_timeout_sample(
        self, rollout_state: RolloutState, item: AgentRolloutItem
    ) -> RolloutState | None:
        if not (self.train_on_timeout and item.error is not None and item.error.category in _TIMEOUT_ERROR_CATEGORIES):
            return None
        try:
            timeout_state = await self._fill_timeout_rollout_state(rollout_state)
        except Exception as exc:
            self.logger.warning(
                f"[AgentInSandboxLoop] failed to keep timed-out sample trainable "
                f"(rollout_id={rollout_state.rollout_id}): {exc}",
                exc_info=True,
            )
            return None
        timeout_state.extra_fields["agent_status"] = "timeout"
        return timeout_state

    def _fill_eval_rollout_state(self, rollout_state: RolloutState, item: AgentRolloutItem) -> None:
        is_success = item.status == RolloutStatus.COMPLETED
        response_message = _response_message(item.artifacts, required=is_success)
        rollout_state.status = Status.COMPLETED
        rollout_state.finish_reason = str(response_message.get("finish_reason") or ("stop" if is_success else "error"))
        rollout_state.reward = {"score": item.reward if is_success and item.reward is not None else 0.0}
        rollout_state.input_ids = None
        rollout_state.labels = None
        rollout_state.response_ids = None
        rollout_state.logprobs = None
        rollout_state.routed_experts = None
        rollout_state.response_model_steps = None
        rollout_state.extra_fields["origin_data_source"] = item.data_source
        rollout_state.extra_fields["agent_status"] = item.status.value
        selected_agent = _selected_agent(item)
        if selected_agent is not None:
            rollout_state.extra_fields["agent_name"] = selected_agent.get("name")
            rollout_state.extra_fields["agent_selected"] = _to_json_safe(selected_agent)
        rollout_state.extra_fields["agent_artifacts"] = _to_json_safe(item.artifacts)
        rollout_state.extra_fields["agent_judgers"] = {
            name: record.model_dump(mode="json") for name, record in item.judgers.items()
        }
        if item.error is not None:
            rollout_state.error_msg = f"{item.error.stage}/{item.error.category}: {item.error.message}"

        rollout_state.response = _response_text(response_message)
        finish_info = _finish_info(response_message)
        if finish_info:
            rollout_state.extra_fields["agent_finish_info"] = finish_info
        if not is_success:
            return

        messages, tools = _load_eval_trace_segment(item.artifacts)
        if messages:
            rollout_state.extra_fields["agent_messages"] = messages
            rollout_state.extra_fields["agent_tools"] = tools
            rollout_state.extra_fields["agent_tool_calls"] = _count_tool_calls(messages)
