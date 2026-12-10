"""Conservative #2327 selection, shared by legacy and observed Trie exports."""

import hashlib
import json
from typing import Any, TypedDict


class TraceRecord(TypedDict):
    messages: list[dict[str, Any]]
    tools: Any
    # Older Agent recorders do not emit request ids; the loader normalizes them to an empty list.
    request_ids: list[str]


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
            terminal = messages[-1] if messages and messages[-1].get("role") == "assistant" else {}
            terminal_keys.append(_trace_message_key(terminal, ignore_reasoning=True))
            terminal_actions.append(_trace_tool_signatures(terminal))
            if terminal:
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
