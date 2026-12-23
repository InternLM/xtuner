# Copyright (c) OpenMMLab. All rights reserved.
# The tool prompt below is from DeepSeek-V4.1-Flash encoding/encoding.py.
# MIT License
#
# Copyright (c) 2023 DeepSeek
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""DeepSeek-V4.1 tool schemas, DSML calls and ordered tool results for SFT."""

import json
import re
from collections.abc import Iterator, Mapping
from itertools import groupby
from typing import Any

from .literal_tokens import append_literal


# Official encoding.py preserves these eight visual grounding markers in assistant outputs and arguments.
GROUNDING_TOKENS = (
    "<｜/polygon｜>",
    "<｜polygon｜>",
    "<｜/point｜>",
    "<｜point｜>",
    "<｜/box｜>",
    "<｜box｜>",
    "<｜/ref｜>",
    "<｜ref｜>",
)
_GROUNDING_PATTERN = re.compile("|".join(re.escape(token) for token in GROUNDING_TOKENS))


def append_assistant_literal(text: str, value: str, spans: list[tuple[int, int]] | None, offset: int = 0) -> str:
    """Append an assistant data field like official ``_assistant_content``: literal except for grounding tokens."""
    if spans is not None and value:
        base = offset + len(text)
        cursor = 0
        for match in _GROUNDING_PATTERN.finditer(value):
            if match.start() > cursor:
                spans.append((base + cursor, base + match.start()))
            cursor = match.end()
        if cursor < len(value):
            spans.append((base + cursor, base + len(value)))
    return text + value


# Keep whitespace, Unicode and JSON key order identical to the published prompt.
_TOOL_PROMPT = (
    "## Tools\n"
    "\n"
    "You have access to a set of tools to help answer the user's question. You can invoke tools by "
    'writing a "<｜DSML｜ calls>" block like the following:\n'
    "\n"
    "<｜DSML｜ calls>\n"
    '<｜DSML｜ invoke name="$TOOL_NAME">\n'
    '<｜DSML｜ parameter name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</｜DSML｜ parameter>'
    "\n"
    "...\n"
    "</｜DSML｜ invoke>\n"
    '<｜DSML｜ invoke name="$TOOL_NAME2">\n'
    "...\n"
    "</｜DSML｜ invoke>\n"
    "</｜DSML｜ calls>\n"
    "\n"
    'String parameters should be specified as is and set `string="true"`. For all other types '
    '(numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.\n'
    "\n"
    "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning "
    "inside <think>...</think> BEFORE any tool calls or final response.\n"
    "\n"
    "Otherwise, output directly after </think> with tool calls or final response.\n"
    "\n"
    "### Available Tool Schemas\n"
    "\n"
    "{schemas}\n"
    "\n"
    "You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls."
    "\n"
)


def render_tool_schemas(
    tools: list[dict[str, Any]], *, literal_spans: list[tuple[int, int]] | None = None, offset: int = 0
) -> str:
    """Render OpenAI function definitions in the system prompt.

    Args:
        tools (list[dict[str, Any]]): Tools in declaration order.
        literal_spans (list[tuple[int, int]] | None): Collect the ranges of user-provided fields.
        offset (int): Number of characters preceding the block within the same piece.

    Returns:
        str: The protocol instructions and one JSON schema per line.
    """
    schemas = []
    for tool in tools:
        function = _function(tool)
        namespace = function.pop("namespace", None)
        if isinstance(namespace, dict) and namespace.get("description"):
            function["description"] = namespace["description"] + "\n" + (function.get("description") or "")
        schemas.append(json.dumps(function, ensure_ascii=False))
    prefix, suffix = _TOOL_PROMPT.split("{schemas}")
    return append_literal(prefix, "\n".join(schemas), literal_spans, offset) + suffix


def render_tool_calls(
    calls: list[dict[str, Any]], *, literal_spans: list[tuple[int, int]] | None = None, offset: int = 0
) -> str:
    """Render the assistant's calls, including their leading blank line.

    Args:
        calls (list[dict[str, Any]]): OpenAI function calls.
        literal_spans (list[tuple[int, int]] | None): Collect the ranges of user-provided fields.
        offset (int): Number of characters preceding the block within the same piece.

    Returns:
        str: A V4.1 DSML block or the empty string.
    """
    if not calls:
        return ""
    text = "\n\n<｜DSML｜ calls>"
    for call in calls:
        function = _function(call)
        if "arguments" not in function:
            raise ValueError("A DeepSeek-V4.1 tool call needs function.arguments")
        text += '\n<｜DSML｜ invoke name="'
        # Match official encoding.py: tool name stays literal; parameter keys/values keep grounding IDs.
        text = append_literal(text, function["name"], literal_spans, offset) + '">\n'
        for i, (name, value) in enumerate(_arguments(function["arguments"]).items()):
            if i:
                text += "\n"
            text += '<｜DSML｜ parameter name="'
            text = append_assistant_literal(text, str(name), literal_spans, offset)
            is_string = isinstance(value, str)
            text += f'" string="{str(is_string).lower()}">'
            value = value if is_string else json.dumps(value, ensure_ascii=False)
            text = append_assistant_literal(text, value, literal_spans, offset) + "</｜DSML｜ parameter>"
        # Even an empty argument list has a line of its own.
        text += "\n</｜DSML｜ invoke>"
    return text + "\n</｜DSML｜ calls>"


def merge_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group tool replies and consecutive user blocks without reordering media.

    Args:
        messages (list[dict[str, Any]]): Messages including any parallel calls and their replies.

    Returns:
        list[dict[str, Any]]: Messages with tool results in call order, without changing the input.
    """
    merged: list[dict[str, Any]] = []
    pending: list[str | None] = []
    for is_user, group in groupby(messages, key=lambda m: m["role"] in ("user", "tool")):
        if not is_user:
            for message in group:
                if message["role"] == "assistant":
                    if pending:
                        raise ValueError("Missing tool results before the next assistant turn")
                    # A final assistant call can be the completion being learned.
                    pending = _call_ids(message.get("tool_calls") or [])
                merged.append(message)
            continue
        # Match official encoding.py: a user message with task starts a new boundary (prev.task is None to merge).
        runs: list[tuple[list[dict[str, Any]], str | None]] = []
        for message in group:
            blocks = _user_blocks(message)
            task = message.get("task")
            if runs and runs[-1][1] is None and task is None:
                runs[-1][0].extend(blocks)
            else:
                runs.append((list(blocks), task))
        # Match pending tool results across the entire user/tool group before emitting task-split runs.
        slots = [
            (r_idx, b_idx)
            for r_idx, (content, _) in enumerate(runs)
            for b_idx, block in enumerate(content)
            if isinstance(block, Mapping) and block.get("type") == "tool_result"
        ]
        if slots or pending:
            results = _ordered_results(pending, [runs[r][0][b] for r, b in slots])
            for (r_idx, b_idx), result in zip(slots, results, strict=True):
                runs[r_idx][0][b_idx] = result
            pending = []
        for content, task in runs:
            entry: dict[str, Any] = {"role": "user", "content": content}
            if task is not None:
                entry["task"] = task
            merged.append(entry)
    return merged


def iter_content_parts(message: Mapping[str, Any]) -> Iterator[str | Mapping[str, Any]]:
    """Yield text and media in prompt order, including tool replies.

    Args:
        message (Mapping[str, Any]): A message after merging tool replies, or one nested tool result.

    Yields:
        str | Mapping[str, Any]: Text including separators, or an unmodified media block.
    """
    content = message.get("content_blocks", message.get("content", ""))
    if isinstance(content, str):
        yield content
        return
    if content is None:
        return
    if not isinstance(content, list):
        raise ValueError("Expected a string or a list of content blocks")
    for index, block in enumerate(content):
        if index:
            yield "\n\n"
        if isinstance(block, str) and message.get("type") == "tool_result":
            yield block
            continue
        if not isinstance(block, Mapping):
            raise NotImplementedError(
                f"DeepSeek-V4.1 chat template renders text and image blocks, got a {type(block).__name__}"
            )
        if block.get("type") == "text":
            text = block.get("text") or ""
            if not isinstance(text, str):
                raise ValueError("Expected a string in a text block")
            yield text
        elif block.get("type") == "tool_result" and message.get("role") == "user":
            yield "<tool_result>"
            yield from iter_content_parts(block)
            yield "</tool_result>"
        else:
            yield block


def _tool_id(value: Any, fallback: Any) -> str | None:
    if value is None:
        value = fallback
    elif fallback is not None and fallback != value:
        raise ValueError("Conflicting tool call IDs")
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("A tool call ID must be a nonempty string")
    return value


def _call_ids(calls: list[dict[str, Any]]) -> list[str | None]:
    ids: list[str | None] = []
    for call in calls:
        if not isinstance(call, Mapping) or not isinstance(call.get("function"), Mapping):
            raise ValueError("Expected an OpenAI function call")
        ids.append(_tool_id(call.get("id"), call["function"].get("id")))
    named = [key for key in ids if key is not None]
    if len(set(named)) != len(named):
        raise ValueError("Duplicate tool call ID")
    return ids


def _ordered_results(calls: list[str | None], results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not calls:
        raise ValueError("Tool result without a preceding assistant tool call")
    if len(calls) > 1 and None in calls:
        raise ValueError("Parallel tool calls require an ID for each call")
    unmatched = set(calls)
    by_id: dict[str | None, dict[str, Any]] = {}
    anonymous = None
    for result in results:
        key = _tool_id(result.get("tool_use_id"), result.get("tool_call_id"))
        # The release pairs an unnamed single call with a generated reply ID.
        if key is None or calls == [None]:
            if anonymous is not None:
                raise ValueError("Ambiguous tool results with missing tool_call_id")
            anonymous = result
        else:
            if key in by_id:
                raise ValueError(f"Duplicate tool result for {key!r}")
            if key not in unmatched:
                raise ValueError(f"Unknown tool_call_id {key!r}")
            by_id[key] = result
            unmatched.remove(key)
    # A legacy id-less reply is unambiguous only after matching all explicit IDs.
    if anonymous is not None:
        if len(unmatched) != 1:
            raise ValueError("Cannot infer a unique missing tool_call_id")
        by_id[unmatched.pop()] = anonymous
    if unmatched:
        raise ValueError("Missing tool results for one or more calls")
    return [by_id[key] for key in calls]


def _user_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message.get("content_blocks", message.get("content", ""))
    if message["role"] == "tool":
        key = _tool_id(message.get("tool_call_id"), message.get("tool_use_id"))
        # 一条 tool 消息可聚合多次调用的输出。先拆成独立结果，再统一按调用编号排文本和图片。
        if isinstance(content, list) and any(isinstance(entry, Mapping) and "output" in entry for entry in content):
            if key is not None and len(content) != 1:
                raise ValueError("A single tool_call_id cannot identify multiple outputs")
            results = []
            for entry in content:
                if not isinstance(entry, Mapping) or "output" not in entry:
                    raise ValueError("Each grouped tool result needs an output")
                entry_id = _tool_id(entry.get("id"), entry.get("tool_call_id"))
                result_id = _tool_id(entry_id, key)
                results.append({"type": "tool_result", "tool_use_id": result_id, "content": entry["output"]})
            return results
        return [{"type": "tool_result", "tool_use_id": key, "content": content}]
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        raise ValueError("Expected a string or a list of user content blocks")
    return content


def _function(tool: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(tool, Mapping) or tool.get("type", "function") != "function":
        raise ValueError("Expected an OpenAI function tool")
    if not isinstance(tool.get("function"), Mapping):
        raise ValueError("Tool is missing its function definition")
    function = {**tool["function"]}
    name = function.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError("Expected a tool name")
    if tool.get("namespace") is not None:
        function["namespace"] = tool["namespace"]
    namespace = function.get("namespace")
    if isinstance(namespace, dict):
        namespace = namespace.get("name")
    if namespace is not None and (not isinstance(namespace, str) or not namespace or "::" in namespace):
        raise ValueError(f"Invalid tool namespace: {namespace!r}")
    if "::" in name:
        prefix, _, bare = name.partition("::")
        if not prefix or not bare or "::" in bare or namespace not in (None, prefix):
            raise ValueError(f"Invalid or conflicting tool namespace for {name!r}")
    elif namespace is not None:
        function["name"] = f"{namespace}::{name}"
    return function


def _arguments(raw: Any) -> dict[str, Any]:
    value = raw
    for _ in range(2):
        if not isinstance(value, str):
            break
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            break
    return value if isinstance(value, dict) else {"arguments": raw}
