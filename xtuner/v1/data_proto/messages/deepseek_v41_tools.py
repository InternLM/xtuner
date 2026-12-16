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
from collections.abc import Iterator, Mapping
from itertools import groupby
from typing import Any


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


def render_tool_schemas(tools: list[dict[str, Any]]) -> str:
    """Render OpenAI function definitions in the system prompt.

    Args:
        tools (list[dict[str, Any]]): Tools in declaration order.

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
    return _TOOL_PROMPT.format(schemas="\n".join(schemas))


def render_tool_calls(calls: list[dict[str, Any]]) -> str:
    """Render the assistant's calls, including their leading blank line.

    Args:
        calls (list[dict[str, Any]]): OpenAI function calls.

    Returns:
        str: A V4.1 DSML block or the empty string.
    """
    if not calls:
        return ""
    lines = ["", "", "<｜DSML｜ calls>"]
    for call in calls:
        function = _function(call)
        if "arguments" not in function:
            raise ValueError("A DeepSeek-V4.1 tool call needs function.arguments")
        lines.append(f'<｜DSML｜ invoke name="{function["name"]}">')
        parameters = []
        for name, value in _arguments(function["arguments"]).items():
            is_string = isinstance(value, str)
            text = value if is_string else json.dumps(value, ensure_ascii=False)
            parameters.append(
                f'<｜DSML｜ parameter name="{name}" string="{str(is_string).lower()}">{text}</｜DSML｜ parameter>'
            )
        # Even an empty argument list has a line of its own.
        lines.extend(("\n".join(parameters), "</｜DSML｜ invoke>"))
    lines.append("</｜DSML｜ calls>")
    return "\n".join(lines)


def merge_tool_results(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group user blocks and put tool replies in call order.

    Args:
        messages (list[dict[str, Any]]): Messages including any parallel calls and their replies.

    Returns:
        list[dict[str, Any]]: Messages with tool results in call order, without changing the input.
    """
    merged: list[dict[str, Any]] = []
    order: dict[str, int] = {}
    for is_user, group in groupby(messages, key=lambda m: m["role"] in ("user", "tool")):
        if not is_user:
            for message in group:
                if message.get("tool_calls"):
                    order = _call_order(message["tool_calls"])
                merged.append(message)
            continue
        content = [block for message in group for block in _user_blocks(message)]
        # Only reorder results. Interleaved user text stays in place.
        indices = [i for i, b in enumerate(content) if isinstance(b, Mapping) and b.get("type") == "tool_result"]
        if len(indices) > 1 and order:
            results = sorted((content[i] for i in indices), key=lambda b: order.get(b.get("tool_use_id") or "", 0))
            for i, result in zip(indices, results, strict=True):
                content[i] = result
        merged.append({"role": "user", "content": content})
    return merged


def iter_content_parts(message: Mapping[str, Any]) -> Iterator[str]:
    """Yield text in prompt order, including tool replies.

    Args:
        message (Mapping[str, Any]): A message after merging tool replies, or one nested tool result.

    Yields:
        str: Text including separators and tool result delimiters.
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
        if not isinstance(block, Mapping):
            raise NotImplementedError(f"DeepSeek-V4.1 expects a content block, got a {type(block).__name__}")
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
            raise NotImplementedError(f"DeepSeek-V4.1 text SFT cannot render a {block.get('type')!r} block")


def _call_order(calls: list[dict[str, Any]]) -> dict[str, int]:
    order = {}
    for index, call in enumerate(calls):
        if not isinstance(call, Mapping) or not isinstance(call.get("function"), Mapping):
            raise ValueError("Expected an OpenAI function call")
        call_id = call.get("id") or call["function"].get("id")
        if call_id:
            order[call_id] = index
    return order


def _user_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    content = message.get("content_blocks", message.get("content", ""))
    if message["role"] == "tool":
        return [{"type": "tool_result", "tool_use_id": message.get("tool_call_id"), "content": content}]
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
