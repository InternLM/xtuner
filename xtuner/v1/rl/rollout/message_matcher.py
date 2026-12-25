"""只读消息等价层（I2/I3）。

在线续写、多模态衔接、离线回滚与方案 C 旧 Loop 导出共用同一套 MessageMatcher； 所有方法只返回 bool，绝不修改传入的消息或参数字典。
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal, Protocol


class MessageMatcher(Protocol):
    """可插拔消息等价协议（按 harness 注入，默认 StrictMessageMatcher）。"""

    def matches(self, stored: dict[str, Any], incoming: dict[str, Any]) -> bool: ...

    def tools_equal(self, stored: Any, incoming: Any) -> bool: ...


class _ForbiddenJson(ValueError):
    """JSON 中含重复键或非有限常量。"""


def _contains_non_finite(value: Any) -> bool:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, float):
            if not math.isfinite(item):
                return True
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return False


def _load_json_strict(raw: str) -> tuple[Literal["ok", "invalid", "forbidden"], Any]:
    """严格单层解析 JSON：拒绝重复键（含嵌套）与 NaN/Infinity/非有限浮点。"""
    duplicate = False

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal duplicate
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                duplicate = True
            out[key] = value
        return out

    def reject_constant(token: str) -> Any:
        raise _ForbiddenJson(token)

    try:
        value = json.loads(raw, object_pairs_hook=reject_duplicates, parse_constant=reject_constant)
    except _ForbiddenJson:
        return "forbidden", None
    except (ValueError, TypeError, RecursionError):
        return ("forbidden" if duplicate else "invalid"), None
    if duplicate or _contains_non_finite(value):
        return "forbidden", None
    return "ok", value


def _json_equal(left: Any, right: Any, *, preserve_key_order: bool = False) -> bool:
    """递归 JSON 值等价：显式区分 bool 与 int（避免 True == 1 / False == 0），按需递归保留 dict
    键序。"""
    if isinstance(left, bool) != isinstance(right, bool):
        return False
    if isinstance(left, dict) or isinstance(right, dict):
        if not isinstance(left, dict) or not isinstance(right, dict):
            return False
        if preserve_key_order:
            if list(left.keys()) != list(right.keys()):
                return False
        elif left.keys() != right.keys():
            return False
        return all(_json_equal(left[key], right[key], preserve_key_order=preserve_key_order) for key in left)
    if isinstance(left, (list, tuple)) or isinstance(right, (list, tuple)):
        if not isinstance(left, (list, tuple)) or not isinstance(right, (list, tuple)):
            return False
        return len(left) == len(right) and all(
            _json_equal(a, b, preserve_key_order=preserve_key_order) for a, b in zip(left, right)
        )
    return left == right


def _str_dict_equal(raw: str, mapping: dict[str, Any]) -> bool:
    state, parsed = _load_json_strict(raw)
    if state != "ok" or not isinstance(parsed, dict) or _contains_non_finite(mapping):
        return False
    return _json_equal(parsed, mapping, preserve_key_order=True)


def _call_type(call: dict[str, Any]) -> Any:
    call_type = call.get("type")
    return "function" if call_type is None else call_type


def _norm_tools(tools: Any) -> Any:
    """对齐 Jinja `{% if tools %}`：None 与空列表等价为空工具集。"""
    return None if tools is None or tools == [] else tools


class StrictMessageMatcher:
    """默认严格匹配器：只规范化 None/"" 与纯文本块列表，严格保留参数键序与字面量。"""

    def tools_equal(self, stored: Any, incoming: Any) -> bool:
        return _norm_tools(stored) == _norm_tools(incoming)

    def matches(self, stored: dict[str, Any], incoming: dict[str, Any]) -> bool:
        if stored.get("role") != incoming.get("role"):
            return False
        if stored.get("name") != incoming.get("name"):
            return False
        if stored.get("tool_call_id") != incoming.get("tool_call_id"):
            return False
        if stored.get("role") != "assistant":
            for field in ("reasoning_content", "reasoning"):
                if stored.get(field) != incoming.get(field):
                    return False
        if self._norm_content(stored) != self._norm_content(incoming):
            return False
        return self._tool_calls_equal(stored.get("tool_calls"), incoming.get("tool_calls"))

    def _norm_content(self, msg: dict[str, Any]) -> Any:
        content = msg.get("content")
        if content is None:
            return ""
        if isinstance(content, list):
            if all(
                isinstance(block, dict)
                and block.get("type") == "text"
                and set(block) <= {"type", "text", "cache_control"}
                and isinstance(block.get("text", ""), str)
                for block in content
            ):
                return "".join(block.get("text", "") for block in content)
            # 混合块列表中忽略 text 块上移动的 cache_control 断点，始终保持入参只读。
            return [
                {k: v for k, v in block.items() if k != "cache_control"}
                if isinstance(block, dict) and block.get("type") == "text" and "cache_control" in block
                else block
                for block in content
            ]
        return content

    def _tool_calls_equal(self, left: Any, right: Any) -> bool:
        left_calls = [] if left is None else left
        right_calls = [] if right is None else right
        if not isinstance(left_calls, list) or not isinstance(right_calls, list):
            return left_calls == right_calls
        if len(left_calls) != len(right_calls):
            return False
        for first, second in zip(left_calls, right_calls):
            if not isinstance(first, dict) or not isinstance(second, dict):
                if first != second:
                    return False
                continue
            if first.get("id") != second.get("id"):
                return False
            if _call_type(first) != _call_type(second):
                return False
            func_a = first.get("function") or {}
            func_b = second.get("function") or {}
            if not isinstance(func_a, dict) or not isinstance(func_b, dict):
                if func_a != func_b:
                    return False
                continue
            if func_a.get("name") != func_b.get("name"):
                return False
            name = func_a.get("name")
            tool_name = name if isinstance(name, str) else ""
            if not self._arguments_equal(tool_name, func_a.get("arguments"), func_b.get("arguments")):
                return False
        return True

    def _arguments_equal(self, tool_name: str, raw_a: Any, raw_b: Any) -> bool:
        if isinstance(raw_a, str) and isinstance(raw_b, str):
            # 自反性优先：逐字一致的原样回显直接命中，即使含重复键或非有限常量。
            return raw_a == raw_b
        if isinstance(raw_a, dict) and isinstance(raw_b, dict):
            if _contains_non_finite(raw_a) or _contains_non_finite(raw_b):
                return False
            return _json_equal(raw_a, raw_b, preserve_key_order=True)
        if isinstance(raw_a, str) and isinstance(raw_b, dict):
            return _str_dict_equal(raw_a, raw_b)
        if isinstance(raw_a, dict) and isinstance(raw_b, str):
            return _str_dict_equal(raw_b, raw_a)
        if _contains_non_finite(raw_a) or _contains_non_finite(raw_b):
            return False
        return _json_equal(raw_a, raw_b, preserve_key_order=True)


class ClaudeCodeMessageMatcher(StrictMessageMatcher):
    """面向 Claude Code harness 的显式只读宽松匹配器（J-07 白名单）。

    仅放行：助手纯空白正文等价；外层唯一键 JSON 键序重排与严格单层 json.loads() 等价转义；tool schema 显式等价默认值（Edit.replace_all=False）。
    """

    SCHEMA_DEFAULTS: dict[str, dict[str, Any]] = {
        "Edit": {"replace_all": False},
    }

    def _norm_content(self, msg: dict[str, Any]) -> Any:
        val = super()._norm_content(msg)
        if msg.get("role") == "assistant" and isinstance(val, str) and not val.strip():
            return ""
        return val

    def _with_defaults(self, tool_name: str, value: Any) -> Any:
        defaults = self.SCHEMA_DEFAULTS.get(tool_name)
        if not defaults or not isinstance(value, dict):
            return value
        out = dict(value)
        for key, default in defaults.items():
            out.setdefault(key, default)
        return out

    def _arguments_equal(self, tool_name: str, raw_a: Any, raw_b: Any) -> bool:
        if isinstance(raw_a, str) and isinstance(raw_b, str):
            if raw_a == raw_b:
                return True
            state_a, parsed_a = _load_json_strict(raw_a)
            state_b, parsed_b = _load_json_strict(raw_b)
            if "forbidden" in (state_a, state_b) or state_a != "ok" or state_b != "ok":
                return False
            return _json_equal(self._with_defaults(tool_name, parsed_a), self._with_defaults(tool_name, parsed_b))
        if isinstance(raw_a, dict) and isinstance(raw_b, dict):
            if _contains_non_finite(raw_a) or _contains_non_finite(raw_b):
                return False
            return _json_equal(self._with_defaults(tool_name, raw_a), self._with_defaults(tool_name, raw_b))
        if isinstance(raw_a, str) and isinstance(raw_b, dict):
            return self._str_dict_with_defaults_equal(tool_name, raw_a, raw_b)
        if isinstance(raw_a, dict) and isinstance(raw_b, str):
            return self._str_dict_with_defaults_equal(tool_name, raw_b, raw_a)
        if _contains_non_finite(raw_a) or _contains_non_finite(raw_b):
            return False
        return _json_equal(raw_a, raw_b)

    def _str_dict_with_defaults_equal(self, tool_name: str, raw: str, mapping: dict[str, Any]) -> bool:
        state, parsed = _load_json_strict(raw)
        if state != "ok" or not isinstance(parsed, dict) or _contains_non_finite(mapping):
            return False
        return _json_equal(self._with_defaults(tool_name, parsed), self._with_defaults(tool_name, mapping))


def matcher_name(matcher: MessageMatcher) -> str:
    """返回已解析 matcher 的稳定名称；ClaudeCode 继承自 Strict，需先判定子类。"""
    if isinstance(matcher, ClaudeCodeMessageMatcher):
        return "claude_code"
    if isinstance(matcher, StrictMessageMatcher):
        return "strict"
    return type(matcher).__name__


def resolve_matcher(matcher: MessageMatcher | Literal["strict", "claude_code"] | None) -> MessageMatcher:
    """按冻结别名解析 matcher；自定义对象必须实现 matches/tools_equal。"""
    if matcher is None:
        return StrictMessageMatcher()
    if isinstance(matcher, str):
        if matcher == "strict":
            return StrictMessageMatcher()
        if matcher == "claude_code":
            return ClaudeCodeMessageMatcher()
        raise ValueError(f"Unknown message matcher alias: {matcher!r}")
    if callable(getattr(matcher, "matches", None)) and callable(getattr(matcher, "tools_equal", None)):
        return matcher
    raise TypeError(f"Expected a MessageMatcher or matcher alias, got {matcher!r}")
