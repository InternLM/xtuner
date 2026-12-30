"""Qwen3.5 XML tool-call protocol auditing in unshifted, half-open trace
coordinates."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from xtuner.v1.rl.tool_protocol import (
    ToolTurn,
    TurnProtocolAudit,
    paint_proto_token_classes,
    tools_from_tool_turn,
)


_QWEN35_CONTROL_TOKENS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>")
_FUNC_NAME_RE = re.compile(r"[A-Za-z0-9_.:-]+")
_PARAM_NAME_RE = re.compile(r"[A-Za-z0-9_.-]+")
_PARAM_OPEN_LOOKAHEAD_RE = re.compile(r"<parameter=([A-Za-z0-9_.-]+)>")
_FUNC_OPEN_LOOKAHEAD_RE = re.compile(r"<function=([A-Za-z0-9_.:-]+)>")
_WS_CHARS = " \t\r\n"

# 规则 1（同标签连续重复 >= 3）：捕获 </parameter>\n</parameter>\n</parameter> 等单一协议标签复读。
_THINK_SAME_TAG_REPEAT_RE = re.compile(r"(</(?:parameter|function|tool_call)>?|<tool_call>)(?:[ \t\r\n]*\1){2,}")
# 规则 2（任意混合协议闭合标签连续突发 >= 5）：避免误杀合法三连闭合教学示例。
_THINK_ANY_CLOSER_BURST_RE = re.compile(r"(?:</(?:parameter|function|tool_call)>?[ \t\r\n]*){5,}")
# 规则 3（单 <think> 块高密度溢出）与单次闭合标签早警计数。
_THINK_CLOSER_TAG_RE = re.compile(r"</(?:parameter|function|tool_call)>?")
_THINK_SAME_TAG_PAIR_RE = re.compile(r"(</(?:parameter|function|tool_call)>?|<tool_call>)[ \t\r\n]*\1")
# 轻量 shell heredoc 开标签启发式（排除 <<< here-string 与小写位运算 << x）。
_HEREDOC_OPEN_RE = re.compile(
    r"(?<!<)<<(?!<)(-?)[ \t]*"
    r"(?:'([A-Za-z_][A-Za-z0-9_-]*)'|\"([A-Za-z_][A-Za-z0-9_-]*)\"|\\([A-Za-z_][A-Za-z0-9_-]*)|([A-Z][A-Z0-9_]{1,31}))"
    r"(?=[ \t]*(?:$|#|[|&;>]))"
)


@dataclass(frozen=True, slots=True)
class _ControlIds:
    """不可变 Qwen3.5 控制符 ID 值对象，供字符状态机脱离检测器宿主独立运行。"""

    think_id: int | None
    end_think_id: int | None
    tool_open_id: int | None
    tool_close_id: int | None
    im_end_id: int | None


def _resolve_control_ids(tokenizer: Any) -> dict[str, int | None]:
    """解析专用控制 token ID；缺失或无法解析的控制符以 None 表示。"""
    tokens = list(_QWEN35_CONTROL_TOKENS)
    unk = getattr(tokenizer, "unk_token_id", None)
    raw: Any = None
    converter = getattr(tokenizer, "convert_tokens_to_ids", None)
    if callable(converter):
        try:
            raw = converter(tokens)
        except Exception:
            raw = None
        if not isinstance(raw, (list, tuple)) or len(raw) != len(tokens):
            raw = []
            for token in tokens:
                try:
                    value = converter(token)
                except Exception:
                    value = None
                if isinstance(value, (list, tuple)):
                    value = value[0] if len(value) == 1 else None
                raw.append(value)
    else:
        raw = [None] * len(tokens)
        encoder = getattr(tokenizer, "encode", None)
        if callable(encoder):
            for index, token in enumerate(tokens):
                try:
                    encoded = encoder(token, add_special_tokens=False)
                except Exception:
                    encoded = None
                if isinstance(encoded, (list, tuple)) and len(encoded) == 1:
                    raw[index] = encoded[0]
    resolved: list[int | None] = []
    seen: set[int] = set()
    for value in raw:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            or (unk is not None and value == unk)
            or value in seen
        ):
            resolved.append(None)
            continue
        seen.add(value)
        resolved.append(value)
    return dict(zip(tokens, resolved))


def _has_unclosed_heredoc(value_text: str) -> bool:
    """轻量行级启发式：检测参数值内是否含未闭合 shell heredoc（如 << 'EOF' 未见闭合行）。"""
    if "<<" not in value_text:
        return False
    pending: list[tuple[str, bool]] = []
    for line in value_text.splitlines():
        if pending:
            delim, strip_tabs = pending[0]
            candidate = line.lstrip("\t") if strip_tabs else line
            if candidate == delim:
                pending.pop(0)
            continue
        if line.lstrip().startswith("#"):
            continue
        for match in _HEREDOC_OPEN_RE.finditer(line):
            strip_tabs = match.group(1) == "-"
            delim = match.group(2) or match.group(3) or match.group(4) or match.group(5)
            if delim:
                pending.append((delim, strip_tabs))
    return bool(pending)


class _Qwen35XmlParser:
    """单轮 Qwen3.5 XML 工具协议的只读字符级状态机。"""

    def __init__(
        self,
        control_ids: _ControlIds,
        ids: Sequence[int],
        spans: list[tuple[int, int]],
        char_to_tok: list[int],
        text: str,
        finish_reason: Literal["stop", "length"] | None,
        starts_in_thinking: bool,
    ) -> None:
        self.control_ids = control_ids
        self.ids = list(ids)
        self.spans = spans
        self.char_to_tok = char_to_tok
        self.text = text
        self.finish_reason = finish_reason
        self.thinking = starts_in_thinking
        self.violations: list[str] = []
        self._violation_set: set[str] = set()
        self.valid_char_spans: list[tuple[int, int]] = []
        self.valid_boundary_char_spans: list[tuple[int, int]] = []
        self.malformed_char_spans: list[tuple[int, int]] = []
        self.truncated_in_tool_call = False
        self.valid_tool_call_count = 0
        self.think_proto_tag_count = 0
        self.empty_param_count = 0
        self.truncated_heredoc_count = 0
        self.declared_tools: frozenset[str] = frozenset()
        self.required: dict[str, frozenset[str]] = {}
        self.all_params: dict[str, frozenset[str]] = {}

    def run(self, tools: Any) -> TurnProtocolAudit:
        turn = ToolTurn.from_tools(1, 1, "", list(tools) if isinstance(tools, (list, tuple)) else [], False)
        self.declared_tools = turn.declared_tools
        self.required = turn.required
        self.all_params = turn.all_params
        ctrl = self.control_ids
        index = 0
        total = len(self.ids)
        think_start_tok: int | None = 0 if self.thinking else None
        while index < total:
            token = self.ids[index]
            if self.thinking:
                if ctrl.end_think_id is not None and token == ctrl.end_think_id:
                    if think_start_tok is not None:
                        self._scan_think_span(think_start_tok, index)
                    self.thinking = False
                    think_start_tok = None
                elif ctrl.im_end_id is not None and token == ctrl.im_end_id:
                    if think_start_tok is not None:
                        self._scan_think_span(think_start_tok, index)
                    self.thinking = False
                    think_start_tok = None
                    break
                index += 1
                continue
            if ctrl.think_id is not None and token == ctrl.think_id:
                self.thinking = True
                think_start_tok = index + 1
                index += 1
                continue
            if ctrl.tool_open_id is not None and token == ctrl.tool_open_id:
                next_index, close_token = self._parse_block(index)
                if close_token is not None:
                    self._scan_adjacent_extra_closers(close_token)
                index = max(next_index, index + 1)
                continue
            if ctrl.tool_close_id is not None and token == ctrl.tool_close_id:
                start_char, end_char = self.spans[index]
                self._add_global_violation("duplicate_or_extra_close", start_char, end_char)
                index += 1
                continue
            if ctrl.im_end_id is not None and token == ctrl.im_end_id:
                break
            index += 1
        if self.thinking and think_start_tok is not None and think_start_tok < total:
            self._scan_think_span(think_start_tok, total)
        malformed = self._merge_token_spans(self.malformed_char_spans)
        boundary = self._subtract_spans(self._merge_token_spans(self.valid_boundary_char_spans), malformed)
        valid = self._subtract_spans(
            self._subtract_spans(self._merge_token_spans(self.valid_char_spans), malformed),
            boundary,
        )
        return TurnProtocolAudit(
            family="qwen3_5",
            is_malformed=bool(self.violations) or self.truncated_in_tool_call,
            violations=tuple(self.violations),
            valid_proto_spans=tuple(valid),
            malformed_spans=tuple(malformed),
            truncated_in_tool_call=self.truncated_in_tool_call,
            valid_tool_call_count=self.valid_tool_call_count,
            valid_boundary_spans=tuple(boundary),
            think_proto_tag_count=self.think_proto_tag_count,
            empty_param_count=self.empty_param_count,
            truncated_heredoc_count=self.truncated_heredoc_count,
        )

    def _scan_think_span(self, start_tok: int, end_tok: int) -> None:
        """审计 <think> 区间（含未闭合至 EOF）的协议标签复读与早警计数，对正常代码/示例零误杀。"""
        if start_tok >= end_tok:
            return
        start_char = self.spans[start_tok][0]
        end_char = self.spans[end_tok - 1][1]
        if end_char <= start_char:
            return
        think_text = self.text[start_char:end_char]
        closer_matches = list(_THINK_CLOSER_TAG_RE.finditer(think_text))
        self.think_proto_tag_count += len(closer_matches)
        repeat_matches = list(_THINK_SAME_TAG_REPEAT_RE.finditer(think_text))
        for match in repeat_matches:
            self._add_global_violation("think_protocol_spam", start_char + match.start(), start_char + match.end())
        burst_matches = list(_THINK_ANY_CLOSER_BURST_RE.finditer(think_text))
        for match in burst_matches:
            self._add_global_violation("think_protocol_spam", start_char + match.start(), start_char + match.end())
        if len(closer_matches) >= 20:
            tag_chars = sum(match.end() - match.start() for match in closer_matches)
            has_pair = _THINK_SAME_TAG_PAIR_RE.search(think_text) is not None
            if has_pair or (tag_chars / max(len(think_text), 1) >= 0.15):
                if not repeat_matches and not burst_matches:
                    for match in closer_matches:
                        self._add_global_violation(
                            "think_protocol_spam", start_char + match.start(), start_char + match.end()
                        )

    def _add_global_violation(self, code: str, start_char: int, end_char: int) -> None:
        if code not in self._violation_set:
            self._violation_set.add(code)
            self.violations.append(code)
        self._append_char_span(self.malformed_char_spans, start_char, end_char)

    def _append_char_span(self, target: list[tuple[int, int]], start_char: int, end_char: int) -> None:
        text_len = len(self.text)
        start = max(0, min(int(start_char), text_len))
        end = max(0, min(int(end_char), text_len))
        if end <= start and start < text_len:
            end = start + 1
        if end > start:
            target.append((start, end))

    def _merge_token_spans(self, char_spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
        raw: list[tuple[int, int]] = []
        text_len = len(self.text)
        token_count = len(self.ids)
        for start_char, end_char in char_spans:
            start = max(0, min(start_char, text_len))
            end = max(0, min(end_char, text_len))
            if end <= start:
                continue
            start_tok = self.char_to_tok[start]
            end_tok = self.char_to_tok[end - 1] + 1
            start_tok = max(0, min(start_tok, token_count))
            end_tok = max(start_tok + 1, min(end_tok, token_count)) if start_tok < token_count else start_tok
            if start_tok < end_tok:
                raw.append((start_tok, end_tok))
        raw.sort()
        merged: list[tuple[int, int]] = []
        for start, end in raw:
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        return merged

    @staticmethod
    def _subtract_spans(spans: list[tuple[int, int]], blocked: list[tuple[int, int]]) -> list[tuple[int, int]]:
        result: list[tuple[int, int]] = []
        for start, end in spans:
            cursor = start
            for block_start, block_end in blocked:
                if block_end <= cursor:
                    continue
                if block_start >= end:
                    break
                if block_start > cursor:
                    result.append((cursor, min(block_start, end)))
                cursor = max(cursor, block_end)
                if cursor >= end:
                    break
            if cursor < end:
                result.append((cursor, end))
        return result

    def _skip_ws(self, cursor: int, end: int) -> int:
        text = self.text
        while cursor < end and text[cursor] in _WS_CHARS:
            cursor += 1
        return cursor

    def _parse_open_tag(
        self, cursor: int, prefix: str, name_re: re.Pattern[str], end: int
    ) -> tuple[bool, str, int, tuple[int, int] | None]:
        """解析 <function=...> / <parameter=...> 开标签，返回 (是否合法, 名称, 标签结束, 畸形
        span)。"""
        text = self.text
        name_start = cursor + len(prefix)
        probe = name_start
        while probe < end and text[probe] not in " \t\r\n><":
            probe += 1
        name = text[name_start:probe]
        if probe < end and text[probe] == ">":
            if name and name_re.fullmatch(name):
                return True, name, probe + 1, None
            return False, name, probe + 1, (cursor, probe + 1)
        if probe < end and text[probe] == "<":
            return False, name, probe, (cursor, probe)
        # 名称中可能混入空白或非法字符，优先看同一行内是否存在闭合 '>'。
        line_end = probe
        while line_end < end and text[line_end] not in "\r\n<":
            line_end += 1
        gt = text.find(">", probe, line_end)
        next_lt = text.find("<", probe, end)
        if gt != -1 and (next_lt == -1 or gt < next_lt):
            return False, text[name_start:gt], gt + 1, (cursor, gt + 1)
        stop = probe
        if next_lt != -1 and next_lt < line_end:
            stop = next_lt
        return False, name, stop, (cursor, stop if stop > cursor + len(prefix) else min(end, cursor + len(prefix)))

    def _malformed_close_tag_end(self, cursor: int, prefix: str, end: int) -> int | None:
        text = self.text
        if text.startswith(prefix + ">", cursor):
            return None
        probe = cursor + len(prefix)
        while probe < end:
            char = text[probe]
            if char == ">":
                return probe + 1
            if char == "<" or char in "\r\n":
                return probe
            probe += 1
        return end

    def _valid_param_open_at(self, cursor: int, end: int) -> bool:
        return _PARAM_OPEN_LOOKAHEAD_RE.match(self.text, cursor, end) is not None

    def _valid_function_open_at(self, cursor: int, end: int) -> bool:
        return _FUNC_OPEN_LOOKAHEAD_RE.match(self.text, cursor, end) is not None

    def _function_tail_structural(self, cursor: int, end: int) -> bool:
        """参数闭合后紧跟的 </function> 是否构成真实结构尾（而非参数值里的字面 XML 文本）。"""
        text = self.text
        if not text.startswith("</function", cursor):
            return False
        if text.startswith("</function>", cursor):
            close_end = cursor + len("</function>")
        else:
            malformed_end = self._malformed_close_tag_end(cursor, "</function", end)
            if malformed_end is None:
                return False
            close_end = malformed_end
        after = self._skip_ws(close_end, end)
        if after >= end:
            return True
        if text.startswith(("</function", "<function="), after):
            return True
        later_param = text.find("</parameter", after, end)
        if later_param == -1:
            return True
        later_end = later_param + len("</parameter")
        if text.startswith("</parameter>", later_param):
            later_end += 1
        later_tail = self._skip_ws(later_end, end)
        # 后文是真实函数尾或下一合法参数时，当前闭合更像参数值里的字面 XML。
        return not (text.startswith("</function", later_tail) or self._valid_param_open_at(later_tail, end))

    def _parse_block(self, open_token: int) -> tuple[int, int | None]:
        ctrl = self.control_ids
        ids = self.ids
        spans = self.spans
        text = self.text
        open_start, open_end = spans[open_token]
        close_token: int | None = None
        end_token = len(ids)
        end_reason = "eof"
        nested_tokens: list[int] = []
        for probe in range(open_token + 1, len(ids)):
            token = ids[probe]
            if ctrl.tool_close_id is not None and token == ctrl.tool_close_id:
                close_token = probe
                end_token = probe + 1
                end_reason = "close"
                break
            if ctrl.im_end_id is not None and token == ctrl.im_end_id:
                end_token = probe
                end_reason = "im_end"
                break
            if ctrl.tool_open_id is not None and token == ctrl.tool_open_id:
                nested_tokens.append(probe)
        if close_token is not None:
            inner_end = spans[close_token][0]
            block_end_char = spans[close_token][1]
            next_index = close_token + 1
        elif end_reason == "im_end":
            inner_end = spans[end_token][0]
            block_end_char = spans[end_token][1]
            next_index = end_token + 1
        else:
            inner_end = len(text)
            block_end_char = len(text)
            next_index = len(ids)
        block_start_char = open_start

        block_codes: list[str] = []
        block_code_set: set[str] = set()
        block_malformed: list[tuple[int, int]] = []
        block_valid: list[tuple[int, int]] = []
        block_boundary: list[tuple[int, int]] = []
        block_stats = [0, 0]  # [empty_param_count, truncated_heredoc_count]

        def add_code(code: str) -> None:
            if code not in block_code_set:
                block_code_set.add(code)
                block_codes.append(code)

        def add_malformed(code: str, start_char: int, end_char: int) -> None:
            add_code(code)
            self._append_char_span(block_malformed, start_char, end_char)

        def add_valid(start_char: int, end_char: int) -> None:
            self._append_char_span(block_valid, start_char, end_char)

        def add_boundary(start_char: int, end_char: int) -> None:
            self._append_char_span(block_boundary, start_char, end_char)

        def add_open_prefix(start_char: int, prefix_len: int, *, first_tok_is_boundary: bool = False) -> None:
            """标注 <function= / <parameter= 前缀，剥离跨界合并进名称的 BPE token（如
            '=b'/'=new'）。"""
            prefix_end = start_char + prefix_len
            eq_char = prefix_end - 1
            if eq_char >= len(self.char_to_tok):
                return
            eq_tok = self.char_to_tok[eq_char]
            valid_end = prefix_end if self.spans[eq_tok][1] <= prefix_end else self.spans[eq_tok][0]
            if valid_end <= start_char:
                return
            if first_tok_is_boundary:
                first_tok = self.char_to_tok[start_char]
                first_end = min(self.spans[first_tok][1], valid_end)
                add_boundary(start_char, first_end)
                if first_end < valid_end:
                    add_valid(first_end, valid_end)
            else:
                add_valid(start_char, valid_end)

        add_boundary(open_start, open_end)
        if close_token is not None:
            add_valid(spans[close_token][0], spans[close_token][1])

        if nested_tokens:
            first_nested = nested_tokens[0]
            nested_start = spans[first_nested][0]
            add_code("unclosed_tool_call")
            add_malformed("unclosed_tool_call", block_start_char, nested_start)
            add_malformed("nested_or_multi_function", nested_start, max(spans[first_nested][1], block_end_char))
            return self._finish_block(
                block_codes,
                block_malformed,
                block_valid,
                block_boundary,
                block_stats,
                next_index,
                block_end_char,
                block_start_char,
                close_token,
            )

        cursor = open_end
        whitespace_start = cursor
        cursor = self._skip_ws(cursor, inner_end)
        add_valid(whitespace_start, cursor)
        aborted = False

        if cursor >= inner_end:
            off_end = block_end_char if close_token is not None or end_reason == "im_end" else inner_end
            add_malformed("missing_function_open", block_start_char, off_end)
            aborted = True
        elif not text.startswith("<function=", cursor):
            next_lt = text.find("<", cursor + 1, inner_end)
            if text.startswith("<", cursor):
                gt = text.find(">", cursor, inner_end)
                if gt != -1 and (next_lt == -1 or gt < next_lt):
                    off_end = gt + 1
                else:
                    off_end = next_lt if next_lt != -1 else inner_end
            else:
                off_end = next_lt if next_lt != -1 else inner_end
            add_malformed("missing_function_open", block_start_char, max(off_end, block_start_char + 1))
            aborted = True

        function_name: str | None = None
        function_open_char = cursor
        unknown_function = False
        func_complete = False
        skip_semantic = False
        truncation_start_char = block_start_char

        if not aborted:
            ok, parsed_name, tag_end, malformed_span = self._parse_open_tag(
                cursor, "<function=", _FUNC_NAME_RE, inner_end
            )
            if not ok:
                start_char, end_char = malformed_span or (cursor, tag_end)
                add_malformed("malformed_open_tag", start_char, end_char)
                aborted = True
            else:
                function_name = parsed_name
                function_open_char = cursor
                truncation_start_char = function_open_char
                add_open_prefix(cursor, len("<function="), first_tok_is_boundary=False)
                add_valid(tag_end - 1, tag_end)
                cursor = tag_end
                if function_name not in self.declared_tools:
                    unknown_function = True

        seen_params: set[str] = set()
        pending_duplicate_start: int | None = None
        declared_all = self.all_params.get(function_name) if function_name is not None else None
        declared_req = self.required.get(function_name) if function_name is not None else None

        def has_unexhausted_params() -> bool:
            return declared_all is None or not declared_all.issubset(seen_params)

        if not aborted:
            while cursor <= inner_end:
                whitespace_start = cursor
                cursor = self._skip_ws(cursor, inner_end)
                add_valid(whitespace_start, cursor)
                if cursor >= inner_end:
                    if close_token is not None or end_reason == "im_end":
                        add_code("early_close_before_end_func")
                        add_malformed(
                            "early_close_before_end_func",
                            function_open_char,
                            max(block_end_char, function_open_char + 1),
                        )
                    aborted = True
                    break
                if text.startswith("</function>", cursor):
                    close_end = cursor + len("</function>")
                    if has_unexhausted_params():
                        first_tok = self.char_to_tok[cursor]
                        first_end = min(self.spans[first_tok][1], close_end)
                        add_boundary(cursor, first_end)
                        if first_end < close_end:
                            add_valid(first_end, close_end)
                    else:
                        add_valid(cursor, close_end)
                    cursor = close_end
                    func_complete = True
                    break
                if text.startswith("</function", cursor):
                    malformed_end = self._malformed_close_tag_end(cursor, "</function", inner_end)
                    if malformed_end is None:
                        malformed_end = cursor + len("</function>")
                    span_end = malformed_end
                    if malformed_end == inner_end and end_reason == "im_end":
                        span_end = block_end_char
                    add_malformed("malformed_close_tag", cursor, span_end)
                    cursor = malformed_end
                    func_complete = True
                    skip_semantic = True
                    break
                if text.startswith("<function=", cursor):
                    add_malformed(
                        "nested_or_multi_function",
                        cursor,
                        max(block_end_char, cursor + len("<function=")),
                    )
                    aborted = True
                    break
                if text.startswith("<parameter=", cursor):
                    param_open_char = cursor
                    ok, param_name, param_tag_end, malformed_span = self._parse_open_tag(
                        cursor, "<parameter=", _PARAM_NAME_RE, inner_end
                    )
                    if not ok:
                        start_char, end_char = malformed_span or (cursor, param_tag_end)
                        add_malformed("malformed_open_tag", start_char, end_char)
                        aborted = True
                        break
                    truncation_start_char = param_open_char
                    is_param_branch = has_unexhausted_params() and (bool(seen_params) or not declared_req)
                    add_open_prefix(cursor, len("<parameter="), first_tok_is_boundary=is_param_branch)
                    add_valid(param_tag_end - 1, param_tag_end)
                    is_duplicate = param_name in seen_params
                    if is_duplicate:
                        add_code("duplicate_param_key")
                        pending_duplicate_start = param_open_char
                    else:
                        seen_params.add(param_name)
                    value_content_start = param_tag_end
                    if text.startswith("\r\n", value_content_start) and value_content_start + 2 <= inner_end:
                        add_valid(value_content_start, value_content_start + 2)
                        value_content_start += 2
                    elif text.startswith("\n", value_content_start) and value_content_start + 1 <= inner_end:
                        add_valid(value_content_start, value_content_start + 1)
                        value_content_start += 1
                    cursor, func_complete, skip_semantic, aborted = self._parse_param_value(
                        value_start=value_content_start,
                        param_open_char=param_open_char,
                        inner_end=inner_end,
                        block_end_char=block_end_char,
                        end_reason=end_reason,
                        add_code=add_code,
                        add_malformed=add_malformed,
                        add_valid=add_valid,
                        add_boundary=add_boundary,
                        block_stats=block_stats,
                        pending_duplicate=is_duplicate,
                        pending_duplicate_start=pending_duplicate_start,
                    )
                    pending_duplicate_start = None
                    if aborted:
                        break
                    if func_complete:
                        break
                    continue
                if text.startswith("</parameter", cursor):
                    param_close_end = self._malformed_close_tag_end(cursor, "</parameter", inner_end)
                    if param_close_end is None:
                        param_close_end = cursor + len("</parameter>")
                    add_malformed("duplicate_or_extra_close", cursor, min(inner_end, max(param_close_end, cursor + 1)))
                    cursor = max(param_close_end, cursor + 1)
                    continue
                # 参数列表中的普通垃圾文本或未知标签。
                next_lt = text.find("<", cursor + 1, inner_end)
                if next_lt == -1:
                    next_lt = inner_end
                add_malformed("duplicate_or_extra_close", cursor, max(next_lt, cursor + 1))
                cursor = max(next_lt, cursor + 1)

        if func_complete and not aborted:
            whitespace_start = cursor
            cursor = self._skip_ws(cursor, inner_end)
            add_valid(whitespace_start, cursor)
            if cursor < inner_end:
                if text.startswith("<function=", cursor):
                    add_malformed(
                        "nested_or_multi_function",
                        cursor,
                        max(block_end_char, cursor + len("<function=")),
                    )
                else:
                    add_malformed("duplicate_or_extra_close", cursor, max(inner_end, cursor + 1))
            if not skip_semantic and function_name is not None:
                required_params = self.required.get(function_name)
                missing_required = required_params is not None and not required_params.issubset(seen_params)
                if unknown_function or missing_required:
                    add_code("unknown_tool_or_missing_required")
                    add_malformed(
                        "unknown_tool_or_missing_required",
                        block_start_char,
                        max(block_end_char, block_start_char + 1),
                    )

        if close_token is None:
            add_code("unclosed_tool_call")
            add_malformed("unclosed_tool_call", block_start_char, max(block_end_char, block_start_char + 1))
            if self.finish_reason == "length":
                self.truncated_in_tool_call = True
                add_code("truncated_in_tool_call")
                add_malformed(
                    "truncated_in_tool_call",
                    truncation_start_char,
                    max(block_end_char, truncation_start_char + 1),
                )

        return self._finish_block(
            block_codes,
            block_malformed,
            block_valid,
            block_boundary,
            block_stats,
            next_index,
            block_end_char,
            block_start_char,
            close_token,
        )

    def _parse_param_value(
        self,
        *,
        value_start: int,
        param_open_char: int,
        inner_end: int,
        block_end_char: int,
        end_reason: str,
        add_code: Any,
        add_malformed: Any,
        add_valid: Any,
        add_boundary: Any,
        block_stats: list[int],
        pending_duplicate: bool,
        pending_duplicate_start: int | None,
    ) -> tuple[int, bool, bool, bool]:
        text = self.text
        search = value_start
        while search < inner_end:
            param_candidate = text.find("</parameter", search, inner_end)
            func_candidate = text.find("</function", search, inner_end)
            candidates: list[tuple[int, str]] = []
            if param_candidate != -1:
                candidates.append((param_candidate, "param"))
            if func_candidate != -1:
                candidates.append((func_candidate, "func"))
            if not candidates:
                break
            position, kind = min(candidates)
            prefix_len = len("</function") if kind == "func" else len("</parameter")
            prefix_end = position + prefix_len
            if kind == "func":
                if text.startswith("</function>", position):
                    close_end = position + len("</function>")
                    after = self._skip_ws(close_end, inner_end)
                    if after >= inner_end:
                        add_malformed("missing_end_param", param_open_char, close_end)
                        if pending_duplicate and pending_duplicate_start is not None:
                            add_malformed("duplicate_param_key", pending_duplicate_start, close_end)
                        return close_end, True, True, False
                else:
                    malformed_end = self._malformed_close_tag_end(position, "</function", inner_end)
                    if malformed_end is not None:
                        span_end = malformed_end
                        if malformed_end == inner_end and end_reason == "im_end":
                            span_end = block_end_char
                        after = self._skip_ws(malformed_end, inner_end)
                        if after >= inner_end or text.startswith("</function", after):
                            add_malformed("missing_end_param", param_open_char, span_end)
                            add_malformed("malformed_close_tag", position, span_end)
                            if pending_duplicate and pending_duplicate_start is not None:
                                add_malformed("duplicate_param_key", pending_duplicate_start, span_end)
                            return span_end, True, True, False
                search = max(prefix_end, position + 1)
                continue
            if prefix_end < inner_end and text[prefix_end] == ">":
                tag_end = prefix_end + 1
                look = self._skip_ws(tag_end, inner_end)
                accepted = (
                    look >= inner_end
                    or self._function_tail_structural(look, inner_end)
                    or self._valid_param_open_at(look, inner_end)
                    # 参数后缺 </function> 直接重开 <function=...> 属于未闭合函数重开，按真实边界处理。
                    or self._valid_function_open_at(look, inner_end)
                )
                if accepted:
                    first_tok = self.char_to_tok[position]
                    first_end = min(self.spans[first_tok][1], tag_end)
                    add_boundary(position, first_end)
                    if first_end < tag_end:
                        add_valid(first_end, tag_end)
                    if position - 2 >= value_start and text[position - 2 : position] == "\r\n":
                        add_boundary(position - 2, position)
                        raw_value = text[value_start : position - 2]
                    elif position - 1 >= value_start and text[position - 1 : position] == "\n":
                        add_boundary(position - 1, position)
                        raw_value = text[value_start : position - 1]
                    else:
                        raw_value = text[value_start:position]
                    if not raw_value.strip():
                        block_stats[0] += 1
                    elif _has_unclosed_heredoc(raw_value):
                        block_stats[1] += 1
                    if pending_duplicate and pending_duplicate_start is not None:
                        add_malformed("duplicate_param_key", pending_duplicate_start, tag_end)
                    return tag_end, False, False, False
                search = max(tag_end, position + 1)
                continue
            look = self._skip_ws(prefix_end, inner_end)
            accepted = (
                look >= inner_end
                or self._function_tail_structural(look, inner_end)
                or self._valid_param_open_at(look, inner_end)
                or self._valid_function_open_at(look, inner_end)
            )
            if accepted:
                add_malformed("malformed_close_tag", position, prefix_end)
                if pending_duplicate and pending_duplicate_start is not None:
                    add_malformed("duplicate_param_key", pending_duplicate_start, prefix_end)
                return prefix_end, False, False, False
            search = max(prefix_end, position + 1)
        # 参数值直到块尾仍未闭合。
        add_malformed("missing_end_param", param_open_char, max(block_end_char, param_open_char + 1))
        if pending_duplicate and pending_duplicate_start is not None:
            add_malformed(
                "duplicate_param_key", pending_duplicate_start, max(block_end_char, pending_duplicate_start + 1)
            )
        return inner_end, False, False, True

    def _finish_block(
        self,
        block_codes: list[str],
        block_malformed: list[tuple[int, int]],
        block_valid: list[tuple[int, int]],
        block_boundary: list[tuple[int, int]],
        block_stats: list[int],
        next_index: int,
        block_end_char: int,
        block_start_char: int,
        close_token: int | None,
    ) -> tuple[int, int | None]:
        # 仅完全合规的块才提交协议分隔符 span；畸形块只落 malformed span。
        malformed = bool(block_codes or block_malformed)
        for code in block_codes:
            if code not in self._violation_set:
                self._violation_set.add(code)
                self.violations.append(code)
        if malformed:
            if not block_malformed:
                self._append_char_span(self.malformed_char_spans, block_start_char, block_end_char)
            self.malformed_char_spans.extend(block_malformed)
        else:
            self.valid_tool_call_count += 1
            self.valid_char_spans.extend(block_valid)
            self.valid_boundary_char_spans.extend(block_boundary)
            self.empty_param_count += block_stats[0]
            self.truncated_heredoc_count += block_stats[1]
        return next_index, close_token

    def _scan_adjacent_extra_closers(self, close_token: int) -> None:
        ctrl = self.control_ids
        text = self.text
        spans = self.spans
        start = spans[close_token][1]
        region_end = len(text)
        for index in range(close_token + 1, len(self.ids)):
            token = self.ids[index]
            if (
                (ctrl.tool_open_id is not None and token == ctrl.tool_open_id)
                or (ctrl.tool_close_id is not None and token == ctrl.tool_close_id)
                or (ctrl.think_id is not None and token == ctrl.think_id)
                or (ctrl.end_think_id is not None and token == ctrl.end_think_id)
                or (ctrl.im_end_id is not None and token == ctrl.im_end_id)
            ):
                region_end = spans[index][0]
                break
        position = start
        while position < region_end:
            probe = self._skip_ws(position, region_end)
            if probe >= region_end:
                break
            matched_end: int | None = None
            for literal in ("</function>", "</parameter>", "</tool_call>"):
                if text.startswith(literal, probe):
                    matched_end = probe + len(literal)
                    break
            if matched_end is None:
                for prefix in ("</function", "</parameter", "</tool_call"):
                    if text.startswith(prefix, probe):
                        gt = text.find(">", probe + len(prefix), region_end)
                        matched_end = gt + 1 if gt != -1 else probe + len(prefix)
                        break
            if matched_end is None:
                break
            self._add_global_violation("duplicate_or_extra_close", probe, matched_end)
            position = max(matched_end, probe + 1)


class Qwen35XmlToolDetector:
    """严格 Qwen3.5 XML 工具协议检测器：专用 token 锚定外框，字符流校验内层 XML。"""

    family: Literal["glm", "qwen3_5"] = "qwen3_5"

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer
        ids = _resolve_control_ids(tokenizer)
        self.think_id = ids["<think>"]
        self.end_think_id = ids["</think>"]
        self.tool_open_id = ids["<tool_call>"]
        self.tool_close_id = ids["</tool_call>"]
        self.im_end_id = ids["<|im_end|>"]
        self._control_ids = _ControlIds(
            think_id=self.think_id,
            end_think_id=self.end_think_id,
            tool_open_id=self.tool_open_id,
            tool_close_id=self.tool_close_id,
            im_end_id=self.im_end_id,
        )
        self._special_pieces: dict[int, str] = {
            token_id: token for token, token_id in ids.items() if token_id is not None
        }

    def _decode_piece(self, ids: Sequence[int]) -> str:
        decoder = getattr(self.tokenizer, "decode", None)
        if not callable(decoder):
            return ""
        try:
            value = decoder(list(ids), skip_special_tokens=False)
        except TypeError:
            try:
                value = decoder(list(ids))
            except TypeError:
                value = decoder(ids)
        return value if isinstance(value, str) else ""

    def _decode_output(self, output_ids: Sequence[int]) -> tuple[str, list[tuple[int, int]], list[int]]:
        ids = list(output_ids)
        pieces: list[str] = [""] * len(ids)
        pending_ids: list[int] = []
        pending_indices: list[int] = []

        def flush_pending() -> None:
            if not pending_ids:
                return
            decoded = self._decode_piece(pending_ids)
            if decoded:
                pieces[pending_indices[-1]] = decoded
            pending_ids.clear()
            pending_indices.clear()

        # O(N): 仅缓存未闭合的多字节 UTF-8 片段（最多 4 个 token），不重复解码前缀。
        for index, token_id in enumerate(ids):
            special = self._special_pieces.get(token_id)
            if special is not None:
                flush_pending()
                pieces[index] = special
                continue
            raw = self._decode_piece([token_id])
            if pending_ids:
                if "\ufffd" not in raw:
                    flush_pending()
                    pieces[index] = raw
                    continue
                pending_ids.append(token_id)
                pending_indices.append(index)
                combined = self._decode_piece(pending_ids)
                if "\ufffd" not in combined:
                    pieces[index] = combined
                    pending_ids.clear()
                    pending_indices.clear()
                elif len(pending_ids) >= 4:
                    pieces[index] = combined
                    pending_ids.clear()
                    pending_indices.clear()
                continue
            if "\ufffd" not in raw:
                pieces[index] = raw
                continue
            pending_ids.append(token_id)
            pending_indices.append(index)
        flush_pending()
        text = "".join(pieces)
        spans: list[tuple[int, int]] = []
        char_to_tok: list[int] = []
        for token_index, piece in enumerate(pieces):
            start = len(char_to_tok)
            char_to_tok.extend([token_index] * len(piece))
            spans.append((start, len(char_to_tok)))
        return text, spans, char_to_tok

    def prompt_starts_in_thinking(self, prompt_ids: Sequence[int] | None) -> bool:
        if not prompt_ids:
            return False
        in_thinking = False
        for token in prompt_ids:
            if self.think_id is not None and token == self.think_id:
                in_thinking = True
            elif self.end_think_id is not None and token == self.end_think_id:
                in_thinking = False
        return in_thinking

    def inspect_turn(
        self,
        output_ids: Sequence[int],
        tools: Any = None,
        finish_reason: Literal["stop", "length"] | None = None,
        starts_in_thinking: bool = False,
    ) -> TurnProtocolAudit:
        ids = list(output_ids)
        if not ids:
            return TurnProtocolAudit(
                family="qwen3_5",
                is_malformed=False,
                violations=(),
                valid_proto_spans=(),
                malformed_spans=(),
            )
        text, spans, char_to_tok = self._decode_output(ids)
        parser = _Qwen35XmlParser(self._control_ids, ids, spans, char_to_tok, text, finish_reason, starts_in_thinking)
        return parser.run(tools)

    def build_proto_token_class(
        self,
        audit: TurnProtocolAudit,
        length: int,
        *,
        labels: Sequence[int] | None = None,
    ) -> list[int]:
        return paint_proto_token_classes(length, [(audit, 0, length)], labels=labels)

    def inspect(self, ids: Sequence[int], turns: Sequence[ToolTurn]) -> TurnProtocolAudit:
        """全链审计：每个 ToolTurn 复用单轮检测，坐标平移到完整输入空间。"""
        full_ids = list(ids)
        violations: list[str] = []
        violation_set: set[str] = set()
        valid_spans: list[tuple[int, int]] = []
        boundary_spans: list[tuple[int, int]] = []
        malformed_spans: list[tuple[int, int]] = []
        truncated = False
        valid_count = 0
        think_proto_tag_count = 0
        empty_param_count = 0
        truncated_heredoc_count = 0
        previous_end = 0
        for turn in turns:
            if not previous_end <= turn.start < turn.end <= len(full_ids):
                raise ValueError("Tool turn outside the trace or overlapping another turn")
            previous_end = turn.end
            turn_audit = self.inspect_turn(
                output_ids=full_ids[turn.start : turn.end],
                tools=tools_from_tool_turn(turn),
                finish_reason="length" if turn.truncated else "stop",
                starts_in_thinking=self.prompt_starts_in_thinking(full_ids[: turn.start]),
            )
            for code in turn_audit.violations:
                if code not in violation_set:
                    violation_set.add(code)
                    violations.append(code)
            valid_spans.extend((start + turn.start, end + turn.start) for start, end in turn_audit.valid_proto_spans)
            boundary_spans.extend(
                (start + turn.start, end + turn.start) for start, end in turn_audit.valid_boundary_spans
            )
            malformed_spans.extend((start + turn.start, end + turn.start) for start, end in turn_audit.malformed_spans)
            truncated = truncated or turn_audit.truncated_in_tool_call
            valid_count += turn_audit.valid_tool_call_count
            think_proto_tag_count += turn_audit.think_proto_tag_count
            empty_param_count += turn_audit.empty_param_count
            truncated_heredoc_count += turn_audit.truncated_heredoc_count
        return TurnProtocolAudit(
            family="qwen3_5",
            is_malformed=bool(violations) or truncated,
            violations=tuple(violations),
            valid_proto_spans=tuple(valid_spans),
            malformed_spans=tuple(malformed_spans),
            truncated_in_tool_call=truncated,
            valid_tool_call_count=valid_count,
            valid_boundary_spans=tuple(boundary_spans),
            think_proto_tag_count=think_proto_tag_count,
            empty_param_count=empty_param_count,
            truncated_heredoc_count=truncated_heredoc_count,
        )


__all__ = ["Qwen35XmlToolDetector"]
