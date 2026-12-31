"""Qwen3.5 XML 工具协议检测器 4 类标注与变异不变量行为测试。

- TestQwen35ProtocolViolations
  - test_all_eleven_violation_codes_and_spans
  - test_unclosed_function_reopen_after_parameter_close
  - test_valid_calls_four_class_boundary_vs_skeleton_and_bpe_cross_boundary
  - test_thinking_region_protocol_spam_heredoc_and_empty_param_diagnostics
  - test_prompt_starts_in_thinking_and_thinking_region_skips_normal_calls
  - test_split_utf8_multibyte_decode_is_linear_and_exact
  - test_build_proto_token_class_precedence_and_ignored_label_reset
  - test_build_tool_protocol_detector_routing_and_audit_contract
- TestQwen35MutationFuzz
  - test_deterministic_mutation_fuzz_preserves_span_disjointness_and_precedence
  - test_offline_inspect_multi_turn_offsets_and_optional_param_parity
- TestSessionServerProtocolEnforcementHTTP
  - test_off_mode_zero_pollution_and_rejects_legacy_shadow_enum
  - test_audit_mode_records_turn_audit_on_stream_and_nonstream_without_rewriting
  - test_enforce_mode_strips_malformed_openai_and_anthropic_with_violation_header_and_no_halt_fields
  - test_enforce_mode_rejects_stream_with_400
  - test_enforce_mode_allows_untracked_bypass_stream_passthrough
"""

from __future__ import annotations

import asyncio
import copy
import functools
import json
import random
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import aiohttp
import pytest
from aiohttp import web
from pydantic import ValidationError
from session_server.harness import (
    AcceptanceEnv,
    FakeBackend,
    FakeRayBoundary,
    LocalRayStoreProxy,
    _find_free_port,
    make_tokenizer_dir,
)

from xtuner.v1.rl.rollout import session_server as session_server_module
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.protocol_enforcer import (
    ProtocolEnforcementMode,
    ToolProtocolEnforcer,
    ToolProtocolFamily,
)
from xtuner.v1.rl.rollout.session_server import SessionServer, SessionServerActor
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore
from xtuner.v1.rl.rollout.worker import RolloutConfig
from xtuner.v1.rl.tool_protocol import (
    ProtocolTokenClass,
    Qwen35XmlToolDetector,
    ToolProtocolDetector,
    ToolTurn,
    TurnProtocolAudit,
    build_tool_protocol_detector,
)


TOK_THINK = 1
TOK_END_THINK = 2
TOK_OPEN = 3
TOK_CLOSE = 4
TOK_IM_END = 5

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {"name": "ls", "input_schema": {"type": "object", "properties": {}}},
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "parameters": {
                "type": "object",
                "properties": {
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean"},
                },
                "required": ["old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "optional_only",
            "parameters": {
                "type": "object",
                "properties": {"flag": {"type": "boolean"}},
            },
        },
    },
]


class _CharQwenTokenizer:
    """字符级轻量分词器：专用控制 token 锚定外框，其余字符按 100 + ord 编码。"""

    unk_token_id = 0
    _SPECIAL = {
        "<think>": TOK_THINK,
        "</think>": TOK_END_THINK,
        "<tool_call>": TOK_OPEN,
        "</tool_call>": TOK_CLOSE,
        "<|im_end|>": TOK_IM_END,
    }

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._SPECIAL.get(tokens, self.unk_token_id)
        return [self._SPECIAL.get(token, self.unk_token_id) for token in tokens]

    def chars(self, text: str) -> list[int]:
        return [100 + ord(char) for char in text]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.chars(text)

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        inverse = {value: key for key, value in self._SPECIAL.items()}
        return "".join(inverse.get(token, chr(token - 100) if token >= 100 else "") for token in ids)


class _BpeQwenTokenizer:
    """模拟 Qwen3.5 BPE 切分（含 '=bash'/'=command'/'=new' 跨界合并与 '</'/'parameter' 切分）。"""

    unk_token_id = 0
    _SPECIAL = {
        "<think>": TOK_THINK,
        "</think>": TOK_END_THINK,
        "<tool_call>": TOK_OPEN,
        "</tool_call>": TOK_CLOSE,
        "<|im_end|>": TOK_IM_END,
    }
    _PIECES = [
        "<tool_call>",
        "</tool_call>",
        "<think>",
        "</think>",
        "<|im_end|>",
        "parameter",
        "function",
        "=command",
        "=bash",
        "=new",
        "old_string",
        "replace_all",
        "optional_only",
        "</",
        "_string",
        "Edit",
        "\r\n",
        "\n",
    ]

    def __init__(self) -> None:
        self._tok2id: dict[str, int] = dict(self._SPECIAL)
        self._id2tok: dict[int, str] = {v: k for k, v in self._SPECIAL.items()}
        next_id = 20
        for piece in self._PIECES:
            if piece not in self._tok2id:
                self._tok2id[piece] = next_id
                self._id2tok[next_id] = piece
                next_id += 1
        self._next_id = next_id

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._SPECIAL.get(tokens, self.unk_token_id)
        return [self._SPECIAL.get(token, self.unk_token_id) for token in tokens]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        cursor = 0
        while cursor < len(text):
            matched = next((piece for piece in self._PIECES if text.startswith(piece, cursor)), None)
            if matched is not None:
                ids.append(self._tok2id[matched])
                cursor += len(matched)
            else:
                char = text[cursor]
                if char not in self._tok2id:
                    self._tok2id[char] = self._next_id
                    self._id2tok[self._next_id] = char
                    self._next_id += 1
                ids.append(self._tok2id[char])
                cursor += 1
        return ids

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        return "".join(self._id2tok.get(int(token), "") for token in list(ids))


class _SplitUtf8Tokenizer:
    """UTF-8 字节级轻量分词器：非 ASCII 字符拆为单字节 token，单解含 '\\ufffd'，合并后还原字符。"""

    unk_token_id = 0
    _SPECIAL = {
        "<think>": TOK_THINK,
        "</think>": TOK_END_THINK,
        "<tool_call>": TOK_OPEN,
        "</tool_call>": TOK_CLOSE,
        "<|im_end|>": TOK_IM_END,
    }
    _BYTE_BASE = 10000

    def __init__(self) -> None:
        self.decoded_token_total = 0

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self._SPECIAL.get(tokens, self.unk_token_id)
        return [self._SPECIAL.get(token, self.unk_token_id) for token in tokens]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for char in text:
            if ord(char) < 128:
                ids.append(100 + ord(char))
            else:
                ids.extend(self._BYTE_BASE + byte for byte in char.encode("utf-8"))
        return ids

    chars = encode

    def decode(self, ids, skip_special_tokens: bool = False) -> str:
        ids_list = list(ids)
        self.decoded_token_total += len(ids_list)
        inverse = {value: key for key, value in self._SPECIAL.items()}
        pieces: list[str] = []
        buffer = bytearray()

        def flush() -> None:
            if buffer:
                pieces.append(bytes(buffer).decode("utf-8", errors="replace"))
                buffer.clear()

        for token in ids_list:
            if token in inverse:
                flush()
                pieces.append(inverse[token])
            elif token >= self._BYTE_BASE:
                buffer.append(token - self._BYTE_BASE)
            else:
                flush()
                pieces.append(chr(token - 100) if token >= 100 else "")
        flush()
        return "".join(pieces)


@pytest.fixture(scope="module")
def char_tokenizer() -> _CharQwenTokenizer:
    return _CharQwenTokenizer()


@pytest.fixture(scope="module")
def char_detector(char_tokenizer: _CharQwenTokenizer) -> Qwen35XmlToolDetector:
    return Qwen35XmlToolDetector(char_tokenizer)


def _inner_call(
    tokenizer: _CharQwenTokenizer | _SplitUtf8Tokenizer,
    inner: str,
    *,
    close: bool = True,
    im_end: bool = False,
) -> list[int]:
    ids = [TOK_OPEN, *tokenizer.chars(inner)]
    if close:
        ids.append(TOK_CLOSE)
    if im_end:
        ids.append(TOK_IM_END)
    return ids


def _assert_three_way_span_invariants(audit: TurnProtocolAudit, length: int) -> None:
    """校验 valid_proto / valid_boundary / malformed 三类 span 各自有序不越界且两两互斥。"""
    span_groups = (audit.valid_proto_spans, audit.valid_boundary_spans, audit.malformed_spans)
    for spans in span_groups:
        previous_end = -1
        for start, end in spans:
            assert 0 <= start < end <= length, (spans, length)
            assert start >= previous_end, spans
            previous_end = end
    for i, left in enumerate(span_groups):
        for right in span_groups[i + 1 :]:
            for ls, le in left:
                for rs, re in right:
                    assert le <= rs or re <= ls, (left, right)


class TestQwen35ProtocolViolations:
    """覆盖 Qwen3.5 XML 全部违规码、4 类标注、BPE 跨界剥离、思考区诊断与工厂契约。"""

    def test_all_eleven_violation_codes_and_spans(self, char_tokenizer, char_detector):
        # 全部 11 类畸形均精确检出对应违规码与 span，合法参数内的字面 XML 文本零误杀。
        # 示例:
        #   <tool_call>\n<function=bash>\n</tool_call> -> early_close_before_end_func
        #   <tool_call>\n<function=bash>\n<parameter=command>ls (length) -> unclosed_tool_call + truncated_in_tool_call
        cases: list[tuple[str, str, list[int], Literal["stop", "length"], bool]] = [
            (
                "unclosed_tool_call",
                "unclosed_tool_call",
                _inner_call(
                    char_tokenizer,
                    "\n<function=bash>\n<parameter=command>ls\n</parameter>\n</function>\n",
                    close=False,
                ),
                "stop",
                False,
            ),
            (
                "truncated_in_tool_call",
                "truncated_in_tool_call",
                _inner_call(char_tokenizer, "\n<function=bash>\n<parameter=command>ls", close=False),
                "length",
                True,
            ),
            (
                "nested_multi_function",
                "nested_or_multi_function",
                _inner_call(char_tokenizer, "\n<function=ls>\n</function>\n<function=ls>\n</function>\n"),
                "stop",
                False,
            ),
            (
                "nested_tool_call",
                "nested_or_multi_function",
                [
                    TOK_OPEN,
                    *char_tokenizer.chars("\n<function=ls>\n</function>\n"),
                    TOK_OPEN,
                    *char_tokenizer.chars("\n<function=ls>\n</function>\n"),
                    TOK_CLOSE,
                ],
                "stop",
                False,
            ),
            (
                "missing_function_open_empty",
                "missing_function_open",
                _inner_call(char_tokenizer, "\n"),
                "stop",
                False,
            ),
            (
                "missing_function_open_param_only",
                "missing_function_open",
                _inner_call(char_tokenizer, "\n<parameter=command>ls</parameter>\n"),
                "stop",
                False,
            ),
            (
                "malformed_open_tag_missing_gt",
                "malformed_open_tag",
                _inner_call(char_tokenizer, "\n<function=bash\n<parameter=command>ls</parameter>\n</function>\n"),
                "stop",
                False,
            ),
            (
                "malformed_open_tag_bad_name",
                "malformed_open_tag",
                _inner_call(char_tokenizer, "\n<function=search_web英文>\n</function>\n"),
                "stop",
                False,
            ),
            (
                "malformed_close_tag_attr",
                "malformed_close_tag",
                _inner_call(char_tokenizer, '\n<function=ls>\n</function v2="">\n'),
                "stop",
                False,
            ),
            (
                "malformed_close_tag_im_end",
                "malformed_close_tag",
                [
                    TOK_OPEN,
                    *char_tokenizer.chars("\n<function=bash>\n<parameter=command>ls\n</parameter>\n</function"),
                    TOK_IM_END,
                ],
                "stop",
                False,
            ),
            (
                "early_close_before_end_func_empty",
                "early_close_before_end_func",
                _inner_call(char_tokenizer, "\n<function=bash>\n"),
                "stop",
                False,
            ),
            (
                "early_close_before_end_func_after_param",
                "early_close_before_end_func",
                _inner_call(char_tokenizer, "\n<function=bash>\n<parameter=command>ls\n</parameter>\n"),
                "stop",
                False,
            ),
            (
                "missing_end_param",
                "missing_end_param",
                _inner_call(char_tokenizer, "\n<function=bash>\n<parameter=command>ls\n</function>\n"),
                "stop",
                False,
            ),
            (
                "duplicate_param_key",
                "duplicate_param_key",
                _inner_call(
                    char_tokenizer,
                    "\n<function=bash>\n<parameter=command>a</parameter>\n<parameter=command>b</parameter>\n</function>\n",
                ),
                "stop",
                False,
            ),
            (
                "duplicate_or_extra_close_repeat",
                "duplicate_or_extra_close",
                _inner_call(char_tokenizer, "\n<function=ls>\n</function>" + "\n</function>" * 100 + "\n"),
                "stop",
                False,
            ),
            (
                "duplicate_or_extra_close_garbage",
                "duplicate_or_extra_close",
                _inner_call(char_tokenizer, "\n<function=ls>\n</function>GARBAGE\n"),
                "stop",
                False,
            ),
            (
                "unknown_tool",
                "unknown_tool_or_missing_required",
                _inner_call(char_tokenizer, "\n<function=nope>\n</function>\n"),
                "stop",
                False,
            ),
            (
                "missing_required",
                "unknown_tool_or_missing_required",
                _inner_call(char_tokenizer, "\n<function=bash>\n</function>\n"),
                "stop",
                False,
            ),
        ]
        for case_name, expected_code, ids, finish, expected_truncated in cases:
            audit = char_detector.inspect_turn(output_ids=ids, tools=TOOLS, finish_reason=finish)
            assert audit.family == "qwen3_5"
            assert audit.is_malformed, case_name
            assert expected_code in audit.violations, (case_name, audit.violations)
            assert audit.malformed_spans, case_name
            assert audit.valid_tool_call_count == 0, case_name
            assert audit.truncated_in_tool_call is expected_truncated, case_name
            assert audit.valid_proto_spans == () and audit.valid_boundary_spans == (), case_name
            _assert_three_way_span_invariants(audit, len(ids))

        # 孤立控制关闭 token 与紧邻 </tool_call> 的额外字面闭合均报 duplicate_or_extra_close。
        orphan = [*_inner_call(char_tokenizer, "\n<function=ls>\n</function>\n"), TOK_CLOSE]
        orphan_audit = char_detector.inspect_turn(orphan, TOOLS, "stop")
        assert orphan_audit.is_malformed and "duplicate_or_extra_close" in orphan_audit.violations
        assert orphan_audit.valid_tool_call_count == 1
        _assert_three_way_span_invariants(orphan_audit, len(orphan))

        trailing_closer = [
            *_inner_call(char_tokenizer, "\n<function=ls>\n</function>\n"),
            *char_tokenizer.chars("\n</function>"),
        ]
        trailing_audit = char_detector.inspect_turn(trailing_closer, TOOLS, "stop")
        assert trailing_audit.is_malformed and "duplicate_or_extra_close" in trailing_audit.violations
        _assert_three_way_span_invariants(trailing_audit, len(trailing_closer))

        # 多参合法工具值内的字面 </parameter></function> 与 '>' 零误杀且正文 '>' 保持 CONTENT(0)。
        literal_ids = _inner_call(
            char_tokenizer,
            "\n<function=Edit>\n"
            "<parameter=old_string>\n"
            'if s == "</parameter></function>bar": x = 1 > 0\n'
            "</parameter>\n"
            "<parameter=new_string>y = 2 > 1</parameter>\n"
            "</function>\n",
        )
        literal_audit = char_detector.inspect_turn(literal_ids, TOOLS, "stop")
        assert not literal_audit.is_malformed, literal_audit
        assert literal_audit.violations == () and literal_audit.malformed_spans == ()
        assert literal_audit.valid_tool_call_count == 1
        _assert_three_way_span_invariants(literal_audit, len(literal_ids))
        classes = char_detector.build_proto_token_class(literal_audit, len(literal_ids))
        gt_positions = [i for i, tid in enumerate(literal_ids) if tid == 100 + ord(">")]
        # 参数正文里的两个 '>'（1 > 0 与 2 > 1）必须落 CONTENT(0)。
        assert any(classes[pos] == int(ProtocolTokenClass.CONTENT) for pos in gt_positions)

    def test_unclosed_function_reopen_after_parameter_close(self, char_tokenizer, char_detector):
        # 回归 d58ab050c：参数闭合（良构 </parameter> 或残缺 </parameter）后缺 </function> 直接重开 <function=...> 必判 nested_or_multi_function。
        # 示例:
        #   改前: </parameter>\n<function=bash>... 被吞入参数正文导致漏报
        #   改后: 良构/残缺两处 lookahead 均识别 <function=...> 为结构边界 -> nested_or_multi_function
        reopened_valid_close = _inner_call(
            char_tokenizer,
            "\n<function=bash>\n<parameter=command>ls</parameter>\n"
            "<function=bash>\n<parameter=command>pwd</parameter>\n</function>\n",
        )
        audit_valid = char_detector.inspect_turn(reopened_valid_close, TOOLS, "stop")
        assert audit_valid.is_malformed
        assert "nested_or_multi_function" in audit_valid.violations
        assert audit_valid.valid_tool_call_count == 0 and audit_valid.malformed_spans
        _assert_three_way_span_invariants(audit_valid, len(reopened_valid_close))

        reopened_malformed_close = _inner_call(
            char_tokenizer,
            "\n<function=bash>\n<parameter=command>ls</parameter\n"
            "<function=bash>\n<parameter=command>pwd</parameter>\n</function>\n",
        )
        audit_malformed = char_detector.inspect_turn(reopened_malformed_close, TOOLS, "stop")
        assert audit_malformed.is_malformed
        assert "malformed_close_tag" in audit_malformed.violations
        assert "nested_or_multi_function" in audit_malformed.violations
        assert audit_malformed.valid_tool_call_count == 0 and audit_malformed.malformed_spans
        _assert_three_way_span_invariants(audit_malformed, len(reopened_malformed_close))

        # 负对照：参数值文本中出现字面 <function=foo>（无前置 </parameter> 闭合）不误杀。
        literal_func_ids = _inner_call(
            char_tokenizer,
            "\n<function=bash>\n<parameter=command>echo '<function=bash>'</parameter>\n</function>\n",
        )
        literal_audit = char_detector.inspect_turn(literal_func_ids, TOOLS, "stop")
        assert not literal_audit.is_malformed and literal_audit.valid_tool_call_count == 1

    def test_valid_calls_four_class_boundary_vs_skeleton_and_bpe_cross_boundary(self):
        # 4 类标注精确区分决策边界(3)与必选骨架(1)，跨界 BPE token（'=bash'/'=command'/'=new'）剥离回 CONTENT(0)。
        # 示例:
        #   ['<tool_call>', '\n', '<', 'function', '=bash', '>', '\n', '<', 'parameter', '=command', '>', ...]
        #   classes: [3, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, ..., 3(\n), 3(</), 1(parameter), 1(>), ..., 1(</function>), 1(</tool_call>)]
        tok = _BpeQwenTokenizer()
        detector = Qwen35XmlToolDetector(tok)

        bash_text = "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
        bash_ids = tok.encode(bash_text)
        bash_pieces = [tok.decode([tid]) for tid in bash_ids]
        bash_audit = detector.inspect_turn(bash_ids, tools=TOOLS, finish_reason="stop")
        assert not bash_audit.is_malformed and bash_audit.valid_tool_call_count == 1
        _assert_three_way_span_invariants(bash_audit, len(bash_ids))
        bash_cls = detector.build_proto_token_class(bash_audit, len(bash_ids))

        # 跨界 BPE token '=bash' 与 '=command' 必须剥离为 CONTENT(0)。
        assert bash_cls[bash_pieces.index("=bash")] == int(ProtocolTokenClass.CONTENT)
        assert bash_cls[bash_pieces.index("=command")] == int(ProtocolTokenClass.CONTENT)

        # '<tool_call>' 归 BOUNDARY(3)；'<', 'function', '>', '<', 'parameter', '>' 归 VALID_PROTO(1)。
        assert bash_pieces[0] == "<tool_call>"
        assert bash_cls[0] == int(ProtocolTokenClass.VALID_PROTO_BOUNDARY)
        assert bash_cls[bash_pieces.index("function")] == int(ProtocolTokenClass.VALID_PROTO)
        assert bash_cls[bash_pieces.index("parameter")] == int(ProtocolTokenClass.VALID_PROTO)
        first_param_lt = bash_pieces.index("parameter") - 1
        assert bash_pieces[first_param_lt] == "<"
        assert bash_cls[first_param_lt] == int(ProtocolTokenClass.VALID_PROTO)

        # 参数值尾 '\n' 与 '</parameter>' 首 token '</' 归 BOUNDARY(3)，后续 'parameter'/'>' 归 VALID_PROTO(1)。
        close_param_slash = next(
            i for i in range(len(bash_pieces) - 1) if bash_pieces[i] == "</" and bash_pieces[i + 1] == "parameter"
        )
        assert bash_pieces[close_param_slash - 1] == "\n"
        assert bash_cls[close_param_slash - 1] == int(ProtocolTokenClass.VALID_PROTO_BOUNDARY)
        assert bash_cls[close_param_slash] == int(ProtocolTokenClass.VALID_PROTO_BOUNDARY)
        assert bash_cls[close_param_slash + 1] == int(ProtocolTokenClass.VALID_PROTO)
        assert bash_cls[close_param_slash + 2] == int(ProtocolTokenClass.VALID_PROTO)

        # 单参 bash 已穷尽全部声明参数，'</function>\n</tool_call>' 全部归确定性骨架 VALID_PROTO(1)。
        close_func_slash = next(
            i for i in range(len(bash_pieces) - 1) if bash_pieces[i] == "</" and bash_pieces[i + 1] == "function"
        )
        for idx in range(close_func_slash, len(bash_pieces)):
            assert bash_cls[idx] == int(ProtocolTokenClass.VALID_PROTO), (idx, bash_pieces[idx], bash_cls[idx])

        # 多参 Edit（含可选 replace_all）：第 2 参 '<' 标 BOUNDARY(3)、'=new' 归 CONTENT(0)，未穷尽可选参时 '</' 标 BOUNDARY(3)。
        partial_edit = (
            "<tool_call>\n<function=Edit>\n"
            "<parameter=old_string>\na\n</parameter>\n"
            "<parameter=new_string>\nb\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        partial_ids = tok.encode(partial_edit)
        partial_pieces = [tok.decode([tid]) for tid in partial_ids]
        partial_audit = detector.inspect_turn(partial_ids, tools=TOOLS, finish_reason="stop")
        assert not partial_audit.is_malformed
        _assert_three_way_span_invariants(partial_audit, len(partial_ids))
        partial_cls = detector.build_proto_token_class(partial_audit, len(partial_ids))

        eq_new_idx = partial_pieces.index("=new")
        assert partial_cls[eq_new_idx] == int(ProtocolTokenClass.CONTENT)
        assert partial_pieces[eq_new_idx - 2] == "<" and partial_pieces[eq_new_idx - 1] == "parameter"
        assert partial_cls[eq_new_idx - 2] == int(ProtocolTokenClass.VALID_PROTO_BOUNDARY)
        assert partial_cls[eq_new_idx - 1] == int(ProtocolTokenClass.VALID_PROTO)

        partial_close_func = next(
            i
            for i in range(len(partial_pieces) - 1)
            if partial_pieces[i] == "</" and partial_pieces[i + 1] == "function"
        )
        assert partial_cls[partial_close_func] == int(ProtocolTokenClass.VALID_PROTO_BOUNDARY)
        assert partial_cls[partial_close_func + 1] == int(ProtocolTokenClass.VALID_PROTO)

        # 全部 3 个声明参数均出现后，'</function>' 首 token '</' 回归确定性骨架 VALID_PROTO(1)。
        full_edit = (
            "<tool_call>\n<function=Edit>\n"
            "<parameter=old_string>\na\n</parameter>\n"
            "<parameter=new_string>\nb\n</parameter>\n"
            "<parameter=replace_all>\ntrue\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        full_ids = tok.encode(full_edit)
        full_pieces = [tok.decode([tid]) for tid in full_ids]
        full_audit = detector.inspect_turn(full_ids, tools=TOOLS, finish_reason="stop")
        assert not full_audit.is_malformed
        full_cls = detector.build_proto_token_class(full_audit, len(full_ids))
        full_close_func = next(
            i for i in range(len(full_pieces) - 1) if full_pieces[i] == "</" and full_pieces[i + 1] == "function"
        )
        assert full_cls[full_close_func] == int(ProtocolTokenClass.VALID_PROTO)

        # 纯可选参数工具的首个 '<parameter=' 属可选分支，首 token '<' 标 BOUNDARY(3)。
        opt_ids = tok.encode(
            "<tool_call>\n<function=optional_only>\n<parameter=flag>\ntrue\n</parameter>\n</function>\n</tool_call>"
        )
        opt_pieces = [tok.decode([tid]) for tid in opt_ids]
        opt_audit = detector.inspect_turn(opt_ids, tools=TOOLS, finish_reason="stop")
        assert not opt_audit.is_malformed
        opt_cls = detector.build_proto_token_class(opt_audit, len(opt_ids))
        opt_param_lt = opt_pieces.index("parameter") - 1
        assert opt_pieces[opt_param_lt] == "<"
        assert opt_cls[opt_param_lt] == int(ProtocolTokenClass.VALID_PROTO_BOUNDARY)

    def test_thinking_region_protocol_spam_heredoc_and_empty_param_diagnostics(self):
        # <think> 内 3 条协议复读规则精确判畸形且对正常教学示例零误杀；合法调用内未闭合 heredoc 与空参数计入早警诊断。
        # 示例:
        #   <think>plan\n</parameter>\n</parameter>\n</parameter></think>... -> think_protocol_spam, think_proto_tag_count=3
        #   cat << 'EOF' > a.py\nprint(1) (无 EOF) -> is_malformed=False, truncated_heredoc_count=1
        tok = _BpeQwenTokenizer()
        detector = Qwen35XmlToolDetector(tok)

        # 规则 1：闭合 <think> 同标签连续重复 >= 3 与未闭合 <think> 撞 length。
        closed_spam = tok.encode(
            "<think>check plan\n</parameter>\n</parameter>\n</parameter>\n</think>\n"
            "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
        )
        audit_closed = detector.inspect_turn(closed_spam, tools=TOOLS, finish_reason="stop")
        assert audit_closed.is_malformed and "think_protocol_spam" in audit_closed.violations
        assert audit_closed.think_proto_tag_count == 3
        _assert_three_way_span_invariants(audit_closed, len(closed_spam))
        cls_closed = detector.build_proto_token_class(audit_closed, len(closed_spam))
        assert cls_closed[1] == int(ProtocolTokenClass.CONTENT)
        assert int(ProtocolTokenClass.MALFORMED_PROTO) in cls_closed

        unclosed_spam = tok.encode("<think>loop\n" + "</parameter>\n" * 6)
        audit_unclosed = detector.inspect_turn(unclosed_spam, tools=TOOLS, finish_reason="length")
        assert audit_unclosed.is_malformed and "think_protocol_spam" in audit_unclosed.violations
        assert audit_unclosed.think_proto_tag_count == 6 and audit_unclosed.malformed_spans
        _assert_three_way_span_invariants(audit_unclosed, len(unclosed_spam))

        # 规则 2：混合闭合标签连续突发 >= 5。
        burst_ids = tok.encode("<think></parameter></function></tool_call></parameter></function></think>ok")
        burst_audit = detector.inspect_turn(burst_ids, tools=TOOLS, finish_reason="stop")
        assert burst_audit.is_malformed and "think_protocol_spam" in burst_audit.violations

        # 规则 3：单 <think> 块高密度溢出（>=20 个闭合标签且占比 >=15%）。
        dense_ids = tok.encode("<think>" + "x </parameter> y </function> " * 10 + "</think>ok")
        dense_audit = detector.inspect_turn(dense_ids, tools=TOOLS, finish_reason="stop")
        assert dense_audit.is_malformed and "think_protocol_spam" in dense_audit.violations

        # 正常讨论、完整示例、单测断言均零误杀，但仍记录早警 think_proto_tag_count。
        benign_thinks = [
            "<think>Ensure </parameter> is not emitted early.</think>done",
            (
                "<think>Example:\n"
                "<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>\n"
                "</think>done"
            ),
            '<think>assert a == "</parameter>"\nassert b == "</parameter>"\nassert c == "</parameter>"\n</think>done',
        ]
        for text in benign_thinks:
            audit = detector.inspect_turn(tok.encode(text), tools=TOOLS, finish_reason="stop")
            assert not audit.is_malformed, (text, audit)
            assert audit.violations == () and audit.think_proto_tag_count >= 1

        # 未闭合 heredoc 诊断 vs 闭合/here-string/位运算/注释负对照。
        heredoc_bad = detector.inspect_turn(
            tok.encode(
                "<tool_call>\n<function=bash>\n<parameter=command>\n"
                "cat << 'EOF' > a.py\nprint(1)\n"
                "</parameter>\n</function>\n</tool_call>"
            ),
            tools=TOOLS,
            finish_reason="stop",
        )
        assert not heredoc_bad.is_malformed
        assert heredoc_bad.truncated_heredoc_count == 1 and heredoc_bad.empty_param_count == 0

        for benign_cmd in (
            "cat << 'EOF' > a.py\nprint(1)\nEOF",
            "cat <<-EOF > a.py\n\tprint(1)\n\tEOF",
            'cat <<< "hello"',
            "x = a << b",
            "# comment << 'EOF'\necho ok",
        ):
            ok_audit = detector.inspect_turn(
                tok.encode(
                    f"<tool_call>\n<function=bash>\n<parameter=command>\n{benign_cmd}\n</parameter>\n</function>\n</tool_call>"
                ),
                tools=TOOLS,
                finish_reason="stop",
            )
            assert not ok_audit.is_malformed and ok_audit.truncated_heredoc_count == 0, benign_cmd

        # 纯空白参数值计入 empty_param_count 且不判 malformed。
        empty_param = detector.inspect_turn(
            tok.encode(
                "<tool_call>\n<function=bash>\n<parameter=command>\n   \n</parameter>\n</function>\n</tool_call>"
            ),
            tools=TOOLS,
            finish_reason="stop",
        )
        assert not empty_param.is_malformed
        assert empty_param.empty_param_count == 1 and empty_param.truncated_heredoc_count == 0

    def test_prompt_starts_in_thinking_and_thinking_region_skips_normal_calls(self, char_tokenizer, char_detector):
        # prompt_starts_in_thinking 按最后一对 <think>/</think> 判定思考态，且 starts_in_thinking=True 跳过 </think> 前的普通文本。
        assert char_detector.prompt_starts_in_thinking(None) is False
        assert char_detector.prompt_starts_in_thinking([]) is False
        assert char_detector.prompt_starts_in_thinking([*char_tokenizer.chars("hi"), TOK_THINK]) is True
        assert (
            char_detector.prompt_starts_in_thinking([TOK_THINK, *char_tokenizer.chars("plan"), TOK_END_THINK]) is False
        )
        assert (
            char_detector.prompt_starts_in_thinking(
                [TOK_THINK, TOK_END_THINK, *char_tokenizer.chars("again"), TOK_THINK]
            )
            is True
        )

        # starts_in_thinking=True 下，</think> 前的普通示例被跳过，</think> 后的真实调用正常审计。
        starts_ids = [
            *char_tokenizer.chars("considering <tool_call><function=bad></parameter>"),
            TOK_END_THINK,
            *_inner_call(char_tokenizer, "\n<function=ls>\n</function>\n"),
        ]
        audit = char_detector.inspect_turn(starts_ids, TOOLS, "stop", starts_in_thinking=True)
        assert not audit.is_malformed and audit.valid_tool_call_count == 1
        assert audit.think_proto_tag_count == 1

        # starts_in_thinking=True 下在 <|im_end|> 截断且无复读时不误杀；含复读时照常捕获。
        im_end_benign = [*char_tokenizer.chars("thinking about <tool_call><function=x>"), TOK_IM_END]
        assert not char_detector.inspect_turn(im_end_benign, TOOLS, "stop", starts_in_thinking=True).is_malformed

        im_end_spam = [*char_tokenizer.chars("</parameter>\n</parameter>\n</parameter>"), TOK_IM_END]
        spam_audit = char_detector.inspect_turn(im_end_spam, TOOLS, "stop", starts_in_thinking=True)
        assert spam_audit.is_malformed and "think_protocol_spam" in spam_audit.violations

    def test_split_utf8_multibyte_decode_is_linear_and_exact(self):
        # 多字节 UTF-8 跨 token 切分按 O(N) 缓冲增量解码，公开审计 span 与 token 索引严格对齐，尾部残缺安全 flush 且无共享可变实例状态。
        # 示例:
        #   <think>你好😀</parameter></parameter></parameter></think> (你好😀占 3+3+4=10 字节 token)
        #   malformed_spans 起始位必须精确落在 token 11（1 + 10），而非按字符数偏移到 4
        tok = _SplitUtf8Tokenizer()
        detector = Qwen35XmlToolDetector(tok)
        assert not hasattr(detector, "token_char_spans")

        # "你好😀" -> 3 + 3 + 4 = 10 个字节 token；紧随其后的 spam 起始 token 精确落在索引 11。
        utf8_prefix = tok.encode("你好😀")
        assert len(utf8_prefix) == 10
        spam_ids = [TOK_THINK, *utf8_prefix, *tok.encode("</parameter></parameter></parameter>"), TOK_END_THINK]
        spam_audit = detector.inspect_turn(spam_ids, TOOLS, "stop")
        assert spam_audit.is_malformed and "think_protocol_spam" in spam_audit.violations
        assert spam_audit.malformed_spans == ((1 + len(utf8_prefix), len(spam_ids) - 1),)
        spam_classes = detector.build_proto_token_class(spam_audit, len(spam_ids))
        assert spam_classes[: 1 + len(utf8_prefix)] == [int(ProtocolTokenClass.CONTENT)] * (1 + len(utf8_prefix))
        assert spam_classes[1 + len(utf8_prefix) : -1] == [int(ProtocolTokenClass.MALFORMED_PROTO)] * (
            len(spam_ids) - 2 - len(utf8_prefix)
        )
        assert not hasattr(detector, "token_char_spans")

        # 合法调用内含跨 token 中文/Emoji 与 '>' 零误杀，正文（含 10 个多字节 token 与 '>'）全部保持 CONTENT(0)。
        prefix_part = "\n<function=bash>\n<parameter=command>\n"
        value_part = "你好😀 >"
        suffix_part = "\n</parameter>\n</function>\n"
        value_ids = _inner_call(tok, prefix_part + value_part + suffix_part)
        value_audit = detector.inspect_turn(value_ids, TOOLS, "stop")
        assert not value_audit.is_malformed and value_audit.valid_tool_call_count == 1
        _assert_three_way_span_invariants(value_audit, len(value_ids))
        value_classes = detector.build_proto_token_class(value_audit, len(value_ids))
        val_start = 1 + len(tok.encode(prefix_part))
        val_end = val_start + len(tok.encode(value_part))
        assert value_classes[val_start:val_end] == [int(ProtocolTokenClass.CONTENT)] * (val_end - val_start)

        # 线性复杂度：解码总 token 元素数与输入长度呈 O(N)，绝不退化为 O(N^2)。
        linear_tok = _SplitUtf8Tokenizer()
        linear_detector = Qwen35XmlToolDetector(linear_tok)
        large_ids = linear_tok.encode("前缀 " + "你" * 1000 + "😀" * 200)
        assert not linear_detector.inspect_turn(large_ids, tools=[], finish_reason="stop").is_malformed
        assert linear_tok.decoded_token_total < 6 * len(large_ids)

        # 尾部不完整 UTF-8 字节安全 flush，不抛异常；在畸形标签中也能对齐合法 token span。
        incomplete_tok = _SplitUtf8Tokenizer()
        incomplete_detector = Qwen35XmlToolDetector(incomplete_tok)
        incomplete_ids = [*incomplete_tok.encode("你"), incomplete_tok._BYTE_BASE + 0xE4]
        incomplete_audit = incomplete_detector.inspect_turn(incomplete_ids, tools=[], finish_reason="stop")
        assert not incomplete_audit.is_malformed
        assert incomplete_detector.build_proto_token_class(incomplete_audit, len(incomplete_ids)) == [0, 0, 0, 0]

        incomplete_tag_ids = [
            TOK_OPEN,
            *incomplete_tok.encode("<function=你"),
            incomplete_tok._BYTE_BASE + 0xE4,
            *incomplete_tok.encode(">"),
            TOK_CLOSE,
        ]
        incomplete_tag_audit = incomplete_detector.inspect_turn(incomplete_tag_ids, TOOLS, "stop")
        assert incomplete_tag_audit.is_malformed and "malformed_open_tag" in incomplete_tag_audit.violations
        _assert_three_way_span_invariants(incomplete_tag_audit, len(incomplete_tag_ids))
        assert not hasattr(incomplete_detector, "token_char_spans")

    def test_build_proto_token_class_precedence_and_ignored_label_reset(self, char_detector):
        # build_proto_token_class 强制 MALFORMED(2) > BOUNDARY(3) > VALID(1) > CONTENT(0)，且 labels[pos]==-100 强制归 CONTENT(0)。
        # 示例:
        #   valid=[0..6), boundary=[2..5), malformed=[3..4) -> [1, 1, 3, 2, 3, 1, 0]
        #   labels=[10, -100, -100, -100, 14, 15, 16]      -> [1, 0, 0, 0, 3, 1, 0]
        synthetic = TurnProtocolAudit(
            family="qwen3_5",
            is_malformed=True,
            violations=("malformed_close_tag",),
            valid_proto_spans=((0, 6),),
            valid_boundary_spans=((2, 5),),
            malformed_spans=((3, 4),),
        )
        assert char_detector.build_proto_token_class(synthetic, 7) == [1, 1, 3, 2, 3, 1, 0]
        labels = [10, -100, -100, -100, 14, 15, 16]
        assert char_detector.build_proto_token_class(synthetic, 7, labels=labels) == [1, 0, 0, 0, 3, 1, 0]

        # 空输出序列返回干净空审计，build_proto_token_class 返回空列表。
        empty_audit = char_detector.inspect_turn([], tools=TOOLS, finish_reason="stop")
        assert not empty_audit.is_malformed and empty_audit.violations == ()
        assert char_detector.build_proto_token_class(empty_audit, 0) == []

    def test_build_tool_protocol_detector_routing_and_audit_contract(self, char_tokenizer):
        # 校验 ProtocolTokenClass 枚举值、TurnProtocolAudit 冻结契约、ToolTurn.all_params 与工厂路由及非法 family 报错。
        assert (
            int(ProtocolTokenClass.CONTENT),
            int(ProtocolTokenClass.VALID_PROTO),
            int(ProtocolTokenClass.MALFORMED_PROTO),
            int(ProtocolTokenClass.VALID_PROTO_BOUNDARY),
        ) == (0, 1, 2, 3)

        audit = TurnProtocolAudit(
            family="qwen3_5",
            is_malformed=False,
            violations=(),
            valid_proto_spans=(),
            malformed_spans=(),
        )
        assert audit.truncated_in_tool_call is False
        assert audit.valid_tool_call_count == 0
        assert audit.valid_boundary_spans == ()
        assert audit.think_proto_tag_count == 0
        assert audit.empty_param_count == 0
        assert audit.truncated_heredoc_count == 0
        with pytest.raises(AttributeError):
            audit.is_malformed = True  # type: ignore[misc]

        assert build_tool_protocol_detector(None, char_tokenizer) is None
        assert build_tool_protocol_detector("none", char_tokenizer) is None
        assert build_tool_protocol_detector("glm", char_tokenizer) is None
        built = build_tool_protocol_detector("qwen3_5", char_tokenizer)
        assert isinstance(built, Qwen35XmlToolDetector)
        assert isinstance(built, ToolProtocolDetector)
        for bad_family in ("unknown", "off", "xml", "qwen3"):
            with pytest.raises(ValueError, match="Unknown tool protocol family"):
                build_tool_protocol_detector(bad_family, char_tokenizer)

        # ToolTurn.from_tools 填充 all_params（含可选属性），同名重复声明丢弃 required 与 all_params。
        turn = ToolTurn.from_tools(0, 5, "req", TOOLS, False)
        assert turn.all_params["Edit"] == frozenset({"old_string", "new_string", "replace_all"})
        assert turn.all_params["bash"] == frozenset({"command"})
        dup_turn = ToolTurn.from_tools(0, 5, "req", [TOOLS[0], TOOLS[0]], False)
        assert "bash" not in dup_turn.required and "bash" not in dup_turn.all_params


class TestQwen35MutationFuzz:
    """确定性变异 Fuzz 与多轮离线 inspect() 坐标平移验证。"""

    def test_deterministic_mutation_fuzz_preserves_span_disjointness_and_precedence(
        self, char_tokenizer, char_detector
    ):
        # 2000 次固定随机种子变异（删闭合/插重复/交换标签/随机截断/插垃圾）全部判畸形，且 3 类 span 两两互斥不越界。
        inner = "\n<function=bash>\n<parameter=command>\ngit status --short && echo done\n</parameter>\n</function>\n"
        base_ids = _inner_call(char_tokenizer, inner)
        close_index = len(base_ids) - 1
        func_close_start = inner.index("</function>") + 1
        func_close_len = len("</function>")
        param_close_start = inner.index("</parameter>") + 1
        param_close_len = len("</parameter>")
        func_open_gt = 1 + inner.index("<function=bash>") + len("<function=bash>") - 1
        garbage = [
            char_tokenizer.chars("junk"),
            char_tokenizer.chars("</function>"),
            char_tokenizer.chars("</parameter>"),
            char_tokenizer.chars("<parameter=x>"),
            char_tokenizer.chars(">"),
            [TOK_CLOSE],
        ]
        rng = random.Random(20261222)
        start_time = time.perf_counter()
        for iteration in range(2000):
            kind = iteration % 5
            mutated = list(base_ids)
            finish_reason: Literal["stop", "length"] = "stop"
            if kind == 0:
                which = rng.randrange(3)
                if which == 0:
                    del mutated[func_close_start : func_close_start + func_close_len]
                elif which == 1:
                    del mutated[param_close_start : param_close_start + param_close_len]
                else:
                    del mutated[close_index]
            elif kind == 1:
                insert_at = rng.choice([func_close_start + func_close_len, len(mutated) - 1, func_open_gt + 1])
                mutated[insert_at:insert_at] = char_tokenizer.chars(
                    rng.choice(["</function>", "</parameter>", "</function></function>"])
                )
            elif kind == 2:
                first = mutated[param_close_start : param_close_start + param_close_len]
                second = mutated[func_close_start : func_close_start + func_close_len]
                mutated[param_close_start : func_close_start + func_close_len] = (
                    second + mutated[param_close_start + param_close_len : func_close_start] + first
                )
            elif kind == 3:
                cut = rng.randrange(1, len(mutated) - 1)
                mutated = mutated[:cut]
                finish_reason = rng.choice(["stop", "length"])
            else:
                insert_at = rng.choice([1, func_open_gt + 1, len(mutated) - 1])
                mutated[insert_at:insert_at] = copy.copy(rng.choice(garbage))

            audit = char_detector.inspect_turn(mutated, TOOLS, finish_reason)
            assert audit.is_malformed, (iteration, kind, audit)
            assert audit.violations, (iteration, kind, audit)
            _assert_three_way_span_invariants(audit, len(mutated))
            classes = char_detector.build_proto_token_class(audit, len(mutated))
            assert len(classes) == len(mutated)
            assert int(ProtocolTokenClass.MALFORMED_PROTO) in classes

        elapsed = time.perf_counter() - start_time
        assert elapsed < 15.0, f"fuzz took too long: {elapsed:.2f}s"

        # 相同输入重复调用保持严格确定性。
        sample = _inner_call(char_tokenizer, "\n<function=bash>\n<parameter=command>x</parameter>\n</function>")
        assert char_detector.inspect_turn(sample, TOOLS, "stop") == char_detector.inspect_turn(sample, TOOLS, "stop")

    def test_offline_inspect_multi_turn_offsets_and_optional_param_parity(self):
        # 多轮离线 inspect() 精确平移 3 类 span、复用 ToolTurn.all_params 保持可选参数边界一致，并校验越界/重叠轮。
        tok = _BpeQwenTokenizer()
        detector = Qwen35XmlToolDetector(tok)

        prompt1 = tok.encode("user: edit file")
        turn1_ids = tok.encode(
            "<tool_call>\n<function=Edit>\n"
            "<parameter=old_string>\na\n</parameter>\n"
            "<parameter=new_string>\nb\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        obs_and_prompt2 = [*tok.encode("tool_ok\nuser: run cmd"), TOK_THINK]
        turn2_ids = tok.encode(
            "checking </parameter> once</think>\n<tool_call>\n<function=bash>\n<parameter=command>ls"
        )

        full_ids = [*prompt1, *turn1_ids, *obs_and_prompt2, *turn2_ids]
        t1_start = len(prompt1)
        t1_end = t1_start + len(turn1_ids)
        t2_start = t1_end + len(obs_and_prompt2)
        t2_end = t2_start + len(turn2_ids)

        turns = [
            ToolTurn.from_tools(t1_start, t1_end, "req-1", TOOLS, False),
            ToolTurn.from_tools(t2_start, t2_end, "req-2", TOOLS, True),
        ]
        full_audit = detector.inspect(full_ids, turns)
        single1 = detector.inspect_turn(turn1_ids, tools=TOOLS, finish_reason="stop", starts_in_thinking=False)
        single2 = detector.inspect_turn(turn2_ids, tools=TOOLS, finish_reason="length", starts_in_thinking=True)

        assert full_audit.is_malformed is True
        assert full_audit.truncated_in_tool_call is True
        assert full_audit.valid_tool_call_count == 1
        assert full_audit.think_proto_tag_count == 1
        assert "truncated_in_tool_call" in full_audit.violations
        assert "unclosed_tool_call" in full_audit.violations
        _assert_three_way_span_invariants(full_audit, len(full_ids))

        # 第 1 轮（含未穷尽可选参 replace_all）与第 2 轮（prompt 以 <think> 结尾）平移结果与单轮完全一致。
        full_classes = detector.build_proto_token_class(full_audit, len(full_ids))
        assert full_classes[:t1_start] == [0] * t1_start
        assert full_classes[t1_start:t1_end] == detector.build_proto_token_class(single1, len(turn1_ids))
        assert full_classes[t1_end:t2_start] == [0] * len(obs_and_prompt2)
        assert full_classes[t2_start:t2_end] == detector.build_proto_token_class(single2, len(turn2_ids))

        # 越界或重叠 ToolTurn 必须显式报错。
        with pytest.raises(ValueError, match="Tool turn outside the trace or overlapping"):
            detector.inspect(full_ids, [ToolTurn.from_tools(0, len(full_ids) + 1, "bad", TOOLS, False)])
        with pytest.raises(ValueError, match="Tool turn outside the trace or overlapping"):
            detector.inspect(
                full_ids,
                [
                    ToolTurn.from_tools(t1_start, t1_end, "r1", TOOLS, False),
                    ToolTurn.from_tools(t1_end - 1, t2_end, "r2", TOOLS, False),
                ],
            )


def _async_test(fn):
    """不依赖 pytest-asyncio，直接以 asyncio.run 执行异步 HTTP 黑盒测试。"""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


_ANTHROPIC_BASH_TOOLS = [
    {
        "name": "bash",
        "description": "run shell command",
        "input_schema": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    }
]


@asynccontextmanager
async def _protocol_http_env(
    tmp_path: Path,
    *,
    mode: ProtocolEnforcementMode,
    family: ToolProtocolFamily,
    leased: bool = True,
    model_step: int = 0,
):
    """复用 session_server harness 在本地启动带协议执行器的真实 HTTP SessionServer。"""
    tokenizer_dir = make_tokenizer_dir(tmp_path, style="qwen3_5")
    backend = FakeBackend()
    await backend.start()
    ray_boundary = FakeRayBoundary().install()
    monkeypatch = pytest.MonkeyPatch()
    server: SessionServer | None = None
    client: aiohttp.ClientSession | None = None
    try:
        store_cls = RolloutTraceStore.__ray_metadata__.modified_class
        store = LocalRayStoreProxy(store_cls())
        monkeypatch.setattr(session_server_module, "get_store", lambda matcher=None: store)
        port = _find_free_port()
        server_kwargs: dict[str, Any] = {
            "worker_base_url": backend.url,
            "tokenizer_path": tokenizer_dir,
            "host": "127.0.0.1",
            "port": port,
            "request_timeout": 5.0,
            "tool_protocol_enforcement": mode,
            "tool_protocol_family": family,
        }
        if leased:
            server_kwargs["cross_weight_update_rollout"] = CrossWeightUpdateRolloutConfig(
                wait_timeout=30.0,
                freeze_timeout=10.0,
                drain_timeout=10.0,
            )
        server = SessionServer(**server_kwargs)
        await server.start()
        if leased:
            assert server.request_gate is not None
            await server.request_gate.seal(1)
            await server.request_gate.install_version(1, model_step)
            await server.request_gate.reopen(1)
        client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10))
        yield AcceptanceEnv(
            tmp_path=tmp_path,
            tokenizer_dir=tokenizer_dir,
            backend=backend,
            ray_boundary=ray_boundary,
            store=store,
            server=server,
            client=client,
            leased=leased,
            model_step=model_step,
        )
    finally:
        if client is not None:
            await client.close()
        if server is not None:
            await server.stop()
        await backend.close()
        monkeypatch.undo()
        ray_boundary.uninstall()


def _make_openai_sse_response(
    *,
    output_ids: list[int],
    finish_reason: str = "tool_calls",
    tool_calls: list[dict[str, Any]] | None = None,
) -> web.Response:
    logprob_pairs = [[-0.1, tid] for tid in output_ids]
    delta: dict[str, Any] = {"role": "assistant", "content": ""}
    if tool_calls is not None:
        delta["tool_calls"] = [
            {
                "index": idx,
                "id": tc["id"],
                "type": tc["type"],
                "function": tc["function"],
            }
            for idx, tc in enumerate(tool_calls)
        ]
    chunk = {
        "id": "chatcmpl-sse",
        "object": "chat.completion.chunk",
        "model": "fake-model",
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "output_ids": list(output_ids),
                "output_token_logprobs": logprob_pairs,
                "finish_reason": finish_reason,
            }
        ],
    }
    sse_body = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode("utf-8")
    return web.Response(status=200, content_type="text/event-stream", body=sse_body)


class TestSessionServerProtocolEnforcementHTTP:
    """基于真实本地 HTTP SessionServer 验证 off / audit / enforce 在线协议挂接行为。"""

    @_async_test
    async def test_off_mode_zero_pollution_and_rejects_legacy_shadow_enum(self, tmp_path: Path):
        # off 模式零检测器构造、零审计与零改写；RolloutConfig / Enforcer / SessionServer 均拒绝已裁撤枚举值。
        # 示例:
        #   mode="off", family="qwen3_5" -> detector is None, HTTP 200 原样返回, TurnNode.protocol_audit is None
        #   mode="shadow"                -> RolloutConfig / ToolProtocolEnforcer / SessionServer 均立即报错
        cfg = RolloutConfig(model_path="dummy-model", context_length=4096)
        assert cfg.tool_protocol_enforcement == "off"
        assert cfg.tool_protocol_family == "none"

        legacy_mode: Any = "shadow"
        with pytest.raises(ValidationError):
            RolloutConfig(model_path="dummy-model", context_length=4096, tool_protocol_enforcement=legacy_mode)

        class _BoomTokenizer:
            def convert_tokens_to_ids(self, *_args, **_kwargs):
                raise AssertionError("off mode must not build protocol detector")

            def encode(self, *_args, **_kwargs):
                raise AssertionError("off mode must not build protocol detector")

        enforcer_off = ToolProtocolEnforcer(mode="off", family="qwen3_5", tokenizer=_BoomTokenizer())
        assert enforcer_off.detector is None
        assert enforcer_off.audit_turn(output_ids=[1, 2], prompt_ids=[3], tools=TOOLS, finish_reason="stop") is None

        with pytest.raises(ValueError, match="Unknown tool_protocol_enforcement"):
            ToolProtocolEnforcer(mode=legacy_mode, family="qwen3_5", tokenizer=_BoomTokenizer())

        tokenizer_dir = make_tokenizer_dir(tmp_path / "bad_enum", style="qwen3_5")
        with pytest.raises(ValueError, match="Unknown tool_protocol_enforcement"):
            SessionServer(
                worker_base_url="http://127.0.0.1:1",
                tokenizer_path=tokenizer_dir,
                tool_protocol_enforcement=legacy_mode,
                tool_protocol_family="qwen3_5",
            )

        actor = SessionServerActor(
            worker_base_url="http://127.0.0.1:1",
            tokenizer_path=tokenizer_dir,
            host="127.0.0.1",
            port=0,
            request_timeout=5.0,
            tool_protocol_enforcement="enforce",
            tool_protocol_family="qwen3_5",
        )
        assert actor.tool_protocol_enforcement == "enforce"
        assert actor.tool_protocol_family == "qwen3_5"

        async with _protocol_http_env(tmp_path, mode="off", family="qwen3_5", leased=True) as env:
            malformed_ids = env.tokenizer.encode(
                "</think>\n<tool_call>\n<function=bash>\n<parameter=command>ls\n</function>\n</tool_call>",
                add_special_tokens=False,
            )
            tool_calls = [
                {"id": "call_off", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
            ]
            env.backend.enqueue(
                FakeBackend.openai_reply(
                    "",
                    output_ids=malformed_ids,
                    finish_reason="tool_calls",
                    tool_calls=tool_calls,
                )
            )
            status, body, headers = await env.chat("sid-off", [{"role": "user", "content": "run ls"}], tools=TOOLS)
            assert status == 200
            assert body["choices"][0]["finish_reason"] == "tool_calls"
            assert body["choices"][0]["message"]["tool_calls"] == tool_calls
            assert "X-XTuner-Protocol-Violation" not in headers
            node = env.store.impl.forests["sid-off"].nodes[0]
            assert node.protocol_audit is None
            assert node.is_protocol_malformed is False

    @_async_test
    async def test_audit_mode_records_turn_audit_on_stream_and_nonstream_without_rewriting(self, tmp_path: Path):
        # audit 模式对流式与非流式均原样透传不改写，并在单次 commit_turn 中落盘 TurnNode.protocol_audit。
        # 示例:
        #   stream=False 畸形调用 -> HTTP 200 保留 tool_calls, 无 violation 头, node.is_protocol_malformed=True
        #   stream=True  畸形调用 -> HTTP 200 SSE 原样放行含 [DONE], node.protocol_audit 捕获 missing_end_param
        async with _protocol_http_env(tmp_path, mode="audit", family="qwen3_5", leased=False) as env:
            malformed_ids = env.tokenizer.encode(
                "</think>\n<tool_call>\n<function=bash>\n<parameter=command>ls\n</function>\n</tool_call>",
                add_special_tokens=False,
            )
            valid_ids = env.tokenizer.encode(
                "</think>\n<tool_call>\n<function=bash>\n<parameter=command>ls</parameter>\n</function>\n</tool_call>",
                add_special_tokens=False,
            )
            tool_calls = [
                {
                    "id": "call_audit",
                    "type": "function",
                    "function": {"name": "bash", "arguments": '{"command": "ls"}'},
                }
            ]

            # 1) 非流式畸形调用：记录审计但不剥离 tool_calls、不加响应头。
            env.backend.enqueue(
                FakeBackend.openai_reply(
                    "", output_ids=malformed_ids, finish_reason="tool_calls", tool_calls=tool_calls
                )
            )
            status, body, headers = await env.chat(
                "sid-audit-nonstream", [{"role": "user", "content": "run ls"}], tools=TOOLS
            )
            assert status == 200
            assert body["choices"][0]["finish_reason"] == "tool_calls"
            assert body["choices"][0]["message"]["tool_calls"] == tool_calls
            assert "X-XTuner-Protocol-Violation" not in headers
            node_ns = env.store.impl.forests["sid-audit-nonstream"].nodes[0]
            assert node_ns.is_protocol_malformed is True
            assert node_ns.protocol_audit is not None
            assert "missing_end_param" in node_ns.protocol_audit.violations

            # 2) 流式畸形调用：原生放行 SSE 并落盘同款协议审计。
            env.backend.enqueue(
                _make_openai_sse_response(output_ids=malformed_ids, finish_reason="tool_calls", tool_calls=tool_calls)
            )
            status_s, raw_s, headers_s = await env.request(
                "POST",
                "/v1/chat/completions",
                json_body={
                    "session_id": "sid-audit-stream",
                    "messages": [{"role": "user", "content": "run ls"}],
                    "tools": TOOLS,
                    "stream": True,
                },
            )
            assert status_s == 200
            assert b"data: [DONE]\n\n" in raw_s
            assert b"call_audit" in raw_s
            assert "X-XTuner-Protocol-Violation" not in headers_s
            node_s = env.store.impl.forests["sid-audit-stream"].nodes[0]
            assert node_s.is_protocol_malformed is True
            assert node_s.protocol_audit is not None
            assert "missing_end_param" in node_s.protocol_audit.violations

            # 3) 合法调用记录干净审计；无工具声明轮 O(1) 跳过审计。
            env.backend.enqueue(
                FakeBackend.openai_reply("", output_ids=valid_ids, finish_reason="tool_calls", tool_calls=tool_calls)
            )
            status_ok, _, _ = await env.chat("sid-audit-clean", [{"role": "user", "content": "run ls"}], tools=TOOLS)
            assert status_ok == 200
            node_ok = env.store.impl.forests["sid-audit-clean"].nodes[0]
            assert node_ok.protocol_audit is not None
            assert node_ok.is_protocol_malformed is False
            assert node_ok.protocol_audit.valid_tool_call_count == 1

            env.backend.enqueue(
                FakeBackend.openai_reply(
                    "plain answer", output_ids=env.tokenizer.encode("</think>ok", add_special_tokens=False)
                )
            )
            status_no_tools, _, _ = await env.chat("sid-audit-no-tools", [{"role": "user", "content": "hi"}])
            assert status_no_tools == 200
            assert env.store.impl.forests["sid-audit-no-tools"].nodes[0].protocol_audit is None

    @_async_test
    async def test_enforce_mode_strips_malformed_openai_and_anthropic_with_violation_header_and_no_halt_fields(
        self, tmp_path: Path
    ):
        # enforce 模式下畸形轮正常 commit_turn 并结算 trace_committed，HTTP 200 剥离工具调用且仅附 X-XTuner-Protocol-Violation。
        # 示例:
        #   OpenAI 畸形 tool_calls    -> HTTP 200, tool_calls 剥离, content="[PROTOCOL_VIOLATION]", finish_reason="stop"
        #   Anthropic 畸形 tool_use   -> HTTP 200, tool_use 剥离, 补 text 占位, stop_reason="end_turn"
        #   响应头与响应体            -> 含 X-XTuner-Protocol-Violation，绝无 halt 头与私有协议字段，RequestGate 正常结算
        async with _protocol_http_env(tmp_path, mode="enforce", family="qwen3_5", leased=True, model_step=7) as env:
            malformed_ids = env.tokenizer.encode(
                "</think>\n<tool_call>\n<function=bash>\n<parameter=command>ls\n</function>\n</tool_call>",
                add_special_tokens=False,
            )
            valid_ids = env.tokenizer.encode(
                "</think>\n<tool_call>\n<function=bash>\n<parameter=command>ls</parameter>\n</function>\n</tool_call>",
                add_special_tokens=False,
            )

            # 1) OpenAI 畸形响应：剥离 tool_calls / function_call，补占位文本，改写 finish_reason="stop"，且不污染已提交节点。
            oai_tool_calls = [
                {"id": "call_bad", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
            ]
            oai_reply = FakeBackend.openai_reply(
                "", output_ids=malformed_ids, finish_reason="tool_calls", tool_calls=oai_tool_calls
            )
            oai_reply["choices"][0]["message"]["function_call"] = {"name": "bash", "arguments": "{}"}
            env.backend.enqueue(oai_reply)

            status_oai, body_oai, headers_oai = await env.chat(
                "sid-enforce-oai", [{"role": "user", "content": "run ls"}], tools=TOOLS
            )
            assert status_oai == 200
            msg_oai = body_oai["choices"][0]["message"]
            assert "tool_calls" not in msg_oai
            assert "function_call" not in msg_oai
            assert msg_oai["content"] == "[PROTOCOL_VIOLATION]"
            assert body_oai["choices"][0]["finish_reason"] == "stop"
            assert body_oai["id"] != "chatcmpl-fake-backend"
            assert headers_oai["X-XTuner-Protocol-Violation"] == "missing_end_param"
            assert not any("halt" in key.lower() for key in headers_oai)
            assert not any(key.startswith("_xt_protocol") for key in body_oai)

            node_oai = env.store.impl.forests["sid-enforce-oai"].nodes[0]
            assert node_oai.is_protocol_malformed is True
            assert node_oai.protocol_audit is not None
            assert node_oai.protocol_audit.violations == ("missing_end_param",)
            assert node_oai.delta_messages[-1]["tool_calls"] == oai_tool_calls
            await env.finish_session("sid-enforce-oai")
            exported_oai = env.export_session("sid-enforce-oai", [body_oai["id"]])
            assert len(exported_oai) == 1

            # 2) Anthropic 畸形响应（纯 tool_use）：剥离 tool_use，补 text 占位，改写 stop_reason="end_turn"。
            env.backend.enqueue(
                FakeBackend.anthropic_reply(
                    content_blocks=[
                        {"type": "tool_use", "id": "toolu_bad", "name": "bash", "input": {"command": "ls"}}
                    ],
                    output_ids=malformed_ids,
                    stop_reason="tool_use",
                )
            )
            status_ant, body_ant, headers_ant = await env.anthropic(
                "sid-enforce-ant", [{"role": "user", "content": "run ls"}], tools=_ANTHROPIC_BASH_TOOLS
            )
            assert status_ant == 200
            assert body_ant["content"] == [{"type": "text", "text": "[PROTOCOL_VIOLATION]"}]
            assert body_ant["stop_reason"] == "end_turn"
            assert body_ant["id"] != "msg_fake_backend"
            assert headers_ant["X-XTuner-Protocol-Violation"] == "missing_end_param"
            assert not any("halt" in key.lower() for key in headers_ant)
            assert not any(key.startswith("_xt_protocol") for key in body_ant)

            node_ant = env.store.impl.forests["sid-enforce-ant"].nodes[0]
            assert node_ant.is_protocol_malformed is True
            assert node_ant.protocol_audit is not None
            assert node_ant.protocol_audit.violations == ("missing_end_param",)
            await env.finish_session("sid-enforce-ant")
            exported_ant = env.export_session("sid-enforce-ant", [body_ant["id"]])
            assert len(exported_ant) == 1

            # 3) Anthropic 畸形响应含既有 text 块时保留该 text 块而不额外追加占位文本。
            env.backend.enqueue(
                FakeBackend.anthropic_reply(
                    content_blocks=[
                        {"type": "text", "text": "keep existing text"},
                        {"type": "tool_use", "id": "toolu_bad2", "name": "bash", "input": {"command": "ls"}},
                    ],
                    output_ids=malformed_ids,
                    stop_reason="tool_use",
                )
            )
            status_ant2, body_ant2, headers_ant2 = await env.anthropic(
                "sid-enforce-ant-text", [{"role": "user", "content": "run ls"}], tools=_ANTHROPIC_BASH_TOOLS
            )
            assert status_ant2 == 200
            assert body_ant2["content"] == [{"type": "text", "text": "keep existing text"}]
            assert body_ant2["stop_reason"] == "end_turn"
            assert headers_ant2["X-XTuner-Protocol-Violation"] == "missing_end_param"
            await env.finish_session("sid-enforce-ant-text")

            # 4) enforce 模式下合法调用保持原样透传、无 violation 头。
            valid_tool_calls = [
                {"id": "call_ok", "type": "function", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}
            ]
            env.backend.enqueue(
                FakeBackend.openai_reply(
                    "", output_ids=valid_ids, finish_reason="tool_calls", tool_calls=valid_tool_calls
                )
            )
            status_ok, body_ok, headers_ok = await env.chat(
                "sid-enforce-clean", [{"role": "user", "content": "run ls"}], tools=TOOLS
            )
            assert status_ok == 200
            assert body_ok["choices"][0]["finish_reason"] == "tool_calls"
            assert body_ok["choices"][0]["message"]["tool_calls"] == valid_tool_calls
            assert "X-XTuner-Protocol-Violation" not in headers_ok
            node_ok = env.store.impl.forests["sid-enforce-clean"].nodes[0]
            assert node_ok.is_protocol_malformed is False
            assert node_ok.protocol_audit is not None and node_ok.protocol_audit.valid_tool_call_count == 1
            await env.finish_session("sid-enforce-clean")

    @_async_test
    async def test_enforce_mode_rejects_stream_with_400(self, tmp_path: Path):
        # enforce 模式在 on_request 之前拒绝 stream=True，返回 HTTP 400 且零上游请求、零 Store RPC。
        # 示例:
        #   OpenAI / Anthropic stream=True -> HTTP 400 invalid_request_error, backend.requests==[], store.rpc_log==[]
        async with _protocol_http_env(tmp_path, mode="enforce", family="qwen3_5", leased=False) as env:
            status_oai, body_oai, _ = await env.chat(
                "sid-stream-oai",
                [{"role": "user", "content": "run ls"}],
                tools=TOOLS,
                extra={"stream": True},
            )
            assert status_oai == 400
            assert body_oai["type"] == "invalid_request_error"
            assert "tool_protocol_enforcement='enforce' requires non-stream generation" in body_oai["message"]

            status_ant, body_ant, _ = await env.anthropic(
                "sid-stream-ant",
                [{"role": "user", "content": "run ls"}],
                tools=_ANTHROPIC_BASH_TOOLS,
                extra={"stream": True},
            )
            assert status_ant == 400
            assert body_ant["type"] == "error"
            assert body_ant["error"]["type"] == "invalid_request_error"
            assert "tool_protocol_enforcement='enforce' requires non-stream generation" in body_ant["error"]["message"]

            assert env.backend.requests == []
            assert env.store.rpc_log == []

    @_async_test
    async def test_enforce_mode_allows_untracked_bypass_stream_passthrough(self, tmp_path: Path):
        # D3: enforce 模式仅对受管轨迹（带 session_id）拒绝 stream=True；无 session_id 的旁路流式请求直通上游返回 200 SSE。
        # 示例:
        #   无 session_id + stream=True -> 改前 HTTP 400 -> 改后 HTTP 200 SSE 透传且零 Store RPC
        #   带 session_id + stream=True -> 仍返回 HTTP 400 invalid_request_error
        async with _protocol_http_env(tmp_path, mode="enforce", family="qwen3_5", leased=False) as env:
            passthrough_ids = env.tokenizer.encode("</think>hello", add_special_tokens=False)
            env.backend.enqueue(_make_openai_sse_response(output_ids=passthrough_ids, finish_reason="stop"))
            status_bypass, raw_bypass, headers_bypass = await env.request(
                "POST",
                "/v1/chat/completions",
                json_body={
                    "model": "fake-model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": True,
                },
            )
            assert status_bypass == 200
            assert b"data: [DONE]\n\n" in raw_bypass
            assert "X-XTuner-Protocol-Violation" not in headers_bypass
            assert len(env.backend.requests) == 1
            assert env.store.rpc_log == []

            # 携带 session_id 的受管轨迹流式请求仍被 HTTP 400 拒绝且不触达上游。
            status_tracked, body_tracked, _ = await env.chat(
                "sid-tracked-stream",
                [{"role": "user", "content": "run ls"}],
                tools=TOOLS,
                extra={"stream": True},
            )
            assert status_tracked == 400
            assert body_tracked["type"] == "invalid_request_error"
            assert len(env.backend.requests) == 1
            assert env.store.rpc_log == []
