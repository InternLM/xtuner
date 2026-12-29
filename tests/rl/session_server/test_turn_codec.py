"""TurnCodec 公开行为测试。

一级 TestClass 与二级 test_* 覆盖：
- TestStopWordStripping:
  - test_strips_trailing_stop_words_from_assistant_response
  - test_strips_across_trailing_text_blocks_without_mutating_input
  - test_strip_stop_words_handles_deviation_b_adjacent_text_blocks
  - test_strip_stop_words_stops_at_non_text_block
  - test_strip_stop_words_multiblock_is_idempotent
  - test_strip_words_helpers_are_read_only_and_assistant_scoped
  - test_preserves_mid_text_and_non_assistant_stop_words
  - test_resolves_stop_words_from_eos_and_generation_config
- TestSharedStopTextAndDelta:
  - test_shared_stop_text_returns_only_unrendered_special_stop_for_stop
  - test_shared_stop_text_never_treats_image_token_as_stop
  - test_trailing_special_token_text_and_compute_shared_stop_text_short_circuit
  - test_compute_shared_stop_text_renders_only_when_needed
  - test_compute_shared_stop_text_probe_cache_equivalence_and_fallback
  - test_shared_stop_probe_cache_is_bounded_lru
  - test_shared_stop_probe_cache_concurrent_readers_writer_no_key_error
  - test_cached_shared_stop_text_fast_path_matches_compute
  - test_encode_delta_with_text_dedupes_shared_stop_only_for_stop_finish_reason
  - test_encode_delta_with_text_keeps_truncated_prefix_for_length_and_none
  - test_encode_full_renders_canonicalized_prompt_without_special_tokens
  - test_encode_delta_with_text_raises_when_template_breaks_parent_prefix
  - test_render_messages_strips_trailing_whitespace_without_generation_prompt
  - test_try_render_messages_returns_none_on_template_errors
- TestToolReorderAndMultimodalTito:
  - test_reorders_parallel_tool_results_probe_and_normalization
  - test_reorder_probe_is_cached
  - test_build_multimodal_tito_collapses_prefix_spans_and_validates_count
  - test_build_multimodal_tito_preserves_expanded_prefix_when_no_new_images
  - test_build_multimodal_tito_returns_text_and_ids
  - test_build_multimodal_tito_returns_none_on_template_failure
  - test_build_multimodal_tito_returns_none_when_image_construction_is_unsafe
"""

from __future__ import annotations

import copy
import json
import threading
import time
from collections import OrderedDict

import pytest
from jinja2 import TemplateError

from xtuner.v1.rl.rollout import turn_codec as turn_codec_module
from xtuner.v1.rl.rollout.turn_codec import (
    TurnCodec,
    resolve_stop_words,
    strip_messages_stop_words,
    strip_stop_words,
)


STOP_WORDS = ("<|im_end|>", "<|user|>", "<|observation|>")
DEFAULT_TOKENS = {
    "<|eos|>": 1,
    "<|im_end|>": 2,
    "<|user|>": 3,
    "<|observation|>": 4,
    "<|image|>": 5,
    "<|assistant|>": 6,
}


def _reorder_tool_messages(messages):
    """最小化模拟 GLM can_sort：按前置 assistant.tool_calls 顺序重排连续 tool 结果。"""
    out = []
    index = 0
    while index < len(messages):
        if messages[index].get("role") != "tool":
            out.append(messages[index])
            index += 1
            continue
        end = index
        while end + 1 < len(messages) and messages[end + 1].get("role") == "tool":
            end += 1
        block = messages[index : end + 1]
        prev = out[-1] if out else None
        call_ids = []
        if isinstance(prev, dict):
            call_ids = [
                tc["id"]
                for tc in (prev.get("tool_calls") or [])
                if isinstance(tc, dict) and isinstance(tc.get("id"), str)
            ]
        result_ids = [message.get("tool_call_id") for message in block]
        if call_ids and len(set(result_ids)) == len(result_ids) and all(rid in call_ids for rid in result_ids):
            order = {call_id: pos for pos, call_id in enumerate(call_ids)}
            block = sorted(block, key=lambda message: order[message["tool_call_id"]])
        out.extend(block)
        index = end + 1
    return out


class _FakeTokenizer:
    """外部 HF tokenizer 的最小替身：字符级编解码与可配置模板渲染。"""

    def __init__(
        self,
        *,
        tokens=None,
        special_ids=None,
        eos_token="<|eos|>",
        reorders_tools=False,
        render_fn=None,
    ):
        self._tokens = {**DEFAULT_TOKENS, **(tokens or {})}
        self._special_ids = set(DEFAULT_TOKENS.values()) if special_ids is None else set(special_ids)
        self.all_special_ids = sorted(self._special_ids)
        self.eos_token = eos_token
        self.reorders_tools = reorders_tools
        self.render_fn = render_fn
        self.template_calls = 0

    def encode(self, text, add_special_tokens=False):
        ids = [self._tokens[self.eos_token]] if add_special_tokens else []
        tokens = sorted(self._tokens, key=len, reverse=True)
        index = 0
        while index < len(text):
            for token in tokens:
                if text.startswith(token, index):
                    ids.append(self._tokens[token])
                    index += len(token)
                    break
            else:
                ids.append(10000 + ord(text[index]))
                index += 1
        return ids

    def decode(self, token_ids, skip_special_tokens=False):
        id_to_token = {token_id: token for token, token_id in self._tokens.items()}
        out = []
        for token_id in token_ids:
            if token_id in id_to_token:
                if not (skip_special_tokens and token_id in self._special_ids):
                    out.append(id_to_token[token_id])
            elif token_id >= 10000:
                out.append(chr(token_id - 10000))
            else:
                out.append(f"<unk:{token_id}>")
        return "".join(out)

    def apply_chat_template(
        self, messages, *, tools=None, add_generation_prompt=True, tokenize=False, **template_args
    ):
        self.template_calls += 1
        if self.render_fn is not None:
            return self.render_fn(messages, tools, add_generation_prompt, template_args)
        ordered = _reorder_tool_messages(messages) if self.reorders_tools else list(messages)
        text = "\n".join(self._render_message(message) for message in ordered)
        if add_generation_prompt:
            text = f"{text}\n<|assistant|>" if text else "<|assistant|>"
        return text

    @staticmethod
    def _render_message(message):
        content = message.get("content")
        if content is None:
            text = ""
        elif isinstance(content, str):
            text = content
        elif isinstance(content, list):
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "image_url":
                    parts.append("<|image|>")
                elif isinstance(block, dict):
                    parts.append(str(block.get("text", "")))
            text = "".join(parts)
        else:
            text = str(content)
        return f"<|{message.get('role')}|>{text}"


def _tito_kwargs(tokenizer, **overrides):
    image_id = tokenizer._tokens["<|image|>"]
    kwargs = {
        "prefix_ids": [100, image_id, image_id, 101],
        "matched_images": 1,
        "parent_messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "look"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,a"}},
                ],
            }
        ],
        "parent_finish_reason": "stop",
        "parent_shared_stop_text": "",
        "delta_messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "more"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,b"}},
                ],
            }
        ],
        "tools": None,
        "template_args": {},
        "total_images": 2,
    }
    kwargs.update(overrides)
    return kwargs


class TestStopWordStripping:
    """客户端历史与助手响应的停机符只读剥离行为。"""

    def test_strips_trailing_stop_words_from_assistant_response(self):
        # 行为：助手字符串内容末尾连续停机符循环剥离，不改写入参。
        codec = TurnCodec(_FakeTokenizer(), stop_words=STOP_WORDS)
        msg = {"role": "assistant", "content": "answer<|im_end|><|user|>"}

        result = codec.strip_assistant_response(msg)

        assert result == {"role": "assistant", "content": "answer"}
        assert result is not msg
        assert msg == {"role": "assistant", "content": "answer<|im_end|><|user|>"}

    def test_strips_across_trailing_text_blocks_without_mutating_input(self):
        # 行为：多 block 助手内容从尾块向前跨块剥离，末块剥空后保留空文本占位继续剥离上一文本块，且不篡改入参。
        codec = TurnCodec(_FakeTokenizer(), stop_words=STOP_WORDS)
        messages = [
            {"role": "assistant", "content": "answer<|im_end|>"},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "head<|user|>"},
                    {"type": "text", "text": "mid<|im_end|>"},
                    {"type": "text", "text": "<|observation|>"},
                ],
            },
        ]
        original = copy.deepcopy(messages)

        result = codec.normalize_incoming_messages(messages)

        assert result is not messages
        assert result[0]["content"] == "answer"
        assert result[1]["content"] == [
            {"type": "text", "text": "head<|user|>"},
            {"type": "text", "text": "mid"},
            {"type": "text", "text": ""},
        ]
        assert messages == original

    def test_strip_stop_words_handles_deviation_b_adjacent_text_blocks(self):
        # 行为：相邻尾随文本块先剥空后继续向前跨块剥离，保留空文本块不弹栈（Deviation B 精确契约）。
        content = [{"type": "text", "text": "a<|observation|>"}, {"type": "text", "text": "<|user|>"}]
        original = copy.deepcopy(content)

        stripped, changed = strip_stop_words(content, ("<|observation|>", "<|user|>"))

        assert changed is True
        assert stripped == [{"type": "text", "text": "a"}, {"type": "text", "text": ""}]
        assert content == original

    def test_strip_stop_words_stops_at_non_text_block(self):
        # 行为：越过尾部非文本块可剥离末文本块；已见文本后遇内部非文本块立即停止，绝不越过它改写更早文本块。
        content = [
            {"type": "text", "text": "a<|observation|>"},
            {"type": "tool_use", "id": "c1", "name": "Edit", "input": {}},
            {"type": "text", "text": "<|user|>"},
        ]
        original = copy.deepcopy(content)

        stripped, changed = strip_stop_words(content, ("<|observation|>", "<|user|>"))

        assert changed is True
        assert stripped == [
            {"type": "text", "text": "a<|observation|>"},
            {"type": "tool_use", "id": "c1", "name": "Edit", "input": {}},
            {"type": "text", "text": ""},
        ]
        assert content == original

        trailing = [
            {"type": "text", "text": "a<|observation|>"},
            {"type": "text", "text": "<|user|>"},
            {"type": "tool_use", "id": "c1", "name": "Edit", "input": {}},
        ]
        stripped_trailing, changed_trailing = strip_stop_words(trailing, ("<|observation|>", "<|user|>"))
        assert changed_trailing is True
        assert stripped_trailing == [
            {"type": "text", "text": "a"},
            {"type": "text", "text": ""},
            {"type": "tool_use", "id": "c1", "name": "Edit", "input": {}},
        ]

        trailing_image = [{"type": "text", "text": "a<|user|>"}, {"type": "image_url", "image_url": {}}]
        stripped_image, changed_image = strip_stop_words(trailing_image, ("<|user|>",))
        assert changed_image is True
        assert stripped_image == [{"type": "text", "text": "a"}, {"type": "image_url", "image_url": {}}]

    def test_strip_stop_words_multiblock_is_idempotent(self):
        # 行为：多块列表经一次剥离后再次调用完全幂等（空文本块已标记 seen_text，不会二次跨过中间非文本块）。
        stop_words = ("<|observation|>", "<|user|>")
        content = [
            {"type": "text", "text": "a<|observation|>"},
            {"type": "tool_use", "id": "c1", "name": "Edit", "input": {}},
            {"type": "text", "text": "<|user|>"},
        ]
        once, changed_once = strip_stop_words(content, stop_words)
        assert changed_once is True
        assert once == [
            {"type": "text", "text": "a<|observation|>"},
            {"type": "tool_use", "id": "c1", "name": "Edit", "input": {}},
            {"type": "text", "text": ""},
        ]
        twice, changed_twice = strip_stop_words(once, stop_words)
        assert changed_twice is False
        assert twice == once

        # 相邻双文本块（Deviation B）连续剥离后二次调用同样保持幂等。
        adjacent = [
            {"type": "text", "text": "a<|observation|>"},
            {"type": "text", "text": "<|user|>"},
        ]
        adj_once, adj_changed_once = strip_stop_words(adjacent, stop_words)
        assert adj_changed_once is True
        assert adj_once == [{"type": "text", "text": "a"}, {"type": "text", "text": ""}]
        adj_twice, adj_changed_twice = strip_stop_words(adj_once, stop_words)
        assert adj_changed_twice is False
        assert adj_twice == adj_once

    def test_strip_words_helpers_are_read_only_and_assistant_scoped(self):
        # 行为：模块级 strip_stop_words / strip_messages_stop_words / resolve_stop_words 只读且仅清洗 assistant 尾停机符。
        content = "tail<|user|><|observation|>"
        assert strip_stop_words(content, ("<|user|>", "<|observation|>")) == ("tail", True)
        assert strip_stop_words("plain<|user|>mid", ("<|user|>",)) == ("plain<|user|>mid", False)
        assert strip_stop_words(None, ("<|user|>",)) == (None, False)

        messages = [
            {"role": "system", "content": "sys<|user|>"},
            {"role": "user", "content": "q<|user|>"},
            {"role": "assistant", "content": content},
        ]
        cleaned = strip_messages_stop_words(messages, ("<|user|>", "<|observation|>"))
        assert [m["content"] for m in cleaned] == ["sys<|user|>", "q<|user|>", "tail"]
        assert messages[2]["content"] == content
        assert resolve_stop_words(None, _FakeTokenizer()) == ("<|eos|>",)

    def test_preserves_mid_text_and_non_assistant_stop_words(self):
        # 行为：句中停机符以及 system/user/tool 消息末尾停机符原样保留。
        codec = TurnCodec(_FakeTokenizer(), stop_words=STOP_WORDS)
        messages = [
            {"role": "system", "content": "sys<|user|>"},
            {"role": "user", "content": "quote<|observation|>"},
            {"role": "assistant", "content": "say <|user|> ok<|im_end|>"},
            {"role": "tool", "tool_call_id": "c1", "content": "out<|observation|>"},
        ]

        result = codec.normalize_incoming_messages(messages)

        assert [m["content"] for m in result] == [
            "sys<|user|>",
            "quote<|observation|>",
            "say <|user|> ok",
            "out<|observation|>",
        ]

    def test_resolves_stop_words_from_eos_and_generation_config(self, tmp_path):
        # 行为：未显式传 stop_words 时解析 tokenizer eos_token 与 generation_config eos_token_id 并用于剥离。
        tokenizer = _FakeTokenizer(tokens={"<|end|>": 7})
        (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [7, 1]}), encoding="utf-8")
        codec = TurnCodec(tokenizer, tokenizer_path=str(tmp_path))

        assert set(codec.stop_words) == {"<|eos|>", "<|end|>"}
        assert codec.strip_assistant_response({"role": "assistant", "content": "x<|end|><|eos|>"})["content"] == "x"
        explicit = TurnCodec(tokenizer, tokenizer_path=str(tmp_path), stop_words=("<|end|>",))
        assert explicit.stop_words == ("<|end|>",)


class TestSharedStopTextAndDelta:
    """共享停机符判定与全量/增量模板编码行为。"""

    def test_shared_stop_text_returns_only_unrendered_special_stop_for_stop(self):
        # 行为：仅 stop 终态且末 token 为模板未渲染的特殊 token 时返回共享停机符文本。
        tokenizer = _FakeTokenizer()
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        im_end = tokenizer._tokens["<|im_end|>"]

        assert codec.shared_stop_text([100, im_end], "stop") == "<|im_end|>"
        assert codec.shared_stop_text([100, im_end], "stop", rendered_prompt="history<|im_end|>") == ""
        assert codec.shared_stop_text([100, im_end], "length") == ""
        assert codec.shared_stop_text([100, im_end], None) == ""
        assert codec.shared_stop_text([], "stop") == ""
        assert codec.shared_stop_text([tokenizer.encode("x")[0]], "stop") == ""

        weird_tokenizer = _FakeTokenizer(tokens={"<|weird|>": 9})
        weird_codec = TurnCodec(weird_tokenizer, stop_words=STOP_WORDS)
        assert 9 not in weird_tokenizer.all_special_ids
        assert weird_codec.shared_stop_text([9], "stop") == "<|weird|>"

    def test_shared_stop_text_never_treats_image_token_as_stop(self):
        # 行为：末 token 等于多模态图像占位 id 时绝不返回共享停机符。
        tokenizer = _FakeTokenizer()
        image_id = tokenizer._tokens["<|image|>"]
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS, multimodal_trace_image_token_id=image_id)

        assert image_id in tokenizer.all_special_ids
        assert codec.shared_stop_text([100, image_id], "stop") == ""
        assert codec.shared_stop_text([100, tokenizer._tokens["<|im_end|>"]], "stop") == "<|im_end|>"

    def test_trailing_special_token_text_and_compute_shared_stop_text_short_circuit(self):
        # 行为：仅 stop 且末 token 为特殊且非图像占位时 trailing_special_token_text 返回文本；
        # 无尾随特殊 token 时 compute_shared_stop_text 短路且完全不触发模板渲染。
        tokenizer = _FakeTokenizer()
        image_id = tokenizer._tokens["<|image|>"]
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS, multimodal_trace_image_token_id=image_id)
        im_end = tokenizer._tokens["<|im_end|>"]

        assert codec.trailing_special_token_text([100, im_end], "stop") == "<|im_end|>"
        assert codec.trailing_special_token_text([100, im_end], "length") == ""
        assert codec.trailing_special_token_text([100, im_end], None) == ""
        assert codec.trailing_special_token_text([], "stop") == ""
        assert codec.trailing_special_token_text([100, image_id], "stop") == ""
        assert codec.trailing_special_token_text([100, 10001], "stop") == ""

        normal_id = tokenizer.encode("x")[0]
        calls_before = tokenizer.template_calls
        assert (
            codec.compute_shared_stop_text(
                messages=[{"role": "user", "content": "hi"}],
                tools=None,
                template_args={},
                output_ids=[normal_id],
                finish_reason="stop",
            )
            == ""
        )
        assert (
            codec.compute_shared_stop_text(
                messages=[{"role": "user", "content": "hi"}],
                tools=None,
                template_args={},
                output_ids=[im_end],
                finish_reason="length",
            )
            == ""
        )
        assert tokenizer.template_calls == calls_before

    def test_compute_shared_stop_text_renders_only_when_needed(self):
        # 行为：存在尾随特殊 token 且未传 rendered_prompt 时才渲染模板；模板已渲染或显式传入 prompt 时正确判定。
        tokenizer = _FakeTokenizer()
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        im_end = tokenizer._tokens["<|im_end|>"]
        messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ans"}]

        calls_before = tokenizer.template_calls
        assert (
            codec.compute_shared_stop_text(
                messages=messages,
                tools=None,
                template_args={},
                output_ids=[100, im_end],
                finish_reason="stop",
            )
            == "<|im_end|>"
        )
        assert tokenizer.template_calls == calls_before + 1

        calls_before = tokenizer.template_calls
        assert (
            codec.compute_shared_stop_text(
                messages=messages,
                tools=None,
                template_args={},
                output_ids=[100, im_end],
                finish_reason="stop",
                rendered_prompt="history<|im_end|>",
            )
            == ""
        )
        assert (
            codec.compute_shared_stop_text(
                messages=messages,
                tools=None,
                template_args={},
                output_ids=[100, im_end],
                finish_reason="stop",
                rendered_prompt="history",
            )
            == "<|im_end|>"
        )
        assert tokenizer.template_calls == calls_before

    def test_compute_shared_stop_text_probe_cache_equivalence_and_fallback(self):
        # 行为：compute_shared_stop_text 用缓存 2 消息探针替代百轮全历史渲染，并与全量渲染等价；
        # 探针抛异常或参数不可序列化时安全回退全量渲染。
        rendered_lengths: list[int] = []

        def render_with_end_token(messages, tools, add_generation_prompt, template_args):
            rendered_lengths.append(len(messages))
            suffix = "<|im_end|>" if not messages[-1].get("tool_calls") else "<|call_end|>"
            return f"rendered:{len(messages)}:{bool(tools)}:{template_args.get('enable_thinking', True)}{suffix}"

        tokenizer = _FakeTokenizer(
            tokens={"<|call_end|>": 8},
            render_fn=render_with_end_token,
        )
        tokenizer.all_special_ids = sorted({*tokenizer.all_special_ids, 8})
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        im_end = tokenizer._tokens["<|im_end|>"]
        call_end = tokenizer._tokens["<|call_end|>"]

        long_history = [{"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}"} for i in range(20)]
        # 模板自带 <|im_end|> -> 返回 ""，且仅用 2 条探针消息渲染 1 次；重复调用命中缓存 0 次渲染。
        assert (
            codec.compute_shared_stop_text(
                messages=long_history,
                tools=None,
                template_args={"enable_thinking": True},
                output_ids=[100, im_end],
                finish_reason="stop",
            )
            == ""
        )
        assert rendered_lengths == [2]
        assert (
            codec.compute_shared_stop_text(
                messages=long_history,
                tools=None,
                template_args={"enable_thinking": True},
                output_ids=[100, im_end],
                finish_reason="stop",
            )
            == ""
        )
        assert rendered_lengths == [2]

        # 带 tool_calls 的 assistant 结尾为 <|call_end|>（非 <|im_end|>），探针区分 has_tool_calls 维度。
        tool_history = [
            *long_history[:-1],
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {}}}],
            },
        ]
        assert (
            codec.compute_shared_stop_text(
                messages=tool_history,
                tools=[{"type": "function", "function": {"name": "f"}}],
                template_args={"enable_thinking": True},
                output_ids=[100, im_end],
                finish_reason="stop",
            )
            == "<|im_end|>"
        )
        assert (
            codec.compute_shared_stop_text(
                messages=tool_history,
                tools=[{"type": "function", "function": {"name": "f"}}],
                template_args={"enable_thinking": True},
                output_ids=[100, call_end],
                finish_reason="stop",
            )
            == ""
        )
        assert rendered_lengths == [2, 2, 2]

        # 探针渲染抛异常时安全回退全量渲染。
        fallback_calls: list[int] = []

        def fail_on_probe(messages, tools, add_generation_prompt, template_args):
            fallback_calls.append(len(messages))
            if any(m.get("content") == "__XTUNER_STOP_PROBE__" for m in messages):
                raise ValueError("probe rejected")
            return "full-history<|im_end|>"

        fallback_tok = _FakeTokenizer(render_fn=fail_on_probe)
        fallback_codec = TurnCodec(fallback_tok, stop_words=STOP_WORDS)
        assert (
            fallback_codec.compute_shared_stop_text(
                messages=long_history,
                tools=None,
                template_args={},
                output_ids=[100, fallback_tok._tokens["<|im_end|>"]],
                finish_reason="stop",
            )
            == ""
        )
        assert fallback_calls == [2, 20]

    def test_shared_stop_probe_cache_is_bounded_lru(self):
        # 行为：共享停机符探针缓存上限 256，命中移至队尾，超限时仅淘汰最久未使用键（同步快路径命中同样刷新 LRU）。
        tokenizer = _FakeTokenizer()
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        im_end = tokenizer._tokens["<|im_end|>"]
        assistant_msg = {"role": "assistant", "content": "ok"}
        messages = [{"role": "user", "content": "u"}, assistant_msg]

        for i in range(256):
            assert (
                codec.cached_shared_stop_text(
                    assistant_msg=assistant_msg,
                    tools=None,
                    template_args={"k": i},
                    output_ids=[100, im_end],
                    finish_reason="stop",
                )
                is None
            )
            assert (
                codec.compute_shared_stop_text(
                    messages=messages,
                    tools=None,
                    template_args={"k": i},
                    output_ids=[100, im_end],
                    finish_reason="stop",
                )
                == "<|im_end|>"
            )
        assert len(codec._shared_stop_probe_cache) == 256
        assert tokenizer.template_calls == 256

        # 命中 k=0 刷新为最新使用（不触发模板渲染），随后插入 k=256 应淘汰最旧的 k=1 而非 k=0。
        assert (
            codec.cached_shared_stop_text(
                assistant_msg=assistant_msg,
                tools=None,
                template_args={"k": 0},
                output_ids=[100, im_end],
                finish_reason="stop",
            )
            == "<|im_end|>"
        )
        assert tokenizer.template_calls == 256
        codec.compute_shared_stop_text(
            messages=messages,
            tools=None,
            template_args={"k": 256},
            output_ids=[100, im_end],
            finish_reason="stop",
        )
        assert len(codec._shared_stop_probe_cache) == 256
        assert tokenizer.template_calls == 257

        assert (
            codec.cached_shared_stop_text(
                assistant_msg=assistant_msg,
                tools=None,
                template_args={"k": 1},
                output_ids=[100, im_end],
                finish_reason="stop",
            )
            is None
        )
        for live_key in (0, 2, 256):
            assert (
                codec.cached_shared_stop_text(
                    assistant_msg=assistant_msg,
                    tools=None,
                    template_args={"k": live_key},
                    output_ids=[100, im_end],
                    finish_reason="stop",
                )
                == "<|im_end|>"
            )
        assert tokenizer.template_calls == 257

    def test_shared_stop_probe_cache_concurrent_readers_writer_no_key_error(self, monkeypatch):
        # 行为：reader 线程并发 cached_shared_stop_text（get 后跨线程让出 GIL）与 writer 线程
        # compute_shared_stop_text 跨上限高频淘汰并发执行时，零 KeyError 且缓存长度恒不超上限。
        max_size = 4
        monkeypatch.setattr(turn_codec_module, "_MAX_STOP_PROBE_CACHE", max_size)

        class _YieldingOrderedDict(OrderedDict):
            def get(self, key, default=None):
                value = super().get(key, default)
                if value is not None:
                    # 仅注入调度让出窗口，不替换任何项目逻辑；有锁实现下 writer 会被互斥锁挡住无法插入淘汰。
                    time.sleep(0.0005)
                return value

        tokenizer = _FakeTokenizer()
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        codec._shared_stop_probe_cache = _YieldingOrderedDict()
        im_end = tokenizer._tokens["<|im_end|>"]
        messages = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "ok"}]

        for k in range(max_size):
            assert (
                codec.compute_shared_stop_text(
                    messages=messages,
                    tools=None,
                    template_args={"k": k},
                    output_ids=[100, im_end],
                    finish_reason="stop",
                )
                == "<|im_end|>"
            )

        errors: list[tuple[str, str, str]] = []
        barrier = threading.Barrier(5)

        def reader() -> None:
            barrier.wait(timeout=10)
            try:
                for step in range(400):
                    codec.cached_shared_stop_text(
                        assistant_msg={"role": "assistant", "content": "ok"},
                        tools=None,
                        template_args={"k": step % 8},
                        output_ids=[100, im_end],
                        finish_reason="stop",
                    )
            except Exception as exc:
                errors.append(("reader", type(exc).__name__, str(exc)))

        def writer() -> None:
            barrier.wait(timeout=10)
            try:
                for k in range(600):
                    codec.compute_shared_stop_text(
                        messages=messages,
                        tools=None,
                        template_args={"k": k},
                        output_ids=[100, im_end],
                        finish_reason="stop",
                    )
                    # 单 writer 每次写接口返回后锁已释放且无其他写者，缓存长度必须已收敛到上限内。
                    assert len(codec._shared_stop_probe_cache) <= max_size
            except Exception as exc:
                errors.append(("writer", type(exc).__name__, str(exc)))

        threads = [threading.Thread(target=reader) for _ in range(4)] + [threading.Thread(target=writer)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)

        assert not any(t.is_alive() for t in threads), "并发压测线程超时未结束"
        assert errors == [], f"并发读写 LRU 缓存出现错误: {errors}"
        assert len(codec._shared_stop_probe_cache) <= max_size

    def test_cached_shared_stop_text_fast_path_matches_compute(self):
        # 行为：无尾随特殊 token 同步返回 "" 且不渲染模板；缓存命中时与 compute_shared_stop_text 结果一致且不渲染；
        # 未命中或 template_args 不可 JSON 序列化时返回 None 交由线程回退，tool_calls 维度区分缓存键。
        im_end = DEFAULT_TOKENS["<|im_end|>"]

        def render_by_args(messages, tools, add_generation_prompt, template_args):
            suffix = "<|im_end|>" if template_args.get("ends_stop") else "tail"
            return "probe_text" + suffix

        tokenizer = _FakeTokenizer(render_fn=render_by_args)
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        assistant_msg = {"role": "assistant", "content": "ok"}
        messages = [{"role": "user", "content": "hi"}, assistant_msg]

        for ids, finish in (([100, im_end], "length"), ([100, im_end], None), ([100], "stop"), ([], "stop")):
            assert (
                codec.cached_shared_stop_text(
                    assistant_msg=assistant_msg,
                    tools=None,
                    template_args={},
                    output_ids=ids,
                    finish_reason=finish,
                )
                == ""
            )
        assert tokenizer.template_calls == 0

        for template_args, expected in (({"ends_stop": True}, ""), ({"ends_stop": False}, "<|im_end|>")):
            assert (
                codec.cached_shared_stop_text(
                    assistant_msg=assistant_msg,
                    tools=None,
                    template_args=template_args,
                    output_ids=[100, im_end],
                    finish_reason="stop",
                )
                is None
            )
            computed = codec.compute_shared_stop_text(
                messages=messages,
                tools=None,
                template_args=template_args,
                output_ids=[100, im_end],
                finish_reason="stop",
            )
            assert computed == expected
            before_calls = tokenizer.template_calls
            assert (
                codec.cached_shared_stop_text(
                    assistant_msg=assistant_msg,
                    tools=None,
                    template_args=template_args,
                    output_ids=[100, im_end],
                    finish_reason="stop",
                )
                == computed
            )
            assert tokenizer.template_calls == before_calls

        tool_assistant = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": {}}}],
        }
        assert (
            codec.cached_shared_stop_text(
                assistant_msg=tool_assistant,
                tools=None,
                template_args={"ends_stop": True},
                output_ids=[100, im_end],
                finish_reason="stop",
            )
            is None
        )
        assert (
            codec.cached_shared_stop_text(
                assistant_msg=assistant_msg,
                tools=None,
                template_args={"bad": object()},
                output_ids=[100, im_end],
                finish_reason="stop",
            )
            is None
        )
        # 非 assistant 角色或非 dict 输入不走 assistant 探针缓存快路径，返回 None 交由完整回退处理。
        for bad_msg in ({"role": "user", "content": "ok"}, "not-a-dict"):
            assert (
                codec.cached_shared_stop_text(
                    assistant_msg=bad_msg,
                    tools=None,
                    template_args={"ends_stop": True},
                    output_ids=[100, im_end],
                    finish_reason="stop",
                )
                is None
            )

    def test_encode_delta_with_text_dedupes_shared_stop_only_for_stop_finish_reason(self):
        # 行为：父节点正常 stop 且共享停机符落在增量开头时，去掉前导换行与共享停机符。
        tokenizer = _FakeTokenizer()
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        parent_messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        delta_messages = [{"role": "user", "content": "next"}]

        encoded, delta_text = codec.encode_delta_with_text(
            parent_messages=parent_messages,
            parent_finish_reason="stop",
            parent_shared_stop_text="<|user|>",
            delta_messages=delta_messages,
            tools=None,
            template_args={},
            new_media_keys=("k1",),
            new_media_data=("d1",),
        )

        assert delta_text == "next\n<|assistant|>"
        assert tokenizer.decode(encoded.token_ids) == "next\n<|assistant|>"
        assert encoded.messages == tuple(delta_messages)
        assert encoded.media_keys == ("k1",)
        assert encoded.media_data == ("d1",)

        no_stop, no_stop_text = codec.encode_delta_with_text(
            parent_messages=parent_messages,
            parent_finish_reason="stop",
            parent_shared_stop_text="",
            delta_messages=delta_messages,
            tools=None,
            template_args={},
        )
        assert no_stop_text == "\n<|user|>next\n<|assistant|>"
        assert tokenizer.decode(no_stop.token_ids) == "\n<|user|>next\n<|assistant|>"

    @pytest.mark.parametrize("finish_reason", ["length", None])
    def test_encode_delta_with_text_keeps_truncated_prefix_for_length_and_none(self, finish_reason):
        # 行为：length 截断或无租约 None 终态下绝不去重共享停机符，保留截断后的首个 token。
        tokenizer = _FakeTokenizer()
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        parent_messages = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
        delta_messages = [{"role": "user", "content": "next"}]

        encoded, _ = codec.encode_delta_with_text(
            parent_messages=parent_messages,
            parent_finish_reason=finish_reason,
            parent_shared_stop_text="<|user|>",
            delta_messages=delta_messages,
            tools=None,
            template_args={},
        )

        assert tokenizer.decode(encoded.token_ids) == "\n<|user|>next\n<|assistant|>"
        assert tokenizer._tokens["<|user|>"] in encoded.token_ids

    def test_encode_full_renders_canonicalized_prompt_without_special_tokens(self):
        # 行为：encode_full 先规范化消息副本再渲染编码，不追加特殊 token 且不改写入参。
        seen = {}

        def render(messages, tools, add_generation_prompt, template_args):
            seen["messages"] = copy.deepcopy(messages)
            seen["tools"] = tools
            seen["add_generation_prompt"] = add_generation_prompt
            seen["template_args"] = template_args
            return "prompt<|assistant|>"

        tokenizer = _FakeTokenizer(render_fn=render)
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        messages = [
            {"role": "user", "content": None},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "Bash", "arguments": '{"cmd": "ls"}'}}
                ],
            },
        ]

        encoded = codec.encode_full(
            messages=messages,
            tools=[{"name": "Bash"}],
            template_args={"enable_thinking": False},
            media_keys=("k1",),
            media_data=("d1",),
        )

        assert seen["messages"][0]["content"] == ""
        assert seen["messages"][1]["content"] == ""
        assert seen["messages"][1]["tool_calls"][0]["function"]["arguments"] == {"cmd": "ls"}
        assert seen["tools"] == [{"name": "Bash"}]
        assert seen["add_generation_prompt"] is True
        assert seen["template_args"] == {"enable_thinking": False}
        assert encoded.token_ids == tuple(tokenizer.encode("prompt<|assistant|>"))
        assert tokenizer.encode("prompt<|assistant|>", add_special_tokens=True)[0] == 1
        assert encoded.messages == tuple(messages)
        assert encoded.media_keys == ("k1",)
        assert encoded.media_data == ("d1",)
        assert messages[0]["content"] is None
        assert messages[1]["tool_calls"][0]["function"]["arguments"] == '{"cmd": "ls"}'

    def test_encode_delta_with_text_raises_when_template_breaks_parent_prefix(self):
        # 行为：模板未保留父渲染前缀时 encode_delta_with_text 显式抛 ValueError。
        def broken_render(messages, tools, add_generation_prompt, template_args):
            return "FULL" if add_generation_prompt else "BASE"

        codec = TurnCodec(_FakeTokenizer(render_fn=broken_render), stop_words=STOP_WORDS)

        with pytest.raises(ValueError, match="prefix"):
            codec.encode_delta_with_text(
                parent_messages=[{"role": "user", "content": "hi"}],
                parent_finish_reason="stop",
                parent_shared_stop_text="",
                delta_messages=[{"role": "user", "content": "next"}],
                tools=None,
                template_args={},
            )

    def test_render_messages_strips_trailing_whitespace_without_generation_prompt(self):
        # 行为：render_messages 在 add_generation_prompt=False 时去掉模板尾部空白，True 时保留。
        tokenizer = _FakeTokenizer(render_fn=lambda messages, tools, add_generation_prompt, template_args: "text  \n")
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        messages = [{"role": "user", "content": "hi"}]

        assert codec.render_messages(messages, tools=None, template_args={}, add_generation_prompt=False) == "text"
        assert codec.render_messages(messages, tools=None, template_args={}, add_generation_prompt=True) == "text  \n"

    @pytest.mark.parametrize("exc_type", [TemplateError, TypeError, ValueError])
    def test_try_render_messages_returns_none_on_template_errors(self, exc_type):
        # 行为：try_render_messages 捕获模板/类型/数值异常并返回 None，同时只读剥离 assistant 尾停机符。
        def fail_render(messages, tools, add_generation_prompt, template_args):
            raise exc_type("boom")

        codec = TurnCodec(_FakeTokenizer(render_fn=fail_render), stop_words=STOP_WORDS)
        assert (
            codec.try_render_messages(
                [{"role": "user", "content": "hi"}],
                tools=None,
                template_args={},
                add_generation_prompt=False,
            )
            is None
        )

        seen = {}

        def capture(messages, tools, add_generation_prompt, template_args):
            seen["messages"] = copy.deepcopy(messages)
            return "rendered  "

        ok_codec = TurnCodec(_FakeTokenizer(render_fn=capture), stop_words=STOP_WORDS)
        result = ok_codec.try_render_messages(
            [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "ok<|user|>"}, {"type": "text", "text": "<|im_end|>"}],
                },
            ],
            tools=None,
            template_args={},
            add_generation_prompt=False,
        )
        assert result == "rendered"
        assert seen["messages"][1]["content"] == [{"type": "text", "text": "ok"}, {"type": "text", "text": ""}]


class TestToolReorderAndMultimodalTito:
    """并行 tool_result 重排探针与多模态 TITO 占位折叠行为。"""

    def test_reorders_parallel_tool_results_probe_and_normalization(self):
        # 行为：模板探针识别并行 tool_result 重排；命中时排序 tool 消息，关闭开关或模板不重排时保持原序。
        messages = [
            {"role": "user", "content": "run"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "f", "arguments": {}}},
                    {"id": "call_b", "type": "function", "function": {"name": "f", "arguments": {}}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_b", "content": "B"},
            {"role": "tool", "tool_call_id": "call_a", "content": "A"},
        ]
        sorting_codec = TurnCodec(_FakeTokenizer(reorders_tools=True), stop_words=STOP_WORDS)
        plain_codec = TurnCodec(_FakeTokenizer(reorders_tools=False), stop_words=STOP_WORDS)

        assert sorting_codec.reorders_parallel_tool_results is True
        assert plain_codec.reorders_parallel_tool_results is False
        sorted_messages = sorting_codec.normalize_incoming_messages(messages)
        assert [m.get("tool_call_id") for m in sorted_messages if m.get("role") == "tool"] == ["call_a", "call_b"]
        unsorted_messages = sorting_codec.normalize_incoming_messages(messages, reorder_tool_results=False)
        assert [m.get("tool_call_id") for m in unsorted_messages if m.get("role") == "tool"] == ["call_b", "call_a"]
        plain_messages = plain_codec.normalize_incoming_messages(messages)
        assert [m.get("tool_call_id") for m in plain_messages if m.get("role") == "tool"] == ["call_b", "call_a"]
        assert [m.get("tool_call_id") for m in messages if m.get("role") == "tool"] == ["call_b", "call_a"]

    def test_reorder_probe_is_cached(self):
        # 行为：重排探针为 cached_property，重复读取只调用模板探测一次。
        tokenizer = _FakeTokenizer(reorders_tools=True)
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)

        assert tokenizer.template_calls == 0
        assert codec.reorders_parallel_tool_results is True
        assert codec.reorders_parallel_tool_results is True
        assert tokenizer.template_calls == 1

    def test_build_multimodal_tito_collapses_prefix_spans_and_validates_count(self):
        # 行为：多模态 TITO 折叠前缀展开的图像占位 span，拼接增量编码并校验图像 token 总数。
        tokenizer = _FakeTokenizer()
        image_id = tokenizer._tokens["<|image|>"]
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS, multimodal_trace_image_token_id=image_id)

        built = codec.build_multimodal_tito(**_tito_kwargs(tokenizer))

        assert built is not None
        result, _, _, image_tokens_expanded = built
        assert image_tokens_expanded is False
        assert result[:3] == [100, image_id, 101]
        assert result.count(image_id) == 2
        assert tokenizer.decode(result[3:]) == "\n<|user|>more<|image|>\n<|assistant|>"

    def test_build_multimodal_tito_preserves_expanded_prefix_when_no_new_images(self):
        # 行为：本轮无新增图片时直接保留展开后的前缀图像 span 并返回 image_tokens_expanded=True。
        tokenizer = _FakeTokenizer()
        image_id = tokenizer._tokens["<|image|>"]
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS, multimodal_trace_image_token_id=image_id)

        built = codec.build_multimodal_tito(
            **_tito_kwargs(
                tokenizer,
                delta_messages=[{"role": "user", "content": "follow up"}],
                total_images=1,
            )
        )

        assert built is not None
        input_ids, delta_text, delta_ids, image_tokens_expanded = built
        assert image_tokens_expanded is True
        assert delta_text == "\n<|user|>follow up\n<|assistant|>"
        assert input_ids == [100, image_id, image_id, 101, *delta_ids]

    def test_build_multimodal_tito_returns_text_and_ids(self):
        # 行为：build_multimodal_tito 以存储父消息渲染增量并返回 (input_ids, delta_text, delta_ids, image_tokens_expanded)。
        tokenizer = _FakeTokenizer()
        image_id = tokenizer._tokens["<|image|>"]
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS, multimodal_trace_image_token_id=image_id)

        built = codec.build_multimodal_tito(**_tito_kwargs(tokenizer))

        assert built is not None
        input_ids, delta_text, delta_ids, image_tokens_expanded = built
        assert image_tokens_expanded is False
        assert delta_text == "\n<|user|>more<|image|>\n<|assistant|>"
        assert delta_ids == tokenizer.encode(delta_text)
        assert input_ids == [100, image_id, 101, *delta_ids]
        assert input_ids.count(image_id) == 2

    @pytest.mark.parametrize("exc_type", [TemplateError, ValueError, TypeError])
    def test_build_multimodal_tito_returns_none_on_template_failure(self, exc_type):
        # 行为：模板渲染抛 TemplateError/ValueError/TypeError 时返回 None 供上层回退。
        def fail_render(messages, tools, add_generation_prompt, template_args):
            raise exc_type("boom")

        tokenizer = _FakeTokenizer(render_fn=fail_render)
        codec = TurnCodec(
            tokenizer,
            stop_words=STOP_WORDS,
            multimodal_trace_image_token_id=tokenizer._tokens["<|image|>"],
        )

        assert codec.build_multimodal_tito(**_tito_kwargs(tokenizer)) is None

    def test_build_multimodal_tito_returns_none_when_image_construction_is_unsafe(self):
        # 行为：图像占位总数不符、前缀 span 数不符或未配置图像 token id 时返回 None。
        tokenizer = _FakeTokenizer()
        image_id = tokenizer._tokens["<|image|>"]
        codec = TurnCodec(tokenizer, stop_words=STOP_WORDS, multimodal_trace_image_token_id=image_id)

        assert codec.build_multimodal_tito(**_tito_kwargs(tokenizer, total_images=3)) is None
        assert codec.build_multimodal_tito(**_tito_kwargs(tokenizer, matched_images=2)) is None
        assert (
            codec.build_multimodal_tito(**_tito_kwargs(tokenizer, prefix_ids=[100, image_id, 101], matched_images=0))
            is None
        )
        no_image_codec = TurnCodec(tokenizer, stop_words=STOP_WORDS)
        assert no_image_codec.build_multimodal_tito(**_tito_kwargs(tokenizer)) is None
