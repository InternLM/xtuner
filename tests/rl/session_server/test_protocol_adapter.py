"""protocol_adapter 协议转换公开行为测试。

覆盖的行为（一级为 TestClass，二级为 test 函数）：

- TestFinishReasonAndLogprobs —— J-02 终态单一真源、无租约 None 语义与 I7 logprob 二元组校验：
  - test_pause_turn_and_error_payloads_fail_closed
  - test_unleased_unknown_finish_reason_allows_none
  - test_extract_output_logprobs_accepts_valid_pairs_and_empty_turn
  - test_extract_output_logprobs_rejects_invalid_entries
- TestLmdeployPreGenerationRejection —— J-15 LMDeploy 纯文本引擎多模态 400 预生成拒收白名单与 fail-closed 边界：
  - test_language_model_only_multimodal_400_accepts_anthropic_and_openai_envelopes
  - test_language_model_only_multimodal_rejection_fails_closed_outside_safe_boundary
- TestAnthropicSingleAssistantAndRequests —— Anthropic 单消息转换、请求归一化与请求构造：
  - test_anthropic_single_assistant_matches_request_history_conversion
  - test_anthropic_single_assistant_preserves_truncated_tool_arguments_as_raw_str
  - test_anthropic_single_assistant_preserves_falsy_tool_inputs
  - test_anthropic_single_assistant_empty_response_fallback
  - test_extract_assistant_turn_anthropic_uses_single_conversion_and_strip_fn
  - test_anthropic_request_to_openai_filters_builtin_tools_and_render_options
  - test_build_worker_request_strips_internal_fields_and_preserves_tools
  - test_build_passthrough_request_strips_session_only_fields
- TestDataCleanerAndStreamParsing —— 响应清洗器与 SSE 流重建：
  - test_build_data_cleaner_strips_stop_words_and_respects_trailing_tool_use
  - test_parse_stream_response_reconstructs_openai_and_anthropic
- TestSanitizeMalformedResponse —— 畸形工具调用响应剥离（Anthropic 空白块剥离与 OpenAI 对齐）：
  - test_sanitize_malformed_response_strips_blank_anthropic_text_and_preserves_valid_blocks
"""

import json

import pytest

from xtuner.v1.rl.rollout.protocol_adapter import (
    ANTHROPIC_COMPLETE_TURN_STOP_REASONS,
    ANTHROPIC_FINISH_MAP,
    COMPLETE_TURN_FINISH_REASONS,
    FMT_ANTHROPIC,
    FMT_OPENAI,
    OPENAI_FINISH_MAP,
    UpstreamResponseError,
    anthropic_request_to_openai,
    anthropic_single_assistant_to_openai,
    build_data_cleaner,
    build_passthrough_request,
    build_worker_request,
    extract_assistant_turn,
    extract_output_logprobs,
    extract_turn_finish_reason,
    is_lmdeploy_pre_generation_rejection,
    parse_stream_response,
    resolve_render_options,
    sanitize_malformed_response,
)


class TestFinishReasonAndLogprobs:
    """J-02 终态映射、无租约 None 语义与 logprob 严格校验。"""

    def test_pause_turn_and_error_payloads_fail_closed(self):
        """pause_turn 与错误载荷在全链路统一 fail-closed，终态白名单由映射表唯一派生。"""
        assert ANTHROPIC_COMPLETE_TURN_STOP_REASONS == frozenset(ANTHROPIC_FINISH_MAP)
        assert COMPLETE_TURN_FINISH_REASONS == frozenset(OPENAI_FINISH_MAP)
        assert "pause_turn" not in ANTHROPIC_COMPLETE_TURN_STOP_REASONS
        assert extract_turn_finish_reason({"type": "message", "stop_reason": "pause_turn"}, FMT_ANTHROPIC) is None
        assert extract_turn_finish_reason({"type": "message", "stop_reason": "end_turn"}, FMT_ANTHROPIC) == "stop"
        assert extract_turn_finish_reason({"type": "message", "stop_reason": "max_tokens"}, FMT_ANTHROPIC) == "length"
        assert extract_turn_finish_reason({"choices": [{"finish_reason": "tool_calls"}]}, FMT_OPENAI) == "stop"
        assert extract_turn_finish_reason({"choices": [{"finish_reason": "length"}]}, FMT_OPENAI) == "length"
        assert extract_turn_finish_reason({"choices": [{"finish_reason": "stop"}]}, FMT_OPENAI) == "stop"
        assert (
            extract_turn_finish_reason({"error": {"message": "boom"}, "stop_reason": "end_turn"}, FMT_ANTHROPIC)
            is None
        )
        assert extract_turn_finish_reason(None, FMT_OPENAI) is None

        worker_resp = {
            "type": "message",
            "stop_reason": "pause_turn",
            "content": [{"type": "text", "text": "partial"}],
            "output_ids": [7],
            "output_token_logprobs": [[-0.1, 7]],
        }
        with pytest.raises(RuntimeError, match="unsuccessful generation terminal"):
            extract_assistant_turn(worker_resp, fmt=FMT_ANTHROPIC, require_complete_finish=True)
        # 缺失 message 的 finish_reason="error" 响应必须优先暴露终态异常而非缺 message 异常。
        with pytest.raises(RuntimeError, match=r"unsuccessful generation terminal: \['error'\]"):
            extract_assistant_turn(
                {"choices": [{"finish_reason": "error"}]},
                fmt=FMT_OPENAI,
                require_complete_finish=True,
            )

    def test_unleased_unknown_finish_reason_allows_none(self):
        """无租约 require_complete_finish=False 允许未知终态并返回 finish_reason=None。"""
        openai_resp = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "hi"},
                    "finish_reason": None,
                    "output_ids": [5],
                    "output_token_logprobs": [[-0.2, 5]],
                }
            ]
        }
        artifact = extract_assistant_turn(openai_resp, fmt=FMT_OPENAI, require_complete_finish=False)
        assert artifact.finish_reason is None
        assert artifact.assistant_message == {"role": "assistant", "content": "hi"}
        assert artifact.output_ids == (5,)
        assert artifact.output_logprobs == (-0.2,)
        assert artifact.tool_call_count == 0
        with pytest.raises(RuntimeError, match="unsuccessful generation terminal"):
            extract_assistant_turn(openai_resp, fmt=FMT_OPENAI, require_complete_finish=True)

        anthropic_resp = {"stop_reason": "pause_turn", "content": [], "output_ids": []}
        unleased = extract_assistant_turn(anthropic_resp, fmt=FMT_ANTHROPIC, require_complete_finish=False)
        assert unleased.finish_reason is None
        assert unleased.assistant_message == {"role": "assistant", "content": ""}
        assert unleased.output_ids == ()
        assert unleased.output_logprobs == ()

    def test_extract_output_logprobs_accepts_valid_pairs_and_empty_turn(self):
        """合法 [logprob, token_id] 二元组通过校验且 0-token 空回复返回空元组。"""
        assert extract_output_logprobs([[-0.5, 11], [-1.25, 22]], [11, 22]) == (-0.5, -1.25)
        assert extract_output_logprobs(None, []) == ()
        assert extract_output_logprobs([], []) == ()

    @pytest.mark.parametrize(
        ("raw_logprobs", "output_ids", "match"),
        [
            (None, [11], "no output_token_logprobs"),
            ("bad", [11], "no output_token_logprobs"),
            ([[-0.5, 11], [-1.0, 22]], [11], "mismatched"),
            ([[-0.5, 99]], [11], "expected token_id=11"),
            ([[-0.5]], [11], "malformed"),
            ([[-0.5, 11, "extra"]], [11], "malformed"),
            ([["bad-lp", 11]], [11], "malformed"),
            ([[True, 11]], [11], "malformed"),
            ([[-0.5, True]], [1], "expected token_id=1"),
            ([[float("nan"), 11]], [11], "non-finite"),
            ([[float("inf"), 11]], [11], "non-finite"),
        ],
    )
    def test_extract_output_logprobs_rejects_invalid_entries(self, raw_logprobs, output_ids, match):
        """缺失、长度不等、token_id 错位、畸形项与非有限浮点立即抛 RuntimeError。"""
        with pytest.raises(RuntimeError, match=match):
            extract_output_logprobs(raw_logprobs, output_ids)


class TestLmdeployPreGenerationRejection:
    """J-15 LMDeploy 纯文本引擎多模态 400 纳入预生成拒收白名单并保持 fail-closed 边界。"""

    _MESSAGE = "Multimodal input is not supported by this model."

    @classmethod
    def _anthropic_400(cls, message: str, **extra) -> bytes:
        payload = {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": message},
            **extra,
        }
        return json.dumps(payload).encode("utf-8")

    @classmethod
    def _openai_400(cls, message: str, **extra) -> bytes:
        payload = {
            "object": "error",
            "type": "invalid_request_error",
            "code": 400,
            "message": message,
            **extra,
        }
        return json.dumps(payload).encode("utf-8")

    def test_language_model_only_multimodal_400_accepts_anthropic_and_openai_envelopes(self):
        """多模态请求收到合法 Anthropic/OpenAI 400 拒收信封（含/不含句点）均判定为生成前拒收。"""
        assert is_lmdeploy_pre_generation_rejection(
            400, self._anthropic_400(self._MESSAGE), FMT_ANTHROPIC, is_multimodal=True
        )
        assert is_lmdeploy_pre_generation_rejection(
            400,
            self._anthropic_400("Multimodal input is not supported by this model"),
            FMT_ANTHROPIC,
            is_multimodal=True,
        )
        assert is_lmdeploy_pre_generation_rejection(
            400, self._openai_400(self._MESSAGE), FMT_OPENAI, is_multimodal=True
        )

    def test_language_model_only_multimodal_rejection_fails_closed_outside_safe_boundary(self):
        """纯文本、500、多行、生成证据键、未知 400 与非法信封一律 fail-closed 返回 False。"""
        message = self._MESSAGE
        anthropic_500 = json.dumps({"type": "error", "error": {"type": "api_error", "message": message}}).encode(
            "utf-8"
        )
        openai_500 = json.dumps({"object": "error", "type": "server_error", "code": 500, "message": message}).encode(
            "utf-8"
        )
        bad_anthropic_envelope = json.dumps(
            {"type": "message", "error": {"type": "invalid_request_error", "message": message}}
        ).encode("utf-8")
        bad_openai_envelope = json.dumps(
            {"object": "chat.completion", "type": "invalid_request_error", "code": 400, "message": message}
        ).encode("utf-8")
        cases = [
            ("anthropic_400_text", 400, FMT_ANTHROPIC, self._anthropic_400(message), False),
            ("openai_400_text", 400, FMT_OPENAI, self._openai_400(message), False),
            ("anthropic_500", 500, FMT_ANTHROPIC, anthropic_500, True),
            ("openai_500", 500, FMT_OPENAI, openai_500, True),
            (
                "anthropic_400_multiline",
                400,
                FMT_ANTHROPIC,
                self._anthropic_400(message + "\nTraceback (most recent call last):"),
                True,
            ),
            (
                "openai_400_multiline",
                400,
                FMT_OPENAI,
                self._openai_400(message + "\nTraceback (most recent call last):"),
                True,
            ),
            (
                "anthropic_400_output_ids",
                400,
                FMT_ANTHROPIC,
                self._anthropic_400(message, output_ids=[1]),
                True,
            ),
            (
                "anthropic_400_stop_reason",
                400,
                FMT_ANTHROPIC,
                self._anthropic_400(message, stop_reason="end_turn"),
                True,
            ),
            (
                "anthropic_400_choices",
                400,
                FMT_ANTHROPIC,
                self._anthropic_400(message, choices=[]),
                True,
            ),
            (
                "openai_400_output_ids",
                400,
                FMT_OPENAI,
                self._openai_400(message, output_ids=[1]),
                True,
            ),
            (
                "openai_400_stop_reason",
                400,
                FMT_OPENAI,
                self._openai_400(message, stop_reason="end_turn"),
                True,
            ),
            (
                "openai_400_choices",
                400,
                FMT_OPENAI,
                self._openai_400(message, choices=[]),
                True,
            ),
            (
                "anthropic_400_unknown",
                400,
                FMT_ANTHROPIC,
                self._anthropic_400("Unknown multimodal error"),
                True,
            ),
            (
                "openai_400_unknown",
                400,
                FMT_OPENAI,
                self._openai_400("Unknown multimodal error"),
                True,
            ),
            ("anthropic_400_bad_envelope", 400, FMT_ANTHROPIC, bad_anthropic_envelope, True),
            ("openai_400_bad_envelope", 400, FMT_OPENAI, bad_openai_envelope, True),
        ]
        for name, status, fmt, body, is_multimodal in cases:
            assert is_lmdeploy_pre_generation_rejection(status, body, fmt, is_multimodal=is_multimodal) is False, name


class TestAnthropicSingleAssistantAndRequests:
    """Anthropic 单消息转换、请求归一化与 worker/passthrough 请求构造。"""

    def test_anthropic_single_assistant_matches_request_history_conversion(self):
        """Anthropic 单条响应转换与现网历史消息转换产出一致的 assistant 形态。"""
        content = [
            {"type": "thinking", "thinking": "step by step"},
            {"type": "text", "text": "answer"},
            {"type": "tool_use", "id": "call_1", "name": "calc", "input": {"x": 1}},
        ]
        single = anthropic_single_assistant_to_openai({"content": content})
        expected = {
            "role": "assistant",
            "content": "answer",
            "reasoning_content": "step by step",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calc", "arguments": {"x": 1}},
                }
            ],
        }
        assert single == expected

        history_messages, _ = anthropic_request_to_openai(
            {
                "session_id": "s1",
                "model": "test-model",
                "max_tokens": 16,
                "messages": [{"role": "assistant", "content": content}],
            },
        )
        history_message = history_messages[-1]
        assert history_message == expected

    def test_anthropic_single_assistant_preserves_truncated_tool_arguments_as_raw_str(self):
        """流式截断的 tool_use input 字符串保持原文，供 harness transcript 严格匹配。"""
        raw = '{"path": "a.py","content": "unfinished'
        message = anthropic_single_assistant_to_openai(
            {"content": [{"type": "tool_use", "id": "call_1", "name": "Write", "input": raw}]}
        )
        assert message == {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "Write", "arguments": raw},
                }
            ],
        }

    def test_anthropic_single_assistant_preserves_falsy_tool_inputs(self):
        # tool_use 的合法 falsy 参数（[]/0/False）原样保留且与入参解耦，None 回退 {}，不可序列化值抛 ValueError
        # 示例:
        #   input=[] / 0 / False -> arguments=[] / 0 / False (改前被 raw_input or {} 吞成 {})
        #   input=None           -> arguments={}
        raw_list: list[int] = []
        message = anthropic_single_assistant_to_openai(
            {
                "content": [
                    {"type": "tool_use", "id": "c_list", "name": "t", "input": raw_list},
                    {"type": "tool_use", "id": "c_zero", "name": "t", "input": 0},
                    {"type": "tool_use", "id": "c_false", "name": "t", "input": False},
                    {"type": "tool_use", "id": "c_none", "name": "t", "input": None},
                ]
            }
        )
        args_by_id = {tc["id"]: tc["function"]["arguments"] for tc in message["tool_calls"]}
        assert args_by_id["c_list"] == []
        assert args_by_id["c_zero"] == 0 and type(args_by_id["c_zero"]) is int
        assert args_by_id["c_false"] is False
        assert args_by_id["c_none"] == {}
        raw_list.append(1)
        assert args_by_id["c_list"] == []
        with pytest.raises(ValueError, match="Invalid tool_use input"):
            anthropic_single_assistant_to_openai(
                {"content": [{"type": "tool_use", "id": "c_bad", "name": "t", "input": object()}]}
            )

    def test_anthropic_single_assistant_empty_response_fallback(self):
        """Anthropic 响应没有任何有效块时回退为 content 为空字符串的 assistant 消息。"""
        assert anthropic_single_assistant_to_openai({"content": []}) == {"role": "assistant", "content": ""}
        assert anthropic_single_assistant_to_openai({"content": [{"type": "text", "text": ""}]}) == {
            "role": "assistant",
            "content": "",
        }
        assert anthropic_single_assistant_to_openai({"content": [{"type": "redacted_thinking", "data": "x"}]}) == {
            "role": "assistant",
            "content": "",
        }

    def test_extract_assistant_turn_anthropic_uses_single_conversion_and_strip_fn(self):
        """Anthropic 轨迹提取走单消息转换，校验二元组并通过 strip_fn 剥离尾停机符。"""
        worker_resp = {
            "type": "message",
            "stop_reason": "tool_use",
            "content": [
                {"type": "thinking", "thinking": "plan"},
                {"type": "text", "text": "done<stop>"},
                {"type": "tool_use", "id": "call_1", "name": "calc", "input": {"x": 2}},
            ],
            "output_ids": [21, 22],
            "output_token_logprobs": [[-0.1, 21], [-0.9, 22]],
            "routed_experts": [[[1]]],
        }

        def strip_tail(message):
            content = message.get("content")
            if isinstance(content, str):
                return {**message, "content": content.removesuffix("<stop>")}
            return message

        artifact = extract_assistant_turn(worker_resp, fmt=FMT_ANTHROPIC, strip_fn=strip_tail)
        assert artifact.finish_reason == "stop"
        assert artifact.output_ids == (21, 22)
        assert artifact.output_logprobs == (-0.1, -0.9)
        assert artifact.tool_call_count == 1
        assert artifact.raw_routed_experts == [[[1]]]
        assert artifact.assistant_message == {
            "role": "assistant",
            "reasoning_content": "plan",
            "content": "done",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "calc", "arguments": {"x": 2}},
                }
            ],
        }

    def test_anthropic_request_to_openai_filters_builtin_tools_and_render_options(self):
        """Anthropic 请求转换过滤无 input_schema 的内置工具并保留 thinking 渲染选项。"""
        body = {
            "session_id": "s1",
            "model": "test-model",
            "max_tokens": 128,
            "stream": True,
            "system": "you are helpful",
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [
                {"type": "web_search_20250305", "name": "web_search"},
                {"name": "calc", "description": "calculator", "input_schema": {"type": "object"}},
            ],
        }
        messages, tools = anthropic_request_to_openai(body)
        assert messages == [
            {"role": "system", "content": "you are helpful"},
            {"role": "user", "content": "hi"},
        ]
        assert tools == [
            {
                "type": "function",
                "function": {"name": "calc", "description": "calculator", "parameters": {"type": "object"}},
            }
        ]
        assert resolve_render_options(body, FMT_ANTHROPIC) == {"enable_thinking": False}
        assert resolve_render_options({"chat_template_kwargs": {"enable_thinking": True}}, FMT_OPENAI) == {
            "enable_thinking": True
        }
        with pytest.raises(ValueError, match="chat_template_kwargs"):
            resolve_render_options({"chat_template_kwargs": []}, FMT_OPENAI)

    def test_build_worker_request_strips_internal_fields_and_preserves_tools(self):
        """Worker 请求剥离 system/output_config/内部字段并保留 tools，支持 R3 偏移与 extra 覆写。"""
        tools = [{"name": "calc", "description": "calculator", "input_schema": {"type": "object"}}]
        body = {
            "session_id": "s1",
            "_xt_request_id": "r1",
            "_xt_model_step": 3,
            "model": "test-model",
            "max_tokens": 128,
            "stream": True,
            "messages": [{"role": "user", "content": "hi"}],
            "system": "you are helpful",
            "output_config": {"effort": "high"},
            "tools": tools,
            "tool_choice": {"type": "auto"},
            "logprobs": True,
            "top_logprobs": 5,
            "routed_experts_start_len": 9,
            "image_data": ["old"],
            "temperature": 0.5,
        }
        worker_req = build_worker_request(
            body,
            fmt=FMT_ANTHROPIC,
            input_ids=[1, 2, 3],
            messages=[],
            routed_experts_start_len=2,
        )
        assert worker_req["input_ids"] == [1, 2, 3]
        assert worker_req["messages"] == []
        assert worker_req["stream"] is True
        assert worker_req["return_token_ids"] is True
        assert worker_req["return_logprob"] is True
        assert worker_req["include_stop_str_in_output"] is True
        assert worker_req["routed_experts_start_len"] == 2
        assert worker_req["tools"] == tools
        assert worker_req["tool_choice"] == {"type": "auto"}
        assert worker_req["temperature"] == 0.5
        for key in (
            "session_id",
            "_xt_request_id",
            "_xt_model_step",
            "logprobs",
            "top_logprobs",
            "image_data",
            "system",
            "output_config",
        ):
            assert key not in worker_req

        non_stream_req = build_worker_request(
            body,
            fmt=FMT_ANTHROPIC,
            input_ids=[4],
            messages=[],
            stream=False,
        )
        assert non_stream_req["stream"] is False
        assert "routed_experts_start_len" not in non_stream_req
        assert non_stream_req["tools"] == tools
        multimodal_req = build_worker_request(
            body,
            fmt=FMT_ANTHROPIC,
            input_ids=[1],
            messages=[],
            image_data=["new-image"],
        )
        assert multimodal_req["image_data"] == ["new-image"]

    def test_build_passthrough_request_strips_session_only_fields(self):
        """透传请求剥离 session 内部字段，按引擎配置与 legacy logprobs 规则清理参数。"""
        passthrough = build_passthrough_request(
            {
                "session_id": "s1",
                "_xt_request_id": "r1",
                "stream": True,
                "logprobs": True,
                "top_logprobs": 3,
                "routed_experts_start_len": 4,
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        assert passthrough["messages"] == [{"role": "user", "content": "hi"}]
        assert passthrough["stream"] is True
        assert passthrough["return_logprob"] is True
        assert passthrough["top_logprobs"] == 3
        assert passthrough["return_token_ids"] is False
        assert passthrough["return_routed_experts"] is False
        for key in ("session_id", "_xt_request_id", "logprobs", "routed_experts_start_len"):
            assert key not in passthrough

        disabled_body = {
            "session_id": "s1",
            "return_logprob": False,
            "top_logprobs": 2,
            "messages": [{"role": "user", "content": "hi"}],
        }
        disabled = build_passthrough_request(disabled_body)
        assert disabled["return_logprob"] is False
        assert "top_logprobs" not in disabled

        opt_out = build_passthrough_request(
            {
                "session_id": "s1",
                "return_routed_experts": False,
                "messages": [{"role": "user", "content": "hi"}],
            },
            enable_return_routed_experts=True,
        )
        assert opt_out["return_routed_experts"] is False
        routed_default = build_passthrough_request(disabled_body, enable_return_routed_experts=True)
        assert routed_default["return_routed_experts"] is True


class TestDataCleanerAndStreamParsing:
    """响应清洗器与 SSE 流重建。"""

    def test_build_data_cleaner_strips_stop_words_and_respects_trailing_tool_use(self):
        """Anthropic 多块文本跨块剥离停机符且保留尾部 tool_use，OpenAI 同步清洗且空停机符短路。"""
        stop_words = ("<|observation|>", "<|user|>", "<eos>")
        anthropic_clean = build_data_cleaner(
            FMT_ANTHROPIC,
            orig_return_logprob=False,
            orig_return_token_ids=False,
            orig_return_routed_experts=False,
            stop_words=stop_words,
        )
        payload = {
            "content": [
                {"type": "text", "text": "a<|observation|>"},
                {"type": "text", "text": "<|user|>"},
                {"type": "tool_use", "id": "c1", "name": "Edit", "input": {"k": "<|observation|>"}},
            ],
            "output_ids": [1],
            "output_token_logprobs": [[-0.1, 1]],
            "prompt_token_ids": [2],
            "routed_experts": [[0]],
        }
        assert anthropic_clean(payload) is True
        assert payload["content"][0]["text"] == "a"
        assert payload["content"][1]["text"] == ""
        assert payload["content"][2]["input"] == {"k": "<|observation|>"}
        for key in ("output_ids", "output_token_logprobs", "prompt_token_ids", "routed_experts"):
            assert key not in payload

        openai_clean = build_data_cleaner(
            FMT_OPENAI,
            orig_return_logprob=False,
            orig_return_token_ids=False,
            orig_return_routed_experts=False,
            stop_words=stop_words,
        )
        stream_payload = {
            "choices": [
                {
                    "delta": {"content": "chunk<|user|>"},
                    "logprobs": None,
                    "output_ids": [1],
                    "output_token_logprobs": [[-0.1, 1]],
                }
            ]
        }
        assert openai_clean(stream_payload) is True
        assert stream_payload["choices"][0]["delta"]["content"] == "chunk"
        assert "logprobs" not in stream_payload["choices"][0]
        assert "output_ids" not in stream_payload["choices"][0]

        noop = build_data_cleaner(
            FMT_OPENAI,
            orig_return_logprob=True,
            orig_return_token_ids=True,
            orig_return_routed_experts=True,
            stop_words=(),
        )
        assert noop({"choices": [{"message": {"role": "assistant", "content": "hello"}}]}) is False

    def test_parse_stream_response_reconstructs_openai_and_anthropic(self):
        """SSE 重建聚合 OpenAI 工具增量并保留 Anthropic 截断工具参数与扩展字段。"""
        openai_events = [
            {
                "id": "chatcmpl-1",
                "model": "test",
                "choices": [{"delta": {"role": "assistant", "reasoning_content": "think"}}],
            },
            {
                "choices": [
                    {
                        "delta": {
                            "content": "hel",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "c1",
                                    "type": "function",
                                    "function": {"name": "Edit", "arguments": '{"path":"a"'},
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {
                            "content": "lo",
                            "tool_calls": [{"index": 0, "function": {"arguments": ',"ok":true}'}}],
                        },
                        "output_ids": [1],
                        "output_token_logprobs": [[-0.1, 1]],
                    }
                ]
            },
            {
                "choices": [
                    {
                        "delta": {},
                        "finish_reason": "tool_calls",
                        "output_ids": [2],
                        "output_token_logprobs": [[-0.2, 2]],
                    }
                ],
                "usage": {"total_tokens": 2},
            },
        ]
        openai_raw = "".join(f"data: {json.dumps(event)}\n\n" for event in openai_events) + "data: [DONE]\n\n"
        response = parse_stream_response(openai_raw.encode("utf-8"), FMT_OPENAI)
        assert response is not None
        assert response["id"] == "chatcmpl-1"
        choice = response["choices"][0]
        assert choice["message"]["content"] == "hello"
        assert choice["message"]["reasoning_content"] == "think"
        assert choice["message"]["tool_calls"] == [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "Edit", "arguments": '{"path":"a","ok":true}'},
            }
        ]
        assert choice["finish_reason"] == "tool_calls"
        assert choice["output_ids"] == [1, 2]
        assert response["usage"] == {"total_tokens": 2}
        with pytest.raises(RuntimeError, match=r"without \[DONE\]"):
            parse_stream_response(f"data: {json.dumps(openai_events[-1])}\n\n".encode(), FMT_OPENAI)

        anthropic_events = [
            {
                "type": "message_start",
                "message": {"id": "msg_1", "model": "test", "role": "assistant", "usage": {"input_tokens": 3}},
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "c1", "name": "Write", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"path": "a.py",'},
                "output_ids": [10],
                "output_token_logprobs": [[-0.25, 10]],
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '"content": "unfinished'},
                "output_ids": [11],
                "output_token_logprobs": [[-0.25, 11]],
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "max_tokens"},
                "usage": {"output_tokens": 2},
                "routed_experts": [[[1]]],
            },
            {"type": "message_stop"},
        ]
        anthropic_raw = "".join(f"data: {json.dumps(event)}\n\n" for event in anthropic_events)
        anthropic = parse_stream_response(anthropic_raw.encode("utf-8"), FMT_ANTHROPIC)
        assert anthropic is not None
        assert anthropic["id"] == "msg_1"
        assert anthropic["stop_reason"] == "max_tokens"
        assert anthropic["content"] == [
            {
                "type": "tool_use",
                "id": "c1",
                "name": "Write",
                "input": '{"path": "a.py","content": "unfinished',
            }
        ]
        assert anthropic["output_ids"] == [10, 11]
        assert anthropic["output_token_logprobs"] == [[-0.25, 10], [-0.25, 11]]
        assert anthropic["routed_experts"] == [[[1]]]

        incomplete_raw = "".join(f"data: {json.dumps(event)}\n\n" for event in anthropic_events[:-1])
        assert parse_stream_response(incomplete_raw.encode("utf-8"), FMT_ANTHROPIC) is None
        with pytest.raises(UpstreamResponseError, match="Upstream SSE stream returned error"):
            parse_stream_response(
                b'data: {"type": "error", "error": {"message": "boom"}}\n\n',
                FMT_ANTHROPIC,
            )


class TestSanitizeMalformedResponse:
    """畸形工具调用非流式响应剥离的公开行为测试。"""

    def test_sanitize_malformed_response_strips_blank_anthropic_text_and_preserves_valid_blocks(self):
        # Anthropic 剥离 tool_use 与纯空白 text 块后自动补齐 [PROTOCOL_VIOLATION]，浅拷贝保留 thinking 与非空 text
        # 示例:
        #   [{"type": "thinking", ...}, {"type": "text", "text": "\n  "}, {"type": "tool_use", ...}]
        #   改前: 残留空白 text 块且漏补 [PROTOCOL_VIOLATION]
        #   改后: 保留 thinking + 补 {"type": "text", "text": "[PROTOCOL_VIOLATION]"}, stop_reason="end_turn"
        thinking_block = {"type": "thinking", "thinking": "plan"}
        blank_payload = {
            "stop_reason": "tool_use",
            "content": [
                thinking_block,
                {"type": "text", "text": "\n  "},
                {"type": "tool_use", "id": "toolu_1", "name": "bash", "input": {"command": "ls"}},
            ],
        }
        sanitized = sanitize_malformed_response(blank_payload, fmt=FMT_ANTHROPIC)
        assert sanitized["stop_reason"] == "end_turn"
        assert sanitized["content"] == [
            {"type": "thinking", "thinking": "plan"},
            {"type": "text", "text": "[PROTOCOL_VIOLATION]"},
        ]
        # 浅拷贝保护：改写返回块不污染原 thinking 字典。
        sanitized["content"][0]["thinking"] = "mutated"
        assert thinking_block["thinking"] == "plan"

        # 含非空 text 块时仅移除 tool_use 与纯空白 text，不覆盖/追加占位文本。
        non_empty_text_block = {"type": "text", "text": "valid explanation"}
        with_text_payload = {
            "stop_reason": "tool_use",
            "content": [
                {"type": "thinking", "thinking": "reason"},
                {"type": "text", "text": "   "},
                non_empty_text_block,
                {"type": "tool_use", "id": "toolu_2", "name": "bash", "input": {}},
            ],
        }
        kept = sanitize_malformed_response(with_text_payload, fmt=FMT_ANTHROPIC)
        assert kept["stop_reason"] == "end_turn"
        assert kept["content"] == [
            {"type": "thinking", "thinking": "reason"},
            {"type": "text", "text": "valid explanation"},
        ]
        kept["content"][1]["text"] = "changed"
        assert non_empty_text_block["text"] == "valid explanation"

        # OpenAI 空/纯空白 content 同步注入 [PROTOCOL_VIOLATION] 并剥离 tool_calls / function_call。
        openai_payload = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "  \n",
                        "tool_calls": [{"id": "c1"}],
                        "function_call": {"name": "bash"},
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        sanitized_oai = sanitize_malformed_response(openai_payload, fmt=FMT_OPENAI)
        msg = sanitized_oai["choices"][0]["message"]
        assert "tool_calls" not in msg and "function_call" not in msg
        assert msg["content"] == "[PROTOCOL_VIOLATION]"
        assert sanitized_oai["choices"][0]["finish_reason"] == "stop"
