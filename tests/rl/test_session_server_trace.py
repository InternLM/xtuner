"""SessionServer 的前缀记账、COW 清洗与轻量 Store RPC 协约测试。

TestSessionServerTraceHandling —— on_request/on_response 的转发与错误处理
- test_on_request_never_mutates_caller_messages:
    stop-word 清洗与模板 canonicalize 均为 COW，调用后入参零修改。
- test_anthropic_cleaner_strips_only_trailing_stop_word:
    Anthropic wire cleaner 与 on_response 同源：只剥 assistant 尾部 stop_word，中段字面保留，
    stop_word 为空时 no-op。
TestAnthropicToolTrace —— Anthropic 工具调用流的解析与转换
- test_canonicalize_messages_copies_only_changed_arguments:
    字符串参数被解析为 dict，未变更消息保持原对象；多模态混排空白列表与已解析参数零拷贝保留。
- test_anthropic_system_blocks_join_with_blank_line_across_hooks:
    多 block system 在 on_request 与 on_response 都以 "\n\n" 拼接渲染。
- test_eval_and_inline_system_normalization_keeps_caller_body:
    评估直传与 inline role=="system" 块列表同样按 "\n\n" 归一，调用方 body 零修改。
- test_invalid_system_block_list_is_left_for_pydantic:
    非 dict system 列表元素原样透传，由 Pydantic 校验拒绝（HTTP 400）。
- test_multimodal_passthrough_normalizes_system:
    多模态回退直传同样把多 block system 归一为 "\n\n"。
- test_whitespace_only_assistant_block_replay_hits_full_prefix:
    首轮 assistant 白空格 text block 规范化后，次轮回放省略该 block 仍 100% 命中前缀。
- test_stop_word_scrub_is_assistant_trailing_only:
    user/tool 内的字面 stop_word 保持不变，仅 assistant 尾部 stop_word 被剥离。
- test_prepared_single_assistant_conversion_matches_full_history:
    prepared 快路径只转换新增 assistant，产出的 turn 与整段历史转换逐字段一致；
    覆盖空回复、空文本块、多 text block、thinking + 多 tool_use 与 merge_inline_system 切换。
TestPreparedPromptReuse —— 门控快路径复用 on_request 的渲染与前缀元数据
- test_prepared_path_skips_second_render_and_lookup:
    快路径不再渲染历史 old_prompt、不再查 Store，commit_turn 携带写前复核守卫。
TestAnthropicOutputConfigEffort —— Anthropic output_config.effort 渲染选项
- test_effort_reaches_request_and_response_templates_and_leaves_the_wire_body:
    effort 在请求/响应模板边界生效，且不进入上游 wire body。
- test_render_options_only_add_present_non_empty_effort:
    仅存在的非空 effort 才映射 reasoning_effort；thinking=disabled 优先。
TestIncrementalSessionRoutedExperts —— 增量 R3 路由偏移与新增 RPC 的协作
- test_replay_with_complete_experts_sets_incremental_r3_offset:
    回放已提交的完整 MoE 前缀时 routed_experts_start_len = prefix_len - 1 > 0。
TestEvaluateOffsetHandling —— 评估模式剥离客户端裁剪参数
"""

import copy
import json
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import ClientConnectionResetError, web
from aiohttp.test_utils import TestClient, TestServer
from tokenizers import Tokenizer, pre_tokenizers
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast
from xtuner.v1.rl.rollout import session_server as session_server_module
from xtuner.v1.rl.rollout.chat_template import canonicalize_messages_for_chat_template
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.trace_store import Trie
from xtuner.v1.rl.rollout.utils import routed_expert_row_count


def _packed(token_ids: list[int]) -> bytes:
    return array("i", token_ids).tobytes()


def _fake_store(*, prefix: str = "", token_ids: list[int] | None = None, all_have_experts: bool = False):
    """Trace-store RPC surface without a Ray actor."""
    token_ids = token_ids or []
    return SimpleNamespace(
        search_prefix_ids=SimpleNamespace(
            remote=AsyncMock(return_value=(len(prefix), _packed(token_ids), all_have_experts))
        ),
        search_prefix_meta=SimpleNamespace(
            remote=AsyncMock(return_value=(len(prefix), len(token_ids), all_have_experts))
        ),
        commit_turn=SimpleNamespace(remote=AsyncMock(return_value=None)),
    )


def _trie_store(trie: Trie):
    """Store RPC surface backed by a real Trie, keeping public behavior under test."""

    def search_prefix_ids(_session_id, text):
        prefix, nodes = trie.search(text, filter_none=True)
        return (
            len(prefix),
            _packed([token for node in nodes for token in node.value.token_ids]),
            bool(nodes) and all(node.value.expert_key is not None for node in nodes),
        )

    def search_prefix_meta(_session_id, text):
        prefix, nodes = trie.search(text, filter_none=True)
        return (
            len(prefix),
            sum(len(node.value.token_ids) for node in nodes),
            bool(nodes) and all(node.value.expert_key is not None for node in nodes),
        )

    async def commit_turn(_session_id, old_prompt, delta_segment, response_suffix, response_segment, **_guards):
        if delta_segment is not None:
            trie.insert(old_prompt, delta_segment)
        if response_segment is not None:
            trie.insert(old_prompt + response_suffix, response_segment)

    return SimpleNamespace(
        search_prefix_ids=SimpleNamespace(remote=AsyncMock(side_effect=search_prefix_ids)),
        search_prefix_meta=SimpleNamespace(remote=AsyncMock(side_effect=search_prefix_meta)),
        commit_turn=SimpleNamespace(remote=AsyncMock(side_effect=commit_turn)),
    )


class TestSessionServerTraceHandling(unittest.IsolatedAsyncioTestCase):
    async def test_raw_anthropic_tokens_keep_output_tool_schema(self):
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.return_value = "rendered tool prompt"
        server.tokenizer.encode.return_value = [11, 12, 13]
        server.stop_word = "<eos>"
        server.enable_return_routed_experts = True
        server.store = _fake_store()
        request = {
            "model": "test-model",
            "session_id": "tools-session",
            "system": "Use the provided tools.",
            "messages": [{"role": "user", "content": "Run pwd"}],
            "tools": [{"name": "Bash", "input_schema": {"type": "object", "properties": {}}}],
            "tool_choice": {"type": "tool", "name": "Bash"},
            "max_tokens": 128,
        }
        forwarded = await server.on_request(request, session_server_module.FMT_ANTHROPIC)
        self.assertEqual(forwarded["input_ids"], [11, 12, 13])
        self.assertEqual(forwarded["messages"], [])
        self.assertNotIn("system", forwarded)
        self.assertEqual(forwarded["tools"], request["tools"])
        self.assertEqual(forwarded["tool_choice"], request["tool_choice"])
        self.assertTrue(forwarded["return_logprob"])
        self.assertEqual(request["messages"], [{"role": "user", "content": "Run pwd"}])

    async def test_routed_experts_flag_follows_engine_configuration(self):
        request = {
            "model": "test-model",
            "session_id": "dense-session",
            "messages": [{"role": "user", "content": "pong"}],
            "max_tokens": 16,
        }
        for enabled in (False, True):
            server = SessionServer.__new__(SessionServer)
            server.tokenizer = Mock()
            server.tokenizer.apply_chat_template.return_value = "rendered prompt"
            server.tokenizer.encode.return_value = [11, 12]
            server.stop_word = "<eos>"
            server.enable_return_routed_experts = enabled
            server.store = _fake_store()
            for trace_enabled in (True, False):
                with self.subTest(enabled=enabled, trace_enabled=trace_enabled):
                    forwarded = await server.on_request(
                        {**request}, session_server_module.FMT_OPENAI, trace_enabled=trace_enabled
                    )
                    # A dense engine rejects return_routed_experts=True with HTTP 400.
                    self.assertIs(forwarded["return_routed_experts"], enabled)

    async def test_dense_evaluation_request_overrides_client_routed_experts_flag(self):
        server = SessionServer.__new__(SessionServer)
        server.enable_return_routed_experts = False
        request = {
            "model": "test-model",
            "session_id": "dense-eval",
            "messages": [{"role": "user", "content": "pong"}],
            "return_routed_experts": True,
        }
        forwarded = await server.on_request(request, session_server_module.FMT_OPENAI, trace_enabled=False)
        self.assertIs(forwarded["return_routed_experts"], False)

    async def test_evaluation_preserves_client_routed_experts_opt_out(self) -> None:
        server = SessionServer.__new__(SessionServer)
        server.enable_return_routed_experts = True
        request = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "pong"}],
            "return_routed_experts": False,
        }
        forwarded = await server.on_request(request, session_server_module.FMT_OPENAI, trace_enabled=False)
        self.assertIs(forwarded["return_routed_experts"], False)

    async def test_on_request_never_mutates_caller_messages(self):
        # 行为: stop-word 清洗与模板 canonicalize 都是 COW，on_request 后入参深度不变
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.return_value = "rendered prompt"
        server.tokenizer.encode.return_value = [11]
        server.stop_word = "<eos>"
        server.enable_return_routed_experts = False
        server.store = _fake_store()
        messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": "ok<eos>"}],
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "Bash", "arguments": '{"cmd": "pwd"}'}}
                ],
            },
        ]
        before = copy.deepcopy(messages)
        await server.on_request(
            {"model": "test-model", "session_id": "cow", "messages": messages},
            session_server_module.FMT_OPENAI,
        )
        self.assertEqual(messages, before)

    async def asyncSetUp(self):
        self.upstream_status = 200
        self.upstream_body = b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}'
        self.upstream_content_type = "application/json"
        self.upstream_headers = {"X-Upstream-Header": "preserved"}
        self.upstream_calls = 0

        async def upstream_handler(_request):
            self.upstream_calls += 1
            return web.Response(
                status=self.upstream_status,
                content_type=self.upstream_content_type,
                headers=self.upstream_headers,
                body=self.upstream_body,
            )

        upstream_app = web.Application()
        upstream_app.router.add_route("*", "/{path:.*}", upstream_handler)
        self.upstream_server = TestServer(upstream_app)
        await self.upstream_server.start_server()

        self.session_server = SessionServer.__new__(SessionServer)
        self.session_server.worker_base_url = str(self.upstream_server.make_url("")).rstrip("/")
        self.session_server.request_timeout = 10.0
        self.session_server.read_bufsize = 2**20
        self.session_server.stop_word = "<eos>"
        self.session_server.on_request = AsyncMock(side_effect=lambda body, _fmt, **_kwargs: body)
        self.session_server.on_response = AsyncMock(return_value=None)

        proxy_app = web.Application()
        proxy_app.router.add_route("*", "/{path:.*}", self.session_server._handle_request)
        self.proxy_client = TestClient(TestServer(proxy_app))
        await self.proxy_client.start_server()

    async def asyncTearDown(self):
        await self.proxy_client.close()
        await self.upstream_server.close()

    @staticmethod
    def _request_payload(stream=False):
        return {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "session_id": "trace-session",
            "return_token_ids": True,
            "stream": stream,
        }

    @staticmethod
    def _openai_stream(*, include_done=True):
        body = (
            b'data: {"id":"completion","choices":[{"delta":{"content":"ok"},'
            b'"output_ids":[1],"output_token_logprobs":[[-0.1,1]],"finish_reason":"stop"}]}\n\n'
        )
        if include_done:
            body += b"data: [DONE]\n\n"
        return body

    async def test_successful_training_response_runs_response_hook(self):
        self.upstream_body = json.dumps(
            {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "output_ids": [1],
                        "output_token_logprobs": [[-0.1, 1]],
                    }
                ]
            }
        ).encode()

        response = await self.proxy_client.post("/v1/chat/completions", json=self._request_payload())

        self.assertEqual(response.status, 200)
        self.session_server.on_request.assert_awaited_once()
        self.session_server.on_response.assert_awaited_once()

    async def test_successful_training_stream_sends_done_after_trace(self):
        self.upstream_content_type = "text/event-stream"
        self.upstream_body = self._openai_stream()

        for prefix in ("", "/sessions/trace-session"):
            with self.subTest(prefix=prefix):
                payload = self._request_payload(stream=True)
                if prefix:
                    del payload["session_id"]
                response = await self.proxy_client.post(prefix + "/v1/chat/completions", json=payload)

                self.assertEqual(response.status, 200)
                body = await response.read()
                self.assertIn(b'"content": "ok"', body)
                self.assertIn(b"data: [DONE]\n\n", body)
        self.assertEqual(self.session_server.on_response.await_count, 2)

    def test_data_cleaner_strips_prompt_token_ids_unless_requested(self):
        for fmt in (session_server_module.FMT_OPENAI, session_server_module.FMT_ANTHROPIC):
            for orig_return_token_ids in (False, True):
                cleaner = self.session_server._build_data_cleaner(
                    fmt,
                    orig_return_logprob=False,
                    orig_return_token_ids=orig_return_token_ids,
                    orig_return_routed_experts=False,
                )
                data = {"prompt_token_ids": [11, 12, 13], "choices": [{"output_ids": [71]}]}
                cleaner(data)
                self.assertEqual("prompt_token_ids" in data, orig_return_token_ids)

    def test_anthropic_cleaner_strips_only_trailing_stop_word(self):
        # 行为: Anthropic cleaner 与 OpenAI/on_response 同源，仅剥 assistant 尾部 stop_word，中段字面保留
        self.session_server.stop_word = "<|im_end|>"
        cleaner = self.session_server._build_data_cleaner(
            session_server_module.FMT_ANTHROPIC,
            orig_return_logprob=False,
            orig_return_token_ids=False,
            orig_return_routed_experts=False,
        )
        response = {
            "type": "message",
            "content": [
                {"type": "text", "text": "eos = '<|im_end|>'"},  # 中段字面: 保留
                {"type": "text", "text": "tail<|im_end|>"},  # 末尾: 剥掉
            ],
        }
        self.assertTrue(cleaner(response))
        self.assertEqual(
            response["content"],
            [{"type": "text", "text": "eos = '<|im_end|>'"}, {"type": "text", "text": "tail"}],
        )

        # 只有中段字面时不改写，也不误报 modified（旧实现会全局 replace）。
        mid_only = {"type": "message", "content": [{"type": "text", "text": "eos = '<|im_end|>'"}]}
        self.assertFalse(cleaner(mid_only))
        self.assertEqual(mid_only["content"], [{"type": "text", "text": "eos = '<|im_end|>'"}])

        delta_event = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hello<|im_end|>"}}
        self.assertTrue(cleaner(delta_event))
        self.assertEqual(delta_event["delta"]["text"], "hello")
        mid_delta = {
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "eos = '<|im_end|>'"},
        }
        self.assertFalse(cleaner(mid_delta))

        # 空 stop_word 是 no-op，不再每轮误置 modified=True。
        self.session_server.stop_word = ""
        try:
            self.assertFalse(cleaner({"type": "message", "content": [{"type": "text", "text": "x<|im_end|>"}]}))
        finally:
            self.session_server.stop_word = "<|im_end|>"

    async def test_upstream_error_json_is_returned_unchanged(self):
        self.upstream_body = b'{"object":"error","message":"upstream failed"}'

        response = await self.proxy_client.post("/v1/chat/completions", json=self._request_payload())

        self.assertEqual(response.status, 200)
        self.assertEqual(await response.read(), self.upstream_body)
        self.session_server.on_response.assert_not_awaited()

    async def test_upstream_error_stream_is_not_wrapped_again(self):
        self.upstream_content_type = "text/event-stream"
        self.upstream_body = b'data: {"error":{"type":"server_error","message":"upstream failed"}}\n\ndata: [DONE]\n\n'

        response = await self.proxy_client.post("/v1/chat/completions", json=self._request_payload(stream=True))
        body = await response.read()

        self.assertEqual(response.status, 200)
        self.assertEqual(body, self.upstream_body)
        self.assertNotIn(b"SessionServer", body)
        self.session_server.on_response.assert_not_awaited()

    async def test_non_success_json_is_forwarded_without_cleaning_or_hook(self):
        self.upstream_status = 400
        self.upstream_body = json.dumps(
            {
                "choices": [{"message": {"role": "assistant", "content": "bad<eos>"}, "output_ids": [1]}],
                "routed_experts": [[0]],
            }
        ).encode()

        response = await self.proxy_client.post("/v1/chat/completions", json=self._request_payload())

        self.assertEqual(response.status, 400)
        self.assertEqual(await response.read(), self.upstream_body)
        self.assertEqual(response.headers["X-Upstream-Header"], "preserved")
        self.session_server.on_response.assert_not_awaited()

    async def test_non_success_stream_is_forwarded_byte_for_byte(self):
        self.upstream_status = 500
        self.upstream_content_type = "text/event-stream"
        self.upstream_body = (
            b'data: {"choices":[{"delta":{"content":"bad<eos>"},"output_ids":[1]}]}\n\ndata: [DONE]\n\n'
        )

        response = await self.proxy_client.post("/v1/chat/completions", json=self._request_payload(stream=True))

        self.assertEqual(response.status, 500)
        self.assertEqual(await response.read(), self.upstream_body)
        self.session_server.on_response.assert_not_awaited()

    async def test_malformed_or_non_object_success_response_fails_closed(self):
        for body in (b"not-json", b"[]"):
            with self.subTest(body=body):
                self.upstream_status = 200
                self.upstream_content_type = "application/json"
                self.upstream_body = body
                self.session_server.on_response.reset_mock()

                response = await self.proxy_client.post("/v1/chat/completions", json=self._request_payload())
                error = await response.json()

                self.assertEqual(response.status, 500)
                self.assertEqual(error["object"], "error")
                self.session_server.on_response.assert_not_awaited()

    async def test_response_hook_failure_returns_native_error(self):
        self.session_server.on_response = AsyncMock(side_effect=RuntimeError("missing routed experts"))

        response = await self.proxy_client.post("/v1/chat/completions", json=self._request_payload())
        error = await response.json()

        self.assertEqual(response.status, 500)
        self.assertEqual(error["object"], "error")
        self.assertIn("missing routed experts", error["message"])
        self.session_server.on_response.assert_awaited_once()

    async def test_response_hook_failure_stream_sends_error_without_done(self):
        self.upstream_content_type = "text/event-stream"
        self.upstream_body = self._openai_stream()
        self.session_server.on_response = AsyncMock(side_effect=RuntimeError("trace write failed"))

        response = await self.proxy_client.post("/v1/chat/completions", json=self._request_payload(stream=True))
        body = await response.read()

        self.assertEqual(response.status, 200)
        self.assertIn(b'"object": "error"', body)
        self.assertNotIn(b"data: [DONE]", body)
        self.session_server.on_response.assert_awaited_once()

    async def test_incomplete_stream_sends_error_without_done(self):
        self.upstream_content_type = "text/event-stream"
        self.upstream_body = self._openai_stream(include_done=False)

        response = await self.proxy_client.post("/v1/chat/completions", json=self._request_payload(stream=True))
        body = await response.read()

        self.assertEqual(response.status, 200)
        self.assertIn(b'"object": "error"', body)
        self.assertNotIn(b"data: [DONE]", body)
        self.session_server.on_response.assert_not_awaited()

    async def test_disconnect_before_prepare_still_completes_trace(self):
        self.upstream_content_type = "text/event-stream"
        self.upstream_body = self._openai_stream()

        class Request:
            path = "/v1/chat/completions"
            method = "POST"
            query_string = ""
            headers = {"Content-Type": "application/json"}

            async def read(self):
                return json.dumps(TestSessionServerTraceHandling._request_payload(stream=True)).encode()

        class FakeStreamResponse:
            def __init__(self, status, headers):
                self.status = status
                self.headers = headers
                self.prepare_calls = []

            async def prepare(self, request):
                self.prepare_calls.append(request)
                raise ClientConnectionResetError("downstream closed")

            async def write_eof(self):
                pass

        fake_web = SimpleNamespace(
            StreamResponse=FakeStreamResponse,
            Response=web.Response,
            json_response=web.json_response,
        )
        with patch.object(session_server_module, "web", fake_web):
            response = await self.session_server._handle_request(Request())

        self.assertEqual(response.status, 200)
        self.assertEqual(len(response.prepare_calls), 1)
        self.session_server.on_response.assert_awaited_once()

    async def test_disconnect_midstream_still_completes_trace(self):
        self.upstream_content_type = "text/event-stream"
        self.upstream_body = self._openai_stream()

        class Request:
            path = "/v1/chat/completions"
            method = "POST"
            query_string = ""
            headers = {"Content-Type": "application/json"}

            async def read(self):
                return json.dumps(TestSessionServerTraceHandling._request_payload(stream=True)).encode()

        class FakeStreamResponse:
            def __init__(self, status, headers):
                self.status = status
                self.headers = headers
                self.prepare_calls = []
                self.write_calls = []

            async def prepare(self, request):
                self.prepare_calls.append(request)

            async def write(self, data):
                self.write_calls.append(data)
                raise ClientConnectionResetError("downstream closed")

            async def write_eof(self):
                pass

        fake_web = SimpleNamespace(
            StreamResponse=FakeStreamResponse,
            Response=web.Response,
            json_response=web.json_response,
        )
        with patch.object(session_server_module, "web", fake_web):
            response = await self.session_server._handle_request(Request())

        self.assertEqual(response.status, 200)
        self.assertEqual(len(response.prepare_calls), 1)
        self.assertEqual(len(response.write_calls), 1)
        self.session_server.on_response.assert_awaited_once()


class TestAnthropicToolTrace(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _events(parts: list[str], name: str = "Write") -> list[dict]:
        events = [
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "call_1", "name": name, "input": {}},
            }
        ]
        for index, part in enumerate(parts):
            events.append(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": part},
                    "output_ids": [index + 10],
                    "output_token_logprobs": [[-0.25, index + 10]],
                }
            )
        events.extend(
            [
                {"type": "content_block_stop", "index": 0},
                {"type": "message_delta", "delta": {"stop_reason": "max_tokens"}},
                {"type": "message_stop"},
            ]
        )
        return events

    def test_tool_arguments_and_tokens_survive_stream_aggregation(self) -> None:
        cases = [
            (['{"path": "a.py",', '"content": "unfinished'], '{"path": "a.py","content": "unfinished'),
            (['{"command": "printf \\', '"你好'], '{"command": "printf \\"你好'),
            (['{"path": "a.py",', '"content": "ok"}'], {"path": "a.py", "content": "ok"}),
            (["{}"], {}),
            ([""], {}),
        ]
        for parts, expected in cases:
            with self.subTest(parts=parts):
                events = self._events(parts)
                original = copy.deepcopy(events)
                response = SessionServer._parse_anthropic_stream(events)
                self.assertIsNotNone(response)
                self.assertEqual(response["content"][0]["input"], expected)
                self.assertNotIn("_partial_json", response["content"][0])
                self.assertEqual(response["output_ids"], list(range(10, 10 + len(parts))))
                self.assertEqual(response["output_token_logprobs"], [[-0.25, i + 10] for i in range(len(parts))])
                self.assertEqual(response["stop_reason"], "max_tokens")
                self.assertEqual(events, original)

    def test_missing_message_stop_remains_incomplete(self) -> None:
        self.assertIsNone(SessionServer._parse_anthropic_stream(self._events(['{"path": "unfinished'])[:-1]))

    def test_missing_output_ids_still_fails(self) -> None:
        events = self._events(['{"path": "unfinished'])
        for event in events:
            event.pop("output_ids", None)
        with self.assertRaisesRegex(RuntimeError, "without output_ids"):
            SessionServer._parse_anthropic_stream(events)

    @staticmethod
    def _recording_tokenizer() -> PreTrainedTokenizerFast:
        return PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
            chat_template=(
                "{% for message in messages %}{{ message['role'] }}[{{ message.get('content') or '' }}]"
                "{% for call in message.get('tool_calls', []) %}{{ call['function'] | tojson }}{% endfor %}\n"
                "{% endfor %}{% if add_generation_prompt %}assistant[{% endif %}"
            ),
        )

    def test_canonicalize_messages_copies_only_changed_arguments(self) -> None:
        # 行为: 字符串参数被解析为 dict；未变更消息原样复用，入参零修改
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{"function": {"name": "Bash", "arguments": '{"cmd": "pwd"}'}}]},
        ]
        before = copy.deepcopy(messages)
        view = canonicalize_messages_for_chat_template(messages)
        self.assertEqual(messages, before)
        self.assertIs(view[0], messages[0])
        self.assertEqual(view[1]["tool_calls"][0]["function"]["arguments"], {"cmd": "pwd"})

        # 已为 dict 的 arguments、空字符串与多模态混排空白列表保持原对象（零拷贝快路径）。
        stable = [
            {"role": "assistant", "content": ""},
            {"role": "assistant", "tool_calls": [{"function": {"name": "Bash", "arguments": {"cmd": "pwd"}}}]},
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "\n\n"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                ],
            },
        ]
        stable_before = copy.deepcopy(stable)
        stable_view = canonicalize_messages_for_chat_template(stable)
        self.assertIs(stable_view, stable)
        for view_message, original in zip(stable_view, stable):
            self.assertIs(view_message, original)
        self.assertEqual(stable, stable_before)

        # 纯空白 assistant 字符串仍归一为 ""，且不改写入参。
        whitespace = [{"role": "assistant", "content": "\n\n"}]
        normalized = canonicalize_messages_for_chat_template(whitespace)
        self.assertEqual(normalized[0]["content"], "")
        self.assertIsNot(normalized[0], whitespace[0])
        self.assertEqual(whitespace[0]["content"], "\n\n")

    async def test_anthropic_system_blocks_join_with_blank_line_across_hooks(self) -> None:
        # 行为: 多 block system 以 "\n\n" 拼接，on_request 与 on_response 渲染出同一 old_prompt
        tokenizer = self._recording_tokenizer()
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = tokenizer
        server.stop_word = ""
        server.enable_return_routed_experts = False
        server._merge_anthropic_system = False
        server.store = _fake_store()
        request = {
            "model": "test-model",
            "max_tokens": 64,
            "session_id": "system-join",
            "system": [
                {"type": "text", "text": "x-anthropic-billing-header: 1234"},
                {"type": "text", "text": "RULE A"},
                {"type": "text", "text": ""},
                {"type": "text", "text": "RULE B"},
            ],
            "messages": [{"role": "user", "content": "hi"}],
        }
        forwarded = await server.on_request(request, session_server_module.FMT_ANTHROPIC)
        expected = tokenizer.apply_chat_template(
            [{"role": "system", "content": "RULE A\n\nRULE B"}, {"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            tokenize=False,
        )
        self.assertEqual(forwarded["input_ids"], tokenizer.encode(expected, add_special_tokens=False))

        response = {
            "type": "message",
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "output_ids": [10],
            "output_token_logprobs": [[-0.1, 10]],
        }
        await server.on_response(response, session_server_module.FMT_ANTHROPIC, request)
        self.assertEqual(server.store.commit_turn.remote.await_args.args[1], expected)

    async def test_eval_and_inline_system_normalization_keeps_caller_body(self) -> None:
        # 行为: 评估直传与 inline role=="system" 块列表同样按 "\n\n" 归一，调用方 body 零修改
        server = SessionServer.__new__(SessionServer)
        server.enable_return_routed_experts = False
        system_blocks = [{"type": "text", "text": "SYS_A"}, {"type": "text", "text": "SYS_B"}]
        request = {
            "model": "test-model",
            "max_tokens": 16,
            "system": system_blocks,
            "messages": [{"role": "user", "content": "hi"}],
            "return_token_ids": False,
        }
        before = copy.deepcopy(request)
        forwarded = await server.on_request(request, session_server_module.FMT_ANTHROPIC, trace_enabled=False)
        self.assertEqual(forwarded["system"], "SYS_A\n\nSYS_B")
        self.assertEqual(request, before)

        inline_request = {
            "model": "test-model",
            "max_tokens": 16,
            "system": [{"type": "text", "text": "TOP"}],
            "messages": [
                {
                    "role": "system",
                    "content": [{"type": "text", "text": "INLINE_A"}, {"type": "text", "text": "INLINE_B"}],
                },
                {"role": "user", "content": "hi"},
            ],
        }
        messages, _ = session_server_module._anthropic_request_to_openai(inline_request, merge_inline_system=False)
        self.assertEqual(
            [message for message in messages if message["role"] == "system"],
            [
                {"role": "system", "content": "TOP"},
                {"role": "system", "content": "INLINE_A\n\nINLINE_B"},
            ],
        )
        # 转换使用浅拷贝，inline 块列表未被改写。
        self.assertEqual(
            inline_request["messages"][0]["content"],
            [{"type": "text", "text": "INLINE_A"}, {"type": "text", "text": "INLINE_B"}],
        )

    async def test_invalid_system_block_list_is_left_for_pydantic(self) -> None:
        # 行为: 非 dict 的 system 列表元素原样透传，由 Pydantic 校验拒绝（HTTP 400），不静默转空串
        server = SessionServer.__new__(SessionServer)
        server.enable_return_routed_experts = False
        server._merge_anthropic_system = False
        request = {
            "model": "test-model",
            "max_tokens": 16,
            "session_id": "bad-system",
            "system": [123],
            "messages": [{"role": "user", "content": "hi"}],
        }
        with self.assertRaises(session_server_module._BadRequestError):
            await server.on_request(request, session_server_module.FMT_ANTHROPIC)

        eval_request = {**request, "return_token_ids": False}
        forwarded = await server.on_request(eval_request, session_server_module.FMT_ANTHROPIC, trace_enabled=False)
        self.assertEqual(forwarded["system"], [123])

    async def test_multimodal_passthrough_normalizes_system(self) -> None:
        # 行为: 多模态回退直传同样把多 block system 归一为 "\n\n"，与 TITO/评估渲染一致
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Mock()
        server.stop_word = ""
        server.enable_return_routed_experts = False
        server._merge_anthropic_system = False
        server._reorders_parallel_tool_results = False
        server.multimodal_trace_image_token_id = None
        request = {
            "model": "test-model",
            "max_tokens": 16,
            "session_id": "mm-system",
            "system": [{"type": "text", "text": "SYS_A"}, {"type": "text", "text": "SYS_B"}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "read"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==",
                            },
                        },
                    ],
                }
            ],
        }
        forwarded = await server.on_request(request, session_server_module.FMT_ANTHROPIC)
        self.assertEqual(forwarded["system"], "SYS_A\n\nSYS_B")
        self.assertEqual(len(forwarded["messages"]), 1)
        self.assertIsInstance(request["system"], list)
        self.assertEqual(request["system"], [{"type": "text", "text": "SYS_A"}, {"type": "text", "text": "SYS_B"}])

    async def test_stop_word_scrub_is_assistant_trailing_only(self) -> None:
        # 行为: user/tool 内的字面 stop_word 保持不变，仅 assistant 尾部 stop_word 被剥离
        tokenizer = self._recording_tokenizer()
        trie = Trie()
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = tokenizer
        server.stop_word = "<|im_end|>"
        server.enable_return_routed_experts = False
        server.store = _trie_store(trie)
        request = {
            "model": "test-model",
            "session_id": "stop-word",
            "messages": [
                {"role": "user", "content": "user a<|im_end|>b"},
                {"role": "assistant", "content": "ok<|im_end|>"},
                {"role": "tool", "tool_call_id": "call_1", "content": "file x<|im_end|>"},
            ],
        }
        forwarded = await server.on_request(request, session_server_module.FMT_OPENAI)
        old_prompt = tokenizer.apply_chat_template(
            [
                {"role": "user", "content": "user a<|im_end|>b"},
                {"role": "assistant", "content": "ok"},
                {"role": "tool", "tool_call_id": "call_1", "content": "file x<|im_end|>"},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        self.assertEqual(forwarded["input_ids"], tokenizer.encode(old_prompt, add_special_tokens=False))

        response = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "reply<|im_end|>"},
                    "finish_reason": "stop",
                    "output_ids": [20],
                    "output_token_logprobs": [[-0.1, 20]],
                }
            ]
        }
        await server.on_response(response, session_server_module.FMT_OPENAI, request)
        commit = server.store.commit_turn.remote.await_args
        self.assertEqual(commit.args[1], old_prompt)
        # 若按旧实现 replace 全部消息，尾部会残留 stop_word 或 user/tool 字面被清空。
        self.assertEqual(commit.args[3], "reply]")

    async def test_whitespace_only_assistant_block_replay_hits_full_prefix(self) -> None:
        # 行为: 首轮 assistant 白空格 text block 规范化后，次轮回放省略该 block 仍 100% 命中前缀
        tokenizer = self._recording_tokenizer()
        trie = Trie()
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = tokenizer
        server.stop_word = ""
        server.enable_return_routed_experts = False
        server.store = _trie_store(trie)
        req1 = {
            "model": "test-model",
            "max_tokens": 64,
            "session_id": "ws-replay",
            "messages": [{"role": "user", "content": "go"}],
        }
        prepared1 = []
        await server.on_request(req1, session_server_module.FMT_ANTHROPIC, prepared_out=prepared1)
        resp1 = {
            "type": "message",
            "content": [
                {"type": "thinking", "thinking": "plan", "signature": "sig"},
                {"type": "text", "text": "\n\n"},
                {"type": "tool_use", "id": "call_1", "name": "Bash", "input": {"command": "pwd"}},
            ],
            "stop_reason": "tool_use",
            "output_ids": [10, 11],
            "output_token_logprobs": [[-0.1, 10], [-0.2, 11]],
        }
        await server.on_response(resp1, session_server_module.FMT_ANTHROPIC, req1)

        turn1_prompt = prepared1[0].old_prompt
        turn1_keys = set(trie.keys()) - {turn1_prompt}
        self.assertEqual(len(turn1_keys), 1)
        turn1_response_key = turn1_keys.pop()
        self.assertTrue(turn1_response_key.startswith(turn1_prompt))
        # 白空格 block 被规范化成 ""，而不是渲染出 "\n\n"
        self.assertIn("assistant[]", turn1_response_key)
        self.assertNotIn("assistant[\n\n]", turn1_response_key)

        # 次轮 Claude Code 回放省略该白空格 text block，只保留 thinking + tool_use。
        req2 = {
            "model": "test-model",
            "max_tokens": 64,
            "session_id": "ws-replay",
            "messages": [
                {"role": "user", "content": "go"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "plan", "signature": "sig"},
                        {"type": "tool_use", "id": "call_1", "name": "Bash", "input": {"command": "pwd"}},
                    ],
                },
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}]},
            ],
        }
        prepared2 = []
        await server.on_request(req2, session_server_module.FMT_ANTHROPIC, prepared_out=prepared2)
        prepared = prepared2[0]
        # 整个历史前缀 100% 命中；delta 只覆盖新增的 tool_result 与本轮生成提示。
        self.assertEqual(prepared.matched_len, len(turn1_response_key))
        self.assertEqual(prepared.delta_text, prepared.old_prompt[len(turn1_response_key) :])
        # delta 只包含新增的 tool_result 与本轮生成提示，历史文本没有重新 tokenize。
        self.assertEqual(prepared.delta_text, "tool[ok]assistant[")

    async def test_prepared_single_assistant_conversion_matches_full_history(self) -> None:
        # 行为: prepared 快路径只转换新增 assistant,写出的 turn 与整段历史转换逐字段一致;
        #       覆盖空回复、空文本块、多 text block、thinking + 多 tool_use 与 merge_inline_system 切换
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
            chat_template=(
                "{% for message in messages %}{{ message['role'] }}:{{ message.get('content') or '' }}"
                "{% for call in message.get('tool_calls', []) %}{{ call['function'] | tojson }}{% endfor %}"
                "<eos>{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
            ),
        )
        request = {
            "model": "test-model",
            "max_tokens": 8192,
            "session_id": "single-assistant",
            "system": [{"type": "text", "text": "RULE "}],
            "messages": [
                {"role": "user", "content": "Run the tool"},
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": "call_0", "name": "Bash", "input": {"cmd": "pwd"}}],
                },
                {"role": "system", "content": [{"type": "text", "text": "LATE "}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_0", "content": "ok"}]},
            ],
        }
        thinking = {"type": "thinking", "thinking": "plan", "signature": "sig"}
        cases = [
            ("empty-content", [], "end_turn", []),
            ("empty-text", [{"type": "text", "text": ""}], "end_turn", []),
            (
                "multi-text",
                [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}],
                "end_turn",
                [10, 11],
            ),
            (
                "thinking-tools",
                [
                    thinking,
                    {"type": "text", "text": "running"},
                    {"type": "tool_use", "id": "call_1", "name": "Bash", "input": {"command": "pwd"}},
                    {"type": "tool_use", "id": "call_2", "name": "Read", "input": {"path": "a.py"}},
                ],
                "tool_use",
                [10, 11, 12],
            ),
        ]

        async def run(content, stop_reason, output_ids, prepared_path: bool, merge_inline_system: bool):
            server = SessionServer.__new__(SessionServer)
            server.tokenizer = tokenizer
            server.stop_word = "<eos>"
            server.enable_return_routed_experts = False
            server._merge_anthropic_system = merge_inline_system
            server.store = _fake_store()
            response = {
                "type": "message",
                "content": content,
                "stop_reason": stop_reason,
                "output_ids": output_ids,
                "output_token_logprobs": [[-0.1, token] for token in output_ids],
            }
            prepared = None
            if prepared_path:
                prepared_box = []
                await server.on_request(request, session_server_module.FMT_ANTHROPIC, prepared_out=prepared_box)
                prepared = prepared_box[0]
            await server.on_response(
                response,
                session_server_module.FMT_ANTHROPIC,
                request,
                lease=SimpleNamespace(request_id="r1", model_step=0),
                prepared=prepared,
            )
            commit = server.store.commit_turn.remote.await_args
            return commit.args[2], commit.args[4]

        for case_name, content, stop_reason, output_ids in cases:
            for merge_inline_system in (False, True):
                with self.subTest(case=case_name, merge_inline_system=merge_inline_system):
                    direct_delta, direct_response = await run(
                        content, stop_reason, output_ids, False, merge_inline_system
                    )
                    prepared_delta, prepared_response = await run(
                        content, stop_reason, output_ids, True, merge_inline_system
                    )
                    # 终止元数据只挂在 response 段；lease 路径必须真正写入 messages（防 None==None 盲区）。
                    self.assertIsNotNone(direct_response.messages)
                    self.assertEqual(direct_response.messages, prepared_response.messages)
                    for direct, prepared in (
                        (direct_delta, prepared_delta),
                        (direct_response, prepared_response),
                    ):
                        self.assertEqual(direct.text, prepared.text)
                        self.assertEqual(direct.token_ids, prepared.token_ids)
                        self.assertEqual(direct.labels, prepared.labels)
                        self.assertEqual(direct.logprobs, prepared.logprobs)

    async def test_truncated_tool_trace_matches_recorded_message(self) -> None:
        # Exercise the real HF renderer without downloading a model or starting Ray.
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
            chat_template=(
                "{% for message in messages %}{{ message['role'] }}:{{ message.get('content') or '' }}"
                "{% for call in message.get('tool_calls', []) %}{{ call['function'] | tojson }}{% endfor %}"
                "<eos>{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
            ),
        )
        request = {
            "model": "test-model",
            "max_tokens": 8192,
            "session_id": "truncated-tool",
            "messages": [{"role": "user", "content": "Run the tool"}],
        }
        for name, parts in (
            ("Write", ['{"path": "a.py",', '"content": "unfinished']),
            ("Bash", ['{"command": "printf \\', '"你好']),
        ):
            with self.subTest(name=name):
                trie = Trie()
                server = SessionServer.__new__(SessionServer)
                server.tokenizer = tokenizer
                server.stop_word = "<eos>"
                server.enable_return_routed_experts = False
                server.store = _trie_store(trie)
                response = SessionServer._parse_anthropic_stream(self._events(parts, name))
                await server.on_response(response, session_server_module.FMT_ANTHROPIC, request)

                # The agent transcript keeps invalid arguments as the original string,
                # independently of SessionServer's Anthropic -> OpenAI conversion.
                recorded_messages = [
                    *request["messages"],
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": name, "arguments": "".join(parts)},
                            }
                        ],
                    },
                ]
                original = copy.deepcopy(recorded_messages)
                lookup_key = tokenizer.apply_chat_template(
                    canonicalize_messages_for_chat_template(recorded_messages),
                    add_generation_prompt=False,
                    tokenize=False,
                ).rstrip()
                matched, nodes = trie.search(lookup_key, filter_none=True)
                self.assertEqual(matched, lookup_key)
                segment = nodes[-1].value
                self.assertEqual(segment.token_ids, [10, 11])
                self.assertEqual(segment.labels, [10, 11])
                self.assertEqual(segment.logprobs, [-0.25, -0.25])
                self.assertEqual(recorded_messages, original)

                # Matching must not collapse a genuinely different malformed call.
                recorded_messages[-1]["tool_calls"][0]["function"]["arguments"] += "different"
                different_key = tokenizer.apply_chat_template(
                    canonicalize_messages_for_chat_template(recorded_messages),
                    add_generation_prompt=False,
                    tokenize=False,
                ).rstrip()
                self.assertNotEqual(trie.search(different_key, filter_none=True)[0], different_key)


class TestAnthropicOutputConfigEffort(unittest.IsolatedAsyncioTestCase):
    """Anthropic output_config.effort 在 TITO 模板边界生效，且不进入上游 wire body。"""

    @staticmethod
    def _server() -> tuple[SessionServer, Trie]:
        backend = Tokenizer(WordLevel({"[UNK]": 0, "effort": 1, "low": 2, "max": 3}, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        trie = Trie()
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            chat_template=(
                "{% if reasoning_effort is defined %}effort {{ reasoning_effort }} {% endif %}"
                "{% for message in messages %}{{ message['role'] }} {{ message.get('content') or '' }} "
                "{% endfor %}{% if add_generation_prompt %}assistant{% endif %}"
            ),
        )
        server.stop_word = ""
        server.enable_return_routed_experts = False
        server.store = _trie_store(trie)
        return server, trie

    async def test_effort_reaches_request_and_response_templates_and_leaves_the_wire_body(self):
        # on_request 按 effort 渲染 prompt 并移除 output_config；on_response 用同一份 effort 保住生成前缀。
        server, trie = self._server()
        request = {
            "model": "test-model",
            "max_tokens": 16,
            "session_id": "effort-trace",
            "messages": [{"role": "user", "content": "hi"}],
            "output_config": {"effort": "low"},
        }
        forwarded = await server.on_request(request, session_server_module.FMT_ANTHROPIC)
        self.assertNotIn("output_config", forwarded)
        expected = server.tokenizer.apply_chat_template(
            [{"role": "user", "content": "hi"}],
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort="low",
        )
        self.assertEqual(forwarded["input_ids"], server.tokenizer.encode(expected, add_special_tokens=False))

        response = {
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "output_ids": [10, 11],
            "output_token_logprobs": [[-0.25, 10], [-0.5, 11]],
        }
        await server.on_response(response, session_server_module.FMT_ANTHROPIC, request)
        self.assertEqual(trie.search(expected.rstrip(), filter_none=True)[0], expected.rstrip())

    def test_render_options_only_add_present_non_empty_effort(self):
        # 只有 output_config.effort 是非空字符串才映射 reasoning_effort；空值与其他格式保持原语义。
        self.assertEqual(session_server_module.resolve_render_options({}, session_server_module.FMT_ANTHROPIC), {})
        self.assertEqual(
            session_server_module.resolve_render_options(
                {"thinking": {"type": "disabled"}, "output_config": {"effort": "max"}},
                session_server_module.FMT_ANTHROPIC,
            ),
            {"enable_thinking": False},
        )
        self.assertEqual(
            session_server_module.resolve_render_options(
                {"thinking": {"type": "enabled"}, "output_config": {"effort": "max"}},
                session_server_module.FMT_ANTHROPIC,
            ),
            {"enable_thinking": True, "reasoning_effort": "max"},
        )
        for output_config in ({"effort": ""}, {"effort": None}, "max"):
            with self.subTest(output_config=output_config):
                self.assertEqual(
                    session_server_module.resolve_render_options(
                        {"output_config": output_config}, session_server_module.FMT_ANTHROPIC
                    ),
                    {},
                )
        self.assertEqual(
            session_server_module.resolve_render_options(
                {"chat_template_kwargs": {"reasoning_effort": "low"}}, session_server_module.FMT_OPENAI
            ),
            {"reasoning_effort": "low"},
        )


class TestPreparedPromptReuse(unittest.IsolatedAsyncioTestCase):
    """门控快路径复用 on_request 的渲染与前缀元数据。"""

    async def test_prepared_path_skips_second_render_and_lookup(self):
        # 行为: 门控快路径复用 on_request 的 old_prompt/前缀元数据，不再渲染历史也不再查库
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.side_effect = lambda *args, **kwargs: (
            "prompt" if kwargs["add_generation_prompt"] else "promptreply<eos>"
        )
        server.tokenizer.encode.return_value = [7, 8]
        server.stop_word = "<eos>"
        server.enable_return_routed_experts = False
        server.store = _fake_store()
        server.store.search_prefix_meta.remote = AsyncMock(
            side_effect=AssertionError("gate fast path must not re-query the store")
        )
        request = {"model": "test-model", "session_id": "prepared", "messages": [{"role": "user", "content": "hi"}]}
        prepared_box = []
        await server.on_request(request, session_server_module.FMT_OPENAI, prepared_out=prepared_box)
        self.assertEqual(len(prepared_box), 1)

        response = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "reply<eos>"},
                    "finish_reason": "stop",
                    "output_ids": [9],
                    "output_token_logprobs": [[-0.1, 9]],
                }
            ]
        }
        await server.on_response(
            response,
            session_server_module.FMT_OPENAI,
            request,
            lease=SimpleNamespace(request_id="request-1", model_step=0),
            prepared=prepared_box[0],
        )

        # on_request 渲染一次 old_prompt，on_response 只渲染 new_prompt。
        self.assertEqual(server.tokenizer.apply_chat_template.call_count, 2)
        commit = server.store.commit_turn.remote.await_args
        self.assertEqual(commit.kwargs["expected_matched_len"], 0)
        self.assertEqual(commit.kwargs["expected_prefix_len"], 0)
        self.assertFalse(commit.kwargs["require_complete_experts"])
        self.assertEqual(commit.args[2].token_ids, [7, 8])
        self.assertEqual(commit.args[4].token_ids, [9])


class TestIncrementalSessionRoutedExperts(unittest.IsolatedAsyncioTestCase):
    async def test_incremental_trace_nodes_equal_full_transport(self):
        import numpy as np

        async def run(incremental, leased):
            server = SessionServer.__new__(SessionServer)
            server.enable_return_routed_experts = True
            server.supports_routed_experts_start_len = incremental
            server.stop_word = "<eos>"
            server.tokenizer = Mock()
            server.tokenizer.apply_chat_template.side_effect = lambda *args, **kw: (
                "prefixdelta" if kw["add_generation_prompt"] else "prefixdeltaresponse<eos>"
            )
            server.tokenizer.encode.return_value = [14, 15]
            committed = []

            async def commit_turn(_session_id, _old_prompt, delta_segment, _suffix, response_segment, **_guards):
                committed.extend(segment for segment in (delta_segment, response_segment) if segment is not None)

            server.store = _fake_store(prefix="prefix", token_ids=[11, 12, 13], all_have_experts=True)
            server.store.commit_turn = SimpleNamespace(remote=AsyncMock(side_effect=commit_turn))
            request = {
                "session_id": "session",
                "messages": [{"role": "user", "content": "hello"}],
                "routed_experts_start_len": 999,
            }  # Ignore arbitrary client crops.
            payload = await server.on_request(request, session_server_module.FMT_OPENAI)
            start = payload.get("routed_experts_start_len", 0)
            self.assertEqual(start, 2 if incremental else 0)
            full = np.arange(24, dtype=np.uint16).reshape(6, 2, 2)
            server._decode_routed_experts = AsyncMock(return_value=full[start:])
            response = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "response"},
                        "finish_reason": "stop",
                        "output_ids": [16, 17],
                        "output_token_logprobs": [[-0.1, 16], [-0.2, 17]],
                        "routed_experts": "new-ref",
                    }
                ]
            }
            with patch.object(session_server_module.ray, "put", side_effect=lambda x: x):
                await server.on_response(
                    response,
                    session_server_module.FMT_OPENAI,
                    request,
                    routed_experts_start_len=start,
                    lease=SimpleNamespace(request_id="request-1", model_step=3) if leased else None,
                )
            return committed

        for leased in (False, True):
            with self.subTest(leased=leased):
                legacy, incremental = await run(False, leased), await run(True, leased)
                self.assertEqual(len(incremental), 2)
                for left, right in zip(legacy, incremental):
                    self.assertEqual(left.token_ids, right.token_ids)
                    np.testing.assert_array_equal(left.expert_key, right.expert_key)
                    self.assertEqual(right.request_id, "request-1" if leased else None)
                    self.assertEqual(right.model_step, 3 if leased else None)
                    self.assertEqual(right.routed_experts_shared, leased)

    async def test_crop_requires_complete_trace_and_verified_backend(self):
        for capability, expert in [(False, "ref"), (True, None)]:
            server = SessionServer.__new__(SessionServer)
            server.enable_return_routed_experts = True
            server.supports_routed_experts_start_len = capability
            server.stop_word = "<eos>"
            server.tokenizer = Mock()
            server.tokenizer.apply_chat_template.return_value = "prefixdelta"
            server.tokenizer.encode.return_value = [14]
            server.store = _fake_store(prefix="prefix", token_ids=[11, 12, 13], all_have_experts=expert is not None)
            payload = await server.on_request({"session_id": "s", "messages": []}, session_server_module.FMT_OPENAI)
            self.assertNotIn("routed_experts_start_len", payload)

    async def test_replay_with_complete_experts_sets_incremental_r3_offset(self):
        # 行为: 回放已提交的完整 MoE 前缀时 routed_experts_start_len = prefix_len - 1 > 0
        server = SessionServer.__new__(SessionServer)
        server.enable_return_routed_experts = True
        server.supports_routed_experts_start_len = True
        server.stop_word = ""
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.return_value = "prompt-old-"
        server.tokenizer.encode.return_value = [7]
        server.store = _fake_store(prefix="prompt-old-", token_ids=list(range(11)), all_have_experts=True)
        payload = await server.on_request(
            {"session_id": "replay-r3", "messages": []}, session_server_module.FMT_OPENAI
        )
        self.assertEqual(payload["routed_experts_start_len"], routed_expert_row_count(11))
        self.assertGreater(payload["routed_experts_start_len"], 0)


class TestEvaluateOffsetHandling(unittest.IsolatedAsyncioTestCase):
    async def test_evaluation_strips_client_crop_without_mutating_request(self):
        server = SessionServer.__new__(SessionServer)
        server.enable_return_routed_experts = False
        request = {
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}],
            "return_token_ids": False,
            "routed_experts_start_len": 123,
        }
        forwarded = await server.on_request(request, session_server_module.FMT_OPENAI, trace_enabled=False)
        self.assertNotIn("routed_experts_start_len", forwarded)
        self.assertEqual(request["routed_experts_start_len"], 123)
        self.assertFalse(forwarded["return_token_ids"])


if __name__ == "__main__":
    unittest.main()
