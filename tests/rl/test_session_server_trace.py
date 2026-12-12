"""SessionServer 的前缀记账、COW 清洗与轻量 Store RPC 协约测试。

TestSessionServerTraceHandling —— on_request/on_response 的转发与错误处理
- test_on_request_never_mutates_caller_messages:
    stop-word 清洗与模板 canonicalize 均为 COW，调用后入参零修改。
TestAnthropicToolTrace —— Anthropic 工具调用流的解析与转换
- test_canonicalize_messages_copies_only_changed_arguments:
    字符串参数被解析为 dict，未变更消息保持原对象且入参零修改。
- test_prepared_single_assistant_conversion_matches_full_history:
    prepared 快路径只转换新增 assistant，产出的 turn 与整段历史转换逐字段一致；
    覆盖空回复、空文本块、多 text block、thinking + 多 tool_use 与 merge_inline_system 切换。
TestPreparedPromptReuse —— 门控快路径复用 on_request 的渲染与前缀元数据
- test_prepared_path_skips_second_render_and_lookup:
    快路径不再渲染历史 old_prompt、不再查 Store，commit_turn 携带写前复核守卫。
TestIncrementalSessionRoutedExperts —— 增量 R3 路由偏移与新增 RPC 的协作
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
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast
from xtuner.v1.rl.rollout import session_server as session_server_module
from xtuner.v1.rl.rollout.chat_template import canonicalize_messages_for_chat_template
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.trace_store import Trie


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
        packed = array("i", [token for node in nodes for token in node.value.token_ids])
        return len(prefix), packed.tobytes(), bool(nodes) and all(n.value.expert_key is not None for n in nodes)

    def search_prefix_meta(_session_id, text):
        prefix, nodes = trie.search(text, filter_none=True)
        return (
            len(prefix),
            sum(len(node.value.token_ids) for node in nodes),
            bool(nodes) and all(n.value.expert_key is not None for n in nodes),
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
