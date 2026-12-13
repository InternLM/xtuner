import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import ClientConnectionResetError, web
from aiohttp.test_utils import TestClient, TestServer
from tokenizers import Regex, Tokenizer, pre_tokenizers
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split

from transformers import PreTrainedTokenizerFast
from xtuner.v1.rl.rollout import session_server as session_server_module
from xtuner.v1.rl.rollout.chat_template import canonicalize_messages_for_chat_template
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.trace_store import Trie


class TestSessionServerTraceHandling(unittest.IsolatedAsyncioTestCase):
    async def test_raw_anthropic_tokens_keep_output_tool_schema(self):
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.return_value = "rendered tool prompt"
        server.tokenizer.encode.return_value = [11, 12, 13]
        server.stop_word = "<eos>"
        server.enable_return_routed_experts = True
        server.store = SimpleNamespace(search=SimpleNamespace(remote=AsyncMock(return_value=("", []))))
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
            server.store = SimpleNamespace(search=SimpleNamespace(remote=AsyncMock(return_value=("", []))))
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
                server.store = SimpleNamespace(
                    search=SimpleNamespace(
                        remote=AsyncMock(side_effect=lambda session_id, key, **kwargs: trie.search(key, **kwargs))
                    ),
                    insert=SimpleNamespace(
                        remote=AsyncMock(side_effect=lambda session_id, key, value: trie.insert(key, value))
                    ),
                )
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
    def _server() -> SessionServer:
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
        server.store = SimpleNamespace(
            search=SimpleNamespace(
                remote=AsyncMock(side_effect=lambda session_id, key, **kwargs: trie.search(key, **kwargs))
            ),
            insert=SimpleNamespace(
                remote=AsyncMock(side_effect=lambda session_id, key, value: trie.insert(key, value))
            ),
        )
        return server

    async def test_effort_reaches_request_and_response_templates_and_leaves_the_wire_body(self):
        # on_request 按 effort 渲染 prompt 并移除 output_config；on_response 用同一份 effort 保住生成前缀。
        server = self._server()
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
        _, nodes = await server.store.search.remote("effort-trace", expected.rstrip())
        self.assertTrue(nodes)

    def test_render_options_only_add_present_non_empty_effort(self):
        # 只有 output_config.effort 是非空字符串才映射 reasoning_effort；空值与其他格式保持原语义。
        self.assertEqual(session_server_module.resolve_render_options({}, session_server_module.FMT_ANTHROPIC), {})
        self.assertEqual(
            session_server_module.resolve_render_options(
                {"thinking": {"type": "disabled"}, "output_config": {"effort": "max"}},
                session_server_module.FMT_ANTHROPIC,
            ),
            {"enable_thinking": False, "reasoning_effort": "max"},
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
class TestIncrementalSessionRoutedExperts(unittest.IsolatedAsyncioTestCase):
    async def test_incremental_trace_nodes_equal_full_transport(self):
        import numpy as np

        from xtuner.v1.rl.rollout.trace_store import TokenizedSegment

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
            node = SimpleNamespace(value=TokenizedSegment(text="prefix", token_ids=[11, 12, 13], expert_key="old-ref"))
            inserted = []

            async def insert(*args, **kwargs):
                inserted.append(kwargs["value"])

            server.store = SimpleNamespace(
                search=SimpleNamespace(remote=AsyncMock(return_value=("prefix", [node]))),
                insert=SimpleNamespace(remote=insert),
            )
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
            return inserted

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
        from xtuner.v1.rl.rollout.trace_store import TokenizedSegment

        for capability, expert in [(False, "ref"), (True, None)]:
            server = SessionServer.__new__(SessionServer)
            server.enable_return_routed_experts = True
            server.supports_routed_experts_start_len = capability
            server.stop_word = "<eos>"
            server.tokenizer = Mock()
            server.tokenizer.apply_chat_template.return_value = "prefixdelta"
            server.tokenizer.encode.return_value = [14]
            node = SimpleNamespace(value=TokenizedSegment(text="prefix", token_ids=[11, 12, 13], expert_key=expert))
            server.store = SimpleNamespace(search=SimpleNamespace(remote=AsyncMock(return_value=("prefix", [node]))))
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


class TestNullContentTraceMatching(unittest.IsolatedAsyncioTestCase):
    async def test_null_assistant_content_matches_omitted_content_in_glm_style_template(self) -> None:
        # Reproduce GLM-5's visible_text(content) fallback where Python None renders as literal "None"
        # while an omitted "content" key (e.g. from lagent's proxy export) renders as "".
        tokenizer_obj = Tokenizer(
            WordLevel(
                {"[UNK]": 0, "None": 1, "<|user|>": 2, "continue": 3, "<|assistant|>": 4},
                unk_token="[UNK]",
            )
        )
        tokenizer_obj.pre_tokenizer = Split(Regex(r"<\|[^|]+\|>|None|\w+"), behavior="isolated")
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer_obj,
            chat_template=(
                "{%- macro visible_text(content) -%}"
                "{%- if content is string -%}{{- content -}}"
                "{%- else -%}{{- content }}{%- endif -%}"
                "{%- endmacro -%}"
                "{%- for m in messages -%}"
                "<|{{ m.role }}|>"
                "{%- if m.role == 'assistant' -%}"
                "{%- set content = visible_text(m.content) -%}"
                "{%- if m.reasoning_content is string -%}<think>{{ m.reasoning_content }}</think>{%- endif -%}"
                "{%- if content.strip() -%}{{ content.strip() }}{%- endif -%}"
                "{%- if m.tool_calls -%}"
                "{%- for tc in m.tool_calls -%}<tool_call>{{ tc.function.name }}:{{ tc.function.arguments | tojson }}</tool_call>{%- endfor -%}"
                "{%- endif -%}"
                "{%- else -%}{{ visible_text(m.content) }}{%- endif -%}"
                "{%- endfor -%}"
                "{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}"
            ),
        )
        none_token_id = tokenizer.convert_tokens_to_ids("None")
        self.assertEqual(none_token_id, 1)
        expected_delta_ids = tokenizer.encode("<|user|>continue<|assistant|>", add_special_tokens=False)
        self.assertEqual(expected_delta_ids, [2, 3, 4])
        delta_len = len(expected_delta_ids)

        cases = [
            (
                "thinking_truncated_at_max_tokens",
                {"role": "assistant", "content": None, "reasoning_content": "still thinking..."},
                {"role": "assistant", "reasoning_content": "still thinking..."},
                "length",
            ),
            (
                "pure_tool_call_with_null_content",
                {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "run pwd",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "Bash", "arguments": '{"cmd": "pwd"}'},
                        }
                    ],
                },
                {
                    "role": "assistant",
                    "reasoning_content": "run pwd",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "Bash", "arguments": '{"cmd": "pwd"}'},
                        }
                    ],
                },
                "tool_calls",
            ),
        ]
        for case_name, backend_msg, exported_msg, finish_reason in cases:
            with self.subTest(case=case_name):
                trie = Trie()
                server = SessionServer.__new__(SessionServer)
                server.tokenizer = tokenizer
                server.stop_word = "<eos>"
                server.enable_return_routed_experts = False
                server.store = SimpleNamespace(
                    search=SimpleNamespace(
                        remote=AsyncMock(side_effect=lambda session_id, key, **kwargs: trie.search(key, **kwargs))
                    ),
                    insert=SimpleNamespace(
                        remote=AsyncMock(side_effect=lambda session_id, key, value: trie.insert(key, value))
                    ),
                )
                user_msg = {"role": "user", "content": "Solve the task"}
                request = {"model": "glm-5", "session_id": f"session-{case_name}", "messages": [user_msg]}
                response = {
                    "choices": [
                        {
                            "message": copy.deepcopy(backend_msg),
                            "finish_reason": finish_reason,
                            "output_ids": [10, 11],
                            "output_token_logprobs": [[-0.1, 10], [-0.2, 11]],
                        }
                    ]
                }
                original_response = copy.deepcopy(response)
                await server.on_response(response, session_server_module.FMT_OPENAI, request)

                # Never mutate the backend response returned to the agent/client.
                self.assertEqual(response, original_response)
                stored_keys = trie.keys()
                self.assertTrue(stored_keys)
                for key in stored_keys:
                    self.assertNotIn("None", key)

                recorded_messages = [user_msg, copy.deepcopy(exported_msg)]
                original_recorded = copy.deepcopy(recorded_messages)
                canonical = canonicalize_messages_for_chat_template(recorded_messages)
                self.assertIs(canonical[0], user_msg)
                lookup_key = tokenizer.apply_chat_template(
                    canonical,
                    add_generation_prompt=False,
                    tokenize=False,
                ).rstrip()
                self.assertNotIn("None", lookup_key)
                self.assertEqual(recorded_messages, original_recorded)

                matched, nodes = trie.search(lookup_key, filter_none=True)
                self.assertEqual(matched, lookup_key)
                self.assertEqual(nodes[-1].value.token_ids, [10, 11])
                self.assertEqual(nodes[-1].value.labels, [10, 11])
                self.assertEqual(nodes[-1].value.logprobs, [-0.1, -0.2])

                # Follow-up turns echoing content=None, omitted content, or content="" must all
                # reuse the prefix without mutating the request or injecting "None".
                replay_variants = [
                    ("content_none", copy.deepcopy(backend_msg)),
                    ("content_omitted", copy.deepcopy(exported_msg)),
                    ("content_empty", {**copy.deepcopy(exported_msg), "content": ""}),
                ]
                for variant_name, replay_msg in replay_variants:
                    with self.subTest(case=case_name, replay=variant_name):
                        followup_req = {
                            "model": "glm-5",
                            "session_id": f"session-{case_name}",
                            "messages": [user_msg, replay_msg, {"role": "user", "content": "continue"}],
                        }
                        original_followup = copy.deepcopy(followup_req)
                        forwarded = await server.on_request(followup_req, session_server_module.FMT_OPENAI)
                        self.assertEqual(followup_req, original_followup)
                        self.assertNotIn(none_token_id, forwarded["input_ids"])
                        self.assertEqual(forwarded["input_ids"][-delta_len:], expected_delta_ids)
                        self.assertEqual(forwarded["input_ids"][-delta_len - 2 : -delta_len], [10, 11])


if __name__ == "__main__":
    unittest.main()
