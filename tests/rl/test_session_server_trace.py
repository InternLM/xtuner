import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import ClientConnectionResetError, web
from aiohttp.test_utils import TestClient, TestServer
from tokenizers import Regex, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Split

from transformers import PreTrainedTokenizerFast
from xtuner.v1.rl.rollout import session_server as session_server_module
from xtuner.v1.rl.rollout.chat_template import canonicalize_messages_for_chat_template
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore, TextPrefix, TokenizedSegment


class _LocalStoreProxy:
    """In-process async ``.remote`` adapter over a Ray-stripped RolloutTraceStore."""

    def __init__(self, impl):
        self._impl = impl

    def __getattr__(self, name: str):
        fn = getattr(self._impl, name)

        async def _remote(*args, **kwargs):
            return fn(*args, **kwargs)

        return SimpleNamespace(remote=_remote)


def _local_store():
    """Reuse the real RolloutTraceStore implementation without a Ray actor."""
    return RolloutTraceStore.__ray_metadata__.modified_class()


def _record_commits(store_impl):
    """Record commit_turn calls while still executing its real guards/writes."""
    calls = []
    original = store_impl.commit_turn

    def record(*args, **kwargs):
        calls.append((args, kwargs))
        return original(*args, **kwargs)

    store_impl.commit_turn = record
    return calls


class TestSessionServerTraceHandling(unittest.IsolatedAsyncioTestCase):
    async def test_raw_anthropic_tokens_keep_output_tool_schema(self):
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.return_value = "rendered tool prompt"
        server.tokenizer.encode.return_value = [11, 12, 13]
        server.stop_word = "<eos>"
        server.enable_return_routed_experts = True
        server.store = _LocalStoreProxy(_local_store())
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
            server.store = _LocalStoreProxy(_local_store())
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
                store_impl = _local_store()
                server = SessionServer.__new__(SessionServer)
                server.tokenizer = tokenizer
                server.stop_word = "<eos>"
                server.enable_return_routed_experts = False
                server.store = _LocalStoreProxy(store_impl)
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
                session_id = request["session_id"]
                matched, nodes = store_impl.search(session_id, lookup_key, filter_none=True)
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
                self.assertNotEqual(store_impl.search(session_id, different_key, filter_none=True)[0], different_key)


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
            store_impl = _local_store()
            store_impl.insert(
                "session", "prefix", TokenizedSegment(text="prefix", token_ids=[11, 12, 13], expert_key="old-ref")
            )
            server.store = _LocalStoreProxy(store_impl)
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
            matched, nodes = store_impl.search("session", "prefixdeltaresponse<eos>", filter_none=True)
            self.assertEqual(matched, "prefixdeltaresponse<eos>")
            return [node.value for node in nodes[1:]]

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
            store_impl = _local_store()
            store_impl.insert(
                "s", "prefix", TokenizedSegment(text="prefix", token_ids=[11, 12, 13], expert_key=expert)
            )
            server.store = _LocalStoreProxy(store_impl)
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
                store_impl = _local_store()
                server = SessionServer.__new__(SessionServer)
                server.tokenizer = tokenizer
                server.stop_word = "<eos>"
                server.enable_return_routed_experts = False
                server.store = _LocalStoreProxy(store_impl)
                user_msg = {"role": "user", "content": "Solve the task"}
                session_id = f"session-{case_name}"
                request = {"model": "glm-5", "session_id": session_id, "messages": [user_msg]}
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
                stored_keys = store_impl.keys(session_id)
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

                matched, nodes = store_impl.search(session_id, lookup_key, filter_none=True)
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
                            "session_id": session_id,
                            "messages": [user_msg, replay_msg, {"role": "user", "content": "continue"}],
                        }
                        original_followup = copy.deepcopy(followup_req)
                        forwarded = await server.on_request(followup_req, session_server_module.FMT_OPENAI)
                        self.assertEqual(followup_req, original_followup)
                        self.assertNotIn(none_token_id, forwarded["input_ids"])
                        self.assertEqual(forwarded["input_ids"][-delta_len:], expected_delta_ids)
                        self.assertEqual(forwarded["input_ids"][-delta_len - 2 : -delta_len], [10, 11])


class TestPreparedPromptReuse(unittest.IsolatedAsyncioTestCase):
    """#2427 prepared 快路径复用 on_request 的渲染与前缀事实。"""

    async def test_on_request_never_mutates_caller_messages(self):
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.return_value = "rendered prompt"
        server.tokenizer.encode.return_value = [11]
        server.stop_word = "<eos>"
        server.enable_return_routed_experts = False
        server.store = _LocalStoreProxy(_local_store())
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

    async def test_prepared_path_skips_second_render_and_lookup(self):
        store_impl = _local_store()
        search_modes = []
        real_search_text = store_impl.search_text

        def record_search(session_id, text, mode):
            search_modes.append(mode)
            return real_search_text(session_id, text, mode)

        store_impl.search_text = record_search
        committed = _record_commits(store_impl)
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.side_effect = lambda *args, **kwargs: (
            "prompt" if kwargs["add_generation_prompt"] else "promptreply<eos>"
        )
        server.tokenizer.encode.return_value = [7, 8]
        server.stop_word = "<eos>"
        server.enable_return_routed_experts = False
        server._reorders_parallel_tool_results = False
        server.store = _LocalStoreProxy(store_impl)
        request = {"model": "test-model", "session_id": "prepared", "messages": [{"role": "user", "content": "hi"}]}
        request_state: dict = {}
        await server.on_request(request, session_server_module.FMT_OPENAI, request_state=request_state)
        prepared = request_state["prepared"]
        self.assertEqual(search_modes, ["prepare"])
        self.assertEqual(prepared.prefix.token_ids_bytes, b"")
        # The gated on_response fast path must not re-query the store; only
        # on_request legitimately calls search_text.
        server.store.search_text = SimpleNamespace(
            remote=AsyncMock(side_effect=AssertionError("gate fast path must not re-query the store"))
        )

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
            prepared=prepared,
        )

        # on_request renders once; on_response only renders the new prompt.
        self.assertEqual(server.tokenizer.apply_chat_template.call_count, 2)
        self.assertEqual(len(committed), 1)
        args, kwargs = committed[0]
        self.assertEqual(kwargs["expected_matched_len"], 0)
        self.assertEqual(kwargs["expected_prefix_len"], 0)
        self.assertFalse(kwargs["require_complete_experts"])
        self.assertEqual(args[2].token_ids, [7, 8])
        self.assertEqual(args[4].token_ids, [9])
        matched, nodes = store_impl.search("prepared", "promptreply<eos>", filter_none=True)
        self.assertEqual(matched, "promptreply<eos>")
        self.assertEqual([node.value.token_ids for node in nodes], [[7, 8], [9]])

    @staticmethod
    def _multimodal_prepared_server(store_impl, session_id: str):
        store_impl.insert(
            session_id,
            "prefix",
            TokenizedSegment(text="prefix", token_ids=[11, 12, 13], expert_key="ref", multimodal_prefix_eligible=True),
        )
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.side_effect = lambda *args, **kwargs: (
            "prefixdelta" if kwargs["add_generation_prompt"] else "prefixdeltaresponse<eos>"
        )
        server.tokenizer.encode.return_value = [14, 15]
        server.stop_word = "<eos>"
        server.enable_return_routed_experts = False
        server.multimodal_trace_image_token_id = 99
        server._reorders_parallel_tool_results = False
        server.store = _LocalStoreProxy(store_impl)
        request = {
            "model": "test-model",
            "session_id": session_id,
            "messages": [{"role": "user", "content": "hi"}],
        }
        return server, request

    async def test_prepared_fast_path_freezes_multimodal_prefix_without_polluting_ids(self):
        store_impl = _local_store()
        search_modes = []
        real_search_text = store_impl.search_text

        def record_search(session_id, text, mode):
            search_modes.append(mode)
            return real_search_text(session_id, text, mode)

        store_impl.search_text = record_search
        committed = _record_commits(store_impl)
        server, request = self._multimodal_prepared_server(store_impl, "mm-prepared")
        request_state: dict = {}
        forwarded = await server.on_request(request, session_server_module.FMT_OPENAI, request_state=request_state)
        self.assertEqual(search_modes, ["prepare_mm"])
        self.assertEqual(forwarded["input_ids"], [11, 12, 13, 14, 15])
        prepared = request_state["prepared"]
        # The frozen multimodal prefix keeps pristine prefix ids and drops the
        # packed byte copy already represented by the forwarded input_ids.
        self.assertIsInstance(prepared.prefix, TextPrefix)
        self.assertEqual(prepared.prefix.token_ids_bytes, b"")
        self.assertEqual(prepared.prefix.matched_chars, len("prefix"))
        self.assertEqual(prepared.prefix.token_count, 3)
        self.assertTrue(prepared.prefix.routed)
        self.assertTrue(prepared.prefix.multimodal_eligible)
        self.assertEqual(prepared.prefix_ids, [11, 12, 13])
        self.assertEqual(prepared.delta_text, "delta")
        self.assertEqual(prepared.delta_ids, [14, 15])

        server.store.search_text = SimpleNamespace(
            remote=AsyncMock(side_effect=AssertionError("gate fast path must not re-query the store"))
        )
        response = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "response<eos>"},
                    "finish_reason": "stop",
                    "output_ids": [16, 17],
                    "output_token_logprobs": [[-0.1, 16], [-0.2, 17]],
                }
            ]
        }
        await server.on_response(
            response,
            session_server_module.FMT_OPENAI,
            request,
            lease=SimpleNamespace(request_id="request-1", model_step=0),
            forwarded_input_ids=forwarded["input_ids"],
            is_multimodal=False,
            prepared=prepared,
        )
        self.assertEqual(len(committed), 1)
        args, kwargs = committed[0]
        self.assertEqual(kwargs["expected_matched_len"], len("prefix"))
        self.assertEqual(kwargs["expected_prefix_len"], 3)
        self.assertFalse(kwargs["require_complete_experts"])
        delta_segment, response_segment = args[2], args[4]
        self.assertEqual(delta_segment.token_ids, [14, 15])
        self.assertEqual(response_segment.token_ids, [16, 17])
        self.assertTrue(delta_segment.multimodal_prefix_eligible)
        self.assertTrue(response_segment.multimodal_prefix_eligible)
        matched, nodes = store_impl.search("mm-prepared", "prefixdeltaresponse<eos>", filter_none=True)
        self.assertEqual(matched, "prefixdeltaresponse<eos>")
        self.assertEqual([node.value.token_ids for node in nodes], [[11, 12, 13], [14, 15], [16, 17]])

    async def test_prepared_fast_path_rejects_mismatched_receipt(self):
        store_impl = _local_store()
        committed = _record_commits(store_impl)
        server, request = self._multimodal_prepared_server(store_impl, "mm-mismatch")
        request_state: dict = {}
        forwarded = await server.on_request(request, session_server_module.FMT_OPENAI, request_state=request_state)
        prepared = request_state["prepared"]
        self.assertTrue(prepared.prefix.multimodal_eligible)
        mismatched_receipt = [*forwarded["input_ids"][:-1], 16]

        response = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "response<eos>"},
                    "finish_reason": "stop",
                    "output_ids": [16, 17],
                    "output_token_logprobs": [[-0.1, 16], [-0.2, 17]],
                }
            ]
        }
        await server.on_response(
            response,
            session_server_module.FMT_OPENAI,
            request,
            lease=SimpleNamespace(request_id="request-1", model_step=0),
            forwarded_input_ids=mismatched_receipt,
            is_multimodal=False,
            prepared=prepared,
        )
        self.assertEqual(len(committed), 1)
        args, _kwargs = committed[0]
        self.assertFalse(args[2].multimodal_prefix_eligible)
        self.assertFalse(args[4].multimodal_prefix_eligible)

    async def test_prepared_single_assistant_conversion_matches_full_history(self):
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
        cases = [
            ("empty-content", [], "end_turn", []),
            (
                "thinking-tools",
                [
                    {"type": "thinking", "thinking": "plan", "signature": "sig"},
                    {"type": "text", "text": "running"},
                    {"type": "tool_use", "id": "call_1", "name": "Bash", "input": {"command": "pwd"}},
                ],
                "tool_use",
                [10, 11],
            ),
        ]

        async def run(response, prepared_path: bool, merge_inline_system: bool):
            server = SessionServer.__new__(SessionServer)
            server.tokenizer = tokenizer
            server.stop_word = "<eos>"
            server.enable_return_routed_experts = False
            server._merge_anthropic_system = merge_inline_system
            store_impl = _local_store()
            committed = _record_commits(store_impl)
            server.store = _LocalStoreProxy(store_impl)
            prepared = None
            if prepared_path:
                request_state: dict = {}
                await server.on_request(request, session_server_module.FMT_ANTHROPIC, request_state=request_state)
                prepared = request_state["prepared"]
            await server.on_response(
                response,
                session_server_module.FMT_ANTHROPIC,
                request,
                lease=SimpleNamespace(request_id="r1", model_step=0),
                prepared=prepared,
            )
            self.assertEqual(len(committed), 1)
            args, _kwargs = committed[0]
            return args[2], args[4]

        for case_name, content, stop_reason, output_ids in cases:
            response = {
                "type": "message",
                "content": content,
                "stop_reason": stop_reason,
                "output_ids": output_ids,
                "output_token_logprobs": [[-0.1, token] for token in output_ids],
            }
            assistant_anthropic_msg = session_server_module._anthropic_response_to_assistant_message(response)
            has_assistant = any(
                b["type"] in ("thinking", "tool_use") or (b["type"] == "text" and b.get("text"))
                for b in assistant_anthropic_msg["content"]
            )
            for merge_inline_system in (False, True):
                with self.subTest(case=case_name, merge_inline_system=merge_inline_system):
                    if has_assistant:
                        # Independent oracle: convert the full history and new assistant once.
                        full_req = {
                            **request,
                            "messages": [*request["messages"], copy.deepcopy(assistant_anthropic_msg)],
                        }
                        full_openai, _ = session_server_module._anthropic_request_to_openai(
                            full_req, merge_inline_system=merge_inline_system
                        )
                        truth_messages, truth_assistant = full_openai[:-1], full_openai[-1]
                    else:
                        truth_messages, _ = session_server_module._anthropic_request_to_openai(
                            request, merge_inline_system=merge_inline_system
                        )
                        truth_assistant = {"role": "assistant", "content": ""}
                    expected_messages = [*truth_messages, truth_assistant]
                    direct_delta, direct_response = await run(copy.deepcopy(response), False, merge_inline_system)
                    prepared_delta, prepared_response = await run(copy.deepcopy(response), True, merge_inline_system)
                    self.assertIsNotNone(direct_response.messages)
                    self.assertEqual(direct_response.messages, expected_messages)
                    self.assertEqual(prepared_response.messages, expected_messages)
                    for direct, prepared in ((direct_delta, prepared_delta), (direct_response, prepared_response)):
                        self.assertEqual(direct.text, prepared.text)
                        self.assertEqual(direct.token_ids, prepared.token_ids)
                        self.assertEqual(direct.labels, prepared.labels)
                        self.assertEqual(direct.logprobs, prepared.logprobs)

    async def test_non_gated_on_response_rejects_stale_delta_after_prefix_grows(self):
        # Simulate prefix growing from "a" to "ab" between search_text and commit_turn.
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.side_effect = lambda *args, **kwargs: (
            "abc" if kwargs["add_generation_prompt"] else "abcX<eos>"
        )
        server.tokenizer.encode.return_value = [2, 3]
        server.stop_word = "<eos>"
        server.enable_return_routed_experts = False
        server.multimodal_trace_image_token_id = None
        server._reorders_parallel_tool_results = False

        store_impl = _local_store()
        store_impl.insert("stale", "a", TokenizedSegment(text="a", token_ids=[1]))

        async def _search_text(session_id, text, mode):
            res = store_impl.search_text(session_id, text, mode)
            # Concurrent turn advances prefix from "a" -> "ab" before commit_turn runs.
            store_impl.insert(session_id, "ab", TokenizedSegment(text="b", token_ids=[2]))
            return res

        async def _commit_turn(*args, **kwargs):
            return store_impl.commit_turn(*args, **kwargs)

        server.store = SimpleNamespace(
            search_text=SimpleNamespace(remote=AsyncMock(side_effect=_search_text)),
            commit_turn=SimpleNamespace(remote=AsyncMock(side_effect=_commit_turn)),
        )
        request = {"model": "test-model", "session_id": "stale", "messages": [{"role": "user", "content": "hi"}]}
        response = {
            "choices": [
                {
                    "message": {"role": "assistant", "content": "X<eos>"},
                    "finish_reason": "stop",
                    "output_ids": [4],
                    "output_token_logprobs": [[-0.1, 4]],
                }
            ]
        }
        with self.assertRaisesRegex(ValueError, "Trace prefix changed before commit"):
            await server.on_response(response, session_server_module.FMT_OPENAI, request)
        self.assertEqual(set(store_impl.keys("stale")), {"a", "ab"})


if __name__ == "__main__":
    unittest.main()
