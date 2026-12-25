import asyncio
from contextlib import asynccontextmanager
import json
import socket
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from xtuner.v1.rl.rollout.protocol_adapter import (
    FMT_ANTHROPIC,
    FMT_OPENAI,
    detect_format,
    is_generation_endpoint,
)
from xtuner.v1.rl.rollout.request_gate import RequestGate
from xtuner.v1.rl.rollout.session_routing import enable_request_tcp_keepalive
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.turn_codec import resolve_stop_words


class TestEndpointClassification(unittest.TestCase):
    def test_only_generation_endpoints_are_classified(self):
        cases = [
            ("POST", "v1/messages"),
            ("POST", "/proxy/v1/messages?beta=true"),
            ("POST", "/v1/chat/completions"),
        ]
        for method, path in cases:
            with self.subTest(method=method, path=path):
                self.assertTrue(is_generation_endpoint(method, path))

    def test_non_generation_paths_and_wrong_methods_are_not_classified(self):
        cases = [
            ("POST", "v1/messages/count_tokens"),
            ("POST", "prefix/v1/responses"),
            ("HEAD", "/api/hello"),
            ("GET", "/v1/models"),
            ("GET", "/v1/messages"),
            ("POST", "/terminate"),
            ("POST", "/update_weights"),
            ("POST", "/sleep"),
            ("POST", "/wakeup"),
        ]
        for method, path in cases:
            with self.subTest(method=method, path=path):
                self.assertFalse(is_generation_endpoint(method, path))

    def test_count_tokens_uses_anthropic_format(self):
        self.assertEqual(detect_format("v1/messages/count_tokens"), FMT_ANTHROPIC)
        self.assertEqual(detect_format("v1/messages/batches"), FMT_ANTHROPIC)
        self.assertEqual(detect_format("v1/chat/completions"), FMT_OPENAI)

    def test_enable_request_tcp_keepalive_ignores_closed_socket(self):
        # 行为: 底层 fd 已关闭(fileno()==-1)时应提前返回而不触发 EBADF; 改前会抛出 OSError(9), 改后静默跳过。
        closed_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        closed_sock.close()
        self.assertEqual(closed_sock.fileno(), -1)
        transport = SimpleNamespace(get_extra_info=lambda key: closed_sock if key == "socket" else None)
        request = SimpleNamespace(transport=transport)
        enable_request_tcp_keepalive(request)


class TestSessionServerEndpointHandling(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.upstream_calls = []
        self.upstream_body = b'{"input_tokens": 42}'
        self.upstream_content_type = "application/json"

        async def upstream_handler(request):
            self.upstream_calls.append(
                {
                    "method": request.method,
                    "path": request.path,
                    "query": request.query_string,
                    "headers": dict(request.headers),
                    "body": await request.read(),
                }
            )
            return web.Response(
                status=200,
                content_type=self.upstream_content_type,
                headers={"X-Upstream-Header": "preserved"},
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
        self.session_server.client_max_size = 16 * 1024**2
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

    async def test_count_tokens_is_transparent_and_untraced(self):
        payload = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "system": "system",
            "tools": [
                {"name": "tool", "input_schema": {"type": "object"}},
                {"type": "web_search_20250305", "name": "web_search"},
            ],
            "session_id": "trace-session",
            "return_token_ids": True,
            "return_logprob": True,
        }

        response = await self.proxy_client.post("/v1/messages/count_tokens?beta=true", json=payload)

        self.assertEqual(response.status, 200)
        self.assertEqual(response.headers["X-Upstream-Header"], "preserved")
        self.assertEqual(await response.read(), b'{"input_tokens": 42}')
        self.assertEqual(len(self.upstream_calls), 1)
        self.assertEqual(self.upstream_calls[0]["headers"]["anthropic-version"], "2023-06-01")
        forwarded = json.loads(self.upstream_calls[0]["body"])
        self.assertEqual(forwarded, {key: value for key, value in payload.items() if key != "session_id"})
        self.assertEqual(self.upstream_calls[0]["query"], "beta=true")
        self.session_server.on_request.assert_not_awaited()
        self.session_server.on_response.assert_not_awaited()

    async def test_accepted_request_socket_enables_tcp_keepalive(self):
        # 行为: 生成请求在 RequestGate 门前阻塞等待期间入站 socket 即已开启 60/15/4 TCP keepalive; 改前或误放于 _forward_request 时门前 SO_KEEPALIVE==0, 改后为 (1, 60, 15, 4)。
        if not hasattr(socket, "TCP_KEEPIDLE"):
            self.skipTest("Linux TCP_KEEPIDLE required")
        admitting = asyncio.Event()
        active_requests: list[web.Request] = []

        class _ObservingGate(RequestGate):
            @asynccontextmanager
            async def request(self, session_id: str):
                admitting.set()
                async with super().request(session_id) as lease:
                    yield lease

        gate = _ObservingGate(wait_timeout=5.0, initially_open=False)
        self.session_server.request_gate = gate
        self.upstream_body = json.dumps(
            {
                "id": "up-1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }
        ).encode()

        async def inspect_handler(request: web.Request):
            active_requests.append(request)
            return await self.session_server._handle_request(request)

        app = web.Application()
        app.router.add_route("*", "/{path:.*}", inspect_handler)
        payload = {
            "model": "test-model",
            "session_id": "ka-gated",
            "messages": [{"role": "user", "content": "hi"}],
            "return_token_ids": True,
        }
        async with TestClient(TestServer(app)) as client:
            post_task = asyncio.create_task(client.post("/v1/chat/completions", json=payload))
            try:
                await asyncio.wait_for(admitting.wait(), timeout=2.0)
                self.assertEqual(self.upstream_calls, [])
                sock = active_requests[0].transport.get_extra_info("socket")
                opts_while_gated = (
                    sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE),
                    sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE),
                    sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL),
                    sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT),
                )
                self.assertEqual(opts_while_gated, (1, 60, 15, 4))
                await gate.seal(1)
                await gate.drain(timeout=1.0)
                await gate.install_version(1, 1)
                await gate.reopen(1)
                response = await post_task
                self.assertEqual(response.status, 200)
                self.assertEqual(len(self.upstream_calls), 1)
            finally:
                if not post_task.done():
                    await gate.close()
                    post_task.cancel()
                    await asyncio.gather(post_task, return_exceptions=True)

    async def test_generation_still_runs_both_hooks(self):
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
        payload = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "session_id": "trace-session",
            "return_token_ids": True,
            "return_logprob": True,
        }

        response = await self.proxy_client.post("/v1/chat/completions", json=payload)

        self.assertEqual(response.status, 200)
        self.session_server.on_request.assert_awaited_once()
        self.assertTrue(self.session_server.on_request.await_args.kwargs["trace_enabled"])
        self.session_server.on_response.assert_awaited_once()

    async def test_generation_evaluation_request_runs_only_request_hook(self):
        self.upstream_body = b'{"choices":[{"message":{"role":"assistant","content":"ok"}}]}'
        payload = {
            "model": "test-model",
            "messages": [{"role": "user", "content": "hello"}],
            "session_id": "evaluation-session",
            "return_token_ids": False,
        }

        response = await self.proxy_client.post("/v1/chat/completions", json=payload)

        self.assertEqual(response.status, 200)
        self.session_server.on_request.assert_awaited_once()
        self.assertFalse(self.session_server.on_request.await_args.kwargs["trace_enabled"])
        self.session_server.on_response.assert_not_awaited()

    async def test_non_generation_endpoints_reach_upstream_without_trace(self):
        hello = await self.proxy_client.head("/api/hello")
        unknown = await self.proxy_client.post("/terminate", json={})
        wrong_method = await self.proxy_client.get("/v1/messages")

        self.assertEqual(hello.status, 200)
        self.assertEqual(unknown.status, 200)
        self.assertEqual(wrong_method.status, 200)
        self.assertEqual([call["path"] for call in self.upstream_calls], ["/api/hello", "/terminate", "/v1/messages"])
        self.session_server.on_request.assert_not_awaited()
        self.session_server.on_response.assert_not_awaited()

    async def test_models_preserve_query_on_plain_and_session_urls(self):
        for path in ("/v1/models", "/sessions/query-session/v1/models"):
            with self.subTest(path=path):
                response = await self.proxy_client.get(path + "?tag=a&tag=b")
                self.assertEqual(response.status, 200)
                self.assertEqual(await response.read(), self.upstream_body)
                call = self.upstream_calls[-1]
                self.assertEqual(
                    (call["method"], call["path"], call["query"], call["body"]),
                    ("GET", "/v1/models", "tag=a&tag=b", b""),
                )

    async def test_start_registers_handle_request_directly(self):
        self.session_server.host = "127.0.0.1"
        self.session_server.port = 0
        self.session_server._site = None
        self.session_server._runner = None
        self.session_server._app = None

        await self.session_server.start()
        try:
            route = next(route for route in self.session_server._app.router.routes() if route.method == "*")
            self.assertIs(route.handler.__func__, SessionServer._handle_request)
        finally:
            await self.session_server.stop()

    async def test_non_generation_stream_is_forwarded_without_hooks(self):
        self.upstream_content_type = "text/event-stream"
        self.upstream_body = (
            b"event: ping"
            + bytes([10])
            + b'data: {"choices":[{"delta":{"content":"hello<eos>"}}],"output_ids":[9]}'
            + bytes([10, 10])
            + b"data: [DONE]"
            + bytes([10, 10])
        )

        response = await self.proxy_client.post("/future/stream", json={"stream": True, "session_id": "old-client"})

        self.assertEqual(response.status, 200)
        self.assertEqual(await response.read(), self.upstream_body)
        self.assertEqual(json.loads(self.upstream_calls[0]["body"]), {"stream": True})
        self.session_server.on_request.assert_not_awaited()
        self.session_server.on_response.assert_not_awaited()

    async def test_non_generation_non_object_body_is_forwarded_unchanged(self):
        body = b'[{"session_id":"should-stay-in-array"}]'

        response = await self.proxy_client.post("/future", data=body, headers={"Content-Type": "application/json"})

        self.assertEqual(response.status, 200)
        self.assertEqual(self.upstream_calls[0]["body"], body)
        self.session_server.on_request.assert_not_awaited()
        self.session_server.on_response.assert_not_awaited()

    async def test_non_generation_object_without_session_id_preserves_body_bytes(self):
        body = b' { "stream": false, "value": [1, 2] } '

        response = await self.proxy_client.post(
            "/v1/messages/count_tokens?beta=true", data=body, headers={"Content-Type": "application/json"}
        )

        self.assertEqual(response.status, 200)
        self.assertEqual(self.upstream_calls[0]["body"], body)
        self.assertEqual(self.upstream_calls[0]["query"], "beta=true")
        self.session_server.on_request.assert_not_awaited()
        self.session_server.on_response.assert_not_awaited()

    async def test_non_generation_json_does_not_inject_return_fields(self):
        payload = {"messages": [{"role": "user", "content": "hello"}]}

        response = await self.proxy_client.post("/future", json=payload)

        self.assertEqual(response.status, 200)
        forwarded = json.loads(self.upstream_calls[0]["body"])
        self.assertEqual(forwarded, payload)
        self.assertFalse(any(key.startswith("return_") for key in forwarded))
        self.session_server.on_request.assert_not_awaited()
        self.session_server.on_response.assert_not_awaited()

    async def test_responses_keeps_preexisting_rejection(self):
        responses = await self.proxy_client.post("/v1/responses", json={})

        self.assertEqual(responses.status, 501)
        self.assertEqual(self.upstream_calls, [])


class TestStopWordCleanerAndCompat(unittest.TestCase):
    def test_resolve_stop_words_handles_generation_config_and_fallbacks(self):
        vocab = {1: "<eos>", 2: "<|user|>", 3: "<|observation|>", 4: "   "}
        tok = SimpleNamespace(eos_token="<eos>", decode=lambda ids, skip_special_tokens=False: vocab.get(ids[0], ""))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Missing generation_config.json falls back to tokenizer.eos_token.
            self.assertEqual(resolve_stop_words(str(root), tok), ("<eos>",))
            self.assertEqual(resolve_stop_words("", tok), ("<eos>",))

            # List eos_token_id merges, filters blank, deduplicates, sorts longest-first.
            (root / "generation_config.json").write_text(json.dumps({"eos_token_id": [1, 2, 3, 4, 2]}))
            self.assertEqual(resolve_stop_words(str(root), tok), ("<|observation|>", "<|user|>", "<eos>"))

            # Scalar int eos_token_id is supported.
            (root / "generation_config.json").write_text(json.dumps({"eos_token_id": 3}))
            self.assertEqual(resolve_stop_words(str(root), tok), ("<|observation|>", "<eos>"))

            # Malformed JSON or null eos_token_id safely falls back without raising.
            (root / "generation_config.json").write_text("{not-json")
            self.assertEqual(resolve_stop_words(str(root), tok), ("<eos>",))
            (root / "generation_config.json").write_text(json.dumps({"eos_token_id": None}))
            self.assertEqual(resolve_stop_words(str(root), tok), ("<eos>",))

        empty_tok = SimpleNamespace(eos_token=None, decode=lambda ids, skip_special_tokens=False: "")
        self.assertEqual(resolve_stop_words("", empty_tok), ())

    def test_new_instance_stop_words_compat(self):
        bare = SessionServer.__new__(SessionServer)
        self.assertEqual(bare._active_stop_words, ())

        legacy = SessionServer.__new__(SessionServer)
        legacy.stop_word = "<eos>"
        self.assertEqual(legacy._active_stop_words, ("<eos>",))

        multi = SessionServer.__new__(SessionServer)
        multi.stop_word = "<eos>"
        multi.stop_words = ("<|observation|>", "<|user|>", "<eos>")
        self.assertEqual(multi._active_stop_words, ("<|observation|>", "<|user|>", "<eos>"))

    def test_data_cleaner_strips_non_eos_stop_words_and_short_circuits_when_empty(self):
        server = SessionServer.__new__(SessionServer)
        server.stop_words = ("<|observation|>", "<|user|>", "<eos>")

        # OpenAI non-stream + stream: strips trailing stop words, keeps mid-text/reasoning/tool_calls/output_ids.
        openai_cleaner = server._build_data_cleaner(
            FMT_OPENAI,
            orig_return_logprob=True,
            orig_return_token_ids=True,
            orig_return_routed_experts=True,
        )
        openai_nonstream = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "mid <|user|> body<|user|>",
                        "reasoning_content": "think<|user|>",
                        "tool_calls": [
                            {"id": "c1", "function": {"name": "f", "arguments": '{"a":"<|observation|>"}'}}
                        ],
                    },
                    "output_ids": [10, 11, 51],
                }
            ]
        }
        self.assertTrue(openai_cleaner(openai_nonstream))
        msg = openai_nonstream["choices"][0]["message"]
        self.assertEqual(msg["content"], "mid <|user|> body")
        self.assertEqual(msg["reasoning_content"], "think<|user|>")
        self.assertEqual(msg["tool_calls"][0]["function"]["arguments"], '{"a":"<|observation|>"}')
        self.assertEqual(openai_nonstream["choices"][0]["output_ids"], [10, 11, 51])

        openai_stream = {"choices": [{"delta": {"content": "chunk<|observation|>"}, "output_ids": [12, 50]}]}
        self.assertTrue(openai_cleaner(openai_stream))
        self.assertEqual(openai_stream["choices"][0]["delta"]["content"], "chunk")
        self.assertEqual(openai_stream["choices"][0]["output_ids"], [12, 50])

        # Anthropic non-stream multi-block + stream delta: strips only last non-empty text block, keeps output_ids.
        anthropic_cleaner = server._build_data_cleaner(
            FMT_ANTHROPIC,
            orig_return_logprob=True,
            orig_return_token_ids=True,
            orig_return_routed_experts=True,
        )
        anthropic_nonstream = {
            "content": [
                {"type": "thinking", "thinking": "reason<|user|>"},
                {"type": "text", "text": "earlier <|user|>"},
                {"type": "text", "text": "mid <|user|> end<|observation|>"},
                {"type": "tool_use", "id": "t1", "name": "f", "input": {"k": "<|observation|>"}},
            ],
            "output_ids": [20, 21, 50],
        }
        self.assertTrue(anthropic_cleaner(anthropic_nonstream))
        self.assertEqual(anthropic_nonstream["content"][0]["thinking"], "reason<|user|>")
        self.assertEqual(anthropic_nonstream["content"][1]["text"], "earlier <|user|>")
        self.assertEqual(anthropic_nonstream["content"][2]["text"], "mid <|user|> end")
        self.assertEqual(anthropic_nonstream["content"][3]["input"], {"k": "<|observation|>"})
        self.assertEqual(anthropic_nonstream["output_ids"], [20, 21, 50])

        anthropic_stream = {
            "type": "content_block_delta",
            "delta": {"type": "text_delta", "text": "piece<|user|>"},
            "output_ids": [30, 51],
        }
        self.assertTrue(anthropic_cleaner(anthropic_stream))
        self.assertEqual(anthropic_stream["delta"]["text"], "piece")
        self.assertEqual(anthropic_stream["output_ids"], [30, 51])

        # Short-circuit when stop_words=() (no false-positive re-serialization).
        empty_server = SessionServer.__new__(SessionServer)
        for fmt, payload in (
            (FMT_ANTHROPIC, {"content": [{"type": "text", "text": "hello"}]}),
            (FMT_ANTHROPIC, {"delta": {"type": "text_delta", "text": "hello"}}),
            (FMT_OPENAI, {"choices": [{"message": {"role": "assistant", "content": "hello"}}]}),
            (FMT_OPENAI, {"choices": [{"delta": {"content": "hello"}}]}),
        ):
            cleaner = empty_server._build_data_cleaner(
                fmt,
                orig_return_logprob=True,
                orig_return_token_ids=True,
                orig_return_routed_experts=True,
            )
            self.assertFalse(cleaner(payload))


if __name__ == "__main__":
    unittest.main()
