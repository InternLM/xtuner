"""SessionServer 的完整请求准入与结算测试。

Good Tests:
- 使用真实 SessionServer 转发路径、真实 RequestGate 和真实 HTTP 上游。
- 只通过 HTTP 状态、trace 写入和 gate 的 public 状态观察行为。

Bad Tests:
- 不 mock SessionServer._forward_request 或 gate 内部状态。
- 不断言内部 lease 字段以外的实现细节。

覆盖矩阵:
- TestSessionServerCrossWeightUpdateRollout: 准入等待、结算/投毒、多模 TraceStore 与超时路径。
- TestPreGenerationHttp400Isolation: 预生成 400 安全结算、歧义/后生成错误 fail-closed、诊断有界落盘与超大/深嵌套错误体防护。
"""

import asyncio
import base64
import io
import json
import socket
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import ConnectionTimeoutError, TCPConnector, web
from aiohttp.test_utils import TestClient, TestServer
from loguru import logger as loguru_logger
from PIL import Image

from xtuner.v1.rl.rollout.request_gate import RequestGate
from xtuner.v1.rl.rollout.session_server import (
    _MAX_DIAGNOSTIC_SCAN_BYTES,
    SessionServer,
    _classify_upstream_error,
    _format_bounded_diagnostic,
    _raw_body_diagnostic,
)
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore


_FAULT_HEADER = "X-Xtuner-Backend-Fault"


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


async def _close_async_server(server: asyncio.Server) -> None:
    server.close()
    await server.wait_closed()


def _image_uri(color: str = "red") -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class _AsyncStoreProxy:
    """In-process async `.remote` adapter over RolloutTraceStore without
    Ray."""

    def __init__(self, impl):
        self._impl = impl

    def __getattr__(self, name: str):
        fn = getattr(self._impl, name)

        async def _remote(*args, **kwargs):
            return fn(*args, **kwargs)

        return SimpleNamespace(remote=_remote)


def _chat_response(*, finish_reason: str = "stop", status: int = 200) -> web.Response:
    return web.json_response(
        {
            "id": "upstream-id",
            "model": "test-model",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": finish_reason}
            ],
        },
        status=status,
    )


class _SessionServerFixture(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.upstream_calls: list[dict] = []
        self.upstream_response = _chat_response()
        self.upstream_gate: asyncio.Event | None = None

        async def upstream_handler(request: web.Request) -> web.Response:
            body = await request.read()
            self.upstream_calls.append({"path": request.path, "body": body})
            if self.upstream_gate is not None:
                await self.upstream_gate.wait()
            if callable(self.upstream_response):
                return self.upstream_response()
            return self.upstream_response

        upstream_app = web.Application()
        upstream_app.router.add_route("*", "/{path:.*}", upstream_handler)
        self.upstream_server = TestServer(upstream_app)
        await self.upstream_server.start_server()

        self.session_server = SessionServer.__new__(SessionServer)
        self.session_server.worker_base_url = str(self.upstream_server.make_url("")).rstrip("/")
        self.session_server.request_timeout = 10.0
        self.session_server.read_bufsize = 2**20
        self.session_server.enable_return_routed_experts = False
        self.session_server.stop_word = "<eos>"
        self.session_server.tokenizer = Mock()
        self.session_server.tokenizer.apply_chat_template.return_value = "rendered prompt"
        self.session_server.tokenizer.encode.return_value = [101, 102]
        self.session_server.store = SimpleNamespace(search=SimpleNamespace(remote=AsyncMock(return_value=("", []))))
        self.session_server.request_gate = RequestGate(wait_timeout=5, initially_open=False)
        self.on_response = AsyncMock(return_value=None)
        self.session_server.on_response = self.on_response

        proxy_app = web.Application()
        proxy_app.router.add_route("*", "/{path:.*}", self.session_server._handle_request)
        self.proxy_client = TestClient(TestServer(proxy_app))
        await self.proxy_client.start_server()

    async def asyncTearDown(self):
        await self.proxy_client.close()
        await self.upstream_server.close()

    async def _publish(self, model_step: int = 0) -> None:
        gate = self.session_server.request_gate
        await gate.seal(1)
        await gate.drain(timeout=1)
        await gate.install_version(1, model_step)
        await gate.reopen(1)

    def _payload(self, *, session_id: str = "session-0", **overrides) -> dict:
        payload = {
            "model": "test-model",
            "session_id": session_id,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 16,
        }
        payload.update(overrides)
        return payload

    def _multimodal_payload(
        self,
        images: list[str] | None = None,
        *,
        session_id: str = "session-mm",
        anthropic: bool = False,
        **overrides,
    ) -> dict:
        imgs = images if images is not None else [_image_uri("red")]
        if anthropic:
            content = [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": u.split(",", 1)[1]}}
                for u in imgs
            ]
        else:
            content = [
                {"type": "text", "text": "read"},
                *({"type": "image_url", "image_url": {"url": u}} for u in imgs),
            ]
        return self._payload(session_id=session_id, messages=[{"role": "user", "content": content}], **overrides)

    @staticmethod
    def _build_upstream_response(status: int, payload_or_text: dict | str) -> web.Response:
        if isinstance(payload_or_text, dict):
            return web.json_response(payload_or_text, status=status)
        return web.Response(text=payload_or_text, status=status)


class TestSessionServerCrossWeightUpdateRollout(_SessionServerFixture):
    async def test_request_waits_closed_and_returns_the_lease_id_after_publish(self):
        request = asyncio.create_task(self.proxy_client.post("/v1/chat/completions", json=self._payload()))
        await asyncio.sleep(0.05)
        self.assertEqual(self.upstream_calls, [])
        self.assertFalse(request.done())

        await self._publish(model_step=0)
        response = await asyncio.wait_for(request, timeout=2)

        self.assertEqual(response.status, 200)
        body = await response.json()
        self.assertTrue(body["id"].startswith("chatcmpl-"))
        self.assertEqual(len(self.upstream_calls), 1)
        lease = self.on_response.await_args.kwargs["lease"]
        self.assertEqual(lease.model_step, 0)
        self.assertEqual(self.session_server.request_gate.snapshot()["active"], [])

    async def test_unsuccessful_terminal_poisons_the_gate(self):
        await self._publish()
        self.upstream_response = _chat_response(finish_reason="error")
        response = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(response.status, 200)

        gate = self.session_server.request_gate
        self.assertTrue(gate.snapshot()["failures"])
        await gate.seal(2)
        with self.assertRaisesRegex(RuntimeError, "Unsettled requests"):
            await gate.drain(timeout=1)

    async def test_known_context_rejection_settles_safely(self):
        await self._publish()
        self.upstream_response = web.json_response(
            {
                "object": "error",
                "type": "invalid_request_error",
                "code": 400,
                "message": "Input length (100) must be smaller than the model context length (50).",
            },
            status=400,
        )
        response = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(response.status, 400)

        gate = self.session_server.request_gate
        self.assertEqual(gate.snapshot()["failures"], {})
        await gate.seal(2)
        await gate.drain(timeout=1)

    async def test_anthropic_context_rejection_settles_safely(self):
        await self._publish()
        self.upstream_response = web.json_response(
            {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": "Input length (100) must be smaller than the model context length (50).",
                },
            },
            status=400,
        )
        response = await self.proxy_client.post("/v1/messages", json=self._payload())
        self.assertEqual(response.status, 400)
        self.on_response.assert_not_awaited()

        gate = self.session_server.request_gate
        self.assertEqual(gate.snapshot()["active"], [])
        self.assertEqual(gate.snapshot()["failures"], {})
        await gate.seal(2)
        await gate.drain(timeout=1)
        await gate.install_version(2, 1)
        await gate.reopen(2)

    async def test_unknown_anthropic_error_still_blocks_weight_update(self):
        await self._publish()
        self.upstream_response = web.json_response(
            {"type": "error", "error": {"type": "invalid_request_error", "message": "Unknown generation failure"}},
            status=400,
        )
        response = await self.proxy_client.post("/v1/messages", json=self._payload())
        self.assertEqual(response.status, 400)
        self.on_response.assert_not_awaited()

        gate = self.session_server.request_gate
        self.assertTrue(gate.snapshot()["failures"])
        await gate.seal(2)
        with self.assertRaisesRegex(RuntimeError, "Unsettled requests"):
            await gate.drain(timeout=1)

    async def test_bad_image_preprocess_rejection_settles_safely_on_400_and_500(self):
        # 多模态请求的生成前图像/多模预处理校验拒绝（400 与未补丁 500）应安全结算，不投毒 gate 且后续健康请求可正常完成。
        await self._publish()
        cases: list[tuple[str, bool, int, dict | str]] = [
            (
                "/v1/chat/completions",
                False,
                400,
                {
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": "absolute aspect ratio must be smaller than 200, got 2000.0",
                },
            ),
            (
                "/v1/chat/completions",
                False,
                500,
                {
                    "object": "error",
                    "type": "server_error",
                    "code": 500,
                    "message": "ValueError: absolute aspect ratio must be smaller than 200, got 2000.0",
                },
            ),
            (
                "/v1/chat/completions",
                False,
                500,
                "ValueError: height:1 and width:2000 must be larger than factor:28",
            ),
            (
                "/v1/chat/completions",
                False,
                400,
                {
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": "Request preprocessing failed.",
                },
            ),
            (
                "/v1/messages",
                True,
                500,
                {
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": "ValueError: absolute aspect ratio must be smaller than 200, got 2000.0",
                    },
                },
            ),
        ]

        gate = self.session_server.request_gate
        for idx, (path, is_anthropic, expected_status, body) in enumerate(cases):
            self.upstream_response = lambda s=expected_status, b=body: self._build_upstream_response(s, b)
            response = await self.proxy_client.post(
                path, json=self._multimodal_payload(session_id=f"bad-img-{idx}", anthropic=is_anthropic)
            )
            self.assertEqual(response.status, expected_status)
            self.assertEqual(gate.snapshot()["failures"], {})
            self.assertEqual(gate.snapshot()["active"], [])

        # A subsequent healthy request on the same SessionServer must still succeed.
        self.upstream_response = _chat_response
        healthy = await self.proxy_client.post("/v1/chat/completions", json=self._payload(session_id="healthy-after"))
        self.assertEqual(healthy.status, 200)
        self.assertEqual(gate.snapshot()["failures"], {})
        await gate.seal(2)
        await gate.drain(timeout=1)

    async def test_unknown_or_ambiguous_errors_still_poison_the_gate(self):
        # 未知 500/400、多行追加异常、非标准异常前缀、携带生成字段或纯文本请求的媒体 500 仍保持 fail-closed 并投毒 gate。
        unsafe_cases: list[tuple[str, str, dict, int, dict | str]] = [
            (
                "oom_500",
                "/v1/chat/completions",
                self._multimodal_payload(session_id="unsafe-oom"),
                500,
                {"object": "error", "type": "server_error", "code": 500, "message": "CUDA out of memory"},
            ),
            (
                "generic_plain_500",
                "/v1/chat/completions",
                self._multimodal_payload(session_id="unsafe-plain"),
                500,
                "Internal Server Error",
            ),
            (
                "unknown_400",
                "/v1/chat/completions",
                self._multimodal_payload(session_id="unsafe-400"),
                400,
                {"object": "error", "type": "invalid_request_error", "code": 400, "message": "other"},
            ),
            (
                "mid_sentence_invalid_image_400",
                "/v1/chat/completions",
                self._multimodal_payload(session_id="unsafe-mid"),
                400,
                {
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": "Failed to parse output: invalid image",
                },
            ),
            (
                "preprocess_failed_on_500",
                "/v1/chat/completions",
                self._multimodal_payload(session_id="unsafe-pre500"),
                500,
                {"object": "error", "type": "server_error", "code": 500, "message": "Request preprocessing failed."},
            ),
            (
                "multiline_500_with_oom",
                "/v1/chat/completions",
                self._multimodal_payload(session_id="unsafe-multiline"),
                500,
                {
                    "object": "error",
                    "type": "server_error",
                    "code": 500,
                    "message": "ValueError: absolute aspect ratio must be smaller than 200, got 2000.0\n"
                    "RuntimeError: CUDA out of memory",
                },
            ),
            (
                "custom_exception_prefix_500",
                "/v1/chat/completions",
                self._multimodal_payload(session_id="unsafe-custom-exc"),
                500,
                {
                    "object": "error",
                    "type": "server_error",
                    "code": 500,
                    "message": "EngineValueError: image file is truncated during decode",
                },
            ),
            (
                "500_with_choices_field",
                "/v1/chat/completions",
                self._multimodal_payload(session_id="unsafe-choices"),
                500,
                {
                    "choices": [],
                    "object": "error",
                    "type": "server_error",
                    "code": 500,
                    "message": "ValueError: absolute aspect ratio must be smaller than 200, got 2000.0",
                },
            ),
            (
                "500_with_output_ids_and_finish_reason",
                "/v1/chat/completions",
                self._multimodal_payload(session_id="unsafe-output-ids"),
                500,
                {
                    "output_ids": [42],
                    "finish_reason": "error",
                    "object": "error",
                    "type": "server_error",
                    "code": 500,
                    "message": "ValueError: absolute aspect ratio must be smaller than 200, got 2000.0",
                },
            ),
            (
                "anthropic_500_wrong_error_type",
                "/v1/messages",
                self._multimodal_payload(session_id="unsafe-anthropic-type", anthropic=True),
                500,
                {
                    "type": "error",
                    "error": {
                        "type": "server_error",
                        "message": "ValueError: absolute aspect ratio must be smaller than 200, got 2000.0",
                    },
                },
            ),
            (
                "pure_text_media_like_500",
                "/v1/chat/completions",
                self._payload(session_id="unsafe-text-500"),
                500,
                {
                    "object": "error",
                    "type": "server_error",
                    "code": 500,
                    "message": "ValueError: absolute aspect ratio must be smaller than 200, got 2000.0",
                },
            ),
        ]

        for name, path, req_payload, expected_status, body in unsafe_cases:
            with self.subTest(case=name):
                self.session_server.request_gate = RequestGate(wait_timeout=5, initially_open=False)
                await self._publish()
                self.upstream_response = lambda s=expected_status, b=body: self._build_upstream_response(s, b)
                response = await self.proxy_client.post(path, json=req_payload)
                self.assertEqual(response.status, expected_status)

                gate = self.session_server.request_gate
                self.assertTrue(gate.snapshot()["failures"])
                await gate.seal(2)
                with self.assertRaisesRegex(RuntimeError, "Unsettled requests"):
                    await gate.drain(timeout=1)

    async def test_multimodal_healthy_bad_image_healthy_preserves_prefix_and_exports_cleanly(self):
        # 真实多模态 TraceStore 下「健康 → 坏图拒绝 → 健康」保留原前缀、不写入失败轨迹，且后续轮次可正常导出。
        store_impl = RolloutTraceStore.__ray_metadata__.modified_class()
        self.session_server.store = _AsyncStoreProxy(store_impl)
        self.session_server.multimodal_trace_image_token_id = 99
        self.session_server.enable_return_routed_experts = False
        del self.session_server.on_response
        await self._publish()

        red, bad, blue = _image_uri("red"), _image_uri("green"), _image_uri("blue")
        sid = "mm-isolation"

        def _mm_ok(prompt_ids: list[int], out_id: int, text: str) -> web.Response:
            return web.json_response(
                {
                    "id": f"upstream-{out_id}",
                    "model": "test-model",
                    "prompt_token_ids": prompt_ids,
                    "choices": [
                        {
                            "index": 0,
                            "output_ids": [out_id],
                            "output_token_logprobs": [[-0.25, out_id]],
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": text},
                        }
                    ],
                },
                status=200,
            )

        # Turn 1: healthy multimodal turn.
        self.upstream_response = lambda: _mm_ok([10, 99, 11], 20, "reply 1")
        turn1_payload = self._multimodal_payload([red], session_id=sid)
        r1 = await self.proxy_client.post("/v1/chat/completions", json=turn1_payload)
        self.assertEqual(r1.status, 200)
        req_id_1 = (await r1.json())["id"]
        parts_after_turn1 = store_impl.export_session(sid, require_routed_experts=False)
        self.assertEqual(len(parts_after_turn1), 1)
        self.assertEqual(parts_after_turn1[0]["request_ids"], [req_id_1])
        self.assertEqual(parts_after_turn1[0]["image_data"], [red])

        # Turn 2: bad image rejection (HTTP 500) must not poison gate or mutate TraceStore.
        self.upstream_response = lambda: web.json_response(
            {
                "object": "error",
                "type": "server_error",
                "code": 500,
                "message": "ValueError: absolute aspect ratio must be smaller than 200, got 2000.0",
            },
            status=500,
        )
        r_bad = await self.proxy_client.post(
            "/v1/chat/completions", json=self._multimodal_payload([red, bad], session_id=sid)
        )
        self.assertEqual(r_bad.status, 500)
        gate = self.session_server.request_gate
        self.assertEqual(gate.snapshot()["failures"], {})
        self.assertEqual(gate.snapshot()["active"], [])
        self.assertEqual(store_impl.export_session(sid, require_routed_experts=False), parts_after_turn1)

        # Turn 3: subsequent healthy multimodal turn reuses the prior prefix and exports cleanly.
        self.upstream_response = lambda: _mm_ok([10, 99, 11, 20, 12, 99, 13], 21, "reply 2")
        turn3_payload = {
            **turn1_payload,
            "messages": [
                *turn1_payload["messages"],
                {"role": "assistant", "content": "reply 1"},
                *self._multimodal_payload([blue], session_id=sid)["messages"],
            ],
        }
        r2 = await self.proxy_client.post("/v1/chat/completions", json=turn3_payload)
        self.assertEqual(r2.status, 200)
        req_id_2 = (await r2.json())["id"]

        parts, stats = store_impl.export_session(
            sid, [req_id_1, req_id_2], require_routed_experts=False, return_stats=True
        )
        self.assertEqual(len(parts), 1)
        self.assertEqual(parts[0]["request_ids"], [req_id_1, req_id_2])
        self.assertEqual(stats["supervised_tokens"], 2)
        self.assertEqual(parts[0]["image_data"], [red, blue])
        await gate.seal(2)
        await gate.drain(timeout=1)

    async def test_cross_weight_update_rollout_rejects_untraced_or_streaming_generation(self):
        await self._publish()

        streaming = await self.proxy_client.post("/v1/chat/completions", json=self._payload(stream=True))
        untraced = await self.proxy_client.post("/v1/chat/completions", json=self._payload(return_token_ids=False))
        anthropic_streaming = await self.proxy_client.post("/v1/messages", json=self._payload(stream=True))
        anthropic_untraced = await self.proxy_client.post("/v1/messages", json=self._payload(return_token_ids=False))

        self.assertEqual(
            [streaming.status, untraced.status, anthropic_streaming.status, anthropic_untraced.status],
            [400, 400, 400, 400],
        )
        self.assertEqual(self.upstream_calls, [])

    async def test_connection_timeout_before_send_does_not_hold_the_session(self):
        await self._publish()
        self.session_server.defer_forward_timeouts = True
        connect = TCPConnector.connect

        async def connect_with_timeout(connector, request, **kwargs):
            if request.url.port == self.upstream_server.port:
                raise asyncio.TimeoutError
            return await connect(connector, request, **kwargs)

        with patch.object(TCPConnector, "connect", connect_with_timeout):
            timed_out = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(timed_out.status, 504)
        self.assertEqual(self.upstream_calls, [])
        self.on_response.assert_not_awaited()
        gate = self.session_server.request_gate
        self.assertEqual(gate.snapshot()["pending_backend"], {})

        retry = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(retry.status, 200)

    async def test_unsupported_backend_keeps_sent_timeout_as_a_barrier_failure(self):
        await self._publish()
        self.session_server.request_timeout = 0.05
        self.upstream_gate = asyncio.Event()
        try:
            timed_out = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
            self.assertEqual(timed_out.status, 504)
            self.assertEqual(len(self.upstream_calls), 1)
            self.on_response.assert_not_awaited()
            gate = self.session_server.request_gate
            self.assertEqual(gate.snapshot()["pending_backend"], {})
            await gate.seal(2)
            with self.assertRaisesRegex(RuntimeError, "Unsettled requests"):
                await gate.drain(timeout=1)
        finally:
            self.upstream_gate.set()

    async def test_cross_weight_update_rollout_accepts_anthropic_messages(self):
        await self._publish()
        self.upstream_response = web.json_response(
            {
                "id": "msg_upstream",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "world"}],
                "stop_reason": "end_turn",
            }
        )

        response = await self.proxy_client.post("/v1/messages", json=self._payload())
        self.assertEqual(response.status, 200)
        body = await response.json()
        self.assertNotEqual(body["id"], "msg_upstream")
        self.assertEqual(self.on_response.await_count, 1)
        gate = self.session_server.request_gate
        self.assertEqual(gate.snapshot()["failures"], {})
        await gate.seal(2)
        await gate.drain(timeout=1)

    async def test_private_control_fields_are_stripped_from_the_wire_body(self):
        await self._publish()
        response = await self.proxy_client.post(
            "/v1/chat/completions",
            json=self._payload(_xt_request_id="forged", _xt_model_step=99),
        )
        self.assertEqual(response.status, 200)

        forwarded = json.loads(self.upstream_calls[0]["body"])
        self.assertNotIn("_xt_request_id", forwarded)
        self.assertNotIn("_xt_model_step", forwarded)
        self.assertNotIn("session_id", forwarded)

    async def test_concurrent_generation_in_one_session_is_rejected(self):
        await self._publish()
        self.upstream_gate = asyncio.Event()

        first = asyncio.create_task(self.proxy_client.post("/v1/chat/completions", json=self._payload()))
        for _ in range(100):
            if self.upstream_calls:
                break
            await asyncio.sleep(0.01)
        second = await self.proxy_client.post("/v1/chat/completions", json=self._payload())
        self.assertEqual(second.status, 500)

        self.upstream_gate.set()
        self.assertEqual((await asyncio.wait_for(first, timeout=2)).status, 200)
        self.assertEqual(self.session_server.request_gate.snapshot()["failures"], {})


class TestPreGenerationHttp400Isolation(_SessionServerFixture):
    """Pre-generation HTTP 400 isolation, fail-closed guards, and bounded diagnostics."""

    async def test_anthropic_and_openai_multimodal_unsupported_400_settles_safely(self):
        # 不支持多模态的上游 400（Anthropic/OpenAI 信封、纯文本/多模态请求）属于第 1 层预期失败，不投毒网关也无故障头。
        await self._publish()
        openai_envelope = {
            "object": "error",
            "type": "invalid_request_error",
            "code": 400,
            "message": "Multimodal input is not supported by this model.",
        }
        anthropic_envelope = {
            "type": "error",
            "error": {"type": "invalid_request_error", "message": "Multimodal input is not supported by this model."},
        }
        cases = [
            ("/v1/chat/completions", self._multimodal_payload(session_id="mm-openai"), openai_envelope),
            ("/v1/chat/completions", self._payload(session_id="text-openai"), openai_envelope),
            ("/v1/messages", self._multimodal_payload(session_id="mm-anthropic", anthropic=True), anthropic_envelope),
            ("/v1/messages", self._payload(session_id="text-anthropic"), anthropic_envelope),
        ]

        gate = self.session_server.request_gate
        for index, (path, request_payload, response_payload) in enumerate(cases):
            self.upstream_response = lambda payload=response_payload: web.json_response(payload, status=400)
            response = await self.proxy_client.post(path, json=request_payload)
            self.assertEqual(response.status, 400, msg=f"case {index}")
            self.assertNotIn(_FAULT_HEADER, response.headers)
            self.assertEqual(gate.snapshot()["failures"], {})
            self.assertEqual(gate.snapshot()["active"], [])
        self.on_response.assert_not_awaited()

        self.upstream_response = _chat_response
        healthy = await self.proxy_client.post("/v1/chat/completions", json=self._payload(session_id="healthy-after"))
        self.assertEqual(healthy.status, 200)
        self.on_response.assert_awaited_once()
        self.assertEqual(gate.snapshot()["failures"], {})
        await gate.seal(2)
        await gate.drain(timeout=1)

    async def test_deterministic_pre_generation_400_categories_settle_safely(self):
        # 四大预生成 400 类别（上下文/内容块/预处理/schema 校验）全部安全结算，后续健康请求可完成换权。
        await self._publish()
        messages = [
            "max_new_tokens must be at least 1, got 0.",
            "The request exceeds the model context length.",
            "Unsupported content block type 'video' at `messages.0.content`.",
            "Invalid content block at `messages.1`. Expected an object.",
            "Request preprocessing failed: tokenizer exploded",
            "messages.0.content: Input should be a valid list",
            "max_tokens: Input should be a valid integer",
            "temperature 3.0 must be smaller than 2.0",
            "`tool_choice='required'` requires at least one tool",
            "Unsupported response format: xml",
            "Unsupported reasoning_effort minimal",
            "service_tier: Input should be 'auto' or 'standard_only'",
            "enable_thinking: Input should be a valid boolean",
            "stream_options.include_usage: Input should be a valid boolean",
            "user: Input should be a valid string",
        ]

        gate = self.session_server.request_gate
        for index, message in enumerate(messages):
            self.upstream_response = lambda text=message: web.json_response(
                {"object": "error", "type": "invalid_request_error", "code": 400, "message": text}, status=400
            )
            response = await self.proxy_client.post(
                "/v1/chat/completions", json=self._payload(session_id=f"pre-gen-{index}")
            )
            self.assertEqual(response.status, 400, msg=message)
            self.assertNotIn(_FAULT_HEADER, response.headers)
            self.assertEqual(gate.snapshot()["failures"], {}, msg=message)
            self.assertEqual(gate.snapshot()["active"], [], msg=message)

        self.upstream_response = _chat_response
        healthy = await self.proxy_client.post("/v1/chat/completions", json=self._payload(session_id="healthy-after"))
        self.assertEqual(healthy.status, 200)
        await gate.seal(2)
        await gate.drain(timeout=1)
        await gate.install_version(2, 1)
        await gate.reopen(2)

    async def test_post_generation_and_ambiguous_400_poison_gate_and_emit_fault_header(self):
        # 后生成/未知/歧义 400 与非多模 500 保持 fail-closed：触发响应带故障头，后续请求返 503 + 原生错误体 + 故障头。
        unsafe_cases: list[tuple[str, dict | str, int]] = [
            (
                "post_generation_parse",
                {
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": "Failed to parse output: x",
                },
                400,
            ),
            (
                "client_disconnected",
                {"object": "error", "type": "invalid_request_error", "code": 400, "message": "Client disconnected"},
                400,
            ),
            (
                "unknown_generation",
                {
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": "Unknown generation failure",
                },
                400,
            ),
            (
                "plain_other",
                {"object": "error", "type": "invalid_request_error", "code": 400, "message": "other"},
                400,
            ),
            (
                "with_usage",
                {
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": "Multimodal input is not supported by this model.",
                    "usage": {},
                },
                400,
            ),
            (
                "with_choices",
                {
                    "choices": [],
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": "Multimodal input is not supported by this model.",
                },
                400,
            ),
            (
                "with_output_ids",
                {
                    "output_ids": [1],
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": "Multimodal input is not supported by this model.",
                },
                400,
            ),
            (
                "multiline",
                {
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": "Multimodal input is not supported by this model.\nRuntimeError: boom",
                },
                400,
            ),
            ("plain_text", "Bad Request", 400),
            (
                "context_inequality",
                {
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": "Input length (50) must be smaller than the model context length (100).",
                },
                400,
            ),
            (
                "non_multimodal_500",
                {"object": "error", "type": "server_error", "code": 500, "message": "CUDA out of memory"},
                500,
            ),
        ]

        for index, (name, response_payload, status) in enumerate(unsafe_cases):
            with self.subTest(case=name):
                self.session_server.request_gate = RequestGate(wait_timeout=5, initially_open=False)
                gate = self.session_server.request_gate
                await self._publish()
                self.upstream_response = lambda payload=response_payload, s=status: self._build_upstream_response(
                    s, payload
                )
                session_id = f"unsafe-{index}"
                trigger = await self.proxy_client.post(
                    "/v1/chat/completions", json=self._payload(session_id=session_id)
                )
                self.assertEqual(trigger.status, status)
                self.assertEqual(trigger.headers.get(_FAULT_HEADER), "gate_poisoned")
                self.assertTrue(gate.snapshot()["failures"])

                poisoned = await self.proxy_client.post(
                    "/v1/chat/completions", json=self._payload(session_id=session_id)
                )
                self.assertEqual(poisoned.status, 503)
                self.assertEqual(poisoned.headers.get(_FAULT_HEADER), "gate_poisoned")
                body = await poisoned.json()
                self.assertEqual((body["object"], body["type"], body["code"]), ("error", "service_unavailable", 503))

    async def test_unsettled_timeout_and_disconnect_stamp_fault_header_preserving_status(self):
        # 转发超时与半包断连保留原 504/500 状态码并附故障头；未发请求头的建连失败不投毒也不带故障头。
        await self._publish()
        self.session_server.request_timeout = 0.05
        self.upstream_gate = asyncio.Event()
        try:
            timed_out = await self.proxy_client.post("/v1/chat/completions", json=self._payload(session_id="timeout"))
        finally:
            self.upstream_gate.set()
        self.assertEqual(timed_out.status, 504)
        self.assertEqual(timed_out.headers.get(_FAULT_HEADER), "gate_poisoned")
        self.assertTrue(self.session_server.request_gate.snapshot()["failures"])

        self.session_server.request_gate = RequestGate(wait_timeout=5, initially_open=False)
        gate = self.session_server.request_gate
        await self._publish()
        original_base_url = self.session_server.worker_base_url
        self.session_server.worker_base_url = await self._serve_truncated_body()
        try:
            truncated = await self.proxy_client.post(
                "/v1/chat/completions", json=self._payload(session_id="truncated")
            )
        finally:
            self.session_server.worker_base_url = original_base_url
            self.session_server.request_timeout = 10.0
        self.assertEqual(truncated.status, 500)
        self.assertEqual(truncated.headers.get(_FAULT_HEADER), "gate_poisoned")
        self.assertTrue(gate.snapshot()["failures"])

        self.session_server.request_gate = RequestGate(wait_timeout=5, initially_open=False)
        gate = self.session_server.request_gate
        await self._publish()
        connect = TCPConnector.connect

        async def connect_with_timeout(connector, request, **kwargs):
            if request.url.port == self.upstream_server.port:
                raise ConnectionTimeoutError("connect timeout")
            return await connect(connector, request, **kwargs)

        with patch.object(TCPConnector, "connect", connect_with_timeout):
            connect_timed_out = await self.proxy_client.post(
                "/v1/chat/completions", json=self._payload(session_id="connect-timeout")
            )
        self.assertEqual(connect_timed_out.status, 504)
        self.assertNotIn(_FAULT_HEADER, connect_timed_out.headers)
        self.assertEqual(gate.snapshot()["failures"], {})
        self.assertEqual(gate.snapshot()["pending_backend"], {})

        self.session_server.worker_base_url = f"http://127.0.0.1:{_closed_port()}"
        try:
            connector_error = await self.proxy_client.post(
                "/v1/chat/completions", json=self._payload(session_id="connector-error")
            )
        finally:
            self.session_server.worker_base_url = original_base_url
        self.assertEqual(connector_error.status, 502)
        self.assertNotIn(_FAULT_HEADER, connector_error.headers)
        self.assertEqual(gate.snapshot()["failures"], {})
        self.assertEqual(gate.snapshot()["pending_backend"], {})

    async def test_400_and_error_diagnostics_log_and_observability_bounded(self):
        # 上游 400/异常诊断落 request_terminal 与 model_request.error：单行、<=512 字符、只含响应体摘要且不含 prompt/鉴权头。
        observation_dir = tempfile.TemporaryDirectory()
        self.addCleanup(observation_dir.cleanup)
        self.session_server.observation_dir = observation_dir.name
        self.session_server.run_id = "diagnostics"
        terminal_logs: list[str] = []
        sink_id = loguru_logger.add(lambda message: terminal_logs.append(message.record["message"]), level="INFO")
        self.addCleanup(loguru_logger.remove, sink_id)
        await self._publish()

        self.upstream_response = _chat_response
        healthy_payload = self._payload(
            session_id="diag-healthy", messages=[{"role": "user", "content": "SECRET_PROMPT_MARKER"}]
        )
        healthy = await self.proxy_client.post("/v1/chat/completions", json=healthy_payload)
        self.assertEqual(healthy.status, 200)

        long_message = "messages.0.content: " + "x" * 2000 + "\r\n" + "tail"
        self.upstream_response = lambda: web.json_response(
            {"object": "error", "type": "invalid_request_error", "code": 400, "message": long_message}, status=400
        )
        failed = await self.proxy_client.post(
            "/v1/chat/completions",
            json=self._payload(
                session_id="diag-failed", messages=[{"role": "user", "content": "SECRET_PROMPT_MARKER"}]
            ),
            headers={"Authorization": "Bearer SECRET_AUTHORIZATION"},
        )
        self.assertEqual(failed.status, 400)
        self.assertEqual(failed.headers.get(_FAULT_HEADER), "gate_poisoned")

        records = [
            json.loads(line)
            for path in Path(observation_dir.name).glob("events.*.jsonl")
            for line in path.read_text().splitlines()
        ]
        model_requests = [record["data"] for record in records if record["event"] == "model_request"]
        healthy_request = next(data for data in model_requests if data["http_status"] == 200)
        self.assertIsNone(healthy_request["error"])
        failed_request = next(data for data in model_requests if data["http_status"] == 400)
        error = failed_request["error"]
        self.assertEqual(error["http_status"], 400)
        self.assertEqual(error["category"], "multiline_or_empty_error")
        self.assertLessEqual(len(error["detail"]), 512)
        self.assertNotIn("\n", error["detail"])
        self.assertNotIn("\r", error["detail"])
        self.assertTrue(error["detail"].endswith("...[truncated]"))
        self.assertNotIn("SECRET_PROMPT_MARKER", error["detail"])
        self.assertNotIn("SECRET_AUTHORIZATION", error["detail"])

        terminal = next(
            message for message in terminal_logs if "request_terminal" in message and "http_status=400" in message
        )
        self.assertIn("category=multiline_or_empty_error", terminal)
        upstream_error = json.loads(terminal.split("upstream_error=", 1)[1])
        self.assertLessEqual(len(upstream_error), 512)
        self.assertNotIn("\n", upstream_error)
        self.assertNotIn("SECRET_PROMPT_MARKER", terminal)
        self.assertNotIn("SECRET_AUTHORIZATION", terminal)

    async def test_deeply_nested_error_json_fails_closed_without_recursion_error(self):
        # 超深嵌套 JSON 错误体不得让分类器抛 RecursionError：按非原生信封 fail-closed 投毒并给出有界诊断。
        await self._publish()
        nested = b'{"a":' * 10_000 + b"1" + b"}" * 10_000
        self.upstream_response = lambda: web.Response(body=nested, status=400, content_type="application/json")

        response = await self.proxy_client.post("/v1/chat/completions", json=self._payload(session_id="deep-json"))

        self.assertEqual(response.status, 400)
        self.assertEqual(response.headers.get(_FAULT_HEADER), "gate_poisoned")
        gate = self.session_server.request_gate
        self.assertTrue(gate.snapshot()["failures"])

    def test_huge_error_body_diagnostic_is_bounded_and_fast(self):
        # 10MB 非 JSON 错误体只允许有界前缀解码/正则：诊断必须 <10ms 且单行 <=512 字符。
        huge_body = b"x" * (10 * 1024 * 1024)
        started = time.perf_counter()
        disposition = _classify_upstream_error(400, huge_body)
        elapsed = time.perf_counter() - started

        self.assertLess(elapsed, 0.01)
        self.assertFalse(disposition.backend_ended)
        self.assertEqual(disposition.category, "non_native_error_envelope")
        self.assertIsNotNone(disposition.summary)
        self.assertLessEqual(len(disposition.summary), 512)
        self.assertNotIn("\n", disposition.summary)

    def test_diagnostic_truncation_respects_small_max_chars(self):
        # 预算小于截断标记长度时也不能负切片；任何 max_chars 下输出都必须严格有界。
        self.assertEqual(_format_bounded_diagnostic("a" * 50, max_chars=10), "a" * 10)
        self.assertEqual(len(_format_bounded_diagnostic("a" * 50, max_chars=14)), 14)
        self.assertEqual(_format_bounded_diagnostic("short", max_chars=10), "short")

    def test_oversized_whitespace_prefix_marks_truncation(self):
        # 超长空白前缀响应体也必须被识别为截断，而不是静默折叠成空摘要。
        self.assertEqual(_raw_body_diagnostic(b" " * (_MAX_DIAGNOSTIC_SCAN_BYTES + 1)), "...[truncated]")

    async def _serve_truncated_body(self) -> str:
        async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            await reader.readuntil(b"\r\n\r\n")
            writer.write(
                b'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n{"id":"truncated"'
            )
            await writer.drain()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        self.addAsyncCleanup(_close_async_server, server)
        return f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"


if __name__ == "__main__":
    unittest.main()
