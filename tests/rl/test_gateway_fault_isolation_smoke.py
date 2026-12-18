"""网关预生成 400 隔离与毒化路由黑洞的端到端冒烟测试（真实本地多后端 HTTP）。

Good Tests:
- 启动真实 SessionServer × 2、真实 RequestGate × 2、真实 SessionAffinityRouter 与真实模拟 LMDeploy 上游 × 2。
- 只通过 HTTP 状态、响应头、路由隔离结果与控制面公开方法观察行为。

覆盖矩阵:
- TestGatewayFaultIsolationSmoke
  - test_s1_pre_generation_400_is_tier1_isolated_across_real_gateways: 预生成 400 不毒化两台网关且换权屏障通过。
  - test_s2_poisoned_backend_is_quarantined_and_fails_fast: 单台真投毒 0ms 隔离 + 控制面秒级 fail-fast。
  - test_s3_all_poisoned_backends_fail_closed_without_upstream_calls: 全毒化后新会话显式 503 且无上游调用。
"""

import asyncio
import base64
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
from loguru import logger as loguru_logger
from PIL import Image

from xtuner.v1.rl.rollout.affinity_router import SessionAffinityRouter
from xtuner.v1.rl.rollout.controller import RolloutController
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.proxy_manager import RolloutProxyManager
from xtuner.v1.rl.rollout.request_gate import RequestGate, RequestGatePoisonedError
from xtuner.v1.rl.rollout.session_server import SessionServer


_FAULT_HEADER = "X-Xtuner-Backend-Fault"
_UNSUPPORTED_MULTIMODAL_MESSAGE = "Multimodal input is not supported by this model."


def _image_uri(color: str = "red") -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _async_return(value):
    async def _inner(*args, **kwargs):
        return value

    return _inner


class _FakeLMDeploy:
    """One real local HTTP upstream with switchable LMDeploy response modes."""

    def __init__(self, name: str):
        self.name = name
        self.calls: list[str] = []
        self.fail_sessions: dict[str, str] = {}
        self.block_sessions: set[str] = set()
        self.release = asyncio.Event()

    async def handle(self, request: web.Request) -> web.Response:
        data = json.loads(await request.read())
        # ``user`` mirrors the session identity because SessionServer strips ``session_id`` from the wire body.
        session_id = str(data.get("user"))
        self.calls.append(session_id)
        if session_id in self.block_sessions:
            await self.release.wait()
        mode = self.fail_sessions.get(session_id)
        if mode == "unsupported_multimodal_400":
            return web.json_response(
                {
                    "object": "error",
                    "type": "invalid_request_error",
                    "code": 400,
                    "message": _UNSUPPORTED_MULTIMODAL_MESSAGE,
                },
                status=400,
            )
        if mode == "oom_500":
            return web.json_response(
                {"object": "error", "type": "server_error", "code": 500, "message": "CUDA out of memory"},
                status=500,
            )
        return web.json_response(
            {
                "id": f"{self.name}-{session_id}",
                "model": "test-model",
                "prompt_token_ids": [1, 2],
                "choices": [
                    {
                        "index": 0,
                        "output_ids": [3],
                        "output_token_logprobs": [[-0.1, 3]],
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "ok"},
                    }
                ],
            }
        )


class _TraceCommitRecorder:
    """Stand-in for the trace_store commit hook: records every settled turn."""

    def __init__(self):
        self.commits: dict[str, str] = {}

    async def __call__(self, response_data, fmt, orig_req_body, *, lease=None, **kwargs):
        assert lease is not None
        self.commits[lease.request_id] = orig_req_body["session_id"]
        return response_data


class TestGatewayFaultIsolationSmoke(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.logs: list[str] = []
        sink_id = loguru_logger.add(lambda message: self.logs.append(message.record["message"]), level="INFO")
        self.addCleanup(loguru_logger.remove, sink_id)
        self._temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self._temp_dir.cleanup)
        self.observation_dir = self._temp_dir.name

        self.upstreams = [_FakeLMDeploy("upstream-a"), _FakeLMDeploy("upstream-b")]
        self.upstream_servers: list[TestServer] = []
        for upstream in self.upstreams:
            app = web.Application()
            app.router.add_route("*", "/{path:.*}", upstream.handle)
            server = TestServer(app)
            await server.start_server()
            self.upstream_servers.append(server)
        self.upstream_urls = [str(server.make_url("")).rstrip("/") for server in self.upstream_servers]

        self.recorders = [_TraceCommitRecorder(), _TraceCommitRecorder()]
        self.session_servers = [
            self._build_session_server(self.upstream_urls[index], self.recorders[index]) for index in range(2)
        ]
        self.server_clients: list[TestServer] = []
        for session_server in self.session_servers:
            app = web.Application()
            app.router.add_route("*", "/{path:.*}", session_server._handle_request)
            client = TestServer(app)
            await client.start_server()
            self.server_clients.append(client)

        self.router = SessionAffinityRouter("127.0.0.1")
        self.server_urls = [str(client.make_url("")).rstrip("/") for client in self.server_clients]
        self.router.replace_backends(self.server_urls)
        for session_server in self.session_servers:
            await self._publish(session_server)

    async def asyncTearDown(self):
        self.router.close()
        for client in self.server_clients:
            await client.close()
        for server in self.upstream_servers:
            await server.close()

    def _build_session_server(self, upstream_url: str, recorder: _TraceCommitRecorder) -> SessionServer:
        server = SessionServer.__new__(SessionServer)
        server.worker_base_url = upstream_url
        server.request_timeout = 10.0
        server.read_bufsize = 2**20
        server.enable_return_routed_experts = False
        server.stop_word = "<eos>"
        server.tokenizer = Mock()
        server.tokenizer.apply_chat_template.return_value = "rendered prompt"
        server.tokenizer.encode.return_value = [101, 102]
        server.store = SimpleNamespace(search=SimpleNamespace(remote=_async_return(("", []))))
        server.request_gate = RequestGate(wait_timeout=5, initially_open=False)
        server.observation_dir = self.observation_dir
        server.run_id = "smoke"
        server.on_response = recorder
        return server

    async def _publish(self, server: SessionServer, model_step: int = 0) -> None:
        gate = server.request_gate
        await gate.seal(1)
        await gate.drain(timeout=1)
        await gate.install_version(1, model_step)
        await gate.reopen(1)

    def _payload(self, session_id: str, *, image: bool = False) -> dict:
        content: str | list = "hello"
        if image:
            content = [
                {"type": "text", "text": "read"},
                {"type": "image_url", "image_url": {"url": _image_uri()}},
            ]
        return {
            "model": "test-model",
            "session_id": session_id,
            "user": session_id,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 16,
        }

    async def _post(self, session_id: str, *, image: bool = False) -> tuple[int, dict[str, str], dict]:
        async with aiohttp.ClientSession() as client:
            async with client.post(
                f"{self.router.url}/v1/chat/completions", json=self._payload(session_id, image=image)
            ) as response:
                return response.status, dict(response.headers), await response.json()

    def _model_request_records(self) -> list[dict]:
        records = []
        for path in Path(self.observation_dir).glob("events.*.jsonl"):
            for line in path.read_text().splitlines():
                record = json.loads(line)
                if record["event"] == "model_request":
                    records.append(record["data"])
        return records

    def _controller(self) -> RolloutController:
        controller = RolloutController.__new__(RolloutController)
        controller.config = SimpleNamespace(cross_weight_update_rollout=CrossWeightUpdateRolloutConfig())
        controller.proxy_manager = RolloutProxyManager.__new__(RolloutProxyManager)
        controller.proxy_manager._affinity = self.router
        return controller

    def _upstream_of(self, session_id: str) -> _FakeLMDeploy:
        return next(upstream for upstream in self.upstreams if session_id in upstream.calls)

    async def _poison_session(self, session_id: str) -> _FakeLMDeploy:
        upstream = self._upstream_of(session_id)
        upstream.fail_sessions[session_id] = "oom_500"
        status, headers, _ = await self._post(session_id)
        self.assertEqual(status, 500)
        self.assertNotIn(_FAULT_HEADER, headers)
        return upstream

    async def test_s1_pre_generation_400_is_tier1_isolated_across_real_gateways(self):
        # 不支持多模态的预生成 400 经真实路由与两台网关返回 400，无故障头，两台门控保持干净且换权屏障通过。
        for upstream in self.upstreams:
            upstream.fail_sessions["mm-bad"] = "unsupported_multimodal_400"
        status, headers, _ = await self._post("mm-bad", image=True)
        self.assertEqual(status, 400)
        self.assertNotIn(_FAULT_HEADER, headers)
        for session_server in self.session_servers:
            snapshot = session_server.request_gate.snapshot()
            self.assertEqual(snapshot["failures"], {})
            self.assertEqual(snapshot["active"], [])

        results = await asyncio.gather(*(self._post(f"session-{index}") for index in range(20)))
        self.assertEqual([status for status, _, _ in results], [200] * 20)
        committed = {request_id for recorder in self.recorders for request_id in recorder.commits}
        self.assertEqual(len(committed), 20)
        for status, _, body in results:
            self.assertEqual(status, 200)
            self.assertIn(body["id"], committed)

        for session_server in self.session_servers:
            gate = session_server.request_gate
            await gate.seal(2)
            await gate.drain(timeout=1)
            await gate.install_version(2, 1)
            await gate.reopen(2)

        terminal = next(
            message for message in self.logs if "request_terminal" in message and "http_status=400" in message
        )
        self.assertIn("category=pre_generation_multimodal_unsupported", terminal)
        failed_requests = [
            record for record in self._model_request_records() if record["http_status"] == 400 and record["error"]
        ]
        self.assertEqual(failed_requests[0]["error"]["category"], "pre_generation_multimodal_unsupported")
        self.assertIn(_UNSUPPORTED_MULTIMODAL_MESSAGE, failed_requests[0]["error"]["detail"])

    async def test_s2_poisoned_backend_is_quarantined_and_fails_fast(self):
        # 单台后端真投毒后，路由 0ms 隔离且新会话全走健康后端；触发会话结算与控制面巡检都在亚秒级上抛。
        for upstream in self.upstreams:
            upstream.block_sessions.add("slow-session")
        slow = asyncio.create_task(self._post("slow-session"))
        for _ in range(200):
            if any("slow-session" in upstream.calls for upstream in self.upstreams):
                break
            await asyncio.sleep(0.01)
        slow_upstream = self._upstream_of("slow-session")
        faulted_upstream = next(upstream for upstream in self.upstreams if upstream is not slow_upstream)
        faulted_index = self.upstreams.index(faulted_upstream)
        faulted_server = self.session_servers[faulted_index]
        slow_server = self.session_servers[self.upstreams.index(slow_upstream)]

        status, _, _ = await self._post("trigger-session")
        self.assertEqual((status, faulted_upstream.calls[-1]), (200, "trigger-session"))
        faulted_upstream.fail_sessions["trigger-session"] = "oom_500"
        status, headers, _ = await self._post("trigger-session")
        self.assertEqual(status, 500)
        self.assertNotIn(_FAULT_HEADER, headers)
        self.assertEqual(self.router.faulted_backends(), {self.server_urls[faulted_index]: "gate_poisoned"})

        faulted_calls = len(faulted_upstream.calls)
        results = await asyncio.gather(*(self._post(f"post-fault-{index}") for index in range(20)))
        self.assertEqual([status for status, _, _ in results], [200] * 20)
        self.assertEqual(len(faulted_upstream.calls), faulted_calls)
        self.assertEqual(len(slow_upstream.calls), 21)

        started = time.perf_counter()
        with self.assertRaises(RequestGatePoisonedError):
            await faulted_server.request_gate.finish_agent_session("trigger-session", timeout=30.0)
        self.assertLess(time.perf_counter() - started, 0.2)

        started = time.perf_counter()
        with self.assertRaisesRegex(RuntimeError, "Unsettled requests"):
            self._controller().assert_request_gates_healthy()
        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertEqual(slow_server.request_gate.snapshot()["failures"], {})

        slow_upstream.release.set()
        status, _, _ = await slow
        self.assertEqual(status, 200)

    async def test_s3_all_poisoned_backends_fail_closed_without_upstream_calls(self):
        # 两台后端都真投毒后，新会话立刻 503（no_active_backend/reason），不再产生任何上游调用。
        status, _, _ = await self._post("first-trigger")
        self.assertEqual(status, 200)
        self.assertIsNotNone(await self._poison_session("first-trigger"))

        status, _, _ = await self._post("second-trigger")
        self.assertEqual(status, 200)
        self.assertIsNotNone(await self._poison_session("second-trigger"))
        self.assertEqual(len(self.router.faulted_backends()), 2)

        calls_before = [len(upstream.calls) for upstream in self.upstreams]
        status, headers, body = await self._post("after-all-poisoned")
        self.assertEqual(status, 503)
        self.assertNotIn(_FAULT_HEADER, headers)
        self.assertEqual(body["error"], {"code": "no_active_backend", "reason": "gate_poisoned"})
        self.assertEqual([len(upstream.calls) for upstream in self.upstreams], calls_before)

        async with aiohttp.ClientSession() as client:
            async with client.get(f"{self.router.url}/health") as response:
                health = await response.json()
        self.assertEqual(health["active_backends"], 0)
        self.assertEqual(set(health["faulted_backends"]), set(self.server_urls))


if __name__ == "__main__":
    unittest.main()
