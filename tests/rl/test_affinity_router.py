"""SessionAffinityRouter 的真实 HTTP 路由测试。

Good Tests:
- 启动真实 aiohttp 后端和真实 router 线程，只通过 HTTP 观察路由行为。
- 用上游请求计数验证固定绑定、失败关闭、毒化隔离和不重放。

Bad Tests:
- 不读取 bindings/retired 等内部计数。
- 不 mock router 的 HTTP 处理路径。

覆盖矩阵:
- TestSessionAffinityRouter: 绑定稳定、后端下线失败关闭、退休会话与请求体透传。
- TestSessionAffinityRouterFaultIsolation: 门控投毒头 0ms 隔离、已绑会话 fail-closed、全毒化边界与瞬态 5xx 软降权。
"""

import asyncio
import json
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from xtuner.v1.rl.rollout.affinity_router import SessionAffinityRouter


_FAULT_HEADER = "X-Xtuner-Backend-Fault"


class _Backend:
    def __init__(self, name: str):
        self.name = name
        self.calls: list[dict] = []
        self.status = 200
        self.headers: dict[str, str] = {}
        self.release: asyncio.Event | None = None

    async def handle(self, request: web.Request) -> web.Response:
        body = await request.read()
        self.calls.append(
            {"method": request.method, "path": request.path, "body": body, "headers": dict(request.headers)}
        )
        if self.release is not None:
            await self.release.wait()
        if self.status != 200:
            return web.json_response({"error": {"code": "backend_error"}}, status=self.status, headers=self.headers)
        return web.json_response({"backend": self.name, "path": request.path}, headers=self.headers)


class _RouterCase(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.backends = [_Backend("a"), _Backend("b")]
        self.servers: list[TestServer] = []
        for backend in self.backends:
            app = web.Application()
            app.router.add_route("*", "/{path:.*}", backend.handle)
            server = TestServer(app)
            await server.start_server()
            self.servers.append(server)
        self.urls = [str(server.make_url("")).rstrip("/") for server in self.servers]
        self.router = SessionAffinityRouter("127.0.0.1")
        self.router.replace_backends(self.urls)

    async def asyncTearDown(self):
        self.router.close()
        for server in self.servers:
            await server.close()

    def _url_of(self, backend: _Backend) -> str:
        return self.urls[self.backends.index(backend)]

    def _backend_named(self, name: str) -> _Backend:
        return next(backend for backend in self.backends if backend.name == name)

    async def _post(
        self,
        session_id: str | None,
        *,
        path: str = "/v1/chat/completions",
        headers: dict[str, str] | None = None,
    ):
        import aiohttp

        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        if session_id is not None:
            payload["session_id"] = session_id
        async with aiohttp.ClientSession() as client:
            async with client.post(f"{self.router.url}{path}", json=payload, headers=headers) as response:
                return response.status, await response.json()

    async def _post_with_headers(
        self,
        session_id: str,
        *,
        path: str = "/v1/chat/completions",
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], dict]:
        import aiohttp

        payload = {"model": "m", "session_id": session_id, "messages": [{"role": "user", "content": "hi"}]}
        async with aiohttp.ClientSession() as client:
            async with client.post(f"{self.router.url}{path}", json=payload, headers=headers) as response:
                return response.status, dict(response.headers), await response.json()

    async def _get_health(self) -> dict:
        import aiohttp

        async with aiohttp.ClientSession() as client:
            async with client.get(f"{self.router.url}/health") as response:
                self.assertEqual(response.status, 200)
                return await response.json()


class TestSessionAffinityRouter(_RouterCase):
    async def test_session_stays_on_one_backend_across_requests(self):
        _, first = await self._post("session-0")
        _, second = await self._post("session-0")
        _, other = await self._post("session-1")

        self.assertEqual(first["backend"], second["backend"])
        self.assertEqual(len(self.backends[0].calls) + len(self.backends[1].calls), 3)
        self.assertIn(other["backend"], {"a", "b"})

    async def test_replacing_backends_keeps_existing_bindings(self):
        _, first = await self._post("session-0")
        bound = self.backends[0] if first["backend"] == "a" else self.backends[1]

        self.router.replace_backends(list(reversed(self.urls)))
        _, second = await self._post("session-0")

        self.assertEqual(second["backend"], first["backend"])
        self.assertEqual(len(bound.calls), 2)

    async def test_dead_bound_backend_fails_closed_without_rebinding(self):
        _, first = await self._post("session-0")
        bound_index = 0 if first["backend"] == "a" else 1
        other_backend = self.backends[1 - bound_index]

        self.router.set_backend(self.urls[bound_index], False)
        status, payload = await self._post("session-0")

        self.assertEqual(status, 503)
        self.assertEqual(payload["error"]["code"], "session_backend_unavailable")
        self.assertEqual(other_backend.calls, [])

    async def test_retired_session_gets_410_and_never_reaches_backend(self):
        await self._post("session-0")
        self.router.retire_sessions(["session-0"])
        status, payload = await self._post("session-0")

        self.assertEqual(status, 410)
        self.assertEqual(payload["error"]["code"], "session_retired")
        self.assertEqual(sum(len(backend.calls) for backend in self.backends), 1)

    async def test_missing_session_id_is_rejected(self):
        status, payload = await self._post(None)

        self.assertEqual(status, 400)
        self.assertEqual(payload["error"]["code"], "valid_session_id_required")

    async def test_upstream_error_is_forwarded_without_replay(self):
        self.backends[0].status = 500
        self.backends[1].status = 500
        status, _ = await self._post("session-0")
        await self._post("session-0")

        self.assertEqual(status, 500)
        self.assertEqual(sum(len(backend.calls) for backend in self.backends), 2)

    async def test_request_body_is_forwarded_unchanged(self):
        await self._post("session-0")
        backend = self.backends[0] if self.backends[0].calls else self.backends[1]
        forwarded = json.loads(backend.calls[0]["body"])
        self.assertEqual(forwarded["session_id"], "session-0")
        self.assertEqual(forwarded["messages"], [{"role": "user", "content": "hi"}])

    async def test_model_listing_is_forwarded_without_a_session(self):
        import aiohttp

        async with aiohttp.ClientSession() as client:
            async with client.get(f"{self.router.url}/v1/models") as response:
                self.assertEqual(response.status, 200)
                payload = await response.json()
        self.assertIn(payload["backend"], {"a", "b"})
        self.assertEqual(payload["path"], "/v1/models")


class TestSessionAffinityRouterFaultIsolation(_RouterCase):
    def _fault_backend(self, backend: _Backend) -> None:
        backend.status = 500
        backend.headers = {_FAULT_HEADER: "gate_poisoned"}

    async def _bind_session(self, session_id: str) -> _Backend:
        status, payload = await self._post(session_id)
        self.assertEqual(status, 200)
        return self._backend_named(payload["backend"])

    async def test_gate_poisoned_header_quarantines_backend_and_strips_internal_header(self):
        # 触发响应的内部故障头不得泄露给客户端，且该后端立刻被隔离，后续新会话 100% 路由到健康后端。
        bad = await self._bind_session("session-0")
        self._fault_backend(bad)
        status, client_headers, _ = await self._post_with_headers("session-0")

        self.assertEqual(status, 500)
        self.assertNotIn(_FAULT_HEADER, client_headers)
        self.assertEqual(self.router.faulted_backends(), {self._url_of(bad): "gate_poisoned"})

        bad_calls = len(bad.calls)
        for index in range(20):
            status, payload = await self._post(f"new-session-{index}")
            self.assertEqual(status, 200)
            self.assertNotEqual(payload["backend"], bad.name)
        self.assertEqual(len(bad.calls), bad_calls)

        health = await self._get_health()
        self.assertEqual(health, {"active_backends": 1, "faulted_backends": {self._url_of(bad): "gate_poisoned"}})

    async def test_existing_session_on_quarantined_backend_fails_closed_without_rebinding(self):
        # 已绑定会话命中被隔离后端时直接 503，不重绑、不重放，两个后端都不再收到该请求。
        bad = await self._bind_session("session-0")
        self._fault_backend(bad)
        await self._post_with_headers("session-0")
        calls_before = (len(self.backends[0].calls), len(self.backends[1].calls))

        status, payload = await self._post("session-0")

        self.assertEqual(status, 503)
        self.assertEqual(payload["error"], {"code": "session_backend_unavailable", "reason": "gate_poisoned"})
        self.assertEqual((len(self.backends[0].calls), len(self.backends[1].calls)), calls_before)

    async def test_all_backends_poisoned_returns_explicit_503(self):
        # 全部后端被隔离后，新会话立刻收到 no_active_backend 503，不产生任何上游调用。
        first = await self._bind_session("session-0")
        second = self._backend_named("b" if first.name == "a" else "a")
        self._fault_backend(first)
        await self._post_with_headers("session-0")

        status, payload = await self._post("session-1")
        self.assertEqual((status, payload["backend"]), (200, second.name))
        self._fault_backend(second)
        await self._post_with_headers("session-1")
        self.assertEqual(set(self.router.faulted_backends()), set(self.urls))

        calls_before = (len(self.backends[0].calls), len(self.backends[1].calls))
        status, payload = await self._post("session-2")

        self.assertEqual(status, 503)
        self.assertEqual(payload["error"], {"code": "no_active_backend", "reason": "gate_poisoned"})
        self.assertEqual((len(self.backends[0].calls), len(self.backends[1].calls)), calls_before)

    async def test_client_cannot_spoof_fault_header_and_transient_502_deprioritizes_new_sessions(self):
        # (a) 客户端伪造的内部故障头必须被剥离；(b) 快速 502 后端只对新会话软降权，恢复后重新参与分配。
        status, payload = await self._post("spoofed", headers={_FAULT_HEADER: "gate_poisoned"})
        self.assertEqual(status, 200)
        bound = self._backend_named(payload["backend"])
        self.assertNotIn(_FAULT_HEADER, bound.calls[-1]["headers"])

        bad = await self._bind_session("session-a")
        good = self._backend_named("b" if bad.name == "a" else "a")
        bad.status = 502
        status, _ = await self._post("session-a")
        self.assertEqual(status, 502)

        good.release = asyncio.Event()
        good_baseline = len(good.calls)
        waiting = [asyncio.create_task(self._post(f"load-{index}")) for index in range(3)]
        for _ in range(200):
            if len(good.calls) == good_baseline + 3:
                break
            await asyncio.sleep(0.01)
        self.assertEqual(len(good.calls), good_baseline + 3)
        self.assertEqual(len(bad.calls), 2)

        good.release.set()
        self.assertEqual([(await task)[0] for task in waiting], [200, 200, 200])

        bad.status = 200
        status, payload = await self._post("session-a")
        self.assertEqual((status, payload["backend"]), (200, bad.name))
        status, payload = await self._post("session-b")
        self.assertEqual((status, payload["backend"]), (200, bad.name))

    async def test_transient_502_cooldown_expires_and_restores_balanced_routing(self):
        # 单次非毒化 502 + 触发会话退休后，冷却期内新会话避开该后端，冷却到期后它重新参与均摊。
        self.router.close()
        self.router = SessionAffinityRouter("127.0.0.1", error_cooldown_s=0.2)
        self.router.replace_backends(self.urls)

        bad = await self._bind_session("session-0")
        bad.status = 502
        status, _ = await self._post("session-0")
        self.assertEqual(status, 502)
        bad_calls = len(bad.calls)
        self.router.retire_sessions(["session-0"])
        bad.status = 200

        results = await asyncio.gather(*(self._post(f"cooling-{index}") for index in range(10)))
        self.assertEqual([status for status, _ in results], [200] * 10)
        self.assertEqual(len(bad.calls), bad_calls)
        self.assertEqual(self.router.faulted_backends(), {})

        await asyncio.sleep(0.25)
        status, payload = await self._post("after-cooldown")
        self.assertEqual((status, payload["backend"]), (200, bad.name))

    async def test_client_write_failure_does_not_deprioritize_the_healthy_backend(self):
        # 响应已开始回写后客户端断连属于客户端问题，不得把健康后端打入软降权。
        target = min(self.backends, key=self._url_of)

        async def reset_write(*args, **kwargs):
            raise ConnectionResetError("client reset")

        with patch.object(web.StreamResponse, "write", reset_write):
            with self.assertRaises((aiohttp.ClientError, ValueError)):
                await self._post("reset-session")
        self.assertEqual(len(target.calls), 1)
        self.assertEqual(self.router.faulted_backends(), {})

        self.router.retire_sessions(["reset-session"])
        status, payload = await self._post("after-reset")
        self.assertEqual((status, payload["backend"]), (200, target.name))


if __name__ == "__main__":
    unittest.main()
