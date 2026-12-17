"""SessionAffinityRouter 的真实 HTTP 路由测试。

Good Tests:
- 启动真实 aiohttp 后端和真实 router 线程，只通过 HTTP 观察路由行为。
- 用上游请求计数验证固定绑定、失败关闭和不重放。

Bad Tests:
- 不读取 bindings/retired 等内部计数。
- 不 mock router 的 HTTP 处理路径。
"""

import asyncio
import gc
import json
import time
import unittest
import warnings
from concurrent.futures import Future

from aiohttp import web
from aiohttp.test_utils import TestServer

from xtuner.v1.rl.rollout.affinity_router import SessionAffinityRouter


class _Backend:
    def __init__(self, name: str):
        self.name = name
        self.calls: list[dict] = []
        self.status = 200

    async def handle(self, request: web.Request) -> web.Response:
        body = await request.read()
        self.calls.append({"method": request.method, "path": request.path, "body": body})
        if self.status != 200:
            return web.json_response({"error": {"code": "backend_error"}}, status=self.status)
        return web.json_response({"backend": self.name, "path": request.path})


class TestSessionAffinityRouter(unittest.IsolatedAsyncioTestCase):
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

    async def _post(self, session_id: str | None, *, path: str = "/v1/chat/completions"):
        import aiohttp

        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        if session_id is not None:
            payload["session_id"] = session_id
        async with aiohttp.ClientSession() as client:
            async with client.post(f"{self.router.url}{path}", json=payload) as response:
                return response.status, await response.json()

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

    async def test_external_cancel_is_not_swallowed_while_closing(self):
        # 关停态只允许“远端 future 随关停取消”安全返回；外部 task.cancel() 必须继续传播。
        router = SessionAffinityRouter("127.0.0.1")
        pending: Future[None] = Future()
        router._submit_retire = lambda session_ids: pending
        router._closing = True
        try:
            task = asyncio.create_task(router.retire_sessions_async(["session"]))
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        finally:
            router._closing = False
            router.close()

    async def test_outer_timeout_still_fires_while_closing(self):
        # 外层 asyncio.timeout 在关停态到期必须照常抛 TimeoutError，不能被 retire 吞掉。
        router = SessionAffinityRouter("127.0.0.1")
        pending: Future[None] = Future()
        router._submit_retire = lambda session_ids: pending
        router._closing = True
        try:
            with self.assertRaises(TimeoutError):
                async with asyncio.timeout(0.05):
                    await router.retire_sessions_async(["session"])
        finally:
            router._closing = False
            router.close()

    async def test_retire_racing_loop_stop_returns_without_warning(self):
        # loop.stop() 抢在 retire 回调之前生效时，等待方由 loop 收尾立即唤醒，且无未 await 协程告警。
        router = SessionAffinityRouter("127.0.0.1")
        router._loop.call_soon_threadsafe(time.sleep, 0.1)
        router._loop.call_soon_threadsafe(router._loop.stop)
        started = time.monotonic()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            await asyncio.wait_for(router.retire_sessions_async(["race"]), timeout=2.0)
            gc.collect()
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 1.0)
        self.assertFalse(any("was never awaited" in str(item.message) for item in caught))
        self.assertFalse(router._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
