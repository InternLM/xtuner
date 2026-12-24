"""SessionAffinityRouter 的真实 HTTP 路由测试。

Good Tests:
- 启动真实 aiohttp 后端和真实 router 线程，只通过 HTTP 观察路由行为。
- 用上游请求计数验证固定绑定、失败关闭和不重放。

Bad Tests:
- 不读取 bindings/retired 等内部计数。
- 不 mock router 的 HTTP 处理路径。
"""

import asyncio
import json
import socket
import unittest

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from xtuner.v1.rl.rollout.affinity_router import SessionAffinityRouter


class _Backend:
    def __init__(self, name: str):
        self.name = name
        self.calls: list[dict] = []
        self.status = 200
        self.started: asyncio.Event | None = None
        self.release: asyncio.Event | None = None

    async def handle(self, request: web.Request) -> web.Response:
        body = await request.read()
        self.calls.append({"method": request.method, "path": request.path, "body": body})
        if self.started is not None:
            self.started.set()
        if self.release is not None:
            await self.release.wait()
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
        payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        if session_id is not None:
            payload["session_id"] = session_id
        async with aiohttp.ClientSession() as client:
            async with client.post(f"{self.router.url}{path}", json=payload) as response:
                return response.status, await response.json()

    async def _start_host_servers(self, hosts: tuple[str, ...], slots_per_host: int = 2):
        backends: list[_Backend] = []
        servers: list[TestServer] = []
        urls: list[str] = []
        for host in hosts:
            for slot in range(slots_per_host):
                backend = _Backend(f"{host}:{slot}")
                app = web.Application()
                app.router.add_route("*", "/{path:.*}", backend.handle)
                server = TestServer(app, host="127.0.0.1")
                await server.start_server()
                backends.append(backend)
                servers.append(server)
                urls.append(f"http://{host}:{server.port}")
        return backends, servers, urls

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

    async def test_retired_sessions_rotate_backends_instead_of_reusing_first(self):
        # 行为: 会话 retire 后新会话应轮转到其他后端,且中间无 session 的 /v1/models 探测不应推进轮转序号。
        _, first = await self._post("session-0")
        self.router.retire_sessions(["session-0"])
        async with aiohttp.ClientSession() as client:
            async with client.get(f"{self.router.url}/v1/models") as response:
                self.assertEqual(response.status, 200)
        _, second = await self._post("session-1")

        self.assertNotEqual(first["backend"], second["backend"])

    async def test_new_sessions_spread_and_alternate_across_hosts(self):
        # 行为: 多机多卡后端下,并发新会话优先跨 host 均摊;逐个 retire 的串行会话也应跨 host 交替而非堆满单机。
        hosts = ("127.0.0.1", "localhost")
        _, extra_servers, urls = await self._start_host_servers(hosts)
        try:
            self.router.replace_backends(urls)
            concurrent_hosts = []
            for idx in range(len(hosts)):
                status, payload = await self._post(f"spread-{idx}")
                self.assertEqual(status, 200)
                concurrent_hosts.append(payload["backend"].rsplit(":", 1)[0])
            self.assertEqual(set(concurrent_hosts), set(hosts))

            self.router.retire_sessions([f"spread-{idx}" for idx in range(len(hosts))])
            seq_backends = []
            seq_hosts = []
            for idx in range(len(urls)):
                status, payload = await self._post(f"seq-{idx}")
                self.assertEqual(status, 200)
                self.router.retire_sessions([f"seq-{idx}"])
                seq_backends.append(payload["backend"])
                seq_hosts.append(payload["backend"].rsplit(":", 1)[0])
            self.assertEqual(set(seq_backends), {f"{h}:{s}" for h in hosts for s in range(2)})
            self.assertTrue(all(seq_hosts[i] != seq_hosts[i + 1] for i in range(len(seq_hosts) - 1)))
        finally:
            for server in extra_servers:
                await server.close()

    async def test_active_in_flight_host_loses_to_dormant_bound_host(self):
        # 行为: 空闲后端跨 host 选址时,存在真实 in-flight 请求的机器应让位于仅有休眠绑定会话的机器。
        hosts = ("127.0.0.1", "localhost")
        backends, extra_servers, urls = await self._start_host_servers(hosts)
        started = asyncio.Event()
        release = asyncio.Event()
        for backend in backends[2:]:
            backend.started = started
            backend.release = release
        inflight_task: asyncio.Task | None = None
        try:
            self.router.replace_backends([urls[0]])
            for idx in range(2):
                status, _ = await self._post(f"dormant-{idx}")
                self.assertEqual(status, 200)

            self.router.replace_backends(urls)
            inflight_task = asyncio.create_task(self._post("active-b"))
            await asyncio.wait_for(started.wait(), timeout=5)

            status, payload = await asyncio.wait_for(self._post("prefer-idle-host"), timeout=5)
            self.assertEqual(status, 200)
            self.assertEqual(payload["backend"], "127.0.0.1:1")
        finally:
            release.set()
            if inflight_task is not None:
                await inflight_task
            for server in extra_servers:
                await server.close()

    async def test_host_load_normalizes_by_active_backend_count(self):
        # 行为: 节点活跃卡数不同(2+3)时按每卡平均负载归一化;降级摘卡退回 2+2 后分母同步更新。
        _, servers_a, urls_a = await self._start_host_servers(("127.0.0.1",), slots_per_host=2)
        _, servers_b, urls_b = await self._start_host_servers(("localhost",), slots_per_host=3)
        try:
            self.router.replace_backends(urls_a + urls_b)
            # 两机各绑 1 条后: 127.0.0.1 为 1/2=0.5, localhost 为 1/3≈0.33,第 3 条应落到 localhost。
            for idx in range(2):
                status, _ = await self._post(f"norm-init-{idx}")
                self.assertEqual(status, 200)
            status, third = await self._post("norm-third")
            self.assertEqual(status, 200)
            self.assertEqual(third["backend"].rsplit(":", 1)[0], "localhost")

            # 退回 2+2 后,localhost 已有 2/2=1.0 而 127.0.0.1 为 1/2=0.5,新会话应回到 127.0.0.1。
            self.router.set_backend(urls_b[2], False)
            status, fourth = await self._post("norm-fourth")
            self.assertEqual(status, 200)
            self.assertEqual(fourth["backend"].rsplit(":", 1)[0], "127.0.0.1")
        finally:
            for server in servers_a + servers_b:
                await server.close()

    async def test_accepted_request_socket_enables_tcp_keepalive(self):
        # 行为: 转发生成请求阻塞等待慢后端期间入站 socket 即已开启 60/15/4 TCP keepalive; 改前或误放于上游返回后等待期间 SO_KEEPALIVE==0, 改后为 (1, 60, 15, 4)。
        if not hasattr(socket, "TCP_KEEPIDLE"):
            self.skipTest("Linux TCP_KEEPIDLE required")
        started, release = asyncio.Event(), asyncio.Event()
        for backend in self.backends:
            backend.started, backend.release = started, release
        active_requests: list[web.Request] = []

        class _InspectingRouter(SessionAffinityRouter):
            async def _handle(self, request: web.Request) -> web.StreamResponse:
                active_requests.append(request)
                return await super()._handle(request)

        router = _InspectingRouter("127.0.0.1")
        router.replace_backends(self.urls)
        try:
            async with aiohttp.ClientSession() as client:
                post_task = asyncio.create_task(
                    client.post(
                        f"{router.url}/v1/chat/completions",
                        json={"model": "m", "session_id": "ka-router", "messages": [{"role": "user", "content": "hi"}]},
                    )
                )
                try:
                    await asyncio.wait_for(started.wait(), timeout=5.0)
                    sock = active_requests[0].transport.get_extra_info("socket")
                    opts_while_waiting = (
                        sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE),
                        sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE),
                        sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL),
                        sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT),
                    )
                    self.assertEqual(opts_while_waiting, (1, 60, 15, 4))
                    release.set()
                    async with await post_task as response:
                        self.assertEqual(response.status, 200)
                finally:
                    release.set()
                    if not post_task.done():
                        post_task.cancel()
                        await asyncio.gather(post_task, return_exceptions=True)
        finally:
            release.set()
            router.close()


if __name__ == "__main__":
    unittest.main()
