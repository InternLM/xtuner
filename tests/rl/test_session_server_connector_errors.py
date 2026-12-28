"""Public HTTP receipts for failures before and after a leased POST reaches the
model."""

import asyncio
import json
import socket
from contextlib import asynccontextmanager

import pytest
from aiohttp import ClientSession, ClientTimeout, web
from aiohttp.test_utils import TestServer
from test_rollout_forward_timeout_offload import trace_store_and_tokenizer  # noqa: F401

from xtuner.v1.rl.rollout import session_server as session_module
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.session_forest import PrefixMatch
from xtuner.v1.rl.rollout.session_server import SessionServerActor
from xtuner.v1.utils import get_logger


@pytest.fixture
def logged_warnings():
    messages = []
    logger = get_logger()
    sink = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")
    try:
        yield messages
    finally:
        logger.remove(sink)


@asynccontextmanager
async def session_proxy(backend_url, tokenizer, **actor_options):
    actor = SessionServerActor(
        backend_url,
        tokenizer,
        "127.0.0.1",
        0,
        2,
        cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(wait_timeout=2),
        defer_forward_timeouts=True,
        **actor_options,
    )
    await actor.start()
    try:
        await actor.seal_requests(1)
        await actor.install_request_version(1, 0)
        await actor.reopen_requests(1)
        port = actor.server._runner.addresses[0][1]
        async with ClientSession(trust_env=False) as http:
            yield actor, http, f"http://127.0.0.1:{port}"
    finally:
        await actor.stop()


def generation(sid):
    return {
        "session_id": sid,
        "model": "test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 16,
    }


def successful_reply():
    return web.json_response(
        {
            "id": "backend",
            "model": "test",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                    "output_ids": [1],
                    "output_token_logprobs": [[-0.25, 1]],
                }
            ],
        }
    )


class _BlockingSearch:
    """Trace-store prepare_turn double that holds on_request() open until
    released."""

    def __init__(self) -> None:
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def remote(
        self,
        session_id,
        *,
        messages,
        tools,
        template_args,
        media_keys=(),
        require_multimodal_eligible=False,
    ):
        self.entered.set()
        await self.release.wait()
        return PrefixMatch.empty()


class _BlockingTraceStore:
    def __init__(self) -> None:
        self.prepare_turn = _BlockingSearch()


class TestClosedGateShortCircuit:
    """Admission-then-close: a closed gate must reject before any backend send."""

    @pytest.mark.asyncio
    async def test_closed_gate_after_admission_returns_410_without_forwarding(
        self,
        trace_store_and_tokenizer,  # noqa: F811
    ):
        """已准入请求在 on_request 等待前缀缓存期间遇到关闸时返回 410 且不转发后端。"""
        _, tokenizer = trace_store_and_tokenizer
        calls = []

        async def backend(request):
            calls.append(await request.json())
            return successful_reply()

        app = web.Application()
        app.router.add_post("/v1/chat/completions", backend)
        async with TestServer(app) as upstream:
            async with session_proxy(str(upstream.make_url("")), tokenizer) as (server, http, url):
                # 用可控的 trace store 复刻 on_request 异步查前缀缓存的窗口。
                store = _BlockingTraceStore()
                server.server.store = store

                async def post():
                    async with http.post(url + "/v1/chat/completions", json=generation("closed-gate")) as response:
                        return response.status, await response.json()

                request_task = asyncio.create_task(post())
                await asyncio.wait_for(store.prepare_turn.entered.wait(), 5)
                await server.close_requests()
                store.prepare_turn.release.set()

                status, payload = await asyncio.wait_for(request_task, 5)
                assert status == 410
                assert payload["message"] == "Agent session is retired"
                assert calls == []
                state = await server.request_status()
                assert state["closed"] is True
                assert state["active"] == [] and state["failures"] == {} and state["pending_backend"] == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("dns_failure", [False, True], ids=["refused", "dns"])
async def test_connector_failure_settles_without_resending(
    trace_store_and_tokenizer,  # noqa: F811
    monkeypatch,
    logged_warnings,
    dns_failure,
):
    _, tokenizer = trace_store_and_tokenizer
    calls = []
    resolved = False
    case = "dns" if dns_failure else "refused"

    async def backend(request):
        calls.append(await request.json())
        return successful_reply()

    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        host = "127.0.0.1"
        if dns_failure:
            host = "no-model.test"
            getaddrinfo = socket.getaddrinfo

            def resolve(name, *args, **kwargs):
                if name == host:
                    if not resolved:
                        raise socket.gaierror(socket.EAI_NONAME, "test DNS NXDOMAIN")
                    name = "127.0.0.1"
                return getaddrinfo(name, *args, **kwargs)

            # DNS is the external boundary. aiohttp still opens the real connection.
            monkeypatch.setattr(socket, "getaddrinfo", resolve)

        async with session_proxy(f"http://{host}:{port}", tokenizer) as (server, http, url):
            endpoint = url + "/v1/chat/completions"
            async with http.post(endpoint, json=generation(f"unreachable-{case}")) as response:
                assert response.status == 502
                assert await response.json() == {
                    "message": "Upstream connection failed",
                    "type": "internal_server_error",
                    "code": 502,
                    "object": "error",
                }
            assert not calls
            (diagnostic,) = (
                json.loads(message.removeprefix("request_connector_error "))
                for message in logged_warnings
                if message.startswith("request_connector_error ")
            )
            assert diagnostic["request_id"].startswith("chatcmpl-")
            assert diagnostic["exception_type"] == (
                "ClientConnectorDNSError" if dns_failure else "ClientConnectorError"
            )
            assert diagnostic["backend_headers_sent"] is False and diagnostic["upstream_status"] is None
            state = await server.request_status()
            assert state["active"] == [] and state["failures"] == state["pending_backend"] == {}

            app = web.Application()
            app.router.add_post("/v1/chat/completions", backend)
            runner = web.AppRunner(app)
            await runner.setup()
            try:
                await web.SockSite(runner, reserved).start()
                resolved = True
                async with http.post(endpoint, json=generation(f"recovered-{case}")) as response:
                    assert response.status == 200, await response.text()
                    assert (await response.json())["choices"][0]["message"]["content"] == "ok"
                assert len(calls) == 1
                await server.seal_requests(2)
                await server.drain_requests(1)
            finally:
                await runner.cleanup()


@pytest.mark.asyncio
async def test_real_socket_connect_timeout_is_safe(trace_store_and_tokenizer, monkeypatch):  # noqa: F811
    _, tokenizer = trace_store_and_tokenizer
    messages = []
    logger = get_logger()
    sink = logger.add(lambda message: messages.append(message.record["message"]), level="WARNING")

    def short_connect_timeout(*, total, sock_connect):
        return ClientTimeout(total=total, sock_connect=0.1)

    monkeypatch.setattr(session_module, "ClientTimeout", short_connect_timeout)
    try:
        # A filled, unaccepted loopback queue makes the next TCP handshake wait.
        with socket.create_server(("127.0.0.1", 0), backlog=0) as listener:
            port = listener.getsockname()[1]
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                async with session_proxy(f"http://127.0.0.1:{port}", tokenizer) as (server, http, url):
                    async with http.post(url + "/v1/chat/completions", json=generation("connect-timeout")) as response:
                        assert response.status == 504
                    status = await server.request_status()
                    assert status["active"] == [] and status["failures"] == status["pending_backend"] == {}
                    await server.seal_requests(2)
                    await server.drain_requests(1)
    finally:
        logger.remove(sink)
    assert any("outcome=not_started_connect_timeout" in message for message in messages)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["disconnect", "truncated", "upstream-502"])
async def test_failure_after_model_receives_post_keeps_drain_blocked(trace_store_and_tokenizer, failure):  # noqa: F811
    _, tokenizer = trace_store_and_tokenizer
    calls = []

    async def backend(request):
        calls.append(await request.json())
        if failure == "upstream-502":
            return web.json_response({"error": "upstream failure"}, status=502)
        if failure == "truncated":
            partial = web.StreamResponse(headers={"Content-Length": "100"})
            await partial.prepare(request)
            await partial.write(b"{")
        request.transport.abort()
        return web.Response()

    app = web.Application()
    app.router.add_post("/v1/chat/completions", backend)
    async with TestServer(app) as upstream:
        async with session_proxy(str(upstream.make_url("")), tokenizer) as (server, http, url):
            async with http.post(url + "/v1/chat/completions", json=generation(failure)) as response:
                assert response.status == (502 if failure == "upstream-502" else 500)
            assert len(calls) == 1
            status = await server.request_status()
            assert len(status["active"]) == 1
            assert status["failures"] == {status["active"][0]: "backend_or_trace_unsettled"}
            assert status["pending_backend"] == {}
            await server.seal_requests(2)
            with pytest.raises(RuntimeError, match="Unsettled requests"):
                await server.drain_requests(1)
