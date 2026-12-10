"""Real loopback requests through the configured session HTTP entrypoints."""

import json
import socket

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pydantic import ValidationError
from test_session_server_connector_errors import (  # noqa: F401
    generation,
    session_proxy,
    successful_reply,
    trace_store_and_tokenizer,
)

from xtuner.v1.rl.rollout import proxy_manager
from xtuner.v1.rl.rollout.affinity_router import SessionAffinityRouter
from xtuner.v1.rl.rollout.session_server import SessionServer, SessionServerActor
from xtuner.v1.rl.rollout.worker import RolloutConfig


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.0])
def test_session_http_rejects_invalid_size_before_startup(limit):
    with pytest.raises(ValueError, match="client_max_size must be a positive integer"):
        SessionServer("http://127.0.0.1:1", "unused", client_max_size=limit)
    with pytest.raises(ValueError, match="client_max_size must be a positive integer"):
        SessionServerActor("http://127.0.0.1:1", "unused", "127.0.0.1", 0, 2, client_max_size=limit)
    with pytest.raises(ValueError, match="client_max_size must be a positive integer"):
        SessionAffinityRouter("127.0.0.1", client_max_size=limit)
    with pytest.raises(ValidationError, match="session_http_max_body_bytes"):
        RolloutConfig(model_path="unused", context_length=2048, session_http_max_body_bytes=limit)


@pytest.mark.asyncio
@pytest.mark.parametrize("via_router", [False, True], ids=["server", "router"])
@pytest.mark.parametrize(("limit", "expected"), [(1024**2, 413), (2 * 1024**2, 200), (None, 200)])
async def test_configured_session_http_limit_precedes_model_and_admission(
    trace_store_and_tokenizer,  # noqa: F811
    monkeypatch,
    via_router,
    limit,
    expected,
):
    _, tokenizer = trace_store_and_tokenizer
    calls = []
    registrations = []
    body = generation(f"body-{via_router}-{limit}")
    body["padding"] = "x" * 1024**2

    async def backend(request):
        calls.append(await request.json())
        return successful_reply()

    app = web.Application(client_max_size=4 * 1024**2)
    app.router.add_post("/v1/chat/completions", backend)
    config_options = {} if limit is None else {"session_http_max_body_bytes": limit}
    config = RolloutConfig(
        model_path="unused",
        model_name="local-limit-test",
        context_length=2048,
        session_affinity=via_router,
        routed_proxy_url="http://127.0.0.1",
        routed_proxy_admin_url="http://127.0.0.1",
        **config_options,
    )
    assert config.session_http_max_body_bytes == (16 * 1024**2 if limit is None else limit)
    # Keep the downstream server unconstrained by the test cap when exercising Router.
    server_options = {"client_max_size": config.session_http_max_body_bytes} if limit and not via_router else {}
    monkeypatch.setattr(proxy_manager.ray.util, "get_node_ip_address", lambda: "127.0.0.1")
    monkeypatch.setattr(proxy_manager, "register_to_routedapiproxy", lambda *args: registrations.append(args[-1]))
    monkeypatch.setattr(proxy_manager, "delete_from_routedapiproxy", lambda *_: None)

    async with TestServer(app) as backend_server:
        async with session_proxy(str(backend_server.make_url("")), tokenizer, **server_options) as (server, http, url):
            manager = None
            try:
                if via_router:
                    manager = proxy_manager.RolloutProxyManager(config)
                    manager.replace_registered_session_urls([url])
                    (url,) = registrations
                async with http.post(url + "/v1/chat/completions", json=body) as response:
                    assert response.status == expected, await response.text()
                assert len(calls) == (expected == 200)
                if calls:
                    assert calls[0]["padding"] == body["padding"]
                state = await server.request_status()
                assert state["active"] == [] and state["failures"] == state["pending_backend"] == {}
                await server.seal_requests(2)
                await server.drain_requests(1)
            finally:
                if manager is not None:
                    manager.close()


@pytest.mark.asyncio
async def test_anthropic_connector_error_preserves_native_json_and_observability(
    trace_store_and_tokenizer,  # noqa: F811
    tmp_path,
):
    _, tokenizer = trace_store_and_tokenizer
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
        async with session_proxy(
            f"http://127.0.0.1:{port}", tokenizer, observation_dir=str(tmp_path), run_id="connector-test"
        ) as (server, http, url):
            async with http.post(
                url + "/sessions/claude-connector/v1/messages",
                json={"model": "test", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 16},
            ) as response:
                assert response.status == 502, await response.text()
                assert await response.json() == {
                    "type": "error",
                    "error": {"type": "internal_server_error", "message": "Upstream connection failed"},
                }
            state = await server.request_status()
            assert state["active"] == [] and state["failures"] == state["pending_backend"] == {}
            await server.seal_requests(2)
            await server.drain_requests(1)
    (event,) = [
        row
        for f in tmp_path.glob("events.*.jsonl")
        for line in f.read_text().splitlines()
        if (row := json.loads(line))["event"] == "model_request"
    ]
    assert event["session_id"] == "claude-connector"
    data = event["data"]
    assert data["status"] == "failed" and data["http_status"] == 502
    assert data["request_id"].startswith("chatcmpl-")
    assert data["backend_ended"] is True and data["trace_committed"] is False
