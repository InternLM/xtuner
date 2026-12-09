"""Real Bridge HTTP requests with the host/worker body limit."""

import asyncio

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from mini_agent import WorkerRequest
from mini_agent.bridge import SessionBridge
from test_bridge import request


@pytest.mark.parametrize("invalid", [0, -1, True, False, 1.0, "1024", None])
def test_worker_request_rejects_nonpositive_or_noninteger_body_limits(invalid):
    import json
    from dataclasses import asdict, replace

    original = request("http://127.0.0.1")
    with pytest.raises(ValueError, match="max_request_body_bytes must be a positive integer"):
        replace(original, max_request_body_bytes=invalid)
    wire = dict(asdict(original), max_request_body_bytes=invalid)
    with pytest.raises(ValueError, match="max_request_body_bytes must be a positive integer"):
        WorkerRequest.from_json(json.dumps(wire))


@pytest.mark.parametrize(("limit", "status"), [(1024**2, 413), (2 * 1024**2, 200), (None, 200)])
def test_bridge_enforces_wire_body_limit_before_contacting_model(limit, status):
    import json
    from dataclasses import asdict

    async def scenario():
        calls = []

        async def model(req):
            calls.append(await req.json())
            return web.json_response({"id": "accepted", "choices": [{"finish_reason": "stop"}]})

        app = web.Application(client_max_size=4 * 1024**2)
        app.router.add_post("/v1/chat/completions", model)
        async with TestServer(app) as upstream:
            wire = asdict(request(str(upstream.make_url("")).rstrip("/")))
            if limit is None:
                del wire["max_request_body_bytes"]
            else:
                wire["max_request_body_bytes"] = limit
            decoded = WorkerRequest.from_json(json.dumps(wire))
            content = "x" * 1024**2
            async with SessionBridge(decoded, "chat") as bridge, httpx.AsyncClient(trust_env=False) as client:
                reply = await client.post(
                    bridge.url + "/v1/chat/completions",
                    headers={"Authorization": f"Bearer {bridge.token}"},
                    json={"messages": [{"role": "user", "content": content}]},
                )
                assert reply.status_code == status
                if status == 200:
                    assert bridge.observed_request_ids == ["accepted"]
                else:
                    assert bridge.observed_request_ids == []
        assert len(calls) == (status == 200)
        if calls:
            assert calls[0]["messages"][0]["content"] == content

    asyncio.run(scenario())
