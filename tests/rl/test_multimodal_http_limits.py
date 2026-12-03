"""Multimodal HTTP ingress accepts images larger than aiohttp's 1 MiB default."""

import asyncio
from pathlib import Path

import httpx
import pytest
from aiohttp import web
from mini_agent import HarnessSpec, ModelSettings, SequenceLimits
from mini_agent.bridge import SessionBridge
from mini_agent.protocol import HarnessLimits, WorkerRequest

from xtuner.v1.rl.rollout.session_server import SessionServer


@pytest.mark.parametrize("endpoint", ["bridge", "session_server"])
def test_large_multimodal_request_reaches_handler(endpoint, tmp_path: Path):
    async def scenario():
        async def handler(request):
            body = await request.json()
            return web.json_response({"size": len(body["image"])})

        if endpoint == "bridge":
            req = WorkerRequest(
                str(tmp_path),
                "x",
                HarnessSpec("mini_swe"),
                ModelSettings("http://127.0.0.1:1", "s", "test", {}, SequenceLimits(100, 100, 10)),
                HarnessLimits(30, 5),
            )
            bridge = SessionBridge(req, "chat")
            bridge._handle = handler
            async with bridge:
                async with httpx.AsyncClient() as client:
                    response = await client.post(bridge.url + "/v1/chat/completions", json={"image": "x" * 1_100_000})
        else:
            server = SessionServer.__new__(SessionServer)
            server._site = None
            server.host = "127.0.0.1"
            server.port = 0
            server.worker_base_url = "unused"
            server._handle_request = handler
            await server.start()
            try:
                port = server._site._server.sockets[0].getsockname()[1]
                async with httpx.AsyncClient() as client:
                    response = await client.post(
                        f"http://127.0.0.1:{port}/v1/chat/completions", json={"image": "x" * 1_100_000}
                    )
            finally:
                await server.stop()
        assert response.status_code == 200, response.text
        assert response.json()["size"] == 1_100_000

    asyncio.run(scenario())
