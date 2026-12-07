"""Multimodal HTTP ingress accepts images larger than aiohttp's 1 MiB default."""

import asyncio
import base64
import io

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from mini_agent import HarnessSpec, ModelSettings, SequenceLimits
from mini_agent.bridge import SessionBridge
from mini_agent.protocol import HarnessLimits, WorkerRequest
from PIL import Image
from test_session_finish_integration import cpu_ray_and_tokenizer, session_actor  # noqa: F401


@pytest.mark.parametrize("via_bridge", [False, True], ids=["session_server", "bridge"])
def test_large_multimodal_request_reaches_backend(via_bridge, cpu_ray_and_tokenizer, tmp_path):  # noqa: F811
    async def scenario():
        with Image.new("RGB", (600, 600)) as image, io.BytesIO() as buf:
            image.save(buf, format="PNG", compress_level=0)
            uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
        assert len(uri) > 1024 * 1024
        messages = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": uri}}]}]

        async def backend(request):
            body = await request.json()
            assert body["messages"] == messages
            return web.json_response(
                {
                    "id": "external-id",
                    "prompt_token_ids": [1, 99, 2],
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                            "output_ids": [3],
                            "output_token_logprobs": [[-0.25, 3]],
                        }
                    ],
                }
            )

        path = "/v1/chat/completions"
        app = web.Application(client_max_size=2 * 1024 * 1024)
        app.router.add_post(path, backend)
        sid = f"large-image-{via_bridge}"
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("/")), cpu_ray_and_tokenizer) as (actor, url),
            ClientSession(trust_env=False) as client,
        ):
            payload = {"model": "test", "session_id": sid, "messages": messages}
            if via_bridge:
                req = WorkerRequest(
                    str(tmp_path),
                    "x",
                    HarnessSpec("mini_swe"),
                    ModelSettings(url, sid, "test", {}, SequenceLimits(100, 100, 10)),
                    HarnessLimits(30, 5),
                )
                async with SessionBridge(req, "chat") as bridge:
                    async with client.post(
                        bridge.url + path, json=payload, headers={"Authorization": f"Bearer {bridge.token}"}
                    ) as response:
                        assert response.status == 200, await response.text()
                        assert bridge.observed_request_ids == [(await response.json())["id"]]
            else:
                async with client.post(url + path, json=payload) as response:
                    assert response.status == 200, await response.text()
                    assert (await response.json())["id"] != "external-id"
            await actor.finish_agent_session.remote(sid, 2)

    asyncio.run(scenario())
