"""Internal token collection must not enlarge native Agent responses."""

import asyncio

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from test_session_finish_integration import cpu_ray_and_tokenizer, get_store, session_actor  # noqa: F401


@pytest.mark.parametrize("requested", [False, True], ids=["default", "requested"])
@pytest.mark.parametrize("protocol", ["openai", "anthropic"])
def test_native_http_hides_injected_prompt_ids_and_preserves_real_training_trace(
    cpu_ray_and_tokenizer,  # noqa: F811
    protocol,
    requested,
):
    async def scenario():
        calls = []

        async def backend(request):
            body = await request.json()
            calls.append(body)
            assert body["return_token_ids"] is True
            extensions = {
                "prompt_token_ids": body["input_ids"],
                "output_ids": [2],
                "output_token_logprobs": [[-0.25, 2]],
            }
            if protocol == "anthropic":
                return web.json_response(
                    {
                        "id": "backend",
                        "type": "message",
                        "role": "assistant",
                        "model": "test",
                        "content": [{"type": "text", "text": "ok"}],
                        "stop_reason": "end_turn",
                        "stop_sequence": None,
                        "usage": {"input_tokens": len(body["input_ids"]), "output_tokens": 1},
                        **extensions,
                    }
                )
            return web.json_response(
                {
                    "id": "backend",
                    "model": "test",
                    "prompt_token_ids": extensions["prompt_token_ids"],
                    "choices": [
                        {
                            "message": {"role": "assistant", "content": "ok"},
                            "finish_reason": "stop",
                            "output_ids": [2],
                            "output_token_logprobs": [[-0.25, 2]],
                        }
                    ],
                }
            )

        endpoint = "/v1/messages" if protocol == "anthropic" else "/v1/chat/completions"
        app = web.Application()
        app.router.add_post(endpoint, backend)
        async with (
            TestServer(app) as upstream,
            session_actor(str(upstream.make_url("")), cpu_ray_and_tokenizer) as (server, url),
            ClientSession(trust_env=False) as client,
        ):
            body = {"model": "test", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}
            if requested:
                body["return_token_ids"] = True
            response = await client.post(url + "/sessions/payload" + endpoint, json=body)
            assert response.status == 200, await response.text()
            reply = await response.json()
            await server.finish_agent_session.remote("payload", 2)
            traces = await get_store().export_session.remote("payload", [reply["id"]])
            assert traces[0]["prompt_ids"] == calls[0]["input_ids"]
            assert traces[0]["response_ids"] == [2]
            assert traces[0]["logprobs"][-1] == -0.25
            assert traces[0]["response_model_steps"] == [0]
            assert traces[0]["labels"][-1] == 2
            assert ("prompt_token_ids" in reply) is requested
            if requested:
                assert reply["prompt_token_ids"] == calls[0]["input_ids"]
            await get_store().release_sessions.remote(["payload"])

    asyncio.run(scenario())
