"""Real HTTP bridge requests; only the external model endpoint is
substituted."""

import asyncio
import socket
from contextlib import asynccontextmanager

import httpx
from aiohttp import web
from mini_agent import HarnessLimits, HarnessSpec, ModelSettings, SequenceLimits, WorkerRequest
from mini_agent.bridge import SessionBridge


@asynccontextmanager
async def model_server(handler, endpoint="/v1/chat/completions"):
    app = web.Application()
    app.router.add_post(endpoint, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        await web.SockSite(runner, sock).start()
        try:
            yield "http://127.0.0.1:" + str(sock.getsockname()[1])
        finally:
            await runner.cleanup()


def request(url, **limits):
    return WorkerRequest(
        "/workspace",
        "solve",
        HarnessSpec("mini_swe"),
        ModelSettings(
            url + "/v1",
            "attempt-1",
            "actual-model",
            {"temperature": 1.0, "top_p": 0.8, "top_k": 0, "sampling_seed": 42, "max_tokens": 900},
            SequenceLimits(1000, 1000, 100),
            {"enable_thinking": True},
        ),
        HarnessLimits(30, limits.get("request_seconds", 5)),
    )


def test_chat_enforces_experiment_settings_and_observes_only_completed_response(tmp_path):
    from dataclasses import replace

    key = tmp_path / "model-key"
    key.write_text("model-test-key")
    traceparent = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"

    async def scenario():
        calls = []

        async def model(req):
            assert req.headers["Authorization"] == "Bearer model-test-key"
            assert req.headers["traceparent"] == traceparent
            assert req.headers["tracestate"] == "vendor=value"
            assert req.headers["baggage"] == "xtuner.span_name_path=%5B%22agent%2Frun%22%5D"
            calls.append(await req.json())
            return web.json_response(
                {
                    "id": "leased-turn",
                    "object": "chat.completion",
                    "model": "actual-model",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}
                    ],
                }
            )

        async with model_server(model) as url:
            req = request(url)
            req = replace(
                req,
                model=replace(req.model, api_key_file=str(key)),
                trace_carrier={
                    "Traceparent": traceparent,
                    "Tracestate": "vendor=value",
                    "Authorization": "wrong",
                    "Baggage": "private=drop,xtuner.span_name_path=%5B%22agent%2Frun%22%5D",
                },
            )
            async with SessionBridge(req, "chat") as bridge, httpx.AsyncClient(trust_env=False) as client:
                reply = await client.post(
                    bridge.url + "/v1/chat/completions",
                    headers={"Authorization": "Bearer " + bridge.token},
                    json={
                        "model": "wrong",
                        "messages": [{"role": "user", "content": "hi"}],
                        "temperature": 0,
                        "top_p": 0.2,
                        "max_completion_tokens": 4000,
                        "stream": False,
                    },
                )
                assert reply.status_code == 200
                assert reply.json()["id"] == "leased-turn"
                assert bridge.observed_request_ids == ["leased-turn"]
        assert calls == [
            {
                "model": "actual-model",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": False,
                "session_id": "attempt-1",
                "max_tokens": 100,
                "temperature": 1.0,
                "top_p": 0.8,
                "top_k": 0,
                "seed": 42,
                "chat_template_kwargs": {"enable_thinking": True},
            }
        ]

    asyncio.run(scenario())


def test_unsuccessful_model_reply_latches_failure_and_never_replays_generation():
    async def scenario():
        calls = []

        async def model(req):
            calls.append(await req.json())
            return web.json_response({"id": "unsettled-turn", "choices": [{"finish_reason": "error"}]})

        async with model_server(model) as url, SessionBridge(request(url), "chat") as bridge:
            async with httpx.AsyncClient(trust_env=False) as client:
                for _ in range(2):
                    reply = await client.post(
                        bridge.url + "/v1/chat/completions",
                        headers={"Authorization": "Bearer " + bridge.token},
                        json={"messages": [{"role": "user", "content": "hi"}]},
                    )
                    assert reply.status_code == 502
                    assert reply.json()["error"]["code"] == "model_request_failed"
            assert bridge.observed_request_ids == []
        assert len(calls) == 1

    asyncio.run(scenario())


def test_model_500_latches_original_failure_without_losing_completed_request_history():
    from mini_agent import Failure
    from mini_agent.harness_api import HarnessOutcome

    async def scenario():
        calls = []

        async def model(req):
            calls.append(await req.json())
            if len(calls) == 1:
                return web.json_response({"id": "real-first-turn", "choices": [{"finish_reason": "stop"}]})
            return web.json_response({"id": "not-a-complete-reply", "error": "model failed"}, status=500)

        async with model_server(model) as url, SessionBridge(request(url), "chat") as bridge:
            async with httpx.AsyncClient(trust_env=False) as client:
                replies = []
                for _ in range(3):
                    replies.append(
                        await client.post(
                            bridge.url + "/v1/chat/completions",
                            headers={"Authorization": "Bearer " + bridge.token},
                            json={"messages": []},
                        )
                    )
                assert [reply.status_code for reply in replies] == [200, 502, 502]
                assert replies[1].json() == replies[2].json()
                assert replies[1].json()["error"]["code"] == "model_request_failed"
            assert len(calls) == 2 and bridge.observed_request_ids == ["real-first-turn"]
            failure = bridge.finalize_report(HarnessOutcome("Submitted"))
            assert isinstance(failure, Failure) and failure is bridge.stop and failure.code == "MODEL_REQUEST_FAILED"

    asyncio.run(scenario())


def test_context_rejection_preserves_completed_turns_but_cannot_invent_first_turn():
    from mini_agent import AgentReport, Failure
    from mini_agent.harness_api import HarnessOutcome

    async def scenario(completed_turns):
        calls = []

        async def model(req):
            calls.append(await req.json())
            if len(calls) <= completed_turns:
                return web.json_response({"id": "completed-turn", "choices": [{"finish_reason": "length"}]})
            return web.json_response(
                {"error": {"message": "Input length (1100) must be smaller than the model context length (1000)."}},
                status=400,
            )

        async with model_server(model) as url, SessionBridge(request(url), "chat") as bridge:
            async with httpx.AsyncClient(trust_env=False) as client:
                for _ in range(completed_turns + 1):
                    reply = await client.post(
                        bridge.url + "/v1/chat/completions",
                        headers={"Authorization": "Bearer " + bridge.token},
                        json={"messages": [{"role": "user", "content": "long"}]},
                    )
                assert reply.status_code == 400
                assert reply.json()["error"]["code"] == "context_length_exceeded"
            report = bridge.finalize_report(HarnessOutcome("MaxTurns"))
            if completed_turns:
                assert report == AgentReport("ContextLimit", None, ["completed-turn"])
            else:
                assert isinstance(report, Failure) and report.code == "CONTEXT_LIMIT"

    for completed_turns in (0, 1):
        asyncio.run(scenario(completed_turns))


def test_invalid_client_body_is_a_protocol_failure_without_a_model_request():
    async def scenario():
        calls = []

        async def model(req):
            calls.append(await req.json())
            return web.json_response({"id": "should-not-run", "choices": [{"finish_reason": "stop"}]})

        async with model_server(model) as url, SessionBridge(request(url), "chat") as bridge:
            async with httpx.AsyncClient(trust_env=False) as client:
                reply = await client.post(
                    bridge.url + "/v1/chat/completions",
                    headers={"Authorization": "Bearer " + bridge.token},
                    json=["unsupported"],
                )
                assert reply.status_code == 400
                assert reply.json()["error"]["code"] == "protocol_unsupported"
            assert calls == []
            assert bridge.observed_request_ids == []

    asyncio.run(scenario())
