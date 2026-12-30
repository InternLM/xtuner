"""Real HTTP bridge requests; only the external model endpoint is substituted.

- TestAnthropicContextLimitRecovery
  - test_context_limit_allows_compact_and_continues_to_complete
  - test_unrecovered_context_limit_settles_with_or_without_history
  - test_real_failure_after_context_limit_latches_and_blocks_followup
- TestSamplingPenaltyAlignment
  - test_strips_client_penalty_and_min_p_fields_when_experiment_omits_repetition_penalty
  - test_forwards_experiment_repetition_penalty_and_overrides_client_penalties
"""

import asyncio
import json
import socket
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from mini_agent import HarnessLimits, HarnessSpec, ModelSettings, SequenceLimits, WorkerRequest
from mini_agent.bridge import SessionBridge


@pytest.mark.parametrize("upstream_status", [200, 503])
def test_anthropic_count_is_authenticated_and_independent_of_generation(upstream_status):
    async def scenario():
        calls = []

        async def upstream(req):
            calls.append((req.path, await req.json(), req.headers.get("anthropic-version")))
            if req.path.endswith("count_tokens"):
                return web.json_response(
                    {"input_tokens": 7}
                    if upstream_status == 200
                    else {"type": "error", "error": {"type": "api_error", "message": "offline"}},
                    status=upstream_status,
                )
            return web.json_response({"id": "generation", "type": "message", "stop_reason": "end_turn"})

        app = web.Application()
        app.router.add_post("/v1/messages/count_tokens", upstream)
        app.router.add_post("/v1/messages", upstream)
        async with (
            TestServer(app) as server,
            SessionBridge(request(str(server.make_url("")).rstrip("/")), "anthropic") as bridge,
        ):
            async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
                endpoint = bridge.url + "/v1/messages/count_tokens"
                auth = {"x-api-key": bridge.token, "anthropic-version": "2023-06-01"}
                assert (await client.post(endpoint, json={})).status_code == 401
                for body in ([], None):
                    response = await client.post(endpoint, headers=auth, content="[" if body is None else "[]")
                    assert response.status_code == 400
                async with bridge.lock:  # Counting must bypass the generation lock and stop latch.
                    response = await client.post(
                        endpoint,
                        headers=auth,
                        json={
                            "model": "wrong",
                            "session_id": "wrong",
                            "messages": [{"role": "user", "content": "hi"}],
                            "thinking": {"type": "disabled"},
                            "temperature": 0.2,
                        },
                    )
                assert response.status_code == upstream_status
                if upstream_status == 200:
                    assert response.json() == {"input_tokens": 7}
                assert bridge.stop is None and bridge.observed_request_ids == []
                assert len(calls) == 1
                body = calls[0][1]
                assert body["model"] == "actual-model" and body["session_id"] == "attempt-1"
                assert body["thinking"] == {"type": "enabled"} and body["temperature"] == 0.2
                assert calls[0][2] == "2023-06-01"
                assert (await client.post(bridge.url + "/v1/unknown", headers=auth, json={})).status_code == 404
                generated = await client.post(bridge.url + "/v1/messages", headers=auth, json={"messages": []})
                assert generated.status_code == 200
                assert bridge.observed_request_ids == ["generation"] and bridge.stop is None

    asyncio.run(scenario())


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


@pytest.mark.parametrize("template", [{}, {"unsupported": True}])
def test_anthropic_preserves_unspecified_thinking_and_rejects_unrepresentable_template(template):
    from dataclasses import replace

    from mini_agent import Failure

    async def scenario():
        calls = []

        async def model(req):
            calls.append(await req.json())
            return web.json_response({"id": "native", "type": "message", "stop_reason": "end_turn"})

        async with model_server(model, "/v1/messages") as url:
            req = request(url)
            req = replace(req, model=replace(req.model, template=template))
            async with SessionBridge(req, "anthropic") as bridge:
                reply = await bridge.generate({"messages": [], "thinking": {"type": "disabled"}})
                if template:
                    assert isinstance(reply, Failure) and reply.code == "PROTOCOL_UNSUPPORTED"
                    assert calls == [] and bridge.observed_request_ids == []
                else:
                    assert isinstance(reply, dict)
                    assert calls[0]["thinking"] == {"type": "disabled"}

    asyncio.run(scenario())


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
            failure = bridge.finalize_report(HarnessOutcome("Complete"))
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


def test_anthropic_uses_native_fields_auth_and_terminal_semantics():
    async def scenario():
        calls = []

        async def model(req):
            calls.append(await req.json())
            return web.json_response(
                {
                    "id": "leased-anthropic",
                    "type": "message",
                    "role": "assistant",
                    "model": "actual-model",
                    "content": [{"type": "text", "text": "done"}],
                    "stop_reason": "max_tokens",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 2, "output_tokens": 1},
                }
            )

        async with model_server(model, "/v1/messages") as url, SessionBridge(request(url), "anthropic") as bridge:
            async with httpx.AsyncClient(trust_env=False) as client:
                response = await client.post(
                    bridge.url + "/v1/messages",
                    headers={"x-api-key": bridge.token},
                    json={
                        "model": "wrong",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 999,
                        "temperature": 0,
                    },
                )
                assert response.status_code == 200, response.text
                assert response.json()["stop_reason"] == "max_tokens"
            assert bridge.observed_request_ids == ["leased-anthropic"]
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
                "thinking": {"type": "enabled"},
            }
        ]

    asyncio.run(scenario())


def test_native_sse_returns_committed_text_and_tool_blocks_without_another_model_call():
    async def scenario(protocol):
        calls = []

        async def model(req):
            calls.append(await req.json())
            if protocol == "anthropic":
                return web.json_response(
                    {
                        "id": "leased",
                        "type": "message",
                        "role": "assistant",
                        "model": "test",
                        "content": [
                            {"type": "text", "text": "working"},
                            {"type": "tool_use", "id": "call-1", "name": "bash", "input": {"command": "pwd"}},
                        ],
                        "stop_reason": "tool_use",
                        "stop_sequence": None,
                        "usage": {"input_tokens": 2, "output_tokens": 1},
                    }
                )
            return web.json_response(
                {
                    "id": "leased",
                    "model": "test",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "working",
                                "tool_calls": [
                                    {
                                        "id": "call-1",
                                        "type": "function",
                                        "function": {"name": "bash", "arguments": '{"command":"pwd"}'},
                                    }
                                ],
                            },
                        }
                    ],
                }
            )

        endpoint = "/v1/messages" if protocol == "anthropic" else "/v1/chat/completions"
        async with model_server(model, endpoint) as url, SessionBridge(request(url), protocol) as bridge:
            async with httpx.AsyncClient(trust_env=False) as client:
                response = await client.post(
                    bridge.url + endpoint,
                    headers={"Authorization": "Bearer " + bridge.token},
                    json={
                        "model": "test",
                        "max_tokens": 100,
                        "stream": True,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
            assert response.headers["content-type"].startswith("text/event-stream")
            frames = [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ") and line != "data: [DONE]"
            ]
            if protocol == "anthropic":
                assert frames[0]["type"] == "message_start" and frames[-1]["type"] == "message_stop"
                assert any(frame.get("delta", {}).get("partial_json") == '{"command": "pwd"}' for frame in frames)
            else:
                assert frames[-1]["choices"][0]["finish_reason"] == "tool_calls"
                assert (
                    frames[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] == '{"command":"pwd"}'
                )
                assert response.text.endswith("data: [DONE]\n\n")
            assert bridge.observed_request_ids == ["leased"]
        assert len(calls) == 1 and calls[0]["stream"] is False

    for protocol in ["chat", "anthropic"]:
        asyncio.run(scenario(protocol))


@pytest.mark.parametrize("status", [200, 400, 503])
def test_anthropic_stream_keeps_one_generation_alive_until_its_reply(monkeypatch, status):
    # Anthropic 流式请求等待期间发 ping；已开始流以 error event 交付 400/503，400 放行后续请求，503 仍锁存。
    from mini_agent import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_ANTHROPIC_PING_INTERVAL_SECONDS", 0.01)

    async def scenario():
        deliver = asyncio.Event()
        calls = []

        async def model(req):
            calls.append(await req.json())
            await deliver.wait()
            if status != 200:
                message = "context_length_exceeded" if status == 400 else "offline"
                return web.json_response({"error": {"message": message}}, status=status)
            return web.json_response(
                {
                    "id": "first",
                    "type": "message",
                    "content": [{"type": "text", "text": "done"}],
                    "stop_reason": "end_turn",
                }
            )

        async with model_server(model, "/v1/messages") as url, SessionBridge(request(url), "anthropic") as bridge:
            async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
                endpoint = bridge.url + "/v1/messages"
                headers = {"x-api-key": bridge.token}
                try:
                    async with client.stream("POST", endpoint, headers=headers, json={"stream": True}) as response:
                        assert response.status_code == 200 and response.headers["content-type"] == "text/event-stream"
                        lines = response.aiter_lines()
                        assert await anext(lines) == "event: ping"
                        assert json.loads((await anext(lines))[6:]) == {"type": "ping"}
                        assert not bridge.observed_request_ids
                        deliver.set()
                        frames = [json.loads(line[6:]) async for line in lines if line.startswith("data: ")]
                finally:
                    deliver.set()
                frames = [frame for frame in frames if frame["type"] != "ping"]
                if status == 200:
                    assert frames[0]["type"] == "message_start" and frames[-1]["type"] == "message_stop"
                    assert bridge.observed_request_ids == ["first"]
                else:
                    assert len(frames) == 1 and frames[0]["type"] == "error"
                    assert frames[0]["error"]["type"] == ("invalid_request_error" if status == 400 else "api_error")
                    if status == 400:
                        assert frames[0]["error"]["message"] == "prompt is too long"
                    assert bridge.observed_request_ids == []
                    retry = await client.post(endpoint, headers=headers, json={})
                    assert retry.status_code == (400 if status == 400 else 502)
                    if status == 400:
                        assert retry.json()["error"]["message"] == "prompt is too long"
            assert len(calls) == (2 if status == 400 else 1)
            assert all(call["stream"] is False for call in calls)
            bridge.raise_if_crashed()

    asyncio.run(scenario())


def test_anthropic_stream_disconnect_waits_for_original_generation(monkeypatch):
    from mini_agent import bridge as bridge_module

    monkeypatch.setattr(bridge_module, "_ANTHROPIC_PING_INTERVAL_SECONDS", 0.01)

    async def scenario():
        deliver = asyncio.Event()
        calls = []

        async def model(req):
            calls.append(await req.json())
            await deliver.wait()
            return web.json_response(
                {
                    "id": f"reply-{len(calls)}",
                    "type": "message",
                    "content": [{"type": "text", "text": "done"}],
                    "stop_reason": "end_turn",
                }
            )

        async with model_server(model, "/v1/messages") as url, SessionBridge(request(url), "anthropic") as bridge:
            async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
                endpoint = bridge.url + "/v1/messages"
                headers = {"x-api-key": bridge.token}
                try:
                    async with client.stream("POST", endpoint, headers=headers, json={"stream": True}) as response:
                        assert await anext(response.aiter_lines()) == "event: ping"
                    # Let the bridge attempt another heartbeat after the client has closed the response.
                    await asyncio.sleep(0.05)
                finally:
                    deliver.set()
                response = await client.post(endpoint, headers=headers, json={})
                assert response.status_code == 200 and response.json()["id"] == "reply-2"
            assert len(calls) == 2 and bridge.observed_request_ids == ["reply-1", "reply-2"]
            bridge.raise_if_crashed()

    asyncio.run(scenario())


def test_responses_stream_tool_output_and_previous_response_keep_original_ids():
    from openai import AsyncOpenAI

    async def scenario():
        calls = []

        async def model(req):
            calls.append(await req.json())
            message = {"role": "assistant", "content": "done"}
            if len(calls) == 1:
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "bash", "arguments": '{"command":"pwd"}'},
                        }
                    ],
                }
            return web.json_response(
                {
                    "id": f"leased-{len(calls)}",
                    "model": "actual-model",
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": "tool_calls" if len(calls) == 1 else "stop"}
                    ],
                }
            )

        async with model_server(model) as url, SessionBridge(request(url), "responses") as bridge:
            async with AsyncOpenAI(base_url=bridge.url + "/v1", api_key=bridge.token, max_retries=0) as client:
                stream = await client.responses.create(
                    model="wrong",
                    input="run pwd",
                    stream=True,
                    tools=[
                        {
                            "type": "function",
                            "name": "bash",
                            "description": "execute bash",
                            "parameters": {
                                "type": "object",
                                "properties": {"command": {"type": "string"}},
                                "required": ["command"],
                            },
                        }
                    ],
                )
                events = [event async for event in stream]
                response = events[-1].response
                assert events[-1].type == "response.completed"
                assert response.id == "leased-1" and response.output[0].call_id == "call-1"
                assert response.output[0].arguments == '{"command":"pwd"}'
                result = await client.responses.create(
                    model="wrong",
                    previous_response_id=response.id,
                    input=[{"type": "function_call_output", "call_id": "call-1", "output": "/workspace"}],
                )
                assert result.id == "leased-2" and result.output_text == "done"
            assert bridge.observed_request_ids == ["leased-1", "leased-2"]
        assert calls[0]["messages"] == [{"role": "user", "content": "run pwd"}]
        assert calls[1]["messages"][1]["tool_calls"][0]["id"] == "call-1"
        assert calls[1]["messages"][2] == {"role": "tool", "tool_call_id": "call-1", "content": "/workspace"}
        assert all(call["stream"] is False and call["max_tokens"] == 100 for call in calls)

    asyncio.run(scenario())


def test_responses_instructions_do_not_accumulate_or_leak_to_previous_response_continuations():
    async def scenario():
        calls = []

        async def model(req):
            calls.append(await req.json())
            return web.json_response(
                {
                    "id": f"r{len(calls)}",
                    "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                }
            )

        async with model_server(model) as url, SessionBridge(request(url), "responses") as bridge:
            async with httpx.AsyncClient(trust_env=False) as client:
                previous = None
                for instruction in ("first", "second", None):
                    body = {"input": "hi", "previous_response_id": previous}
                    if instruction:
                        body["instructions"] = instruction
                    result = await client.post(
                        bridge.url + "/v1/responses", json=body, headers={"Authorization": "Bearer " + bridge.token}
                    )
                    assert result.status_code == 200, result.text
                    previous = result.json()["id"]
        assert [message["content"] for message in calls[0]["messages"] if message["role"] == "system"] == ["first"]
        assert [message["content"] for message in calls[1]["messages"] if message["role"] == "system"] == ["second"]
        assert not any(message["role"] == "system" for message in calls[2]["messages"])

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("patch", "restore"),
    [
        ({"replace_all": False}, True),
        ({"replace_all": True}, False),
        ({"replace_all": 0}, False),
        ({"replace_all": False, "new_string": "return 43"}, False),
        ({"replace_all": False, "unexpected": "keep"}, False),
    ],
)
def test_anthropic_replay_preserves_generated_tool_input_when_cli_fills_schema_defaults(patch, restore):
    original = {
        "type": "tool_use",
        "id": "toolu_edit",
        "name": "Edit",
        "input": {"file_path": "example.py", "old_string": "return 41", "new_string": "return 42"},
    }
    thinking = {"type": "thinking", "thinking": "Edit the fixture.", "signature": "lmdeploy-local"}
    tools = [
        {
            "name": "Edit",
            "input_schema": {
                "type": "object",
                "required": ["file_path", "old_string", "new_string"],
                "properties": {"replace_all": {"type": "boolean", "default": False}},
            },
        }
    ]

    async def scenario():
        requests = []

        async def model(req):
            requests.append(await req.json())
            return web.json_response(
                {
                    "id": f"reply-{len(requests)}",
                    "type": "message",
                    "stop_reason": "tool_use" if len(requests) == 1 else "end_turn",
                    "content": [thinking, original] if len(requests) == 1 else [{"type": "text", "text": "done"}],
                }
            )

        async with model_server(model, "/v1/messages") as url, SessionBridge(request(url), "anthropic") as bridge:
            first = {"role": "user", "content": "Fix the fixture."}
            reply = await bridge.generate({"messages": [first], "tools": tools})
            assert reply["content"] == [thinking, original]
            echoed = {**original, "input": {**original["input"], **patch}}
            result = {"type": "tool_result", "tool_use_id": original["id"], "content": "Edited."}
            payload = {
                "messages": [
                    first,
                    {"role": "assistant", "content": [thinking, echoed]},
                    {"role": "user", "content": [result, {"type": "text", "text": "Check the edit."}]},
                ],
                "tools": tools,
            }
            await bridge.generate(payload)
            await bridge.generate(payload)
            for request_data in requests[1:]:
                assert request_data["messages"][1]["content"] == [thinking, original if restore else echoed]
                assert request_data["messages"][-1] == payload["messages"][-1]
            assert payload["messages"][1]["content"] == [thinking, echoed]

    asyncio.run(scenario())


def test_anthropic_replay_restores_no_default_tool_key_order_and_rejects_changed_inputs():
    bridge = SessionBridge.__new__(SessionBridge)
    bridge.anthropic_tool_inputs = {}
    tools = [
        {
            "name": "Write",
            "input_schema": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {"type": "string"},
                    "content": {"type": "string"},
                    "meta": {"type": "object"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    ]
    original = {
        "content": "line1",
        "meta": {"z": 1, "a": 2},
        "tags": ["b", "a"],
        "file_path": "/app/notes.md",
    }
    bridge._remember_anthropic_tool_inputs(
        {"tools": tools},
        {"content": [{"type": "tool_use", "id": "call_write", "name": "Write", "input": original}]},
    )
    assert ("call_write", "Write") in bridge.anthropic_tool_inputs

    def restored_input(tool_id: str, name: str, input_value: dict[str, Any]) -> dict[str, Any]:
        body: dict[str, Any] = {
            "messages": [
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": tool_id, "name": name, "input": input_value}],
                }
            ]
        }
        bridge._restore_anthropic_tool_inputs(body)
        return body["messages"][0]["content"][0]["input"]

    echoed = {"file_path": "/app/notes.md", "tags": ["b", "a"], "meta": {"a": 2, "z": 1}, "content": "line1"}
    restored = restored_input("call_write", "Write", echoed)
    assert list(restored) == ["content", "meta", "tags", "file_path"]
    assert list(restored["meta"]) == ["z", "a"]
    edited = {**echoed, "content": "modified"}
    assert list(restored_input("call_write", "Write", edited)) == list(echoed)
    swapped = {**echoed, "tags": ["a", "b"]}
    assert restored_input("call_write", "Write", swapped)["tags"] == ["a", "b"]
    assert list(restored_input("call_other", "Write", {**echoed})) == list(echoed)


def test_anthropic_replay_restores_explicit_default_tool_key_order_over_http():
    original_input = {
        "replace_all": False,
        "file_path": "example.py",
        "new_string": "return 42",
        "old_string": "return 41",
    }
    original = {"type": "tool_use", "id": "toolu_edit_explicit", "name": "Edit", "input": original_input}
    reordered = {
        **original,
        "input": {
            "replace_all": False,
            "file_path": "example.py",
            "old_string": "return 41",
            "new_string": "return 42",
        },
    }
    tools = [
        {
            "name": "Edit",
            "input_schema": {
                "type": "object",
                "required": ["file_path", "old_string", "new_string"],
                "properties": {"replace_all": {"type": "boolean", "default": False}},
            },
        }
    ]

    async def scenario():
        requests = []

        async def model(req):
            requests.append(await req.json())
            return web.json_response(
                {
                    "id": f"reply-{len(requests)}",
                    "type": "message",
                    "stop_reason": "tool_use" if len(requests) == 1 else "end_turn",
                    "content": [original] if len(requests) == 1 else [{"type": "text", "text": "done"}],
                }
            )

        async with model_server(model, "/v1/messages") as url, SessionBridge(request(url), "anthropic") as bridge:
            first = {"role": "user", "content": "Fix the fixture."}
            await bridge.generate({"messages": [first], "tools": tools})
            payload = {
                "messages": [
                    first,
                    {"role": "assistant", "content": [reordered]},
                    {
                        "role": "user",
                        "content": [{"type": "tool_result", "tool_use_id": original["id"], "content": "ok"}],
                    },
                ],
                "tools": tools,
            }
            await bridge.generate(payload)
            forwarded_input = requests[1]["messages"][1]["content"][0]["input"]
            assert list(forwarded_input) == ["replace_all", "file_path", "new_string", "old_string"]
            assert list(payload["messages"][1]["content"][0]["input"]) == [
                "replace_all",
                "file_path",
                "old_string",
                "new_string",
            ]

    asyncio.run(scenario())


def _anthropic_message(request_id: str, text: str = "ok") -> web.Response:
    return web.json_response(
        {
            "id": request_id,
            "type": "message",
            "role": "assistant",
            "model": "actual-model",
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 2, "output_tokens": 1},
        }
    )


def _lmdeploy_context_limit_400() -> web.Response:
    return web.json_response(
        {
            "type": "error",
            "error": {
                "type": "invalid_request_error",
                "message": "Input length (262150) must be smaller than the model context length (262144).",
            },
        },
        status=400,
    )


class TestAnthropicContextLimitRecovery:
    """Anthropic 上下文超长：返回 prompt is too long，放行压缩续跑，未恢复时结算，真失败仍锁存。"""

    def test_context_limit_allows_compact_and_continues_to_complete(self):
        # Anthropic 完整成功后遇真实 LMDeploy 400，改写文案并放行摘要与新分支直到 Complete。
        from mini_agent import AgentReport
        from mini_agent.harness_api import HarnessOutcome

        async def scenario():
            calls = []

            async def model(req):
                body = await req.json()
                calls.append(body["messages"])
                turn = len(calls)
                if turn == 2:
                    return _lmdeploy_context_limit_400()
                return _anthropic_message(f"msg_{turn}", text=f"reply-{turn}")

            async with model_server(model, "/v1/messages") as url, SessionBridge(request(url), "anthropic") as bridge:
                async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
                    endpoint = bridge.url + "/v1/messages"
                    headers = {"x-api-key": bridge.token}
                    sequence = [
                        [{"role": "user", "content": "turn-1"}],
                        [{"role": "user", "content": "turn-2-too-long"}],
                        [{"role": "user", "content": "compact-summary"}],
                        [{"role": "user", "content": "new-branch-with-summary"}],
                    ]
                    replies = [
                        await client.post(endpoint, headers=headers, json={"messages": messages})
                        for messages in sequence
                    ]
                assert [reply.status_code for reply in replies] == [200, 400, 200, 200]
                assert replies[1].json() == {
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": "prompt is too long"},
                }
                assert calls == sequence
                assert bridge.finalize_report(HarnessOutcome("Complete", "done")) == AgentReport(
                    "Complete", "done", ["msg_1", "msg_3", "msg_4"]
                )

        asyncio.run(scenario())

    @pytest.mark.parametrize(("completed_turns", "rejections"), [(1, 1), (1, 2), (0, 1)])
    def test_unrecovered_context_limit_settles_with_or_without_history(self, completed_turns, rejections):
        # Anthropic 遇单次或连续 400 后直接退出：有历史时结算 ContextLimit，首轮超长返回 CONTEXT_LIMIT。
        from mini_agent import AgentReport, Failure
        from mini_agent.harness_api import HarnessOutcome

        async def scenario():
            calls = []

            async def model(req):
                calls.append(await req.json())
                if len(calls) <= completed_turns:
                    return _anthropic_message(f"msg_{len(calls)}")
                return _lmdeploy_context_limit_400()

            async with model_server(model, "/v1/messages") as url, SessionBridge(request(url), "anthropic") as bridge:
                async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
                    endpoint = bridge.url + "/v1/messages"
                    headers = {"x-api-key": bridge.token}
                    replies = [
                        await client.post(
                            endpoint, headers=headers, json={"messages": [{"role": "user", "content": f"req-{i}"}]}
                        )
                        for i in range(completed_turns + rejections)
                    ]
                assert len(calls) == completed_turns + rejections
                assert [reply.status_code for reply in replies] == [200] * completed_turns + [400] * rejections
                for rejected in replies[completed_turns:]:
                    assert rejected.json() == {
                        "type": "error",
                        "error": {"type": "invalid_request_error", "message": "prompt is too long"},
                    }
                report = bridge.finalize_report(HarnessOutcome("MaxTurns"))
                if completed_turns:
                    assert report == AgentReport("ContextLimit", None, ["msg_1"])
                else:
                    assert isinstance(report, Failure)
                    assert (report.code, report.phase) == ("CONTEXT_LIMIT", "model")

        asyncio.run(scenario())

    @pytest.mark.parametrize("failure_kind", ["upstream_500", "invalid_json"])
    def test_real_failure_after_context_limit_latches_and_blocks_followup(self, failure_kind):
        # Anthropic 超长后若后续出现上游 500 或客户端坏 JSON，必须覆写并锁存真实 Failure 且阻断后续转发。
        from mini_agent import Failure
        from mini_agent.harness_api import HarnessOutcome

        async def scenario():
            calls = []

            async def model(req):
                calls.append(await req.json())
                if len(calls) == 1:
                    return _anthropic_message("msg_1")
                if len(calls) == 2:
                    return _lmdeploy_context_limit_400()
                return web.json_response(
                    {"type": "error", "error": {"type": "api_error", "message": "upstream failed"}}, status=500
                )

            async with model_server(model, "/v1/messages") as url, SessionBridge(request(url), "anthropic") as bridge:
                async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
                    endpoint = bridge.url + "/v1/messages"
                    headers = {"x-api-key": bridge.token}
                    first = await client.post(
                        endpoint, headers=headers, json={"messages": [{"role": "user", "content": "1"}]}
                    )
                    too_long = await client.post(
                        endpoint, headers=headers, json={"messages": [{"role": "user", "content": "2"}]}
                    )
                    if failure_kind == "invalid_json":
                        failed = await client.post(endpoint, headers=headers, content="{")
                    else:
                        failed = await client.post(
                            endpoint, headers=headers, json={"messages": [{"role": "user", "content": "3"}]}
                        )
                    followup = await client.post(
                        endpoint, headers=headers, json={"messages": [{"role": "user", "content": "4"}]}
                    )
                assert first.status_code == 200
                assert too_long.status_code == 400 and too_long.json()["error"]["message"] == "prompt is too long"
                expected_status = 400 if failure_kind == "invalid_json" else 502
                assert failed.status_code == expected_status
                assert followup.status_code == expected_status
                assert followup.json() == failed.json()
                if failure_kind == "invalid_json":
                    assert failed.json()["error"]["message"] == "invalid JSON body"
                    assert len(calls) == 2
                else:
                    assert failed.json()["error"]["type"] == "api_error"
                    assert len(calls) == 3
                report = bridge.finalize_report(HarnessOutcome("Complete"))
                assert isinstance(report, Failure)
                expected_code = "PROTOCOL_INVALID_JSON" if failure_kind == "invalid_json" else "MODEL_REQUEST_FAILED"
                assert report.code == expected_code
                assert bridge.observed_request_ids == ["msg_1"]

        asyncio.run(scenario())


@pytest.mark.skipif(not hasattr(socket, "TCP_KEEPIDLE"), reason="Linux TCP_KEEPIDLE required")
def test_bridge_outbound_socket_enables_tcp_keepalive_and_ignores_env_ssl(monkeypatch):
    # 行为: SessionBridge 出站 socket 应开启 60/15/4 TCP keepalive 且忽略无效 SSL_CERT_FILE; 改前 SO_KEEPALIVE==0, 改后为 (1, 60, 15, 4)。
    monkeypatch.setenv("SSL_CERT_FILE", "/nonexistent-xtuner-keepalive-ca.pem")
    seen_opts = []

    async def model(req):
        return web.json_response(
            {
                "id": "msg_ka",
                "type": "message",
                "role": "assistant",
                "model": "actual-model",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
            }
        )

    async def capture_socket(response):
        stream = response.extensions.get("network_stream")
        sock = stream.get_extra_info("socket") if stream is not None else None
        assert sock is not None
        seen_opts.append(
            (
                sock.getsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE),
                sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE),
                sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL),
                sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT),
            )
        )

    async def scenario():
        async with model_server(model, "/v1/messages") as url, SessionBridge(request(url), "anthropic") as bridge:
            bridge.http.event_hooks["response"].append(capture_socket)
            reply = await bridge.generate({"messages": [{"role": "user", "content": "hi"}]})
            assert isinstance(reply, dict) and reply["id"] == "msg_ka"
        assert seen_opts == [(1, 60, 15, 4)]

    asyncio.run(scenario())


class TestSamplingPenaltyAlignment:
    """三协议采样惩罚对齐：剥离客户端私带惩罚与 min_p，实验侧 repetition_penalty 精确透传。"""

    @staticmethod
    def _protocol_io(protocol: str) -> tuple[str, str, dict[str, Any]]:
        if protocol == "anthropic":
            return "/v1/messages", "/v1/messages", {"messages": [{"role": "user", "content": "hi"}]}
        if protocol == "responses":
            return "/v1/responses", "/v1/chat/completions", {"input": "hi"}
        return "/v1/chat/completions", "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}

    @staticmethod
    def _ok_reply(protocol: str) -> web.Response:
        if protocol == "anthropic":
            return _anthropic_message("msg-sampling")
        return web.json_response(
            {
                "id": "chat-sampling",
                "object": "chat.completion",
                "model": "actual-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            }
        )

    @pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
    def test_strips_client_penalty_and_min_p_fields_when_experiment_omits_repetition_penalty(self, protocol):
        # 实验未设置 repetition_penalty 时，三条协议均剥离客户端私带的惩罚与 min_p 字段。
        # 示例:
        #   client body: {repetition_penalty: 1.2, presence_penalty: 0.5, frequency_penalty: 0.5, min_p: 0.05}
        #   改前 (chat/anthropic): 上游收到全部客户端惩罚字段
        #   改后 (chat/responses/anthropic): 上游请求体不含上述任意字段
        bridge_path, upstream_path, base_payload = self._protocol_io(protocol)
        client_penalties = {
            "repetition_penalty": 1.2,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
            "min_p": 0.05,
        }

        async def scenario():
            calls: list[dict[str, Any]] = []

            async def model(req):
                calls.append(await req.json())
                return self._ok_reply(protocol)

            async with model_server(model, upstream_path) as url, SessionBridge(request(url), protocol) as bridge:
                headers = (
                    {"x-api-key": bridge.token}
                    if protocol == "anthropic"
                    else {"Authorization": "Bearer " + bridge.token}
                )
                async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
                    response = await client.post(
                        bridge.url + bridge_path,
                        headers=headers,
                        json={**base_payload, **client_penalties},
                    )
                assert response.status_code == 200, response.text
            assert len(calls) == 1
            for forbidden in ("repetition_penalty", "presence_penalty", "frequency_penalty", "min_p"):
                assert forbidden not in calls[0]

        asyncio.run(scenario())

    @pytest.mark.parametrize("protocol", ["chat", "responses", "anthropic"])
    def test_forwards_experiment_repetition_penalty_and_overrides_client_penalties(self, protocol):
        # 实验设置 repetition_penalty=1.0 时，三条协议均将客户端的 1.2 覆写为 1.0 并剥离其余惩罚字段。
        # 示例:
        #   experiment sampling: {..., repetition_penalty: 1.0}
        #   client body: {repetition_penalty: 1.2, presence_penalty: 0.5, frequency_penalty: 0.5, min_p: 0.05}
        #   改前: chat/anthropic 泄漏 1.2，responses 丢弃 repetition_penalty
        #   改后: 上游 body["repetition_penalty"] == 1.0 且不含 presence_penalty/frequency_penalty/min_p
        from dataclasses import replace

        bridge_path, upstream_path, base_payload = self._protocol_io(protocol)
        client_penalties = {
            "repetition_penalty": 1.2,
            "presence_penalty": 0.5,
            "frequency_penalty": 0.5,
            "min_p": 0.05,
        }

        async def scenario():
            calls: list[dict[str, Any]] = []

            async def model(req):
                calls.append(await req.json())
                return self._ok_reply(protocol)

            async with model_server(model, upstream_path) as url:
                base_req = request(url)
                req = replace(
                    base_req,
                    model=replace(base_req.model, sampling={**base_req.model.sampling, "repetition_penalty": 1.0}),
                )
                async with SessionBridge(req, protocol) as bridge:
                    headers = (
                        {"x-api-key": bridge.token}
                        if protocol == "anthropic"
                        else {"Authorization": "Bearer " + bridge.token}
                    )
                    async with httpx.AsyncClient(trust_env=False, timeout=3) as client:
                        response = await client.post(
                            bridge.url + bridge_path,
                            headers=headers,
                            json={**base_payload, **client_penalties},
                        )
                    assert response.status_code == 200, response.text
            assert len(calls) == 1
            assert calls[0]["repetition_penalty"] == 1.0
            for forbidden in ("presence_penalty", "frequency_penalty", "min_p"):
                assert forbidden not in calls[0]

        asyncio.run(scenario())
