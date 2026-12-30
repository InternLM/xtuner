"""Loopback Chat endpoint with sampling settings owned by the experiment."""

from __future__ import annotations

import asyncio
import json
import re
import secrets
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType

import httpx
from aiohttp import web

from .harness_api import HarnessOutcome
from .protocol import (
    AgentReport,
    Failure,
    JsonObject,
    ProtocolName,
    WorkerRequest,
    allowed_w3c_headers,
    resolve_max_tokens,
)
from .wire_protocol import chat_to_responses, encode_sse, responses_to_chat


@dataclass(frozen=True)
class ContextLimitReached:
    detail: str = "context length exceeded"


_CONTEXT_LIMIT = re.compile(
    r"INPUT_LENGTH_ERROR|SESSION_OUT_OF_LIMIT|context_length_exceeded|"
    r"Input length \([0-9]+\) must be smaller than the model context length \([0-9]+\)\."
)

_ANTHROPIC_PING_INTERVAL_SECONDS = 15
_ANTHROPIC_PING = b'event: ping\ndata: {"type":"ping"}\n\n'
_TCP_KEEPIDLE_SECONDS = 60
_TCP_KEEPINTVL_SECONDS = 15
_TCP_KEEPCNT = 4


def _tcp_keepalive_options() -> list[tuple[int, int, int]]:
    options = [(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)]
    if hasattr(socket, "TCP_KEEPIDLE"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, _TCP_KEEPIDLE_SECONDS))
    elif hasattr(socket, "TCP_KEEPALIVE"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, _TCP_KEEPIDLE_SECONDS))
    if hasattr(socket, "TCP_KEEPINTVL"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, _TCP_KEEPINTVL_SECONDS))
    if hasattr(socket, "TCP_KEEPCNT"):
        options.append((socket.IPPROTO_TCP, socket.TCP_KEEPCNT, _TCP_KEEPCNT))
    return options


# Responses is converted to Chat before applying upstream wire capabilities.
_SAMPLING_FIELDS = {
    "chat": {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "repetition_penalty": "repetition_penalty",
        "sampling_seed": "seed",
        "stops": "stop",
        "min_tokens": "min_new_tokens",
    },
    "anthropic": {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "repetition_penalty": "repetition_penalty",
        "stops": "stop_sequences",
    },
}


def apply_template(body: JsonObject, template: dict, protocol: str) -> Failure | None:
    """Translate explicit experiment options without leaking Chat fields into
    Messages."""
    if protocol != "anthropic":
        if template:
            body["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}), **template}
        return None
    if template.keys() - {"enable_thinking"} or (
        "enable_thinking" in template and type(template["enable_thinking"]) is not bool
    ):
        return Failure("PROTOCOL_UNSUPPORTED", "bridge", "Anthropic template supports only boolean enable_thinking")
    body.pop("chat_template_kwargs", None)
    if "enable_thinking" in template:
        body["thinking"] = {"type": "enabled" if template["enable_thinking"] else "disabled"}
    return None


def prepare_generation_request(
    req: WorkerRequest,
    protocol: ProtocolName,
    native_req: JsonObject,
    history: dict,
) -> JsonObject | Failure:
    """Normalize the native protocol and apply experiment-owned sampling
    once."""
    if not isinstance(native_req, dict):
        return Failure("PROTOCOL_UNSUPPORTED", "bridge", "request body must be a JSON object")
    body = responses_to_chat(native_req, history) if protocol == "responses" else dict(native_req)
    if isinstance(body, Failure):
        return body
    for key in (
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "presence_penalty",
        "frequency_penalty",
        "min_p",
        "seed",
        "stop",
        "min_new_tokens",
        "max_completion_tokens",
    ):
        body.pop(key, None)
    body.update(
        model=req.model.name, session_id=req.model.session_id, stream=False, max_tokens=resolve_max_tokens(req.model)
    )
    upstream_protocol = "anthropic" if protocol == "anthropic" else "chat"
    error = apply_template(body, req.model.template, upstream_protocol)
    if error is not None:
        return error
    body.pop("stop_sequences", None)
    for key, wire in _SAMPLING_FIELDS[upstream_protocol].items():
        if key in req.model.sampling and req.model.sampling[key] is not None:
            body[wire] = req.model.sampling[key]
    return body


async def forward_model_once(
    http: httpx.AsyncClient,
    body: JsonObject,
    protocol: ProtocolName,
    timeout: float,
    *,
    trace_carrier: dict[str, str] | None = None,
) -> httpx.Response | Failure:
    """One upstream request shares its total HTTP budget; no generation
    replay."""
    headers = dict(trace_carrier or {})
    if protocol == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
    try:
        async with asyncio.timeout(timeout):
            return await http.post(
                "/v1/messages" if protocol == "anthropic" else "/v1/chat/completions",
                json=body,
                headers=headers,
                timeout=timeout,
            )
    except (httpx.HTTPError, TimeoutError) as exc:
        return Failure("MODEL_REQUEST_FAILED", "model", type(exc).__name__)


def decode_generation_reply(
    response: httpx.Response, protocol: ProtocolName
) -> JsonObject | Failure | ContextLimitReached:
    """Only complete replies with real request IDs may enter the observed
    history."""
    if response.status_code == 400 and _CONTEXT_LIMIT.search(response.text):
        return ContextLimitReached()
    try:
        response.raise_for_status()
        reply = response.json()
        if isinstance(reply, dict) and reply.get("error") and _CONTEXT_LIMIT.search(response.text):
            return ContextLimitReached()
        if not isinstance(reply, dict) or reply.get("error") or reply.get("type") == "error":
            raise ValueError("upstream error payload")
        if protocol == "anthropic":
            complete = reply.get("stop_reason") in {"end_turn", "max_tokens", "tool_use", "stop_sequence"}
        else:
            choices = reply.get("choices")
            complete = bool(choices) and all(
                c.get("finish_reason") in {"stop", "length", "tool_calls"} for c in choices
            )
        if not complete:
            raise ValueError("upstream response has no complete terminal")
        if not isinstance(reply.get("id"), str) or not reply["id"]:
            raise ValueError("upstream response missing request id")
        return reply
    except httpx.HTTPStatusError as exc:
        body_preview = exc.response.text[:500] if exc.response is not None else ""
        return Failure("MODEL_REQUEST_FAILED", "model", f"{exc} | body={body_preview}")
    except (ValueError, TypeError, AttributeError) as exc:
        return Failure("MODEL_REQUEST_FAILED", "model", str(exc))


def encode_protocol_error(reply: Failure | ContextLimitReached, protocol: ProtocolName) -> web.Response:
    """Keep native Chat and Messages error shapes without involving token
    counts."""
    if isinstance(reply, ContextLimitReached):
        status, code = 400, "context_length_exceeded"
    else:
        status = 400 if reply.code.startswith("PROTOCOL_") else 502
        code = reply.code.lower()
    message = (
        "prompt is too long" if protocol == "anthropic" and isinstance(reply, ContextLimitReached) else reply.detail
    )
    error = {"message": message, "type": "invalid_request_error" if status == 400 else "api_error"}
    if protocol == "anthropic":
        return web.json_response({"type": "error", "error": error}, status=status)
    return web.json_response({"error": {**error, "code": code}}, status=status)


class SessionBridge:
    def __init__(self, req: WorkerRequest, protocol: ProtocolName, *, token: str | None = None) -> None:
        self.req = req
        self.protocol = protocol
        self.token = token or secrets.token_urlsafe(32)
        self.trace_carrier = allowed_w3c_headers(req.trace_carrier)
        headers = {}
        if req.model.api_key_file is not None:
            api_key = Path(req.model.api_key_file).read_text().strip()
            headers["Authorization"] = "Bearer " + api_key
            headers["x-api-key"] = api_key
        self.http = httpx.AsyncClient(
            base_url=req.model.url.rstrip("/").removesuffix("/v1"),
            headers=headers,
            trust_env=False,
            transport=httpx.AsyncHTTPTransport(trust_env=False, socket_options=_tcp_keepalive_options()),
        )
        self.lock = asyncio.Lock()
        self.responses_history: dict[str, list[JsonObject]] = {}
        self.anthropic_tool_inputs: dict[tuple[str, str], tuple[JsonObject, JsonObject]] = {}
        self._crash_signal: asyncio.Future[int] | None = None
        self.observed_request_ids: list[str] = []
        # 在途模型请求数：>0 时 turn 间空闲计时完全冻结（RequestGate 排队/权重更新/长 GPU 推理）。
        self.in_flight_requests = 0
        self._idle_since = time.monotonic()
        self._activity = asyncio.Event()
        self.stop: Failure | ContextLimitReached | None = None
        self._runner: web.AppRunner | None = None
        self._sock: socket.socket | None = None
        self._url: str | None = None

    @property
    def url(self) -> str:
        if self._url is None:
            raise RuntimeError("SessionBridge is not started")
        return self._url

    @property
    def crash_signal(self) -> asyncio.Future[int]:
        if self._crash_signal is None:
            raise RuntimeError("SessionBridge is not started")
        return self._crash_signal

    async def __aenter__(self) -> SessionBridge:
        self._crash_signal = asyncio.get_running_loop().create_future()
        self._idle_since = time.monotonic()
        app = web.Application(client_max_size=self.req.max_request_body_bytes)
        app.router.add_post(
            {"anthropic": "/v1/messages", "chat": "/v1/chat/completions", "responses": "/v1/responses"}[self.protocol],
            self._handle,
        )
        if self.protocol == "anthropic":
            app.router.add_post("/v1/messages/count_tokens", self._handle_count)
        self._runner = web.AppRunner(app, shutdown_timeout=1.0)
        self._sock = socket.socket()
        try:
            self._sock.bind(("127.0.0.1", 0))
            self._sock.listen()
            self._sock.setblocking(False)
            await self._runner.setup()
            await web.SockSite(self._runner, self._sock).start()
            self._url = "http://127.0.0.1:" + str(self._sock.getsockname()[1])
        except BaseException:
            await self.aclose()
            raise
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        try:
            if self._runner is not None:
                await self._runner.cleanup()
        finally:
            if self._sock is not None:
                self._sock.close()
            self._runner = self._sock = self._url = None
            await self.http.aclose()

    def _begin_request(self) -> None:
        self.in_flight_requests += 1
        self._activity.set()

    def _end_request(self) -> None:
        self.in_flight_requests -= 1
        if not self.in_flight_requests:
            self._idle_since = time.monotonic()
        self._activity.set()

    async def wait_idle_timeout(self, timeout_s: float) -> None:
        """Return only after ``timeout_s`` with no model request in flight."""
        # harness 启动即开始计时；若已有请求在途，其结束时会重新刷新起点。
        self._idle_since = time.monotonic()
        while True:
            self._activity.clear()
            if self.in_flight_requests:
                # 在途请求期间不计时：等任意一次状态变化后重新判断。
                await self._activity.wait()
                continue
            remaining = timeout_s - (time.monotonic() - self._idle_since)
            if remaining <= 0:
                return
            try:
                await asyncio.wait_for(self._activity.wait(), timeout=remaining)
            except TimeoutError:
                pass  # 回到循环顶部统一复核 in_flight_requests 与刷新后的 _idle_since。

    def _remember_anthropic_tool_inputs(self, body: JsonObject, reply: JsonObject) -> None:
        tools, content = body.get("tools"), reply.get("content")
        if not isinstance(tools, list) or not isinstance(content, list):
            return
        schemas = {
            tool["name"]: tool["input_schema"]
            for tool in tools
            if isinstance(tool, dict)
            and isinstance(tool.get("name"), str)
            and isinstance(tool.get("input_schema"), dict)
        }
        for block in content:
            if not isinstance(block, dict) or block.get("type") != "tool_use":
                continue
            tool_id, name, original = block.get("id"), block.get("name"), block.get("input")
            if not isinstance(tool_id, str) or not isinstance(name, str) or not isinstance(original, dict):
                continue
            schema = schemas.get(name, {})
            properties, required = schema.get("properties", {}), schema.get("required", [])
            if not isinstance(properties, dict) or not isinstance(required, list):
                continue
            defaults = {
                key: prop["default"]
                for key, prop in properties.items()
                if key not in original and key not in required and isinstance(prop, dict) and "default" in prop
            }
            # 短期桥接层修复：全量记录原始 tool_use.input，兼容无默认值或已显式填写默认值时的键序重排；
            # 中长期将在 SessionServer 重构中通过消息级前缀匹配统一根治。
            self.anthropic_tool_inputs[tool_id, name] = (original, defaults)

    def _restore_anthropic_tool_inputs(self, body: JsonObject) -> None:
        messages = body.get("messages")
        if not self.anthropic_tool_inputs or not isinstance(messages, list):
            return
        restored = list(messages)
        for index, message in enumerate(messages):
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            blocks = message.get("content")
            if not isinstance(blocks, list):
                continue
            content = list(blocks)
            for offset, block in enumerate(blocks):
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                tool_id, name, echoed = block.get("id"), block.get("name"), block.get("input")
                if not isinstance(tool_id, str) or not isinstance(name, str) or not isinstance(echoed, dict):
                    continue
                receipt = self.anthropic_tool_inputs.get((tool_id, name))
                if receipt is None:
                    continue
                original, defaults = receipt
                expected = {**original, **{key: defaults[key] for key in echoed.keys() & defaults.keys()}}
                # 已收到同一工具调用的回执，仅撤回客户端实填的 schema 默认值以复用原始生成 token。
                if json.dumps(echoed, sort_keys=True) == json.dumps(expected, sort_keys=True):
                    content[offset] = {**block, "input": original}
            restored[index] = {**message, "content": content}
        body["messages"] = restored

    async def generate(self, native_req: JsonObject) -> JsonObject | Failure | ContextLimitReached:
        async with self.lock:
            if self.stop is not None and (self.protocol != "anthropic" or isinstance(self.stop, Failure)):
                return self.stop
            body = prepare_generation_request(self.req, self.protocol, native_req, self.responses_history)
            if isinstance(body, Failure):
                self.stop = body
                return body
            if self.protocol == "anthropic":
                self._restore_anthropic_tool_inputs(body)
            response = await forward_model_once(
                self.http, body, self.protocol, self.req.limits.request_seconds, trace_carrier=self.trace_carrier
            )
            reply = response if isinstance(response, Failure) else decode_generation_reply(response, self.protocol)
            if isinstance(reply, (Failure, ContextLimitReached)):
                # 已拿到失败/超长回执，真实 Failure 与非 Anthropic 协议继续锁存；Anthropic 超长允许客户端发起压缩或后续请求，仅在未恢复时结算。
                self.stop = reply
                return reply
            # 已拿到新的完整成功回执，因此清除未恢复的超长状态。
            self.stop = None
            self.observed_request_ids.append(reply["id"])
            if self.protocol == "anthropic":
                self._remember_anthropic_tool_inputs(body, reply)
            if self.protocol == "responses":
                response, history = chat_to_responses(reply, body["messages"])
                # Responses instructions apply only to the current request.
                self.responses_history[reply["id"]] = history[1:] if native_req.get("instructions") else history
                return response
            return reply

    def _authenticate(self, request: web.Request) -> None:
        if request.headers.get("Authorization") != "Bearer " + self.token and not (
            self.protocol == "anthropic" and request.headers.get("x-api-key") == self.token
        ):
            raise web.HTTPUnauthorized()

    async def _handle_count(self, request: web.Request) -> web.Response:
        self._authenticate(request)
        try:
            body = await request.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return web.json_response(
                {
                    "type": "error",
                    "error": {"type": "invalid_request_error", "message": "request body must be a JSON object"},
                },
                status=400,
            )
        body.update(model=self.req.model.name, session_id=self.req.model.session_id)
        self._restore_anthropic_tool_inputs(body)
        error = apply_template(body, self.req.model.template, "anthropic")
        if error:
            return web.json_response(
                {"type": "error", "error": {"type": "invalid_request_error", "message": error.detail}}, status=400
            )
        # This is a read-only side channel: no generate lock, latch, sampling,
        # request ID, or trace mutation, even when the upstream rejects it.
        try:
            async with asyncio.timeout(self.req.limits.request_seconds):
                response = await self.http.post(
                    "/v1/messages/count_tokens",
                    json=body,
                    headers={"anthropic-version": request.headers.get("anthropic-version", "2023-06-01")},
                    timeout=self.req.limits.request_seconds,
                )
        except (httpx.HTTPError, TimeoutError) as exc:
            return web.json_response(
                {"type": "error", "error": {"type": "api_error", "message": type(exc).__name__}}, status=502
            )
        return web.Response(
            body=response.content,
            status=response.status_code,
            content_type=response.headers.get("content-type", "application/json").split(";")[0],
        )

    async def _stream_anthropic(self, request: web.Request, payload: JsonObject) -> web.StreamResponse:
        generation = asyncio.create_task(self.generate(payload))
        stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        try:
            while not (await asyncio.wait([generation], timeout=_ANTHROPIC_PING_INTERVAL_SECONDS))[0]:
                if not stream.prepared:
                    await stream.prepare(request)
                await stream.write(_ANTHROPIC_PING)

            reply = await generation
            if isinstance(reply, (Failure, ContextLimitReached)):
                error = encode_protocol_error(reply, "anthropic")
                # 首个 ping 已写出时不能再改 HTTP 状态，使用原生 error event 交付失败。
                if not stream.prepared:
                    return error
                data = b"event: error\ndata: " + error.body + b"\n\n"
            else:
                data = encode_sse("anthropic", reply)
                if not stream.prepared:
                    return web.Response(body=data, content_type="text/event-stream")
            await stream.write(data)
        except ConnectionError:
            # 下游断开后仍等待原生成的回执，不重放请求，也不把断连记为 worker 崩溃。
            await generation
        finally:
            if not generation.done():
                generation.cancel()
            await asyncio.gather(generation, return_exceptions=True)
        return stream

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        self._authenticate(request)
        # 真实模型入口：在等待 generate 锁与上游 HTTP 之前登记在途请求，空闲看门狗随即冻结。
        self._begin_request()
        try:
            return await self._forward(request)
        finally:
            self._end_request()

    async def _forward(self, request: web.Request) -> web.StreamResponse:
        try:
            try:
                payload = await request.json()
            except ValueError:
                async with self.lock:
                    if self.stop is None or (
                        self.protocol == "anthropic" and isinstance(self.stop, ContextLimitReached)
                    ):
                        # 已拿到坏 JSON 协议错误回执，允许覆写未恢复的 Anthropic 超长状态并锁存。
                        self.stop = Failure("PROTOCOL_INVALID_JSON", "bridge", "invalid JSON body")
                    reply = self.stop
            else:
                if self.protocol == "anthropic" and isinstance(payload, dict) and payload.get("stream"):
                    return await self._stream_anthropic(request, payload)
                reply = await self.generate(payload)
            if isinstance(reply, (Failure, ContextLimitReached)):
                return encode_protocol_error(reply, self.protocol)
            if payload.get("stream"):
                return web.Response(body=encode_sse(self.protocol, reply), content_type="text/event-stream")
            return web.json_response(reply)
        except web.HTTPException:
            raise
        except Exception as exc:
            if not self.crash_signal.done():
                self.crash_signal.set_exception(exc)
            raise

    def finalize_report(self, outcome: HarnessOutcome | Failure) -> AgentReport | Failure:
        if isinstance(self.stop, Failure):
            return self.stop
        if isinstance(self.stop, ContextLimitReached):
            if not self.observed_request_ids:
                return Failure("CONTEXT_LIMIT", "model", self.stop.detail)
            submission = outcome.submission if isinstance(outcome, HarnessOutcome) else None
            return AgentReport("ContextLimit", submission, list(self.observed_request_ids))
        if isinstance(outcome, Failure):
            return outcome
        if not self.observed_request_ids:
            return Failure("TRACE_INCOMPLETE", "agent", "no completed model requests")
        return AgentReport(outcome.terminal, outcome.submission, list(self.observed_request_ids))

    def raise_if_crashed(self) -> None:
        if self._crash_signal is not None and self._crash_signal.done() and not self._crash_signal.cancelled():
            exc = self._crash_signal.exception()
            if exc is not None:
                raise exc
