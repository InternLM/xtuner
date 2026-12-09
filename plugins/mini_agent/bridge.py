"""Loopback Chat endpoint with sampling settings owned by the experiment."""

from __future__ import annotations

import asyncio
import re
import secrets
import socket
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


@dataclass(frozen=True)
class ContextLimitReached:
    detail: str = "context length exceeded"


_CONTEXT_LIMIT = re.compile(
    r"INPUT_LENGTH_ERROR|SESSION_OUT_OF_LIMIT|context_length_exceeded|"
    r"Input length \([0-9]+\) must be smaller than the model context length \([0-9]+\)\."
)

_SAMPLING_FIELDS = {
    "chat": {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "sampling_seed": "seed",
        "stops": "stop",
        "min_tokens": "min_new_tokens",
    },
}


def prepare_generation_request(
    req: WorkerRequest,
    protocol: ProtocolName,
    native_req: JsonObject,
) -> JsonObject | Failure:
    """Normalize the native protocol and apply experiment-owned sampling
    once."""
    if not isinstance(native_req, dict):
        return Failure("PROTOCOL_UNSUPPORTED", "bridge", "request body must be a JSON object")
    body = dict(native_req)
    for key in ("temperature", "top_p", "top_k", "seed", "stop", "min_new_tokens", "max_completion_tokens"):
        body.pop(key, None)
    body.update(
        model=req.model.name, session_id=req.model.session_id, stream=False, max_tokens=resolve_max_tokens(req.model)
    )
    if req.model.template:
        body["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}), **req.model.template}
    for key, wire in _SAMPLING_FIELDS[protocol].items():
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
    try:
        async with asyncio.timeout(timeout):
            return await http.post(
                "/v1/chat/completions",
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
        choices = reply.get("choices")
        complete = bool(choices) and all(c.get("finish_reason") in {"stop", "length", "tool_calls"} for c in choices)
        if not complete:
            raise ValueError("upstream response has no complete terminal")
        if not isinstance(reply.get("id"), str) or not reply["id"]:
            raise ValueError("upstream response missing request id")
        return reply
    except (httpx.HTTPStatusError, ValueError, TypeError, AttributeError) as exc:
        return Failure("MODEL_REQUEST_FAILED", "model", str(exc))


def encode_protocol_error(reply: Failure | ContextLimitReached, protocol: ProtocolName) -> web.Response:
    """Keep native Chat and Messages error shapes without involving token
    counts."""
    if isinstance(reply, ContextLimitReached):
        status, code = 400, "context_length_exceeded"
    else:
        status = 400 if reply.code.startswith("PROTOCOL_") else 502
        code = reply.code.lower()
    error = {"message": reply.detail, "type": "invalid_request_error" if status == 400 else "api_error"}
    return web.json_response({"error": {**error, "code": code}}, status=status)


class SessionBridge:
    def __init__(self, req: WorkerRequest, protocol: ProtocolName, *, token: str | None = None) -> None:
        self.req = req
        self.protocol = protocol
        self.token = token or secrets.token_urlsafe(32)
        self.trace_carrier = allowed_w3c_headers(req.trace_carrier)
        headers = {}
        if req.model.api_key_file is not None:
            headers["Authorization"] = "Bearer " + Path(req.model.api_key_file).read_text().strip()
        self.http = httpx.AsyncClient(
            base_url=req.model.url.rstrip("/").removesuffix("/v1"), headers=headers, trust_env=False
        )
        self.lock = asyncio.Lock()
        self._crash_signal: asyncio.Future[int] | None = None
        self.observed_request_ids: list[str] = []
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
        app = web.Application(client_max_size=self.req.max_request_body_bytes)
        app.router.add_post("/v1/chat/completions", self._handle)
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

    async def generate(self, native_req: JsonObject) -> JsonObject | Failure | ContextLimitReached:
        async with self.lock:
            if self.stop is not None:
                return self.stop
            body = prepare_generation_request(self.req, self.protocol, native_req)
            if isinstance(body, Failure):
                self.stop = body
                return body
            response = await forward_model_once(
                self.http, body, self.protocol, self.req.limits.request_seconds, trace_carrier=self.trace_carrier
            )
            reply = response if isinstance(response, Failure) else decode_generation_reply(response, self.protocol)
            if isinstance(reply, (Failure, ContextLimitReached)):
                # 原请求已收到失败回执，锁存它；后续调用不重放，也不补造请求 ID。
                self.stop = reply
                return reply
            self.observed_request_ids.append(reply["id"])
            return reply

    def _authenticate(self, request: web.Request) -> None:
        if request.headers.get("Authorization") != "Bearer " + self.token:
            raise web.HTTPUnauthorized()

    async def _handle(self, request: web.Request) -> web.Response:
        self._authenticate(request)
        try:
            try:
                payload = await request.json()
            except ValueError:
                async with self.lock:
                    if self.stop is None:
                        self.stop = Failure("PROTOCOL_INVALID_JSON", "bridge", "invalid JSON body")
                    reply = self.stop
            else:
                reply = await self.generate(payload)
            if isinstance(reply, (Failure, ContextLimitReached)):
                return encode_protocol_error(reply, self.protocol)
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
