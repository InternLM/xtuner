"""Job-owned HTTP session affinity in front of the original SessionServers.

The mapping names a concrete DP entrypoint, not an EP group. A session keeps using the backend it was first
bound to across weight updates: a dead binding fails closed with 503 and is never rebound or replayed. This
module never generates tokens, retries a POST, or changes cache/trace/version state.

The router owns a dedicated event loop in its own thread. The Controller process still performs blocking
``ray.get`` calls, so the controller's main thread cannot serve HTTP; the trainer's fit loop is not replacement.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections import Counter
from typing import Any, Coroutine

import aiohttp
from aiohttp import web

from xtuner.v1.utils import get_logger

from .session_routing import (
    BACKEND_FAULT_GATE_POISONED,
    BACKEND_FAULT_HEADER,
    DEFAULT_SESSION_HTTP_MAX_BODY_BYTES,
    bind_session_id,
    split_session_path,
    validate_client_max_size,
)


_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    BACKEND_FAULT_HEADER.lower(),
}

_INFERENCE_PATHS = {"/v1/chat/completions", "/v1/messages", "/v1/messages/count_tokens"}
_MODEL_PATHS = {"/v1/models", "/models"}


def _headers(headers) -> list[tuple[str, str]]:
    # End-to-end headers, including W3C trace context and authorization, follow the original request.
    blocked = _HOP_HEADERS | {item.strip().lower() for item in headers.get("Connection", "").split(",")}
    return [(key, value) for key, value in headers.items() if key.lower() not in blocked]


class SessionAffinityRouter:
    """Route external HTTP sessions to fixed SessionServer entrypoints.

    Args:
        host (str): Host address for the router's HTTP listener.
        max_sessions (int): Capacity for live bindings plus retired tombstones.
        error_cooldown_s (float): How long a backend that returned a transient 5xx or transport error stays
            deprioritized for new sessions. Defaults to 15.0.
    """

    def __init__(
        self,
        host: str,
        *,
        max_sessions: int = 1_000_000,
        client_max_size: int = DEFAULT_SESSION_HTTP_MAX_BODY_BYTES,
        error_cooldown_s: float = 15.0,
    ):
        self.client_max_size = validate_client_max_size(client_max_size)
        self.backends: set[str] = set()
        self.bindings: dict[str, str] = {}
        # Tombstones prevent a late retry from starting a second Trial after cleanup.
        self.retired: set[str] = set()
        self.in_flight: Counter[str] = Counter()
        self.assigned: Counter[str] = Counter()
        self.max_sessions = max_sessions
        self.client: aiohttp.ClientSession | None = None
        self.runner: web.AppRunner | None = None
        self.logger = get_logger()
        # Gate-poisoned backends are quarantined for the rest of the run. The router loop thread owns writes;
        # ``_faulted_lock`` protects them against cross-thread snapshot reads.
        self._faulted: dict[str, str] = {}
        self._faulted_lock = threading.Lock()
        # Transient 5xx/transport failures only deprioritize new sessions for a bounded cooldown, so a recovered
        # backend cannot stay starved when its last bound session retires before it serves another request.
        self._error_cooldown_s = error_cooldown_s
        self._deprioritized_until: dict[str, float] = {}

        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="session-affinity", daemon=True)
        self._thread.start()
        try:
            self.url = self._call(self._start(host))
        except BaseException:
            self.close()
            raise

    def replace_backends(self, urls: list[str]) -> None:
        """Replace the active backend set without dropping existing session
        bindings."""

        async def update() -> None:
            self.backends = {url.rstrip("/") for url in urls}
            with self._faulted_lock:
                self._faulted.clear()
            self._deprioritized_until.clear()

        self._call(update())

    def set_backend(self, url: str | None, active: bool) -> None:
        """Add or remove one backend; existing bindings keep failing closed
        when it is dead."""

        async def update() -> None:
            if url:
                normalized = url.rstrip("/")
                self._deprioritized_until.pop(normalized, None)
                if active:
                    with self._faulted_lock:
                        self._faulted.pop(normalized, None)
                    self.backends.add(normalized)
                else:
                    self.backends.discard(normalized)

        self._call(update())

    def retire_sessions(self, session_ids: list[str]) -> None:
        """Retire sessions so later requests get 410 instead of starting a
        second attempt."""

        async def update() -> None:
            for session_id in map(str, session_ids):
                url = self.bindings.pop(session_id, None)
                if url is not None:
                    self.assigned[url] -= 1
                self.retired.add(session_id)

        self._call(update())

    def faulted_backends(self) -> dict[str, str]:
        """Return a thread-safe snapshot of backends quarantined for terminal
        faults."""
        with self._faulted_lock:
            return dict(self._faulted)

    def close(self) -> None:
        """Stop the HTTP listener and the dedicated event loop."""
        try:
            self._call(self._stop())
        finally:
            self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread.join(timeout=60)
            if self._thread.is_alive():
                raise TimeoutError("Session affinity loop did not stop")

    def _run(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()
        self._loop.close()

    def _call(self, coroutine: Coroutine) -> Any:
        return asyncio.run_coroutine_threadsafe(coroutine, self._loop).result(timeout=60)

    def _mark_backend_faulted(self, url: str, reason: str) -> None:
        with self._faulted_lock:
            if url in self._faulted:
                return
            self._faulted[url] = reason
        self.backends.discard(url)
        self._deprioritized_until.pop(url, None)
        self.logger.error(
            f"Session affinity quarantined faulted backend={url} reason={reason} "
            f"remaining_active_backends={len(self.backends)}"
        )

    def _acquire(self, session_id: str | None) -> str:
        if session_id in self.retired:
            raise web.HTTPGone(text='{"error":{"code":"session_retired"}}', content_type="application/json")
        url = self.bindings.get(session_id) if session_id is not None else None
        if url is not None and url not in self.backends:
            # 已绑定后端被隔离或下线，必须 fail-closed 绝不重绑。
            error_body: dict[str, Any] = {"code": "session_backend_unavailable"}
            if reason := self._faulted.get(url):
                error_body["reason"] = reason
            raise web.HTTPServiceUnavailable(text=json.dumps({"error": error_body}), content_type="application/json")
        if url is None:
            if not self.backends:
                error_body = {"code": "no_active_backend"}
                if self._faulted:
                    error_body["reason"] = next(iter(self._faulted.values()))
                raise web.HTTPServiceUnavailable(
                    text=json.dumps({"error": error_body}), content_type="application/json"
                )
            if session_id is not None and len(self.bindings) + len(self.retired) >= self.max_sessions:
                raise web.HTTPServiceUnavailable(
                    text='{"error":{"code":"session_capacity_exhausted"}}', content_type="application/json"
                )
            # 近期 5xx/传输错后端仅对新会话在冷却期内软降权，避免快速报错后端因 in_flight=0 形成黑洞。
            now = time.monotonic()
            url = min(
                self.backends,
                key=lambda item: (
                    now < self._deprioritized_until.get(item, 0.0),
                    self.in_flight[item],
                    self.assigned[item],
                    item,
                ),
            )
            if session_id is not None:
                self.bindings[session_id] = url
                self.assigned[url] += 1
                self.logger.info(f"Session affinity assigned session={session_id} backend={url}")
        self.in_flight[url] += 1
        return url

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        try:
            path_session, path = split_session_path(request.path)
        except ValueError as exc:
            raise web.HTTPBadRequest(text=str(exc)) from None
        if request.method == "GET" and path == "/health":
            return web.json_response({"active_backends": len(self.backends), "faulted_backends": dict(self._faulted)})
        # Only forward inference APIs. Control-plane gate/version operations remain Ray calls.
        if request.method == "GET" and path in _MODEL_PATHS:
            body, session_id = b"", path_session
        elif request.method == "POST" and path in _INFERENCE_PATHS:
            body = await request.read()
            try:
                data = await request.json()
                if path_session is not None:
                    data = bind_session_id(data, path_session)
                    body = json.dumps(data).encode()
                session_id = data.get("session_id")
                if isinstance(session_id, bool) or not isinstance(session_id, (str, int)) or str(session_id) == "":
                    raise ValueError("missing session_id")
                session_id = str(session_id)
            except (ValueError, TypeError, AttributeError):
                raise web.HTTPBadRequest(
                    text='{"error":{"code":"valid_session_id_required"}}', content_type="application/json"
                )
        else:
            raise web.HTTPNotFound()
        assert self.client is not None
        # No await between selection, binding and load reservation.
        url = self._acquire(session_id)
        downstream = None
        try:
            async with self.client.request(
                request.method,
                url + str(request.rel_url.with_path(path, keep_query=True)),
                data=body,
                headers=_headers(request.headers),
                allow_redirects=False,
            ) as upstream:
                fault = upstream.headers.get(BACKEND_FAULT_HEADER)
                if fault == BACKEND_FAULT_GATE_POISONED:
                    # 已拿到 SessionServer 权威门控投毒标记，0ms 永久摘除该后端。
                    self._mark_backend_faulted(url, fault)
                elif upstream.status >= 500:
                    self._deprioritized_until[url] = time.monotonic() + self._error_cooldown_s
                else:
                    self._deprioritized_until.pop(url, None)
                downstream = web.StreamResponse(status=upstream.status, headers=_headers(upstream.headers))
                await downstream.prepare(request)
                async for chunk in upstream.content.iter_any():
                    await downstream.write(chunk)
                await downstream.write_eof()
                return downstream
        except (aiohttp.ClientError, OSError, asyncio.TimeoutError):
            # Never infer worker death from one timeout and never replay an ambiguous POST.
            if downstream is not None and downstream.prepared:
                if request.transport is not None:
                    request.transport.close()
                return downstream
            # 只在尚未开始回写客户端时归咎后端：prepared 之后的写失败更可能是客户端断连。
            self._deprioritized_until[url] = time.monotonic() + self._error_cooldown_s
            raise web.HTTPBadGateway(
                text='{"error":{"code":"session_backend_transport_error"}}', content_type="application/json"
            )
        finally:
            self.in_flight[url] -= 1

    async def _start(self, host: str) -> str:
        self.client = aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=30),
            connector=aiohttp.TCPConnector(limit=0),
            auto_decompress=False,
            trust_env=False,
        )
        app = web.Application(client_max_size=self.client_max_size)
        app.router.add_route("*", "/{path:.*}", self._handle)
        self.runner = web.AppRunner(app, handler_cancellation=True, shutdown_timeout=10, access_log=None)
        await self.runner.setup()
        site = web.TCPSite(self.runner, host, 0)
        await site.start()
        return f"http://{host}:{self.runner.addresses[0][1]}"

    async def _stop(self) -> None:
        if self.runner is not None:
            await self.runner.cleanup()
        if self.client is not None:
            await self.client.close()
