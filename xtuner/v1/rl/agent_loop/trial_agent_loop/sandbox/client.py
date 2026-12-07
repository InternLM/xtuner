"""Narrow OpenSandbox transport; no SDK or legacy runtime at import time."""

from __future__ import annotations

import asyncio
import base64
import json
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from typing import Mapping, Sequence, TypeAlias
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import httpx
from mini_agent import Failure, JsonObject, JsonValue

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import GatewayCluster, ResourceHandle, SandboxConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import ResourceSpec
from xtuner.v1.rl.observability import current_observation, observe_phase
from xtuner.v1.rl.observability.sandbox_http import HTTP_EVENT_HOOKS, record_command_status


UploadFileField: TypeAlias = tuple[str, tuple[str, bytes | str, str]]


def _response_object(response: httpx.Response, phase: str) -> JsonObject | Failure:
    """Decode only external JSON here; callers still own interface-specific fields."""
    try:
        body = response.json()
        if not isinstance(body, dict):
            raise ValueError("expected JSON object")
        return body
    except (ValueError, UnicodeDecodeError) as exc:
        return Failure("SANDBOX_RESPONSE_INVALID", phase, str(exc))


def _format_k8s_resources(res: ResourceSpec) -> JsonObject:
    """将统一数值 ResourceSpec 转换为 OpenSandbox / env-gateway 所需的 K8s 风格字段。"""
    out: JsonObject = {}
    if res.cpus is not None:
        out["cpu"] = str(res.cpus)
    if res.memory_mb is not None:
        out["memory"] = f"{res.memory_mb}Mi"
    if res.storage_mb is not None:
        out["ephemeral-storage"] = f"{res.storage_mb}Mi"
    return out


@dataclass(frozen=True)
class ExecOutput:
    return_code: int
    stdout: str
    stderr: str


def decode_create_response(resp: httpx.Response, op_id: str) -> tuple[str, str] | Failure:
    """Preserve rejected, rate-limited and unknown create outcomes for the ledger."""
    if resp.status_code >= 500:
        return Failure("CREATE_FAILED", "create", f"{op_id}: HTTP {resp.status_code}")
    if resp.status_code == 429:
        # Preserve the provider's reason for diagnosis without changing the
        # known rejection/cooldown contract or replaying the create request.
        return Failure("RESOURCE_RATE_LIMITED", "create", f"429: {resp.text[:2048]}")
    if not resp.is_success:
        return Failure("CREATE_REJECTED", "create", str(resp.status_code))
    try:
        body: JsonObject = resp.json()
        sid: JsonValue = body["id"]
        if not isinstance(sid, str):
            raise TypeError("sandbox id must be str")
        return sid, ""
    except (ValueError, KeyError, TypeError) as exc:
        return Failure("CREATE_FAILED", "create", f"{op_id}: invalid create response: {type(exc).__name__}: {exc}")


def decode_execd_event(line: str) -> JsonObject | None:
    """Decode one SSE data event; completion still belongs to the stream owner."""
    if not line or line.startswith((":", "event:", "id:", "retry:")):
        return None
    event = json.loads(line[5:].strip() if line.startswith("data:") else line)
    if not isinstance(event, dict):
        raise TypeError("execd event must be an object")
    return event


def decode_command_status(status: JsonObject, sandbox_id: str, command_id: str) -> dict[str, bool | int | None]:
    """Decode bool running and an optional real rc; missing/negative rc stays visible."""
    running, rc = status["running"], status.get("exit_code")
    if type(running) is not bool or (rc is not None and type(rc) is not int):
        record_command_status(sandbox_id, command_id, "invalid_status", status)
        raise ValueError("invalid command status")
    if not running and rc is None:
        record_command_status(sandbox_id, command_id, "not_running_without_exit_code", status)
    elif not running and rc < 0:
        # Preserve provider timing for unexplained worker exits such
        # as -1; the original value still reaches the job owner.
        record_command_status(sandbox_id, command_id, "negative_exit_code", status)
    return {"running": running, "return_code": rc}


class OpenSandboxClient:
    def __init__(self, cfg: SandboxConfig, session_id: str) -> None:
        self.cfg: SandboxConfig = cfg
        self.base_url: str = cfg.endpoint.rstrip("/")
        self.project: str = cfg.project
        self.session_id: str = session_id
        api_key: str = Path(cfg.credential_file).read_text().strip()
        if api_key.startswith("{"):
            credential = json.loads(api_key)
            api_key = f"{credential['access_key_id']}:{credential['secret_key']}"
        self.http: httpx.AsyncClient = httpx.AsyncClient(
            headers={"OPEN-SANDBOX-API-KEY": api_key}, timeout=20.0, trust_env=False, event_hooks=HTTP_EVENT_HOOKS
        )

    def proxy_headers(self, handle: ResourceHandle) -> dict[str, str]:
        return {"X-EXECD-ACCESS-TOKEN": handle.token}

    async def get_info(self, sandbox_id: str, *, timeout: float) -> JsonObject | Failure:
        response = await self._req("GET", f"/v1/sandboxes/{sandbox_id}", timeout=timeout)
        if isinstance(response, Failure):
            return response
        if not response.is_success:
            return Failure("SANDBOX_IO", "http", f"GET sandbox: HTTP {response.status_code}")
        return _response_object(response, "monitor")

    async def _req(
        self,
        method: str,
        path: str,
        *,
        timeout: float,
        json_body: JsonObject | None = None,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
        files: Sequence[UploadFileField] | None = None,
    ) -> httpx.Response | Failure:
        try:
            async with asyncio.timeout(timeout):
                return await self.http.request(
                    method,
                    self.base_url + path,
                    json=json_body,
                    headers=headers,
                    params=params,
                    files=files,
                    # The caller's total RPC budget owns cancellation; HTTPX's
                    # client default must not impose an earlier read deadline.
                    timeout=None,
                )
        except (httpx.HTTPError, TimeoutError) as exc:
            return Failure("SANDBOX_IO", "http", f"{method} {path}: {type(exc).__name__}")

    @observe_phase("sandbox/create", failure=Failure)
    async def create(
        self,
        *,
        image: str,
        ports: tuple[int, ...],
        resources: ResourceSpec,
        ttl: float,
        token: str,
        op_id: str,
        timeout: float,
    ) -> tuple[str, str] | Failure:
        exposed: list[int] = sorted({18080, 44772, *ports})
        resp = await self._req(
            "POST",
            "/v1/sandboxes",
            timeout=timeout,
            json_body={
                "image": {"uri": image},
                "entrypoint": ["sleep", "inf"],
                "timeout": int(ttl),
                "resourceRequests": _format_k8s_resources(resources),
                "ports": [{"containerPort": p, "name": f"p{p}", "protocol": "tcp"} for p in exposed],
                "env": {"EXECD_ACCESS_TOKEN": token},
                "extensions": {
                    "project": self.project,
                    "sandboxGroup": self.session_id,
                    "runtimeClassName": "sysbox-runc",
                    "disableProjectDataMount": "true",
                },
                "metadata": {"purpose": "agent-rl-" + self.session_id, "operation_id": op_id},
            },
        )
        if isinstance(resp, Failure):
            return Failure("CREATE_FAILED", "create", f"{op_id}: {resp.code}/{resp.phase}: {resp.detail}")
        return decode_create_response(resp, op_id)

    @observe_phase("sandbox/ready", failure=Failure)
    async def wait_ready(self, handle: ResourceHandle, *, timeout: float) -> Failure | None:
        try:
            async with asyncio.timeout(timeout):
                while True:
                    info = await self.get_info(handle.id, timeout=5.0)
                    if isinstance(info, Failure) and info.code == "SANDBOX_RESPONSE_INVALID":
                        return info
                    if not isinstance(info, Failure):
                        state = info.get("state")
                        if not isinstance(state, str):
                            return Failure("SANDBOX_RESPONSE_INVALID", "create", "state must be str")
                        if state == "failed":
                            return Failure("SANDBOX_NOT_READY", "create", handle.id)
                        if state == "running":
                            ping = await self._req(
                                "GET",
                                f"/v1/sandboxes/{handle.id}/proxy/44772/ping",
                                headers=self.proxy_headers(handle),
                                timeout=5.0,
                            )
                            if not isinstance(ping, Failure) and ping.is_success:
                                return None
                    await asyncio.sleep(1.0)
        except TimeoutError:
            return Failure("SANDBOX_NOT_READY", "create", handle.id)

    async def delete(self, sandbox_id: str, *, timeout: float) -> Failure | None:
        try:
            async with asyncio.timeout(timeout):
                await self._req("DELETE", f"/v1/sandboxes/{sandbox_id}", timeout=timeout)
                while True:
                    obs = await self._req("GET", f"/v1/sandboxes/{sandbox_id}", timeout=timeout)
                    if not isinstance(obs, Failure) and obs.status_code == 404:
                        return None
                    await asyncio.sleep(0.5)
        except TimeoutError:
            return Failure("DELETE_FAILED", "delete", sandbox_id)

    async def aclose(self) -> None:
        await self.http.aclose()

    async def exec(self, handle: ResourceHandle, command: str, *, cwd: str, timeout: float) -> ExecOutput | Failure:
        stdout: list[str] = []
        stderr: list[str] = []
        completed = False
        return_code = 0
        try:
            async with asyncio.timeout(timeout):
                async with self.http.stream(
                    "POST",
                    f"{self.base_url}/v1/sandboxes/{handle.id}/proxy/44772/command",
                    headers=self.proxy_headers(handle),
                    json={"command": command, "cwd": cwd, "timeout": max(1, int(timeout * 1000))},
                    timeout=None,
                ) as response:
                    response.raise_for_status()
                    # execd emits one JSON object per data line. The terminal
                    # event is mandatory; a dropped stream never implies rc=0.
                    async for line in response.aiter_lines():
                        event = decode_execd_event(line)
                        if event is None:
                            continue
                        kind = event["type"]
                        if kind == "stdout":
                            stdout.append(event["text"])
                        elif kind == "stderr":
                            stderr.append(event["text"])
                        elif kind == "error":
                            # execd's error event is terminal by itself and uses wire
                            # aliases, not the SDK object's normalized names.
                            return_code = int(event["error"]["evalue"])
                            completed = True
                        elif kind == "execution_complete":
                            completed = True
        except (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError) as exc:
            return Failure("COMMAND_UNKNOWN", "command", type(exc).__name__)
        if not completed:
            return Failure("COMMAND_UNKNOWN", "command", "missing execd completion event")
        return ExecOutput(return_code, "".join(stdout), "".join(stderr))

    async def resolve_endpoint(self, handle: ResourceHandle, port: int, *, timeout: float) -> str | Failure:
        resp = await self._req("GET", f"/v1/sandboxes/{handle.id}/endpoints/{port}", timeout=timeout)
        if isinstance(resp, Failure) or not resp.is_success:
            return Failure("SERVICE_NOT_READY", "service", handle.name)
        try:
            raw_ep: JsonValue = resp.json()["endpoint"]
            if not isinstance(raw_ep, str) or not raw_ep:
                return Failure("SERVICE_NOT_READY", "service", "empty endpoint")
        except (ValueError, KeyError, TypeError) as exc:
            return Failure("SERVICE_NOT_READY", "service", str(exc))
        if raw_ep.startswith("/"):
            return urljoin(self.base_url + "/", raw_ep)
        scheme = urlsplit(self.base_url).scheme
        # HBox's bare Pod IP ports serve plain HTTP; TLS belongs to its control
        # and proxy URLs. An explicit scheme or proxy path keeps its own protocol.
        if self.cfg.platform == "hbox" and "/" not in raw_ep:
            scheme = "http"
        return raw_ep if "://" in raw_ep else f"{scheme}://{raw_ep}"

    async def upload(self, handle: ResourceHandle, path: str, content: bytes, *, timeout: float) -> Failure | None:
        resp = await self._req(
            "POST",
            f"/v1/sandboxes/{handle.id}/proxy/44772/files/upload",
            timeout=timeout,
            headers=self.proxy_headers(handle),
            files=[
                ("metadata", ("metadata", json.dumps({"path": path, "mode": 600}), "application/json")),
                ("file", (path, content, "application/octet-stream")),
            ],
        )
        if isinstance(resp, Failure):
            return resp
        return None if resp.is_success else Failure("UPLOAD_FAILED", "upload", str(resp.status_code))

    async def download(self, handle: ResourceHandle, path: str, *, timeout: float) -> bytes | None | Failure:
        resp = await self._req(
            "GET",
            f"/v1/sandboxes/{handle.id}/proxy/44772/files/download",
            timeout=timeout,
            headers=self.proxy_headers(handle),
            params={"path": path},
        )
        if isinstance(resp, Failure):
            return resp
        if resp.status_code == 404:
            return None
        return resp.content if resp.is_success else Failure("DOWNLOAD_FAILED", "download", str(resp.status_code))


class HBoxClient(OpenSandboxClient):
    """HBox's OpenSandbox API: explicit project, nested state and server SAT.

    Execd command/file operations remain shared with OpenSandbox. The SAT
    authenticates the HBox proxy; the client-generated token authenticates execd.
    """

    def __init__(self, cfg: SandboxConfig, session_id: str) -> None:
        super().__init__(cfg, session_id)
        self._access_tokens: dict[str, str] = {}

    async def _req(
        self,
        method: str,
        path: str,
        *,
        timeout: float,
        json_body: JsonObject | None = None,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
        files: Sequence[UploadFileField] | None = None,
    ) -> httpx.Response | Failure:
        # HBox control APIs select a namespace by project. The SAT proxy derives
        # it from its token; a project query there triggers a different ACL/403.
        if "/proxy/" not in path:
            params = {**(params or {}), "project": self.project}
        return await super()._req(
            method, path, timeout=timeout, json_body=json_body, headers=headers, params=params, files=files
        )

    def proxy_headers(self, handle: ResourceHandle) -> dict[str, str]:
        return {**super().proxy_headers(handle), "X-Sandbox-Access-Token": self._access_tokens[handle.id]}

    @observe_phase("sandbox/create", failure=Failure)
    async def create(
        self,
        *,
        image: str,
        ports: tuple[int, ...],
        resources: ResourceSpec,
        ttl: float,
        token: str,
        op_id: str,
        timeout: float,
    ) -> tuple[str, str] | Failure:
        response = await self._req(
            "POST",
            "/v1/sandboxes",
            timeout=timeout,
            json_body={
                "image": {"uri": image},
                "entrypoint": ["sleep", "inf"],
                "resources": _format_k8s_resources(resources),
                "lifecycleMinutes": ceil(ttl / 60),
                "ratio": 1,
                "ports": [{"containerPort": port, "name": f"p{port}"} for port in sorted({18080, 44772, *ports})],
                "env": {"EXECD_ACCESS_TOKEN": token},
                "metadata": {"purpose": "agent-rl-" + self.session_id, "operation_id": op_id},
            },
        )
        if isinstance(response, Failure):
            return Failure("CREATE_FAILED", "create", f"{op_id}: {response.code}/{response.phase}: {response.detail}")
        created = decode_create_response(response, op_id)
        if not isinstance(created, Failure):
            sat = response.json().get("accessToken")
            if isinstance(sat, str) and sat:
                self._access_tokens[created[0]] = sat
        # Return a known ID even if SAT is malformed so Runtime can delete it.
        return created

    async def get_info(self, sandbox_id: str, *, timeout: float) -> JsonObject | Failure:
        info = await super().get_info(sandbox_id, timeout=timeout)
        if isinstance(info, Failure):
            return info
        status = info.get("status")
        if not isinstance(status, dict) or not isinstance(status.get("state"), str):
            return Failure("SANDBOX_RESPONSE_INVALID", "monitor", "status.state must be str")
        if sandbox_id not in self._access_tokens:
            return Failure("SANDBOX_RESPONSE_INVALID", "monitor", "create response missing accessToken")
        return {**info, "state": status["state"].lower()}


class EnvGatewayClient:
    """统一沙箱网关 env-gateway (pbox / hbox / dbox) 适配实现（保留 HBox URL query token）。"""

    def __init__(self, cfg: SandboxConfig) -> None:
        self.cfg: SandboxConfig = cfg
        self.base_url: str = cfg.endpoint.rstrip("/")
        self.cluster_name: GatewayCluster = cfg.cluster_name
        self.user: str = cfg.user
        self.project: str = cfg.project
        self.aksk: str = Path(cfg.credential_file).read_text().strip()
        self.http: httpx.AsyncClient = httpx.AsyncClient(timeout=30.0, trust_env=False, event_hooks=HTTP_EVENT_HOOKS)

    @staticmethod
    def _env_route(env_url: str, sub_path: str) -> str:
        """在 `?token=...` 之前安全拼接 `/exec` 等子路径，兼容 PBox 前缀与 HBox query token。"""
        parts = urlsplit(env_url)
        joined_path = parts.path.rstrip("/") + "/" + sub_path.lstrip("/")
        return urlunsplit((parts.scheme, parts.netloc, joined_path, parts.query, parts.fragment))

    async def _req(
        self,
        method: str,
        url: str,
        *,
        timeout: float,
        json_body: JsonObject | None = None,
        use_stream_timeout: bool = False,
    ) -> httpx.Response | Failure:
        req_timeout: float | None = None if use_stream_timeout else 30.0
        try:
            async with asyncio.timeout(timeout):
                return await self.http.request(method, url, json=json_body, timeout=req_timeout)
        except (httpx.HTTPError, TimeoutError) as exc:
            return Failure("SANDBOX_IO", "http", f"{method} {url}: {type(exc).__name__}")

    @observe_phase("sandbox/create", failure=Failure)
    async def create(
        self,
        *,
        image: str,
        ports: tuple[int, ...],
        resources: ResourceSpec,
        ttl: float,
        token: str,
        op_id: str,
        timeout: float,
    ) -> tuple[str, str] | Failure:
        resp = await self._req(
            "POST",
            f"{self.base_url}/envs",
            timeout=timeout,
            json_body={
                "env": image,
                "user": self.user,
                "cluster_name": self.cluster_name,
                "ttl_seconds": int(ttl),
                "extra_params": {
                    "project": self.project,
                    "aksk": self.aksk,
                    "resources": _format_k8s_resources(resources),
                },
            },
        )
        if isinstance(resp, Failure):
            return Failure("CREATE_FAILED", "create", f"{op_id}: {resp.code}/{resp.phase}: {resp.detail}")
        if resp.status_code >= 500:
            return Failure("CREATE_FAILED", "create", f"{op_id}: HTTP {resp.status_code}")
        if resp.status_code == 429:
            return Failure("RESOURCE_RATE_LIMITED", "create", "429")
        if not resp.is_success:
            return Failure("CREATE_REJECTED", "create", str(resp.status_code))
        try:
            env_info: JsonObject = resp.json()["env"]
            env_id: JsonValue = env_info["env_id"]
            env_url: JsonValue = env_info["url"]
            if not isinstance(env_id, str) or not isinstance(env_url, str):
                raise TypeError("env_id/url must be str")
            return env_id, env_url
        except (ValueError, KeyError, TypeError) as exc:
            return Failure("CREATE_FAILED", "create", f"{op_id}: invalid create response: {type(exc).__name__}: {exc}")

    @observe_phase("sandbox/ready", failure=Failure)
    async def wait_ready(self, handle: ResourceHandle, *, timeout: float) -> Failure | None:
        try:
            async with asyncio.timeout(timeout):
                while True:
                    resp = await self._req("GET", f"{self.base_url}/envs/{handle.id}", timeout=5.0)
                    if not isinstance(resp, Failure) and resp.is_success:
                        data = _response_object(resp, "create")
                        if isinstance(data, Failure):
                            return data
                        status: JsonValue = data.get("status")
                        if not isinstance(status, str):
                            return Failure("SANDBOX_RESPONSE_INVALID", "create", "status must be str")
                        if status in ("error", "deleted"):
                            return Failure("SANDBOX_NOT_READY", "create", handle.id)
                        if status == "ready":
                            raw_url: JsonValue = data.get("url")
                            target_url: str = raw_url if isinstance(raw_url, str) and raw_url else handle.url
                            health = await self._req(
                                "GET",
                                self._env_route(target_url, "/health"),
                                timeout=5.0,
                            )
                            if not isinstance(health, Failure) and health.is_success:
                                body = _response_object(health, "create")
                                if isinstance(body, Failure):
                                    return body
                                if type(body.get("ok")) is not bool:
                                    return Failure("SANDBOX_RESPONSE_INVALID", "create", "ok must be bool")
                                if body["ok"]:
                                    return None
                    await asyncio.sleep(1.0)
        except TimeoutError:
            return Failure("SANDBOX_NOT_READY", "create", handle.id)

    async def resolve_endpoint(self, handle: ResourceHandle, port: int, *, timeout: float) -> str | Failure:
        # env.url exposes exec/files control APIs, with no declared mapping for
        # arbitrary application ports. Never publish it as a business endpoint.
        raise ValueError("env_gateway does not expose service ports; use opensandbox for multi-container services")

    async def delete(self, sandbox_id: str, *, timeout: float) -> Failure | None:
        try:
            async with asyncio.timeout(timeout):
                while True:
                    resp = await self._req(
                        "DELETE",
                        f"{self.base_url}/envs/{sandbox_id}",
                        timeout=10.0,
                    )
                    if not isinstance(resp, Failure):
                        if resp.status_code == 404:
                            return None
                        if resp.is_success:
                            body = _response_object(resp, "delete")
                            if isinstance(body, Failure):
                                return body
                            if type(body.get("ok")) is not bool:
                                return Failure("SANDBOX_RESPONSE_INVALID", "delete", "ok must be bool")
                            if body["ok"]:
                                return None
                    await asyncio.sleep(0.5)
        except TimeoutError:
            return Failure("DELETE_FAILED", "delete", sandbox_id)

    async def exec(self, handle: ResourceHandle, command: str, *, cwd: str, timeout: float) -> ExecOutput | Failure:
        timeout_sec: int = max(1, int(timeout))
        resp = await self._req(
            "POST",
            self._env_route(handle.url, "/exec"),
            timeout=timeout,
            json_body={"command": command, "cwd": cwd, "timeout_sec": timeout_sec, "detach": False},
            use_stream_timeout=True,
        )
        if isinstance(resp, Failure) or not resp.is_success:
            return Failure("COMMAND_UNKNOWN", "command", handle.id)
        try:
            body = _response_object(resp, "command")
            if isinstance(body, Failure):
                return body
            rc: JsonValue = body["return_code"]
            if type(rc) is not int:
                raise TypeError("return_code must be int")
            return ExecOutput(rc, str(body.get("stdout", "")), str(body.get("stderr", "")))
        except (ValueError, KeyError, TypeError) as exc:
            return Failure("COMMAND_UNKNOWN", "command", type(exc).__name__)

    async def upload(self, handle: ResourceHandle, path: str, content: bytes, *, timeout: float) -> Failure | None:
        resp = await self._req(
            "POST",
            self._env_route(handle.url, "/upload"),
            timeout=timeout,
            json_body={"target_path": path, "content_b64": base64.b64encode(content).decode()},
        )
        if isinstance(resp, Failure) or not resp.is_success:
            return Failure("UPLOAD_FAILED", "upload", path)
        body = _response_object(resp, "upload")
        if isinstance(body, Failure):
            return body
        if type(body.get("ok")) is not bool:
            return Failure("SANDBOX_RESPONSE_INVALID", "upload", "ok must be bool")
        return None if body["ok"] else Failure("UPLOAD_FAILED", "upload", path)

    async def download(self, handle: ResourceHandle, path: str, *, timeout: float) -> bytes | None | Failure:
        resp = await self._req(
            "POST",
            self._env_route(handle.url, "/download"),
            timeout=timeout,
            json_body={"source_path": path},
        )
        if isinstance(resp, Failure):
            return resp
        if resp.status_code == 404:
            return None
        if not resp.is_success:
            return Failure("DOWNLOAD_FAILED", "download", str(resp.status_code))
        try:
            body = _response_object(resp, "download")
            if isinstance(body, Failure):
                return body
            if not bool(body.get("ok")):
                return Failure("DOWNLOAD_FAILED", "download", "gateway response is not ok")
            b64_str: JsonValue = body["content_b64"]
            if not isinstance(b64_str, str):
                raise TypeError("content_b64 must be str")
            return base64.b64decode(b64_str)
        except (ValueError, KeyError, TypeError) as exc:
            return Failure("DOWNLOAD_FAILED", "download", type(exc).__name__)

    async def aclose(self) -> None:
        await self.http.aclose()


def make_sandbox_client(cfg: SandboxConfig, session_id: str) -> OpenSandboxClient | EnvGatewayClient:
    if cfg.backend == "env_gateway":
        return EnvGatewayClient(cfg)
    if cfg.platform == "hbox":
        return HBoxClient(cfg, session_id)
    return OpenSandboxClient(cfg, session_id)


class OpenSandboxCommands:
    """Explicit optional command-ID capability, bound to one sandbox."""

    def __init__(self, client: OpenSandboxClient, handle: ResourceHandle, request_seconds: float = 5) -> None:
        self.client = client
        self.request_seconds = request_seconds
        self.handle = handle
        self.path = f"/v1/sandboxes/{handle.id}/proxy/44772"
        self.headers = client.proxy_headers(handle)

    async def start_command(self, command: str, cwd: str, timeout_sec: float) -> str | Failure:
        try:
            async with asyncio.timeout(self.request_seconds):
                async with self.client.http.stream(
                    "POST",
                    self.client.base_url + self.path + "/command",
                    headers=self.headers,
                    json={
                        "command": command,
                        "cwd": cwd,
                        "background": True,
                        "timeout": max(1, int(timeout_sec * 1000)),
                    },
                    timeout=None,
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        event = decode_execd_event(line)
                        if event is None:
                            continue
                        if event["type"] == "init" and isinstance(event.get("text"), str) and event["text"]:
                            return event["text"]
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            return Failure("JOB_LAUNCH", "launch", type(exc).__name__)
        return Failure("JOB_LAUNCH", "launch", "missing native command ID")

    async def get_command_status(self, command_id: str) -> dict[str, bool | int | None] | Failure:
        response = await self.client._req(
            "GET", self.path + "/command/status/" + quote(command_id, safe=""), headers=self.headers, timeout=5
        )
        if isinstance(response, Failure):
            return response
        try:
            if not response.is_success:
                if response.status_code in (409, 503):
                    # An inactive route may be transient, or the container may
                    # already be dead. Only the control plane can distinguish
                    # these; never infer an exit code from a failed proxy read.
                    state = await self.client.get_info(self.handle.id, timeout=5)
                    if isinstance(state, Failure) and state.code == "SANDBOX_RESPONSE_INVALID":
                        return state
                    if not isinstance(state, Failure):
                        if not isinstance(state.get("state"), str):
                            return Failure("SANDBOX_RESPONSE_INVALID", "monitor", "state must be str")
                        if state.get("state") == "failed":
                            details = state.get("status") or {}
                            if not isinstance(details, dict):
                                return Failure("SANDBOX_RESPONSE_INVALID", "monitor", "status must be object")
                            reason = details.get("reason") or details.get("message", "")
                            observation = current_observation()
                            if observation:
                                observation.emit(
                                    "sandbox_failed",
                                    sandbox_id=self.handle.id,
                                    resource_name=self.handle.name,
                                    native_command_id=command_id,
                                    state="failed",
                                    reason=reason,
                                )
                            return Failure("SANDBOX_TERMINATED", "monitor", f"{self.handle.id}: {reason}")
                return Failure("COMMAND_UNKNOWN", "monitor", str(response.status_code))
            status = _response_object(response, "monitor")
            if isinstance(status, Failure):
                return status
            return decode_command_status(status, self.handle.id, command_id)
        except (ValueError, KeyError, TypeError) as exc:
            return Failure("COMMAND_UNKNOWN", "monitor", str(exc))

    async def get_command_output(self, command_id: str) -> dict[str, str] | Failure:
        response = await self.client._req(
            "GET",
            self.path + "/command/" + quote(command_id, safe="") + "/logs",
            headers=self.headers,
            # This is a terminal log read, rather than a short status poll.
            timeout=self.request_seconds,
        )
        if isinstance(response, Failure):
            return response
        if not response.is_success:
            return Failure("COMMAND_UNKNOWN", "output", str(response.status_code))
        return {"stdout": response.text, "stderr": ""}

    async def interrupt_command(self, command_id: str) -> Failure | None:
        response = await self.client._req(
            "DELETE",
            self.path + "/command",
            params={"id": command_id},
            headers=self.headers,
            timeout=min(5.0, self.request_seconds),
        )
        if isinstance(response, Failure):
            return response
        return None if response.is_success else Failure("STOP_UNCONFIRMED", "stop", str(response.status_code))
