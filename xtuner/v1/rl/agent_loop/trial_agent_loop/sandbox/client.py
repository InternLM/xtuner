"""Narrow OpenSandbox transport; no SDK or legacy runtime at import time."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import ceil, isfinite
from pathlib import Path
from typing import Callable, Mapping, Sequence, TypeAlias, cast
from urllib.parse import quote, urljoin, urlsplit, urlunsplit

import httpx
from mini_agent import Failure, JsonObject, JsonValue

from xtuner.v1.rl.agent_loop.trial_agent_loop.admission import QuotaSnapshot, QuotaUnavailable
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    GatewayCluster,
    NetworkPolicy,
    ResourceHandle,
    RuntimeClassName,
    SandboxRuntimeConfig,
    SandboxVolume,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import ResourceSpec
from xtuner.v1.rl.observability import current_observation, observe_phase
from xtuner.v1.rl.observability.sandbox_http import HTTP_EVENT_HOOKS, record_command_status


UploadFileField: TypeAlias = tuple[str, tuple[str, bytes | str, str]]

# failed 已失败，terminated/deleted 表示沙箱不可再服务命令；三者都必须立即结束等待。
_TERMINAL_SANDBOX_STATES = frozenset({"failed", "terminated", "deleted"})
# 仅幂等 GET 原地重试：创建与命令投递不可重放（AGENTS.md 非重放不变量）。
_GET_RETRY_BACKOFF: tuple[float, ...] = (0.5, 1.0)
_GET_RETRY_STATUSES = frozenset({502, 503, 504})


async def read_project_quota(sandbox_cfg: SandboxRuntimeConfig, quota_tenant: str | None = None) -> QuotaSnapshot:
    """One bounded read, separate from owned sandbox lifecycle clients."""
    started = time.time()
    try:
        key = Path(sandbox_cfg.credential_file).read_text().strip()
        if not key:
            raise QuotaUnavailable("credential_empty")
        endpoint = sandbox_cfg.endpoint.rstrip("/")
        parsed = urlsplit(endpoint)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.query or parsed.fragment:
            raise QuotaUnavailable("invalid_endpoint")
        if sandbox_cfg.backend != "opensandbox":
            raise QuotaUnavailable("unsupported_backend")
        if sandbox_cfg.platform == "hbox":
            if not quota_tenant:
                raise QuotaUnavailable("tenant_missing")
            url = endpoint + f"/v1/tenants/{quote(quota_tenant, safe='')}/quotas/{quote(sandbox_cfg.project, safe='')}"
            headers = {"Authorization": "Basic " + base64.b64encode(key.encode()).decode()}
            params = None
        else:
            url = endpoint + "/v1/resource-quotas"
            headers = {"OPEN-SANDBOX-API-KEY": key}
            params = {"project": sandbox_cfg.project}
        async with asyncio.timeout(3):
            async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=None) as client:
                response = await client.get(url, params=params, headers=headers)
                response.raise_for_status()
        body = response.json()
        if sandbox_cfg.platform == "hbox":
            ledger = body["admissionAvailable"]["manual"]
            raw = [ledger[k] for k in ("cpuCores", "memoryGi", "pods")]
            stamp = body.get("updatedAt")
        else:
            ledger = body["container"]
            values = [
                ledger[side][k] for side in ("quota", "usage") for k in ("cpuRequest", "memoryRequest", "sandboxes")
            ]
            if any(type(v) not in (int, float) or not isfinite(v) for v in values):
                raise QuotaUnavailable("invalid_resources")
            raw = [values[i] - values[i + 3] for i in range(3)]
            stamp = ledger["updatedAt"]
        if any(type(v) not in (int, float) or not isfinite(v) for v in raw) or raw[2] != int(raw[2]):
            raise QuotaUnavailable("invalid_resources")
        if stamp is None and sandbox_cfg.platform == "hbox":
            at = started
        else:
            dt = datetime.fromisoformat(stamp)
            if dt.utcoffset() != timedelta(0):
                raise QuotaUnavailable("invalid_timestamp")
            at = dt.timestamp()
        if not 0 <= datetime.now(timezone.utc).timestamp() - at <= 90:
            raise QuotaUnavailable("stale_timestamp")
        return QuotaSnapshot(at, tuple(max(0, v) for v in raw), hbox=sandbox_cfg.platform == "hbox")
    except QuotaUnavailable:
        raise
    except httpx.HTTPStatusError as exc:
        raise QuotaUnavailable(f"http_{exc.response.status_code}") from None
    except (TimeoutError, httpx.TimeoutException):
        raise QuotaUnavailable("timeout") from None
    except Exception as exc:
        # 只记录异常分类，认证值、报文与路径均不进入准入日志；取消不属于 Exception。
        raise QuotaUnavailable(type(exc).__name__) from None


def _response_object(response: httpx.Response, phase: str) -> JsonObject | Failure:
    """Decode only external JSON here; callers still own interface-specific
    fields."""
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
    """Preserve rejected, rate-limited and unknown create outcomes for the
    ledger."""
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
        if not isinstance(sid, str) or not sid:
            raise TypeError("sandbox id must be a nonempty str")
        return sid, ""
    except (ValueError, KeyError, TypeError) as exc:
        return Failure("CREATE_FAILED", "create", f"{op_id}: invalid create response: {type(exc).__name__}: {exc}")


def decode_execd_event(line: str) -> JsonObject | None:
    """Decode one SSE data event; completion still belongs to the stream
    owner."""
    if not line or line.startswith((":", "event:", "id:", "retry:")):
        return None
    event = json.loads(line[5:].strip() if line.startswith("data:") else line)
    if not isinstance(event, dict):
        raise TypeError("execd event must be an object")
    return event


def decode_command_status(status: JsonObject, sandbox_id: str, command_id: str) -> dict[str, bool | int | None]:
    """Decode bool running and an optional real rc; missing/negative rc stays
    visible."""
    running, rc = status["running"], status.get("exit_code")
    if type(running) is not bool or (rc is not None and type(rc) is not int):
        record_command_status(sandbox_id, command_id, "invalid_status", status)
        raise ValueError("invalid command status")
    if not running:
        if rc is None:
            record_command_status(sandbox_id, command_id, "not_running_without_exit_code", status)
        elif rc < 0:
            # Preserve provider timing for unexplained worker exits such
            # as -1; the original value still reaches the job owner.
            record_command_status(sandbox_id, command_id, "negative_exit_code", status)
    return {"running": running, "return_code": rc}


def _sandbox_diagnostics(info: JsonObject) -> dict[str, JsonValue]:
    """按白名单顺序提取平台诊断；status.reason/message → 顶层 reason/message/error →
    metadata.failureReason。"""
    status = info.get("status")
    metadata = info.get("metadata")
    # 1) DBox/HBox 标准失败原因，过滤 None 与空串。
    if isinstance(status, dict):
        details = {key: value for key in ("reason", "message") if (value := status.get(key)) not in (None, "")}
        if details:
            return details
    # 2) 顶层平铺诊断字段。
    details = {key: value for key in ("reason", "message", "error") if (value := info.get(key)) not in (None, "")}
    if details:
        return details
    # 3) DBox 官方失败原因字段。
    if isinstance(metadata, dict):
        failure_reason = metadata.get("failureReason")
        if failure_reason not in (None, ""):
            return {"failureReason": failure_reason}
    return {}


def _failed_sandbox_detail(sandbox_id: str, info: JsonObject) -> str:
    """提取平台失败诊断摘要；只认白名单字段，绝不序列化完整 Sandbox 对象。"""
    details = _sandbox_diagnostics(info)
    # 无诊断字段时保持裸 id，避免 env/token 等非诊断字段进入日志。
    if not details:
        return sandbox_id
    diag = json.dumps(details, ensure_ascii=False, sort_keys=True)
    return f"{sandbox_id}: {diag[:500]}"


class OpenSandboxClient:
    def __init__(self, cfg: SandboxRuntimeConfig, session_id: str) -> None:
        self.cfg: SandboxRuntimeConfig = cfg
        self.base_url: str = cfg.endpoint.rstrip("/")
        self.project: str = cfg.project
        self.session_id: str = session_id
        api_key: str = Path(cfg.credential_file).read_text().strip()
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
        retry_status: bool = True,
    ) -> httpx.Response | Failure:
        # 只有幂等 GET 在传输抖动或 502/503/504 时重试；重试退避计入本次 RPC 的总预算。
        retries = len(_GET_RETRY_BACKOFF) if method.upper() == "GET" else 0
        try:
            async with asyncio.timeout(timeout):
                attempt = 0
                while True:
                    if attempt:
                        await asyncio.sleep(_GET_RETRY_BACKOFF[attempt - 1])
                    try:
                        response = await self.http.request(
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
                    except (httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError):
                        if attempt >= retries:
                            raise
                        attempt += 1
                        continue
                    if retry_status and response.status_code in _GET_RETRY_STATUSES and attempt < retries:
                        attempt += 1
                        continue
                    return response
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
        network_policy: NetworkPolicy | None = None,
        runtime_class_name: RuntimeClassName | None = None,
        volumes: Sequence[SandboxVolume] = (),
        disable_project_data_mount: bool = True,
        on_status: Callable[[int], None] | None = None,
    ) -> tuple[str, str] | Failure:
        exposed: list[int] = sorted({18080, 44772, *ports})
        effective_runtime = runtime_class_name or self.cfg.runtime_class_name
        extensions: JsonObject = {
            "project": self.project,
            "sandboxGroup": self.session_id,
            "runtimeClassName": effective_runtime,
        }
        if not volumes and disable_project_data_mount:
            extensions["disableProjectDataMount"] = "true"
        payload: JsonObject = {
            **({"networkPolicy": network_policy.to_payload()} if network_policy is not None else {}),
            "image": {"uri": image},
            "entrypoint": ["sleep", "inf"],
            "timeout": int(ttl),
            "resourceRequests": _format_k8s_resources(resources),
            "ports": [{"containerPort": p, "name": f"p{p}", "protocol": "tcp"} for p in exposed],
            "env": {"EXECD_ACCESS_TOKEN": token},
            "extensions": extensions,
            "metadata": {"purpose": "agent-rl-" + self.session_id, "operation_id": op_id},
        }
        if volumes:
            if self.cfg.platform != "dbox":
                raise ValueError("Sandbox volumes require platform='dbox'")
            payload["volumes"] = [volume.to_payload() for volume in volumes]
        resp = await self._req("POST", "/v1/sandboxes", timeout=timeout, json_body=payload)
        if isinstance(resp, Failure):
            return Failure("CREATE_FAILED", "create", f"{op_id}: {resp.code}/{resp.phase}: {resp.detail}")
        if on_status is not None:
            on_status(resp.status_code)
        return decode_create_response(resp, op_id)

    async def update_network_policy(self, sandbox_id: str, policy: NetworkPolicy, *, timeout: float) -> Failure | None:
        resp = await self._req(
            "PUT",
            f"/v1/sandboxes/{sandbox_id}/network-policy",
            timeout=timeout,
            json_body=policy.to_payload(),
        )
        if isinstance(resp, Failure):
            return resp
        return (
            None if resp.is_success else Failure("NETWORK_POLICY_UPDATE_FAILED", "network", f"HTTP {resp.status_code}")
        )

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
                        if state.lower() in _TERMINAL_SANDBOX_STATES:
                            return Failure("SANDBOX_NOT_READY", "create", _failed_sandbox_detail(handle.id, info))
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

    def effective_expiry(self, ttl: float) -> int | None:
        """Return the positive expiry in seconds actually sent to this
        platform."""
        seconds = int(ttl)
        return seconds if seconds > 0 else None

    async def delete(self, sandbox_id: str, *, timeout: float) -> Failure | None:
        scope = asyncio.timeout(timeout)
        try:
            async with scope:
                await self._req("DELETE", f"/v1/sandboxes/{sandbox_id}", timeout=timeout)
                while True:
                    obs = await self._req("GET", f"/v1/sandboxes/{sandbox_id}", timeout=timeout)
                    if not isinstance(obs, Failure) and obs.status_code == 404:
                        return None
                    await asyncio.sleep(0.5)
        except TimeoutError:
            if not scope.expired():
                raise
            return Failure("DELETE_FAILED", "delete", sandbox_id)

    async def aclose(self) -> None:
        await self.http.aclose()

    async def exec(
        self, handle: ResourceHandle, command: str, *, cwd: str | None, timeout: float
    ) -> ExecOutput | Failure:
        stdout: list[str] = []
        stderr: list[str] = []
        completed = False
        return_code = 0
        try:
            async with asyncio.timeout(timeout):
                payload: JsonObject = {"command": command}
                if cwd is not None:
                    payload["cwd"] = cwd
                payload["timeout"] = max(1, int(timeout * 1000))
                async with self.http.stream(
                    "POST",
                    f"{self.base_url}/v1/sandboxes/{handle.id}/proxy/44772/command",
                    headers=self.proxy_headers(handle),
                    json=payload,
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
                            stdout.append(cast(str, event["text"]))
                        elif kind == "stderr":
                            stderr.append(cast(str, event["text"]))
                        elif kind == "error":
                            # execd's error event is terminal by itself and uses wire
                            # aliases, not the SDK object's normalized names.
                            return_code = int(cast(dict[str, str | int], event["error"])["evalue"])
                            completed = True
                        elif kind == "execution_complete":
                            completed = True
        except (httpx.HTTPError, TimeoutError, ValueError, TypeError, KeyError) as exc:
            return Failure("COMMAND_UNKNOWN", "command", type(exc).__name__)
        if not completed:
            return Failure("COMMAND_UNKNOWN", "command", "missing execd completion event")
        return ExecOutput(return_code, "".join(stdout), "".join(stderr))

    async def native_cwd(self, handle: ResourceHandle, *, timeout: float) -> str | Failure:
        # 省略 cwd，让 execd 返回镜像原生工作目录。
        result = await self.exec(handle, "pwd -P", cwd=None, timeout=timeout)
        if isinstance(result, Failure):
            return result
        if result.return_code != 0:
            return Failure("NATIVE_CWD_FAILED", "setup", result.stderr or f"pwd -P rc={result.return_code}")
        lines = result.stdout.splitlines()
        if len(lines) != 1 or not lines[0].startswith("/") or "\0" in lines[0]:
            return Failure("NATIVE_CWD_INVALID", "setup", "expected a single absolute pwd")
        return lines[0]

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


def _hbox_volume_payload(volume: SandboxVolume) -> JsonObject:
    """HBox 只支持 `gpfs://gpfs1|gpfs2/...` 只读卷，且会静默忽略 `subPath`。

    HBox 服务端直接按 `host.path` mkdir/挂载：`@project`、裸本地路径或中间经过
    symlink 的路径都会失败，调用方必须传入真实规范路径。`sub_path` 不能作为独立
    字段下发，这里拼进 `host.path`，请求体因此不含 `subPath`。
    """
    host_path = volume.host_path.strip()
    if not host_path.startswith("gpfs://"):
        raise ValueError(
            f"HBox volumes require a gpfs:// host_path (gpfs://gpfs1/... or gpfs://gpfs2/...), got {host_path!r}; "
            "@project and bare local paths are unsupported"
        )
    sub_path = (volume.sub_path or "").strip()
    if sub_path:
        if sub_path.startswith("/") or ".." in sub_path.split("/"):
            raise ValueError(f"HBox volume sub_path must be relative without '..': {sub_path!r}")
        host_path = f"{host_path.rstrip('/')}/{sub_path.strip('/')}"
    return {"host": {"path": host_path}, "mountPath": volume.mount_path, "readOnly": volume.read_only}


class HBoxClient(OpenSandboxClient):
    """HBox's OpenSandbox API: explicit project, nested state and server SAT.

    Execd command/file operations remain shared with OpenSandbox. The SAT authenticates the HBox proxy; the client-
    generated token authenticates execd.
    """

    def __init__(self, cfg: SandboxRuntimeConfig, session_id: str) -> None:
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
        retry_status: bool = True,
    ) -> httpx.Response | Failure:
        # HBox control APIs select a namespace by project. The SAT proxy derives
        # it from its token; a project query there triggers a different ACL/403.
        if "/proxy/" not in path:
            params = {**(params or {}), "project": self.project}
        return await super()._req(
            method,
            path,
            timeout=timeout,
            json_body=json_body,
            headers=headers,
            params=params,
            files=files,
            retry_status=retry_status,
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
        network_policy: NetworkPolicy | None = None,
        runtime_class_name: RuntimeClassName | None = None,
        volumes: Sequence[SandboxVolume] = (),
        on_status: Callable[[int], None] | None = None,
    ) -> tuple[str, str] | Failure:
        payload: JsonObject = {
            **({"networkPolicy": network_policy.to_payload()} if network_policy is not None else {}),
            "image": {"uri": image},
            "entrypoint": ["sleep", "inf"],
            "resources": _format_k8s_resources(resources),
            "lifecycleMinutes": ceil(ttl / 60),
            "ratio": 1,
            "ports": [{"containerPort": port, "name": f"p{port}"} for port in sorted({18080, 44772, *ports})],
            "env": {"EXECD_ACCESS_TOKEN": token},
            "metadata": {"purpose": "agent-rl-" + self.session_id, "operation_id": op_id},
        }
        if volumes:
            payload["volumes"] = [_hbox_volume_payload(volume) for volume in volumes]
        response = await self._req("POST", "/v1/sandboxes", timeout=timeout, json_body=payload)
        if isinstance(response, Failure):
            return Failure("CREATE_FAILED", "create", f"{op_id}: {response.code}/{response.phase}: {response.detail}")
        if on_status is not None:
            on_status(response.status_code)
        created = decode_create_response(response, op_id)
        if not isinstance(created, Failure):
            sat = response.json().get("accessToken")
            if isinstance(sat, str) and sat:
                self._access_tokens[created[0]] = sat
        # Return a known ID even if SAT is malformed so Runtime can delete it.
        return created

    def effective_expiry(self, ttl: float) -> int | None:
        """HBox accepts whole minutes rounded up, including subsecond TTLs."""
        seconds = ceil(ttl / 60) * 60
        return seconds if seconds > 0 else None

    async def get_info(self, sandbox_id: str, *, timeout: float) -> JsonObject | Failure:
        info = await super().get_info(sandbox_id, timeout=timeout)
        if isinstance(info, Failure):
            return info
        status = info.get("status")
        state = status.get("state") if isinstance(status, dict) else None
        if not isinstance(state, str):
            return Failure("SANDBOX_RESPONSE_INVALID", "monitor", "status.state must be str")
        if sandbox_id not in self._access_tokens:
            return Failure("SANDBOX_RESPONSE_INVALID", "monitor", "create response missing accessToken")
        return {**info, "state": state.lower()}


class EnvGatewayClient:
    """统一沙箱网关 env-gateway (pbox / hbox / dbox) 适配实现（保留 HBox URL query
    token）。"""

    def __init__(self, cfg: SandboxRuntimeConfig) -> None:
        self.cfg: SandboxRuntimeConfig = cfg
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
        runtime_class_name: RuntimeClassName | None = None,
        volumes: Sequence[SandboxVolume] = (),
    ) -> tuple[str, str] | Failure:
        if volumes:
            raise ValueError("env_gateway does not support sandbox volumes")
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
            if not isinstance(env_id, str) or not env_id:
                raise TypeError("env_id must be a nonempty str")
            # A usable ID still belongs to Runtime when connection parameters
            # are invalid. wait_ready reports that failure after receipt storage.
            env_url: JsonValue = env_info.get("url")
            return env_id, env_url if isinstance(env_url, str) else ""
        except (ValueError, KeyError, TypeError) as exc:
            return Failure("CREATE_FAILED", "create", f"{op_id}: invalid create response: {type(exc).__name__}: {exc}")

    @observe_phase("sandbox/ready", failure=Failure)
    async def wait_ready(self, handle: ResourceHandle, *, timeout: float) -> Failure | None:
        try:
            parts = urlsplit(handle.url)
            if parts.scheme not in {"http", "https"} or not parts.netloc:
                raise ValueError("url must be an absolute HTTP URL")
        except ValueError as exc:
            return Failure("CREATE_FAILED", "create", f"{handle.id}: invalid gateway url: {exc}")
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

    def effective_expiry(self, ttl: float) -> int | None:
        """Return the positive whole-second expiry accepted by Gateway."""
        seconds = int(ttl)
        return seconds if seconds > 0 else None

    async def delete(self, sandbox_id: str, *, timeout: float) -> Failure | None:
        scope = asyncio.timeout(timeout)
        try:
            async with scope:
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
            if not scope.expired():
                raise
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

    async def native_cwd(self, handle: ResourceHandle, *, timeout: float) -> Failure:
        return Failure(
            "NATIVE_CWD_UNSUPPORTED", "setup", f"EnvGateway requires an explicit workspace for {handle.name}"
        )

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


def make_sandbox_client(cfg: SandboxRuntimeConfig, session_id: str) -> OpenSandboxClient | EnvGatewayClient:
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
                        command_id = event.get("text")
                        if event["type"] == "init" and isinstance(command_id, str) and command_id:
                            return command_id
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            return Failure("JOB_LAUNCH", "launch", type(exc).__name__)
        return Failure("JOB_LAUNCH", "launch", "missing native command ID")

    async def get_command_status(self, command_id: str) -> dict[str, bool | int | None] | Failure:
        # execd 的 409/503 是「路由未激活或容器已死」的语义回执，由下方状态核对决定终态，
        # 不能按瞬时故障重试，否则会推迟 OOM 等终态的快速失败。
        response = await self.client._req(
            "GET",
            self.path + "/command/status/" + quote(command_id, safe=""),
            headers=self.headers,
            timeout=5,
            retry_status=False,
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
                        state_name = state.get("state")
                        if not isinstance(state_name, str):
                            return Failure("SANDBOX_RESPONSE_INVALID", "monitor", "state must be str")
                        if state_name.lower() in _TERMINAL_SANDBOX_STATES:
                            # 与 wait_ready 共用同一白名单；无诊断时 reason 为空串且 detail 保持裸 id。
                            details = _sandbox_diagnostics(state)
                            reason = json.dumps(details, ensure_ascii=False, sort_keys=True)[:500] if details else ""
                            observation = current_observation()
                            if observation:
                                observation.emit(
                                    "sandbox_failed",
                                    sandbox_id=self.handle.id,
                                    resource_name=self.handle.name,
                                    native_command_id=command_id,
                                    state=state_name.lower(),
                                    reason=reason,
                                )
                            return Failure(
                                "SANDBOX_TERMINATED", "monitor", _failed_sandbox_detail(self.handle.id, state)
                            )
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
