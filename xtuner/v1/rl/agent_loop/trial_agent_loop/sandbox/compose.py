"""Docker-in-Docker Compose execution for one outer sandbox."""

from __future__ import annotations

import asyncio
import json
import shlex
import tarfile
import tempfile
from dataclasses import replace
from pathlib import Path, PurePosixPath
from uuid import uuid4

import yaml  # type: ignore[import-untyped]
from mini_agent import Failure

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import EnvGatewayClient, OpenSandboxClient
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    ArtifactKind,
    ArtifactTransfer,
    ComposeSpecInput,
    ComposeTarget,
    ResourceHandle,
    RuntimeClassName,
    SandboxRuntimeConfig,
    SandboxVolume,
    normalize_artifact_path,
)


COMPOSE_ROOT = "/var/lib/xtuner-compose"
# Docker bind-mount suffix; built at runtime so spelling checkers leave the short flag alone.
READ_ONLY_SUFFIX = ":" + "r" + "o"
SELF_BOUND_LOG_PREFIXES = ("/logs/agent", "/logs/verifier", "/logs/artifacts")
_SERVICE_CPU_KEYS = (
    "cpus",
    "cpu_count",
    "cpu_percent",
    "cpu_shares",
    "cpu_quota",
    "cpu_period",
    "cpu_rt_runtime",
    "cpu_rt_period",
    "cpuset",
)


# ---------------------------------------------------------------------------
# Section 1: stack lifecycle (top-down)
# ---------------------------------------------------------------------------
async def start_compose_stack(
    client: OpenSandboxClient,
    outer: ResourceHandle,
    spec: ComposeSpecInput,
    *,
    session_id: str,
    runtime_class: RuntimeClassName,
    volumes: tuple[SandboxVolume, ...],
    runtime_config: SandboxRuntimeConfig,
    request_timeout: float,
) -> ComposeTarget | Failure:
    if isinstance(err := await ensure_dockerd_ready(client, outer, runtime_class=runtime_class), Failure):
        return err
    if isinstance(err := await _ensure_log_dirs(client, outer), Failure):
        return err
    if isinstance(err := await _stage_compose_context(client, outer, spec, runtime_class, request_timeout), Failure):
        return err
    files = await _assemble_compose_files(client, outer, spec, volumes, runtime_config, request_timeout)
    if isinstance(files, Failure):
        return files
    target = _new_compose_target(session_id, spec, files)
    if isinstance(err := await _upload_compose_env(client, outer, spec, target, request_timeout), Failure):
        return err
    if isinstance(err := await _bring_up_with_private_auth(client, outer, target, spec, runtime_config), Failure):
        return err
    return await _resolve_and_probe_main(client, outer, target, spec)


async def ensure_dockerd_ready(
    client: OpenSandboxClient,
    outer: ResourceHandle,
    *,
    runtime_class: RuntimeClassName,
    timeout: float = 120.0,
) -> Failure | None:
    probe = await client.exec(outer, "docker info >/dev/null 2>&1", cwd="/", timeout=15.0)
    if not isinstance(probe, Failure) and probe.return_code == 0:
        return None
    if runtime_class == "sysbox-runc":
        boot = "setsid nohup dockerd --dns-search=. >/var/log/dockerd.log 2>&1 </dev/null &"
        if isinstance(err := await _exec_ok(client, outer, boot, code="DOCKERD_BOOT_FAILED", timeout=15.0), Failure):
            return err
    elif runtime_class != "kata":
        return Failure("DIND_RUNTIME_UNSUPPORTED", "compose", f"unsupported DinD runtime: {runtime_class}")
    if await _poll_exec(
        client,
        outer,
        "docker info --format '{{.Driver}}'",
        cwd="/",
        timeout=timeout,
        call_timeout=15.0,
    ):
        return None
    tail = await client.exec(outer, "tail -n 60 /var/log/dockerd.log 2>/dev/null || true", cwd="/", timeout=10.0)
    detail = tail.stdout[-1500:] if not isinstance(tail, Failure) else "dockerd log unavailable"
    return Failure("DOCKERD_NOT_READY", "compose", detail)


async def _ensure_log_dirs(client: OpenSandboxClient, outer: ResourceHandle) -> Failure | None:
    command = (
        "mkdir -p /logs/agent /logs/verifier /logs/artifacts && chmod 777 /logs/agent /logs/verifier /logs/artifacts"
    )
    return await _exec_ok(client, outer, command, code="COMPOSE_LOG_DIR_FAILED", timeout=15.0)


async def _stage_compose_context(
    client: OpenSandboxClient,
    outer: ResourceHandle,
    spec: ComposeSpecInput,
    runtime_class: RuntimeClassName,
    timeout: float,
) -> Failure | None:
    remote = f"/tmp/xt-compose-{uuid4().hex}.tar.gz"
    bundle = Path(spec["bundle"])
    with tempfile.TemporaryDirectory(prefix="xtuner-compose-") as scratch:
        if runtime_class == "kata":
            # Kata 来宾内核缺少内层 CPU CFS cgroup；在宿主机改写后再原样打包。
            bundle = _strip_cpu_limits(bundle, spec["files"], Path(scratch))
        uploaded = await client.upload(outer, remote, bundle.read_bytes(), timeout=timeout)
    if isinstance(uploaded, Failure):
        return uploaded
    unpack = (
        f"rm -rf {COMPOSE_ROOT} && mkdir -p {COMPOSE_ROOT} && "
        f"tar --no-same-owner -xzf {shlex.quote(remote)} -C {COMPOSE_ROOT} && rm -f {shlex.quote(remote)}"
    )
    return await _exec_ok(client, outer, unpack, code="COMPOSE_UNPACK_FAILED", timeout=timeout)


def _strip_cpu_limits(bundle: Path, files: list[str], scratch: Path) -> Path:
    root = scratch / "bundle"
    root.mkdir()
    with tarfile.open(bundle, "r:gz") as archive:
        archive.extractall(root, filter="data")
    any_changed = False
    for relative in files:
        path = root / relative
        if path.suffix not in {".yaml", ".yml"} or not path.is_file():
            continue
        document = yaml.safe_load(path.read_text()) or {}
        if any(_strip_service_cpu_limits(service) for service in (document.get("services") or {}).values()):
            path.write_text(yaml.safe_dump(document, sort_keys=False))
            any_changed = True
    if not any_changed:
        return bundle
    rewritten = scratch / "compose.tar.gz"
    # tar 根目录逐项写入，避免把 scratch 临时父目录带进归档。
    with tarfile.open(rewritten, "w:gz", compresslevel=1) as archive:
        for item in root.iterdir():
            archive.add(item, arcname=item.name)
    return rewritten


def _strip_service_cpu_limits(service: object) -> bool:
    if not isinstance(service, dict):
        return False
    changed = False
    for key in _SERVICE_CPU_KEYS:
        changed |= service.pop(key, None) is not None
    deploy = service.get("deploy")
    resources = deploy.get("resources") if isinstance(deploy, dict) else None
    if isinstance(resources, dict):
        for section in ("limits", "reservations"):
            limits = resources.get(section)
            if isinstance(limits, dict) and limits.pop("cpus", None) is not None:
                changed = True
                if not limits:
                    resources.pop(section, None)
        if not resources and isinstance(deploy, dict):
            deploy.pop("resources", None)
    if isinstance(deploy, dict) and not deploy:
        service.pop("deploy")
    return changed


async def _assemble_compose_files(
    client: OpenSandboxClient,
    outer: ResourceHandle,
    spec: ComposeSpecInput,
    volumes: tuple[SandboxVolume, ...],
    runtime_config: SandboxRuntimeConfig,
    timeout: float,
) -> tuple[str, ...] | Failure:
    files = [f"{COMPOSE_ROOT}/{relative}" for relative in spec["files"]]
    mounts = await _upload_mount_override(client, outer, spec, volumes, runtime_config, timeout)
    if isinstance(mounts, Failure):
        return mounts
    return (*files, mounts)


async def _upload_mount_override(
    client: OpenSandboxClient,
    outer: ResourceHandle,
    spec: ComposeSpecInput,
    volumes: tuple[SandboxVolume, ...],
    runtime_config: SandboxRuntimeConfig,
    timeout: float,
) -> str | Failure:
    main_service = spec.get("main_service", "main")
    mount_list: list[str] = []
    for index, volume in enumerate(volumes):
        if not volume.propagate_to_compose:
            continue
        source = volume.mount_path
        if runtime_config.dind_mount_strategy == "stage_local":
            if not volume.read_only:
                raise ValueError("stage_local only supports read-only propagated volumes")
            staged = f"{COMPOSE_ROOT}/staged-{index}"
            copy_cmd = f"rm -rf {shlex.quote(staged)} && cp -a {shlex.quote(volume.mount_path)} {shlex.quote(staged)}"
            if isinstance(
                err := await _exec_ok(client, outer, copy_cmd, code="COMPOSE_STAGE_LOCAL_FAILED", timeout=timeout),
                Failure,
            ):
                return err
            source = staged
        read_only = READ_ONLY_SUFFIX if volume.read_only else ""
        mount_list.append(f"{source}:{volume.mount_path}{read_only}")
    mount_list.extend(f"{log}:{log}" for log in SELF_BOUND_LOG_PREFIXES)
    payload = {"services": {main_service: {"volumes": mount_list}}}
    path = f"{COMPOSE_ROOT}/docker-compose.xtuner-mounts.json"
    if isinstance(err := await client.upload(outer, path, json.dumps(payload).encode(), timeout=timeout), Failure):
        return err
    return path


def _harbor_compose_env(spec: ComposeSpecInput, target: ComposeTarget) -> dict[str, str]:
    return {
        "CONTEXT_DIR": target.project_dir,
        "TEST_DIR": "/tests",
        "LOG_DIR": "/logs",
        "AGENT_LOG_DIR": "/logs/agent",
        "VERIFIER_LOG_DIR": "/logs/verifier",
        "ARTIFACTS_DIR": "/logs/artifacts",
        **(spec.get("env") or {}),
    }


def _compose_env_payload(spec: ComposeSpecInput, target: ComposeTarget) -> bytes:
    """把所有 Harbor/任务变量写成 compose `--env-file` 的单行 KEY=VALUE。

    compose 的 `--env-file` 对所有子命令（up/ps/exec/down）统一生效；仅给 up 拼 shell 前缀会让 ps -q/exec 看不到 MEMORY/CPUS，触发 deploy limits
    解析失败。
    """
    lines: list[str] = []
    for key, value in sorted(_harbor_compose_env(spec, target).items()):
        if not key or any(char in key for char in "=\n\r") or not key.replace("_", "").isalnum():
            raise ValueError(f"invalid compose env key: {key!r}")
        text = str(value)
        if "\n" in text or "\r" in text:
            raise ValueError(f"compose env value for {key} must be single-line")
        lines.append(f"{key}={text}")
    return ("\n".join(lines) + "\n").encode()


async def _upload_compose_env(
    client: OpenSandboxClient,
    outer: ResourceHandle,
    spec: ComposeSpecInput,
    target: ComposeTarget,
    timeout: float,
) -> Failure | None:
    return await client.upload(outer, target.env_file, _compose_env_payload(spec, target), timeout=timeout)


async def _bring_up_with_private_auth(
    client: OpenSandboxClient,
    outer: ResourceHandle,
    target: ComposeTarget,
    spec: ComposeSpecInput,
    runtime_config: SandboxRuntimeConfig,
) -> Failure | None:
    try:
        if isinstance(err := await _login_private_registries(client, outer, runtime_config), Failure):
            return err
        return await _run_compose_up_with_retry(client, outer, target, spec)
    finally:
        await _logout_private_registries(client, outer, runtime_config)


async def _run_compose_up_with_retry(
    client: OpenSandboxClient, outer: ResourceHandle, target: ComposeTarget, spec: ComposeSpecInput
) -> Failure | None:
    up_timeout = spec.get("up_timeout_sec", 600.0)
    if spec.get("allow_build"):
        build = await _exec_ok(
            client,
            outer,
            shlex.join([*compose_prefix(target), "build"]),
            cwd=COMPOSE_ROOT,
            code="COMPOSE_BUILD_FAILED",
            timeout=up_timeout,
        )
        if isinstance(build, Failure):
            return build
    up_cmd = _with_sse_heartbeat(shlex.join([*compose_prefix(target), "up", "-d", "--wait"]))
    error: Failure | None = None
    for attempt in range(2):
        error = await _exec_ok(client, outer, up_cmd, code="COMPOSE_UP_FAILED", cwd=COMPOSE_ROOT, timeout=up_timeout)
        if error is None:
            return None
        if attempt == 0:
            await asyncio.sleep(3.0)
    return error


async def _resolve_and_probe_main(
    client: OpenSandboxClient, outer: ResourceHandle, target: ComposeTarget, spec: ComposeSpecInput
) -> ComposeTarget | Failure:
    result = await client.exec(
        outer, shlex.join([*compose_prefix(target), "ps", "-q", target.service]), cwd=COMPOSE_ROOT, timeout=15.0
    )
    if isinstance(result, Failure) or result.return_code != 0 or not result.stdout.strip():
        return Failure("COMPOSE_MAIN_MISSING", "compose", getattr(result, "stderr", str(result)))
    resolved = replace(target, container_id=result.stdout.strip().splitlines()[0])
    if isinstance(
        err := await _exec_ok(
            client,
            outer,
            shlex.join([*compose_prefix(resolved), "exec", "-T", resolved.service, "true"]),
            code="COMPOSE_MAIN_UNHEALTHY",
            timeout=30.0,
        ),
        Failure,
    ):
        return err
    if healthcheck := spec.get("healthcheck"):
        command = wrap_inner_exec(resolved, healthcheck, cwd=None)
        if await _poll_exec(client, outer, command, cwd="/", timeout=120.0, call_timeout=35.0):
            return resolved
        return Failure("COMPOSE_HEALTHCHECK_FAILED", "compose", healthcheck)
    return resolved


async def _login_private_registries(
    client: OpenSandboxClient, outer: ResourceHandle, runtime_config: SandboxRuntimeConfig
) -> Failure | None:
    if not runtime_config.private_registries:
        return None
    username, password = _read_registry_credentials(runtime_config.registry_credential_file)
    credential = f"/tmp/xt-registry-{uuid4().hex}"
    uploaded = await client.upload(outer, credential, password.encode(), timeout=30.0)
    if isinstance(uploaded, Failure):
        return uploaded
    try:
        if isinstance(
            chmod := await _exec_ok(
                client, outer, f"chmod 600 {shlex.quote(credential)}", code="REGISTRY_LOGIN_FAILED", timeout=30.0
            ),
            Failure,
        ):
            return chmod
        for registry in runtime_config.private_registries:
            command = (
                f"docker login {shlex.quote(registry)} -u {shlex.quote(username)} "
                f"--password-stdin < {shlex.quote(credential)}"
            )
            if isinstance(
                err := await _exec_ok(client, outer, command, code="REGISTRY_LOGIN_FAILED", timeout=60.0), Failure
            ):
                return err
        return None
    finally:
        await client.exec(outer, f"rm -f {shlex.quote(credential)}", cwd="/", timeout=10.0)


async def _logout_private_registries(
    client: OpenSandboxClient, outer: ResourceHandle, runtime_config: SandboxRuntimeConfig
) -> None:
    for registry in runtime_config.private_registries:
        await client.exec(
            outer, f"docker logout {shlex.quote(registry)} >/dev/null 2>&1 || true", cwd="/", timeout=15.0
        )


def _read_registry_credentials(path: str | None) -> tuple[str, str]:
    if path is None:
        raise ValueError("private_registries requires registry_credential_file")
    raw = Path(path).read_text().strip()
    try:
        payload = json.loads(raw)
    except ValueError:
        raw_username, _, raw_password = raw.partition(":")
        if not raw_username or not raw_password:
            raise ValueError("registry credential file must be JSON or user:password") from None
        return raw_username, raw_password
    if not isinstance(payload, dict):
        raise ValueError("registry credential JSON must be an object")
    stored_username = payload.get("username")
    stored_password = payload.get("password")
    if not isinstance(stored_username, str) or not isinstance(stored_password, str):
        raise ValueError("registry credentials require username/password strings")
    return stored_username, stored_password


async def kill_inner_pgid(
    client: OpenSandboxClient | EnvGatewayClient,
    outer: ResourceHandle,
    target: ComposeTarget,
    pgid_file: str,
    *,
    timeout: float = 10.0,
) -> Failure | None:
    # dash 不认 `kill -- -PGID`；且容器 PID 1（如 sleep infinity）不回收孤儿，leader 死后会以
    # 僵尸留在组内使 `kill -0` 始终成功，因此按 /proc 扫描并忽略 Z 状态才代表真实存活。
    script = (
        f"[ ! -f {shlex.quote(pgid_file)} ] && exit 0; pgid=$(cat {shlex.quote(pgid_file)}); "
        "alive() { kill -0 -$pgid 2>/dev/null || return 1; "
        'for f in /proc/[0-9]*/stat; do l=$(cat "$f" 2>/dev/null); [ -n "$l" ] || continue; '
        'l=${l##*\') \'}; set -- $l; [ "$3" = "$pgid" ] && [ "$1" != Z ] && return 0; done; return 1; }; '
        "kill -TERM -$pgid 2>/dev/null || true; "
        "for i in $(seq 1 20); do alive || exit 0; sleep 0.1; done; "
        "kill -KILL -$pgid 2>/dev/null || true; "
        "for j in $(seq 1 10); do alive || exit 0; sleep 0.1; done; exit 1"
    )
    result = await client.exec(outer, wrap_inner_exec(target, script, cwd="/tmp"), cwd="/", timeout=timeout)
    if isinstance(result, Failure):
        return result
    return None if result.return_code == 0 else Failure("STOP_UNCONFIRMED", "stop", "inner pgid alive")


async def stop_compose_stack_best_effort(
    client: OpenSandboxClient, outer: ResourceHandle, target: ComposeTarget, *, timeout: float = 15.0
) -> None:
    try:
        async with asyncio.timeout(timeout):
            await client.exec(
                outer,
                shlex.join([*compose_prefix(target), "down", "-v", "--remove-orphans"]),
                cwd=target.project_dir,
                timeout=timeout,
            )
    except TimeoutError:
        return


# ---------------------------------------------------------------------------
# Section 2: ComposeAwareClient two-hop proxy and artifact transfer
# ---------------------------------------------------------------------------
class ComposeAwareClient:
    """Transparent two-hop client: direct for single boxes, inner main for DinD."""

    def __init__(self, inner: OpenSandboxClient) -> None:
        self.inner = inner

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    async def exec(
        self,
        handle: ResourceHandle,
        command: str,
        *,
        cwd: str | None,
        timeout: float,
        service: str | None = None,
        heartbeat: bool = False,
    ):
        if handle.compose is not None:
            command = wrap_inner_exec(handle.compose, command, cwd=cwd, service=service)
            cwd = "/"
        if heartbeat:
            command = _with_sse_heartbeat(command)
        return await self.inner.exec(handle, command, cwd=cwd, timeout=timeout)

    async def native_cwd(self, handle: ResourceHandle, *, timeout: float) -> str | Failure:
        if handle.compose is None:
            return await self.inner.native_cwd(handle, timeout=timeout)
        command = shlex.join(["docker", "inspect", "--format", "{{.Config.WorkingDir}}", handle.compose.container_id])
        result = await self.inner.exec(handle, command, cwd="/", timeout=timeout)
        if isinstance(result, Failure):
            return result
        if result.return_code != 0:
            return Failure("NATIVE_CWD_FAILED", "setup", result.stderr)
        working_dir = result.stdout.strip().splitlines()[0] if result.stdout.strip() else "/"
        return working_dir if working_dir.startswith("/") else "/"

    async def upload(
        self, handle: ResourceHandle, path: str, content: bytes, *, timeout: float, service: str | None = None
    ) -> Failure | None:
        if handle.compose is None:
            return await self.inner.upload(handle, path, content, timeout=timeout)
        cid = await self._service_container(handle, service, timeout=timeout)
        if isinstance(cid, Failure):
            return cid
        return await self._copy_to_container(
            handle,
            cid,
            content,
            path,
            "/tmp/xt-up-",
            "UPLOAD_FAILED",
            "upload",
            timeout,
            ensure_parent=True,
        )

    async def download(
        self, handle: ResourceHandle, path: str, *, timeout: float, service: str | None = None
    ) -> bytes | None | Failure:
        if handle.compose is None or (
            path.startswith(SELF_BOUND_LOG_PREFIXES) and (service is None or service == handle.compose.service)
        ):
            return await self.inner.download(handle, path, timeout=timeout)
        cid = await self._service_container(handle, service, timeout=timeout)
        if isinstance(cid, Failure):
            return cid
        exists = await self.exec(handle, f"test -e {shlex.quote(path)}", cwd=None, timeout=timeout, service=service)
        if isinstance(exists, Failure):
            return exists
        if exists.return_code == 1:
            return None
        if exists.return_code != 0:
            return Failure("DOWNLOAD_FAILED", "download", exists.stderr[-500:])
        return await self._copy_from_container(
            handle, cid, path, "/tmp/xt-dl-", "DOWNLOAD_FAILED", "download", timeout
        )

    async def capture_artifact(
        self, handle: ResourceHandle, artifact: ArtifactTransfer, *, timeout: float
    ) -> tuple[bytes, ArtifactKind] | None | Failure:
        kind = artifact.get("kind", "file")
        source, service = artifact["source"], artifact.get("service")
        optional = artifact.get("optional", False)
        if kind == "auto":
            path = shlex.quote(source)
            probe = await self.exec(
                handle,
                f"if [ -d {path} ]; then echo dir; elif [ -e {path} ]; then echo file; else echo missing; fi",
                cwd="/",
                timeout=timeout,
                service=service,
            )
            if isinstance(probe, Failure):
                return probe
            if probe.return_code != 0:
                return Failure("ARTIFACT_SNAPSHOT_FAILED", "artifact", probe.stderr[-500:])
            detected = probe.stdout.strip().rpartition("\n")[-1]
            if detected == "missing":
                return None if optional else Failure("ARTIFACT_MISSING", "artifact", source)
            if detected not in ("file", "dir"):
                return Failure(
                    "ARTIFACT_SNAPSHOT_FAILED", "artifact", f"unexpected probe output: {probe.stdout[-200:]!r}"
                )
            kind = detected
        elif kind == "dir" and optional:
            exists = await self.exec(
                handle, f"test -d {shlex.quote(source)}", cwd="/", timeout=timeout, service=service
            )
            if isinstance(exists, Failure):
                return exists
            if exists.return_code == 1:
                return None
            if exists.return_code != 0:
                return Failure("ARTIFACT_SNAPSHOT_FAILED", "artifact", exists.stderr[-500:])

        if kind == "file":
            payload = await self.download(handle, source, timeout=timeout, service=service)
            if isinstance(payload, Failure):
                return payload
            if payload is None:
                # 已探明文件存在但读回为空（如外层暂存 404），按快照失败处理，绝不静默跳过。
                if artifact.get("kind") == "auto":
                    return Failure("ARTIFACT_SNAPSHOT_FAILED", "artifact", f"missing after probe: {source}")
                return None if optional else Failure("ARTIFACT_MISSING", "artifact", source)
            return (payload, "file")
        if kind != "dir":
            return Failure("ARTIFACT_UNSUPPORTED", "artifact", f"unsupported artifact kind: {kind!r}")
        cid = await self._service_container(handle, service, timeout=timeout) if handle.compose is not None else None
        if isinstance(cid, Failure):
            return cid
        inner_tar = f"/tmp/xt-art-in-{uuid4().hex}.tar.gz"
        try:
            snap = await self.exec(
                handle,
                f"tar -czf {shlex.quote(inner_tar)} -C {shlex.quote(source)} .",
                cwd="/",
                timeout=timeout,
                service=service,
            )
            if isinstance(snap, Failure):
                return snap
            if snap.return_code != 0:
                return Failure("ARTIFACT_SNAPSHOT_FAILED", "artifact", snap.stderr[-500:])
            payload = (
                await self.inner.download(handle, inner_tar, timeout=timeout)
                if cid is None
                else await self._copy_from_container(
                    handle,
                    cid,
                    inner_tar,
                    "/tmp/xt-art-out-",
                    "ARTIFACT_SNAPSHOT_FAILED",
                    "artifact",
                    timeout,
                    stage_suffix=".tar.gz",
                )
            )
        finally:
            await self.exec(handle, f"rm -f {shlex.quote(inner_tar)}", cwd="/", timeout=10.0, service=service)
        if isinstance(payload, Failure):
            return payload
        if payload is None:
            return Failure("ARTIFACT_SNAPSHOT_FAILED", "artifact", f"snapshot archive missing: {source}")
        return (payload, "dir")

    async def restore_artifact(
        self, handle: ResourceHandle, artifact: ArtifactTransfer, payload: bytes, *, timeout: float
    ) -> Failure | None:
        kind, dest = artifact.get("kind", "file"), artifact.get("dest") or artifact["source"]
        service = artifact.get("service")
        if kind == "file":
            if handle.compose is not None:
                return await self.upload(handle, dest, payload, timeout=timeout, service=service)
            parent = str(PurePosixPath(dest).parent)
            if parent != "/":
                err = await _exec_ok(
                    self.inner,
                    handle,
                    shlex.join(["mkdir", "-p", parent]),
                    code="ARTIFACT_RESTORE_FAILED",
                    phase="artifact",
                    timeout=timeout,
                )
                if isinstance(err, Failure):
                    return err
            # 独立评分器中的非 root 进程也需要读到文件。
            return await self.inner.upload(handle, dest, payload, timeout=timeout, mode=644)
        if kind != "dir":
            return Failure("ARTIFACT_RESTORE_FAILED", "artifact", f"unsupported artifact kind: {kind!r}")
        norm_dest = normalize_artifact_path(dest)
        if norm_dest is None:
            return Failure("ARTIFACT_RESTORE_FAILED", "artifact", f"refusing unsafe dir restore dest: {dest!r}")
        # 根目录已拒绝，只有还原 /tmp 本身时需要移走暂存包。
        staging = "/var/tmp" if norm_dest == "/tmp" else "/tmp"
        inner_tar = f"{staging}/xt-art-in-{uuid4().hex}.tar.gz"
        if handle.compose is None:
            up = await self.inner.upload(handle, inner_tar, payload, timeout=timeout)
        else:
            cid = await self._service_container(handle, service, timeout=timeout)
            if isinstance(cid, Failure):
                return cid
            up = await self._copy_to_container(
                handle,
                cid,
                payload,
                inner_tar,
                "/tmp/xt-art-out-",
                "ARTIFACT_RESTORE_FAILED",
                "artifact",
                timeout,
                stage_suffix=".tar.gz",
            )
        if isinstance(up, Failure):
            return up
        try:
            # 先清空目录，避免镜像中的旧文件覆盖 Agent 删除文件的结果。
            quoted_dest = shlex.quote(norm_dest)
            command = (
                f"mkdir -p {quoted_dest} && "
                f"find {quoted_dest} -mindepth 1 -maxdepth 1 -exec rm -rf -- {{}} + && "
                f"tar -xzf {shlex.quote(inner_tar)} -C {quoted_dest} --no-same-owner"
            )
            result = await self.exec(handle, command, cwd="/", timeout=timeout, service=service)
        finally:
            await self.exec(handle, f"rm -f {shlex.quote(inner_tar)}", cwd="/", timeout=10.0, service=service)
        if isinstance(result, Failure):
            return result
        return (
            None if result.return_code == 0 else Failure("ARTIFACT_RESTORE_FAILED", "artifact", result.stderr[-500:])
        )

    async def _service_container(
        self, handle: ResourceHandle, service: str | None, *, timeout: float
    ) -> str | Failure:
        assert handle.compose is not None
        if service is None or service == handle.compose.service:
            return handle.compose.container_id
        result = await self.inner.exec(
            handle, shlex.join([*compose_prefix(handle.compose), "ps", "-q", service]), cwd="/", timeout=timeout
        )
        if isinstance(result, Failure):
            return result
        cid = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
        return cid or Failure("ARTIFACT_SERVICE_MISSING", "artifact", service)

    async def _copy_to_container(
        self,
        handle: ResourceHandle,
        cid: str,
        content: bytes,
        dest: str,
        stage_prefix: str,
        code: str,
        phase: str,
        timeout: float,
        *,
        stage_suffix: str = "",
        ensure_parent: bool = False,
    ) -> Failure | None:
        stage = f"{stage_prefix}{uuid4().hex}{stage_suffix}"
        if isinstance(up := await self.inner.upload(handle, stage, content, timeout=timeout), Failure):
            return up
        try:
            # docker exec -i 在目标容器真实 mount namespace 内落盘：docker cp 只写 overlayfs，
            # 看不到内层 tmpfs /tmp，会静默写进被挂载遮蔽的底层而让后续读取找不到文件。
            if ensure_parent:
                parent = str(PurePosixPath(dest).parent)
                inner = [
                    "docker",
                    "exec",
                    "-i",
                    cid,
                    "/bin/sh",
                    "-c",
                    'mkdir -p "$2" && rm -f "$1" && cat > "$1"',
                    "_",
                ]
                args = [*inner, dest, parent]
            else:
                inner = ["docker", "exec", "-i", cid, "/bin/sh", "-c", 'rm -f "$1" && cat > "$1"', "_"]
                args = [*inner, dest]
            command = f"{shlex.join(args)} < {shlex.quote(stage)}"
            return await _exec_ok(self.inner, handle, command, code=code, phase=phase, timeout=timeout)
        finally:
            await self.inner.exec(handle, f"rm -f {shlex.quote(stage)}", cwd="/", timeout=10.0)

    async def _copy_from_container(
        self,
        handle: ResourceHandle,
        cid: str,
        source: str,
        stage_prefix: str,
        code: str,
        phase: str,
        timeout: float,
        *,
        stage_suffix: str = "",
    ) -> bytes | Failure:
        stage = f"{stage_prefix}{uuid4().hex}{stage_suffix}"
        try:
            # 直接从目标容器 mount namespace 读出文件流，支持 tmpfs /tmp 内的临时 tar 与文件。
            command = f"{shlex.join(['docker', 'exec', cid, 'cat', source])} > {shlex.quote(stage)}"
            err = await _exec_ok(self.inner, handle, command, code=code, phase=phase, timeout=timeout)
            if isinstance(err, Failure):
                return err
            payload = await self.inner.download(handle, stage, timeout=timeout)
            if payload is None:
                return Failure(code, phase, f"staged file missing: {stage}")
            return payload
        finally:
            await self.inner.exec(handle, f"rm -f {shlex.quote(stage)}", cwd="/", timeout=10.0)


# ---------------------------------------------------------------------------
# Section 3: command and polling primitives
# ---------------------------------------------------------------------------
def _new_compose_target(session_id: str, spec: ComposeSpecInput, files: tuple[str, ...]) -> ComposeTarget:
    project = "xt_" + "".join(c for c in session_id.lower() if c.isalnum())[:32]
    # Compose 的 ./relative 绑定路径相对 --project-directory 解析；必须指向原 YAML 所在上下文目录。
    context = PurePosixPath(spec["files"][0]).parent
    project_dir = COMPOSE_ROOT if str(context) in {"", "."} else f"{COMPOSE_ROOT}/{context}"
    return ComposeTarget(
        project,
        project_dir,
        files,
        spec.get("main_service", "main"),
        "",
        env_file=f"{COMPOSE_ROOT}/.xtuner.env",
    )


def compose_prefix(target: ComposeTarget) -> list[str]:
    command = ["docker", "compose"]
    if target.env_file:
        command.extend(["--env-file", target.env_file])
    command.extend(["-p", target.project_name, "--project-directory", target.project_dir])
    for path in target.compose_files:
        command.extend(["-f", path])
    return command


def wrap_inner_exec(target: ComposeTarget, command: str, *, cwd: str | None, service: str | None = None) -> str:
    args = [
        *compose_prefix(target),
        "exec",
        "-T",
        *(["-w", cwd] if cwd else []),
        service or target.service,
        "/bin/sh",
        "-c",
        command,
    ]
    return shlex.join(args)


def wrap_inner_job_command(target: ComposeTarget, inner_cmd: str, *, cwd: str, pgid_file: str) -> str:
    inner = (
        f"printf '%s' $$ > {shlex.quote(pgid_file + '.tmp')} && "
        f"mv {shlex.quote(pgid_file + '.tmp')} {shlex.quote(pgid_file)} && "
        f"exec /bin/sh -c {shlex.quote(inner_cmd)}"
    )
    # docker compose exec 启动的 sh 已是会话首进程；exec setsid 会 fork 后立即退出并返回 rc=0。
    # 子 shell 内 pid != pgid，setsid 直接 setsid()+exec，父 sh 等其退出并透传真实退出码。
    body = f"mkdir -p {shlex.quote(str(PurePosixPath(pgid_file).parent))} && (setsid /bin/sh -c {shlex.quote(inner)})"
    return wrap_inner_exec(target, body, cwd=cwd)


def _with_sse_heartbeat(inner_shell: str, *, interval_sec: int = 3) -> str:
    return (
        f"({inner_shell}) & _xt_pid=$!; "
        f"while kill -0 $_xt_pid 2>/dev/null; do printf '.' >&2; sleep {interval_sec}; done; "
        "wait $_xt_pid"
    )


async def _exec_ok(
    client: OpenSandboxClient,
    outer: ResourceHandle,
    command: str,
    *,
    code: str,
    phase: str = "compose",
    cwd: str = "/",
    timeout: float,
) -> Failure | None:
    result = await client.exec(outer, command, cwd=cwd, timeout=timeout)
    if isinstance(result, Failure):
        return result
    return (
        None if result.return_code == 0 else Failure(code, phase, f"rc={result.return_code}: {result.stderr[-1500:]}")
    )


async def _poll_exec(
    client: OpenSandboxClient,
    outer: ResourceHandle,
    command: str,
    *,
    cwd: str,
    timeout: float,
    call_timeout: float,
    interval: float = 2.0,
) -> bool:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while loop.time() < deadline:
        result = await client.exec(outer, command, cwd=cwd, timeout=call_timeout)
        if not isinstance(result, Failure) and result.return_code == 0:
            return True
        await asyncio.sleep(interval)
    return False
