"""Harness install primitives: volume selection plus ordered install steps."""

from __future__ import annotations

import asyncio
import base64
import os
import shlex
from pathlib import Path
from typing import Any
from uuid import uuid4

import mini_agent as ma
from mini_agent import Failure
from mini_agent.protocol import InstallStage

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    PackageMirrorSpec,
    SandboxVolume,
)


def collect_create_volumes(harness: ma.HarnessSpec, *, include_harness_mounts: bool) -> tuple[SandboxVolume, ...]:
    """Only the agent box may attach the harness read-only runtime mounts."""
    if not include_harness_mounts:
        return ()
    volumes: list[SandboxVolume] = []
    seen: set[str] = set()
    for step in harness.install:
        if not isinstance(step, ma.MountInstall):
            continue
        if step.mount_path in seen:
            raise ValueError(f"duplicate harness mount path: {step.mount_path}")
        seen.add(step.mount_path)
        volumes.append(
            SandboxVolume(
                mount_path=step.mount_path,
                sub_path=step.sub_path,
                host_path=step.source,
                read_only=step.read_only,
                propagate_to_compose=step.propagate_to_compose,
            )
        )
    return tuple(volumes)


async def run_package_mirror(
    client: Any,
    handle: Any,
    spec: PackageMirrorSpec | None,
    *,
    offline: bool,
) -> Failure | None:
    """Apply the optional package mirror once, before any install step."""
    if spec is None or (offline and spec.skip_when_offline):
        return None
    if spec.script_path is not None:
        # stdin 注入而非上传临时脚本：DinD 内层 /tmp 常是 tmpfs，docker cp 落盘对 exec 不可见
        # （`sh: cannot open /tmp/xt-mirror-*.sh`），单盒与 DinD 统一走零临时文件路径。
        # 脚本仅几 KB，base64 内联远低于 ARG_MAX；POSIX 管道退出码就是 sh -s 的真实退出码。
        encoded = base64.b64encode(Path(spec.script_path).read_bytes()).decode("ascii")
        # env 必须挂到 sh -s 本身；若放在 printf 前只会影响 printf，脚本进程读不到。
        runner = _env_prefix(spec.env) + "sh"
        # 缺少 base64 时显式失败：管道无 pipefail，空流会让 sh -s 以 rc=0 静默跳过镜像配置。
        return await _exec_ok(
            client,
            handle,
            f"command -v base64 >/dev/null && printf '%s' {shlex.quote(encoded)} | base64 -d | {runner} -s",
            timeout=spec.timeout_sec,
            code="PKG_MIRROR_FAILED",
        )
    if not spec.argv:
        return None
    return await _exec_ok(
        client, handle, shlex.join(spec.argv), env=spec.env, timeout=spec.timeout_sec, code="PKG_MIRROR_FAILED"
    )


async def run_harness_install(
    client: Any,
    handle: Any,
    harness: ma.HarnessSpec,
    *,
    stage: InstallStage,
    offline: bool,
    request_timeout: float,
) -> Failure | None:
    """Execute the install steps of one stage in declaration order."""
    if harness.install_stage != stage:
        return None
    for step in harness.install:
        if isinstance(step, ma.MountInstall):
            err = await _check_mount(client, handle, step)
        elif isinstance(step, ma.ArchiveInstall):
            err = await install_archive(client, handle, step, timeout=request_timeout)
        elif isinstance(step, ma.FileInstall):
            err = await _install_file(client, handle, step, timeout=request_timeout)
        elif isinstance(step, ma.CommandInstall):
            err = await _install_command(client, handle, step, offline=offline, request_timeout=request_timeout)
        else:
            raise TypeError(f"unsupported install step: {type(step).__name__}")
        if isinstance(err, Failure):
            return err
    return None


async def _check_mount(client: Any, handle: Any, step: ma.MountInstall) -> Failure | None:
    if step.check_path is None:
        return None
    checked = await client.exec(handle, f"test -e {shlex.quote(step.check_path)}", cwd="/", timeout=30.0)
    if isinstance(checked, Failure):
        return checked
    return None if checked.return_code == 0 else Failure("HARNESS_MOUNT_MISSING", "install", step.check_path)


_NODE_CACHE_MIN_BYTES = 10 * 1024 * 1024


def _read_bundle_bytes(host_tar: str) -> bytes:
    """Read a bundle archive, transparently caching large archives in node-
    local storage.

    Avoids simultaneous shared-filesystem read storms when many concurrent workers unpack the same large runtime
    archive on a node. Falls back cleanly to direct reads on any local FS error.
    """
    src_path = Path(host_tar)
    try:
        st = src_path.stat()
    except OSError:
        return src_path.read_bytes()
    if st.st_size < _NODE_CACHE_MIN_BYTES:
        return src_path.read_bytes()

    cache_dir = Path(os.environ.get("XTUNER_RUNTIME_CACHE_DIR", "/tmp/xtuner_runtime_cache"))
    cache_file = cache_dir / f"{st.st_size}_{st.st_mtime_ns}_{src_path.name}"
    try:
        if cache_file.is_file() and cache_file.stat().st_size == st.st_size:
            return cache_file.read_bytes()
    except OSError:
        pass

    data = src_path.read_bytes()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = cache_dir / f".{cache_file.name}.{os.getpid()}.{uuid4().hex}.tmp"
        tmp_file.write_bytes(data)
        os.replace(tmp_file, cache_file)
    except OSError:
        pass
    return data


def _build_tar_extract_cmd(
    host_tar: str,
    remote_tar: str,
    dest_dir: str,
    *,
    no_same_owner: bool = False,
) -> str:
    """Build a tar extraction command using pigz when available for gzipped
    archives."""
    owner_flag = "--no-same-owner " if no_same_owner else ""
    q_tar = shlex.quote(remote_tar)
    q_dest = shlex.quote(dest_dir)
    if host_tar.endswith((".tar.gz", ".tgz")):
        return (
            f"if command -v pigz >/dev/null 2>&1; then "
            f"tar {owner_flag}--use-compress-program=pigz -xf {q_tar} -C {q_dest}; "
            f"else tar {owner_flag}-xf {q_tar} -C {q_dest}; fi"
        )
    return f"tar {owner_flag}-xf {q_tar} -C {q_dest}"


# ArchiveInstall needs the remote path for unpacking; implement it in a dedicated helper so the
# upload return contract (Failure | None) stays untouched.
async def install_archive(client: Any, handle: Any, step: ma.ArchiveInstall, *, timeout: float) -> Failure | None:
    remote = f"/tmp/xt-install-{uuid4().hex}.tar"
    payload = await asyncio.to_thread(_read_bundle_bytes, step.source)
    uploaded = await client.upload(handle, remote, payload, timeout=timeout)
    if isinstance(uploaded, Failure):
        return uploaded
    chmod = " && chmod -R a+rX " + shlex.quote(step.dest) if step.world_readable else ""
    tar_extract = _build_tar_extract_cmd(step.source, remote, step.dest, no_same_owner=True)
    command = f"mkdir -p {shlex.quote(step.dest)} && {tar_extract}{chmod} && rm -f {shlex.quote(remote)}"
    return await _exec_ok(client, handle, command, timeout=timeout, code="HARNESS_INSTALL_FAILED")


async def _install_file(client: Any, handle: Any, step: ma.FileInstall, *, timeout: float) -> Failure | None:
    uploaded = await client.upload(handle, step.dest, Path(step.source).read_bytes(), timeout=timeout)
    if isinstance(uploaded, Failure):
        return uploaded
    return await _exec_ok(
        client,
        handle,
        f"chmod {step.mode:o} {shlex.quote(step.dest)}",
        timeout=timeout,
        code="HARNESS_INSTALL_FAILED",
    )


async def _install_command(
    client: Any, handle: Any, step: ma.CommandInstall, *, offline: bool, request_timeout: float
) -> Failure | None:
    check = step.check_argv
    if check is not None:
        hit = await _probe_command(client, handle, check, cwd=step.cwd, timeout=step.timeout_sec)
        if isinstance(hit, Failure):
            return hit
        if hit:
            return None
    if step.requires_network and offline:
        return Failure(
            "HARNESS_OFFLINE_INSTALL_UNSUPPORTED",
            "install",
            f"offline sandbox cannot run: {shlex.join(step.argv) or 'check-only step'}",
        )
    if not step.argv:
        return Failure("HARNESS_PREINSTALLED_MISSING", "install", shlex.join(check or ()))
    for dest, source in step.files.items():
        up = await client.upload(handle, dest, Path(source).read_bytes(), timeout=request_timeout)
        if isinstance(up, Failure):
            return up
    err = await _exec_ok(
        client,
        handle,
        shlex.join(step.argv),
        env=step.env,
        cwd=step.cwd,
        timeout=step.timeout_sec,
        code="HARNESS_INSTALL_FAILED",
    )
    if isinstance(err, Failure):
        return err
    if check is None:
        return None
    hit = await _probe_command(client, handle, check, cwd=step.cwd, timeout=step.timeout_sec)
    if isinstance(hit, Failure):
        return hit
    return None if hit else Failure("HARNESS_PREINSTALLED_MISSING", "install", shlex.join(check))


async def _probe_command(
    client: Any, handle: Any, argv: tuple[str, ...], *, cwd: str, timeout: float
) -> bool | Failure:
    result = await client.exec(handle, shlex.join(argv), cwd=cwd, timeout=timeout)
    return result if isinstance(result, Failure) else result.return_code == 0


def _env_prefix(env: dict[str, str] | None) -> str:
    if not env:
        return ""
    return "/usr/bin/env " + " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items())) + " "


async def _exec_ok(
    client: Any,
    handle: Any,
    command: str,
    *,
    timeout: float,
    code: str,
    env: dict[str, str] | None = None,
    cwd: str = "/tmp",
) -> Failure | None:
    result = await client.exec(handle, _env_prefix(env) + command, cwd=cwd, timeout=timeout)
    if isinstance(result, Failure):
        return result
    return (
        None
        if result.return_code == 0
        else Failure(code, "install", f"rc={result.return_code}: {result.stderr[-1500:]}")
    )
