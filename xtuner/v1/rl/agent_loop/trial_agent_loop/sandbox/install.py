"""Harness install primitives: volume selection plus ordered install steps."""

from __future__ import annotations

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
    request_timeout: float,
) -> Failure | None:
    """Apply the optional package mirror once, before any install step."""
    if spec is None or (offline and spec.skip_when_offline):
        return None
    if spec.script_path is not None:
        script = Path(spec.script_path).read_bytes()
        remote = f"/tmp/xt-mirror-{uuid4().hex}.sh"
        uploaded = await client.upload(handle, remote, script, timeout=request_timeout)
        if isinstance(uploaded, Failure):
            return uploaded
        command = f"sh {shlex.quote(remote)}"
    elif spec.argv:
        command = shlex.join(spec.argv)
    else:
        return None
    return await _exec_ok(client, handle, command, env=spec.env, timeout=spec.timeout_sec, code="PKG_MIRROR_FAILED")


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
    for step in harness.install:
        if harness.install_stage != stage:
            continue
        if isinstance(step, ma.MountInstall):
            if step.check_path is not None:
                checked = await client.exec(handle, f"test -e {shlex.quote(step.check_path)}", cwd="/", timeout=30.0)
                if isinstance(checked, Failure):
                    return checked
                if checked.return_code != 0:
                    return Failure("HARNESS_MOUNT_MISSING", "install", step.check_path)
            continue
        if isinstance(step, ma.ArchiveInstall):
            archived = await install_archive(client, handle, step, timeout=request_timeout)
            if isinstance(archived, Failure):
                return archived
            continue
        if isinstance(step, ma.FileInstall):
            uploaded = await client.upload(handle, step.dest, Path(step.source).read_bytes(), timeout=request_timeout)
            if isinstance(uploaded, Failure):
                return uploaded
            checked = await _exec_ok(
                client,
                handle,
                f"chmod {step.mode:o} {shlex.quote(step.dest)}",
                timeout=request_timeout,
                code="HARNESS_INSTALL_FAILED",
            )
            if isinstance(checked, Failure):
                return checked
            continue
        if isinstance(step, ma.CommandInstall):
            if step.check_argv is not None:
                checked = await client.exec(
                    handle, shlex.join(step.check_argv), cwd=step.cwd, timeout=step.timeout_sec
                )
                if isinstance(checked, Failure):
                    return checked
                if checked.return_code == 0:
                    continue
            if step.requires_network and offline:
                return Failure(
                    "HARNESS_OFFLINE_INSTALL_UNSUPPORTED",
                    "install",
                    f"offline sandbox cannot run: {shlex.join(step.argv) or 'check-only step'}",
                )
            if not step.argv:
                return Failure("HARNESS_PREINSTALLED_MISSING", "install", shlex.join(step.check_argv or ()))
            for dest, source in step.files.items():
                uploaded = await client.upload(handle, dest, Path(source).read_bytes(), timeout=request_timeout)
                if isinstance(uploaded, Failure):
                    return uploaded
            installed = await _exec_ok(
                client,
                handle,
                shlex.join(step.argv),
                env=step.env,
                cwd=step.cwd,
                timeout=step.timeout_sec,
                code="HARNESS_INSTALL_FAILED",
            )
            if isinstance(installed, Failure):
                return installed
            if step.check_argv is not None:
                rechecked = await client.exec(
                    handle, shlex.join(step.check_argv), cwd=step.cwd, timeout=step.timeout_sec
                )
                if isinstance(rechecked, Failure):
                    return rechecked
                if rechecked.return_code != 0:
                    return Failure("HARNESS_PREINSTALLED_MISSING", "install", shlex.join(step.check_argv))
            continue
        raise TypeError(f"unsupported install step: {type(step).__name__}")
    return None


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
    prefix = ""
    if env:
        prefix = "/usr/bin/env " + " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items())) + " "
    result = await client.exec(handle, prefix + command, cwd=cwd, timeout=timeout)
    if isinstance(result, Failure):
        return result
    return (
        None
        if result.return_code == 0
        else Failure(code, "install", f"rc={result.return_code}: {result.stderr[-1500:]}")
    )


# ArchiveInstall needs the remote path for unpacking; implement it in a dedicated helper so the
# upload return contract (Failure | None) stays untouched.
async def install_archive(client: Any, handle: Any, step: ma.ArchiveInstall, *, timeout: float) -> Failure | None:
    remote = f"/tmp/xt-install-{uuid4().hex}.tar"
    uploaded = await client.upload(handle, remote, Path(step.source).read_bytes(), timeout=timeout)
    if isinstance(uploaded, Failure):
        return uploaded
    chmod = " && chmod -R a+rX " + shlex.quote(step.dest) if step.world_readable else ""
    command = (
        f"mkdir -p {shlex.quote(step.dest)} && "
        f"tar --no-same-owner -xf {shlex.quote(remote)} -C {shlex.quote(step.dest)}"
        f"{chmod} && rm -f {shlex.quote(remote)}"
    )
    return await _exec_ok(client, handle, command, timeout=timeout, code="HARNESS_INSTALL_FAILED")
