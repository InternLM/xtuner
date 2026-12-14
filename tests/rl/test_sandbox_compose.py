"""Compose two-hop lifecycle: NativeJob launch, artifacts, stop, YAML, auth."""

from __future__ import annotations

import asyncio
import io
import os
import shlex
import signal
import subprocess
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from mini_agent import ArchiveInstall, Failure

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox import compose as compose_mod
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox import jobs as jobs_mod
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.compose import (
    ComposeAwareClient,
    _bring_up_with_private_auth,
    _strip_cpu_limits,
    wrap_inner_job_command,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.install import install_archive, run_package_mirror
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.jobs import NativeJob
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    ComposeTarget,
    PackageMirrorSpec,
    ResourceHandle,
)


def _target(service: str = "main", cid: str = "cid-main") -> ComposeTarget:
    return ComposeTarget(
        "proj",
        "/ctx",
        ("environment/docker-compose.yaml",),
        service,
        cid,
        env_file="/var/lib/xtuner-compose/.xtuner.env",
    )


def _result(rc: int = 0, stdout: str = "", stderr: str = "") -> SimpleNamespace:
    return SimpleNamespace(return_code=rc, stdout=stdout, stderr=stderr)


def _handle(service: str = "main") -> ResourceHandle:
    return ResourceHandle("main", "sid", compose=_target(service))


class FakeInner:
    def __init__(self, *, test_exists: bool = True, ps_cid: str = "cid-controller") -> None:
        self.calls: list[tuple] = []
        self.test_exists = test_exists
        self.ps_cid = ps_cid

    async def exec(self, handle, command, *, cwd=None, timeout=None):
        self.calls.append(("exec", command))
        if " ps -q " in command:
            return _result(0, self.ps_cid + "\n")
        if "test -e" in command:
            return _result(0 if self.test_exists else 1)
        return _result()

    async def upload(self, handle, path, content, *, timeout=None):
        self.calls.append(("upload", path, bytes(content)))
        return None

    async def download(self, handle, path, *, timeout=None):
        self.calls.append(("download", path))
        return b"payload"


def test_inner_job_command_keeps_session_shell_and_propagates_exit_code(tmp_path):
    pgid_file = tmp_path / "worker.pgid"
    command = wrap_inner_job_command(_target(), "sleep 0.3; exit 42", cwd="/workspace", pgid_file=str(pgid_file))
    body = shlex.split(command)[-1]
    started = time.monotonic()
    result = subprocess.run(["/bin/sh", "-c", body], start_new_session=True, capture_output=True, timeout=10)
    elapsed = time.monotonic() - started
    assert result.returncode == 42
    assert elapsed >= 0.2, "setsid must not return early from the session leader"
    assert int(pgid_file.read_text())


def test_capture_and_restore_dir_use_service_container_and_clean_temporary_files():
    async def scenario():
        inner = FakeInner()
        client = ComposeAwareClient(inner)
        handle = _handle()
        payload, kind = await client.capture_artifact(
            handle, {"kind": "dir", "source": "/workspace", "service": "controller"}, timeout=5.0
        )
        assert kind == "dir" and payload == b"payload"
        commands = [call[1] for call in inner.calls if call[0] == "exec"]
        assert any(" ps -q controller" in command for command in commands)
        # docker exec cat 走目标容器 mount namespace，tmpfs /tmp 与普通路径都可读。
        assert any("docker exec cid-controller cat /tmp/xt-art-in-" in command for command in commands)
        assert any(command.startswith("docker compose") and "rm -f /tmp/xt-art-in-" in command for command in commands)
        assert any(command.startswith("rm -f /tmp/xt-art-out-") for command in commands)
        assert any(call[0] == "download" for call in inner.calls)

        inner.calls.clear()
        restored = await client.restore_artifact(
            handle, {"kind": "dir", "dest": "/workspace", "service": "controller"}, b"tar", timeout=5.0
        )
        assert restored is None
        commands = [call[1] for call in inner.calls if call[0] == "exec"]
        assert any(
            "docker exec -i cid-controller /bin/sh -c" in command
            and "/tmp/xt-art-in-" in command
            and "< /tmp/xt-art-out-" in command
            for command in commands
        )
        assert any("tar -xzf /tmp/xt-art-in-" in command for command in commands)
        assert any(command.startswith("docker compose") and "rm -f /tmp/xt-art-in-" in command for command in commands)
        assert any(command.startswith("rm -f /tmp/xt-art-out-") for command in commands)

    asyncio.run(scenario())


def test_capture_dir_still_removes_inner_tar_when_snapshot_is_cancelled():
    class CancelledTarInner(FakeInner):
        async def exec(self, handle, command, *, cwd=None, timeout=None):
            if "tar -czf" in command:
                self.calls.append(("exec", command))
                raise asyncio.CancelledError()
            return await super().exec(handle, command, cwd=cwd, timeout=timeout)

    async def scenario():
        inner = CancelledTarInner()
        client = ComposeAwareClient(inner)
        with pytest.raises(asyncio.CancelledError):
            await client.capture_artifact(_handle(), {"kind": "dir", "source": "/workspace"}, timeout=5.0)
        commands = [call[1] for call in inner.calls if call[0] == "exec"]
        assert any("rm -f /tmp/xt-art-in-" in command for command in commands)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "shell",
    [
        "/bin/sh",
        # Ubuntu/Debian 容器的 /bin/sh 是 dash；本机 /bin/sh 可能被改成 bash，因此显式再测 dash。
        pytest.param(
            "/usr/bin/dash",
            marks=pytest.mark.skipif(not Path("/usr/bin/dash").exists(), reason="dash not installed"),
        ),
    ],
)
def test_kill_inner_pgid_script_kills_setsid_group_under_posix_shell(tmp_path, shell):
    pgid_file = tmp_path / "worker.pgid"
    child = subprocess.Popen(
        [shell, "-c", f"printf '%s' $$ > {shlex.quote(str(pgid_file))}; exec sleep 60"],
        start_new_session=True,
    )
    # 宿主机测试进程是直接父进程：必须及时 reap，否则僵尸进程让 `kill -0` 一直成功。
    reaper = threading.Thread(target=child.wait)
    reaper.start()
    shells: list[subprocess.CompletedProcess] = []

    class RealShellClient:
        async def exec(self, handle, command, *, cwd=None, timeout=None):
            body = shlex.split(command)[-1]
            completed = subprocess.run([shell, "-c", body], capture_output=True, text=True, timeout=timeout or 10)
            shells.append(completed)
            return _result(completed.returncode, completed.stdout, completed.stderr)

    async def scenario():
        return await compose_mod.kill_inner_pgid(RealShellClient(), _handle(), _target(), str(pgid_file))

    try:
        deadline = time.monotonic() + 5
        while not pgid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        pgid = int(pgid_file.read_text())
        assert os.getpgid(child.pid) == pgid
        assert asyncio.run(scenario()) is None
        assert "Illegal number" not in shells[0].stderr
        reaper.join(timeout=5)
        assert child.returncode == -signal.SIGTERM
        with pytest.raises(ProcessLookupError):
            os.killpg(pgid, 0)
    finally:
        if child.poll() is None:
            child.kill()
        child.wait()
        reaper.join(timeout=5)


@pytest.mark.parametrize("source", ["/trusted/expected_flag.txt", "/logs/artifacts/out.json"])
def test_capture_file_honours_secondary_service(source):
    # 只有主服务的日志目录映射到外箱，副服务的同名路径仍须从容器读取。
    async def scenario():
        inner = FakeInner()
        client = ComposeAwareClient(inner)
        payload = await client.capture_artifact(
            _handle(),
            {"kind": "file", "source": source, "service": "controller"},
            timeout=5.0,
        )
        assert payload == (b"payload", "file")
        commands = [call[1] for call in inner.calls if call[0] == "exec"]
        assert any(" ps -q controller" in command for command in commands)
        assert any(f"test -e {source}" in command and "exec -T controller" in command for command in commands)
        assert any(f"docker exec cid-controller cat {source}" in command for command in commands)

    asyncio.run(scenario())


_FAKE_DOCKER = """#!/usr/bin/env python3
import os, re, subprocess, sys

ROOT = os.environ["FAKE_INNER_ROOT"]


def rewrite(text):
    for name in ("tmp", "opt", "workspace", "private"):
        text = re.sub(rf"(?<![\\w./])/{name}(?=/|$|[\\s'\\"])", ROOT + f"/{name}", text)
    return text


args = sys.argv[1:]
if args and args[0] == "compose":
    rest = args[args.index("exec") + 1:]
    if rest and rest[0] == "-T":
        rest = rest[1:]
    if len(rest) >= 2 and rest[0] == "-w":
        rest = rest[2:]
    sys.exit(subprocess.run(["/bin/sh", "-c", rewrite(rest[-1])]).returncode)
if args and args[0] == "exec":
    rest = args[1:]
    stdin = None
    if rest and rest[0] == "-i":
        rest, stdin = rest[1:], sys.stdin.buffer
    argv = rest[1:]
    if argv[:1] == ["/bin/sh"]:
        code = subprocess.run(
            ["/bin/sh", "-c", rewrite(argv[2]), *map(rewrite, argv[3:])], stdin=stdin
        ).returncode
        sys.exit(code)
    if argv[:1] == ["cat"]:
        sys.exit(subprocess.run(["/bin/cat", rewrite(argv[1])]).returncode)
sys.exit("fake docker: unsupported " + repr(args))
"""


class ShellInner:
    """Executes outer-box docker commands locally; fake docker owns the inner mount namespace.

    `inner_root` acts as the container's real mount namespace (the tmpfs /tmp case),
    while `outer_root` is the outer box filesystem used for stage files.
    """

    def __init__(self, tmp_path: Path) -> None:
        self.outer_root = tmp_path / "outer"
        self.inner_root = tmp_path / "inner"
        (self.outer_root / "tmp").mkdir(parents=True)
        (self.inner_root / "tmp").mkdir(parents=True)
        self.bin = tmp_path / "fakebin"
        self.bin.mkdir()
        docker = self.bin / "docker"
        docker.write_text(_FAKE_DOCKER)
        docker.chmod(0o755)
        self.calls: list[tuple] = []

    async def upload(self, handle, path, content, *, timeout=None):
        self.calls.append(("upload", path))
        target = self.outer_root / path.lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bytes(content))
        return None

    async def download(self, handle, path, *, timeout=None):
        self.calls.append(("download", path))
        return (self.outer_root / path.lstrip("/")).read_bytes()

    async def exec(self, handle, command, *, cwd=None, timeout=None):
        self.calls.append(("exec", command))
        # 外盒 stage 路径改写到临时根；内层 /tmp、/opt 由 fake docker 映射到 inner_root。
        for prefix in ("/tmp/xt-up-", "/tmp/xt-dl-", "/tmp/xt-art-out-"):
            command = command.replace(prefix, str(self.outer_root) + prefix)
        env = {
            **os.environ,
            "PATH": str(self.bin) + os.pathsep + os.environ["PATH"],
            "FAKE_INNER_ROOT": str(self.inner_root),
        }
        proc = subprocess.run(
            ["/bin/sh", "-c", command], capture_output=True, text=True, env=env, timeout=timeout or 10
        )
        return _result(proc.returncode, proc.stdout, proc.stderr)


def test_copy_roundtrip_streams_through_inner_container_mount_namespace(tmp_path):
    async def scenario():
        inner = ShellInner(tmp_path)
        client = ComposeAwareClient(inner)
        payload = b"\x00binary\xffpayload"
        assert await client.upload(_handle(), "/tmp/nested/dir/file.bin", payload, timeout=5.0) is None
        # 内容落在内层 mount namespace（tmpfs /tmp 情形），而不是外层 stage 所在 rootfs。
        assert (inner.inner_root / "tmp/nested/dir/file.bin").read_bytes() == payload
        assert await client.download(_handle(), "/tmp/nested/dir/file.bin", timeout=5.0) == payload
        assert not list((inner.outer_root / "tmp").iterdir())
        commands = [call[1] for call in inner.calls if call[0] == "exec"]
        assert commands and all("docker cp" not in command for command in commands)

    asyncio.run(scenario())


def test_install_archive_extracts_into_tmpfs_like_inner_tmp(tmp_path):
    source = tmp_path / "runtime.tar.gz"
    with tarfile.open(source, "w:gz") as archive:
        member = tarfile.TarInfo("bin/tool.txt")
        data = b"tool"
        member.size = len(data)
        archive.addfile(member, io.BytesIO(data))

    async def scenario():
        inner = ShellInner(tmp_path)
        client = ComposeAwareClient(inner)
        result = await install_archive(
            client, _handle(), ArchiveInstall(source=str(source), dest="/opt/runtime"), timeout=10.0
        )
        assert result is None, result
        assert (inner.inner_root / "opt/runtime/bin/tool.txt").read_text() == "tool"
        assert not list((inner.inner_root / "tmp").glob("xt-install-*.tar"))

    asyncio.run(scenario())


def test_compose_env_file_reaches_up_ps_exec_and_down():
    spec = {
        "bundle": "/tmp/environment.tar.gz",
        "files": ["environment/docker-compose.yaml"],
        "main_service": "main",
        "env": {"MEMORY": "4096M", "CPUS": "2"},
    }

    async def scenario():
        inner = FakeInner()
        target = compose_mod._new_compose_target("sid-env", spec, ("environment/docker-compose.yaml",))
        assert target.env_file == f"{compose_mod.COMPOSE_ROOT}/.xtuner.env"
        assert await compose_mod._upload_compose_env(inner, _handle(), spec, target, 5.0) is None
        uploaded = [call for call in inner.calls if call[0] == "upload" and call[1] == target.env_file]
        assert len(uploaded) == 1
        payload = uploaded[0][2].decode()
        assert "MEMORY=4096M" in payload and "CPUS=2" in payload
        assert "TEST_DIR=/tests" in payload and f"CONTEXT_DIR={target.project_dir}" in payload

        inner.calls.clear()
        assert await compose_mod._run_compose_up_with_retry(inner, _handle(), target, spec) is None
        up = next(call[1] for call in inner.calls if call[0] == "exec" and " up -d --wait" in call[1])
        assert up.count("--env-file") == 1 and target.env_file in up

        inner.calls.clear()
        resolved = await compose_mod._resolve_and_probe_main(inner, _handle(), target, spec)
        assert isinstance(resolved, ComposeTarget)
        commands = [call[1] for call in inner.calls if call[0] == "exec"]
        assert any(" ps -q main" in command and target.env_file in command for command in commands)
        assert any(" exec -T main true" in command and target.env_file in command for command in commands)

        inner.calls.clear()
        await compose_mod.stop_compose_stack_best_effort(inner, _handle(), target, timeout=5.0)
        down = next(call[1] for call in inner.calls if call[0] == "exec" and " down -v --remove-orphans" in call[1])
        assert target.env_file in down

    asyncio.run(scenario())


def test_download_propagates_probe_failure_instead_of_missing_file():
    class FailingProbeInner(FakeInner):
        async def exec(self, handle, command, *, cwd=None, timeout=None):
            if "test -e" in command:
                return Failure("EXECD_UNAVAILABLE", "exec", "execd timeout")
            return await super().exec(handle, command, cwd=cwd, timeout=timeout)

    async def scenario():
        client = ComposeAwareClient(FailingProbeInner())
        result = await client.download(_handle(), "/workspace/report.txt", timeout=5.0)
        assert isinstance(result, Failure) and result.code == "EXECD_UNAVAILABLE"

    asyncio.run(scenario())


def test_package_mirror_injects_script_into_inner_container_without_upload(tmp_path):
    script = tmp_path / "mirror.sh"
    script.write_text('printf "%s" "$MIRROR_TOKEN" > "$MIRROR_OUT"\n')
    out = tmp_path / "out.txt"
    spec = PackageMirrorSpec(
        script_path=str(script), env={"MIRROR_TOKEN": "nexus", "MIRROR_OUT": str(out)}, timeout_sec=5.0
    )

    async def scenario():
        inner = FakeInner()
        client = ComposeAwareClient(inner)
        assert await run_package_mirror(client, _handle(), spec, offline=False) is None
        assert not [call for call in inner.calls if call[0] == "upload"]
        (wrapped,) = [call[1] for call in inner.calls if call[0] == "exec"]
        assert "docker compose" in wrapped and "exec -T -w /tmp main /bin/sh -c" in wrapped
        assert "xt-mirror" not in wrapped
        body = shlex.split(wrapped)[-1]
        assert subprocess.run(["/bin/sh", "-c", body], capture_output=True, text=True, timeout=5).returncode == 0
        assert out.read_text() == "nexus"

        # 单盒（compose=None）同样零上传，直接向目标盒的 sh -s 注入。
        inner.calls.clear()
        assert await run_package_mirror(client, ResourceHandle("main", "sid"), spec, offline=False) is None
        assert not [call for call in inner.calls if call[0] == "upload"]
        (direct,) = [call[1] for call in inner.calls if call[0] == "exec"]
        assert direct.startswith("command -v base64 >/dev/null && printf '%s'") and "docker compose" not in direct
        assert subprocess.run(["/bin/sh", "-c", direct], capture_output=True, text=True, timeout=5).returncode == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("outer_failure", ["SANDBOX_OOM", "SANDBOX_TERMINATED", None])
def test_native_job_stop_runs_outer_stop_even_when_inner_kill_fails(monkeypatch, outer_failure):
    async def scenario():
        job = NativeJob.__new__(NativeJob)
        job.terminal = False
        job._launch = object()
        job.resource = SimpleNamespace(compose=_target())
        job.client = object()
        job.pgid_file = "/tmp/worker.pgid"
        job.directory = "/tmp"
        inner_failure = Failure("STOP_UNCONFIRMED", "stop", "inner pgid alive")
        monkeypatch.setattr(jobs_mod, "kill_inner_pgid", AsyncMock(return_value=inner_failure))
        job.command_id = "outer"
        status = Failure(outer_failure, "monitor", "box") if outer_failure else {"running": False, "return_code": 0}
        job._commands = SimpleNamespace(
            interrupt_command=AsyncMock(), get_command_status=AsyncMock(return_value=status)
        )
        assert await job.stop(1.0) is (None if outer_failure else inner_failure)
        assert job.terminal is bool(outer_failure)
        job._commands.interrupt_command.assert_awaited_once_with("outer")

    asyncio.run(scenario())


def _bundle(tmp_path: Path, files: dict[str, str]) -> Path:
    bundle = tmp_path / "bundle.tar.gz"
    with tarfile.open(bundle, "w:gz") as archive:
        for name, content in files.items():
            data = content.encode()
            member = tarfile.TarInfo(name)
            member.size, member.mode = len(data), 0o644
            archive.addfile(member, io.BytesIO(data))
    return bundle


def test_strip_cpu_limits_only_rewrites_touched_yaml(tmp_path):
    touched = "services:\n  main:\n    cpus: 2\n    image: x\n"
    untouched = "services:\n  main:\n    image: y\n"
    bundle = _bundle(tmp_path, {"environment/docker-compose.yaml": touched, "environment/other.yaml": untouched})
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    rewritten = _strip_cpu_limits(bundle, ["environment/docker-compose.yaml", "environment/other.yaml"], scratch)
    with tarfile.open(rewritten, "r:gz") as archive:
        stripped = archive.extractfile("environment/docker-compose.yaml").read().decode()
        preserved = archive.extractfile("environment/other.yaml").read().decode()
    assert "cpus" not in stripped and "image: x" in stripped
    assert preserved == untouched


def test_private_auth_logs_out_when_login_fails(monkeypatch):
    async def scenario():
        login = AsyncMock(return_value=Failure("REGISTRY_LOGIN_FAILED", "compose", "denied"))
        logout = AsyncMock()
        monkeypatch.setattr(compose_mod, "_login_private_registries", login)
        monkeypatch.setattr(compose_mod, "_logout_private_registries", logout)
        runtime_config = SimpleNamespace(private_registries=("registry.example",))
        result = await _bring_up_with_private_auth(
            AsyncMock(), ResourceHandle("outer", "sid"), _target(), {"bundle": "x", "files": []}, runtime_config
        )
        assert isinstance(result, Failure) and result.code == "REGISTRY_LOGIN_FAILED"
        logout.assert_awaited_once()

    asyncio.run(scenario())


class TestSeparateVerifier:
    """独立评分前，先在原服务采集，再按实际类型交接产物。"""

    def test_collect_and_heartbeat(self):
        # 超过 60 秒才包外层心跳，单箱不允许点名副服务。
        rt = SandboxRuntime.__new__(SandboxRuntime)
        inner = FakeInner()
        rt.client = ComposeAwareClient(inner)
        for timeout in (60, 120):
            step = {"service": "controller", "command": "dump", "timeout_sec": timeout}
            assert asyncio.run(rt.run_collect_step(_handle(), step)) is None
            command = inner.calls[-1][1]
            assert "exec -T controller" in command and ("_xt_pid=$!" in command) == (timeout > 60)
        assert asyncio.run(rt.run_collect_step(ResourceHandle("main", "sid"), step)).code == "COLLECT_UNSUPPORTED"

    @pytest.mark.parametrize(
        "kind,probe,expected",
        [
            ("auto", _result(0, "missing"), None),
            ("auto", _result(0, "garbled"), "ARTIFACT_SNAPSHOT_FAILED"),
            ("auto", _result(0, "file"), "DOWNLOAD_FAILED"),
        ],
    )
    def test_snapshot_optional_and_staging_error(self, kind, probe, expected):
        # 只有源路径确实缺失时才跳过可选产物；暂存下载 404 必须失败。
        inner = FakeInner()
        inner.exec = AsyncMock(return_value=probe)
        inner.download = AsyncMock(return_value=None)
        artifact = {"source": "/dump", "kind": kind, "optional": True}
        result = asyncio.run(ComposeAwareClient(inner).capture_artifact(_handle(), artifact, timeout=5))
        if expected is None:
            assert result is None
        else:
            assert isinstance(result, Failure) and result.code == expected

    def test_restore_dir_and_file(self, tmp_path):
        # 真实 tar 往返清理旧残留，文件还原建父目录并设 644，危险根路径直接拒绝。
        inner = ShellInner(tmp_path)
        work = inner.inner_root / "workspace"
        work.mkdir()
        (work / "answer").write_bytes(b"42")
        client = ComposeAwareClient(inner)
        payload, kind = asyncio.run(
            client.capture_artifact(_handle(), {"source": "/workspace", "kind": "auto"}, timeout=5)
        )
        assert kind == "dir"
        (work / "answer").unlink()
        (work / ".stale").touch()
        assert (
            asyncio.run(client.restore_artifact(_handle(), {"source": "/workspace", "kind": kind}, payload, timeout=5))
            is None
        )
        assert (work / "answer").read_bytes() == b"42" and not (work / ".stale").exists()

        fake = FakeInner()
        fake.upload = AsyncMock(return_value=None)
        single = ResourceHandle("judge", "sid")
        assert (
            asyncio.run(
                ComposeAwareClient(fake).restore_artifact(
                    single, {"source": "/dump", "dest": "/audit/dump"}, b"", timeout=5
                )
            )
            is None
        )
        assert fake.calls == [("exec", "mkdir -p /audit")]
        fake.upload.assert_awaited_once_with(single, "/audit/dump", b"", timeout=5, mode=644)
        assert (
            asyncio.run(
                ComposeAwareClient(fake).restore_artifact(
                    single, {"source": "/tmp/..", "kind": "dir"}, payload, timeout=5
                )
            ).code
            == "ARTIFACT_RESTORE_FAILED"
        )
