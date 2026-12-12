"""Compose two-hop lifecycle fixes: NativeJob launch, artifacts, stop, YAML, auth."""

from __future__ import annotations

import asyncio
import io
import shlex
import subprocess
import tarfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

from mini_agent import Failure

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox import compose as compose_mod
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox import jobs as jobs_mod
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.compose import (
    ComposeAwareClient,
    _bring_up_with_private_auth,
    _strip_cpu_limits,
    wrap_inner_job_command,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.jobs import NativeJob
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    ComposeTarget,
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
        assert any("docker cp cid-controller:" in command for command in commands)
        assert any(command.startswith("docker compose") and "rm -f /tmp/xt-art-in-" in command for command in commands)
        assert any(command.startswith("rm -f /tmp/xt-art-out-") for command in commands)
        assert any(call[0] == "download" for call in inner.calls)

        inner.calls.clear()
        restored = await client.restore_artifact(
            handle, {"kind": "dir", "dest": "/workspace", "service": "controller"}, b"tar", timeout=5.0
        )
        assert restored is None
        commands = [call[1] for call in inner.calls if call[0] == "exec"]
        assert any("docker cp /tmp/xt-art-out-" in command and "cid-controller:" in command for command in commands)
        assert any("tar -xzf /tmp/xt-art-in-" in command for command in commands)
        assert any(command.startswith("docker compose") and "rm -f /tmp/xt-art-in-" in command for command in commands)
        assert any(command.startswith("rm -f /tmp/xt-art-out-") for command in commands)

    asyncio.run(scenario())


def test_capture_file_honours_secondary_service():
    async def scenario():
        inner = FakeInner()
        client = ComposeAwareClient(inner)
        payload = await client.capture_artifact(
            _handle(),
            {"kind": "file", "source": "/trusted/expected_flag.txt", "service": "controller"},
            timeout=5.0,
        )
        assert payload == (b"payload", "file")
        commands = [call[1] for call in inner.calls if call[0] == "exec"]
        assert any(" ps -q controller" in command for command in commands)
        assert any(
            "test -e /trusted/expected_flag.txt" in command and "exec -T controller" in command for command in commands
        )
        assert any("docker cp cid-controller:/trusted/expected_flag.txt" in command for command in commands)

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


def test_native_job_stop_runs_outer_stop_even_when_inner_kill_fails(monkeypatch):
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
        outer_stop = AsyncMock(return_value=None)
        monkeypatch.setattr(NativeJob, "_stop_outer", outer_stop)
        assert await job.stop(1.0) is inner_failure
        outer_stop.assert_awaited_once()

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
