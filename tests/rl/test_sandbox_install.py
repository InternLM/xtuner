"""Install steps, verifier isolation, and Kata admission accounting."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import shlex
import subprocess
import tarfile
from types import SimpleNamespace

import pytest
from mini_agent import (
    AgentReport,
    ArchiveInstall,
    CommandInstall,
    Failure,
    FileInstall,
    HarnessSpec,
    ModelSettings,
    MountInstall,
    SequenceLimits,
)
from sandbox_http_fixture import SandboxPlatform
from test_sandbox_runtime_v3 import context, platform_server

from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.install import run_harness_install, run_package_mirror
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    RESULT_DIR,
    WORKSPACE,
    AgentResult,
    GradeEvidence,
    PackageMirrorSpec,
    ResourceHandle,
    SandboxRuntimeConfig,
    apply_runtime_memory_overhead,
    cmd,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    Budgets,
    ResourceSpec,
    TaskInput,
    TrialContext,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrial, SandboxTrialConfig


class RecordingClient:
    def __init__(self, exec_rc: dict[str, int] | None = None) -> None:
        self.calls: list[tuple] = []
        self.exec_rc = exec_rc or {}

    async def exec(self, handle, command, *, cwd, timeout):
        self.calls.append(("exec", command, cwd))
        for marker, rc in self.exec_rc.items():
            if marker in command:
                return SimpleNamespace(return_code=rc, stdout="", stderr="missing")
        return SimpleNamespace(return_code=0, stdout="", stderr="")

    async def upload(self, handle, path, content, *, timeout):
        self.calls.append(("upload", path, bytes(content)))
        return None


def _handle() -> ResourceHandle:
    return ResourceHandle("main", "sid")


def _harness(*steps, stage="before_agent") -> HarnessSpec:
    return HarnessSpec("mini_swe", install=tuple(steps), install_stage=stage)


def test_mount_install_missing_check_path_fails(tmp_path):
    client = RecordingClient({"test -e /opt/missing": 1})
    result = asyncio.run(
        run_harness_install(
            client,
            _handle(),
            _harness(MountInstall(mount_path="/opt/missing", check_path="/opt/missing")),
            stage="before_agent",
            offline=False,
            request_timeout=5.0,
        )
    )
    assert isinstance(result, Failure) and result.code == "HARNESS_MOUNT_MISSING"


def test_archive_install_uploads_and_makes_tree_readable(tmp_path):
    source = tmp_path / "runtime.tar.gz"
    with tarfile.open(source, "w:gz") as archive:
        member = tarfile.TarInfo("bin/python")
        member.size, member.mode = 2, 0o644
        archive.addfile(member, io.BytesIO(b"py"))
    client = RecordingClient()
    result = asyncio.run(
        run_harness_install(
            client,
            _handle(),
            _harness(ArchiveInstall(source=str(source), dest="/opt/runtime")),
            stage="before_agent",
            offline=False,
            request_timeout=5.0,
        )
    )
    assert result is None
    commands = [command for kind, command, _cwd in client.calls if kind == "exec"]
    assert any("tar --no-same-owner" in command and "chmod -R a+rX /opt/runtime" in command for command in commands)


def test_file_install_sets_declared_mode(tmp_path):
    source = tmp_path / "hook.py"
    source.write_text("print('hook')\n")
    client = RecordingClient()
    result = asyncio.run(
        run_harness_install(
            client,
            _handle(),
            _harness(FileInstall(source=str(source), dest="/opt/hook.py", mode=0o600)),
            stage="before_agent",
            offline=False,
            request_timeout=5.0,
        )
    )
    assert result is None
    assert ("upload", "/opt/hook.py", source.read_bytes()) in client.calls
    assert any(kind == "exec" and "chmod 600 /opt/hook.py" in command for kind, command, _cwd in client.calls)


class LocalShellClient:
    """Executes the emitted POSIX command locally, so the stdin pipeline is real."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    async def exec(self, handle, command, *, cwd, timeout):
        self.calls.append(("exec", command, cwd))
        done = subprocess.run(["/bin/sh", "-c", command], capture_output=True, text=True, timeout=timeout)
        return SimpleNamespace(return_code=done.returncode, stdout=done.stdout, stderr=done.stderr)

    async def upload(self, handle, path, content, *, timeout):
        self.calls.append(("upload", path, bytes(content)))
        return None


def test_package_mirror_streams_script_to_stdin_without_upload(tmp_path):
    script = tmp_path / "mirror.sh"
    script.write_text('printf "%s" "$MIRROR_TOKEN" > "$MIRROR_OUT"\n')
    out = tmp_path / "out.txt"
    client = LocalShellClient()
    spec = PackageMirrorSpec(
        script_path=str(script),
        env={"MIRROR_TOKEN": "nexus:8081", "MIRROR_OUT": str(out)},
        timeout_sec=5.0,
    )
    assert asyncio.run(run_package_mirror(client, _handle(), spec, offline=False)) is None
    assert [kind for kind, *_ in client.calls] == ["exec"], "package mirror must not upload any temporary file"
    command = client.calls[0][1]
    assert "base64 -d |" in command and command.endswith(" sh -s") and "xt-mirror" not in command
    assert command.startswith("command -v base64 >/dev/null && ")
    assert "/usr/bin/env MIRROR_OUT=" in command and "MIRROR_TOKEN=nexus:8081" in command
    tokens = shlex.split(command)
    assert base64.b64decode(tokens[tokens.index("printf") + 2]) == script.read_bytes()
    assert out.read_text() == "nexus:8081"


def test_package_mirror_propagates_script_exit_code(tmp_path):
    script = tmp_path / "fail.sh"
    script.write_text("echo boom >&2\nexit 7\n")
    result = asyncio.run(
        run_package_mirror(
            LocalShellClient(), _handle(), PackageMirrorSpec(script_path=str(script), timeout_sec=5.0), offline=False
        )
    )
    assert isinstance(result, Failure) and result.code == "PKG_MIRROR_FAILED"
    assert "rc=7" in result.detail


def test_package_mirror_offline_skip_and_argv_fallback(tmp_path):
    script = tmp_path / "mirror.sh"
    script.write_text("exit 0\n")
    client = LocalShellClient()
    skipped = PackageMirrorSpec(script_path=str(script), skip_when_offline=True)
    assert asyncio.run(run_package_mirror(client, _handle(), skipped, offline=True)) is None
    assert client.calls == []

    forced = PackageMirrorSpec(script_path=str(script), skip_when_offline=False)
    assert asyncio.run(run_package_mirror(client, _handle(), forced, offline=True)) is None
    assert [kind for kind, *_ in client.calls] == ["exec"]

    client.calls.clear()
    argv_spec = PackageMirrorSpec(argv=("sh", "-c", "exit 0"), env={"FLAG": "on"}, skip_when_offline=True)
    assert asyncio.run(run_package_mirror(client, _handle(), argv_spec, offline=True)) is None
    assert client.calls == []


class TestPackageMirrorBestEffortAndEnv:
    """镜像失败策略与在线/离线 env 注入，走真实 Runtime 与 HTTP 平台桩。"""

    def test_best_effort_mirror_failure_continues_but_strict_aborts(self, tmp_path, caplog):
        # best_effort=True 时镜像非零退出只告警并继续；严格模式仍返回 PKG_MIRROR_FAILED。
        from xtuner.v1.rl.observability import Observation

        async def mirror_result(root, best_effort):
            root.mkdir()
            key = root / "key"
            key.write_text("external-test-key")
            platform = SandboxPlatform(root / "platform")
            spec = PackageMirrorSpec(argv=("sh", "-c", "exit 7"), best_effort=best_effort, timeout_sec=5.0)
            async with platform_server(platform) as url:
                cfg = SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                    pkg_mirror=spec,
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                )
                async with SandboxRuntime(cfg, context(root, attempt=3, request=2), ResourceSpec()) as runtime:
                    handle = await runtime.acquire("main", image="test")
                    assert not isinstance(handle, Failure), handle
                    return await runtime.apply_package_mirror(handle)

        observation = Observation(tmp_path / "observability", {"run_id": "mirror", "session_id": "attempt-1"})
        with observation.activate(), caplog.at_level(logging.WARNING):
            strict = asyncio.run(mirror_result(tmp_path / "strict", best_effort=False))
            tolerant = asyncio.run(mirror_result(tmp_path / "tolerant", best_effort=True))
        assert isinstance(strict, Failure) and strict.code == "PKG_MIRROR_FAILED"
        assert tolerant is None
        assert "Package mirror best-effort failed" in caplog.text
        events = [
            json.loads(line)
            for path in sorted((tmp_path / "observability").glob("events.*.jsonl"))
            for line in path.read_text().splitlines()
            if json.loads(line)["event"] == "package_mirror_failed"
        ]
        assert len(events) == 1
        data = events[0]["data"]
        assert set(data) == {"sandbox_id", "resource_name", "code", "detail"}
        assert data["sandbox_id"] == "owned-main" and data["resource_name"] == "main"
        assert data["code"] == "PKG_MIRROR_FAILED" and "rc=7" in data["detail"]

    def test_extra_env_is_online_default_and_offline_sandboxes_get_none(self, tmp_path):
        # 在线箱把 extra_env 作为 prepare/verify 的低优先级缺省；任务显式 env 覆盖它；离线箱不注入。
        async def run(root, *, offline):
            root.mkdir()
            key = root / "key"
            key.write_text("external-test-key")
            platform = SandboxPlatform(root / "platform")
            marker = root / "mirrored"
            spec = PackageMirrorSpec(
                argv=("sh", "-c", f"touch {shlex.quote(str(marker))}"),
                extra_env={"UV_DEFAULT_INDEX": "http://mirror/simple", "PIP_INDEX_URL": "http://mirror/pypi"},
                timeout_sec=5.0,
            )
            async with platform_server(platform) as url:
                cfg = SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                    pkg_mirror=spec,
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                )
                async with SandboxRuntime(cfg, context(root, attempt=3, request=2, verifier=2), ResourceSpec()) as rt:
                    policy = {"default_action": "deny", "egress": []} if offline else None
                    handle = await rt.acquire("main", image="test", network_policy=policy)
                    assert not isinstance(handle, Failure), handle
                    assert await rt.apply_package_mirror(handle) is None
                    prepared = await rt.prepare(
                        handle,
                        workspace=str(root / "ws"),
                        setup=cmd(
                            "sh",
                            "-c",
                            'mkdir -p "$1"; printf "%s|%s" "$UV_DEFAULT_INDEX" "$PIP_INDEX_URL" > "$1/env"',
                            "_",
                            WORKSPACE,
                        ),
                    )
                    assert not isinstance(prepared, Failure), prepared
                    evidence = await rt.verify(
                        handle,
                        workspace=prepared.path,
                        command=cmd(
                            "sh",
                            "-c",
                            'printf "%s" "$UV_DEFAULT_INDEX" > "$1/grade"',
                            "_",
                            RESULT_DIR,
                            env={"UV_DEFAULT_INDEX": "task-value"},
                        ),
                        outputs=["grade"],
                    )
                    assert not isinstance(evidence, Failure), evidence
            return (root / "ws" / "env").read_text(), evidence.files["grade"], marker.exists()

        assert asyncio.run(run(tmp_path / "online", offline=False)) == (
            "http://mirror/simple|http://mirror/pypi",
            b"task-value",
            True,
        )
        assert asyncio.run(run(tmp_path / "offline", offline=True)) == ("|", b"task-value", False)

    def test_container_env_beats_mirror_default_but_explicit_env_wins(self, tmp_path, monkeypatch):
        # 容器镜像内置 ENV 优先于镜像缺省值；任务显式 env 仍优先于容器与缺省值。
        monkeypatch.setenv("XT_MIRROR_TEST", "container")

        async def scenario():
            root = tmp_path / "run"
            root.mkdir()
            key = root / "key"
            key.write_text("external-test-key")
            platform = SandboxPlatform(root / "platform")
            spec = PackageMirrorSpec(extra_env={"XT_MIRROR_TEST": "from_mirror"}, timeout_sec=5.0)
            async with platform_server(platform) as url:
                cfg = SandboxRuntimeConfig(
                    endpoint=url,
                    project="test",
                    credential_file=str(key),
                    harness=HarnessSpec("mini_swe"),
                    pkg_mirror=spec,
                    max_turns=1,
                    tool_user=None,
                    tool_env={},
                )
                async with SandboxRuntime(cfg, context(root, attempt=3, request=2, verifier=2), ResourceSpec()) as rt:
                    handle = await rt.acquire("main", image="test")
                    assert not isinstance(handle, Failure), handle
                    prepared = await rt.prepare(
                        handle,
                        workspace=str(root / "ws"),
                        setup=cmd(
                            "sh",
                            "-c",
                            'mkdir -p "$1"; printf "%s" "$XT_MIRROR_TEST" > "$1/env"',
                            "_",
                            WORKSPACE,
                        ),
                    )
                    assert not isinstance(prepared, Failure), prepared
                    evidence = await rt.verify(
                        handle,
                        workspace=prepared.path,
                        command=cmd(
                            "sh",
                            "-c",
                            'printf "%s" "$XT_MIRROR_TEST" > "$1/grade"',
                            "_",
                            RESULT_DIR,
                            env={"XT_MIRROR_TEST": "explicit"},
                        ),
                        outputs=["grade"],
                    )
                    assert not isinstance(evidence, Failure), evidence
                    agent_env = await rt._capture_tool_environment(prepared)
                    assert not isinstance(agent_env, Failure), agent_env
                    return (root / "ws" / "env").read_text(), evidence.files["grade"], agent_env["XT_MIRROR_TEST"]

        assert asyncio.run(scenario()) == ("container", b"explicit", "container")


def test_package_mirror_rejects_invalid_extra_env_names():
    # extra_env 会拼进 POSIX 条件语句，非法变量名必须在配置期拒绝。
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        PackageMirrorSpec(extra_env={"BAD-NAME": "x"})
    assert PackageMirrorSpec(extra_env={"_OK9": "x"}).extra_env == {"_OK9": "x"}


def test_command_install_skips_when_check_hits_and_fails_fast_offline(tmp_path):
    client = RecordingClient()
    skip = CommandInstall(
        check_argv=("sh", "-lc", "command -v claude"), argv=("npm", "install", "-g", "claude"), requires_network=True
    )
    assert (
        asyncio.run(
            run_harness_install(
                client, _handle(), _harness(skip), stage="before_agent", offline=False, request_timeout=5.0
            )
        )
        is None
    )
    assert not any("npm install" in command for _kind, command, _cwd in client.calls)

    offline_client = RecordingClient({"command -v claude": 1})
    missing = CommandInstall(
        check_argv=("sh", "-lc", "command -v claude"), argv=("npm", "install", "-g", "claude"), requires_network=True
    )
    result = asyncio.run(
        run_harness_install(
            offline_client,
            _handle(),
            _harness(missing),
            stage="before_agent",
            offline=True,
            request_timeout=5.0,
        )
    )
    assert isinstance(result, Failure) and result.code == "HARNESS_OFFLINE_INSTALL_UNSUPPORTED"


def test_install_stage_mismatch_is_a_noop(tmp_path):
    client = RecordingClient()
    harness = _harness(MountInstall(mount_path="/opt/x", check_path="/opt/x"), stage="before_agent")
    result = asyncio.run(
        run_harness_install(client, _handle(), harness, stage="before_prepare", offline=False, request_timeout=5.0)
    )
    assert result is None and client.calls == []


class FakeRuntime:
    def __init__(self) -> None:
        self.mirrored: list[str] = []
        self.harness: list[tuple[str, str]] = []
        self.released: list[str] = []
        self.mounts: dict[str, bool] = {}

    async def acquire(self, name, **kwargs):
        self.mounts[name] = kwargs["include_harness_mounts"]
        return ResourceHandle(name, f"id-{name}")

    async def apply_package_mirror(self, handle):
        self.mirrored.append(handle.name)
        return None

    async def install_harness(self, handle, *, stage):
        self.harness.append((handle.name, stage))
        return None

    async def prepare(self, handle, **_kwargs):
        return None

    async def run_agent(self, workspace, instruction, **_kwargs):
        return AgentResult(AgentReport("Submitted", "ok", []), {})

    async def verify(self, handle, **_kwargs):
        return GradeEvidence(0, {})

    async def release(self, name):
        self.released.append(name)
        return None


def test_independent_verifier_box_gets_mirror_but_no_harness_install(tmp_path):
    key = tmp_path / "key"
    key.write_text("k")
    cfg = SandboxTrialConfig(
        runtime=SandboxRuntimeConfig(
            endpoint="http://dbox",
            project="p",
            credential_file=str(key),
            harness=HarnessSpec(
                "mini_swe",
                install=(MountInstall("/opt/agent-only", check_path="/opt/agent-only"),),
                install_stage="before_prepare",
            ),
        ),
        decode_grade=lambda _evidence, _options: 0.0,
    )
    data = {
        "sandboxes": {
            "agent": {"image": "agent-img", "release": "after_last_use"},
            "verifier": {"image": "verifier-img"},
        },
        "prepare": {"agent": {"workspace": None}, "verifier": {"workspace": None}},
        "services": [],
        "run_agent": {"sandbox": "agent"},
        "verify": {"sandbox": "verifier", "command": cmd("true"), "outputs": ["/logs/verifier/reward.txt"]},
        "grade_options": {},
    }
    task = TaskInput(("t", "1"), "do work", data)
    ctx = TrialContext(
        task,
        "sid",
        tmp_path,
        Budgets(attempt=10, agent=5, request=2, cleanup=2),
        ModelSettings("http://model", "sid", "m", {}, SequenceLimits(100, 100, 10)),
        None,
    )
    trial = SandboxTrial(cfg, ctx)
    runtime = FakeRuntime()
    outcome = asyncio.run(trial.run_task(task, runtime))
    assert not isinstance(outcome, Failure)
    assert runtime.mirrored == ["agent", "verifier"]
    assert runtime.mounts == {"agent": True, "verifier": False}
    assert runtime.harness == [("agent", "before_prepare"), ("agent", "before_agent")]
    assert runtime.released[0] == "agent" and "verifier" not in runtime.released


def test_kata_overhead_and_admission_gate_match(tmp_path):
    key = tmp_path / "key"
    key.write_text("k")

    def config(runtime_class: str) -> SandboxTrialConfig:
        return SandboxTrialConfig(
            runtime=SandboxRuntimeConfig(
                endpoint="http://dbox",
                project="p",
                credential_file=str(key),
                runtime_class_name=runtime_class,
                kata_memory_overhead_mb=1536,
                harness=HarnessSpec("mini_swe"),
            ),
            admission_unit_cost=(2.73, 6.78, 1),
        )

    assert apply_runtime_memory_overhead(ResourceSpec(cpus=2, memory_mb=6144), runtime_class="kata").memory_mb == 7680
    assert (
        apply_runtime_memory_overhead(ResourceSpec(cpus=2, memory_mb=6144), runtime_class="sysbox-runc").memory_mb
        == 6144
    )
    kata_gate = config("kata").build_admission_gate(64)
    sysbox_gate = config("sysbox-runc").build_admission_gate(64)
    assert kata_gate is not None and sysbox_gate is not None
    assert kata_gate.cost == pytest.approx((2.73, 8.28, 1))
    assert sysbox_gate.cost == pytest.approx((2.73, 6.78, 1))
