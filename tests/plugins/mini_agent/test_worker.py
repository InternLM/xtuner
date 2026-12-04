"""Exercise the installed native mini-swe agent through a real worker process."""

import asyncio
import json
import os
import signal
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
from aiohttp import web
from mini_agent import (
    AgentReport,
    HarnessLimits,
    HarnessSpec,
    ModelSettings,
    SequenceLimits,
    WorkerRequest,
    decode_worker_result,
)
from test_bridge import model_server


def test_worker_keeps_builtin_harness_names():
    from mini_agent.worker import load_harness

    for key in ("mini_swe", "claude_code", "codex", "opencode"):
        assert load_harness(key).protocol in ("chat", "responses", "anthropic")
    with pytest.raises(ModuleNotFoundError, match="unregistered"):
        load_harness("unregistered.module")


@pytest.mark.parametrize("turns, terminal, expected_calls", [(5, "Submitted", 2), (1, "MaxTurns", 1)])
@pytest.mark.parametrize("repository_package", [None, "requests"])
@pytest.mark.parametrize("harness_module", ["mini_swe", "external_swe:HarnessConfig"])
def test_native_mini_swe_worker_executes_tools_and_reports_real_request_ids(
    tmp_path, turns, terminal, expected_calls, repository_package, harness_module, isolated_worker_python
):
    if harness_module.startswith("external_swe"):
        # Install a real extension beside the SDK: -I must not use the task's import path.
        site = (
            Path(isolated_worker_python).parent.parent
            / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
        )
        (site / "external_swe.py").write_text("""from dataclasses import dataclass
from mini_agent.harnesses.mini_swe import MiniSweHarness

@dataclass
class HarnessConfig:
    profile: str

    def build(self):
        profile = self.profile
        class ExternalSwe(MiniSweHarness):
            def prepare(self, options, ctx):
                (ctx.work_dir / "external-config-built").write_text(profile)
                return super().prepare({"prompt_profile": profile}, ctx)
        return ExternalSwe()
""")
    if repository_package:
        # The task repository may share a name with a harness dependency.
        # It must remain visible to tools, while the native agent uses its SDK.
        project = tmp_path / repository_package
        project.mkdir()
        (project / "__init__.py").write_text("raise RuntimeError('task repository imported by harness')\n")

    async def scenario():
        calls = []

        async def model(req):
            body = await req.json()
            calls.append(body)
            command = (
                "printf actual-tool > marker; printf '%s\\n' \"$PAGER\" > pager"
                if len(calls) == 1
                else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
            )
            return web.json_response(
                {
                    "id": f"turn-{len(calls)}",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "test",
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "working",
                                "tool_calls": [
                                    {
                                        "id": f"call-{len(calls)}",
                                        "type": "function",
                                        "function": {"name": "bash", "arguments": json.dumps({"command": command})},
                                    }
                                ],
                            },
                        }
                    ],
                }
            )

        async with model_server(model) as url:
            req = WorkerRequest(
                str(tmp_path),
                "Create marker, then submit.",
                HarnessSpec(
                    harness_module,
                    options={"profile": "default"}
                    if harness_module.startswith("external_swe")
                    else {"prompt_profile": "default"},
                ),
                ModelSettings(url, "attempt-1", "test", {"temperature": 1.0}, SequenceLimits(4096, 4096, 100)),
                HarnessLimits(30, 5, command_seconds=2, max_turns=turns),
                tool_env={**os.environ, "PAGER": "task-pager"},
            )
            request_file, result_file = tmp_path / "request.json", tmp_path / "result.json"
            request_file.write_text(json.dumps(asdict(req)))
            process = await asyncio.create_subprocess_exec(
                isolated_worker_python,
                "-I",
                "-m",
                "mini_agent.worker",
                "--request",
                str(request_file),
                "--result",
                str(result_file),
                "--fatal",
                str(tmp_path / "fatal.txt"),
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=40)
            assert process.returncode == 0, (stdout.decode(), stderr.decode())
            report = decode_worker_result(result_file.read_bytes())
            assert isinstance(report, AgentReport), report
            assert report.terminal == terminal
            assert report.observed_request_ids == [f"turn-{i + 1}" for i in range(expected_calls)]
            assert (tmp_path / "marker").read_text() == "actual-tool"
            assert (tmp_path / "pager").read_text().strip() == "cat"
            assert len(calls) == expected_calls
            assert all(call["max_tokens"] == 100 and call["session_id"] == "attempt-1" for call in calls)
            assert not (tmp_path / "fatal.txt").exists()
            if harness_module.startswith("external_swe"):
                assert (tmp_path / "work/external-config-built").read_text() == "default"

    asyncio.run(scenario())


@pytest.mark.parametrize("stop", ["timeout", "cancel", "normal"])
def test_worker_timeout_reaps_setsid_descendants_and_preserves_stderr(tmp_path, stop, isolated_worker_python):
    import psutil

    async def scenario():
        # A third-party Harness uses the public extension API and starts an
        # escaped tool. No production collaborator is mocked.
        script = """import os, subprocess, sys, time
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
open("descendant.pid", "w").write(str(child.pid))
print("diagnostic before timeout", file=sys.stderr, flush=True)
time.sleep(60)
"""
        if stop == "normal":
            script = script.removesuffix("time.sleep(60)\n")
            script = script.replace("stdout=subprocess.DEVNULL, ", "")
        binary = tmp_path / "external-codex"
        if stop == "normal":
            script += "print('{' + '\"type\":\"turn.completed\"' + '}')\n"
        binary.write_text("#!" + sys.executable + "\n" + script)
        binary.chmod(0o755)
        req = WorkerRequest(
            str(tmp_path),
            "timeout",
            HarnessSpec("codex", options={"codex_bin": str(binary)}),
            ModelSettings("http://127.0.0.1:1", "attempt-1", "test", {}, SequenceLimits(100, 100, 10)),
            HarnessLimits(0.5 if stop == "timeout" else (2 if stop == "normal" else 30), 5),
        )
        request_file, result_file = tmp_path / "request.json", tmp_path / "result.json"
        request_file.write_text(json.dumps(asdict(req)))
        env = {
            **os.environ,
            "PYTHONPATH": str(tmp_path) + os.pathsep + os.environ["PYTHONPATH"],
            "MINI_AGENT_OBSERVABILITY": "1",
        }
        proc = await asyncio.create_subprocess_exec(
            isolated_worker_python,
            "-I",
            "-m",
            "mini_agent.worker",
            "--request",
            str(request_file),
            "--result",
            str(result_file),
            "--fatal",
            str(tmp_path / "fatal.txt"),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if stop == "cancel":
            async with asyncio.timeout(5):
                while not (tmp_path / "descendant.pid").exists():
                    await asyncio.sleep(0.01)
            proc.send_signal(signal.SIGTERM)
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=15)
        pid = int((tmp_path / "descendant.pid").read_text())
        try:
            assert not psutil.pid_exists(pid)
        finally:
            if psutil.pid_exists(pid):
                psutil.Process(pid).kill()
        if stop in {"timeout", "normal"}:
            assert proc.returncode == 0, (stdout, stderr)
            assert decode_worker_result(result_file.read_bytes()).code == (
                "AGENT_TIMEOUT" if stop == "timeout" else "TRACE_INCOMPLETE"
            )
        else:
            assert proc.returncode != 0
            assert not result_file.exists()
            assert not (tmp_path / "fatal.txt").exists()
        assert "diagnostic before timeout" in (tmp_path / "work/harness.stderr").read_text()
        telemetry = [
            json.loads(line.removeprefix("MINI_AGENT_OBSERVATION "))
            for line in stdout.decode().splitlines()
            if line.startswith("MINI_AGENT_OBSERVATION ")
        ]
        assert len(telemetry) == 1
        stops = [phase for phase in telemetry[0]["phases"] if phase["phase"] == "worker/tools/stop"]
        assert len(stops) == 1 and stops[0]["duration_s"] >= 0
        if result_file.exists():
            observation = json.loads(result_file.read_bytes())["observation"]
            assert any(phase["phase"] == "worker/tools/stop" for phase in observation["phases"])

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "mode",
    [
        "stop_only",
        "cancel_execution",
        "cancel_cleanup",
        "repeat_cleanup",
        "bridge_crash",
        "inner_timeout",
        "close_error",
    ],
)
def test_worker_cli_preserves_independent_cleanup_and_timer_causes(tmp_path, isolated_worker_python, mode):
    # Install a real third-party Harness; only its OS/HTTP dependencies inject faults.
    site = (
        Path(isolated_worker_python).parent.parent
        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    (site / "worker_harness_fixture.py").write_bytes(
        Path(__file__).with_name("worker_harness_fixture.py").read_bytes()
    )

    async def scenario():
        req = WorkerRequest(
            str(tmp_path),
            "lifecycle",
            HarnessSpec("worker_harness_fixture", options={"mode": mode}),
            ModelSettings("http://127.0.0.1:1", "lifecycle", "test", {}, SequenceLimits(100, 100, 10)),
            HarnessLimits(30, 2),
        )
        request_file, result, fatal = (tmp_path / name for name in ("request.json", "result.json", "fatal.txt"))
        request_file.write_text(json.dumps(asdict(req)))
        process = await asyncio.create_subprocess_exec(
            isolated_worker_python,
            "-I",
            "-m",
            "mini_agent.worker",
            "--request",
            str(request_file),
            "--result",
            str(result),
            "--fatal",
            str(fatal),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            if mode.startswith("cancel_"):
                marker = tmp_path / ("harness-started" if mode == "cancel_execution" else "work/stop-started")
                async with asyncio.timeout(5):
                    while not marker.exists():
                        await asyncio.sleep(0.01)
                process.send_signal(signal.SIGTERM)
                if mode == "cancel_cleanup":
                    (tmp_path / "work/allow-stop-finish").touch()
            stdout, stderr = await asyncio.wait_for(process.communicate(), 18)
            if mode == "stop_only":
                assert process.returncode == 0, (stdout, stderr)
                assert decode_worker_result(result.read_bytes()).code == "AGENT_STOP_UNCONFIRMED"
                assert not fatal.exists()
            else:
                assert process.returncode != 0 and not result.exists(), (stdout, stderr)
                diagnostic = fatal.read_text()
                if mode.startswith("cancel_") or mode == "repeat_cleanup":
                    assert "CancelledError" in stderr.decode()
                    assert "AgentStopUnconfirmed" in diagnostic
                    if mode == "repeat_cleanup":
                        assert "first cleanup wait cancellation" in stderr.decode()
                elif mode == "bridge_crash":
                    assert "external model transport crashed" in diagnostic
                    assert "AgentStopUnconfirmed" in diagnostic
                else:
                    assert ("prepare timed out" if mode == "inner_timeout" else "client close failed") in diagnostic
            if mode != "inner_timeout":
                assert (tmp_path / "harness-started").read_text() == "once"
            if mode != "close_error":
                assert not (tmp_path / "work/interpreted").exists()
        finally:
            if process.returncode is None:
                process.kill()
                await process.wait()

    asyncio.run(scenario())


def test_completed_harness_exit_and_bridge_fault_keep_both_receipts():
    from mini_agent.process_tree import find_error_harness_exit

    async def scenario():
        exit_wait = asyncio.create_task(asyncio.sleep(0, result=17))
        await exit_wait
        bridge_error = RuntimeError("Bridge failed alongside Harness exit")
        crash_signal = asyncio.get_running_loop().create_future()
        crash_signal.set_exception(bridge_error)
        exit_code, error = find_error_harness_exit({exit_wait, crash_signal}, exit_wait, crash_signal)
        assert exit_code == 17 and error is bridge_error

    asyncio.run(scenario())


def test_worker_startup_dependency_failure_writes_fatal_diagnostic(tmp_path):
    import subprocess

    request_file = tmp_path / "request.json"
    request_file.write_text("{}")
    result, fatal = tmp_path / "result.json", tmp_path / "fatal.txt"
    # -S deliberately removes all site-packages, reproducing an incomplete
    # sandbox runtime without replacing any module inside the project.
    process = subprocess.run(
        [
            sys.executable,
            "-S",
            "-m",
            "mini_agent.worker",
            "--request",
            str(request_file),
            "--result",
            str(result),
            "--fatal",
            str(fatal),
        ],
        capture_output=True,
        timeout=5,
    )
    assert process.returncode != 0
    assert not result.exists()
    assert "ModuleNotFoundError" in fatal.read_text()


def test_worker_retains_child_exit_and_stderr_when_harness_report_is_missing(tmp_path, isolated_worker_python):
    import subprocess

    binary = tmp_path / "failed-codex"
    binary.write_text(
        "#!" + sys.executable + "\nimport sys\nprint('actual child diagnostic', file=sys.stderr)\nsys.exit(7)\n"
    )
    binary.chmod(0o755)
    req = WorkerRequest(
        str(tmp_path),
        "unused",
        HarnessSpec("codex", options={"codex_bin": str(binary)}),
        ModelSettings("http://127.0.0.1:1", "failed-child", "test", {}, SequenceLimits(100, 100, 10)),
        HarnessLimits(10, 2),
    )
    request, result = tmp_path / "request.json", tmp_path / "result.json"
    request.write_text(json.dumps(asdict(req)))
    process = subprocess.run(
        [
            isolated_worker_python,
            "-I",
            "-m",
            "mini_agent.worker",
            "--request",
            str(request),
            "--result",
            str(result),
            "--fatal",
            str(tmp_path / "fatal"),
        ],
        capture_output=True,
        timeout=15,
        env={**os.environ, "PYTHONPATH": str(tmp_path) + os.pathsep + os.environ["PYTHONPATH"]},
    )
    assert process.returncode == 0, process.stderr.decode()
    failure = decode_worker_result(result.read_bytes())
    assert failure.code == "HARNESS_EXIT"
    assert "harness_exit=7" in failure.detail
    assert "actual child diagnostic" in failure.detail


def test_invalid_tool_identity_fails_preparation_before_any_model_request(tmp_path, isolated_worker_python):
    from mini_agent import Failure

    async def scenario():
        calls = []

        async def model(request):
            calls.append(await request.json())
            return web.json_response({"id": "must-not-generate", "choices": [{"finish_reason": "stop"}]})

        async with model_server(model) as url:
            req = WorkerRequest(
                str(tmp_path),
                "solve",
                HarnessSpec("mini_swe", options={"prompt_profile": "default"}),
                ModelSettings(url, "bad-tool-user", "test", {}, SequenceLimits(4096, 4096, 100)),
                HarnessLimits(30, 5, max_turns=1),
                tool_user="mini-agent-user-that-does-not-exist",
                tool_env={"PATH": "/usr/bin:/bin"},
            )
            request_file, result_file = tmp_path / "request.json", tmp_path / "result.json"
            request_file.write_text(json.dumps(asdict(req)))
            proc = await asyncio.create_subprocess_exec(
                isolated_worker_python,
                "-I",
                "-m",
                "mini_agent.worker",
                "--request",
                str(request_file),
                "--result",
                str(result_file),
                "--fatal",
                str(tmp_path / "fatal.txt"),
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.wait_for(proc.communicate(), 40)
            assert proc.returncode == 0
            report = decode_worker_result(result_file.read_bytes())
            assert isinstance(report, Failure) and report.code == "TOOL_USER_INVALID", report
            assert calls == []

    asyncio.run(scenario())
