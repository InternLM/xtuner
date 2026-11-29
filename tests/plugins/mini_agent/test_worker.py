"""Exercise the installed native mini-swe agent through a real worker process."""

import asyncio
import json
import os
import signal
import sys
from dataclasses import asdict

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


@pytest.mark.parametrize("turns, terminal, expected_calls", [(5, "Submitted", 2), (1, "MaxTurns", 1)])
@pytest.mark.parametrize("repository_package", [None, "requests"])
def test_native_mini_swe_worker_executes_tools_and_reports_real_request_ids(
    tmp_path, turns, terminal, expected_calls, repository_package
):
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
                "printf actual-tool > marker" if len(calls) == 1 else "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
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
                HarnessSpec("mini_swe", options={"prompt_profile": "default"}),
                ModelSettings(url, "attempt-1", "test", {"temperature": 1.0}, SequenceLimits(4096, 4096, 100)),
                HarnessLimits(30, 5, command_seconds=2, max_turns=turns),
            )
            request_file, result_file = tmp_path / "request.json", tmp_path / "result.json"
            request_file.write_text(json.dumps(asdict(req)))
            process = await asyncio.create_subprocess_exec(
                sys.executable,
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
            assert len(calls) == expected_calls
            assert all(call["max_tokens"] == 100 and call["session_id"] == "attempt-1" for call in calls)
            assert not (tmp_path / "fatal.txt").exists()

    asyncio.run(scenario())


@pytest.mark.parametrize("stop", ["timeout", "cancel", "normal"])
def test_worker_timeout_reaps_setsid_descendants_and_preserves_stderr(tmp_path, stop):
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
        (tmp_path / "timeout_harness.py").write_text(
            "from mini_agent.harness_api import HarnessAdapter, HarnessOutcome, Invocation\nimport sys, os\n"
            "class Harness(HarnessAdapter):\n    protocol = 'chat'\n"
            f"    def prepare(self, options, ctx):\n        return Invocation((sys.executable, '-c', {script!r}), ctx.workspace, dict(os.environ))\n"
            "    def interpret(self, proc, ctx):\n        return HarnessOutcome('Submitted')\nHARNESS = Harness()\n"
        )
        req = WorkerRequest(
            str(tmp_path),
            "timeout",
            HarnessSpec("timeout_harness"),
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
            sys.executable,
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


def test_worker_retains_child_exit_and_stderr_when_harness_report_is_missing(tmp_path):
    import subprocess

    (tmp_path / "failed_harness.py").write_text(
        "from mini_agent.harness_api import HarnessAdapter, Invocation\n"
        "from mini_agent import Failure\nimport sys, os\n"
        "class Harness(HarnessAdapter):\n    protocol = 'chat'\n"
        "    def prepare(self, options, ctx):\n"
        "        return Invocation((sys.executable, '-c', \"import sys; print('actual child diagnostic', file=sys.stderr); sys.exit(7)\"), ctx.workspace, dict(os.environ))\n"
        "    def interpret(self, proc, ctx):\n"
        "        return Failure('RESULT_INCOMPLETE', 'interpret', 'output file missing')\n"
        "HARNESS = Harness()\n"
    )
    req = WorkerRequest(
        str(tmp_path),
        "unused",
        HarnessSpec("failed_harness"),
        ModelSettings("http://127.0.0.1:1", "failed-child", "test", {}, SequenceLimits(100, 100, 10)),
        HarnessLimits(10, 2),
    )
    request, result = tmp_path / "request.json", tmp_path / "result.json"
    request.write_text(json.dumps(asdict(req)))
    process = subprocess.run(
        [
            sys.executable,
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
    assert failure.code == "RESULT_INCOMPLETE"
    assert "harness_exit=7" in failure.detail
    assert "actual child diagnostic" in failure.detail


def test_invalid_tool_identity_fails_preparation_before_any_model_request(tmp_path):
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
                sys.executable,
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
