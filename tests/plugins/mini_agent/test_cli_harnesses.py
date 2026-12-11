"""Installed CLI programs call a real bridge; only their external model is
replaced."""

import asyncio
import json
import os
import shutil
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
from mini_agent.harness_api import HarnessContext
from mini_agent.harnesses.claude_code import ClaudeCodeHarness
from test_bridge import model_server


@pytest.mark.parametrize(
    "harness,binary,endpoint",
    [
        ("claude_code", "claude", "/v1/messages"),
        ("opencode", "opencode", "/v1/chat/completions"),
        ("codex", "codex", "/v1/chat/completions"),
    ],
)
def test_installed_cli_worker_uses_its_native_protocol_and_finishes(
    tmp_path, harness, binary, endpoint, isolated_worker_python
):
    executable = shutil.which(binary)
    if executable is None:
        pytest.skip(f"{binary} CLI is not installed")

    async def scenario():
        calls = []
        issued_tool = False
        instruction = "--query is part of the task. Write marker using a shell tool, then reply done."

        async def model(req):
            nonlocal issued_tool
            body = await req.json()
            calls.append(body)
            tools = body.get("tools", [])
            names = [tool.get("name") or tool.get("function", {}).get("name") for tool in tools]
            shell_names = {"claude_code": ("Bash",), "opencode": ("shell", "bash"), "codex": ("exec_command",)}[
                harness
            ]
            expected_tool = next((name for name in shell_names if name in names), None)
            use_tool = expected_tool is not None and not issued_tool
            issued_tool |= use_tool
            command = "printf actual-cli-tool > marker"
            arguments = {"cmd": command} if harness == "codex" else {"command": command}
            if expected_tool == "bash":
                arguments["description"] = "Write the test marker"
            if harness != "claude_code":
                message = {"role": "assistant", "content": "done"}
                if use_tool:
                    message = {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-tool",
                                "type": "function",
                                "function": {"name": expected_tool, "arguments": json.dumps(arguments)},
                            }
                        ],
                    }
                return web.json_response(
                    {
                        "id": f"leased-{binary}-{len(calls)}",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "actual-model",
                        "choices": [
                            {"index": 0, "finish_reason": "tool_calls" if use_tool else "stop", "message": message}
                        ],
                        "usage": {"prompt_tokens": 20, "completion_tokens": 1, "total_tokens": 21},
                    }
                )
            return web.json_response(
                {
                    "id": f"leased-claude-{len(calls)}",
                    "type": "message",
                    "role": "assistant",
                    "model": "actual-model",
                    "content": [{"type": "tool_use", "id": "call-tool", "name": expected_tool, "input": arguments}]
                    if use_tool
                    else [{"type": "text", "text": "done"}],
                    "stop_reason": "tool_use" if use_tool else "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 20, "output_tokens": 1},
                }
            )

        # OpenCode reserves its last step for a forced summary.
        max_turns = 4 if harness == "opencode" else 2
        async with model_server(model, endpoint) as url:
            req = WorkerRequest(
                str(tmp_path),
                instruction,
                HarnessSpec(
                    harness, options={("claude" if harness == "claude_code" else binary) + "_bin": executable}
                ),
                ModelSettings(url, "attempt", "actual-model", {}, SequenceLimits(16384, 16384, 100)),
                HarnessLimits(45, 10, max_turns=max_turns),
                tool_env=dict(os.environ),
            )
            source, result = tmp_path / "request.json", tmp_path / "result.json"
            source.write_text(json.dumps(asdict(req)))
            proc = await asyncio.create_subprocess_exec(
                isolated_worker_python,
                "-I",
                "-m",
                "mini_agent.worker",
                "--request",
                str(source),
                "--result",
                str(result),
                "--fatal",
                str(tmp_path / "fatal.txt"),
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), 60)
            assert proc.returncode == 0, (stdout.decode(), stderr.decode())
            report = decode_worker_result(result.read_bytes())
            (tmp_path / "requests.json").write_text(json.dumps(calls))
            assert isinstance(report, AgentReport), report
            assert report.terminal == "Complete"
            assert report.observed_request_ids == [f"leased-{binary}-{index + 1}" for index in range(len(calls))]
            # Some OpenCode releases close their event stream before the final text event is emitted.
            if harness != "opencode" or report.submission is not None:
                assert report.submission == "done"
            assert calls and all(call["model"] == "actual-model" and call["max_tokens"] == 100 for call in calls)
            assert instruction in json.dumps(calls[0])
            assert issued_tool and (tmp_path / "marker").read_text() == "actual-cli-tool"

    asyncio.run(scenario())


def test_claude_code_stream_idle_timeout_tracks_the_request_budget(tmp_path):
    ctx = HarnessContext(
        workspace=str(tmp_path),
        instruction="solve",
        bridge_url="http://127.0.0.1:41235",
        bridge_token="token",
        work_dir=tmp_path / "work",
        model=ModelSettings("http://127.0.0.1:41235/v1", "sid", "model", {}, SequenceLimits(16384, 16384, 100)),
        limits=HarnessLimits(agent_seconds=60, request_seconds=3601),
        tool_user=None,
        tool_env=dict(os.environ),
        env={},
    )
    invocation = ClaudeCodeHarness().prepare({"claude_bin": "claude"}, ctx)
    assert invocation.env["API_TIMEOUT_MS"] == str(3601 * 1000)
    assert invocation.env["CLAUDE_STREAM_IDLE_TIMEOUT_MS"] == invocation.env["API_TIMEOUT_MS"]
