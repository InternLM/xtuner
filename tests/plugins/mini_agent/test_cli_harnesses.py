"""Installed CLI programs call a real bridge; only their external model is
replaced."""

import asyncio
import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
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
from mini_agent.harness_api import HarnessContext, HarnessOutcome, ProcessOutput
from mini_agent.harnesses import claude_code_text_only_hook
from mini_agent.harnesses.claude_code import ClaudeCodeHarness
from mini_agent.protocol import Failure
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
    # 未禁用后台任务时, claude 2.1.119/2.1.337 会在后台任务存活时拒绝退出并静默挂起。
    assert invocation.env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"


def test_claude_code_pins_model_aliases_and_thinking_budget(tmp_path):
    # 别名、子代理与思考预算显式指向实验模型；思考预算随输出上限缩放并夹在 [1024, 31999]。
    env = ClaudeCodeHarness().prepare({"claude_bin": "claude"}, _claude_context(tmp_path)).env
    aliases = (
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL",
    )
    assert {key: env[key] for key in aliases} == dict.fromkeys(aliases, "model")
    assert env["CLAUDE_CODE_DISABLE_THINKING"] == "0"
    assert env["MAX_THINKING_TOKENS"] == "99"  # max_tokens=100 时思考预算不超过输出上限
    large = _claude_context(tmp_path)
    large = replace(large, model=replace(large.model, sequence_limits=SequenceLimits(65536, 65536, 32768)))
    assert ClaudeCodeHarness().prepare({"claude_bin": "claude"}, large).env["MAX_THINKING_TOKENS"] == "31999"


def _claude_context(tmp_path, tool_user=None):
    return HarnessContext(
        workspace=str(tmp_path),
        instruction="solve the task",
        bridge_url="http://127.0.0.1:41235",
        bridge_token="token",
        work_dir=tmp_path / "work",
        model=ModelSettings("http://127.0.0.1:41235/v1", "sid", "model", {}, SequenceLimits(16384, 16384, 100)),
        limits=HarnessLimits(agent_seconds=60, request_seconds=3601, max_turns=3),
        tool_user=tool_user,
        tool_env=dict(os.environ),
        env={},
    )


def _read_event(path, cwd=None):
    return {"tool_name": "Read", "tool_input": {"file_path": str(path)}, "cwd": cwd}


@pytest.mark.parametrize(
    "suffix",
    [
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
        ".ico",
        ".avif",
        ".heic",
        ".heif",
        ".pdf",
        ".ipynb",
    ],
)
def test_text_only_hook_blocks_all_multimodal_suffixes(tmp_path, suffix):
    path = tmp_path / f"payload{suffix}"
    path.write_text("plain text on disk")
    assert claude_code_text_only_hook.blocks_read(_read_event(path))


@pytest.mark.parametrize(
    "header",
    [
        b"\x89PNG\r\n\x1a\n",
        b"\xff\xd8\xff\xe0",
        b"GIF87a",
        b"GIF89a",
        b"%PDF-1.7",
        b"BM\x00\x00",
        b"II\x2a\x00",
        b"MM\x00\x2a",
        b"\x00\x00\x01\x00",
        b"RIFF\x00\x00\x00\x00WEBP",
        b"\x00\x00\x00\x18ftypheic",
    ],
)
def test_text_only_hook_blocks_magic_headers_without_a_suffix(tmp_path, header):
    path = tmp_path / "payload"
    path.write_bytes(header + b"\x00" * 16)
    assert claude_code_text_only_hook.blocks_read(_read_event(path))


@pytest.mark.parametrize("brand", [b"avif", b"avis", b"heic", b"heix", b"mif1"])
def test_text_only_hook_blocks_all_isobmff_brands(tmp_path, brand):
    path = tmp_path / "payload"
    path.write_bytes(b"\x00\x00\x00\x18ftyp" + brand + b"\x00\x00\x00\x00")
    assert claude_code_text_only_hook.blocks_read(_read_event(path))


def test_text_only_hook_allows_plain_text_and_unrelated_tools(tmp_path):
    text = tmp_path / "notes.py"
    text.write_text("print('hello')\n")
    assert not claude_code_text_only_hook.blocks_read(_read_event(text))
    assert not claude_code_text_only_hook.blocks_read({"tool_name": "Bash", "tool_input": {"file_path": str(text)}})
    assert not claude_code_text_only_hook.blocks_read(_read_event(tmp_path / "missing.txt"))
    assert not claude_code_text_only_hook.blocks_read({"tool_name": "Read", "tool_input": {}})


def test_text_only_hook_checks_relative_paths_and_symlink_targets(tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    alias = tmp_path / "alias.txt"
    alias.symlink_to(image)
    event = {"tool_name": "Read", "cwd": str(tmp_path), "tool_input": {"file_path": "alias.txt"}}
    assert claude_code_text_only_hook.blocks_read(event)
    (tmp_path / "loop").symlink_to(tmp_path / "loop")
    assert not claude_code_text_only_hook.blocks_read(_read_event("loop", cwd=str(tmp_path)))
    (tmp_path / "plain.txt").write_text("text")
    assert not claude_code_text_only_hook.blocks_read(_read_event("plain.txt", cwd=str(tmp_path)))


def test_text_only_hook_never_opens_fifos(tmp_path):
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    assert not claude_code_text_only_hook.blocks_read(_read_event(fifo))


@pytest.mark.skipif(os.geteuid() == 0, reason="root bypasses directory permissions")
def test_text_only_hook_allows_paths_inside_unreadable_directories(tmp_path):
    private = tmp_path / "private"
    private.mkdir()
    (private / "secret.txt").write_text("hidden")
    private.chmod(0o000)
    try:
        event = _read_event(private / "secret.txt")
        assert not claude_code_text_only_hook.blocks_read(event)
        result = _run_hook(event)
        assert result.returncode == 0, result.stderr
        assert result.stdout == ""
    finally:
        private.chmod(0o700)


def _run_hook(payload, *, cwd=None, env=None):
    return subprocess.run(
        [sys.executable, "-I", "-S", str(Path(claude_code_text_only_hook.__file__))],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        cwd=cwd,
        env=env,
        timeout=30,
    )


def test_hook_process_denies_renamed_image_and_allows_text(tmp_path):
    renamed = tmp_path / "renamed"
    renamed.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 8)
    denied = _run_hook(_read_event(renamed))
    assert denied.returncode == 0, denied.stderr
    assert json.loads(denied.stdout) == {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": claude_code_text_only_hook.TEXT_ONLY_MESSAGE,
        }
    }
    text = tmp_path / "script.py"
    text.write_text("print('hello')\n")
    allowed = _run_hook(_read_event(text))
    assert allowed.returncode == 0 and allowed.stdout == ""


def test_hook_isolated_python_ignores_shadow_modules(tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    (task / "json.py").write_text("raise RuntimeError('cwd json module imported')\n")
    planted_site = tmp_path / "site"
    planted_site.mkdir()
    (planted_site / "json.py").write_text("raise RuntimeError('PYTHONPATH json module imported')\n")
    renamed = task / "payload"
    renamed.write_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 8)
    result = _run_hook(_read_event(renamed), cwd=task, env={**os.environ, "PYTHONPATH": str(planted_site)})
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_claude_code_text_only_registers_deny_hook_and_prepends_notice(tmp_path):
    invocation = ClaudeCodeHarness().prepare({"claude_bin": "claude", "text_only": True}, _claude_context(tmp_path))
    assert not isinstance(invocation, Failure)
    settings = json.loads(invocation.argv[invocation.argv.index("--settings") + 1])
    (pre_tool_use,) = settings["hooks"]["PreToolUse"]
    assert pre_tool_use["matcher"] == "Read"
    command = shlex.join((sys.executable, "-I", "-S", str(Path(claude_code_text_only_hook.__file__).resolve())))
    assert pre_tool_use["hooks"] == [{"type": "command", "command": command}]
    assert invocation.argv[invocation.argv.index("--") + 1] == (
        f"{claude_code_text_only_hook.TEXT_ONLY_MESSAGE}\n\nsolve the task"
    )
    assert invocation.env["IS_SANDBOX"] == "1"
    assert invocation.env["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"
    assert invocation.env["CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS"] == "1"


def test_claude_code_text_only_stays_opt_in(tmp_path):
    invocation = ClaudeCodeHarness().prepare({"claude_bin": "claude"}, _claude_context(tmp_path))
    assert "--settings" not in invocation.argv
    assert invocation.argv[-2:] == ("--", "solve the task")
    assert invocation.env["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"


def test_claude_code_rejects_non_boolean_text_only(tmp_path):
    failure = ClaudeCodeHarness().prepare({"claude_bin": "claude", "text_only": "yes"}, _claude_context(tmp_path))
    assert failure == Failure("CONFIG_INVALID", "prepare", "claude_code option text_only must be a boolean")


@pytest.mark.parametrize("effort", ["low", "medium", "high", "max"])
def test_claude_code_effort_is_forwarded_only_when_configured(tmp_path, effort):
    # 合法 effort 追加 --effort <level>；未配置时 argv 与旧行为完全一致。
    configured = ClaudeCodeHarness().prepare({"claude_bin": "claude", "effort": effort}, _claude_context(tmp_path))
    assert configured.argv[configured.argv.index("--effort") + 1] == effort
    assert "--effort" not in ClaudeCodeHarness().prepare({"claude_bin": "claude"}, _claude_context(tmp_path)).argv


@pytest.mark.parametrize("effort", ["ultra", "", 3, True])
def test_claude_code_rejects_invalid_effort(tmp_path, effort):
    # 非枚举值在 prepare 阶段快速失败，不会带着错误参数启动 CLI，也不白建隔离 HOME。
    failure = ClaudeCodeHarness().prepare({"claude_bin": "claude", "effort": effort}, _claude_context(tmp_path))
    assert failure == Failure(
        "CONFIG_INVALID", "prepare", "claude_code option effort must be one of low, medium, high, max"
    )
    assert not (tmp_path / "work" / "claude_home").exists()


def test_claude_code_reports_max_output_tokens_as_a_verifiable_terminal(tmp_path):
    # 真实 2.1.x JSONL：subtype 仍是 success，is_error 且 api_error=max_output_tokens，退出码 1；
    # 输出触顶是可验分终态，不再按进程失败提前结束业务。
    event = {
        "type": "result",
        "subtype": "success",
        "is_error": True,
        "terminal_reason": "api_error",
        "api_error": "max_output_tokens",
        "result": "API Error: Claude's response exceeded the 16384 output token maximum.",
    }
    proc = ProcessOutput(1, (json.dumps(event) + "\n").encode(), b"[claude-code:unrecognized_model]\n")
    assert ClaudeCodeHarness().interpret(proc, _claude_context(tmp_path)) == HarnessOutcome(
        "MaxOutputTokens", event["result"]
    )


def test_claude_code_keeps_unrelated_nonzero_exits_as_harness_exit(tmp_path):
    # 没有 max_output_tokens 标记的非零退出仍是普通 HARNESS_EXIT。
    proc = ProcessOutput(1, b"", b"segfault")
    assert ClaudeCodeHarness().interpret(proc, _claude_context(tmp_path)) == Failure(
        "HARNESS_EXIT", "agent", "claude exit=1"
    )


def test_claude_code_keeps_restricted_tool_users_out_of_sandbox_mode(tmp_path, monkeypatch):
    monkeypatch.setattr("mini_agent.harness_api._lookup_uid_gid", lambda user: (os.getuid(), os.getgid()))
    invocation = ClaudeCodeHarness().prepare(
        {"claude_bin": "claude", "text_only": True}, _claude_context(tmp_path, tool_user="agent-tools")
    )
    assert invocation.argv[3:5] == ("mini_agent.tool_exec", "agent-tools")
    tool_env = json.loads(invocation.argv[5])
    assert "IS_SANDBOX" not in tool_env
    assert tool_env["CLAUDE_CODE_ATTRIBUTION_HEADER"] == "0"
    assert tool_env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] == "1"
    assert "--settings" in invocation.argv
