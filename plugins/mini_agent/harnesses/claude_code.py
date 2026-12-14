"""Claude Code native CLI; the worker owns its full process tree."""

import json
import shlex
import sys
from pathlib import Path
from typing import Mapping

from ..harness_api import HarnessAdapter, HarnessContext, HarnessOutcome, Invocation, ProcessOutput, parse_jsonl_stdout
from ..protocol import Failure, JsonObject, JsonScalar, JsonValue
from .claude_code_text_only_hook import TEXT_ONLY_MESSAGE


_TEXT_ONLY_HOOK = Path(__file__).with_name("claude_code_text_only_hook.py").resolve()


class ClaudeCodeHarness(HarnessAdapter):
    protocol = "anthropic"

    def prepare(self, options: Mapping[str, JsonScalar], ctx: HarnessContext) -> Invocation | Failure:
        text_only = options.get("text_only", False)
        if type(text_only) is not bool:
            return Failure("CONFIG_INVALID", "prepare", "claude_code option text_only must be a boolean")
        home: Path = ctx.make_cli_home("claude_home")
        # 注意：ANTHROPIC_BASE_URL 不能带 /v1，SDK 会自动拼接 /v1/messages；
        # 必须禁用非必要遥测流量（防止发 POST /api/event_logging/batch）并关闭 SDK 重试与联网工具。
        cli_env: dict[str, str] = {
            "ANTHROPIC_BASE_URL": ctx.bridge_url,
            "ANTHROPIC_API_KEY": ctx.bridge_token,
            "ANTHROPIC_AUTH_TOKEN": ctx.bridge_token,
            "CLAUDE_CONFIG_DIR": str(home / ".claude"),
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "ANTHROPIC_MODEL": ctx.model.name,
            "ENABLE_TOOL_SEARCH": "false",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
            # 关闭动态计费头，同时关闭 Message Threads 增量模式，保证每轮发送完整历史以复用 TITO 前缀。
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
            "CLAUDE_CODE_MAX_RETRIES": "0",
            # 2.1.119/2.1.337 在有存活后台任务时拒绝退出（即使已吐最终答复或撞 --max-turns）；
            # 禁用后台任务后 BASH_*_TIMEOUT_MS 恢复为真正的杀进程超时。
            "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1",
            "API_TIMEOUT_MS": str(ctx.request_timeout_ms),
            "CLAUDE_STREAM_IDLE_TIMEOUT_MS": str(ctx.request_timeout_ms),
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(ctx.max_tokens),
        }
        # claude 2.1.337 以 uid=0 (tool_user=None) 运行 --dangerously-skip-permissions 时强制要求
        # IS_SANDBOX=1；对 tool_user="agent-tools"（02 实验）保持不注入。
        if ctx.tool_user is None:
            cli_env["IS_SANDBOX"] = "1"
        if ctx.command_timeout_ms is not None:
            cli_env["BASH_DEFAULT_TIMEOUT_MS"] = str(ctx.command_timeout_ms)
            cli_env["BASH_MAX_TIMEOUT_MS"] = str(ctx.command_timeout_ms)
        argv: list[str] = [
            str(options.get("claude_bin") or "claude"),
            "--print",
            "--verbose",
            "--output-format",
            "stream-json",
            "--dangerously-skip-permissions",
            "--disallowedTools",
            "WebSearch,WebFetch",
        ]
        instruction = ctx.instruction
        if text_only:
            # 使用独立 runtime Python (-I -S)：不依赖任务容器的系统 python3，并隔离 cwd/PYTHONPATH
            # 同名模块；hook 在 Read 执行前拒绝会进入对话历史的多模态内容。
            hook_cmd = shlex.join((sys.executable, "-I", "-S", str(_TEXT_ONLY_HOOK)))
            settings = {
                "hooks": {
                    "PreToolUse": [
                        {"matcher": "Read", "hooks": [{"type": "command", "command": hook_cmd}]},
                    ]
                }
            }
            argv.extend(["--settings", json.dumps(settings, separators=(",", ":"))])
            instruction = f"{TEXT_ONLY_MESSAGE}\n\n{ctx.instruction}"
        if ctx.limits.max_turns is not None:
            argv.extend(["--max-turns", str(ctx.limits.max_turns)])
        argv.extend(["--", instruction])
        return ctx.cli_invocation(argv, home=home, env=cli_env)

    def interpret(self, proc: ProcessOutput, ctx: HarnessContext) -> HarnessOutcome | Failure:
        # 先读末条 result 及其紧邻事件，策略触顶时 Claude 也可能非零退出。
        events = parse_jsonl_stdout(proc, strict=False)
        result_ev: JsonObject | None = None
        previous: JsonObject = {}
        if not isinstance(events, Failure):
            stream = reversed(events)
            result_ev = next((ev for ev in stream if ev.get("type") == "result"), None)
            previous = next(stream, {})
        if result_ev is not None:
            text: JsonValue = result_ev.get("result")
            if result_ev.get("subtype") == "error_max_turns":
                return HarnessOutcome("MaxTurns", text if isinstance(text, str) else None)
            # 2.1.337 直接报告 api_error，2.1.119 只在紧邻的 assistant 事件中报告错误码。
            if result_ev.get("api_error") == "max_output_tokens" or (
                result_ev.get("api_error") is None
                and result_ev.get("subtype") == "success"
                and result_ev.get("is_error") is True
                and previous.get("type") == "assistant"
                and previous.get("error") == "max_output_tokens"
            ):
                detail = text if isinstance(text, str) and text else "max_output_tokens"
                return Failure("HARNESS_MAX_OUTPUT_TOKENS", "agent", detail)
        if (err := proc.require_zero_exit("claude")) is not None:
            return err
        # 校验正常完成事件。
        if result_ev is None:
            return (
                events
                if isinstance(events, Failure)
                else Failure("RESULT_INCOMPLETE", "interpret", "missing claude result event")
            )
        ok: bool = result_ev.get("subtype") == "success" and not bool(result_ev.get("is_error"))
        if not ok:
            return Failure("HARNESS_TERMINAL", "agent", str(result_ev.get("subtype") or "claude error"))
        text = result_ev.get("result")
        return HarnessOutcome("Complete", text if isinstance(text, str) else None)


HARNESS = ClaudeCodeHarness()
