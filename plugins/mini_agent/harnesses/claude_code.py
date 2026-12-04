"""Claude Code native CLI; the worker owns its full process tree."""

from pathlib import Path
from typing import Mapping

from ..harness_api import HarnessAdapter, HarnessContext, HarnessOutcome, Invocation, ProcessOutput, parse_jsonl_stdout
from ..protocol import Failure, JsonObject, JsonScalar, JsonValue


class ClaudeCodeHarness(HarnessAdapter):
    protocol = "anthropic"

    def prepare(self, options: Mapping[str, JsonScalar], ctx: HarnessContext) -> Invocation | Failure:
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
            "CLAUDE_CODE_MAX_RETRIES": "0",
            "API_TIMEOUT_MS": str(ctx.request_timeout_ms),
            "CLAUDE_STREAM_IDLE_TIMEOUT_MS": str(min(ctx.request_timeout_ms, 1_800_000)),
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(ctx.max_tokens),
        }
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
        if ctx.limits.max_turns is not None:
            argv.extend(["--max-turns", str(ctx.limits.max_turns)])
        argv.extend(["--", ctx.instruction])
        return ctx.cli_invocation(argv, home=home, env=cli_env)

    def interpret(self, proc: ProcessOutput, ctx: HarnessContext) -> HarnessOutcome | Failure:
        # 1) 先找 JSONL 里的 result 事件：原生 --max-turns 即使以非零码退出也属于策略触顶而非 HARNESS_EXIT。
        events = parse_jsonl_stdout(proc, strict=False)
        result_ev: JsonObject | None = None
        if not isinstance(events, Failure):
            result_ev = next((ev for ev in reversed(events) if ev.get("type") == "result"), None)
        if result_ev is not None and result_ev.get("subtype") == "error_max_turns":
            text: JsonValue = result_ev.get("result")
            return HarnessOutcome("MaxTurns", text if isinstance(text, str) else None)
        # 2) 非 max-turns 场景仍要求退出码为 0。
        if (err := proc.require_zero_exit("claude")) is not None:
            return err
        # 3) 校验正常完成事件。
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
        return HarnessOutcome("Submitted", text if isinstance(text, str) else None)


HARNESS = ClaudeCodeHarness()
