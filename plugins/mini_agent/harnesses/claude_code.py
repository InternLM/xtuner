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
        # 2.1.337 另有 xhigh 档；实验与评测口径为 low/medium/high/max，暂不放宽。
        effort = options.get("effort")
        if effort is not None and (not isinstance(effort, str) or effort not in {"low", "medium", "high", "max"}):
            return Failure(
                "CONFIG_INVALID", "prepare", "claude_code option effort must be one of low, medium, high, max"
            )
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
            # 别名、子代理与思考预算都显式钉在实验模型上，避免 CLI 默认别名路由到官方模型。
            "ANTHROPIC_DEFAULT_SONNET_MODEL": ctx.model.name,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": ctx.model.name,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": ctx.model.name,
            "CLAUDE_CODE_SUBAGENT_MODEL": ctx.model.name,
            "CLAUDE_CODE_DISABLE_THINKING": "0",
            "MAX_THINKING_TOKENS": str(min(31999, max(1, ctx.max_tokens - 1))),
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
        if effort is not None:
            argv.extend(["--effort", effort])
        if ctx.limits.max_turns is not None:
            argv.extend(["--max-turns", str(ctx.limits.max_turns)])
        argv.extend(["--", instruction])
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
        # 撞输出上限时 claude 以 exit=1 退出（subtype 仍是 success）：这是可验分的超长终态，不是进程崩溃。
        if result_ev is not None and result_ev.get("api_error") == "max_output_tokens":
            detail = result_ev.get("result")
            return HarnessOutcome("MaxOutputTokens", detail if isinstance(detail, str) else None)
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
        return HarnessOutcome("Complete", text if isinstance(text, str) else None)


HARNESS = ClaudeCodeHarness()
