"""OpenCode native CLI with an isolated Chat Completions provider."""

import json
from pathlib import Path
from typing import Mapping, cast

from ..harness_api import HarnessAdapter, HarnessContext, HarnessOutcome, Invocation, ProcessOutput, parse_jsonl_stdout
from ..protocol import Failure, JsonObject, JsonScalar, JsonValue


class OpenCodeHarness(HarnessAdapter):
    protocol = "chat"

    def prepare(self, options: Mapping[str, JsonScalar], ctx: HarnessContext) -> Invocation | Failure:
        home: Path = ctx.make_cli_home("opencode_home")
        # 关键：provider ID 用 "openai-compatible"（走 Chat Completions），避免 "openai" 触发 Responses API。
        opencode_cfg: JsonObject = {
            "provider": {
                "openai-compatible": {
                    "npm": "@ai-sdk/openai-compatible",
                    "options": {
                        "baseURL": ctx.openai_base_url,
                        "apiKey": ctx.bridge_token,
                        "timeout": ctx.request_timeout_ms,
                    },
                    "models": {ctx.model.name: {"limit": {"context": ctx.context_limit, "output": ctx.max_tokens}}},
                }
            }
        }
        if ctx.limits.max_turns is not None:
            opencode_cfg["agent"] = {"build": {"steps": ctx.limits.max_turns}}
        return ctx.cli_invocation(
            (
                str(options.get("opencode_bin") or "opencode"),
                "run",
                "--format",
                "json",
                "--model",
                f"openai-compatible/{ctx.model.name}",
                "--",
                ctx.instruction,
            ),
            home=home,
            env={
                "OPENAI_BASE_URL": ctx.openai_base_url,
                "OPENAI_API_BASE": ctx.openai_base_url,
                "OPENAI_API_KEY": ctx.bridge_token,
                "XDG_CONFIG_HOME": str(home / ".config"),
                "XDG_DATA_HOME": str(home / ".local/share"),
                "XDG_CACHE_HOME": str(home / ".cache"),
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
                "OPENCODE_CONFIG_CONTENT": json.dumps(opencode_cfg),
            },
        )

    def interpret(self, proc: ProcessOutput, ctx: HarnessContext) -> HarnessOutcome | Failure:
        if (err := proc.require_zero_exit("opencode")) is not None:
            return err
        events = parse_jsonl_stdout(proc)
        if isinstance(events, Failure):
            return events
        last_text: str | None = None
        completed: bool = False
        for event in events:
            part: JsonValue = event.get("part")
            if event.get("type") == "text" and isinstance(part, dict) and isinstance(part.get("text"), str):
                last_text = cast(str, part["text"])
            if event.get("type") in ("step_finish", "session.idle", "completed"):
                completed = True
        if not completed:
            return Failure("RESULT_INCOMPLETE", "interpret", "opencode stream ended without completion event")
        return HarnessOutcome("Submitted", last_text)


HARNESS = OpenCodeHarness()
