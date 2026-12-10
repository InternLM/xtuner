"""Codex native CLI through the standard Responses bridge."""

from pathlib import Path
from typing import Mapping

from ..harness_api import HarnessAdapter, HarnessContext, HarnessOutcome, Invocation, ProcessOutput, parse_jsonl_stdout
from ..protocol import Failure, JsonScalar, JsonValue


class CodexHarness(HarnessAdapter):
    protocol = "responses"

    def prepare(self, options: Mapping[str, JsonScalar], ctx: HarnessContext) -> Invocation | Failure:
        config_toml: str = (
            f'model = "{ctx.model.name}"\n'
            f"model_context_window = {ctx.context_limit}\n"
            'model_provider = "xtuner_bridge"\nweb_search = "disabled"\n'
            "[model_providers.xtuner_bridge]\n"
            'name = "xtuner_bridge"\n'
            f'base_url = "{ctx.openai_base_url}"\n'
            'env_key = "OPENAI_API_KEY"\n'
            'wire_api = "responses"\n'
            "request_max_retries = 0\nstream_max_retries = 0\n"
            f"stream_idle_timeout_ms = {ctx.request_timeout_ms}\n"
            "[features]\nmulti_agent = false\ngoals = false\n"
        )
        home: Path = ctx.make_cli_home("codex_home", files={"config.toml": config_toml})
        return ctx.cli_invocation(
            (
                str(options.get("codex_bin") or "codex"),
                "exec",
                "--json",
                "--skip-git-repo-check",
                "--dangerously-bypass-approvals-and-sandbox",
                "--",
                ctx.instruction,
            ),
            home=home,
            env={"CODEX_HOME": str(home), "OPENAI_API_KEY": ctx.bridge_token},
        )

    def interpret(self, proc: ProcessOutput, ctx: HarnessContext) -> HarnessOutcome | Failure:
        if (err := proc.require_zero_exit("codex")) is not None:
            return err
        events = parse_jsonl_stdout(proc)
        if isinstance(events, Failure):
            return events
        submission: str | None = None
        for event in events:
            item: JsonValue = event.get("item")
            if (
                event.get("type") == "item.completed"
                and isinstance(item, dict)
                and item.get("type") == "agent_message"
            ):
                if isinstance(text := item.get("text"), str):
                    submission = text
            elif event.get("type") == "turn.failed":
                return Failure("HARNESS_TERMINAL", "agent", str(event.get("error") or "turn.failed"))
            elif event.get("type") == "turn.completed":
                return HarnessOutcome("Submitted", submission)
        return Failure("RESULT_INCOMPLETE", "interpret", "missing codex turn.completed")


HARNESS = CodexHarness()
