"""Use the native mini-swe-agent without importing the training framework."""

from __future__ import annotations

import base64
import json
import os
import shlex
import sys
from importlib import resources
from pathlib import Path
from typing import Mapping, TypedDict, cast

import yaml

from ..harness_api import HarnessAdapter, HarnessContext, HarnessOutcome, Invocation, ProcessOutput
from ..protocol import Failure, JsonObject, JsonScalar


class _MiniSweDriverConfig(TypedDict):
    instruction: str
    tool_user: str | None
    tool_env: dict[str, str]
    agent: JsonObject
    model: JsonObject
    environment: JsonObject


class _MiniSweRunResult(TypedDict, total=False):
    exit_status: str
    submission: str | None


class _MiniSweDriverOutput(TypedDict):
    result: _MiniSweRunResult
    messages: list[JsonObject]  # 原始诊断材料，不参与格式分类或训练轨迹重建。


class MiniSweHarness(HarnessAdapter):
    protocol = "chat"

    def prepare(self, options: Mapping[str, JsonScalar], ctx: HarnessContext) -> Invocation | Failure:
        # 提示词模板归 mini-swe 内部自管（含模型家族子目录，如 "qwen3.6/qwen_tools"），不污染全局配置。
        prompt_profile: JsonScalar = options.get("prompt_profile")
        if not isinstance(prompt_profile, str) or not prompt_profile:
            raise ValueError("MiniSweHarness requires non-empty options['prompt_profile']")
        parts: list[str] = prompt_profile.removesuffix(".yaml").split("/")
        profile: dict[str, JsonObject] = yaml.safe_load(
            resources.files("mini_agent").joinpath("prompts", *parts[:-1], f"{parts[-1]}.yaml").read_text()
        )
        cfg_path: Path = ctx.work_dir / "mini_swe_config.json"
        out_path: Path = ctx.work_dir / "mini_swe_output.json"
        env_cfg: JsonObject = {**profile["environment"], "cwd": ctx.workspace}
        if ctx.limits.command_seconds is not None:
            env_cfg["timeout"] = max(1, int(ctx.limits.command_seconds))

        driver_cfg: _MiniSweDriverConfig = {
            "instruction": ctx.instruction,
            "tool_user": ctx.tool_user,
            "tool_env": ctx.tool_env,
            "agent": {
                **profile["agent"],
                "step_limit": ctx.limits.max_turns or 0,
                "cost_limit": 0.0,
                "wall_time_limit_seconds": max(1, int(ctx.limits.agent_seconds)),
            },
            "model": {
                **profile["model"],
                "model_name": f"openai/{ctx.model.name}",
                "model_kwargs": {
                    "api_base": ctx.openai_base_url,
                    "api_key": ctx.bridge_token,
                    "timeout": ctx.limits.request_seconds,
                    "max_tokens": ctx.max_tokens,
                    "num_retries": 0,
                    "max_retries": 0,
                    "_skip_mcp_handler": True,
                },
                "cost_tracking": "ignore_errors",
            },
            "environment": env_cfg,
        }
        cfg_path.write_text(json.dumps(driver_cfg))
        return Invocation(
            argv=(sys.executable, "-I", "-m", "mini_agent.harnesses.mini_swe", str(cfg_path), str(out_path)),
            # Keep SDK imports outside the task repository (e.g. its requests
            # package). MiniSweEnvironment still runs tools in ctx.workspace.
            cwd=str(ctx.work_dir),
            env={
                **os.environ,
                **ctx.env,
                "HOME": str(ctx.work_dir),
                "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "1",
                "MSWEA_SILENT_STARTUP": "1",
                "MSWEA_GLOBAL_CONFIG_DIR": str(ctx.work_dir / "config"),
                "LITELLM_LOCAL_MODEL_COST_MAP": "true",
                "NO_PROXY": "127.0.0.1,localhost",
                "no_proxy": "127.0.0.1,localhost",
            },
        )

    def interpret(self, proc: ProcessOutput, ctx: HarnessContext) -> HarnessOutcome | Failure:
        out_path: Path = ctx.work_dir / "mini_swe_output.json"
        if not out_path.is_file():
            return Failure("RESULT_INCOMPLETE", "interpret", "mini_swe output file missing")
        try:
            payload: _MiniSweDriverOutput = json.loads(out_path.read_text())
            res: _MiniSweRunResult = payload["result"]
            exit_status: str = res.get("exit_status", "")
            if exit_status == "OutputLimit":
                return HarnessOutcome("OutputLimit", None)
            if exit_status == "Submitted":
                return HarnessOutcome("Submitted", res.get("submission"))
            if exit_status == "LimitsExceeded":
                return HarnessOutcome("MaxTurns", res.get("submission"))
            return Failure("HARNESS_TERMINAL", "agent", exit_status or "unknown mini_swe exit_status")
        except (ValueError, KeyError, TypeError) as exc:
            return Failure("RESULT_INCOMPLETE", "interpret", str(exc))


def _build_agent(model, env, agent_cfg: JsonObject):
    from minisweagent.agents.default import AgentConfig, DefaultAgent
    from minisweagent.exceptions import FormatError, LimitsExceeded

    class FinalizingAgentConfig(AgentConfig):
        finalize_on_limit: bool = False
        final_answer_instruction: str = "Return only the final answer without calling tools."
        final_answer_strip_suffix: str | None = None

    class FinalizingAgent(DefaultAgent):
        @staticmethod
        def _limit_exceeded() -> LimitsExceeded:
            return LimitsExceeded(
                {
                    "role": "exit",
                    "content": "LimitsExceeded",
                    "extra": {"exit_status": "LimitsExceeded", "submission": ""},
                }
            )

        @staticmethod
        def _recover_text_response(exc: FormatError) -> dict:
            extra = exc.messages[0].get("extra", {})
            response = extra.get("response")
            try:
                message = dict(response["choices"][0]["message"])
            except (KeyError, IndexError, TypeError) as parse_exc:
                raise FinalizingAgent._limit_exceeded() from parse_exc
            message["extra"] = {"actions": [], "response": response, "cost": extra.get("cost", 0.0)}
            return message

        def _answer_text(self, message: dict) -> str:
            response = message.get("extra", {}).get("response")
            if isinstance(response, dict):
                try:
                    if response["choices"][0].get("finish_reason") != "stop":
                        raise FinalizingAgent._limit_exceeded()
                except (KeyError, IndexError, TypeError) as exc:
                    raise FinalizingAgent._limit_exceeded() from exc
            if message.get("tool_calls") or message.get("extra", {}).get("actions"):
                raise FinalizingAgent._limit_exceeded()
            content = message.get("content")
            if not isinstance(content, str) or not content.strip():
                raise FinalizingAgent._limit_exceeded()
            if self.config.final_answer_strip_suffix:
                content = content.removesuffix(self.config.final_answer_strip_suffix)
            if not content.strip():
                raise FinalizingAgent._limit_exceeded()
            return content

        def step(self) -> list[dict]:
            if not self.config.finalize_on_limit or self.config.step_limit <= 0:
                return super().step()
            if self.n_calls != self.config.step_limit - 1:
                return super().step()
            if (
                0 < self.config.cost_limit <= self.cost
                or 0 < self.config.wall_time_limit_seconds <= self.get_template_vars()["elapsed_seconds"]
            ):
                return super().step()

            self.add_messages(self.model.format_message(role="user", content=self.config.final_answer_instruction))
            self.n_calls += 1
            try:
                message = self.model.query(self.messages, tool_choice="none")
            except FormatError as exc:
                message = self._recover_text_response(exc)
            self.cost += message.get("extra", {}).get("cost", 0.0)
            self.add_messages(message)
            answer = self._answer_text(message)

            encoded = base64.b64encode(answer.encode()).decode()
            write = self.env.execute(
                {
                    "command": (
                        "tmp=$(mktemp .mini-swe-final-answer.XXXXXX) && "
                        f'printf %s {shlex.quote(encoded)} | base64 -d > "$tmp" && '
                        'mv -fT "$tmp" -- answer.txt'
                    )
                }
            )
            if write.get("returncode") != 0:
                raise RuntimeError(f"Failed to write final answer: {write.get('output', '')[:500]}")
            self.env.execute({"command": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"})
            raise self._limit_exceeded()

    return FinalizingAgent(model, env, config_class=FinalizingAgentConfig, **agent_cfg)


def run_mini_swe_driver(cfg_path: Path, out_path: Path) -> None:
    """受控子进程内调用真实 mini-swe-agent；仅显式配置了 tool_user 时按需降权执行工具命令。"""
    from minisweagent.environments import get_environment_class
    from minisweagent.models import get_model_class

    from .mini_swe_env import MiniSweEnvironment

    cfg: _MiniSweDriverConfig = json.loads(cfg_path.read_text())
    env_cfg = dict(cfg["environment"])
    env_spec = env_cfg.pop("environment_class", "mini_agent.harnesses.mini_swe_env.MiniSweEnvironment")
    if not isinstance(env_spec, str):
        raise ValueError("environment_class must be an import path or mini-swe environment name")
    env_class = get_environment_class(env_spec)
    # Even an empty tool_env is a complete baseline, not permission to inherit the SDK environment.
    if not isinstance(env_class, type) or not issubclass(env_class, MiniSweEnvironment):
        raise ValueError("environment_class must subclass MiniSweEnvironment to honor tool_user and tool_env")
    env = env_class(**{**env_cfg, "tool_user": cfg["tool_user"], "tool_env": cfg["tool_env"]})

    model_cfg = dict(cfg["model"])
    model_class = model_cfg.pop("model_class", "litellm")
    if not isinstance(model_class, str):
        raise ValueError("model_class must be an import path or mini-swe model name")
    model = get_model_class(str(model_cfg["model_name"]), model_class)(**model_cfg)

    agent = _build_agent(model, env, cfg["agent"])
    run_res: _MiniSweRunResult = {"exit_status": "Error", "submission": None}
    try:
        run_res = cast(_MiniSweRunResult, agent.run(cfg["instruction"]))
    finally:
        # 中途退出也保留原始 messages 供诊断；训练只使用服务端轨迹与桥接观测的请求 ID。
        out_path.write_text(json.dumps({"result": run_res, "messages": agent.messages}))


HARNESS = MiniSweHarness()

if __name__ == "__main__":
    run_mini_swe_driver(Path(sys.argv[1]), Path(sys.argv[2]))
