"""Use the native mini-swe-agent without importing the training framework."""

from __future__ import annotations

import json
import os
import shlex
import sys
from importlib import resources
from pathlib import Path
from types import MethodType
from typing import TYPE_CHECKING, Mapping, TypedDict, cast

import yaml

from ..harness_api import HarnessAdapter, HarnessContext, HarnessOutcome, Invocation, ProcessOutput, restricted_argv
from ..protocol import Failure, JsonObject, JsonScalar


if TYPE_CHECKING:
    from minisweagent.environments.local import LocalEnvironment


class _MiniSweDriverConfig(TypedDict):
    instruction: str
    tool_user: str | None
    tool_env: dict[str, str]
    agent: JsonObject
    model: JsonObject
    environment: dict[str, str | int]


class _MiniSweAction(TypedDict):
    command: str


class _MiniSweExecResult(TypedDict):
    output: str
    returncode: int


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
        env_cfg: dict[str, str | int] = {"cwd": ctx.workspace}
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
            argv=(sys.executable, "-m", "mini_agent.harnesses.mini_swe", str(cfg_path), str(out_path)),
            cwd=ctx.workspace,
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
            if exit_status == "Submitted":
                return HarnessOutcome("Submitted", res.get("submission"))
            if exit_status == "LimitsExceeded":
                return HarnessOutcome("MaxTurns", res.get("submission"))
            return Failure("HARNESS_TERMINAL", "agent", exit_status or "unknown mini_swe exit_status")
        except (ValueError, KeyError, TypeError) as exc:
            return Failure("RESULT_INCOMPLETE", "interpret", str(exc))


def run_mini_swe_driver(cfg_path: Path, out_path: Path) -> None:
    """受控子进程内调用真实 mini-swe-agent；仅显式配置了 tool_user 时按需降权执行工具命令。"""
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.environments.local import LocalEnvironment
    from minisweagent.models.litellm_model import LitellmModel

    cfg: _MiniSweDriverConfig = json.loads(cfg_path.read_text())
    model: LitellmModel = LitellmModel(**cfg["model"])
    env: LocalEnvironment = LocalEnvironment(**cfg["environment"])
    if (tool_user := cfg["tool_user"]) is not None:

        def execute_as_tool_user(
            self: LocalEnvironment,
            action: _MiniSweAction,
            cwd: str = "",
            *,
            timeout: int | None = None,
        ) -> _MiniSweExecResult:
            cmd_str: str = shlex.join(
                restricted_argv(
                    tool_user,
                    cfg["tool_env"],
                    ("bash", "--noprofile", "--norc", "-c", action["command"]),
                )
            )
            return cast(_MiniSweExecResult, LocalEnvironment.execute(self, {"command": cmd_str}, cwd, timeout=timeout))

        env.execute = MethodType(execute_as_tool_user, env)
    else:
        # Restricted tools receive these variables after dropping identity.
        # Native local tools need the same explicit environment at execution.
        env.config.env.update(cfg["tool_env"])

    agent: DefaultAgent = DefaultAgent(model, env, **cfg["agent"])
    run_res: _MiniSweRunResult = {"exit_status": "Error", "submission": None}
    try:
        run_res = cast(_MiniSweRunResult, agent.run(cfg["instruction"]))
    finally:
        # 中途退出也保留原始 messages 供诊断；训练只使用服务端轨迹与桥接观测的请求 ID。
        out_path.write_text(json.dumps({"result": run_res, "messages": agent.messages}))


HARNESS = MiniSweHarness()

if __name__ == "__main__":
    run_mini_swe_driver(Path(sys.argv[1]), Path(sys.argv[2]))
