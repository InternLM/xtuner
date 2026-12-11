"""Use the native mini-swe-agent without importing the training framework."""

from __future__ import annotations

import json
import os
import sys
from importlib import resources
from pathlib import Path
from typing import Any, Mapping, TypedDict, cast

import yaml

from ..harness_api import HarnessAdapter, HarnessContext, HarnessOutcome, Invocation, ProcessOutput
from ..protocol import Failure, JsonObject, JsonScalar, TerminalStatus


class _MiniSweDriverConfig(TypedDict):
    instruction: str
    tool_user: str | None
    tool_env: dict[str, str]
    agent: JsonObject
    model: JsonObject
    environment: JsonObject
    max_context_tokens: int


class _MiniSweRunResult(TypedDict, total=False):
    exit_status: str
    submission: str | None
    # 只有上下文预算模型写入；用来把 LimitsExceeded 细分为上下文用尽与步数耗尽。
    termination_reason: str


class _MiniSweDriverOutput(TypedDict):
    result: _MiniSweRunResult
    messages: list[JsonObject]  # 原始诊断材料，不参与格式分类或训练轨迹重建。


class MiniSweHarness(HarnessAdapter):
    protocol = "chat"

    def prepare(self, options: Mapping[str, JsonScalar], ctx: HarnessContext) -> Invocation | Failure:
        # 提示词模板归 mini-swe 内部自管（含模型家族子目录，如 "qwen3.6/qwen_tools"），不污染全局配置。
        prompt_profile: JsonScalar = options.get("prompt_profile", "mini")
        if not isinstance(prompt_profile, str) or not prompt_profile:
            raise ValueError("MiniSweHarness requires non-empty options['prompt_profile']")
        parts: list[str] = prompt_profile.removesuffix(".yaml").split("/")
        profile: dict[str, JsonObject] = yaml.safe_load(
            resources.files("mini_agent").joinpath("prompts", *parts[:-1], f"{parts[-1]}.yaml").read_text()
        )
        max_format_errors: JsonScalar = options.get("max_consecutive_format_errors", 5)
        if isinstance(max_format_errors, bool) or not isinstance(max_format_errors, int) or max_format_errors < 0:
            raise ValueError("MiniSweHarness options['max_consecutive_format_errors'] must be a non-negative integer")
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
                # 统一由外层 worker 的 asyncio.timeout 控时，避免在 query() 边界提前退出成 HARNESS_TERMINAL。
                "wall_time_limit_seconds": 0,
                "max_consecutive_format_errors": max_format_errors,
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
            "max_context_tokens": ctx.context_limit,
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
            if exit_status == "Submitted":
                return HarnessOutcome("Complete", res.get("submission"))
            if exit_status == "LimitsExceeded":
                terminal: TerminalStatus = (
                    "ContextLimit" if res.get("termination_reason") == "context_limit" else "MaxTurns"
                )
                return HarnessOutcome(terminal, res.get("submission"))
            if exit_status == "RepeatedFormatError":
                return HarnessOutcome("FormatError", res.get("submission"))
            if exit_status == "TimeExceeded":
                return Failure("AGENT_TIMEOUT", "agent", "mini_swe wall time exceeded")
            return Failure("HARNESS_TERMINAL", "agent", exit_status or "unknown mini_swe exit_status")
        except (ValueError, KeyError, TypeError) as exc:
            return Failure("RESULT_INCOMPLETE", "interpret", str(exc))


# Bridge 把 LMDeploy 的超长拒绝转成 400 context_length_exceeded，其 message 固定为 context length exceeded。
_CONTEXT_LIMIT_MARKERS = ("context_length_exceeded", "context length exceeded")


def _context_budget_model(model_config: JsonObject, max_context_tokens: int):
    """包装 LitellmModel：上下文真正用尽时以 LimitsExceeded 正常收尾，避免请求异常穿透成故障丢样。"""
    from litellm.exceptions import BadRequestError, ContextWindowExceededError
    from minisweagent.exceptions import LimitsExceeded
    from minisweagent.models.litellm_model import LitellmModel

    def exhausted(response: Any | None = None) -> LimitsExceeded:
        extra: JsonObject = {"exit_status": "LimitsExceeded", "submission": "", "termination_reason": "context_limit"}
        if response is not None:
            extra["response"] = response.model_dump()
        return LimitsExceeded({"role": "exit", "content": "Context budget exhausted", "extra": extra})

    class ContextBudgetModel(LitellmModel):
        # 上下文已经用尽的请求重试只会得到同一个错误；让 tenacity 立即停止重放。
        abort_exceptions = [*LitellmModel.abort_exceptions, LimitsExceeded]

        def _query(self, messages, **kwargs):
            try:
                response = super()._query(messages, **kwargs)
            except BadRequestError as exc:
                # litellm 对 Bridge 的 400 context_length_exceeded 抛 BadRequestError 而不是
                # ContextWindowExceededError，因此按上下文标记识别；其它 400 仍按原样上抛。
                if isinstance(exc, ContextWindowExceededError) or any(
                    marker in str(exc).lower() for marker in _CONTEXT_LIMIT_MARKERS
                ):
                    raise exhausted() from exc
                raise
            usage = response.usage
            if response.choices[0].finish_reason == "length" and usage and usage.total_tokens >= max_context_tokens:
                # 单轮撞 max_tokens 但上下文未满时继续交给 format_error_template 提醒模型简短重试。
                raise exhausted(response)
            return response

    return ContextBudgetModel(**model_config)


def run_mini_swe_driver(cfg_path: Path, out_path: Path) -> None:
    """受控子进程内调用真实 mini-swe-agent；仅显式配置了 tool_user 时按需降权执行工具命令。"""
    from minisweagent.agents.default import DefaultAgent
    from minisweagent.models.litellm_model import LitellmModel

    cfg: _MiniSweDriverConfig = json.loads(cfg_path.read_text())
    model: LitellmModel = _context_budget_model(cfg["model"], cfg["max_context_tokens"])
    from .mini_swe_env import MiniSweEnvironment

    env = MiniSweEnvironment(**cfg["environment"], tool_user=cfg["tool_user"], tool_env=cfg["tool_env"])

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
