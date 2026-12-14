"""Declarative task identity and sandbox resources."""

from __future__ import annotations

import asyncio
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeAlias

import mini_agent as ma
from mini_agent import JsonObject
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import NotRequired, TypedDict

from xtuner.v1.rl.agent_loop.trial_agent_loop.admission import AdaptiveConcurrencyGate
from xtuner.v1.rl.agent_loop.trial_agent_loop.error_handling import record_production_exception
from xtuner.v1.rl.observability import observe_phase


if TYPE_CHECKING:
    from xtuner.v1.rl.judger import RemoteJudger
    from xtuner.v1.rl.rollout.controller import RolloutControllerProxy


Failure = ma.Failure
TaskKey: TypeAlias = tuple[str, str]
TrialTerminal: TypeAlias = ma.TerminalStatus | Literal["AgentTimeout"]


class SerializedResourceSpec(TypedDict, total=False):
    cpus: int | None
    memory_mb: int | None
    storage_mb: int | None


class ResourceSpec(BaseModel):
    """SandboxTrial 与 HarborTrialAdapter 共用的统一数值资源规格（由 Pydantic 原生校验正数）。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    cpus: int | None = Field(default=None, gt=0)  # 逻辑 CPU 核数（如 1 / 2 / 4）
    memory_mb: int | None = Field(default=None, gt=0)  # 内存 MB（如 2048 / 8192）
    storage_mb: int | None = Field(default=None, gt=0)  # 可选磁盘 MB

    def is_empty(self) -> bool:
        return self.cpus is None and self.memory_mb is None and self.storage_mb is None

    def to_dict(self) -> SerializedResourceSpec:
        return {"cpus": self.cpus, "memory_mb": self.memory_mb, "storage_mb": self.storage_mb}


def resolve_resources(
    task: ResourceSpec | None,
    default: ResourceSpec | None,
) -> ResourceSpec:
    """两类 Runner 共用的两层逐字段合并：单样本资源（task）优先，缺失字段回退到任务集默认资源（default）。"""
    return ResourceSpec(
        cpus=task.cpus if task and task.cpus is not None else (default.cpus if default else None),
        memory_mb=task.memory_mb if task and task.memory_mb is not None else (default.memory_mb if default else None),
        storage_mb=task.storage_mb
        if task and task.storage_mb is not None
        else (default.storage_mb if default else None),
    )


class SerializedTaskInput(TypedDict):
    key: list[str] | tuple[str, str]
    instruction: str
    data: JsonObject
    resources: NotRequired[SerializedResourceSpec | None]


@dataclass(frozen=True)
class TaskInput:
    key: TaskKey
    instruction: str
    data: JsonObject  # 纯 JSON 数据，用于离线落盘 JSONL
    resources: ResourceSpec | None = None  # 样本级资源需求（如离线阶段从 task.toml [environment] 或数据行提取）

    def to_dict(self) -> SerializedTaskInput:
        return {
            "key": list(self.key),
            "instruction": self.instruction,
            "data": self.data,
            "resources": None if self.resources is None else self.resources.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: SerializedTaskInput) -> TaskInput:
        raw_res: SerializedResourceSpec | None = raw.get("resources")
        res: ResourceSpec | None = None if raw_res is None else ResourceSpec(**raw_res)
        return cls(
            key=(raw["key"][0], raw["key"][1]),
            instruction=raw["instruction"],
            data=raw["data"],
            resources=res,
        )


@dataclass(frozen=True)
class Budgets:
    attempt: float = 9000.0
    agent: float = 7200.0
    request: float = 900.0
    command: float | None = 300.0  # Agent 单条工具命令超时（透传给支持该项的 Harness，如 mini_swe/claude_code）
    verifier: float = 300.0
    cleanup: float = 120.0
    create_rpc: float = 20.0
    read_recovery: float = 300.0
    sandbox_ttl: float = 10800.0
    # A model HTTP call includes admission waiting across a weight update.
    # None preserves the existing request budget; platform RPCs use request.
    model_request: float | None = None
    ready: float | None = None  # None retains the attempt limit for existing recipes.


DEFAULT_COLLECT_TIMEOUT = 60.0


def _stage_timeout(section: object, stage: str) -> float | None:
    if section is None:
        return None
    if not isinstance(section, dict):
        raise ValueError(f"task {stage} stage must be a JSON object")
    value = section.get("timeout_sec")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"task {stage}.timeout_sec must be a finite positive number")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"task {stage}.timeout_sec must be a finite positive number")
    return seconds


def resolve_task_budgets(budgets: Budgets, data: JsonObject) -> Budgets:
    """Apply sample-level Agent and verifier overrides and budget sequential
    collect steps.

    ``Budgets.agent`` covers the whole wall clock of an Attempt, including the pause of a cross-weight-update
    rollout, while the sample-level ``run_agent.timeout_sec`` only describes pure execution time. A sample-level
    declaration therefore only raises the global floor; it never shrinks the pause protection. The verifier runs
    after the model session settles and is unaffected by weight-update pauses, so its override stays exact.

    The attempt deadline and sandbox TTL are widened so a longer per-task Agent or verifier budget cannot be truncated
    by the shorter global defaults. Missing overrides keep the original Budgets object unchanged.
    """
    run_agent = data.get("run_agent")
    agent = _stage_timeout(run_agent, "run_agent")
    verifier = _stage_timeout(data.get("verify"), "verify")
    steps = run_agent.get("collect", []) if isinstance(run_agent, dict) else []
    if not isinstance(steps, list):
        raise ValueError("task run_agent.collect must be a list")
    collect = 0.0
    for step in steps:
        if not isinstance(step, dict):
            raise ValueError("task run_agent.collect entries must be JSON objects")
        collect += _stage_timeout(step, "run_agent.collect") or DEFAULT_COLLECT_TIMEOUT
    if agent is None and verifier is None and collect == 0.0:
        return budgets
    agent = budgets.agent if agent is None else max(budgets.agent, agent)
    verifier = budgets.verifier if verifier is None else verifier
    # Control RPCs, collect hooks, model settlement and cleanup still run inside the attempt.
    overhead = budgets.cleanup + budgets.request + collect
    attempt = max(budgets.attempt, agent + verifier + overhead)
    sandbox_ttl = max(budgets.sandbox_ttl, attempt + budgets.cleanup + budgets.create_rpc)
    return replace(
        budgets,
        agent=agent,
        verifier=verifier,
        attempt=attempt,
        sandbox_ttl=sandbox_ttl,
    )


@dataclass(frozen=True)
class TrialContext:
    """Serializable inputs for one execution; Runtime owns live resources."""

    task: TaskInput
    session_id: str
    output_dir: Path
    budgets: Budgets
    model: ma.ModelSettings
    rollout_ctl: RolloutControllerProxy
    fail_fast: bool = False
    judger: RemoteJudger | None = None

    @observe_phase("model/settle", failure=Failure)
    async def settle_session(self, *, rpc_grace: float = 15.0) -> Failure | None:
        """Settle this Attempt's model session and classify the receipt.

        This is the only settlement adjudication point. Expected unsettled outcomes return a Failure; a hung or failed
        control plane raises. The outer timeout stays `rpc_grace` above the inner budget so a healthy control plane
        always answers first: only a control-plane hang reaches the outer timeout.

        Args:
            rpc_grace (float): Extra time granted to the control-plane RPC beyond the inner settlement budget.

        Returns:
            Failure | None: None when settled, otherwise the MODEL_UNSETTLED failure for this Attempt.
        """
        inner_budget = self.budgets.request
        try:
            # 上下文只携带可序列化的 actor 句柄；不传捕获父端 self/HTTP client 的闭包。
            async with asyncio.timeout(inner_budget + rpc_grace) as outer:
                status = await self.rollout_ctl.finish_agent_session.remote(self.session_id, inner_budget)
        except Exception as exc:
            record_production_exception(
                exc, phase="model/settle", ctx=self, isolation={"model_session": "unconfirmed"}
            )
            if isinstance(exc, TimeoutError) and outer.expired():
                # 外层先响 = 控制面本身卡死或失联：第 3 层硬故障，无论 fail_fast 一律上抛。
                raise RuntimeError(
                    f"MODEL_UNSETTLED: control-plane settlement RPC hung for {self.session_id}"
                ) from None
            raise

        if status is None:
            # 兼容旧版控制面回执：成功时返回 None。
            return None
        if status.is_settled:
            return None
        if status.state == "drain_timeout":
            # 第 2 层（已确认退休隔离的异常）：先留档，再唯一依据 fail_fast 分流。
            err = TimeoutError(status.detail)
            record_production_exception(
                err, phase="model/settle", ctx=self, isolation={"model_session": "retired_in_flight"}
            )
            if self.fail_fast:
                raise err
        # 第 1 层（pending_offload / gate_closed）或第 2 层长训降级统一返回 Failure。
        return Failure("MODEL_UNSETTLED", "model/settle", status.detail)

    async def finish_session(self) -> None:
        """兼容既有 Trial 实现的判分前闸门：未结清回执一律升级为硬异常，阻止私有验分。

        该入口会把 `pending_offload` / `gate_closed` / `drain_timeout` 全部转为 `RuntimeError`；在
        `execute_trial` 内需要按分层容错返回 `Failure` 的 Trial 实现必须直接调用 `settle_session()`。
        仅当调用方明确以异常中断当前运行时才使用本入口；跨仓适配由对应实验/MR 同步跟进。
        """
        if isinstance(unsettled := await self.settle_session(), Failure):
            raise RuntimeError(unsettled.detail)


@dataclass(frozen=True)
class TrialResult:
    score: float
    terminal: TrialTerminal = "Complete"
    observed_request_ids: list[str] | None = None  # None 表示使用服务端提交顺序（如 Harbor 直连）。


class Trial(ABC):
    """Bind one execution's inputs inside the local or CPU Ray event loop."""

    def __init__(self, cfg: TrialConfig, ctx: TrialContext):
        self.cfg = cfg
        self.ctx = ctx

    @abstractmethod
    async def run(self) -> TrialResult | Failure: ...


class TrialConfig(ABC, BaseModel):
    """Reusable static policy; build(ctx) binds one execution without changing
    it."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    default_resources: ResourceSpec | None = None  # 任务集默认资源（单样本未指定字段时回退使用）

    def resolve_task_resources(self, task_resources: ResourceSpec | None) -> ResourceSpec:
        return resolve_resources(task_resources, self.default_resources)

    def build_admission_gate(self, max_samples: int) -> AdaptiveConcurrencyGate | None:
        return None

    @abstractmethod
    def build(self, ctx: TrialContext) -> Trial: ...
