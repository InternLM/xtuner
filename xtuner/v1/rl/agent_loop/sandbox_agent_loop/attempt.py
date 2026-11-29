"""Declarative task identity and sandbox resources."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Generic, Literal, Mapping, NotRequired, TypeAlias, TypedDict, TypeVar

import mini_agent as ma
from mini_agent import JsonObject
from pydantic import BaseModel, ConfigDict, Field

from xtuner.v1.rl.observability import observed_phase


if TYPE_CHECKING:
    from xtuner.v1.rl.rollout.controller import RolloutControllerProxy


Failure = ma.Failure
TaskKey: TypeAlias = tuple[str, str]
AttemptTerminal: TypeAlias = ma.TerminalStatus | Literal["AgentTimeout"]


class SerializedResourceSpec(TypedDict, total=False):
    cpus: int | None
    memory_mb: int | None
    storage_mb: int | None


class ResourceSpec(BaseModel):
    """SandboxRunner 与 HarborRunner 共用的统一数值资源规格（由 Pydantic 原生校验正数）。"""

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


@dataclass(frozen=True)
class AttemptCtx:
    session_id: str
    output_dir: Path
    budgets: Budgets
    model: ma.ModelSettings
    rollout_ctl: RolloutControllerProxy

    @observed_phase("model/settle")
    async def finish_session(self) -> None:
        # 上下文只携带可序列化的 actor 句柄；不传捕获父端 self/HTTP client 的闭包。
        try:
            async with asyncio.timeout(self.budgets.request):
                await self.rollout_ctl.finish_agent_session.remote(self.session_id, self.budgets.request)
        except TimeoutError:
            raise RuntimeError(f"MODEL_UNSETTLED: session {self.session_id} settlement RPC timed out") from None


@dataclass(frozen=True)
class AttemptOutcome:
    score: float
    terminal: AttemptTerminal = "Submitted"
    observed_request_ids: list[str] | None = None  # None 表示使用服务端提交顺序（如 Harbor 直连）。


class AttemptRunner(ABC):
    """单次尝试执行器抽象基类：由 AttemptRunnerConfig.build() 在本地或 CPU Ray task 的事件循环内构造。"""

    @abstractmethod
    async def run(self, task: TaskInput, ctx: AttemptCtx) -> AttemptOutcome | Failure: ...


class AttemptRunnerConfig(ABC, BaseModel):
    """沿用 XTuner 惯例的 Config.build() 抽象基类：纯声明式 Pydantic 配置，支持 Ray 序列化与统一资源策略。"""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    default_resources: ResourceSpec | None = None  # 任务集默认资源（单样本未指定字段时回退使用）

    def resolve_task_resources(self, task_resources: ResourceSpec | None) -> ResourceSpec:
        return resolve_resources(task_resources, self.default_resources)

    @abstractmethod
    def build(self) -> AttemptRunner: ...


GatewayCluster: TypeAlias = Literal["pbox", "hbox", "dbox"]


@dataclass(frozen=True)
class ResourceHandle:
    name: str
    id: str
    url: str = ""
    token: str = field(default="", repr=False)


class SandboxConfig(BaseModel):
    """纯沙箱平台连接配置（不包含任务 CPU/内存配额），供各任务 RunnerConfig 共享复用。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    backend: Literal["opensandbox", "env_gateway"] = "opensandbox"
    command_mode: Literal["detached", "native"] = "detached"
    endpoint: str
    project: str
    credential_file: str
    cluster_name: GatewayCluster = "hbox"  # env_gateway 专用：pbox / hbox / dbox
    user: str = "autoolchain"  # env_gateway 专用：用户标识


OptsT = TypeVar("OptsT", bound=Mapping[str, object])


class RuntimeRef(TypedDict):
    """在 xt.cmd(...) 中显式声明运行期路径或服务地址，纯 JSON 可序列化，杜绝隐式魔法环境变量。"""

    ref: Literal["task_dir", "result_dir", "workspace", "public_dir", "service"]
    name: NotRequired[str]  # 仅 ref == "service" 时填写服务名


CmdArg: TypeAlias = str | RuntimeRef

TASK_DIR: RuntimeRef = {"ref": "task_dir"}
RESULT_DIR: RuntimeRef = {"ref": "result_dir"}
WORKSPACE: RuntimeRef = {"ref": "workspace"}
PUBLIC_DIR: RuntimeRef = {"ref": "public_dir"}


def service_url(name: str) -> RuntimeRef:
    """在 xt.cmd(...) 的 argv、cwd 或 env 中显式引用指定依赖服务的运行期 URL。"""
    if not name:
        raise ValueError("service_url() requires a non-empty service name")
    return {"ref": "service", "name": name}


class CommandSpec(TypedDict):
    argv: list[CmdArg]
    cwd: CmdArg
    bundle: str | None
    files: dict[str, str]
    env: dict[str, CmdArg]


def cmd(
    *argv: CmdArg,
    cwd: CmdArg = ".",
    bundle: str | None = None,
    files: Mapping[str, str] | None = None,
    env: Mapping[str, CmdArg] | None = None,
) -> CommandSpec:
    """构造可 JSON 序列化的命令描述：保留镜像自身环境，运行期动态值通过 RuntimeRef 显式声明。"""
    if not argv:
        raise ValueError("cmd() requires at least one argv element")
    return {
        "argv": list(argv),
        "cwd": cwd,
        "bundle": bundle,
        "files": dict(files or {}),
        "env": dict(env or {}),
    }


class DefaultMainInput(TypedDict):
    image: str
    workspace: str
    public_bundle: str | None
    setup: CommandSpec | None
    resources: NotRequired[SerializedResourceSpec | None]


class DefaultServiceInput(TypedDict):
    name: str
    image: str
    command: CommandSpec
    port: int
    ready: list[str]
    resources: NotRequired[SerializedResourceSpec | None]


class DefaultVerifierInput(TypedDict):
    command: CommandSpec
    outputs: list[str]  # 支持相对 result_dir 路径或容器绝对路径（如 /logs/verifier/reward.txt）


class DefaultTaskData(TypedDict, Generic[OptsT]):
    main: DefaultMainInput
    services: list[DefaultServiceInput]
    verifier: DefaultVerifierInput
    grade_options: OptsT


@dataclass(frozen=True)
class GradeEvidence:
    return_code: int
    files: dict[str, bytes]


@dataclass(frozen=True)
class AgentResult:
    report: ma.AgentReport
    artifacts: dict[str, str]  # 工作区相对路径 -> 宿主机快照文件路径


@dataclass(frozen=True)
class PreparedWorkspace:
    resource: ResourceHandle
    path: str


GradeDecoder: TypeAlias = Callable[[GradeEvidence, OptsT], float | Failure]
