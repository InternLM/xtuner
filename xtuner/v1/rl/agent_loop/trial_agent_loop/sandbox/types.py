"""Sandbox platform and command contracts; shared task resources live in
attempt."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Callable, Generic, Literal, Mapping, TypeAlias, TypeVar
from urllib.parse import urlsplit

import mini_agent as ma
from mini_agent import Failure
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt
from typing_extensions import NotRequired, TypedDict

from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import SerializedResourceSpec


GatewayCluster: TypeAlias = Literal["pbox", "hbox", "dbox"]


class WorkerCrashError(RuntimeError):
    """A confirmed worker crash for which the configured policy requires
    stopping."""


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
    platform: Literal["dbox", "hbox"] = "dbox"  # OpenSandbox API 的平台差异，不改变命令协议。
    runtime_class_name: Literal["runc", "sysbox-runc", "kata"] = "sysbox-runc"  # DBox 创建时的 RuntimeClass。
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


class ModelHostRef(TypedDict):
    ref: Literal["model_host"]


class NetworkPolicyInput(TypedDict):
    default_action: Literal["allow", "deny"]
    egress: list[str | ModelHostRef]


@dataclass(frozen=True)
class NetworkPolicy:
    default_action: Literal["allow", "deny"]
    egress: tuple[str, ...] = ()

    @classmethod
    def resolve(cls, raw: NetworkPolicyInput, model_url: str) -> NetworkPolicy:
        targets = []
        for item in raw["egress"]:
            if item == {"ref": "model_host"}:
                url = urlsplit(model_url)
                if url.scheme not in {"http", "https"} or not url.hostname:
                    raise ValueError("expected model HTTP(S) hostname")
                targets.append(url.hostname)
            elif isinstance(item, str) and item:
                targets.append(item)
            else:
                raise ValueError("unknown egress target")
        if raw["default_action"] not in {"allow", "deny"}:
            raise ValueError("invalid default_action")
        return cls(raw["default_action"], tuple(targets))

    def to_payload(self):
        return {
            "defaultAction": self.default_action,
            "egress": [{"action": "allow", "target": t} for t in self.egress],
        }


class SandboxResourceInput(TypedDict):
    image: str
    resources: NotRequired[SerializedResourceSpec | None]
    network_policy: NotRequired[NetworkPolicyInput]
    release: NotRequired[Literal["on_exit", "after_last_use"]]  # 缺省留给 attempt 根清理


class WorkspaceInput(TypedDict):
    workspace: str | None
    public_bundle: NotRequired[str | None]
    setup: NotRequired[CommandSpec | None]


class ServiceInput(TypedDict):
    name: str  # 服务名用于 service_url(name)
    sandbox: str  # 引用 sandboxes 的逻辑名，两种名字可不同
    port: int
    command: CommandSpec
    ready: list[str]


SampleTimeout: TypeAlias = Annotated[StrictFloat | StrictInt, Field(gt=0, allow_inf_nan=False)]


class AgentStageInput(TypedDict):
    sandbox: str
    outputs: NotRequired[dict[str, str]]  # 产物名 → 本箱工作区相对源路径
    timeout_sec: NotRequired[SampleTimeout]  # 样本级 Agent 预算；缺省回退全局 Budgets.agent


class VerifyStageInput(TypedDict):
    sandbox: str
    command: CommandSpec
    inputs: NotRequired[dict[str, str]]  # grader job 相对目的路径 → 已声明的产物名
    outputs: list[str]  # grader → 宿主，允许容器绝对结果路径
    timeout_sec: NotRequired[SampleTimeout]  # 样本级 verifier 预算；缺省回退全局 Budgets.verifier


class NamedSandboxTaskData(TypedDict, Generic[OptsT]):
    sandboxes: dict[str, SandboxResourceInput]  # 每个逻辑名在一个 SID 至多创建一个实例
    prepare: dict[str, WorkspaceInput]  # 键也是沙盒引用；该箱首次使用时准备一次
    services: list[ServiceInput]  # 声明顺序即启动顺序
    run_agent: AgentStageInput
    verify: VerifyStageInput
    grade_options: OptsT


@dataclass(frozen=True)
class GradeEvidence:
    return_code: int
    files: dict[str, bytes]
    input_sha256: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class AgentResult:
    report: ma.AgentReport
    artifacts: dict[str, str]  # 工作区相对路径 -> 宿主机快照文件路径


@dataclass(frozen=True)
class PreparedWorkspace:
    resource: ResourceHandle
    path: str


GradeDecoder: TypeAlias = Callable[[GradeEvidence, OptsT], float | Failure]
