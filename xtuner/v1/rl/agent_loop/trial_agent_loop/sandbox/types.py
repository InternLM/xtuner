"""Sandbox platform and command contracts; shared task resources live in attempt."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable, Generic, Literal, Mapping, NotRequired, TypeAlias, TypedDict, TypeVar

import mini_agent as ma
from mini_agent import Failure
from pydantic import BaseModel, ConfigDict

from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import SerializedResourceSpec


if TYPE_CHECKING:
    from .client import EnvGatewayClient, OpenSandboxClient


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
    platform: Literal["dbox", "hbox"] = "dbox"  # OpenSandbox API 的平台差异，不改变命令协议。
    command_mode: Literal["detached", "native"] = "detached"
    endpoint: str
    project: str
    credential_file: str
    cluster_name: GatewayCluster = "hbox"  # env_gateway 专用：pbox / hbox / dbox
    user: str = "autoolchain"  # env_gateway 专用：用户标识

    def build(self, session_id: str) -> OpenSandboxClient | EnvGatewayClient:
        from .client import make_sandbox_client

        return make_sandbox_client(self, session_id)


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
