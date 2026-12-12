"""Sandbox platform and command contracts; shared task resources live in
attempt."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Generic, Literal, Mapping, TypeAlias, TypeVar, cast
from urllib.parse import urlsplit

import mini_agent as ma
from mini_agent import Failure
from mini_agent.protocol import DEFAULT_MAX_REQUEST_BODY_BYTES
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, field_validator
from typing_extensions import NotRequired, TypedDict

from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import ResourceSpec, SerializedResourceSpec


GatewayCluster: TypeAlias = Literal["pbox", "hbox", "dbox"]
RuntimeClassName: TypeAlias = Literal["runc", "sysbox-runc", "kata"]
DindMountStrategy: TypeAlias = Literal["bind", "stage_local"]
KATA_DEFAULT_MEMORY_OVERHEAD_MB: int = 1536


def apply_runtime_memory_overhead(
    resources: ResourceSpec,
    *,
    runtime_class: RuntimeClassName,
    kata_memory_overhead_mb: int = KATA_DEFAULT_MEMORY_OVERHEAD_MB,
) -> ResourceSpec:
    """Kata VM 固定内存底噪的唯一补偿入口：单盒、分箱与 DinD 一视同仁。"""
    if runtime_class != "kata" or kata_memory_overhead_mb <= 0 or resources.memory_mb is None:
        return resources
    return ResourceSpec(
        cpus=resources.cpus,
        memory_mb=resources.memory_mb + kata_memory_overhead_mb,
        storage_mb=resources.storage_mb,
    )


class WorkerCrashError(RuntimeError):
    """A confirmed worker crash for which the configured policy requires
    stopping."""


@dataclass(frozen=True)
class ComposeTarget:
    project_name: str
    project_dir: str
    compose_files: tuple[str, ...]
    service: str
    container_id: str = ""
    env_file: str = ""


@dataclass(frozen=True)
class ResourceHandle:
    name: str
    id: str
    url: str = ""
    token: str = field(default="", repr=False)
    compose: ComposeTarget | None = None


class SandboxVolume(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    mount_path: str
    sub_path: str | None = None
    host_path: str = "@project"
    read_only: bool = True
    propagate_to_compose: bool = True

    def to_payload(self) -> dict[str, Any]:
        item: dict[str, Any] = {
            "host": {"path": self.host_path},
            "mountPath": self.mount_path,
            "readOnly": self.read_only,
        }
        if self.sub_path is not None:
            item["subPath"] = self.sub_path
        return item


_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class PackageMirrorSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    script_path: str | None = Field(default=None, min_length=1)
    argv: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)
    # 镜像源环境变量只作在线沙箱的低优先级缺省值：镜像内置环境与任务显式 env 始终优先。
    extra_env: dict[str, str] = Field(default_factory=dict)
    # False 保持严格语义（PKG_MIRROR_FAILED 终止本样本）；配方可显式选择尽力而为。
    best_effort: bool = False
    timeout_sec: float = Field(default=30.0, gt=0, allow_inf_nan=False)
    skip_when_offline: bool = True

    @field_validator("extra_env")
    @classmethod
    def _validate_env_names(cls, value: dict[str, str]) -> dict[str, str]:
        # 缺省值会拼进 POSIX shell 条件，非法变量名必须在下发前拒绝。
        invalid = next((key for key in value if not _ENV_NAME.fullmatch(key)), None)
        if invalid is not None:
            raise ValueError(f"invalid environment variable name: {invalid!r}")
        return value


class SandboxRuntimeConfig(BaseModel):
    """统一沙盒运行时配置（取代旧 SandboxConfig），集中承载全部 SandboxRuntime 专属参数。"""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    backend: Literal["opensandbox", "env_gateway"] = "opensandbox"
    platform: Literal["dbox", "hbox"] = "dbox"
    runtime_class_name: RuntimeClassName = "sysbox-runc"
    command_mode: Literal["detached", "native"] = "detached"
    endpoint: str
    project: str
    credential_file: str
    cluster_name: GatewayCluster = "hbox"
    user: str = "autoolchain"

    kata_memory_overhead_mb: int = Field(default=KATA_DEFAULT_MEMORY_OVERHEAD_MB, ge=0)
    dind_mount_strategy: DindMountStrategy = "bind"
    volumes: tuple[SandboxVolume, ...] = ()
    pkg_mirror: PackageMirrorSpec | None = None
    private_registries: tuple[str, ...] = ()
    registry_credential_file: str | None = None

    harness: ma.HarnessSpec
    max_turns: int | None = 300
    tool_user: str | None = None
    tool_env: dict[str, str] | None = None
    tool_env_command: tuple[str, ...] = ("env", "-0")
    bridge_max_body_bytes: int = Field(default=DEFAULT_MAX_REQUEST_BODY_BYTES, gt=0, strict=True)
    fail_fast_on_worker_crash: bool = False
    require_clean_exit: bool = False
    # True 保持既有隔离语义（Verifier 前收干净子树）；常驻服务题显式设 False 保留守护进程。
    reap_descendants: bool = True

    def resolved_tool_env(self) -> dict[str, str]:
        if self.tool_env is not None:
            return dict(self.tool_env)
        if self.tool_user is not None:
            return {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": f"/home/{self.tool_user}", "LANG": "C.UTF-8"}
        return {}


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


NetworkAction: TypeAlias = Literal["allow", "deny"]


class NetworkRuleInput(TypedDict):
    action: NetworkAction
    target: str | ModelHostRef


class NetworkPolicyInput(TypedDict):
    default_action: Literal["allow", "deny"]
    # 兼容三种写法：裸 host、`{ref: model_host}` 与结构化 `{action, target}`。
    egress: list[str | ModelHostRef | NetworkRuleInput]


@dataclass(frozen=True)
class NetworkRule:
    action: NetworkAction
    target: str


def _resolve_egress_rule(item: object, model_url: str) -> NetworkRule:
    """归一化裸 host、model_host 引用与结构化 action/target 规则。"""
    action: object = "allow"
    target: object = item
    if isinstance(item, dict) and "action" in item:
        # 结构化规则只允许 action/target 两键；多余字段说明调用方拼错，直接拒绝。
        if set(item) != {"action", "target"}:
            raise ValueError("invalid egress rule")
        action, target = item.get("action"), item.get("target")
    if target == {"ref": "model_host"}:
        url = urlsplit(model_url)
        if url.scheme not in {"http", "https"} or not url.hostname:
            raise ValueError("expected model HTTP(S) hostname")
        target = url.hostname
    if action not in {"allow", "deny"}:
        raise ValueError("invalid egress action")
    if not isinstance(target, str) or not target:
        raise ValueError("unknown egress target")
    return NetworkRule(cast(NetworkAction, action), target)


@dataclass(frozen=True)
class NetworkPolicy:
    default_action: Literal["allow", "deny"]
    egress: tuple[NetworkRule, ...] = ()

    @classmethod
    def resolve(cls, raw: NetworkPolicyInput, model_url: str) -> NetworkPolicy:
        if raw["default_action"] not in {"allow", "deny"}:
            raise ValueError("invalid default_action")
        return cls(raw["default_action"], tuple(_resolve_egress_rule(item, model_url) for item in raw["egress"]))

    def to_payload(self):
        # deny 规则先于 allow 下发：平台按顺序匹配，先放行会让被封锁域名重新可达。
        deny = [rule for rule in self.egress if rule.action == "deny"]
        allow = [rule for rule in self.egress if rule.action == "allow"]
        return {
            "defaultAction": self.default_action,
            "egress": [{"action": rule.action, "target": rule.target} for rule in (*deny, *allow)],
        }


class SandboxVolumeInput(TypedDict):
    mount_path: str
    sub_path: NotRequired[str | None]
    host_path: NotRequired[str]
    read_only: NotRequired[bool]
    propagate_to_compose: NotRequired[bool]


class ComposeSpecInput(TypedDict):
    bundle: str  # 原样打包的 environment.tar.gz 或独立 verifier tests_compose.tar.gz
    files: list[str]  # docker compose -f 相对路径（原 YAML + 可选补丁）
    main_service: NotRequired[str]
    env: NotRequired[dict[str, str]]
    healthcheck: NotRequired[str | None]
    allow_build: NotRequired[bool]
    up_timeout_sec: NotRequired[float]


class ArtifactTransfer(TypedDict):
    source: str
    dest: NotRequired[str]
    kind: NotRequired[Literal["file", "dir"]]
    service: NotRequired[str]


class SandboxResourceInput(TypedDict):
    image: str
    resources: NotRequired[SerializedResourceSpec | None]
    network_policy: NotRequired[NetworkPolicyInput]
    post_start_network_policy: NotRequired[NetworkPolicyInput]
    runtime_class_name: NotRequired[RuntimeClassName]
    volumes: NotRequired[list[SandboxVolumeInput]]
    compose: NotRequired[ComposeSpecInput]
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
    artifacts: NotRequired[list[ArtifactTransfer]]  # 目录级 tar 快照（独立 Verifier 双栈）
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
