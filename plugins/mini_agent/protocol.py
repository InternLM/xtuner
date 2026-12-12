"""Standard-library-only contracts shared by the training host and sandbox."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Literal, TypeAlias, TypedDict


JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject: TypeAlias = dict[str, JsonValue]
ProtocolName: TypeAlias = Literal["chat", "anthropic", "responses"]
TerminalStatus: TypeAlias = Literal["Complete", "MaxTurns", "MaxOutputTokens", "ContextLimit", "FormatError"]
DEFAULT_MAX_REQUEST_BODY_BYTES = 64 * 1024**2


def allowed_w3c_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Copy trace context and XTuner's call-path baggage across the worker
    wire."""
    carrier = {}
    for name, value in headers.items():
        name = name.lower()
        if name not in {"traceparent", "tracestate", "baggage"}:
            continue
        if not isinstance(value, str) or not (value.isascii() and value.isprintable()):
            continue
        if name == "baggage":
            value = next(
                (
                    member.split(";", 1)[0]
                    for member in map(str.strip, value.split(","))
                    if member.startswith("xtuner.span_name_path=")
                ),
                "",
            )
        if value:
            carrier[name] = value
    return carrier if "traceparent" in carrier else {}


@dataclass(frozen=True)
class Failure:
    code: str
    phase: str
    detail: str


@dataclass(frozen=True)
class SequenceLimits:
    context: int
    pack: int
    max_output: int

    def __post_init__(self) -> None:
        if min(self.context, self.pack, self.max_output) <= 0:
            raise ValueError("Sequence limits must be positive")


class SamplingParams(TypedDict, total=False):
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    sampling_seed: int | None
    stops: list[str]
    min_tokens: int


@dataclass(frozen=True)
class ModelSettings:
    url: str
    session_id: str
    name: str
    sampling: SamplingParams
    sequence_limits: SequenceLimits
    template: dict[str, JsonScalar] = field(default_factory=dict)
    api_key_file: str | None = None


@dataclass(frozen=True)
class HarnessLimits:
    agent_seconds: float
    request_seconds: float
    command_seconds: float | None = None
    max_turns: int | None = None
    # 模型请求之间的静默上限（秒）；None 或 <=0 关闭看门狗。旧 JSON 缺省时沿用 900s。
    idle_seconds: float | None = 900.0


InstallStage: TypeAlias = Literal["before_agent", "before_prepare"]


@dataclass(frozen=True)
class MountInstall:
    """DBox read-only/custom volume; only the agent box attaches it."""

    mount_path: str
    source: str = "@project"
    sub_path: str | None = None
    read_only: bool = True
    check_path: str | None = None
    propagate_to_compose: bool = True


@dataclass(frozen=True)
class ArchiveInstall:
    """Upload a host tar/tar.gz and unpack it into the target main
    container."""

    source: str
    dest: str
    world_readable: bool = True


@dataclass(frozen=True)
class FileInstall:
    """Upload one host file into the target main container."""

    source: str
    dest: str
    mode: int = 0o644


@dataclass(frozen=True)
class CommandInstall:
    """Probe/install a runtime dependency inside the target main container."""

    argv: tuple[str, ...] = ()
    cwd: str = "/tmp"
    env: dict[str, str] = field(default_factory=dict)
    files: dict[str, str] = field(default_factory=dict)
    timeout_sec: float = 300.0
    check_argv: tuple[str, ...] | None = None
    requires_network: bool = False


InstallStep: TypeAlias = MountInstall | ArchiveInstall | FileInstall | CommandInstall


@dataclass(frozen=True)
class HarnessSpec:
    # Built-in alias, or installed "package.module:ConfigClass" whose build()
    # creates a HarnessAdapter. Module-only paths export a class named HarnessConfig.
    module: str
    python: str = "/opt/mini-agent-runtime/bin/python3.11"
    options: dict[str, JsonScalar] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    install: tuple[InstallStep, ...] = ()
    install_stage: InstallStage = "before_agent"


@dataclass(frozen=True)
class WorkerRequest:
    workspace: str
    instruction: str
    harness: HarnessSpec
    model: ModelSettings
    limits: HarnessLimits
    tool_user: str | None = None
    # Complete task environment captured before control/SDK variables are injected.
    tool_env: dict[str, str] = field(default_factory=dict)
    trace_carrier: dict[str, str] = field(default_factory=dict)
    max_request_body_bytes: int = DEFAULT_MAX_REQUEST_BODY_BYTES
    # True 保持既有隔离语义（Verifier 前收干净子树）；常驻服务题显式关闭以保留守护进程。
    reap_descendants: bool = True

    def __post_init__(self) -> None:
        if type(self.max_request_body_bytes) is not int or self.max_request_body_bytes <= 0:
            raise ValueError("max_request_body_bytes must be a positive integer")
        # 非 bool 的真值/字符串会静默反转保留语义，必须在 wire 入口快速失败。
        if type(self.reap_descendants) is not bool:
            raise ValueError("reap_descendants must be a boolean")

    @classmethod
    def from_json(cls, raw_text: str) -> WorkerRequest:
        raw = json.loads(raw_text)
        model = dict(raw["model"])
        model["sequence_limits"] = SequenceLimits(**model["sequence_limits"])
        carrier = raw.get("trace_carrier")
        # install/install_stage 只由宿主 Runtime 消费；worker 不重建安装步骤。
        harness = {key: value for key, value in raw["harness"].items() if key not in {"install", "install_stage"}}
        return cls(
            workspace=raw["workspace"],
            instruction=raw["instruction"],
            harness=HarnessSpec(**harness),
            model=ModelSettings(**model),
            limits=HarnessLimits(**raw["limits"]),
            tool_user=raw.get("tool_user"),
            tool_env=raw.get("tool_env", {}),
            trace_carrier=allowed_w3c_headers(carrier) if isinstance(carrier, dict) else {},
            max_request_body_bytes=raw.get("max_request_body_bytes", DEFAULT_MAX_REQUEST_BODY_BYTES),
            reap_descendants=raw.get("reap_descendants", True),
        )


@dataclass(frozen=True)
class AgentReport:
    terminal: TerminalStatus
    submission: str | None
    observed_request_ids: list[str]


def resolve_max_tokens(model: ModelSettings) -> int:
    return min(model.sampling.get("max_tokens", model.sequence_limits.max_output), model.sequence_limits.max_output)


def encode_worker_result(result: AgentReport | Failure) -> bytes:
    key = "report" if isinstance(result, AgentReport) else "failure"
    return json.dumps({"ok": isinstance(result, AgentReport), key: asdict(result)}).encode()


def decode_worker_result(payload: bytes) -> AgentReport | Failure:
    return decode_worker_envelope(payload).result


@dataclass(frozen=True)
class WorkerEnvelope:
    result: AgentReport | Failure
    observation: JsonObject | None = None


def decode_worker_envelope(payload: bytes) -> WorkerEnvelope:
    """Validate the subprocess boundary once; diagnostics remain optional."""
    try:
        raw = json.loads(payload)
        if not isinstance(raw, dict) or type(raw.get("ok")) is not bool:
            raise ValueError("worker envelope requires boolean ok")
        data = raw["report" if raw["ok"] else "failure"]
        if not isinstance(data, dict):
            raise ValueError("worker report/failure must be an object")
        if raw["ok"]:
            if data.get("terminal") not in ("Complete", "MaxTurns", "MaxOutputTokens", "ContextLimit", "FormatError"):
                raise ValueError("invalid worker terminal")
            if data.get("submission") is not None and not isinstance(data["submission"], str):
                raise ValueError("submission must be a string or null")
            ids = data.get("observed_request_ids")
            if not isinstance(ids, list) or any(not isinstance(rid, str) or not rid for rid in ids):
                raise ValueError("observed_request_ids must be a list of nonempty strings")
            result: AgentReport | Failure = AgentReport(**data)
        else:
            if any(not isinstance(data.get(key), str) for key in ("code", "phase", "detail")):
                raise ValueError("failure fields must be strings")
            result = Failure(**data)
        metadata = raw.get("observation")
        return WorkerEnvelope(result, metadata if isinstance(metadata, dict) else None)
    except (ValueError, KeyError, TypeError) as exc:
        return WorkerEnvelope(Failure("RESULT_INCOMPLETE", "worker", str(exc)))
