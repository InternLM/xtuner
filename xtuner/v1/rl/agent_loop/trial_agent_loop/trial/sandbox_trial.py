"""A linear sandbox Trial: services, workspace, Agent, then private grading."""

from __future__ import annotations

import hashlib
import json
import logging
from functools import partial
from pathlib import Path
from typing import Annotated, Generic, Literal, Mapping

import mini_agent as ma
from mini_agent import Failure
from mini_agent.protocol import DEFAULT_MAX_REQUEST_BODY_BYTES
from pydantic import BaseModel, ConfigDict, Field

from xtuner.v1.rl.agent_loop.trial_agent_loop.admission import AdaptiveConcurrencyGate
from xtuner.v1.rl.agent_loop.trial_agent_loop.error_handling import record_production_exception
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import read_project_quota
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import SandboxRuntime, validate_file_bindings
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    AgentStageInput,
    CommandSpec,
    GradeDecoder,
    NetworkPolicy,
    OptsT,
    PreparedWorkspace,
    ResourceHandle,
    SandboxConfig,
    SandboxResourceInput,
    ServiceInput,
    VerifyStageInput,
    WorkerCrashError,
    WorkspaceInput,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    ResourceSpec,
    TaskInput,
    Trial,
    TrialConfig,
    TrialContext,
    TrialResult,
)
from xtuner.v1.rl.observability import observe_phase
from xtuner.v1.rl.observability.sandbox_http import observe_sandbox_http


logger = logging.getLogger(__name__)
PositiveBytes = Annotated[int, Field(strict=True, gt=0)]
# One Attempt's admission price: (CPU, GiB, boxes) or a passive gate.
AdmissionUnitCost = (
    tuple[
        Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)],
        Annotated[float, Field(gt=0, allow_inf_nan=False, strict=True)],
        Annotated[int, Field(gt=0, strict=True)],
    ]
    | Literal["passive"]
)


class SandboxTrialConfig(TrialConfig, Generic[OptsT]):
    """通用沙箱执行器配置（留在 xtuner）；mini_crg 中常规任务只需继承并预置 decode_grade 与
    default_resources。"""

    sandbox: SandboxConfig
    harness: ma.HarnessSpec
    decode_grade: GradeDecoder[OptsT] | None = None  # 走默认 run_task 时必填；子类覆写 run_task 时可省略
    max_turns: int | None = 300
    bridge_max_body_bytes: PositiveBytes = DEFAULT_MAX_REQUEST_BODY_BYTES
    tool_user: str | None = None  # None=免降权直接运行（默认）；安全任务可显式设为 "agent-tools"
    tool_env: dict[str, str] | None = None
    # Capture in the image before any SDK/control variables are injected.
    tool_env_command: tuple[str, ...] = ("env", "-0")
    # Compatibility with experiment configs predating TrialAgentLoopConfig.fail_fast.
    fail_fast_on_worker_crash: bool = False
    require_clean_exit: bool = False
    # 单次 Attempt 的准入资源标价 (CPU, GiB, boxes)。可填资源峰值，也可填异构
    # 数据集的预估均值；None 保留原固定并发。
    admission_unit_cost: AdmissionUnitCost | None = None
    quota_tenant: str | None = Field(default=None, min_length=1)

    def build_admission_gate(self, max_samples: int) -> AdaptiveConcurrencyGate | None:
        unit_cost = self.admission_unit_cost
        if unit_cost is None:
            return None
        can_probe = self.sandbox.backend == "opensandbox" and (
            self.sandbox.platform == "dbox" or self.quota_tenant is not None
        )
        cost = unit_cost if can_probe and unit_cost != "passive" else None
        return AdaptiveConcurrencyGate(
            max_samples,
            cost=cost,
            probe=partial(read_project_quota, self.sandbox, self.quota_tenant) if cost is not None else None,
            context={
                "backend": self.sandbox.backend,
                "platform": self.sandbox.platform,
                "project": self.sandbox.project,
            },
        )

    def build(self, ctx: TrialContext) -> SandboxTrial[OptsT]:
        return SandboxTrial(self, ctx)


class SandboxTrial(Trial, Generic[OptsT]):
    """通用内置沙箱执行器：run 管生命周期壳子，run_task 实现默认线性流程（复杂任务在子类覆写 run_task）。"""

    cfg: SandboxTrialConfig[OptsT]

    def __init__(self, cfg: SandboxTrialConfig[OptsT], ctx: TrialContext) -> None:
        super().__init__(cfg, ctx)
        if type(self).run_task is SandboxTrial.run_task and cfg.decode_grade is None:
            raise ValueError("Default SandboxTrial.run_task requires decode_grade")
        self._decode_grade: GradeDecoder[OptsT] | None = cfg.decode_grade
        if cfg.tool_env is not None:
            self.tool_env: dict[str, str] = dict(cfg.tool_env)
        elif cfg.tool_user is not None:
            self.tool_env = {
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "HOME": f"/home/{cfg.tool_user}",
                "LANG": "C.UTF-8",
            }
        else:
            self.tool_env = {}

    @observe_phase("trial/run", failure=Failure)
    @observe_sandbox_http
    async def run(self) -> TrialResult | Failure:
        ctx = self.ctx
        attempt_resources: ResourceSpec = self.cfg.resolve_task_resources(ctx.task.resources)
        sandbox_runtime = SandboxRuntime(
            ctx=ctx,
            sandbox_cfg=self.cfg.sandbox,
            default_resources=attempt_resources,
            harness=self.cfg.harness,
            max_turns=self.cfg.max_turns,
            tool_user=self.cfg.tool_user,
            tool_env=self.tool_env,
            tool_env_command=self.cfg.tool_env_command,
            fail_fast_on_worker_crash=self.cfg.fail_fast_on_worker_crash,
            require_clean_exit=self.cfg.require_clean_exit,
            bridge_max_body_bytes=self.cfg.bridge_max_body_bytes,
        )
        async with sandbox_runtime:
            try:
                outcome = await self.run_task(ctx.task, sandbox_runtime)
            except Exception as exc:
                record_production_exception(
                    exc,
                    phase="trial/run",
                    ctx=ctx,
                    command_ids=sandbox_runtime.command_ids,
                    request_ids=sandbox_runtime.observed_request_ids,
                    isolation={"sandbox_cleanup": "pending", "parent_model_settlement": "required"},
                )
                if ctx.fail_fast or isinstance(exc, WorkerCrashError):
                    raise
                outcome = Failure("TRIAL_EXECUTION_EXCEPTION", "trial", str(exc))
        if sandbox_runtime.cleanup_failure is not None:
            logger.warning("Sandbox cleanup failed sid=%s original_outcome=%s", ctx.session_id, outcome)
            return sandbox_runtime.cleanup_failure
        return outcome

    async def _use(self, name, rt):
        # 同名资源沿用首次创建和准备回执，因此不重发 POST 或 setup。
        if name not in self._opened:
            box = self._spec.sandboxes[name]
            handle = await rt.acquire(
                name,
                image=box["image"],
                ports=tuple(s["port"] for s in self._spec.services if s["sandbox"] == name),
                resources=ResourceSpec(**box["resources"]) if box.get("resources") is not None else None,
                network_policy=box.get("network_policy"),
            )
            if isinstance(handle, Failure):
                return handle
            ws = None
            if name in self._spec.prepare:
                prep = self._spec.prepare[name]
                ws = await rt.prepare(
                    handle,
                    workspace=prep["workspace"],
                    setup=prep.get("setup"),
                    public_bundle=prep.get("public_bundle"),
                    services=self._services,
                )
                if isinstance(ws, Failure):
                    return ws
            self._opened[name] = (handle, ws)
        return self._opened[name]

    async def run_task(self, task: TaskInput, sandbox_runtime: SandboxRuntime) -> TrialResult | Failure:
        if self._decode_grade is None:
            raise ValueError("Default SandboxTrial.run_task requires decode_grade")
        rt = sandbox_runtime
        spec = self._spec = TaskSpec.model_validate(task.data)
        spec.validate_references(self.cfg.sandbox.backend, self.ctx.model.url)
        spec.write_bindings(self.ctx.output_dir, mode="online", required=self.cfg.require_clean_exit)
        self._opened: dict[str, tuple[ResourceHandle, PreparedWorkspace | None]] = {}
        self._services: dict[str, str] = {}
        services = self._services

        for svc in spec.services:
            bound = await self._use(svc["sandbox"], rt)
            if isinstance(bound, Failure):
                return bound
            handle, ws = bound
            url = await rt.start_service(
                handle,
                command=svc["command"],
                port=svc["port"],
                ready=svc["ready"],
                services=services,
                **({"workspace": ws.path} if ws is not None else {}),
            )
            if isinstance(url, Failure):
                return url
            services[svc["name"]] = url

        agent_stage, verify_stage = spec.run_agent, spec.verify
        agent_name, verify_name = agent_stage["sandbox"], verify_stage["sandbox"]
        bound = await self._use(agent_name, rt)
        if isinstance(bound, Failure):
            return bound
        _, ws = bound
        outputs = agent_stage.get("outputs", {})
        paths = tuple(dict.fromkeys(outputs.values()))
        agent = await rt.run_agent(ws, task.instruction, **({"outputs": paths} if paths else {}))
        if isinstance(agent, Failure):
            return agent
        inputs = bind_agent_inputs(self.ctx.output_dir, outputs, agent.artifacts, verify_stage.get("inputs", {}))
        if isinstance(inputs, Failure):
            return inputs
        # 已核验候选原始 bytes；独立 solver 再取得删除回执后，才允许创建 grader。
        if (
            agent_name != verify_name
            and all(s["sandbox"] != agent_name for s in spec.services)
            and spec.sandboxes[agent_name].get("release") == "after_last_use"
        ):
            failure = await rt.release(agent_name)
            if failure is not None:
                return failure

        bound = await self._use(verify_name, rt)
        if isinstance(bound, Failure):
            return bound
        handle, ws = bound
        evidence = await rt.verify(
            handle,
            command=verify_stage["command"],
            outputs=verify_stage["outputs"],
            workspace=ws.path if ws else None,
            services=services,
            **({"inputs": inputs} if inputs else {}),
        )
        if isinstance(evidence, Failure):
            return evidence
        # 已取得验分回执；所需释放全部确认后才允许 decoder 出分。
        for name in reversed(self._opened):
            if spec.sandboxes[name].get("release") == "after_last_use":
                failure = await rt.release(name)
                if failure is not None:
                    return failure
        score = self._decode_grade(evidence, spec.grade_options)
        if isinstance(score, Failure):
            return score
        return TrialResult(
            score=score, terminal=agent.report.terminal, observed_request_ids=agent.report.observed_request_ids
        )


class TaskSpec(BaseModel, Generic[OptsT]):
    """One named task declaration; validation never creates or prepares a
    sandbox."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)
    sandboxes: dict[str, SandboxResourceInput]
    prepare: dict[str, WorkspaceInput]
    services: list[ServiceInput]
    run_agent: AgentStageInput
    verify: VerifyStageInput
    grade_options: OptsT

    def validate_references(self, backend: str, model_url: str) -> None:
        boxes, prep = self.sandboxes, self.prepare
        agent_box, grade_box = self.run_agent["sandbox"], self.verify["sandbox"]
        uses = [svc["sandbox"] for svc in self.services] + [agent_box, grade_box]
        if any(not name for name in boxes) or not set(uses).issubset(boxes) or not set(prep).issubset(boxes):
            raise ValueError("unknown sandbox reference")
        if agent_box not in prep or any(
            (x["workspace"] is not None and not x["workspace"])
            or (x.get("setup") is None and x.get("public_bundle") is not None)
            for x in prep.values()
        ):
            raise ValueError("invalid or missing workspace preparation")
        ports: dict[str, set[int]] = {name: set() for name in boxes}
        service_names: set[str] = set()
        for svc in self.services:
            name, box, port = svc["name"], svc["sandbox"], svc["port"]
            if not name or name in service_names or not 0 < port <= 65535 or not svc["ready"]:
                raise ValueError(f"invalid service: {name}")
            if port in ports[box]:
                raise ValueError(f"multiple listeners on {box}:{port}")
            service_names.add(name)
            ports[box].add(port)
        for name, resource in boxes.items():
            if not resource["image"]:
                raise ValueError(f"missing image: {name}")
            resources = resource.get("resources")
            if resources is not None:
                ResourceSpec(**resources)
            if "network_policy" in resource:
                if backend != "opensandbox":
                    raise ValueError("create-time network policy requires OpenSandbox")
                NetworkPolicy.resolve(resource["network_policy"], model_url)

        # Check command references in the same fixed order as execution. A workspace is prepared once.
        ready, prepared = set(), set()
        stages: list[tuple[str, CommandSpec | None, str | None]] = [
            (s["sandbox"], s["command"], s["name"]) for s in self.services
        ]
        stages.extend([(agent_box, None, None), (grade_box, self.verify["command"], None)])
        for box, command, service in stages:
            ws = prep.get(box)
            setup = ws.get("setup") if ws is not None else None
            checks: list[tuple[CommandSpec, bool]] = []
            if box not in prepared and ws is not None and setup is not None:
                checks.append((setup, ws.get("public_bundle") is not None))
            prepared.add(box)
            if command is not None:
                checks.append((command, False))
            for cmd_spec, has_public in checks:
                if not cmd_spec["argv"]:
                    raise ValueError(f"expected command argv in {box}")
                for ref in [*cmd_spec["argv"], cmd_spec["cwd"], *cmd_spec["env"].values()]:
                    if isinstance(ref, str):
                        continue
                    kind = ref["ref"]
                    if (
                        kind in {"task_dir", "result_dir"}
                        or (kind == "workspace" and ws is not None)
                        or (kind == "public_dir" and has_public)
                        or (kind == "service" and ref.get("name") in ready)
                    ):
                        continue
                    raise ValueError(f"unavailable command reference in {box}: {ref}")
            if service is not None:
                ready.add(service)
        outputs, inputs = self.run_agent.get("outputs", {}), self.verify.get("inputs", {})
        if any(not name for name in outputs) or not set(inputs.values()).issubset(outputs):
            raise ValueError("unknown Agent output name")
        if any(not path for path in self.verify["outputs"]):
            raise ValueError("empty verifier output path")
        validate_file_bindings(outputs.values(), inputs.keys(), self.verify["command"])

    def write_bindings(self, root: Path, *, mode: Literal["online", "snapshot"], required: bool) -> None:
        stages = {
            "run_agent": self.run_agent["sandbox"],
            "verify": self.verify["sandbox"],
            "services": {s["name"]: s["sandbox"] for s in self.services},
        }
        try:
            (root / "sandbox_bindings.json").write_text(json.dumps({"mode": mode, "stages": stages}))
        except OSError:
            if required:
                raise
            logger.warning("Failed to write sandbox bindings in %s", root, exc_info=True)


def bind_agent_inputs(
    root: Path, outputs: dict[str, str], artifacts: Mapping[str, str], inputs: dict[str, str]
) -> dict[str, bytes] | Failure:
    # 唯一生产者是本次 run_agent；支持改名、一源多目标和保留未消费的输出用于审计。
    if not inputs:
        return {}
    try:
        original = json.loads((root / "snapshot_sha256.json").read_bytes())
        by_source = {}
        for alias in inputs.values():
            src = outputs[alias]
            if src in by_source:
                continue
            path = root / "snapshot" / src
            if Path(artifacts[src]) != path:
                return Failure("SNAPSHOT_INVALID", "snapshot", src)
            blob = path.read_bytes()
            if hashlib.sha256(blob).hexdigest() != original[src]:
                return Failure("SNAPSHOT_MISMATCH", "snapshot", src)
            by_source[src] = blob
        return {dst: by_source[outputs[alias]] for dst, alias in inputs.items()}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return Failure("SNAPSHOT_INVALID", "snapshot", str(exc))
