"""A linear sandbox Trial: services, workspace, Agent, then private grading."""

from __future__ import annotations

import hashlib
import json
import logging
from functools import partial
from pathlib import Path
from typing import Annotated, Generic, Literal, Mapping

from mini_agent import Failure
from pydantic import BaseModel, ConfigDict, Field

from xtuner.v1.rl.agent_loop.trial_agent_loop.admission import AdaptiveConcurrencyGate
from xtuner.v1.rl.agent_loop.trial_agent_loop.error_handling import record_production_exception
from xtuner.v1.rl.agent_loop.trial_agent_loop.retry import SettledFailure
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import read_project_quota
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.runtime import (
    AgentTimeoutResult,
    SandboxRuntime,
    validate_file_bindings,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    AgentResult,
    AgentStageInput,
    ArtifactTransfer,
    CommandSpec,
    GradeDecoder,
    GradeEvidence,
    NetworkPolicy,
    OptsT,
    PreparedWorkspace,
    ResourceHandle,
    SandboxResourceInput,
    SandboxRuntimeConfig,
    SandboxVolume,
    ServiceInput,
    VerifyStageInput,
    WorkerCrashError,
    WorkspaceInput,
    normalize_artifact_path,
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

    runtime: SandboxRuntimeConfig
    verify_on_agent_timeout: bool = False
    decode_grade: GradeDecoder[OptsT] | None = None  # 走默认 run_task 时必填；子类覆写 run_task 时可省略
    # 单次 Attempt 的准入资源标价 (CPU, GiB, boxes)。可填资源峰值，也可填异构
    # 数据集的预估均值；None 保留原固定并发。
    admission_unit_cost: AdmissionUnitCost | None = None
    quota_tenant: str | None = Field(default=None, min_length=1)

    def build_admission_gate(self, max_samples: int) -> AdaptiveConcurrencyGate | None:
        unit_cost = self.admission_unit_cost
        if unit_cost is None:
            return None
        can_probe = self.runtime.backend == "opensandbox" and (
            self.runtime.platform == "dbox" or self.quota_tenant is not None
        )
        cost = unit_cost if can_probe and unit_cost != "passive" else None
        if cost is not None and self.runtime.runtime_class_name == "kata" and self.runtime.kata_memory_overhead_mb > 0:
            cost = (cost[0], cost[1] + cost[2] * self.runtime.kata_memory_overhead_mb / 1024.0, cost[2])
        return AdaptiveConcurrencyGate(
            max_samples,
            cost=cost,
            probe=partial(read_project_quota, self.runtime, self.quota_tenant) if cost is not None else None,
            context={
                "backend": self.runtime.backend,
                "platform": self.runtime.platform,
                "project": self.runtime.project,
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

    @observe_phase("trial/run", failure=Failure)
    @observe_sandbox_http
    async def run(self) -> TrialResult | Failure:
        ctx = self.ctx
        attempt_resources: ResourceSpec = self.cfg.resolve_task_resources(ctx.task.resources)
        sandbox_runtime = SandboxRuntime(self.cfg.runtime, ctx, attempt_resources)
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
        if ctx.capture_retry_facts and isinstance(outcome, Failure) and sandbox_runtime.retry_safe:
            # 只有 grader 指定的文件缺失才有资格重跑，worker 缺报告不能混入。
            return SettledFailure(outcome.code, outcome.phase, outcome.detail, getattr(self, "_missing_grade", None))
        return outcome

    async def run_task(self, task: TaskInput, sandbox_runtime: SandboxRuntime) -> TrialResult | Failure:
        if self._decode_grade is None:
            raise ValueError("Default SandboxTrial.run_task requires decode_grade")
        rt = sandbox_runtime
        spec = self._prepare_spec(task)
        if isinstance(err := await self._start_services(spec, rt), Failure):
            return err
        agent_stage = await self._run_agent_stage(task, spec, rt)
        if isinstance(agent_stage, Failure):
            return agent_stage
        agent, inputs, captured = agent_stage
        timeout = agent.failure if isinstance(agent, AgentTimeoutResult) else None
        evidence = await self._run_verify_stage(spec, rt, inputs, captured, timeout)
        if isinstance(evidence, Failure):
            return evidence
        score = self._decode_grade(evidence, spec.grade_options)
        if isinstance(score, Failure):
            return timeout if timeout is not None and score.code == "VERIFIER_INCOMPLETE" else score
        if isinstance(agent, AgentTimeoutResult):
            # 超时回执没有请求列表，按服务端已提交顺序导出。
            return TrialResult(score=score, terminal="AgentTimeout", observed_request_ids=None)
        return TrialResult(
            score=score, terminal=agent.report.terminal, observed_request_ids=agent.report.observed_request_ids
        )

    def _prepare_spec(self, task: TaskInput) -> TaskSpec:
        spec = self._spec = TaskSpec.model_validate(task.data)
        spec.validate_references(self.cfg.runtime.backend, self.ctx.model.url)
        spec.write_bindings(self.ctx.output_dir, mode="online", required=self.cfg.runtime.require_clean_exit)
        self._opened: dict[str, tuple[ResourceHandle, PreparedWorkspace | None]] = {}
        self._services: dict[str, str] = {}
        return spec

    async def _start_services(self, spec: TaskSpec, rt: SandboxRuntime) -> Failure | None:
        agent_name = spec.run_agent["sandbox"]
        for svc in spec.services:
            # agent 盒即使先以 service 身份创建，也必须带上 harness 只读卷。
            bound = await self._use(svc["sandbox"], rt, include_harness_mounts=(svc["sandbox"] == agent_name))
            if isinstance(bound, Failure):
                return bound
            handle, ws = bound
            url = await rt.start_service(
                handle,
                command=svc["command"],
                port=svc["port"],
                ready=svc["ready"],
                services=self._services,
                **({"workspace": ws.path} if ws is not None else {}),
            )
            if isinstance(url, Failure):
                return url
            self._services[svc["name"]] = url
        return None

    async def _run_agent_stage(
        self, task: TaskInput, spec: TaskSpec, rt: SandboxRuntime
    ) -> tuple[AgentResult | AgentTimeoutResult, dict[str, bytes], list[tuple[ArtifactTransfer, bytes]]] | Failure:
        agent_stage, verify_stage = spec.run_agent, spec.verify
        agent_name, verify_name = agent_stage["sandbox"], verify_stage["sandbox"]
        bound = await self._use(agent_name, rt, include_harness_mounts=True)
        if isinstance(bound, Failure):
            return bound
        agent_handle, ws = bound
        if isinstance(err := await rt.install_harness(agent_handle, stage="before_agent"), Failure):
            return err
        outputs, paths = agent_stage.get("outputs", {}), tuple(dict.fromkeys(agent_stage.get("outputs", {}).values()))
        agent = await rt.run_agent(
            ws, task.instruction, outputs=paths, settle_on_timeout=self.cfg.verify_on_agent_timeout
        )
        if isinstance(agent, Failure):
            return agent
        inputs = bind_agent_inputs(self.ctx.output_dir, outputs, agent.artifacts, verify_stage.get("inputs", {}))
        if isinstance(inputs, Failure):
            return inputs
        for step in agent_stage.get("collect", []):
            if isinstance(collect_err := await rt.run_collect_step(agent_handle, step), Failure):
                return collect_err
        captured: list[tuple[ArtifactTransfer, bytes]] = []
        for artifact in agent_stage.get("artifacts", []):
            snapshot = await rt.capture_artifact(agent_handle, artifact)
            if isinstance(snapshot, Failure):
                if isinstance(agent, AgentTimeoutResult) and snapshot.code == "ARTIFACT_MISSING":
                    return agent.failure
                return snapshot
            if snapshot is not None:
                payload, kind = snapshot
                captured.append(({**artifact, "kind": kind}, payload))
        # 已核验候选原始 bytes；独立 solver 再取得删除回执后，才允许创建 grader。
        if (
            agent_name != verify_name
            and all(s["sandbox"] != agent_name for s in spec.services)
            and spec.sandboxes[agent_name].get("release") == "after_last_use"
        ):
            if isinstance(failure := await rt.release(agent_name), Failure):
                return failure
        return agent, inputs, captured

    async def _run_verify_stage(
        self,
        spec: TaskSpec,
        rt: SandboxRuntime,
        inputs: dict[str, bytes],
        captured: list[tuple[ArtifactTransfer, bytes]],
        timeout: Failure | None,
    ) -> GradeEvidence | Failure:
        verify_stage = spec.verify
        bound = await self._use(verify_stage["sandbox"], rt)
        if isinstance(bound, Failure):
            return bound
        handle, ws = bound
        for artifact, payload in captured:
            if isinstance(restored := await rt.restore_artifact(handle, artifact, payload), Failure):
                return restored
        evidence = await rt.verify(
            handle,
            command=verify_stage["command"],
            outputs=verify_stage["outputs"],
            workspace=ws.path if ws else None,
            services=self._services,
            **({"inputs": inputs} if inputs else {}),
        )
        if isinstance(evidence, Failure):
            # 只有验分命令本身无分才回落，准备、恢复和释放失败仍原样交回。
            if timeout is not None and evidence.code in {"JOB_TIMEOUT", "RESULT_MISSING"}:
                return timeout
            if self.ctx.capture_retry_facts:
                if evidence.code == "RESULT_MISSING" and evidence.detail in verify_stage["outputs"]:
                    self._missing_grade = evidence.detail
                if evidence.code == "JOB_TIMEOUT":
                    return Failure("JOB_TIMEOUT", "verifier", evidence.detail)
            return evidence
        # 已取得验分回执；所需释放全部确认后才允许 decoder 出分。
        for name in reversed(self._opened):
            if spec.sandboxes[name].get("release") == "after_last_use":
                if isinstance(failure := await rt.release(name), Failure):
                    return failure
        return evidence

    async def _use(self, name, rt, *, include_harness_mounts=False):
        # 同名资源沿用首次创建和准备回执，因此不重发 POST 或 setup。
        if name in self._opened:
            return self._opened[name]
        box = self._spec.sandboxes[name]
        handle = await rt.acquire(
            name,
            image=box["image"],
            ports=tuple(s["port"] for s in self._spec.services if s["sandbox"] == name),
            resources=ResourceSpec(**box["resources"]) if box.get("resources") is not None else None,
            network_policy=box.get("network_policy"),
            post_start_network_policy=box.get("post_start_network_policy"),
            runtime_class_name=box.get("runtime_class_name"),
            volumes=tuple(SandboxVolume(**volume) for volume in box.get("volumes") or ()),
            compose=box.get("compose"),
            include_harness_mounts=include_harness_mounts,
        )
        if isinstance(handle, Failure):
            return handle
        if isinstance(err := await rt.apply_package_mirror(handle), Failure):
            return err
        if include_harness_mounts:
            if isinstance(err := await rt.install_harness(handle, stage="before_prepare"), Failure):
                return err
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
            for policy in (resource.get("network_policy"), resource.get("post_start_network_policy")):
                if policy is None:
                    continue
                if backend != "opensandbox":
                    raise ValueError("network policy requires OpenSandbox")
                NetworkPolicy.resolve(policy, model_url)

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
        for step in self.run_agent.get("collect", []):
            if not step["command"].strip():
                raise ValueError("empty collect command")
            if "service" in step and not step["service"].strip():
                raise ValueError("empty collect service")
        for artifact in self.run_agent.get("artifacts", []):
            if normalize_artifact_path(artifact["source"]) is None:
                raise ValueError(f"invalid artifact source: {artifact['source']!r}")
            if "dest" in artifact and normalize_artifact_path(artifact["dest"]) is None:
                raise ValueError(f"invalid artifact dest: {artifact['dest']!r}")
            if "service" in artifact and not artifact["service"].strip():
                raise ValueError("empty artifact service")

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
