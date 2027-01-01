"""One Attempt owns every pending sandbox creation and deletion."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import secrets
import shlex
import tarfile
from builtins import BaseExceptionGroup
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from time import time
from types import TracebackType
from typing import Any, Literal, Mapping, Sequence, TypeAlias, cast
from uuid import uuid4

import mini_agent as ma
from mini_agent import Failure
from mini_agent.protocol import InstallStage

from xtuner.v1.rl.agent_loop.trial_agent_loop.error_handling import record_production_exception
from xtuner.v1.rl.agent_loop.trial_agent_loop.observation import (
    decode_worker_observation,
    observe_job,
    record_job_finished,
    record_worker_observation,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import (
    EnvGatewayClient,
    OpenSandboxClient,
    make_sandbox_client,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.compose import (
    ComposeAwareClient,
    start_compose_stack,
    stop_compose_stack_best_effort,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.install import (
    _GZIP_MAGIC,
    _build_tar_extract_cmd,
    collect_create_volumes,
    run_harness_install,
    run_package_mirror,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.jobs import (
    DetachedJob,
    Job,
    JobKind,
    NativeJob,
    job_private_dirs,
    shell_command,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    AgentResult,
    ArtifactKind,
    ArtifactTransfer,
    CmdArg,
    CollectStepInput,
    CommandSpec,
    ComposeSpecInput,
    ComposeTarget,
    GradeEvidence,
    NetworkPolicy,
    NetworkPolicyInput,
    PreparedWorkspace,
    ResourceHandle,
    RuntimeClassName,
    SandboxRuntimeConfig,
    SandboxVolume,
    WorkerCrashError,
    apply_runtime_memory_overhead,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    DEFAULT_COLLECT_TIMEOUT,
    Budgets,
    ResourceSpec,
    TrialContext,
    resolve_resources,
)
from xtuner.v1.rl.observability import current_observation, observe_phase, otel
from xtuner.v1.rl.rollout.request_gate import ModelSettlementError
from xtuner.v1.rl.utils.async_utils import cleanup_owned_task, find_error_original_task, finish_owned


logger = logging.getLogger(__name__)
DeleteOutcome: TypeAlias = Failure | Literal["NO_ACK", "NO_TIME"] | None
ReleaseStatus: TypeAlias = Literal["REJECTED", "UNKNOWN", "DELETED", "TTL", "UNCONTAINED"]
ErrorRecords: TypeAlias = list[tuple[str, BaseException]]


@dataclass(frozen=True)
class _Known:
    id: str
    effective_expiry: int | None


@dataclass(frozen=True)
class ReleaseReceipt:
    sandbox_id: str
    source: Literal["explicit", "close"]
    confirmed_at: float
    confirmation: Literal["get_404", "gateway_delete_ack"]


@dataclass(frozen=True)
class AgentTimeoutResult:
    """已拿到 worker 超时回执，且工具停止和模型结算均已确认。"""

    failure: Failure
    artifacts: dict[str, str]


@dataclass(frozen=True)
class _AcquireSpec:
    image: str
    ports: tuple[int, ...]
    resources: ResourceSpec
    network_policy: NetworkPolicy | None
    runtime_class_name: RuntimeClassName
    volumes: tuple[SandboxVolume, ...]
    compose: ComposeSpecInput | None
    post_start_network_policy: NetworkPolicy | None


@dataclass
class _CreateEntry:
    name: str
    op_id: str
    token: str = field(repr=False)
    spec: _AcquireSpec
    compose_target: ComposeTarget | None = None
    receipt: _Known | Literal["UNKNOWN", "REJECTED"] = "UNKNOWN"
    task: asyncio.Task[ResourceHandle | Failure] = field(init=False, repr=False)
    error_observed: bool = False
    policy_http_status: int | None = None
    release_task: asyncio.Task[Failure | None] | None = None
    confirmed_release: ReleaseReceipt | None = None
    ready_cancelled_for_release: bool = False
    handoff: asyncio.Event = field(default_factory=asyncio.Event, repr=False)


def find_error_execution(outcome: BaseException | None) -> tuple[BaseException | None, asyncio.CancelledError | None]:
    if isinstance(outcome, asyncio.CancelledError):
        return None, outcome
    return outcome, None


def resolve_result_sandbox_exit(
    execution_error: BaseException | None,
    execution_cancel: asyncio.CancelledError | None,
    cleanup_outcome: None | BaseException,
    wait_cancel: asyncio.CancelledError | None,
) -> None:
    if cleanup_outcome is None and (wait_cancel is None or execution_cancel is not None):
        return  # __aexit__ returns False; Python propagates the original body error.
    errors = [
        error
        for error in (execution_error, execution_cancel, wait_cancel)
        if error is not None and error is not cleanup_outcome
    ]
    if cleanup_outcome is not None:
        errors.append(cleanup_outcome)
    raise errors[0] if len(errors) == 1 else BaseExceptionGroup("sandbox exit", errors)


def sandbox_release_status(entry: _CreateEntry, delete_outcomes_by_id: dict[str, DeleteOutcome]) -> ReleaseStatus:
    if not isinstance(entry.receipt, _Known):
        return entry.receipt
    if delete_outcomes_by_id.get(entry.receipt.id, "NO_ACK") is None:
        return "DELETED"
    return "TTL" if entry.receipt.effective_expiry else "UNCONTAINED"


class SandboxRuntime:
    def __init__(self, cfg: SandboxRuntimeConfig, ctx: TrialContext, default_resources: ResourceSpec) -> None:
        self.ctx: TrialContext = ctx
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        self.budgets: Budgets = ctx.budgets
        # Attempt 总超时由父端控制；本进程只使用阶段时长，退出清理另用 cleanup。
        self.sandbox_cfg: SandboxRuntimeConfig = cfg
        self.default_resources: ResourceSpec = default_resources
        self.harness: ma.HarnessSpec = cfg.harness
        self.max_turns: int | None = cfg.max_turns
        self.tool_user: str | None = cfg.tool_user
        self.tool_env: dict[str, str] = cfg.resolved_tool_env()
        self.tool_env_command = tuple(cfg.tool_env_command)
        self.bridge_max_body_bytes = cfg.bridge_max_body_bytes
        self.fail_fast_on_worker_crash = cfg.fail_fast_on_worker_crash
        self.require_clean_exit = cfg.require_clean_exit
        self.cleanup_failure: Failure | None = None
        self.observed_request_ids: list[str] | None = None
        self.outer_client: OpenSandboxClient | EnvGatewayClient = make_sandbox_client(cfg, ctx.session_id)
        if cfg.command_mode == "native" and not isinstance(self.outer_client, OpenSandboxClient):
            raise ValueError("This backend does not provide native command IDs")
        if isinstance(self.outer_client, OpenSandboxClient):
            self.client: ComposeAwareClient = ComposeAwareClient(self.outer_client)
        else:
            self.client = self.outer_client  # type: ignore[assignment]
        self._job_type = NativeJob if cfg.command_mode == "native" else DetachedJob
        self._creates: dict[str, _CreateEntry] = {}
        self._mirrored: set[str] = set()
        self._job_roots: dict[str, str] = {}
        self._native_workspaces: dict[str, str] = {}
        self._native_workspace_lock = asyncio.Lock()
        self._delete_tasks_by_id: dict[str, asyncio.Task[Failure | None]] = {}
        self._jobs: list[Job] = []
        self._close_task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> SandboxRuntime:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        await self._close(exc)
        return False

    @property
    def command_ids(self) -> dict[str, str | None]:
        return {job.id: job.command_id for job in self._jobs}

    @observe_phase("sandbox/acquire", failure=Failure)
    async def acquire(
        self,
        name: str,
        *,
        image: str,
        ports: Sequence[int] = (),
        resources: ResourceSpec | None = None,
        network_policy: NetworkPolicyInput | None = None,
        post_start_network_policy: NetworkPolicyInput | None = None,
        runtime_class_name: RuntimeClassName | None = None,
        volumes: Sequence[SandboxVolume] = (),
        compose: ComposeSpecInput | None = None,
        include_harness_mounts: bool = False,
    ) -> ResourceHandle | Failure:
        if self._close_task is not None:
            raise asyncio.CancelledError()
        spec = self._resolve_acquire_spec(
            image=image,
            ports=ports,
            resources=resources,
            network_policy=network_policy,
            post_start_network_policy=post_start_network_policy,
            runtime_class_name=runtime_class_name,
            volumes=volumes,
            compose=compose,
            include_harness_mounts=include_harness_mounts,
        )
        if name not in self._creates:
            entry = _CreateEntry(name=name, op_id=uuid4().hex, token=secrets.token_hex(16), spec=spec)
            # Task's deferred start also bypasses an eager task factory: POST
            # cannot run before this complete entry is published, with no await.
            entry.task = asyncio.Task(self._acquire_one(entry), loop=asyncio.get_running_loop())
            self._creates[name] = entry
        entry = self._creates[name]
        if entry.release_task is not None or entry.confirmed_release is not None:
            raise ValueError(f"sandbox already released: {name}")
        if entry.spec != spec:
            raise ValueError(f"conflicting sandbox specification: {name}")
        try:
            return await asyncio.shield(entry.task)
        except Exception:
            entry.error_observed = True
            raise

    def _resolve_acquire_spec(
        self,
        *,
        image: str,
        ports: Sequence[int],
        resources: ResourceSpec | None,
        network_policy: NetworkPolicyInput | None,
        post_start_network_policy: NetworkPolicyInput | None,
        runtime_class_name: RuntimeClassName | None,
        volumes: Sequence[SandboxVolume],
        compose: ComposeSpecInput | None,
        include_harness_mounts: bool,
    ) -> _AcquireSpec:
        opensandbox = self.sandbox_cfg.backend == "opensandbox"
        if (network_policy is not None or post_start_network_policy is not None) and not opensandbox:
            raise ValueError("create-time network policy requires OpenSandbox")
        if compose is not None and not opensandbox:
            raise ValueError("compose requires OpenSandbox")
        effective_rc = runtime_class_name or self.sandbox_cfg.runtime_class_name
        effective_res = apply_runtime_memory_overhead(
            resolve_resources(resources, self.default_resources),
            runtime_class=effective_rc,
            kata_memory_overhead_mb=self.sandbox_cfg.kata_memory_overhead_mb,
        )
        return _AcquireSpec(
            image=image,
            ports=tuple(sorted(set(ports))),
            resources=effective_res,
            network_policy=self._resolve_policy(network_policy),
            runtime_class_name=effective_rc,
            volumes=self._merge_volumes(volumes, include_harness_mounts=include_harness_mounts),
            compose=compose,
            post_start_network_policy=self._resolve_policy(post_start_network_policy),
        )

    def _resolve_policy(self, policy: NetworkPolicyInput | None) -> NetworkPolicy | None:
        return NetworkPolicy.resolve(policy, self.ctx.model.url) if policy is not None else None

    def _merge_volumes(
        self, volumes: Sequence[SandboxVolume], *, include_harness_mounts: bool
    ) -> tuple[SandboxVolume, ...]:
        merged: list[SandboxVolume] = list(self.sandbox_cfg.volumes)
        merged.extend(collect_create_volumes(self.harness, include_harness_mounts=include_harness_mounts))
        merged.extend(volumes)
        seen_mounts: dict[str, bool] = {}
        for volume in merged:
            if volume.mount_path in seen_mounts and seen_mounts[volume.mount_path] != volume.read_only:
                raise ValueError(f"conflicting read-only mount: {volume.mount_path}")
            seen_mounts[volume.mount_path] = volume.read_only
        return tuple({volume.mount_path: volume for volume in merged}.values())

    async def _acquire_one(self, entry: _CreateEntry) -> ResourceHandle | Failure:
        created = await self._create_and_record_receipt(entry)
        if isinstance(created, Failure):
            return created
        sid, url = created
        if self._close_task is not None:
            return Failure("CANCELLED", "create", entry.name)
        handle = ResourceHandle(name=entry.name, id=sid, url=url, token=entry.token)
        ready_budget = self.budgets.ready if self.budgets.ready is not None else self.budgets.attempt
        if isinstance(err := await self.client.wait_ready(handle, timeout=ready_budget), Failure):
            return err
        return await self._bootstrap_compose_and_policy(handle, entry)

    async def _create_and_record_receipt(self, entry: _CreateEntry) -> tuple[str, str] | Failure:
        observation, spec = current_observation(), entry.spec
        if observation:
            observation.emit(
                "resource_create_started", operation_id=entry.op_id, resource_name=entry.name, image=spec.image
            )
        policy_args = {}
        if spec.network_policy is not None:
            policy_args = {
                "network_policy": spec.network_policy,
                "on_status": lambda status: setattr(entry, "policy_http_status", status),
            }
        created = await self.client.create(
            image=spec.image,
            ports=spec.ports,
            resources=spec.resources,
            ttl=self.budgets.sandbox_ttl,
            token=entry.token,
            op_id=entry.op_id,
            timeout=self.budgets.create_rpc,
            runtime_class_name=spec.runtime_class_name,
            volumes=spec.volumes,
            **policy_args,
        )
        # 先保存平台互斥回执，再允许释放任务和观察事件读取资源去向。
        failed = isinstance(created, Failure)
        if failed:
            entry.receipt = "REJECTED" if created.code in {"CREATE_REJECTED", "RESOURCE_RATE_LIMITED"} else "UNKNOWN"
        else:
            entry.receipt = _Known(created[0], self.client.effective_expiry(self.budgets.sandbox_ttl))
        entry.handoff.set()
        if observation:
            observation.emit(
                "resource_create_finished",
                operation_id=entry.op_id,
                resource_name=entry.name,
                image=spec.image,
                status=("failed" if entry.receipt == "REJECTED" else "unknown") if failed else "known",
                sandbox_id=None if failed else created[0],
                error=asdict(created) if failed else None,
            )
        if spec.network_policy is not None:
            folder = self.ctx.output_dir / "network" / entry.op_id
            folder.mkdir(parents=True, exist_ok=True)
            payload = {
                "resource_name": entry.name,
                "operation_id": entry.op_id,
                "sandbox_id": entry.receipt.id if isinstance(entry.receipt, _Known) else None,
                "policy": spec.network_policy.to_payload(),
                "http_status": entry.policy_http_status,
                "time": time(),
            }
            (folder / "network_policy.json").write_text(json.dumps(payload))
        return created

    async def _bootstrap_compose_and_policy(
        self, handle: ResourceHandle, entry: _CreateEntry
    ) -> ResourceHandle | Failure:
        if entry.spec.compose is None and entry.spec.post_start_network_policy is None:
            return handle
        assert isinstance(self.outer_client, OpenSandboxClient)
        if entry.spec.compose is not None:
            target = await start_compose_stack(
                self.outer_client,
                handle,
                entry.spec.compose,
                session_id=f"{self.ctx.session_id}-{entry.name}",
                runtime_class=entry.spec.runtime_class_name,
                volumes=entry.spec.volumes,
                runtime_config=self.sandbox_cfg,
                request_timeout=self.budgets.request,
            )
            if isinstance(target, Failure):
                return target
            entry.compose_target = target
            handle = replace(handle, compose=target)
        if entry.spec.post_start_network_policy is not None:
            updated = await self.outer_client.update_network_policy(
                handle.id, entry.spec.post_start_network_policy, timeout=self.budgets.request
            )
            if isinstance(updated, Failure):
                return updated
        return handle

    async def release(self, name: str) -> Failure | None:
        entry = self._creates.get(name)
        if entry is None or entry.confirmed_release is not None or entry.receipt == "REJECTED":
            return None
        if entry.release_task is None:
            if self._close_task is not None:
                return Failure("RESOURCE_RELEASE_UNCONFIRMED", "release", f"runtime closing: {name}")
            entry.release_task = asyncio.Task(self._release_one(entry), loop=asyncio.get_running_loop())
        release_result = await finish_owned(entry.release_task)
        outcome, wait_cancel = release_result
        errors = [error for error in (wait_cancel, outcome) if isinstance(error, BaseException)]
        if errors:
            raise errors[0] if len(errors) == 1 else BaseExceptionGroup("sandbox release", errors)
        return cast(Failure | None, outcome)

    def _offline(self, resource: ResourceHandle) -> bool:
        entry = self._creates.get(resource.name)
        if entry is None:
            raise ValueError(f"unknown sandbox: {resource.name}")
        policy = entry.spec.post_start_network_policy or entry.spec.network_policy
        return policy is not None and policy.default_action == "deny"

    async def apply_package_mirror(self, resource: ResourceHandle) -> Failure | None:
        """Apply the optional package mirror once per sandbox, before prepare.

        Every box (agent, service, verifier) may need pip/apt mirrors; only the agent box ever receives
        HarnessSpec.install.
        """
        if resource.id in self._mirrored:
            return None
        mirrored = await run_package_mirror(
            self.client,
            resource,
            self.sandbox_cfg.pkg_mirror,
            offline=self._offline(resource),
        )
        if isinstance(mirrored, Failure):
            return mirrored
        self._mirrored.add(resource.id)
        return None

    async def install_harness(self, resource: ResourceHandle, *, stage: InstallStage) -> Failure | None:
        """Run the ordered HarnessSpec.install steps of one stage on the agent
        box."""
        return await run_harness_install(
            self.client,
            resource,
            self.harness,
            stage=stage,
            offline=self._offline(resource),
            request_timeout=self.budgets.request,
        )

    async def run_collect_step(self, resource: ResourceHandle, step: CollectStepInput) -> Failure | None:
        timeout = step.get("timeout_sec", DEFAULT_COLLECT_TIMEOUT)
        service = step.get("service", resource.compose.service if resource.compose else "main")
        if service != "main" and (resource.compose is None or not isinstance(self.client, ComposeAwareClient)):
            return Failure("COLLECT_UNSUPPORTED", "artifact", f"collect service {service!r} requires compose")
        if isinstance(self.client, ComposeAwareClient):
            result = await self.client.exec(
                resource, step["command"], cwd=None, timeout=timeout, service=service, heartbeat=timeout > 60
            )
        else:
            result = await self.client.exec(resource, step["command"], cwd="/", timeout=timeout)
        if isinstance(result, Failure):
            return result
        if result.return_code != 0:
            detail = (result.stderr.rstrip(".") or result.stdout)[-400:]
            return Failure("COLLECT_STEP_FAILED", "artifact", f"{service}: rc={result.return_code}: {detail}")
        return None

    async def capture_artifact(
        self, resource: ResourceHandle, artifact: ArtifactTransfer
    ) -> tuple[bytes, ArtifactKind] | None | Failure:
        if isinstance(self.client, ComposeAwareClient):
            return await self.client.capture_artifact(resource, artifact, timeout=self.budgets.request)
        if artifact.get("kind", "file") not in ("file", "auto"):
            return Failure("ARTIFACT_UNSUPPORTED", "artifact", "directory artifacts require OpenSandbox compose")
        payload = await self.client.download(resource, artifact["source"], timeout=self.budgets.request)
        if isinstance(payload, Failure):
            return payload
        if payload is None:
            return None if artifact.get("optional") else Failure("ARTIFACT_MISSING", "artifact", artifact["source"])
        return (payload, "file")

    async def restore_artifact(
        self, resource: ResourceHandle, artifact: ArtifactTransfer, payload: bytes
    ) -> Failure | None:
        if isinstance(self.client, ComposeAwareClient):
            return await self.client.restore_artifact(resource, artifact, payload, timeout=self.budgets.request)
        if artifact.get("kind", "file") != "file":
            return Failure("ARTIFACT_UNSUPPORTED", "artifact", "directory artifacts require OpenSandbox compose")
        return await self.client.upload(
            resource, artifact.get("dest") or artifact["source"], payload, timeout=self.budgets.request
        )

    async def _release_one(self, entry: _CreateEntry) -> Failure | None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.budgets.cleanup
        if entry.receipt == "UNKNOWN" and not entry.task.done():
            scope = asyncio.timeout(max(0, min(self.budgets.create_rpc, deadline - loop.time())))
            try:
                async with scope:
                    await entry.handoff.wait()
            except TimeoutError:
                if not scope.expired():
                    raise
        if entry.receipt == "REJECTED":
            return None
        if not isinstance(entry.receipt, _Known):
            return Failure("RESOURCE_RELEASE_UNCONFIRMED", "release", f"create outcome unknown: {entry.name}")

        # 已拿到远端 ID，只取消 readiness；原 POST 的回执和自发取消仍须保留。
        stopping_ready = not entry.task.done() and entry.task.cancelling() == 0
        collect = asyncio.Task(cleanup_owned_task(entry.task), loop=loop)
        task_error, collect_cancel = await finish_owned(collect)
        entry.ready_cancelled_for_release = stopping_ready and entry.task.cancelled() and task_error is None
        original_error = find_error_original_task(task_error, seen_by_caller=entry.error_observed)
        errors = [error for error in (original_error, collect_cancel) if error is not None]
        outcome: Failure | BaseException | None = Failure("DELETE_FAILED", "cleanup", "release deadline expired")
        sandbox_id = entry.receipt.id
        await self._stop_compose_before_delete(entry, sandbox_id, deadline)
        if sandbox_id in self._delete_tasks_by_id or deadline > loop.time():
            if sandbox_id not in self._delete_tasks_by_id:
                self._delete_tasks_by_id[sandbox_id] = asyncio.Task(
                    self.client.delete(sandbox_id, timeout=deadline - loop.time()), loop=loop
                )
            delete_result = await finish_owned(self._delete_tasks_by_id[sandbox_id])
            outcome, delete_cancel = delete_result
            if delete_cancel is not None:
                errors.append(delete_cancel)
            if outcome is None:
                try:
                    self._confirm_release(entry.name, entry, "explicit")
                except BaseException as confirm_error:
                    errors.append(confirm_error)
            elif isinstance(outcome, BaseException):
                errors.append(outcome)
        if errors:
            raise errors[0] if len(errors) == 1 else BaseExceptionGroup("sandbox release", errors)
        if isinstance(outcome, Failure):
            return Failure("RESOURCE_RELEASE_UNCONFIRMED", "release", f"{entry.name}: {outcome.detail}")
        return None

    async def _stop_compose_before_delete(self, entry: _CreateEntry, sandbox_id: str, deadline: float) -> None:
        if (
            entry.compose_target is not None
            and deadline - asyncio.get_running_loop().time() > 20
            and isinstance(self.outer_client, OpenSandboxClient)
        ):
            await stop_compose_stack_best_effort(
                self.outer_client,
                ResourceHandle(entry.name, sandbox_id, token=entry.token),
                entry.compose_target,
                timeout=15.0,
            )

    def _confirm_release(self, name: str, entry: _CreateEntry, source: Literal["explicit", "close"]) -> None:
        if entry.confirmed_release is not None:
            return
        assert isinstance(entry.receipt, _Known)
        # 只有删除确认回执允许发布 resource_released；每个逻辑资源只发布一次。
        entry.confirmed_release = ReleaseReceipt(
            sandbox_id=entry.receipt.id,
            source=source,
            confirmed_at=time(),
            confirmation="get_404" if self.sandbox_cfg.backend == "opensandbox" else "gateway_delete_ack",
        )
        observation = current_observation()
        if observation:
            observation.emit(
                "resource_released", resource_name=name, operation_id=entry.op_id, **asdict(entry.confirmed_release)
            )

    async def _close(self, body_error: BaseException | None = None) -> None:
        execution_error, execution_cancel = find_error_execution(body_error)
        if self._close_task is None:
            self._close_task = asyncio.Task(self.cleanup_sandbox_runtime(), loop=asyncio.get_running_loop())
        cleanup_result = await finish_owned(self._close_task)
        cleanup_outcome, wait_cancel = cleanup_result
        resolve_result_sandbox_exit(execution_error, execution_cancel, cleanup_outcome, wait_cancel)

    @observe_phase("sandbox/cleanup")
    async def cleanup_sandbox_runtime(self) -> None:
        """Collect each resource independently, close local owners, then decide
        isolation."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.budgets.cleanup
        entries = self._creates  # _close_task has sealed acquire and new jobs.
        delete_outcomes_by_id: dict[str, DeleteOutcome] = {
            entry.receipt.id: None
            for entry in entries.values()
            if isinstance(entry.receipt, _Known) and entry.confirmed_release is not None
        }
        operation_errors: ErrorRecords = []
        unconfirmed_closes: ErrorRecords = []
        resource_batch = asyncio.gather(
            *(
                self.cleanup_sandbox_resource(entry, deadline, delete_outcomes_by_id, operation_errors)
                for entry in entries.values()
            ),
            return_exceptions=True,
        )
        timed_out = False
        try:
            _, pending = await asyncio.wait({resource_batch}, timeout=max(0, deadline - loop.time()))
            timed_out = bool(pending)
        except BaseException as wait_error:
            operation_errors.append(("resource/wait", wait_error))
        finally:
            # Expiration ends only the wait. Every item still collects its own
            # original POST/DELETE; A's DELETE never waits for B's POST barrier.
            for name, outcome in zip(entries, await resource_batch):
                if isinstance(outcome, BaseException):
                    unconfirmed_closes.append((f"resource/{name}", outcome))
            for name, entry in entries.items():
                if sandbox_release_status(entry, delete_outcomes_by_id) == "DELETED":
                    try:
                        self._confirm_release(name, entry, "close")
                    except BaseException as confirm_error:
                        operation_errors.append((f"release/report/{name}", confirm_error))
            job_closes = [(job.id, asyncio.create_task(job.close())) for job in self._jobs]
            for job_id, close_task in job_closes:
                try:
                    launch_error = await close_task
                except BaseException as job_close_error:
                    unconfirmed_closes.append((f"job/{job_id}", job_close_error))
                else:
                    if launch_error is not None:
                        operation_errors.append((f"launch/{job_id}", launch_error))
            try:
                async with asyncio.timeout(2):
                    await self.client.aclose()
            except BaseException as client_close_error:
                # No connection-pool close acknowledgement: this alone must propagate.
                unconfirmed_closes.append(("client/aclose", client_close_error))
        cleanup_report_written = False
        try:
            cleanup_report_written = self._report_cleanup(
                delete_outcomes_by_id, operation_errors + unconfirmed_closes, timed_out
            )
        except BaseException as report_error:
            operation_errors.append(("report", report_error))
        errors = self.find_error_sandbox_cleanup(delete_outcomes_by_id, operation_errors, unconfirmed_closes)
        self.cleanup_failure = self.resolve_result_sandbox_runtime(
            errors, delete_outcomes_by_id, unconfirmed_closes, timed_out, cleanup_report_written
        )

    async def cleanup_sandbox_resource(
        self,
        entry: _CreateEntry,
        deadline: float,
        delete_outcomes_by_id: dict[str, DeleteOutcome],
        operation_errors: ErrorRecords,
    ) -> None:
        original_create = entry.task
        loop = asyncio.get_running_loop()
        if entry.release_task is not None:
            await asyncio.wait({entry.release_task}, timeout=max(0, deadline - loop.time()))
            release_error = await cleanup_owned_task(entry.release_task)
            if release_error is not None:
                operation_errors.append((f"release/{entry.name}", release_error))
            if entry.confirmed_release is not None:
                assert isinstance(entry.receipt, _Known)
                delete_outcomes_by_id[entry.receipt.id] = None
        if entry.receipt == "UNKNOWN" and not original_create.done():
            seconds = max(0, min(self.budgets.create_rpc, deadline - loop.time()))
            try:
                await asyncio.wait({original_create}, timeout=seconds)
            except BaseException as create_wait_error:
                operation_errors.append((f"create/wait/{entry.name}", create_wait_error))
        task_error = await cleanup_owned_task(original_create)
        if entry.ready_cancelled_for_release and isinstance(task_error, asyncio.CancelledError):
            task_error = None  # readiness 的取消由本次显式释放发出，且原任务已收回。
        create_error = find_error_original_task(
            task_error,
            seen_by_caller=entry.error_observed and entry.receipt != "UNKNOWN",
        )
        if create_error is not None and not any(error is create_error for _, error in operation_errors):
            operation_errors.append((f"create/{entry.name}", create_error))
        if not isinstance(entry.receipt, _Known) or entry.receipt.id in delete_outcomes_by_id:
            return
        sandbox_id = entry.receipt.id
        await self._stop_compose_before_delete(entry, sandbox_id, deadline)
        delete_outcomes_by_id[sandbox_id] = "NO_ACK"  # Claim once, before the first DELETE await.
        seconds_left = deadline - loop.time()
        if seconds_left <= 0:
            delete_outcomes_by_id[sandbox_id] = "NO_TIME"
            return
        try:
            previous = self._delete_tasks_by_id.get(sandbox_id)
            if previous is not None:
                previous_result = await finish_owned(previous)
                outcome, wait_cancel = previous_result
                if wait_cancel is not None:
                    operation_errors.append((f"delete/wait/{sandbox_id}", wait_cancel))
                if isinstance(outcome, BaseException):
                    operation_errors.append((f"delete/{sandbox_id}", outcome))
                elif outcome is None:
                    delete_outcomes_by_id[sandbox_id] = None
                    return
                seconds_left = deadline - loop.time()
            if seconds_left <= 0:
                delete_outcomes_by_id[sandbox_id] = "NO_TIME"
                return
            self._delete_tasks_by_id[sandbox_id] = asyncio.Task(
                self.client.delete(sandbox_id, timeout=seconds_left), loop=loop
            )
            delete_result = await finish_owned(self._delete_tasks_by_id[sandbox_id])
            outcome, wait_cancel = delete_result
            if wait_cancel is not None:
                operation_errors.append((f"delete/wait/{sandbox_id}", wait_cancel))
            if isinstance(outcome, BaseException):
                operation_errors.append((f"delete/{sandbox_id}", outcome))
            else:
                delete_outcomes_by_id[sandbox_id] = outcome
        except BaseException as delete_error:
            operation_errors.append((f"delete/{sandbox_id}", delete_error))

    def find_error_sandbox_cleanup(
        self,
        delete_outcomes_by_id: dict[str, DeleteOutcome],
        operation_errors: ErrorRecords,
        unconfirmed_closes: ErrorRecords,
    ) -> ErrorRecords:
        records = operation_errors + unconfirmed_closes
        for entry in self._creates.values():
            if sandbox_release_status(entry, delete_outcomes_by_id) == "UNCONTAINED":
                assert isinstance(entry.receipt, _Known)
                records.append((entry.op_id, RuntimeError(f"{entry.receipt.id}: no delete receipt or expiry")))
        return records

    def resolve_result_sandbox_runtime(
        self,
        error_records: ErrorRecords,
        delete_outcomes_by_id: dict[str, DeleteOutcome],
        unconfirmed_closes: ErrorRecords,
        timed_out: bool,
        cleanup_report_written: bool,
    ) -> Failure | None:
        if not error_records:
            statuses = [sandbox_release_status(entry, delete_outcomes_by_id) for entry in self._creates.values()]
            if self.require_clean_exit and (
                timed_out
                or not cleanup_report_written
                or any(status not in ("REJECTED", "DELETED") for status in statuses)
            ):
                if unconfirmed_closes or any(status in ("UNKNOWN", "UNCONTAINED") for status in statuses):
                    raise RuntimeError("sandbox isolation unconfirmed")
                # TTL 仅证明隔离，不是删除回执；严格退出不能交付原评分。
                return Failure(
                    "SANDBOX_CLEANUP_UNCONFIRMED", "cleanup", "sandbox deletion or cleanup report unconfirmed"
                )
            return None
        errors = [error for _, error in error_records]
        cleanup_error = errors[0] if len(errors) == 1 else BaseExceptionGroup("sandbox cleanup", errors)
        try:
            for source, error in error_records:
                ordinary = error.subgroup(Exception) if isinstance(error, BaseExceptionGroup) else error
                if not isinstance(ordinary, Exception):
                    continue
                record_production_exception(
                    ordinary,
                    phase="sandbox/cleanup",
                    ctx=self.ctx,
                    command_ids=self.command_ids,
                    request_ids=self.observed_request_ids,
                    isolation=self._cleanup_log_fields(delete_outcomes_by_id, unconfirmed_closes, source),
                )
        except BaseException as logging_error:
            raise BaseExceptionGroup("cleanup and logging", [cleanup_error, logging_error]) from None
        all_creates_accounted_for = all(
            sandbox_release_status(entry, delete_outcomes_by_id) in ("REJECTED", "DELETED", "TTL")
            for entry in self._creates.values()
        )
        if self.ctx.fail_fast or not isinstance(cleanup_error, Exception):
            raise cleanup_error
        if unconfirmed_closes or not all_creates_accounted_for:
            raise cleanup_error
        return Failure("TRIAL_CLEANUP_EXCEPTION", "cleanup", str(cleanup_error))

    def _cleanup_log_fields(
        self,
        delete_outcomes_by_id: dict[str, DeleteOutcome],
        unconfirmed_closes: ErrorRecords,
        source: str,
    ) -> dict[str, Any]:
        # Preserve the existing ERROR schema, deriving it from the same receipts
        # used by cleanup reports and the Runtime's policy decision.
        statuses = {
            entry.op_id: sandbox_release_status(entry, delete_outcomes_by_id) for entry in self._creates.values()
        }
        accounted = {op for op, status in statuses.items() if status in ("REJECTED", "DELETED", "TTL")}
        return {
            "source": source,
            "local_work_settled": not unconfirmed_closes,
            "unsettled_local": [owner for owner, _ in unconfirmed_closes],
            "ledger_complete": True,
            "registered_ops": sorted(statuses),
            "accounted_ops": sorted(accounted),
            "unaccounted_ops": sorted(statuses.keys() - accounted),
            "rejected_ops": sorted(op for op, status in statuses.items() if status == "REJECTED"),
            **{
                key: {
                    entry.op_id: entry.receipt.id
                    for entry in self._creates.values()
                    if isinstance(entry.receipt, _Known) and statuses[entry.op_id] == status
                }
                for key, status in (("deleted_ops", "DELETED"), ("ttl_ops", "TTL"))
            },
        }

    def _report_cleanup(
        self,
        delete_outcomes_by_id: dict[str, DeleteOutcome],
        error_records: ErrorRecords,
        timed_out: bool,
    ) -> bool:
        """Only confirmed deletes enter deleted_ids; client close cannot
        certify them."""
        confirmed = {sid for sid, outcome in delete_outcomes_by_id.items() if outcome is None}
        remaining_ids = sorted(
            {
                e.receipt.id
                for e in self._creates.values()
                if isinstance(e.receipt, _Known) and sandbox_release_status(e, delete_outcomes_by_id) != "DELETED"
            }
        )
        unresolved_creates = {
            name: e.op_id
            for name, e in self._creates.items()
            if sandbox_release_status(e, delete_outcomes_by_id) == "UNKNOWN"
        }
        timed_out = timed_out or any(
            outcome == "NO_TIME" or isinstance(outcome, Failure) and outcome.code == "DELETE_FAILED"
            for outcome in delete_outcomes_by_id.values()
        )
        errors = ["sandbox cleanup timed out"] if timed_out else []
        errors.extend(
            f"delete({sid}): {outcome.code}: {outcome.detail}"
            for sid, outcome in delete_outcomes_by_id.items()
            if isinstance(outcome, Failure) and outcome.code != "DELETE_FAILED"
        )
        errors.extend(f"{source}: {type(error).__name__}: {error}" for source, error in error_records)
        path = self.ctx.output_dir / "cleanup.json"
        payload = json.dumps(
            {
                "applied_resources": {name: e.spec.resources.to_dict() for name, e in self._creates.items()},
                "remaining_ids": remaining_ids,
                "unresolved_creates": unresolved_creates,
                "errors": errors,
                "delete_outcomes": {
                    sid: asdict(outcome) if isinstance(outcome, Failure) else outcome
                    for sid, outcome in delete_outcomes_by_id.items()
                },
                "release_status": {
                    name: sandbox_release_status(entry, delete_outcomes_by_id) for name, entry in self._creates.items()
                },
                "released_resources": {
                    name: asdict(entry.confirmed_release)
                    for name, entry in self._creates.items()
                    if entry.confirmed_release is not None
                },
            }
        )
        diagnostic_path = None
        try:
            path.write_text(payload)
        except OSError as exc:
            logger.warning(
                "Sandbox cleanup diagnostic write failed sid=%s remaining=%s unresolved_creates=%s: %s",
                self.ctx.session_id,
                remaining_ids,
                unresolved_creates,
                exc,
            )
        else:
            diagnostic_path = str(path)
        observation = current_observation()
        if observation:
            observation.emit(
                "cleanup_finished",
                deleted_ids=sorted(confirmed),
                remaining_ids=remaining_ids,
                unknown_creates=list(unresolved_creates.values()),
                errors=errors,
                diagnostic_path=diagnostic_path,
            )
        if remaining_ids or unresolved_creates or errors:
            logger.warning(
                "Sandbox cleanup incomplete (relies on sandbox_ttl=%ss): session=%s remaining=%s unknown_creates=%s errors=%s",
                self.budgets.sandbox_ttl,
                self.ctx.session_id,
                remaining_ids,
                unresolved_creates,
                errors,
            )
        return diagnostic_path is not None

    @observe_phase("workspace/prepare", failure=Failure)
    async def prepare(
        self,
        resource: ResourceHandle,
        *,
        workspace: str | None = None,
        public_bundle: str | None = None,
        setup: CommandSpec | None = None,
        services: Mapping[str, str] = {},
    ) -> PreparedWorkspace | Failure:
        if setup is None and public_bundle is not None:
            raise ValueError("setup=None requires public_bundle=None")
        native = workspace is None
        if workspace is None:
            # 镜像原生目录可能是 /，须先拒绝受限工具用户的递归授权策略。
            if self.tool_user is not None:
                return Failure("WORKSPACE_ACCESS_POLICY_REQUIRED", "setup", "native cwd requires a permission policy")
            async with self._native_workspace_lock:
                workspace = self._native_workspaces.get(resource.id)
                if workspace is None:
                    resolved = await self.client.native_cwd(resource, timeout=self.budgets.command or 300.0)
                    if isinstance(resolved, Failure):
                        return resolved
                    workspace = resolved
                    self._native_workspaces[resource.id] = workspace
                    if observation := current_observation():
                        observation.emit(
                            "workspace_resolved",
                            resource_name=resource.name,
                            sandbox_id=resource.id,
                            requested=None,
                            resolved=workspace,
                            source="native",
                        )

        if setup is None or native:
            ws_err = await self._ensure_workspace_exists(resource, workspace)
            if isinstance(ws_err, Failure):
                return ws_err
        if setup is None:
            return PreparedWorkspace(resource, workspace)

        job = await self._new_job(resource, "setup")
        if isinstance(job, Failure):
            return job
        public_dir: str | None = None if public_bundle is None else f"{job.directory}/public"
        staged = await self._stage_command(
            job,
            setup,
            workspace=workspace,
            public_dir=public_dir,
            services=services,
        )
        if isinstance(staged, Failure):
            return staged
        argv, cwd, env = staged
        if public_bundle is not None:
            assert public_dir is not None
            unpacked = await self._unpack_bundle(resource, public_bundle, public_dir)
            if isinstance(unpacked, Failure):
                return unpacked

        rc_files = await self._run_job(job, argv, cwd=cwd, env=env, timeout=self.budgets.attempt, outputs=())
        if isinstance(rc_files, Failure):
            return rc_files
        rc, _ = rc_files
        if rc != 0:
            return Failure("SETUP_FAILED", "setup", f"{job.id} rc={rc}")
        return PreparedWorkspace(resource, workspace)

    @observe_phase("verification/run", failure=Failure)
    async def verify(
        self,
        resource: ResourceHandle,
        *,
        command: CommandSpec,
        outputs: Sequence[str],
        workspace: str | None = None,
        services: Mapping[str, str] = {},
        inputs: Mapping[str, bytes] | None = None,
    ) -> GradeEvidence | Failure:
        blobs = inputs or {}
        if blobs:
            validate_file_bindings((), blobs.keys(), command)
        digests = {dest: hashlib.sha256(blob).hexdigest() for dest, blob in blobs.items()}
        job = await self._new_job(resource, "grader")
        if isinstance(job, Failure):
            return job
        if blobs:
            (self.ctx.output_dir / "verification_inputs.json").write_text(
                json.dumps(
                    {
                        "sandbox": resource.name,
                        "job_id": job.id,
                        "input_sha256": digests,
                    }
                )
            )
        staged = await self._stage_command(
            job,
            command,
            workspace=workspace,
            public_dir=None,
            services=services,
            extra_files=blobs,
        )
        if isinstance(staged, Failure):
            return staged
        argv, cwd, env = staged
        job_out = await self._run_job(job, argv, cwd=cwd, env=env, timeout=self.budgets.verifier, outputs=outputs)
        if isinstance(job_out, Failure):
            return job_out
        rc, files = job_out
        return GradeEvidence(return_code=rc, files=files, input_sha256=digests)

    async def _ensure_workspace_exists(self, resource: ResourceHandle, workspace: str) -> Failure | None:
        """确认镜像预置或已解析的原生工作区目录。"""
        chk = await self.client.exec(
            resource,
            f"test -d {shlex.quote(workspace)}",
            cwd="/tmp",
            timeout=self.budgets.command or 300.0,
        )
        if isinstance(chk, Failure):
            return chk
        return None if chk.return_code == 0 else Failure("WORKSPACE_MISSING", "setup", workspace)

    async def _new_job(self, resource: ResourceHandle, kind: JobKind) -> Job | Failure:
        if self._close_task is not None:
            raise asyncio.CancelledError()
        root = await self._resolve_job_root(resource, kind)
        if isinstance(root, Failure):
            return root
        if self._close_task is not None:
            raise asyncio.CancelledError()
        jid: str = uuid4().hex
        rec = self._job_type(
            id=jid,
            resource=resource,
            kind=kind,
            directory=f"{root}/{jid}",
            client=self.outer_client,
            budgets=self.budgets,
            output_dir=self.ctx.output_dir,
            session_id=self.ctx.session_id,
        )
        self._jobs.append(rec)
        observation = current_observation()
        if observation:
            observation.emit(
                "job_created",
                job_id=jid,
                kind=kind,
                sandbox_id=resource.id,
                remote_directory=rec.directory,
                output_dir=str(self.ctx.output_dir),
            )
        return rec

    async def _resolve_job_root(self, resource: ResourceHandle, kind: JobKind) -> str | Failure:
        root = "/private/jobs"
        if self.tool_user is not None:
            return root
        if resource.id in self._job_roots:
            return self._job_roots[resource.id]

        probe = await self.client.exec(
            resource, "install -d -m 700 /private /private/jobs", cwd="/tmp", timeout=self.budgets.request
        )
        if isinstance(probe, Failure):
            return probe
        if probe.return_code:
            uid = await self.client.exec(resource, "id -u", cwd="/tmp", timeout=self.budgets.request)
            if isinstance(uid, Failure):
                return uid
            # 只有确认镜像以非 root 用户运行才允许回落，否则保留原目录错误。
            if uid.return_code or not re.fullmatch(r"[1-9][0-9]*", uid.stdout.strip()):
                if kind == "agent":
                    return Failure("WORKER_SETUP_FAILED", "worker", probe.stderr)
                return Failure("COMMAND_SETUP_FAILED", kind, probe.stderr)
            root = f"/tmp/.xtuner-private-{uid.stdout.strip()}/jobs"
        self._job_roots[resource.id] = root
        return root

    @staticmethod
    def _resolve_arg(
        arg: CmdArg,
        *,
        task_dir: str,
        result_dir: str,
        workspace: str | None,
        public_dir: str | None,
        services: Mapping[str, str],
    ) -> str:
        """将显式 RuntimeRef 解析为运行期实际路径或 URL；普通字符串原样返回，不做模板插值。"""
        if isinstance(arg, str):
            return arg
        ref = arg["ref"]
        if ref == "task_dir":
            return task_dir
        if ref == "result_dir":
            return result_dir
        if ref == "workspace":
            if workspace is None:
                raise ValueError("CommandSpec references xt.WORKSPACE but workspace is None")
            return workspace
        if ref == "public_dir":
            if public_dir is None:
                raise ValueError("CommandSpec references xt.PUBLIC_DIR but public_bundle is None")
            return public_dir
        if ref == "service":
            svc_name: str | None = arg.get("name")
            if not svc_name or svc_name not in services:
                raise ValueError(f"CommandSpec references unknown service {svc_name!r}")
            return services[svc_name]
        raise ValueError(f"unsupported RuntimeRef: {arg!r}")

    async def _mkdir(
        self,
        resource: ResourceHandle,
        dirs: Sequence[str],
        *,
        mode: str | None = None,
        code: str,
        phase: str,
    ) -> Failure | None:
        """一次远程命令批量创建目录；指定 mode（如 '700'）时同步锁紧权限。"""
        cmd_str: str = (f"install -d -m {mode} " if mode is not None else "mkdir -p ") + shlex.join(dirs)
        out = await self.client.exec(resource, cmd_str, cwd="/tmp", timeout=self.budgets.request)
        if isinstance(out, Failure):
            return out
        return None if out.return_code == 0 else Failure(code, phase, out.stderr)

    async def _stage_command(
        self,
        job: Job,
        command: CommandSpec,
        *,
        workspace: str | None,
        public_dir: str | None,
        services: Mapping[str, str],
        extra_files: Mapping[str, bytes] = {},
    ) -> tuple[list[str], str, dict[str, str]] | Failure:
        resolved = self.resolve_command(job, command, workspace=workspace, public_dir=public_dir, services=services)
        failure = await self.stage_command_materials(job, command, extra_files=extra_files)
        return failure if isinstance(failure, Failure) else resolved

    def resolve_command(
        self,
        job: Job,
        command: CommandSpec,
        *,
        workspace: str | None,
        public_dir: str | None,
        services: Mapping[str, str],
    ) -> tuple[list[str], str, dict[str, str]] | Failure:
        task_dir: str = f"{job.directory}/task"
        result_dir: str = f"{job.directory}/results"
        raw_argv: list[CmdArg] = command["argv"]
        if not raw_argv:
            raise ValueError("CommandSpec requires non-empty argv")

        # 先解析所有显式 RuntimeRef：若引用了不存在的服务或 public_bundle=None，在远程上传前即立刻抛 ValueError。
        raw_cwd: str = self._resolve_arg(
            command["cwd"],
            task_dir=task_dir,
            result_dir=result_dir,
            workspace=workspace,
            public_dir=public_dir,
            services=services,
        )
        if not raw_cwd:
            raise ValueError("CommandSpec requires non-empty cwd")
        cwd: str = raw_cwd if PurePosixPath(raw_cwd).is_absolute() else str(PurePosixPath(task_dir) / raw_cwd)

        argv: list[str] = [
            self._resolve_arg(
                arg,
                task_dir=task_dir,
                result_dir=result_dir,
                workspace=workspace,
                public_dir=public_dir,
                services=services,
            )
            for arg in raw_argv
        ]
        env: dict[str, str] = {
            k: self._resolve_arg(
                v,
                task_dir=task_dir,
                result_dir=result_dir,
                workspace=workspace,
                public_dir=public_dir,
                services=services,
            )
            for k, v in command["env"].items()
        }

        return argv, cwd, env

    async def stage_command_materials(
        self,
        job: Job,
        command: CommandSpec,
        *,
        extra_files: Mapping[str, bytes] = {},
    ) -> Failure | None:
        """Stage once after all RuntimeRefs resolve; failed uploads are not
        replayed.

        Private grader callers still own the tool/model barrier before invoking this method. It does not grant
        permission to upload private materials.
        """
        task_dir = f"{job.directory}/task"
        result_dir = f"{job.directory}/results"
        all_dirs: list[str] = list(
            dict.fromkeys(
                (
                    *job_private_dirs(job.directory),
                    task_dir,
                    result_dir,
                    *(
                        str(PurePosixPath(f"{task_dir}/{rel_target}").parent)
                        for rel_target in [*command["files"], *extra_files]
                    ),
                )
            )
        )
        mk_err = await self._mkdir(job.resource, all_dirs, mode="700", code="COMMAND_SETUP_FAILED", phase=job.kind)
        if isinstance(mk_err, Failure):
            return mk_err

        if command["bundle"] is not None:
            unpacked = await self._unpack_bundle(job.resource, command["bundle"], task_dir)
            if isinstance(unpacked, Failure):
                return unpacked

        for rel_target, host_src in command["files"].items():
            up = await self.client.upload(
                job.resource,
                f"{task_dir}/{rel_target}",
                Path(host_src).read_bytes(),
                timeout=self.budgets.request,
            )
            if isinstance(up, Failure):
                return up

        for rel_target, blob in extra_files.items():
            up = await self.client.upload(job.resource, f"{task_dir}/{rel_target}", blob, timeout=self.budgets.request)
            if isinstance(up, Failure):
                return up

        return None

    @observe_phase("runtime/upload_unpack", failure=Failure)
    async def _unpack_bundle(self, resource: ResourceHandle, host_tar: str, dest_dir: str) -> Failure | None:
        remote_tar: str = f"/tmp/{uuid4().hex}.tar"
        payload: bytes = await asyncio.to_thread(Path(host_tar).read_bytes)
        up = await self.client.upload(resource, remote_tar, payload, timeout=self.budgets.request)
        if isinstance(up, Failure):
            return up
        tar_extract = _build_tar_extract_cmd(remote_tar, dest_dir, is_gzip=payload.startswith(_GZIP_MAGIC))
        unpack_cmd: str = f"mkdir -p {shlex.quote(dest_dir)} && {tar_extract} && rm -f {shlex.quote(remote_tar)}"
        out = await self.client.exec(
            resource,
            unpack_cmd,
            cwd="/tmp",
            timeout=self.budgets.command or 300.0,
        )
        if isinstance(out, Failure):
            return out
        return None if out.return_code == 0 else Failure("UNPACK_FAILED", "setup", out.stderr)

    @observe_phase("tools/stop", failure=Failure)
    async def _stop_jobs(self, *, timeout: float, kinds: set[JobKind] | None = None) -> Failure | None:
        try:
            async with asyncio.timeout(timeout):
                unconfirmed: list[str] = []
                for job in self._jobs:
                    if kinds is not None and job.kind not in kinds:
                        continue
                    stopped = await job.stop(timeout)
                    if isinstance(stopped, Failure):
                        unconfirmed.append(job.id)
                return Failure("STOP_UNCONFIRMED", "stop", ",".join(unconfirmed)) if unconfirmed else None
        except TimeoutError:
            return Failure("STOP_UNCONFIRMED", "stop", "job stop timed out")

    async def _execute_job(
        self,
        job: Job,
        argv: Sequence[str],
        *,
        cwd: str,
        env: Mapping[str, str],
        timeout: float,
        outputs: Sequence[str],
    ) -> tuple[int, dict[str, bytes]] | Failure:
        try:
            # This range owns launch, PID handoff, every poll and collection.
            async with asyncio.timeout(timeout) as scope:
                started = await job.start(argv, cwd=cwd, env=env, timeout=timeout)
                if isinstance(started, Failure):
                    return started
                rc = await self._wait_job(job, timeout)
                if isinstance(rc, Failure):
                    return rc
                return await job.collect(outputs)
        except TimeoutError:
            if not scope.expired():
                # Job 计时器未到期，内层超时不是本层的 JOB_TIMEOUT 回执。
                raise
            return job.outcome_failure or Failure("JOB_TIMEOUT", "job", job.id)

    async def start_service(
        self,
        resource: ResourceHandle,
        *,
        command: CommandSpec,
        port: int,
        ready: Sequence[str],
        services: Mapping[str, str] = {},
        workspace: str | None = None,
    ) -> str | Failure:
        if not ready:
            raise ValueError("service ready probe argv must not be empty")
        job = await self._new_job(resource, "service")
        if isinstance(job, Failure):
            return job
        staged = await self._stage_command(job, command, workspace=workspace, public_dir=None, services=services)
        if isinstance(staged, Failure):
            return staged
        argv, cwd, env = staged
        started = await job.start(argv, cwd=cwd, env=env, timeout=self.budgets.attempt)
        if isinstance(started, Failure):
            return started
        return await self._wait_service_ready(job, port=port, ready=ready, cwd=cwd, env=env)

    @observe_phase("agent/run", failure=Failure)
    async def run_agent(
        self,
        workspace: PreparedWorkspace,
        instruction: str,
        *,
        outputs: Sequence[str] = (),
        settle_on_timeout: bool = False,
    ) -> AgentResult | AgentTimeoutResult | Failure:
        """运行 mini_agent -> 确认进程停止 -> 排空并结算模型会话 -> 快照工作区产物。"""
        validate_file_bindings(outputs)
        job: Job | Failure | None = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.budgets.agent
        phase = "prepare" if settle_on_timeout else "agent"
        try:
            # 一个范围覆盖 worker 准备、运行与报告收集；各 RPC 仍可有更短的超时。
            async with asyncio.timeout_at(deadline) as scope:
                job = await self._new_job(workspace.resource, "agent")
                if isinstance(job, Failure):
                    return job
                environment = await self._capture_tool_environment(workspace)
                if isinstance(environment, Failure):
                    return environment
                prepared = await self._prepare_worker_files(
                    job, workspace, instruction, environment, deadline if settle_on_timeout else None
                )
                if isinstance(prepared, Failure):
                    return prepared

                # 准备和上传不能借用宽限。请求已写定剩余执行预算，只有宿主延长等待收尾回执的时间。
                job_timeout = self.budgets.agent
                if settle_on_timeout:
                    if loop.time() >= deadline:
                        return Failure("AGENT_TIMEOUT", "prepare", job.id)
                    phase = "agent"
                    deadline += min(30.0, self.budgets.request)
                    scope.reschedule(deadline)
                    # 内层命令不能抢先把宿主超时报成 JOB_TIMEOUT。
                    job_timeout = deadline - loop.time() + 5.0
                report = await self._run_worker(job, prepared, job_timeout)
        except TimeoutError:
            if not scope.expired():
                raise
            # 宿主超时无法证明 worker 已经收割工具树，不能补验。
            if isinstance(job, Job):
                return job.stop_failure or job.outcome_failure or Failure("AGENT_TIMEOUT", phase, job.id)
            return Failure("AGENT_TIMEOUT", phase, "agent")

        if isinstance(report, Failure) and not (
            settle_on_timeout and report.code == "AGENT_TIMEOUT" and report.phase == "harness"
        ):
            # 沙箱执行失败或异常退出时尽早返回，让清理流程尽快释放沙箱配额。
            # TODO: 复核 Worker 与 Driver 的结算边界，当前由 Driver 的 execute_trial → settle_trial 兜底结算模型会话。
            return report

        stopped = await self._stop_jobs(kinds={"agent"}, timeout=10.0)
        if isinstance(stopped, Failure):
            return stopped

        # 已确认工具停止，再取得模型会话结算回执，才能放行私有验证材料。
        try:
            await self.ctx.finish_session()
        except ModelSettlementError as exc:
            return Failure("MODEL_UNSETTLED", "model/settle", str(exc))

        snapshots = await self._snapshot_outputs(workspace, outputs)
        if isinstance(snapshots, Failure):
            if isinstance(report, Failure) and snapshots.code == "ARTIFACT_MISSING":
                return report
            return snapshots
        if isinstance(report, Failure):
            return AgentTimeoutResult(report, snapshots)
        return AgentResult(report=report, artifacts=snapshots)

    @observe_phase("service/ready", failure=Failure)
    async def _wait_service_ready(
        self,
        job: Job,
        *,
        port: int,
        ready: Sequence[str],
        cwd: str,
        env: Mapping[str, str],
    ) -> str | Failure:
        """Repeat readiness reads only; service launch remains owned and runs
        once."""
        resource = job.resource
        try:
            async with asyncio.timeout(self.budgets.attempt):
                endpoint = await self.client.resolve_endpoint(resource, port, timeout=self.budgets.request)
                if isinstance(endpoint, Failure):
                    return endpoint

                probe_cmd: str = shell_command(env, ready)
                while True:
                    res = await self.client.exec(
                        resource,
                        probe_cmd,
                        cwd=cwd,
                        timeout=6.0,
                    )
                    if not isinstance(res, Failure) and res.return_code == 0:
                        return endpoint
                    health = await job.check_health()
                    if isinstance(health, Failure):
                        record_job_finished(self.ctx.output_dir, job, asdict(health))
                        return health
                    await asyncio.sleep(1.0)
        except TimeoutError:
            return Failure("SERVICE_NOT_READY", "service", resource.name)

    async def _configure_worker_access(self, job: Job, workspace: str, tool_user: str) -> Failure | None:
        """按需创建受限工具用户、锁紧 0700 私有控制目录，并将公开工作区归属权授予工具用户。"""
        tool_home: str = self.tool_env.get("HOME", f"/home/{tool_user}")
        user_q = shlex.quote(tool_user)
        owner_q = shlex.quote(f"{tool_user}:{tool_user}")
        workspace_q = shlex.quote(workspace)
        check_writable = (
            'test -d "$1"; '
            'for path in "$1" "$1/.git"; do '
            'if [ -d "$path" ]; then '
            'probe=$(mktemp -- "$path/.mini-agent-access.XXXXXX"); rm -- "$probe"; '
            'elif [ -e "$path" ] || [ -L "$path" ]; then test -r "$path"; test -w "$path"; '
            "fi; done"
        )
        init_cmd = (
            f"set -e; id {user_q} >/dev/null 2>&1 || useradd -m -U -d {shlex.quote(tool_home)} {user_q}; "
            f"install -d -m 700 {shlex.join(job_private_dirs(job.directory))}; "
            # 递归授权失败时，只跳过内核用溢出 ID 表示的镜像条目。根目录和其余条目仍须授权。
            f"if ! chown -R -- {owner_q} {workspace_q}; then "
            f"chown -h -- {owner_q} {workspace_q}; "
            "overflow_uid=$(cat /proc/sys/kernel/overflowuid); overflow_gid=$(cat /proc/sys/kernel/overflowgid); "
            f'find {workspace_q} -mindepth 1 ! -uid "$overflow_uid" ! -gid "$overflow_gid" '
            f"-exec chown -h -- {owner_q} {{}} +; "
            "fi; "
            # 工具用户实际能在工作区和 Git 元数据目录写入后，才上传私有 worker 请求。
            + shell_command({}, ("runuser", "-u", tool_user, "--", "sh", "-ec", check_writable, "sh", workspace))
        )
        init_out = await self.client.exec(job.resource, init_cmd, cwd="/tmp", timeout=self.budgets.request)
        if isinstance(init_out, Failure):
            return init_out
        return None if init_out.return_code == 0 else Failure("WORKER_SETUP_FAILED", "worker", init_out.stderr)

    async def _capture_tool_environment(self, workspace: PreparedWorkspace) -> dict[str, str] | Failure:
        """Read the task image's environment before SDK installation or private
        HOME.

        The recipe selects its task environment explicitly. Use a direct client read so full environment values never
        become stdout artifacts or logs; shell_command removes the platform exec token before the capture.
        """
        result = await self.client.exec(
            workspace.resource,
            shell_command({}, self.tool_env_command),
            cwd=workspace.path,
            timeout=self.budgets.request,
        )
        if isinstance(result, Failure):
            return result
        if result.return_code:
            return Failure("TOOL_ENVIRONMENT_FAILED", "prepare", result.stderr[-2000:])
        try:
            environment = dict(entry.split("=", 1) for entry in result.stdout.split("\0") if entry)
        except ValueError as exc:
            return Failure("TOOL_ENVIRONMENT_INVALID", "prepare", str(exc))
        return {**environment, **self.tool_env, "PWD": workspace.path}

    async def _prepare_worker_files(
        self,
        job: Job,
        workspace: PreparedWorkspace,
        instruction: str,
        tool_environment: dict[str, str],
        agent_deadline: float | None,
    ) -> tuple[str, str, str] | Failure:
        """Deploy private credentials/request once.

        The task environment is already captured. Runtime assets were installed through HarnessSpec.install; private
        model keys remain file-backed and are never part of the environment supplied to tools.
        """
        res: ResourceHandle = workspace.resource
        if self.tool_user is not None:
            access_err = await self._configure_worker_access(job, workspace.path, self.tool_user)
        else:
            access_err = await self._mkdir(
                res,
                job_private_dirs(job.directory),
                mode="700",
                code="WORKER_SETUP_FAILED",
                phase="worker",
            )
        if isinstance(access_err, Failure):
            return access_err

        model_cfg: ma.ModelSettings = self.ctx.model
        if model_cfg.api_key_file is not None:
            remote_key: str = f"{job.directory}/model-key"
            up_key = await self.client.upload(
                res,
                remote_key,
                Path(model_cfg.api_key_file).read_bytes(),
                timeout=self.budgets.request,
            )
            if isinstance(up_key, Failure):
                return up_key
            model_cfg = replace(model_cfg, api_key_file=remote_key)

        agent_seconds = self.budgets.agent
        if agent_deadline is not None:
            agent_seconds = agent_deadline - asyncio.get_running_loop().time()
            if agent_seconds <= 0:
                return Failure("AGENT_TIMEOUT", "prepare", job.id)

        worker_req = ma.WorkerRequest(
            workspace=workspace.path,
            instruction=instruction,
            harness=replace(self.harness, install=()),
            model=model_cfg,
            limits=ma.HarnessLimits(
                agent_seconds=agent_seconds,
                request_seconds=(
                    self.budgets.model_request if self.budgets.model_request is not None else self.budgets.request
                ),
                command_seconds=self.budgets.command,
                max_turns=self.max_turns,
            ),
            tool_user=self.tool_user,
            tool_env=tool_environment,
            trace_carrier=otel.current_carrier() if current_observation() else {},
            max_request_body_bytes=self.bridge_max_body_bytes,
            reap_descendants=self.sandbox_cfg.reap_descendants,
        )
        req_path: str = f"{job.directory}/request.json"
        res_path: str = f"{job.directory}/result.json"
        fatal_path: str = f"{job.directory}/worker-fatal.txt"
        up_req = await self.client.upload(
            res,
            req_path,
            json.dumps(asdict(worker_req)).encode(),
            timeout=self.budgets.request,
        )
        if isinstance(up_req, Failure):
            return up_req

        return req_path, res_path, fatal_path

    async def _run_worker(
        self, job: Job, prepared: tuple[str, str, str], job_timeout: float
    ) -> ma.AgentReport | Failure:
        req_path, res_path, fatal_path = prepared
        observation = current_observation()
        worker_env = dict(self.harness.env)
        if observation is not None and observation.directory is not None:
            worker_env["MINI_AGENT_OBSERVABILITY"] = "1"
        try:
            job_out = await self._run_job(
                job,
                (
                    self.harness.python,
                    "-I",
                    "-m",
                    "mini_agent.worker",
                    "--request",
                    req_path,
                    "--result",
                    res_path,
                    "--fatal",
                    fatal_path,
                ),
                cwd=job.directory,
                env=worker_env,
                timeout=job_timeout,
                outputs=(),
            )
            if isinstance(job_out, Failure):
                return job_out
            job_rc, _ = job_out
            return await self._collect_worker_report(
                job, job_rc, res_path=res_path, fatal_path=fatal_path, timeout=self.budgets.request
            )
        except BaseException as exc:
            if not isinstance(exc, asyncio.CancelledError) and not (
                isinstance(exc, BaseExceptionGroup) and exc.subgroup(asyncio.CancelledError) is not None
            ):
                raise
            # 原 Job 已交回取消及停止错误，退出 Runtime 前仍收回 worker 的 fatal 回执。
            diagnostic, deferred = await finish_owned(
                asyncio.create_task(
                    self._collect_worker_diagnostic(
                        job, job.wait_return_code, fatal_path=fatal_path, timeout=self.budgets.request
                    )
                )
            )
            errors = [error for error in (exc, deferred, diagnostic) if isinstance(error, BaseException)]
            if isinstance(diagnostic, Failure):
                logger.warning(
                    "Worker diagnostic unavailable sid=%s job=%s: %s", self.ctx.session_id, job.id, diagnostic
                )
            # fatal 只说明 worker 独立故障，不能覆盖宿主取消或原停止错误。
            raise errors[0] if len(errors) == 1 else BaseExceptionGroup("worker cancellation and diagnostics", errors)

    async def _collect_worker_report(
        self,
        job: Job,
        job_rc: int,
        *,
        res_path: str,
        fatal_path: str,
        timeout: float,
    ) -> ma.AgentReport | Failure:
        """按 worker-fatal.txt -> 非零退出码 -> result.json 顺序收集报告；崩溃默认落盘诊断并转单样本
        Failure。"""
        diagnostic = await self._collect_worker_diagnostic(job, job_rc, fatal_path=fatal_path, timeout=timeout)
        if isinstance(diagnostic, WorkerCrashError):
            if self.ctx.fail_fast or self.fail_fast_on_worker_crash:
                raise diagnostic
            logger.error("sid=%s %s", self.ctx.session_id, diagnostic)
            return Failure("WORKER_CRASH", "worker", str(diagnostic).partition("\n")[0])
        if isinstance(diagnostic, Failure):
            return diagnostic

        payload = await self.client.download(job.resource, res_path, timeout=timeout)
        if isinstance(payload, Failure):
            return payload
        if payload is None:
            return Failure("RESULT_MISSING", "worker", job.id)
        envelope = ma.decode_worker_envelope(payload)
        record_worker_observation(envelope.observation, job_id=job.id, sandbox_id=job.resource.id)
        phases = decode_worker_observation(envelope.observation) if envelope.observation else None
        self.agent_timing = {}
        for row in phases or ():
            if row["phase"] == "worker/harness/run" and row.get("status") == "completed":
                self.agent_timing["agent_run_time"] = row["duration_s"]
            if row["phase"] == "worker/model/request":
                self.agent_timing["model_request_s"] = (
                    self.agent_timing.get("model_request_s", 0.0) + row["duration_s"]
                )
        if isinstance(envelope.result, ma.AgentReport):
            self.observed_request_ids = envelope.result.observed_request_ids
        return envelope.result

    async def _collect_worker_diagnostic(
        self, job: Job, job_rc: int | None, *, fatal_path: str, timeout: float
    ) -> WorkerCrashError | Failure | None:
        # 只用取消前已收取的退出码判故障；主动停止后的非零 rc 仅作诊断展示。
        fatal_bytes = await self.client.download(job.resource, fatal_path, timeout=timeout)
        if isinstance(fatal_bytes, bytes) or (job_rc is not None and job_rc != 0):
            if isinstance(fatal_bytes, bytes):
                diag_text: str = fatal_bytes.decode(errors="replace")
            else:
                diag_text = await job.diagnostic()
            diag_file: Path = self.ctx.output_dir / f"worker-{job.id}.fatal.txt"
            known_rc = job_rc if job_rc is not None else job.return_code
            msg = f"WORKER_CRASH ({job.id}, exit={known_rc})"
            try:
                diag_file.write_text(f"exit={known_rc}\n{diag_text}")
            except OSError as exc:
                logger.warning("Worker diagnostic write failed sid=%s job=%s: %s", self.ctx.session_id, job.id, exc)
            else:
                msg += f"; see {diag_file}"
            # 已读到 fatal 或真实非零退出码，保留原诊断；取消路径不在这里降级。
            return WorkerCrashError(f"{msg}\n{diag_text}")
        return fatal_bytes if isinstance(fatal_bytes, Failure) else None

    @observe_phase("artifacts/snapshot", failure=Failure)
    async def _snapshot_outputs(
        self, workspace: PreparedWorkspace, outputs: Sequence[str]
    ) -> dict[str, str] | Failure:
        files, hashes = {}, {}
        for src in outputs:
            blob = await self.client.download(
                workspace.resource, f"{workspace.path}/{src}", timeout=self.budgets.request
            )
            if isinstance(blob, Failure):
                return blob
            if blob is None:
                return Failure("ARTIFACT_MISSING", "snapshot", src)
            dest = self.ctx.output_dir / "snapshot" / src
            dest.parent.mkdir(exist_ok=True, parents=True)
            dest.write_bytes(blob)
            files[src], hashes[src] = str(dest), hashlib.sha256(blob).hexdigest()
        if outputs:
            (self.ctx.output_dir / "snapshot_sha256.json").write_text(json.dumps(hashes))
        return files

    @observe_job
    async def _run_job(
        self,
        job: Job,
        argv: Sequence[str],
        *,
        cwd: str,
        env: Mapping[str, str],
        timeout: float,
        outputs: Sequence[str],
    ) -> tuple[int, dict[str, bytes]] | Failure:
        execution_error = None
        try:
            outcome = await self._execute_job(job, argv, cwd=cwd, env=env, timeout=timeout, outputs=outputs)
            if isinstance(outcome, Failure):
                outcome = job.record_failure(outcome)
        except BaseException as exc:
            execution_error = exc
        finally:
            stopped, deferred = await finish_owned(asyncio.create_task(job.stop_on_exit(timeout=10)))
        if isinstance(stopped, Failure):
            # 等待停止期间即使收到取消，也要把未确认停止交给宿主计时器。
            job.stop_failure = stopped
        stop_error = stopped if isinstance(stopped, BaseException) else None
        # 已收到执行、停止等待和原停止三份结果，独立停止错误不能覆盖取消。
        errors = [error for error in (execution_error, deferred, stop_error) if error is not None]
        if errors:
            raise errors[0] if len(errors) == 1 else BaseExceptionGroup("job execution and stop", errors)
        if isinstance(outcome, Failure) and isinstance(stopped, Failure) and stopped.code == "STOP_UNCONFIRMED":
            logger.warning(
                "Sandbox job sid=%s job=%s native_command_id=%s: %s followed by %s",
                self.ctx.session_id,
                job.id,
                job.command_id,
                outcome,
                stopped,
            )
        return stopped if isinstance(stopped, Failure) else outcome

    async def _wait_job(self, job: Job, timeout: float) -> int | Failure:
        """Runtime owns cross-service health; Job owns its original command.

        A failed service can end this wait. Cancelling a waiter does not certify that its command stopped; the
        lifecycle owner still performs cleanup.
        """
        """Runtime owns service linkage; a Job only observes its own
        command."""
        waiting = asyncio.create_task(job.wait(timeout))
        try:
            while True:
                for service in self._jobs:
                    if service.kind != "service":
                        continue
                    health = await service.check_health()
                    if isinstance(health, Failure):
                        record_job_finished(self.ctx.output_dir, service, asdict(health))
                        return job.record_failure(health)
                done, _ = await asyncio.wait({waiting}, timeout=1.0)
                if done:
                    return waiting.result()
        finally:
            if not waiting.done():
                waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)


def validate_file_bindings(sources, targets=(), command: CommandSpec | None = None):
    targets = set(targets)
    for name in [*sources, *targets]:
        path = PurePosixPath(name)
        if name in {"", "."} or path.is_absolute() or ".." in path.parts or str(path) != name:
            raise ValueError(f"expected canonical relative file: {name!r}")
    if not targets:
        return
    if command is None:
        raise ValueError("a grader command is required for input destinations")
    static_files = set(command["files"])
    static_dirs: set[str] = set()
    if command["bundle"] is not None:
        with tarfile.open(command["bundle"]) as bundle:
            for member in bundle:
                paths = static_dirs if member.isdir() else static_files
                paths.add(str(PurePosixPath(member.name)))
    for dst in targets:
        if (
            dst in static_files
            or dst in static_dirs
            or any(path.startswith(dst + "/") for path in static_dirs)
            or any(
                other != dst and (other.startswith(dst + "/") or dst.startswith(other + "/"))
                for other in static_files | targets
            )
        ):
            raise ValueError(f"file binding collides at {dst}")
