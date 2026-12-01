"""One Attempt owns every pending sandbox creation and deletion."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import shlex
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from types import TracebackType
from typing import Literal, Mapping, Sequence
from uuid import uuid4

import mini_agent as ma
from mini_agent import Failure

from xtuner.v1.rl.agent_loop.trial_agent_loop.observation import (
    observe_job,
    record_job_finished,
    record_worker_observation,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import (
    EnvGatewayClient,
    OpenSandboxClient,
    make_sandbox_client,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.jobs import DetachedJob, Job, JobKind, NativeJob, shell_command
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import (
    AgentResult,
    CmdArg,
    CommandSpec,
    GradeEvidence,
    PreparedWorkspace,
    ResourceHandle,
    SandboxConfig,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, ResourceSpec, TrialContext, resolve_resources
from xtuner.v1.rl.observability import current_observation, observe_phase
from xtuner.v1.rl.utils.async_utils import finish_owned


logger = logging.getLogger(__name__)


@dataclass
class _CreateEntry:
    op_id: str
    token: str
    resources: ResourceSpec
    sandbox_id: str | None = None
    url: str = ""
    task: asyncio.Task[ResourceHandle | Failure] | None = None


class SandboxRuntime:
    def __init__(
        self,
        *,
        ctx: TrialContext,
        sandbox_cfg: SandboxConfig,
        default_resources: ResourceSpec,
        harness: ma.HarnessSpec,
        max_turns: int | None,
        tool_user: str | None,
        tool_env: dict[str, str],
        fail_fast_on_worker_crash: bool = False,
        tool_env_command: Sequence[str] = ("env", "-0"),
    ) -> None:
        self.ctx: TrialContext = ctx
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        self.budgets: Budgets = ctx.budgets
        # Attempt 总超时由父端控制；本进程只使用阶段时长，退出清理另用 cleanup。
        self.sandbox_cfg: SandboxConfig = sandbox_cfg
        self.default_resources: ResourceSpec = default_resources
        self.harness: ma.HarnessSpec = harness
        self.max_turns: int | None = max_turns
        self.tool_user: str | None = tool_user
        self.tool_env: dict[str, str] = dict(tool_env)
        self.tool_env_command = tuple(tool_env_command)
        self.fail_fast_on_worker_crash: bool = fail_fast_on_worker_crash
        self.client: OpenSandboxClient | EnvGatewayClient = make_sandbox_client(sandbox_cfg, ctx.session_id)
        if sandbox_cfg.command_mode == "native" and not isinstance(self.client, OpenSandboxClient):
            raise ValueError("This backend does not provide native command IDs")
        self._job_type = NativeJob if sandbox_cfg.command_mode == "native" else DetachedJob
        self._creates: dict[str, _CreateEntry] = {}
        self._jobs: list[Job] = []
        self._closing: bool = False

    async def __aenter__(self) -> SandboxRuntime:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> Literal[False]:
        # 无论正常返回、超时还是连续取消，均用 finish_owned 完整执行容器删除与客户端收尾。
        close_res, deferred_cancel = await finish_owned(asyncio.create_task(self._close()))
        if isinstance(close_res, BaseException):
            raise close_res
        if deferred_cancel is not None:
            raise deferred_cancel
        return False

    @observe_phase("sandbox/acquire", failure=Failure)
    async def acquire(
        self,
        name: str,
        *,
        image: str,
        ports: Sequence[int] = (),
        resources: ResourceSpec | None = None,
    ) -> ResourceHandle | Failure:
        if self._closing:
            raise asyncio.CancelledError()
        if name not in self._creates:
            effective_res: ResourceSpec = resolve_resources(resources, self.default_resources)
            entry = _CreateEntry(op_id=uuid4().hex, token=secrets.token_hex(16), resources=effective_res)
            self._creates[name] = entry  # 先登记账本再发 POST（防 F1 孤儿资源）
            entry.task = asyncio.create_task(self._acquire_one(name, entry, image, tuple(ports)))
        task = self._creates[name].task
        assert task is not None
        return await asyncio.shield(task)

    async def _acquire_one(
        self,
        name: str,
        entry: _CreateEntry,
        image: str,
        ports: tuple[int, ...],
    ) -> ResourceHandle | Failure:
        observation = current_observation()
        if observation:
            observation.emit("resource_create_started", operation_id=entry.op_id, resource_name=name, image=image)
        created = await self.client.create(
            image=image,
            ports=ports,
            resources=entry.resources,
            ttl=self.budgets.sandbox_ttl,
            token=entry.token,
            op_id=entry.op_id,
            timeout=self.budgets.create_rpc,
        )
        if observation:
            observation.emit(
                "resource_create_finished",
                operation_id=entry.op_id,
                resource_name=name,
                image=image,
                status=("failed" if created.code in {"CREATE_REJECTED", "RESOURCE_RATE_LIMITED"} else "unknown")
                if isinstance(created, Failure)
                else "known",
                sandbox_id=None if isinstance(created, Failure) else created[0],
                error=asdict(created) if isinstance(created, Failure) else None,
            )
        if isinstance(created, Failure):
            return created
        sid, url = created
        entry.sandbox_id = sid  # 拿到 ID 立刻写回账本，之后即使取消也会被 _close 删除
        entry.url = url
        if self._closing:
            return Failure("CANCELLED", "create", name)
        handle = ResourceHandle(name=name, id=sid, url=url, token=entry.token)
        err = await self.client.wait_ready(handle, timeout=self.budgets.attempt)
        return err if isinstance(err, Failure) else handle

    @observe_phase("sandbox/cleanup")
    async def _close(self) -> None:
        """远端清理共用独立 cleanup 超时；连接关闭另限 2 秒，未确认释放的资源交给 TTL。"""
        self._closing = True
        creates = [e.task for e in self._creates.values() if e.task is not None]
        deletions: dict[str, asyncio.Task[Failure | None]] = {}
        errors: list[str] = []
        try:
            # 创建交接与所有删除共用一个范围，不逐项重新计时或分配剩余秒数。
            async with asyncio.timeout(self.budgets.cleanup):
                await self._drain_pending_creates(creates)
                await self._delete_known_resources(deletions)
        except TimeoutError:
            errors.append("sandbox cleanup timed out")
        finally:
            owned = [*creates, *deletions.values()]
            for task in owned:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*owned, return_exceptions=True)
            await asyncio.gather(*(job.close() for job in self._jobs), return_exceptions=True)
            try:
                async with asyncio.timeout(2.0):
                    await self.client.aclose()
            except Exception as exc:
                errors.append(f"aclose: {type(exc).__name__}: {exc}")

        self._report_cleanup(deletions, errors)

    async def _drain_pending_creates(self, creates) -> None:
        """Wait for late IDs before deleting; never replay a creation POST.

        Known IDs no longer need readiness polling. Unknown creations get only
        their handoff budget inside the same outer cleanup deadline; cancelled
        originals remain in the ledger for the unresolved-operation report.
        """
        in_flight = []
        for e in self._creates.values():
            if e.task is None or e.task.done():
                continue
            if e.sandbox_id is not None:
                e.task.cancel()  # 已有 ID，不必继续等待 ready。
            else:
                in_flight.append(e.task)
        if in_flight:
            await asyncio.wait(in_flight, timeout=self.budgets.create_rpc)
        for task in creates:
            if not task.done():
                task.cancel()
        await asyncio.gather(*creates, return_exceptions=True)

    async def _delete_known_resources(self, deletions) -> None:
        """Record every deletion task before awaiting the concurrent batch.

        The caller owns this dictionary even if the outer deadline cancels this
        wait, so partial receipts cannot disappear from the final cleanup facts.
        """
        # 并发删除，单个慢资源不占尽其他资源的清理机会。
        deletions.update(
            {
                e.sandbox_id: asyncio.create_task(self.client.delete(e.sandbox_id, timeout=self.budgets.cleanup))
                for e in self._creates.values()
                if e.sandbox_id is not None
            }
        )
        await asyncio.gather(*deletions.values(), return_exceptions=True)

    def _report_cleanup(self, deletions, errors) -> None:
        """Only confirmed deletes enter deleted_ids; client close cannot certify them."""
        confirmed: set[str] = set()
        for sid, task in deletions.items():
            if task.cancelled():
                continue
            exc = task.exception()
            if exc is not None:
                errors.append(f"delete({sid}): {type(exc).__name__}: {exc}")
            elif task.result() is None:
                confirmed.add(sid)
        remaining_ids = [
            e.sandbox_id for e in self._creates.values() if e.sandbox_id is not None and e.sandbox_id not in confirmed
        ]
        # A definitive rejection cannot have created a sandbox. Keep true
        # transport/5xx uncertainty visible in both JSON and the event journal.
        rejected = {
            e.op_id
            for e in self._creates.values()
            if e.task is not None
            and e.task.done()
            and not e.task.cancelled()
            and e.task.exception() is None
            and isinstance(e.task.result(), Failure)
            and e.task.result().code in {"CREATE_REJECTED", "RESOURCE_RATE_LIMITED"}
        }
        (self.ctx.output_dir / "cleanup.json").write_text(
            json.dumps(
                {
                    "applied_resources": {name: e.resources.to_dict() for name, e in self._creates.items()},
                    "remaining_ids": remaining_ids,
                    "unresolved_creates": {
                        name: e.op_id
                        for name, e in self._creates.items()
                        if e.sandbox_id is None and e.op_id not in rejected
                    },
                    "errors": errors,
                }
            )
        )
        observation = current_observation()
        if observation:
            observation.emit(
                "cleanup_finished",
                deleted_ids=sorted(confirmed),
                remaining_ids=remaining_ids,
                unknown_creates=[
                    e.op_id for e in self._creates.values() if e.sandbox_id is None and e.op_id not in rejected
                ],
                errors=errors,
                diagnostic_path=str(self.ctx.output_dir / "cleanup.json"),
            )
        if remaining_ids or errors:
            logger.warning(
                "Sandbox cleanup incomplete (relies on sandbox_ttl=%ss): session=%s remaining=%s errors=%s",
                self.budgets.sandbox_ttl,
                self.ctx.session_id,
                remaining_ids,
                errors,
            )

    @observe_phase("workspace/prepare", failure=Failure)
    async def prepare(
        self,
        resource: ResourceHandle,
        *,
        workspace: str,
        public_bundle: str | None = None,
        setup: CommandSpec | None = None,
        services: Mapping[str, str] = {},
    ) -> PreparedWorkspace | Failure:
        if setup is None:
            if public_bundle is not None:
                raise ValueError("setup=None requires public_bundle=None")
            ws_err = await self._ensure_workspace_exists(resource, workspace)
            if isinstance(ws_err, Failure):
                return ws_err
            return PreparedWorkspace(resource, workspace)

        job = self._new_job(resource, "setup")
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
    ) -> GradeEvidence | Failure:
        job = self._new_job(resource, "grader")
        staged = await self._stage_command(
            job,
            command,
            workspace=workspace,
            public_dir=None,
            services=services,
        )
        if isinstance(staged, Failure):
            return staged
        argv, cwd, env = staged
        job_out = await self._run_job(job, argv, cwd=cwd, env=env, timeout=self.budgets.verifier, outputs=outputs)
        if isinstance(job_out, Failure):
            return job_out
        rc, files = job_out
        return GradeEvidence(return_code=rc, files=files)

    async def _ensure_workspace_exists(self, resource: ResourceHandle, workspace: str) -> Failure | None:
        """无 setup 命令时确认任务镜像内已预置目标工作区目录。"""
        chk = await self.client.exec(
            resource,
            f"test -d {shlex.quote(workspace)}",
            cwd="/tmp",
            timeout=self.budgets.command or 300.0,
        )
        if isinstance(chk, Failure):
            return chk
        return None if chk.return_code == 0 else Failure("WORKSPACE_MISSING", "setup", workspace)

    def _new_job(self, resource: ResourceHandle, kind: JobKind) -> Job:
        if self._closing:
            raise asyncio.CancelledError()
        jid: str = uuid4().hex
        rec = self._job_type(
            id=jid,
            resource=resource,
            kind=kind,
            directory=f"/private/jobs/{jid}",
            client=self.client,
            budgets=self.budgets,
            output_dir=self.ctx.output_dir,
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
    ) -> tuple[list[str], str, dict[str, str]] | Failure:
        resolved = self.resolve_command(job, command, workspace=workspace, public_dir=public_dir, services=services)
        failure = await self.stage_command_materials(job, command)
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

    async def stage_command_materials(self, job: Job, command: CommandSpec) -> Failure | None:
        """Stage once after all RuntimeRefs resolve; failed uploads are not replayed.

        Private grader callers still own the tool/model barrier before invoking
        this method. It does not grant permission to upload private materials.
        """
        task_dir = f"{job.directory}/task"
        result_dir = f"{job.directory}/results"
        all_dirs: list[str] = list(
            dict.fromkeys(
                (
                    "/private",
                    "/private/jobs",
                    job.directory,
                    task_dir,
                    result_dir,
                    *(str(PurePosixPath(f"{task_dir}/{rel_target}").parent) for rel_target in command["files"]),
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

        return None

    @observe_phase("runtime/upload_unpack", failure=Failure)
    async def _unpack_bundle(self, resource: ResourceHandle, host_tar: str, dest_dir: str) -> Failure | None:
        remote_tar: str = f"/tmp/{uuid4().hex}.tar"
        up = await self.client.upload(resource, remote_tar, Path(host_tar).read_bytes(), timeout=self.budgets.request)
        if isinstance(up, Failure):
            return up
        unpack_cmd: str = (
            f"mkdir -p {shlex.quote(dest_dir)} && "
            f"tar -xf {shlex.quote(remote_tar)} -C {shlex.quote(dest_dir)} && "
            f"rm -f {shlex.quote(remote_tar)}"
        )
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
            async with asyncio.timeout(timeout):
                started = await job.start(argv, cwd=cwd, env=env, timeout=timeout)
                if isinstance(started, Failure):
                    return started
                rc = await self._wait_job(job, timeout)
                if isinstance(rc, Failure):
                    return rc
                return await job.collect(outputs)
        except TimeoutError:
            return Failure("JOB_TIMEOUT", "job", job.id)

    async def start_service(
        self,
        resource: ResourceHandle,
        *,
        command: CommandSpec,
        port: int,
        ready: Sequence[str],
        services: Mapping[str, str] = {},
    ) -> str | Failure:
        if not ready:
            raise ValueError("service ready probe argv must not be empty")
        job = self._new_job(resource, "service")
        staged = await self._stage_command(job, command, workspace=None, public_dir=None, services=services)
        if isinstance(staged, Failure):
            return staged
        argv, cwd, env = staged
        started = await job.start(argv, cwd=cwd, env=env, timeout=self.budgets.attempt)
        if isinstance(started, Failure):
            return started
        return await self._wait_service_ready(resource, port=port, ready=ready, cwd=cwd, env=env)

    @observe_phase("agent/run", failure=Failure)
    async def run_agent(
        self,
        workspace: PreparedWorkspace,
        instruction: str,
        *,
        outputs: Sequence[str] = (),
    ) -> AgentResult | Failure:
        """运行 mini_agent -> 确认进程停止 -> 排空并结算模型会话 -> 快照工作区产物。"""
        job = self._new_job(workspace.resource, "agent")
        try:
            # 一个范围覆盖 worker 准备、运行与报告收集；各 RPC 仍可有更短的超时。
            async with asyncio.timeout(self.budgets.agent):
                report = await self._run_worker(job, workspace, instruction)
        except TimeoutError:
            return Failure("AGENT_TIMEOUT", "agent", job.id)
        if isinstance(report, Failure):
            return report

        stopped = await self._stop_jobs(kinds={"agent"}, timeout=10.0)
        if isinstance(stopped, Failure):
            return stopped

        # 在投放任何私有验证材料前，先结算模型会话（确保不再接收该会话的新模型请求）。
        await self.ctx.finish_session()

        snapshots = await self._snapshot_outputs(workspace, outputs)
        if isinstance(snapshots, Failure):
            return snapshots
        return AgentResult(report=report, artifacts=snapshots)

    @observe_phase("service/ready", failure=Failure)
    async def _wait_service_ready(
        self,
        resource: ResourceHandle,
        *,
        port: int,
        ready: Sequence[str],
        cwd: str,
        env: Mapping[str, str],
    ) -> str | Failure:
        """Repeat readiness reads only; service launch remains owned and runs once."""
        """解析对外服务地址并轮询服务容器内的就绪探测命令。"""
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
                    await asyncio.sleep(1.0)
        except TimeoutError:
            return Failure("SERVICE_NOT_READY", "service", resource.name)

    async def _configure_worker_access(self, job: Job, workspace: str, tool_user: str) -> Failure | None:
        """按需创建受限工具用户、锁紧 0700 私有控制目录，并将公开工作区归属权授予工具用户。"""
        tool_home: str = self.tool_env.get("HOME", f"/home/{tool_user}")
        user_q: str = shlex.quote(tool_user)
        init_cmd: str = (
            f"set -e; id {user_q} >/dev/null 2>&1 || useradd -m -U -d {shlex.quote(tool_home)} {user_q}; "
            f"install -d -m 700 /private /private/jobs {shlex.quote(job.directory)}; "
            f"chown -R {shlex.quote(f'{tool_user}:{tool_user}')} {shlex.quote(workspace)}"
        )
        init_out = await self.client.exec(job.resource, init_cmd, cwd="/tmp", timeout=self.budgets.request)
        if isinstance(init_out, Failure):
            return init_out
        return None if init_out.return_code == 0 else Failure("WORKER_SETUP_FAILED", "worker", init_out.stderr)

    async def _capture_tool_environment(self, workspace: PreparedWorkspace) -> dict[str, str] | Failure:
        """Read the task image's environment before SDK installation or private HOME.

        The recipe selects its task environment explicitly. Use a direct client
        read so full environment values never become stdout artifacts or logs;
        shell_command removes the platform exec token before the capture.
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
    ) -> tuple[str, str, str] | Failure:
        """Deploy the offline runtime and private credentials/request once.

        The task environment is already captured. Private model keys remain
        file-backed and are never part of the environment supplied to tools.
        """
        res: ResourceHandle = workspace.resource
        if self.harness.runtime_archive is not None:
            installed = await self._unpack_bundle(res, self.harness.runtime_archive, self.harness.runtime_dir)
            if isinstance(installed, Failure):
                return installed

        if self.tool_user is not None:
            access_err = await self._configure_worker_access(job, workspace.path, self.tool_user)
        else:
            access_err = await self._mkdir(
                res,
                ("/private", "/private/jobs", job.directory),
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

        worker_req = ma.WorkerRequest(
            workspace=workspace.path,
            instruction=instruction,
            harness=self.harness,
            model=model_cfg,
            limits=ma.HarnessLimits(
                agent_seconds=self.budgets.agent,
                request_seconds=(
                    self.budgets.model_request if self.budgets.model_request is not None else self.budgets.request
                ),
                command_seconds=self.budgets.command,
                max_turns=self.max_turns,
            ),
            tool_user=self.tool_user,
            tool_env=tool_environment,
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
        self,
        job: Job,
        workspace: PreparedWorkspace,
        instruction: str,
    ) -> ma.AgentReport | Failure:
        environment = await self._capture_tool_environment(workspace)
        if isinstance(environment, Failure):
            return environment
        prepared = await self._prepare_worker_files(job, workspace, instruction, environment)
        if isinstance(prepared, Failure):
            return prepared
        req_path, res_path, fatal_path = prepared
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
            env={**self.harness.env, **({"MINI_AGENT_OBSERVABILITY": "1"} if current_observation() else {})},
            timeout=self.budgets.agent,
            outputs=(),
        )
        if isinstance(job_out, Failure):
            return job_out
        job_rc, _ = job_out
        return await self._collect_worker_report(
            job, job_rc, res_path=res_path, fatal_path=fatal_path, timeout=self.budgets.request
        )

    async def _collect_worker_report(
        self,
        job: Job,
        job_rc: int,
        *,
        res_path: str,
        fatal_path: str,
        timeout: float,
    ) -> ma.AgentReport | Failure:
        """按 worker-fatal.txt -> 非零退出码 -> result.json 顺序收集报告；崩溃默认落盘诊断并转单样本 Failure。"""
        fatal_bytes = await self.client.download(job.resource, fatal_path, timeout=timeout)
        if isinstance(fatal_bytes, bytes) or job_rc != 0:
            if isinstance(fatal_bytes, bytes):
                diag_text: str = fatal_bytes.decode(errors="replace")
            else:
                diag_text = await job.diagnostic()
            diag_file: Path = self.ctx.output_dir / f"worker-{job.id}.fatal.txt"
            diag_file.write_text(f"exit={job_rc}\n{diag_text}")
            msg: str = f"WORKER_CRASH ({job.id}, exit={job_rc}); see {diag_file}"
            if self.fail_fast_on_worker_crash:
                raise RuntimeError(f"{msg}\n{diag_text}")
            return Failure("WORKER_CRASH", "worker", msg)
        if isinstance(fatal_bytes, Failure):
            return fatal_bytes

        payload = await self.client.download(job.resource, res_path, timeout=timeout)
        if isinstance(payload, Failure):
            return payload
        if payload is None:
            return Failure("RESULT_MISSING", "worker", job.id)
        envelope = ma.decode_worker_envelope(payload)
        record_worker_observation(envelope.observation, job_id=job.id, sandbox_id=job.resource.id)
        return envelope.result

    @observe_phase("artifacts/snapshot", failure=Failure)
    async def _snapshot_outputs(
        self,
        workspace: PreparedWorkspace,
        outputs: Sequence[str],
    ) -> dict[str, str] | Failure:
        """在工具彻底退出后，把声明的工作区产物快照拉回宿主机尝试目录。"""
        snapshots: dict[str, str] = {}
        for rel_out in outputs:
            content = await self.client.download(
                workspace.resource,
                f"{workspace.path}/{rel_out}",
                timeout=self.budgets.request,
            )
            if isinstance(content, Failure):
                return content
            if content is None:
                return Failure("ARTIFACT_MISSING", "snapshot", rel_out)
            host_file: Path = self.ctx.output_dir / "snapshot" / rel_out
            host_file.parent.mkdir(parents=True, exist_ok=True)
            host_file.write_bytes(content)
            snapshots[rel_out] = str(host_file)
        return snapshots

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
        cancelled: asyncio.CancelledError | None = None
        outcome: tuple[int, dict[str, bytes]] | Failure | None = None
        try:
            outcome = await self._execute_job(job, argv, cwd=cwd, env=env, timeout=timeout, outputs=outputs)
        except asyncio.CancelledError as exc:
            cancelled = exc
        finally:
            stopped, deferred = await finish_owned(asyncio.create_task(job.stop_on_exit(timeout=10)))
            if isinstance(stopped, BaseException):
                raise stopped
            if isinstance(stopped, Failure):
                outcome = stopped
            cancelled = cancelled or deferred
        if cancelled is not None:
            raise cancelled
        assert outcome is not None
        return outcome

    async def _wait_job(self, job: Job, timeout: float) -> int | Failure:
        """Runtime owns cross-service health; Job owns its original command.

        A failed service can end this wait. Cancelling a waiter does not certify
        that its command stopped; the lifecycle owner still performs cleanup.
        """
        """Runtime owns service linkage; a Job only observes its own command."""
        waiting = asyncio.create_task(job.wait(timeout))
        try:
            while True:
                for service in self._jobs:
                    if service.kind != "service":
                        continue
                    health = await service.check_health()
                    if isinstance(health, Failure):
                        record_job_finished(self.ctx.output_dir, service, asdict(health))
                        return health
                done, _ = await asyncio.wait({waiting}, timeout=1.0)
                if done:
                    return waiting.result()
        finally:
            if not waiting.done():
                waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)
