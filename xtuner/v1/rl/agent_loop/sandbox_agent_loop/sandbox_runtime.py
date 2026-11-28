"""One Attempt owns every pending sandbox creation and deletion."""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
import shlex
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from time import monotonic
from types import TracebackType
from typing import Literal, Mapping, Sequence, TypeAlias
from uuid import uuid4

import httpx
import mini_agent as ma
from mini_agent import Failure

from xtuner.v1.rl.observability import current_observation, observed_phase
from xtuner.v1.rl.utils.async_utils import finish_owned

from .attempt import (
    AgentResult,
    AttemptCtx,
    Budgets,
    CmdArg,
    CommandSpec,
    GradeEvidence,
    PreparedWorkspace,
    ResourceHandle,
    ResourceSpec,
    SandboxConfig,
    resolve_resources,
)
from .observation import observe_job, record_artifact
from .process_monitor import observe_process
from .sandbox_client import EnvGatewayClient, OpenSandboxClient, OpenSandboxCommands, make_sandbox_client


JobKind: TypeAlias = Literal["setup", "service", "agent", "grader"]
logger = logging.getLogger(__name__)


@dataclass
class _CreateEntry:
    op_id: str
    token: str
    resources: ResourceSpec
    sandbox_id: str | None = None
    url: str = ""
    task: asyncio.Task[ResourceHandle | Failure] | None = None


@dataclass
class _NativeJob:
    commands: OpenSandboxCommands
    launch: asyncio.Task[str | Failure]
    command_id: str | None = None
    terminal: bool = False
    output: dict[str, str] | None = None


@dataclass
class _JobRecord:
    id: str
    resource: ResourceHandle
    kind: JobKind
    directory: str
    native: _NativeJob | None = None
    return_code: int | None = None
    artifact_paths: dict[str, str] = field(default_factory=dict)
    artifact_errors: dict[str, str] = field(default_factory=dict)


class SandboxRuntime:
    def __init__(
        self,
        *,
        ctx: AttemptCtx,
        sandbox_cfg: SandboxConfig,
        default_resources: ResourceSpec,
        harness: ma.HarnessSpec,
        max_turns: int | None,
        tool_user: str | None,
        tool_env: dict[str, str],
        fail_fast_on_worker_crash: bool = False,
    ) -> None:
        self.ctx: AttemptCtx = ctx
        ctx.output_dir.mkdir(parents=True, exist_ok=True)
        self.budgets: Budgets = ctx.budgets
        # Attempt 总超时由父端控制；本进程只使用阶段时长，退出清理另用 cleanup。
        self.sandbox_cfg: SandboxConfig = sandbox_cfg
        self.default_resources: ResourceSpec = default_resources
        self.harness: ma.HarnessSpec = harness
        self.max_turns: int | None = max_turns
        self.tool_user: str | None = tool_user
        self.tool_env: dict[str, str] = dict(tool_env)
        self.fail_fast_on_worker_crash: bool = fail_fast_on_worker_crash
        self.client: OpenSandboxClient | EnvGatewayClient = make_sandbox_client(sandbox_cfg, ctx.session_id)
        if sandbox_cfg.command_mode == "native" and not isinstance(self.client, OpenSandboxClient):
            raise ValueError("This backend does not provide native command IDs")
        self._creates: dict[str, _CreateEntry] = {}
        self._jobs: list[_JobRecord] = []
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

    @observed_phase("sandbox/acquire", failure=Failure)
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
                status=("failed" if created.code == "CREATE_REJECTED" else "unknown")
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

    @observed_phase("sandbox/cleanup")
    async def _close(self) -> None:
        """远端清理共用独立 cleanup 超时；连接关闭另限 2 秒，未确认释放的资源交给 TTL。"""
        self._closing = True
        creates = [e.task for e in self._creates.values() if e.task is not None]
        deletions: dict[str, asyncio.Task[Failure | None]] = {}
        errors: list[str] = []
        try:
            # 创建交接与所有删除共用一个范围，不逐项重新计时或分配剩余秒数。
            async with asyncio.timeout(self.budgets.cleanup):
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

                # 并发删除，单个慢资源不占尽其他资源的清理机会。
                deletions = {
                    e.sandbox_id: asyncio.create_task(self.client.delete(e.sandbox_id, timeout=self.budgets.cleanup))
                    for e in self._creates.values()
                    if e.sandbox_id is not None
                }
                await asyncio.gather(*deletions.values(), return_exceptions=True)
        except TimeoutError:
            errors.append("sandbox cleanup timed out")
        finally:
            launches = [job.native.launch for job in self._jobs if job.native is not None]
            owned = [*creates, *deletions.values(), *launches]
            for task in owned:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*owned, return_exceptions=True)
            try:
                async with asyncio.timeout(2.0):
                    await self.client.aclose()
            except Exception as exc:
                errors.append(f"aclose: {type(exc).__name__}: {exc}")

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
        (self.ctx.output_dir / "cleanup.json").write_text(
            json.dumps(
                {
                    "applied_resources": {name: e.resources.to_dict() for name, e in self._creates.items()},
                    "remaining_ids": remaining_ids,
                    "unresolved_creates": {name: e.op_id for name, e in self._creates.items() if e.sandbox_id is None},
                    "errors": errors,
                }
            )
        )
        observation = current_observation()
        if observation:
            rejected = {
                e.op_id
                for e in self._creates.values()
                if e.task is not None
                and e.task.done()
                and not e.task.cancelled()
                and e.task.exception() is None
                and isinstance(e.task.result(), Failure)
                and e.task.result().code == "CREATE_REJECTED"
            }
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

    @observed_phase("workspace/prepare", failure=Failure)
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

    @observed_phase("verification/run", failure=Failure)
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

    def _new_job(self, resource: ResourceHandle, kind: JobKind) -> _JobRecord:
        jid: str = uuid4().hex
        rec = _JobRecord(id=jid, resource=resource, kind=kind, directory=f"/private/jobs/{jid}")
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
    def _wrap_shell_env(env: Mapping[str, str], argv: Sequence[str]) -> str:
        """保留容器镜像原生环境（PATH / CONDA / VIRTUAL_ENV），仅移除平台凭据并叠加显式 env。"""
        exports: str = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        prefix: str = f"env -u EXECD_ACCESS_TOKEN {exports} " if exports else "env -u EXECD_ACCESS_TOKEN "
        return prefix + shlex.join(argv)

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
        job: _JobRecord,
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

        return argv, cwd, env

    @observed_phase("runtime/upload_unpack", failure=Failure)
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

    async def _launch_detached_script(self, job: _JobRecord, script_path: str) -> Failure | None:
        """detached 兼容路径：启动回执不明时不重跑；原生 ID 路径另按 #2352 等待原 launch。"""
        launched = await self.client.exec(
            job.resource,
            f"setsid nohup bash {shlex.quote(script_path)} >/dev/null 2>&1 </dev/null &",
            cwd="/tmp",
            timeout=10.0,
        )
        if isinstance(launched, Failure):
            return None
        return None if launched.return_code == 0 else Failure("JOB_LAUNCH", "launch", launched.stderr)

    async def _is_pid_alive(self, resource: ResourceHandle, pid: int, *, timeout: float) -> bool | Failure:
        """探测后台作业主进程是否仍在运行。"""
        out = await self.client.exec(
            resource,
            f"kill -0 {pid} 2>/dev/null",
            cwd="/tmp",
            timeout=min(timeout, 5.0),
        )
        if isinstance(out, Failure):
            return out
        return out.return_code == 0

    async def _terminate_process_group(self, resource: ResourceHandle, pid: int, *, timeout: float) -> bool:
        """向独立会话进程组发送 SIGTERM -> SIGKILL，并返回是否确认全组已退出。"""
        kill_cmd: str = (
            f"kill -TERM -- -{pid} 2>/dev/null || true; "
            f"for i in {{1..20}}; do kill -0 -- -{pid} 2>/dev/null || exit 0; sleep 0.1; done; "
            f"kill -KILL -- -{pid} 2>/dev/null || true; ! kill -0 -- -{pid} 2>/dev/null"
        )
        res = await self.client.exec(resource, kill_cmd, cwd="/tmp", timeout=timeout)
        return not isinstance(res, Failure) and res.return_code == 0

    async def _start_job(
        self,
        job: _JobRecord,
        argv: Sequence[str],
        *,
        cwd: str,
        env: Mapping[str, str],
        timeout: float | None = None,
    ) -> Failure | None:
        if self._closing:
            raise asyncio.CancelledError()
        mk_err = await self._mkdir(
            job.resource,
            ("/private", "/private/jobs", job.directory),
            mode="700",
            code="JOB_LAUNCH",
            phase="launch",
        )
        if isinstance(mk_err, Failure):
            return mk_err

        inner_cmd: str = self._wrap_shell_env(env, argv)
        if self.sandbox_cfg.command_mode == "native":
            assert isinstance(self.client, OpenSandboxClient)
            commands = OpenSandboxCommands(self.client, job.resource, self.budgets.request)
            # Keep the original launch before awaiting its ID. Never fall back
            # to a shell launch if its response becomes unknown.
            job.native = _NativeJob(
                commands, asyncio.create_task(commands.start_command(inner_cmd, cwd, timeout or self.budgets.attempt))
            )
            result = await asyncio.shield(job.native.launch)
            if isinstance(result, Failure):
                return result
            job.native.command_id = result
            observation = current_observation()
            if observation:
                observation.emit("job_launched", job_id=job.id, native_command_id=result)
            return None
        script: str = (
            "#!/bin/bash\n"
            f"printf '%s' $$ > {shlex.quote(job.directory + '/pid.tmp')}\n"
            f"mv {shlex.quote(job.directory + '/pid.tmp')} {shlex.quote(job.directory + '/pid')}\n"
            f"(cd {shlex.quote(cwd)} || exit 125; {inner_cmd}) "
            f"> {shlex.quote(job.directory + '/stdout')} 2> {shlex.quote(job.directory + '/stderr')}\n"
            f"printf '%s' $? > {shlex.quote(job.directory + '/rc.tmp')}\n"
            f"mv {shlex.quote(job.directory + '/rc.tmp')} {shlex.quote(job.directory + '/rc')}\n"
        )
        script_path: str = f"{job.directory}/job.sh"
        up = await self.client.upload(job.resource, script_path, script.encode(), timeout=self.budgets.request)
        if isinstance(up, Failure):
            return up
        return await self._launch_detached_script(job, script_path)

    @observed_phase("tools/stop", failure=Failure)
    async def _stop_jobs(self, *, timeout: float, kinds: set[JobKind] | None = None) -> Failure | None:
        try:
            async with asyncio.timeout(timeout):
                unconfirmed: list[str] = []
                for job in self._jobs:
                    if kinds is not None and job.kind not in kinds:
                        continue
                    if job.native is not None:
                        stopped = await self._stop_native(job, timeout=timeout)
                        if isinstance(stopped, Failure):
                            unconfirmed.append(job.id)
                        continue
                    pid_bytes = await self.client.download(job.resource, f"{job.directory}/pid", timeout=timeout)
                    if not isinstance(pid_bytes, bytes):
                        unconfirmed.append(job.id)
                        continue
                    if not await self._terminate_process_group(job.resource, int(pid_bytes), timeout=timeout):
                        unconfirmed.append(job.id)
                return Failure("STOP_UNCONFIRMED", "stop", ",".join(unconfirmed)) if unconfirmed else None
        except TimeoutError:
            return Failure("STOP_UNCONFIRMED", "stop", "job stop timed out")

    async def _execute_job(
        self,
        job: _JobRecord,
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
                started = await self._start_job(job, argv, cwd=cwd, env=env, timeout=timeout)
                if isinstance(started, Failure):
                    return started
                if job.native is not None:
                    rc = await self._wait_native(job)
                    if isinstance(rc, Failure):
                        return rc
                else:
                    async with asyncio.timeout(self.budgets.read_recovery):
                        while True:
                            raw_pid = await self.client.download(
                                job.resource, job.directory + "/pid", timeout=self.budgets.request
                            )
                            if isinstance(raw_pid, bytes):
                                try:
                                    pid = int(raw_pid)
                                except ValueError:
                                    return Failure("JOB_LOST", "monitor", "invalid PID")
                                break
                            await asyncio.sleep(0.2)
                    observer = _JobObserver(self, job)
                    reason, rc, diagnostics = await observe_process(
                        observer,
                        pid=pid,
                        timeout=timeout,
                        recovery_timeout=self.budgets.read_recovery,
                        poll_interval=0.5,
                        retry_interval=0.5,
                        rc_wait_timeout=5,
                        rc_poll_interval=0.2,
                        read_rc=observer.read_rc,
                    )
                    (self.ctx.output_dir / f"job-{job.id}.json").write_text(json.dumps(diagnostics))
                    if rc is None:
                        return Failure("JOB_TIMEOUT" if reason == "timeout" else "JOB_LOST", "monitor", reason)
                    job.return_code = rc
                files = {}
                for name in outputs:
                    path = name if name.startswith("/") else f"{job.directory}/results/{name}"
                    content = await self.client.download(job.resource, path, timeout=self.budgets.request)
                    if isinstance(content, Failure):
                        return content
                    if content is None:
                        return Failure("RESULT_MISSING", "job", name)
                    files[name] = content
                    # Hand off evidence before a later download can fail or be
                    # cancelled; the sandbox will still be deleted in either case.
                    record_artifact(self.ctx.output_dir, job, name, content)
                return rc, files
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
        started = await self._start_job(job, argv, cwd=cwd, env=env)
        if isinstance(started, Failure):
            return started
        return await self._wait_service_ready(resource, port=port, ready=ready, cwd=cwd, env=env)

    @observed_phase("agent/run", failure=Failure)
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

    @observed_phase("service/ready", failure=Failure)
    async def _wait_service_ready(
        self,
        resource: ResourceHandle,
        *,
        port: int,
        ready: Sequence[str],
        cwd: str,
        env: Mapping[str, str],
    ) -> str | Failure:
        """解析对外服务地址并轮询服务容器内的就绪探测命令。"""
        try:
            async with asyncio.timeout(self.budgets.attempt):
                endpoint = await self.client.resolve_endpoint(resource, port, timeout=self.budgets.request)
                if isinstance(endpoint, Failure):
                    return endpoint

                probe_cmd: str = self._wrap_shell_env(env, ready)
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

    async def _configure_worker_access(self, job: _JobRecord, workspace: str, tool_user: str) -> Failure | None:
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

    async def _run_worker(
        self,
        job: _JobRecord,
        workspace: PreparedWorkspace,
        instruction: str,
    ) -> ma.AgentReport | Failure:
        """准备私有目录（及可选降权用户）与请求文件，运行 mini_agent.worker 并收集报告。"""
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
                request_seconds=self.budgets.request,
                command_seconds=self.budgets.command,
                max_turns=self.max_turns,
            ),
            tool_user=self.tool_user,
            tool_env=self.tool_env,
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

        job_out = await self._run_job(
            job,
            (
                self.harness.python,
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
        job: _JobRecord,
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
                if job.native is not None:
                    diag_text = repr(job.native.output)
                else:
                    err_bytes = await self.client.download(job.resource, f"{job.directory}/stderr", timeout=timeout)
                    diag_text = err_bytes.decode(errors="replace") if isinstance(err_bytes, bytes) else repr(err_bytes)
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
        result = ma.decode_worker_result(payload)
        observation = current_observation()
        if observation:
            try:
                raw = json.loads(payload)
                metadata = raw.get("observation") if isinstance(raw, dict) else None
                if metadata:
                    for item in metadata["phases"]:
                        observation.emit(
                            "phase_finished",
                            **item,
                            attributes={"source": "worker_report", "job_id": job.id, "sandbox_id": job.resource.id},
                        )
                else:
                    observation.emit("worker_observation_missing", job_id=job.id, reason="not_in_result")
            except (ValueError, KeyError, TypeError):
                # Optional diagnostics must not invalidate an otherwise usable
                # result (including reports from an older immutable runtime).
                observation.emit("worker_observation_missing", job_id=job.id, reason="invalid_metadata")
        return result

    @observed_phase("artifacts/snapshot", failure=Failure)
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
        job: _JobRecord,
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
            if job.native is not None and not job.native.terminal:
                stopped, deferred = await finish_owned(asyncio.create_task(self._stop_native(job, timeout=10)))
                if isinstance(stopped, BaseException):
                    raise stopped
                if isinstance(stopped, Failure):
                    outcome = stopped
                cancelled = cancelled or deferred
        if cancelled is not None:
            raise cancelled
        assert outcome is not None
        return outcome

    async def _wait_native(self, job: _JobRecord) -> int | Failure:
        native = job.native
        assert native is not None and native.command_id is not None
        unknown_since: float | None = None
        next_service_poll = 0.0
        while True:
            if monotonic() >= next_service_poll:
                # A service can lose its container while the Agent's sandbox
                # keeps generating. Observe its original command too, and stop
                # this job only when the control plane confirms termination.
                for service in self._jobs:
                    watched = service.native
                    if service.kind != "service" or watched is None or watched.terminal or watched.command_id is None:
                        continue
                    health = await watched.commands.get_command_status(watched.command_id)
                    if isinstance(health, Failure) and health.code == "SANDBOX_TERMINATED":
                        watched.terminal = True
                        observation = current_observation()
                        if observation:
                            observation.emit(
                                "job_finished",
                                job_id=service.id,
                                kind="service",
                                sandbox_id=service.resource.id,
                                native_command_id=watched.command_id,
                                return_code=None,
                                error=asdict(health),
                            )
                        return health
                next_service_poll = monotonic() + 1.0
            status = await native.commands.get_command_status(native.command_id)
            if isinstance(status, Failure):
                if status.code == "SANDBOX_TERMINATED":
                    # Confirmed container termination stops its tools as well;
                    # preserve the cause instead of replacing it during stop.
                    native.terminal = True
                    return status
                unknown_since = unknown_since or monotonic()
                if monotonic() - unknown_since >= self.budgets.read_recovery:
                    return status
            else:
                unknown_since = None
                if status["running"] is False:
                    native.terminal = True
                    rc = status["return_code"]
                    if type(rc) is not int:
                        return Failure("EXIT_CODE_MISSING", "job", native.command_id)
                    # Preserve the observed exit even if logs or requested
                    # artifacts fail to arrive after the command has ended.
                    job.return_code = rc
                    output = await native.commands.get_command_output(native.command_id)
                    if isinstance(output, Failure):
                        return output
                    native.output = output
                    for stream, content in output.items():
                        (self.ctx.output_dir / f"job-{job.id}.{stream}").write_text(content)
                    return rc
            await asyncio.sleep(0.2)

    @observed_phase("tools/stop_native", failure=Failure)
    async def _stop_native(self, job: _JobRecord, *, timeout: float) -> Failure | None:
        native = job.native
        assert native is not None
        if native.terminal:
            return None
        try:
            async with asyncio.timeout(timeout):
                command_id = native.command_id or await asyncio.shield(native.launch)
                if isinstance(command_id, Failure):
                    return command_id
                native.command_id = command_id
                await native.commands.interrupt_command(command_id)
                while True:
                    status = await native.commands.get_command_status(command_id)
                    if isinstance(status, Failure) and status.code == "SANDBOX_TERMINATED":
                        native.terminal = True
                        return None
                    if not isinstance(status, Failure) and status["running"] is False:
                        native.terminal = True
                        return None
                    await asyncio.sleep(0.2)
        except TimeoutError:
            return Failure("STOP_UNCONFIRMED", "stop", job.id)


class _JobObserver:
    """Adapt narrow platform I/O to the existing #2333 observation policy."""

    def __init__(self, runtime: SandboxRuntime, job: _JobRecord) -> None:
        self.runtime = runtime
        self.job = job

    async def is_pid_running(self, pid: int) -> bool:
        result = await self.runtime._is_pid_alive(self.job.resource, pid, timeout=self.runtime.budgets.request)
        if isinstance(result, Failure):
            raise httpx.RemoteProtocolError(result.detail)
        return result

    async def read_rc(self) -> int | None:
        result = await self.runtime.client.download(
            self.job.resource, self.job.directory + "/rc", timeout=self.runtime.budgets.request
        )
        if isinstance(result, Failure):
            raise httpx.RemoteProtocolError(result.detail)
        if result is None:
            return None
        try:
            return int(result)
        except ValueError as exc:
            raise httpx.RemoteProtocolError("invalid exit code") from exc
