"""Single-command ownership; cross-resource policy belongs to
SandboxRuntime."""

from __future__ import annotations

import asyncio
import json
import logging
import shlex
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from time import monotonic
from typing import Literal, Mapping, Sequence, TypeAlias

import httpx
from mini_agent import Failure

from xtuner.v1.rl.agent_loop.trial_agent_loop.observation import record_artifact
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import (
    EnvGatewayClient,
    OpenSandboxClient,
    OpenSandboxCommands,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.compose import kill_inner_pgid, wrap_inner_job_command
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.process_monitor import observe_process
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import ResourceHandle
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets
from xtuner.v1.rl.observability import current_observation, observe_phase
from xtuner.v1.rl.utils.async_utils import cleanup_owned_task, find_error_original_task


JobKind: TypeAlias = Literal["setup", "service", "agent", "grader"]
_DEAD_SANDBOX_CODES = frozenset({"SANDBOX_TERMINATED", "SANDBOX_OOM"})
logger = logging.getLogger(__name__)


def job_private_dirs(directory: str) -> tuple[str, str, str]:
    # 只锁紧 <root>/jobs/<jid> 这三层，不能把 / 或 /tmp 一并传给 install。
    path = PurePosixPath(directory)
    root = path.parent.parent
    if path.parent.name != "jobs" or str(root) in {"/", "/tmp"}:
        raise ValueError(f"Invalid private job directory: {directory}")
    return str(root), str(path.parent), directory


def shell_command(env: Mapping[str, str], argv: Sequence[str]) -> str:
    """Preserve the image environment and apply explicit overrides without
    platform credentials."""
    exports = " ".join(f"{key}={shlex.quote(value)}" for key, value in env.items())
    # 任务镜像可能在 PATH 前置自带 env 包装脚本（如 TB 的 terminalbench-seta），
    # 该脚本若不转发 argv 会静默吞掉真正命令；固定使用系统绝对路径。
    return "/usr/bin/env -u EXECD_ACCESS_TOKEN " + (exports + " " if exports else "") + shlex.join(argv)


@dataclass
class Job:
    id: str
    resource: ResourceHandle
    kind: JobKind
    directory: str
    client: OpenSandboxClient | EnvGatewayClient
    budgets: Budgets
    output_dir: Path
    command_id: str | None = None
    terminal: bool = False
    return_code: int | None = None
    # wait 收到的自然退出码与 stop 后的退出码有不同语义。
    wait_return_code: int | None = field(default=None, init=False)
    outcome_failure: Failure | None = field(default=None, init=False)
    stop_failure: Failure | None = field(default=None, init=False)
    artifact_paths: dict[str, str] = field(default_factory=dict)
    artifact_errors: dict[str, str] = field(default_factory=dict)
    session_id: str | None = None

    async def start(self, argv: Sequence[str], *, cwd: str, env: Mapping[str, str], timeout: float) -> Failure | None:
        prepared = await self.client.exec(
            self.resource,
            "install -d -m 700 " + shlex.join(job_private_dirs(self.directory)),
            cwd="/tmp",
            timeout=self.budgets.request,
        )
        if isinstance(prepared, Failure):
            return prepared
        if prepared.return_code:
            return Failure("JOB_LAUNCH", "launch", prepared.stderr)
        return await self._start(shell_command(env, argv), cwd, timeout)

    async def _start(self, command: str, cwd: str, timeout: float) -> Failure | None:
        raise NotImplementedError

    def record_failure(self, failure: Failure) -> Failure:
        # 主命令和服务检查并发，先收到的失败不能被后到的回执或超时覆盖。
        if self.outcome_failure is None:
            self.outcome_failure = failure
        return self.outcome_failure

    async def wait(self, timeout: float) -> int | Failure:
        result = await self._wait(timeout)
        return self.record_failure(result) if isinstance(result, Failure) else result

    async def _wait(self, timeout: float) -> int | Failure:
        raise NotImplementedError

    async def collect(self, outputs: Sequence[str]) -> tuple[int, dict[str, bytes]] | Failure:
        assert self.return_code is not None
        files = {}
        for name in outputs:
            path = name if name.startswith("/") else f"{self.directory}/results/{name}"
            content = await self.client.download(self.resource, path, timeout=self.budgets.request)
            if isinstance(content, Failure):
                return content
            if content is None:
                return Failure("RESULT_MISSING", "job", name)
            files[name] = content
            record_artifact(self.output_dir, self, name, content)
            if name in self.artifact_errors:
                logger.warning(
                    "Job artifact copy failed sid=%s job=%s artifact=%s: %s",
                    self.session_id,
                    self.id,
                    name,
                    self.artifact_errors[name],
                )
        return self.return_code, files

    def _write_diagnostic(self, suffix: str, content: str) -> None:
        path = self.output_dir / f"job-{self.id}.{suffix}"
        # The job journal reports files at the final paths. Publish them only
        # after a complete write, even if the disk fills partway through.
        temporary = path.with_suffix(path.suffix + ".tmp")
        try:
            temporary.write_text(content)
            temporary.replace(path)
        except OSError as exc:
            logger.warning(
                "Job diagnostic write failed sid=%s job=%s diagnostic=%s rc=%s: %s",
                self.session_id,
                self.id,
                suffix,
                self.return_code,
                exc,
            )
            with suppress(OSError):
                temporary.unlink(missing_ok=True)

    async def stop(self, timeout: float) -> Failure | None:
        raise NotImplementedError

    async def check_health(self) -> Failure | None:
        return None

    async def stop_on_exit(self, timeout: float) -> Failure | None:
        return None

    async def close(self) -> BaseException | None:
        """Converge the original launch after resource deletion; never
        relaunch."""

    async def diagnostic(self) -> str:
        result = await self.client.download(self.resource, self.directory + "/stderr", timeout=self.budgets.request)
        return result.decode(errors="replace") if isinstance(result, bytes) else repr(result)


@dataclass
class NativeJob(Job):
    _launch: asyncio.Task[str | Failure] | None = field(default=None, init=False, repr=False)
    _output: dict[str, str] | None = field(default=None, init=False, repr=False)
    launch_error_seen: bool = field(default=False, init=False)
    pgid_file: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        assert isinstance(self.client, OpenSandboxClient)
        self._commands = OpenSandboxCommands(self.client, self.resource, self.budgets.request)

    async def _start(self, command: str, cwd: str, timeout: float) -> Failure | None:
        # Save the original launch before awaiting its ID. An unknown receipt
        # never permits a second POST or a switch to detached execution.
        if self.resource.compose is not None:
            self.pgid_file = f"{self.directory}/worker.pgid"
            command = wrap_inner_job_command(self.resource.compose, command, cwd=cwd, pgid_file=self.pgid_file)
            cwd = "/"
        self._launch = asyncio.create_task(self._commands.start_command(command, cwd, timeout))
        result = await self.launch_result()
        if isinstance(result, Failure):
            return result
        self.command_id = result
        observation = current_observation()
        if observation:
            observation.emit("job_launched", job_id=self.id, native_command_id=result)
        return None

    async def launch_result(self) -> str | Failure:
        """Wait for the original launch and record delivery of ordinary
        errors."""
        assert self._launch is not None
        try:
            return await asyncio.shield(self._launch)
        except Exception:
            self.launch_error_seen = True
            raise

    async def _wait(self, timeout: float) -> int | Failure:
        assert self.command_id is not None
        # Recover reads of this original ID only. A terminal status needs an
        # actual rc for execution evidence; capture it before any log download.
        unknown_since: float | None = None
        while True:
            status = await self._commands.get_command_status(self.command_id)
            if isinstance(status, Failure):
                if status.code in _DEAD_SANDBOX_CODES:
                    self.terminal = True
                    return status
                unknown_since = unknown_since or monotonic()
                if monotonic() - unknown_since >= self.budgets.read_recovery:
                    return status
            else:
                unknown_since = None
                if status["running"] is False:
                    self.terminal = True
                    rc = status["return_code"]
                    if type(rc) is not int:
                        return Failure("EXIT_CODE_MISSING", "job", self.command_id)
                    # Keep this fact even if a later log or artifact read fails.
                    self.return_code = self.wait_return_code = rc
                    output = await self._commands.get_command_output(self.command_id)
                    if isinstance(output, Failure):
                        return output
                    self._output = output
                    for stream, content in output.items():
                        self._write_diagnostic(stream, content)
                    return rc
            await asyncio.sleep(0.2)

    async def check_health(self) -> Failure | None:
        if self.terminal or self.command_id is None:
            return None
        status = await self._commands.get_command_status(self.command_id)
        if isinstance(status, Failure) and status.code in _DEAD_SANDBOX_CODES:
            self.terminal = True
            return status
        return None

    @observe_phase("tools/stop_native", failure=Failure)
    async def stop(self, timeout: float) -> Failure | None:
        """Interrupt once, then certify this command stopped within its stop
        budget.

        Unlike wait(), stopping may be confirmed without a readable exit code. These loops intentionally share the
        client's read/decoding boundary, rather than hiding their different completion rules behind poll flags.
        """
        if self.terminal or self._launch is None:
            return None
        inner_err = None
        if self.resource.compose is not None:
            inner_err = await kill_inner_pgid(
                self.client,
                self.resource,
                self.resource.compose,
                self.pgid_file or f"{self.directory}/worker.pgid",
                timeout=min(timeout, 10.0),
            )
        return await self._stop_outer(timeout, inner_err)

    async def _stop_outer(self, timeout: float, inner_err: Failure | None) -> Failure | None:
        try:
            async with asyncio.timeout(timeout):
                if self.command_id is None:
                    launched = await self.launch_result()
                    if isinstance(launched, Failure):
                        return launched
                    self.command_id = launched
                command_id = self.command_id
                await self._commands.interrupt_command(command_id)
                # Interrupt acknowledgement is not proof of termination.
                while True:
                    status = await self._commands.get_command_status(command_id)
                    if isinstance(status, Failure) and status.code in _DEAD_SANDBOX_CODES:
                        # The whole box is gone, including any unreachable inner process group.
                        self.terminal = True
                        return None
                    if not isinstance(status, Failure) and status["running"] is False:
                        self.terminal = inner_err is None
                        rc = status["return_code"]
                        if type(rc) is int:
                            self.return_code = rc
                        return inner_err
                    await asyncio.sleep(0.2)
        except TimeoutError:
            return Failure("STOP_UNCONFIRMED", "stop", self.id)

    async def stop_on_exit(self, timeout: float) -> Failure | None:
        if self.terminal or self._launch is None:
            return None
        return await self.stop(timeout)

    async def close(self) -> BaseException | None:
        if self._launch is not None:
            launch_error = await cleanup_owned_task(self._launch)
            return find_error_original_task(launch_error, seen_by_caller=self.launch_error_seen)
        return None

    async def diagnostic(self) -> str:
        return repr(self._output)


class DetachedJob(Job):
    _launched: bool = False

    async def _start(self, command: str, cwd: str, timeout: float) -> Failure | None:
        script = (
            "#!/bin/bash\n"
            f"printf '%s' $$ > {shlex.quote(self.directory + '/pid.tmp')}\n"
            f"mv {shlex.quote(self.directory + '/pid.tmp')} {shlex.quote(self.directory + '/pid')}\n"
            f"(cd {shlex.quote(cwd)} || exit 125; {command}) "
            f"> {shlex.quote(self.directory + '/stdout')} 2> {shlex.quote(self.directory + '/stderr')}\n"
            f"printf '%s' $? > {shlex.quote(self.directory + '/rc.tmp')}\n"
            f"mv {shlex.quote(self.directory + '/rc.tmp')} {shlex.quote(self.directory + '/rc')}\n"
        )
        path = self.directory + "/job.sh"
        uploaded = await self.client.upload(self.resource, path, script.encode(), timeout=self.budgets.request)
        if isinstance(uploaded, Failure):
            return uploaded
        self._launched = True
        launched = await self.client.exec(
            self.resource,
            f"setsid nohup bash {shlex.quote(path)} >/dev/null 2>&1 </dev/null &",
            cwd="/tmp",
            timeout=10,
        )
        if isinstance(launched, Failure):
            return None  # Unknown receipt: recover the original PID instead of relaunching.
        if launched.return_code:
            self._launched = False
            return Failure("JOB_LAUNCH", "launch", launched.stderr)
        return None

    async def _read_pid(self, timeout: float) -> int | Failure | None:
        value = await self.client.download(self.resource, self.directory + "/pid", timeout=timeout)
        if not isinstance(value, bytes):
            return value
        try:
            pid = int(value)
            if pid <= 0:
                raise ValueError("PID must be positive")
            return pid
        except ValueError:
            return Failure("JOB_LOST", "monitor", "invalid PID")

    async def _wait(self, timeout: float) -> int | Failure:
        """Recover the original PID/rc files; observe_process owns bounded read
        recovery.

        Missing rc, unreadable rc and a dead sandbox remain different facts. No receipt failure starts a replacement
        command or changes backend.
        """
        async with asyncio.timeout(self.budgets.read_recovery):
            while True:
                pid = await self._read_pid(self.budgets.request)
                if type(pid) is int:
                    break
                if isinstance(pid, Failure) and pid.code == "JOB_LOST":
                    return pid
                await asyncio.sleep(0.2)
        reason, rc, diagnostics = await observe_process(
            self,
            pid=pid,
            timeout=timeout,
            recovery_timeout=self.budgets.read_recovery,
            poll_interval=0.5,
            retry_interval=0.5,
            rc_wait_timeout=5,
            rc_poll_interval=0.2,
            read_rc=self.read_rc,
        )
        if rc is not None:
            self.return_code = self.wait_return_code = rc
            self.terminal = True
        self._write_diagnostic("json", json.dumps(diagnostics))
        if rc is None:
            return Failure("JOB_TIMEOUT" if reason == "timeout" else "JOB_LOST", "monitor", reason)
        return rc

    async def is_pid_running(self, pid: int) -> bool:
        result = await self.client.exec(
            self.resource, f"kill -0 {pid} 2>/dev/null", cwd="/tmp", timeout=min(self.budgets.request, 5)
        )
        if isinstance(result, Failure):
            raise httpx.RemoteProtocolError(result.detail)
        return result.return_code == 0

    async def read_rc(self) -> int | None:
        result = await self.client.download(self.resource, self.directory + "/rc", timeout=self.budgets.request)
        if isinstance(result, Failure):
            raise httpx.RemoteProtocolError(result.detail)
        if result is None:
            return None
        try:
            return int(result)
        except ValueError as exc:
            raise httpx.RemoteProtocolError("invalid exit code") from exc

    async def stop_on_exit(self, timeout: float) -> Failure | None:
        if self.terminal or not self._launched:
            return None
        return await self.stop(timeout)

    async def stop(self, timeout: float) -> Failure | None:
        # 读 PID 和停止进程组共享一个期限，不能各等一个完整的 RPC 预算。
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        try:
            async with asyncio.timeout_at(deadline) as scope:
                pid = await self._read_pid(min(timeout, self.budgets.request))
                if type(pid) is not int:
                    return Failure("STOP_UNCONFIRMED", "stop", self.id + ": " + repr(pid))
                command = (
                    f"kill -TERM -- -{pid} 2>/dev/null || true; "
                    f"for i in {{1..20}}; do kill -0 -- -{pid} 2>/dev/null || exit 0; sleep 0.1; done; "
                    f"kill -KILL -- -{pid} 2>/dev/null || true; ! kill -0 -- -{pid} 2>/dev/null"
                )
                remaining = deadline - loop.time()
                if remaining <= 0:
                    return Failure("STOP_UNCONFIRMED", "stop", self.id)
                result = await self.client.exec(self.resource, command, cwd="/tmp", timeout=remaining)
                if not isinstance(result, Failure) and result.return_code == 0:
                    self.terminal = True
                    return None
        except TimeoutError:
            if not scope.expired():
                raise
        return Failure("STOP_UNCONFIRMED", "stop", self.id)
