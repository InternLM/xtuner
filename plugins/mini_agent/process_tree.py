"""Own the worker subtree; reap it fully by default, or preserve detached
daemons on request."""

from __future__ import annotations

import asyncio
import ctypes
import os
import signal
from builtins import BaseExceptionGroup
from pathlib import Path
from time import monotonic

import psutil

from .harness_api import Invocation, ProcessOutput
from .observability import phase
from .protocol import Failure


class AgentStopUnconfirmed(RuntimeError):
    """The workspace must not be passed to a verifier while a tool survives."""


async def run_process_tree(
    invocation: Invocation,
    crash_signal: asyncio.Future[int],
    stderr_log: Path,
    reap_descendants: bool = True,
) -> ProcessOutput | Failure:
    # 保留常驻服务时不能把自己设为 subreaper：setsid 守护进程一旦被收编就会随收尾被杀。
    if reap_descendants and ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER) failed")

    exit_wait: asyncio.Task[int] | None = None
    proc: asyncio.subprocess.Process | None = None
    stdout_log = stderr_log.with_suffix(".stdout")
    # Pipes inherited by an escaped tool can stay open after the Harness exits.
    # Files let us observe the Harness PID itself, then reap tools before reading.
    with stdout_log.open("wb") as stdout_file, stderr_log.open("wb") as stderr_file:
        try:
            proc = await asyncio.create_subprocess_exec(
                *invocation.argv,
                cwd=invocation.cwd,
                env=invocation.env,
                start_new_session=True,
                # 保留模式不继承 execd 的 stdin 管道；stdout/stderr 已落普通文件。
                stdin=None if reap_descendants else asyncio.subprocess.DEVNULL,
                stdout=stdout_file,
                stderr=stderr_file,
            )
            exit_wait = asyncio.create_task(proc.wait())
            done, _ = await asyncio.wait({exit_wait, crash_signal}, return_when=asyncio.FIRST_COMPLETED)
            return_code, run_error = find_error_harness_exit(done, exit_wait, crash_signal)
        except BaseException as exc:
            # 已拿到启动或等待的原错误，仍须收回本 worker 名下的子工具。
            return_code, run_error = None, exc
        finally:
            # 主进程退出码不能证明工具已停，先等同一个进程树收尾任务的回执。
            stop_error, wait_cancel = await cleanup_process_tree(exit_wait, proc, reap_descendants)
    return resolve_result_process_tree(return_code, run_error, stop_error, wait_cancel, stdout_log, stderr_log)


def find_error_harness_exit(
    done: set[asyncio.Future[int]], exit_wait: asyncio.Task[int], crash_signal: asyncio.Future[int]
) -> tuple[int | None, BaseException | None]:
    exit_code, errors = None, []
    for completed in (exit_wait, crash_signal):
        if completed not in done:
            continue
        try:
            if completed is exit_wait:
                exit_code = completed.result()
            else:
                error = completed.exception()
                assert error is not None, "Bridge crash signal has no error"
                errors.append(error)
        except BaseException as exc:
            errors.append(exc)
    # 原退出和 Bridge 若同时完成，两份事实均已读取，不能按先后覆盖。
    if not errors:
        return exit_code, None
    return exit_code, errors[0] if len(errors) == 1 else BaseExceptionGroup("Harness and Bridge", errors)


async def cleanup_process_tree(
    exit_wait: asyncio.Task[int] | None,
    proc: asyncio.subprocess.Process | None = None,
    reap_descendants: bool = True,
) -> tuple[BaseException | None, asyncio.CancelledError | None]:
    async def cleanup() -> None:
        try:
            with phase("worker/tools/stop"):
                # 保留模式只回收 Harness 自身进程组，已脱离 PGID 的常驻服务不受影响。
                stopped = (
                    await reap_all_descendants(timeout=10.0)
                    if reap_descendants
                    else await stop_process_group(proc, exit_wait)
                )
            if not stopped:
                raise AgentStopUnconfirmed("residual tool processes survived SIGKILL")
        finally:
            if exit_wait is not None:
                if not exit_wait.done():
                    exit_wait.cancel()
                await asyncio.gather(exit_wait, return_exceptions=True)

    stop_task = asyncio.create_task(cleanup())
    wait_cancel = None
    while not stop_task.done():
        try:
            await asyncio.shield(stop_task)
        except asyncio.CancelledError as exc:
            if not stop_task.cancelled():
                # 只收到等待者取消，尚无停止回执，继续等原收尾任务。
                wait_cancel = wait_cancel or exc
        except BaseException:
            break
    try:
        stop_task.result()
    except BaseException as exc:
        return exc, wait_cancel
    return None, wait_cancel


def resolve_result_process_tree(
    exit_code: int | None,
    run_error: BaseException | None,
    stop_error: BaseException | None,
    wait_cancel: asyncio.CancelledError | None,
    stdout_log: Path,
    stderr_log: Path,
) -> ProcessOutput:
    errors = [error for error in (run_error, wait_cancel, stop_error) if error is not None]
    if errors:
        if exit_code is not None:
            errors[0].add_note(f"harness_exit={exit_code}")
        # 仅停止未确认时保留单异常出口；取消或 Bridge 故障并存就一并上抛。
        raise errors[0] if len(errors) == 1 else BaseExceptionGroup("Harness execution and tool cleanup", errors)
    assert exit_code is not None
    # 已取得主进程退出和整棵工具树停止两份回执，现在才交付输出。
    return ProcessOutput(exit_code, stdout_log.read_bytes(), stderr_log.read_bytes())


async def reap_all_descendants(timeout: float) -> bool:
    """先发 SIGTERM 宽限 2 秒，再发 SIGKILL 并循环 waitpid 收割所有被收养的孤儿进程。"""
    me = psutil.Process()
    started: float = monotonic()  # 独立清理预算只计算本轮收尾的已耗时。
    while monotonic() - started < timeout:
        sig = signal.SIGTERM if monotonic() - started < 2.0 else signal.SIGKILL
        for child in me.children(recursive=True):
            try:
                child.send_signal(sig)
            except psutil.NoSuchProcess:
                pass
        try:
            while os.waitpid(-1, os.WNOHANG)[0] > 0:
                pass
        except ChildProcessError:
            return not me.children(recursive=True)
        if not me.children(recursive=True):
            return True
        await asyncio.sleep(0.05)
    return not me.children(recursive=True)


async def stop_process_group(proc: asyncio.subprocess.Process | None, exit_wait: asyncio.Task[int] | None) -> bool:
    """保留模式只回收 Harness 自身进程组；主进程已正常退出时原样保留常驻服务。"""
    if proc is None or exit_wait is None or exit_wait.done():
        return True
    pgid = proc.pid

    def live_group_member() -> bool:
        # 僵尸仍留在进程组里使 killpg 成功，只有存活成员才代表收尾未完成。
        for candidate in psutil.process_iter(["pid", "status"]):
            try:
                if candidate.info["status"] != psutil.STATUS_ZOMBIE and os.getpgid(candidate.info["pid"]) == pgid:
                    return True
            except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
                continue
        return False

    started: float = monotonic()
    while monotonic() - started < 10.0:
        sig = signal.SIGTERM if monotonic() - started < 2.0 else signal.SIGKILL
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return True
        if exit_wait.done() and not live_group_member():
            return True
        await asyncio.sleep(0.05)
    return exit_wait.done() and not live_group_member()
