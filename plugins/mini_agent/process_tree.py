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
    # 始终做 subreaper：零退出保留时内核把存活后代托付给祖先 subreaper（常见为容器 PID 1），
    # 异常收尾时全部后代（含 detached 新 session）都已在本 worker 名下，可一次收干净。
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER) failed")

    exit_wait: asyncio.Task[int] | None = None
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
                # 不继承 execd 的 stdin 管道；stdout/stderr 已落普通文件。
                stdin=asyncio.subprocess.DEVNULL,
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
            # 仅拿到零退出码且显式保留时跳过收割；异常收尾必须走完整进程树回收。
            should_reap = reap_descendants or run_error is not None or return_code != 0
            stop_error, wait_cancel = await cleanup_process_tree(exit_wait, should_reap)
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
    reap: bool = True,
) -> tuple[BaseException | None, asyncio.CancelledError | None]:
    async def cleanup() -> None:
        try:
            if reap:
                with phase("worker/tools/stop"):
                    reaped = await reap_all_descendants(timeout=10.0)
                if not reaped:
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
        stop_error: BaseException | None = exc
    else:
        stop_error = None
    if not reap and (wait_cancel is not None or stop_error is not None):
        # 跳过收割期间收到迟到取消或收尾异常，必须补一次受保护的完整收割。
        reap_error, late_cancel = await cleanup_process_tree(None, reap=True)
        wait_cancel = wait_cancel or late_cancel
        if stop_error is None:
            stop_error = reap_error
        elif reap_error is not None:
            stop_error = BaseExceptionGroup("process tree cleanup", [stop_error, reap_error])
    return stop_error, wait_cancel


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
    # 已取得主进程退出回执，且默认回收已完成（或显式零退出保留无异常），现在才交付输出。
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
