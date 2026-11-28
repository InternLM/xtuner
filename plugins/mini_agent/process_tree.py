"""Own and reap the entire worker subtree, including setsid grandchildren."""

from __future__ import annotations

import asyncio
import ctypes
import os
import signal
from pathlib import Path
from time import monotonic, sleep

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
) -> ProcessOutput | Failure:
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_CHILD_SUBREAPER) failed")

    exit_task: asyncio.Task[int] | None = None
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
                stdout=stdout_file,
                stderr=stderr_file,
            )
            exit_task = asyncio.create_task(proc.wait())
            done, _ = await asyncio.wait({exit_task, crash_signal}, return_when=asyncio.FIRST_COMPLETED)
            if crash_signal in done:
                exc = crash_signal.exception()
                assert exc is not None
                raise exc
            return_code = exit_task.result()
        finally:
            if exit_task is not None and not exit_task.done():
                exit_task.cancel()
            # Agent cancellation does not consume this independent cleanup budget.
            with phase("worker/tools/stop"):
                reaped = reap_all_descendants(timeout=10.0)
            if exit_task is not None:
                await asyncio.gather(exit_task, return_exceptions=True)
            if not reaped:
                raise AgentStopUnconfirmed("residual tool processes survived SIGKILL")
    return ProcessOutput(return_code, stdout_log.read_bytes(), stderr_log.read_bytes())


def reap_all_descendants(timeout: float) -> bool:
    """先发 SIGTERM 宽限 2 秒，再发 SIGKILL 并循环 waitpid 收割所有被收养的孤儿进程。"""
    me = psutil.Process()
    started: float = monotonic()  # 同步循环只测已耗时，不构造或传递截止点。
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
        sleep(0.05)
    return not me.children(recursive=True)
