"""默认收干净进程树；显式保留时仅零退出码且无迟到异常时放过常驻服务，其余路径均完整收割。

TestProcessTreeDaemonRetention:
    test_default_reap_kills_detached_daemon_after_clean_exit
    test_opt_out_preserves_daemons_after_clean_exit
    test_opt_out_reaps_on_nonzero_exit
    test_opt_out_still_reaps_detached_tool_on_agent_timeout
    test_opt_out_still_reaps_detached_tool_on_idle_timeout
    test_opt_out_still_reaps_detached_tool_on_external_cancel
    test_cleanup_process_tree_reaps_on_late_cancel
    test_opt_out_reaps_daemons_on_late_bridge_crash_or_close_cancel
    test_deferred_reap_preserves_prior_stop_unconfirmed_with_late_error
"""

import asyncio
import json
import os
import signal
import sys
from dataclasses import asdict
from pathlib import Path

import psutil
import pytest
from mini_agent import (
    Failure,
    HarnessLimits,
    HarnessSpec,
    ModelSettings,
    SequenceLimits,
    WorkerRequest,
    decode_worker_result,
)


# 假 codex CLI：同时启动同 PGID 工具子进程与 setsid 守护进程，带上 cwd 标记防误杀，再按模式结束。
_FAKE_CLI = """import os, socket, subprocess, sys, time
from pathlib import Path
from urllib.parse import urlsplit
marker = str(Path.cwd())
same_pgid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", marker])
setsid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", marker], start_new_session=True)
Path("same_pgid.pid").write_text(str(same_pgid.pid))
Path("setsid.pid").write_text(str(setsid.pid))
Path("stdin-target").write_text(os.readlink("/proc/self/fd/0"))
# 最后原子落盘 harness.pid，确保测试侧等待就绪后其他 pid 文件均已完整写入。
tmp = Path("harness.pid.tmp")
tmp.write_text(str(os.getpid()))
tmp.replace("harness.pid")
if MODE == "bridge_inflight":
    parsed = urlsplit(sys.argv[1])
    body = b'{"messages":[{"role":"user","content":"hi"}]}'
    req = (
        f"POST /v1/chat/completions HTTP/1.1\\r\\nHost: {parsed.hostname}:{parsed.port}\\r\\n"
        f"Authorization: Bearer {sys.argv[2]}\\r\\nContent-Type: application/json\\r\\n"
        f"Content-Length: {len(body)}\\r\\nConnection: close\\r\\n\\r\\n"
    ).encode() + body
    sock = socket.create_connection((parsed.hostname, parsed.port), timeout=5)
    sock.sendall(req)
    deadline = time.monotonic() + 5.0
    while not Path(sys.argv[3]).exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    sock.close()
    sys.exit(0)
if MODE == "nonzero":
    sys.exit(1)
if MODE == "timeout":
    time.sleep(60)
else:
    print('{"type":"turn.completed"}')
"""

_LATE_FAULT_HARNESS = """import asyncio, os
from dataclasses import dataclass
from pathlib import Path

import httpx
import psutil
from mini_agent.harness_api import HarnessAdapter, HarnessOutcome, Invocation


@dataclass
class HarnessConfig:
    fault: str
    binary: str

    def build(self):
        return LateFaultHarness(self.fault, self.binary)


class LateFaultHarness(HarnessAdapter):
    protocol = "chat"

    def __init__(self, fault: str, binary: str):
        self.fault = fault
        self.binary = binary
        self._release_crash: asyncio.Event | None = None

    def prepare(self, options, ctx):
        if self.fault == "bridge_crash":
            release = asyncio.Event()
            self._release_crash = release
            in_flight = ctx.work_dir / "bridge-in-flight"

            async def delayed_crash(client, *args, **kwargs):
                in_flight.touch()
                await release.wait()
                raise RuntimeError("late bridge transport crash")

            httpx.AsyncClient.post = delayed_crash
            argv = (self.binary, ctx.bridge_url, ctx.bridge_token, str(in_flight))
        else:
            original_close = httpx.AsyncClient.aclose

            async def cancel_on_close(client):
                await original_close(client)
                task = asyncio.current_task()
                assert task is not None
                task.cancel("late cancel during bridge close")
                await asyncio.sleep(0)

            httpx.AsyncClient.aclose = cancel_on_close
            argv = (self.binary,)
        return Invocation(argv, ctx.workspace, {**os.environ, **ctx.env})

    def interpret(self, proc, ctx):
        assert proc.exit_code == 0, proc.exit_code
        for name in ("same_pgid.pid", "setsid.pid"):
            pid = int((Path(ctx.workspace) / name).read_text())
            assert psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        (ctx.work_dir / "alive-at-interpret").write_text("yes")
        if self._release_crash is not None:
            self._release_crash.set()
        return HarnessOutcome("Complete", "ok")
"""


def _is_test_process(proc: psutil.Process, tmp_path: Path) -> bool:
    marker = str(tmp_path)
    return any(marker in arg for arg in proc.cmdline())


@pytest.fixture(autouse=True)
def _kill_leftover_daemons(tmp_path):
    yield
    leftovers: list[psutil.Process] = []
    for name in ("harness.pid", "same_pgid.pid", "setsid.pid"):
        path = tmp_path / name
        if not path.exists():
            continue
        try:
            proc = psutil.Process(int(path.read_text()))
            if not _is_test_process(proc, tmp_path):
                continue
            proc.kill()
            leftovers.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
            pass
    if leftovers:
        psutil.wait_procs(leftovers, timeout=3.0)


def _fake_cli(tmp_path: Path, mode: str) -> Path:
    binary = tmp_path / "fake-codex"
    binary.write_text("#!" + sys.executable + "\n" + f"MODE = {mode!r}\n" + _FAKE_CLI)
    binary.chmod(0o755)
    return binary


async def _start_worker(
    tmp_path: Path,
    isolated_worker_python: str,
    req: WorkerRequest,
    *,
    extra_sys_path: Path | None = None,
):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(asdict(req)))
    if extra_sys_path is None:
        entry = ("-m", "mini_agent.worker")
    else:
        entry = (
            "-c",
            f"import sys; sys.path.insert(0, {str(extra_sys_path)!r}); from mini_agent.worker import main; main()",
        )
    return await asyncio.create_subprocess_exec(
        isolated_worker_python,
        "-I",
        *entry,
        "--request",
        str(request),
        "--result",
        str(tmp_path / "result.json"),
        "--fatal",
        str(tmp_path / "fatal.txt"),
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )


async def _finish_worker(tmp_path: Path, proc):
    stdout, stderr = await asyncio.wait_for(proc.communicate(), 30)
    assert proc.returncode == 0, (stdout.decode(), stderr.decode())
    assert not (tmp_path / "fatal.txt").exists()
    return decode_worker_result((tmp_path / "result.json").read_bytes())


async def _run_worker(tmp_path: Path, isolated_worker_python: str, req: WorkerRequest):
    return await _finish_worker(tmp_path, await _start_worker(tmp_path, isolated_worker_python, req))


def _request(
    tmp_path: Path,
    binary: Path,
    *,
    reap_descendants: bool | None = None,
    agent_seconds: float,
    idle_seconds: float | None = 900,
) -> WorkerRequest:
    if reap_descendants is None:
        return WorkerRequest(
            str(tmp_path),
            "daemon",
            HarnessSpec("codex", options={"codex_bin": str(binary)}),
            ModelSettings("http://127.0.0.1:1", "daemon", "test", {}, SequenceLimits(100, 100, 10)),
            HarnessLimits(agent_seconds, 2, idle_seconds=idle_seconds),
        )
    return WorkerRequest(
        str(tmp_path),
        "daemon",
        HarnessSpec("codex", options={"codex_bin": str(binary)}),
        ModelSettings("http://127.0.0.1:1", "daemon", "test", {}, SequenceLimits(100, 100, 10)),
        HarnessLimits(agent_seconds, 2, idle_seconds=idle_seconds),
        reap_descendants=reap_descendants,
    )


def _pid(tmp_path: Path, name: str) -> int:
    return int((tmp_path / name).read_text())


def _alive(tmp_path: Path, name: str) -> bool:
    # 已杀死、已变为僵尸或 PID 已被无关进程复用均不算存活。
    pid = _pid(tmp_path, name)
    try:
        proc = psutil.Process(pid)
        return proc.status() != psutil.STATUS_ZOMBIE and _is_test_process(proc, tmp_path)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return False


async def _wait_for_spawn(tmp_path: Path, timeout: float = 5.0) -> None:
    async with asyncio.timeout(timeout):
        while not (tmp_path / "harness.pid").exists():
            await asyncio.sleep(0.02)


class TestProcessTreeDaemonRetention:
    """Worker 层：零退出码按开关决定保留，非零退出与异常退出始终收割包括 detached 会话在内的全部后代。"""

    def test_default_reap_kills_detached_daemon_after_clean_exit(self, tmp_path, isolated_worker_python):
        # 默认 True：Harness 正常退出后，同组工具与 setsid 守护进程全部被回收。
        binary = _fake_cli(tmp_path, "normal")

        async def scenario():
            req = _request(tmp_path, binary, agent_seconds=10)
            assert req.reap_descendants is True
            outcome = await _run_worker(tmp_path, isolated_worker_python, req)
            assert isinstance(outcome, Failure) and outcome.code == "TRACE_INCOMPLETE", outcome
            assert not _alive(tmp_path, "same_pgid.pid")
            assert not _alive(tmp_path, "setsid.pid")
            # stdin 必须是 /dev/null：守护进程不会占住 execd 的输入管道。
            assert (tmp_path / "stdin-target").read_text() == "/dev/null"

        asyncio.run(scenario())

    def test_opt_out_preserves_daemons_after_clean_exit(self, tmp_path, isolated_worker_python):
        # 显式 False：零退出码后同 PGID 与 setsid 常驻服务都健在，worker 干净退出。
        binary = _fake_cli(tmp_path, "normal")

        async def scenario():
            req = _request(tmp_path, binary, reap_descendants=False, agent_seconds=10)
            outcome = await _run_worker(tmp_path, isolated_worker_python, req)
            assert isinstance(outcome, Failure) and outcome.code == "TRACE_INCOMPLETE", outcome
            assert _alive(tmp_path, "same_pgid.pid")
            assert _alive(tmp_path, "setsid.pid")
            assert (tmp_path / "stdin-target").read_text() == "/dev/null"

        asyncio.run(scenario())

    def test_opt_out_reaps_on_nonzero_exit(self, tmp_path, isolated_worker_python):
        # CLI 非零退出时即使启用服务保留，也不应遗留本组或脱离会话的进程。
        binary = _fake_cli(tmp_path, "nonzero")
        req = _request(tmp_path, binary, reap_descendants=False, agent_seconds=10)
        outcome = asyncio.run(_run_worker(tmp_path, isolated_worker_python, req))
        assert isinstance(outcome, Failure) and outcome.code == "HARNESS_EXIT", outcome
        assert not _alive(tmp_path, "same_pgid.pid")
        assert not _alive(tmp_path, "setsid.pid")

    def test_opt_out_still_reaps_detached_tool_on_agent_timeout(self, tmp_path, isolated_worker_python):
        # 显式 False 遇 AGENT_TIMEOUT：subreaper 已收养全部后代，同组与 setsid 工具 0 残留。
        binary = _fake_cli(tmp_path, "timeout")

        async def scenario():
            req = _request(tmp_path, binary, reap_descendants=False, agent_seconds=1.0)
            proc = await _start_worker(tmp_path, isolated_worker_python, req)
            await _wait_for_spawn(tmp_path)
            outcome = await _finish_worker(tmp_path, proc)
            assert isinstance(outcome, Failure) and outcome.code == "AGENT_TIMEOUT", outcome
            assert not _alive(tmp_path, "harness.pid")
            assert not _alive(tmp_path, "same_pgid.pid")
            assert not _alive(tmp_path, "setsid.pid")

        asyncio.run(scenario())

    def test_opt_out_still_reaps_detached_tool_on_idle_timeout(self, tmp_path, isolated_worker_python):
        # 显式 False 遇 AGENT_IDLE_TIMEOUT：同样完整收割，包括独立 session 的 setsid 工具。
        binary = _fake_cli(tmp_path, "timeout")

        async def scenario():
            req = _request(tmp_path, binary, reap_descendants=False, agent_seconds=30, idle_seconds=0.5)
            proc = await _start_worker(tmp_path, isolated_worker_python, req)
            await _wait_for_spawn(tmp_path)
            outcome = await _finish_worker(tmp_path, proc)
            assert isinstance(outcome, Failure) and outcome.code == "AGENT_IDLE_TIMEOUT", outcome
            assert not _alive(tmp_path, "harness.pid")
            assert not _alive(tmp_path, "same_pgid.pid")
            assert not _alive(tmp_path, "setsid.pid")

        asyncio.run(scenario())

    def test_opt_out_still_reaps_detached_tool_on_external_cancel(self, tmp_path, isolated_worker_python):
        # 显式 False 遇外部 SIGTERM：取消路径仍完整收割全部后代，纯取消不发布结果。
        binary = _fake_cli(tmp_path, "timeout")

        async def scenario():
            req = _request(tmp_path, binary, reap_descendants=False, agent_seconds=30)
            proc = await _start_worker(tmp_path, isolated_worker_python, req)
            await _wait_for_spawn(tmp_path)
            proc.send_signal(signal.SIGTERM)
            stdout, stderr = await asyncio.wait_for(proc.communicate(), 30)
            assert proc.returncode != 0, (stdout.decode(), stderr.decode())
            assert not (tmp_path / "result.json").exists()
            assert not _alive(tmp_path, "harness.pid")
            assert not _alive(tmp_path, "same_pgid.pid")
            assert not _alive(tmp_path, "setsid.pid")

        asyncio.run(scenario())

    def test_cleanup_process_tree_reaps_on_late_cancel(self, tmp_path, isolated_worker_python):
        # cleanup_process_tree(reap=False) 等待期间收到迟到 CancelledError：必须补做完整收割并上抛取消。
        program = f"""import asyncio, ctypes, subprocess, sys
from pathlib import Path
import psutil
from mini_agent.process_tree import cleanup_process_tree, resolve_result_process_tree

assert ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0
work = Path({str(tmp_path)!r})
marker = str(work)
same_pgid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", marker])
setsid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", marker], start_new_session=True)
(work / "same_pgid.pid").write_text(str(same_pgid.pid))
(work / "setsid.pid").write_text(str(setsid.pid))

async def main():
    exit_wait = asyncio.create_task(asyncio.sleep(0, result=0))
    await exit_wait
    task = asyncio.create_task(cleanup_process_tree(exit_wait, reap=False))
    # 让 cleanup_process_tree 先停在 await asyncio.shield(stop_task) 上，再注入迟到取消。
    await asyncio.sleep(0)
    task.cancel("late cleanup cancel")
    stop_error, wait_cancel = await task
    assert stop_error is None, stop_error
    assert isinstance(wait_cancel, asyncio.CancelledError) and "late cleanup cancel" in str(wait_cancel)
    assert not psutil.Process().children(recursive=True)
    stdout_log, stderr_log = work / "out.stdout", work / "out.stderr"
    stdout_log.write_bytes(b"")
    stderr_log.write_bytes(b"")
    try:
        resolve_result_process_tree(0, None, stop_error, wait_cancel, stdout_log, stderr_log)
    except asyncio.CancelledError as exc:
        assert "late cleanup cancel" in str(exc)
    else:
        raise AssertionError("resolve_result_process_tree did not re-raise late CancelledError")

asyncio.run(main())
"""

        async def scenario():
            proc = await asyncio.create_subprocess_exec(
                isolated_worker_python,
                "-I",
                "-c",
                program,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), 30)
            assert proc.returncode == 0, (stdout.decode(), stderr.decode())
            assert not _alive(tmp_path, "same_pgid.pid")
            assert not _alive(tmp_path, "setsid.pid")

        asyncio.run(scenario())

    @pytest.mark.parametrize("fault", ["bridge_crash", "close_cancel"])
    def test_opt_out_reaps_daemons_on_late_bridge_crash_or_close_cancel(self, tmp_path, isolated_worker_python, fault):
        # reap_descendants=False 且 Harness rc=0 退出后，遇关桥前迟到 Bridge 崩溃或取消仍完整收割同组与 setsid 后代。
        binary = _fake_cli(tmp_path, "bridge_inflight" if fault == "bridge_crash" else "normal")
        harness_dir = tmp_path / "harness_mod"
        harness_dir.mkdir()
        (harness_dir / "late_fault_harness_fixture.py").write_text(_LATE_FAULT_HARNESS)

        async def scenario():
            req = WorkerRequest(
                str(tmp_path),
                "late-fault",
                HarnessSpec("late_fault_harness_fixture", options={"fault": fault, "binary": str(binary)}),
                ModelSettings("http://127.0.0.1:1", "late-fault", "test", {}, SequenceLimits(100, 100, 10)),
                HarnessLimits(10, 2, idle_seconds=900),
                reap_descendants=False,
            )
            proc = await _start_worker(tmp_path, isolated_worker_python, req, extra_sys_path=harness_dir)
            stdout, stderr = await asyncio.wait_for(proc.communicate(), 30)
            assert proc.returncode != 0, (stdout.decode(), stderr.decode())
            assert not (tmp_path / "result.json").exists()
            assert (tmp_path / "work/alive-at-interpret").read_text() == "yes"
            if fault == "bridge_crash":
                assert "late bridge transport crash" in (tmp_path / "fatal.txt").read_text()
            else:
                assert not (tmp_path / "fatal.txt").exists()
                assert "CancelledError" in stderr.decode()
            assert not _alive(tmp_path, "same_pgid.pid")
            assert not _alive(tmp_path, "setsid.pid")

        asyncio.run(scenario())

    def test_deferred_reap_preserves_prior_stop_unconfirmed_with_late_error(self, monkeypatch):
        # 首次收割已返回 AGENT_STOP_UNCONFIRMED 且关桥再抛异常：不重复 10s 收割，上抛含两份错误的异常组。
        from builtins import BaseExceptionGroup

        import mini_agent.process_tree as process_tree
        from mini_agent.process_tree import AgentStopUnconfirmed
        from mini_agent.worker import _reap_after_deferred_failure

        async def must_not_reap(*args, **kwargs):
            raise AssertionError("cleanup_process_tree must not run again after AGENT_STOP_UNCONFIRMED")

        monkeypatch.setattr(process_tree, "cleanup_process_tree", must_not_reap)
        with pytest.raises(BaseExceptionGroup) as exc_info:
            asyncio.run(
                _reap_after_deferred_failure(
                    Failure("AGENT_STOP_UNCONFIRMED", "stop", "survived"),
                    RuntimeError("bridge crash"),
                )
            )
        runtime_sub = exc_info.value.subgroup(RuntimeError)
        stop_sub = exc_info.value.subgroup(AgentStopUnconfirmed)
        assert runtime_sub is not None and "bridge crash" in str(runtime_sub.exceptions[0])
        assert stop_sub is not None and "survived" in str(stop_sub.exceptions[0])
