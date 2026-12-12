"""默认收干净进程树，显式关闭时才保留已脱离 PGID 的常驻服务。

TestProcessTreeDaemonRetention:
    test_default_reap_kills_setsid_daemon_after_clean_exit
    test_opt_out_preserves_setsid_daemon_after_clean_exit
    test_opt_out_still_kills_harness_process_group_on_timeout
"""

import asyncio
import json
import os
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


# 假 codex CLI：同时启动同 PGID 工具子进程与 setsid 守护进程，再按模式结束。
_FAKE_CLI = """import os, subprocess, sys, time
from pathlib import Path
same_pgid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
setsid = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
Path("harness.pid").write_text(str(os.getpid()))
Path("same_pgid.pid").write_text(str(same_pgid.pid))
Path("setsid.pid").write_text(str(setsid.pid))
if MODE == "timeout":
    time.sleep(60)
else:
    print('{"type":"turn.completed"}')
"""


@pytest.fixture(autouse=True)
def _kill_leftover_daemons(tmp_path):
    yield
    for name in ("harness.pid", "same_pgid.pid", "setsid.pid"):
        path = tmp_path / name
        if not path.exists():
            continue
        try:
            psutil.Process(int(path.read_text())).kill()
        except (psutil.NoSuchProcess, ValueError):
            pass


def _fake_cli(tmp_path: Path, mode: str) -> Path:
    binary = tmp_path / "fake-codex"
    binary.write_text("#!" + sys.executable + "\n" + f"MODE = {mode!r}\n" + _FAKE_CLI)
    binary.chmod(0o755)
    return binary


async def _start_worker(tmp_path: Path, isolated_worker_python: str, req: WorkerRequest):
    request = tmp_path / "request.json"
    request.write_text(json.dumps(asdict(req)))
    return await asyncio.create_subprocess_exec(
        isolated_worker_python,
        "-I",
        "-m",
        "mini_agent.worker",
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


def _request(tmp_path: Path, binary: Path, *, reap_descendants: bool, agent_seconds: float) -> WorkerRequest:
    return WorkerRequest(
        str(tmp_path),
        "daemon",
        HarnessSpec("codex", options={"codex_bin": str(binary)}),
        ModelSettings("http://127.0.0.1:1", "daemon", "test", {}, SequenceLimits(100, 100, 10)),
        HarnessLimits(agent_seconds, 2),
        reap_descendants=reap_descendants,
    )


def _pid(tmp_path: Path, name: str) -> int:
    return int((tmp_path / name).read_text())


def _alive(tmp_path: Path, name: str) -> bool:
    # 已杀死但未被 init 收割的僵尸不算存活。
    pid = _pid(tmp_path, name)
    try:
        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


class TestProcessTreeDaemonRetention:
    """Worker 层：reap_descendants 决定 Harness 正常退出后是否保留 setsid 常驻服务。"""

    def test_default_reap_kills_setsid_daemon_after_clean_exit(self, tmp_path, isolated_worker_python):
        # 默认 True：Harness 正常退出后，同组工具与 setsid 守护进程全部被回收。
        binary = _fake_cli(tmp_path, "normal")

        async def scenario():
            req = _request(tmp_path, binary, reap_descendants=True, agent_seconds=10)
            outcome = await _run_worker(tmp_path, isolated_worker_python, req)
            assert isinstance(outcome, Failure) and outcome.code == "TRACE_INCOMPLETE", outcome
            assert not psutil.pid_exists(_pid(tmp_path, "same_pgid.pid"))
            assert not psutil.pid_exists(_pid(tmp_path, "setsid.pid"))

        asyncio.run(scenario())

    def test_opt_out_preserves_setsid_daemon_after_clean_exit(self, tmp_path, isolated_worker_python):
        # 显式 False：Harness 正常退出后，Verifier 仍可访问的守护进程保持存活，worker 干净退出。
        binary = _fake_cli(tmp_path, "normal")

        async def scenario():
            req = _request(tmp_path, binary, reap_descendants=False, agent_seconds=10)
            outcome = await _run_worker(tmp_path, isolated_worker_python, req)
            assert isinstance(outcome, Failure) and outcome.code == "TRACE_INCOMPLETE", outcome
            assert _alive(tmp_path, "setsid.pid")

        asyncio.run(scenario())

    def test_opt_out_still_kills_harness_process_group_on_timeout(self, tmp_path, isolated_worker_python):
        # 显式 False 遇 AGENT_TIMEOUT：Harness 自身进程组仍被彻底清理，只有 setsid 守护进程存活。
        binary = _fake_cli(tmp_path, "timeout")

        async def scenario():
            req = _request(tmp_path, binary, reap_descendants=False, agent_seconds=3)
            proc = await _start_worker(tmp_path, isolated_worker_python, req)
            # 先确认真实 Harness 已拉起两个子进程，再等 Agent 预算到期触发进程组回收。
            async with asyncio.timeout(3):
                while not (tmp_path / "harness.pid").exists():
                    await asyncio.sleep(0.02)
            outcome = await _finish_worker(tmp_path, proc)
            assert isinstance(outcome, Failure) and outcome.code == "AGENT_TIMEOUT", outcome
            assert not _alive(tmp_path, "harness.pid")
            assert not _alive(tmp_path, "same_pgid.pid")
            assert _alive(tmp_path, "setsid.pid")

        asyncio.run(scenario())
