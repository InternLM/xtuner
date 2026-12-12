"""请求态感知的空闲看门狗：只在没有在途模型请求时计时。

- TestBridgeIdleWatchdog
  - test_model_request_in_flight_freezes_the_timer
  - test_count_tokens_bypass_does_not_freeze_the_timer
- TestWorkerIdleWatchdog
  - test_silent_turn_returns_idle_timeout_and_reaps_setsid_descendants
  - test_three_times_idle_slow_request_freezes_the_timer
  - test_round_gaps_shorter_than_idle_do_not_trip
  - test_disabled_watchdog_defers_to_agent_budget
  - test_idle_timeout_does_not_leak_cancellation_count
  - test_external_cancel_during_idle_cleanup_propagates
"""

import asyncio
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import httpx
import psutil
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from mini_agent import (
    AgentReport,
    Failure,
    HarnessLimits,
    HarnessSpec,
    ModelSettings,
    SequenceLimits,
    WorkerRequest,
    decode_worker_result,
)
from mini_agent.bridge import SessionBridge
from mini_agent.harness_api import HarnessAdapter, HarnessContext, HarnessOutcome, Invocation
from mini_agent.worker import _run_harness_in_bridge
from test_bridge import model_server, request


def _chat_reply(index: int) -> web.Response:
    return web.json_response(
        {
            "id": f"idle-{index}",
            "object": "chat.completion",
            "created": 0,
            "model": "actual-model",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )


class TestBridgeIdleWatchdog:
    """Bridge 层：真实模型请求冻结空闲计时，只读旁路不参与计时。"""

    def test_model_request_in_flight_freezes_the_timer(self):
        # 请求在途 3×idle 时计时器完全不触发；请求结束后重新计时并到期。
        async def scenario():
            release, started = asyncio.Event(), asyncio.Event()

            async def model(req):
                started.set()
                await release.wait()
                return _chat_reply(1)

            async with model_server(model) as url, SessionBridge(request(url), "chat") as bridge:
                async with httpx.AsyncClient(trust_env=False, timeout=10) as client:
                    pending = asyncio.create_task(
                        client.post(
                            bridge.url + "/v1/chat/completions",
                            headers={"Authorization": "Bearer " + bridge.token},
                            json={"messages": []},
                        )
                    )
                    await asyncio.wait_for(started.wait(), 2)
                    idle = asyncio.create_task(bridge.wait_idle_timeout(0.2))
                    await asyncio.sleep(0.6)
                    assert bridge.in_flight_requests == 1 and not idle.done() and not pending.done()
                    release.set()
                    assert (await pending).status_code == 200
                    assert bridge.in_flight_requests == 0 and not idle.done()
                    await asyncio.wait_for(idle, 2)

        asyncio.run(scenario())

    def test_count_tokens_bypass_does_not_freeze_the_timer(self):
        # count_tokens 是只读旁路：不登记在途请求，不阻塞看门狗到期。
        async def upstream(req):
            await asyncio.sleep(0.6)
            return web.json_response({"input_tokens": 3})

        async def scenario():
            app = web.Application()
            app.router.add_post("/v1/messages/count_tokens", upstream)
            async with TestServer(app) as server:
                bridge = SessionBridge(request(str(server.make_url("")).rstrip("/")), "anthropic")
                async with bridge, httpx.AsyncClient(trust_env=False, timeout=5) as client:
                    counting = asyncio.create_task(
                        client.post(
                            bridge.url + "/v1/messages/count_tokens",
                            headers={"x-api-key": bridge.token},
                            json={"messages": []},
                        )
                    )
                    await asyncio.sleep(0.1)
                    assert bridge.in_flight_requests == 0
                    await asyncio.wait_for(bridge.wait_idle_timeout(0.15), 1)
                    assert (await counting).status_code == 200

        asyncio.run(scenario())


async def _run_idle_worker(
    tmp_path: Path,
    isolated_worker_python: str,
    *,
    mode: str,
    idle_seconds: float | None,
    agent_seconds: float = 10.0,
    slow_first_request: bool = False,
) -> tuple[AgentReport | Failure, list[dict]]:
    # 安装真实第三方 Harness；只由外部模型服务器控制响应延迟。
    site = (
        Path(isolated_worker_python).parent.parent
        / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
    (site / "worker_harness_fixture.py").write_bytes(
        Path(__file__).with_name("worker_harness_fixture.py").read_bytes()
    )
    calls: list[dict] = []

    async def model(req):
        calls.append(await req.json())
        if slow_first_request and len(calls) == 1:
            await asyncio.sleep(0.9)  # 3× idle_seconds：在途期间空闲计时必须完全冻结。
        return _chat_reply(len(calls))

    async with model_server(model) as url:
        req = WorkerRequest(
            str(tmp_path),
            "idle",
            HarnessSpec("worker_harness_fixture", options={"mode": mode}),
            ModelSettings(url, "idle", "test", {}, SequenceLimits(1000, 1000, 100)),
            HarnessLimits(agent_seconds, 3, idle_seconds=idle_seconds),
        )
        request_file, result = tmp_path / "request.json", tmp_path / "result.json"
        request_file.write_text(json.dumps(asdict(req)))
        process = await asyncio.create_subprocess_exec(
            isolated_worker_python,
            "-I",
            "-m",
            "mini_agent.worker",
            "--request",
            str(request_file),
            "--result",
            str(result),
            "--fatal",
            str(tmp_path / "fatal.txt"),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(process.communicate(), 20)
        assert process.returncode == 0, (stdout.decode(), stderr.decode())
        assert not (tmp_path / "fatal.txt").exists()
        return decode_worker_result(result.read_bytes()), calls


class TestWorkerIdleWatchdog:
    """Worker 层：只有模型请求之间的静默才计时，超时后收割整棵进程树。"""

    def test_silent_turn_returns_idle_timeout_and_reaps_setsid_descendants(self, tmp_path, isolated_worker_python):
        # 无在途请求的静默超过 idle_seconds：返回 AGENT_IDLE_TIMEOUT，setsid 后代零残留。
        outcome, _ = asyncio.run(
            _run_idle_worker(tmp_path, isolated_worker_python, mode="idle_silent", idle_seconds=0.25)
        )
        assert isinstance(outcome, Failure) and outcome.code == "AGENT_IDLE_TIMEOUT", outcome
        assert not psutil.pid_exists(int((tmp_path / "idle-descendant.pid").read_text()))

    def test_three_times_idle_slow_request_freezes_the_timer(self, tmp_path, isolated_worker_python):
        # 单个模型请求耗时 3×idle，在途期间计时冻结，随后第二轮正常完成。
        outcome, calls = asyncio.run(
            _run_idle_worker(
                tmp_path, isolated_worker_python, mode="idle_slow", idle_seconds=0.3, slow_first_request=True
            )
        )
        assert isinstance(outcome, AgentReport) and outcome.terminal == "Complete", outcome
        assert len(outcome.observed_request_ids) == 2 and len(calls) == 2

    def test_round_gaps_shorter_than_idle_do_not_trip(self, tmp_path, isolated_worker_python):
        # 三轮请求的间隔均小于 idle，总时长超过 idle 也正常完成。
        outcome, calls = asyncio.run(
            _run_idle_worker(tmp_path, isolated_worker_python, mode="idle_gaps", idle_seconds=0.6)
        )
        assert isinstance(outcome, AgentReport) and outcome.terminal == "Complete", outcome
        assert len(outcome.observed_request_ids) == 3 and len(calls) == 3

    def test_disabled_watchdog_defers_to_agent_budget(self, tmp_path, isolated_worker_python):
        # idle_seconds=None 关闭看门狗：静默仍由 agent 总预算以 AGENT_TIMEOUT 兜底。
        outcome, _ = asyncio.run(
            _run_idle_worker(
                tmp_path, isolated_worker_python, mode="idle_silent", idle_seconds=None, agent_seconds=0.8
            )
        )
        assert isinstance(outcome, Failure) and outcome.code == "AGENT_TIMEOUT", outcome
        assert not psutil.pid_exists(int((tmp_path / "idle-descendant.pid").read_text()))


class _SilentHarness(HarnessAdapter):
    """测试内真实子进程 Harness：静默等待，不发模型请求。"""

    protocol = "chat"

    def __init__(self, marker: Path | None = None) -> None:
        self.marker = marker

    def prepare(self, options, ctx):
        if self.marker is None:
            script = "import time; time.sleep(60)"
        else:
            script = (
                "import subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', "
                "'import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'], "
                "start_new_session=True)\n"
                f"open({str(self.marker)!r}, 'w').write(str(child.pid))\n"
                "time.sleep(60)\n"
            )
        return Invocation((sys.executable, "-c", script), ctx.workspace, dict(os.environ))

    def interpret(self, output, ctx):
        return HarnessOutcome("Complete")


def _worker_request(tmp_path: Path, *, idle_seconds: float) -> WorkerRequest:
    return WorkerRequest(
        str(tmp_path),
        "idle",
        HarnessSpec("unused"),
        ModelSettings("http://127.0.0.1:1", "idle", "mock", {}, SequenceLimits(100, 100, 10)),
        HarnessLimits(30, 5, idle_seconds=idle_seconds),
    )


def _harness_context(tmp_path: Path, bridge: SessionBridge, req: WorkerRequest) -> HarnessContext:
    work_dir = tmp_path / "work"
    work_dir.mkdir()
    return HarnessContext(
        workspace=str(tmp_path),
        instruction="idle",
        bridge_url=bridge.url,
        bridge_token=bridge.token,
        work_dir=work_dir,
        model=req.model,
        limits=req.limits,
        tool_user=None,
        tool_env=dict(os.environ),
        env={},
    )


class TestWorkerIdleCancellation:
    """Worker 层：空闲取消必须抵消自身计数，且不能吞掉收尾期间的外部取消。"""

    def test_idle_timeout_does_not_leak_cancellation_count(self, tmp_path):
        # 空闲超时返回 AGENT_IDLE_TIMEOUT 后，主任务 cancelling() 必须回到 0。
        async def scenario():
            req = _worker_request(tmp_path, idle_seconds=0.2)
            async with SessionBridge(req, "chat") as bridge:
                ctx = _harness_context(tmp_path, bridge, req)
                owner = asyncio.current_task()
                result = await _run_harness_in_bridge(_SilentHarness(), req, ctx, bridge, tmp_path / "work")
                assert isinstance(result, Failure) and result.code == "AGENT_IDLE_TIMEOUT", result
                assert owner.cancelling() == 0

        asyncio.run(scenario())

    def test_external_cancel_during_idle_cleanup_propagates(self, tmp_path):
        # 空闲收割期间到达的外部取消必须继续传播，不能被吞成 AGENT_IDLE_TIMEOUT。
        async def scenario():
            req = _worker_request(tmp_path, idle_seconds=0.2)
            marker = tmp_path / "child.pid"
            async with SessionBridge(req, "chat") as bridge:
                ctx = _harness_context(tmp_path, bridge, req)
                owner = asyncio.current_task()
                # 子进程忽略 SIGTERM，收割至少等待 2s；此时补发一次外部取消。
                asyncio.get_running_loop().call_later(0.6, owner.cancel)
                with pytest.raises(BaseExceptionGroup):
                    await _run_harness_in_bridge(_SilentHarness(marker), req, ctx, bridge, tmp_path / "work")
                assert marker.exists()
                assert not psutil.pid_exists(int(marker.read_text()))

        asyncio.run(scenario())
