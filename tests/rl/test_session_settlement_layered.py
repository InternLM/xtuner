"""Layered session settlement: value receipts, bounded shutdown and one settlement budget.

TestAffinityRouterShutdownSafety
    test_concurrent_retire_and_close_never_block_on_the_router_loop
    test_proxy_manager_retire_and_close_are_thread_safe

TestWorkerAndDriverSettlementBudget
    test_driver_reuses_the_worker_settlement_receipt
    test_fail_fast_raises_instead_of_degrading_the_drain_timeout
    test_control_plane_hang_is_a_hard_failure_for_both_fail_fast_values

TestDiscardedTraceSessions
    test_discarded_session_ignores_late_writes
"""

import asyncio
import sys
import time
from builtins import ExceptionGroup
from types import SimpleNamespace
from uuid import uuid4

import pytest
import ray
from mini_agent import Failure, ModelSettings, SequenceLimits

from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import (
    Budgets,
    TaskInput,
    Trial,
    TrialConfig,
    TrialContext,
    TrialResult,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.execution import execute_trial
from xtuner.v1.rl.rollout.affinity_router import SessionAffinityRouter
from xtuner.v1.rl.rollout.proxy_manager import RolloutProxyManager
from xtuner.v1.rl.rollout.request_gate import SettlementStatus
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore, TokenizedSegment


@pytest.fixture(scope="module")
def cpu_ray():
    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(
            address="local",
            num_cpus=4,
            num_gpus=0,
            include_dashboard=False,
            _temp_dir="/tmp/ray-settlement-" + uuid4().hex[:8],
            log_to_driver=False,
        )
    yield
    if owns_ray:
        ray.shutdown()


@pytest.fixture(scope="module", autouse=True)
def ship_settlement_trials():
    # 仅测试扩展类按值传输；生产模块仍按正常路径导入。
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    yield
    ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])


@ray.remote(num_cpus=0, num_gpus=0)
class SettlementControlPlane:
    """Fake control plane that spends a configured settlement delay per
    receipt."""

    def __init__(self):
        self._delay = 0.0
        self._state = "settled"
        self._calls = 0

    def configure(self, delay: float, state: str) -> None:
        self._delay = delay
        self._state = state
        self._calls = 0

    async def finish_agent_session(self, session_id: str, timeout: float) -> SettlementStatus:
        self._calls += 1
        await asyncio.sleep(self._delay)
        return SettlementStatus(self._state, f"MODEL_UNSETTLED: session {session_id} observed {self._state}")

    def call_count(self) -> int:
        return self._calls


@pytest.fixture(scope="module")
def settlement_control(cpu_ray):
    # 复用同一个 actor，避免每次创建 actor 时重复支付工作进程导入成本。
    actor = SettlementControlPlane.remote()
    ray.get(actor.configure.remote(0.0, "settled"))
    yield actor
    ray.kill(actor, no_restart=True)


@pytest.fixture(scope="module")
def warm_trial_worker(settlement_control, tmp_path_factory):
    """Pay the first ray_task import cost before any settlement timing."""

    async def scenario():
        await settlement_control.configure.remote(0.0, "settled")
        ctx = settlement_context(tmp_path_factory.mktemp("warmup"), settlement_control, request=5.0, fail_fast=False)
        outcome = await asyncio.wait_for(
            execute_trial(WorkerGateTrialConfig(), ctx, dispatch_mode="ray_task", trial_cpus=0.1), timeout=120
        )
        assert outcome == TrialResult(1.0, observed_request_ids=[])

    asyncio.run(scenario())


class WorkerGateTrial(Trial):
    """Mirror `run_agent`'s pre-grade gate: settle once in the Worker, then
    return the Failure."""

    async def run(self) -> TrialResult | Failure:
        if isinstance(unsettled := await self.ctx.settle_session(), Failure):
            return unsettled
        return TrialResult(1.0, observed_request_ids=[])


class WorkerGateTrialConfig(TrialConfig):
    def build(self, ctx: TrialContext) -> Trial:
        return WorkerGateTrial(self, ctx)


def settlement_context(tmp_path, control, *, request: float, fail_fast: bool) -> TrialContext:
    return TrialContext(
        TaskInput(("test", "settle"), "settle", {}),
        "settle-" + uuid4().hex,
        tmp_path / "attempt",
        Budgets(attempt=20, request=request),
        ModelSettings("http://unused", "settle", "test", {}, SequenceLimits(100, 100, 10)),
        control,
        fail_fast=fail_fast,
    )


class TestAffinityRouterShutdownSafety:
    """跨线程关停：退路由与关闭并发时不得阻塞调用方事件循环。"""

    def test_concurrent_retire_and_close_never_block_on_the_router_loop(self):
        # 行为: close() 与大量 retire_sessions_async 并发时无 60s 阻塞、无 Event loop is closed 崩溃。
        async def scenario():
            router = SessionAffinityRouter("127.0.0.1")
            started = time.monotonic()

            async def retire(index: int) -> None:
                await router.retire_sessions_async([f"session-{index}"])
                # 第二次退休可能撞上关闭中的循环，必须安全返回。
                await router.retire_sessions_async([f"session-{index}"])

            tasks = [asyncio.create_task(retire(index)) for index in range(50)]
            closer = asyncio.create_task(asyncio.to_thread(router.close))
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)
            await asyncio.wait_for(closer, timeout=70)
            assert time.monotonic() - started < 15

        asyncio.run(scenario())

    def test_proxy_manager_retire_and_close_are_thread_safe(self, cpu_ray, tmp_path):
        # 行为: RolloutProxyManager 先原子摘除路由引用再关闭；并发退休无阻塞、无关闭态异常。
        config = SimpleNamespace(
            routed_proxy_url="http://127.0.0.1:9/v1",
            routed_proxy_admin_url="http://127.0.0.1:9",
            cross_weight_update_rollout=None,
            model_name="test",
            worker_log_dir=tmp_path / "logs",
            session_affinity=True,
            session_http_max_body_bytes=1 << 20,
        )

        async def scenario():
            manager = RolloutProxyManager(config)
            started = time.monotonic()

            async def retire(index: int) -> None:
                await manager.retire_sessions_async([f"session-{index}"])

            tasks = [asyncio.create_task(retire(index)) for index in range(50)]
            tasks.append(asyncio.create_task(asyncio.to_thread(manager.retire_sessions, ["sync-session"])))
            closer = asyncio.create_task(asyncio.to_thread(manager.close))
            await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)
            await asyncio.wait_for(closer, timeout=70)
            # 关闭后的退休立即返回，不会等待已停止的路由循环。
            await asyncio.wait_for(manager.retire_sessions_async(["after-close"]), timeout=1)
            assert time.monotonic() - started < 15

        asyncio.run(scenario())


class TestWorkerAndDriverSettlementBudget:
    """Worker 判分前闸门与 Driver 终态兜底共享同一份结算回执。"""

    def test_driver_reuses_the_worker_settlement_receipt(self, warm_trial_worker, settlement_control, tmp_path):
        # 行为: Worker 结算返回 drain_timeout(Failure) 后，Driver 不再耗第二个 request 预算。
        async def scenario():
            await settlement_control.configure.remote(0.8, "drain_timeout")
            ctx = settlement_context(tmp_path, settlement_control, request=0.8, fail_fast=False)
            started = time.monotonic()
            outcome = await asyncio.wait_for(
                execute_trial(WorkerGateTrialConfig(), ctx, dispatch_mode="ray_task", trial_cpus=0.1), timeout=20
            )
            elapsed = time.monotonic() - started
            calls = await settlement_control.call_count.remote()
            assert isinstance(outcome, Failure) and (outcome.code, outcome.phase) == (
                "MODEL_UNSETTLED",
                "model/settle",
            )
            # 一次结算调用对应一次 record_production_exception，证明没有第二轮 900s 罚等。
            assert calls == 1, "Driver must reuse the Worker receipt instead of settling a second time"
            # 单份预算约 0.8 秒；二次罚等会超过 1.6 秒。
            assert elapsed < 1.5

        asyncio.run(scenario())

    def test_fail_fast_raises_instead_of_degrading_the_drain_timeout(self, settlement_control, tmp_path):
        # 行为: fail_fast=True 时已确认退休的排空超时抛出停训，而不是降级成单条 Failure。
        async def scenario():
            await settlement_control.configure.remote(0.2, "drain_timeout")
            ctx = settlement_context(tmp_path, settlement_control, request=0.2, fail_fast=True)
            with pytest.raises(ExceptionGroup) as raised:
                await asyncio.wait_for(
                    execute_trial(WorkerGateTrialConfig(), ctx, dispatch_mode="ray_task", trial_cpus=0.1),
                    timeout=20,
                )
            # Worker 端的结算超时与远端任务异常一并保留，不能降级成单条 Failure。
            assert any(
                isinstance(error, TimeoutError) and "MODEL_UNSETTLED" in str(error)
                for error in raised.value.exceptions
            )

        asyncio.run(scenario())

    @pytest.mark.parametrize("fail_fast", [False, True])
    def test_control_plane_hang_is_a_hard_failure_for_both_fail_fast_values(
        self, settlement_control, tmp_path, fail_fast
    ):
        # 行为: 控制面卡死触发外层 inner + rpc_grace 超时，无论 fail_fast 一律抛第 3 层硬故障。
        async def scenario():
            # 结算延迟远大于外层预算，模拟控制面失联。
            await settlement_control.configure.remote(0.5, "settled")
            ctx = settlement_context(tmp_path, settlement_control, request=0.05, fail_fast=fail_fast)
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="control-plane settlement RPC hung"):
                await asyncio.wait_for(ctx.settle_session(rpc_grace=0.05), timeout=1.0)
            assert time.monotonic() - started < 1.0

        asyncio.run(scenario())


class TestDiscardedTraceSessions:
    """废弃会话的晚到写入不得重建 Trie 或钉住路由引用。"""

    def test_discarded_session_ignores_late_writes(self, cpu_ray):
        # 行为: release_sessions(discard=True) 后 insert/keys 均不重建会话。
        async def scenario():
            store = RolloutTraceStore.remote()
            sid = "discarded-" + uuid4().hex
            segment = TokenizedSegment(
                text="A", token_ids=[2], labels=[2], logprobs=[0.0], request_id="request", model_step=0
            )
            try:
                assert await store.release_sessions.remote([sid], discard=True) == []
                assert await store.insert.remote(sid, "TA", segment) is None
                assert await store.keys.remote(sid) == []
                assert await store.list_sessions.remote() == []
                # 未废弃的会话仍可正常写入，证明拦截只作用于墓碑集合。
                assert await store.insert.remote("live", "TA", segment) is None
                assert await store.list_sessions.remote() == ["live"]
            finally:
                await store.release_sessions.remote(["live"])
                ray.kill(store, no_restart=True)

        asyncio.run(scenario())


class TestSettlementObservation:
    """model/settle 阶段把 MODEL_UNSETTLED 回执标记为失败 span。"""

    def test_failed_receipt_marks_the_phase_failed(self, tmp_path):
        # 行为: settle_session 返回 Failure 时 phase_finished 的 status 非 completed 且带错误码。
        import json

        from xtuner.v1.rl.observability import Observation

        async def finish(*_):
            return SettlementStatus("pending_offload", "MODEL_UNSETTLED: request awaits offload")

        async def scenario():
            control = SimpleNamespace(finish_agent_session=SimpleNamespace(remote=finish))
            ctx = settlement_context(tmp_path, control, request=1.0, fail_fast=False)
            with Observation(tmp_path / "obs", {"run_id": "smoke", "session_id": ctx.session_id}).activate():
                failure = await ctx.settle_session()
            assert isinstance(failure, Failure) and failure.code == "MODEL_UNSETTLED"
            events = []
            for path in sorted((tmp_path / "obs").rglob("events.*.jsonl")):
                events.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
            (finished,) = [
                event
                for event in events
                if event.get("event") == "phase_finished" and event["data"]["phase"] == "model/settle"
            ]
            assert finished["data"]["status"] == "failed"
            assert finished["data"]["error"]["code"] == "MODEL_UNSETTLED"

        asyncio.run(scenario())
