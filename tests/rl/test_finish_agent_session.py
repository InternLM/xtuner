"""Session retirement is independent of the global weight-publication barrier."""

import asyncio
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import ray

from xtuner.v1.rl.rollout.controller import (
    ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS,
    RolloutController,
    RolloutRequestState,
)
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.health_manager import RolloutHealthManager
from xtuner.v1.rl.rollout.request_gate import (
    FORWARD_TIMEOUT,
    RequestGate,
    RequestGatePoisonedError,
    SettlementReceipt,
    SettlementStatus,
    merge_settlement_statuses,
)
from xtuner.v1.rl.rollout.rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from xtuner.v1.rl.rollout.worker import ROLLOUT_CONCURRENCY_GROUP_SESSION_SETTLE, RolloutWorkerInitResult
from xtuner.v1.rl.rollout.worker_registry import RolloutWorkerRegistry


def test_finish_retires_future_requests_and_waits_for_the_original_lease():
    async def scenario():
        gate = RequestGate(wait_timeout=1)
        async with gate.request("attempt") as lease:
            finish = asyncio.create_task(gate.finish_agent_session("attempt", 1))
            await asyncio.sleep(0)
            with pytest.raises(RuntimeError, match="retired"):
                async with gate.request("attempt"):
                    raise AssertionError("retired session was admitted")
            assert not finish.done()
            lease.settlement = SettlementReceipt(True, "trace_committed")
        assert await finish == SettlementStatus("settled")
        assert (await gate.finish_agent_session("attempt", 1)).is_settled
        async with gate.request("another-attempt") as other:
            other.settlement = SettlementReceipt(True, "trace_committed")

    asyncio.run(scenario())


def test_retirement_wakes_queued_request_and_survives_new_weight_publication():
    async def scenario():
        gate = RequestGate(wait_timeout=1, initially_open=False)

        async def queued_request():
            async with gate.request("attempt"):
                raise AssertionError("retired queue entry was admitted")

        queued = asyncio.create_task(queued_request())
        await asyncio.sleep(0)
        assert (await gate.finish_agent_session("attempt", 1)).is_settled
        with pytest.raises(RuntimeError, match="retired"):
            await queued
        await gate.seal(1)
        await gate.install_version(1, 1)
        await gate.reopen(1)
        with pytest.raises(RuntimeError, match="retired"):
            async with gate.request("attempt"):
                raise AssertionError("retired session reopened")

    asyncio.run(scenario())


@pytest.mark.parametrize("retire_before_timeout", [False, True])
def test_finish_rejects_pending_backend_until_ordinary_offload(retire_before_timeout):
    async def scenario():
        gate = RequestGate(wait_timeout=1)
        async with gate.request("attempt") as lease:
            if retire_before_timeout:
                finish = asyncio.create_task(gate.finish_agent_session("attempt", 5))
                await asyncio.sleep(0)
                assert not finish.done()
            lease.settlement = SettlementReceipt(False, FORWARD_TIMEOUT)
        if not retire_before_timeout:
            finish = asyncio.create_task(gate.finish_agent_session("attempt", 5))
        status = await asyncio.wait_for(finish, 1)
        assert status.state == "pending_offload" and lease.request_id in status.detail
        assert gate.snapshot()["active"] == []
        assert gate.snapshot()["failures"] == {}
        assert gate.snapshot()["pending_backend"] == {"attempt": lease.request_id}
        assert gate.snapshot()["aborted_on_close"] == {}
        await gate.seal(1)
        await gate.confirm_offload(1)
        assert (await gate.finish_agent_session("attempt", 1)).is_settled
        with pytest.raises(RuntimeError, match="retired"):
            async with gate.request("attempt"):
                raise AssertionError("retired session was admitted after offload")

    asyncio.run(scenario())


def test_finish_cannot_clear_an_unknown_backend_exit():
    async def scenario():
        gate = RequestGate(wait_timeout=1)
        async with gate.request("attempt") as lease:
            pass
        with pytest.raises(RequestGatePoisonedError, match="MODEL_UNSETTLED"):
            await gate.finish_agent_session("attempt", 0.01)
        assert gate.snapshot()["active"] == [lease.request_id]
        assert gate.snapshot()["failures"] == {lease.request_id: "backend_or_trace_unsettled"}

    asyncio.run(scenario())


def test_poisoned_gate_takes_priority_over_closed_gate():
    # 投毒是第 3 层硬故障，即使门控随后关闭也必须抛错，不能降级成 gate_closed。
    async def scenario():
        gate = RequestGate(wait_timeout=1)
        async with gate.request("attempt"):
            pass
        await gate.close()
        with pytest.raises(RequestGatePoisonedError, match="backend_or_trace_unsettled"):
            await gate.finish_agent_session("attempt", 1)

    asyncio.run(scenario())


def test_closed_gate_reports_gate_closed_for_an_active_request():
    # 关门时仍有在途请求：返回 gate_closed，且正常完成的中止请求不写入 aborted 账本。
    async def scenario():
        gate = RequestGate(wait_timeout=1)
        async with gate.request("attempt") as lease:
            await gate.close()
            status = await gate.finish_agent_session("attempt", 1)
            assert status.state == "gate_closed" and "attempt" in status.detail
            assert gate.snapshot()["active"] == [lease.request_id]
            assert gate.snapshot()["aborted_on_close"] == {}
            lease.settlement = SettlementReceipt(True, "not_started_gate_closed")
        assert gate.snapshot()["active"] == [] and gate.snapshot()["aborted_on_close"] == {}

    asyncio.run(scenario())


def test_forward_timeout_after_close_uses_the_aborted_ledger():
    # 关门中止且后端停止未获证的请求记入 aborted_on_close，不再与转发超时共用 pending_backend。
    async def scenario():
        gate = RequestGate(wait_timeout=1)
        async with gate.request("attempt") as lease:
            await gate.close()
            lease.settlement = SettlementReceipt(False, FORWARD_TIMEOUT)
        snapshot = gate.snapshot()
        assert snapshot["aborted_on_close"] == {"attempt": lease.request_id}
        assert snapshot["pending_backend"] == {}
        status = await gate.finish_agent_session("attempt", 1)
        assert status.state == "gate_closed" and "gate closed" in status.detail

    asyncio.run(scenario())


def test_finish_reports_drain_timeout_when_the_original_lease_never_settles():
    # 原请求在预算内未排空：返回 drain_timeout，并允许结清后再次结账成功。
    async def scenario():
        gate = RequestGate(wait_timeout=1)
        async with gate.request("attempt") as lease:
            status = await gate.finish_agent_session("attempt", 0.01)
            assert status.state == "drain_timeout" and "attempt" in status.detail
            assert gate.snapshot()["active"] == [lease.request_id]
            lease.settlement = SettlementReceipt(True, "trace_committed")
        assert (await gate.finish_agent_session("attempt", 1)).is_settled

    asyncio.run(scenario())


def test_merge_settlement_statuses_keeps_the_most_severe_receipt():
    # 多入口回执按严重度合并，空集合视为已结清。
    assert merge_settlement_statuses([]) == SettlementStatus("settled")
    assert merge_settlement_statuses([SettlementStatus("settled"), SettlementStatus("pending_offload")]).state == (
        "pending_offload"
    )
    assert (
        merge_settlement_statuses(
            [SettlementStatus("gate_closed"), SettlementStatus("pending_offload"), SettlementStatus("drain_timeout")]
        ).state
        == "drain_timeout"
    )


def test_finish_agent_session_not_starved_during_pause_drain():
    # pause_generation 阻塞在 drain_requests 期间，并发 finish_agent_session 经独立并发组立即返回而不被饿死。
    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(
            address="local",
            num_cpus=1,
            num_gpus=0,
            include_dashboard=False,
            _temp_dir="/tmp/ray-finish-starve-" + uuid4().hex[:8],
            log_to_driver=False,
        )

    async def scenario():
        @ray.remote(num_cpus=0, num_gpus=0)
        class GatedDrainServer:
            def __init__(self):
                self._drain_started = asyncio.Event()
                self._release_drain = asyncio.Event()

            async def seal_requests(self, epoch: int) -> None:
                return None

            async def drain_requests(self, timeout: float) -> dict:
                self._drain_started.set()
                await self._release_drain.wait()
                return {"pending_backend": {}}

            async def wait_drain_started(self) -> None:
                await self._drain_started.wait()

            async def release_drain(self) -> None:
                self._release_drain.set()

            async def finish_agent_session(self, session_id: str, timeout: float) -> SettlementStatus:
                return SettlementStatus("settled")

        @ray.remote(num_cpus=0, num_gpus=0)
        class FakeWorker:
            def __init__(self, server):
                self._server = server

            async def get_session_server(self):
                return self._server

            async def pause_generation(self) -> bool:
                return True

        @ray.remote(num_cpus=0, num_gpus=0, concurrency_groups=ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS)
        class BarrierController(RolloutController):
            def __init__(self, worker):
                import logging

                process = RolloutServerProcess(0, (0,), (0,))
                self.registry = RolloutWorkerRegistry(
                    rollout_topology=RolloutTopology((RolloutEngine((0,), "unused", (process,)),))
                )
                self.registry.register_started_servers(
                    init_results=[
                        RolloutWorkerInitResult(0, "http://backend", "http://session", session_server=server)
                    ],
                    workers_by_rank=[worker],
                )
                self.config = SimpleNamespace(
                    cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(
                        wait_timeout=10, freeze_timeout=5, drain_timeout=10
                    ),
                    health_check_interval_seconds=1,
                    health_check_timeout_seconds=1,
                    health_check_failure_threshold=0,
                )
                self.health_manager = RolloutHealthManager(self.config, self.registry)
                self.proxy_manager = None
                self.logger = logging.getLogger(__name__)
                self._request_state = RolloutRequestState()

        server = GatedDrainServer.remote()
        worker = FakeWorker.remote(server)
        controller = BarrierController.remote(worker)
        try:
            # Ensure actor initialization completes before timing the pause/finish race.
            await controller.retire_route_sessions.remote([])
            pause_ref = controller.pause_generation.remote()
            await asyncio.wait_for(server.wait_drain_started.remote(), timeout=10.0)
            status = await asyncio.wait_for(controller.finish_agent_session.remote("attempt-1", 1.0), timeout=1.0)
            assert status == SettlementStatus("settled")
            await server.release_drain.remote()
            await asyncio.wait_for(pause_ref, timeout=5.0)
        finally:
            await server.release_drain.remote()
            ray.kill(controller, no_restart=True)
            ray.kill(worker, no_restart=True)
            ray.kill(server, no_restart=True)

    try:
        asyncio.run(scenario())
    finally:
        if owns_ray:
            ray.shutdown()


def test_assert_request_gates_healthy_uses_the_settle_group_without_worker_rpcs():
    # 默认并发组被长控制命令占满时，健康检查仍在 session_settle 组返回，且不查询 Worker 句柄。
    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(
            address="local",
            num_cpus=1,
            num_gpus=0,
            include_dashboard=False,
            _temp_dir="/tmp/ray-gate-health-" + uuid4().hex[:8],
            log_to_driver=False,
        )

    async def scenario():
        @ray.remote(num_cpus=0, num_gpus=0)
        class StatusServer:
            def __init__(self):
                self._status_calls = 0

            async def request_status(self) -> dict:
                self._status_calls += 1
                return {"failures": {"request-1": "unsettled"}}

            def status_calls(self) -> int:
                return self._status_calls

        @ray.remote(num_cpus=0, num_gpus=0)
        class FakeWorker:
            def __init__(self):
                self._server_calls = 0

            def get_session_server(self):
                self._server_calls += 1
                return None

            def session_server_calls(self) -> int:
                return self._server_calls

        @ray.remote(
            num_cpus=0,
            num_gpus=0,
            max_concurrency=1,
            concurrency_groups=ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS,
        )
        class HealthController(RolloutController):
            def __init__(self, worker, server):
                import logging

                process = RolloutServerProcess(0, (0,), (0,))
                self.registry = RolloutWorkerRegistry(
                    rollout_topology=RolloutTopology((RolloutEngine((0,), "unused", (process,)),))
                )
                self.registry.register_started_servers(
                    init_results=[
                        RolloutWorkerInitResult(0, "http://backend", "http://session", session_server=server)
                    ],
                    workers_by_rank=[worker],
                )
                self.config = SimpleNamespace(
                    cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(
                        wait_timeout=10, freeze_timeout=5, drain_timeout=10
                    ),
                    health_check_interval_seconds=1,
                    health_check_timeout_seconds=1,
                    health_check_failure_threshold=0,
                )
                self.health_manager = RolloutHealthManager(self.config, self.registry)
                self.proxy_manager = None
                self.logger = logging.getLogger(__name__)
                self._request_state = RolloutRequestState()
                self._blocked = False

            async def block_default_group(self) -> None:
                self._blocked = True
                await asyncio.sleep(3.0)

            @ray.method(concurrency_group=ROLLOUT_CONCURRENCY_GROUP_SESSION_SETTLE)
            async def wait_blocked(self) -> None:
                while not self._blocked:
                    await asyncio.sleep(0.01)

        server = StatusServer.remote()
        worker = FakeWorker.remote()
        controller = HealthController.remote(worker, server)
        try:
            # 默认组只有 1 个并发槽：该命令占满后，默认组上的健康检查会排队 ~3 秒。
            blocked = controller.block_default_group.remote()
            await asyncio.wait_for(controller.wait_blocked.remote(), timeout=30.0)
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="Unsettled requests"):
                await controller.assert_request_gates_healthy.remote()
            assert time.monotonic() - started < 1.0
            # 健康检查直接使用注册表缓存的 SessionServer 句柄，不向 Worker 默认组发查询 RPC。
            assert await worker.session_server_calls.remote() == 0
            assert await server.status_calls.remote() == 1
            await asyncio.wait_for(blocked, timeout=10.0)
        finally:
            ray.kill(controller, no_restart=True)
            ray.kill(worker, no_restart=True)
            ray.kill(server, no_restart=True)

    try:
        asyncio.run(scenario())
    finally:
        if owns_ray:
            ray.shutdown()


def test_hung_session_server_is_a_hard_failure_not_drain_timeout():
    # SessionServer 彻底卡死时由外层 inner + rpc_grace 触发第 3 层硬故障，绝不伪装成 drain_timeout。
    owns_ray = not ray.is_initialized()
    if owns_ray:
        ray.init(
            address="local",
            num_cpus=1,
            num_gpus=0,
            include_dashboard=False,
            _temp_dir="/tmp/ray-hung-settle-" + uuid4().hex[:8],
            log_to_driver=False,
        )

    async def scenario():
        import logging

        from mini_agent import ModelSettings, SequenceLimits

        from xtuner.v1.rl.agent_loop.trial_agent_loop import error_handling
        from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, TaskInput, TrialContext

        class Records(logging.Handler):
            def __init__(self):
                super().__init__()
                self.records: list[dict] = []

            def emit(self, record):
                fields = getattr(record, "production_exception", None)
                if fields and fields.get("phase") == "model/settle":
                    self.records.append(fields)

        @ray.remote(num_cpus=0, num_gpus=0)
        class HungSessionServer:
            async def finish_agent_session(self, session_id: str, timeout: float):
                await asyncio.sleep(30)

        @ray.remote(num_cpus=0, num_gpus=0)
        class FakeWorker:
            def get_session_server(self):
                return None

        @ray.remote(num_cpus=0, num_gpus=0, concurrency_groups=ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS)
        class HungSessionController(RolloutController):
            def __init__(self, worker, server):
                process = RolloutServerProcess(0, (0,), (0,))
                self.registry = RolloutWorkerRegistry(
                    rollout_topology=RolloutTopology((RolloutEngine((0,), "unused", (process,)),))
                )
                self.registry.register_started_servers(
                    init_results=[
                        RolloutWorkerInitResult(0, "http://backend", "http://session", session_server=server)
                    ],
                    workers_by_rank=[worker],
                )
                self.config = SimpleNamespace(
                    cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(
                        wait_timeout=10, freeze_timeout=5, drain_timeout=10
                    ),
                    health_check_interval_seconds=1,
                    health_check_timeout_seconds=1,
                    health_check_failure_threshold=0,
                )
                self.health_manager = RolloutHealthManager(self.config, self.registry)
                self.proxy_manager = None
                self.logger = logging.getLogger(__name__)
                self._request_state = RolloutRequestState()

        server = HungSessionServer.remote()
        worker = FakeWorker.remote()
        controller = HungSessionController.remote(worker, server)
        handler = Records()
        error_handling.logger.addHandler(handler)
        ctx = TrialContext(
            TaskInput(("test", "hung"), "settle", {}),
            "hung-" + uuid4().hex,
            Path("/tmp") / f"hung-settle-{uuid4().hex}",
            Budgets(attempt=10, request=0.2),
            ModelSettings("http://unused", "hung", "test", {}, SequenceLimits(100, 100, 10)),
            controller,
            fail_fast=False,
        )
        try:
            started = time.monotonic()
            with pytest.raises(RuntimeError, match="control-plane settlement RPC hung"):
                await asyncio.wait_for(ctx.settle_session(rpc_grace=0.3), timeout=5.0)
            elapsed = time.monotonic() - started
            assert 0.4 <= elapsed < 1.0
            assert [record["isolation"] for record in handler.records] == [{"model_session": "unconfirmed"}]
        finally:
            error_handling.logger.removeHandler(handler)
            ray.kill(controller, no_restart=True)
            ray.kill(worker, no_restart=True)
            ray.kill(server, no_restart=True)

    try:
        asyncio.run(scenario())
    finally:
        if owns_ray:
            ray.shutdown()
