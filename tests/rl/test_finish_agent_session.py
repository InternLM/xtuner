"""Session retirement is independent of the global weight-publication barrier."""

import asyncio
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
from xtuner.v1.rl.rollout.request_gate import FORWARD_TIMEOUT, PendingBackendError, RequestGate, SettlementReceipt
from xtuner.v1.rl.rollout.rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from xtuner.v1.rl.rollout.worker import RolloutWorkerInitResult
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
        await finish
        await gate.finish_agent_session("attempt", 1)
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
        await gate.finish_agent_session("attempt", 1)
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
        with pytest.raises(PendingBackendError, match=lease.request_id):
            await asyncio.wait_for(finish, 1)
        assert gate.snapshot()["active"] == []
        assert gate.snapshot()["failures"] == {}
        assert gate.snapshot()["pending_backend"] == {"attempt": lease.request_id}
        await gate.seal(1)
        await gate.confirm_offload(1)
        await gate.finish_agent_session("attempt", 1)
        with pytest.raises(RuntimeError, match="retired"):
            async with gate.request("attempt"):
                raise AssertionError("retired session was admitted after offload")

    asyncio.run(scenario())


def test_finish_cannot_clear_an_unknown_backend_exit():
    async def scenario():
        gate = RequestGate(wait_timeout=1)
        async with gate.request("attempt") as lease:
            pass
        with pytest.raises(RuntimeError, match="MODEL_UNSETTLED"):
            await gate.finish_agent_session("attempt", 0.01)
        assert gate.snapshot()["active"] == [lease.request_id]
        assert gate.snapshot()["failures"] == {lease.request_id: "backend_or_trace_unsettled"}

    asyncio.run(scenario())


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

            async def finish_agent_session(self, session_id: str, timeout: float) -> None:
                return None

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
                    init_results=[RolloutWorkerInitResult(0, "http://backend", "http://session")],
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
            await asyncio.wait_for(controller.finish_agent_session.remote("attempt-1", 1.0), timeout=1.0)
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
