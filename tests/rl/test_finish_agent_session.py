"""Session retirement is independent of the global weight-publication barrier."""

import asyncio

import pytest

from xtuner.v1.rl.rollout.request_gate import RequestGate, SettlementReceipt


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


def test_finish_waits_for_certified_timeout_recovery_in_the_original_barrier():
    async def scenario():
        gate = RequestGate(wait_timeout=1)
        async with gate.request("attempt") as lease:
            pass  # The backend outcome is still unknown after HTTP forwarding ended.
        finish = asyncio.create_task(gate.finish_agent_session("attempt", 1))
        await asyncio.sleep(0)
        assert not finish.done()
        await gate.seal(1)
        await gate.settle_after_backend_sleep(1, {lease.request_id})
        await finish
        assert gate.snapshot()["active"] == []
        assert gate.snapshot()["failures"] == {}
        assert gate.snapshot()["open"] is False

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
