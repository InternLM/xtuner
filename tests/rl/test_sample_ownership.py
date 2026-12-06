"""Public sample lifetime through real model traces, Store and shared Ray refs.

Only external HTTP and Ray RPC submission are controlled. Store export/release,
conversion, validation, observation and discard execute production code.
"""

import asyncio
import json
from types import SimpleNamespace
from typing import ClassVar

import pytest
import ray
from mini_agent import SequenceLimits
from ray.actor import ActorMethod
from test_segmented_agent_loop import (  # noqa: F401
    cpu_ray_and_tokenizer,
    get_store,
    services,
    ship_test_runners,
    state,
)

from xtuner.v1.data_proto.rl_data import RolloutState, Status, discard_rollout_state
from xtuner.v1.rl.observability import read_report


pytestmark = pytest.mark.usefixtures("cpu_ray_and_tokenizer")


class ObservedState(RolloutState):
    """Observe public training-field publication, including rejected publication."""

    parts: ClassVar[list[RolloutState]] = []
    refs: ClassVar[list] = []

    def set_training_fields(self, **fields) -> None:
        self.parts.append(self)
        self.refs.extend(self.routed_experts or [])
        super().set_training_fields(**fields)


@pytest.fixture(autouse=True)
def clear_observer():
    ObservedState.parts.clear()
    ObservedState.refs.clear()
    yield
    ObservedState.parts.clear()
    ObservedState.refs.clear()


def observed_state(*, fault=None):
    source = state(21)
    source.extra_fields["task"]["data"]["trace_fault"] = fault
    return ObservedState(**source.model_dump())


def gate_rpc(monkeypatch, method, *, corrupt=False):
    """Delay external Ray transport; still call the real Store implementation."""
    entered, release = asyncio.Event(), asyncio.Event()
    original = method.remote
    transport = ActorMethod.remote
    submissions = []

    async def submit(*args, **kwargs):
        entered.set()
        await release.wait()
        submissions.append(args)
        # Corrupt a wire argument to make the real Store release RPC raise.
        # No Store or Loop implementation is replaced by a canned exception.
        wire_args = ([[]],) if corrupt else args
        return await original(*wire_args, **kwargs)

    def remote(actual, *args, **kwargs):
        # Ray creates a fresh bound method for each attribute access. Match the
        # external SDK handle and method name, rather than one temporary stub.
        if actual._actor is method._actor and actual._method_name == method._method_name:
            return submit(*args, **kwargs)
        return transport(actual, *args, **kwargs)

    monkeypatch.setattr(ActorMethod, "remote", remote)
    return SimpleNamespace(entered=entered, release=release, submissions=submissions, original=original)


def assert_discarded():
    assert ObservedState.parts and ObservedState.refs
    assert all(
        part.input_ids is None and part.train_meta is None and part.routed_experts is None
        for part in ObservedState.parts
    )
    # Another owner of the shared routes must survive both cleanup stages.
    assert all(value.size > 0 for value in ray.get(ObservedState.refs))


@pytest.mark.parametrize("result", ["success", "missing", "pack", "failure"])
def test_sample_separates_execution_from_training_results(tmp_path, result):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, config = rig.build()
            source = observed_state(fault="missing" if result == "missing" else None)
            if result == "pack":
                config.limits = SequenceLimits(4096, 2, 100)
            if result == "failure":
                source.extra_fields["task"]["instruction"] = "failure"
            parts = await loop.generate_sample(source)
            assert not await get_store().list_sessions.remote()
            report = read_report(tmp_path)
            if result in {"missing", "pack"}:
                code = "TRACE_INCOMPLETE" if result == "missing" else "SEQUENCE_LIMIT"
                assert len(parts) == 1 and parts[0].status == Status.FAILED and parts[0].reward is None
                assert parts[0].extra_fields["agent_failure"]["code"] == code
                assert report["execution"]["attempts"]["completed"] == 1
                assert report["attempts"]["21"]["score"] == 1
            elif result == "failure":
                assert len(parts) == 1 and parts[0].status == Status.FAILED and parts[0].reward is None
                assert parts[0].extra_fields["agent_failure"]["code"] == "TASK_FAILED"
            else:
                assert len(parts) == 2 and all(part.reward == {"score": 1} for part in parts)
                assert all(part.train_meta.has_routed_experts for part in parts)
                assert all(value.size > 0 for value in ray.get(ObservedState.refs))
            for part in parts:
                discard_rollout_state(part)

    asyncio.run(scenario())


def test_later_malformed_trace_reclaims_completed_and_current_parts(tmp_path):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = rig.build(fail_fast=True)
            with pytest.raises(ValueError, match="labels length mismatch"):
                await loop.generate_sample(observed_state(fault="corrupt"))
            assert len(ObservedState.parts) == 3
            assert_discarded()
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


@pytest.mark.parametrize("result", ["success", "cancel", "release_error", "conversion_and_release_error"])
def test_store_release_wait_owns_all_parts_until_handoff_or_error(tmp_path, monkeypatch, result):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = rig.build(fail_fast=result == "conversion_and_release_error")
            fault = "corrupt" if result == "conversion_and_release_error" else None
            gate = gate_rpc(monkeypatch, loop.trace_store.release_sessions, corrupt="error" in result)
            owner = asyncio.create_task(loop.generate_sample(observed_state(fault=fault)))
            try:
                await asyncio.wait_for(gate.entered.wait(), 10)
                assert not owner.done()
                assert await get_store().list_sessions.remote() == ["21"]
                if fault is None:
                    assert len(ObservedState.parts) == 2
                    assert all(
                        part.input_ids is not None and part.routed_experts is not None for part in ObservedState.parts
                    )
                if result == "cancel":
                    owner.cancel()
                    await asyncio.sleep(0)
                    owner.cancel()
                    await asyncio.sleep(0)
                    assert not owner.done()
                    assert all(part.routed_experts is not None for part in ObservedState.parts)
                gate.release.set()
                if "error" in result:
                    with pytest.raises(TypeError, match="unhashable") as raised:
                        await owner
                    if fault:
                        assert isinstance(raised.value.__context__, ValueError)
                        assert "labels length mismatch" in str(raised.value.__context__)
                    assert_discarded()
                elif result == "cancel":
                    with pytest.raises(asyncio.CancelledError):
                        await owner
                    assert_discarded()
                else:
                    parts = await owner
                    assert len(parts) == 2 and all(part.train_meta is not None for part in parts)
                    for part in parts:
                        discard_rollout_state(part)
                assert len(gate.submissions) == 1
            finally:
                gate.release.set()
                if not owner.done():
                    owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
                await gate.original(["21"])
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


def test_export_wait_cancellation_still_waits_for_store_release(tmp_path, monkeypatch):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = rig.build()
            export = gate_rpc(monkeypatch, loop.trace_store.export_session)
            release = gate_rpc(monkeypatch, loop.trace_store.release_sessions)
            owner = asyncio.create_task(loop.generate_sample(observed_state()))
            try:
                await asyncio.wait_for(export.entered.wait(), 10)
                owner.cancel()
                await asyncio.wait_for(release.entered.wait(), 5)
                owner.cancel()
                await asyncio.sleep(0)
                assert not owner.done() and not ObservedState.parts
                assert await get_store().list_sessions.remote() == ["21"]
                release.release.set()
                with pytest.raises(asyncio.CancelledError):
                    await owner
                assert not export.submissions and len(release.submissions) == 1
                assert not await get_store().list_sessions.remote()
            finally:
                export.release.set()
                release.release.set()
                if not owner.done():
                    owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)

    asyncio.run(scenario())


def test_rate_limit_backoff_starts_after_release_and_keeps_the_slot_until_cancel(tmp_path, monkeypatch):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = rig.build(max_concurrent_samples=1, rate_limit_backoff_s=60)
            release = gate_rpc(monkeypatch, loop.trace_store.release_sessions)
            owner = asyncio.create_task(loop.generate_sample(observed_state(fault="limited")))
            queued = None
            try:
                await asyncio.wait_for(release.entered.wait(), 10)
                assert "dispatch/rate_limit_backoff" not in read_report(tmp_path)["timing"]
                assert await get_store().list_sessions.remote() == ["21"]
                release.release.set()
                async with asyncio.timeout(5):
                    while True:
                        events = [
                            json.loads(row)
                            for path in (tmp_path / "observability").glob("events.*.jsonl")
                            for row in path.read_text().splitlines()
                        ]
                        if any(
                            event.get("event") == "phase_started"
                            and event.get("data", {}).get("phase") == "dispatch/rate_limit_backoff"
                            for event in events
                        ):
                            break
                        await asyncio.sleep(0.01)
                assert not await get_store().list_sessions.remote()
                queued = asyncio.create_task(loop.generate_sample(state(22)))
                await asyncio.sleep(0)
                assert not queued.done() and len(rig.model_calls) == 2
                # Missing identity is rejected even while the only slot is occupied.
                with pytest.raises(ValueError, match="requires session_id"):
                    await loop.generate_sample(state(23).model_copy(update={"session_id": None}))
                queued.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await queued
                owner.cancel()
                owner.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await owner
                assert len(release.submissions) == 1
                assert not ObservedState.parts
            finally:
                release.release.set()
                for task in (owner, queued):
                    if task is not None and not task.done():
                        task.cancel()
                await asyncio.gather(*(task for task in (owner, queued) if task is not None), return_exceptions=True)

    asyncio.run(scenario())
