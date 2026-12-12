"""Public admission behavior with a fake clock and external HTTP transport only."""

import asyncio
import base64
import json
import logging

# Project Trial/Producer/Store paths stay real; only the platform/model/clock are fixtures.
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import ClassVar

import httpx
import pytest
from mini_agent import HarnessSpec, SequenceLimits
from test_sandbox_rollout_error_handling import (
    LifecyclePlatform,
    ScenarioConfig,
    ScenarioTrial,
    attempt,
)
from test_sandbox_rollout_error_handling import (
    sandbox_config as trial_sandbox_config,
)
from test_segmented_agent_loop import cpu_ray_and_tokenizer, services  # noqa: F401

from xtuner.v1.data_proto.rl_data import Status, discard_rollout_state
from xtuner.v1.rl.agent_loop.trial_agent_loop.admission import (
    AdaptiveConcurrencyGate,
    QuotaSnapshot,
    QuotaUnavailable,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.client import read_project_quota
from xtuner.v1.rl.agent_loop.trial_agent_loop.sandbox.types import SandboxRuntimeConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.sandbox_trial import SandboxTrialConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import TrialAgentLoopConfig
from xtuner.v1.rl.agent_loop_manager import AsyncProduceStrategyConfig, ProduceContext, ProduceProgress
from xtuner.v1.rl.agent_loop_manager.sampler import Sampler
from xtuner.v1.rl.replay_buffer import FIFOReplayPolicy, NaiveStorage, ReplayBuffer
from xtuner.v1.rl.utils import CPUResourcesConfig


class Clock:
    def __init__(self):
        loop = asyncio.get_running_loop()
        self.base = loop.time()
        self.elapsed = 0
        loop.time = self.mono

    def mono(self):
        return self.base + self.elapsed

    def utc(self):
        return 1_796_320_000 + self.elapsed

    async def advance(self, seconds):
        self.elapsed += seconds
        await settle()


async def settle():
    for _ in range(20):
        await asyncio.sleep(0)


class Provider:
    def __init__(self, clock, free=(20, 60, 10), hbox=False):
        self.clock, self.free, self.hbox = clock, free, hbox
        self.calls = 0
        self.error = None
        self.stamp = None
        self.block = None

    async def __call__(self):
        self.calls += 1
        if self.block is not None:
            await self.block.wait()
        if self.error:
            raise QuotaUnavailable(self.error)
        return QuotaSnapshot(self.clock.utc() if self.stamp is None else self.stamp, self.free, self.hbox)


@asynccontextmanager
async def occupants(gate, count=260):
    entered, releases = [], [asyncio.Event() for _ in range(count)]

    async def worker(i):
        async with gate.acquire():
            entered.append(i)
            await releases[i].wait()

    tasks = [asyncio.create_task(worker(i)) for i in range(count)]
    try:
        await settle()
        yield entered, releases, tasks
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert gate.n == 0 and gate.waiters == 0


@pytest.mark.parametrize(
    "free,expected",
    [((20, 6000, 1000), 9), ((2000, 60, 1000), 9), ((2000, 6000, 10), 9), ((2, 6, 1), 1), ((1, 6, 1), 0)],
)
def test_three_resource_bottlenecks_and_one_shared_get(free, expected):
    async def scenario():
        clock = Clock()
        provider = Provider(clock, free)
        gate = AdaptiveConcurrencyGate(260, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate) as (entered, _, tasks):
            assert len(entered) == expected and provider.calls == 1
            # Waiting cancellation neither enters a Trial nor cancels admitted work.
            tasks[-1].cancel()
            await settle()
            assert len(entered) == expected

    asyncio.run(scenario())


def test_cold_start_doubles_to_max_in_four_ticks():
    async def scenario():
        clock = Clock()
        provider = Provider(clock, (2000, 6000, 1000))
        gate = AdaptiveConcurrencyGate(160, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate, 160) as (entered, _, _):
            # 0 -> 32 -> 64 -> 128 -> 160：64 组 × 1.75 的配额 4 个 tick（60s）内吃满。
            assert len(entered) == 32
            await clock.advance(20)
            assert len(entered) == 64
            await clock.advance(20)
            assert len(entered) == 128
            await clock.advance(20)
            assert len(entered) == 160 and provider.calls == 4

    asyncio.run(scenario())


def test_ramp_never_exceeds_snapshot_spare():
    async def scenario():
        clock = Clock()
        provider = Provider(clock, (10, 30, 5))
        gate = AdaptiveConcurrencyGate(160, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate) as (entered, _, _):
            assert len(entered) == 4  # usable=5*9//10=4，首步 32 被 spare 截断。
            await clock.advance(20)
            assert len(entered) == 4
            await clock.advance(200)  # 旧票越过 180s 审计界后，每轮最多再发 usable=4 张。
            assert len(entered) == 8

    asyncio.run(scenario())


@pytest.mark.parametrize("next_free,expected", [((4, 12, 2), 9), ((20, 60, 10), 9)])
def test_own_usage_or_slow_ray_queue_cannot_spend_a_snapshot_twice(next_free, expected):
    async def scenario():
        clock = Clock()
        provider = Provider(clock)
        gate = AdaptiveConcurrencyGate(260, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate) as (entered, _, _):
            assert len(entered) == 9
            provider.free = next_free
            await clock.advance(20)
            assert len(entered) == expected
            await settle()
            assert len(entered) == expected and provider.calls == 2

    asyncio.run(scenario())


def test_fast_completions_and_old_watermarks_do_not_refill_credit():
    async def scenario():
        clock = Clock()
        provider = Provider(clock)
        provider.stamp = clock.utc()
        gate = AdaptiveConcurrencyGate(260, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate) as (entered, releases, _):
            for event in releases:
                event.set()
            await settle()
            assert len(entered) == 9
            await clock.advance(20)
            assert len(entered) == 9 and provider.calls == 2
            provider.stamp = clock.utc() + 20
            await clock.advance(20)
            assert len(entered) == 18

    asyncio.run(scenario())


def test_get_in_flight_keeps_reservations_for_work_ending_after_its_watermark():
    async def scenario():
        clock = Clock()
        provider = Provider(clock)
        gate = AdaptiveConcurrencyGate(260, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate) as (entered, releases, _):
            provider.block = asyncio.Event()
            await clock.advance(20)
            assert provider.calls == 2
            # The eventual response predates these completions; it cannot certify their releases.
            provider.stamp = clock.utc() - 10
            for i in entered[:8]:
                releases[i].set()
            await settle()
            provider.block.set()
            await settle()
            assert len(entered) == 9

    asyncio.run(scenario())


def test_unseen_ttl_allows_external_release_to_reach_260_without_ending_old_attempts():
    async def scenario():
        clock = Clock()
        provider = Provider(clock)
        gate = AdaptiveConcurrencyGate(260, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate) as (entered, _, _):
            await clock.advance(20)
            assert len(entered) == 9
            await clock.advance(160)
            assert len(entered) == 9  # New watermarks alone cannot discard recent reservations.
            await clock.advance(20)
            assert len(entered) == 18  # Old tickets have now exceeded the audited 180s bound.
            last = len(entered)
            for _ in range(700):
                await clock.advance(20)
                current = len(entered)
                assert current - last <= 9  # 单个快照最多发放 spare≤usable=9 张。
                last = current
                if current == 260:
                    break
            assert len(entered) == 260 and gate.n == 260

    asyncio.run(scenario())


def test_quota_failures_keep_live_tickets_and_zero_capacity_closed(caplog):
    caplog.set_level(logging.INFO)

    async def scenario():
        clock = Clock()
        provider = Provider(clock, (0, 0, 0))
        gate = AdaptiveConcurrencyGate(260, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate, 10) as (entered, _, _):
            assert not entered and provider.calls == 1
            provider.error = "timeout"
            await clock.advance(200)
            assert not entered and provider.calls == 2
            provider.error = None
            provider.free = (20, 60, 10)
            await clock.advance(20)
            assert len(entered) == 9
            provider.error = "timeout"
            await clock.advance(200)
            assert len(entered) == 9
            assert gate.n == 9

    asyncio.run(scenario())
    messages = [r.message for r in caplog.records if "adaptive_sandbox_admission" in r.message]
    assert any("cold -> quota" in m for m in messages)
    assert any("quota -> hold" in m for m in messages)
    assert any("hold -> quota" in m for m in messages)
    assert any('"unseen": 9' in m and '"reason": "timeout"' in m for m in messages)


def test_same_wave_429_halves_once_and_cooldown_expiry_wakes_before_next_poll(caplog):
    caplog.set_level(logging.INFO)

    async def scenario():
        clock = Clock()
        provider = Provider(clock, (2000, 6000, 1000))
        gate = AdaptiveConcurrencyGate(260, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate) as (entered, releases, _):
            assert len(entered) == 32
            await clock.advance(1)
            for _ in range(20):
                gate.on_rate_limited()
            for i in list(entered):
                releases[i].set()
            await settle()
            assert gate.limit == 16 and gate.n == 0 and len(entered) == 32
            await clock.advance(19)
            await clock.advance(20)
            assert len(entered) == 32 and provider.calls == 3
            await clock.advance(1)
            assert len(entered) == 48 and provider.calls == 3

    asyncio.run(scenario())
    assert sum('"reason": "create_429"' in r.message for r in caplog.records) == 1


def test_429_recovery_is_linear_to_ssthresh_instead_of_jumping_back():
    async def scenario():
        clock = Clock()
        provider = Provider(clock, (2000, 6000, 1000))
        gate = AdaptiveConcurrencyGate(160, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate, 1600) as (entered, releases, _):
            # 冷启动倍增到 160，随后 429 折半并记录 ssthresh=80；充足等待者持续驱动轮询与准入。
            assert len(entered) == 32
            await clock.advance(20)
            await clock.advance(20)
            await clock.advance(20)
            assert gate.limit == 160
            await clock.advance(1)
            gate.on_rate_limited()
            for i in list(entered):
                releases[i].set()
            await settle()
            assert gate.limit == 80 and gate.ssthresh == 80 and gate.n == 0
            recovered = []
            for _ in range(12):
                await clock.advance(20)
                recovered.append(gate.limit)
            # 冷却期内保持 80；到期后按 +8 线性恢复，绝不 80 -> 160 一跳。
            assert recovered == [80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 160]

    asyncio.run(scenario())


def test_cancelling_the_probe_owner_preserves_other_waiters_and_poll_throttle():
    async def scenario():
        clock = Clock()
        provider = Provider(clock)
        provider.block = asyncio.Event()
        gate = AdaptiveConcurrencyGate(260, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate, 10) as (entered, _, tasks):
            tasks[0].cancel()
            await settle()
            assert tasks[0].cancelled() and not entered and provider.calls == 1
            provider.block.set()
            await settle()
            assert provider.calls == 1
            await clock.advance(20)
            assert provider.calls == 2 and len(entered) == 9
            tasks[entered[0]].cancel()
            await settle()
            assert len(entered) == 9 and gate.n == 8

    asyncio.run(scenario())


@pytest.mark.parametrize("reader", [False, True])
def test_passive_success_adds_one_per_round_and_outage_caps_at_four(reader):
    async def scenario():
        clock = Clock()
        provider = Provider(clock)
        provider.error = "timeout"
        gate = AdaptiveConcurrencyGate(
            12, (2, 6, 1) if reader else None, provider if reader else None, mono=clock.mono, utc=clock.utc
        )
        async with occupants(gate, 12) as (entered, _, _):
            assert len(entered) == 1
            for _ in range(15):
                for _ in range(260):
                    gate.on_success()
                last = len(entered)
                await clock.advance(20)
                assert len(entered) - last <= 1
            assert len(entered) == (4 if reader else 12)
            if reader:
                provider.error = None
                provider.free = (200, 600, 100)
                await clock.advance(20)
                assert len(entered) > 4

    asyncio.run(scenario())


def test_hbox_requires_two_positive_samples_and_out_of_order_is_not_credit():
    async def scenario():
        clock = Clock()
        provider = Provider(clock, (200, 600, 100), hbox=True)
        gate = AdaptiveConcurrencyGate(30, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate, 30) as (entered, _, _):
            assert not entered
            provider.free = (2, 6, 1)
            await clock.advance(20)
            assert len(entered) == 1
            provider.free = (200, 600, 100)
            await clock.advance(20)
            assert len(entered) == 1
            provider.stamp = clock.utc() - 40
            await clock.advance(20)
            assert len(entered) == 1
            provider.stamp = None
            await clock.advance(20)
            assert len(entered) == 1  # Out-of-order read broke the confirmation pair.
            await clock.advance(20)
            assert len(entered) == 30  # 前一轮已降至0；恢复时倍增步长被 max=30 截断。

    asyncio.run(scenario())


def sandbox_config(tmp_path, **updates):
    key = tmp_path / "key"
    key.write_text("ak:secret")
    updates.setdefault("harness", HarnessSpec("mini_swe"))
    return SandboxRuntimeConfig(
        endpoint="https://quota.example/brainbox", project="project/a", credential_file=str(key), **updates
    )


@pytest.mark.parametrize("platform", ["dbox", "hbox"])
def test_quota_http_auth_units_prefix_and_negative_headroom(tmp_path, monkeypatch, platform):
    cfg = sandbox_config(tmp_path, platform=platform)
    requests = []

    async def send(client, request, **kwargs):
        requests.append(request)
        now = datetime.now(timezone.utc).isoformat()
        if platform == "dbox":
            assert request.url.path == "/brainbox/v1/resource-quotas"
            assert request.url.params["project"] == "project/a"
            assert request.headers["OPEN-SANDBOX-API-KEY"] == "ak:secret"
            body = {
                "container": {
                    "quota": dict(cpuRequest=10, memoryRequest=60, sandboxes=3),
                    "usage": dict(cpuRequest=12, memoryRequest=12.5, sandboxes=1),
                    "updatedAt": now,
                }
            }
        else:
            assert request.url.raw_path == b"/brainbox/v1/tenants/tenant%2Fa/quotas/project%2Fa"
            assert request.headers["Authorization"] == "Basic " + base64.b64encode(b"ak:secret").decode()
            body = {"admissionAvailable": {"manual": dict(cpuCores=-2, memoryGi=47.5, pods=2)}, "updatedAt": now}
        return httpx.Response(200, json=body, request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    result = asyncio.run(read_project_quota(cfg, "tenant/a"))
    assert result.free == (0, 47.5, 2) and result.hbox == (platform == "hbox")
    assert len(requests) == 1


@pytest.mark.parametrize(
    "fault",
    [
        "401",
        "403",
        "429",
        "500",
        "redirect",
        "timeout",
        "nan",
        "unit",
        "missing",
        "naive",
        "offset",
        "stale",
        "future",
    ],
)
def test_bad_quota_is_unavailable_without_retry_or_secret_logging(tmp_path, monkeypatch, fault):
    cfg = sandbox_config(tmp_path)
    calls = []

    async def send(client, request, **kwargs):
        calls.append(request)
        if fault == "timeout":
            raise httpx.ReadTimeout("contains-secret", request=request)
        if fault.isdigit():
            return httpx.Response(int(fault), request=request)
        if fault == "redirect":
            return httpx.Response(302, headers={"location": "https://elsewhere"}, request=request)
        free = dict(cpuRequest=20, memoryRequest=60, sandboxes=10)
        stamp = datetime.now(timezone.utc).isoformat()
        if fault == "naive":
            stamp = "2026-12-03T00:00:00"
        if fault == "offset":
            stamp = "2026-12-03T00:00:00+08:00"
        if fault == "stale":
            stamp = "2020-01-01T00:00:00Z"
        if fault == "future":
            stamp = "2099-01-01T00:00:00Z"
        if fault == "nan":
            free["memoryRequest"] = float("nan")
        if fault == "unit":
            free["memoryRequest"] = "60Gi"
        body = {
            "container": {"quota": free, "usage": dict(cpuRequest=0, memoryRequest=0, sandboxes=0), "updatedAt": stamp}
        }
        if fault == "missing":
            body = {}
        return httpx.Response(200, content=json.dumps(body).encode(), request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    with pytest.raises(QuotaUnavailable) as failure:
        asyncio.run(read_project_quota(cfg))
    assert len(calls) == 1 and "secret" not in str(failure.value)


def test_quota_cancellation_propagates(tmp_path, monkeypatch):
    async def send(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(read_project_quota(sandbox_config(tmp_path)))


@pytest.mark.parametrize(
    "unit_cost", [(0, 6, 1), (2, float("inf"), 1), (2, 6, 0), (2, 6, 1.5), (2, 6), (2, 6, 1, 1), True]
)
def test_unit_cost_shape_and_positive_finite_pydantic_contract(tmp_path, unit_cost):
    with pytest.raises(ValueError):
        SandboxTrialConfig(runtime=sandbox_config(tmp_path), admission_unit_cost=unit_cost)


@pytest.mark.parametrize(
    "backend,platform,tenant,unit_cost,probes",
    [
        ("opensandbox", "dbox", None, (2, 6, 1), True),
        ("opensandbox", "dbox", None, (3, 8, 2), True),
        ("opensandbox", "hbox", None, (2, 6, 1), False),
        ("opensandbox", "hbox", "ailab", (2, 6, 1), True),
        ("env_gateway", "dbox", None, (3, 8, 2), False),
        ("opensandbox", "dbox", None, "passive", False),
    ],
)
def test_serializable_single_or_multi_box_cost_and_passive_routing(
    tmp_path, backend, platform, tenant, unit_cost, probes
):
    cfg = SandboxTrialConfig(
        runtime=sandbox_config(tmp_path, backend=backend, platform=platform),
        admission_unit_cost=unit_cost,
        quota_tenant=tenant,
    )
    clone = SandboxTrialConfig.model_validate_json(cfg.model_dump_json())
    gate = clone.build_admission_gate(260)
    assert (gate.probe is not None) == probes
    assert gate.cost == (tuple(unit_cost) if probes else None)
    assert "probe" not in cfg.model_dump_json()


def test_adaptive_config_rejects_multiple_loop_actors_without_changing_default(tmp_path):
    cfg = SandboxTrialConfig(runtime=sandbox_config(tmp_path), admission_unit_cost=(2, 6, 1))
    kwargs = dict(
        hf_checkpoint="unused",
        trial_cfg=cfg,
        model_name="test",
        model_url="http://model",
        work_dir=tmp_path,
        limits=SequenceLimits(100, 100, 10),
        cpu_resources=CPUResourcesConfig(num_workers=2),
    )
    with pytest.raises(ValueError, match="single AgentLoop"):
        TrialAgentLoopConfig(**kwargs)
    kwargs["trial_cfg"] = cfg.model_copy(update={"admission_unit_cost": None})
    assert TrialAgentLoopConfig(**kwargs).trial_cfg.build_admission_gate(260) is None


def test_credit_cannot_be_spent_after_90_seconds_even_on_same_watermark():
    async def scenario():
        clock = Clock()
        provider = Provider(clock, (200, 600, 100))
        provider.stamp = clock.utc()
        gate = AdaptiveConcurrencyGate(260, (2, 6, 1), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate) as (entered, releases, _):
            # 首步 32 小于 spare=90，留有 58 张未花完的 credit。
            assert len(entered) == 32
            await clock.advance(91)
            releases[entered[0]].set()
            await settle()
            assert len(entered) == 32  # The leftover credit has expired.

    asyncio.run(scenario())


def test_total_quota_get_timeout_cancels_transport_after_three_seconds(tmp_path, monkeypatch):
    async def scenario():
        clock = Clock()
        calls = []

        async def send(client, request, **kwargs):
            calls.append(request)
            await asyncio.Event().wait()

        monkeypatch.setattr(httpx.AsyncClient, "send", send)
        task = asyncio.create_task(read_project_quota(sandbox_config(tmp_path)))
        await settle()
        await clock.advance(3)
        assert task.done()
        with pytest.raises(QuotaUnavailable, match="timeout"):
            await task
        assert len(calls) == 1

    asyncio.run(scenario())


class BudgetTrial(ScenarioTrial):
    async def run_task(self, task, sandbox):
        (self.ctx.output_dir / "admitted_budget.json").write_text(json.dumps({"attempt": self.ctx.budgets.attempt}))
        return await super().run_task(task, sandbox)


class BudgetConfig(ScenarioConfig):
    clock: ClassVar[Clock | None] = None
    reader: ClassVar[object] = None
    gates: ClassVar[list] = []

    def build(self, ctx):
        return BudgetTrial(self, ctx)

    def build_admission_gate(self, max_samples):
        if self.admission_unit_cost is None:
            return None
        options = dict(mono=self.clock.mono, utc=self.clock.utc) if self.clock else {}
        gate = AdaptiveConcurrencyGate(max_samples, self.admission_unit_cost, type(self).reader, **options)
        self.gates.append(gate)
        return gate


@pytest.mark.usefixtures("cpu_ray_and_tokenizer")
@pytest.mark.parametrize("adaptive", [False, True])
def test_real_loop_waits_for_quota_before_starting_attempt_budget(tmp_path, monkeypatch, adaptive):
    async def scenario():
        clock = Clock()
        monkeypatch.setattr(time, "monotonic", clock.mono)
        provider = Provider(clock)
        BudgetConfig.clock = clock
        BudgetConfig.reader = provider
        BudgetConfig.gates = []
        platform = LifecyclePlatform()
        async with services(tmp_path) as rig, trial_sandbox_config(tmp_path, platform) as base:
            cfg = BudgetConfig(runtime=base.runtime, admission_unit_cost=(2, 6, 1) if adaptive else None)
            loop, config = rig.build(
                trial_cfg=cfg,
                observability=False,
                max_concurrent_samples=260 if adaptive else 1,
                require_reward_variation=False,
                budgets=Budgets(attempt=2, request=5),
            )
            if not adaptive:
                parts = await loop.generate_sample(attempt(sid=712, scenario="normal", score=0))
                assert parts and all(p.status == Status.COMPLETED and p.reward == {"score": 0} for p in parts)
                assert provider.calls == 0 and not BudgetConfig.gates
                for part in parts:
                    discard_rollout_state(part)
                return
            buffer = ReplayBuffer(FIFOReplayPolicy(), NaiveStorage())
            sampler = Sampler([[attempt(scenario="business_error")], [attempt(scenario="normal", score=0)]], 2, buffer)
            progress = ProduceProgress.build(task_names=["quota-test"], target_samples={"quota-test": 1})
            ctx = ProduceContext(
                agent_loop=loop,
                sampler=sampler,
                replay_buffer=buffer,
                task_name="quota-test",
                task_batch_size=1,
                model_step=0,
                train_step=1,
                progress=progress,
                expired_groups_retryable=False,
            )
            assert await ctx.produce_group() is False
            assert len(platform.deleted) == 2
            provider.free = (0, 0, 0)
            await clock.advance(20)
            strategy = AsyncProduceStrategyConfig(over_sample_threshold=0, max_pending_tasks=1).build(
                retain_live_tasks=True
            )
            producer = asyncio.create_task(strategy.produce_batch(ctx))
            cancelled = None
            try:
                await settle()
                assert strategy.pending_task_count() == 1 and not producer.done()
                # An unadmitted sample can be cancelled without touching Sandbox or Store.
                cancelled = asyncio.create_task(loop.generate_sample(attempt(sid=99999, scenario="normal")))
                await settle()
                cancelled.cancel()
                await asyncio.gather(cancelled, return_exceptions=True)
                assert cancelled.cancelled() and not (tmp_path / "attempts" / "99999").exists()
                await clock.advance(20)
                assert len(platform.deleted) == 2 and not rig.model_calls
                await strategy.pause_produce(ctx)
                assert strategy.pending_task_count() == 1 and not producer.done()
                provider.free = (200, 600, 100)
                await clock.advance(20)
                await producer
                assert await buffer.count("quota-test", Status.COMPLETED) == 1
                groups = await buffer.get(1, "quota-test", Status.COMPLETED)
                for group in groups:
                    for part in group:
                        assert part.status == Status.COMPLETED and part.reward == {"score": 0}
                        discard_rollout_state(part)
                assert len(platform.deleted) == 4 and len(rig.model_calls) == 4
                records = list((tmp_path / "attempts").glob("*/admitted_budget.json"))
                assert len(records) == 4 and all(json.loads(p.read_text())["attempt"] == 2 for p in records)
                assert BudgetConfig.gates[0].success is True
            finally:
                producer.cancel()
                await asyncio.gather(producer, return_exceptions=True)
                await strategy.close()
        BudgetConfig.clock = BudgetConfig.reader = None

    asyncio.run(scenario())


@pytest.mark.usefixtures("cpu_ray_and_tokenizer")
def test_real_create_429_reaches_gate_and_preserves_original_failed_sample(tmp_path):
    async def scenario():
        platform = LifecyclePlatform(create_status=429)
        BudgetConfig.clock = None

        async def quota():
            return QuotaSnapshot(time.time(), (200, 600, 100))

        BudgetConfig.reader = quota
        BudgetConfig.gates = []
        async with services(tmp_path) as rig, trial_sandbox_config(tmp_path, platform) as base:
            cfg = BudgetConfig(runtime=base.runtime, admission_unit_cost=(2, 6, 1))
            loop, _ = rig.build(trial_cfg=cfg, observability=False, rate_limit_backoff_s=0.01)
            parts = await loop.generate_sample(attempt(sid=888, scenario="normal"))
            assert len(parts) == 1 and parts[0].extra_fields["agent_failure"]["code"] == "RESOURCE_RATE_LIMITED"
            gate = BudgetConfig.gates[0]
            assert gate.rate_limited_count == 1 and gate.n == 0 and gate.cool_until > time.monotonic()
            assert not platform.deleted and not rig.model_calls
        BudgetConfig.reader = None

    asyncio.run(scenario())


def test_multi_box_peak_counts_boxes_as_well_as_cpu_and_gib():
    async def scenario():
        clock = Clock()
        provider = Provider(clock, (300, 800, 3))
        gate = AdaptiveConcurrencyGate(260, (3, 8, 2), provider, mono=clock.mono, utc=clock.utc)
        async with occupants(gate) as (entered, _, _):
            assert len(entered) == 1 and provider.calls == 1

    asyncio.run(scenario())
