"""Training recovery and evaluation through real CPU execution, traces and HTTP.

TestOutputLimit
    test_output_limit_requires_opt_in_and_exact_code
    test_output_limit_training_admission
"""

import asyncio
import sys
from builtins import BaseExceptionGroup

import pytest
import ray
from aiohttp import web
from mini_agent import Failure, HarnessLimits, HarnessSpec, SequenceLimits, WorkerRequest
from mini_agent.bridge import SessionBridge
from ray.actor import ActorMethod
from test_sample_ownership import ObservedState, assert_discarded, clear_observer, gate_rpc  # noqa: F401
from test_segmented_agent_loop import (  # noqa: F401
    cpu_ray_and_tokenizer,
    get_store,
    services,
    ship_test_runners,
    state,
)

from xtuner.v1.data_proto.rl_data import Status, discard_rollout_state
from xtuner.v1.rl.agent_loop.trial_agent_loop import TrialAgentLoopConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, Trial, TrialConfig, TrialResult
from xtuner.v1.rl.observability import read_report


pytestmark = pytest.mark.usefixtures("cpu_ray_and_tokenizer", "clear_observer")


class TimedRunner(Trial):
    async def run(self):
        task, ctx = self.ctx.task, self.ctx
        if task.data.get("empty"):
            if task.data.get("normal"):
                return TrialResult(task.data.get("score", 0), observed_request_ids=[])
            return Failure(task.data.get("failure_code", "AGENT_TIMEOUT"), "agent", "no request before failure")
        request = WorkerRequest(
            str(ctx.output_dir), task.instruction, HarnessSpec("mini_swe"), ctx.model, HarnessLimits(30, 5)
        )
        async with SessionBridge(request, "chat") as bridge:
            try:
                async with asyncio.timeout(ctx.budgets.agent):
                    suffix = " silent" if task.data.get("unsupervised") else ""
                    prompt = [{"role": "user", "content": "one" + suffix}]
                    reply = await bridge.generate({"messages": prompt})
                    if isinstance(reply, Failure):
                        return reply
                    for branch in ("left", "right"):
                        reply = await bridge.generate(
                            {
                                "messages": [
                                    *prompt,
                                    {"role": "assistant", "content": "" if suffix else "ok"},
                                    {"role": "user", "content": branch + suffix},
                                ]
                            }
                        )
                        if isinstance(reply, Failure):
                            return reply
                    if task.data.get("normal"):
                        return TrialResult(
                            task.data.get("score", 0),
                            terminal=task.data.get("terminal", "ContextLimit"),
                            observed_request_ids=bridge.observed_request_ids,
                        )
                    if task.data.get("failure_code"):
                        return Failure(task.data["failure_code"], "agent", "external failure after requests")
                    await asyncio.Event().wait()
            except TimeoutError:
                return Failure("AGENT_TIMEOUT", "agent", "real Agent deadline expired")


class TimedRunnerConfig(TrialConfig):
    def build(self, ctx):
        return TimedRunner(self, ctx)


@pytest.fixture(scope="module", autouse=True)
def ship_timed_runner():
    ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
    yield
    ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])


@pytest.fixture(autouse=True)
def fresh_trace_store():
    """每个用例从干净的模块级 TraceStore 开始。"""
    # 用例复用固定 session id；#2450 会把取消或结算异常的会话记为废弃墓碑，
    # release_all() 同时清空墓碑，让每例从干净 Store 开始。
    ray.get(get_store().release_all.remote())
    yield


def input_state(sid=21, **data):
    source = state(sid)
    source.extra_fields["task"]["data"].update(data)
    return ObservedState(**source.model_dump())


def build(rig, **options):
    return rig.build(trial_cfg=TimedRunnerConfig(), budgets=Budgets(attempt=10, agent=2, request=5), **options)


def test_sandbox_oom_recovery_is_train_only_and_preserves_execution_failure(tmp_path, monkeypatch):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            for sid, options in enumerate(({}, {"mode": "eval", "train_on_sandbox_oom": True}), start=21):
                loop, _ = build(rig, **options)
                with monkeypatch.context() as patch:
                    export = gate_rpc(patch, loop.trace_store.export_session)
                    export.release.set()
                    (failed,) = await loop.generate_sample(input_state(sid, failure_code="SANDBOX_OOM"))
                    assert failed.status == Status.FAILED and failed.reward is None
                    assert failed.extra_fields["agent_failure"]["code"] == "SANDBOX_OOM"
                    assert not export.entered.is_set()
                    discard_rollout_state(failed)
            loop, _ = build(rig, train_on_sandbox_oom=True, timeout_reward=-0.25)
            (unrelated,) = await loop.generate_sample(input_state(23, failure_code="SANDBOX_TERMINATED"))
            assert unrelated.status == Status.FAILED and unrelated.reward is None
            discard_rollout_state(unrelated)
            # Simulate a truncated final branch at the existing HTTP model boundary.
            respond = web.json_response
            rig.model_calls.clear()

            def mixed_finish(body, **kwargs):
                if body.get("model") == "test" and len(rig.model_calls) == 3:
                    body["choices"][0]["finish_reason"] = "length"
                return respond(body, **kwargs)

            monkeypatch.setattr(web, "json_response", mixed_finish)
            parts = await loop.generate_sample(input_state(24, failure_code="SANDBOX_OOM"))
            assert {part.finish_reason for part in parts} == {"stop", "length"}
            # 默认 mask_truncated_turns=True 掩码 length 轮，仅保留共享根与正常叶共 2 个监督 token。
            assert len(parts) == 2 and sum(part.train_meta.supervised_tokens for part in parts) == 2
            report = read_report(tmp_path)
            assert report["admission"]["sandbox_oom"]["reasons"] == {"sandbox_oom_zero": 1}
            assert not report["attempts"]["22"].get("admission")
            attempt = report["attempts"]["24"]
            assert attempt["score"] is None
            decision = attempt["admission"]["sandbox_oom"]
            assert decision["accepted"] and decision["training_score"] == 0.0
            assert decision["execution_failure"]["code"] == "SANDBOX_OOM"
            for part in parts:
                assert part.status == Status.COMPLETED and part.reward == {"score": 0.0}
                assert part.extra_fields["agent_terminal"] == "SandboxOOM"
                assert part.extra_fields["reward_source"] == "sandbox_oom_zero"
                assert part.extra_fields["verifier_present"] is False
                assert part.extra_fields["recovered_failure"] == decision["execution_failure"]
                discard_rollout_state(part)
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


@pytest.mark.parametrize("enabled", [False, True])
def test_real_agent_timeout_policy_keeps_execution_truth_and_shared_branches(tmp_path, enabled):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = build(rig, train_on_timeout=enabled, timeout_reward=-0.25)
            parts = await loop.generate_sample(input_state())
            assert len(rig.model_calls) == 3 and not await get_store().list_sessions.remote()
            report = read_report(tmp_path)
            assert report["execution"]["attempts"]["timeout"] == 1
            assert report["attempts"]["21"]["score"] is None
            if enabled:
                assert len(parts) == 2 and all(part.session_id == 21 for part in parts)
                assert all(part.status == Status.COMPLETED and part.reward == {"score": -0.25} for part in parts)
                assert all(
                    part.finish_reason == "timeout" and part.extra_fields["agent_terminal"] == "AgentTimeout"
                    for part in parts
                )
                assert all(
                    part.extra_fields["agent_status"] == "timeout"
                    and part.extra_fields["agent_timeout"]["code"] == "AGENT_TIMEOUT"
                    for part in parts
                )
                assert sum(part.train_meta.supervised_tokens for part in parts) == 3
                assert len({rid for part in parts for rid in part.extra_fields["request_ids"]}) == 3
                assert all(set(part.response_model_steps) == {0} for part in parts)
                assert all(value.size > 0 for value in ray.get(ObservedState.refs))
                assert report["admission"]["timeout"]["accepted"] == 1
            else:
                assert len(parts) == 1 and parts[0].reward is None and parts[0].status == Status.FAILED
                assert not ObservedState.parts
            for part in parts:
                discard_rollout_state(part)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "reason", ["empty", "unsupervised", "pack", "ATTEMPT_TIMEOUT", "MODEL_REQUEST_TIMEOUT", "normal"]
)
def test_timeout_policy_rejects_invalid_traces_and_unrelated_results(tmp_path, reason):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            limits = SequenceLimits(4096, 2 if reason == "pack" else 4096, 100)
            loop, _ = build(rig, train_on_timeout=True, limits=limits)
            options = (
                {reason: True, "score": 0}
                if reason in {"empty", "unsupervised", "normal"}
                else {"failure_code": reason}
                if reason.endswith("TIMEOUT")
                else {}
            )
            parts = await loop.generate_sample(input_state(**options))
            if reason == "normal":
                assert len(parts) == 2 and all(
                    part.reward == {"score": 0} and part.finish_reason == "length" for part in parts
                )
                assert all("agent_timeout" not in part.extra_fields for part in parts)
            else:
                assert len(parts) == 1 and parts[0].status == Status.FAILED and parts[0].reward is None
                expected = reason if reason.endswith("TIMEOUT") else "AGENT_TIMEOUT"
                assert parts[0].extra_fields["agent_failure"]["code"] == expected
                if reason == "unsupervised":
                    assert ObservedState.parts and ObservedState.refs
                    assert all(
                        part.input_ids is None and part.train_meta is None and part.routed_experts is None
                        for part in ObservedState.parts
                    )
                    # Zero generated tokens still have real, readable zero-row R3 arrays.
                    assert all(value.ndim == 3 for value in ray.get(ObservedState.refs))
                if reason in {"empty", "unsupervised", "pack"}:
                    report = read_report(tmp_path)
                    reject = "SEQUENCE_LIMIT" if reason == "pack" else "TRACE_INCOMPLETE"
                    assert report["admission"]["timeout"]["reasons"] == {reject: 1}
            assert not await get_store().list_sessions.remote()
            for part in parts:
                discard_rollout_state(part)

    asyncio.run(scenario())


@pytest.mark.parametrize("reward", [float("nan"), float("inf"), -float("inf")])
def test_timeout_reward_must_be_finite(reward):
    with pytest.raises(ValueError, match="finite"):
        TrialAgentLoopConfig(timeout_reward=reward)


def test_outer_attempt_timeout_and_caller_cancel_are_never_recovered(tmp_path):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = rig.build(
                trial_cfg=TimedRunnerConfig(),
                budgets=Budgets(attempt=0.5, agent=5, request=5),
                train_on_timeout=True,
            )
            parts = await loop.generate_sample(input_state())
            assert parts[0].status == Status.FAILED and parts[0].reward is None
            assert parts[0].extra_fields["agent_failure"]["code"] == "ATTEMPT_TIMEOUT"
            assert not ObservedState.parts and not await get_store().list_sessions.remote()

            loop, _ = rig.build(
                trial_cfg=TimedRunnerConfig(),
                budgets=Budgets(attempt=10, agent=5, request=5),
                train_on_timeout=True,
            )
            before = len(rig.model_calls)
            owner = asyncio.create_task(loop.generate_sample(input_state(22)))
            try:
                async with asyncio.timeout(10):
                    while len(rig.model_calls) < before + 3:
                        await asyncio.sleep(0.01)
                owner.cancel()
                await asyncio.sleep(0)
                owner.cancel()
                with pytest.raises((asyncio.CancelledError, BaseExceptionGroup)) as cancelled:
                    await owner
                # Execution retains repeated caller cancellations as a group;
                # no unrelated error may be mistaken for cancellation.
                if isinstance(cancelled.value, BaseExceptionGroup):
                    assert cancelled.value.split(asyncio.CancelledError)[1] is None
            finally:
                if not owner.done():
                    owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
            assert not ObservedState.parts and not await get_store().list_sessions.remote()

    asyncio.run(scenario())


@pytest.mark.parametrize("policy", ["immediate", "rejected"])
def test_recovered_timeouts_still_pass_teacher_validation_and_group_policy(tmp_path, policy):
    async def scenario():
        async with services(tmp_path, policy=policy, r3=True) as rig:
            loop, _ = build(rig, train_on_timeout=True, scoring=True)
            parts = await loop.generate_group([input_state(21), input_state(22)])
            assert len(parts) == 2 and all(part.status == Status.FILTERED for part in parts)
            assert all(part.reward == {"score": 0} and part.train_meta is None for part in parts)
            if policy == "immediate":
                assert len(rig.teacher_calls) == 4
                assert read_report(tmp_path)["admission"]["group"]["reasons"] == {"same_reward": 2}
            else:
                assert not rig.teacher_calls and rig.marker.read_text() == "rejected"
            assert_discarded()
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


def test_corrupt_recovered_trace_raises_after_reclaiming_partial_parts(tmp_path, monkeypatch):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = build(rig, train_on_timeout=True, fail_fast=True)
            method = loop.trace_store.export_session
            transport = ActorMethod.remote

            async def corrupt_reply(*args, **kwargs):
                payload = await transport(method, *args, **kwargs)
                traces = payload[0] if kwargs.get("return_stats") else payload
                traces[-1]["labels"] = [-100]
                return payload

            def remote(actual, *args, **kwargs):
                if actual._actor is method._actor and actual._method_name == method._method_name:
                    return corrupt_reply(*args, **kwargs)
                return transport(actual, *args, **kwargs)

            monkeypatch.setattr(ActorMethod, "remote", remote)
            with pytest.raises(ValueError, match="labels length mismatch"):
                await loop.generate_sample(input_state())
            assert len(ObservedState.parts) == 2
            assert_discarded()
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


def test_timeout_recovery_export_cancel_still_releases_original_session(tmp_path, monkeypatch):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = build(rig, train_on_timeout=True)
            gate = gate_rpc(monkeypatch, loop.trace_store.export_session)
            owner = asyncio.create_task(loop.generate_sample(input_state()))
            try:
                await asyncio.wait_for(gate.entered.wait(), 10)
                assert await get_store().list_sessions.remote() == ["21"]
                owner.cancel()
                await asyncio.sleep(0)
                owner.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await owner
                assert not ObservedState.parts and not gate.submissions
                assert not await get_store().list_sessions.remote()
            finally:
                gate.release.set()
                if not owner.done():
                    owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)

    asyncio.run(scenario())


class TestOutputLimit:
    """训练恢复只覆盖已结算、可监督的输出触顶轨迹。"""

    def test_output_limit_requires_opt_in_and_exact_code(self, tmp_path, monkeypatch):
        # 默认关闭、评测模式和相似失败码均不导出轨迹。
        async def scenario():
            async with services(tmp_path, r3=True) as rig:
                code = "HARNESS_MAX_OUTPUT_TOKENS"
                for sid, failure, options in (
                    (21, code, {}),
                    (22, code, {"mode": "eval", "train_on_output_limit": True}),
                    (23, code + "_OTHER", {"train_on_output_limit": True}),
                ):
                    loop, _ = build(rig, **options)
                    with monkeypatch.context() as patch:
                        export = gate_rpc(patch, loop.trace_store.export_session)
                        export.release.set()
                        [part] = await loop.generate_sample(input_state(sid, failure_code=failure))
                    assert not export.entered.is_set()
                    assert part.status == Status.FAILED and part.reward is None
                    assert part.extra_fields["agent_failure"]["code"] == failure
                    discard_rollout_state(part)
                assert "budget" not in read_report(tmp_path)["admission"]
                assert not await get_store().list_sessions.remote()

        asyncio.run(scenario())

    def test_output_limit_training_admission(self, tmp_path):
        # 仅有效分支获得训练零分，执行记录始终无分数，拒绝时保留原失败。
        async def scenario():
            async with services(tmp_path, r3=True) as rig:
                code = "HARNESS_MAX_OUTPUT_TOKENS"
                for sid, case in enumerate(("empty", "unsupervised", "pack", "valid"), start=21):
                    limits = SequenceLimits(4096, 2 if case == "pack" else 4096, 100)
                    loop, _ = build(rig, train_on_output_limit=True, limits=limits)
                    source = input_state(
                        sid, failure_code=code, empty=case == "empty", unsupervised=case == "unsupervised"
                    )
                    published = len(ObservedState.parts)
                    parts = await loop.generate_sample(source)
                    attempt = read_report(tmp_path)["attempts"][str(sid)]
                    assert attempt["score"] is None and not await get_store().list_sessions.remote()
                    audit = attempt["admission"]["budget"]
                    if case == "valid":
                        assert audit["accepted"] and audit["reason"] == "output_token_limit_zero"
                        assert audit["training_score"] == 0.0 and audit["execution_failure"]["code"] == code
                        assert len(parts) == 2 and sum(p.train_meta.supervised_tokens for p in parts) == 3
                        for part in parts:
                            assert part.status == Status.COMPLETED and part.reward == {"score": 0.0}
                            assert (
                                part.finish_reason == "length"
                                and part.extra_fields["agent_terminal"] == "OutputTokenLimit"
                            )
                            assert part.extra_fields["reward_source"] == "agent_budget_zero"
                            assert part.extra_fields["verifier_present"] is False
                            assert part.extra_fields["recovered_failure"]["code"] == code
                    else:
                        assert not audit["accepted"]
                        assert audit["reason"] == ("SEQUENCE_LIMIT" if case == "pack" else "TRACE_INCOMPLETE")
                        if case == "unsupervised":
                            # 零 token 轨迹须真实导出并发布训练字段后再拒绝，而非命中空会话。
                            assert len(ObservedState.parts) > published
                        assert len(parts) == 1 and parts[0].status == Status.FAILED and parts[0].reward is None
                        assert parts[0].extra_fields["agent_failure"]["code"] == code
                    for part in parts:
                        discard_rollout_state(part)

        asyncio.run(scenario())


@pytest.mark.parametrize("failure_code", [None, "HARNESS_MAX_OUTPUT_TOKENS", "SANDBOX_OOM"])
def test_model_settlement_error_cannot_enter_recovery(tmp_path, monkeypatch, failure_code):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = build(rig, train_on_timeout=True, train_on_output_limit=True, train_on_sandbox_oom=True)
            # An invalid external RPC packet fails the real controller method.
            gate = gate_rpc(monkeypatch, loop.rollout_ctl.finish_agent_session, corrupt=True)
            gate.release.set()
            with pytest.raises(TypeError):
                await loop.generate_sample(input_state(failure_code=failure_code))
            assert gate.submissions and not ObservedState.parts
            assert not await get_store().list_sessions.remote()
            assert not read_report(tmp_path)["admission"]

    asyncio.run(scenario())


@pytest.mark.parametrize("condition", ["pack", "unsupervised", "empty", "max_turns", "failure", "timeout"])
def test_eval_uses_execution_score_and_never_training_export_or_processing(tmp_path, monkeypatch, condition):
    async def scenario():
        async with services(tmp_path, policy="rejected", r3=True) as rig:
            loop, _ = build(rig, mode="eval", train_on_timeout=True, scoring=True, limits=SequenceLimits(4096, 2, 100))
            export = gate_rpc(monkeypatch, loop.trace_store.export_session)
            export.release.set()
            options = {"normal": True, "score": 0, "unsupervised": condition == "unsupervised"}
            if condition == "empty":
                # A scored Runner may return a legal task result without any model trace.
                options = {"empty": True, "normal": True, "score": 1}
            if condition == "max_turns":
                options["terminal"] = "MaxTurns"
            if condition == "failure":
                options = {"failure_code": "VERIFIER_TIMEOUT"}
            if condition == "timeout":
                options = {}
            parts = await loop.generate_group([input_state(**options)])
            assert len(parts) == 1
            part = parts[0]
            if condition in {"failure", "timeout"}:
                assert part.status == Status.FAILED and part.reward is None
            else:
                assert part.status == Status.COMPLETED and part.reward == {"score": 1 if condition == "empty" else 0}
                assert part.finish_reason == ("stop" if condition == "empty" else "length")
            assert part.train_meta is None and part.input_ids is None and part.routed_experts is None
            assert not export.entered.is_set() and not ObservedState.parts
            assert not rig.teacher_calls and not rig.marker.exists()
            assert not read_report(tmp_path)["admission"]
            assert not await get_store().list_sessions.remote()
            discard_rollout_state(part)

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["train", "eval"])
@pytest.mark.parametrize("cancel", [False, True])
def test_timeout_and_eval_release_failures_and_repeated_cancel_reclaim_results(tmp_path, monkeypatch, mode, cancel):
    async def scenario():
        async with services(tmp_path, r3=True) as rig:
            loop, _ = build(rig, mode=mode, train_on_timeout=True)
            release = gate_rpc(monkeypatch, loop.trace_store.release_sessions, corrupt=not cancel)
            source = input_state()
            owner = asyncio.create_task(loop.generate_sample(source))
            try:
                await asyncio.wait_for(release.entered.wait(), 10)
                if cancel:
                    owner.cancel()
                    await asyncio.sleep(0)
                    owner.cancel()
                    await asyncio.sleep(0)
                    assert not owner.done()
                release.release.set()
                with pytest.raises(asyncio.CancelledError if cancel else TypeError):
                    await owner
                if mode == "train":
                    assert_discarded()
                else:
                    assert not ObservedState.parts and source.reward is None
                assert len(release.submissions) == 1
            finally:
                release.release.set()
                if not owner.done():
                    owner.cancel()
                await asyncio.gather(owner, return_exceptions=True)
                await release.original(["21"])
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())
