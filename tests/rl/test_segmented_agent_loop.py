"""Segmented public Loop contracts through real CPU Ray, Store and HTTP
Teacher."""

import asyncio
import json
import sys
from builtins import ExceptionGroup
from collections import Counter
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
import ray
from aiohttp import web
from aiohttp.test_utils import TestServer
from mini_agent import Failure, HarnessLimits, HarnessSpec, SequenceLimits, WorkerRequest
from mini_agent.bridge import SessionBridge
from test_session_finish_integration import (  # noqa: F401
    ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS,
    RolloutController,
    controller_for,
    cpu_ray_and_tokenizer,
    get_store,
    session_actor,
)
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status, discard_rollout_state
from xtuner.v1.rl.agent_loop.trial_agent_loop import TrialAgentLoop, TrialAgentLoopConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, TaskInput, Trial, TrialConfig, TrialResult
from xtuner.v1.rl.distillation.config import RolloutTeacherConfig, RolloutTeacherScorerConfig, TeacherTargetConfig
from xtuner.v1.rl.observability import read_report
from xtuner.v1.rl.rollout.rollout_topology import RolloutEngine, RolloutServerProcess, RolloutTopology
from xtuner.v1.rl.rollout.session_forest import TurnNode
from xtuner.v1.rl.rollout.worker import RolloutWorkerInitResult
from xtuner.v1.rl.rollout.worker_registry import RolloutWorkerRegistry
from xtuner.v1.rl.utils import (
    CPUResourceManager,
    CPUResourcesConfig,
    clear_cpu_resource_manager,
    set_cpu_resource_manager,
)


pytestmark = pytest.mark.usefixtures("cpu_ray_and_tokenizer")


class ForkRunner(Trial):
    """A real Runner extension which observes two distinct committed model
    paths."""

    async def run(self):
        task, ctx = self.ctx.task, self.ctx
        request = WorkerRequest(
            str(ctx.output_dir), task.instruction, HarnessSpec("mini_swe"), ctx.model, HarnessLimits(30, 5)
        )
        async with SessionBridge(request, "chat") as bridge:
            if task.data.get("two_turn_truncated"):
                first = [{"role": "user", "content": f"{task.instruction} left"}]
                response = await bridge.generate({"messages": first})
                if isinstance(response, Failure):
                    return response
                second = [
                    *first,
                    {"role": "assistant", "content": "ok"},
                    {"role": "user", "content": f"{task.instruction} right truncated"},
                ]
                response = await bridge.generate({"messages": second})
                if isinstance(response, Failure):
                    return response
            else:
                for branch in ("left", "right"):
                    content = f"{task.instruction} {branch}"
                    if branch == "left" and task.data.get("silent"):
                        content += " silent"
                    if branch in task.data.get("truncated", ()):
                        content += " truncated"
                    response = await bridge.generate({"messages": [{"role": "user", "content": content}]})
                    if isinstance(response, Failure):
                        return response
                    if task.instruction == "failure":
                        return Failure("TASK_FAILED", "score", "fixture task failed after model settlement")
        fault = task.data.get("trace_fault")
        request_ids = bridge.observed_request_ids
        if fault == "limited":
            return Failure("RESOURCE_RATE_LIMITED", "create", "fixture resource quota")
        if fault == "missing":
            request_ids = []
        if fault == "corrupt":
            # Start from real committed model tokens and shared routes, then append
            # a 1-token later branch through the Store's public API before sealing.
            traces = await get_store().export_session.remote(ctx.session_id, request_ids)
            trace = traces[0]
            rid = ctx.session_id + "-corrupt"
            await get_store().commit_turn.remote(
                ctx.session_id,
                TurnNode.build_unsequenced(
                    request_id=rid,
                    parent_seq=None,
                    model_step=0,
                    prompt_delta_ids=(trace["prompt_ids"][0],),
                    completion_ids=(),
                    completion_logprobs=(),
                    expert_ref=trace["routed_experts"][0],
                    expert_layout=None,
                    routed_experts_shared=True,
                    delta_messages=(
                        {"role": "user", "content": "P"},
                        {"role": "assistant", "content": "A"},
                    ),
                    tools=None,
                    template_args={},
                    media_keys=(),
                    media_data=(),
                    finish_reason="stop",
                    tool_call_count=0,
                    shared_stop_text="",
                    committed_at=0.0,
                ),
            )
            await ctx.finish_session()
            request_ids = [*request_ids, rid]
        return TrialResult(
            task.data.get("score", 1.0),
            terminal=task.data.get("terminal", "Complete"),
            observed_request_ids=request_ids,
        )


class ForkRunnerConfig(TrialConfig):
    def build(self, ctx):
        return ForkRunner(self, ctx)


class RecordingLoop(TrialAgentLoop):
    """Keep consumer references to public sample results to observe later
    cleanup."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.returned_parts = []
        self.expert_refs = []

    async def generate_sample(self, rollout_state, **kwargs) -> list[RolloutState]:
        parts = await super().generate_sample(rollout_state, **kwargs)
        self.returned_parts.extend(parts)
        for part in parts:
            self.expert_refs.extend(part.routed_experts or [])
        return parts


class RecordingLoopConfig(TrialAgentLoopConfig):
    def build_local(self, rollout_controller=None, judger=None, logger=None) -> RecordingLoop:
        return RecordingLoop(self, rollout_controller, judger, logger)


@pytest.fixture(scope="module", autouse=True)
def ship_test_runners():
    # Only test extension classes travel by value; production modules are imported normally.
    # Set the external backend before Ray starts so new actors inherit it too.
    with pytest.MonkeyPatch.context() as env:
        env.setenv("XTUNER_USE_LMDEPLOY", "1")
        env.setenv("XTUNER_USE_SGLANG", "0")
        env.setenv("XTUNER_USE_VLLM", "0")
        ray.cloudpickle.register_pickle_by_value(sys.modules[__name__])
        yield
        ray.cloudpickle.unregister_pickle_by_value(sys.modules[__name__])


@asynccontextmanager
async def services(tmp_path, policy="immediate", *, block_teacher=False, r3=False):
    tokenizer = Tokenizer(
        WordLevel(
            {
                "<unk>": 0,
                "<eos>": 1,
                "ok": 2,
                "left": 3,
                "right": 4,
                "one": 5,
                "two": 6,
                "failure": 7,
                "silent": 8,
                "truncated": 9,
            },
            unk_token="<unk>",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    hf_tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="<unk>", eos_token="<eos>")
    hf_tokenizer.chat_template = "{% for m in messages %}<{{m['role']}}>{{m['content'] or ''}}{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
    model_path = tmp_path / "tokenizer"
    hf_tokenizer.save_pretrained(model_path)
    model_calls, teacher_calls = [], []
    marker = tmp_path / "validated"
    teacher_entered, release_teacher = asyncio.Event(), asyncio.Event()

    async def model(request):
        body = await request.json()
        model_calls.append(body)
        content = hf_tokenizer.decode(body["input_ids"])
        silent = "silent" in content
        truncated = "truncated" in content
        return web.json_response(
            {
                "id": "external-model",
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "" if silent else "ok"},
                        "finish_reason": "length" if truncated else "stop",
                        "output_ids": [] if silent else [2],
                        "output_token_logprobs": [] if silent else [[-0.25, 2]],
                        **(
                            {
                                "routed_experts": [
                                    [[index % 8]] for index in range(len(body["input_ids"]) - int(silent))
                                ]
                            }
                            if r3
                            else {}
                        ),
                    }
                ],
            }
        )

    async def teacher(request):
        body = await request.json()
        teacher_calls.append(body)
        if policy != "immediate":
            assert marker.read_text() == "accepted"
        teacher_entered.set()
        if block_teacher:
            await release_teacher.wait()
        if policy == "teacher_failed":
            return web.Response(status=503)
        ids = body["input_ids"]
        return web.json_response(
            {
                "meta_info": {
                    "prompt_tokens": len(ids),
                    "input_token_logprobs": [[-0.5, value] for value in ids[body["logprob_start_len"] + 1 :]],
                }
            }
        )

    def validate(group):
        marker.write_text("rejected" if policy == "rejected" else "accepted")
        return policy != "rejected"

    app = web.Application()
    app.router.add_post("/v1/chat/completions", model)
    app.router.add_post("/generate", teacher)
    local_loops, actors = [], []
    set_cpu_resource_manager(CPUResourceManager(accelerator_placement_groups=None))
    try:
        async with (
            TestServer(app) as upstream,
            session_actor(
                str(upstream.make_url("")).rstrip("/"), str(model_path), enable_return_routed_experts=r3
            ) as (server, url),
        ):
            _, worker = controller_for(server, url)
            await worker.get_session_server.remote()

            @ray.remote(num_cpus=0, concurrency_groups=ROLLOUT_CONTROLLER_CONCURRENCY_GROUPS)
            class Controller(RolloutController):
                def __init__(self, model_worker, model_url):
                    self.registry = RolloutWorkerRegistry(
                        rollout_topology=RolloutTopology(
                            (RolloutEngine((0,), "external-model", (RolloutServerProcess(0, (0,), (0,)),)),)
                        )
                    )
                    self.registry.register_started_servers(
                        init_results=[RolloutWorkerInitResult(0, "external-model", model_url)],
                        workers_by_rank=[model_worker],
                    )
                    self.proxy_manager = None

            controller = Controller.remote(worker, url)
            try:
                await controller.retire_route_sessions.remote([])
                teacher_config = RolloutTeacherScorerConfig(
                    teachers=[
                        RolloutTeacherConfig(
                            name="test", endpoints=[str(upstream.make_url(""))], max_retry_per_sample=0
                        )
                    ],
                    data_source_teacher_map={"test": "test"},
                    target_config=TeacherTargetConfig(mode="sampled_token"),
                )

                def build(build_mode="local", *, scoring=False, recording=False, **options):
                    config_cls = RecordingLoopConfig if recording else TrialAgentLoopConfig
                    config = config_cls(
                        hf_checkpoint=str(model_path),
                        trial_cfg=options.pop("trial_cfg", ForkRunnerConfig()),
                        model_name="test",
                        model_url=url,
                        work_dir=tmp_path,
                        limits=options.pop("limits", SequenceLimits(4096, 4096, 100)),
                        budgets=options.pop("budgets", Budgets(attempt=30, request=5)),
                        sample_params=SampleParams(max_tokens=100, sampling_seed=42),
                        cpu_resources=None
                        if build_mode == "local"
                        else CPUResourcesConfig(
                            num_workers=2 if build_mode == "router" else 1,
                            num_cpus_per_worker=0.25,
                        ),
                        **options,
                    )
                    loop = config.build(
                        controller,
                        is_valid_sample_fn=validate if scoring and policy != "immediate" else None,
                        rollout_teacher_scorer_config=teacher_config if scoring else None,
                    )
                    if build_mode == "local":
                        local_loops.append(loop)
                    else:
                        actors.extend(loop.workers if build_mode == "router" else [loop])
                    return loop, config

                yield SimpleNamespace(
                    build=build,
                    model_calls=model_calls,
                    teacher_calls=teacher_calls,
                    marker=marker,
                    teacher_entered=teacher_entered,
                    release_teacher=release_teacher,
                )
            finally:
                release_teacher.set()
                for loop in local_loops:
                    await loop._teacher_scorer.aclose()
                for actor in [*actors, controller, worker]:
                    ray.kill(actor, no_restart=True)
    finally:
        clear_cpu_resource_manager()


def state(sid, instruction="one", *, score=1, source="test", silent=False, truncated=(), two_turn_truncated=False):
    task = TaskInput(
        ("test", instruction),
        instruction,
        {
            "score": score,
            "silent": silent,
            "truncated": list(truncated),
            "two_turn_truncated": two_turn_truncated,
        },
    )
    return RolloutState(
        session_id=sid,
        group_id=1,
        rollout_id=sid - 21,
        message=[{"role": "user", "content": instruction}],
        extra_fields={"task": task.to_dict(), "origin_data_source": source},
    )


@pytest.mark.parametrize(
    "mode, terminal, finish_reason",
    [
        ("local", "MaxTurns", "length"),
        ("actor", "ContextLimit", "length"),
        ("router", "Complete", "stop"),
        ("local", "FormatError", "parse_error"),
    ],
)
def test_sample_returns_all_segments_through_local_actor_and_router(tmp_path, mode, terminal, finish_reason):
    async def scenario():
        async with services(tmp_path) as rig:
            loop, config = rig.build(mode)
            call = loop.generate_sample.remote if mode == "actor" else loop.generate_sample
            input_state = state(21)
            input_state.extra_fields["task"]["data"]["terminal"] = terminal
            parts = await call(input_state)
            assert len(parts) == 2
            assert [part.finish_reason for part in parts] == [finish_reason, finish_reason]
            assert all(part.session_id == 21 and part.reward == {"score": 1} for part in parts)
            assert all(part.status == Status.COMPLETED and part.train_meta.supervised_tokens == 1 for part in parts)
            assert all("agent_segments" not in part.extra_fields for part in parts)
            assert {request["seed"] for request in rig.model_calls} == {42}
            assert config.sample_params.sampling_seed == 42
            assert not await get_store().list_sessions.remote()
            report = read_report(tmp_path)
            assert report["execution"]["attempts"]["started"] == report["execution"]["attempts"]["completed"] == 1
            for part in parts:
                discard_rollout_state(part)
            assert all(part.input_ids is None and part.train_meta is None for part in parts)

    asyncio.run(scenario())


def test_admission_events_are_not_replayed_across_retention_passes(tmp_path):
    async def scenario():
        async with services(tmp_path) as rig:
            loop, _ = rig.build()
            parts = await loop.generate_group([state(21, score=0), state(22, "two", score=1), state(23, "failure")])
            for part in parts:
                discard_rollout_state(part)
            journal = [
                json.loads(line)
                for path in (tmp_path / "observability").glob("events.*.jsonl")
                for line in path.read_text().splitlines()
            ]
            by_sid: dict[str, list[str]] = {}
            for row in journal:
                if row["event"] == "admission_decided":
                    by_sid.setdefault(str(row.get("session_id")), []).append(row["data"]["stage"])
            # Completed attempts pass trace -> sample -> group exactly once; a
            # trace failure is rejected once and never replayed by the second
            # retention pass.
            assert by_sid["21"] == ["trace", "sample", "group"]
            assert by_sid["22"] == ["trace", "sample", "group"]
            assert by_sid["23"] == ["trace", "group"]

    asyncio.run(scenario())


def test_all_failed_group_records_each_retention_decision_exactly_once(tmp_path):
    async def scenario():
        async with services(tmp_path) as rig:
            loop, _ = rig.build()
            parts = await loop.generate_group([state(21, "failure"), state(22, "failure")])
            assert {part.session_id for part in parts} == {21, 22}
            assert all(part.status == Status.FAILED and part.reward is None for part in parts)
            for part in parts:
                discard_rollout_state(part)
            journal = [
                json.loads(line)
                for path in (tmp_path / "observability").glob("events.*.jsonl")
                for line in path.read_text().splitlines()
            ]
            by_sid: dict[str, list[str]] = {}
            for row in journal:
                if row["event"] == "admission_decided":
                    by_sid.setdefault(str(row.get("session_id")), []).append(row["data"]["stage"])
            # The first retention pass rejects both Attempts; the all-failed placeholders must not
            # replay the same group rejection in a second pass.
            assert by_sid == {"21": ["trace", "group"], "22": ["trace", "group"]}
            assert read_report(tmp_path)["admission"]["group"] == {
                "accepted": 0,
                "rejected": 2,
                "reasons": {"TASK_FAILED": 2},
            }

    asyncio.run(scenario())


def test_failure_returns_one_unscored_state(tmp_path):
    async def scenario():
        async with services(tmp_path) as rig:
            loop, _ = rig.build()
            parts = await loop.generate_sample(state(21, "failure"))
            assert len(parts) == 1 and parts[0].status == Status.FAILED
            assert parts[0].reward is None and parts[0].extra_fields["agent_failure"]["code"] == "TASK_FAILED"
            assert len(rig.model_calls) == 1 and not rig.teacher_calls
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


@pytest.mark.parametrize("observability", [False, True])
def test_missing_session_id_is_rejected_before_task_decoding_or_execution(tmp_path, observability):
    async def scenario():
        async with services(tmp_path) as rig:
            loop, _ = rig.build(observability=observability)
            invalid = state(21).model_copy(update={"session_id": None, "extra_fields": {}})
            with pytest.raises(ValueError, match="TrialAgentLoop requires session_id"):
                await loop.generate_sample(invalid)
            assert invalid.session_id is None and invalid.extra_fields == {}
            assert not rig.model_calls
            assert not (tmp_path / "attempts").exists()
            assert not (tmp_path / "observability").exists()
            assert not await get_store().list_sessions.remote()
            valid = state(21).model_copy(update={"session_id": 0})
            parts = await loop.generate_sample(valid)
            assert valid.session_id == 0 and len(parts) == 2
            assert all(part.session_id == 0 for part in parts)
            if observability:
                assert set(read_report(tmp_path)["attempts"]) == {"0"}
            else:
                assert not (tmp_path / "observability").exists()
            for part in parts:
                discard_rollout_state(part)

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["local", "actor"])
@pytest.mark.parametrize("policy", ["immediate", "deferred", "rejected", "teacher_failed"])
def test_teacher_scores_each_segment_once_at_the_configured_stage(tmp_path, mode, policy):
    async def scenario():
        async with services(tmp_path, policy) as rig:
            loop, config = rig.build(mode, scoring=True)
            call = loop.generate_group.remote if mode == "actor" else loop.generate_group
            parts = await call([state(21, score=0), state(22, "two", score=1)])
            assert config.sample_params.sampling_seed == 42
            assert {request["seed"] for request in rig.model_calls} == {42, 43}
            if policy in {"rejected", "teacher_failed"}:
                assert len(parts) == 2 and all(part.train_meta is None for part in parts)
                expected = Status.FILTERED if policy == "rejected" else Status.FAILED
                assert all(part.status == expected for part in parts)
                assert len(rig.teacher_calls) == (0 if policy == "rejected" else 4)
            else:
                assert len(parts) == 4 and Counter(part.session_id for part in parts) == {21: 2, 22: 2}
                assert all(part.teacher_targets.logprobs == [-0.5] for part in parts)
                assert len(rig.teacher_calls) == 4
                assert len({tuple(request["input_ids"]) for request in rig.teacher_calls}) == 4
            assert not await get_store().list_sessions.remote()
            report = read_report(tmp_path)
            assert report["execution"]["attempts"]["completed"] == 2
            if policy in {"immediate", "deferred"}:
                assert report["admission"]["group"]["accepted"] == 2
            for part in parts:
                discard_rollout_state(part)

    asyncio.run(scenario())


def test_tito_leaves_do_not_count_as_independent_attempts(tmp_path):
    async def scenario():
        async with services(tmp_path) as rig:
            loop, _ = rig.build(require_reward_variation=False)
            parts = await loop.generate_group([state(21)])
            assert len(parts) == 1 and parts[0].status == Status.FILTERED and parts[0].train_meta is None
            assert len(rig.model_calls) == 2
            report = read_report(tmp_path)
            assert report["admission"]["group"] == {"accepted": 0, "rejected": 1, "reasons": {"too_few_attempts": 1}}
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


@pytest.mark.parametrize("policy", ["immediate", "deferred"])
def test_failed_and_unsupervised_parts_never_reach_teacher(tmp_path, policy):
    async def scenario():
        async with services(tmp_path, policy) as rig:
            loop, _ = rig.build(scoring=True, recording=True)
            parts = await loop.generate_group(
                [state(21, score=0, silent=True), state(22, "two", score=1), state(23, "failure")]
            )
            assert Counter(part.session_id for part in parts) == {21: 1, 22: 2}
            assert len(rig.teacher_calls) == 3
            assert all(8 not in request["input_ids"] for request in rig.teacher_calls)  # The silent branch's token.
            assert all(part.teacher_targets.logprobs == [-0.5] for part in parts)
            assert len(loop.returned_parts) == 5
            discarded = [part for part in loop.returned_parts if part.train_meta is None]
            assert len(discarded) == 2 and all(part.input_ids is None for part in discarded)
            assert not await get_store().list_sessions.remote()
            for part in parts:
                discard_rollout_state(part)

    asyncio.run(scenario())


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("failure", ["cancel", "routing_error"])
def test_teacher_cancellation_or_exception_discards_all_unhanded_segments(tmp_path, deferred, failure):
    async def scenario():
        policy = "deferred" if deferred else "immediate"
        async with services(tmp_path, policy, block_teacher=failure == "cancel", r3=True) as rig:
            # The HTTP boundary blocks only cancellation cases; routing errors
            # are real scorer configuration errors raised before sending HTTP.
            loop, _ = rig.build(scoring=True, recording=True)
            inputs = [state(21, source="missing" if failure == "routing_error" else "test")]
            if failure == "routing_error":
                with pytest.raises((KeyError, ExceptionGroup)) as raised:
                    await loop.generate_group(inputs)
                errors = raised.value.exceptions if isinstance(raised.value, ExceptionGroup) else (raised.value,)
                assert all(isinstance(error, KeyError) and error.args == ("missing",) for error in errors)
            else:
                owner = asyncio.create_task(loop.generate_group(inputs))
                await asyncio.wait_for(rig.teacher_entered.wait(), 10)
                owner.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await owner
            assert len(loop.returned_parts) == 2
            assert loop.expert_refs and all(isinstance(ref, ray.ObjectRef) for ref in loop.expert_refs)
            # Another consumer retaining shared routes must survive Store and
            # Loop cleanup; an explicit or repeated free would invalidate them.
            assert all(value.size > 0 for value in ray.get(loop.expert_refs))
            assert all(
                part.input_ids is None and part.train_meta is None and part.routed_experts is None
                for part in loop.returned_parts
            )
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())


def test_mask_truncated_turns_end_to_end_masks_turns_and_skips_teacher(tmp_path):
    # 行为：通过公开 TrialAgentLoopConfig 默认（mask_truncated_turns=True）与显式关闭（False）验证两轮 stop+length 截断掩码、finish_reason 保留、0 监督叶丢弃与 Teacher 跳过及观测统计。
    import json

    async def scenario():
        async with services(tmp_path) as rig:
            loop, _ = rig.build(scoring=True, recording=True)
            assert loop.config.mask_truncated_turns is True

            # 1) 两轮单叶：第一轮 stop 保留监督，第二轮 length 掩码为 -100，finish_reason 仍为 length。
            two_turn = await loop.generate_sample(state(20, score=1, two_turn_truncated=True))
            assert len(two_turn) == 1
            sample = two_turn[0]
            assert sample.status == Status.COMPLETED
            assert sample.finish_reason == "length"
            assert [label for label in sample.labels if label != -100] == [2]
            assert [lp for lp, label in zip(sample.logprobs, sample.labels) if label != -100] == [-0.25]
            assert sample.train_meta.supervised_tokens == 1
            assert len(sample.extra_fields["request_ids"]) == 2
            discard_rollout_state(sample)

            # 2) 多叶组准入：截断归零叶在入训与 Teacher 打分前丢弃，全截断 SID 被拒绝。
            loop.returned_parts.clear()
            parts = await loop.generate_group(
                [
                    state(21, score=0, truncated=("left",)),
                    state(22, "two", score=1),
                    state(23, score=1, truncated=("left", "right")),
                ]
            )
            assert Counter(part.session_id for part in parts) == {21: 1, 22: 2}
            assert all(part.status == Status.COMPLETED and part.train_meta.supervised_tokens == 1 for part in parts)
            assert all(part.teacher_targets.logprobs == [-0.5] for part in parts)
            # 仅 3 条正监督叶调用 Teacher，sid=21 的截断左叶与 sid=23 的两条截断叶均跳过 Teacher。
            assert len(rig.teacher_calls) == 3
            assert all(9 not in request["input_ids"] for request in rig.teacher_calls)
            discarded = [part for part in loop.returned_parts if part.train_meta is None]
            assert len(discarded) == 3 and all(part.input_ids is None for part in discarded)
            events = [
                json.loads(line)
                for path in (tmp_path / "observability").glob("events.*.jsonl")
                for line in path.read_text().splitlines()
            ]
            exported_by_sid = {
                event["session_id"]: event["data"] for event in events if event["event"] == "trace_exported"
            }
            assert exported_by_sid["20"]["observed_generated_tokens"] == 2
            assert exported_by_sid["20"]["supervised_tokens"] == 1
            assert exported_by_sid["20"]["truncated_masked_tokens"] == 1
            assert exported_by_sid["20"]["dropped_generated_tokens"] == 1
            assert exported_by_sid["20"]["rollback_dropped_tokens"] == 0
            assert exported_by_sid["20"]["unpromoted_ancestor_tokens"] == 0
            assert exported_by_sid["20"]["supervision_retention_ratio"] == 0.5
            assert exported_by_sid["21"]["truncated_masked_tokens"] == 1
            assert exported_by_sid["21"]["supervised_tokens"] == 1
            assert exported_by_sid["22"]["truncated_masked_tokens"] == 0
            assert exported_by_sid["23"]["truncated_masked_tokens"] == 2
            assert exported_by_sid["23"]["supervised_tokens"] == 0
            report = read_report(tmp_path)
            assert report["admission"]["group"] == {
                "accepted": 2,
                "rejected": 1,
                "reasons": {"accepted": 2, "no_supervised_tokens": 1},
            }
            assert not await get_store().list_sessions.remote()
            for part in parts:
                discard_rollout_state(part)

            # 3) 全组所有叶均为截断 0 监督时，整组返回 FILTERED 占位且不调用 Teacher。
            rig.teacher_calls.clear()
            only_truncated = await loop.generate_group([state(24, score=1, truncated=("left", "right"))])
            assert len(only_truncated) == 1
            assert only_truncated[0].session_id == 24
            assert only_truncated[0].status == Status.FILTERED
            assert only_truncated[0].train_meta is None
            assert not rig.teacher_calls
            assert not await get_store().list_sessions.remote()

            # 4) 显式 mask_truncated_turns=False 时保留 length 轮监督（如 OverlongRLOO 场景）。
            unmasked_loop, _ = rig.build(scoring=True, recording=True, mask_truncated_turns=False)
            unmasked = await unmasked_loop.generate_sample(state(25, score=1, two_turn_truncated=True))
            assert len(unmasked) == 1
            assert unmasked[0].finish_reason == "length"
            assert [label for label in unmasked[0].labels if label != -100] == [2, 2]
            assert unmasked[0].train_meta.supervised_tokens == 2
            discard_rollout_state(unmasked[0])
            assert not await get_store().list_sessions.remote()

    asyncio.run(scenario())
