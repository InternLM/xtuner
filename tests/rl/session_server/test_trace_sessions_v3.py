"""RolloutTraceStore 公开 SessionForest 写入、观测导出、回滚与截断掩码行为测试。

覆盖的行为（一级为模块分组 / TestClass，二级为 test 函数）：

- 基础 TurnNode 写入、provenance 校验、分支去重与回滚：
  - test_linear_export_preserves_tokens_logprobs_versions_experts_and_terminal
  - test_repeated_full_text_keeps_sibling_samples_and_rejects_duplicate_request
  - test_committed_errors_propagate_instead_of_becoming_incomplete_samples
  - test_export_requires_real_routes_only_when_requested
  - test_branch_export_claims_shared_ancestor_loss_once_and_trims_unobserved_leaf
  - test_rollback_is_opt_in_and_does_not_add_format_masks_to_retained_branches
  - test_rollback_records_retracted_request_when_a_retained_leaf_covers_its_response
  - test_rollback_preserves_ambiguous_siblings
  - test_rollback_preserves_different_tools_or_history
  - test_rollback_does_not_promote_an_original_internal_request_to_a_leaf
  - test_zero_token_response_keeps_prompt_out_of_generated_counts
  - test_dropped_all_leaves_still_accounts_for_all_tokens
  - test_legacy_strict_and_partial_exports_share_the_same_forest
- TestMaskTruncatedTurns —— 默认截断轮标签掩码（mask_truncated_turns=True，可显式关闭）与四项账本不变量：
  - test_default_masks_truncated_turns_and_opt_out_preserves_labels
  - test_root_changed_retry_keeps_valid_leaf_and_zeros_truncated_leaf
  - test_keeps_earlier_stop_turn_on_truncated_leaf
  - test_does_not_double_count_rolled_back_truncated_leaf
  - test_counts_shared_truncated_ancestor_once
  - test_masked_truncated_turn_is_excluded_from_tool_turns
  - test_malformed_labels_are_rejected_downstream_not_repaired
"""

from typing import Any
from uuid import uuid4

import numpy as np
import pytest
import ray
from mini_agent import Failure

from xtuner.v1.rl.rollout.session_forest import TurnNode, unpack_token_ids
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore


@pytest.fixture(scope="module")
def cpu_ray():
    ray.init(
        address="local",
        num_cpus=1,
        num_gpus=0,
        include_dashboard=False,
        _temp_dir="/tmp/ray-traces-" + uuid4().hex[:8],
        log_to_driver=False,
    )
    yield
    ray.shutdown()


@pytest.fixture
def store(cpu_ray):
    actor = RolloutTraceStore.remote()
    yield actor
    ray.kill(actor, no_restart=True)


def turn(
    *,
    prompt_ids: tuple[int, ...] = (),
    completion_ids: tuple[int, ...] = (),
    logprobs: tuple[float, ...] | None = None,
    messages: tuple[dict[str, Any], ...] = (),
    request_id: str | None = None,
    model_step: int | None = 0,
    parent_seq: int | None = None,
    expert: Any = None,
    shared: bool = True,
    tools: Any = None,
    finish_reason: str | None = "stop",
) -> TurnNode:
    completion_logprobs = (0.0,) * len(completion_ids) if logprobs is None else tuple(logprobs)
    return TurnNode.build_unsequenced(
        request_id=request_id,
        parent_seq=parent_seq,
        model_step=model_step,
        prompt_delta_ids=tuple(prompt_ids),
        completion_ids=tuple(completion_ids),
        completion_logprobs=completion_logprobs,
        expert_ref=expert,
        expert_layout=None,
        routed_experts_shared=shared,
        delta_messages=messages,
        tools=tools,
        template_args={},
        media_keys=(),
        media_data=(),
        finish_reason=finish_reason,
        tool_call_count=0,
        shared_stop_text="",
        committed_at=0.0,
    )


def commit(store, sid: str, node: TurnNode) -> int:
    return ray.get(store.commit_turn.remote(sid, node))


def empty_picker(leaves, _):
    return []


def test_linear_export_preserves_tokens_logprobs_versions_experts_and_terminal(store):
    experts = [ray.put(np.array([i], dtype=np.int64)) for i in range(2)]
    messages = (
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "a"},
    )
    root = commit(
        store,
        "s",
        turn(
            prompt_ids=(11, 12),
            completion_ids=(21,),
            logprobs=(-0.3,),
            messages=messages,
            request_id="r0",
            model_step=0,
            expert=experts[0],
        ),
    )
    commit(
        store,
        "s",
        turn(
            parent_seq=root,
            prompt_ids=(13,),
            completion_ids=(22, 23),
            logprobs=(-0.4, -0.5),
            messages=(
                {"role": "tool", "content": "result"},
                {"role": "assistant", "content": "b"},
            ),
            request_id="r1",
            model_step=1,
            expert=experts[1],
            finish_reason="length",
        ),
    )
    result = ray.get(store.export_session.remote("s", ["r0", "r1"], require_routed_experts=True))
    assert not isinstance(result, Failure), result
    assert len(result) == 1
    trace = result[0]
    assert trace["input_ids"] == [11, 12, 21, 13, 22, 23]
    assert trace["labels"] == [-100, -100, 21, -100, -100, -100]
    assert trace["logprobs"] == [0, 0, -0.3, 0, -0.4, -0.5]
    assert trace["prompt_ids"] == [11, 12]
    assert trace["response_ids"] == [21, 13, 22, 23]
    assert trace["response_model_steps"] == [0, 1, 1, 1]
    assert trace["request_ids"] == ["r0", "r1"]
    assert trace["routed_experts"] == experts
    assert trace["routed_experts_shared"] is True
    assert trace["finish_reason"] == "length"
    with_stats, stats = ray.get(
        store.export_session.remote("s", ["r0", "r1"], require_routed_experts=True, return_stats=True)
    )
    assert with_stats == result
    assert stats == {
        "observed_generated_tokens": 3,
        "supervised_tokens": 1,
        "dropped_generated_tokens": 2,
        "rollback_dropped_tokens": 0,
        "unpromoted_ancestor_tokens": 0,
        "truncated_masked_tokens": 2,
        "rollback_dropped_request_ids": [],
        "unpromoted_ancestor_request_ids": [],
    }
    # 只读前缀匹配与已提交会话内容一致且不改变树。
    match = ray.get(
        store.prepare_turn.remote(
            "s",
            messages=[
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "a"},
                {"role": "tool", "content": "result"},
                {"role": "assistant", "content": "b"},
            ],
            tools=None,
            template_args={},
        )
    )
    assert match.parent_seq == 1
    assert match.matched_message_count == 4
    assert unpack_token_ids(match.token_ids_bytes) == trace["input_ids"]
    ray.get(store.release_sessions.remote(["s"]))
    assert ray.get(store.list_sessions.remote()) == []
    assert [value.tolist() for value in ray.get(experts)] == [[0], [1]]


def _turn_node(*, request_id: str, model_step: int, completion_ids: tuple[int, ...] = (21,)) -> TurnNode:
    messages = ({"role": "user", "content": "task"}, {"role": "assistant", "content": "same"})
    return TurnNode.build_unsequenced(
        request_id=request_id,
        parent_seq=None,
        model_step=model_step,
        prompt_delta_ids=(11,),
        completion_ids=completion_ids,
        completion_logprobs=tuple([-0.25] * len(completion_ids)),
        expert_ref=None,
        expert_layout=None,
        routed_experts_shared=True,
        delta_messages=messages,
        tools=None,
        template_args={},
        media_keys=(),
        media_data=(),
        finish_reason="stop",
        tool_call_count=0,
        shared_stop_text="",
        committed_at=0.0,
    )


def test_repeated_full_text_keeps_sibling_samples_and_rejects_duplicate_request(store):
    first_seq = ray.get(
        store.commit_turn.remote("s", _turn_node(request_id="first", model_step=0, completion_ids=(21,)))
    )
    second_seq = ray.get(
        store.commit_turn.remote("s", _turn_node(request_id="second", model_step=1, completion_ids=(51,)))
    )
    assert (first_seq, second_seq) == (0, 1)
    traces = ray.get(store.export_session.remote("s", ["first", "second"]))
    assert [trace["request_ids"] for trace in traces] == [["first"], ["second"]]
    assert [trace["response_ids"] for trace in traces] == [[21], [51]]
    assert [trace["response_model_steps"] for trace in traces] == [[0], [1]]
    with pytest.raises(ValueError, match="Duplicate request_id"):
        ray.get(store.commit_turn.remote("s", _turn_node(request_id="first", model_step=2, completion_ids=(61,))))
    assert len(ray.get(store.export_session.remote("s", ["first", "second"]))) == 2


@pytest.mark.parametrize(
    "corruption",
    [
        "request_id",
        "model_step",
        "prompt_request_id",
        "prompt_model_step",
        "terminal_finish",
        "mixed_experts",
    ],
)
def test_committed_errors_propagate_instead_of_becoming_incomplete_samples(store, corruption):
    if corruption in ("prompt_request_id", "prompt_model_step"):
        root = commit(
            store,
            "s",
            turn(
                prompt_ids=(11,),
                request_id=None if corruption == "prompt_request_id" else "r0",
                model_step=None if corruption == "prompt_model_step" else 0,
            ),
        )
        commit(
            store,
            "s",
            turn(
                parent_seq=root,
                completion_ids=(21,),
                logprobs=(-0.1,),
                request_id="r1",
                model_step=1,
            ),
        )
        with pytest.raises((ValueError, RuntimeError), match="provenance"):
            ray.get(store.export_session.remote("s", ["r1"]))
        return

    if corruption == "mixed_experts":
        root = commit(
            store,
            "s",
            turn(
                prompt_ids=(11,),
                completion_ids=(21,),
                logprobs=(-0.1,),
                request_id="r0",
                expert=ray.put(np.array([0])),
            ),
        )
        commit(store, "s", turn(parent_seq=root, completion_ids=(22,), logprobs=(-0.1,), request_id="r1", expert=None))
        with pytest.raises(ValueError, match="routed_experts"):
            ray.get(store.export_session.remote("s", ["r0", "r1"]))
        return

    commit(
        store,
        "s",
        turn(
            prompt_ids=(11,),
            completion_ids=(21,),
            logprobs=(-0.1,),
            request_id=None if corruption == "request_id" else "r0",
            model_step=None if corruption == "model_step" else 0,
            finish_reason=None if corruption == "terminal_finish" else "stop",
        ),
    )
    observed = None if corruption == "request_id" else ["r0"]
    with pytest.raises((ValueError, RuntimeError), match="provenance"):
        ray.get(store.export_session.remote("s", observed))


@pytest.mark.parametrize("required", [False, True])
def test_export_requires_real_routes_only_when_requested(store, required):
    commit(
        store,
        "s",
        turn(
            prompt_ids=(11,),
            completion_ids=(21,),
            logprobs=(-0.1,),
            messages=(
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": "a"},
            ),
            request_id="r0",
        ),
    )
    result = ray.get(store.export_session.remote("s", ["r0"], require_routed_experts=required))
    if required:
        assert isinstance(result, Failure) and result.code == "TRACE_INCOMPLETE"
    else:
        assert result[0]["routed_experts"] is None


def test_branch_export_claims_shared_ancestor_loss_once_and_trims_unobserved_leaf(store):
    messages = (
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "a"},
    )
    root = commit(
        store,
        "s",
        turn(
            prompt_ids=(11,),
            completion_ids=(21,),
            logprobs=(-0.1,),
            messages=messages,
            request_id="root",
        ),
    )
    for rid, tail, token in (("left", "L", 22), ("right", "R", 24)):
        commit(
            store,
            "s",
            turn(
                parent_seq=root,
                prompt_ids=(13,),
                completion_ids=(token,),
                logprobs=(-0.1,),
                messages=(
                    {"role": "tool", "content": tail},
                    {"role": "assistant", "content": rid},
                ),
                request_id=rid,
                model_step=1,
            ),
        )
    traces, stats = ray.get(store.export_session.remote("s", ["root", "left", "right"], return_stats=True))
    assert len(traces) == 2
    assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [21, 22, 24]
    assert stats["observed_generated_tokens"] == stats["supervised_tokens"] == 3
    assert stats["dropped_generated_tokens"] == 0
    trimmed = ray.get(store.export_session.remote("s", ["root", "left"]))
    assert len(trimmed) == 1
    assert trimmed[0]["request_ids"] == ["root", "left"]
    assert trimmed[0]["labels"] == [-100, 21, -100, 22]
    assert len(ray.get(store.export_session.remote("s", None))) == 2
    for observed in ([], ["root", "missing"], ["root", "root"], ["left"]):
        failure = ray.get(store.export_session.remote("s", observed))
        assert isinstance(failure, Failure) and failure.code == "TRACE_INCOMPLETE"
        assert ray.get(store.export_session.remote("s", observed, return_stats=True)) == failure


def test_rollback_is_opt_in_and_does_not_add_format_masks_to_retained_branches(store):
    task = {"role": "user", "content": "task"}
    commit(
        store,
        "s",
        turn(
            prompt_ids=(11,),
            completion_ids=(21,),
            logprobs=(-0.1,),
            messages=(
                task,
                {"role": "assistant", "content": "no tool call", "extra": {"interrupt_type": "FormatError"}},
            ),
            request_id="bad",
        ),
    )
    commit(
        store,
        "s",
        turn(
            prompt_ids=(11, 13),
            completion_ids=(22,),
            logprobs=(-0.1,),
            messages=(
                task,
                {"role": "user", "content": "format feedback"},
                {"role": "assistant", "content": "ok"},
            ),
            request_id="retry",
            model_step=1,
        ),
    )
    retained = ray.get(store.export_session.remote("s", ["bad", "retry"]))
    assert sorted(label for trace in retained for label in trace["labels"] if label != -100) == [21, 22]
    rolled_back = ray.get(store.export_session.remote("s", ["bad", "retry"], enable_last_assistant_rollback=True))
    assert len(rolled_back) == 1
    assert rolled_back[0]["request_ids"] == ["retry"]
    assert rolled_back[0]["labels"] == [-100, -100, 22]
    _, stats = ray.get(
        store.export_session.remote("s", ["bad", "retry"], enable_last_assistant_rollback=True, return_stats=True)
    )
    assert stats["rollback_dropped_request_ids"] == ["bad"]
    assert stats["rollback_dropped_tokens"] == 1
    assert stats["unpromoted_ancestor_tokens"] == 0
    again = ray.get(store.export_session.remote("s", ["bad", "retry"]))
    assert sorted(label for trace in again for label in trace["labels"] if label != -100) == [21, 22]


@pytest.mark.parametrize("finish, mask_truncated", [("stop", False), ("length", True)])
def test_rollback_records_retracted_request_when_a_retained_leaf_covers_its_response(store, finish, mask_truncated):
    # 行为：被保留子孙复用且已归属监督的非叶祖先不计入 rollback_dropped_request_ids（J-12）；
    # 若祖先为 length 且开启截断掩码，则记入 truncated_masked_tokens。
    task = {"role": "user", "content": "task"}
    root = commit(
        store,
        "s",
        turn(
            prompt_ids=(11,),
            completion_ids=(21,),
            logprobs=(-0.1,),
            messages=(task, {"role": "assistant", "content": "bad"}),
            request_id="bad",
            finish_reason=finish,
        ),
    )
    commit(
        store,
        "s",
        turn(
            parent_seq=root,
            prompt_ids=(12,),
            completion_ids=(22,),
            logprobs=(-0.1,),
            messages=(
                {"role": "user", "content": "feedback"},
                {"role": "assistant", "content": "ok"},
            ),
            request_id="retry",
            model_step=1,
        ),
    )
    observed = ["bad", "retry"]
    traces, stats = ray.get(
        store.export_session.remote(
            "s",
            observed,
            enable_last_assistant_rollback=True,
            mask_truncated_turns=mask_truncated,
            return_stats=True,
        )
    )
    assert traces == ray.get(
        store.export_session.remote(
            "s",
            observed,
            enable_last_assistant_rollback=True,
            mask_truncated_turns=mask_truncated,
        )
    )
    assert traces[0]["labels"] == [-100, -100 if mask_truncated else 21, -100, 22]
    assert stats == {
        "observed_generated_tokens": 2,
        "supervised_tokens": 1 if mask_truncated else 2,
        "dropped_generated_tokens": 1 if mask_truncated else 0,
        "rollback_dropped_tokens": 0,
        "unpromoted_ancestor_tokens": 0,
        "truncated_masked_tokens": 1 if mask_truncated else 0,
        "rollback_dropped_request_ids": [],
        "unpromoted_ancestor_request_ids": [],
    }


def test_rollback_preserves_ambiguous_siblings(store):
    task = {"role": "user", "content": "task"}
    for rid, content, token in (("bad1", "bad1", 21), ("bad2", "bad2", 23)):
        commit(
            store,
            "s",
            turn(
                prompt_ids=(11,),
                completion_ids=(token,),
                logprobs=(-0.1,),
                messages=(task, {"role": "assistant", "content": content}),
                request_id=rid,
            ),
        )
    commit(
        store,
        "s",
        turn(
            prompt_ids=(11, 13),
            completion_ids=(22,),
            logprobs=(-0.1,),
            messages=(
                task,
                {"role": "user", "content": "feedback"},
                {"role": "assistant", "content": "ok"},
            ),
            request_id="retry",
            model_step=1,
        ),
    )
    traces = ray.get(store.export_session.remote("s", ["bad1", "bad2", "retry"], enable_last_assistant_rollback=True))
    assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [21, 22, 23]


@pytest.mark.parametrize("different", ["tools", "history"])
def test_rollback_preserves_different_tools_or_history(store, different):
    task = {"role": "user", "content": "task"}
    commit(
        store,
        "s",
        turn(
            prompt_ids=(11,),
            completion_ids=(21,),
            logprobs=(-0.1,),
            messages=(task, {"role": "assistant", "content": "old"}),
            request_id="old",
        ),
    )
    history = ({"role": "user", "content": "different"},) if different == "history" else (task,)
    commit(
        store,
        "s",
        turn(
            prompt_ids=(12,),
            completion_ids=(22,),
            logprobs=(-0.1,),
            messages=(
                *history,
                {"role": "user", "content": "feedback"},
                {"role": "assistant", "content": "new"},
            ),
            request_id="new",
            model_step=1,
            tools=[{"name": "changed"}] if different == "tools" else None,
        ),
    )
    traces = ray.get(store.export_session.remote("s", ["old", "new"], enable_last_assistant_rollback=True))
    assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [21, 22]


def test_rollback_does_not_promote_an_original_internal_request_to_a_leaf(store):
    task = {"role": "user", "content": "task"}
    messages = (task, {"role": "assistant", "content": "root"})
    root = commit(
        store,
        "s",
        turn(
            prompt_ids=(11,),
            completion_ids=(21, 24),
            logprobs=(-0.1, -0.1),
            messages=messages,
            request_id="root",
        ),
    )
    commit(
        store,
        "s",
        turn(
            parent_seq=root,
            prompt_ids=(13,),
            completion_ids=(22, 25, 26),
            logprobs=(-0.1, -0.1, -0.1),
            messages=(
                {"role": "tool", "content": "result"},
                {"role": "assistant", "content": "bad"},
            ),
            request_id="child",
        ),
    )
    # The changed rendered prefix is an independent branch; the transcript
    # uniquely replaces the child's terminal assistant response.
    commit(
        store,
        "s",
        turn(
            prompt_ids=(14,),
            completion_ids=(23,),
            logprobs=(-0.1,),
            messages=(
                *messages,
                {"role": "tool", "content": "result"},
                {"role": "user", "content": "feedback"},
                {"role": "assistant", "content": "ok"},
            ),
            request_id="retry",
            model_step=1,
        ),
    )
    observed = ["root", "child", "retry"]
    traces, stats = ray.get(
        store.export_session.remote("s", observed, enable_last_assistant_rollback=True, return_stats=True)
    )
    assert traces == ray.get(store.export_session.remote("s", observed, enable_last_assistant_rollback=True))
    assert len(traces) == 1
    assert traces[0]["request_ids"] == ["retry"]
    assert traces[0]["labels"] == [-100, 23]
    assert stats == {
        "observed_generated_tokens": 6,
        "supervised_tokens": 1,
        "dropped_generated_tokens": 5,
        "rollback_dropped_tokens": 3,
        "unpromoted_ancestor_tokens": 2,
        "truncated_masked_tokens": 0,
        "rollback_dropped_request_ids": ["child"],
        "unpromoted_ancestor_request_ids": ["root"],
    }
    assert stats["supervised_tokens"] + stats["rollback_dropped_tokens"] + stats["unpromoted_ancestor_tokens"] == 6

    unfiltered, unfiltered_stats = ray.get(
        store.export_session.remote("s", observed, enable_last_assistant_rollback=False, return_stats=True)
    )
    assert len(unfiltered) == 2
    assert unfiltered_stats["observed_generated_tokens"] == unfiltered_stats["supervised_tokens"] == 6
    assert unfiltered_stats["dropped_generated_tokens"] == 0


def test_zero_token_response_keeps_prompt_out_of_generated_counts(store):
    # SessionServer can commit an empty response's termination on the input delta.
    commit(
        store,
        "s",
        turn(
            prompt_ids=(11, 12),
            completion_ids=(),
            messages=(
                {"role": "user", "content": "task"},
                {"role": "assistant", "content": ""},
            ),
            request_id="empty",
            finish_reason="length",
        ),
    )
    traces, stats = ray.get(store.export_session.remote("s", ["empty"], return_stats=True))
    assert traces[0]["input_ids"] == [11, 12]
    assert traces[0]["labels"] == [-100, -100]
    assert stats["observed_generated_tokens"] == stats["supervised_tokens"] == 0
    assert stats["dropped_generated_tokens"] == 0
    assert stats["unpromoted_ancestor_request_ids"] == stats["rollback_dropped_request_ids"] == []


def test_dropped_all_leaves_still_accounts_for_all_tokens():
    # The explicit observation order can differ from the write order; pure leaf Pick
    # dropping all leaves still accounts each token as rollback/unpromoted buckets.
    store = RolloutTraceStore.__ray_metadata__.modified_class()
    task = {"role": "user", "content": "task"}
    root = store.commit_turn(
        "s",
        turn(
            prompt_ids=(11,),
            completion_ids=(21,),
            logprobs=(-0.1,),
            messages=(task, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "ok"}),
            request_id="retry",
        ),
    )
    store.commit_turn(
        "s",
        turn(
            parent_seq=root,
            prompt_ids=(12,),
            completion_ids=(22, 23),
            logprobs=(-0.1, -0.1),
            messages=(task, {"role": "assistant", "content": "bad"}),
            request_id="bad",
            model_step=1,
        ),
    )
    observed = ["bad", "retry"]
    traces, stats = store.export_session("s", observed, picker=empty_picker, return_stats=True)
    assert traces == store.export_session("s", observed, picker=empty_picker) == []
    assert stats == {
        "observed_generated_tokens": 3,
        "supervised_tokens": 0,
        "dropped_generated_tokens": 3,
        "rollback_dropped_tokens": 2,
        "unpromoted_ancestor_tokens": 1,
        "truncated_masked_tokens": 0,
        "rollback_dropped_request_ids": ["bad"],
        "unpromoted_ancestor_request_ids": ["retry"],
    }


def test_legacy_strict_and_partial_exports_share_the_same_forest(store):
    messages = (
        {"role": "user", "content": "task"},
        {"role": "assistant", "content": "reply"},
    )
    commit(
        store,
        "s",
        turn(
            prompt_ids=(11,),
            completion_ids=(21,),
            logprobs=(-0.1,),
            messages=messages,
            request_id="first",
            model_step=0,
        ),
    )
    commit(
        store,
        "s",
        turn(
            prompt_ids=(11,),
            completion_ids=(51,),
            logprobs=(-0.1,),
            messages=messages,
            request_id="second",
            model_step=1,
        ),
    )
    first = ray.get(store.export_training_trace.remote("s", list(messages), expected_request_ids=["first"]))
    assert first["response_ids"] == [21]
    assert ray.get(store.export_partial_training_trace.remote("s"))["response_ids"] == [51]
    second = ray.get(store.export_training_trace.remote("s", list(messages), expected_request_ids=["first", "second"]))
    assert second["request_ids"] == ["second"]
    assert second["response_model_steps"] == [1]
    assert len(ray.get(store.export_session.remote("s", ["first", "second"]))) == 2


class TestMaskTruncatedTurns:
    """截断轮标签掩码（mask_truncated_turns 默认 True，可显式关闭）与四项账本统计行为。"""

    def test_default_masks_truncated_turns_and_opt_out_preserves_labels(self, store):
        # 行为：mask_truncated_turns 默认开启将 length 轮掩码为 -100 且保留 finish_reason="length"；显式传 False 时保留 length 轮监督。
        commit(
            store,
            "s",
            turn(
                prompt_ids=(11,),
                completion_ids=(21, 22),
                logprobs=(-0.1, -0.1),
                messages=(
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "cut"},
                ),
                request_id="trunc",
                finish_reason="length",
            ),
        )
        default_traces, default_stats = ray.get(store.export_session.remote("s", ["trunc"], return_stats=True))
        assert default_traces[0]["labels"] == [-100, -100, -100]
        assert default_traces[0]["finish_reason"] == "length"
        assert default_stats == {
            "observed_generated_tokens": 2,
            "supervised_tokens": 0,
            "dropped_generated_tokens": 2,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 2,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }

        unmasked_traces, unmasked_stats = ray.get(
            store.export_session.remote("s", ["trunc"], mask_truncated_turns=False, return_stats=True)
        )
        assert unmasked_traces[0]["labels"] == [-100, 21, 22]
        assert unmasked_traces[0]["finish_reason"] == "length"
        assert unmasked_stats["supervised_tokens"] == 2
        assert unmasked_stats["truncated_masked_tokens"] == 0
        assert unmasked_stats["dropped_generated_tokens"] == 0

    def test_root_changed_retry_keeps_valid_leaf_and_zeros_truncated_leaf(self, store):
        # 行为：根 prompt 改写导致回滚无法撤回截断叶时，截断叶在导出与分段物化后 supervised_tokens 为 0，重试叶保留监督。
        from xtuner.v1.data_proto.rl_data import RolloutState
        from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import materialize_training_segments

        commit(
            store,
            "s",
            turn(
                prompt_ids=(11,),
                completion_ids=(21, 22),
                logprobs=(-0.1, -0.1),
                messages=(
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "cut"},
                ),
                request_id="trunc",
                finish_reason="length",
            ),
        )
        # Root prompt changed so rollback cannot retract `trunc`.
        commit(
            store,
            "s",
            turn(
                prompt_ids=(12,),
                completion_ids=(23,),
                logprobs=(-0.1,),
                messages=(
                    {"role": "user", "content": "task v2"},
                    {"role": "assistant", "content": "ok"},
                ),
                request_id="retry",
                model_step=1,
                finish_reason="stop",
            ),
        )
        traces, stats = ray.get(
            store.export_session.remote(
                "s",
                ["trunc", "retry"],
                enable_last_assistant_rollback=True,
                mask_truncated_turns=True,
                return_stats=True,
            )
        )
        assert len(traces) == 2
        by_rid = {trace["request_ids"][-1]: trace for trace in traces}
        assert by_rid["trunc"]["labels"] == [-100, -100, -100]
        assert by_rid["retry"]["labels"] == [-100, 23]
        assert stats == {
            "observed_generated_tokens": 3,
            "supervised_tokens": 1,
            "dropped_generated_tokens": 2,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 2,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }

        source = RolloutState(group_id=1, rollout_id=0, session_id=7, message=[])
        segments = materialize_training_segments(source, traces, score=1.0, terminal="Complete", pack=64)
        assert isinstance(segments, list) and len(segments) == 2
        by_seg = {part.extra_fields["request_ids"][-1]: part for part in segments}
        assert by_seg["trunc"].train_meta.supervised_tokens == 0
        assert by_seg["retry"].train_meta.supervised_tokens == 1

    def test_keeps_earlier_stop_turn_on_truncated_leaf(self, store):
        # 行为：单条多轮叶中仅末轮为 length 时，早期 stop 轮监督保留、仅末轮掩码为 -100。
        messages = (
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "step1"},
        )
        root = commit(
            store,
            "s",
            turn(
                prompt_ids=(11,),
                completion_ids=(21, 22),
                logprobs=(-0.1, -0.1),
                messages=messages,
                request_id="t1",
                finish_reason="stop",
            ),
        )
        commit(
            store,
            "s",
            turn(
                parent_seq=root,
                prompt_ids=(12,),
                completion_ids=(23, 24, 25),
                logprobs=(-0.1, -0.1, -0.1),
                messages=(
                    {"role": "tool", "content": "out"},
                    {"role": "assistant", "content": "cut"},
                ),
                request_id="t2",
                model_step=1,
                finish_reason="length",
            ),
        )
        traces, stats = ray.get(
            store.export_session.remote("s", ["t1", "t2"], mask_truncated_turns=True, return_stats=True)
        )
        assert len(traces) == 1
        assert traces[0]["labels"] == [-100, 21, 22, -100, -100, -100, -100]
        assert stats == {
            "observed_generated_tokens": 5,
            "supervised_tokens": 2,
            "dropped_generated_tokens": 3,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 3,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }

    def test_does_not_double_count_rolled_back_truncated_leaf(self, store):
        # 行为：被回滚撤回且未覆盖的 length 叶仅记入 rollback_dropped_tokens，不重复记入 truncated_masked_tokens。
        task = {"role": "user", "content": "task"}
        commit(
            store,
            "s",
            turn(
                prompt_ids=(11,),
                completion_ids=(21, 22),
                logprobs=(-0.1, -0.1),
                messages=(task, {"role": "assistant", "content": "cut"}),
                request_id="bad",
                finish_reason="length",
            ),
        )
        commit(
            store,
            "s",
            turn(
                prompt_ids=(11, 12),
                completion_ids=(23,),
                logprobs=(-0.1,),
                messages=(
                    task,
                    {"role": "user", "content": "retry"},
                    {"role": "assistant", "content": "ok"},
                ),
                request_id="retry",
                model_step=1,
                finish_reason="stop",
            ),
        )
        traces, stats = ray.get(
            store.export_session.remote(
                "s",
                ["bad", "retry"],
                enable_last_assistant_rollback=True,
                mask_truncated_turns=True,
                return_stats=True,
            )
        )
        assert len(traces) == 1
        assert traces[0]["request_ids"] == ["retry"]
        assert traces[0]["labels"] == [-100, -100, 23]
        assert stats == {
            "observed_generated_tokens": 3,
            "supervised_tokens": 1,
            "dropped_generated_tokens": 2,
            "rollback_dropped_tokens": 2,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 0,
            "rollback_dropped_request_ids": ["bad"],
            "unpromoted_ancestor_request_ids": [],
        }

    def test_counts_shared_truncated_ancestor_once(self, store):
        # 行为：多条保留叶共享同一个 length 截断祖先节点时，两条路径均掩码且 truncated_masked_tokens 只记一次。
        messages = (
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "cut"},
        )
        root = commit(
            store,
            "s",
            turn(
                prompt_ids=(11,),
                completion_ids=(21, 22),
                logprobs=(-0.1, -0.1),
                messages=messages,
                request_id="root",
                finish_reason="length",
            ),
        )
        for rid, tail, tok in (("left", "L", 23), ("right", "R", 24)):
            commit(
                store,
                "s",
                turn(
                    parent_seq=root,
                    prompt_ids=(12,),
                    completion_ids=(tok,),
                    logprobs=(-0.1,),
                    messages=(
                        {"role": "user", "content": tail},
                        {"role": "assistant", "content": rid},
                    ),
                    request_id=rid,
                    model_step=1,
                    finish_reason="stop",
                ),
            )
        traces, stats = ray.get(
            store.export_session.remote("s", ["root", "left", "right"], mask_truncated_turns=True, return_stats=True)
        )
        assert len(traces) == 2
        assert all(trace["finish_reason"] == "stop" for trace in traces)
        assert all(trace["labels"][:4] == [-100, -100, -100, -100] for trace in traces)
        assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [23, 24]
        assert stats == {
            "observed_generated_tokens": 4,
            "supervised_tokens": 2,
            "dropped_generated_tokens": 2,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 2,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }

    def test_masked_truncated_turn_is_excluded_from_tool_turns(self, store):
        # 行为：include_tool_turns=True 时，被 mask_truncated_turns=True 屏蔽的 length 轮不导出 ToolTurn；
        # 显式关闭 mask_truncated_turns=False 时，正常保留监督并导出 truncated=True 的 ToolTurn。
        tools = [{"name": "Agent", "input_schema": {"required": ["prompt"]}}]
        messages = (
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "ok"},
        )
        root = commit(
            store,
            "s",
            turn(
                prompt_ids=(11,),
                completion_ids=(21,),
                logprobs=(-0.1,),
                messages=messages,
                request_id="r0",
                model_step=0,
                tools=tools,
                finish_reason="stop",
            ),
        )
        commit(
            store,
            "s",
            turn(
                parent_seq=root,
                prompt_ids=(12,),
                completion_ids=(22, 23),
                logprobs=(-0.1, -0.1),
                messages=(
                    {"role": "user", "content": "next"},
                    {"role": "assistant", "content": "cut"},
                ),
                request_id="r1",
                model_step=1,
                tools=tools,
                finish_reason="length",
            ),
        )

        masked_traces, masked_stats = ray.get(
            store.export_session.remote(
                "s",
                ["r0", "r1"],
                mask_truncated_turns=True,
                include_tool_turns=True,
                return_stats=True,
            )
        )
        assert len(masked_traces) == 1
        assert masked_traces[0]["labels"] == [-100, 21, -100, -100, -100]
        assert [(t.request_id, t.start, t.end, t.truncated) for t in masked_traces[0]["tool_turns"]] == [
            ("r0", 1, 2, False),
        ]
        assert masked_stats["supervised_tokens"] == 1
        assert masked_stats["truncated_masked_tokens"] == 2

        unmasked_traces, unmasked_stats = ray.get(
            store.export_session.remote(
                "s",
                ["r0", "r1"],
                mask_truncated_turns=False,
                include_tool_turns=True,
                return_stats=True,
            )
        )
        assert len(unmasked_traces) == 1
        assert unmasked_traces[0]["labels"] == [-100, 21, -100, 22, 23]
        assert [(t.request_id, t.start, t.end, t.truncated) for t in unmasked_traces[0]["tool_turns"]] == [
            ("r0", 1, 2, False),
            ("r1", 3, 5, True),
        ]
        assert unmasked_stats["supervised_tokens"] == 3
        assert unmasked_stats["truncated_masked_tokens"] == 0

    def test_malformed_labels_are_rejected_downstream_not_repaired(self, store):
        # 行为：TurnNode 导出的 labels 恒与 input_ids 等长；下游对人为损坏的短 labels 必须显式拒绝而不静默补齐。
        from xtuner.v1.data_proto.rl_data import RolloutState
        from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import materialize_training_segments

        commit(
            store,
            "s_bad",
            turn(
                prompt_ids=(11,),
                completion_ids=(21,),
                logprobs=(-0.1,),
                messages=(
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "ok"},
                ),
                request_id="r0",
            ),
        )
        traces = ray.get(store.export_session.remote("s_bad", ["r0"]))
        assert len(traces[0]["labels"]) == len(traces[0]["input_ids"]) == 2
        corrupted = {**traces[0], "labels": []}
        source = RolloutState(group_id=1, rollout_id=0, session_id=10, message=[])
        with pytest.raises(ValueError, match="labels length mismatch"):
            materialize_training_segments(source, [corrupted], score=1.0, terminal="Complete", pack=64)
