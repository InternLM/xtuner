"""RolloutTraceStore 公开 Trie 写入、观测导出、回滚与截断掩码行为测试。

覆盖的行为（一级为模块分组 / TestClass，二级为 test 函数）：

- 基础 Trie 写入、provenance 校验、分支去重与回滚：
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
  - test_rollback_can_leave_no_original_leaf_and_still_accounts_for_all_tokens
  - test_legacy_strict_and_partial_exports_share_the_same_trie
- TestMaskTruncatedTurns —— 默认截断轮标签掩码（mask_truncated_turns=True，可显式关闭）与四项账本不变量：
  - test_default_masks_truncated_turns_and_opt_out_preserves_labels
  - test_root_changed_retry_keeps_valid_leaf_and_zeros_truncated_leaf
  - test_keeps_earlier_stop_turn_on_truncated_leaf
  - test_does_not_double_count_rolled_back_truncated_leaf
  - test_counts_shared_truncated_ancestor_once
  - test_masked_truncated_turn_is_excluded_from_tool_turns
  - test_malformed_labels_are_not_repaired_by_truncated_mask
"""

from uuid import uuid4

import numpy as np
import pytest
import ray
from mini_agent import Failure

from xtuner.v1.rl.rollout.session_forest import TurnNode
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore, TokenizedSegment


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


def segment(text, tokens, rid, step, *, assistant=False, logprobs=None, expert=None):
    return TokenizedSegment(
        text=text,
        token_ids=tokens,
        labels=list(tokens) if assistant else [-100] * len(tokens),
        logprobs=logprobs or [0.0] * len(tokens),
        request_id=rid,
        model_step=step,
        expert_key=expert,
        routed_experts_shared=True,
    )


def write_turn(store, sid, prefix, segments, messages, *, tools=None, finish="stop"):
    """Write actual input deltas and a terminal through the baseline public API."""
    segments[-1].messages = messages
    segments[-1].tools = tools
    segments[-1].finish_reason = finish
    for item in segments:
        prefix += item.text
        ray.get(store.insert.remote(sid, prefix, item))


def test_linear_export_preserves_tokens_logprobs_versions_experts_and_terminal(store):
    experts = [ray.put(np.array([i], dtype=np.int64)) for i in range(4)]
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}]
    write_turn(
        store,
        "s",
        "",
        [
            segment("P", [11, 12], "r0", 0, expert=experts[0]),
            segment("A", [21], "r0", 0, assistant=True, logprobs=[-0.3], expert=experts[1]),
        ],
        messages,
    )
    write_turn(
        store,
        "s",
        "PA",
        [
            segment("T", [13], "r1", 1, expert=experts[2]),
            segment("B", [22, 23], "r1", 1, assistant=True, logprobs=[-0.4, -0.5], expert=experts[3]),
        ],
        [*messages, {"role": "tool", "content": "result"}, {"role": "assistant", "content": "b"}],
        finish="length",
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
    assert ray.get(store.keys.remote("s")) == ["P", "PA", "PAT", "PATB"]
    prefix, cached = ray.get(store.search.remote("s", "PATBmore", filter_none=True))
    assert prefix == "PATB"
    assert [token for node in cached for token in node.value.token_ids] == trace["input_ids"]
    ray.get(store.release_sessions.remote(["s"]))
    assert ray.get(store.list_sessions.remote()) == []
    assert [value.tolist() for value in ray.get(experts)] == [[0], [1], [2], [3]]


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
        legacy_prompt_key="PA",
    )


def test_repeated_full_text_keeps_sibling_samples_and_rejects_duplicate_request(store):
    first_seq = ray.get(store.commit_turn.remote("s", _turn_node(request_id="first", model_step=0, completion_ids=(21,))))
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
        "terminal_messages",
        "terminal_finish",
        "mixed_experts",
        "assistant_head",
    ],
)
def test_committed_errors_propagate_instead_of_becoming_incomplete_samples(store, corruption):
    first = segment("P", [11], "r0", 0)
    response = segment("A", [21], "r0", 0, assistant=True)
    if corruption == "request_id":
        response.request_id = None
    elif corruption == "model_step":
        response.model_step = None
    elif corruption == "prompt_request_id":
        first.request_id = None
    elif corruption == "prompt_model_step":
        first.model_step = None
    elif corruption == "mixed_experts":
        first.expert_key = ray.put(np.array([0]))
    elif corruption == "assistant_head":
        first.labels = [11]
    write_turn(
        store,
        "s",
        "",
        [first, response],
        None
        if corruption == "terminal_messages"
        else [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}],
        finish=None if corruption == "terminal_finish" else "stop",
    )
    with pytest.raises((ValueError, RuntimeError), match="provenance|routed_experts|not a prompt"):
        ray.get(store.export_session.remote("s", ["r0"]))


@pytest.mark.parametrize("required", [False, True])
def test_export_requires_real_routes_only_when_requested(store, required):
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "r0", 0), segment("A", [21], "r0", 0, assistant=True)],
        [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}],
    )
    result = ray.get(store.export_session.remote("s", ["r0"], require_routed_experts=required))
    if required:
        assert isinstance(result, Failure) and result.code == "TRACE_INCOMPLETE"
    else:
        assert result[0]["routed_experts"] is None


def test_branch_export_claims_shared_ancestor_loss_once_and_trims_unobserved_leaf(store):
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}]
    write_turn(
        store, "s", "", [segment("P", [11], "root", 0), segment("A", [21], "root", 0, assistant=True)], messages
    )
    for rid, tail, token in (("left", "L", 22), ("right", "R", 24)):
        write_turn(
            store,
            "s",
            "PA",
            [segment(tail, [13], rid, 1), segment("B", [token], rid, 1, assistant=True)],
            [*messages, {"role": "tool", "content": tail}, {"role": "assistant", "content": rid}],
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
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "bad", 0), segment("bad", [21], "bad", 0, assistant=True)],
        [task, {"role": "assistant", "content": "no tool call", "extra": {"interrupt_type": "FormatError"}}],
    )
    write_turn(
        store,
        "s",
        "P",
        [segment("feedback", [13], "retry", 1), segment("ok", [22], "retry", 1, assistant=True)],
        [task, {"role": "user", "content": "format feedback"}, {"role": "assistant", "content": "ok"}],
    )
    retained = ray.get(store.export_session.remote("s", ["bad", "retry"]))
    assert sorted(label for trace in retained for label in trace["labels"] if label != -100) == [21, 22]
    rolled_back = ray.get(store.export_session.remote("s", ["bad", "retry"], enable_last_assistant_rollback=True))
    assert len(rolled_back) == 1
    # The real path reuses bad's prompt, so its owner remains in provenance.
    assert rolled_back[0]["request_ids"] == ["bad", "retry"]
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
    # 行为：被回滚请求的响应节点仍被保留叶覆盖时不计入 rollback_dropped_tokens；若该节点为 length 且开启截断掩码，则记入 truncated_masked_tokens。
    task = {"role": "user", "content": "task"}
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "bad", 0), segment("A", [21], "bad", 0, assistant=True)],
        [task, {"role": "assistant", "content": "bad"}],
        finish=finish,
    )
    # Message selection withdraws the old terminal while the rendered path reuses it.
    write_turn(
        store,
        "s",
        "PA",
        [segment("T", [12], "retry", 1), segment("B", [22], "retry", 1, assistant=True)],
        [task, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "ok"}],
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
        "rollback_dropped_request_ids": ["bad"],
        "unpromoted_ancestor_request_ids": [],
    }


def test_rollback_preserves_ambiguous_siblings(store):
    task = {"role": "user", "content": "task"}
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "bad1", 0), segment("A", [21], "bad1", 0, assistant=True)],
        [task, {"role": "assistant", "content": "bad1"}],
    )
    # This branch borrows only bad1's prompt. Claiming by request ID would
    # incorrectly mask bad1's unique response after a longer branch exports.
    write_turn(
        store,
        "s",
        "P",
        [segment("B", [23], "bad2", 0, assistant=True)],
        [task, {"role": "assistant", "content": "bad2"}],
    )
    write_turn(
        store,
        "s",
        "P",
        [segment("feedback", [13], "retry", 1), segment("ok", [22], "retry", 1, assistant=True)],
        [task, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "ok"}],
    )
    traces = ray.get(store.export_session.remote("s", ["bad1", "bad2", "retry"], enable_last_assistant_rollback=True))
    assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [21, 22, 23]


@pytest.mark.parametrize("different", ["tools", "history"])
def test_rollback_preserves_different_tools_or_history(store, different):
    task = {"role": "user", "content": "task"}
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "old", 0), segment("A", [21], "old", 0, assistant=True)],
        [task, {"role": "assistant", "content": "old"}],
    )
    history = [{"role": "user", "content": "different"}] if different == "history" else [task]
    write_turn(
        store,
        "s",
        "",
        [segment("Q", [12], "new", 1), segment("B", [22], "new", 1, assistant=True)],
        [*history, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "new"}],
        tools=[{"name": "changed"}] if different == "tools" else None,
    )
    traces = ray.get(store.export_session.remote("s", ["old", "new"], enable_last_assistant_rollback=True))
    assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [21, 22]


def test_rollback_does_not_promote_an_original_internal_request_to_a_leaf(store):
    task = {"role": "user", "content": "task"}
    messages = [task, {"role": "assistant", "content": "root"}]
    write_turn(
        store, "s", "", [segment("P", [11], "root", 0), segment("A", [21, 24], "root", 0, assistant=True)], messages
    )
    child_history = [*messages, {"role": "tool", "content": "result"}]
    write_turn(
        store,
        "s",
        "PA",
        [segment("T", [13], "child", 0), segment("bad", [22, 25, 26], "child", 0, assistant=True)],
        [*child_history, {"role": "assistant", "content": "bad"}],
    )
    # The changed rendered prefix is an independent branch; the transcript
    # uniquely replaces the child's terminal assistant response.
    write_turn(
        store,
        "s",
        "",
        [segment("Q", [14], "retry", 1), segment("ok", [23], "retry", 1, assistant=True)],
        [*child_history, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "ok"}],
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
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11, 12], "empty", 0)],
        [{"role": "user", "content": "task"}, {"role": "assistant", "content": ""}],
        finish="length",
    )
    traces, stats = ray.get(store.export_session.remote("s", ["empty"], return_stats=True))
    assert traces[0]["input_ids"] == [11, 12]
    assert traces[0]["labels"] == [-100, -100]
    assert stats["observed_generated_tokens"] == stats["supervised_tokens"] == 0
    assert stats["dropped_generated_tokens"] == 0
    assert stats["unpromoted_ancestor_request_ids"] == stats["rollback_dropped_request_ids"] == []


def test_rollback_can_leave_no_original_leaf_and_still_accounts_for_all_tokens(store):
    task = {"role": "user", "content": "task"}
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "retry", 0), segment("A", [21], "retry", 0, assistant=True)],
        [task, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "ok"}],
    )
    write_turn(
        store,
        "s",
        "PA",
        [segment("T", [12], "bad", 1), segment("B", [22, 23], "bad", 1, assistant=True)],
        [task, {"role": "assistant", "content": "bad"}],
    )
    # The explicit observation order can differ from the write order.
    observed = ["bad", "retry"]
    traces, stats = ray.get(
        store.export_session.remote("s", observed, enable_last_assistant_rollback=True, return_stats=True)
    )
    assert traces == ray.get(store.export_session.remote("s", observed, enable_last_assistant_rollback=True)) == []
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


def test_legacy_strict_and_partial_exports_share_the_same_trie(store):
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "reply"}]
    write_turn(
        store, "s", "", [segment("P", [11], "first", 0), segment("A", [21], "first", 0, assistant=True)], messages
    )
    write_turn(store, "s", "P", [segment("B", [51], "second", 1, assistant=True)], messages)
    first = ray.get(store.export_training_trace.remote("s", "PA", expected_request_ids=["first"]))
    assert first["response_ids"] == [21]
    assert ray.get(store.export_partial_training_trace.remote("s"))["response_ids"] == [51]
    second = ray.get(store.export_training_trace.remote("s", "PB", expected_request_ids=["first", "second"]))
    assert second["request_ids"] == ["first", "second"]
    assert second["response_model_steps"] == [1]
    assert ray.get(store.keys.remote("s")) == ["P", "PA", "PB"]


class TestMaskTruncatedTurns:
    """截断轮标签掩码（mask_truncated_turns 默认 True，可显式关闭）与四项账本统计行为。"""

    def test_default_masks_truncated_turns_and_opt_out_preserves_labels(self, store):
        # 行为：mask_truncated_turns 默认开启将 length 轮掩码为 -100 且保留 finish_reason="length"；显式传 False 时保留 length 轮监督。
        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "trunc", 0), segment("A", [21, 22], "trunc", 0, assistant=True)],
            [{"role": "user", "content": "task"}, {"role": "assistant", "content": "cut"}],
            finish="length",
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

        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "trunc", 0), segment("A", [21, 22], "trunc", 0, assistant=True)],
            [{"role": "user", "content": "task"}, {"role": "assistant", "content": "cut"}],
            finish="length",
        )
        # Root prompt changed so rollback cannot retract `trunc`.
        write_turn(
            store,
            "s",
            "",
            [segment("Q", [12], "retry", 1), segment("B", [23], "retry", 1, assistant=True)],
            [{"role": "user", "content": "task v2"}, {"role": "assistant", "content": "ok"}],
            finish="stop",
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
        messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "step1"}]
        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "t1", 0), segment("A", [21, 22], "t1", 0, assistant=True)],
            messages,
            finish="stop",
        )
        write_turn(
            store,
            "s",
            "PA",
            [segment("T", [12], "t2", 1), segment("B", [23, 24, 25], "t2", 1, assistant=True)],
            [*messages, {"role": "tool", "content": "out"}, {"role": "assistant", "content": "cut"}],
            finish="length",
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
        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "bad", 0), segment("A", [21, 22], "bad", 0, assistant=True)],
            [task, {"role": "assistant", "content": "cut"}],
            finish="length",
        )
        write_turn(
            store,
            "s",
            "P",
            [segment("F", [12], "retry", 1), segment("B", [23], "retry", 1, assistant=True)],
            [task, {"role": "user", "content": "retry"}, {"role": "assistant", "content": "ok"}],
            finish="stop",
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
        assert traces[0]["request_ids"] == ["bad", "retry"]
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
        messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "cut"}]
        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "root", 0), segment("A", [21, 22], "root", 0, assistant=True)],
            messages,
            finish="length",
        )
        for rid, tail, tok in (("left", "L", 23), ("right", "R", 24)):
            write_turn(
                store,
                "s",
                "PA",
                [segment(tail, [12], rid, 1), segment("B", [tok], rid, 1, assistant=True)],
                [*messages, {"role": "user", "content": tail}, {"role": "assistant", "content": rid}],
                finish="stop",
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
        messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "ok"}]
        write_turn(
            store,
            "s",
            "",
            [segment("P", [11], "r0", 0), segment("A", [21], "r0", 0, assistant=True)],
            messages,
            tools=tools,
            finish="stop",
        )
        write_turn(
            store,
            "s",
            "PA",
            [segment("U", [12], "r1", 1), segment("B", [22, 23], "r1", 1, assistant=True)],
            [*messages, {"role": "user", "content": "next"}, {"role": "assistant", "content": "cut"}],
            tools=tools,
            finish="length",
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

    def test_malformed_labels_are_not_repaired_by_truncated_mask(self, store):
        # 行为：早期节点 labels 长度损坏变短时，末轮截断掩码不得通过切片赋值静默补齐长度；须保留损坏 labels、stats=None 并由下游拒绝。
        from xtuner.v1.data_proto.rl_data import RolloutState
        from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import materialize_training_segments

        tools = [{"name": "Agent", "input_schema": {"required": ["prompt"]}}]
        messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "ok"}]
        corrupted = segment("A", [21], "r0", 0, assistant=True).model_copy(update={"labels": []})
        write_turn(store, "s_bad", "", [segment("P", [11], "r0", 0), corrupted], messages, tools=tools, finish="stop")
        write_turn(
            store,
            "s_bad",
            "PA",
            [segment("U", [12], "r1", 1), segment("B", [22, 23], "r1", 1, assistant=True)],
            [*messages, {"role": "user", "content": "next"}, {"role": "assistant", "content": "cut"}],
            tools=tools,
            finish="length",
        )

        traces, stats = ray.get(
            store.export_session.remote(
                "s_bad",
                ["r0", "r1"],
                mask_truncated_turns=True,
                include_tool_turns=True,
                return_stats=True,
            )
        )
        assert stats is None
        assert len(traces) == 1
        assert traces[0]["input_ids"] == [11, 21, 12, 22, 23]
        assert traces[0]["labels"] == [-100, -100, 22, 23]
        assert traces[0]["tool_turns"] == []

        source = RolloutState(group_id=1, rollout_id=0, session_id=10, message=[])
        with pytest.raises(ValueError, match="labels length mismatch"):
            materialize_training_segments(source, traces, score=1.0, terminal="Complete", pack=64)
