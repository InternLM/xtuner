"""Public Trie writes and observed exports preserve real sampling provenance."""

from uuid import uuid4

import numpy as np
import pytest
import ray
from mini_agent import Failure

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
    assert trace["labels"] == [-100, -100, 21, -100, 22, 23]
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
        "supervised_tokens": 3,
        "dropped_generated_tokens": 0,
        "rollback_dropped_tokens": 0,
        "unpromoted_ancestor_tokens": 0,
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


def test_repeated_full_text_is_rejected_without_overwriting_the_original(store):
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "same"}]
    write_turn(
        store, "s", "", [segment("P", [11], "first", 0), segment("A", [21], "first", 0, assistant=True)], messages
    )
    with pytest.raises(ValueError, match="Conflicting trace write.*first.*second"):
        write_turn(store, "s", "P", [segment("A", [51], "second", 1, assistant=True)], messages)
    original = ray.get(store.export_training_trace.remote("s", "PA", expected_request_ids=["first"]))
    assert original["response_ids"] == [21]
    assert original["response_model_steps"] == [0]
    assert ray.get(store.export_partial_training_trace.remote("s"))["response_ids"] == [21]
    assert len(ray.get(store.export_session.remote("s", ["first"]))) == 1
    missing = ray.get(store.export_session.remote("s", ["first", "second"]))
    assert isinstance(missing, Failure) and missing.code == "TRACE_INCOMPLETE"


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


def test_rollback_records_retracted_request_when_a_retained_leaf_covers_its_response(store):
    task = {"role": "user", "content": "task"}
    write_turn(
        store,
        "s",
        "",
        [segment("P", [11], "bad", 0), segment("A", [21], "bad", 0, assistant=True)],
        [task, {"role": "assistant", "content": "bad"}],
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
        store.export_session.remote("s", observed, enable_last_assistant_rollback=True, return_stats=True)
    )
    assert traces == ray.get(store.export_session.remote("s", observed, enable_last_assistant_rollback=True))
    assert traces[0]["labels"] == [-100, 21, -100, 22]
    assert stats == {
        "observed_generated_tokens": 2,
        "supervised_tokens": 2,
        "dropped_generated_tokens": 0,
        "rollback_dropped_tokens": 0,
        "unpromoted_ancestor_tokens": 0,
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
