"""Public request commits and branch export keep real sampling provenance."""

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


def record(rid, parent, text, segments, messages, *, finish="stop"):
    return dict(
        request_id=rid, parent_id=parent, full_text=text, segments=segments, messages=messages, finish_reason=finish
    )


def test_linear_export_preserves_tokens_logprobs_versions_experts_and_terminal(cpu_ray):
    store = RolloutTraceStore.remote()
    experts = [ray.put(np.array([i], dtype=np.int64)) for i in range(4)]
    first = [
        segment("P", [11, 12], "r0", 0, expert=experts[0]),
        segment("A", [21], "r0", 0, assistant=True, logprobs=[-0.3], expert=experts[1]),
    ]
    second = [
        segment("T", [13], "r1", 1, expert=experts[2]),
        segment("B", [22, 23], "r1", 1, assistant=True, logprobs=[-0.4, -0.5], expert=experts[3]),
    ]
    try:
        ray.get(
            store.commit_request.remote(
                "session",
                **record(
                    "r0",
                    None,
                    "PA",
                    first,
                    [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}],
                ),
            )
        )
        ray.get(
            store.commit_request.remote(
                "session",
                **record(
                    "r1",
                    "r0",
                    "PATB",
                    second,
                    [
                        {"role": "user", "content": "task"},
                        {"role": "assistant", "content": "a"},
                        {"role": "tool", "content": "result"},
                        {"role": "assistant", "content": "b"},
                    ],
                    finish="length",
                ),
            )
        )
        result = ray.get(store.export_session.remote("session", ["r0", "r1"], require_routed_experts=True))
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
        assert trace["finish_reason"] == "length"
        ray.get(store.release_sessions.remote(["session"]))
        assert ray.get(store.list_sessions.remote()) == []
        assert [value.tolist() for value in ray.get(experts)] == [[0], [1], [2], [3]]
    finally:
        ray.kill(store, no_restart=True)


def test_repeated_text_keeps_independent_generations_and_uses_latest_parent(cpu_ray):
    store = RolloutTraceStore.remote()
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "same text"}]
    try:
        for rid, token in (("first", 21), ("second", 51)):
            nodes = [segment("P", [11], rid, 0), segment("A", [token], rid, 0, assistant=True)]
            ray.get(store.commit_request.remote("session", **record(rid, None, "PA", nodes, messages)))
        parent, prefix = ray.get(store.match_parent_prefix.remote("session", "PAT"))
        assert parent == "second"
        assert [token for item in prefix for token in item.value.token_ids] == [11, 51]
        rendered, cached = ray.get(store.search.remote("session", "PAT", filter_none=True))
        assert rendered == "PA"
        assert [token for item in cached for token in item.value.token_ids] == [11, 51]
        exported = ray.get(store.export_session.remote("session", ["first", "second"]))
        assert [trace["response_ids"] for trace in exported] == [[21], [51]]
    finally:
        ray.kill(store, no_restart=True)


@pytest.mark.parametrize("corruption", ["request_id", "model_step", "mixed_experts", "assistant_head"])
def test_committed_graph_errors_propagate_instead_of_becoming_incomplete_samples(cpu_ray, corruption):
    store = RolloutTraceStore.remote()
    first = segment("P", [11], "r0", 0)
    response = segment("A", [21], "r0", 0, assistant=True)
    if corruption == "request_id":
        response.request_id = None
    elif corruption == "model_step":
        response.model_step = None
    elif corruption == "mixed_experts":
        first.expert_key = ray.put(np.array([0]))
    else:
        first.labels = [11]
    try:
        ray.get(
            store.commit_request.remote(
                "s",
                **record(
                    "r0",
                    None,
                    "PA",
                    [first, response],
                    [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}],
                ),
            )
        )
        with pytest.raises((ValueError, RuntimeError), match="provenance|routed_experts|not a prompt"):
            ray.get(store.export_session.remote("s", ["r0"]))
    finally:
        ray.kill(store, no_restart=True)


def test_branch_export_claims_shared_ancestor_loss_once_and_trims_unobserved_leaf(cpu_ray):
    store = RolloutTraceStore.remote()
    first = [segment("P", [11], "root", 0), segment("A", [21], "root", 0, assistant=True)]
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "a"}]
    try:
        ray.get(store.commit_request.remote("s", **record("root", None, "PA", first, messages)))
        for rid, token in (("left", 22), ("right", 24)):
            branch = [segment("T", [13], rid, 1), segment(rid, [token], rid, 1, assistant=True)]
            ray.get(
                store.commit_request.remote(
                    "s",
                    **record(
                        rid,
                        "root",
                        "PAT" + rid,
                        branch,
                        [*messages, {"role": "tool", "content": "result"}, {"role": "assistant", "content": rid}],
                    ),
                )
            )
        traces = ray.get(store.export_session.remote("s", ["root", "left", "right"]))
        assert len(traces) == 2
        supervised = [label for trace in traces for label in trace["labels"] if label != -100]
        assert sorted(supervised) == [21, 22, 24]
        trimmed = ray.get(store.export_session.remote("s", ["root", "left"]))
        assert len(trimmed) == 1
        assert trimmed[0]["request_ids"] == ["root", "left"]
        assert trimmed[0]["labels"] == [-100, 21, -100, 22]
        for observed in (["root", "missing"], ["root", "root"], ["left"]):
            failure = ray.get(store.export_session.remote("s", observed))
            assert isinstance(failure, Failure) and failure.code == "TRACE_INCOMPLETE"
    finally:
        ray.kill(store, no_restart=True)


def test_rollback_is_opt_in_and_does_not_add_format_masks_to_retained_branches(cpu_ray):
    store = RolloutTraceStore.remote()
    task = {"role": "user", "content": "task"}
    try:
        bad = [segment("P", [11], "bad", 0), segment("bad", [21], "bad", 0, assistant=True)]
        retry = [segment("Pfeedback", [11, 13], "retry", 1), segment("ok", [22], "retry", 1, assistant=True)]
        ray.get(
            store.commit_request.remote(
                "s",
                **record(
                    "bad",
                    None,
                    "Pbad",
                    bad,
                    [
                        task,
                        {"role": "assistant", "content": "no tool call", "extra": {"interrupt_type": "FormatError"}},
                    ],
                ),
            )
        )
        ray.get(
            store.commit_request.remote(
                "s",
                **record(
                    "retry",
                    None,
                    "Pfeedbackok",
                    retry,
                    [task, {"role": "user", "content": "format feedback"}, {"role": "assistant", "content": "ok"}],
                ),
            )
        )
        retained = ray.get(store.export_session.remote("s", ["bad", "retry"]))
        assert [label for trace in retained for label in trace["labels"] if label != -100] == [21, 22]
        rolled_back = ray.get(store.export_session.remote("s", ["bad", "retry"], enable_last_assistant_rollback=True))
        assert len(rolled_back) == 1
        assert rolled_back[0]["request_ids"] == ["retry"]
        assert rolled_back[0]["labels"] == [-100, -100, 22]
    finally:
        ray.kill(store, no_restart=True)


def test_rollback_preserves_ambiguous_siblings(cpu_ray):
    store = RolloutTraceStore.remote()
    task = {"role": "user", "content": "task"}
    try:
        for rid, token in (("bad1", 21), ("bad2", 23)):
            nodes = [segment("P", [11], rid, 0), segment(rid, [token], rid, 0, assistant=True)]
            ray.get(
                store.commit_request.remote(
                    "s", **record(rid, None, "P" + rid, nodes, [task, {"role": "assistant", "content": rid}])
                )
            )
        retry = [segment("Pfeedback", [11, 13], "retry", 1), segment("ok", [22], "retry", 1, assistant=True)]
        ray.get(
            store.commit_request.remote(
                "s",
                **record(
                    "retry",
                    None,
                    "Pfeedbackok",
                    retry,
                    [task, {"role": "user", "content": "feedback"}, {"role": "assistant", "content": "ok"}],
                ),
            )
        )
        traces = ray.get(
            store.export_session.remote("s", ["bad1", "bad2", "retry"], enable_last_assistant_rollback=True)
        )
        assert sorted(label for trace in traces for label in trace["labels"] if label != -100) == [21, 22, 23]
    finally:
        ray.kill(store, no_restart=True)


def test_legacy_exports_read_committed_request_graph_without_ambiguous_text_lookup(cpu_ray):
    store = RolloutTraceStore.remote()
    messages = [{"role": "user", "content": "task"}, {"role": "assistant", "content": "same"}]
    try:
        for rid, token in (("first", 21), ("second", 51)):
            path = [segment("P", [11], rid, 0), segment("A", [token], rid, 0, assistant=True)]
            ray.get(store.commit_request.remote("s", **record(rid, None, "PA", path, messages)))
        first = ray.get(store.export_training_trace.remote("s", "PA", expected_request_ids=["first"]))
        assert first["response_ids"] == [21]
        assert first["request_ids"] == ["first"]
        latest = ray.get(store.export_partial_training_trace.remote("s"))
        assert latest["response_ids"] == [51]
        assert ray.get(store.keys.remote("s")) == ["PA"]
    finally:
        ray.kill(store, no_restart=True)
