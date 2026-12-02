"""Shared sandbox export retains the current main branch-selection behavior."""

from xtuner.v1.rl.rollout.trace_selection import _select_train_trace_segments


def test_tool_echo_with_changed_wire_metadata_retains_original_generation():
    question = {"role": "user", "content": "task"}
    call = {"id": "first", "type": "function", "function": {"name": "ipython", "arguments": '{"code":"x=1"}'}}
    original = {"role": "assistant", "content": "", "tool_calls": [call], "reasoning_content": "think"}
    echoed = {"role": "assistant", "tool_calls": [{**call, "id": "echo"}]}
    records = [
        {"messages": [question, original], "tools": [], "request_ids": ["r1"]},
        {
            "messages": [
                question,
                echoed,
                {"role": "tool", "content": "ok"},
                {"role": "assistant", "content": "done"},
            ],
            "tools": [],
            "request_ids": ["r2"],
        },
    ]
    retained, summary = _select_train_trace_segments(records, enabled=True)
    assert retained == records
    assert summary["retained_segment_indices"] == [0, 1]
