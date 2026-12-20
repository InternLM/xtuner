"""CPU regression tests for completed-Agent branch selection and token
export."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.agent_loop.sandbox_agent_loop import agent_in_sandbox_loop as impl
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.agent_in_sandbox_loop import (
    AgentInSandboxLoop,
    AgentInSandboxLoopConfig,
    _load_train_trace_segments,
    _select_train_trace_segments,
    _trace_message_key,
)
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.schemas import AgentRolloutItem, RolloutStatus
from xtuner.v1.rl.rollout.session_forest import TurnNode
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore
from xtuner.v1.train.rl_trainer import BaseRLTrainer


def call(name="bash", arguments='{"command":"pytest"}', identifier="c1", **extra):
    return {"id": identifier, "type": "function", "function": {"name": name, "arguments": arguments}, **extra}


def assistant(content="", calls=None, **extra):
    return {"role": "assistant", "content": content, "tool_calls": calls, **extra}


def records(*paths):
    return [{"messages": path, "tools": [], "request_ids": [f"request-{i}"]} for i, path in enumerate(paths)]


class TestTraceSelection(unittest.TestCase):
    def test_echo_representations_keep_original_generation(self):
        history = [{"role": "user", "content": "task"}]
        original = assistant(calls=[call(index=0)], reasoning_content="think", reasoning="also think")
        echoes = [
            assistant(calls=[call()]),
            assistant(calls=[call(index=8)], provider_specific_fields={"refusal": None}),
            assistant(content=[{"type": "text", "text": "", "cache_control": {"type": "ephemeral"}}], calls=[call()]),
        ]
        for echo in echoes:
            with self.subTest(echo=echo):
                segments = records(
                    history + [original], history + [echo, {"role": "tool", "content": "result"}, assistant("B")]
                )
                before = copy.deepcopy(segments)
                kept, summary = _select_train_trace_segments(segments, enabled=True)
                self.assertEqual(summary["retained_segment_indices"], [0, 1])
                self.assertIs(kept[0], segments[0])
                self.assertEqual(segments, before)
                self.assertEqual(kept[0]["request_ids"], ["request-0"])

    def test_wire_metadata_and_empty_arguments_are_equivalent(self):
        for value in (None, "", "{}", {}, " { } "):
            with self.subTest(arguments=value):
                self.assertEqual(
                    _trace_message_key(assistant(calls=[call(arguments=value, index=4)])),
                    _trace_message_key(assistant(calls=[call(arguments={})])),
                )
        self.assertEqual(_trace_message_key(assistant(calls=None)), _trace_message_key(assistant(calls=[])))
        self.assertEqual(_trace_message_key(assistant()), _trace_message_key({"role": "assistant"}))
        self.assertEqual(
            _trace_message_key(assistant("x")),
            _trace_message_key(assistant("x", provider_specific_fields={"new": True}, arbitrary_client_metadata=42)),
        )
        self.assertNotEqual(
            _trace_message_key(assistant("x", reasoning="a")), _trace_message_key(assistant("x", reasoning="b"))
        )
        self.assertNotEqual(
            _trace_message_key(assistant(calls=[call()])),
            _trace_message_key(assistant(calls=[call(identifier="other")])),
        )

    def test_split_and_partial_actions_are_not_complete_withdrawals(self):
        history = [{"role": "user", "content": "task"}]
        c1, c2 = call(), call("write", '{"content":"x"}', "c2")
        invalid = call("invalid", '{"tool":"write","error":"parse"}', "c2")
        old = assistant("explanation", [c1, c2], reasoning_content="think")
        suffixes = {
            "at_position": [
                assistant(calls=[call(arguments={"command": "pytest"})]),
                {"role": "tool", "content": "ok"},
            ],
            "later_split": [assistant("explanation"), assistant(calls=[c2]), {"role": "tool", "content": "ok"}],
            "mixed_invalid": [assistant(calls=[c1, invalid]), {"role": "tool", "content": "bad c2"}],
            "changed_id_same_action": [
                assistant(calls=[call(identifier="different")]),
                {"role": "tool", "content": "ok"},
            ],
        }
        for name, suffix in suffixes.items():
            with self.subTest(name=name):
                _, summary = _select_train_trace_segments(
                    records(history + [old], history + suffix + [assistant("B")]), enabled=True
                )
                self.assertEqual(summary["retained_segment_indices"], [0, 1])

    def test_invalid_call_same_id_does_not_protect_a_branch(self):
        history = [{"role": "user", "content": "task"}]
        for arguments in ('{"command":', '{"x":1,"x":2}', "[]", '{"x":NaN}'):
            with self.subTest(arguments=arguments):
                old = assistant(calls=[call(arguments=arguments)], finish_reason="abort")
                echo = assistant(calls=[call("invalid", '{"tool":"bash","error":"parse"}')])
                _, summary = _select_train_trace_segments(
                    records(history + [old], history + [echo, {"role": "tool", "content": "error"}, assistant("B")]),
                    enabled=True,
                )
                self.assertEqual(summary["retained_segment_indices"], [1])

    def test_final_new_generation_is_excluded_from_action_echo_scan(self):
        history = [{"role": "user", "content": "task"}]
        action = assistant(calls=[call()])
        _, summary = _select_train_trace_segments(
            records(history + [action], history + [{"role": "user", "content": "retry"}, action]), enabled=True
        )
        self.assertEqual(summary["retained_segment_indices"], [1])
        earlier_action = history + [action, {"role": "tool", "content": "previous result"}]
        _, summary = _select_train_trace_segments(
            records(
                earlier_action + [action], earlier_action + [{"role": "user", "content": "retry"}, assistant("B")]
            ),
            enabled=True,
        )
        self.assertEqual(summary["retained_segment_indices"], [1])

    def test_replacement_boundaries_and_ambiguity(self):
        history = [{"role": "user", "content": "task"}, assistant("prefix", reasoning_content="history think")]
        old = history + [assistant("bad", [call()])]
        corrected = history + [{"role": "user", "content": "fix format"}, assistant("fixed")]
        changed = history + [
            assistant("other", [call(arguments='{"command":"ls"}', identifier="new")]),
            {"role": "tool", "content": "ok"},
            assistant("B"),
        ]
        changed_prefix = copy.deepcopy(corrected)
        changed_prefix[1]["reasoning_content"] = "different history"
        cases = [
            (records(old, corrected), [1]),
            (records(old, changed), [1]),
            (records(old, changed_prefix), [0, 1]),
            (records(old), [0]),
            (records(old, history + [assistant("sibling")]), [0, 1]),
            (records(corrected, old), [0, 1]),
            (records(old, history + [assistant("sibling")], corrected), [0, 1, 2]),
            (records(old, corrected, history + [assistant("sibling")]), [0, 1, 2]),
        ]
        for segments, expected in cases:
            with self.subTest(expected=expected, segments=segments):
                self.assertEqual(
                    _select_train_trace_segments(segments, enabled=True)[1]["retained_segment_indices"], expected
                )
                self.assertEqual(_select_train_trace_segments(segments)[0], segments)
        different_tools = records(old, corrected)
        different_tools[1]["tools"] = [{"type": "function", "function": {"name": "other"}}]
        self.assertEqual(_select_train_trace_segments(different_tools, enabled=True)[0], different_tools)
        # A fresh sample from the identical prompt is not a history replacement.
        prompt_only = _load_train_trace_segments(
            {"messages": [{"messages": old, "tools": []}, {"messages": history, "tools": []}]}
        )
        self.assertEqual(_select_train_trace_segments(prompt_only, enabled=True)[0], prompt_only)

    def test_configuration_default_and_forwarding(self):
        cfg = AgentInSandboxLoopConfig(hf_checkpoint="unused")
        self.assertFalse(cfg.enable_last_assistant_rollback)
        for enabled in (False, True):
            with self.subTest(enabled=enabled), patch.object(impl, "AgentInSandboxLoop") as build:
                cfg.enable_last_assistant_rollback = enabled
                cfg.build_local()
                self.assertIs(build.call_args.kwargs["enable_last_assistant_rollback"], enabled)


class TestRealTraceExport(unittest.IsolatedAsyncioTestCase):
    async def test_selection_preserves_real_export_provenance_reasoning_and_r3(self):
        await self._check_real_trace_export(require_routed_experts=True)

    async def test_dense_trace_preserves_turn_provenance_without_routed_experts(self):
        await self._check_real_trace_export(require_routed_experts=False)

    async def _check_real_trace_export(self, *, require_routed_experts):
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        old = [{"role": "user", "content": "P"}, assistant("A", reasoning_content="think")]
        echo = [{"role": "user", "content": "P"}, assistant("A"), {"role": "tool", "content": "T"}, assistant("B")]

        expert = "r3-sentinel" if require_routed_experts else None

        def commit(
            messages,
            prompt_ids,
            completion_ids,
            *,
            request_id,
            model_step,
            parent_seq=None,
            generated=True,
            finish_reason="stop",
        ):
            completion = tuple(completion_ids) if generated else ()
            node = TurnNode.build_unsequenced(
                request_id=request_id,
                parent_seq=parent_seq,
                model_step=model_step,
                prompt_delta_ids=tuple(prompt_ids),
                completion_ids=completion,
                completion_logprobs=(-0.25,) * len(completion),
                expert_ref=expert,
                expert_layout=None,
                routed_experts_shared=True,
                delta_messages=tuple(messages),
                tools=None,
                template_args={},
                media_keys=(),
                media_data=(),
                finish_reason=finish_reason,
                tool_call_count=0,
                shared_stop_text="",
                committed_at=0.0,
            )
            return store.commit_turn("123", node)

        commit(old, [1], [2, 3], request_id="a", model_step=0)
        echo_root = commit(
            (echo[0],), [1], [], request_id=None, model_step=1, generated=False, finish_reason=None
        )
        commit(echo[1:], [4, 5], [6, 7], request_id="b", model_step=1, parent_seq=echo_root)
        before = [
            store.export_training_trace(
                "123", ms, expected_request_ids=[rid], require_routed_experts=require_routed_experts
            )
            for ms, rid in ((old, "a"), (echo, "b"))
        ]
        exports = []

        async def export(sid, messages, **kwargs):
            exports.append((messages, kwargs))
            return store.export_training_trace(sid, messages, **kwargs)

        loop = AgentInSandboxLoop.__new__(AgentInSandboxLoop)
        loop.mode = "train"
        loop.require_turn_provenance = True
        loop.require_routed_experts = require_routed_experts
        loop.enable_last_assistant_rollback = True
        loop.tokenizer = Mock()
        loop.tokenizer.decode.side_effect = str
        item = AgentRolloutItem(
            id="fixture",
            data_source="test",
            instruction="instruction.md",
            status=RolloutStatus.COMPLETED,
            reward=1.0,
            artifacts={
                "messages": [
                    {"messages": old, "tools": [], "request_ids": ["a"]},
                    {"messages": echo, "tools": [], "request_ids": ["b"]},
                ],
                "response_message": {"role": "assistant", "content": "B"},
            },
        )
        original = copy.deepcopy(item.artifacts)
        state = RolloutState(group_id=2, rollout_id=3, session_id=123, message=old[:1], extra_fields={})
        with patch.object(
            impl, "get_store", return_value=SimpleNamespace(export_training_trace=SimpleNamespace(remote=export))
        ):
            kept = await loop._build_rollout_states(state, item)
        self.assertEqual(len(kept), 2)
        self.assertIn(2, kept[0].labels)
        for actual, expected in zip(kept, before):
            for field in (
                "input_ids",
                "labels",
                "logprobs",
                "prompt_ids",
                "response_ids",
                "response_model_steps",
                "routed_experts",
            ):
                self.assertEqual(getattr(actual, field), expected[field])
            self.assertEqual(actual.extra_fields["request_ids"], expected["request_ids"])
            self.assertEqual(actual.reward, {"score": 1.0})
            self.assertEqual(actual.session_id, 123)
        self.assertEqual(item.artifacts, original)
        self.assertEqual([kwargs["expected_request_ids"] for _, kwargs in exports], [["a"], ["b"]])
        self.assertEqual([kwargs["require_routed_experts"] for _, kwargs in exports], [require_routed_experts] * 2)
        self.assertEqual(kept[0].extra_fields["agent_artifacts"], original)
        self.assertNotIn("agent_artifacts", kept[1].extra_fields)
        for ms, rid, expected in ((old, "a", before[0]), (echo, "b", before[1])):
            self.assertEqual(
                store.export_training_trace(
                    "123", ms, expected_request_ids=[rid], require_routed_experts=require_routed_experts
                ),
                expected,
            )

        trainer = BaseRLTrainer.__new__(BaseRLTrainer)
        trainer.tokenizer = Mock()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            trainer._save_trajectories([kept], path)
            rows = [json.loads(line) for line in path.read_text().splitlines()][1:]
        self.assertEqual(rows[0]["agent"]["trace_selection"]["retained_segment_indices"], [0, 1])
        self.assertIsNone(rows[1]["agent"]["trace_selection"])
        self.assertEqual(rows[0]["agent"]["artifacts"], original)

    async def test_user_correction_exports_only_original_retained_path(self):
        history = [{"role": "user", "content": "P"}]
        old = history + [assistant("bad")]
        new = history + [{"role": "user", "content": "correction"}, assistant("fixed")]
        # Real export preservation is checked above; this verifies selection at the loop boundary.
        loop = AgentInSandboxLoop.__new__(AgentInSandboxLoop)
        loop.mode = "train"
        loop.enable_last_assistant_rollback = True
        loop.tokenizer = Mock()
        loop.tokenizer.apply_chat_template.side_effect = lambda messages, **_: messages[-1]["content"]
        loop.tokenizer.decode.side_effect = str
        item = AgentRolloutItem(
            id="fixture",
            data_source="test",
            instruction="instruction.md",
            status=RolloutStatus.COMPLETED,
            reward=0.0,
            artifacts={
                "messages": [{"messages": old, "tools": []}, {"messages": new, "tools": []}],
                "response_message": {"content": "fixed"},
            },
        )
        from unittest.mock import AsyncMock

        exporter = AsyncMock(
            return_value={
                "input_ids": [1, 2],
                "labels": [-100, 2],
                "logprobs": [0.0, -0.1],
                "prompt_ids": [1],
                "response_ids": [2],
                "routed_experts": None,
            }
        )
        state = RolloutState(group_id=1, rollout_id=1, session_id=123, message=history, extra_fields={})
        with patch.object(
            impl, "get_store", return_value=SimpleNamespace(export_training_trace=SimpleNamespace(remote=exporter))
        ):
            kept = await loop._build_rollout_states(state, item)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].extra_fields["agent_trace_selection"]["retained_segment_indices"], [1])
        self.assertEqual(exporter.call_args.kwargs["messages"], new)
        self.assertEqual(exporter.call_args.kwargs["tools"], [])
