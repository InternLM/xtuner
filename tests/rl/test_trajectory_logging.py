import asyncio
import copy
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.agent_loop.sandbox_agent_loop import agent_in_sandbox_loop as sandbox_impl
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.agent_in_sandbox_loop import (
    AgentInSandboxLoop,
    AgentInSandboxLoopConfig,
    _select_train_trace_segments,
)
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.schemas import AgentRolloutItem, RolloutStatus
from xtuner.v1.train.rl_trainer import BaseRLTrainer


class TestSandboxArtifactOwnership(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def _make_state() -> RolloutState:
        return RolloutState(
            group_id=3,
            rollout_id=7,
            session_id=12345678901234567890,
            message=[{"role": "user", "content": "test"}],
            prompt_ids=[1],
            num_tokens=1,
            extra_fields={},
        )

    @staticmethod
    def _make_item(status: RolloutStatus, segment_count: int = 2) -> AgentRolloutItem:
        segments = [
            {
                "messages": [
                    {"role": "user", "content": "test"},
                    {"role": "assistant", "content": f"segment-{index}"},
                ],
                "tools": [{"type": "function", "function": {"name": f"tool-{index}"}}],
            }
            for index in range(segment_count)
        ]
        return AgentRolloutItem(
            id="test-item",
            data_source="test",
            instruction="instruction.md",
            status=status,
            reward=1.0 if status == RolloutStatus.COMPLETED else None,
            artifacts={
                "messages": segments,
                "response_message": {
                    "role": "assistant",
                    "content": "done",
                    "finish_reason": "stop",
                },
                "large_blob": "x" * 1024,
            },
        )

    @staticmethod
    def _make_loop(mode: str = "train") -> AgentInSandboxLoop:
        loop = AgentInSandboxLoop.__new__(AgentInSandboxLoop)
        loop.mode = mode
        loop.enable_last_assistant_rollback = False
        # __new__ bypasses __init__; provide the attributes _build_rollout_states touches.
        loop.train_on_timeout = False
        loop.timeout_reward = -1.0
        loop.logger = MagicMock()
        loop.tokenizer = MagicMock()
        loop.tokenizer.apply_chat_template.side_effect = lambda messages, **_: f"rendered-{messages[-1]['content']}\n"
        loop.tokenizer.decode.side_effect = lambda token_ids: f"decoded-{token_ids[-1]}"
        return loop

    @staticmethod
    def _trace_store(segment_count: int):
        traces = [
            {
                "input_ids": [1, 10 + index, 20 + index],
                "labels": [-100, 10 + index, 20 + index],
                "logprobs": [0.0, -0.1, -0.2],
                "routed_experts": None,
                # Trace store reports the initial prompt (token [1]) and the contiguous suffix.
                "prompt_ids": [1],
                "response_ids": [10 + index, 20 + index],
                "routed_experts_shared": False,
            }
            for index in range(segment_count)
        ]
        return SimpleNamespace(export_training_trace=SimpleNamespace(remote=AsyncMock(side_effect=traces)))

    async def test_completed_session_assigns_artifacts_only_to_first_segment(self):
        loop = self._make_loop()
        state = self._make_state()
        item = self._make_item(RolloutStatus.COMPLETED)
        original_artifacts = copy.deepcopy(item.artifacts)
        trace_store = self._trace_store(segment_count=2)

        with patch.object(sandbox_impl, "get_store", return_value=trace_store):
            segments = await loop._build_rollout_states(state, item)

        self.assertEqual(len(segments), 2)
        self.assertEqual([segment.session_id for segment in segments], [state.session_id, state.session_id])
        self.assertEqual(
            [segment.extra_fields["agent_trace_segment_index"] for segment in segments],
            [0, 1],
        )
        self.assertTrue(all(segment.extra_fields["agent_trace_segment_count"] == 2 for segment in segments))
        self.assertEqual(segments[0].extra_fields["agent_artifacts"], original_artifacts)
        self.assertNotIn("agent_artifacts", segments[1].extra_fields)
        self.assertEqual(
            [segment.extra_fields["agent_messages"][-1]["content"] for segment in segments],
            ["segment-0", "segment-1"],
        )
        self.assertEqual(
            [segment.extra_fields["agent_tools"][0]["function"]["name"] for segment in segments],
            ["tool-0", "tool-1"],
        )
        self.assertEqual([segment.prompt_ids for segment in segments], [[1], [1]])
        self.assertEqual([segment.response_ids for segment in segments], [[10, 20], [11, 21]])
        self.assertEqual(item.artifacts, original_artifacts)

    async def test_parallel_tool_calls_counted_individually(self):
        # 行为:一个 assistant turn 并行发起 2 个 tool call 时,agent_tool_calls 记 2(调用个数口径)
        loop = self._make_loop()
        state = self._make_state()
        item = self._make_item(RolloutStatus.COMPLETED, segment_count=1)
        item.artifacts["messages"][0]["messages"] = [
            {"role": "user", "content": "test"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "function": {"name": "f1", "arguments": "{}"}},
                    {"id": "c2", "function": {"name": "f2", "arguments": "{}"}},
                ],
            },
        ]

        with patch.object(sandbox_impl, "get_store", return_value=self._trace_store(segment_count=1)):
            segments = await loop._build_rollout_states(state, item)

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].extra_fields["agent_tool_calls"], 2)

    async def test_single_segment_keeps_artifacts(self):
        loop = self._make_loop()
        state = self._make_state()
        item = self._make_item(RolloutStatus.COMPLETED, segment_count=1)

        with patch.object(sandbox_impl, "get_store", return_value=self._trace_store(segment_count=1)):
            segments = await loop._build_rollout_states(state, item)

        self.assertEqual(len(segments), 1)
        self.assertEqual(segments[0].extra_fields["agent_artifacts"], item.artifacts)

    async def test_rollback_exports_only_the_retained_branch(self):
        loop = self._make_loop()
        loop.enable_last_assistant_rollback = True
        state = self._make_state()
        item = self._make_item(RolloutStatus.COMPLETED)
        history = [{"role": "user", "content": "task"}]
        old = history + [{"role": "assistant", "content": "bad"}]
        fixed = history + [{"role": "user", "content": "correction"}, {"role": "assistant", "content": "fixed"}]
        item.artifacts["messages"] = [{"messages": messages, "tools": []} for messages in [old, fixed]]
        original = copy.deepcopy(item.artifacts)
        store = self._trace_store(segment_count=1)
        with patch.object(sandbox_impl, "get_store", return_value=store):
            result = await loop._build_rollout_states(state, item)
        store.export_training_trace.remote.assert_awaited_once_with(
            str(state.session_id),
            messages=fixed,
            tools=[],
            expected_request_ids=None,
            require_routed_experts=False,
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].labels, [-100, 10, 20])
        self.assertEqual(result[0].logprobs, [0.0, -0.1, -0.2])
        self.assertEqual(result[0].reward, {"score": 1.0})
        self.assertEqual(result[0].session_id, state.session_id)
        self.assertEqual(result[0].extra_fields["agent_trace_selection"]["retained_segment_indices"], [1])
        self.assertEqual(result[0].extra_fields["agent_artifacts"], original)
        self.assertEqual(item.artifacts, original)

    async def test_failed_train_session_keeps_artifacts(self):
        loop = self._make_loop()
        state = self._make_state()
        item = self._make_item(RolloutStatus.FAILED)

        segments = await loop._build_rollout_states(state, item)

        self.assertEqual(segments, [state])
        self.assertEqual(state.status, Status.FAILED)
        self.assertEqual(state.extra_fields["agent_artifacts"], item.artifacts)

    async def test_eval_session_keeps_artifacts(self):
        loop = self._make_loop(mode="eval")
        state = self._make_state()
        item = self._make_item(RolloutStatus.COMPLETED)

        segments = await loop._build_rollout_states(state, item)

        self.assertEqual(segments, [state])
        self.assertEqual(state.extra_fields["agent_artifacts"], item.artifacts)
        self.assertEqual(state.extra_fields["agent_messages"][-1]["content"], "segment-1")


class TestTrajectoryLogging(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.output_dir = Path(self.temp_dir.name)
        self.trainer = BaseRLTrainer.__new__(BaseRLTrainer)
        self.trainer.logger = MagicMock()

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    @staticmethod
    def _make_rollout(
        *,
        rollout_id: int,
        session_id: int | None,
        reward: float,
        artifacts: dict | None,
        segment_index: int | None = None,
        segment_count: int | None = None,
        status: Status = Status.COMPLETED,
    ) -> RolloutState:
        messages = [{"role": "assistant", "content": f"segment-{segment_index}"}]
        tools = [{"type": "function", "function": {"name": "shell"}}]
        extra_fields = {
            "agent_name": "test-agent",
            "agent_status": "completed",
            "agent_tool_calls": 1,
            "agent_messages": messages,
            "agent_tools": tools,
        }
        if artifacts is not None:
            extra_fields["agent_artifacts"] = artifacts
        if segment_index is not None:
            extra_fields["agent_trace_segment_index"] = segment_index
        if segment_count is not None:
            extra_fields["agent_trace_segment_count"] = segment_count
        return RolloutState(
            group_id=3,
            rollout_id=rollout_id,
            session_id=session_id,
            message=[{"role": "user", "content": "test"}],
            num_tokens=1,
            response=f"response-{segment_index}",
            response_ids=[10, 11],
            reward={"score": reward},
            status=status,
            extra_fields=extra_fields,
        )

    def test_train_artifacts_are_written_once_per_session(self):
        artifacts = {
            "messages": [
                {"messages": [{"role": "assistant", "content": "segment-0"}], "tools": []},
                {"messages": [{"role": "assistant", "content": "segment-1"}], "tools": []},
            ],
            "response_message": {"role": "assistant", "content": "done"},
            "large_blob": "x" * 1024,
        }
        data_groups = [
            [
                self._make_rollout(
                    rollout_id=7,
                    session_id=12345678901234567890,
                    reward=1.0,
                    artifacts=artifacts,
                    segment_index=0,
                    segment_count=2,
                ),
                self._make_rollout(
                    rollout_id=7,
                    session_id=12345678901234567890,
                    reward=1.0,
                    artifacts=None,
                    segment_index=1,
                    segment_count=2,
                ),
            ]
        ]
        trajectory_path = self.output_dir / "train_rollout_1.jsonl"

        self.trainer._save_trajectories(data_groups, trajectory_path)

        objects = self._load_jsonl(trajectory_path)
        summary, rows = objects[0], objects[1:]
        self.assertNotIn("trajectory_format_version", summary)
        self.assertNotIn("session_artifacts_file", summary)
        self.assertEqual(summary["total_len"], 2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["agent"]["artifacts"], artifacts)
        self.assertIsNone(rows[1]["agent"]["artifacts"])
        self.assertEqual(trajectory_path.read_text(encoding="utf-8").count('"large_blob"'), 1)
        self.assertEqual([row["agent"]["segment_index"] for row in rows], [0, 1])
        self.assertEqual([row["agent"]["tool_calls"] for row in rows], [1, 1])
        self.assertTrue(all(row["agent"]["segment_count"] == 2 for row in rows))
        self.assertTrue(all(row["agent"]["session_id"] == "12345678901234567890" for row in rows))
        self.assertEqual(rows[0]["agent"]["messages"][0]["content"], "segment-0")
        self.assertEqual(rows[1]["agent"]["messages"][0]["content"], "segment-1")
        self.assertEqual([path.name for path in self.output_dir.glob("*.jsonl")], ["train_rollout_1.jsonl"])

    def test_eval_keeps_artifacts_in_the_trajectory_file(self):
        first_artifacts = {"large_blob": "first"}
        second_artifacts = {"large_blob": "second"}
        data_groups = [
            [self._make_rollout(rollout_id=10, session_id=None, reward=0.0, artifacts=first_artifacts)],
            [self._make_rollout(rollout_id=11, session_id=222, reward=1.0, artifacts=second_artifacts)],
        ]
        trajectory_path = self.output_dir / "eval_rollout_1.jsonl"

        self.trainer._save_eval_trajectories(data_groups, trajectory_path)

        summary, *rows = self._load_jsonl(trajectory_path)
        self.assertEqual(summary["total_len"], 2)
        self.assertEqual(summary["reward_mean"], 0.5)
        self.assertEqual([row["agent"]["session_id"] for row in rows], [None, "222"])
        self.assertEqual(
            [row["agent"]["artifacts"] for row in rows],
            [first_artifacts, second_artifacts],
        )
        self.assertEqual([path.name for path in self.output_dir.glob("*.jsonl")], ["eval_rollout_1.jsonl"])

    def test_train_and_eval_use_train_meta_with_legacy_fallback(self):
        state = self._make_rollout(
            rollout_id=30,
            session_id=123,
            reward=1.0,
            artifacts=None,
            segment_index=1,
            segment_count=2,
        )
        state.prompt_ids = [98, 99, 100]
        state.response_model_steps = [1, 1]
        state.set_training_fields(
            input_ids=[98, 99, 100, 10, 11],
            labels=[-100, -100, -100, 10, 11],
            logprobs=None,
        )
        self.assertEqual(state.train_meta.prompt_length, 3)
        self.assertEqual(state.num_tokens, 4)

        train_path = self.output_dir / "train_rollout_1.jsonl"
        eval_path = self.output_dir / "eval_rollout_1.jsonl"
        self.trainer._save_trajectories([[state]], train_path)
        self.trainer._save_eval_trajectories([[state]], eval_path)
        for path in (train_path, eval_path):
            _, row = self._load_jsonl(path)
            self.assertEqual(row["prompt_len"], 3)
            self.assertEqual(row["response_len"], 2)
            self.assertEqual(row["agent"]["segment_index"], 1)

        legacy = self._make_rollout(
            rollout_id=31,
            session_id=123,
            reward=1.0,
            artifacts=None,
            segment_index=2,
            segment_count=3,
        )
        self.assertIsNone(legacy.train_meta)
        legacy_train_path = self.output_dir / "train_rollout_2.jsonl"
        legacy_eval_path = self.output_dir / "eval_rollout_2.jsonl"
        self.trainer._save_trajectories([[legacy]], legacy_train_path)
        self.trainer._save_eval_trajectories([[legacy]], legacy_eval_path)
        for path in (legacy_train_path, legacy_eval_path):
            _, row = self._load_jsonl(path)
            self.assertEqual(row["prompt_len"], 1)
            self.assertEqual(row["response_len"], 2)
            self.assertEqual(row["agent"]["segment_index"], 2)

    def test_non_agent_rollout_keeps_null_agent_metadata(self):
        data = RolloutState(
            group_id=3,
            rollout_id=20,
            message=[{"role": "user", "content": "test"}],
            num_tokens=1,
            response="response",
            response_ids=[10, 11],
            reward={"score": 1.0},
            status=Status.COMPLETED,
            extra_fields={},
        )
        trajectory_path = self.output_dir / "train_rollout_1.jsonl"

        self.trainer._save_trajectories([[data]], trajectory_path)

        _, row = self._load_jsonl(trajectory_path)
        self.assertIsNone(row["agent"]["session_id"])
        self.assertIsNone(row["agent"]["segment_index"])
        self.assertIsNone(row["agent"]["segment_count"])
        self.assertIsNone(row["agent"]["artifacts"])
        self.assertIsNone(row["agent"]["terminal"])

    def test_train_summary_session_reward_total_len_and_agent_terminal(self):
        def _state(rollout_id: int, session_id: int | None, score: float | None, terminal: str | None) -> RolloutState:
            return RolloutState(
                group_id=1,
                rollout_id=rollout_id,
                session_id=session_id,
                message=[{"role": "user", "content": "task"}],
                num_tokens=1,
                response="resp",
                response_ids=[10, 11],
                reward={"score": score} if score is not None else None,
                status=Status.COMPLETED,
                extra_fields={"agent_terminal": terminal} if terminal is not None else {},
            )

        data_groups = [
            [_state(1, 1001, 1.0, "Complete"), _state(1, 1001, 1.0, "Complete"), _state(2, 1002, 0.0, "MaxTurns")],
            [_state(3, None, None, None)],
        ]
        train_path = self.output_dir / "train_rollout_mixed.jsonl"
        self.trainer._save_trajectories(data_groups, train_path)

        summary, *rows = self._load_jsonl(train_path)
        self.assertEqual(summary["total_len"], 4)
        self.assertAlmostEqual(summary["reward_mean"], 2.0 / 3.0, places=6)
        self.assertAlmostEqual(summary["reward_std"], math.sqrt(2.0 / 9.0), places=6)
        self.assertAlmostEqual(summary["session_reward_mean"], 0.5, places=6)
        self.assertEqual([row["agent"]["terminal"] for row in rows], ["Complete", "Complete", "MaxTurns", None])

        opd_path = self.output_dir / "train_rollout_opd.jsonl"
        self.trainer._save_trajectories([[_state(4, None, None, None)]], opd_path)
        opd_raw = opd_path.read_text(encoding="utf-8").splitlines()[0]
        self.assertNotIn("NaN", opd_raw)
        opd_summary = json.loads(opd_raw)
        self.assertEqual(opd_summary["total_len"], 1)
        self.assertEqual(opd_summary["reward_std"], 0.0)
        self.assertEqual(opd_summary["response_len_std"], 0.0)
        self.assertEqual(opd_summary["session_reward_mean"], 0.0)

        eval_path = self.output_dir / "eval_rollout_terminal.jsonl"
        self.trainer._save_eval_trajectories([[_state(5, 2001, 1.0, "Complete")]], eval_path)
        _, eval_row = self._load_jsonl(eval_path)
        self.assertEqual(eval_row["agent"]["terminal"], "Complete")

    def test_invalid_train_group_is_filtered_before_saving(self):
        # 行为：非法组在进入轨迹保存前由 _prepare_train_batch 过滤——
        # 它原地裁剪 train_batch，落盘层不再重复检查（防御职责上移一层）。
        bad = self._make_rollout(
            rollout_id=20,
            session_id=123,
            reward=1.0,
            artifacts={"large_blob": "discarded"},
            status=Status.FAILED,
        )
        good = self._make_rollout(
            rollout_id=21,
            session_id=124,
            reward=2.0,
            artifacts=None,
            status=Status.COMPLETED,
        )
        # COMPLETED 样本还需通过结构校验与 train meta 校验（正常由 agent_loop
        # canonicalize_train_fields 调用 set_training_fields 发布）才会被保留。
        good.input_ids = [1, 2, 3]
        good.labels = [-100, 2, 3]
        good.response_model_steps = [0, 0]  # 与 response_ids 等长（版本数校验）
        good.set_training_fields(input_ids=good.input_ids, labels=good.labels, logprobs=None)
        batch = [[bad], [good]]

        dropped_groups, dropped_samples = asyncio.run(self.trainer._prepare_train_batch(batch, train_step=1))

        self.assertEqual(dropped_groups, 1)
        self.assertEqual(dropped_samples, 1)
        self.assertEqual(len(batch), 1)
        self.assertEqual(batch[0][0].rollout_id, 21)


class TestAssistantTraceRollback(unittest.TestCase):
    def test_branch_selection(self):
        history = [{"role": "user", "content": "task"}]
        bad = history + [{"role": "assistant", "content": "bad", "finish_reason": "length"}]
        retry = history + [{"role": "user", "content": "correction"}]
        fixed = retry + [{"role": "assistant", "content": "fixed"}]
        final = retry + [{"role": "user", "content": "retry"}, {"role": "assistant", "content": "final"}]
        sibling = history + [{"role": "assistant", "content": "other"}]
        continued = bad + [{"role": "tool", "content": "failed"}, {"role": "assistant", "content": "next"}]

        def record(messages, tools):
            return {"messages": messages, "tools": tools, "request_ids": []}

        cases = [
            ("replaced", [record(bad, []), record(fixed, [])], [1]),
            ("repeated", [record(bad, []), record(fixed, []), record(final, [])], [2]),
            ("ordinary continuation", [record(bad, []), record(continued, [])], [0, 1]),
            ("ambiguous", [record(bad, []), record(sibling, []), record(fixed, [])], [0, 1, 2]),
            ("no later generation", [record(bad, []), record(sibling, [])], [0, 1]),
            ("different tools", [record(bad, []), record(fixed, [{"type": "function"}])], [0, 1]),
            ("earlier context changed", [record(bad, []), record(fixed[1:], [])], [0, 1]),
            ("reverse order", [record(fixed, []), record(bad, [])], [0, 1]),
        ]
        for name, segments, indices in cases:
            with self.subTest(name=name):
                original = copy.deepcopy(segments)
                kept, summary = _select_train_trace_segments(segments, enabled=True)
                self.assertEqual(kept, [segments[i] for i in indices])
                self.assertEqual(summary["retained_segment_indices"], indices)
                self.assertEqual(_select_train_trace_segments(segments)[0], original)
                self.assertEqual(segments, original)

    def test_config_opt_in_is_forwarded(self):
        self.assertFalse(AgentInSandboxLoopConfig(hf_checkpoint="unused").enable_last_assistant_rollback)
        config = AgentInSandboxLoopConfig(hf_checkpoint="unused", enable_last_assistant_rollback=True)
        with patch.object(sandbox_impl, "AgentInSandboxLoop") as constructor:
            config.build_local()
        self.assertTrue(constructor.call_args.kwargs["enable_last_assistant_rollback"])


if __name__ == "__main__":
    unittest.main()
