"""Localhost trace export and terminal route ownership.

Use the real trace store to validate cross-weight-update provenance and token
versions; the optional lagent Agent itself is outside this loop/store boundary.
"""

import asyncio
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.rollout.session_forest import TurnNode
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore


# These tests exercise the loop/store boundary without running a lagent Agent.
with patch.dict(
    sys.modules,
    {
        "lagent": MagicMock(),
        "lagent.utils": MagicMock(),
        "lagent.utils.rate_limiter": MagicMock(),
    },
):
    from xtuner.v1.rl.agent_loop.localhost_agent_loop import agent_in_localhost_loop as loop_impl
    from xtuner.v1.rl.agent_loop.localhost_agent_loop.agent_in_localhost_loop import AgentInLocalhostLoop
    from xtuner.v1.rl.agent_loop.sandbox_agent_loop.schemas import AgentRolloutItem, RolloutStatus


def _make_loop() -> AgentInLocalhostLoop:
    loop = AgentInLocalhostLoop.__new__(AgentInLocalhostLoop)
    loop.mode = "train"
    loop.tokenizer = MagicMock()
    loop.tokenizer.apply_chat_template.return_value = "rendered prompt\n"
    return loop


def _make_item() -> AgentRolloutItem:
    return AgentRolloutItem(
        id="item-1",
        data_source="test",
        instruction="task.md",
        status=RolloutStatus.COMPLETED,
        reward=1.0,
        artifacts={
            "messages": [
                {
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "answer"},
                    ],
                    "tools": [],
                }
            ],
            "response_message": {"content": "answer", "finish_reason": "stop"},
        },
    )


def _fake_store(trace: dict) -> SimpleNamespace:
    return SimpleNamespace(export_training_trace=SimpleNamespace(remote=AsyncMock(return_value=trace)))


class TestLocalhostTraceFields(unittest.IsolatedAsyncioTestCase):
    """_fill_rollout_state 使用 store 导出的训练字段。"""

    async def test_response_ids_come_from_store_not_dataset_prompt(self):
        # 行为:prompt_ids/response_ids 都取 store 导出结果,不按 dataset prompt_ids 切片
        loop = _make_loop()
        state = RolloutState(
            message=[{"role": "user", "content": "hi"}],
            prompt_ids=[99],  # 与 trace 的 [1, 2, 3] 不一致,会被 trace 首段覆盖
            session_id=123,
        )
        trace = {
            "input_ids": [1, 2, 3],
            "labels": [-100, 5, 6],
            "logprobs": [0.0, 0.1, 0.2],
            "routed_experts": None,
            "routed_experts_shared": False,
            "prompt_ids": [1],
            "response_ids": [2, 3],
        }

        with patch.object(loop_impl, "get_store", return_value=_fake_store(trace)) as get_store:
            await loop._fill_rollout_state(state, _make_item())

        get_store.assert_called_once_with()
        self.assertEqual(state.status, Status.COMPLETED)
        self.assertEqual(state.finish_reason, "stop")
        self.assertEqual(state.input_ids, [1, 2, 3])
        self.assertEqual(state.labels, [-100, 5, 6])
        self.assertEqual(state.prompt_ids, [1])
        self.assertEqual(state.response_ids, [2, 3])
        self.assertEqual(state.input_ids, state.prompt_ids + state.response_ids)
        self.assertEqual(state.logprobs, [0.0, 0.1, 0.2])
        self.assertIsNone(state.routed_experts)
        self.assertEqual(state.response, "answer")

    async def test_cross_weight_update_trace_preserves_versions_and_validates_provenance(self):
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        messages = ({"role": "user", "content": "hi"}, {"role": "assistant", "content": "answer"})

        def node(*, parent_seq, prompt_ids, completion_ids, request_id, model_step):
            return TurnNode.build_unsequenced(
                request_id=request_id,
                parent_seq=parent_seq,
                model_step=model_step,
                prompt_delta_ids=tuple(prompt_ids),
                completion_ids=tuple(completion_ids),
                completion_logprobs=(-0.25,) * len(completion_ids),
                expert_ref=None,
                expert_layout=None,
                routed_experts_shared=True,
                delta_messages=messages if parent_seq is None else (),
                tools=[],
                template_args={},
                media_keys=(),
                media_data=(),
                finish_reason="stop",
                tool_call_count=0,
                shared_stop_text="",
                committed_at=0.0,
            )

        root = store.commit_turn(
            "123", node(parent_seq=None, prompt_ids=[1], completion_ids=[2], request_id="r0", model_step=0)
        )
        store.commit_turn(
            "123",
            node(parent_seq=root, prompt_ids=[3], completion_ids=[4], request_id="r1", model_step=1),
        )

        async def export(*args, **kwargs):
            return store.export_training_trace(*args, **kwargs)

        loop = _make_loop()
        loop.require_turn_provenance = True
        item = _make_item()
        trace_store = SimpleNamespace(export_training_trace=SimpleNamespace(remote=export))
        with patch.object(loop_impl, "get_store", return_value=trace_store):
            for request_ids, require_experts, error in (
                (None, False, "request IDs"),
                (["r0", "missing", "r1"], False, "uncommitted requests"),
                (["r0", "r1"], True, "requires routed experts"),
                (["r0", "r1"], False, None),
            ):
                with self.subTest(request_ids=request_ids, require_experts=require_experts):
                    loop.require_routed_experts = require_experts
                    if request_ids is None:
                        item.artifacts["messages"][-1].pop("request_ids", None)
                    else:
                        item.artifacts["messages"][-1]["request_ids"] = request_ids
                    state = RolloutState(session_id=123, message=[])
                    if error is not None:
                        with self.assertRaisesRegex(ValueError, error):
                            await loop._fill_rollout_state(state, item)
                        continue
                    await loop._fill_rollout_state(state, item)
                    self.assertEqual(state.input_ids, [1, 2, 3, 4])
                    self.assertEqual(state.labels, [-100, 2, -100, 4])
                    self.assertEqual(state.prompt_ids, [1])
                    self.assertEqual(state.response_ids, [2, 3, 4])
                    self.assertEqual(state.response_model_steps, [0, 1, 1])
                    self.assertEqual(state.extra_fields["request_ids"], ["r0", "r1"])
                    self.assertIsNone(state.routed_experts)

    async def test_terminal_sample_retires_route_on_success_failure_and_cancellation(self):
        for outcome in (None, ValueError("runner failed"), asyncio.CancelledError()):
            with self.subTest(outcome=outcome):
                loop = _make_loop()
                loop.sample_timeout_s = None
                loop.logger = MagicMock()
                loop.retire_route_on_completion = True
                retire = AsyncMock()
                loop.rollout_ctl = SimpleNamespace(retire_route_sessions=SimpleNamespace(remote=retire))
                state = RolloutState(session_id=123, message=[], status=Status.COMPLETED)
                loop._generate_sample_impl = AsyncMock(return_value=state, side_effect=outcome)
                if isinstance(outcome, asyncio.CancelledError):
                    with self.assertRaises(asyncio.CancelledError):
                        await loop.generate_sample(state)
                else:
                    result = await loop.generate_sample(state)
                    self.assertIs(result, state)
                    self.assertEqual(result.status, Status.FAILED if outcome is not None else Status.COMPLETED)
                retire.assert_awaited_once_with(["123"])

    def test_retire_route_on_completion_requires_rollout_ctl(self):
        with self.assertRaisesRegex(ValueError, "retire_route_on_completion=True requires rollout_ctl"):
            loop_impl.AgentInLocalhostLoop(
                rollout_ctl=None,
                hf_checkpoint="dummy-hf",
                retire_route_on_completion=True,
            )

    async def test_require_turn_provenance_rejects_none_request_ids(self):
        loop = _make_loop()
        loop.require_turn_provenance = True
        state = RolloutState(session_id=123, message=[])
        item = _make_item()
        item.artifacts["messages"][-1]["request_ids"] = None
        with self.assertRaisesRegex(ValueError, "request_ids"):
            await loop._fill_rollout_state(state, item)


if __name__ == "__main__":
    unittest.main()
