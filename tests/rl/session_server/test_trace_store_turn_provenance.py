"""Cross-weight-update rollout trace export 与共享引用所有权测试。

Good Tests:
- 使用真实 RolloutTraceStore actor、真实 SessionForest 和真实 Ray ObjectRef 验证导出契约。
- 通过 export_training_trace 的返回值和释放后的 ray.get 可读性验证行为。

Bad Tests:
- 不直接比较森林内部节点。
- 不断言单个集合 helper 的实现。
"""

import unittest
from unittest.mock import patch

import ray

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.rollout.session_forest import TurnNode
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore


MESSAGES_MAIN = [
    {"role": "user", "content": "task-0"},
    {"role": "assistant", "content": "reply-0"},
    {"role": "user", "content": "task-1"},
    {"role": "assistant", "content": "reply-1"},
]


def _turn_node(
    *,
    parent_seq: int | None = None,
    prompt_ids: tuple[int, ...] = (),
    completion_ids: tuple[int, ...] = (),
    logprobs: tuple[float, ...] | None = None,
    messages: tuple[dict, ...] = (),
    request_id: str | None = None,
    model_step: int | None = None,
    expert_ref=None,
    shared: bool = False,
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
        expert_ref=expert_ref,
        expert_layout=None,
        routed_experts_shared=shared,
        delta_messages=messages,
        tools=None,
        template_args={},
        media_keys=(),
        media_data=(),
        finish_reason=finish_reason,
        tool_call_count=0,
        shared_stop_text="",
        committed_at=0.0,
    )


class TestTurnProvenanceExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.started_ray = False
        try:
            if not ray.is_initialized():
                ray.init(address="local", num_cpus=1, include_dashboard=False, ignore_reinit_error=True)
                cls.started_ray = True
        except Exception as exc:
            raise unittest.SkipTest(f"Ray init failed for trace-store tests: {exc}") from exc

    @classmethod
    def tearDownClass(cls):
        if cls.started_ray and ray.is_initialized():
            ray.shutdown()

    def _build_session(self, store, session_id: str, *, expert=None) -> list[dict]:
        ray.get(
            store.commit_turn.remote(
                session_id,
                _turn_node(
                    prompt_ids=(1, 2),
                    completion_ids=(3, 4),
                    logprobs=(-0.1, -0.2),
                    messages=tuple(MESSAGES_MAIN[:2]),
                    request_id="r0",
                    model_step=0,
                    expert_ref=expert,
                    shared=True,
                ),
            )
        )
        ray.get(
            store.commit_turn.remote(
                session_id,
                _turn_node(
                    parent_seq=0,
                    completion_ids=(5, 6, 7),
                    logprobs=(-0.3, -0.4, -0.5),
                    messages=tuple(MESSAGES_MAIN[2:]),
                    request_id="r1",
                    model_step=1,
                    expert_ref=expert,
                    shared=True,
                ),
            )
        )
        ray.get(
            store.commit_turn.remote(
                session_id,
                _turn_node(
                    prompt_ids=(1, 2),
                    completion_ids=(8,),
                    logprobs=(-0.6,),
                    messages=(
                        {"role": "user", "content": "task-x"},
                        {"role": "assistant", "content": "reply-x"},
                    ),
                    request_id="rx",
                    model_step=2,
                    expert_ref=expert,
                    shared=True,
                ),
            )
        )
        return list(MESSAGES_MAIN)

    def test_strict_export_returns_prompt_and_full_suffix_versions(self):
        store = RolloutTraceStore.remote()
        try:
            messages = self._build_session(store, "s0", expert=ray.put([0]))
            trace = ray.get(
                store.export_training_trace.remote(
                    "s0", messages, expected_request_ids=["r0", "r1"], require_routed_experts=True
                )
            )
        finally:
            ray.kill(store)

        self.assertEqual(trace["input_ids"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(trace["labels"], [-100, -100, 3, 4, 5, 6, 7])
        self.assertEqual(trace["prompt_ids"], [1, 2])
        self.assertEqual(trace["response_ids"], [3, 4, 5, 6, 7])
        self.assertEqual(trace["response_model_steps"], [0, 0, 1, 1, 1])
        self.assertEqual(trace["request_ids"], ["r0", "r1"])
        self.assertTrue(trace["routed_experts_shared"])

    def test_transcript_ids_may_name_another_committed_branch(self):
        store = RolloutTraceStore.remote()
        try:
            messages = self._build_session(store, "s0")
            trace = ray.get(
                store.export_training_trace.remote("s0", messages, expected_request_ids=["r0", "rx", "r1"])
            )
        finally:
            ray.kill(store)
        self.assertEqual(trace["request_ids"], ["r0", "r1"])

    def test_uncommitted_or_mismatched_transcript_ids_are_rejected(self):
        store = RolloutTraceStore.remote()
        try:
            messages = self._build_session(store, "s0")
            for expected_ids in (["r1"], ["r0"], ["r0", "r2"]):
                with self.subTest(expected_ids=expected_ids):
                    with self.assertRaisesRegex(ValueError, "do not match this trace path|uncommitted"):
                        ray.get(
                            store.export_training_trace.remote("s0", messages, expected_request_ids=expected_ids)
                        )
            # The path is valid but the transcript also references an id that was never committed.
            with self.assertRaisesRegex(ValueError, "uncommitted requests"):
                ray.get(
                    store.export_training_trace.remote("s0", messages, expected_request_ids=["r0", "missing", "r1"])
                )
        finally:
            ray.kill(store)

    def test_missing_token_versions_are_rejected_and_head_prompt_is_never_supervised(self):
        store = RolloutTraceStore.remote()
        try:
            ray.get(
                store.commit_turn.remote(
                    "no-version",
                    _turn_node(
                        prompt_ids=(1,),
                        messages=(MESSAGES_MAIN[0], {"role": "assistant", "content": "empty"}),
                        request_id="r0",
                        model_step=0,
                    ),
                )
            )
            ray.get(
                store.commit_turn.remote(
                    "no-version",
                    _turn_node(
                        parent_seq=0,
                        completion_ids=(2,),
                        logprobs=(-0.1,),
                        messages=(MESSAGES_MAIN[2], {"role": "assistant", "content": "reply-1"}),
                        request_id="r1",
                        model_step=None,
                    ),
                )
            )
            messages = [
                MESSAGES_MAIN[0],
                {"role": "assistant", "content": "empty"},
                MESSAGES_MAIN[2],
                {"role": "assistant", "content": "reply-1"},
            ]
            with self.assertRaisesRegex(ValueError, "missing token versions"):
                ray.get(store.export_training_trace.remote("no-version", messages, expected_request_ids=["r0", "r1"]))

            # 首节点 prompt 增量恒为 -100；其 completion 才是监督响应，结构上不可能出现“非 prompt-only 头”。
            ray.get(
                store.commit_turn.remote(
                    "head",
                    _turn_node(
                        prompt_ids=(1,),
                        completion_ids=(2,),
                        logprobs=(-0.1,),
                        messages=(MESSAGES_MAIN[0], {"role": "assistant", "content": "reply"}),
                        request_id="r0",
                        model_step=0,
                    ),
                )
            )
            trace = ray.get(
                store.export_training_trace.remote(
                    "head",
                    [MESSAGES_MAIN[0], {"role": "assistant", "content": "reply"}],
                    expected_request_ids=["r0"],
                )
            )
            self.assertEqual(trace["prompt_ids"], [1])
            self.assertEqual(trace["labels"], [-100, 2])
        finally:
            ray.kill(store)

    def test_independent_requests_coexist_as_siblings_and_duplicate_request_id_is_rejected(self):
        store = RolloutTraceStore.remote()
        try:
            def node(request_id: str, tokens: tuple[int, ...], step: int) -> TurnNode:
                return TurnNode.build_unsequenced(
                    request_id=request_id,
                    parent_seq=None,
                    model_step=step,
                    prompt_delta_ids=(1,),
                    completion_ids=tokens,
                    completion_logprobs=tuple([-0.25] * len(tokens)),
                    expert_ref=None,
                    expert_layout=None,
                    routed_experts_shared=True,
                    delta_messages=(
                        {"role": "user", "content": "task"},
                        {"role": "assistant", "content": "same"},
                    ),
                    tools=None,
                    template_args={},
                    media_keys=(),
                    media_data=(),
                    finish_reason="stop",
                    tool_call_count=0,
                    shared_stop_text="",
                    committed_at=0.0,
                )

            first_seq = ray.get(store.commit_turn.remote("s0", node("r0", (11,), 0)))
            second_seq = ray.get(store.commit_turn.remote("s0", node("r1", (21,), 1)))
            self.assertEqual((first_seq, second_seq), (0, 1))
            traces = ray.get(store.export_session.remote("s0", ["r0", "r1"]))
            self.assertEqual([trace["request_ids"] for trace in traces], [["r0"], ["r1"]])
            self.assertEqual([trace["response_ids"] for trace in traces], [[11], [21]])
            with self.assertRaisesRegex(ValueError, "Duplicate request_id"):
                ray.get(store.commit_turn.remote("s0", node("r0", (31,), 2)))
            self.assertEqual(len(ray.get(store.export_session.remote("s0", ["r0", "r1"]))), 2)
        finally:
            ray.kill(store)

    def test_legacy_export_keeps_its_contract(self):
        store = RolloutTraceStore.remote()
        try:
            ray.get(
                store.commit_turn.remote(
                    "s0",
                    _turn_node(
                        prompt_ids=(1, 2),
                        messages=(
                            {"role": "user", "content": "task"},
                            {"role": "assistant", "content": ""},
                        ),
                    ),
                )
            )
            trace = ray.get(
                store.export_training_trace.remote(
                    "s0",
                    [{"role": "user", "content": "task"}, {"role": "assistant", "content": ""}],
                )
            )
        finally:
            ray.kill(store)
        self.assertEqual(trace["input_ids"], [1, 2])
        self.assertEqual(trace["prompt_ids"], [1, 2])
        self.assertEqual(trace["response_ids"], [])
        self.assertEqual(trace["tool_call_count"], 0)
        self.assertFalse(trace["routed_experts_shared"])


class TestSharedRoutedExpertOwnership(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.started_ray = False
        try:
            if not ray.is_initialized():
                ray.init(address="local", num_cpus=1, include_dashboard=False, ignore_reinit_error=True)
                cls.started_ray = True
        except Exception as exc:
            raise unittest.SkipTest(f"Ray init failed for shared-ref tests: {exc}") from exc

    @classmethod
    def tearDownClass(cls):
        if cls.started_ray and ray.is_initialized():
            ray.shutdown()

    def test_releasing_a_shared_trace_keeps_expert_refs_readable(self):
        store = RolloutTraceStore.remote()
        ref = ray.put({"experts": [1, 2]})
        try:
            ray.get(
                store.commit_turn.remote(
                    "s0",
                    _turn_node(prompt_ids=(1,), request_id="r0", expert_ref=ref, shared=True),
                )
            )
            with patch.object(ray.internal, "free") as free:
                released = ray.get(store.release_sessions.remote(["s0"]))
            free.assert_not_called()
            self.assertEqual(released, ["s0"])
            self.assertEqual(ray.get(ref), {"experts": [1, 2]})
        finally:
            ray.kill(store)

    def test_release_sessions_detaches_without_freeing_refs(self):
        store = RolloutTraceStore.remote()
        ref = ray.put({"experts": [3]})
        try:
            ray.get(
                store.commit_turn.remote(
                    "s0",
                    _turn_node(prompt_ids=(1,), request_id="r0", expert_ref=ref, shared=False),
                )
            )
            with patch.object(ray.internal, "free") as free:
                released = ray.get(store.release_sessions.remote(["s0"], discard=True))
            free.assert_not_called()
            self.assertEqual(released, ["s0"])
            self.assertEqual(ray.get(ref), {"experts": [3]})
        finally:
            ray.kill(store)

    def test_shared_rollout_state_cleanup_detaches_without_freeing(self):
        from xtuner.v1.data_proto.rl_data import free_rollout_state_refs
        from xtuner.v1.rl.utils import ray_utils

        expert_ref = ray.put("expert")
        pixel_ref = ray.put("pixel")
        state = RolloutState(
            message=[],
            routed_experts=[expert_ref],
            routed_experts_shared=True,
            mm_info={"pixel_values": pixel_ref},
        )
        freed = []
        original = ray_utils.free_object_refs
        ray_utils.free_object_refs = freed.append
        try:
            free_rollout_state_refs(state)
        finally:
            ray_utils.free_object_refs = original

        self.assertIsNone(state.routed_experts)
        self.assertFalse(state.routed_experts_shared)
        self.assertEqual(freed, [[pixel_ref]])
        self.assertEqual(ray.get(expert_ref), "expert")

    def test_reset_response_frees_only_owned_experts(self):
        from xtuner.v1.rl.utils import ray_utils

        expert_ref = ray.put("expert")
        state = RolloutState(
            message=[],
            routed_experts=expert_ref,
            routed_experts_shared=True,
            response_ids=[1],
            status=Status.COMPLETED,
        )
        freed = []
        original = ray_utils.free_object_refs
        ray_utils.free_object_refs = freed.append
        try:
            state.reset_response()
        finally:
            ray_utils.free_object_refs = original

        self.assertEqual(freed, [])
        self.assertIsNone(state.routed_experts)
        self.assertFalse(state.routed_experts_shared)


if __name__ == "__main__":
    unittest.main()
