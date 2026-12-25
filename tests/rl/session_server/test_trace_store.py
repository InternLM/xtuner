"""RolloutTraceStore 的行为测试。

TestRolloutTraceCleanup —— session 释放与 ObjectRef 清理行为
TestRolloutTraceStore —— store actor 的 session 生命周期与引用递归释放
TestExportPartialTrainingTrace —— export_partial_training_trace 的部分导出行为
- test_exports_committed_segments_in_order:
    同一 session 的多个 TurnNode 按提交顺序拼接导出,无 MoE 时 routed_experts 为 None。
- test_divergent_session_exports_latest_chain:
    session 出现分叉(过期重放复用同一 session id)时导出最新 seq 的分支链而不是更长旧分支。
- test_overwritten_prefix_refreshes_chain_timestamp:
    重试写同一前缀形成更新 seq 的兄弟节点时,导出本次 attempt 的链而不是更旧更长的旧分支。
- test_tool_call_count_summed_on_export / ..._legacy_node_reports_unknown:
    tool_call_count 随节点写入、沿导出链求和;旧节点缺字段时返回 None。
- test_response_ids_are_contiguous_suffix_after_session_prompt:
    response_ids 从会话首个 prompt 段之后连续切出,tool-result 段保留(不按 label 过滤);
    同时返回首段 prompt_ids,满足 input_ids == prompt_ids + response_ids。
- test_empty_session_returns_empty_trace:
    不存在的 session 返回空 trace 而不是报错。
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import ray

from xtuner.v1.rl.rollout import trace_store as trace_store_module
from xtuner.v1.rl.rollout.session_forest import SessionPhase, TurnNode
from xtuner.v1.rl.rollout.trace_store import (
    RolloutTraceStore,
    _free_ray_refs,
    get_existing_store,
    release_and_discard_rollout_groups,
    release_existing_sessions,
)


def _turn(
    *,
    parent_seq: int | None = None,
    prompt_ids: tuple[int, ...] = (),
    completion_ids: tuple[int, ...] = (),
    logprobs: tuple[float, ...] | None = None,
    tool_call_count: int | None = 0,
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
        delta_messages=(),
        tools=None,
        template_args={},
        media_keys=(),
        media_data=(),
        finish_reason=finish_reason,
        tool_call_count=tool_call_count,
        shared_stop_text="",
        committed_at=0.0,
    )


class TestRolloutTraceCleanup(unittest.TestCase):
    def test_release_and_discard_detaches_only_trace_owned_refs(self):
        trace_owned_ref = object()
        rollout_owned_ref = object()
        trace_owned = SimpleNamespace(session_id="trace-owned", routed_experts=trace_owned_ref)
        rollout_owned = SimpleNamespace(session_id="rollout-owned", routed_experts=rollout_owned_ref)
        routed_experts_seen_by_discard = {}

        def record_discard(item):
            routed_experts_seen_by_discard[item.session_id] = item.routed_experts

        with (
            patch(
                "xtuner.v1.rl.rollout.trace_store.release_existing_sessions",
                new=AsyncMock(return_value={"trace-owned"}),
            ) as release_sessions,
            patch(
                "xtuner.v1.rl.rollout.trace_store.discard_rollout_state",
                side_effect=record_discard,
            ) as discard,
        ):
            asyncio.run(release_and_discard_rollout_groups([[trace_owned, rollout_owned]]))

        release_sessions.assert_awaited_once_with(["trace-owned", "rollout-owned"])
        self.assertIsNone(routed_experts_seen_by_discard["trace-owned"])
        self.assertIs(routed_experts_seen_by_discard["rollout-owned"], rollout_owned_ref)
        self.assertEqual(discard.call_count, 2)

    def test_get_existing_store_returns_none_when_ray_is_uninitialized(self):
        cached_store = object()
        with (
            patch.object(trace_store_module, "_handle_cache", cached_store),
            patch.object(trace_store_module.ray, "is_initialized", return_value=False),
        ):
            self.assertIsNone(get_existing_store())
            self.assertIsNone(trace_store_module._handle_cache)


class TestRolloutTraceStore(unittest.TestCase):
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

    def test_release_sessions_deduplicates_and_skips_missing_ids(self):
        store = RolloutTraceStore.remote()
        try:
            ray.get(store.commit_turn.remote("a", _turn(prompt_ids=(1,))))
            ray.get(store.commit_turn.remote("b", _turn(prompt_ids=(2,))))

            released = ray.get(store.release_sessions.remote(["a", "missing", "a"]))

            self.assertEqual(released, ["a"])
            self.assertEqual(ray.get(store.list_sessions.remote()), ["b"])
        finally:
            ray.kill(store)

    def test_release_existing_sessions_stably_deduplicates_before_rpc(self):
        release_remote = AsyncMock(return_value=["one"])
        store = SimpleNamespace(release_sessions=SimpleNamespace(remote=release_remote))
        with patch(
            "xtuner.v1.rl.rollout.trace_store.get_existing_store",
            return_value=store,
        ):
            released = asyncio.run(release_existing_sessions(["one", "one", "missing"]))

        self.assertEqual(released, {"one"})
        release_remote.assert_awaited_once_with(["one", "missing"])

    def test_release_existing_sessions_handles_empty_input_and_missing_store(self):
        with patch("xtuner.v1.rl.rollout.trace_store.get_existing_store") as get_store:
            self.assertEqual(asyncio.run(release_existing_sessions([])), set())
            get_store.assert_not_called()

        with patch(
            "xtuner.v1.rl.rollout.trace_store.get_existing_store",
            return_value=None,
        ):
            self.assertEqual(asyncio.run(release_existing_sessions(["missing"])), set())

    def test_free_ray_refs_recurses_into_nested_containers(self):
        object_ref = ray.put({"payload": [1, 2, 3]})
        with patch.object(ray.internal, "free") as free:
            _free_ray_refs({"outer": [({"inner": object_ref},)]})

        free.assert_called_once_with([object_ref], local_only=False)


class TestExportPartialTrainingTrace(unittest.TestCase):
    """export_partial_training_trace 对 SessionForest 的部分导出行为。"""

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

    def test_exports_committed_segments_in_order(self):
        # 行为:同一 session 的多个 TurnNode 按提交顺序拼接导出
        store = RolloutTraceStore.remote()
        try:
            ray.get(store.commit_turn.remote("s", _turn(prompt_ids=(1, 2))))
            ray.get(
                store.commit_turn.remote(
                    "s",
                    _turn(
                        parent_seq=0,
                        completion_ids=(3, 4),
                        logprobs=(0.2, 0.3),
                        tool_call_count=2,
                    ),
                )
            )

            trace = ray.get(store.export_partial_training_trace.remote("s"))

            self.assertEqual(trace["input_ids"], [1, 2, 3, 4])
            self.assertEqual(trace["labels"], [-100, -100, 3, 4])
            self.assertEqual(trace["logprobs"], [0.0, 0.0, 0.2, 0.3])
            self.assertIsNone(trace["routed_experts"])
            self.assertEqual(trace["tool_call_count"], 2)
            # 首个节点是会话 prompt 段,其余是连续响应后缀
            self.assertEqual(trace["prompt_ids"], [1, 2])
            self.assertEqual(trace["response_ids"], [3, 4])
        finally:
            ray.kill(store)

    def test_divergent_session_exports_latest_chain(self):
        # 行为:同一 session 出现分叉(过期重放复用同一 session id)时导出最新 seq 的
        # 分支链 —— 即使旧分支更长。导出链必须与最后一次尝试一致,否则训练 token
        # 与 rollout 元数据(reward/artifacts)描述的不是同一次尝试。
        store = RolloutTraceStore.remote()
        try:
            ray.get(store.commit_turn.remote("s", _turn(prompt_ids=(1, 2))))
            # 第一次尝试:长分支,先写入。
            ray.get(
                store.commit_turn.remote(
                    "s",
                    _turn(
                        parent_seq=0,
                        completion_ids=(8, 9, 10, 11),
                        logprobs=(0.4, 0.5, 0.6, 0.7),
                    ),
                )
            )
            # 第二次尝试:更短,但 seq 更新 —— 在根节点下形成兄弟分支。
            ray.get(
                store.commit_turn.remote(
                    "s",
                    _turn(parent_seq=0, completion_ids=(3, 4), logprobs=(0.2, 0.3)),
                )
            )

            trace = ray.get(store.export_partial_training_trace.remote("s"))

            # 最新链是 P + "world",而不是更长的旧分支。
            self.assertEqual(trace["input_ids"], [1, 2, 3, 4])
            self.assertEqual(trace["labels"], [-100, -100, 3, 4])
            self.assertIsNone(trace["routed_experts"])
            self.assertEqual(trace["prompt_ids"], [1, 2])
            self.assertEqual(trace["response_ids"], [3, 4])
        finally:
            ray.kill(store)

    def test_overwritten_prefix_refreshes_chain_timestamp(self):
        # 回归:重试写同一前缀形成更新 seq 的兄弟节点时必须选本次 attempt。否则“选最新链”
        # 会挑到更旧但更长的旧分支,导出上一次 attempt 的 turn,而 reward/artifacts
        # 描述的是本次 attempt。
        store = RolloutTraceStore.remote()
        try:
            ray.get(store.commit_turn.remote("s", _turn(prompt_ids=(1, 2))))
            # attempt 1:长链 P -> a1 -> a2 -> a3,先写入。
            ray.get(
                store.commit_turn.remote(
                    "s", _turn(parent_seq=0, completion_ids=(3,), logprobs=(0.1,), tool_call_count=1)
                )
            )
            ray.get(
                store.commit_turn.remote(
                    "s", _turn(parent_seq=1, completion_ids=(4,), logprobs=(0.2,), tool_call_count=1)
                )
            )
            ray.get(
                store.commit_turn.remote(
                    "s", _turn(parent_seq=2, completion_ids=(5,), logprobs=(0.3,), tool_call_count=1)
                )
            )
            # attempt 2:与上次逐字相同的前缀作为新兄弟节点提交,随后超时(只写完 a1)。
            ray.get(
                store.commit_turn.remote(
                    "s", _turn(parent_seq=0, completion_ids=(3,), logprobs=(0.1,), tool_call_count=1)
                )
            )

            trace = ray.get(store.export_partial_training_trace.remote("s"))

            # 新 seq 兄弟节点 -> a1 即“最后写入”;旧分支更长也不选。
            self.assertEqual(trace["input_ids"], [1, 2, 3])
            self.assertEqual(trace["labels"], [-100, -100, 3])
            self.assertEqual(trace["prompt_ids"], [1, 2])
            self.assertEqual(trace["response_ids"], [3])
            self.assertEqual(trace["tool_call_count"], 1)
        finally:
            ray.kill(store)

    def test_tool_call_count_summed_on_export(self):
        # 行为:节点携带 tool_call_count,导出时沿链求和;prompt 增量段不参与
        # (prompt 段全掩码,与真实链路一致)
        store = RolloutTraceStore.remote()
        try:
            ray.get(store.commit_turn.remote("s", _turn(prompt_ids=(1, 2))))
            ray.get(
                store.commit_turn.remote(
                    "s",
                    _turn(
                        parent_seq=0,
                        completion_ids=(3, 4),
                        logprobs=(0.2, 0.3),
                        tool_call_count=3,
                    ),
                )
            )

            trace = ray.get(store.export_partial_training_trace.remote("s"))

            self.assertEqual(trace["tool_call_count"], 3)
            self.assertEqual(trace["prompt_ids"], [1, 2])
            self.assertEqual(trace["response_ids"], [3, 4])
        finally:
            ray.kill(store)

    def test_tool_call_count_legacy_node_reports_unknown(self):
        # 行为:链上存在缺 tool_call_count 字段的旧 assistant 段(有生成内容)时,
        # 导出返回 None 而不是静默少计
        store = RolloutTraceStore.remote()
        try:
            ray.get(store.commit_turn.remote("s", _turn(prompt_ids=(1, 2))))
            ray.get(
                store.commit_turn.remote(
                    "s",
                    _turn(
                        parent_seq=0,
                        completion_ids=(3, 4),
                        logprobs=(0.2, 0.3),
                        tool_call_count=None,
                    ),
                )
            )

            trace = ray.get(store.export_partial_training_trace.remote("s"))

            self.assertIsNone(trace["tool_call_count"])
            self.assertEqual(trace["prompt_ids"], [1, 2])
            self.assertEqual(trace["response_ids"], [3, 4])
        finally:
            ray.kill(store)

    def test_empty_session_returns_empty_trace(self):
        # 行为:不存在的 session 返回空 trace 而不是报错,也不会创建空 session
        store = RolloutTraceStore.remote()
        try:
            trace = ray.get(store.export_partial_training_trace.remote("missing"))

            self.assertEqual(trace["input_ids"], [])
            self.assertEqual(trace["labels"], [])
            self.assertEqual(trace["prompt_ids"], [])
            self.assertEqual(trace["response_ids"], [])
            self.assertIsNone(trace["routed_experts"])
            self.assertEqual(ray.get(store.list_sessions.remote()), [])
        finally:
            ray.kill(store)

    def test_response_ids_are_contiguous_suffix_after_session_prompt(self):
        # 回归:response_ids 必须是会话初始 prompt 段之后的连续后缀,tool-result 段
        # (labels 全 -100)也要保留。按监督 label 过滤会得到带洞子序列,使下游
        # token-staleness mask 的 len(labels)-len(response_ids) offset 错位。
        store = RolloutTraceStore.remote()
        try:
            ray.get(store.commit_turn.remote("s", _turn(prompt_ids=(1, 2))))
            ray.get(
                store.commit_turn.remote(
                    "s", _turn(parent_seq=0, completion_ids=(3,), logprobs=(0.1,), tool_call_count=1)
                )
            )
            ray.get(store.commit_turn.remote("s", _turn(parent_seq=1, prompt_ids=(4, 5), finish_reason=None)))
            ray.get(
                store.commit_turn.remote(
                    "s", _turn(parent_seq=2, completion_ids=(6,), logprobs=(0.2,), tool_call_count=0)
                )
            )

            trace = ray.get(store.export_partial_training_trace.remote("s"))

            self.assertEqual(trace["input_ids"], [1, 2, 3, 4, 5, 6])
            self.assertEqual(trace["labels"], [-100, -100, 3, -100, -100, 6])
            # prompt 段 [1, 2] 被排除;tool-result 段 [4, 5] 保留在连续后缀中。
            self.assertEqual(trace["prompt_ids"], [1, 2])
            self.assertEqual(trace["response_ids"], [3, 4, 5, 6])
            self.assertEqual(trace["input_ids"], trace["prompt_ids"] + trace["response_ids"])
            self.assertEqual(trace["tool_call_count"], 1)
        finally:
            ray.kill(store)

    def test_bounded_lru_tombstone_evicts_oldest(self):
        # 行为:墓碑表超限时按 LRU 淘汰最旧项;近期访问项延长存活,被淘汰会话可重新建森林
        store = RolloutTraceStore.__ray_metadata__.modified_class(max_discarded_tombstones=2)
        store.release_sessions(["s1"], discard=True)
        store.release_sessions(["s2"], discard=True)
        self.assertIs(
            store.prepare_turn("s1", messages=[], tools=None, template_args={}, media_keys=()).rejected_phase,
            SessionPhase.ABORTED,
        )
        store.release_sessions(["s3"], discard=True)
        self.assertIsNone(
            store.prepare_turn("s2", messages=[], tools=None, template_args={}, media_keys=()).rejected_phase
        )
        self.assertIs(
            store.prepare_turn("s1", messages=[], tools=None, template_args={}, media_keys=()).rejected_phase,
            SessionPhase.ABORTED,
        )
        self.assertIs(
            store.prepare_turn("s3", messages=[], tools=None, template_args={}, media_keys=()).rejected_phase,
            SessionPhase.ABORTED,
        )

    def test_export_training_trace_rejects_legacy_string_and_none_messages(self):
        # 行为:P0-b 下线 prompt_text 兼容;传入字符串或 messages=None 均显式抛 ValueError
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        store.commit_turn("s", _turn(request_id="r0", model_step=0, prompt_ids=(1,), completion_ids=(2,)))
        with self.assertRaisesRegex(ValueError, "requires structured messages"):
            store.export_training_trace("s", "<user>hi<assistant>ok")
        with self.assertRaisesRegex(ValueError, "requires structured messages"):
            store.export_training_trace("s", messages=None)

    def test_finalize_empty_session_blocks_late_writes_and_keeps_discarded_aborted(self):
        # 行为:0 节点空会话 finalize_session 后落 FINALIZED 空壳，阻断迟到读写防复活为 ACTIVE；
        # 已 discard 的会话再调用 finalize_session 保持 ABORTED 不被复活为 FINALIZED。
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        store.finalize_session("empty-s")
        match = store.prepare_turn("empty-s", messages=[], tools=None, template_args={}, media_keys=())
        self.assertIs(match.rejected_phase, SessionPhase.FINALIZED)
        self.assertIsNone(store.commit_turn("empty-s", _turn(request_id="late-0")))

        store.release_sessions(["aborted-s"], discard=True)
        store.finalize_session("aborted-s")
        aborted_match = store.prepare_turn("aborted-s", messages=[], tools=None, template_args={}, media_keys=())
        self.assertIs(aborted_match.rejected_phase, SessionPhase.ABORTED)
        self.assertIsNone(store.commit_turn("aborted-s", _turn(request_id="late-aborted")))

    def test_prepare_turn_multimodal_template_rendered_ignores_unrelated_failed_child(self):
        # 行为:RolloutTraceStore.prepare_turn 多模态 template_rendered 检查只沿匹配祖先链聚合，
        # 不受挂在父节点下的无关失败子节点干扰。
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        root = store.commit_turn(
            "mm-s",
            TurnNode.build_unsequenced(
                request_id="r0",
                parent_seq=None,
                model_step=0,
                prompt_delta_ids=(1,),
                completion_ids=(2,),
                completion_logprobs=(-0.1,),
                expert_ref="ref-0",
                expert_layout=(1, 1, "<i4"),
                routed_experts_shared=True,
                delta_messages=({"role": "user", "content": "u0"}, {"role": "assistant", "content": "a0"}),
                tools=None,
                template_args={},
                media_keys=(),
                media_data=(),
                finish_reason="stop",
                tool_call_count=0,
                shared_stop_text="",
                committed_at=1.0,
                multimodal_prefix_eligible=True,
                template_rendered=True,
            ),
        )
        store.commit_turn(
            "mm-s",
            TurnNode.build_unsequenced(
                request_id="r-bad-child",
                parent_seq=root,
                model_step=0,
                prompt_delta_ids=(3,),
                completion_ids=(4,),
                completion_logprobs=(-0.2,),
                expert_ref="ref-bad",
                expert_layout=(1, 1, "<i4"),
                routed_experts_shared=True,
                delta_messages=({"role": "user", "content": "other"}, {"role": "assistant", "content": "bad"}),
                tools=None,
                template_args={},
                media_keys=(),
                media_data=(),
                finish_reason="stop",
                tool_call_count=0,
                shared_stop_text="",
                committed_at=2.0,
                multimodal_prefix_eligible=True,
                template_rendered=False,
            ),
        )
        match = store.prepare_turn(
            "mm-s",
            messages=[
                {"role": "user", "content": "u0"},
                {"role": "assistant", "content": "a0"},
                {"role": "user", "content": "good-next"},
            ],
            tools=None,
            template_args={},
            media_keys=(),
            require_multimodal_eligible=True,
        )
        self.assertEqual(match.parent_seq, root)
        self.assertTrue(match.routed)
