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
import json
import os
import subprocess
import sys
import unittest
import uuid
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import ray

from xtuner.v1.rl.rollout import trace_store as trace_store_module
from xtuner.v1.rl.rollout.session_forest import SessionPhase, TurnNode
from xtuner.v1.rl.rollout.trace_store import (
    RolloutTraceStore,
    ShardedTraceStoreHandle,
    get_existing_store,
    get_store,
    release_and_discard_rollout_groups,
    release_existing_sessions,
)


_PLUGINS_DIR = Path(__file__).resolve().parents[3] / "plugins"


def _import_failure():
    if str(_PLUGINS_DIR) not in sys.path:
        sys.path.insert(0, str(_PLUGINS_DIR))
    from mini_agent import Failure

    return Failure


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
    delta_messages: tuple[dict, ...] = (),
    tools=None,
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
        delta_messages=tuple(delta_messages),
        tools=tools,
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


class TestShardedTraceStore(unittest.TestCase):
    """XTUNER_TRACE_STORE_SHARDS 分片句柄、确定性路由与启动期发现。"""

    @classmethod
    def setUpClass(cls):
        cls.started_ray = False
        cls.previous_pythonpath = os.environ.get("PYTHONPATH")
        repo_root = Path(trace_store_module.__file__).resolve().parents[4]
        paths = [str(repo_root), str(repo_root / "plugins")]
        paths.extend(path for path in (cls.previous_pythonpath or "").split(os.pathsep) if path and path not in paths)
        merged_pythonpath = os.pathsep.join(paths)
        os.environ["PYTHONPATH"] = merged_pythonpath
        try:
            if not ray.is_initialized():
                ray.init(
                    address="local",
                    num_cpus=4,
                    include_dashboard=False,
                    ignore_reinit_error=True,
                    runtime_env={"env_vars": {"PYTHONPATH": merged_pythonpath}},
                )
                cls.started_ray = True
        except Exception as exc:
            cls._restore_pythonpath()
            raise unittest.SkipTest(f"Ray init failed for trace-store tests: {exc}") from exc

    @classmethod
    def _restore_pythonpath(cls):
        if cls.previous_pythonpath is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = cls.previous_pythonpath

    @classmethod
    def tearDownClass(cls):
        try:
            if cls.started_ray and ray.is_initialized():
                ray.shutdown()
        finally:
            cls._restore_pythonpath()

    def setUp(self):
        self.previous_shards = os.environ.get("XTUNER_TRACE_STORE_SHARDS")
        self.previous_namespace = trace_store_module._STORE_NAMESPACE
        self.previous_cache = trace_store_module._handle_cache
        self.previous_matcher_cache = trace_store_module._matcher_cache
        self.namespace = f"test_sharded_{uuid.uuid4().hex[:8]}"
        trace_store_module._STORE_NAMESPACE = self.namespace
        trace_store_module._handle_cache = None
        trace_store_module._matcher_cache = None
        self._created_shards = []

    def tearDown(self):
        try:
            for shard in self._created_shards:
                if shard is None:
                    continue
                try:
                    ray.kill(shard, no_restart=True)
                except Exception:
                    pass
            # The unique namespace contains only actors created by this test.
            try:
                for entry in ray.util.list_named_actors(all_namespaces=True):
                    if entry.get("namespace") != self.namespace:
                        continue
                    try:
                        shard = ray.get_actor(entry["name"], namespace=self.namespace)
                        ray.kill(shard, no_restart=True)
                    except Exception:
                        pass
            except Exception:
                pass
        finally:
            trace_store_module._STORE_NAMESPACE = self.previous_namespace
            trace_store_module._handle_cache = self.previous_cache
            trace_store_module._matcher_cache = self.previous_matcher_cache
            if self.previous_shards is None:
                os.environ.pop("XTUNER_TRACE_STORE_SHARDS", None)
            else:
                os.environ["XTUNER_TRACE_STORE_SHARDS"] = self.previous_shards

    def _track_store(self, store) -> None:
        if isinstance(store, ShardedTraceStoreHandle):
            self._created_shards.extend(shard for shard in store._shards if shard is not None)
        else:
            self._created_shards.append(store)

    def _named_actors_in_namespace(self) -> set[str]:
        return {
            entry["name"]
            for entry in ray.util.list_named_actors(all_namespaces=True)
            if entry.get("namespace") == self.namespace
        }

    def _sid_for_shard(self, target: int, *, num_shards: int = 4, prefix: str = "sharded") -> str:
        index = 0
        while True:
            sid = f"{prefix}-session-{index}"
            if zlib.crc32(sid.encode("utf-8")) % num_shards == target:
                return sid
            index += 1

    def test_default_and_single_shard_return_raw_actor_handle(self):
        impl = RolloutTraceStore.__ray_metadata__.modified_class
        self.assertEqual(impl().shard_count(), 1)
        self.assertEqual(impl(shard_count=3).shard_count(), 3)

        os.environ.pop("XTUNER_TRACE_STORE_SHARDS", None)
        default_store = get_store()
        self._track_store(default_store)
        self.assertIsInstance(default_store, ray.actor.ActorHandle)
        self.assertNotIsInstance(default_store, ShardedTraceStoreHandle)
        self.assertEqual(ray.get(default_store.shard_count.remote()), 1)
        self.assertEqual(ray.get(default_store.get_matcher_name.remote()), "strict")

        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "1"
        trace_store_module._handle_cache = None
        attached = get_store()
        self._track_store(attached)
        self.assertIsInstance(attached, ray.actor.ActorHandle)
        self.assertNotIsInstance(attached, ShardedTraceStoreHandle)
        trace_store_module._handle_cache = None
        existing = get_existing_store()
        self.assertIsInstance(existing, ray.actor.ActorHandle)
        self.assertNotIsInstance(existing, ShardedTraceStoreHandle)
        self.assertEqual(ray.get(existing.shard_count.remote()), 1)

    def test_sharded_handle_exposes_only_session_forest_surface(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        store = get_store()
        self._track_store(store)
        self.assertIsInstance(store, ShardedTraceStoreHandle)
        self.assertEqual(
            trace_store_module._SESSION_SHARD_METHODS,
            frozenset(
                {
                    "prepare_turn",
                    "commit_turn",
                    "finalize_session",
                    "export_session",
                    "export_training_trace",
                    "export_partial_training_trace",
                    "get_turn_tokens",
                }
            ),
        )
        self.assertEqual(trace_store_module._SHARD0_METHODS, frozenset({"get_matcher_name", "shard_count"}))
        self.assertEqual(
            trace_store_module._FANOUT_SHARD_METHODS,
            frozenset({"release_sessions", "list_sessions", "release_all"}),
        )
        for removed in (
            "search",
            "search_text",
            "insert",
            "find_multimodal_prefix",
            "find_multimodal_text_prefix",
            "_match_nodes",
            "keys",
            "release",
            "get_or_create",
            "get_objects",
        ):
            with self.assertRaises(AttributeError):
                getattr(store, removed)

    def test_four_shard_two_rpc_closed_loop_export_lifecycle(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        store = get_store()
        self._track_store(store)
        self.assertIsInstance(store, ShardedTraceStoreHandle)
        self.assertEqual(len(store._shards), 4)
        self.assertEqual(ray.get(store.shard_count.remote()), 4)
        self.assertEqual(ray.get(store.get_matcher_name.remote()), "strict")

        sid = "sharded-loop-session"
        messages1 = [{"role": "user", "content": "hello"}]
        match1 = ray.get(store.prepare_turn.remote(sid, messages=messages1, tools=None, template_args={}))
        self.assertIsNone(match1.parent_seq)
        self.assertIsNone(match1.rejected_phase)
        self.assertFalse(match1.has_committed_nodes)
        seq1 = ray.get(
            store.commit_turn.remote(
                sid,
                _turn(
                    request_id="r1",
                    parent_seq=match1.parent_seq,
                    model_step=0,
                    prompt_ids=(1, 2),
                    completion_ids=(3, 4),
                    logprobs=(-0.2, -0.3),
                    tool_call_count=1,
                    shared=True,
                    delta_messages=(
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "hi"},
                    ),
                ),
            )
        )
        self.assertEqual(seq1, 0)
        self.assertEqual(
            ray.get(store.get_turn_tokens.remote(sid, "r1")),
            {"prompt_tail": [1, 2], "output_ids": [3, 4], "finish_reason": "stop"},
        )
        self.assertEqual(ray.get(store.list_sessions.remote()), [sid])
        self.assertEqual(ray.get(store._shard_for(sid).list_sessions.remote()), [sid])
        populated = [ray.get(shard.list_sessions.remote()) for shard in store._shards]
        self.assertEqual(sum(sid in sessions for sessions in populated), 1)

        messages2 = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "more"},
        ]
        match2 = ray.get(store.prepare_turn.remote(sid, messages=messages2, tools=None, template_args={}))
        self.assertEqual(match2.parent_seq, 0)
        self.assertEqual(match2.matched_message_count, 2)
        self.assertEqual(match2.token_count, 4)
        seq2 = ray.get(
            store.commit_turn.remote(
                sid,
                _turn(
                    request_id="r2",
                    parent_seq=match2.parent_seq,
                    model_step=1,
                    prompt_ids=(5,),
                    completion_ids=(6, 7),
                    logprobs=(-0.4, -0.5),
                    tool_call_count=0,
                    shared=True,
                    delta_messages=(
                        {"role": "user", "content": "more"},
                        {"role": "assistant", "content": "done"},
                    ),
                ),
            )
        )
        self.assertEqual(seq2, 1)
        self.assertEqual(
            ray.get(store.get_turn_tokens.remote(sid, "r2")),
            {"prompt_tail": [3, 4, 5], "output_ids": [6, 7], "finish_reason": "stop"},
        )

        self.assertIsNone(ray.get(store.finalize_session.remote(sid)))

        # 退役会话：读取路径返回 FINALIZED 拒绝相位，写入路径静默丢弃。
        retired_match = ray.get(store.prepare_turn.remote(sid, messages=messages2, tools=None, template_args={}))
        self.assertIsNone(retired_match.parent_seq)
        self.assertEqual(retired_match.rejected_phase, SessionPhase.FINALIZED)
        late_node = _turn(
            request_id="late",
            parent_seq=0,
            model_step=2,
            prompt_ids=(8,),
            completion_ids=(9,),
            logprobs=(-0.6,),
            shared=True,
        )
        self.assertIsNone(ray.get(store.commit_turn.remote(sid, late_node)))

        traces, stats = ray.get(store.export_session.remote(sid, ["r1", "r2"], return_stats=True))
        self.assertEqual(len(traces), 1)
        trace = traces[0]
        self.assertEqual(trace["request_ids"], ["r1", "r2"])
        self.assertEqual(trace["input_ids"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(trace["labels"], [-100, -100, 3, 4, -100, 6, 7])
        self.assertEqual(trace["prompt_ids"], [1, 2])
        self.assertEqual(trace["response_ids"], [3, 4, 5, 6, 7])
        self.assertEqual(trace["response_model_steps"], [0, 0, 1, 1, 1])
        self.assertEqual(
            stats,
            {
                "observed_generated_tokens": 4,
                "supervised_tokens": 4,
                "dropped_generated_tokens": 0,
                "rollback_dropped_tokens": 0,
                "unpromoted_ancestor_tokens": 0,
                "truncated_masked_tokens": 0,
                "rollback_dropped_request_ids": [],
                "unpromoted_ancestor_request_ids": [],
            },
        )
        self.assertEqual(
            stats["observed_generated_tokens"],
            stats["supervised_tokens"]
            + stats["truncated_masked_tokens"]
            + stats["rollback_dropped_tokens"]
            + stats["unpromoted_ancestor_tokens"],
        )
        Failure = _import_failure()
        incomplete = ray.get(store.export_session.remote(sid, ["r1", "missing"]))
        self.assertIsInstance(incomplete, Failure)
        self.assertEqual((incomplete.code, incomplete.phase), ("TRACE_INCOMPLETE", "trace"))

        full_messages = [*messages2, {"role": "assistant", "content": "done"}]
        training_trace = ray.get(
            store.export_training_trace.remote(
                sid,
                messages=full_messages,
                tools=None,
                template_args={},
                expected_request_ids=["r1", "r2"],
            )
        )
        self.assertEqual(training_trace["input_ids"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(training_trace["labels"], [-100, -100, 3, 4, -100, 6, 7])
        self.assertEqual(training_trace["request_ids"], ["r1", "r2"])

        partial = ray.get(store.export_partial_training_trace.remote(sid))
        self.assertEqual(partial["input_ids"], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(partial["prompt_ids"], [1, 2])
        self.assertEqual(partial["response_ids"], [3, 4, 5, 6, 7])
        self.assertNotIn("request_ids", partial)

        self.assertIsNone(ray.get(store.release_all.remote()))
        self.assertEqual(ray.get(store.list_sessions.remote()), [])

    def test_claude_code_matcher_applies_to_every_shard(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        store = get_store(matcher="claude_code")
        self._track_store(store)
        self.assertIsInstance(store, ShardedTraceStoreHandle)
        self.assertEqual(len(store._shards), 4)
        self.assertEqual(ray.get(store.get_matcher_name.remote()), "claude_code")
        for shard in store._shards:
            self.assertEqual(ray.get(shard.get_matcher_name.remote()), "claude_code")

        chosen_by_shard: dict[int, str] = {}
        candidate_index = 0
        while len(chosen_by_shard) < 4:
            candidate = f"j14-sharded-session-{candidate_index}"
            candidate_index += 1
            index = zlib.crc32(candidate.encode("utf-8")) % 4
            chosen_by_shard.setdefault(index, candidate)
        self.assertEqual(sorted(chosen_by_shard), [0, 1, 2, 3])

        stored = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": '{"file_path":"x.py","old_string":"a","new_string":"b"}',
                    },
                }
            ],
        }
        incoming = {
            "role": "assistant",
            "content": " \n ",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": '{"new_string":"b","file_path":"x.py","old_string":"a"}',
                    },
                }
            ],
        }
        for index, sid in chosen_by_shard.items():
            self.assertIs(store._shard_for(sid), store._shards[index])
            self.assertEqual(
                ray.get(
                    store.commit_turn.remote(
                        sid,
                        _turn(
                            request_id=f"r-{index}",
                            model_step=0,
                            prompt_ids=(11,),
                            completion_ids=(21,),
                            logprobs=(-0.25,),
                            tool_call_count=1,
                            shared=True,
                            delta_messages=(stored,),
                        ),
                    )
                ),
                0,
            )
            match = ray.get(store.prepare_turn.remote(sid, messages=[incoming], tools=None, template_args={}))
            self.assertEqual(match.parent_seq, 0)
            self.assertEqual(match.matched_message_count, 1)

        with self.assertRaisesRegex(ValueError, "already initialized with matcher='claude_code'"):
            get_store(matcher="strict")
        # Fresh attach with a conflicting matcher must fail fast without polluting the cache.
        trace_store_module._handle_cache = None
        trace_store_module._matcher_cache = None
        with self.assertRaisesRegex(ValueError, "already initialized with matcher='claude_code'"):
            get_store(matcher="strict")
        self.assertIsNone(trace_store_module._handle_cache)
        matching = get_store(matcher="claude_code")
        self._track_store(matching)
        self.assertIsInstance(matching, ShardedTraceStoreHandle)
        self.assertEqual(
            [shard._actor_id for shard in matching._shards],
            [shard._actor_id for shard in store._shards],
        )

    def test_release_sessions_preserves_integer_ids_and_discards_late_commits(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        store = get_store()
        self._track_store(store)
        self.assertIsInstance(store, ShardedTraceStoreHandle)
        session_ids = [17, "17", 18, 19]
        for sid in session_ids:
            self.assertEqual(ray.get(store.commit_turn.remote(sid, _turn(prompt_ids=(1, 2)))), 0)
        listed = ray.get(store.list_sessions.remote())
        self.assertEqual(
            sorted((type(sid).__name__, sid) for sid in listed),
            sorted((type(sid).__name__, sid) for sid in session_ids),
        )

        released = ray.get(store.release_sessions.remote(session_ids, discard=True))
        self.assertEqual(released, session_ids)
        self.assertEqual([type(sid) for sid in released], [type(sid) for sid in session_ids])
        self.assertEqual(ray.get(store.list_sessions.remote()), [])
        self.assertEqual(ray.get(store.release_sessions.remote([])), [])

        late_node = _turn(
            request_id="late",
            model_step=1,
            prompt_ids=(5,),
            completion_ids=(6,),
            logprobs=(-0.2,),
            shared=True,
        )
        self.assertIsNone(ray.get(store.commit_turn.remote(17, late_node)))
        self.assertIsNone(ray.get(store.commit_turn.remote("17", late_node)))
        self.assertEqual(ray.get(store.list_sessions.remote()), [])
        for sid in (17, "17"):
            rejected = ray.get(store.prepare_turn.remote(sid, messages=[], tools=None, template_args={}))
            self.assertEqual(rejected.rejected_phase, SessionPhase.ABORTED)

    def test_get_existing_store_returns_none_without_any_shard(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        self.assertIsNone(get_existing_store())
        self.assertIsNone(trace_store_module._handle_cache)
        self.assertEqual(self._named_actors_in_namespace(), set())

        os.environ.pop("XTUNER_TRACE_STORE_SHARDS", None)
        self.assertIsNone(get_existing_store())
        self.assertIsNone(trace_store_module._handle_cache)
        self.assertEqual(self._named_actors_in_namespace(), set())

        self.assertEqual(asyncio.run(release_existing_sessions(["missing"])), set())
        self.assertEqual(self._named_actors_in_namespace(), set())

    def test_sharded_discovery_validates_env_and_declared_count(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "0"
        with self.assertRaisesRegex(ValueError, "positive int"):
            get_existing_store()
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "not-a-number"
        with self.assertRaisesRegex(ValueError, "positive int"):
            get_existing_store()

        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        with (
            patch.object(trace_store_module.ray, "is_initialized", return_value=True),
            patch.object(trace_store_module.ray, "get_actor", side_effect=ValueError("missing")) as get_actor,
        ):
            self.assertIsNone(get_existing_store())
            self.assertEqual(get_actor.call_count, 4)
            self.assertIsNone(trace_store_module._handle_cache)

        shard0 = SimpleNamespace(shard_count=SimpleNamespace(remote=lambda: "count-ref"))
        with (
            patch.object(trace_store_module.ray, "is_initialized", return_value=True),
            patch.object(trace_store_module.ray, "get_actor", return_value=shard0),
            patch.object(trace_store_module.ray, "get", return_value=4),
        ):
            os.environ["XTUNER_TRACE_STORE_SHARDS"] = "2"
            with self.assertRaisesRegex(ValueError, "shard count mismatch"):
                get_existing_store()
            self.assertIsNone(trace_store_module._handle_cache)

    def test_sharded_discovery_partial_handle_releases_existing_shards_without_spawning(self):
        shard0 = RolloutTraceStore.options(
            name=trace_store_module._STORE_NAME,
            namespace=self.namespace,
            get_if_exists=True,
        ).remote(shard_count=4)
        shard1 = RolloutTraceStore.options(
            name=trace_store_module._shard_actor_name(1),
            namespace=self.namespace,
            get_if_exists=True,
        ).remote(shard_count=4)
        self._created_shards.extend([shard0, shard1])
        sid0 = self._sid_for_shard(0, prefix="partial")
        sid1 = self._sid_for_shard(1, prefix="partial")
        sid2 = self._sid_for_shard(2, prefix="partial")
        sid3 = self._sid_for_shard(3, prefix="partial")
        self.assertEqual(ray.get(shard0.commit_turn.remote(sid0, _turn(prompt_ids=(1,)))), 0)
        self.assertEqual(ray.get(shard1.commit_turn.remote(sid1, _turn(prompt_ids=(2,)))), 0)

        os.environ.pop("XTUNER_TRACE_STORE_SHARDS", None)
        handle = get_existing_store()
        self.assertIsInstance(handle, ShardedTraceStoreHandle)
        self.assertEqual(
            [None if shard is None else shard._actor_id for shard in handle._shards],
            [shard0._actor_id, shard1._actor_id, None, None],
        )
        self.assertIsNone(trace_store_module._handle_cache)
        self.assertEqual(ray.get(handle.shard_count.remote()), 4)
        self.assertEqual(ray.get(handle.list_sessions.remote()), [sid0, sid1])

        released = asyncio.run(release_existing_sessions([sid0, sid1, sid2, sid3, "missing"]))
        self.assertEqual(released, {sid0, sid1})
        self.assertEqual(ray.get(shard0.list_sessions.remote()), [])
        self.assertEqual(ray.get(shard1.list_sessions.remote()), [])
        self.assertEqual(
            self._named_actors_in_namespace(),
            {trace_store_module._STORE_NAME, trace_store_module._shard_actor_name(1)},
        )
        self.assertIsNone(trace_store_module._handle_cache)

    def test_sharded_discovery_partial_without_shard0_uses_primary_metadata(self):
        shard2 = RolloutTraceStore.options(
            name=trace_store_module._shard_actor_name(2),
            namespace=self.namespace,
            get_if_exists=True,
        ).remote(shard_count=4)
        self._created_shards.append(shard2)
        sid2 = self._sid_for_shard(2, prefix="partial-no-shard0")
        self.assertEqual(ray.get(shard2.commit_turn.remote(sid2, _turn(prompt_ids=(3,)))), 0)

        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        handle = get_existing_store()
        self.assertIsInstance(handle, ShardedTraceStoreHandle)
        self.assertEqual(
            [None if shard is None else shard._actor_id for shard in handle._shards],
            [None, None, shard2._actor_id, None],
        )
        self.assertIsNone(trace_store_module._handle_cache)
        self.assertEqual(ray.get(handle.shard_count.remote()), 4)
        self.assertEqual(ray.get(handle.get_matcher_name.remote()), "strict")
        self.assertEqual(ray.get(handle.list_sessions.remote()), [sid2])
        with self.assertRaisesRegex(RuntimeError, "shard 0 is not available"):
            handle.prepare_turn.remote(self._sid_for_shard(0, prefix="partial-no-shard0"), messages=[])

        self.assertEqual(asyncio.run(release_existing_sessions([sid2])), {sid2})
        self.assertEqual(ray.get(shard2.list_sessions.remote()), [])
        self.assertEqual(
            self._named_actors_in_namespace(),
            {trace_store_module._shard_actor_name(2)},
        )

    def test_finalize_session_routes_and_supports_await_on_sharded_handle(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        store = get_store()
        self._track_store(store)
        self.assertIsInstance(store, ShardedTraceStoreHandle)
        sids = [self._sid_for_shard(index, prefix="finalize") for index in range(4)]
        for index, sid in enumerate(sids):
            self.assertEqual(
                ray.get(store.commit_turn.remote(sid, _turn(request_id=f"r{index}", prompt_ids=(index + 1,)))),
                0,
            )
        for index, shard in enumerate(store._shards):
            self.assertEqual(ray.get(shard.list_sessions.remote()), [sids[index]])

        async def finalize_all() -> list[object]:
            return [await store.finalize_session.remote(sid) for sid in sids]

        self.assertEqual(asyncio.run(finalize_all()), [None] * 4)
        for sid in sids:
            match = ray.get(store.prepare_turn.remote(sid, messages=[], tools=None, template_args={}))
            self.assertIs(match.rejected_phase, SessionPhase.FINALIZED)
            self.assertIsNone(ray.get(store.commit_turn.remote(sid, _turn(request_id="late"))))

        empty_sid = self._sid_for_shard(2, prefix="finalize-empty")
        self.assertIsNone(ray.get(store.finalize_session.remote(empty_sid)))
        self.assertEqual(ray.get(store._shards[2].list_sessions.remote()), [sids[2], empty_sid])
        empty_match = ray.get(store.prepare_turn.remote(empty_sid, messages=[], tools=None, template_args={}))
        self.assertIs(empty_match.rejected_phase, SessionPhase.FINALIZED)

    def test_release_existing_sessions_aggregates_across_shards(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        store = get_store()
        self._track_store(store)
        sids = [self._sid_for_shard(index, prefix="release-existing") for index in range(4)]
        for index, sid in enumerate(sids):
            self.assertEqual(ray.get(store.commit_turn.remote(sid, _turn(prompt_ids=(index + 1,)))), 0)
        trace_store_module._handle_cache = None
        trace_store_module._matcher_cache = None

        released = asyncio.run(release_existing_sessions([*sids, "missing-session", sids[0]]))
        self.assertEqual(released, set(sids))
        self.assertEqual(ray.get(store.list_sessions.remote()), [])
        self.assertIsInstance(trace_store_module._handle_cache, ShardedTraceStoreHandle)
        self.assertIs(get_existing_store(), trace_store_module._handle_cache)
        self.assertEqual(asyncio.run(release_existing_sessions(sids)), set())

    def test_unset_env_attaches_to_existing_shards_and_explicit_mismatch_fails(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        store = get_store()
        self._track_store(store)
        self.assertIsInstance(store, ShardedTraceStoreHandle)
        expected_names = {
            "rollout_trace_store",
            *(f"rollout_trace_store_shard_{i}" for i in range(1, 4)),
        }
        self.assertEqual(self._named_actors_in_namespace(), expected_names)

        # A fresh process with XTUNER_TRACE_STORE_SHARDS unset attaches to the
        # existing 4-shard deployment instead of creating an orphan singleton.
        os.environ.pop("XTUNER_TRACE_STORE_SHARDS", None)
        trace_store_module._handle_cache = None
        trace_store_module._matcher_cache = None
        attached = get_store()
        self._track_store(attached)
        self.assertIsInstance(attached, ShardedTraceStoreHandle)
        self.assertEqual(len(attached._shards), 4)
        self.assertEqual(
            [shard._actor_id for shard in attached._shards],
            [shard._actor_id for shard in store._shards],
        )
        self.assertEqual(self._named_actors_in_namespace(), expected_names)

        ray.get(attached.commit_turn.remote("p1-1", _turn(prompt_ids=(1, 2))))
        self.assertEqual(ray.get(store.list_sessions.remote()), ["p1-1"])

        trace_store_module._handle_cache = None
        trace_store_module._matcher_cache = None
        existing = get_existing_store()
        self.assertIsInstance(existing, ShardedTraceStoreHandle)
        self.assertEqual(
            [shard._actor_id for shard in existing._shards],
            [shard._actor_id for shard in store._shards],
        )
        self.assertIs(trace_store_module._handle_cache, existing)
        self.assertIs(get_existing_store(), existing)

        for mismatch in ("1", "3"):
            os.environ["XTUNER_TRACE_STORE_SHARDS"] = mismatch
            trace_store_module._handle_cache = None
            with self.assertRaisesRegex(ValueError, "shard count mismatch"):
                get_store()
            self.assertIsNone(trace_store_module._handle_cache)
            trace_store_module._handle_cache = None
            with self.assertRaisesRegex(ValueError, "shard count mismatch"):
                get_existing_store()
            self.assertIsNone(trace_store_module._handle_cache)
        self.assertEqual(self._named_actors_in_namespace(), expected_names)

    def test_unparameterized_get_store_spawns_missing_shards_with_shard0_matcher(self):
        os.environ.pop("XTUNER_TRACE_STORE_SHARDS", None)
        shard0 = RolloutTraceStore.options(
            name=trace_store_module._STORE_NAME,
            namespace=self.namespace,
            get_if_exists=True,
        ).remote(matcher="claude_code", shard_count=4)
        self._created_shards.append(shard0)
        self.assertEqual(ray.get(shard0.get_matcher_name.remote()), "claude_code")
        self.assertEqual(self._named_actors_in_namespace(), {trace_store_module._STORE_NAME})

        trace_store_module._handle_cache = None
        trace_store_module._matcher_cache = None
        store = get_store()
        self._track_store(store)
        self.assertIsInstance(store, ShardedTraceStoreHandle)
        self.assertEqual(len(store._shards), 4)
        self.assertEqual(
            [ray.get(shard.get_matcher_name.remote()) for shard in store._shards],
            ["claude_code"] * 4,
        )
        self.assertEqual(
            self._named_actors_in_namespace(),
            {
                trace_store_module._STORE_NAME,
                *(f"{trace_store_module._STORE_NAME}_shard_{i}" for i in range(1, 4)),
            },
        )
        self.assertEqual(trace_store_module._matcher_cache, (id(store), "claude_code"))
        self.assertIs(get_store(matcher="claude_code"), store)

    def test_secondary_shard_matcher_mismatch_fails_fast_without_cache_pollution(self):
        os.environ.pop("XTUNER_TRACE_STORE_SHARDS", None)
        shard0 = RolloutTraceStore.options(
            name=trace_store_module._STORE_NAME,
            namespace=self.namespace,
            get_if_exists=True,
        ).remote(matcher="claude_code", shard_count=2)
        shard1 = RolloutTraceStore.options(
            name=f"{trace_store_module._STORE_NAME}_shard_1",
            namespace=self.namespace,
            get_if_exists=True,
        ).remote(matcher="strict", shard_count=2)
        self._created_shards.extend([shard0, shard1])
        for shard in (shard0, shard1):
            ray.get(shard.shard_count.remote())
        expected_names = {
            trace_store_module._STORE_NAME,
            f"{trace_store_module._STORE_NAME}_shard_1",
        }
        self.assertEqual(self._named_actors_in_namespace(), expected_names)

        trace_store_module._handle_cache = None
        trace_store_module._matcher_cache = None
        with self.assertRaisesRegex(ValueError, "matcher mismatch"):
            get_store()
        self.assertIsNone(trace_store_module._handle_cache)
        self.assertIsNone(trace_store_module._matcher_cache)

        with self.assertRaisesRegex(ValueError, "matcher mismatch"):
            get_store(matcher="claude_code")
        self.assertIsNone(trace_store_module._handle_cache)
        self.assertIsNone(trace_store_module._matcher_cache)
        self.assertEqual(self._named_actors_in_namespace(), expected_names)

    def test_shard_routing_is_deterministic_across_processes(self):
        # A fresh interpreter with a different PYTHONHASHSEED must map sessions
        # to the same shards (crc32 routing, never Python's randomized hash).
        repo_root = Path(trace_store_module.__file__).resolve().parents[4]
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = "987654321"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONPATH"] = os.pathsep.join([str(repo_root), str(repo_root / "plugins"), env.get("PYTHONPATH", "")])
        sids = [f"shard-session-{i:02d}" for i in range(24)]
        script = (
            "import json, sys; "
            "from xtuner.v1.rl.rollout.trace_store import _session_shard_index; "
            "print(json.dumps([_session_shard_index(sid, 4) for sid in json.loads(sys.argv[1])]))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script, json.dumps(sids)],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        lines = [line for line in completed.stdout.splitlines() if line.strip()]
        indices = json.loads(lines[-1])
        self.assertEqual(indices, [zlib.crc32(sid.encode("utf-8")) % 4 for sid in sids])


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
