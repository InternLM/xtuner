"""RolloutTraceStore 的行为测试。

TestTextPrefix —— search_text 文本查询与原路径的等价性（PR #2484 融合）
- test_branch_and_routing:
    存在旁支和缺失路由时，保留当前路径的原始 token、路由完整性与最近一次提交的消息，
    四种 mode（prepare / prepare_mm / trace / trace_mm）行为精确一致。
- test_sibling_does_not_change_payload:
    旁支增长不会通过父节点引用进入跨进程序列化结果（四模式字节完全不变）。
- test_shared_stop_text_survives_lookup_and_slices_delta:
    TextPrefix 保留最近一段的 shared_stop_text，并与 slice_delta_after_prefix 联动切分 delta。
TestRolloutTraceCleanup —— session 释放与 ObjectRef 清理行为
TestRolloutTraceStore —— store actor 的 session 生命周期与引用递归释放、commit_turn 原子写守卫
TestShardedTraceStore —— XTUNER_TRACE_STORE_SHARDS 分片句柄、确定性路由与启动期发现
TestExportPartialTrainingTrace —— export_partial_training_trace 的部分导出行为
- test_exports_committed_segments_in_order:
    同一 session 的多个 segment 按写入顺序拼接导出,无 MoE 时 routed_experts 为 None。
- test_divergent_session_exports_latest_chain:
    session 出现分叉(过期重放复用同一 session id)时导出最新写入的分支链
    (同一时钟内并列时退回 token 数最多的分支),而不是拒绝或选拼接/最旧链。
- test_overwritten_prefix_refreshes_chain_timestamp:
    重试覆盖写同一 key 时刷新节点时间戳,导出本次 attempt 的链而不是更旧更长的旧分支。
- test_tool_call_count_summed_on_export / ..._legacy_node_reports_unknown:
    tool_call_count 随 assistant 段写入、沿导出链求和;旧节点缺字段时返回 None。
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
import time
import unittest
import uuid
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import ray
from ray import cloudpickle

from xtuner.v1.rl.rollout import trace_store as trace_store_module
from xtuner.v1.rl.rollout.trace_store import (
    RolloutTraceStore,
    ShardedTraceStoreHandle,
    TextPrefix,
    TokenizedSegment,
    _free_ray_refs,
    get_existing_store,
    get_store,
    release_and_discard_rollout_groups,
    release_existing_sessions,
    slice_delta_after_prefix,
    unpack_token_ids,
)


class TestTextPrefix(unittest.TestCase):
    """校验 search_text 与原路径的等价性（PR #2484 TextPrefix 融合）。"""

    def test_sibling_does_not_change_payload(self):
        # 查询路径保持不变，新增旁支不能通过父节点引用进入 Ray 的序列化结果。
        trie = trace_store_module.Trie()
        trie.insert("a", TokenizedSegment(text="a", token_ids=[1]))
        trie.insert("ab", TokenizedSegment(text="b", token_ids=[2]))

        def payloads():
            return [
                cloudpickle.dumps(trie.search_text("ab", mode), protocol=5)
                for mode in ("prepare", "prepare_mm", "trace", "trace_mm")
            ]

        before = payloads()
        trie.insert("ac", TokenizedSegment(text="c", token_ids=[3] * 1024))
        self.assertEqual(payloads(), before)

    def test_branch_and_routing(self):
        # 存在旁支和缺失路由时，保留当前路径的原始 token 及最近一次消息，跳过旁支。
        trie = trace_store_module.Trie()
        messages = [{"role": "assistant", "content": "b"}]
        for key, ids, ref in [("题", [19, 20], "a"), ("题b", [31], "b"), ("题c", [41], None)]:
            trie.insert(
                key,
                TokenizedSegment(
                    text=key[-1],
                    token_ids=ids,
                    expert_key=ref,
                    finish_reason="stop",
                    messages=messages if key == "题b" else None,
                    multimodal_prefix_eligible=True,
                ),
            )
        for suffix, token, routed in [("b", 31, True), ("c", 41, False)]:
            query = "题" + suffix + "后续"
            for mode in ("prepare", "prepare_mm", "trace", "trace_mm"):
                match = trie.search_text(query, mode)
                self.assertEqual(
                    (match.matched_chars, match.segment_count, match.token_count, match.routed),
                    (2, 2, 3, routed),
                )
                self.assertEqual(
                    unpack_token_ids(match.token_ids_bytes),
                    [] if mode == "trace" else [19, 20, token],
                )
                self.assertEqual(
                    match.messages,
                    messages if suffix == "b" and mode in ("prepare_mm", "trace_mm") else None,
                )
        trie.release("题")
        empty = trie.search_text("题新分支", "trace_mm")
        self.assertIsInstance(empty, TextPrefix)
        self.assertEqual((empty.matched_chars, empty.segment_count, empty.token_count), (1, 0, 0))
        self.assertEqual(empty.shared_stop_text, "")

    def test_shared_stop_text_survives_lookup_and_slices_delta(self):
        # TextPrefix 保留匹配路径最深一段的 shared_stop_text，供四类调用方切分 delta。
        trie = trace_store_module.Trie()
        trie.insert(
            "prompt",
            TokenizedSegment(text="prompt", token_ids=[1, 2], shared_stop_text="<|user|>"),
        )
        trie.insert(
            "promptreply",
            TokenizedSegment(text="reply", token_ids=[3], shared_stop_text="<|observation|>"),
        )
        prompt = "promptreply\n<|observation|>next"
        for mode in ("prepare", "prepare_mm", "trace", "trace_mm"):
            match = trie.search_text(prompt, mode)
            self.assertEqual(match.matched_chars, len("promptreply"))
            self.assertEqual(match.shared_stop_text, "<|observation|>")
            # int matched length (new callers) and str matched prefix (legacy callers) agree.
            self.assertEqual(slice_delta_after_prefix(prompt, match.matched_chars, match.shared_stop_text), "next")
            self.assertEqual(slice_delta_after_prefix(prompt, "promptreply", match.shared_stop_text), "next")
            self.assertEqual(slice_delta_after_prefix(prompt, "promptreply"), "\n<|observation|>next")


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
            ray.get(store.insert.remote("a", "prompt-a", {"value": 1}))
            ray.get(store.insert.remote("b", "prompt-b", {"value": 2}))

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

    @staticmethod
    def _prompt(token_ids, *, request_id=None, expert_key=None):
        return TokenizedSegment(
            text="P",
            token_ids=token_ids,
            labels=[-100] * len(token_ids),
            logprobs=[0.0] * len(token_ids),
            request_id=request_id,
            expert_key=expert_key,
        )

    def test_search_text_contract_matches_search(self):
        store = RolloutTraceStore.remote()
        sid = "text-prefix-rpc"
        try:
            ray.get(store.insert.remote(sid, "hello ", self._prompt([1, 2], expert_key="ref")))
            ray.get(
                store.insert.remote(
                    sid,
                    "hello world",
                    TokenizedSegment(text="world", token_ids=[3, 4], shared_stop_text="<|observation|>"),
                )
            )
            match = ray.get(store.search_text.remote(sid, "hello world!", "prepare"))
            self.assertEqual(
                (match.matched_chars, match.segment_count, match.token_count, match.routed),
                (len("hello world"), 2, 4, False),
            )
            self.assertEqual(unpack_token_ids(match.token_ids_bytes), [1, 2, 3, 4])
            self.assertEqual(match.shared_stop_text, "<|observation|>")
            prefix, nodes = ray.get(store.search.remote(sid, "hello world!", filter_none=True))
            self.assertEqual(match.matched_chars, len(prefix))
            self.assertEqual(match.token_count, sum(len(node.value.token_ids) for node in nodes))
            trace_prefix = ray.get(store.search_text.remote(sid, "hello world!", "trace"))
            self.assertEqual(trace_prefix.token_ids_bytes, b"")
            self.assertEqual(trace_prefix.shared_stop_text, "<|observation|>")
            empty = ray.get(store.search_text.remote("missing", "abc", "prepare"))
            self.assertEqual(
                (
                    empty.matched_chars,
                    empty.segment_count,
                    empty.token_count,
                    empty.routed,
                    empty.token_ids_bytes,
                    empty.shared_stop_text,
                ),
                (0, 0, 0, False, b"", ""),
            )
        finally:
            ray.kill(store)

    def test_commit_turn_writes_atomically_and_fails_closed(self):
        store = RolloutTraceStore.remote()
        sid = "commit-rpc"
        try:
            delta = self._prompt([1, 2])
            response = TokenizedSegment(text="world", token_ids=[3], labels=[3], logprobs=[-0.1], tool_call_count=1)
            ray.get(store.commit_turn.remote(sid, "hello ", delta, "world", response))
            trace = ray.get(store.export_partial_training_trace.remote(sid))
            self.assertEqual(trace["input_ids"], [1, 2, 3])
            self.assertEqual(trace["response_ids"], [3])
            with self.assertRaisesRegex(ValueError, "expected matched_len"):
                ray.get(
                    store.commit_turn.remote(sid, "hello world", self._prompt([9]), "", None, expected_matched_len=99)
                )
            self.assertEqual(set(ray.get(store.keys.remote(sid))), {"hello ", "hello world"})
            with self.assertRaisesRegex(ValueError, "Conflicting trace write"):
                ray.get(store.commit_turn.remote(sid, "hello ", self._prompt([9], request_id="r1"), "world", None))
            ray.get(store.insert.remote("commit-r3", "P", self._prompt([1, 2])))
            with self.assertRaisesRegex(ValueError, "Incremental R3 requires an unchanged"):
                ray.get(
                    store.commit_turn.remote(
                        "commit-r3",
                        "P",
                        self._prompt([9]),
                        "",
                        None,
                        expected_prefix_len=2,
                        require_complete_experts=True,
                    )
                )
            with self.assertRaises(ValueError):
                unpack_token_ids(b"\x01\x02\x03")

            # Overlapping prefix edge crossing: leased (abc, X), (a, Y), then (ab, cX)
            # must be rejected before mutating the Trie (no duplicate abcX or orphan ab).
            sid_overlap = "commit-overlap"
            ray.get(
                store.commit_turn.remote(
                    sid_overlap,
                    "abc",
                    self._prompt([1, 2, 3], request_id="r1"),
                    "X",
                    TokenizedSegment(text="X", token_ids=[4], labels=[4], logprobs=[-0.1], request_id="r1"),
                )
            )
            ray.get(
                store.commit_turn.remote(
                    sid_overlap,
                    "a",
                    self._prompt([1], request_id="r2"),
                    "Y",
                    TokenizedSegment(text="Y", token_ids=[5], labels=[5], logprobs=[-0.1], request_id="r2"),
                )
            )
            keys_before = set(ray.get(store.keys.remote(sid_overlap)))
            with self.assertRaisesRegex(ValueError, "Conflicting trace write"):
                ray.get(
                    store.commit_turn.remote(
                        sid_overlap,
                        "ab",
                        self._prompt([2], request_id="r3"),
                        "cX",
                        TokenizedSegment(
                            text="cX", token_ids=[3, 4], labels=[3, 4], logprobs=[-0.1, -0.1], request_id="r3"
                        ),
                    )
                )
            self.assertEqual(set(ray.get(store.keys.remote(sid_overlap))), keys_before)

            # Pre-check cursor reuse: a partial response path over an existing
            # prefix extends the same node the pre-check located.
            sid_reuse = "commit-reuse"
            ray.get(store.insert.remote(sid_reuse, "a", self._prompt([1])))
            ray.get(
                store.commit_turn.remote(
                    sid_reuse,
                    "abc",
                    self._prompt([2], request_id="r1"),
                    "d",
                    TokenizedSegment(text="d", token_ids=[3], labels=[3], logprobs=[-0.1], request_id="r1"),
                )
            )
            self.assertEqual(set(ray.get(store.keys.remote(sid_reuse))), {"a", "abc", "abcd"})
            reuse_trace = ray.get(store.export_partial_training_trace.remote(sid_reuse))
            self.assertEqual(reuse_trace["input_ids"], [1, 2, 3])
            self.assertEqual(reuse_trace["labels"], [-100, -100, 3])
        finally:
            ray.kill(store)


class TestShardedTraceStore(unittest.TestCase):
    """XTUNER_TRACE_STORE_SHARDS 分片句柄、确定性路由与启动期发现。"""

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

    def setUp(self):
        self.previous_shards = os.environ.get("XTUNER_TRACE_STORE_SHARDS")
        self.previous_namespace = trace_store_module._STORE_NAMESPACE
        self.previous_cache = trace_store_module._handle_cache
        self.namespace = f"test_sharded_{uuid.uuid4().hex[:8]}"
        trace_store_module._STORE_NAMESPACE = self.namespace
        trace_store_module._handle_cache = None
        self._created_shards = []

    def tearDown(self):
        try:
            for shard in self._created_shards:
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
            if self.previous_shards is None:
                os.environ.pop("XTUNER_TRACE_STORE_SHARDS", None)
            else:
                os.environ["XTUNER_TRACE_STORE_SHARDS"] = self.previous_shards

    def _track_store(self, store) -> None:
        if isinstance(store, ShardedTraceStoreHandle):
            self._created_shards.extend(store._shards)
        else:
            self._created_shards.append(store)

    def _named_actors_in_namespace(self) -> set[str]:
        return {
            entry["name"]
            for entry in ray.util.list_named_actors(all_namespaces=True)
            if entry.get("namespace") == self.namespace
        }

    def test_sharded_discovery_requires_complete_set_and_matches_declared_count(self):
        # Partial bootstrap (only 2 of 4 shards registered) must return None and not cache.
        shard0 = SimpleNamespace(shard_count=SimpleNamespace(remote=lambda: "count-ref"))
        shard1 = SimpleNamespace()
        actors = {"rollout_trace_store": shard0, "rollout_trace_store_shard_1": shard1}

        def fake_get_actor(name, namespace=None):
            if name in actors:
                return actors[name]
            raise ValueError(f"missing {name}")

        with (
            patch.object(ray, "is_initialized", return_value=True),
            patch.object(ray, "get_actor", side_effect=fake_get_actor),
            patch.object(ray, "get", return_value=4),
        ):
            os.environ.pop("XTUNER_TRACE_STORE_SHARDS", None)
            self.assertIsNone(get_existing_store())
            self.assertIsNone(trace_store_module._handle_cache)

            os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
            self.assertIsNone(get_existing_store())
            self.assertIsNone(trace_store_module._handle_cache)

            os.environ["XTUNER_TRACE_STORE_SHARDS"] = "2"
            with self.assertRaisesRegex(ValueError, "shard count mismatch"):
                get_existing_store()
            self.assertIsNone(trace_store_module._handle_cache)

    def test_single_shard_returns_raw_actor_handle(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "1"
        store = get_store()
        self._track_store(store)
        self.assertIsInstance(store, ray.actor.ActorHandle)
        ray.get(store.release_all.remote())

    def test_multi_shard_routing_search_commit_fanout_and_reconnect(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        store = get_store()
        self._track_store(store)
        self.assertIsInstance(store, ShardedTraceStoreHandle)
        self.assertEqual(len(store._shards), 4)

        sids = [f"shard-session-{i:02d}" for i in range(24)]
        for sid in sids:
            self.assertIs(store._shard_for(sid), store._shards[zlib.crc32(sid.encode("utf-8")) % 4])
            ray.get(store.insert.remote(sid, f"root-{sid}", TokenizedSegment(text=sid, token_ids=[1, 2])))
        counts = [len(ray.get(shard.list_sessions.remote())) for shard in store._shards]
        self.assertEqual(sum(counts), len(sids))
        self.assertGreater(sum(count > 0 for count in counts), 1)
        self.assertEqual(sorted(ray.get(store.list_sessions.remote())), sorted(sids))

        # search_text routes to the owning shard and returns compact text facts.
        sid = sids[0]
        root = f"root-{sid}"
        prefix = ray.get(store.search_text.remote(sid, root + "more", "prepare"))
        self.assertEqual((prefix.matched_chars, prefix.token_count, prefix.routed), (len(root), 2, False))
        self.assertEqual(unpack_token_ids(prefix.token_ids_bytes), [1, 2])

        # commit_turn routes atomically to the same shard.
        ray.get(
            store.commit_turn.remote(
                sid,
                root + "delta",
                TokenizedSegment(text="delta", token_ids=[3], labels=[-100], logprobs=[0.0]),
                "resp",
                TokenizedSegment(
                    text="resp",
                    token_ids=[4],
                    labels=[4],
                    logprobs=[-0.1],
                    request_id="req-1",
                    model_step=0,
                    tools=[{"function": {"name": "read"}}],
                    finish_reason="stop",
                ),
                expected_matched_len=len(root),
                expected_prefix_len=2,
                require_complete_experts=False,
            )
        )
        trace = ray.get(store.export_partial_training_trace.remote(sid))
        self.assertEqual(trace["input_ids"], [1, 2, 3, 4])
        # 分片下完整导出和部分导出都只在显式请求时返回工具区间。
        self.assertNotIn("tool_turns", trace)
        partial = ray.get(store.export_partial_training_trace.remote(session_id=sid, include_tool_turns=True))
        full = ray.get(store.export_training_trace.remote(sid, root + "deltaresp", include_tool_turns=True))
        self.assertEqual(partial["tool_turns"], full["tool_turns"])
        (turn,) = full["tool_turns"]
        self.assertEqual((turn.start, turn.end, turn.request_id, turn.declared_tools), (3, 4, "req-1", {"read"}))

        self.assertEqual(ray.get(store.release_sessions.remote(sids[:12])), sids[:12])
        self.assertEqual(sorted(ray.get(store.list_sessions.remote())), sorted(sids[12:]))
        self.assertIsNone(ray.get(store.release_all.remote()))

        # Reconnect from a clean cache via env var, via unset env, and via discovery.
        trace_store_module._handle_cache = None
        reconnected = get_existing_store()
        self.assertIsInstance(reconnected, ShardedTraceStoreHandle)
        self.assertEqual(len(reconnected._shards), 4)
        self.assertEqual(
            [shard._actor_id for shard in reconnected._shards], [shard._actor_id for shard in store._shards]
        )
        os.environ.pop("XTUNER_TRACE_STORE_SHARDS", None)
        trace_store_module._handle_cache = None
        attached = get_store()
        self.assertIsInstance(attached, ShardedTraceStoreHandle)
        self.assertEqual([shard._actor_id for shard in attached._shards], [shard._actor_id for shard in store._shards])
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "3"
        trace_store_module._handle_cache = None
        with self.assertRaisesRegex(ValueError, "shard count mismatch"):
            get_existing_store()
        self.assertIsNone(trace_store_module._handle_cache)

    def test_unset_env_attaches_to_existing_shards_without_orphan_and_explicit_mismatch_fails(self):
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
        attached = get_store()
        self.assertIsInstance(attached, ShardedTraceStoreHandle)
        self.assertEqual(len(attached._shards), 4)
        self.assertEqual([shard._actor_id for shard in attached._shards], [shard._actor_id for shard in store._shards])
        self.assertEqual(self._named_actors_in_namespace(), expected_names)

        ray.get(attached.insert.remote("p1-1", "root", TokenizedSegment(text="root", token_ids=[1, 2])))
        self.assertIn("p1-1", ray.get(store.list_sessions.remote()))

        trace_store_module._handle_cache = None
        existing = get_existing_store()
        self.assertIsInstance(existing, ShardedTraceStoreHandle)
        self.assertEqual([shard._actor_id for shard in existing._shards], [shard._actor_id for shard in store._shards])

        for mismatch in ("1", "3"):
            os.environ["XTUNER_TRACE_STORE_SHARDS"] = mismatch
            trace_store_module._handle_cache = None
            with self.assertRaisesRegex(ValueError, "shard count mismatch"):
                get_store()
            trace_store_module._handle_cache = None
            with self.assertRaisesRegex(ValueError, "shard count mismatch"):
                get_existing_store()
            self.assertIsNone(trace_store_module._handle_cache)
        self.assertEqual(self._named_actors_in_namespace(), expected_names)

    def test_release_sessions_preserves_integer_ids_and_discards_late_commits(self):
        os.environ["XTUNER_TRACE_STORE_SHARDS"] = "4"
        store = get_store()
        self._track_store(store)
        self.assertIsInstance(store, ShardedTraceStoreHandle)
        session_ids = [17, "17", 18, 19]
        for sid in session_ids:
            ray.get(store.insert.remote(sid, "root", TokenizedSegment(text=str(sid), token_ids=[1, 2])))
        self.assertEqual(sorted(ray.get(store.list_sessions.remote()), key=str), sorted(session_ids, key=str))

        released = ray.get(store.release_sessions.remote(session_ids, discard=True))
        self.assertEqual(released, session_ids)
        self.assertEqual([type(sid) for sid in released], [type(sid) for sid in session_ids])
        self.assertEqual(ray.get(store.list_sessions.remote()), [])

        delta = TokenizedSegment(text="delta", token_ids=[3], labels=[-100], logprobs=[0.0])
        response = TokenizedSegment(
            text="resp",
            token_ids=[4],
            labels=[4],
            logprobs=[-0.1],
            request_id="late",
            model_step=0,
            finish_reason="stop",
        )
        self.assertIsNone(
            ray.get(
                store.commit_turn.remote(
                    17,
                    "rootdelta",
                    delta,
                    "resp",
                    response,
                    expected_matched_len=0,
                    expected_prefix_len=0,
                )
            )
        )
        self.assertEqual(ray.get(store.list_sessions.remote()), [])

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
        indices = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual(indices, [zlib.crc32(sid.encode("utf-8")) % 4 for sid in sids])


class TestExportPartialTrainingTrace(unittest.TestCase):
    """export_partial_training_trace 对 session trie 的部分导出行为。"""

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
        # 行为:同一 session 的多个 segment 按写入顺序拼接导出
        store = RolloutTraceStore.remote()
        try:
            ray.get(
                store.insert.remote(
                    "s",
                    "hello ",
                    TokenizedSegment(text="hello ", token_ids=[1, 2], labels=[-100, -100], logprobs=[0.0, 0.1]),
                )
            )
            ray.get(
                store.insert.remote(
                    "s",
                    "hello world",
                    TokenizedSegment(
                        text="world", token_ids=[3, 4], labels=[6, 7], logprobs=[0.2, 0.3], tool_call_count=2
                    ),
                )
            )

            trace = ray.get(store.export_partial_training_trace.remote("s"))

            self.assertEqual(trace["input_ids"], [1, 2, 3, 4])
            self.assertEqual(trace["labels"], [-100, -100, 6, 7])
            self.assertEqual(trace["logprobs"], [0.0, 0.1, 0.2, 0.3])
            self.assertIsNone(trace["routed_experts"])
            self.assertEqual(trace["tool_call_count"], 2)
            # 首个节点是会话 prompt 段,其余是连续响应后缀
            self.assertEqual(trace["prompt_ids"], [1, 2])
            self.assertEqual(trace["response_ids"], [3, 4])
        finally:
            ray.kill(store)

    def test_divergent_session_exports_latest_chain(self):
        # 行为:同一 session 出现分叉(过期重放复用同一 session id)时导出最新写入的
        # 分支链 —— 即使旧分支更长。导出链必须与最后一次尝试一致,否则训练 token
        # 与 rollout 元数据(reward/artifacts)描述的不是同一次尝试。
        store = RolloutTraceStore.remote()
        try:
            ray.get(
                store.insert.remote(
                    "s",
                    "hello ",
                    TokenizedSegment(text="hello ", token_ids=[1, 2], labels=[-100, -100], logprobs=[0.0, 0.1]),
                )
            )
            # 第一次尝试:长分支,先写入。
            ray.get(
                store.insert.remote(
                    "s",
                    "hello there friend",
                    TokenizedSegment(
                        text="there friend",
                        token_ids=[8, 9, 10, 11],
                        labels=[12, 13, 14, 15],
                        logprobs=[0.4, 0.5, 0.6, 0.7],
                    ),
                )
            )
            # 第二次尝试:更短,但更新 —— 在 "hello " 节点下形成兄弟分支。
            ray.get(
                store.insert.remote(
                    "s",
                    "hello world",
                    TokenizedSegment(text="world", token_ids=[3, 4], labels=[6, 7], logprobs=[0.2, 0.3]),
                )
            )
            # 分开写入,保证两次尝试的 written_at 不落在同一时刻。
            time.sleep(0.01)

            trace = ray.get(store.export_partial_training_trace.remote("s"))

            # 最新链是 "hello " + "world",而不是更长的 "there friend" 分支。
            self.assertEqual(trace["input_ids"], [1, 2, 3, 4])
            self.assertEqual(trace["labels"], [-100, -100, 6, 7])
            self.assertIsNone(trace["routed_experts"])
            self.assertEqual(trace["prompt_ids"], [1, 2])
            self.assertEqual(trace["response_ids"], [3, 4])
        finally:
            ray.kill(store)

    def test_overwritten_prefix_refreshes_chain_timestamp(self):
        # 回归:重试覆盖写同一 key 时必须刷新节点时间戳。否则“选最新链”会挑到
        # 更旧但更长的旧分支,导出上一次 attempt 的 turn,而 reward/artifacts
        # 描述的是本次 attempt。
        store = RolloutTraceStore.remote()
        try:
            ray.get(
                store.insert.remote(
                    "s",
                    "P",
                    TokenizedSegment(text="P", token_ids=[1, 2], labels=[-100, -100], logprobs=[0.0, 0.0]),
                )
            )
            # attempt 1:长链 P -> a1 -> a2 -> a3,先写入。
            ray.get(
                store.insert.remote(
                    "s",
                    "P a1",
                    TokenizedSegment(text="a1", token_ids=[3], labels=[3], logprobs=[0.1], tool_call_count=1),
                )
            )
            ray.get(
                store.insert.remote(
                    "s",
                    "P a1 a2",
                    TokenizedSegment(text="a2", token_ids=[4], labels=[4], logprobs=[0.2], tool_call_count=1),
                )
            )
            ray.get(
                store.insert.remote(
                    "s",
                    "P a1 a2 a3",
                    TokenizedSegment(text="a3", token_ids=[5], labels=[5], logprobs=[0.3], tool_call_count=1),
                )
            )
            time.sleep(0.01)
            # attempt 2:与上次逐字相同的前缀覆盖写,随后超时(只写完 a1)。
            ray.get(
                store.insert.remote(
                    "s",
                    "P a1",
                    TokenizedSegment(text="a1", token_ids=[3], labels=[3], logprobs=[0.1], tool_call_count=1),
                )
            )

            trace = ray.get(store.export_partial_training_trace.remote("s"))

            # 覆盖写刷新 written_at 后,P -> a1 才是“最后写入”;旧分支更长也不选。
            self.assertEqual(trace["input_ids"], [1, 2, 3])
            self.assertEqual(trace["labels"], [-100, -100, 3])
            self.assertEqual(trace["prompt_ids"], [1, 2])
            self.assertEqual(trace["response_ids"], [3])
            self.assertEqual(trace["tool_call_count"], 1)
        finally:
            ray.kill(store)

    def test_tool_call_count_summed_on_export(self):
        # 行为:assistant 段携带 tool_call_count,导出时沿链求和;prompt 增量段不参与
        # (prompt 段全掩码,与真实链路一致)
        store = RolloutTraceStore.remote()
        try:
            ray.get(
                store.insert.remote(
                    "s",
                    "hello ",
                    TokenizedSegment(text="hello ", token_ids=[1, 2], labels=[-100, -100], logprobs=[0.0, 0.1]),
                )
            )
            ray.get(
                store.insert.remote(
                    "s",
                    "hello world",
                    TokenizedSegment(
                        text="world", token_ids=[3, 4], labels=[6, 7], logprobs=[0.2, 0.3], tool_call_count=3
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
        # 行为:链上存在缺 tool_call_count 字段的旧 assistant 段(有可训练 label)时,
        # 导出返回 None 而不是静默少计
        store = RolloutTraceStore.remote()
        try:
            ray.get(
                store.insert.remote(
                    "s",
                    "hello ",
                    TokenizedSegment(text="hello ", token_ids=[1, 2], labels=[-100, -100], logprobs=[0.0, 0.1]),
                )
            )
            ray.get(
                store.insert.remote(
                    "s",
                    "hello world",
                    TokenizedSegment(text="world", token_ids=[3, 4], labels=[6, 7], logprobs=[0.2, 0.3]),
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
            ray.get(
                store.insert.remote(
                    "s",
                    "hi ",
                    TokenizedSegment(text="hi ", token_ids=[1, 2], labels=[-100, -100], logprobs=[0.0, 0.0]),
                )
            )
            ray.get(
                store.insert.remote(
                    "s",
                    "hi a1",
                    TokenizedSegment(text="a1", token_ids=[3], labels=[3], logprobs=[0.1], tool_call_count=1),
                )
            )
            ray.get(
                store.insert.remote(
                    "s",
                    "hi a1 tool ",
                    TokenizedSegment(text=" tool ", token_ids=[4, 5], labels=[-100, -100], logprobs=[0.0, 0.0]),
                )
            )
            ray.get(
                store.insert.remote(
                    "s",
                    "hi a1 tool a2",
                    TokenizedSegment(text="a2", token_ids=[6], labels=[6], logprobs=[0.2], tool_call_count=0),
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
