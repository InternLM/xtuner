"""SessionServer 黑盒 HTTP 验收测试：SessionForest、ExportPipeline 与 protocol_adapter
边界。

全部用例仅通过真实 ``SessionServer``、真实 localhost HTTP、``FakeBackend`` 与公开
``RolloutTraceStore`` / ``RequestGate`` / ``observation_dir`` 接口验证可观测行为。

- TestSessionForestLifecycleHTTP
  - test_two_rpc_budget_text_turns_first_arg_session_id
  - test_two_rpc_budget_multimodal_turns_first_arg_session_id
  - test_same_full_text_independent_writes_return_200_siblings
  - test_wall_clock_rollback_keeps_logical_seq_order
  - test_late_r3_after_discard_dropped_bounded_tombstones
  - test_late_commit_after_discard_returns_200_with_trace_committed_false
  - test_max_nodes_per_session_rejects_fourth_turn
  - test_unleased_nonempty_and_empty_replies_persist_tools_and_finish_reason
  - test_export_session_rejects_unleased_nodes_from_cross_weight_export
- TestExportPipelineHTTP
  - test_structured_export_training_trace_with_tool_turns
  - test_structured_export_training_trace_provenance
  - test_legacy_export_training_trace_multimodal_and_parallel_tool_sort
  - test_rollback_marked_reused_ancestor_billed_once
  - test_rollback_skips_merged_user_trailing_system_and_root_rewrite
  - test_custom_picker_rejects_duplicate_or_unknown_leaf
  - test_clean_leaf_first_tie_break_orders_same_depth_leaves
- TestProtocolAndMultimodalRejectionHTTP
  - test_anthropic_pause_turn_fail_closed_and_gate_released
  - test_nonfinite_output_logprobs_fail_closed
  - test_j15_anthropic_multimodal_400_rejection_does_not_poison_gate
  - test_j15_openai_multimodal_400_rejection_settles_gate
  - test_j15_non_multimodal_and_unknown_400_remain_fail_closed
  - test_glm_malformed_non_dict_messages_returns_400_without_forwarding
  - test_multimodal_incremental_r3_rejects_unrouted_parent_prefix
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
import time
from pathlib import Path

import pytest
from mini_agent import Failure

from xtuner.v1.rl.rollout.protocol_adapter import FMT_OPENAI
from xtuner.v1.rl.rollout.request_gate import ModelSettlementError, RequestLease
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore

from .harness import (
    A1,
    A2,
    A3,
    FAKE_BACKEND_RECORD_KEY,
    IGN,
    IMG,
    FakeBackend,
    create_env,
    make_png_data_uri,
    make_routed_experts,
)


def _async_test(fn):
    """不依赖 pytest-asyncio，直接以 asyncio.run 执行异步黑盒测试。"""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


USER_MESSAGE = [{"role": "user", "content": "hi"}]
MULTIMODAL_UNSUPPORTED = "Multimodal input is not supported by this model."
ANTHROPIC_MULTIMODAL_ERROR = {
    "type": "error",
    "error": {"type": "invalid_request_error", "message": MULTIMODAL_UNSUPPORTED},
}
OPENAI_MULTIMODAL_ERROR = {
    "object": "error",
    "type": "invalid_request_error",
    "code": 400,
    "message": MULTIMODAL_UNSUPPORTED,
}
TOOLS_WEATHER = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]
TOOL_CALL_WEATHER = {
    "id": "c1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city":"beijing"}'},
}
TOOLS_ANTHROPIC_READ = [
    {
        "name": "Read",
        "description": "read",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
    }
]


def _user(content: str) -> dict:
    return {"role": "user", "content": content}


def _assistant(content: str) -> dict:
    return {"role": "assistant", "content": content}


def _anthropic_multimodal_messages(b64_png: str) -> list[dict]:
    return [
        {"role": "user", "content": "read the image"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu1", "name": "Read", "input": {"path": "a.png"}}],
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": "tu1",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": b64_png},
                        }
                    ],
                }
            ],
        },
    ]


def _assert_no_committed_trace(env, session_id: str) -> None:
    partial = env.export_partial_training_trace(session_id)
    assert partial["input_ids"] == []
    assert partial["response_ids"] == []
    assert partial["labels"] == []
    exported = env.export_session(session_id)
    assert getattr(exported, "code", None) == "TRACE_INCOMPLETE", exported


def _model_request_events(obs_dir: Path, session_id: str) -> list[dict]:
    files = sorted(obs_dir.glob("events.*.jsonl"))
    assert files, f"expected observation journals under {obs_dir}"
    matches: list[dict] = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("event") == "model_request" and record.get("session_id") == session_id:
                matches.append(record.get("data") or {})
    return matches


def _model_request_data(obs_dir: Path, session_id: str) -> dict:
    matches = _model_request_events(obs_dir, session_id)
    assert len(matches) == 1, matches
    return matches[0]


class TestSessionForestLifecycleHTTP:
    """SessionForest 2-RPC、兄弟节点、逻辑序 I5、有界墓碑、节点上限与无租约隔离黑盒测试。"""

    @_async_test
    async def test_two_rpc_budget_text_turns_first_arg_session_id(self, tmp_path):
        # 纯文本每轮严格 prepare_turn + commit_turn <=2 次 Store RPC，且首参恒为 session_id
        # 示例: turn1/turn2 清空 rpc_log 后请求 -> set(names)=={"prepare_turn","commit_turn"} 且 args[0]=="s1"
        async with create_env(tmp_path, tokenizer_style="glm", leased=True) as env:
            env.backend.enqueue(FakeBackend.openai_reply("a1", output_ids=A1, logprobs=[-0.1, -0.2]))
            env.backend.enqueue(FakeBackend.openai_reply("a2", output_ids=A2, logprobs=[-0.3, -0.4]))
            first_messages = [_user("u1")]
            second_messages = [_user("u1"), _assistant("a1"), _user("u2")]
            for messages in (first_messages, second_messages):
                env.store.clear_rpc_log()
                status, body, _ = await env.chat("s1", messages)
                assert status == 200, body
                calls = env.store.rpc_log
                names = [name for name, _, _ in calls]
                assert len(calls) <= 2, names
                assert set(names) == {"prepare_turn", "commit_turn"}, names
                for name, args, _kwargs in calls:
                    assert args and args[0] == "s1", (name, args[:1])

    @_async_test
    async def test_two_rpc_budget_multimodal_turns_first_arg_session_id(self, tmp_path):
        # 多模态两轮每轮同样严格 <=2 次 Store RPC（prepare_turn + commit_turn），首参恒为 session_id
        # 示例: 带图首轮与续轮每轮清空 rpc_log -> 仅 prepare_turn/commit_turn 且首参 "s1"
        async with create_env(
            tmp_path,
            tokenizer_style="glm",
            leased=True,
            multimodal_trace_image_token_id=IMG,
        ) as env:
            red = make_png_data_uri("red")
            fallback_first_prompt = [10, IMG, 11]
            turn_index = {"value": 0}

            def mm_handler(request):
                body = request[FAKE_BACKEND_RECORD_KEY]["json"]
                prompt = body.get("input_ids") or fallback_first_prompt
                idx = turn_index["value"]
                turn_index["value"] += 1
                output_ids = A1 if idx == 0 else A2
                return FakeBackend.openai_reply(
                    f"a{idx + 1}",
                    output_ids=output_ids,
                    logprobs=[-0.1] * len(output_ids),
                    prompt_token_ids=list(prompt),
                )

            env.backend.enqueue(mm_handler)
            env.backend.enqueue(mm_handler)
            first_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what"},
                        {"type": "image_url", "image_url": {"url": red}},
                    ],
                }
            ]
            second_messages = [*first_messages, _assistant("a1"), _user("more")]
            for messages in (first_messages, second_messages):
                env.store.clear_rpc_log()
                status, body, _ = await env.chat("s1", messages)
                assert status == 200, body
                calls = env.store.rpc_log
                names = [name for name, _, _ in calls]
                assert len(calls) <= 2, names
                assert set(names) == {"prepare_turn", "commit_turn"}, names
                for name, args, _kwargs in calls:
                    assert args and args[0] == "s1", (name, args[:1])

    @_async_test
    async def test_same_full_text_independent_writes_return_200_siblings(self, tmp_path):
        # 同会话两次独立同全文请求（非空与 0-token）均返 200 并成兄弟节点；重复相同 request_id 仍抛 ValueError
        # 示例: 两次 [u1]->"same"/A1（不同 logprobs）-> 导出 2 条兄弟 trace；重放首次 commit_turn -> ValueError
        async with create_env(tmp_path, tokenizer_style="glm", leased=True) as env:
            l1, l2 = [-0.1, -0.2], [-0.5, -0.6]
            env.backend.enqueue(FakeBackend.openai_reply("same", output_ids=A1, logprobs=l1))
            env.backend.enqueue(FakeBackend.openai_reply("same", output_ids=A1, logprobs=l2))
            st1, body1, _ = await env.chat("s_text", [_user("u1")])
            assert st1 == 200, body1
            r1 = body1["id"]
            st2, body2, _ = await env.chat("s_text", [_user("u1")])
            assert st2 == 200, body2
            r2 = body2["id"]
            assert r1 != r2
            traces = env.export_session("s_text", [r1, r2])
            assert len(traces) == 2
            by_ids = {tuple(trace["request_ids"]): trace for trace in traces}
            assert set(by_ids) == {(r1,), (r2,)}
            assert [lp for lp, lb in zip(by_ids[(r1,)]["logprobs"], by_ids[(r1,)]["labels"]) if lb != IGN] == l1
            assert [lp for lp, lb in zip(by_ids[(r2,)]["logprobs"], by_ids[(r2,)]["labels"]) if lb != IGN] == l2

            env.backend.enqueue(FakeBackend.openai_reply("", output_ids=[], logprobs=[], finish_reason="stop"))
            env.backend.enqueue(FakeBackend.openai_reply("", output_ids=[], logprobs=[], finish_reason="stop"))
            se1, eb1, _ = await env.chat("s_empty", [_user("u_empty")])
            assert se1 == 200, eb1
            se2, eb2, _ = await env.chat("s_empty", [_user("u_empty")])
            assert se2 == 200, eb2
            empty_traces = env.export_session("s_empty", [eb1["id"], eb2["id"]])
            assert len(empty_traces) == 2
            assert all(t["response_ids"] == [] and all(lb == IGN for lb in t["labels"]) for t in empty_traces)

            first_commit_args, first_commit_kwargs = next(
                (args, kwargs)
                for name, args, kwargs in env.store.rpc_log
                if name == "commit_turn" and args and args[0] == "s_text"
            )
            with pytest.raises(ValueError):
                await env.store.commit_turn.remote(*first_commit_args, **first_commit_kwargs)

    @_async_test
    async def test_wall_clock_rollback_keeps_logical_seq_order(self, tmp_path, monkeypatch):
        # I5 逻辑序取代墙钟：墙钟回拨时 partial 最新链与同深度叶导出排序严格按单调 seq 而非 time.time
        # 示例: r1 在 t=1000 落盘 A1，r2 在 t=500 落盘 A2 -> partial 选 A2，export_session 顺序为 [r1, r2]
        async with create_env(tmp_path, tokenizer_style="glm", leased=True) as env:
            clock = {"now": 1000.0}
            monkeypatch.setattr(time, "time", lambda: clock["now"])

            env.backend.enqueue(FakeBackend.openai_reply("a1", output_ids=A1, logprobs=[-0.1, -0.2]))
            st1, body1, _ = await env.chat("s1", [_user("u1")])
            assert st1 == 200, body1
            r1 = body1["id"]

            env.backend.enqueue(FakeBackend.openai_reply("a2", output_ids=A2, logprobs=[-0.3, -0.4]))
            clock["now"] = 500.0
            st2, body2, _ = await env.chat("s1", [_user("u2")])
            assert st2 == 200, body2
            r2 = body2["id"]

            partial = env.export_partial_training_trace("s1")
            assert partial["response_ids"] == A2
            assert [label for label in partial["labels"] if label != IGN] == A2

            traces = env.export_session("s1", None)
            assert [trace["request_ids"] for trace in traces] == [[r1], [r2]]
            assert [trace["response_ids"] for trace in traces] == [A1, A2]

    @_async_test
    async def test_late_r3_after_discard_dropped_bounded_tombstones(self, tmp_path):
        # 有界 LRU 墓碑读写双路径拦截：在途 R3 响应迟到静默丢弃不 500 且不调 ray.internal.free；
        # discard/finalize 后新请求 410 不打后端；超限时 LRU 淘汰最旧墓碑允许重建
        async with create_env(
            tmp_path,
            tokenizer_style="glm",
            leased=True,
            enable_return_routed_experts=True,
            supports_routed_experts_start_len=True,
            store_kwargs={"max_discarded_tombstones": 2},
        ) as env:

            def r3_reply(content, output_ids, seed=3):
                def handler(request):
                    body = request[FAKE_BACKEND_RECORD_KEY]["json"]
                    total_tokens = len(body["input_ids"]) + len(output_ids)
                    routes = make_routed_experts(
                        total_tokens,
                        start_len=body.get("routed_experts_start_len", 0),
                        seed=seed,
                    )
                    return FakeBackend.openai_reply(
                        content,
                        output_ids=output_ids,
                        logprobs=[-0.1] * len(output_ids),
                        routed_experts=routes,
                    )

                return handler

            env.backend.enqueue(r3_reply("a1", A1))
            st_first, body_first, _ = await env.chat("s1", [_user("u1")])
            assert st_first == 200, body_first

            started = asyncio.Event()
            release = asyncio.Event()
            seen_start_len = {"value": None}

            async def late_incremental_r3_handler(request):
                body = request[FAKE_BACKEND_RECORD_KEY]["json"]
                seen_start_len["value"] = body.get("routed_experts_start_len", 0)
                started.set()
                await release.wait()
                total_tokens = len(body["input_ids"]) + len(A2)
                routes = make_routed_experts(
                    total_tokens,
                    start_len=body.get("routed_experts_start_len", 0),
                    seed=11,
                )
                return FakeBackend.openai_reply(
                    "late",
                    output_ids=A2,
                    logprobs=[-0.1] * len(A2),
                    routed_experts=routes,
                )

            env.backend.enqueue(late_incremental_r3_handler)
            late_task = asyncio.create_task(env.chat("s1", [_user("u1"), _assistant("a1"), _user("u_late")]))
            await asyncio.wait_for(started.wait(), timeout=5)
            assert seen_start_len["value"] and seen_start_len["value"] > 0
            assert env.release_sessions(["s1"], discard=True) == ["s1"]
            assert "s1" not in env.store.impl.list_sessions()
            release.set()
            status_late, body_late, _ = await asyncio.wait_for(late_task, timeout=5)
            assert status_late == 200, body_late
            assert "s1" not in env.store.impl.list_sessions()
            assert env.export_partial_training_trace("s1")["input_ids"] == []
            result = env.export_session("s1", None)
            assert isinstance(result, Failure) and result.code == "TRACE_INCOMPLETE"
            assert env.ray.free_calls == []

            backend_count = len(env.backend.requests)
            st_after, _, _ = await env.chat("s1", [_user("after discard")])
            assert st_after == 410
            assert len(env.backend.requests) == backend_count

            env.backend.enqueue(r3_reply("fin", [22]))
            st_fin, body_fin, _ = await env.chat("s_fin", [_user("u_fin")])
            assert st_fin == 200, body_fin
            await env.finish_session("s_fin")
            backend_count = len(env.backend.requests)
            st_fin2, _, _ = await env.chat("s_fin", [_user("again")])
            assert st_fin2 == 410
            assert len(env.backend.requests) == backend_count
            assert len(env.export_session("s_fin", [body_fin["id"]])) == 1

            env.backend.enqueue(r3_reply("s2a", [23]))
            env.backend.enqueue(r3_reply("s3a", [24]))
            assert (await env.chat("s2", [_user("u_s2")]))[0] == 200
            assert (await env.chat("s3", [_user("u_s3")]))[0] == 200
            assert env.release_sessions(["s2"], discard=True) == ["s2"]
            assert env.release_sessions(["s3"], discard=True) == ["s3"]

            backend_count = len(env.backend.requests)
            for sid in ("s2", "s3"):
                assert (await env.chat(sid, [_user("revive?")]))[0] == 410
            assert len(env.backend.requests) == backend_count

            env.backend.enqueue(r3_reply("reborn", [25], seed=5))
            st_new, body_new, _ = await env.chat("s1", [_user("reborn")])
            assert st_new == 200, body_new
            reborn = env.export_session("s1", [body_new["id"]])
            assert len(reborn) == 1 and reborn[0]["response_ids"] == [25]
            assert env.ray.free_calls == []

    @_async_test
    async def test_late_commit_after_discard_returns_200_with_trace_committed_false(self, tmp_path):
        # D1-A：在途请求期间会话被 discard 后迟到 commit_turn 静默返回 None，客户端仍收 HTTP 200，
        # 但观测事件 model_request 中 trace_committed 精确记为 False（正常首轮为 True）。
        # 示例:
        #   turn 1 正常落盘 -> http_status=200, trace_committed=True
        #   turn 2 在途期间 discard -> http_status=200, backend_ended=True, trace_committed=False (改前误报 True)
        obs_dir = tmp_path / "obs"
        async with create_env(
            tmp_path,
            tokenizer_style="glm",
            leased=True,
            observation_dir=str(obs_dir),
            run_id="d1a-late-commit",
        ) as env:
            env.backend.enqueue(FakeBackend.openai_reply("a1", output_ids=A1, logprobs=[-0.1, -0.2]))
            st1, body1, _ = await env.chat("s-late", [_user("u1")])
            assert st1 == 200, body1

            started = asyncio.Event()
            release = asyncio.Event()

            async def delayed_reply(_request):
                started.set()
                await release.wait()
                return FakeBackend.openai_reply("a2", output_ids=A2, logprobs=[-0.1, -0.2])

            env.backend.enqueue(delayed_reply)
            late_task = asyncio.create_task(env.chat("s-late", [_user("u1"), _assistant("a1"), _user("u2")]))
            await asyncio.wait_for(started.wait(), timeout=5)
            assert env.release_sessions(["s-late"], discard=True) == ["s-late"]
            release.set()

            st2, body2, _ = await asyncio.wait_for(late_task, timeout=5)
            assert st2 == 200, body2
            events = _model_request_events(obs_dir, "s-late")
            assert len(events) == 2, events
            assert events[0]["http_status"] == 200 and events[0]["trace_committed"] is True
            assert events[1]["http_status"] == 200
            assert events[1]["backend_ended"] is True
            assert events[1]["trace_committed"] is False

    @_async_test
    async def test_max_nodes_per_session_rejects_fourth_turn(self, tmp_path):
        # max_nodes_per_session 默认 4096；显式传 3 时前 3 轮 200，第 4 轮 HTTP 500 拒写且不 free R3
        signature = inspect.signature(RolloutTraceStore.__ray_metadata__.modified_class.__init__)
        assert "max_nodes_per_session" in signature.parameters
        assert signature.parameters["max_nodes_per_session"].default == 4096

        async with create_env(
            tmp_path,
            leased=True,
            enable_return_routed_experts=True,
            store_kwargs={"max_nodes_per_session": 3},
        ) as env:
            outputs = [[21], [22], [23], [24]]

            def routes_handler(request):
                body = request[FAKE_BACKEND_RECORD_KEY]["json"]
                turn = len(env.backend.requests) - 1
                output_ids = outputs[turn]
                routes = make_routed_experts(len(body["input_ids"]) + len(output_ids), seed=turn + 3)
                return FakeBackend.openai_reply(
                    f"reply{turn + 1}",
                    output_ids=output_ids,
                    logprobs=[-0.1],
                    finish_reason="stop",
                    routed_experts=routes,
                )

            for _ in range(4):
                env.backend.enqueue(routes_handler)

            request_ids: list[str] = []
            messages: list[dict] = []
            for turn in range(3):
                messages = [*messages, *([_assistant(f"reply{turn}")] if turn else []), _user(f"u{turn + 1}")]
                status, body, _ = await env.chat("s-limit", messages)
                assert status == 200, body
                request_ids.append(body["id"])

            before_traces, before_stats = env.export_session(
                "s-limit", request_ids, require_routed_experts=True, return_stats=True
            )
            status4, body4, _ = await env.chat("s-limit", [*messages, _assistant("reply3"), _user("u4")])
            assert status4 == 500, body4
            error_text = body4.get("message") or body4.get("error") if isinstance(body4, dict) else body4
            assert "max_nodes" in str(error_text)

            after_traces, after_stats = env.export_session(
                "s-limit", request_ids, require_routed_experts=True, return_stats=True
            )
            assert after_traces[0]["input_ids"] == before_traces[0]["input_ids"]
            assert after_stats == before_stats
            assert env.ray.free_calls == []

    @_async_test
    async def test_unleased_nonempty_and_empty_replies_persist_tools_and_finish_reason(self, tmp_path):
        # 无租约模式下非空与 0-token 空回复均落盘 tools/finish_reason，partial 可带出 ToolTurn
        async with create_env(tmp_path, tokenizer_style="glm", leased=False) as env:
            env.backend.enqueue(
                FakeBackend.openai_reply(
                    "",
                    output_ids=A1,
                    logprobs=[-0.1, -0.2],
                    finish_reason="tool_calls",
                    tool_calls=[TOOL_CALL_WEATHER],
                )
            )
            env.backend.enqueue(
                FakeBackend.openai_reply("done", output_ids=A2, logprobs=[-0.3, -0.4], finish_reason="length")
            )
            assert (await env.chat("s_tools", [_user("u1")], tools=TOOLS_WEATHER))[0] == 200
            turn2 = [
                _user("u1"),
                {"role": "assistant", "content": "", "tool_calls": [TOOL_CALL_WEATHER]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            ]
            assert (await env.chat("s_tools", turn2, tools=TOOLS_WEATHER))[0] == 200
            trace_tools = env.export_partial_training_trace("s_tools", include_tool_turns=True)
            tool_turns = trace_tools["tool_turns"]
            assert len(tool_turns) == 2
            assert all(t.request_id == "" and t.declared_tools == frozenset({"get_weather"}) for t in tool_turns)
            assert [t.truncated for t in tool_turns] == [False, True]
            assert [lb for lb in trace_tools["labels"] if lb != IGN] == A1 + A2

            env.backend.enqueue(FakeBackend.openai_reply("", output_ids=[], logprobs=[], finish_reason="stop"))
            assert (await env.chat("s_empty", [_user("u_empty")], tools=TOOLS_WEATHER))[0] == 200
            trace_empty = env.export_partial_training_trace("s_empty", include_tool_turns=True)
            assert trace_empty["input_ids"] == env.backend.requests[2]["json"]["input_ids"]
            assert trace_empty["response_ids"] == [] and trace_empty["tool_turns"] == []
            assert all(lb == IGN for lb in trace_empty["labels"])

    @_async_test
    async def test_export_session_rejects_unleased_nodes_from_cross_weight_export(self, tmp_path):
        # 无租约节点可由 partial 导出，但 export_session 必须拒绝以防混入跨权训练会话
        async with create_env(tmp_path, tokenizer_style="glm", leased=False) as env:
            env.backend.enqueue(FakeBackend.openai_reply("a1", output_ids=A1, logprobs=[-0.1, -0.2]))
            assert (await env.chat("s_unleased", [_user("u1")]))[0] == 200
            partial = env.export_partial_training_trace("s_unleased")
            assert [lb for lb in partial["labels"] if lb != IGN] == A1
            try:
                result = env.export_session("s_unleased", None)
            except RuntimeError:
                pass
            else:
                assert isinstance(result, Failure)


class TestExportPipelineHTTP:
    """结构化旧导出、复用祖先回滚计费、保守回滚与策略位（picker/tie-break）黑盒测试。"""

    @_async_test
    async def test_structured_export_training_trace_with_tool_turns(self, tmp_path):
        # 结构化 export_training_trace(messages=..., tools=...) 不做截断掩码，length 工具轮产出 truncated=True
        async with create_env(tmp_path, leased=True) as env:
            env.backend.enqueue(FakeBackend.openai_reply("ok", output_ids=A1, logprobs=[-0.1, -0.2]))
            env.backend.enqueue(
                FakeBackend.openai_reply("cut", output_ids=A2, logprobs=[-0.1, -0.2], finish_reason="length")
            )
            st1, b1, _ = await env.chat("s-structured", [_user("u1")], tools=TOOLS_WEATHER)
            assert st1 == 200, b1
            r1 = b1["id"]
            second = [_user("u1"), _assistant("ok"), _user("u2")]
            st2, b2, _ = await env.chat("s-structured", second, tools=TOOLS_WEATHER)
            assert st2 == 200, b2
            r2 = b2["id"]

            full_messages = [*second, _assistant("cut")]
            trace = env.export_training_trace(
                "s-structured",
                messages=full_messages,
                tools=TOOLS_WEATHER,
                template_args=None,
                include_tool_turns=True,
            )
            assert [tok for tok in trace["labels"] if tok != IGN] == [*A1, *A2]
            assert [(t.request_id, t.truncated) for t in trace["tool_turns"]] == [(r1, False), (r2, True)]
            assert trace["tool_turns"][0].declared_tools == frozenset({"get_weather"})

            plain = env.export_training_trace(
                "s-structured",
                messages=full_messages,
                tools=TOOLS_WEATHER,
                template_args=None,
                include_tool_turns=False,
            )
            assert "tool_turns" not in plain

    @_async_test
    async def test_structured_export_training_trace_provenance(self, tmp_path):
        # 结构化 export_training_trace 传 expected_request_ids 精确校验 provenance 并输出 response_model_steps
        async with create_env(tmp_path, leased=True, model_step=6) as env:
            env.backend.enqueue(FakeBackend.openai_reply("a1", output_ids=A1, logprobs=[-0.1, -0.2]))
            env.backend.enqueue(FakeBackend.openai_reply("a2", output_ids=A2, logprobs=[-0.1, -0.2]))
            st1, b1, _ = await env.chat("s-prov", [_user("u1")])
            assert st1 == 200, b1
            r1 = b1["id"]
            second = [_user("u1"), _assistant("a1"), _user("u2")]
            st2, b2, _ = await env.chat("s-prov", second)
            assert st2 == 200, b2
            r2 = b2["id"]

            full_messages = [*second, _assistant("a2")]
            trace = env.export_training_trace(
                "s-prov",
                messages=full_messages,
                tools=None,
                template_args=None,
                expected_request_ids=[r1, r2],
            )
            assert trace["request_ids"] == [r1, r2]
            assert trace["response_model_steps"] == [6] * len(trace["response_ids"])
            for bad_expected in ([r2], [r2, r1], [r1, "missing-request", r2]):
                with pytest.raises(ValueError):
                    env.export_training_trace(
                        "s-prov",
                        messages=full_messages,
                        tools=None,
                        template_args=None,
                        expected_request_ids=bad_expected,
                    )

    @_async_test
    async def test_legacy_export_training_trace_multimodal_and_parallel_tool_sort(self, tmp_path):
        # 老 Loop 通过真实 HTTP 入库 GLM 并行工具结果 + 多模态图片后，
        # export_training_trace(messages=raw_messages, ...) 正确对称脱敏并排序匹配，返回完整 image_data。
        img_u = make_png_data_uri((220, 40, 40))
        img_a = make_png_data_uri((40, 220, 40))
        img_b = make_png_data_uri((40, 40, 220))
        parallel_calls = [
            {"id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"a"}'}},
            {"id": "call_b", "type": "function", "function": {"name": "get_weather", "arguments": '{"city":"b"}'}},
        ]
        async with create_env(
            tmp_path,
            tokenizer_style="glm",
            leased=True,
            multimodal_trace_image_token_id=IMG,
        ) as env:
            env.backend.enqueue(
                FakeBackend.openai_reply(
                    "",
                    tool_calls=parallel_calls,
                    output_ids=A1,
                    logprobs=[-0.1, -0.2],
                    prompt_token_ids=[11, IMG, IMG, 12],
                )
            )
            turn0_user = {
                "role": "user",
                "content": [
                    {"type": "text", "text": "check two cities"},
                    {"type": "image_url", "image_url": {"url": img_u}},
                ],
            }
            st1, b1, _ = await env.chat("s-legacy-mm", [turn0_user], tools=TOOLS_WEATHER)
            assert st1 == 200, b1
            r1 = b1["id"]

            turn0_assistant = b1["choices"][0]["message"]
            # 客户端按返回顺序乱序传回并行工具结果（call_b 在 call_a 前），且工具结果携带原始 data:image URL。
            turn1_req_messages = [
                turn0_user,
                turn0_assistant,
                {
                    "role": "tool",
                    "tool_call_id": "call_b",
                    "content": [{"type": "image_url", "image_url": {"url": img_b}}],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call_a",
                    "content": [{"type": "image_url", "image_url": {"url": img_a}}],
                },
            ]
            env.backend.enqueue(
                FakeBackend.openai_reply(
                    "both checked",
                    output_ids=A2,
                    logprobs=[-0.1, -0.2],
                    prompt_token_ids=[11, IMG, IMG, 12, *A1, 13, IMG, 14, IMG, 15],
                )
            )
            st2, b2, _ = await env.chat("s-legacy-mm", turn1_req_messages, tools=TOOLS_WEATHER)
            assert st2 == 200, b2
            r2 = b2["id"]

            raw_full_messages = [*turn1_req_messages, b2["choices"][0]["message"]]
            trace = env.export_training_trace(
                "s-legacy-mm",
                messages=raw_full_messages,
                tools=TOOLS_WEATHER,
                expected_request_ids=[r1, r2],
            )
            assert trace["request_ids"] == [r1, r2]
            assert [tok for tok in trace["labels"] if tok != IGN] == [*A1, *A2]
            assert trace["image_data"] == [img_u, img_a, img_b]
            assert trace["image_data_in_response"] is True

    @_async_test
    async def test_rollback_marked_reused_ancestor_billed_once(self, tmp_path):
        # 被替换但仍被另一保留叶复用的祖先只计费一次，不计入 rollback_dropped_tokens/request_ids
        # 示例: r1([u1]->a1)；r2([u1,u_alt]->a2)；r3([u1,a1,u_cont]->a3) 复用 r1 -> obs==sup==5, rb==0
        async with create_env(tmp_path, leased=True) as env:
            env.backend.enqueue(FakeBackend.openai_reply("a1", output_ids=A1, logprobs=[-0.1, -0.2]))
            env.backend.enqueue(FakeBackend.openai_reply("a2", output_ids=A2, logprobs=[-0.1, -0.2]))
            env.backend.enqueue(FakeBackend.openai_reply("a3", output_ids=A3, logprobs=[-0.1]))
            r1 = (await env.chat("s1", [_user("u1")]))[1]["id"]
            r2 = (await env.chat("s1", [_user("u1"), _user("u_alt")]))[1]["id"]
            r3 = (await env.chat("s1", [_user("u1"), _assistant("a1"), _user("u_cont")]))[1]["id"]

            traces, stats = env.export_session(
                "s1", [r1, r2, r3], enable_last_assistant_rollback=True, return_stats=True
            )
            assert len(traces) == 2
            by_leaf = {t["request_ids"][-1]: t for t in traces}
            assert [tok for tok in by_leaf[r3]["labels"] if tok != IGN] == [*A1, *A3]
            assert [tok for tok in by_leaf[r2]["labels"] if tok != IGN] == A2
            assert stats == {
                "observed_generated_tokens": 5,
                "supervised_tokens": 5,
                "dropped_generated_tokens": 0,
                "rollback_dropped_tokens": 0,
                "unpromoted_ancestor_tokens": 0,
                "truncated_masked_tokens": 0,
                "rollback_dropped_request_ids": [],
                "unpromoted_ancestor_request_ids": [],
            }

    @_async_test
    async def test_rollback_skips_merged_user_trailing_system_and_root_rewrite(self, tmp_path):
        # 保守回滚边界：合并既有 user、在末尾 system 前插 user 与首轮根改写均保守跳过不误撤，截断叶由掩码置 IGN
        cases = [
            (
                "merged_user",
                [_user("task")],
                [_user("task\nplease continue"), _user("feedback")],
            ),
            (
                "before_trailing_system",
                [{"role": "system", "content": "env"}, _user("task"), {"role": "system", "content": "sys_env"}],
                [
                    {"role": "system", "content": "env"},
                    _user("task"),
                    _user("reminder"),
                    {"role": "system", "content": "sys_env"},
                ],
            ),
            (
                "root_rewrite",
                [_user("task")],
                [_user("task v2 with a rewritten root prompt and extra reminder text")],
            ),
        ]
        for name, first_msgs, second_msgs in cases:
            async with create_env(tmp_path / name, leased=True) as env:
                env.backend.enqueue(
                    FakeBackend.openai_reply("cut", output_ids=A1, logprobs=[-0.1, -0.2], finish_reason="length")
                )
                env.backend.enqueue(FakeBackend.openai_reply("ok", output_ids=A2, logprobs=[-0.1, -0.2]))
                r1 = (await env.chat("s1", first_msgs))[1]["id"]
                r2 = (await env.chat("s1", second_msgs))[1]["id"]
                traces, stats = env.export_session(
                    "s1",
                    [r1, r2],
                    enable_last_assistant_rollback=True,
                    mask_truncated_turns=True,
                    return_stats=True,
                )
                assert len(traces) == 2, name
                by_leaf = {t["request_ids"][-1]: t for t in traces}
                assert by_leaf[r1]["finish_reason"] == "length"
                assert by_leaf[r1]["labels"] == [IGN] * len(by_leaf[r1]["input_ids"])
                assert [tok for tok in by_leaf[r2]["labels"] if tok != IGN] == A2
                assert stats["supervised_tokens"] == len(A2)
                assert stats["truncated_masked_tokens"] == len(A1)
                assert stats["rollback_dropped_tokens"] == 0
                assert stats["rollback_dropped_request_ids"] == []

    @_async_test
    async def test_custom_picker_rejects_duplicate_or_unknown_leaf(self, tmp_path):
        # 自定义 picker 仅允许返回原叶集合的无重复纯子集，重复叶或未知对象显式抛 ValueError
        async with create_env(tmp_path, leased=True) as env:
            env.backend.enqueue(FakeBackend.openai_reply("a1", output_ids=A1, logprobs=[-0.1, -0.2]))
            env.backend.enqueue(FakeBackend.openai_reply("a2", output_ids=A2, logprobs=[-0.1, -0.2]))
            r1 = (await env.chat("s-pick", [_user("u1")]))[1]["id"]
            r2 = (await env.chat("s-pick", [_user("u2")]))[1]["id"]

            good = env.export_session("s-pick", [r1, r2], picker=lambda leaves, _forest: [leaves[-1]])
            assert len(good) == 1 and good[0]["request_ids"][-1] == r2
            with pytest.raises(ValueError):
                env.export_session("s-pick", [r1, r2], picker=lambda leaves, _forest: [leaves[0], leaves[0]])
            with pytest.raises(ValueError):
                env.export_session("s-pick", [r1, r2], picker=lambda _leaves, _forest: [object()])

    @_async_test
    async def test_clean_leaf_first_tie_break_orders_same_depth_leaves(self, tmp_path):
        # 同深度 early length 叶与 late stop 叶共享祖先时，默认按 seq 先 Claim，开启 clean_leaf_first_tie_break 优先干净叶
        async with create_env(tmp_path, leased=True) as env:
            env.backend.enqueue(FakeBackend.openai_reply("base", output_ids=A1, logprobs=[-0.1, -0.2]))
            env.backend.enqueue(
                FakeBackend.openai_reply("cut", output_ids=A2, logprobs=[-0.1, -0.2], finish_reason="length")
            )
            env.backend.enqueue(FakeBackend.openai_reply("keep", output_ids=A3, logprobs=[-0.1]))
            r1 = (await env.chat("s-tie", [_user("u1")]))[1]["id"]
            r2 = (await env.chat("s-tie", [_user("u1"), _assistant("base"), _user("cut")]))[1]["id"]
            r3 = (await env.chat("s-tie", [_user("u1"), _assistant("base"), _user("keep")]))[1]["id"]

            default_traces, default_stats = env.export_session(
                "s-tie", [r1, r2, r3], clean_leaf_first_tie_break=False, return_stats=True
            )
            default_by_leaf = {t["request_ids"][-1]: t for t in default_traces}
            offset = len(default_by_leaf[r2]["prompt_ids"])
            assert default_by_leaf[r2]["labels"][offset : offset + len(A1)] == A1
            assert default_by_leaf[r3]["labels"][offset : offset + len(A1)] == [IGN, IGN]

            clean_traces, clean_stats = env.export_session(
                "s-tie", [r1, r2, r3], clean_leaf_first_tie_break=True, return_stats=True
            )
            clean_by_leaf = {t["request_ids"][-1]: t for t in clean_traces}
            offset = len(clean_by_leaf[r3]["prompt_ids"])
            assert clean_by_leaf[r3]["labels"][offset : offset + len(A1)] == A1
            assert clean_by_leaf[r2]["labels"] == [IGN] * len(clean_by_leaf[r2]["input_ids"])
            assert clean_stats["supervised_tokens"] == default_stats["supervised_tokens"] == 3
            assert clean_stats["truncated_masked_tokens"] == len(A2)
            assert (
                clean_stats["observed_generated_tokens"]
                == clean_stats["supervised_tokens"]
                + clean_stats["truncated_masked_tokens"]
                + clean_stats["rollback_dropped_tokens"]
                + clean_stats["unpromoted_ancestor_tokens"]
            )


class TestProtocolAndMultimodalRejectionHTTP:
    """protocol_adapter 终态/非有限 logprob 门禁与 J-15 多模态预生成 400 安全边界黑盒测试。"""

    @_async_test
    async def test_anthropic_pause_turn_fail_closed_and_gate_released(self, tmp_path):
        # Anthropic stop_reason="pause_turn" 全链路统一 fail-closed 返 500、零落盘且不留空壳会话
        async with create_env(tmp_path / "leased", leased=True) as env:
            env.backend.enqueue(
                FakeBackend.anthropic_reply(text="a1", output_ids=[21], logprobs=[-0.1], stop_reason="pause_turn")
            )
            status, body, _ = await env.anthropic("s1", USER_MESSAGE)
            assert status == 500 and body.get("type") == "error"
            _assert_no_committed_trace(env, "s1")
            assert await env.store.list_sessions.remote() == []
            snapshot = env.server.request_gate.snapshot()
            assert snapshot["open"] is False and bool(snapshot["failures"]) and bool(snapshot["active"])

        async with create_env(tmp_path / "unleased", leased=False) as env:
            env.backend.enqueue(
                FakeBackend.anthropic_reply(text="a2", output_ids=[21], logprobs=[-0.1], stop_reason="pause_turn")
            )
            status, body, _ = await env.anthropic("s1", USER_MESSAGE)
            assert status == 500 and body.get("type") == "error"
            _assert_no_committed_trace(env, "s1")
            assert await env.store.list_sessions.remote() == []

        async with create_env(tmp_path / "control", leased=True) as env:
            env.backend.enqueue(
                FakeBackend.anthropic_reply(text="a2", output_ids=[22], logprobs=[-0.1], stop_reason="end_turn")
            )
            status, body, _ = await env.anthropic("s1", USER_MESSAGE)
            assert status == 200, body
            traces = env.export_session("s1", [body["id"]])
            assert len(traces) == 1 and traces[0]["response_ids"] == [22]

    @_async_test
    async def test_nonfinite_output_logprobs_fail_closed(self, tmp_path):
        # 非流式 200 响应 output_token_logprobs 含 NaN/Inf/-Inf 时 HTTP 500 且零落盘
        for name, bad_value in (("nan", float("nan")), ("inf", float("inf")), ("neg_inf", float("-inf"))):
            async with create_env(tmp_path / name, leased=True) as env:
                env.backend.enqueue(
                    {
                        "id": "backend-nonfinite",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "fake-model",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": "a"},
                                "finish_reason": "stop",
                                "output_ids": [21],
                                "output_token_logprobs": [[bad_value, 21]],
                            }
                        ],
                    }
                )
                status, body, _ = await env.chat(f"s-{name}", USER_MESSAGE)
                assert status == 500, (name, body)
                _assert_no_committed_trace(env, f"s-{name}")

    @_async_test
    async def test_j15_anthropic_multimodal_400_rejection_does_not_poison_gate(self, tmp_path):
        # J-15（Anthropic）：多模态请求收到纯文本引擎预生成 400 拒收安全结算、不毒化门控，后续纯文本会话正常 200
        b64_png = make_png_data_uri("red").split(",", 1)[1]
        obs_dir = tmp_path / "obs"
        async with create_env(tmp_path, leased=True, observation_dir=str(obs_dir), run_id="j15-anth") as env:
            env.backend.enqueue((400, dict(ANTHROPIC_MULTIMODAL_ERROR)))
            env.backend.enqueue(
                FakeBackend.anthropic_reply(
                    content_blocks=[{"type": "text", "text": "healthy"}], output_ids=A1, stop_reason="end_turn"
                )
            )
            status, body, _ = await env.anthropic(
                "s1", _anthropic_multimodal_messages(b64_png), tools=TOOLS_ANTHROPIC_READ
            )
            assert status == 400 and body == ANTHROPIC_MULTIMODAL_ERROR
            _assert_no_committed_trace(env, "s1")
            event = _model_request_data(obs_dir, "s1")
            assert event.get("backend_ended") is True and event.get("trace_committed") is False
            snapshot = env.server.request_gate.snapshot()
            assert snapshot["failures"] == {} and snapshot["active"] == [] and snapshot["open"] is True
            await env.server.request_gate.finish_agent_session("s1", 2.0)

            status2, body2, _ = await env.anthropic("s2", [{"role": "user", "content": "plain text"}])
            assert status2 == 200, body2
            assert len(env.export_session("s2", [body2["id"]])) == 1

    @_async_test
    async def test_j15_openai_multimodal_400_rejection_settles_gate(self, tmp_path):
        # J-15（OpenAI）：带 image_url 的多模态请求收到同文案预生成 400 安全结算且后续会话正常
        obs_dir = tmp_path / "obs"
        async with create_env(tmp_path, leased=True, observation_dir=str(obs_dir), run_id="j15-oai") as env:
            env.backend.enqueue((400, dict(OPENAI_MULTIMODAL_ERROR)))
            env.backend.enqueue(FakeBackend.openai_reply("healthy", output_ids=A1, finish_reason="stop"))
            mm_messages = [
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": make_png_data_uri("blue")}}]}
            ]
            status, body, _ = await env.chat("s1", mm_messages)
            assert status == 400 and body == OPENAI_MULTIMODAL_ERROR
            _assert_no_committed_trace(env, "s1")
            event = _model_request_data(obs_dir, "s1")
            assert event.get("backend_ended") is True and event.get("trace_committed") is False
            snapshot = env.server.request_gate.snapshot()
            assert snapshot["failures"] == {} and snapshot["active"] == [] and snapshot["open"] is True
            await env.server.request_gate.finish_agent_session("s1", 2.0)

            status2, body2, _ = await env.chat("s2", [_user("plain text")])
            assert status2 == 200, body2
            assert len(env.export_session("s2", [body2["id"]])) == 1

    @_async_test
    async def test_j15_non_multimodal_and_unknown_400_remain_fail_closed(self, tmp_path):
        # J-15 白名单安全边界：纯文本同文案、未知文案、多行 traceback 一律保持 fail-closed 毒化门控
        b64_png = make_png_data_uri("red").split(",", 1)[1]
        cases = [
            ("plain_anthropic", "anthropic", False, MULTIMODAL_UNSUPPORTED),
            ("plain_openai", "openai", False, MULTIMODAL_UNSUPPORTED),
            ("unknown_anthropic_multimodal", "anthropic", True, "unexpected engine failure"),
            ("multiline_anthropic_multimodal", "anthropic", True, f"{MULTIMODAL_UNSUPPORTED}\nTraceback: ..."),
        ]
        for name, protocol, multimodal, message in cases:
            obs_dir = tmp_path / name / "obs"
            async with create_env(
                tmp_path / name, leased=True, observation_dir=str(obs_dir), run_id=f"j15-{name}"
            ) as env:
                if protocol == "anthropic":
                    expected_error = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
                    env.backend.enqueue((400, expected_error))
                    if multimodal:
                        status, body, _ = await env.anthropic(
                            "s1", _anthropic_multimodal_messages(b64_png), tools=TOOLS_ANTHROPIC_READ
                        )
                    else:
                        status, body, _ = await env.anthropic("s1", [{"role": "user", "content": "plain text"}])
                else:
                    expected_error = {
                        "object": "error",
                        "type": "invalid_request_error",
                        "code": 400,
                        "message": message,
                    }
                    env.backend.enqueue((400, expected_error))
                    msgs = (
                        [
                            {
                                "role": "user",
                                "content": [{"type": "image_url", "image_url": {"url": make_png_data_uri("blue")}}],
                            }
                        ]
                        if multimodal
                        else [_user("plain text")]
                    )
                    status, body, _ = await env.chat("s1", msgs)

                assert status == 400 and body == expected_error, name
                _assert_no_committed_trace(env, "s1")
                event = _model_request_data(obs_dir, "s1")
                assert event.get("backend_ended") is False and event.get("trace_committed") is False
                assert env.server.request_gate.snapshot()["failures"], name
                with pytest.raises(RuntimeError, match="MODEL_UNSETTLED") as exc_info:
                    await env.server.request_gate.finish_agent_session("s1", 2.0)
                assert not isinstance(exc_info.value, ModelSettlementError), (name, exc_info.value)

    @_async_test
    async def test_glm_malformed_non_dict_messages_returns_400_without_forwarding(self, tmp_path):
        # F2：GLM 重排模板收到非 dict 元素、非 list、None 或缺失 messages 时均返 HTTP 400 且后端 0 请求，不退化 500。
        # 示例:
        #   messages=["not-a-dict"] / "not-a-list" / None -> HTTP 400 (invalid_request_error), backend 0 请求
        #   缺 messages 键                                -> HTTP 400, backend 0 请求
        async with create_env(tmp_path, tokenizer_style="glm", leased=True) as env:
            for sid, payload in (
                ("s-elem", {"session_id": "s-elem", "messages": ["not-a-dict"]}),
                ("s-str", {"session_id": "s-str", "messages": "not-a-list"}),
                ("s-none", {"session_id": "s-none", "messages": None}),
            ):
                status, body, _ = await env.post("/v1/chat/completions", payload)
                assert status == 400, (sid, body)
                assert body.get("type") == "invalid_request_error", (sid, body)

            status_missing, body_missing, _ = await env.post("/v1/chat/completions", {"session_id": "s-missing"})
            assert status_missing == 400, body_missing
            assert env.backend.requests == []
            assert env.server.request_gate.snapshot()["failures"] == {}

            # 校验异常请求未毒化门控，后续正常请求仍 200 落盘。
            env.backend.enqueue(FakeBackend.openai_reply("healthy", output_ids=A1, logprobs=[-0.1, -0.2]))
            st_ok, body_ok, _ = await env.chat("s-ok", [_user("hi")])
            assert st_ok == 200, body_ok
            assert len(env.export_session("s-ok", [body_ok["id"]])) == 1

    @_async_test
    async def test_multimodal_incremental_r3_rejects_unrouted_parent_prefix(self, tmp_path):
        # F3：多模态续轮命中 prefix_routed=False 的父前缀却携带增量 routed_experts_start_len > 0 时拒绝写入且零脏节点。
        # 示例:
        #   Turn 1 无 R3 落盘 (prefix_len=5, prefix_routed=False)
        #   Turn 2 命中该父节点并传入 routed_experts_start_len=4 -> 抛 ValueError(prefix_routed=False) 且不落盘
        async with create_env(
            tmp_path,
            tokenizer_style="glm",
            leased=True,
            enable_return_routed_experts=False,
            supports_routed_experts_start_len=True,
            multimodal_trace_image_token_id=IMG,
        ) as env:
            red = make_png_data_uri("red")
            turn1_prompt = [10, IMG, 11]
            env.backend.enqueue(
                FakeBackend.openai_reply(
                    "a1",
                    output_ids=A1,
                    logprobs=[-0.1, -0.2],
                    prompt_token_ids=turn1_prompt,
                )
            )
            first_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "what"},
                        {"type": "image_url", "image_url": {"url": red}},
                    ],
                }
            ]
            st1, b1, _ = await env.chat("s-mm-unrouted", first_messages)
            assert st1 == 200, b1
            r1 = b1["id"]

            second_messages = [*first_messages, _assistant("a1"), _user("more")]
            req2 = {"session_id": "s-mm-unrouted", "messages": second_messages}
            state: dict = {}
            worker_req2 = await env.server.on_request(req2, FMT_OPENAI, request_state=state)
            prepared = state["prepared"]
            assert prepared.parent_seq == 0
            assert prepared.prefix_routed is False
            assert "routed_experts_start_len" not in worker_req2

            expected_start = len(turn1_prompt) + len(A1) - 1
            turn2_prompt = [*turn1_prompt, *A1, 12, 13]
            resp2 = FakeBackend.openai_reply(
                "a2",
                output_ids=A2,
                logprobs=[-0.1, -0.2],
                prompt_token_ids=turn2_prompt,
            )
            with pytest.raises(
                ValueError,
                match=r"Incremental R3 requires an unchanged, complete multimodal trace prefix.*prefix_routed=False",
            ):
                await env.server.on_response(
                    resp2,
                    FMT_OPENAI,
                    req2,
                    routed_experts_start_len=expected_start,
                    lease=RequestLease("r2-bad", "s-mm-unrouted", 1, 0),
                    is_multimodal=True,
                    prepared=prepared,
                )

            # 拒写后零脏节点落盘：仅保留 Turn 1。
            assert env.export_partial_training_trace("s-mm-unrouted")["response_ids"] == A1
            traces = env.export_session("s-mm-unrouted", [r1])
            assert len(traces) == 1 and traces[0]["request_ids"] == [r1]
            missing = env.export_session("s-mm-unrouted", [r1, "r2-bad"])
            assert isinstance(missing, Failure) and missing.code == "TRACE_INCOMPLETE"

            # 对照组：routed_experts_start_len=0 时正常续写并挂载到同一父节点。
            await env.server.on_response(
                resp2,
                FMT_OPENAI,
                req2,
                routed_experts_start_len=0,
                lease=RequestLease("r2-ok", "s-mm-unrouted", 1, 0),
                is_multimodal=True,
                prepared=prepared,
            )
            merged = env.export_session("s-mm-unrouted", [r1, "r2-ok"])
            assert len(merged) == 1 and merged[0]["request_ids"] == [r1, "r2-ok"]
