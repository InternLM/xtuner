"""SessionServer 黑盒 HTTP 验收测试：MessageMatcher、TurnCodec 与 J-14 回归。

全部用例仅通过真实 ``SessionServer``、真实 localhost HTTP、``FakeBackend`` 与公开
``RolloutConfig`` / ``SessionServer`` / ``RolloutTraceStore`` 边界验证可观测行为。

- TestClaudeCodeMatcherHTTP
  - test_claude_code_key_order_flip_preserves_branch_and_strict_branches_unknown_raises
  - test_write_key_order_flip_with_rollback_only_drops_truncated_leaf
  - test_claude_code_single_json_decode_unicode_boundary
  - test_claude_code_still_branches_on_semantic_or_nonfinite_args
  - test_schema_default_and_whitespace_content_boundary
- TestTurnCodecHTTP
  - test_anthropic_multiblock_contiguous_trailing_stop_words_stripped
  - test_incremental_r3_shape_error_has_dimensions_and_zero_landing
- TestJ14MatcherAndObservationHTTP
  - test_j14_duplicate_json_keys_reflexivity_and_mutation_rejection
  - test_j14_qwen_anthropic_dropped_whitespace_text_block_stays_single_leaf
  - test_j14_rollout_config_and_get_store_matcher_fail_fast
  - test_j14_model_request_observation_records_parent_seq_and_mismatch_reason
"""

from __future__ import annotations

import asyncio
import functools
import inspect
import json
from typing import Any

import pytest
import ray

from xtuner.v1.rl.rollout import trace_store as ts
from xtuner.v1.rl.rollout.session_server import SessionServer, SessionServerActor
from xtuner.v1.rl.rollout.worker import RolloutConfig

from .harness import (
    A1,
    A2,
    A3,
    EOS,
    FAKE_BACKEND_RECORD_KEY,
    USR,
    FakeBackend,
    FakeRayBoundary,
    LocalRayStoreProxy,
    create_env,
    make_routed_experts,
)


def _async_test(fn):
    """不依赖 pytest-asyncio，直接以 asyncio.run 执行异步黑盒测试。"""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return asyncio.run(fn(*args, **kwargs))

    return wrapper


TOOLS_PARALLEL = [
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Run a shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
]

TOOLS_EDIT_WRITE = [
    {
        "type": "function",
        "function": {
            "name": "Edit",
            "description": "Edit a file",
            "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {"type": "string"},
                    "old_string": {"type": "string"},
                    "new_string": {"type": "string"},
                    "replace_all": {"type": "boolean", "default": False},
                },
                "required": ["file_path", "old_string", "new_string"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Write",
            "description": "Write a file",
            "parameters": {
                "type": "object",
                "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["file_path", "content"],
            },
        },
    },
]

TOOLS_J14_OPENAI = [
    TOOLS_PARALLEL[0],
    {
        "type": "function",
        "function": {
            "name": "Calc",
            "description": "Evaluate a value",
            "parameters": {"type": "object", "properties": {"val": {"type": "number"}}, "required": ["val"]},
        },
    },
]

TOOLS_ANTHROPIC_BASH = [
    {
        "name": "Bash",
        "description": "Run a shell command",
        "input_schema": {"type": "object", "properties": {"cmd": {"type": "string"}}, "required": ["cmd"]},
    }
]


def _user(content: str) -> dict:
    return {"role": "user", "content": content}


def _tool(call_id: str, content: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _call(call_id: str, name: str, arguments: str) -> dict:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _assistant(content: str = "", *, tool_calls: list | None = None) -> dict:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return msg


async def _run_two_turn_tool_echo(
    env,
    session_id: str,
    *,
    tools: list[dict],
    tool_name: str,
    raw_args: str,
    echo_args: str,
    output1=(21, 22),
    output2=(23, 24),
    raw_content: str = "",
    echo_content: str = "",
):
    out1, out2 = list(output1), list(output2)
    env.backend.enqueue(
        FakeBackend.openai_reply(
            raw_content,
            output_ids=out1,
            finish_reason="tool_calls",
            tool_calls=[_call("c1", tool_name, raw_args)],
        )
    )
    env.backend.enqueue(FakeBackend.openai_reply("done", output_ids=out2, finish_reason="stop"))
    u1 = _user("u1")
    st1, b1, _ = await env.chat(session_id, [u1], tools=tools)
    assert st1 == 200, b1
    r1 = b1["id"]
    msgs2 = [u1, _assistant(echo_content, tool_calls=[_call("c1", tool_name, echo_args)]), _tool("c1", "ok")]
    st2, b2, _ = await env.chat(session_id, msgs2, tools=tools)
    assert st2 == 200, b2
    return r1, b2["id"], out1, out2


class TestClaudeCodeMatcherHTTP:
    """ClaudeCode 只读宽松匹配器端到端前缀复用与安全分叉边界。"""

    @_async_test
    async def test_claude_code_key_order_flip_preserves_branch_and_strict_branches_unknown_raises(self, tmp_path):
        # claude_code 下 Edit JSON 键序翻转命中同枝且不改写原采样 output_ids；strict 分叉 2 叶；未知别名抛 ValueError
        raw_args = '{"file_path":"x.py","old_string":"a","new_string":"b"}'
        echo_args = '{"old_string":"a","file_path":"x.py","new_string":"b"}'
        async with create_env(
            tmp_path / "cc", tokenizer_style="glm", leased=True, store_kwargs={"matcher": "claude_code"}
        ) as env:
            r1, r2, out1, out2 = await _run_two_turn_tool_echo(
                env, "s1", tools=TOOLS_EDIT_WRITE, tool_name="Edit", raw_args=raw_args, echo_args=echo_args
            )
            f1 = env.backend.requests[0]["json"]
            f2 = env.backend.requests[1]["json"]
            assert f2["input_ids"][: len(f1["input_ids"]) + len(out1)] == f1["input_ids"] + out1
            traces = env.export_session("s1", [r1, r2])
            assert len(traces) == 1
            assert traces[0]["input_ids"] == f2["input_ids"] + out2
            assert traces[0]["response_ids"][: len(out1)] == out1
            assert env.get_turn_tokens("s1", r1)["output_ids"] == out1

        async with create_env(
            tmp_path / "strict", tokenizer_style="glm", leased=True, store_kwargs={"matcher": "strict"}
        ) as env:
            _, _, out1, _ = await _run_two_turn_tool_echo(
                env, "s1", tools=TOOLS_EDIT_WRITE, tool_name="Edit", raw_args=raw_args, echo_args=echo_args
            )
            f1 = env.backend.requests[0]["json"]
            f2 = env.backend.requests[1]["json"]
            assert f2["input_ids"][: len(f1["input_ids"]) + len(out1)] != f1["input_ids"] + out1
            assert len(env.export_session("s1")) == 2

        with pytest.raises(ValueError):
            async with create_env(
                tmp_path / "unknown", tokenizer_style="glm", leased=True, store_kwargs={"matcher": "unknown_mode"}
            ):
                pass

    @_async_test
    async def test_write_key_order_flip_with_rollback_only_drops_truncated_leaf(self, tmp_path):
        # claude_code 下 Write 键序翻转与真实截断回滚并存时，回滚仅撤回截断叶、不误撤键序等价枝
        c_raw = _call("c1", "Write", '{"file_path":"f","content":"x"}')
        c_echo = _call("c1", "Write", '{"content":"x","file_path":"f"}')
        out1, out2, out3, out_trunc, out_rep = [21, 22], [23], [25], [26], [27]
        async with create_env(
            tmp_path, tokenizer_style="glm", leased=True, store_kwargs={"matcher": "claude_code"}
        ) as env:
            env.backend.enqueue(
                FakeBackend.openai_reply("", output_ids=out1, finish_reason="tool_calls", tool_calls=[c_raw])
            )
            env.backend.enqueue(FakeBackend.openai_reply("ok1", output_ids=out2, finish_reason="stop"))
            env.backend.enqueue(FakeBackend.openai_reply("ok2", output_ids=out3, finish_reason="stop"))
            env.backend.enqueue(FakeBackend.openai_reply("truncated", output_ids=out_trunc, finish_reason="length"))
            env.backend.enqueue(FakeBackend.openai_reply("done", output_ids=out_rep, finish_reason="stop"))

            u1, u2 = _user("u1"), _user("u2")
            r1 = (await env.chat("s1", [u1], tools=TOOLS_EDIT_WRITE))[1]["id"]
            r2 = (
                await env.chat(
                    "s1", [u1, _assistant("", tool_calls=[c_raw]), _tool("c1", "ok")], tools=TOOLS_EDIT_WRITE
                )
            )[1]["id"]
            r3 = (
                await env.chat(
                    "s1", [u1, _assistant("", tool_calls=[c_echo]), _tool("c1", "ok")], tools=TOOLS_EDIT_WRITE
                )
            )[1]["id"]
            r4 = (await env.chat("s1", [u2]))[1]["id"]
            r5 = (await env.chat("s1", [u2, _assistant("replacement answer")]))[1]["id"]

            f1 = env.backend.requests[0]["json"]
            f3 = env.backend.requests[2]["json"]
            assert f3["input_ids"][: len(f1["input_ids"]) + len(out1)] == f1["input_ids"] + out1

            traces, stats = env.export_session(
                "s1", [r1, r2, r3, r4, r5], enable_last_assistant_rollback=True, return_stats=True
            )
            assert {t["request_ids"][-1] for t in traces} == {r2, r3, r5}
            r3_trace = next(t for t in traces if t["request_ids"][-1] == r3)
            assert r3_trace["request_ids"] == [r1, r3] and r3_trace["response_ids"][: len(out1)] == out1
            assert stats["rollback_dropped_request_ids"] == [r4]
            assert stats["rollback_dropped_tokens"] == len(out_trunc)
            assert stats["supervised_tokens"] == len(out1) + len(out2) + len(out3) + len(out_rep)

    @_async_test
    async def test_claude_code_single_json_decode_unicode_boundary(self, tmp_path):
        # claude_code 严格单层 json.loads：外层 Unicode 转义等价复用同枝；内层双转义字面量必须分叉
        async with create_env(
            tmp_path, tokenizer_style="glm", leased=True, store_kwargs={"matcher": "claude_code"}
        ) as env:
            r1, r2, out1, _ = await _run_two_turn_tool_echo(
                env,
                "s_outer",
                tools=TOOLS_PARALLEL,
                tool_name="Bash",
                raw_args=r'{"x":"caf\u00e9"}',
                echo_args='{"x":"café"}',
            )
            f1, f2 = env.backend.requests[0]["json"], env.backend.requests[1]["json"]
            assert f2["input_ids"][: len(f1["input_ids"]) + len(out1)] == f1["input_ids"] + out1
            assert len(env.export_session("s_outer", [r1, r2])) == 1

            _, _, out1, _ = await _run_two_turn_tool_echo(
                env,
                "s_inner",
                tools=TOOLS_PARALLEL,
                tool_name="Bash",
                raw_args=r'{"x":"caf\\u00e9"}',
                echo_args='{"x":"café"}',
            )
            f1, f2 = env.backend.requests[2]["json"], env.backend.requests[3]["json"]
            assert f2["input_ids"][: len(f1["input_ids"]) + len(out1)] != f1["input_ids"] + out1
            assert len(env.export_session("s_inner")) == 2

    @_async_test
    async def test_claude_code_still_branches_on_semantic_or_nonfinite_args(self, tmp_path):
        # claude_code 下 Bash 删 cd、命令空白变化、参数值改写、NaN/Inf 仍必须分叉为 2 叶
        variants = [
            ("Bash", '{"command":"cd /tmp && ls"}', '{"command":"ls"}'),
            ("Bash", '{"command":"ls -la"}', '{"command":"ls  -la"}'),
            ("Edit", '{"old_string":"a","new_string":"b"}', '{"old_string":"a","new_string":"c"}'),
            ("Edit", '{"x": NaN}', '{"x": 0}'),
            ("Edit", '{"x": Infinity}', '{"x": 0}'),
        ]
        async with create_env(
            tmp_path, tokenizer_style="glm", leased=True, store_kwargs={"matcher": "claude_code"}
        ) as env:
            for idx, (tool_name, raw_args, echo_args) in enumerate(variants):
                sid = f"cc_{idx}"
                await _run_two_turn_tool_echo(
                    env,
                    sid,
                    tools=TOOLS_EDIT_WRITE + TOOLS_PARALLEL,
                    tool_name=tool_name,
                    raw_args=raw_args,
                    echo_args=echo_args,
                )
                assert len(env.export_session(sid)) == 2, (tool_name, raw_args, echo_args)

    @_async_test
    async def test_schema_default_and_whitespace_content_boundary(self, tmp_path):
        # claude_code 放行 Edit.replace_all=false 默认值折叠与助手纯空白正文（1 叶）；replace_all=true 分叉 2 叶
        async with create_env(
            tmp_path, tokenizer_style="glm", leased=True, store_kwargs={"matcher": "claude_code"}
        ) as env:
            r1, r2, out1, _ = await _run_two_turn_tool_echo(
                env,
                "s_eq",
                tools=TOOLS_EDIT_WRITE,
                tool_name="Edit",
                raw_args='{"file_path":"x.py","old_string":"a","new_string":"b"}',
                echo_args='{"file_path":"x.py","old_string":"a","new_string":"b","replace_all":false}',
                raw_content="",
                echo_content="  \n",
            )
            f1, f2 = env.backend.requests[0]["json"], env.backend.requests[1]["json"]
            assert f2["input_ids"][: len(f1["input_ids"]) + len(out1)] == f1["input_ids"] + out1
            assert len(env.export_session("s_eq", [r1, r2])) == 1

            await _run_two_turn_tool_echo(
                env,
                "s_true",
                tools=TOOLS_EDIT_WRITE,
                tool_name="Edit",
                raw_args='{"file_path":"x.py","old_string":"a","new_string":"b"}',
                echo_args='{"file_path":"x.py","old_string":"a","new_string":"b","replace_all":true}',
            )
            assert len(env.export_session("s_true")) == 2


class TestTurnCodecHTTP:
    """TurnCodec Anthropic 多文本块跨块停机符剥离与 R3 增量形状诊断黑盒测试。"""

    @_async_test
    async def test_anthropic_multiblock_contiguous_trailing_stop_words_stripped(self, tmp_path):
        # Anthropic 多 text block 尾部连续停机符跨块剥空后继续向前剥离，次轮回显命中 1 叶且保留真实 output_ids
        async with create_env(tmp_path, tokenizer_style="glm", leased=True) as env:
            env.backend.enqueue(
                FakeBackend.anthropic_reply(
                    content_blocks=[
                        {"type": "text", "text": "a<|observation|>"},
                        {"type": "text", "text": "<|user|>"},
                    ],
                    output_ids=[21, USR],
                    logprobs=[-0.1, -0.2],
                    stop_reason="end_turn",
                )
            )
            env.backend.enqueue(
                FakeBackend.anthropic_reply(
                    text="ok", output_ids=[31, EOS], logprobs=[-0.3, -0.4], stop_reason="end_turn"
                )
            )
            st1, b1, _ = await env.anthropic("s1", [{"role": "user", "content": "u1"}])
            assert st1 == 200, b1
            joined = "".join(blk.get("text", "") for blk in b1.get("content", []) if blk.get("type") == "text")
            assert joined == "a", b1
            msgs2 = [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": [{"type": "text", "text": "a"}]},
                {"role": "user", "content": "u2"},
            ]
            st2, b2, _ = await env.anthropic("s1", msgs2)
            assert st2 == 200, b2
            traces, stats = env.export_session("s1", [b1["id"], b2["id"]], return_stats=True)
            assert len(traces) == 1 and stats["supervised_tokens"] == 4

    @_async_test
    async def test_incremental_r3_shape_error_has_dimensions_and_zero_landing(self, tmp_path):
        # 增量 R3 形状失配返 500，异常消息包含 actual/expected/start_len 维度且第 2 轮零落盘
        async with create_env(
            tmp_path,
            tokenizer_style="glm",
            leased=True,
            enable_return_routed_experts=True,
            supports_routed_experts_start_len=True,
        ) as env:
            out1, out2 = [21, 22], [23, 24]

            def turn1_responder(request):
                body = request[FAKE_BACKEND_RECORD_KEY]["json"]
                routes = make_routed_experts(len(body["input_ids"]) + len(out1), start_len=0, seed=3)
                return FakeBackend.openai_reply(
                    "a1", output_ids=out1, logprobs=[-0.1, -0.2], finish_reason="stop", routed_experts=routes
                )

            def turn2_bad_shape(_request):
                return FakeBackend.openai_reply(
                    "a2",
                    output_ids=out2,
                    logprobs=[-0.1, -0.2],
                    finish_reason="stop",
                    routed_experts=[[[1, 2], [3, 4]]],
                )

            env.backend.enqueue(turn1_responder)
            env.backend.enqueue(turn2_bad_shape)
            st1, b1, _ = await env.chat("s1", [_user("u1")])
            assert st1 == 200, b1
            r1 = b1["id"]
            f1 = env.backend.requests[0]["json"]
            st2, b2, _ = await env.chat("s1", [_user("u1"), _assistant("a1"), _user("u2")])
            assert st2 == 500, b2
            f2 = env.backend.requests[1]["json"]
            start_len = f2["routed_experts_start_len"]
            assert start_len == len(f1["input_ids"]) + len(out1) - 1
            expected_rows = (len(f2["input_ids"]) + len(out2) - 1) - start_len
            message = b2.get("message", "") if isinstance(b2, dict) else str(b2)
            assert (
                "actual=1" in message
                and f"expected={expected_rows}" in message
                and f"start_len={start_len}" in message
            )
            traces = env.export_session("s1", [r1])
            assert len(traces) == 1 and traces[0]["response_ids"] == out1
            assert len(env.export_session("s1")) == 1


class TestJ14MatcherAndObservationHTTP:
    """J-14 回归：重复键/NaN 自反性、Anthropic 空白块丢弃、配置穿透与分叉观测字段。"""

    @_async_test
    async def test_j14_duplicate_json_keys_reflexivity_and_mutation_rejection(self, tmp_path):
        # J-14.2：重复键/NaN 工具参数逐字原样回传在 strict/claude_code 下均满足自反性保持 1 叶，改写仍分叉 2 叶
        raw_dup = '{"command":"a","command":"b"}'
        raw_nan = '{"val":NaN}'
        for mode, store_kwargs in (("strict", {}), ("claude_code", {"matcher": "claude_code"})):
            async with create_env(
                tmp_path / mode, tokenizer_style="glm", leased=True, store_kwargs=store_kwargs
            ) as env:
                u1 = _user("u1")
                c1 = _call("c1", "Bash", raw_dup)
                c2 = _call("c2", "Bash", '{"command":"next"}')
                env.backend.enqueue(
                    FakeBackend.openai_reply("", output_ids=A1, finish_reason="tool_calls", tool_calls=[c1])
                )
                env.backend.enqueue(
                    FakeBackend.openai_reply("", output_ids=A2, finish_reason="tool_calls", tool_calls=[c2])
                )
                env.backend.enqueue(FakeBackend.openai_reply("done", output_ids=A3, finish_reason="stop"))
                base = len(env.backend.requests)
                r1 = (await env.chat("s1", [u1], tools=TOOLS_J14_OPENAI))[1]["id"]
                m2 = [u1, _assistant("", tool_calls=[c1]), _tool("c1", "t1")]
                r2 = (await env.chat("s1", m2, tools=TOOLS_J14_OPENAI))[1]["id"]
                m3 = [*m2, _assistant("", tool_calls=[c2]), _tool("c2", "t2")]
                r3 = (await env.chat("s1", m3, tools=TOOLS_J14_OPENAI))[1]["id"]
                assert len(env.export_session("s1", [r1, r2, r3])) == 1
                f1, f2, f3 = (env.backend.requests[base + i]["json"] for i in range(3))
                assert f2["input_ids"][: len(f1["input_ids"]) + len(A1)] == f1["input_ids"] + A1
                assert f3["input_ids"][: len(f2["input_ids"]) + len(A2)] == f2["input_ids"] + A2

                c_nan = _call("nc1", "Calc", raw_nan)
                env.backend.enqueue(
                    FakeBackend.openai_reply("", output_ids=A1, finish_reason="tool_calls", tool_calls=[c_nan])
                )
                env.backend.enqueue(FakeBackend.openai_reply("done", output_ids=A2, finish_reason="stop"))
                r1 = (await env.chat("s_nan", [u1], tools=TOOLS_J14_OPENAI))[1]["id"]
                r2 = (
                    await env.chat(
                        "s_nan", [u1, _assistant("", tool_calls=[c_nan]), _tool("nc1", "ok")], tools=TOOLS_J14_OPENAI
                    )
                )[1]["id"]
                assert len(env.export_session("s_nan", [r1, r2])) == 1

                for name, tool_name, raw_args, echo_args in (
                    ("dup_collapse", "Bash", raw_dup, '{"command":"b"}'),
                    ("dup_reorder", "Bash", raw_dup, '{"command":"b","command":"a"}'),
                    ("nan_infinity", "Calc", raw_nan, '{"val":Infinity}'),
                    ("nan_zero", "Calc", raw_nan, '{"val":0}'),
                ):
                    sid = f"{mode}_{name}"
                    env.backend.enqueue(
                        FakeBackend.openai_reply(
                            "",
                            output_ids=A1,
                            finish_reason="tool_calls",
                            tool_calls=[_call("c1", tool_name, raw_args)],
                        )
                    )
                    env.backend.enqueue(FakeBackend.openai_reply("done", output_ids=A2, finish_reason="stop"))
                    r1 = (await env.chat(sid, [u1], tools=TOOLS_J14_OPENAI))[1]["id"]
                    r2 = (
                        await env.chat(
                            sid,
                            [u1, _assistant("", tool_calls=[_call("c1", tool_name, echo_args)]), _tool("c1", "ok")],
                            tools=TOOLS_J14_OPENAI,
                        )
                    )[1]["id"]
                    assert len(env.export_session(sid, [r1, r2])) == 2, sid

    @_async_test
    async def test_j14_qwen_anthropic_dropped_whitespace_text_block_stays_single_leaf(self, tmp_path):
        # J-14.1：trace_store_matcher="claude_code" 经 SessionServer 穿透后，客户端丢弃纯空白 text 块保持 1 叶
        blocks1 = [
            {"type": "thinking", "thinking": "t1"},
            {"type": "text", "text": "\n\n"},
            {"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"cmd": "ls"}},
        ]
        blocks2 = [
            {"type": "thinking", "thinking": "t2"},
            {"type": "text", "text": "\n\n"},
            {"type": "tool_use", "id": "tu2", "name": "Bash", "input": {"cmd": "pwd"}},
        ]
        reply1 = [blocks1[0], blocks1[2]]
        reply2 = [blocks2[0], blocks2[2]]
        async with create_env(tmp_path, tokenizer_style="glm", leased=True, trace_store_matcher="claude_code") as env:
            env.backend.enqueue(
                FakeBackend.anthropic_reply(content_blocks=blocks1, output_ids=A1, stop_reason="tool_use")
            )
            env.backend.enqueue(
                FakeBackend.anthropic_reply(content_blocks=blocks2, output_ids=A2, stop_reason="tool_use")
            )
            env.backend.enqueue(
                FakeBackend.anthropic_reply(
                    content_blocks=[{"type": "text", "text": "done"}], output_ids=A3, stop_reason="end_turn"
                )
            )
            r1 = (await env.anthropic("s1", [{"role": "user", "content": "u1"}], tools=TOOLS_ANTHROPIC_BASH))[1]["id"]
            m2 = [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": reply1},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": "ok1"}]},
            ]
            r2 = (await env.anthropic("s1", m2, tools=TOOLS_ANTHROPIC_BASH))[1]["id"]
            m3 = [
                *m2,
                {"role": "assistant", "content": reply2},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu2", "content": "ok2"}]},
            ]
            r3 = (await env.anthropic("s1", m3, tools=TOOLS_ANTHROPIC_BASH))[1]["id"]
            assert len(env.export_session("s1", [r1, r2, r3])) == 1
            f1, f2, f3 = (env.backend.requests[i]["json"] for i in range(3))
            assert f2["messages"] == [] and f3["messages"] == []
            assert f2["input_ids"][: len(f1["input_ids"]) + len(A1)] == f1["input_ids"] + A1
            assert f3["input_ids"][: len(f2["input_ids"]) + len(A2)] == f2["input_ids"] + A2

    def test_j14_rollout_config_and_get_store_matcher_fail_fast(self, tmp_path, monkeypatch):
        # J-14.1：RolloutConfig.trace_store_matcher 默认 strict；SessionServer/Actor 默认 None；get_store 单例冲突 fail-fast
        monkeypatch.setenv("XTUNER_USE_LMDEPLOY", "1")
        monkeypatch.delenv("XTUNER_USE_SGLANG", raising=False)
        monkeypatch.delenv("XTUNER_USE_VLLM", raising=False)
        default_cfg = RolloutConfig(
            model_path="fake-model", context_length=4096, worker_log_dir=tmp_path / "worker_default"
        )
        assert default_cfg.trace_store_matcher == "strict"
        claude_cfg = RolloutConfig(
            model_path="fake-model",
            context_length=4096,
            worker_log_dir=tmp_path / "worker_claude",
            trace_store_matcher="claude_code",
        )
        assert claude_cfg.trace_store_matcher == "claude_code"
        for cls in (SessionServer, SessionServerActor):
            params = inspect.signature(cls.__init__).parameters
            assert "trace_store_matcher" in params and params["trace_store_matcher"].default is None

        created: list[dict] = []
        actors: dict[str, Any] = {}

        class _FakeOptions:
            def __init__(self, name: str) -> None:
                self.name = name

            def remote(self, *args, **kwargs):
                created.append({"args": args, "kwargs": dict(kwargs)})
                store_cls = ts.RolloutTraceStore.__ray_metadata__.modified_class
                proxy = LocalRayStoreProxy(store_cls(*args, **kwargs))
                actors[self.name] = proxy
                return proxy

        def fake_get_actor(name, *_args, **_kwargs):
            if name in actors:
                return actors[name]
            raise ValueError("no pre-existing rollout trace store actor")

        def reset_singleton_cache() -> None:
            # 经公开 get_existing_store() 在未初始化态重置模块单例缓存，不触碰私有属性
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(ray, "is_initialized", lambda: False)
                assert ts.get_existing_store() is None

        monkeypatch.setattr(ray, "get_actor", fake_get_actor)
        monkeypatch.setattr(
            ts.RolloutTraceStore, "options", lambda *_a, **kw: _FakeOptions(kw.get("name", "__default__"))
        )
        try:
            with FakeRayBoundary():
                reset_singleton_cache()
                handle = ts.get_store(matcher="claude_code")
                assert ts.get_store() is handle and ts.get_store(matcher="claude_code") is handle
                assert len(created) == 1
                with pytest.raises(ValueError):
                    ts.get_store(matcher="strict")

                reset_singleton_cache()
                actors.clear()
                created.clear()
                strict_handle = ts.get_store(matcher="strict")
                assert ts.get_store() is strict_handle
                with pytest.raises(ValueError):
                    ts.get_store(matcher="claude_code")
        finally:
            reset_singleton_cache()

    @_async_test
    async def test_j14_model_request_observation_records_parent_seq_and_mismatch_reason(self, tmp_path):
        # J-14.3：model_request 事件补记 trace_parent_seq 与 trace_mismatch_reason
        u1, u2 = _user("u1"), _user("u2")
        obs_dir = tmp_path / "obs"
        async with create_env(
            tmp_path, tokenizer_style="glm", leased=True, observation_dir=str(obs_dir), run_id="j14-obs"
        ) as env:
            env.backend.enqueue(FakeBackend.openai_reply("a1", output_ids=A1, finish_reason="stop"))
            env.backend.enqueue(FakeBackend.openai_reply("a2", output_ids=A2, finish_reason="stop"))
            env.backend.enqueue(FakeBackend.openai_reply("a3", output_ids=A3, finish_reason="stop"))
            r1 = (await env.chat("s1", [u1]))[1]["id"]
            r2 = (await env.chat("s1", [u1, _assistant("a1"), u2]))[1]["id"]
            r3 = (await env.chat("s1", [u1, _assistant("a1-mutated"), u2]))[1]["id"]

            by_request_id: dict[str, dict] = {}
            for path in sorted(obs_dir.glob("events.*.jsonl")):
                for line in path.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if record.get("event") == "model_request":
                        data = record.get("data") or {}
                        if data.get("request_id") in {r1, r2, r3}:
                            by_request_id[data["request_id"]] = data
            assert set(by_request_id) == {r1, r2, r3}
            assert isinstance(by_request_id[r2].get("trace_parent_seq"), int)
            assert by_request_id[r2].get("trace_mismatch_reason") is None
            assert by_request_id[r3].get("trace_parent_seq") is None
            assert (
                isinstance(by_request_id[r3].get("trace_mismatch_reason"), str)
                and by_request_id[r3]["trace_mismatch_reason"]
            )
