"""P0-a SessionForest + 2-RPC 接线公开行为测试。

TestTextAndMultimodalTwoRpc
    test_text_and_text_to_multimodal_use_exactly_two_store_rpcs_per_turn
    test_text_to_text_uses_exactly_two_store_rpcs_per_turn
    test_multimodal_to_multimodal_uses_exactly_two_store_rpcs_per_turn
TestTombstoneAndLifecycle
    test_bounded_lru_tombstone_evicts_oldest
    test_finalize_and_discard_reject_prepare_with_http_410_and_drop_late_commit
TestProtocolAndLimits
    test_anthropic_pause_turn_fails_closed_without_write
    test_matcher_aliases_and_invalid_alias
    test_max_nodes_per_session_rejects_write
TestUnleasedToolTurns
    test_unleased_non_empty_and_empty_turn_persist_tools_and_finish_reason
"""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from xtuner.v1.rl.rollout import trace_store as trace_store_module
from xtuner.v1.rl.rollout.message_matcher import ClaudeCodeMessageMatcher, StrictMessageMatcher
from xtuner.v1.rl.rollout.request_gate import RequestLease
from xtuner.v1.rl.rollout.session_forest import SessionForest, SessionPhase, TurnNode
from xtuner.v1.rl.rollout.session_server import (
    ANTHROPIC_COMPLETE_TURN_STOP_REASONS,
    FMT_ANTHROPIC,
    FMT_OPENAI,
    SessionServer,
    _extract_turn_finish_reason,
    _is_complete_turn,
)
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore
from xtuner.v1.rl.tool_protocol import ToolTurn


class _MiniTokenizer:
    """Deterministic小分词器：覆盖纯文本与 <IMG> 图像占位编码。"""

    IMAGE_TOKEN_ID = 99
    eos_token = "<eos>"
    all_special_ids = [1, 99]
    _PATTERN = re.compile(r"<IMG>|<user>|<assistant>|<tool>|<eos>|.", re.S)

    @staticmethod
    def _content(content):
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, dict) and block.get("type") == "image_url":
                parts.append("<IMG>")
        return "".join(parts)

    def apply_chat_template(
        self,
        messages,
        tools=None,
        add_generation_prompt=True,
        tokenize=False,
        **_kwargs,
    ):
        chunks = []
        if tools is not None:
            chunks.append(f"<tools>{json.dumps(tools, sort_keys=True)}")
        for message in messages:
            chunks.append(f"<{message['role']}>{self._content(message.get('content'))}")
        if add_generation_prompt:
            chunks.append("<assistant>")
        return "".join(chunks)

    def encode(self, text, add_special_tokens=False):
        tokens = []
        for piece in self._PATTERN.findall(text):
            if piece == "<IMG>":
                tokens.append(self.IMAGE_TOKEN_ID)
            elif piece == "<eos>":
                tokens.append(1)
            elif piece == "<user>":
                tokens.append(10)
            elif piece == "<assistant>":
                tokens.append(11)
            elif piece == "<tool>":
                tokens.append(12)
            else:
                tokens.append(100 + ord(piece))
        return tokens

    def decode(self, ids, skip_special_tokens=False):
        mapping = {1: "<eos>", 99: "<IMG>", 10: "<user>", 11: "<assistant>", 12: "<tool>"}
        return "".join(mapping.get(tid, chr(tid - 100) if tid >= 100 else "") for tid in ids)


class _CountingStoreProxy:
    """记录每次 Store RPC 名称的 async `.remote` 适配器。"""

    def __init__(self, impl):
        self._impl = impl
        self.calls: list[str] = []

    def __getattr__(self, name: str):
        fn = getattr(self._impl, name)

        async def _remote(*args, **kwargs):
            self.calls.append(name)
            return fn(*args, **kwargs)

        return SimpleNamespace(remote=_remote)


def _make_server(store, tokenizer=None, *, image_token_id=99):
    tokenizer = tokenizer or _MiniTokenizer()
    server = SessionServer.__new__(SessionServer)
    server.tokenizer = tokenizer
    server.stop_word = "<eos>"
    server.stop_words = ()
    server.enable_return_routed_experts = False
    server.supports_routed_experts_start_len = False
    server.multimodal_trace_image_token_id = image_token_id
    server._lmdeploy_actor = None
    server.store = store
    return server


def _expand_image_tokens(tokens, *, repeat=2):
    expanded = []
    for token in tokens:
        expanded.extend([token] * repeat if token == _MiniTokenizer.IMAGE_TOKEN_ID else [token])
    return expanded


def _node(request_id: str | None = None, *, completion_ids=(21,), tools=None, finish_reason="stop"):
    return TurnNode.build_unsequenced(
        request_id=request_id,
        parent_seq=None,
        model_step=0 if request_id is not None else None,
        prompt_delta_ids=(11,),
        completion_ids=tuple(completion_ids),
        completion_logprobs=tuple([-0.25] * len(completion_ids)),
        expert_ref=None,
        expert_layout=None,
        routed_experts_shared=request_id is not None,
        delta_messages=(
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "ok"},
        ),
        tools=tools,
        template_args={},
        media_keys=(),
        media_data=(),
        finish_reason=finish_reason,
        tool_call_count=0,
        shared_stop_text="",
        committed_at=0.0,
    )


def _choice(content, output_ids, *, finish="stop"):
    return {
        "message": {"role": "assistant", "content": content},
        "finish_reason": finish,
        "output_ids": list(output_ids),
        "output_token_logprobs": [[-0.25, tid] for tid in output_ids],
    }


class TestTextAndMultimodalTwoRpc:
    """纯文本与多模态热路径每轮严格 2 次 Store RPC（prepare_turn + commit_turn）。"""

    def test_text_and_text_to_multimodal_use_exactly_two_store_rpcs_per_turn(self):
        # 行为：纯文本 Turn 1 与纯文本→多模态 Turn 2 均只发 prepare_turn+commit_turn，且导出单叶轨迹。
        async def scenario():
            store = RolloutTraceStore.__ray_metadata__.modified_class()
            proxy = _CountingStoreProxy(store)
            server = _make_server(proxy)
            sid = "p0a-text-mm"

            req1 = {"session_id": sid, "model": "test", "messages": [{"role": "user", "content": "hello"}]}
            state1 = {}
            worker1 = await server.on_request(req1, FMT_OPENAI, request_state=state1)
            assert proxy.calls == ["prepare_turn"]
            prompt1 = worker1["input_ids"]
            await server.on_response(
                {"prompt_token_ids": prompt1, "choices": [_choice("reply one", [200, 201])]},
                FMT_OPENAI,
                req1,
                lease=RequestLease("r1", sid, 1, 7),
                prepared=state1["prepared"],
                is_multimodal=False,
            )
            assert proxy.calls == ["prepare_turn", "commit_turn"]

            mm_uri = "data:image/png;base64,AAAA"
            req2 = {
                **req1,
                "messages": [
                    *req1["messages"],
                    {"role": "assistant", "content": "reply one"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "again"},
                            {"type": "image_url", "image_url": {"url": mm_uri}},
                        ],
                    },
                ],
            }
            state2 = {}
            worker2 = await server.on_request(req2, FMT_OPENAI, request_state=state2)
            assert state2["is_multimodal"] is True
            assert worker2["messages"] == [] and worker2["image_data"] == [mm_uri]
            prompt2 = _expand_image_tokens(worker2["input_ids"])
            await server.on_response(
                {"prompt_token_ids": prompt2, "choices": [_choice("reply two", [202])]},
                FMT_OPENAI,
                req2,
                lease=RequestLease("r2", sid, 1, 7),
                prepared=state2["prepared"],
                is_multimodal=True,
            )
            assert proxy.calls == ["prepare_turn", "commit_turn", "prepare_turn", "commit_turn"]

            [trace] = store.export_session(sid, ["r1", "r2"], require_routed_experts=False)
            assert trace["request_ids"] == ["r1", "r2"]
            assert trace["image_data"] == [mm_uri]
            assert trace["image_data_in_response"] is True

        asyncio.run(scenario())

    def test_text_to_text_uses_exactly_two_store_rpcs_per_turn(self):
        # 行为：纯文本多轮续写每轮严格 prepare_turn+commit_turn 两次 RPC，且复用父真实 token 前缀。
        async def scenario():
            store = RolloutTraceStore.__ray_metadata__.modified_class()
            proxy = _CountingStoreProxy(store)
            server = _make_server(proxy)
            sid = "p0a-text-text"
            req1 = {"session_id": sid, "model": "test", "messages": [{"role": "user", "content": "hi"}]}
            state1 = {}
            worker1 = await server.on_request(req1, FMT_OPENAI, request_state=state1)
            await server.on_response(
                {"prompt_token_ids": worker1["input_ids"], "choices": [_choice("ok", [201])]},
                FMT_OPENAI,
                req1,
                lease=RequestLease("r1", sid, 1, 2),
                prepared=state1["prepared"],
                is_multimodal=False,
            )
            req2 = {
                **req1,
                "messages": [*req1["messages"], {"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}],
            }
            state2 = {}
            worker2 = await server.on_request(req2, FMT_OPENAI, request_state=state2)
            assert state2["prepared"].parent_seq is not None
            assert worker2["input_ids"][: len(worker1["input_ids"]) + 1] == [*worker1["input_ids"], 201]
            await server.on_response(
                {"prompt_token_ids": worker2["input_ids"], "choices": [_choice("done", [202])]},
                FMT_OPENAI,
                req2,
                lease=RequestLease("r2", sid, 1, 2),
                prepared=state2["prepared"],
                is_multimodal=False,
            )
            assert proxy.calls == ["prepare_turn", "commit_turn", "prepare_turn", "commit_turn"]
            [trace] = store.export_session(sid, ["r1", "r2"])
            assert trace["request_ids"] == ["r1", "r2"]
            assert trace["input_ids"] == [*worker2["input_ids"], 202]
            assert trace["input_ids"][: len(worker1["input_ids"]) + 1] == [*worker1["input_ids"], 201]
            assert trace["response_ids"][0] == 201 and trace["response_ids"][-1] == 202
            legacy1 = store.export_training_trace(
                sid,
                messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                expected_request_ids=["r1"],
            )
            assert legacy1["response_ids"] == [201] and legacy1["response_model_steps"] == [2]

        asyncio.run(scenario())

    def test_multimodal_to_multimodal_uses_exactly_two_store_rpcs_per_turn(self):
        # 行为：多模态 Turn 1 与多模态续写 Turn 2 均严格 2 次 Store RPC，且复用前缀保留两张图片。
        async def scenario():
            store = RolloutTraceStore.__ray_metadata__.modified_class()
            proxy = _CountingStoreProxy(store)
            server = _make_server(proxy)
            tok = server.tokenizer
            sid = "p0a-mm-mm"
            img0 = "data:image/png;base64,AAAA"
            img1 = "data:image/png;base64,BBBB"

            def user_with_image(uri, text="read"):
                return {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": text},
                        {"type": "image_url", "image_url": {"url": uri}},
                    ],
                }

            req1 = {"session_id": sid, "model": "test", "messages": [user_with_image(img0)]}
            state1 = {}
            await server.on_request(req1, FMT_OPENAI, request_state=state1)
            assert proxy.calls == ["prepare_turn"]
            prompt1 = _expand_image_tokens(
                tok.encode(tok.apply_chat_template(req1["messages"], add_generation_prompt=True))
            )
            await server.on_response(
                {"prompt_token_ids": prompt1, "choices": [_choice("reply mm", [200])]},
                FMT_OPENAI,
                req1,
                lease=RequestLease("r1", sid, 1, 3),
                prepared=state1["prepared"],
                is_multimodal=True,
            )
            assert proxy.calls == ["prepare_turn", "commit_turn"]

            req2 = {
                **req1,
                "messages": [
                    *req1["messages"],
                    {"role": "assistant", "content": "reply mm"},
                    user_with_image(img1, text="next"),
                ],
            }
            state2 = {}
            worker2 = await server.on_request(req2, FMT_OPENAI, request_state=state2)
            assert state2["is_multimodal"] is True
            assert worker2["messages"] == [] and worker2["image_data"] == [img0, img1]
            prompt2 = _expand_image_tokens(worker2["input_ids"])
            await server.on_response(
                {"prompt_token_ids": prompt2, "choices": [_choice("done", [202])]},
                FMT_OPENAI,
                req2,
                lease=RequestLease("r2", sid, 1, 3),
                prepared=state2["prepared"],
                is_multimodal=True,
            )
            assert proxy.calls == ["prepare_turn", "commit_turn", "prepare_turn", "commit_turn"]

            [trace] = store.export_session(sid, ["r1", "r2"], require_routed_experts=False)
            assert trace["request_ids"] == ["r1", "r2"]
            assert trace["image_data"] == [img0, img1]

        asyncio.run(scenario())


class TestTombstoneAndLifecycle:
    """J-03 有界 LRU 墓碑、封口/废弃 410 与迟到写入静默丢弃。"""

    def test_bounded_lru_tombstone_evicts_oldest(self):
        # 行为：墓碑表超限淘汰最旧项；近期访问项延长存活，被淘汰会话可重新建森林。
        store = RolloutTraceStore.__ray_metadata__.modified_class(max_discarded_tombstones=2)
        store.release_sessions(["s1"], discard=True)
        store.release_sessions(["s2"], discard=True)
        # 访问 s1 使其成为最近项，s2 成为最旧项。
        assert store.prepare_turn(
            "s1", messages=[], tools=None, template_args={}, media_keys=()
        ).rejected_phase is SessionPhase.ABORTED
        store.release_sessions(["s3"], discard=True)
        evicted = store.prepare_turn("s2", messages=[], tools=None, template_args={}, media_keys=())
        assert evicted.rejected_phase is None
        assert store.prepare_turn(
            "s1", messages=[], tools=None, template_args={}, media_keys=()
        ).rejected_phase is SessionPhase.ABORTED
        assert store.prepare_turn(
            "s3", messages=[], tools=None, template_args={}, media_keys=()
        ).rejected_phase is SessionPhase.ABORTED

    def test_finalize_and_discard_reject_prepare_with_http_410_and_drop_late_commit(self):
        # 行为：finalize/discard 后 prepare_turn 拒收并映射 HTTP 410；迟到 commit_turn（含 R3）静默零落盘且不调 ray.internal.free。
        async def scenario():
            store = RolloutTraceStore.__ray_metadata__.modified_class()
            store.commit_turn("finalized", _node("r0"))
            store.finalize_session("finalized")
            store.commit_turn("aborted", _node("r1"))
            store.release_sessions(["aborted"], discard=True)

            finalized_match = store.prepare_turn(
                "finalized", messages=[], tools=None, template_args={}, media_keys=()
            )
            assert finalized_match.rejected_phase is SessionPhase.FINALIZED
            aborted_match = store.prepare_turn(
                "aborted", messages=[], tools=None, template_args={}, media_keys=()
            )
            assert aborted_match.rejected_phase is SessionPhase.ABORTED

            late_expert = object()
            late = TurnNode.build_unsequenced(
                request_id="late",
                parent_seq=None,
                model_step=1,
                prompt_delta_ids=(1,),
                completion_ids=(2,),
                completion_logprobs=(-0.25,),
                expert_ref=late_expert,
                expert_layout=(1, 1, "<i4"),
                routed_experts_shared=True,
                delta_messages=({"role": "user", "content": "late"},),
                tools=None,
                template_args={},
                media_keys=(),
                media_data=(),
                finish_reason="stop",
                tool_call_count=0,
                shared_stop_text="",
                committed_at=0.0,
            )
            with patch.object(trace_store_module.ray.internal, "free") as free:
                assert store.commit_turn("finalized", late) is None
                assert store.commit_turn("aborted", late) is None
            free.assert_not_called()
            assert len(store.forests["finalized"].nodes) == 1
            assert "aborted" not in store.forests

            proxy = _CountingStoreProxy(store)
            server = _make_server(proxy)
            server.worker_base_url = "http://127.0.0.1:1"
            server.request_timeout = 5
            server.read_bufsize = 2**20
            server.request_gate = None
            app = web.Application()
            app.router.add_route("*", "/{path:.*}", server._handle_request)
            async with TestClient(TestServer(app)) as client:
                for sid in ("finalized", "aborted"):
                    response = await client.post(
                        "/v1/chat/completions",
                        json={"model": "test", "session_id": sid, "messages": [{"role": "user", "content": "hi"}]},
                    )
                    assert response.status == 410, await response.text()
            assert "commit_turn" not in proxy.calls

        asyncio.run(scenario())


class TestProtocolAndLimits:
    """J-02 pause_turn、J-07 matcher 别名与 J-08 节点上限。"""

    def test_anthropic_pause_turn_fails_closed_without_write(self):
        # 行为：pause_turn 从终态白名单移除，协议判定与 on_response 均 fail-closed 且零落盘。
        assert "pause_turn" not in ANTHROPIC_COMPLETE_TURN_STOP_REASONS
        response = {"type": "message", "content": [{"type": "text", "text": "partial"}], "stop_reason": "pause_turn"}
        assert _is_complete_turn(response, FMT_ANTHROPIC) is False
        assert _extract_turn_finish_reason(response, FMT_ANTHROPIC) is None

        async def scenario():
            store = RolloutTraceStore.__ray_metadata__.modified_class()
            proxy = _CountingStoreProxy(store)
            server = _make_server(proxy)
            with pytest.raises(RuntimeError, match="unsuccessful generation terminal"):
                await server.on_response(
                    {**response, "output_ids": [1], "output_token_logprobs": [[-0.1, 1]]},
                    FMT_ANTHROPIC,
                    {"session_id": "pause"},
                    lease=RequestLease("r0", "pause", 1, 0),
                )
            with pytest.raises(RuntimeError, match="unsuccessful generation terminal"):
                await server.on_response(
                    {**response, "output_ids": [1], "output_token_logprobs": [[-0.1, 1]]},
                    FMT_ANTHROPIC,
                    {"session_id": "pause"},
                    lease=None,
                )
            assert proxy.calls == []
            assert "pause" not in store.forests

        asyncio.run(scenario())

    def test_export_training_trace_rejects_legacy_string_and_none_messages(self):
        # 行为：P0-b 下线 prompt_text 兼容；传入 legacy 字符串或 messages=None 均显式抛 ValueError。
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        store.commit_turn("s", _node("r0"))
        with pytest.raises(ValueError, match="requires structured messages"):
            store.export_training_trace("s", "<user>hi<assistant>ok")
        with pytest.raises(ValueError, match="requires structured messages"):
            store.export_training_trace("s", messages=None)

    def test_matcher_aliases_and_invalid_alias(self):
        # 行为：None/"strict" → Strict，"claude_code" → ClaudeCode，未知别名 ValueError；构造器生效。
        store_cls = RolloutTraceStore.__ray_metadata__.modified_class
        assert isinstance(store_cls().matcher, StrictMessageMatcher)
        assert isinstance(store_cls(matcher="strict").matcher, StrictMessageMatcher)
        assert isinstance(store_cls(matcher="claude_code").matcher, ClaudeCodeMessageMatcher)
        custom = StrictMessageMatcher()
        assert store_cls(matcher=custom).matcher is custom
        with pytest.raises(ValueError, match="Unknown message matcher alias"):
            store_cls(matcher="invalid")

        stored = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "Edit", "arguments": '{"file_path": "a", "old_string": "x", "new_string": "y"}'},
                }
            ],
        }
        incoming = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "Edit",
                        "arguments": '{"file_path": "a", "old_string": "x", "new_string": "y", "replace_all": false}',
                    },
                }
            ],
        }
        node = TurnNode.build_unsequenced(
            request_id="r0",
            parent_seq=None,
            model_step=0,
            prompt_delta_ids=(11,),
            completion_ids=(21,),
            completion_logprobs=(-0.25,),
            expert_ref=None,
            expert_layout=None,
            routed_experts_shared=True,
            delta_messages=(stored,),
            tools=None,
            template_args={},
            media_keys=(),
            media_data=(),
            finish_reason="stop",
            tool_call_count=1,
            shared_stop_text="",
            committed_at=0.0,
        )
        strict = store_cls(matcher="strict")
        strict.commit_turn("s", node)
        assert strict.prepare_turn(
            "s", messages=[incoming], tools=None, template_args={}, media_keys=()
        ).parent_seq is None
        claude = store_cls(matcher="claude_code")
        claude.commit_turn("s", node)
        assert claude.prepare_turn(
            "s", messages=[incoming], tools=None, template_args={}, media_keys=()
        ).parent_seq == 0

    def test_max_nodes_per_session_rejects_write(self):
        # 行为：默认上限为 4096；超出 max_nodes_per_session 时显式 RuntimeError 拒写，已有节点保持不变且不 free R3。
        assert SessionForest("default").max_nodes == 4096
        assert RolloutTraceStore.__ray_metadata__.modified_class().max_nodes_per_session == 4096
        store = RolloutTraceStore.__ray_metadata__.modified_class(max_nodes_per_session=1)
        assert store.commit_turn("s", _node("r0")) == 0
        child = TurnNode.build_unsequenced(
            request_id="r1",
            parent_seq=0,
            model_step=1,
            prompt_delta_ids=(1,),
            completion_ids=(2,),
            completion_logprobs=(-0.25,),
            expert_ref=object(),
            expert_layout=(1, 1, "<i4"),
            routed_experts_shared=True,
            delta_messages=({"role": "user", "content": "more"},),
            tools=None,
            template_args={},
            media_keys=(),
            media_data=(),
            finish_reason="stop",
            tool_call_count=0,
            shared_stop_text="",
            committed_at=0.0,
        )
        with patch.object(trace_store_module.ray.internal, "free") as free:
            with pytest.raises(RuntimeError, match="max_nodes"):
                store.commit_turn("s", child)
        free.assert_not_called()
        assert len(store.forests["s"].nodes) == 1


class TestUnleasedToolTurns:
    """#2495 无租约轮次无条件落盘 tools/finish_reason 并由新旧导出统一产出 ToolTurn。"""

    @pytest.mark.parametrize("output_ids", [[201, 202], []], ids=["non_empty", "empty"])
    def test_unleased_non_empty_and_empty_turn_persist_tools_and_finish_reason(self, output_ids):
        # 行为：无租约非空与 0-token 空回复均落盘 tools/finish_reason，export_training_trace 与 partial 导出正确 ToolTurn。
        tools = [{"name": "shell", "parameters": {"required": ["command"]}}]
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        proxy = _CountingStoreProxy(store)
        server = _make_server(proxy)
        sid = f"unleased-{len(output_ids)}"
        request = {
            "session_id": sid,
            "model": "test",
            "tools": tools,
            "messages": [{"role": "user", "content": "hi"}],
        }
        response = {"choices": [_choice("", output_ids)]}

        asyncio.run(server.on_response(response, FMT_OPENAI, request, lease=None))
        assert proxy.calls == ["commit_turn"]
        node = store.forests[sid].nodes[0]
        assert node.tools == tools and node.finish_reason == "stop"
        assert node.request_id is None and node.model_step is None

        expected = (
            [ToolTurn.from_tools(len(node.prompt_delta_ids), len(node.prompt_delta_ids) + len(output_ids), "", tools, False)]
            if output_ids
            else []
        )
        trace = store.export_training_trace(
            sid,
            messages=[*request["messages"], {"role": "assistant", "content": ""}],
            tools=tools,
            include_tool_turns=True,
        )
        partial = store.export_partial_training_trace(sid, include_tool_turns=True)
        assert trace["tool_turns"] == expected
        assert partial["tool_turns"] == expected
        assert trace["response_ids"] == output_ids
        assert partial["response_ids"] == output_ids
