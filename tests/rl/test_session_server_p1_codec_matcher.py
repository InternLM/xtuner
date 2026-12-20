"""P1 TurnCodec / ClaudeCode matcher 真实 HTTP E2E 与导出策略槽位公开行为测试。

一级 TestClass 与二级 test_* 覆盖：
- TestTextMatcherHTTPPrefixReuse:
  - test_deviation_a1_edit_key_order_flip_reuses_exact_prefix_and_exports_flipped_transcript
  - test_deviation_a2_write_key_order_flip_and_length_rollback_drops_only_truncated_leaf
  - test_deviation_a3_edit_default_and_whitespace_reuse_while_true_and_zero_fork_roots
- TestMatcherNegativeAndLegacyExport:
  - test_j07_negative_fork_matrix_over_http_and_alias_validation
  - test_j07_offline_rollback_and_structured_legacy_export_with_flipped_key_order
- TestAnthropicStopWordCleanerHTTP:
  - test_deviation_b_anthropic_multi_text_blocks_strip_cross_block_and_keep_real_output_ids
  - test_deviation_b_non_text_block_stops_cross_block_stripping
  - test_deviation_b_trailing_tool_use_strips_last_text_block_before_it
  - test_on_response_strips_trace_assistant_without_mutating_worker_response
- TestIncrementalR3DiagnosticsHTTP:
  - test_deviation_c_r3_shape_mismatch_returns_500_with_diagnostic_dimensions_and_no_commit
- TestExportPipelinePolicySlots:
  - test_clean_leaf_first_tie_break_false_vs_true_on_store_export_session
  - test_custom_picker_validates_pure_subset_and_rejects_non_leaf_duplicate_unknown
  - test_conservative_rollback_skips_merged_and_inserted_user_and_masks_truncated_leaf
- TestJ14MatcherRegressionHTTP:
  - test_j14_duplicate_key_verbatim_echo_stays_single_leaf_and_mutation_forks
  - test_j14_e2e2_whitespace_text_dropped_matches_only_with_claude_code
  - test_j14_model_request_emits_trace_parent_seq_and_mismatch_reason
- TestJ15PreGenerationMultimodalRejectionHTTP:
  - test_j15_anthropic_language_model_only_multimodal_400_settles_gate_and_allows_text_turn
"""

from __future__ import annotations

import asyncio
import copy
import json
import socket
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.export_pipeline import LeafTrace
from xtuner.v1.rl.rollout.request_gate import RequestGate, RequestLease
from xtuner.v1.rl.rollout.session_forest import TurnNode
from xtuner.v1.rl.rollout.session_server import FMT_OPENAI, SessionServer
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore


_openai_request_path = "/v1/chat/completions"
_anthropic_request_path = "/v1/messages"


class _CodecTokenizer:
    """确定性字符级 tokenizer：模板保留 tool_call 参数 JSON 键序，支持 OpenAI/Anthropic 文本轨迹。"""

    IMAGE_TOKEN_ID = 99
    SPECIAL_TOKENS = {
        "<eos>": 1,
        "<|observation|>": 50,
        "<|user|>": 51,
        "<|assistant|>": 52,
        "<|tool|>": 53,
        "<|system|>": 54,
        "<|tools|>": 55,
        "<|tool_call|>": 56,
        "<|/tool_call|>": 57,
        "<|image|>": IMAGE_TOKEN_ID,
    }

    def __init__(self) -> None:
        self.eos_token = "<eos>"
        self.all_special_ids = [1, 50, self.IMAGE_TOKEN_ID]
        self.template_calls = 0

    @staticmethod
    def _render_content(content: object) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        parts: list[str] = []
        for block in content:  # type: ignore[union-attr]
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                btype = block.get("type")
                if btype in (None, "text", "input_text"):
                    parts.append(block.get("text", ""))
                elif btype in ("image_url", "image"):
                    parts.append("<|image|>")
            else:
                parts.append(str(block))
        return "".join(parts)

    def apply_chat_template(
        self,
        messages: list[dict],
        tools=None,
        add_generation_prompt: bool = True,
        tokenize: bool = False,
        **_kwargs,
    ) -> str:
        assert not tokenize
        self.template_calls += 1
        chunks: list[str] = []
        if tools:
            chunks.append(f"<|tools|>{json.dumps(tools, ensure_ascii=False, sort_keys=True)}")
        for message in messages:
            role = message.get("role", "user")
            text = self._render_content(message.get("content"))
            if role == "assistant":
                tool_calls = "".join(
                    f"<|tool_call|>{call['function']['name']}:"
                    f"{json.dumps(call['function']['arguments'], ensure_ascii=False, separators=(',', ':'))}"
                    "<|/tool_call|>"
                    for call in (message.get("tool_calls") or [])
                )
                chunks.append(f"<|assistant|>{text}{tool_calls}")
            elif role == "tool":
                chunks.append(f"<|tool|>{message.get('tool_call_id', '')}:{text}")
            elif role == "system":
                chunks.append(f"<|system|>{text}")
            else:
                chunks.append(f"<|user|>{text}")
        if add_generation_prompt:
            chunks.append("<|assistant|>")
        return "".join(chunks)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens: list[int] = []
        index = 0
        ordered = sorted(self.SPECIAL_TOKENS.items(), key=lambda item: len(item[0]), reverse=True)
        while index < len(text):
            for token, token_id in ordered:
                if text.startswith(token, index):
                    tokens.append(token_id)
                    index += len(token)
                    break
            else:
                tokens.append(1000 + ord(text[index]))
                index += 1
        return tokens

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        reverse = {token_id: token for token, token_id in self.SPECIAL_TOKENS.items()}
        parts: list[str] = []
        for token_id in ids:
            if skip_special_tokens and token_id in self.all_special_ids:
                continue
            if token_id in reverse:
                parts.append(reverse[token_id])
            elif token_id >= 1000:
                parts.append(chr(token_id - 1000))
        return "".join(parts)


class _DirectStoreProxy:
    """同步直调 RolloutTraceStore 的 async `.remote` 适配器（保持项目内核真实路径）。"""

    def __init__(self, store) -> None:
        self._store = store

    def __getattr__(self, name: str):
        method = getattr(self._store, name)

        async def _remote(*args, **kwargs):
            return method(*args, **kwargs)

        return SimpleNamespace(remote=_remote)


def _make_store(matcher: str = "claude_code"):
    return RolloutTraceStore.__ray_metadata__.modified_class(matcher=matcher)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _make_server(
    store,
    tokenizer: _CodecTokenizer,
    *,
    stop_words: tuple[str, ...] | None = None,
    enable_routed_experts: bool = False,
    supports_routed_experts_start_len: bool = False,
    multimodal_trace_image_token_id: int | None = None,
    request_gate: RequestGate | None = None,
) -> SessionServer:
    server = SessionServer.__new__(SessionServer)
    server.tokenizer = tokenizer
    server.stop_word = tokenizer.eos_token
    server.stop_words = tuple(stop_words) if stop_words is not None else ()
    server.enable_return_routed_experts = enable_routed_experts
    server.supports_routed_experts_start_len = supports_routed_experts_start_len
    server.multimodal_trace_image_token_id = multimodal_trace_image_token_id
    server._lmdeploy_actor = None
    server.store = _DirectStoreProxy(store)
    server.request_timeout = 10.0
    server.read_bufsize = 2**20
    server.client_max_size = 16 * 1024**2
    server.request_gate = request_gate if request_gate is not None else RequestGate(wait_timeout=5)
    server.defer_forward_timeouts = False
    server.observation_dir = None
    server.run_id = None
    server.host = "127.0.0.1"
    server.port = _free_port()
    server._pending_prepared = {}
    server._app = None
    server._runner = None
    server._site = None
    return server


@asynccontextmanager
async def _running_session_server(
    store,
    tokenizer: _CodecTokenizer,
    handler,
    *,
    server_options: dict | None = None,
):
    async def backend(request: web.Request) -> web.Response:
        body = await request.json()
        status, payload = handler(request.path, body)
        return web.json_response(payload, status=status)

    backend_app = web.Application()
    backend_app.router.add_post(_openai_request_path, backend)
    backend_app.router.add_post(_anthropic_request_path, backend)
    upstream = TestServer(backend_app)
    await upstream.start_server()
    server = _make_server(store, tokenizer, **(server_options or {}))
    server.worker_base_url = str(upstream.make_url("")).rstrip("/")
    await server.start()
    try:
        yield server
    finally:
        await server.stop()
        await upstream.close()


def _openai_response(message: dict, output_ids: list[int], finish: str = "stop") -> tuple[int, dict]:
    return 200, {
        "id": "backend-id",
        "choices": [
            {
                "message": message,
                "finish_reason": finish,
                "output_ids": list(output_ids),
                "output_token_logprobs": [[-0.25, token_id] for token_id in output_ids],
            }
        ],
    }


def _tool_turn(content: str, name: str, arguments: str, call_id: str = "call_1") -> dict:
    return {
        "role": "assistant",
        "content": content,
        "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        ],
    }


def _tools(name: str) -> list[dict]:
    return [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}]


async def _http_post(client: ClientSession, url: str, path: str, payload: dict) -> tuple[int, dict]:
    async with client.post(url + path, json=payload) as response:
        raw = await response.text()
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw": raw}
        return response.status, body


class TestTextMatcherHTTPPrefixReuse:
    """ClaudeCode 宽松匹配下真实 HTTP 前缀零重分词复用与精确分叉行为。"""

    def test_deviation_a1_edit_key_order_flip_reuses_exact_prefix_and_exports_flipped_transcript(self):
        # 行为：Edit 参数 JSON 键序翻转命中 claude_code 父节点时，Turn 2 复用 Turn 1 真实 token 前缀零重分词，
        # export_session 单链导出，且 export_training_trace 能按翻转转录结构化匹配同一路径。
        tok = _CodecTokenizer()
        store = _make_store("claude_code")
        sid = "p1-a1-edit-flip"
        tools = _tools("Edit")
        order1 = '{"file_path":"x.py","old_string":"a","new_string":"b"}'
        order2 = '{"old_string":"a","file_path":"x.py","new_string":"b"}'
        message1 = _tool_turn("calling", "Edit", order1)
        out1 = tok.encode("edit-out1")
        out2 = tok.encode("edit-out2")
        responses = [
            _openai_response(message1, out1, "tool_calls"),
            _openai_response({"role": "assistant", "content": "done"}, out2, "stop"),
        ]
        forwarded: list[list[int]] = []

        def handler(_path: str, body: dict) -> tuple[int, dict]:
            forwarded.append(list(body["input_ids"]))
            return responses.pop(0)

        async def scenario():
            async with _running_session_server(store, tok, handler) as server:
                async with ClientSession(trust_env=False) as client:
                    user = {"role": "user", "content": "edit file"}
                    status, reply1 = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {"session_id": sid, "model": "test", "tools": tools, "messages": [user]},
                    )
                    assert status == 200, reply1
                    history_assistant = _tool_turn("calling", "Edit", order2)
                    tool_result = {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
                    status, reply2 = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "tools": tools,
                            "messages": [user, history_assistant, tool_result],
                        },
                    )
                    assert status == 200, reply2

            turn1_prefix = forwarded[0] + out1
            assert forwarded[1][: len(turn1_prefix)] == turn1_prefix
            delta_ids = forwarded[1][len(turn1_prefix) :]
            assert delta_ids

            observed = [reply1["id"], reply2["id"]]
            [trace] = store.export_session(sid, observed)
            assert trace["request_ids"] == observed
            assert trace["input_ids"] == [*forwarded[1], *out2]
            assert trace["prompt_ids"] == forwarded[0]
            assert trace["labels"] == [
                *([-100] * len(forwarded[0])),
                *out1,
                *([-100] * len(delta_ids)),
                *out2,
            ]

            transcript = [
                user,
                history_assistant,
                tool_result,
                {"role": "assistant", "content": "done"},
            ]
            legacy = store.export_training_trace(sid, messages=transcript, tools=tools)
            assert legacy["input_ids"] == trace["input_ids"]
            assert legacy["labels"] == trace["labels"]
            assert legacy["response_ids"] == trace["response_ids"]
            assert legacy["prompt_ids"] == trace["prompt_ids"]

        asyncio.run(scenario())

    def test_deviation_a2_write_key_order_flip_and_length_rollback_drops_only_truncated_leaf(self):
        # 行为：Write 键序翻转后 length 截断分支与重试分支均精确复用 Turn 1 前缀；
        # 开启末轮回滚时仅撤回截断叶，保留翻转键序重试分支，I7 账本 100% 核平。
        tok = _CodecTokenizer()
        store = _make_store("claude_code")
        sid = "p1-a2-write-rollback"
        tools = _tools("Write")
        order1 = '{"file_path":"x.py","content":"hello"}'
        order2 = '{"content":"hello","file_path":"x.py"}'
        message1 = _tool_turn("calling", "Write", order1)
        out1 = tok.encode("write-out1")
        out_trunc = tok.encode("partial")
        out_retry = tok.encode("written")
        responses = [
            _openai_response(message1, out1, "tool_calls"),
            _openai_response({"role": "assistant", "content": "partial"}, out_trunc, "length"),
            _openai_response({"role": "assistant", "content": "written"}, out_retry, "stop"),
        ]
        forwarded: list[list[int]] = []

        def handler(_path: str, body: dict) -> tuple[int, dict]:
            forwarded.append(list(body["input_ids"]))
            return responses.pop(0)

        async def scenario():
            async with _running_session_server(store, tok, handler) as server:
                async with ClientSession(trust_env=False) as client:
                    user = {"role": "user", "content": "write file"}
                    tool_result = {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
                    status, reply1 = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {"session_id": sid, "model": "test", "tools": tools, "messages": [user]},
                    )
                    assert status == 200, reply1
                    status, reply_trunc = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "tools": tools,
                            "messages": [user, _tool_turn("calling", "Write", order1), tool_result],
                        },
                    )
                    assert status == 200, reply_trunc
                    status, reply_retry = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "tools": tools,
                            "messages": [
                                user,
                                _tool_turn("calling", "Write", order2),
                                tool_result,
                                {"role": "user", "content": "retry"},
                            ],
                        },
                    )
                    assert status == 200, reply_retry

            turn1_prefix = forwarded[0] + out1
            assert forwarded[1][: len(turn1_prefix)] == turn1_prefix
            assert forwarded[2][: len(turn1_prefix)] == turn1_prefix

            observed = [reply1["id"], reply_trunc["id"], reply_retry["id"]]
            [kept], stats = store.export_session(
                sid, observed, enable_last_assistant_rollback=True, return_stats=True
            )
            assert kept["request_ids"] == [reply1["id"], reply_retry["id"]]
            assert kept["input_ids"] == [*forwarded[2], *out_retry]
            assert stats == {
                "observed_generated_tokens": len(out1) + len(out_trunc) + len(out_retry),
                "supervised_tokens": len(out1) + len(out_retry),
                "dropped_generated_tokens": len(out_trunc),
                "rollback_dropped_tokens": len(out_trunc),
                "unpromoted_ancestor_tokens": 0,
                "truncated_masked_tokens": 0,
                "rollback_dropped_request_ids": [reply_trunc["id"]],
                "unpromoted_ancestor_request_ids": [],
            }
            assert stats["observed_generated_tokens"] == (
                stats["supervised_tokens"]
                + stats["truncated_masked_tokens"]
                + stats["rollback_dropped_tokens"]
                + stats["unpromoted_ancestor_tokens"]
            )

            without_rollback, plain_stats = store.export_session(sid, observed, return_stats=True)
            assert len(without_rollback) == 2
            assert plain_stats["truncated_masked_tokens"] == len(out_trunc)
            assert plain_stats["rollback_dropped_tokens"] == 0
            assert plain_stats["rollback_dropped_request_ids"] == []
            assert plain_stats["supervised_tokens"] == len(out1) + len(out_retry)

        asyncio.run(scenario())

    def test_deviation_a3_edit_default_and_whitespace_reuse_while_true_and_zero_fork_roots(self):
        # 行为：Edit 省略 replace_all 与显式 false 等价且助手空白正文等价，复用 Turn 1 精确前缀；
        # replace_all=True 与 replace_all=0（bool/int 严格区分）均分叉到独立根。
        tok = _CodecTokenizer()
        store = _make_store("claude_code")
        sid = "p1-a3-edit-defaults"
        tools = _tools("Edit")
        base_args = '{"file_path":"x.py","old_string":"a","new_string":"b"}'
        false_args = '{"new_string":"b","file_path":"x.py","old_string":"a","replace_all":false}'
        true_args = '{"new_string":"b","file_path":"x.py","old_string":"a","replace_all":true}'
        zero_args = '{"new_string":"b","file_path":"x.py","old_string":"a","replace_all":0}'
        message1 = _tool_turn("", "Edit", base_args)
        out1 = tok.encode("edit1")
        out2 = tok.encode("edit2")
        out3 = tok.encode("edit3")
        out4 = tok.encode("edit4")
        responses = [
            _openai_response(message1, out1, "tool_calls"),
            _openai_response({"role": "assistant", "content": "ok"}, out2, "stop"),
            _openai_response({"role": "assistant", "content": "true"}, out3, "stop"),
            _openai_response({"role": "assistant", "content": "zero"}, out4, "stop"),
        ]
        forwarded: list[list[int]] = []

        def handler(_path: str, body: dict) -> tuple[int, dict]:
            forwarded.append(list(body["input_ids"]))
            return responses.pop(0)

        async def scenario():
            async with _running_session_server(store, tok, handler) as server:
                async with ClientSession(trust_env=False) as client:
                    user = {"role": "user", "content": "edit"}
                    tool_result = {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
                    status, reply1 = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {"session_id": sid, "model": "test", "tools": tools, "messages": [user]},
                    )
                    assert status == 200, reply1
                    status, reply2 = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "tools": tools,
                            "messages": [
                                user,
                                _tool_turn(" \n\t ", "Edit", false_args),
                                tool_result,
                            ],
                        },
                    )
                    assert status == 200, reply2
                    status, reply3 = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "tools": tools,
                            "messages": [user, _tool_turn("", "Edit", true_args), tool_result],
                        },
                    )
                    assert status == 200, reply3
                    status, reply4 = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "tools": tools,
                            "messages": [user, _tool_turn("", "Edit", zero_args), tool_result],
                        },
                    )
                    assert status == 200, reply4

            turn1_prefix = forwarded[0] + out1
            assert forwarded[1][: len(turn1_prefix)] == turn1_prefix
            assert forwarded[2][: len(turn1_prefix)] != turn1_prefix
            assert forwarded[3][: len(turn1_prefix)] != turn1_prefix

            [reused] = store.export_session(sid, [reply1["id"], reply2["id"]])
            assert reused["request_ids"] == [reply1["id"], reply2["id"]]
            assert reused["input_ids"] == [*forwarded[1], *out2]

            all_traces = store.export_session(
                sid, [reply1["id"], reply2["id"], reply3["id"], reply4["id"]]
            )
            paths = [trace["request_ids"] for trace in all_traces]
            assert [reply1["id"], reply2["id"]] in paths
            assert [reply3["id"]] in paths
            assert [reply4["id"]] in paths
            assert len(all_traces) == 3

        asyncio.run(scenario())


class TestMatcherNegativeAndLegacyExport:
    """J-07 负例矩阵、别名校验、离线回滚与结构化 legacy 导出。"""

    def test_j07_negative_fork_matrix_over_http_and_alias_validation(self):
        # 行为：Bash 删 cd、参数空白/值变化、重复键、二次转义 Unicode 均不能复用父前缀而应分叉为独立根；
        # 未知 matcher 字符串别名抛 ValueError。
        tok = _CodecTokenizer()
        store = _make_store("claude_code")
        cases = [
            ("bash-drop-cd", "Bash", '{"command":"cd /tmp && ls"}', '{"command":"ls"}'),
            ("arg-whitespace", "Bash", '{"command":"ls"}', '{"command":"ls "}'),
            ("arg-value", "Bash", '{"command":"ls","timeout":1}', '{"command":"ls","timeout":2}'),
            ("duplicate-keys", "Write", '{"a":2}', '{"a":1,"a":2}'),
            ("double-escaped-emoji", "Write", '{"text":"😀"}', r'{"text": "\\ud83d\\ude00"}'),
            ("double-escaped-accent", "Write", '{"text":"é"}', r'{"text": "\\u00e9"}'),
        ]

        async def scenario():
            async with ClientSession(trust_env=False) as client:
                for name, tool_name, stored_args, incoming_args in cases:
                    sid = f"j07-{name}"
                    tools = _tools(tool_name)
                    user = {"role": "user", "content": f"run {name}"}
                    out1 = tok.encode("case-out1")
                    out2 = tok.encode("case-out2")
                    responses = [
                        _openai_response(_tool_turn("calling", tool_name, stored_args), out1, "tool_calls"),
                        _openai_response({"role": "assistant", "content": "done"}, out2, "stop"),
                    ]
                    forwarded: list[list[int]] = []

                    def per_case_handler(_path: str, body: dict, *, forwarded=forwarded, responses=responses):
                        forwarded.append(list(body["input_ids"]))
                        return responses.pop(0)

                    async with _running_session_server(store, tok, per_case_handler) as case_server:
                        status, reply1 = await _http_post(
                            client,
                            case_server.url,
                            _openai_request_path,
                            {"session_id": sid, "model": "test", "tools": tools, "messages": [user]},
                        )
                        assert status == 200, reply1
                        tool_result = {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
                        status, reply2 = await _http_post(
                            client,
                            case_server.url,
                            _openai_request_path,
                            {
                                "session_id": sid,
                                "model": "test",
                                "tools": tools,
                                "messages": [
                                    user,
                                    _tool_turn("calling", tool_name, incoming_args),
                                    tool_result,
                                ],
                            },
                        )
                        assert status == 200, reply2

                    turn1_prefix = forwarded[0] + out1
                    assert forwarded[1][: len(turn1_prefix)] != turn1_prefix, f"{name} unexpectedly reused prefix"
                    observed = [reply1["id"], reply2["id"]]
                    traces = store.export_session(sid, observed)
                    assert len(traces) == 2, name
                    assert sorted(trace["request_ids"][0] for trace in traces) == sorted(observed)

        asyncio.run(scenario())
        with pytest.raises(ValueError, match="Unknown message matcher alias"):
            RolloutTraceStore.__ray_metadata__.modified_class(matcher="unknown")

    def test_j07_offline_rollback_and_structured_legacy_export_with_flipped_key_order(self):
        # 行为：claude_code 下键序翻转的截断分支被离线回滚撤回，保留重试分支；
        # 结构化 export_training_trace 使用翻转键序转录与 provenance 精确匹配同一路径。
        tok = _CodecTokenizer()
        store = _make_store("claude_code")
        sid = "j07-offline-rollback"
        tools = _tools("Bash")
        order1 = '{"command":"cd /tmp && ls","timeout":1}'
        order2 = '{"timeout":1,"command":"cd /tmp && ls"}'
        out1 = tok.encode("bash-out1")
        out_trunc = tok.encode("bash-partial")
        out_retry = tok.encode("bash-done")
        responses = [
            _openai_response(_tool_turn("calling", "Bash", order1), out1, "tool_calls"),
            _openai_response({"role": "assistant", "content": "partial"}, out_trunc, "length"),
            _openai_response({"role": "assistant", "content": "done"}, out_retry, "stop"),
        ]
        forwarded: list[list[int]] = []

        def handler(_path: str, body: dict) -> tuple[int, dict]:
            forwarded.append(list(body["input_ids"]))
            return responses.pop(0)

        async def scenario():
            async with _running_session_server(store, tok, handler) as server:
                async with ClientSession(trust_env=False) as client:
                    user = {"role": "user", "content": "run"}
                    tool_result = {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
                    status, reply1 = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {"session_id": sid, "model": "test", "tools": tools, "messages": [user]},
                    )
                    assert status == 200, reply1
                    status, reply_trunc = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "tools": tools,
                            "messages": [user, _tool_turn("calling", "Bash", order1), tool_result],
                        },
                    )
                    assert status == 200, reply_trunc
                    status, reply_retry = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "tools": tools,
                            "messages": [
                                user,
                                _tool_turn("calling", "Bash", order2),
                                tool_result,
                                {"role": "user", "content": "retry"},
                            ],
                        },
                    )
                    assert status == 200, reply_retry

            turn1_prefix = forwarded[0] + out1
            assert forwarded[1][: len(turn1_prefix)] == turn1_prefix
            assert forwarded[2][: len(turn1_prefix)] == turn1_prefix

            observed = [reply1["id"], reply_trunc["id"], reply_retry["id"]]
            [rolled], stats = store.export_session(
                sid, observed, enable_last_assistant_rollback=True, return_stats=True
            )
            assert rolled["request_ids"] == [reply1["id"], reply_retry["id"]]
            assert stats["rollback_dropped_request_ids"] == [reply_trunc["id"]]
            assert stats["rollback_dropped_tokens"] == len(out_trunc)

            transcript = [
                user,
                _tool_turn("calling", "Bash", order2),
                tool_result,
                {"role": "user", "content": "retry"},
                {"role": "assistant", "content": "done"},
            ]
            legacy = store.export_training_trace(
                sid,
                messages=transcript,
                tools=tools,
                expected_request_ids=[reply1["id"], reply_retry["id"]],
            )
            assert legacy["request_ids"] == [reply1["id"], reply_retry["id"]]
            assert legacy["input_ids"] == rolled["input_ids"]
            assert legacy["response_ids"] == rolled["response_ids"]

        asyncio.run(scenario())


class TestAnthropicStopWordCleanerHTTP:
    """Deviation B：Anthropic 多文本块跨块停机符剥离与 trace 真实 output_ids 保留。"""

    @staticmethod
    def _anthropic_response(content: list[dict], output_ids: list[int], stop_reason: str) -> tuple[int, dict]:
        return 200, {
            "id": "backend-id",
            "type": "message",
            "role": "assistant",
            "model": "test",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 2, "output_tokens": len(output_ids)},
            "output_ids": output_ids,
            "output_token_logprobs": [[-0.25, token_id] for token_id in output_ids],
        }

    def test_deviation_b_anthropic_multi_text_blocks_strip_cross_block_and_keep_real_output_ids(self):
        # 行为：/v1/messages 响应多文本块尾部停机符跨块剥离并保留空文本块，客户端收到清洗结果，
        # 导出 trace 保留完整真实采样 output_ids。
        tok = _CodecTokenizer()
        store = _make_store("claude_code")
        sid = "p1-b-anthropic-blocks"
        stop_words = ("<|observation|>", "<|user|>", "<eos>")
        content = [{"type": "text", "text": "a<|observation|>"}, {"type": "text", "text": "<|user|>"}]
        output_ids = tok.encode("a<|observation|><|user|>")
        responses = [self._anthropic_response(content, output_ids, "end_turn")]

        def handler(_path: str, _body: dict) -> tuple[int, dict]:
            return responses.pop(0)

        async def scenario():
            async with _running_session_server(
                store, tok, handler, server_options={"stop_words": stop_words}
            ) as server:
                async with ClientSession(trust_env=False) as client:
                    status, reply = await _http_post(
                        client,
                        server.url,
                        _anthropic_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "max_tokens": 16,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )
                assert status == 200, reply
                assert reply["content"] == [{"type": "text", "text": "a"}, {"type": "text", "text": ""}]
                assert "output_ids" not in reply
                [trace] = store.export_session(sid, [reply["id"]])
                assert trace["response_ids"] == output_ids
                assert trace["labels"] == [-100] * len(trace["prompt_ids"]) + output_ids
                assert trace["finish_reason"] == "stop"

        asyncio.run(scenario())

    def test_deviation_b_non_text_block_stops_cross_block_stripping(self):
        # 行为：Anthropic 多块响应中 tool_use 等非文本块阻断跨块剥离，尾部空文本块保留但不越过工具块修剪前置文本。
        tok = _CodecTokenizer()
        store = _make_store("claude_code")
        sid = "p1-b-anthropic-tool-block"
        stop_words = ("<|observation|>", "<|user|>", "<eos>")
        content = [
            {"type": "text", "text": "a<|observation|>"},
            {"type": "tool_use", "id": "call_1", "name": "Edit", "input": {"file_path": "x.py"}},
            {"type": "text", "text": "<|user|>"},
        ]
        output_ids = tok.encode("a<|observation|><|user|>")
        responses = [self._anthropic_response(content, output_ids, "tool_use")]

        def handler(_path: str, _body: dict) -> tuple[int, dict]:
            return responses.pop(0)

        async def scenario():
            async with _running_session_server(
                store, tok, handler, server_options={"stop_words": stop_words}
            ) as server:
                async with ClientSession(trust_env=False) as client:
                    status, reply = await _http_post(
                        client,
                        server.url,
                        _anthropic_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "max_tokens": 16,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )
                assert status == 200, reply
                assert reply["content"] == [
                    {"type": "text", "text": "a<|observation|>"},
                    {"type": "tool_use", "id": "call_1", "name": "Edit", "input": {"file_path": "x.py"}},
                    {"type": "text", "text": ""},
                ]
                [trace] = store.export_session(sid, [reply["id"]])
                assert trace["response_ids"] == output_ids

        asyncio.run(scenario())

    def test_deviation_b_trailing_tool_use_strips_last_text_block_before_it(self):
        # 行为：尾部 tool_use 被跳过后定位最后文本块，并跨相邻文本块剥离停机符、保留空块与 tool_use。
        tok = _CodecTokenizer()
        store = _make_store("claude_code")
        sid = "p1-b-anthropic-trailing-tool"
        stop_words = ("<|observation|>", "<|user|>", "<eos>")
        content = [
            {"type": "text", "text": "a<|observation|>"},
            {"type": "text", "text": "<|user|>"},
            {"type": "tool_use", "id": "call_1", "name": "Edit", "input": {"file_path": "x.py"}},
        ]
        output_ids = tok.encode("a<|observation|><|user|>")
        responses = [self._anthropic_response(content, output_ids, "tool_use")]

        def handler(_path: str, _body: dict) -> tuple[int, dict]:
            return responses.pop(0)

        async def scenario():
            async with _running_session_server(
                store, tok, handler, server_options={"stop_words": stop_words}
            ) as server:
                async with ClientSession(trust_env=False) as client:
                    status, reply = await _http_post(
                        client,
                        server.url,
                        _anthropic_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "max_tokens": 16,
                            "messages": [{"role": "user", "content": "hi"}],
                        },
                    )
                assert status == 200, reply
                assert reply["content"] == [
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": ""},
                    {"type": "tool_use", "id": "call_1", "name": "Edit", "input": {"file_path": "x.py"}},
                ]
                [trace] = store.export_session(sid, [reply["id"]])
                assert trace["response_ids"] == output_ids

        asyncio.run(scenario())

    def test_on_response_strips_trace_assistant_without_mutating_worker_response(self):
        # 行为：on_response 仅生成清洗后的 assistant_msg 写入 trace，绝不修改原始 worker_resp 的嵌套 content 块。
        tok = _CodecTokenizer()
        store = _make_store("claude_code")
        server = _make_server(store, tok, stop_words=("<|observation|>", "<|user|>", "<eos>"))
        sid = "p1-b-raw-immutable"
        output_ids = tok.encode("a<|user|>")
        raw_response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"type": "text", "text": "a<|user|>"},
                            {"type": "text", "text": "<|user|>"},
                        ],
                    },
                    "finish_reason": "stop",
                    "output_ids": output_ids,
                    "output_token_logprobs": [[-0.25, token_id] for token_id in output_ids],
                }
            ]
        }
        before = copy.deepcopy(raw_response)

        async def scenario():
            await server.on_response(
                raw_response,
                FMT_OPENAI,
                {"session_id": sid, "model": "test", "messages": [{"role": "user", "content": "hi"}]},
                lease=RequestLease("r1", sid, 1, 0),
            )

        asyncio.run(scenario())
        assert raw_response == before
        node = store.forests[sid].nodes[0]
        stored_assistant = node.delta_messages[-1]
        assert stored_assistant["content"] == [{"type": "text", "text": "a"}, {"type": "text", "text": ""}]
        assert node.completion_ids == tuple(output_ids)


@pytest.fixture(scope="module")
def ray_runtime():
    ray.init(
        address="local",
        num_cpus=1,
        num_gpus=0,
        include_dashboard=False,
        _temp_dir="/tmp/opencode/ray-p1-" + uuid4().hex[:8],
        log_to_driver=False,
    )
    yield
    ray.shutdown()


class TestIncrementalR3DiagnosticsHTTP:
    """Deviation C：增量 R3 形状失配返回 500 并带完整诊断维度。"""

    def test_deviation_c_r3_shape_mismatch_returns_500_with_diagnostic_dimensions_and_no_commit(self, ray_runtime):
        # 行为：Turn 1 提交后，Turn 2 后端返回 1 行失配 R3 时 HTTP 500、零 Turn 2 落盘，
        # 错误响应包含 actual/expected/start_len/total_tokens/shape 诊断数值。
        tok = _CodecTokenizer()
        store = _make_store("claude_code")
        sid = "p1-c-r3-shape"
        out1 = tok.encode("r3-one")
        out2 = tok.encode("r3-two")
        forwarded: list[list[int]] = []
        turn2_meta: dict[str, int] = {}

        def handler(_path: str, body: dict) -> tuple[int, dict]:
            forwarded.append(list(body["input_ids"]))
            if "routed_experts_start_len" not in body:
                rows = len(body["input_ids"]) + len(out1) - 1
                routes = [[[row]] for row in range(rows)]
                status, payload = _openai_response({"role": "assistant", "content": "one"}, out1, "stop")
                payload["choices"][0]["routed_experts"] = routes
                return status, payload
            start_len = body["routed_experts_start_len"]
            total_tokens = len(body["input_ids"]) + len(out2)
            expected = total_tokens - 1 - start_len
            turn2_meta.update(
                start_len=start_len,
                total_tokens=total_tokens,
                expected=expected,
            )
            status, payload = _openai_response({"role": "assistant", "content": "two"}, out2, "stop")
            payload["choices"][0]["routed_experts"] = [[[7]]]
            return status, payload

        async def scenario():
            async with _running_session_server(
                store,
                tok,
                handler,
                server_options={
                    "enable_routed_experts": True,
                    "supports_routed_experts_start_len": True,
                },
            ) as server:
                async with ClientSession(trust_env=False) as client:
                    user = {"role": "user", "content": "start"}
                    status, reply1 = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {"session_id": sid, "model": "test", "messages": [user]},
                    )
                    assert status == 200, reply1
                    assert len(store.forests[sid].nodes) == 1
                    status2, body2 = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "messages": [user, {"role": "assistant", "content": "one"}, {"role": "user", "content": "next"}],
                        },
                    )
                assert status2 == 500, body2
                message = body2.get("message") or body2.get("error", {}).get("message") or json.dumps(body2)
                expected = turn2_meta["expected"]
                start_len = turn2_meta["start_len"]
                total_tokens = turn2_meta["total_tokens"]
                assert expected > 1
                assert "actual=1" in message
                assert f"expected={expected}" in message
                assert f"start_len={start_len}" in message
                assert f"total_tokens={total_tokens}" in message
                assert "shape=(1, 1, 1)" in message
                assert len(store.forests[sid].nodes) == 1
                [trace] = store.export_session(sid, [reply1["id"]])
                assert trace["request_ids"] == [reply1["id"]]

        asyncio.run(scenario())


class TestJ14MatcherRegressionHTTP:
    """J-14：重复键自反性、Claude Code 空白正文回放与 model_request 分叉诊断回归。"""

    def test_j14_duplicate_key_verbatim_echo_stays_single_leaf_and_mutation_forks(self):
        # 行为：strict/claude_code 下重复键 tool_call 参数逐字回显的 Turn 2/3 复用前缀并导出单叶；
        # 折叠或改写该重复键参数的 Turn 2 立即分叉为两根叶。
        async def scenario():
            async with ClientSession(trust_env=False) as client:
                for matcher_alias in ("strict", "claude_code"):
                    tok = _CodecTokenizer()
                    store = _make_store(matcher_alias)
                    tools = _tools("Bash")
                    duplicate_args = '{"command":"echo 1","command":"echo 2"}'
                    collapsed_args = '{"command":"echo 2"}'
                    user = {"role": "user", "content": "run bash"}
                    tool_result = {"role": "tool", "tool_call_id": "call_1", "content": "ok"}
                    out1 = tok.encode(f"{matcher_alias}-echo-1")
                    out2 = tok.encode(f"{matcher_alias}-echo-2")
                    out3 = tok.encode(f"{matcher_alias}-echo-3")
                    out_fork1 = tok.encode(f"{matcher_alias}-fork-1")
                    out_fork2 = tok.encode(f"{matcher_alias}-fork-2")
                    responses = [
                        _openai_response(_tool_turn("calling", "Bash", duplicate_args), out1, "tool_calls"),
                        _openai_response({"role": "assistant", "content": "done2"}, out2, "stop"),
                        _openai_response({"role": "assistant", "content": "done3"}, out3, "stop"),
                        _openai_response(_tool_turn("calling", "Bash", duplicate_args), out_fork1, "tool_calls"),
                        _openai_response({"role": "assistant", "content": "collapsed"}, out_fork2, "stop"),
                    ]
                    forwarded: list[list[int]] = []

                    def handler(_path: str, body: dict) -> tuple[int, dict]:
                        forwarded.append(list(body["input_ids"]))
                        return responses.pop(0)

                    async def run_case():
                        async with _running_session_server(store, tok, handler) as server:
                            sid = f"j14-dup-echo-{matcher_alias}"
                            status, reply1 = await _http_post(
                                client,
                                server.url,
                                _openai_request_path,
                                {"session_id": sid, "model": "test", "tools": tools, "messages": [user]},
                            )
                            assert status == 200, reply1
                            status, reply2 = await _http_post(
                                client,
                                server.url,
                                _openai_request_path,
                                {
                                    "session_id": sid,
                                    "model": "test",
                                    "tools": tools,
                                    "messages": [user, _tool_turn("calling", "Bash", duplicate_args), tool_result],
                                },
                            )
                            assert status == 200, reply2
                            status, reply3 = await _http_post(
                                client,
                                server.url,
                                _openai_request_path,
                                {
                                    "session_id": sid,
                                    "model": "test",
                                    "tools": tools,
                                    "messages": [
                                        user,
                                        _tool_turn("calling", "Bash", duplicate_args),
                                        tool_result,
                                        {"role": "assistant", "content": "done2"},
                                        {"role": "user", "content": "next"},
                                    ],
                                },
                            )
                            assert status == 200, reply3

                            turn1_prefix = forwarded[0] + out1
                            turn2_prefix = forwarded[1] + out2
                            assert forwarded[1][: len(turn1_prefix)] == turn1_prefix
                            assert forwarded[2][: len(turn2_prefix)] == turn2_prefix
                            [trace] = store.export_session(sid, [reply1["id"], reply2["id"], reply3["id"]])
                            assert trace["request_ids"] == [reply1["id"], reply2["id"], reply3["id"]]

                            fork_sid = f"j14-dup-collapse-{matcher_alias}"
                            status, fork1 = await _http_post(
                                client,
                                server.url,
                                _openai_request_path,
                                {"session_id": fork_sid, "model": "test", "tools": tools, "messages": [user]},
                            )
                            assert status == 200, fork1
                            status, fork2 = await _http_post(
                                client,
                                server.url,
                                _openai_request_path,
                                {
                                    "session_id": fork_sid,
                                    "model": "test",
                                    "tools": tools,
                                    "messages": [user, _tool_turn("calling", "Bash", collapsed_args), tool_result],
                                },
                            )
                            assert status == 200, fork2
                            fork_traces = store.export_session(fork_sid, [fork1["id"], fork2["id"]])
                            assert len(fork_traces) == 2
                            assert sorted(trace["request_ids"][0] for trace in fork_traces) == sorted(
                                [fork1["id"], fork2["id"]]
                            )

                    await run_case()

        asyncio.run(scenario())

    def test_j14_e2e2_whitespace_text_dropped_matches_only_with_claude_code(self, tmp_path):
        # 行为：Turn 1 含纯空白 text("\n\n") 而 Turn 2 仅回传 thinking+tool_use 时，
        # claude_code 命中 parent_seq=0 并复用 Turn 1 精确 token 前缀保持单叶；
        # strict 以 content_diff 分叉，导出两根叶。
        async def scenario():
            async with ClientSession(trust_env=False) as client:
                for matcher_alias, should_match in (("claude_code", True), ("strict", False)):
                    tok = _CodecTokenizer()
                    store = _make_store(matcher_alias)
                    sid = f"j14-e2e2-{matcher_alias}"
                    obs_dir = tmp_path / matcher_alias
                    tools = [
                        {
                            "name": "Bash",
                            "input_schema": {
                                "type": "object",
                                "properties": {"command": {"type": "string"}},
                            },
                        }
                    ]
                    out1 = tok.encode("bash-out")
                    out2 = tok.encode("done-out")
                    content1 = [
                        {"type": "thinking", "thinking": "plan"},
                        {"type": "text", "text": "\n\n"},
                        {"type": "tool_use", "id": "call_1", "name": "Bash", "input": {"command": "echo 1"}},
                    ]
                    content2 = [{"type": "text", "text": "done"}]
                    responses = [
                        TestAnthropicStopWordCleanerHTTP._anthropic_response(content1, out1, "tool_use"),
                        TestAnthropicStopWordCleanerHTTP._anthropic_response(content2, out2, "end_turn"),
                    ]
                    forwarded: list[list[int]] = []

                    def handler(_path: str, body: dict) -> tuple[int, dict]:
                        forwarded.append(list(body["input_ids"]))
                        return responses.pop(0)

                    async with _running_session_server(store, tok, handler) as server:
                        server.observation_dir = str(obs_dir)
                        server.run_id = "j14-e2e2"
                        req1 = {
                            "session_id": sid,
                            "model": "test",
                            "max_tokens": 16,
                            "tools": tools,
                            "messages": [{"role": "user", "content": [{"type": "text", "text": "run bash"}]}],
                        }
                        status, reply1 = await _http_post(client, server.url, _anthropic_request_path, req1)
                        assert status == 200, reply1
                        req2 = {
                            **req1,
                            "messages": [
                                *req1["messages"],
                                {
                                    "role": "assistant",
                                    "content": [
                                        {"type": "thinking", "thinking": "plan"},
                                        {
                                            "type": "tool_use",
                                            "id": "call_1",
                                            "name": "Bash",
                                            "input": {"command": "echo 1"},
                                        },
                                    ],
                                },
                                {
                                    "role": "user",
                                    "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": "ok"}],
                                },
                            ],
                        }
                        status, reply2 = await _http_post(client, server.url, _anthropic_request_path, req2)
                        assert status == 200, reply2

                    events = _read_model_request_events(obs_dir)
                    assert [(event["data"]["trace_parent_seq"], event["data"]["trace_mismatch_reason"]) for event in events] == (
                        [(None, "new_root"), (0, None)] if should_match else [(None, "new_root"), (None, "content_diff")]
                    )
                    turn1_prefix = forwarded[0] + out1
                    observed = [reply1["id"], reply2["id"]]
                    if should_match:
                        assert forwarded[1][: len(turn1_prefix)] == turn1_prefix
                        [trace] = store.export_session(sid, observed)
                        assert trace["request_ids"] == observed
                    else:
                        assert forwarded[1][: len(turn1_prefix)] != turn1_prefix
                        traces = store.export_session(sid, observed)
                        assert len(traces) == 2
                        assert sorted(trace["request_ids"][0] for trace in traces) == sorted(observed)

        asyncio.run(scenario())

    def test_j14_model_request_emits_trace_parent_seq_and_mismatch_reason(self, tmp_path):
        # 行为：model_request 事件记录 trace_parent_seq 与 trace_mismatch_reason：首轮 new_root、
        # 线性续写 None、非叶祖先处分叉 content_diff 与根级 content_diff/tool_args_diff。
        tok = _CodecTokenizer()
        store = _make_store("strict")
        tools = _tools("Bash")
        out_ids = {name: tok.encode(name) for name in ("a1", "a2", "a3", "b1", "b2", "c1", "c2")}
        responses = [
            _openai_response({"role": "assistant", "content": "one"}, out_ids["a1"], "stop"),
            _openai_response({"role": "assistant", "content": "two"}, out_ids["a2"], "stop"),
            _openai_response({"role": "assistant", "content": "three"}, out_ids["a3"], "stop"),
            _openai_response({"role": "assistant", "content": "b-one"}, out_ids["b1"], "stop"),
            _openai_response({"role": "assistant", "content": "b-two"}, out_ids["b2"], "stop"),
            _openai_response(
                _tool_turn("calling", "Bash", '{"command":"echo 1"}'), out_ids["c1"], "tool_calls"
            ),
            _openai_response({"role": "assistant", "content": "c-two"}, out_ids["c2"], "stop"),
        ]

        def handler(_path: str, body: dict) -> tuple[int, dict]:
            del body
            return responses.pop(0)

        async def scenario():
            async with _running_session_server(store, tok, handler) as server:
                server.observation_dir = str(tmp_path)
                server.run_id = "j14-obs"
                async with ClientSession(trust_env=False) as client:
                    user_a = {"role": "user", "content": "session a"}
                    status, _ = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {"session_id": "j14-obs-a", "model": "test", "tools": tools, "messages": [user_a]},
                    )
                    assert status == 200
                    status, _ = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": "j14-obs-a",
                            "model": "test",
                            "tools": tools,
                            "messages": [user_a, {"role": "assistant", "content": "one"}, {"role": "user", "content": "next"}],
                        },
                    )
                    assert status == 200
                    status, _ = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": "j14-obs-a",
                            "model": "test",
                            "tools": tools,
                            "messages": [
                                user_a,
                                {"role": "assistant", "content": "one"},
                                {"role": "user", "content": "different"},
                                {"role": "assistant", "content": "x"},
                            ],
                        },
                    )
                    assert status == 200

                    user_b = {"role": "user", "content": "session b"}
                    status, _ = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {"session_id": "j14-obs-b", "model": "test", "messages": [user_b]},
                    )
                    assert status == 200
                    status, _ = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": "j14-obs-b",
                            "model": "test",
                            "messages": [
                                {"role": "user", "content": "changed"},
                                {"role": "assistant", "content": "x"},
                            ],
                        },
                    )
                    assert status == 200

                    user_c = {"role": "user", "content": "session c"}
                    status, _ = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {"session_id": "j14-obs-c", "model": "test", "tools": tools, "messages": [user_c]},
                    )
                    assert status == 200
                    status, _ = await _http_post(
                        client,
                        server.url,
                        _openai_request_path,
                        {
                            "session_id": "j14-obs-c",
                            "model": "test",
                            "tools": tools,
                            "messages": [
                                user_c,
                                _tool_turn("calling", "Bash", '{"command":"echo 2"}'),
                                {"role": "tool", "tool_call_id": "call_1", "content": "ok"},
                            ],
                        },
                    )
                    assert status == 200

        asyncio.run(scenario())
        by_session: dict[str, list[tuple[int | None, str | None]]] = {}
        for event in _read_model_request_events(tmp_path):
            data = event["data"]
            by_session.setdefault(event["session_id"], []).append(
                (data["trace_parent_seq"], data["trace_mismatch_reason"])
            )
        assert by_session["j14-obs-a"] == [(None, "new_root"), (0, None), (0, "content_diff")]
        assert by_session["j14-obs-b"] == [(None, "new_root"), (None, "content_diff")]
        assert by_session["j14-obs-c"] == [(None, "new_root"), (None, "tool_args_diff")]


class TestJ15PreGenerationMultimodalRejectionHTTP:
    """J-15：LMDeploy 纯文本引擎多模态 400 作为预生成拒收安全结算，不投毒 RequestGate。"""

    def test_j15_anthropic_language_model_only_multimodal_400_settles_gate_and_allows_text_turn(self):
        # 行为：带 base64 image 块的 Anthropic /v1/messages 收到纯文本引擎 400 拒收时，
        # 返回 HTTP 400、零节点落盘、RequestGate 保持 open 且无 active/pending/failures，后续纯文本轮成功并可 drain。
        tok = _CodecTokenizer()
        store = _make_store("strict")
        sid = "j15-mm-unsupported"
        image_payload = {
            "session_id": sid,
            "model": "test",
            "max_tokens": 16,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "read image"},
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==",
                            },
                        },
                    ],
                }
            ],
        }
        text_output_ids = tok.encode("text-ok")
        responses = [
            (
                400,
                {
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "Multimodal input is not supported by this model.",
                    },
                },
            ),
            (
                200,
                {
                    "id": "backend-msg",
                    "type": "message",
                    "role": "assistant",
                    "model": "test",
                    "content": [{"type": "text", "text": "text-ok"}],
                    "stop_reason": "end_turn",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 2, "output_tokens": len(text_output_ids)},
                    "output_ids": text_output_ids,
                    "output_token_logprobs": [[-0.25, token_id] for token_id in text_output_ids],
                },
            ),
        ]
        upstream_paths: list[str] = []

        def handler(path: str, _body: dict) -> tuple[int, dict]:
            upstream_paths.append(path)
            return responses.pop(0)

        async def scenario():
            settings = CrossWeightUpdateRolloutConfig(wait_timeout=5)
            gate = RequestGate(wait_timeout=settings.wait_timeout, initially_open=False)
            async with _running_session_server(
                store, tok, handler, server_options={"request_gate": gate}
            ) as server:
                await gate.seal(1)
                await gate.drain(timeout=1)
                await gate.install_version(1, 0)
                await gate.reopen(1)
                async with ClientSession(trust_env=False) as client:
                    status, reply = await _http_post(
                        client, server.url, _anthropic_request_path, image_payload
                    )
                    assert status == 400, reply
                    assert store.list_sessions() == []
                    snapshot = gate.snapshot()
                    assert snapshot["open"] is True
                    assert snapshot["active"] == []
                    assert snapshot["pending_backend"] == {}
                    assert snapshot["failures"] == {}

                    status, text_reply = await _http_post(
                        client,
                        server.url,
                        _anthropic_request_path,
                        {
                            "session_id": sid,
                            "model": "test",
                            "max_tokens": 16,
                            "messages": [{"role": "user", "content": "hello"}],
                        },
                    )
                    assert status == 200, text_reply
                    assert text_reply["content"] == [{"type": "text", "text": "text-ok"}]
                    assert len(store.forests[sid].nodes) == 1
                    snapshot = gate.snapshot()
                    assert snapshot["open"] is True
                    assert snapshot["active"] == []
                    assert snapshot["pending_backend"] == {}
                    assert snapshot["failures"] == {}

                await gate.seal(2)
                drained = await gate.drain(timeout=1)
                assert drained["active"] == []
                assert drained["pending_backend"] == {}
                assert drained["failures"] == {}

        asyncio.run(scenario())
        assert upstream_paths == [_anthropic_request_path, _anthropic_request_path]


def _read_model_request_events(obs_dir: Path) -> list[dict]:
    events: list[dict] = []
    for path in sorted(obs_dir.glob("events.*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("event") == "model_request":
                events.append(row)
    events.sort(key=lambda row: row["time"])
    return events


def _node(
    *,
    request_id: str,
    parent_seq: int | None = None,
    prompt_delta_ids: tuple[int, ...] = (11,),
    completion_ids: tuple[int, ...] = (21,),
    finish_reason: str = "stop",
    delta_messages: tuple[dict, ...],
    tools=None,
    model_step: int = 0,
) -> TurnNode:
    return TurnNode.build_unsequenced(
        request_id=request_id,
        parent_seq=parent_seq,
        model_step=model_step,
        prompt_delta_ids=tuple(prompt_delta_ids),
        completion_ids=tuple(completion_ids),
        completion_logprobs=tuple(-0.25 for _ in completion_ids),
        expert_ref=None,
        expert_layout=None,
        routed_experts_shared=True,
        delta_messages=tuple(delta_messages),
        tools=tools,
        template_args={},
        media_keys=(),
        media_data=(),
        finish_reason=finish_reason,
        tool_call_count=0,
        shared_stop_text="",
        committed_at=0.0,
    )


class TestExportPipelinePolicySlots:
    """RolloutTraceStore.export_session 策略槽位：clean tie-break、picker 子集校验与保守回滚掩码。"""

    def test_clean_leaf_first_tie_break_false_vs_true_on_store_export_session(self):
        # 行为：同深度叶默认按逻辑 seq 顺序；clean_leaf_first_tie_break=True 时优先非截断干净叶，账本一致。
        store = _make_store("claude_code")
        sid = "p1-policy-tie"
        root = store.commit_turn(
            sid,
            _node(
                request_id="root",
                prompt_delta_ids=(11,),
                completion_ids=(21, 22),
                finish_reason="stop",
                delta_messages=(
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "root"},
                ),
            ),
        )
        store.commit_turn(
            sid,
            _node(
                request_id="trunc",
                parent_seq=root,
                prompt_delta_ids=(12,),
                completion_ids=(23,),
                finish_reason="length",
                delta_messages=(
                    {"role": "user", "content": "next"},
                    {"role": "assistant", "content": "partial"},
                ),
                model_step=1,
            ),
        )
        store.commit_turn(
            sid,
            _node(
                request_id="clean",
                parent_seq=root,
                prompt_delta_ids=(13,),
                completion_ids=(24,),
                finish_reason="stop",
                delta_messages=(
                    {"role": "user", "content": "next"},
                    {"role": "assistant", "content": "clean"},
                ),
                model_step=1,
            ),
        )
        observed = ["root", "trunc", "clean"]
        default_traces, default_stats = store.export_session(sid, observed, return_stats=True)
        clean_traces, clean_stats = store.export_session(
            sid, observed, clean_leaf_first_tie_break=True, return_stats=True
        )
        assert [trace["finish_reason"] for trace in default_traces] == ["length", "stop"]
        assert [trace["finish_reason"] for trace in clean_traces] == ["stop", "length"]
        assert default_traces[0]["labels"] == [-100, 21, 22, -100, -100]
        assert clean_traces[0]["labels"] == [-100, 21, 22, -100, 24]
        expected_stats = {
            "observed_generated_tokens": 4,
            "supervised_tokens": 3,
            "dropped_generated_tokens": 1,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 1,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }
        assert default_stats == expected_stats
        assert clean_stats == expected_stats

    def test_custom_picker_validates_pure_subset_and_rejects_non_leaf_duplicate_unknown(self):
        # 行为：自定义 picker 可合法选择纯子集；重复叶、未知 seq、非叶 seq 均抛 Invalid Pick ValueError。
        store = _make_store("claude_code")
        sid = "p1-policy-picker"
        root = store.commit_turn(
            sid,
            _node(
                request_id="root",
                delta_messages=(
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "root"},
                ),
            ),
        )
        store.commit_turn(
            sid,
            _node(
                request_id="left",
                parent_seq=root,
                delta_messages=(
                    {"role": "user", "content": "left"},
                    {"role": "assistant", "content": "left"},
                ),
            ),
        )
        store.commit_turn(
            sid,
            _node(
                request_id="right",
                parent_seq=root,
                delta_messages=(
                    {"role": "user", "content": "right"},
                    {"role": "assistant", "content": "right"},
                ),
            ),
        )
        observed = ["root", "left", "right"]
        picked = store.export_session(sid, observed, picker=lambda leaves, _: [leaves[1]])
        assert len(picked) == 1
        assert picked[0]["request_ids"] == ["root", "right"]

        with pytest.raises(ValueError, match="Invalid Pick result"):
            store.export_session(sid, observed, picker=lambda leaves, _: [leaves[0], leaves[0]])
        with pytest.raises(ValueError, match="Invalid Pick result: leaf_seq=99"):
            store.export_session(sid, observed, picker=lambda _leaves, _: [LeafTrace(leaf_seq=99, path=())])
        with pytest.raises(ValueError, match=f"Invalid Pick result: leaf_seq={root}"):
            store.export_session(
                sid, observed, picker=lambda _leaves, _: [LeafTrace(leaf_seq=root, path=(store.forests[sid].nodes[root],))]
            )

    def test_conservative_rollback_skips_merged_and_inserted_user_and_masks_truncated_leaf(self):
        # 行为：+39 合并 user 与末尾 system 前插入 user 均保守跳过回滚；
        # mask_truncated_turns=True 将被跳过的 length 叶标签全部置 -100 且账本守恒。
        store = _make_store("claude_code")
        merged_sid = "p1-policy-merged"
        system = {"role": "system", "content": "sys"}
        store.commit_turn(
            merged_sid,
            _node(
                request_id="old",
                prompt_delta_ids=(11,),
                completion_ids=(31, 32),
                finish_reason="length",
                delta_messages=(
                    system,
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "bad"},
                ),
            ),
        )
        store.commit_turn(
            merged_sid,
            _node(
                request_id="new",
                prompt_delta_ids=(12,),
                completion_ids=(33,),
                finish_reason="stop",
                delta_messages=(
                    system,
                    {"role": "user", "content": "task+39"},
                    {"role": "assistant", "content": "ok"},
                ),
                model_step=1,
            ),
        )
        merged_traces, merged_stats = store.export_session(
            merged_sid,
            ["old", "new"],
            enable_last_assistant_rollback=True,
            mask_truncated_turns=True,
            return_stats=True,
        )
        assert len(merged_traces) == 2
        old_trace = next(trace for trace in merged_traces if trace["request_ids"] == ["old"])
        new_trace = next(trace for trace in merged_traces if trace["request_ids"] == ["new"])
        assert old_trace["labels"] == [-100, -100, -100]
        assert new_trace["labels"] == [-100, 33]
        assert merged_stats == {
            "observed_generated_tokens": 3,
            "supervised_tokens": 1,
            "dropped_generated_tokens": 2,
            "rollback_dropped_tokens": 0,
            "unpromoted_ancestor_tokens": 0,
            "truncated_masked_tokens": 2,
            "rollback_dropped_request_ids": [],
            "unpromoted_ancestor_request_ids": [],
        }
        assert merged_stats["observed_generated_tokens"] == (
            merged_stats["supervised_tokens"]
            + merged_stats["truncated_masked_tokens"]
            + merged_stats["rollback_dropped_tokens"]
            + merged_stats["unpromoted_ancestor_tokens"]
        )

        inserted_sid = "p1-policy-inserted"
        store.commit_turn(
            inserted_sid,
            _node(
                request_id="old",
                prompt_delta_ids=(14,),
                completion_ids=(41, 42),
                finish_reason="length",
                delta_messages=(
                    system,
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "bad"},
                ),
            ),
        )
        store.commit_turn(
            inserted_sid,
            _node(
                request_id="new",
                prompt_delta_ids=(15,),
                completion_ids=(43,),
                finish_reason="stop",
                delta_messages=(
                    system,
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "bad"},
                    {"role": "user", "content": "+39"},
                    {"role": "system", "content": "tail"},
                    {"role": "assistant", "content": "ok"},
                ),
                model_step=1,
            ),
        )
        inserted_traces, inserted_stats = store.export_session(
            inserted_sid,
            ["old", "new"],
            enable_last_assistant_rollback=True,
            mask_truncated_turns=True,
            return_stats=True,
        )
        assert len(inserted_traces) == 2
        old_inserted = next(trace for trace in inserted_traces if trace["request_ids"] == ["old"])
        new_inserted = next(trace for trace in inserted_traces if trace["request_ids"] == ["new"])
        assert old_inserted["labels"] == [-100, -100, -100]
        assert new_inserted["labels"] == [-100, 43]
        assert inserted_stats["truncated_masked_tokens"] == 2
        assert inserted_stats["rollback_dropped_tokens"] == 0
        assert inserted_stats["supervised_tokens"] == 1
        assert inserted_stats["observed_generated_tokens"] == 3
        assert inserted_stats["observed_generated_tokens"] == (
            inserted_stats["supervised_tokens"]
            + inserted_stats["truncated_masked_tokens"]
            + inserted_stats["rollback_dropped_tokens"]
            + inserted_stats["unpromoted_ancestor_tokens"]
        )
