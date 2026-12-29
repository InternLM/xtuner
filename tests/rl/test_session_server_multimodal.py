"""SessionServer 原生多模态前缀树透传、协议辅助函数与 TraceStore 边界测试。

覆盖的行为（一级为 TestClass，二级为 test 函数）：

- TestMultimodalProtocolHelpers —— 多模态轨迹消息提取、脱敏哈希与图片 token 区间对齐/折叠：
  - test_collect_image_data_extracts_embedded_uris_and_rejects_external_or_video
  - test_image_trace_metadata_hashes_options_and_validates_objects
  - test_image_token_spans_aligns_multiple_images_and_rejects_mismatch
  - test_collapse_image_token_spans_and_errors
- TestNativeMultimodalHTTPTrace —— SessionServer 原生多模态前缀树 HTTP 透传、错误边界与回滚：
  - test_openai_and_anthropic_http_prefix_traces_preserve_tokens_and_observability
  - test_multimodal_http_rejects_bad_requests_with_400_and_fails_closed_on_500
  - test_resolve_render_options_rejects_non_dict_chat_template_kwargs
  - test_multimodal_prefix_http_shares_named_store_and_preserves_rollback
  - test_http_forward_request_verifies_forwarded_input_ids_without_prompt_token_ids
- TestTextTITO —— 纯文本 TITO 边界去重、截断保护与已渲染停止符负例：
  - test_text_tito_dedups_observation_boundary_and_keeps_r3_split
  - test_text_tito_length_truncation_preserves_leading_special_token
  - test_text_tito_dedups_glm_user_shared_boundary
  - test_text_tito_keeps_rendered_eos_and_skips_shared_stop_text
  - test_text_tito_strips_leaked_non_eos_stop_word_across_escape_and_echo_modes
  - test_stop_word_stripping_preserves_mid_assistant_and_non_assistant_literals
- TestMultimodalTITO —— 多模态 TITO 前缀折叠、边界去重、回退与纯文本转多模态衔接：
  - test_multimodal_tito_recovers_template_drift_across_turns
  - test_multimodal_tito_fallbacks_on_rewritten_history_or_changed_image
  - test_pure_text_to_multimodal_transition_reuses_text_prefix
  - test_string_list_content_turn1_to_multimodal_turn2_export
  - test_pure_text_on_response_skips_collect_image_data_when_flag_false
  - test_multimodal_tito_dedups_leading_newline_before_observation_boundary
  - test_text_parallel_tool_results_out_of_order_then_image_keeps_single_trace
  - test_multimodal_tito_skips_zero_token_finished_response_on_retry_but_allows_continuation
  - test_multimodal_tito_rejects_assistant_prefix_extension_and_reuses_stop_word_echo
  - test_multimodal_tito_incremental_r3_slices_routes_and_rejects_mismatch
  - test_multimodal_tito_incremental_r3_edge_cases
  - test_multimodal_tito_disables_incremental_r3_after_unrendered_turn
  - test_text_to_image_uses_selected_sibling_not_longest_matching_tokens
  - test_multimodal_tito_isolates_edited_tool_call_id_and_edited_tools
  - test_text_to_image_route_layout_mismatch_starts_separate_trace
  - test_multimodal_tito_ambiguous_same_tokens_sibling_starts_separate_trace
  - test_multimodal_tito_incremental_r3_reuses_unique_sibling_with_same_output_ids
  - test_text_to_image_does_not_forward_ineligible_history
  - test_text_to_image_multihop_blocks_ineligible_or_rewritten_ancestor
  - test_text_to_image_sibling_and_text_continuation_train_shared_parent_once
- TestRolloutTraceStoreMultimodalPrefix —— RolloutTraceStore 多模态前缀匹配、原子提交与隔离语义：
  - test_three_turns_export_with_route_and_image_deltas
  - test_partial_lcp_branches_at_last_complete_response
  - test_same_prompt_retry_keeps_both_responses_and_rejects_duplicate_request
  - test_commit_response_without_prompt_delta
  - test_identical_sampled_retries_do_not_guess_ancestor_provenance
  - test_same_tokens_with_changed_image_placement_do_not_reuse
  - test_prefix_is_session_local
  - test_get_turn_tokens_uses_exact_terminal_and_prompt_tail_across_nodes
  - test_get_turn_tokens_empty_text_generation_at_prompt_boundary
  - test_get_turn_tokens_rejects_missing_unleased_or_ambiguous_terminal
- TestTrialAgentLoopMultimodal —— TrialAgentLoop 公开链路与多模态训练回放重组行为：
  - test_trial_agent_loop_generate_sample_attaches_multimodal_training_inputs
  - test_materialize_training_segments_handles_response_images_and_text_retry_cleanup
  - test_materialize_rejects_missing_processor_or_per_image_span_mismatch_and_cleans_refs
  - test_rollout_teacher_scores_single_and_multibranch_traces
  - test_image_training_info_mutually_exclusive_mrope_and_mm_token_type_ids
- TestMultimodalTrainingEndToEnd —— 多模态轨迹到 TrainBatch packing、PackSpec 物化与 CriticWorker 的训练全链路：
  - test_materialize_train_batch_and_pack_spec_preserve_refs_and_positions
  - test_three_turn_response_images_materialize_and_resolve_with_routes
  - test_critic_worker_collect_values_handles_multimodal_batch_with_object_refs
"""

import asyncio
import base64
import io
import json
import socket
import threading
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
import ray
import torch
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from mini_agent import SequenceLimits
from PIL import Image
from test_session_finish_integration import cpu_ray_and_tokenizer, get_store  # noqa: F401
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import PreTrainedTokenizerFast, Qwen2VLImageProcessor, Qwen3VLProcessor
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor
from xtuner.v1.data_proto.messages.glm53_chat import sort_tool_messages
from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.model.compose.qwen3_vl import Qwen3VLDense4BConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.multimodal import image_training_info
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import TaskInput, Trial, TrialConfig, TrialResult
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import (
    TrialAgentLoopConfig,
    materialize_training_segments,
)
from xtuner.v1.rl.distillation import (
    DistillationTrainerAdapter,
    RolloutTeacherClient,
    RolloutTeacherConfig,
    TeacherTargetConfig,
)
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.multimodal import (
    collapse_image_token_spans,
    collect_image_data,
    image_token_spans,
    image_trace_metadata,
)
from xtuner.v1.rl.rollout.protocol_adapter import (
    FMT_ANTHROPIC,
    FMT_OPENAI,
    BadRequestError,
    anthropic_request_to_openai,
    resolve_render_options,
)
from xtuner.v1.rl.rollout.request_gate import RequestLease
from xtuner.v1.rl.rollout.session_forest import TurnNode
from xtuner.v1.rl.rollout.session_server import (
    PreparedTurn,
    SessionServer,
    SessionServerActor,
)
from xtuner.v1.rl.rollout.turn_codec import (
    resolve_stop_words,
    strip_messages_stop_words,
    strip_stop_words,
)
from xtuner.v1.rl.trace import get_trace_env_vars
from xtuner.v1.rl.trainer.critic_worker import CriticWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch


def image_uri(color: str = "red", size: tuple[int, int] = (8, 8)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_openai_request(images: list[str], *, session_id: str = "s") -> dict:
    content = [{"type": "text", "text": "read"}, *({"type": "image_url", "image_url": {"url": u}} for u in images)]
    return {"session_id": session_id, "model": "test", "messages": [{"role": "user", "content": content}]}


def make_anthropic_request(images: list[str], *, session_id: str = "s") -> dict:
    content = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": u.split(",", 1)[1]}}
        for u in images
    ]
    return {
        "session_id": session_id,
        "model": "test",
        "max_tokens": 10,
        "messages": [{"role": "user", "content": content}],
    }


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _spawn_actor(backend_url: str, tokenizer_path: str, *, model_step: int = 0, **options):
    trace_env = get_trace_env_vars()
    runtime_env = {"env_vars": trace_env} if trace_env else None
    actor = ray.remote(num_cpus=0, num_gpus=0, max_restarts=0, runtime_env=runtime_env)(SessionServerActor).remote(
        backend_url,
        tokenizer_path,
        "127.0.0.1",
        _free_port(),
        2,
        cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(wait_timeout=2),
        **options,
    )
    url = ray.get(actor.start.remote())
    ray.get(actor.seal_requests.remote(1))
    ray.get(actor.install_request_version.remote(1, model_step))
    ray.get(actor.reopen_requests.remote(1))
    return actor, url


def _stop_actor(actor) -> None:
    try:
        ray.get(actor.stop.remote())
    finally:
        ray.kill(actor, no_restart=True)


@asynccontextmanager
async def concurrent_session_actors(specs: list[dict], tokenizer_path: str):
    """Launch and tear down SessionServerActors."""
    actors = [
        _spawn_actor(s["backend_url"], tokenizer_path, model_step=s.get("model_step", 0), **s.get("options", {}))
        for s in specs
    ]
    try:
        yield actors
    finally:
        for actor, _ in actors:
            _stop_actor(actor)


class TestMultimodalProtocolHelpers:
    """原生多模态轨迹协议辅助函数与校验行为（public: collect_image_data / image_trace_metadata /
    image_token_spans）。"""

    def test_collect_image_data_extracts_embedded_uris_and_rejects_external_or_video(self):
        # 行为：collect_image_data 提取多轮与 tool 消息中的 data:image/ URI，并拒绝外链、video 及非法块结构。
        red, blue = image_uri("red"), image_uri("blue")
        messages = [
            *make_openai_request([red])["messages"],
            {"role": "assistant", "content": "checking tool"},
            {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": blue}}]},
        ]
        assert collect_image_data(messages) == [red, blue]

        assert collect_image_data([{"role": "user", "content": ["plain text"]}]) == []

        for bad_messages in (
            ["not-a-dict"],
            [{"role": "user", "content": [123]}],
            make_openai_request(["file:///workspace/image.png"])["messages"],
            make_openai_request(["https://example.com/image.png"])["messages"],
            [{"role": "user", "content": [{"type": "image", "image_url": {"url": red}}]}],
            [{"role": "user", "content": [{"type": "video", "video": {"url": "v.mp4"}}]}],
            [{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "v.mp4"}}]}],
        ):
            with pytest.raises(ValueError):
                collect_image_data(bad_messages)

    def test_image_trace_metadata_hashes_options_and_validates_objects(self):
        # 行为：image_trace_metadata 将图片 URL 脱敏为 sha256 键并区分图片选项，同时拒绝非法消息结构。
        red = image_uri("red")
        low = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "read"},
                    {"type": "image_url", "image_url": {"url": red, "detail": "low"}},
                ],
            }
        ]
        high = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "read"},
                    {"type": "image_url", "image_url": {"url": red, "detail": "high"}},
                ],
            }
        ]

        transcript_low, keys_low = image_trace_metadata(low)
        _, keys_high = image_trace_metadata(high)
        assert len(keys_low) == 1 and len(keys_high) == 1 and keys_low != keys_high
        assert transcript_low[0]["content"][0] == {"type": "text", "text": "read"}
        assert transcript_low[0]["content"][1]["image_url"] == {"url": f"sha256:{keys_low[0]}", "detail": "low"}

        str_transcript, str_keys = image_trace_metadata(
            [{"role": "user", "content": ["plain text", {"type": "image_url", "image_url": {"url": red}}]}]
        )
        assert str_transcript[0]["content"][0] == "plain text"
        assert len(str_keys) == 1

        for bad_messages in (
            ["not-a-dict"],
            [{"role": "user", "content": [123]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": "not-a-dict"}]}],
        ):
            with pytest.raises(ValueError):
                image_trace_metadata(bad_messages)

    def test_image_trace_metadata_memoizes_sha256_across_turns(self):
        # 行为：同一图片块在多轮或请求/响应重复哈希时命中 LRU 缓存，且与直接 json.dumps+sha256 结果字节一致。
        import hashlib

        from xtuner.v1.rl.rollout.multimodal import _hash_image_url_block

        _hash_image_url_block.cache_clear()
        red = image_uri("red")
        blocks = [
            {"type": "image_url", "image_url": {"url": red}},
            {"type": "image_url", "image_url": {"url": red, "detail": "high"}},
            {"type": "image_url", "image_url": {"url": red, "detail": "high", "extra": 1}, "meta": "x"},
        ]
        messages = [{"role": "user", "content": blocks}]
        expected = [hashlib.sha256(json.dumps(b, sort_keys=True).encode()).hexdigest() for b in blocks]

        _, keys1 = image_trace_metadata(messages)
        info1 = _hash_image_url_block.cache_info()
        _, keys2 = image_trace_metadata(messages)
        info2 = _hash_image_url_block.cache_info()

        assert keys1 == expected and keys2 == expected
        assert info1.misses == 3 and info1.hits == 0
        assert info2.misses == 3 and info2.hits == 3

    def test_image_token_spans_aligns_multiple_images_and_rejects_mismatch(self):
        # 行为：image_token_spans 识别多图占位区间并在区间数与图片数不匹配时抛错。
        assert image_token_spans([10, 99, 99, 11, 99, 12], 99, 2) == [(1, 3), (4, 5)]
        assert image_token_spans([99, 99, 11, 99], 99, 2) == [(0, 2), (3, 4)]
        with pytest.raises(ValueError, match="image token spans"):
            image_token_spans([10, 99, 99, 11], 99, 2)

    def test_collapse_image_token_spans_and_errors(self):
        # 行为：collapse_image_token_spans 折叠变长图片占位区间，并在 0 图含占位符或区间数不匹配时抛错。
        zero_img = [10, 11, 12]
        collapsed_zero = collapse_image_token_spans(zero_img, 99, 0)
        assert collapsed_zero == [10, 11, 12]
        assert collapsed_zero is not zero_img

        multi_spans = [99, 99, 99, 10, 99, 11, 12, 99, 99, 99, 99, 13]
        assert collapse_image_token_spans(multi_spans, 99, 3) == [99, 10, 99, 11, 12, 99, 13]

        with pytest.raises(ValueError, match="Unexpected image placeholder"):
            collapse_image_token_spans([10, 99, 11], 99, 0)

        for bad_tokens, count in (([10, 99, 99, 11], 2), ([10, 99, 11, 99, 12], 1)):
            with pytest.raises(ValueError, match="image token spans"):
                collapse_image_token_spans(bad_tokens, 99, count)


@pytest.fixture(scope="module")
def mm_http_actor(cpu_ray_and_tokenizer, tmp_path_factory):  # noqa: F811
    """Share one prefix-tree SessionServerActor and mutable upstream handler
    across HTTP tests."""
    handler_box: list = [lambda _path, _body: (200, {})]

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            status, payload = handler_box[0](self.path, body)
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    obs_dir = tmp_path_factory.mktemp("mm-obs")
    backend_url = f"http://127.0.0.1:{server.server_port}"
    actor, url = _spawn_actor(
        backend_url,
        cpu_ray_and_tokenizer,
        model_step=7,
        enable_return_routed_experts=True,
        supports_routed_experts_start_len=True,
        observation_dir=str(obs_dir),
        run_id="mm-http-test",
        multimodal_trace_image_token_id=99,
    )
    try:
        yield actor, url, backend_url, obs_dir, handler_box
    finally:
        _stop_actor(actor)
        server.shutdown()
        server.server_close()


class TestNativeMultimodalHTTPTrace:
    """SessionServer 原生多模态前缀树 HTTP 透传、错误边界与跨 actor 复用行为。"""

    def test_openai_and_anthropic_http_prefix_traces_preserve_tokens_and_observability(self, mm_http_actor):
        # 行为：OpenAI 与 Anthropic 多模态多轮请求共享前缀树原子落盘、复用增量前缀并记录 input_tokens。
        actor, url, _backend_url, obs_dir, handler_box = mm_http_actor

        async def scenario():
            red, blue = image_uri(), image_uri("blue")
            turn_prompts = ([10, 99, 11], [10, 99, 11, 20, 12, 99, 13])
            turn_images = ([red], [red, blue])
            sent_by_fmt: dict[str, list[list[dict]]] = {FMT_OPENAI: [], FMT_ANTHROPIC: []}
            calls_by_fmt: dict[str, list[dict]] = {FMT_OPENAI: [], FMT_ANTHROPIC: []}

            def handle_post(path: str, body: dict) -> tuple[int, dict]:
                fmt = FMT_ANTHROPIC if path.endswith("/v1/messages") else FMT_OPENAI
                index = len(calls_by_fmt[fmt])
                assert body["messages"] == sent_by_fmt[fmt][index]
                for stripped in ("input_ids", "routed_experts_start_len", "image_data", "session_id"):
                    assert stripped not in body
                assert body["return_token_ids"] and body["return_logprob"] and body["return_routed_experts"]
                calls_by_fmt[fmt].append(body)
                prompt = turn_prompts[index]
                fields = {
                    "output_ids": [20 + index],
                    "output_token_logprobs": [[-0.25, 20 + index]],
                    "routed_experts": [[[row + 1]] for row in range(len(prompt))],
                }
                payload = (
                    {
                        "choices": [
                            {
                                **fields,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": f"reply {index}"},
                            }
                        ]
                    }
                    if fmt == FMT_OPENAI
                    else {**fields, "stop_reason": "end_turn", "content": [{"type": "text", "text": f"reply {index}"}]}
                )
                return 200, {"id": "external-id", "prompt_token_ids": prompt, **payload}

            handler_box[0] = handle_post
            async with ClientSession(trust_env=False) as client:
                store = get_store()
                for fmt, path in ((FMT_OPENAI, "/v1/chat/completions"), (FMT_ANTHROPIC, "/v1/messages")):
                    sid = f"native-{fmt}"
                    request_ids = []
                    history: list[dict] = []
                    for idx, images in enumerate(turn_images):
                        turn_imgs = images if idx == 0 else images[len(turn_images[idx - 1]) :]
                        req = (
                            make_openai_request(turn_imgs, session_id=sid)
                            if fmt == FMT_OPENAI
                            else make_anthropic_request(turn_imgs, session_id=sid)
                        )
                        if idx > 0:
                            req["messages"] = [
                                *history,
                                {"role": "assistant", "content": f"reply {idx - 1}"},
                                *req["messages"],
                            ]
                        history = list(req["messages"])
                        req.update(input_ids=[7], routed_experts_start_len=100, image_data=["client-stale"])
                        sent_by_fmt[fmt].append(req["messages"])
                        async with client.post(url + path, json=req) as response:
                            assert response.status == 200, await response.text()
                            reply = await response.json()
                        assert "prompt_token_ids" not in reply
                        request_ids.append(reply["id"])

                    await actor.finish_agent_session.remote(sid, 2)
                    [part], stats = await store.export_session.remote(
                        sid, request_ids, require_routed_experts=True, return_stats=True
                    )
                    assert await store.release_sessions.remote([sid]) == [sid]
                    assert stats["supervised_tokens"] == 2
                    assert part["request_ids"] == request_ids
                    assert part["image_data"] == [red, blue]
                    assert part["image_data_in_response"]
                    assert part["prompt_ids"] == turn_prompts[0]
                    assert part["input_ids"] == [*turn_prompts[1], 21]
                    assert part["labels"] == [-100, -100, -100, 20, -100, -100, -100, 21]
                    assert part["logprobs"] == [0.0, 0.0, 0.0, -0.25, 0.0, 0.0, 0.0, -0.25]
                    assert part["response_model_steps"] == [7, 7, 7, 7, 7]
                    routes = np.concatenate([await ref for ref in part["routed_experts"]])
                    np.testing.assert_array_equal(routes[:, 0, 0], np.arange(len(part["input_ids"])))
                    proc = _make_mm_processor()
                    states = materialize_training_segments(
                        RolloutState(message=[]), [part], score=1.0, terminal="Submitted", pack=128, processor=proc
                    )
                    model_cfg = SimpleNamespace(n_routed_experts=8, num_hidden_layers=1, num_experts_per_tok=1)
                    pack_len = len(part["input_ids"]) - 1
                    batch = _make_mm_train_batch(
                        states,
                        pack_max_length=pack_len,
                        model_cfg=model_cfg,
                        pack_loss_keys=["rollout_logprobs"],
                    )
                    pack = batch.pack(
                        (0,),
                        PackSpec(need_visual=True, need_routed_experts=False, loss_keys=None, device="cpu"),
                    )
                    assert pack.seq_ctx.input_ids.tolist() == [part["input_ids"][:-1]]
                    assert pack.loss_fields["shifted_labels"].tolist() == [part["labels"][1:]]
                    assert pack.loss_fields["rollout_logprobs"].tolist() == [part["logprobs"][1:]]
                    resolved = next(
                        batch.iter_packs(
                            [(0,)],
                            PackSpec(need_visual=True, need_routed_experts=True, device="cpu"),
                        )
                    )
                    assert resolved.seq_ctx.pixel_values.shape == (4 * len(part["image_data"]), 3)
                    assert resolved.seq_ctx.rollout_routed_experts.shape == (pack_len, 1, 1)

                model_events = [
                    json.loads(line)
                    for obs_file in Path(obs_dir).rglob("*.jsonl")
                    for line in obs_file.read_text().splitlines()
                    if line.strip()
                ]
                request_events = [
                    ev
                    for ev in model_events
                    if ev.get("event") == "model_request" and (ev.get("data") or {}).get("input_tokens") is not None
                ]
                assert len(request_events) == 2 * len(turn_prompts)
                assert sorted(ev["data"]["input_tokens"] for ev in request_events) == sorted(
                    [len(p) for p in turn_prompts] * 2
                )

        asyncio.run(scenario())

    def test_multimodal_http_rejects_bad_requests_with_400_and_fails_closed_on_500(
        self,
        cpu_ray_and_tokenizer,  # noqa: F811
        mm_http_actor,  # noqa: F811
    ):
        # 行为：客户端非法请求返回 HTTP 400；无 lease / 无 image_token_id 或后端响应非法时 fail-closed 返回 HTTP 500。
        _actor, url, backend_url, _obs_dir, handler_box = mm_http_actor

        with pytest.raises(ValueError, match="non-negative int"):
            SessionServer(backend_url, cpu_ray_and_tokenizer, multimodal_trace_image_token_id=-1)

        async def scenario():
            upstream_calls = []
            next_backend_payload: dict = {}

            def handle_post(_path: str, body: dict) -> tuple[int, dict]:
                upstream_calls.append(body)
                return 200, dict(next_backend_payload)

            handler_box[0] = handle_post
            valid_resp = {
                "prompt_token_ids": [10, 99],
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                        "output_ids": [2],
                        "output_token_logprobs": [[-0.1, 2]],
                        "routed_experts": [[[1]], [[2]]],
                    }
                ],
            }

            async with ClientSession(trust_env=False) as client:
                # 1. 无 request_gate（无 lease）：stream=True -> 400；非流多模态 -> 500 fail-closed。
                nongate_server = SessionServer(
                    backend_url,
                    cpu_ray_and_tokenizer,
                    host="127.0.0.1",
                    port=_free_port(),
                    multimodal_trace_image_token_id=99,
                )
                await nongate_server.start()
                try:
                    stream_req = {**make_openai_request([image_uri()], session_id="bad-stream"), "stream": True}
                    async with client.post(nongate_server.url + "/v1/chat/completions", json=stream_req) as resp:
                        assert resp.status == 400
                    next_backend_payload.update(valid_resp)
                    async with client.post(
                        nongate_server.url + "/v1/chat/completions",
                        json=make_openai_request([image_uri()], session_id="no-lease"),
                    ) as resp:
                        assert resp.status == 500
                finally:
                    await nongate_server.stop()

                # 2. 有 lease 但未配置 multimodal_trace_image_token_id -> 500 fail-closed。
                async with concurrent_session_actors(
                    [{"backend_url": backend_url, "model_step": 1}], cpu_ray_and_tokenizer
                ) as [(_no_tid_actor, no_tid_url)]:
                    async with client.post(
                        no_tid_url + "/v1/chat/completions",
                        json=make_openai_request([image_uri()], session_id="no-img-tid"),
                    ) as resp:
                        assert resp.status == 500

                upstream_calls.clear()

                # 3. 客户端校验错误均映射为 HTTP 400，且不触达后端。
                def ant_bad(sid, block):
                    return {
                        "session_id": sid,
                        "model": "test",
                        "max_tokens": 10,
                        "messages": [{"role": "user", "content": [{"type": "image", "source": block}]}],
                    }

                bad_requests = [
                    (
                        "/v1/chat/completions",
                        {**make_openai_request([image_uri()], session_id="bad-1"), "stream": True},
                    ),
                    (
                        "/v1/chat/completions",
                        {
                            **make_openai_request([image_uri()], session_id="bad-2"),
                            "mm_processor_kwargs": {"max_pixels": 64},
                        },
                    ),
                    (
                        "/v1/chat/completions",
                        {**make_openai_request([image_uri()], session_id="bad-3"), "media_io_kwargs": {"timeout": 1}},
                    ),
                    ("/v1/chat/completions", make_openai_request(["http://example.com/a.png"], session_id="bad-4")),
                    (
                        "/v1/chat/completions",
                        {
                            "session_id": "bad-5",
                            "model": "test",
                            "messages": [{"role": "user", "content": [{"type": "video", "video": {"url": "v.mp4"}}]}],
                        },
                    ),
                    ("/v1/messages", ant_bad("bad-6", {"type": "base64", "media_type": "image/png", "data": ""})),
                    ("/v1/messages", ant_bad("bad-7", {"type": "url", "url": "https://example.com/a.png"})),
                ]
                for path, payload in bad_requests:
                    async with client.post(url + path, json=payload) as resp:
                        assert resp.status == 400, f"expected 400 for {payload['session_id']}, got {resp.status}"
                assert upstream_calls == []

                # 4. 后端响应缺失 prompt_token_ids / output_ids / routed_experts 时 fail-closed 返回 500，且不留脏 trace。
                base_choice = {"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}
                full_choice = {**base_choice, "output_ids": [2], "output_token_logprobs": [[-0.1, 2]]}
                bad_responses = [
                    ("missing-prompt", {"choices": [{**full_choice, "routed_experts": [[[1]], [[2]]]}]}),
                    ("missing-output", {"prompt_token_ids": [10, 99], "choices": [base_choice]}),
                    ("missing-routes", {"prompt_token_ids": [10, 99], "choices": [full_choice]}),
                ]
                store = get_store()
                for sid, resp_payload in bad_responses:
                    next_backend_payload.clear()
                    next_backend_payload.update(resp_payload)
                    async with client.post(
                        url + "/v1/chat/completions", json=make_openai_request([image_uri()], session_id=sid)
                    ) as resp:
                        assert resp.status == 500
                    assert sid not in await store.list_sessions.remote()
                assert "no-lease" not in await store.list_sessions.remote()
                assert "no-img-tid" not in await store.list_sessions.remote()

        asyncio.run(scenario())

    def test_resolve_render_options_rejects_non_dict_chat_template_kwargs(self, mm_http_actor):
        # 行为：非 dict 的 chat_template_kwargs 在 resolve_render_options 中抛出 BadRequestError，且在纯文本与多模态 HTTP 路径均返回 400。
        for bad_kwargs in ("invalid", [1, 2]):
            with pytest.raises(BadRequestError, match="chat_template_kwargs must be a JSON object"):
                resolve_render_options({"chat_template_kwargs": bad_kwargs}, FMT_OPENAI)

        _actor, url, _backend_url, _obs_dir, handler_box = mm_http_actor

        async def scenario():
            upstream_calls = []

            def handle_post(_path: str, body: dict) -> tuple[int, dict]:
                upstream_calls.append(body)
                return 200, {}

            handler_box[0] = handle_post
            red = image_uri("red")
            async with ClientSession(trust_env=False) as client:
                for idx, bad_kwargs in enumerate(("invalid", [1, 2])):
                    mm_req = {
                        **make_openai_request([red], session_id=f"bad-ctk-mm-{idx}"),
                        "chat_template_kwargs": bad_kwargs,
                    }
                    text_req = {
                        "session_id": f"bad-ctk-text-{idx}",
                        "model": "test",
                        "messages": [{"role": "user", "content": "hello"}],
                        "chat_template_kwargs": bad_kwargs,
                    }
                    for payload in (mm_req, text_req):
                        async with client.post(url + "/v1/chat/completions", json=payload) as resp:
                            assert resp.status == 400, f"expected 400 for {payload['session_id']}, got {resp.status}"
            assert upstream_calls == []

        asyncio.run(scenario())

    def test_multimodal_prefix_http_shares_named_store_and_preserves_rollback(
        self,
        cpu_ray_and_tokenizer,  # noqa: F811
    ):
        # 行为：跨步号双 SessionServerActor 并发起停共享命名 RolloutTraceStore，完成多模态前缀复用、回滚裁剪与含占位符响应拦截。
        async def scenario():
            red, blue = image_uri(), image_uri("blue")
            first_prompt = [10, 99, 11]
            second_prompt = [*first_prompt, 20, 12, 99, 13]
            prompts = iter((first_prompt, second_prompt, [*second_prompt, 24, 14]))
            calls = []

            async def backend(request):
                body = await request.json()
                calls.append(body)
                is_bad = body.get("model") == "bad-placeholder"
                token = 99 if is_bad else 19 + len(calls)
                return web.json_response(
                    {
                        "id": "backend-id",
                        "prompt_token_ids": first_prompt if is_bad else next(prompts),
                        "choices": [
                            {
                                "message": {"role": "assistant", "content": f"reply {token}"},
                                "finish_reason": "stop",
                                "output_ids": [token],
                                "output_token_logprobs": [[-0.25, token]],
                            }
                        ],
                    }
                )

            path = "/v1/chat/completions"
            app = web.Application()
            app.router.add_post(path, backend)
            req = make_openai_request([red], session_id="prefix-rollback")
            async with (
                TestServer(app) as upstream,
                concurrent_session_actors(
                    [
                        {
                            "backend_url": str(upstream.make_url("/")),
                            "model_step": step,
                            "options": {"multimodal_trace_image_token_id": 99},
                        }
                        for step in (7, 8)
                    ],
                    cpu_ray_and_tokenizer,
                ) as [(first_actor, first_url), (second_actor, second_url)],
                ClientSession(trust_env=False) as client,
            ):
                async with client.post(first_url + path, json=req) as resp:
                    assert resp.status == 200, await resp.text()
                    first = await resp.json()
                req["messages"].extend(
                    [
                        {"role": "assistant", "content": "reply 20"},
                        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": blue}}]},
                    ]
                )
                async with client.post(second_url + path, json=req) as resp:
                    assert resp.status == 200, await resp.text()
                    second = await resp.json()
                req["messages"].extend(
                    [{"role": "assistant", "content": "edited second reply"}, {"role": "user", "content": "continue"}]
                )
                async with client.post(second_url + path, json=req) as resp:
                    assert resp.status == 200, await resp.text()
                    third = await resp.json()

                # 后端响应含 image_token_id 占位符时 fail-closed 返回 500，且不污染 store。
                bad_req = {**make_openai_request([red], session_id="bad-resp-img-token"), "model": "bad-placeholder"}
                async with client.post(first_url + path, json=bad_req) as resp:
                    assert resp.status == 500

                sid = req["session_id"]
                await first_actor.finish_agent_session.remote(sid, 2)
                await second_actor.finish_agent_session.remote(sid, 2)
                store = get_store()
                assert "bad-resp-img-token" not in await store.list_sessions.remote()
                observed = [first["id"], second["id"], third["id"]]
                branches = await store.export_session.remote(sid, observed)
                assert [part["request_ids"] for part in branches] == [[first["id"], rid] for rid in observed[1:]]
                [part], stats = await store.export_session.remote(
                    sid, observed, enable_last_assistant_rollback=True, return_stats=True
                )
                assert part["request_ids"] == [first["id"], third["id"]]
                assert part["prompt_ids"] == first_prompt
                assert part["response_ids"] == [20, 12, 99, 13, 24, 14, 22]
                assert part["response_model_steps"] == [7, 8, 8, 8, 8, 8, 8]
                assert part["image_data"] == [red, blue]
                assert stats["rollback_dropped_request_ids"] == [second["id"]]
                assert stats["observed_generated_tokens"] == 3
                assert stats["supervised_tokens"] == 2
                assert await store.release_sessions.remote([sid]) == [sid]

        asyncio.run(scenario())

    def test_http_forward_request_verifies_forwarded_input_ids_without_prompt_token_ids(self, mm_http_actor):
        # 行为：真实 HTTP _forward_request 透传 forwarded_input_ids，在后端省略 prompt_token_ids 时仍可校验并允许纯文本转多模态复用。
        actor, url, _backend_url, _obs_dir, handler_box = mm_http_actor

        async def scenario():
            red = image_uri()
            forwarded_inputs: list[list[int]] = []

            def handle_post(_path: str, body: dict) -> tuple[int, dict]:
                assert body["return_token_ids"] and body["return_logprob"] and body["return_routed_experts"]
                if "input_ids" in body:
                    assert body["messages"] == []
                    forwarded_inputs.append(list(body["input_ids"]))
                    start = body.get("routed_experts_start_len", 0)
                    routes = [[[10 + i]] for i in range(start, len(body["input_ids"]))]
                    return 200, {
                        "id": f"ext-ok-{len(forwarded_inputs)}",
                        "choices": [_plain_choice("ok", [2], routes=routes)],
                    }

                prompt = [*forwarded_inputs[-1], 2, 12, 99, 13]
                routes = [[[20 + i]] for i in range(len(prompt))]
                return 200, {
                    "id": "ext-ok-mm",
                    "prompt_token_ids": prompt,
                    "choices": [_plain_choice("done", [20], routes=routes)],
                }

            handler_box[0] = handle_post
            store = get_store()
            async with ClientSession(trust_env=False) as client:
                sid = "http-forwarded-ids-ok"
                req1 = {"session_id": sid, "model": "test", "messages": [{"role": "user", "content": "ok"}]}
                async with client.post(url + "/v1/chat/completions", json=req1) as resp:
                    assert resp.status == 200, await resp.text()
                    r1 = await resp.json()

                req2 = {
                    **req1,
                    "messages": [
                        *req1["messages"],
                        {"role": "assistant", "content": "ok"},
                        {"role": "user", "content": "ok"},
                    ],
                }
                async with client.post(url + "/v1/chat/completions", json=req2) as resp:
                    assert resp.status == 200, await resp.text()
                    r2 = await resp.json()
                assert len(forwarded_inputs) == 2

                req3 = {
                    **req2,
                    "messages": [
                        *req2["messages"],
                        {"role": "assistant", "content": "ok"},
                        make_openai_request([red], session_id=sid)["messages"][0],
                    ],
                }
                async with client.post(url + "/v1/chat/completions", json=req3) as resp:
                    assert resp.status == 200, await resp.text()
                    r3 = await resp.json()

                await actor.finish_agent_session.remote(sid, 3)
                [merged] = await store.export_session.remote(
                    sid, [r1["id"], r2["id"], r3["id"]], require_routed_experts=True
                )
                assert merged["request_ids"] == [r1["id"], r2["id"], r3["id"]]
                assert merged["image_data"] == [red]
                assert merged["image_data_in_response"] is True
                assert await store.release_sessions.remote([sid]) == [sid]

        asyncio.run(scenario())


@pytest.fixture
def trace_store(cpu_ray_and_tokenizer):  # noqa: F811
    store = get_store()
    yield store
    ray.get(store.release_all.remote())


def _commit_store_turn(
    store,
    rid: str,
    prompt: list[int],
    output: list[int],
    messages: list[dict],
    *,
    session_id: str = "s",
    step: int = 0,
    routes: np.ndarray | None = None,
    image_token_id: int = 99,
) -> dict:
    assistant_msg = {"role": "assistant", "content": f"reply {rid}"}
    images = collect_image_data(messages)
    image_token_spans(prompt, image_token_id, len(images))
    prepared_messages, all_image_keys = image_trace_metadata(messages)
    expert_layout = (routes.shape[1], routes.shape[2], routes.dtype.str) if routes is not None else None
    match = ray.get(
        store.prepare_turn.remote(
            session_id,
            messages=prepared_messages,
            tools=None,
            template_args={},
            media_keys=tuple(all_image_keys),
            require_multimodal_eligible=True,
        )
    )
    matched_len = match.token_count
    matched_images = match.matched_media_count
    node = TurnNode.build_unsequenced(
        request_id=rid,
        parent_seq=match.parent_seq,
        model_step=step,
        prompt_delta_ids=tuple(prompt[matched_len:]),
        completion_ids=tuple(output),
        completion_logprobs=(-0.25,) * len(output),
        expert_ref=ray.put(routes[matched_len:]) if routes is not None else None,
        expert_layout=expert_layout,
        routed_experts_shared=True,
        delta_messages=(*prepared_messages[match.matched_message_count :], assistant_msg),
        tools=None,
        template_args={},
        media_keys=tuple(all_image_keys[matched_images:]),
        media_data=tuple(images[matched_images:]),
        finish_reason="stop",
        tool_call_count=0,
        shared_stop_text="",
        committed_at=0.0,
        multimodal_prefix_eligible=True,
    )
    ray.get(store.commit_turn.remote(session_id, node))
    return assistant_msg


class TestRolloutTraceStoreMultimodalPrefix:
    """RolloutTraceStore 多模态前缀匹配、原子提交、分叉去重与导出语义。"""

    def test_three_turns_export_with_route_and_image_deltas(self, trace_store):
        # 行为：三轮多模态增量写入仅存增量路由与增量图片，导出拼接完整序列、标志与共享 refs；
        # J-12 下每个 TurnNode 存 1 块增量路由，按序拼接后逐行总行数与内容保持不变。
        red, blue = image_uri(), image_uri("blue")
        messages = list(make_openai_request([red])["messages"])
        prompt0 = [10, 99, 11]
        prompt1 = [*prompt0, 20, 12, 99, 13]
        prompt2 = [*prompt1, 21, 14]
        r0, r1, r2 = (
            np.arange(len(prompt) + 1).reshape(-1, 1, 1) + base
            for prompt, base in ((prompt0, 100), (prompt1, 200), (prompt2, 300))
        )
        msg0 = _commit_store_turn(trace_store, "r0", prompt0, [20], messages, step=1, routes=r0)
        messages.extend([msg0, make_openai_request([blue])["messages"][0]])
        msg1 = _commit_store_turn(trace_store, "r1", prompt1, [21], messages, step=2, routes=r1)
        messages.extend([msg1, {"role": "tool", "content": "next result"}])
        _commit_store_turn(trace_store, "r2", prompt2, [22], messages, step=3, routes=r2)

        [trace] = ray.get(trace_store.export_session.remote("s", ["r0", "r1", "r2"], require_routed_experts=True))
        assert trace["request_ids"] == ["r0", "r1", "r2"]
        assert trace["prompt_ids"] == prompt0
        assert trace["input_ids"] == [*prompt2, 22]
        assert trace["response_ids"] == [20, 12, 99, 13, 21, 14, 22]
        assert trace["response_model_steps"] == [1, 2, 2, 2, 2, 3, 3]
        assert trace["labels"] == [-100] * len(prompt0) + [20, -100, -100, -100, 21, -100, 22]
        assert trace["logprobs"] == [0.0] * len(prompt0) + [-0.25, 0, 0, 0, -0.25, 0, -0.25]
        assert trace["image_data"] == [red, blue]
        assert trace["image_data_in_response"]
        assert trace["finish_reason"] == "stop"
        assert trace["routed_experts_shared"] is True

        route_refs = trace["routed_experts"]
        assert len(route_refs) == 3
        assert [part.ravel().tolist() for part in ray.get(route_refs)] == [
            [100, 101, 102, 103],
            [204, 205, 206, 207],
            [308, 309],
        ]
        partial = ray.get(trace_store.export_partial_training_trace.remote("s"))
        assert partial["input_ids"] == trace["input_ids"]
        assert ray.get(trace_store.release_sessions.remote(["s"])) == ["s"]
        assert ray.get(trace_store.export_partial_training_trace.remote("s"))["input_ids"] == []
        assert ray.get(route_refs[-1]).ravel().tolist() == [308, 309]

    def test_partial_lcp_branches_at_last_complete_response(self, trace_store):
        # 行为：部分重叠前缀只在最后一个已提交完整回复处分叉，并将共享祖先监督标签置为 -100。
        messages = make_openai_request([image_uri()])["messages"]
        initial = [10, 99, 11]
        shared = [*initial, 20]
        msg0 = _commit_store_turn(trace_store, "r0", initial, [20], messages)
        progressive = [*messages, msg0]
        _commit_store_turn(trace_store, "r1", [*shared, 12], [21, 22], progressive)
        _commit_store_turn(trace_store, "r2", [*shared, 12, 21, 23], [24], progressive)

        traces = ray.get(trace_store.export_session.remote("s", ["r0", "r1", "r2"]))
        assert [trace["request_ids"] for trace in traces] == [["r0", "r1"], ["r0", "r2"]]
        assert [trace["input_ids"] for trace in traces] == [[*shared, 12, 21, 22], [*shared, 12, 21, 23, 24]]
        assert [trace["labels"][3:] for trace in traces] == [[20, -100, 21, 22], [-100, -100, -100, -100, 24]]

    def test_same_prompt_retry_keeps_both_responses_and_rejects_duplicate_request(self, trace_store):
        # 行为：同 prompt 重试保留各自采样分支，并拒绝重复 request_id 覆盖写入。
        messages = make_openai_request([image_uri()])["messages"]
        prompt = [10, 99, 11]
        _commit_store_turn(trace_store, "r0", prompt, [20], messages, step=1)
        _commit_store_turn(trace_store, "r1", prompt, [21], messages, step=2)
        with pytest.raises(ValueError, match="Duplicate request_id"):
            _commit_store_turn(trace_store, "r0", prompt, [22], messages, step=3)
        traces = ray.get(trace_store.export_session.remote("s", ["r0", "r1"]))
        assert [trace["request_ids"] for trace in traces] == [["r0"], ["r1"]]
        assert [trace["input_ids"] for trace in traces] == [[*prompt, 20], [*prompt, 21]]
        assert ray.get(trace_store.export_partial_training_trace.remote("s"))["input_ids"] == [*prompt, 21]

    def test_commit_response_without_prompt_delta(self, trace_store):
        # 行为：无新增 prompt token 增量时支持 prompt=None 直接衔接上一轮回复。
        messages = make_openai_request([image_uri()])["messages"]
        prompt = [10, 99, 11]
        msg0 = _commit_store_turn(trace_store, "r0", prompt, [20], messages)
        _commit_store_turn(trace_store, "r1", [*prompt, 20], [21], [*messages, msg0])
        [trace] = ray.get(trace_store.export_session.remote("s", ["r0", "r1"]))
        assert trace["request_ids"] == ["r0", "r1"]
        assert trace["labels"] == [-100, -100, -100, 20, 21]

    def test_identical_sampled_retries_do_not_guess_ancestor_provenance(self, trace_store):
        # 行为：同长度存在多个已提交相同回复时，不猜测祖先归属而是另起分支。
        messages = make_openai_request([image_uri()])["messages"]
        prompt = [10, 99, 11]
        _commit_store_turn(trace_store, "r0", prompt, [20], messages, step=1)
        _commit_store_turn(trace_store, "r1", prompt, [20], messages, step=2)
        _commit_store_turn(trace_store, "r2", [*prompt, 20, 12], [21], messages, step=3)
        traces = ray.get(trace_store.export_session.remote("s", ["r0", "r1", "r2"]))
        assert [trace["request_ids"] for trace in traces] == [["r0"], ["r1"], ["r2"]]
        assert [trace["response_model_steps"] for trace in traces] == [[1], [2], [3]]

    @pytest.mark.parametrize("new_images", [("blue",), ("blue", "red")])
    def test_same_tokens_with_changed_image_placement_do_not_reuse(self, trace_store, new_images):
        # 行为：相同 token 前缀下若图片内容或位置发生变化则不复用旧前缀。
        prompt = [10, 99, 11]
        _commit_store_turn(trace_store, "r0", prompt, [20], make_openai_request([image_uri()])["messages"])
        images = [image_uri(color) for color in new_images]
        next_prompt = [*prompt, 20, 12, *([99, 13] if len(images) > 1 else [])]
        _commit_store_turn(trace_store, "r1", next_prompt, [21], make_openai_request(images)["messages"])
        first, second = ray.get(trace_store.export_session.remote("s", ["r0", "r1"]))
        assert first["request_ids"] == ["r0"] and second["request_ids"] == ["r1"]
        assert first["image_data"] == [image_uri()] and second["image_data"] == images
        assert second["labels"] == [-100] * len(next_prompt) + [21]

    def test_prefix_is_session_local(self, trace_store):
        # 行为：不同 session_id 之间互相隔离，不跨会话复用前缀或冲突。
        messages = make_openai_request([image_uri()])["messages"]
        prompt = [10, 99, 11]
        _commit_store_turn(trace_store, "r0", prompt, [20], messages, session_id="s")
        second_prompt = [*prompt, 20, 12]
        _commit_store_turn(trace_store, "r0", second_prompt, [21], messages, session_id="other")
        [first] = ray.get(trace_store.export_session.remote("s", ["r0"]))
        [second] = ray.get(trace_store.export_session.remote("other", ["r0"]))
        assert first["input_ids"] == [*prompt, 20]
        assert second["prompt_ids"] == second_prompt
        assert second["labels"] == [-100] * len(second_prompt) + [21]

    def test_get_turn_tokens_uses_exact_terminal_and_prompt_tail_across_nodes(self, trace_store):
        # 行为：get_turn_tokens 跨纯文本、多模态与空回复节点回溯最近 3 个 prompt token 并返回精确 output_ids 与 finish_reason。
        server = _make_tito_session_server(trace_store, _DriftMockTokenizer())
        server.enable_return_routed_experts = False
        server.supports_routed_experts_start_len = False
        req = {"session_id": "s", "model": "test", "messages": [{"role": "user", "content": "hi"}]}
        prompt = asyncio.run(server.on_request(req, FMT_OPENAI))["input_ids"]
        text_resp = {
            "prompt_token_ids": prompt,
            "choices": [_plain_choice("reply text", [20, 77])],
        }
        asyncio.run(
            server.on_response(text_resp, FMT_OPENAI, req, lease=SimpleNamespace(request_id="text", model_step=1))
        )

        req["messages"].extend(
            [{"role": "assistant", "content": "reply text"}, make_openai_request([image_uri()])["messages"][0]]
        )
        first_image = [*prompt, 20, 77, 99]
        image_resp = {
            "prompt_token_ids": first_image,
            "choices": [_plain_choice("reply image", [21])],
        }
        image_state: dict = {}
        asyncio.run(server.on_request(req, FMT_OPENAI, request_state=image_state))
        asyncio.run(
            server.on_response(
                image_resp,
                FMT_OPENAI,
                req,
                lease=SimpleNamespace(request_id="image", model_step=2),
                prepared=image_state["prepared"],
                is_multimodal=True,
            )
        )

        req["messages"].extend(
            [{"role": "assistant", "content": "reply image"}, {"role": "user", "content": "continue"}]
        )
        empty_resp = {
            "prompt_token_ids": [*first_image, 21, 12],
            "choices": [_plain_choice("", [])],
        }
        empty_state: dict = {}
        asyncio.run(server.on_request(req, FMT_OPENAI, request_state=empty_state))
        asyncio.run(
            server.on_response(
                empty_resp,
                FMT_OPENAI,
                req,
                lease=SimpleNamespace(request_id="empty", model_step=3),
                prepared=empty_state["prepared"],
                is_multimodal=True,
            )
        )

        before = ray.get(trace_store.export_session.remote("s", ["text", "image", "empty"]))
        assert ray.get(trace_store.get_turn_tokens.remote("s", "text")) == {
            "prompt_tail": prompt[-3:],
            "output_ids": [20, 77],
            "finish_reason": "stop",
        }
        assert ray.get(trace_store.get_turn_tokens.remote("s", "image")) == {
            "prompt_tail": [20, 77, 99],
            "output_ids": [21],
            "finish_reason": "stop",
        }
        # 生成为空时，末三个输入分别来自首图、上一次回复和本轮输入。
        assert ray.get(trace_store.get_turn_tokens.remote("s", "empty")) == {
            "prompt_tail": [99, 21, 12],
            "output_ids": [],
            "finish_reason": "stop",
        }
        assert ray.get(trace_store.export_session.remote("s", ["text", "image", "empty"])) == before
        [trace] = before
        assert trace["request_ids"] == ["text", "image", "empty"]

    def test_get_turn_tokens_empty_text_generation_at_prompt_boundary(self, trace_store):
        # 行为：纯文本空生成停在 prompt 增量边界时，get_turn_tokens 仍返回 prompt_tail、空 output_ids 与 finish_reason。
        tokenizer = Mock()
        tokenizer.eos_token = "<eos>"
        tokenizer.apply_chat_template.return_value = "Q"
        tokenizer.encode.return_value = [10, 11]
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = tokenizer
        server.stop_word = tokenizer.eos_token
        server.store = trace_store
        server.enable_return_routed_experts = False
        server.supports_routed_experts_start_len = False
        server.multimodal_trace_image_token_id = 99
        server._lmdeploy_actor = None

        choice = {"message": {"role": "assistant", "content": ""}, "finish_reason": "length", "output_ids": []}
        req = {"session_id": "s", "model": "test", "messages": [{"role": "user", "content": "hi"}]}
        asyncio.run(
            server.on_response(
                {"choices": [choice]},
                FMT_OPENAI,
                req,
                lease=SimpleNamespace(request_id="empty", model_step=0),
                forwarded_input_ids=[10, 11],
            )
        )
        assert ray.get(trace_store.get_turn_tokens.remote("s", "empty")) == {
            "prompt_tail": [10, 11],
            "output_ids": [],
            "finish_reason": "length",
        }

    def test_get_turn_tokens_rejects_missing_unleased_or_ambiguous_terminal(self, trace_store):
        # 行为：缺失会话、未命中或未租约终端均拒绝返回且查询不污染 store；重复 request_id 由 commit_turn 拒绝。
        with pytest.raises(ValueError, match="Expected one committed"):
            ray.get(trace_store.get_turn_tokens.remote("missing", "req"))
        assert "missing" not in ray.get(trace_store.list_sessions.remote())

        def terminal(rid: str, step: int | None, shared: bool) -> TurnNode:
            return TurnNode.build_unsequenced(
                request_id=rid,
                parent_seq=None,
                model_step=step,
                prompt_delta_ids=(20,),
                completion_ids=(),
                completion_logprobs=(),
                expert_ref=None,
                expert_layout=None,
                routed_experts_shared=shared,
                delta_messages=({"role": "assistant", "content": rid},),
                tools=None,
                template_args={},
                media_keys=(),
                media_data=(),
                finish_reason="stop",
                tool_call_count=0,
                shared_stop_text="",
                committed_at=0.0,
            )

        ray.get(trace_store.commit_turn.remote("s", terminal("dup", 1, True)))
        with pytest.raises(ValueError, match="Duplicate request_id"):
            ray.get(trace_store.commit_turn.remote("s", terminal("dup", 2, True)))
        ray.get(trace_store.commit_turn.remote("s", terminal("unleased", None, False)))
        assert ray.get(trace_store.get_turn_tokens.remote("s", "dup")) == {
            "prompt_tail": [20],
            "output_ids": [],
            "finish_reason": "stop",
        }
        for rid in ("missing", "unleased"):
            with pytest.raises(ValueError, match="Expected one committed"):
                ray.get(trace_store.get_turn_tokens.remote("s", rid))


def _plain_choice(content: str, output_ids: list[int], *, routes=None, **extra_msg) -> dict:
    choice: dict = {
        "message": {"role": "assistant", "content": content, **extra_msg},
        "output_ids": output_ids,
        "output_token_logprobs": [[-0.25, tid] for tid in output_ids],
        "finish_reason": "stop",
    }
    if routes is not None:
        choice["routed_experts"] = routes
    return choice


class _DriftMockTokenizer:
    """Mock tokenizer reproducing GLM-5.3's <tool_call> newline drift and
    <|observation|> boundary."""

    IMAGE_TOKEN_ID = 99
    OBS_TOKEN_ID = 50
    EOS_TOKEN_ID = 1
    _SPECIAL_TOKENS = {
        "<eos>": EOS_TOKEN_ID,
        "\n": 13,
        "<|observation|>": OBS_TOKEN_ID,
        "<tool_call>": 60,
        "</tool_call>": 61,
        "<|image|>": IMAGE_TOKEN_ID,
    }

    def __init__(self, *, tool_prefix: str = "<|observation|>", render_tools: bool = True) -> None:
        self.eos_token = "<eos>"
        self.all_special_ids = [self.EOS_TOKEN_ID, self.OBS_TOKEN_ID, self.IMAGE_TOKEN_ID]
        self._tool_prefix = tool_prefix
        self._render_tools = render_tools

    @staticmethod
    def _render_content(content: object) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        parts = []
        for block in content:  # type: ignore[union-attr]
            if isinstance(block, str):
                parts.append(block)
            elif block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif block.get("type") == "image_url":
                parts.append("<|image|>")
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
        chunks = [f"<|tools|>{json.dumps(tools, sort_keys=True)}"] if tools and self._render_tools else []
        for msg in messages:
            role = msg["role"]
            text = self._render_content(msg.get("content"))
            if role == "system":
                chunks.append(f"<|system|>{text}")
            elif role == "user":
                chunks.append(f"<|user|>{text}")
            elif role == "assistant":
                tc_str = "".join(
                    f"\n<tool_call>\n{tc['function']['name']}:{json.dumps(tc['function']['arguments'], sort_keys=True)}</tool_call>"
                    for tc in (msg.get("tool_calls") or [])
                )
                chunks.append(f"<|assistant|>{text}{tc_str}")
            elif role == "tool":
                chunks.append(f"{self._tool_prefix}<|tool|>{text}")
        if add_generation_prompt:
            chunks.append("<|assistant|>")
        return "".join(chunks)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens: list[int] = []
        i = 0
        ordered = sorted(self._SPECIAL_TOKENS.items(), key=lambda kv: len(kv[0]), reverse=True)
        while i < len(text):
            for tok, tid in ordered:
                if text.startswith(tok, i):
                    tokens.append(tid)
                    i += len(tok)
                    break
            else:
                tokens.append(1000 + ord(text[i]))
                i += 1
        return tokens

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        id_to_special = {tid: tok for tok, tid in self._SPECIAL_TOKENS.items()}
        special_ids = set(self.all_special_ids) if skip_special_tokens else set()
        parts: list[str] = []
        for tid in ids:
            if tid in special_ids:
                continue
            if tid in id_to_special:
                parts.append(id_to_special[tid])
            elif tid >= 1000:
                parts.append(chr(tid - 1000))
        return "".join(parts)


def _expand_image_tokens(
    token_ids: list[int], image_count: int, image_token_id: int = 99, expand_len: int = 3
) -> list[int]:
    assert token_ids.count(image_token_id) == image_count
    expanded: list[int] = []
    for tid in token_ids:
        if tid == image_token_id:
            expanded.extend([image_token_id] * expand_len)
        else:
            expanded.append(tid)
    return expanded


def _make_tito_session_server(store, tokenizer: _DriftMockTokenizer) -> SessionServer:
    server = SessionServer.__new__(SessionServer)
    server.tokenizer = tokenizer
    server.stop_word = tokenizer.eos_token
    server.store = store
    server.enable_return_routed_experts = True
    server.supports_routed_experts_start_len = True
    server.multimodal_trace_image_token_id = tokenizer.IMAGE_TOKEN_ID
    server._lmdeploy_actor = None
    return server


def _make_tito_turn1_request(fmt: str, sid: str, user_text: str, image_url: str | None) -> dict:
    tools_openai = [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}]
    tools_anthropic = [{"name": "inspect", "input_schema": {"type": "object"}}]
    if fmt == FMT_OPENAI:
        content = (
            [{"type": "text", "text": user_text}, {"type": "image_url", "image_url": {"url": image_url}}]
            if image_url is not None
            else user_text
        )
        return {
            "session_id": sid,
            "model": "test",
            "tools": tools_openai,
            "messages": [{"role": "user", "content": content}],
        }
    content = (
        [
            {"type": "text", "text": user_text},
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": image_url.split(",", 1)[1]},
            },
        ]
        if image_url is not None
        else user_text
    )
    return {
        "session_id": sid,
        "model": "test",
        "max_tokens": 64,
        "system": "You are helpful.",
        "output_config": {"effort": "high"},
        "tools": tools_anthropic,
        "messages": [{"role": "user", "content": content}],
    }


def _append_tito_tool_turn(
    fmt: str,
    req: dict,
    image_url: str | None,
    *,
    tool_text: str = "observed",
    call_id: str = "call_1",
    override_turn1: tuple[str, str] | None = None,
) -> dict:
    messages = list(req["messages"])
    if override_turn1 is not None:
        msg0 = dict(messages[0])
        new_text, new_img = override_turn1
        if fmt == FMT_OPENAI:
            msg0["content"] = [
                {"type": "text", "text": new_text},
                {"type": "image_url", "image_url": {"url": new_img}},
            ]
        else:
            msg0["content"] = [
                {"type": "text", "text": new_text},
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": new_img.split(",", 1)[1]},
                },
            ]
        messages[0] = msg0
    if fmt == FMT_OPENAI:
        assistant = {
            "role": "assistant",
            "content": "calling",
            "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": "inspect", "arguments": '{"x": 1}'}}
            ],
        }
        tool_content: str | list[dict] = (
            [{"type": "text", "text": tool_text}, {"type": "image_url", "image_url": {"url": image_url}}]
            if image_url is not None
            else tool_text
        )
        tool_msg = {"role": "tool", "tool_call_id": call_id, "content": tool_content}
        return {**req, "messages": [*messages, assistant, tool_msg]}
    assistant = {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "calling"},
            {"type": "tool_use", "id": call_id, "name": "inspect", "input": {"x": 1}},
        ],
    }
    tool_blocks: list[dict] = [{"type": "text", "text": tool_text}]
    if image_url is not None:
        tool_blocks.append(
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": image_url.split(",", 1)[1]},
            }
        )
    tool_msg = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": call_id, "content": tool_blocks}],
    }
    return {**req, "messages": [*messages, assistant, tool_msg]}


_make_tito_turn2_request = _append_tito_tool_turn


def _make_tito_backend_response(
    fmt: str,
    prompt_ids: list[int],
    output_ids: list[int],
    *,
    is_tool_turn: bool,
    logprob: float,
    route_offset: int = 100,
    call_id: str = "call_1",
    start_len: int = 0,
    include_routes: bool = True,
) -> dict:
    fields: dict = {
        "output_ids": output_ids,
        "output_token_logprobs": [[logprob, tid] for tid in output_ids],
    }
    if include_routes:
        routes = [[[route_offset + idx]] for idx in range(len(prompt_ids) + len(output_ids) - 1)]
        fields["routed_experts"] = routes[start_len:] if start_len else routes
    if fmt == FMT_OPENAI:
        msg = (
            {
                "role": "assistant",
                "content": "calling",
                "tool_calls": [
                    {"id": call_id, "type": "function", "function": {"name": "inspect", "arguments": '{"x": 1}'}}
                ],
            }
            if is_tool_turn
            else {"role": "assistant", "content": "done"}
        )
        return {
            "prompt_token_ids": prompt_ids,
            "choices": [{**fields, "finish_reason": "tool_calls" if is_tool_turn else "stop", "message": msg}],
        }
    content = (
        [
            {"type": "text", "text": "calling"},
            {"type": "tool_use", "id": call_id, "name": "inspect", "input": {"x": 1}},
        ]
        if is_tool_turn
        else [{"type": "text", "text": "done"}]
    )
    return {
        "prompt_token_ids": prompt_ids,
        "stop_reason": "tool_use" if is_tool_turn else "end_turn",
        "content": content,
        **fields,
    }


class TestTextTITO:
    """纯文本 TITO 边界去重、length 截断保护及跨模型已渲染 EOS 负例。"""

    def test_text_tito_dedups_observation_boundary_and_keeps_r3_split(self, trace_store):
        # 行为：纯文本 TITO 下一轮 delta 以模板 <|observation|> 开头而前缀 output_ids 已以 <|observation|> 结尾时去重；
        # on_response 用同一 delta 切分 R3，导出单叶子轨迹且监督 token 守恒。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            sid = "text-tito-obs-dedup"

            req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "open", None)
            turn1_prompt = (await server.on_request(req1, FMT_OPENAI))["input_ids"]
            turn1_output = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                FMT_OPENAI, turn1_prompt, turn1_output, is_tool_turn=True, logprob=-0.2, route_offset=100
            )
            await server.on_response(
                resp1, FMT_OPENAI, req1, lease=RequestLease("req-1", sid, 1, 5), is_multimodal=False
            )

            req2 = _append_tito_tool_turn(FMT_OPENAI, req1, None)
            worker_req2 = await server.on_request(req2, FMT_OPENAI)
            turn2_prompt = worker_req2["input_ids"]
            boundary = len(turn1_prompt) + len(turn1_output)
            assert turn2_prompt[:boundary] == turn1_prompt + turn1_output
            assert turn2_prompt[boundary:] == tok.encode("<|tool|>observed<|assistant|>")
            start_len = worker_req2["routed_experts_start_len"]
            assert start_len == boundary - 1
            turn2_output = tok.encode("done")
            resp2 = _make_tito_backend_response(
                FMT_OPENAI,
                turn2_prompt,
                turn2_output,
                is_tool_turn=False,
                logprob=-0.3,
                route_offset=200,
                start_len=start_len,
            )
            await server.on_response(
                resp2,
                FMT_OPENAI,
                req2,
                routed_experts_start_len=start_len,
                lease=RequestLease("req-2", sid, 1, 5),
                is_multimodal=False,
            )

            [trace] = await trace_store.export_session.remote(sid, ["req-1", "req-2"], require_routed_experts=True)
            assert trace["input_ids"] == [*turn2_prompt, *turn2_output]
            assert sum(label != -100 for label in trace["labels"]) == len(turn1_output) + len(turn2_output)
            routes = np.concatenate(await asyncio.gather(*trace["routed_experts"]))
            assert len(routes) == len(trace["input_ids"])
            assert routes[boundary, 0, 0] == 200 + boundary - 1

        asyncio.run(scenario())

    def test_text_tito_length_truncation_preserves_leading_special_token(self, trace_store):
        # 行为：finish_reason="length" 截断且末 token 恰为特殊边界 token 时，不视为共享停机边界，下一轮保留完整 "\n<|observation|>"。
        async def scenario():
            tok = _DriftMockTokenizer(tool_prefix="\n<|observation|>")
            server = _make_tito_session_server(trace_store, tok)
            sid = "text-tito-length-guard"

            req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "open", None)
            turn1_prompt = (await server.on_request(req1, FMT_OPENAI))["input_ids"]
            turn1_output = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                FMT_OPENAI, turn1_prompt, turn1_output, is_tool_turn=True, logprob=-0.2, route_offset=100
            )
            resp1["choices"][0]["finish_reason"] = "length"
            await server.on_response(
                resp1, FMT_OPENAI, req1, lease=RequestLease("req-1", sid, 1, 5), is_multimodal=False
            )

            req2 = _append_tito_tool_turn(FMT_OPENAI, req1, None)
            turn2_prompt = (await server.on_request(req2, FMT_OPENAI))["input_ids"]
            boundary = len(turn1_prompt) + len(turn1_output)
            assert turn2_prompt[:boundary] == turn1_prompt + turn1_output
            assert turn2_prompt[boundary:] == tok.encode("\n<|observation|><|tool|>observed<|assistant|>")
            turn2_output = tok.encode("done")
            resp2 = _make_tito_backend_response(
                FMT_OPENAI, turn2_prompt, turn2_output, is_tool_turn=False, logprob=-0.3, route_offset=200
            )
            await server.on_response(
                resp2, FMT_OPENAI, req2, lease=RequestLease("req-2", sid, 1, 5), is_multimodal=False
            )
            [trace] = await trace_store.export_session.remote(sid, ["req-1", "req-2"], require_routed_experts=True)
            assert trace["input_ids"] == [*turn2_prompt, *turn2_output]

        asyncio.run(scenario())

    def test_text_tito_dedups_glm_user_shared_boundary(self, trace_store):
        # 行为：GLM 风格助手回复以 <|user|> 正常停机，下一轮用户消息以 <|user|> 开头时去重为单个 <|user|>，监督 token 守恒。
        class _GlmUserBoundaryTokenizer(_DriftMockTokenizer):
            USER_TOKEN_ID = 51
            _SPECIAL_TOKENS = {**_DriftMockTokenizer._SPECIAL_TOKENS, "<|user|>": USER_TOKEN_ID}

            def __init__(self) -> None:
                super().__init__()
                self.all_special_ids = [*self.all_special_ids, self.USER_TOKEN_ID]

        async def scenario():
            tok = _GlmUserBoundaryTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            sid = "text-tito-glm-user-boundary"

            req1 = {"session_id": sid, "model": "test", "messages": [{"role": "user", "content": "hi"}]}
            turn1_prompt = (await server.on_request(req1, FMT_OPENAI))["input_ids"]
            turn1_output = tok.encode("hello<|user|>")
            resp1 = {
                "prompt_token_ids": turn1_prompt,
                "choices": [
                    _plain_choice(
                        "hello",
                        turn1_output,
                        routes=[[[100 + i]] for i in range(len(turn1_prompt) + len(turn1_output) - 1)],
                    )
                ],
            }
            await server.on_response(
                resp1, FMT_OPENAI, req1, lease=RequestLease("req-1", sid, 1, 5), is_multimodal=False
            )

            req2 = {
                "session_id": sid,
                "model": "test",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "next"},
                ],
            }
            turn2_prompt = (await server.on_request(req2, FMT_OPENAI))["input_ids"]
            boundary = len(turn1_prompt) + len(turn1_output)
            assert turn2_prompt[:boundary] == turn1_prompt + turn1_output
            assert turn2_prompt[boundary:] == tok.encode("next<|assistant|>")
            assert turn2_prompt.count(tok.USER_TOKEN_ID) == 2
            turn2_output = tok.encode("ok")
            resp2 = {
                "prompt_token_ids": turn2_prompt,
                "choices": [
                    _plain_choice(
                        "ok",
                        turn2_output,
                        routes=[[[200 + i]] for i in range(len(turn2_prompt) + len(turn2_output) - 1)],
                    )
                ],
            }
            await server.on_response(
                resp2, FMT_OPENAI, req2, lease=RequestLease("req-2", sid, 1, 5), is_multimodal=False
            )

            [trace] = await trace_store.export_session.remote(sid, ["req-1", "req-2"], require_routed_experts=True)
            assert trace["input_ids"] == [*turn2_prompt, *turn2_output]
            assert sum(label != -100 for label in trace["labels"]) == len(turn1_output) + len(turn2_output)

        asyncio.run(scenario())

    @pytest.mark.parametrize("eos_token", ["<|im_end|>", "<｜end▁of▁sentence｜>"])
    def test_text_tito_keeps_rendered_eos_and_skips_shared_stop_text(self, trace_store, eos_token):
        # 行为：Qwen/DeepSeek 等模板的 rendered new_prompt 已以 EOS 结尾时，不写入 shared_stop_text，
        # 下一轮保留单个 EOS 与完整角色边界且轨迹监督 token 守恒。
        class _RenderedEosTokenizer(_DriftMockTokenizer):
            def __init__(self, stop_tok: str) -> None:
                super().__init__()
                self.eos_token = stop_tok
                self._SPECIAL_TOKENS = {**self._SPECIAL_TOKENS, stop_tok: self.EOS_TOKEN_ID}

            def apply_chat_template(
                self,
                messages: list[dict],
                tools=None,
                add_generation_prompt: bool = True,
                tokenize: bool = False,
                **_kwargs,
            ) -> str:
                assert not tokenize
                chunks: list[str] = []
                for idx, msg in enumerate(messages):
                    role = msg["role"]
                    text = self._render_content(msg.get("content"))
                    if role == "user":
                        prefix = "\n" if idx > 0 else ""
                        chunks.append(f"{prefix}<|user|>{text}")
                    elif role == "assistant":
                        chunks.append(f"<|assistant|>{text}{self.eos_token}")
                if add_generation_prompt:
                    chunks.append("<|assistant|>")
                return "".join(chunks)

        async def scenario():
            tok = _RenderedEosTokenizer(eos_token)
            server = _make_tito_session_server(trace_store, tok)
            sid = f"text-tito-rendered-eos-{tok.encode(eos_token)[0]}-{len(eos_token)}"

            req1 = {"session_id": sid, "model": "test", "messages": [{"role": "user", "content": "hi"}]}
            turn1_prompt = (await server.on_request(req1, FMT_OPENAI))["input_ids"]
            turn1_output = tok.encode(f"hello{eos_token}")
            resp1 = {
                "prompt_token_ids": turn1_prompt,
                "choices": [
                    _plain_choice(
                        "hello",
                        turn1_output,
                        routes=[[[100 + i]] for i in range(len(turn1_prompt) + len(turn1_output) - 1)],
                    )
                ],
            }
            await server.on_response(
                resp1, FMT_OPENAI, req1, lease=RequestLease("req-1", sid, 1, 5), is_multimodal=False
            )

            req2 = {
                "session_id": sid,
                "model": "test",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "next"},
                ],
            }
            prepared_match = await trace_store.prepare_turn.remote(
                sid,
                messages=strip_messages_stop_words(req2["messages"], server._active_stop_words),
                tools=req2.get("tools"),
                template_args={},
                media_keys=(),
                require_multimodal_eligible=False,
            )
            assert prepared_match.parent_seq is not None
            assert prepared_match.shared_stop_text == ""

            turn2_prompt = (await server.on_request(req2, FMT_OPENAI))["input_ids"]
            boundary = len(turn1_prompt) + len(turn1_output)
            assert turn2_prompt[:boundary] == turn1_prompt + turn1_output
            assert turn2_prompt[boundary:] == tok.encode("\n<|user|>next<|assistant|>")
            assert turn2_prompt.count(tok.EOS_TOKEN_ID) == 1

            turn2_output = tok.encode(f"ok{eos_token}")
            resp2 = {
                "prompt_token_ids": turn2_prompt,
                "choices": [
                    _plain_choice(
                        "ok",
                        turn2_output,
                        routes=[[[200 + i]] for i in range(len(turn2_prompt) + len(turn2_output) - 1)],
                    )
                ],
            }
            await server.on_response(
                resp2, FMT_OPENAI, req2, lease=RequestLease("req-2", sid, 1, 5), is_multimodal=False
            )

            [trace] = await trace_store.export_session.remote(sid, ["req-1", "req-2"], require_routed_experts=True)
            assert trace["input_ids"] == [*turn2_prompt, *turn2_output]
            assert sum(label != -100 for label in trace["labels"]) == len(turn1_output) + len(turn2_output)

        asyncio.run(scenario())

    @pytest.mark.parametrize("mode", ["text_user", "tool_obs"])
    @pytest.mark.parametrize("escape_specials", [False, True])
    @pytest.mark.parametrize("client_echoes", [False, True])
    def test_text_tito_strips_leaked_non_eos_stop_word_across_escape_and_echo_modes(
        self, trace_store, tmp_path, mode: str, escape_specials: bool, client_echoes: bool
    ):
        # 行为：非 EOS 停机符（<|user|> 纯文本轮 / <|observation|> 工具轮）泄露到 assistant content 时，
        # 无论 tokenizer 是否对字面特殊 token 转义、客户端丢弃还是原样回显，均产出单叶、无双边界且监督 token 守恒。
        class _GlmStopTokenizer(_DriftMockTokenizer):
            USER_TOKEN_ID = 51
            _SPECIAL_TOKENS = {**_DriftMockTokenizer._SPECIAL_TOKENS, "<|user|>": USER_TOKEN_ID}

            def __init__(self, *, escape: bool) -> None:
                super().__init__()
                self.all_special_ids = [*self.all_special_ids, self.USER_TOKEN_ID]
                self._escape = escape

            def _render_content(self, content: object) -> str:
                text = super()._render_content(content)
                if self._escape:
                    text = text.replace("<|user|>", "<\ufdd0\ufdd1|user|>")
                    text = text.replace("<|observation|>", "<\ufdd0\ufdd1|observation|>")
                return text

        async def scenario():
            tok = _GlmStopTokenizer(escape=escape_specials)
            (tmp_path / "generation_config.json").write_text(
                json.dumps({"eos_token_id": [tok.EOS_TOKEN_ID, tok.USER_TOKEN_ID, tok.OBS_TOKEN_ID]}),
                encoding="utf-8",
            )
            server = _make_tito_session_server(trace_store, tok)
            server.stop_words = resolve_stop_words(str(tmp_path), tok)
            assert server.stop_words == ("<|observation|>", "<|user|>", "<eos>")

            sid = f"text-tito-leaked-{mode}-{int(escape_specials)}-{int(client_echoes)}"
            if mode == "text_user":
                req1 = {"session_id": sid, "model": "test", "messages": [{"role": "user", "content": "hi"}]}
                turn1_prompt = (await server.on_request(req1, FMT_OPENAI))["input_ids"]
                turn1_output = tok.encode("hello<|user|>")
                resp1 = {
                    "prompt_token_ids": turn1_prompt,
                    "choices": [
                        _plain_choice(
                            "hello<|user|>",
                            turn1_output,
                            routes=[[[100 + i]] for i in range(len(turn1_prompt) + len(turn1_output) - 1)],
                        )
                    ],
                }
                await server.on_response(
                    resp1, FMT_OPENAI, req1, lease=RequestLease("req-1", sid, 1, 5), is_multimodal=False
                )
                req2 = {
                    "session_id": sid,
                    "model": "test",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "hello<|user|>" if client_echoes else "hello"},
                        {"role": "user", "content": "next"},
                    ],
                }
                expected_delta = tok.encode("next<|assistant|>")
            else:
                req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "open", None)
                turn1_prompt = (await server.on_request(req1, FMT_OPENAI))["input_ids"]
                turn1_output = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
                resp1 = _make_tito_backend_response(
                    FMT_OPENAI, turn1_prompt, turn1_output, is_tool_turn=True, logprob=-0.2, route_offset=100
                )
                resp1["choices"][0]["message"]["content"] = "calling<|observation|>"
                await server.on_response(
                    resp1, FMT_OPENAI, req1, lease=RequestLease("req-1", sid, 1, 5), is_multimodal=False
                )
                req2 = _append_tito_tool_turn(FMT_OPENAI, req1, None)
                if client_echoes:
                    req2["messages"][1] = {**req2["messages"][1], "content": "calling<|observation|>"}
                expected_delta = tok.encode("<|tool|>observed<|assistant|>")

            turn2_prompt = (await server.on_request(req2, FMT_OPENAI))["input_ids"]
            boundary = len(turn1_prompt) + len(turn1_output)
            assert turn2_prompt[:boundary] == turn1_prompt + turn1_output
            assert turn2_prompt[boundary:] == expected_delta
            if mode == "text_user":
                assert turn2_prompt.count(tok.USER_TOKEN_ID) == 2
            else:
                assert turn2_prompt.count(tok.OBS_TOKEN_ID) == 1
            assert "\ufdd0" not in tok.decode(turn2_prompt, skip_special_tokens=False)

            turn2_output = tok.encode("done")
            resp2 = {
                "prompt_token_ids": turn2_prompt,
                "choices": [
                    _plain_choice(
                        "done",
                        turn2_output,
                        routes=[[[200 + i]] for i in range(len(turn2_prompt) + len(turn2_output) - 1)],
                    )
                ],
            }
            await server.on_response(
                resp2, FMT_OPENAI, req2, lease=RequestLease("req-2", sid, 1, 5), is_multimodal=False
            )

            traces = await trace_store.export_session.remote(sid, ["req-1", "req-2"], require_routed_experts=True)
            assert len(traces) == 1
            [trace] = traces
            assert trace["input_ids"] == [*turn2_prompt, *turn2_output]
            assert sum(label != -100 for label in trace["labels"]) == len(turn1_output) + len(turn2_output)

        asyncio.run(scenario())

    def test_stop_word_stripping_preserves_mid_assistant_and_non_assistant_literals(self, trace_store):
        # 行为：仅剥离 assistant content 末尾停机符，保留 assistant 正文中间与 user/tool/system 末尾的字面停机符。
        stop_words = ("<|observation|>", "<|user|>", "<eos>")

        stripped, changed = strip_stop_words("mid <|user|> and <|observation|> body<|user|>", stop_words)
        assert changed is True
        assert stripped == "mid <|user|> and <|observation|> body"

        parts = [{"type": "text", "text": "keep <|user|>"}, {"type": "text", "text": "tail<|observation|>"}]
        stripped_parts, changed_parts = strip_stop_words(parts, stop_words)
        assert changed_parts is True
        assert stripped_parts == [{"type": "text", "text": "keep <|user|>"}, {"type": "text", "text": "tail"}]
        assert parts[1]["text"] == "tail<|observation|>"

        msgs = [
            {"role": "system", "content": "sys end<|user|>"},
            {"role": "user", "content": "quote <|user|>"},
            {"role": "assistant", "content": "say <|user|> ok<|observation|>"},
            {"role": "tool", "tool_call_id": "c1", "content": "stdout <|observation|>"},
        ]
        cleaned = strip_messages_stop_words(msgs, stop_words)
        assert [m["content"] for m in cleaned] == [
            "sys end<|user|>",
            "quote <|user|>",
            "say <|user|> ok",
            "stdout <|observation|>",
        ]
        assert msgs[2]["content"] == "say <|user|> ok<|observation|>"

        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            server.stop_words = stop_words
            sid = "stop-word-literal-preserve"
            req = {
                "session_id": sid,
                "model": "test",
                "messages": [
                    {"role": "user", "content": "quote <|user|>"},
                    {"role": "assistant", "content": "mid <|user|> reply<|user|>"},
                    {"role": "tool", "tool_call_id": "c1", "content": "out <|observation|>"},
                ],
            }
            worker_req = await server.on_request(req, FMT_OPENAI)
            rendered = tok.decode(worker_req["input_ids"], skip_special_tokens=False)
            assert "<|user|>quote <|user|>" in rendered
            assert "<|assistant|>mid <|user|> reply<|observation|><|tool|>out <|observation|>" in rendered

        asyncio.run(scenario())


class TestMultimodalTITO:
    """多模态 TITO（Token-In-Token-Out）对抗模板漂移、边界去重、回退及纯文本转多模态行为。"""

    @pytest.mark.parametrize("fmt", [FMT_OPENAI, FMT_ANTHROPIC])
    def test_multimodal_tito_recovers_template_drift_across_turns(self, trace_store, fmt):
        # 行为：Turn 2 命中多模态文本前缀并折叠 img0 占位区间、去重 <|observation|>，使后端展开后 100% 匹配并导出单条连续轨迹。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            img0, img1 = image_uri("red"), image_uri("blue")
            sid = f"tito-{fmt}"

            # Turn 1: raw messages (no input_ids); backend expands img0 -> 3x IMAGE_TOKEN_ID and generates without \n before <tool_call>.
            req1 = _make_tito_turn1_request(fmt, sid, "read", img0)
            worker_req1 = await server.on_request(req1, fmt)
            assert "input_ids" not in worker_req1
            assert "image_data" not in worker_req1
            assert worker_req1["messages"] == req1["messages"]

            openai_msgs1, openai_tools = (
                anthropic_request_to_openai(req1, merge_inline_system=server._merge_anthropic_system)
                if fmt == FMT_ANTHROPIC
                else (req1["messages"], req1.get("tools"))
            )
            turn1_prompt_raw = tok.encode(
                tok.apply_chat_template(openai_msgs1, tools=openai_tools, add_generation_prompt=True)
            )
            turn1_prompt = _expand_image_tokens(turn1_prompt_raw, 1)
            turn1_output = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            assert turn1_output[-1] == tok.OBS_TOKEN_ID
            assert 13 not in turn1_output  # No \n drift in actual generated output_ids.

            resp1 = _make_tito_backend_response(
                fmt, turn1_prompt, turn1_output, is_tool_turn=True, logprob=-0.2, route_offset=100
            )
            lease1 = RequestLease("req-1", sid, 1, 5)
            await server.on_response(resp1, fmt, req1, lease=lease1)

            # Turn 2: img0 + img1 -> hits structured multimodal prefix match, collapses img0, deduplicates <|observation|>.
            req2 = _make_tito_turn2_request(fmt, req1, img1)
            worker_req2 = await server.on_request(req2, fmt)
            assert worker_req2["messages"] == []
            assert worker_req2["image_data"] == [img0, img1]
            assert worker_req2["input_ids"].count(tok.IMAGE_TOKEN_ID) == 2
            if fmt == FMT_ANTHROPIC:
                assert "system" not in worker_req2
                assert "output_config" not in worker_req2

            # Boundary <|observation|> appears once, and no template-injected \n precedes <tool_call>.
            sent_ids = worker_req2["input_ids"]
            assert sent_ids[len(turn1_prompt_raw) + len(turn1_output) - 1] == tok.OBS_TOKEN_ID
            assert sent_ids[len(turn1_prompt_raw) + len(turn1_output)] != tok.OBS_TOKEN_ID
            assert sent_ids[len(turn1_prompt_raw) + len("calling")] == 60
            assert 13 not in sent_ids[len(turn1_prompt_raw) : len(turn1_prompt_raw) + len(turn1_output)]

            # Mock backend expands each single IMAGE_TOKEN_ID back to 3x IMAGE_TOKEN_ID.
            turn2_prompt = _expand_image_tokens(sent_ids, 2)
            turn2_output = tok.encode("done")
            resp2 = _make_tito_backend_response(
                fmt, turn2_prompt, turn2_output, is_tool_turn=False, logprob=-0.3, route_offset=200
            )

            openai_msgs2, openai_tools2 = (
                anthropic_request_to_openai(req2, merge_inline_system=server._merge_anthropic_system)
                if fmt == FMT_ANTHROPIC
                else (req2["messages"], req2.get("tools"))
            )
            cleaned2 = strip_messages_stop_words(openai_msgs2, server._active_stop_words)
            transcript2, img_keys2 = image_trace_metadata(cleaned2)
            match2 = await trace_store.prepare_turn.remote(
                sid,
                messages=transcript2,
                tools=openai_tools2,
                template_args=resolve_render_options(req2, fmt),
                media_keys=tuple(img_keys2),
                require_multimodal_eligible=True,
            )
            assert match2.token_count == len(turn1_prompt) + len(turn1_output)
            assert match2.matched_media_count == 1

            lease2 = RequestLease("req-2", sid, 1, 5)
            await server.on_response(resp2, fmt, req2, lease=lease2)

            [trace] = await trace_store.export_session.remote(sid, ["req-1", "req-2"], require_routed_experts=True)
            assert trace["request_ids"] == ["req-1", "req-2"]
            assert trace["image_data"] == [img0, img1]
            assert trace["image_data_in_response"]
            assert trace["prompt_ids"] == turn1_prompt
            assert trace["input_ids"] == [*turn2_prompt, *turn2_output]
            delta_prompt_len = len(turn2_prompt) - len(turn1_prompt) - len(turn1_output)
            assert (
                trace["labels"] == [-100] * len(turn1_prompt) + turn1_output + [-100] * delta_prompt_len + turn2_output
            )
            assert trace["logprobs"] == [0.0] * len(turn1_prompt) + [-0.2] * len(turn1_output) + [
                0.0
            ] * delta_prompt_len + [-0.3] * len(turn2_output)
            routes = np.concatenate(await asyncio.gather(*trace["routed_experts"]))
            assert len(routes) == len(trace["input_ids"])
            assert (
                routes[1, 0, 0] == 100
                and routes[len(turn1_prompt) + len(turn1_output), 0, 0]
                == 200 + len(turn1_prompt) + len(turn1_output) - 1
            )

        asyncio.run(scenario())

    @pytest.mark.parametrize("fmt", [FMT_OPENAI, FMT_ANTHROPIC])
    @pytest.mark.parametrize("mismatch_kind", ["history_rewritten", "image_bytes_modified"])
    def test_multimodal_tito_fallbacks_on_rewritten_history_or_changed_image(self, trace_store, fmt, mismatch_kind):
        # 行为：历史文本被改写或早期图片字节变化（渲染文本完全一致但 SHA256 失配）时，on_request 回退到原始 messages。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            img0, img1, img0_edited = image_uri("red"), image_uri("blue"), image_uri("green")
            sid = f"fallback-{fmt}-{mismatch_kind}"

            req1 = _make_tito_turn1_request(fmt, sid, "read", img0)
            await server.on_request(req1, fmt)
            openai_msgs1, openai_tools = (
                anthropic_request_to_openai(req1, merge_inline_system=server._merge_anthropic_system)
                if fmt == FMT_ANTHROPIC
                else (req1["messages"], req1.get("tools"))
            )
            turn1_prompt = _expand_image_tokens(
                tok.encode(tok.apply_chat_template(openai_msgs1, tools=openai_tools, add_generation_prompt=True)), 1
            )
            turn1_output = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                fmt, turn1_prompt, turn1_output, is_tool_turn=True, logprob=-0.2, route_offset=100
            )
            await server.on_response(resp1, fmt, req1, lease=RequestLease("req-1", sid, 1, 5))

            override = ("rewritten", img0) if mismatch_kind == "history_rewritten" else ("read", img0_edited)
            req2 = _make_tito_turn2_request(fmt, req1, img1, override_turn1=override)
            worker_req2 = await server.on_request(req2, fmt)
            assert "input_ids" not in worker_req2
            assert "image_data" not in worker_req2
            assert worker_req2["messages"] == req2["messages"]
            if fmt == FMT_ANTHROPIC:
                assert worker_req2["system"] == req2["system"]
                assert worker_req2["output_config"] == req2["output_config"]

        asyncio.run(scenario())

    @pytest.mark.parametrize("fmt", [FMT_OPENAI, FMT_ANTHROPIC])
    def test_pure_text_to_multimodal_transition_reuses_text_prefix(self, trace_store, fmt):
        # 行为：gdp_pdf 模式中纯文本 Turn 1 写入纯文本 Trie，Turn 2 tool response 引入图片并提交，Turn 3 继续多模态续写；
        # 最终 export_session 导出单条合并轨迹（保留 Turn 1 labels、image_data_in_response=True），export_partial_training_trace 同样完整。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            img0, img1 = image_uri("red"), image_uri("blue")
            sid = f"text-to-mm-{fmt}"

            # Turn 1: pure text
            req1 = _make_tito_turn1_request(fmt, sid, "open gdp.pdf", None)
            state1: dict = {}
            worker_req1 = await server.on_request(req1, fmt, request_state=state1)
            assert set(state1) == {"is_multimodal", "prepared"}
            assert state1["is_multimodal"] is False and isinstance(state1["prepared"], PreparedTurn)
            turn1_prompt = worker_req1["input_ids"]
            assert worker_req1["messages"] == []
            assert tok.IMAGE_TOKEN_ID not in turn1_prompt

            turn1_output = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                fmt, turn1_prompt, turn1_output, is_tool_turn=True, logprob=-0.2, route_offset=100
            )
            await server.on_response(
                resp1,
                fmt,
                req1,
                lease=RequestLease("req-1", sid, 1, 5),
                is_multimodal=state1["is_multimodal"],
                prepared=state1["prepared"],
            )

            # Turn 2: multimodal tool response -> reuses pure-text Turn 1 prefix + incremental R3
            req2 = _make_tito_turn2_request(fmt, req1, img0, tool_text="page 1")
            state2: dict = {}
            worker_req2 = await server.on_request(req2, fmt, request_state=state2)
            assert set(state2) == {"is_multimodal", "prepared"}
            assert state2["is_multimodal"] is True and isinstance(state2["prepared"], PreparedTurn)
            assert worker_req2["messages"] == []
            assert worker_req2["image_data"] == [img0]
            expected_start2 = len(turn1_prompt) + len(turn1_output) - 1
            assert worker_req2["routed_experts_start_len"] == expected_start2
            assert worker_req2["input_ids"].count(tok.IMAGE_TOKEN_ID) == 1
            assert worker_req2["input_ids"][: len(turn1_prompt) + len(turn1_output)] == turn1_prompt + turn1_output
            expected_delta2 = tok.encode("<|tool|>page 1<|image|><|assistant|>")
            assert worker_req2["input_ids"][len(turn1_prompt) + len(turn1_output) :] == expected_delta2
            if fmt == FMT_ANTHROPIC:
                assert "system" not in worker_req2
                assert "output_config" not in worker_req2

            turn2_prompt = _expand_image_tokens(worker_req2["input_ids"], 1)
            turn2_output = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp2 = _make_tito_backend_response(
                fmt, turn2_prompt, turn2_output, is_tool_turn=True, logprob=-0.3, route_offset=200
            )
            # Slice routed_experts to simulate backend honoring routed_experts_start_len
            if fmt == FMT_ANTHROPIC:
                resp2["routed_experts"] = resp2["routed_experts"][expected_start2:]
            else:
                resp2["choices"][0]["routed_experts"] = resp2["choices"][0]["routed_experts"][expected_start2:]
            await server.on_response(
                resp2,
                fmt,
                req2,
                routed_experts_start_len=expected_start2,
                lease=RequestLease("req-2", sid, 1, 5),
                is_multimodal=state2["is_multimodal"],
                prepared=state2["prepared"],
            )

            # Partial export after Turn 2 preserves Turn 1 labels and sets image_data_in_response=True
            partial = await trace_store.export_partial_training_trace.remote(sid)
            assert partial["prompt_ids"] == turn1_prompt
            assert partial["input_ids"] == [*turn2_prompt, *turn2_output]
            assert partial["image_data"] == [img0]
            assert partial["image_data_in_response"] is True
            turn2_delta_len = len(turn2_prompt) - len(turn1_prompt) - len(turn1_output)
            assert (
                partial["labels"]
                == [-100] * len(turn1_prompt) + turn1_output + [-100] * turn2_delta_len + turn2_output
            )

            # Turn 3: continues from Turn 2 (hanging under pure-text Turn 1) with a second image
            req3 = _append_tito_tool_turn(fmt, req2, img1, tool_text="page 2")
            worker_req3 = await server.on_request(req3, fmt)
            assert worker_req3["messages"] == []
            assert worker_req3["image_data"] == [img0, img1]
            expected_start3 = len(turn2_prompt) + len(turn2_output) - 1
            assert worker_req3["routed_experts_start_len"] == expected_start3
            assert worker_req3["input_ids"].count(tok.IMAGE_TOKEN_ID) == 2

            turn3_prompt = _expand_image_tokens(worker_req3["input_ids"], 2)
            turn3_output = tok.encode("done")
            resp3 = _make_tito_backend_response(
                fmt,
                turn3_prompt,
                turn3_output,
                is_tool_turn=False,
                logprob=-0.4,
                route_offset=300,
                start_len=expected_start3,
            )
            await server.on_response(
                resp3,
                fmt,
                req3,
                routed_experts_start_len=expected_start3,
                lease=RequestLease("req-3", sid, 1, 5),
                is_multimodal=True,
            )

            # Single merged trace across Turn 1 (pure text) -> Turn 2 (mm) -> Turn 3 (mm)
            traces = await trace_store.export_session.remote(
                sid, ["req-1", "req-2", "req-3"], require_routed_experts=True
            )
            assert len(traces) == 1
            trace = traces[0]
            assert trace["request_ids"] == ["req-1", "req-2", "req-3"]
            assert trace["image_data"] == [img0, img1]
            assert trace["image_data_in_response"] is True
            assert trace["prompt_ids"] == turn1_prompt
            assert trace["input_ids"] == [*turn3_prompt, *turn3_output]
            turn3_delta_len = len(turn3_prompt) - len(turn2_prompt) - len(turn2_output)
            assert trace["labels"] == (
                [-100] * len(turn1_prompt)
                + turn1_output
                + [-100] * turn2_delta_len
                + turn2_output
                + [-100] * turn3_delta_len
                + turn3_output
            )
            routes = np.concatenate(await asyncio.gather(*trace["routed_experts"]))
            assert len(routes) == len(trace["input_ids"])

        asyncio.run(scenario())

    def test_string_list_content_turn1_to_multimodal_turn2_export(self, trace_store):
        # 行为：Turn 1 使用 content: ["plain text"] 字符串列表块，Turn 2 引入图片后 collect_image_data 与
        # image_trace_metadata 均放行并保留正文，最终成功导出单条合并轨迹。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            img0 = image_uri("red")
            sid = "str-list-to-mm"

            req1 = {
                "session_id": sid,
                "model": "test",
                "tools": [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}],
                "messages": [{"role": "user", "content": ["open gdp.pdf"]}],
            }
            worker_req1 = await server.on_request(req1, FMT_OPENAI)
            turn1_prompt = worker_req1["input_ids"]
            turn1_output = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                FMT_OPENAI, turn1_prompt, turn1_output, is_tool_turn=True, logprob=-0.2, route_offset=100
            )
            await server.on_response(resp1, FMT_OPENAI, req1, lease=RequestLease("req-1", sid, 1, 5))

            req2 = _make_tito_turn2_request(FMT_OPENAI, req1, img0, tool_text="page 1")
            worker_req2 = await server.on_request(req2, FMT_OPENAI)
            assert worker_req2["messages"] == []
            assert worker_req2["image_data"] == [img0]
            start2 = worker_req2["routed_experts_start_len"]
            turn2_prompt = _expand_image_tokens(worker_req2["input_ids"], 1)
            turn2_output = tok.encode("done")
            resp2 = _make_tito_backend_response(
                FMT_OPENAI, turn2_prompt, turn2_output, is_tool_turn=False, logprob=-0.3, route_offset=200
            )
            resp2["choices"][0]["routed_experts"] = resp2["choices"][0]["routed_experts"][start2:]
            await server.on_response(
                resp2, FMT_OPENAI, req2, routed_experts_start_len=start2, lease=RequestLease("req-2", sid, 1, 5)
            )

            [trace] = await trace_store.export_session.remote(sid, ["req-1", "req-2"], require_routed_experts=True)
            assert trace["request_ids"] == ["req-1", "req-2"]
            assert trace["image_data"] == [img0]
            assert trace["image_data_in_response"] is True
            assert trace["prompt_ids"] == turn1_prompt

        asyncio.run(scenario())

    def test_pure_text_on_response_skips_collect_image_data_when_flag_false(self, trace_store, monkeypatch):
        # 行为：当 is_multimodal=False 由请求阶段透传至 on_response 时，纯文本响应路径 O(1) 跳过 collect_image_data。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            sid = "skip-mm-scan"
            req = _make_tito_turn1_request(FMT_OPENAI, sid, "hello", None)
            state: dict = {}
            worker_req = await server.on_request(req, FMT_OPENAI, request_state=state)
            assert set(state) == {"is_multimodal", "prepared"}
            assert state["is_multimodal"] is False and isinstance(state["prepared"], PreparedTurn)
            prompt_ids = worker_req["input_ids"]
            output_ids = tok.encode("done")
            resp = _make_tito_backend_response(
                FMT_OPENAI, prompt_ids, output_ids, is_tool_turn=False, logprob=-0.1, route_offset=10
            )

            def _fail_if_called(_messages):
                raise AssertionError("collect_image_data should be skipped when is_multimodal is False")

            monkeypatch.setattr("xtuner.v1.rl.rollout.session_server.collect_image_data", _fail_if_called)
            await server.on_response(
                resp,
                FMT_OPENAI,
                req,
                lease=RequestLease("req-1", sid, 1, 5),
                is_multimodal=False,
                prepared=state["prepared"],
            )

        asyncio.run(scenario())

    def test_multimodal_tito_dedups_leading_newline_before_observation_boundary(self, trace_store):
        # 行为：当 delta_text 以 "\n<|observation|>" 开头且 prefix_ids 末位为 OBS_TOKEN_ID 时，去重并保留后续正文；无匹配边界时不误删 "\n"。
        async def scenario():
            tok = _DriftMockTokenizer(tool_prefix="\n<|observation|>")
            server = _make_tito_session_server(trace_store, tok)
            img0, img1 = image_uri("red"), image_uri("blue")
            sid = "tito-leading-nl"

            req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "read", img0)
            await server.on_request(req1, FMT_OPENAI)
            turn1_prompt_raw = tok.encode(
                tok.apply_chat_template(req1["messages"], tools=req1.get("tools"), add_generation_prompt=True)
            )
            turn1_prompt = _expand_image_tokens(turn1_prompt_raw, 1)
            turn1_output = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                FMT_OPENAI, turn1_prompt, turn1_output, is_tool_turn=True, logprob=-0.2, route_offset=100
            )
            await server.on_response(resp1, FMT_OPENAI, req1, lease=RequestLease("req-1", sid, 1, 5))

            req2 = _make_tito_turn2_request(FMT_OPENAI, req1, img1)
            worker_req2 = await server.on_request(req2, FMT_OPENAI)
            assert worker_req2["messages"] == []
            assert worker_req2["image_data"] == [img0, img1]
            boundary_idx = len(turn1_prompt_raw) + len(turn1_output)
            assert worker_req2["input_ids"][boundary_idx - 1] == tok.OBS_TOKEN_ID
            assert worker_req2["input_ids"][boundary_idx:] == tok.encode("<|tool|>observed<|image|><|assistant|>")

        asyncio.run(scenario())

    def test_text_parallel_tool_results_out_of_order_then_image_keeps_single_trace(self, trace_store):
        # 行为：纯文本轮次并行工具结果乱序 [b, a] 时按模板顺序保存 messages，后续首次带图轮次走多模态 TITO
        # 仍命中纯文本前缀，导出单叶子轨迹且监督 token 守恒。
        class _SortingTokenizer(_DriftMockTokenizer):
            def apply_chat_template(self, messages, *args, **kwargs):
                return super().apply_chat_template(sort_tool_messages(messages), *args, **kwargs)

        def _call(call_id: str) -> dict:
            return {"id": call_id, "type": "function", "function": {"name": "inspect", "arguments": {"x": call_id}}}

        def _response(prompt_ids, output_ids, message, offset):
            routes = [[[offset + i]] for i in range(len(prompt_ids) + len(output_ids) - 1)]
            choice = {**_plain_choice("", output_ids, routes=routes), "message": message}
            return {"prompt_token_ids": prompt_ids, "choices": [choice]}

        async def scenario():
            tok = _SortingTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            sid = "text-parallel-tools-to-mm"
            tools = [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}]
            obs_output = tok.encode("calling<tool_call>x</tool_call><|observation|>")
            pair = {"role": "assistant", "content": "calling", "tool_calls": [_call("a"), _call("b")]}
            single = {"role": "assistant", "content": "calling", "tool_calls": [_call("c")]}
            history = [
                {"role": "user", "content": "open"},
                pair,
                {"role": "tool", "tool_call_id": "b", "content": "B"},
                {"role": "tool", "tool_call_id": "a", "content": "A"},
            ]
            img = image_uri("red")
            turns = [
                ([history[0]], pair, obs_output, False),
                (history, single, obs_output, False),
                (
                    [
                        *history,
                        single,
                        {
                            "role": "tool",
                            "tool_call_id": "c",
                            "content": [{"type": "image_url", "image_url": {"url": img}}],
                        },
                    ],
                    {"role": "assistant", "content": "done"},
                    tok.encode("done"),
                    True,
                ),
            ]
            for idx, (messages, assistant, output_ids, is_mm) in enumerate(turns, start=1):
                req = {"session_id": sid, "model": "test", "tools": tools, "messages": messages}
                state: dict = {}
                worker_req = await server.on_request(req, FMT_OPENAI, request_state=state)
                assert set(state) == {"is_multimodal", "prepared"}
                assert state["is_multimodal"] is is_mm and isinstance(state["prepared"], PreparedTurn)
                assert "input_ids" in worker_req
                prompt_ids = _expand_image_tokens(worker_req["input_ids"], int(is_mm))
                await server.on_response(
                    _response(prompt_ids, output_ids, assistant, 100 * idx),
                    FMT_OPENAI,
                    req,
                    forwarded_input_ids=worker_req["input_ids"],
                    lease=RequestLease(f"req-{idx}", sid, 1, 5),
                    is_multimodal=is_mm,
                    prepared=state["prepared"],
                )

            traces = await trace_store.export_session.remote(
                sid, ["req-1", "req-2", "req-3"], require_routed_experts=True
            )
            assert len(traces) == 1
            [trace] = traces
            assert trace["request_ids"] == ["req-1", "req-2", "req-3"]
            assert trace["image_data"] == [img]
            assert sum(label != -100 for label in trace["labels"]) == 2 * len(obs_output) + len(tok.encode("done"))

        asyncio.run(scenario())

    def test_multimodal_tito_skips_zero_token_finished_response_on_retry_but_allows_continuation(self, trace_store):
        # 行为：零 token 已完成响应在同 prompt 重试时被多模态前缀匹配跳过，而在后续续写时可正常命中复用。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            img0 = image_uri("red")
            sid = "tito-zero-token"

            req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "read", img0)
            await server.on_request(req1, FMT_OPENAI)
            prompt_text1 = tok.apply_chat_template(
                req1["messages"], tools=req1.get("tools"), add_generation_prompt=True
            )
            turn1_prompt_raw = tok.encode(prompt_text1)
            turn1_prompt = _expand_image_tokens(turn1_prompt_raw, 1)
            resp1 = {
                "prompt_token_ids": turn1_prompt,
                "choices": [
                    {
                        "output_ids": [],
                        "output_token_logprobs": [],
                        "routed_experts": [[[100 + idx]] for idx in range(len(turn1_prompt) - 1)],
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": ""},
                    }
                ],
            }
            await server.on_response(resp1, FMT_OPENAI, req1, lease=RequestLease("req-1", sid, 1, 5))

            transcript1, img_keys1 = image_trace_metadata(req1["messages"])
            match_retry = await trace_store.prepare_turn.remote(
                sid,
                messages=strip_messages_stop_words(transcript1, server._active_stop_words),
                tools=req1.get("tools"),
                template_args={},
                media_keys=tuple(img_keys1),
                require_multimodal_eligible=True,
            )
            assert match_retry.parent_seq is None
            worker_retry = await server.on_request(req1, FMT_OPENAI)
            assert "input_ids" not in worker_retry
            assert worker_retry["messages"] == req1["messages"]

            req_cont = {
                **req1,
                "messages": [
                    *req1["messages"],
                    {"role": "assistant", "content": ""},
                    {"role": "user", "content": "try again"},
                ],
            }
            transcript_cont, _ = image_trace_metadata(req_cont["messages"])
            match_cont = await trace_store.prepare_turn.remote(
                sid,
                messages=strip_messages_stop_words(transcript_cont, server._active_stop_words),
                tools=req_cont.get("tools"),
                template_args={},
                media_keys=tuple(img_keys1),
                require_multimodal_eligible=True,
            )
            assert match_cont.parent_seq is not None
            assert match_cont.token_count == len(turn1_prompt)
            assert match_cont.matched_media_count == 1
            assert match_cont.multimodal_prefix_eligible
            assert match_cont.shared_stop_text == ""
            worker_cont = await server.on_request(req_cont, FMT_OPENAI)
            assert worker_cont["messages"] == []
            assert worker_cont["image_data"] == [img0]
            assert worker_cont["image_tokens_expanded"] is True
            assert worker_cont["input_ids"] == turn1_prompt + tok.encode("<|user|>try again<|assistant|>")

        asyncio.run(scenario())

    def test_multimodal_tito_rejects_assistant_prefix_extension_and_reuses_stop_word_echo(self, trace_store):
        # 行为：Turn 2 将 Turn 1 助手正文由 "ok" 扩写为 "okay" 时，尽管 rendered_prompt 字符串前缀仍成立，
        # 但消息边界校验拒绝复用并回退原始 messages；正常回显 stop_word 时剥离后消息键一致，TITO 正常复用。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            img0 = image_uri("red")
            sid = "tito-msg-boundary"

            req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "read", img0)
            await server.on_request(req1, FMT_OPENAI)
            turn1_prompt_raw = tok.encode(
                tok.apply_chat_template(req1["messages"], tools=req1.get("tools"), add_generation_prompt=True)
            )
            turn1_prompt = _expand_image_tokens(turn1_prompt_raw, 1)
            turn1_output = tok.encode("ok<|observation|>")
            resp1 = {
                "prompt_token_ids": turn1_prompt,
                "choices": [
                    {
                        "output_ids": turn1_output,
                        "output_token_logprobs": [[-0.2, tid] for tid in turn1_output],
                        "routed_experts": [[[100 + idx]] for idx in range(len(turn1_prompt) + len(turn1_output) - 1)],
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": f"ok{tok.eos_token}"},
                    }
                ],
            }
            await server.on_response(resp1, FMT_OPENAI, req1, lease=RequestLease("req-1", sid, 1, 5))

            # Assistant reply extended "ok" -> "okay": must NOT splice <|observation|> into "ok<|observation|>ay".
            req_extended = {
                **req1,
                "messages": [
                    *req1["messages"],
                    {"role": "assistant", "content": "okay"},
                    {"role": "user", "content": "next"},
                ],
            }
            worker_extended = await server.on_request(req_extended, FMT_OPENAI)
            assert "input_ids" not in worker_extended
            assert worker_extended["messages"] == req_extended["messages"]

            # Normal turn echoing stop_word on assistant message: strips stop_word before key comparison and reuses TITO.
            req_echo = {
                **req1,
                "messages": [
                    *req1["messages"],
                    {"role": "assistant", "content": f"ok{tok.eos_token}"},
                    {"role": "user", "content": "next"},
                ],
            }
            worker_echo = await server.on_request(req_echo, FMT_OPENAI)
            assert worker_echo["messages"] == []
            assert worker_echo["image_data"] == [img0]
            assert worker_echo["image_tokens_expanded"] is True
            assert worker_echo["input_ids"] == turn1_prompt + turn1_output + tok.encode(
                "<|user|>next<|assistant|>"
            )

        asyncio.run(scenario())

    @pytest.mark.parametrize("fmt", [FMT_OPENAI, FMT_ANTHROPIC])
    def test_multimodal_tito_incremental_r3_slices_routes_and_rejects_mismatch(self, trace_store, fmt):
        # 行为：多模态 TITO Turn 2 携带 routed_experts_start_len，增量切片与完整传输导出完全一致，且前缀失配时拒绝写入。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            img0, img1 = image_uri("red"), image_uri("blue")
            sid = f"tito-r3-{fmt}"

            req1 = _make_tito_turn1_request(fmt, sid, "read", img0)
            worker_req1 = await server.on_request(req1, fmt)
            assert "routed_experts_start_len" not in worker_req1

            openai_msgs1, openai_tools = (
                anthropic_request_to_openai(req1, merge_inline_system=server._merge_anthropic_system)
                if fmt == FMT_ANTHROPIC
                else (req1["messages"], req1.get("tools"))
            )
            turn1_prompt_raw = tok.encode(
                tok.apply_chat_template(openai_msgs1, tools=openai_tools, add_generation_prompt=True)
            )
            turn1_prompt = _expand_image_tokens(turn1_prompt_raw, 1)
            turn1_output = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                fmt, turn1_prompt, turn1_output, is_tool_turn=True, logprob=-0.2, route_offset=100
            )
            await server.on_response(resp1, fmt, req1, lease=RequestLease("req-1", sid, 1, 5))

            req2 = _make_tito_turn2_request(fmt, req1, img1)
            worker_req2 = await server.on_request(req2, fmt)
            prefix_len = len(turn1_prompt) + len(turn1_output)
            expected_start = prefix_len - 1
            assert worker_req2["routed_experts_start_len"] == expected_start

            turn2_prompt = _expand_image_tokens(worker_req2["input_ids"], 2)
            turn2_output = tok.encode("done")
            full_routes = [[[200 + idx]] for idx in range(len(turn2_prompt) + len(turn2_output) - 1)]
            inc_routes = full_routes[expected_start:]
            resp2 = _make_tito_backend_response(
                fmt, turn2_prompt, turn2_output, is_tool_turn=False, logprob=-0.3, route_offset=200
            )
            if fmt == FMT_OPENAI:
                resp2["choices"][0]["routed_experts"] = inc_routes
            else:
                resp2["routed_experts"] = inc_routes

            # Mismatched start_len (e.g. altered prompt so prefix doesn't match) is rejected before write.
            bad_prompt = [777, *turn2_prompt[1:]]
            bad_resp = {**resp2, "prompt_token_ids": bad_prompt}
            with pytest.raises(
                ValueError, match="Incremental R3 requires an unchanged, complete multimodal trace prefix"
            ):
                await server.on_response(
                    bad_resp,
                    fmt,
                    req2,
                    routed_experts_start_len=expected_start,
                    lease=RequestLease("req-bad", sid, 1, 5),
                )

            await server.on_response(
                resp2, fmt, req2, routed_experts_start_len=expected_start, lease=RequestLease("req-2", sid, 1, 5)
            )
            [trace] = await trace_store.export_session.remote(sid, ["req-1", "req-2"], require_routed_experts=True)
            routes = np.concatenate(await asyncio.gather(*trace["routed_experts"]))
            assert len(routes) == len(turn2_prompt) + len(turn2_output)
            expected_col = [
                0,
                *[100 + i for i in range(prefix_len - 1)],
                *[200 + i for i in range(expected_start, len(full_routes))],
            ]
            np.testing.assert_array_equal(routes[:, 0, 0], expected_col)

        asyncio.run(scenario())

    def test_multimodal_tito_incremental_r3_edge_cases(self, trace_store):
        # 行为：验证零输出、能力关闭、offset ±1 失配拒绝三个边界条件。
        async def scenario():
            tok = _DriftMockTokenizer()
            img0, img1 = image_uri("red"), image_uri("blue")

            # 1. Capability disabled: supports_routed_experts_start_len=False never injects offset.
            server_disabled = _make_tito_session_server(trace_store, tok)
            server_disabled.supports_routed_experts_start_len = False
            sid_dis = "tito-r3-disabled"
            req1 = _make_tito_turn1_request(FMT_OPENAI, sid_dis, "read", img0)
            await server_disabled.on_request(req1, FMT_OPENAI)
            t1_prompt = _expand_image_tokens(
                tok.encode(
                    tok.apply_chat_template(req1["messages"], tools=req1.get("tools"), add_generation_prompt=True)
                ),
                1,
            )
            t1_out = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                FMT_OPENAI, t1_prompt, t1_out, is_tool_turn=True, logprob=-0.2, route_offset=10
            )
            await server_disabled.on_response(resp1, FMT_OPENAI, req1, lease=RequestLease("d-1", sid_dis, 1, 5))
            req2 = _make_tito_turn2_request(FMT_OPENAI, req1, img1)
            w2 = await server_disabled.on_request(req2, FMT_OPENAI)
            assert w2["messages"] == [] and "routed_experts_start_len" not in w2

            # 2. Zero output tokens + offset ±1 rejection on incremental R3.
            server = _make_tito_session_server(trace_store, tok)
            sid = "tito-r3-zero-out"
            req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "read", img0)
            await server.on_request(req1, FMT_OPENAI)
            await server.on_response(resp1, FMT_OPENAI, req1, lease=RequestLease("z-1", sid, 1, 5))
            req2 = _make_tito_turn2_request(FMT_OPENAI, req1, img1)
            w2 = await server.on_request(req2, FMT_OPENAI)
            expected_start = len(t1_prompt) + len(t1_out) - 1
            assert w2["routed_experts_start_len"] == expected_start

            t2_prompt = _expand_image_tokens(w2["input_ids"], 2)
            full_routes = [[[50 + i]] for i in range(len(t2_prompt) - 1)]
            resp2 = _make_tito_backend_response(
                FMT_OPENAI, t2_prompt, [], is_tool_turn=False, logprob=-0.1, route_offset=50
            )
            resp2["choices"][0]["routed_experts"] = full_routes[expected_start:]

            for bad_offset in (expected_start - 1, expected_start + 1):
                bad_resp = {
                    **resp2,
                    "choices": [{**resp2["choices"][0], "routed_experts": full_routes[bad_offset:]}],
                }
                with pytest.raises(
                    ValueError, match="Incremental R3 requires an unchanged, complete multimodal trace prefix"
                ):
                    await server.on_response(
                        bad_resp,
                        FMT_OPENAI,
                        req2,
                        routed_experts_start_len=bad_offset,
                        lease=RequestLease("z-bad", sid, 1, 5),
                    )

            await server.on_response(
                resp2, FMT_OPENAI, req2, routed_experts_start_len=expected_start, lease=RequestLease("z-2", sid, 1, 5)
            )
            [trace] = await trace_store.export_session.remote(sid, ["z-1", "z-2"], require_routed_experts=True)
            routes = np.concatenate(await asyncio.gather(*trace["routed_experts"]))
            assert len(routes) == len(t2_prompt)
            assert trace["labels"] == [-100] * len(t1_prompt) + t1_out + [-100] * (
                len(t2_prompt) - len(t1_prompt) - len(t1_out)
            )

        asyncio.run(scenario())

    def test_multimodal_tito_disables_incremental_r3_after_unrendered_turn(self, trace_store):
        # 行为：Turn 1 正常渲染并落盘 MoE 路由，Turn 2 模板渲染失败（rendered_prompt=None）后仍落盘路由，
        # Turn 3 必须禁用增量 R3（不设置 routed_experts_start_len），避免命中浅层 Turn 1 前缀而在 on_response 触发失配 500。
        from jinja2 import TemplateError

        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            img0, img1 = image_uri("red"), image_uri("blue")
            sid = "tito-unrendered-turn2"

            # Turn 1: renders OK and commits with MoE routes.
            req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "read", img0)
            await server.on_request(req1, FMT_OPENAI)
            t1_prompt = _expand_image_tokens(
                tok.encode(
                    tok.apply_chat_template(req1["messages"], tools=req1.get("tools"), add_generation_prompt=True)
                ),
                1,
            )
            t1_out = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                FMT_OPENAI, t1_prompt, t1_out, is_tool_turn=True, logprob=-0.2, route_offset=100
            )
            await server.on_response(resp1, FMT_OPENAI, req1, lease=RequestLease("u-1", sid, 1, 5))

            # Turn 2: on_request succeeds, but on_response render raises TemplateError -> rendered_prompt=None.
            req2 = _make_tito_turn2_request(FMT_OPENAI, req1, img1)
            w2 = await server.on_request(req2, FMT_OPENAI)
            start2 = w2["routed_experts_start_len"]
            t2_prompt = _expand_image_tokens(w2["input_ids"], 2)
            t2_out = tok.encode("interim<|observation|>")
            resp2 = _make_tito_backend_response(
                FMT_OPENAI, t2_prompt, t2_out, is_tool_turn=False, logprob=-0.3, route_offset=200
            )
            resp2["choices"][0]["message"]["content"] = "interim"
            resp2["choices"][0]["routed_experts"] = resp2["choices"][0]["routed_experts"][start2:]

            orig_apply = tok.apply_chat_template

            def _fail_render(*args, **kwargs):
                raise TemplateError("simulated template failure")

            tok.apply_chat_template = _fail_render  # type: ignore[method-assign]
            try:
                await server.on_response(
                    resp2, FMT_OPENAI, req2, routed_experts_start_len=start2, lease=RequestLease("u-2", sid, 1, 5)
                )
            finally:
                tok.apply_chat_template = orig_apply  # type: ignore[method-assign]

            # Turn 3: render succeeds again; must NOT set routed_experts_start_len because Turn 2 has rendered_prompt=None.
            req3 = {
                **req2,
                "messages": [
                    *req2["messages"],
                    {"role": "assistant", "content": "interim"},
                    {"role": "user", "content": "finalize"},
                ],
            }
            w3 = await server.on_request(req3, FMT_OPENAI)
            assert "routed_experts_start_len" not in w3

            t3_prompt = [*t2_prompt, *t2_out, *tok.encode("<|user|>finalize<|assistant|>")]
            t3_out = tok.encode("done")
            resp3 = _make_tito_backend_response(
                FMT_OPENAI, t3_prompt, t3_out, is_tool_turn=False, logprob=-0.4, route_offset=300
            )
            await server.on_response(resp3, FMT_OPENAI, req3, lease=RequestLease("u-3", sid, 1, 5))

            [trace] = await trace_store.export_session.remote(sid, ["u-1", "u-2", "u-3"], require_routed_experts=True)
            assert trace["request_ids"] == ["u-1", "u-2", "u-3"]
            assert trace["input_ids"] == [*t3_prompt, *t3_out]
            routes = np.concatenate(await asyncio.gather(*trace["routed_experts"]))
            assert len(routes) == len(trace["input_ids"])

        asyncio.run(scenario())

    @pytest.mark.parametrize("backend_drift", [False, True])
    def test_text_to_image_uses_selected_sibling_not_longest_matching_tokens(self, trace_store, backend_drift):
        # 行为：纯文本兄弟 B 的末 token 恰好与选定兄弟 A 后续输入的首 token 相同，不能把后续输入误挂到 B 下成为监督标签。
        async def scenario():
            server = _make_tito_session_server(trace_store, _DriftMockTokenizer())
            server.enable_return_routed_experts = server.supports_routed_experts_start_len = False
            sid = f"selected-sibling-{backend_drift}"

            req = make_openai_request([], session_id=sid)
            prompt = (await server.on_request(req, FMT_OPENAI))["input_ids"]
            msg_a = {"role": "assistant", "content": "reply a"}
            await server.on_response(
                {"prompt_token_ids": prompt, "choices": [_plain_choice("reply a", [20])]},
                FMT_OPENAI,
                req,
                lease=RequestLease("a", sid, 1, 1),
            )

            followup = {
                **req,
                "messages": [*req["messages"], msg_a, make_openai_request([image_uri()])["messages"][0]],
            }
            expected = (await server.on_request(followup, FMT_OPENAI))["input_ids"]
            start = len(prompt)
            delta_first = expected[start + 1]
            output = 22 if backend_drift else 20
            await server.on_response(
                {"prompt_token_ids": prompt, "choices": [_plain_choice("reply b", [output, delta_first])]},
                FMT_OPENAI,
                req,
                lease=RequestLease("b", sid, 1, 2),
            )

            forwarded = (await server.on_request(followup, FMT_OPENAI))["input_ids"]
            assert forwarded == expected and forwarded[start : start + 2] == [20, delta_first]
            returned = forwarded.copy()
            returned[start] = output
            await server.on_response(
                {"prompt_token_ids": returned, "choices": [_plain_choice("reply image", [30])]},
                FMT_OPENAI,
                followup,
                lease=RequestLease("image", sid, 1, 3),
            )

            traces = await trace_store.export_session.remote(sid, ["a", "b", "image"])
            [image] = [t for t in traces if t["request_ids"][-1] == "image"]
            assert image["input_ids"] == [*returned, 30] and image["labels"][start + 1] == -100
            if backend_drift:
                assert image["request_ids"] == ["image"] and image["prompt_ids"] == returned
            else:
                assert image["request_ids"] == ["a", "image"] and image["labels"][start] == 20

        asyncio.run(scenario())

    @pytest.mark.parametrize("edit_kind", ["tool_call_id", "tools"])
    @pytest.mark.parametrize("enable_r3", [False, True])
    def test_multimodal_tito_isolates_edited_tool_call_id_and_edited_tools(self, trace_store, edit_kind, enable_r3):
        # 行为：改写历史 tool_call_id 或未渲染 tools 合约后，无论是否开启增量 R3，即使 token 完全相同也不得复用原父节点。
        async def scenario():
            tok = _DriftMockTokenizer(render_tools=(edit_kind != "tools"))
            server = _make_tito_session_server(trace_store, tok)
            server.enable_return_routed_experts = server.supports_routed_experts_start_len = enable_r3
            img0 = image_uri("red")
            sid = f"edit-isolation-{edit_kind}-{enable_r3}"

            req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "open gdp.pdf", None)
            t1_prompt = (await server.on_request(req1, FMT_OPENAI))["input_ids"]
            t1_out = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                FMT_OPENAI, t1_prompt, t1_out, is_tool_turn=True, logprob=-0.2, include_routes=enable_r3
            )
            await server.on_response(
                resp1, FMT_OPENAI, req1, lease=RequestLease("r-1", sid, 1, 1), forwarded_input_ids=t1_prompt
            )

            req2 = _make_tito_turn2_request(FMT_OPENAI, req1, img0, tool_text="page 1")
            w2 = await server.on_request(req2, FMT_OPENAI)
            assert w2["messages"] == [] and w2["image_data"] == [img0]
            t2_prompt = _expand_image_tokens(w2["input_ids"], 1)
            t2_out = tok.encode("done")
            start_len = w2.get("routed_experts_start_len", 0)
            resp2 = _make_tito_backend_response(
                FMT_OPENAI,
                t2_prompt,
                t2_out,
                is_tool_turn=False,
                logprob=-0.3,
                include_routes=enable_r3,
                start_len=start_len,
            )
            await server.on_response(
                resp2, FMT_OPENAI, req2, routed_experts_start_len=start_len, lease=RequestLease("r-2", sid, 1, 2)
            )

            edited = json.loads(json.dumps(req2))
            if edit_kind == "tool_call_id":
                edited["messages"][1]["tool_calls"][0]["id"] = "edited"
                edited["messages"][2]["tool_call_id"] = "edited"
            else:
                edited["tools"] = [
                    {"type": "function", "function": {"name": "inspect_v2", "parameters": {"type": "object"}}}
                ]

            forwarded = await server.on_request(edited, FMT_OPENAI)
            assert "input_ids" not in forwarded and forwarded["messages"] == edited["messages"]
            resp_edited = _make_tito_backend_response(
                FMT_OPENAI, t2_prompt, t2_out, is_tool_turn=False, logprob=-0.3, include_routes=enable_r3
            )
            await server.on_response(resp_edited, FMT_OPENAI, edited, lease=RequestLease("edited", sid, 1, 3))

            [fresh] = await trace_store.export_session.remote(sid, ["edited"], require_routed_experts=enable_r3)
            assert fresh["request_ids"] == ["edited"] and fresh["prompt_ids"] == t2_prompt

        asyncio.run(scenario())

    @pytest.mark.parametrize(("width", "dtype"), [(2, np.int32), (1, np.int64)], ids=["route_width", "route_dtype"])
    def test_text_to_image_route_layout_mismatch_starts_separate_trace(self, trace_store, width, dtype):
        # 行为：纯文本转多模态时路由宽度或 dtype 变化，安全开启独立轨迹而不误复用父链。
        async def scenario():
            server = _make_tito_session_server(trace_store, _DriftMockTokenizer())
            server.supports_routed_experts_start_len = False
            server.enable_return_routed_experts = True
            sid = f"route-layout-{width}-{np.dtype(dtype).name}"

            req = make_openai_request([], session_id=sid)
            prompt = (await server.on_request(req, FMT_OPENAI))["input_ids"]
            routes = np.ones((len(prompt), 1, 1), dtype=np.int32)
            choice1 = _plain_choice("reply text", [20], routes=routes)
            await server.on_response(
                {"prompt_token_ids": prompt, "choices": [choice1]},
                FMT_OPENAI,
                req,
                lease=RequestLease("text", sid, 1, 1),
            )

            req["messages"].extend(
                [choice1["message"], make_openai_request([image_uri()], session_id=sid)["messages"][0]]
            )
            second = (await server.on_request(req, FMT_OPENAI))["input_ids"]
            assert second[: len(prompt) + 1] == [*prompt, 20]
            new_routes = np.full((len(second), 1, width), 3, dtype=dtype)
            await server.on_response(
                {"prompt_token_ids": second, "choices": [_plain_choice("reply image", [30], routes=new_routes)]},
                FMT_OPENAI,
                req,
                lease=RequestLease("image", sid, 1, 2),
            )
            traces = await trace_store.export_session.remote(sid, require_routed_experts=True)
            [image_trace] = [t for t in traces if t["request_ids"][-1] == "image"]
            assert image_trace["request_ids"] == ["image"] and image_trace["prompt_ids"] == second
            assert image_trace["labels"] == [-100] * len(second) + [30]

        asyncio.run(scenario())

    def test_multimodal_tito_ambiguous_same_tokens_sibling_starts_separate_trace(self, trace_store):
        # 行为：同消息同 token 兄弟真歧义（含增量 R3 开启）时，请求侧不发 input_ids/start_len，响应侧安全开启独立轨迹不 500。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            sid = "ambiguous-same-tokens"

            req = make_openai_request([image_uri("blue")], session_id=sid)
            await server.on_request(req, FMT_OPENAI)
            prompt = tok.encode(tok.apply_chat_template(req["messages"], add_generation_prompt=True))
            routes = np.ones((len(prompt), 1, 1), dtype=np.int32)
            choice1 = _plain_choice("reply text", [20], routes=routes, reasoning_content="thought 1")
            choice2 = _plain_choice("reply text", [20], routes=routes, reasoning_content="thought 2")
            await server.on_response(
                {"prompt_token_ids": prompt, "choices": [choice1]},
                FMT_OPENAI,
                req,
                lease=RequestLease("t1", sid, 1, 1),
            )
            await server.on_response(
                {"prompt_token_ids": prompt, "choices": [choice2]},
                FMT_OPENAI,
                req,
                lease=RequestLease("retry", sid, 1, 2),
            )

            req["messages"].extend(
                [choice1["message"], make_openai_request([image_uri("green")], session_id=sid)["messages"][0]]
            )
            worker = await server.on_request(req, FMT_OPENAI)
            assert "input_ids" not in worker and "routed_experts_start_len" not in worker
            second = tok.encode(tok.apply_chat_template(req["messages"], add_generation_prompt=True))
            new_routes = np.full((len(second), 1, 1), 3, dtype=np.int32)
            await server.on_response(
                {"prompt_token_ids": second, "choices": [_plain_choice("reply image", [30], routes=new_routes)]},
                FMT_OPENAI,
                req,
                lease=RequestLease("image", sid, 1, 3),
            )
            traces = await trace_store.export_session.remote(sid, require_routed_experts=True)
            [image_trace] = [t for t in traces if t["request_ids"][-1] == "image"]
            assert image_trace["request_ids"] == ["image"] and image_trace["prompt_ids"] == second
            assert image_trace["labels"] == [-100] * len(second) + [30]

        asyncio.run(scenario())

    @pytest.mark.parametrize("discriminator", ["tool_call_id", "tools"])
    def test_multimodal_tito_incremental_r3_reuses_unique_sibling_with_same_output_ids(
        self, trace_store, discriminator
    ):
        # 行为：同长度同 output_ids 的兄弟仅在 tool_call_id 或未渲染 tools 上不同时，增量 R3 请求/响应两侧一致选中唯一兄弟不 500。
        async def scenario():
            tok = _DriftMockTokenizer(render_tools=(discriminator != "tools"))
            server = _make_tito_session_server(trace_store, tok)
            img0, img1 = image_uri("red"), image_uri("blue")
            sid = f"unique-sibling-r3-{discriminator}"

            req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "read", img0)
            await server.on_request(req1, FMT_OPENAI)
            t1_prompt = _expand_image_tokens(
                tok.encode(
                    tok.apply_chat_template(req1["messages"], tools=req1.get("tools"), add_generation_prompt=True)
                ),
                1,
            )
            t1_out = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')
            resp1 = _make_tito_backend_response(
                FMT_OPENAI, t1_prompt, t1_out, is_tool_turn=True, logprob=-0.2, route_offset=100, call_id="call_1"
            )
            await server.on_response(resp1, FMT_OPENAI, req1, lease=RequestLease("r-1", sid, 1, 1))

            req1_alt = (
                {
                    **req1,
                    "tools": [
                        {"type": "function", "function": {"name": "inspect_v2", "parameters": {"type": "object"}}}
                    ],
                }
                if discriminator == "tools"
                else req1
            )
            resp1_alt = _make_tito_backend_response(
                FMT_OPENAI,
                t1_prompt,
                t1_out,
                is_tool_turn=True,
                logprob=-0.2,
                route_offset=400,
                call_id="call_2" if discriminator == "tool_call_id" else "call_1",
            )
            await server.on_response(resp1_alt, FMT_OPENAI, req1_alt, lease=RequestLease("r-2", sid, 1, 2))

            req2 = _make_tito_turn2_request(FMT_OPENAI, req1, img1, call_id="call_1")
            w2 = await server.on_request(req2, FMT_OPENAI)
            expected_start = len(t1_prompt) + len(t1_out) - 1
            assert w2["messages"] == [] and w2["image_data"] == [img0, img1]
            assert w2["routed_experts_start_len"] == expected_start

            t2_prompt = _expand_image_tokens(w2["input_ids"], 2)
            t2_out = tok.encode("done")
            resp2 = _make_tito_backend_response(
                FMT_OPENAI,
                t2_prompt,
                t2_out,
                is_tool_turn=False,
                logprob=-0.3,
                route_offset=200,
                start_len=expected_start,
            )
            await server.on_response(
                resp2, FMT_OPENAI, req2, routed_experts_start_len=expected_start, lease=RequestLease("r-3", sid, 1, 3)
            )

            traces = await trace_store.export_session.remote(sid, ["r-1", "r-2", "r-3"], require_routed_experts=True)
            [merged] = [t for t in traces if t["request_ids"][-1] == "r-3"]
            assert merged["request_ids"] == ["r-1", "r-3"]
            routes = np.concatenate(await asyncio.gather(*merged["routed_experts"]))
            expected_col = [
                0,
                *[100 + i for i in range(expected_start)],
                *[200 + i for i in range(expected_start, len(t2_prompt) + len(t2_out) - 1)],
            ]
            np.testing.assert_array_equal(routes[:, 0, 0], expected_col)

        asyncio.run(scenario())

    @pytest.mark.parametrize(
        "case",
        [
            "unleased",
            "prompt_drift",
            "forward_drift",
            "conflicting_receipts",
            "no_receipt",
            "reserved_id_in_prompt",
            "reserved_id_in_output",
            "zero_dim_routes",
        ],
    )
    def test_text_to_image_does_not_forward_ineligible_history(self, trace_store, case):
        # 行为：纯文本历史未租约、回执漂移/冲突/缺失、含 image_token_id 或零维路由时，不获得多模态复用资格。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = _make_tito_session_server(trace_store, tok)
            server.enable_return_routed_experts = case == "zero_dim_routes"
            server.supports_routed_experts_start_len = False
            sid = f"ineligible-{case}"

            req = make_openai_request([], session_id=sid)
            if case == "reserved_id_in_prompt":
                req["messages"][0]["content"] = "literal <|image|>"
            prompt = (await server.on_request(req, FMT_OPENAI))["input_ids"]
            output = tok.IMAGE_TOKEN_ID if case == "reserved_id_in_output" else 20
            routes = np.zeros((len(prompt), 1, 0), dtype=np.int32) if case == "zero_dim_routes" else None
            choice = _plain_choice("tool", [output], routes=routes)
            lease = None if case == "unleased" else RequestLease("text", sid, 1, 1)
            response: dict = {"choices": [choice]}
            drifted = [*prompt[:-1], 1]
            if case not in {"no_receipt", "forward_drift"}:
                response["prompt_token_ids"] = drifted if case == "prompt_drift" else prompt
            forwarded = drifted if case in {"forward_drift", "conflicting_receipts"} else None
            await server.on_response(response, FMT_OPENAI, req, lease=lease, forwarded_input_ids=forwarded)

            req["messages"].extend(
                [choice["message"], make_openai_request([image_uri()], session_id=sid)["messages"][0]]
            )
            worker = await server.on_request(req, FMT_OPENAI)
            assert "input_ids" not in worker and worker["messages"] == req["messages"]

            second = [10, tok.IMAGE_TOKEN_ID, 11] if case.startswith("reserved_id") else [*prompt, output, 99, 11]
            mm_routes = np.ones((len(second), 1, 1), dtype=np.int32) if case == "zero_dim_routes" else None
            await server.on_response(
                {"prompt_token_ids": second, "choices": [_plain_choice("reply image", [30], routes=mm_routes)]},
                FMT_OPENAI,
                req,
                lease=RequestLease("image", sid, 1, 2),
            )
            [trace] = await trace_store.export_session.remote(sid, ["image"])
            assert trace["prompt_ids"] == second and trace["request_ids"] == ["image"]

        asyncio.run(scenario())

    @pytest.mark.parametrize("reason", ["ineligible_ancestor", "edited_tool_call_id", "edited_tools"])
    def test_text_to_image_multihop_blocks_ineligible_or_rewritten_ancestor(self, trace_store, reason):
        # 行为：经纯文本中间轮 Turn 2 时，不可复用 Turn 1 或改写 tool_call_id / 未渲染 tools 均不得洗白资格，多模态 Turn 3 独立建轨。
        async def scenario():
            tok = _DriftMockTokenizer(render_tools=(reason != "edited_tools"))
            server = _make_tito_session_server(trace_store, tok)
            server.enable_return_routed_experts = server.supports_routed_experts_start_len = False
            sid = f"multihop-{reason}"
            tool_out = tok.encode('calling<tool_call>inspect:{"x": 1}</tool_call><|observation|>')

            req1 = _make_tito_turn1_request(FMT_OPENAI, sid, "open gdp.pdf", None)
            t1_prompt = (await server.on_request(req1, FMT_OPENAI))["input_ids"]
            t1_receipt = [*t1_prompt[:-1], 777] if reason == "ineligible_ancestor" else t1_prompt
            resp1 = _make_tito_backend_response(
                FMT_OPENAI,
                t1_receipt,
                tool_out,
                is_tool_turn=True,
                logprob=-0.2,
                call_id="call_1",
                include_routes=False,
            )
            await server.on_response(
                resp1, FMT_OPENAI, req1, lease=RequestLease("turn-1", sid, 1, 1), forwarded_input_ids=t1_prompt
            )

            call_id = "call_edited" if reason == "edited_tool_call_id" else "call_1"
            req2 = _append_tito_tool_turn(FMT_OPENAI, req1, None, tool_text="page 1", call_id=call_id)
            if reason == "edited_tools":
                req2["tools"] = [
                    {"type": "function", "function": {"name": "inspect_v2", "parameters": {"type": "object"}}}
                ]
            t2_prompt = (await server.on_request(req2, FMT_OPENAI))["input_ids"]
            resp2 = _make_tito_backend_response(
                FMT_OPENAI,
                t2_prompt,
                tool_out,
                is_tool_turn=True,
                logprob=-0.3,
                call_id="call_2",
                include_routes=False,
            )
            await server.on_response(
                resp2, FMT_OPENAI, req2, lease=RequestLease("turn-2", sid, 1, 2), forwarded_input_ids=t2_prompt
            )

            req3 = _append_tito_tool_turn(FMT_OPENAI, req2, image_uri("red"), tool_text="page 2", call_id="call_2")
            w3 = await server.on_request(req3, FMT_OPENAI)
            assert "input_ids" not in w3 and w3["messages"] == req3["messages"]

            t3_prompt = [*t2_prompt, *tool_out, *tok.encode("<|tool|>page 2<|image|><|assistant|>")]
            resp3 = _make_tito_backend_response(
                FMT_OPENAI, t3_prompt, tok.encode("done"), is_tool_turn=False, logprob=-0.4, include_routes=False
            )
            await server.on_response(resp3, FMT_OPENAI, req3, lease=RequestLease("turn-3", sid, 1, 3))

            [isolated] = await trace_store.export_session.remote(sid, ["turn-3"])
            assert isolated["request_ids"] == ["turn-3"] and isolated["prompt_ids"] == t3_prompt

        asyncio.run(scenario())

    def test_text_to_image_sibling_and_text_continuation_train_shared_parent_once(self, trace_store):
        # 行为：后端省略 prompt_token_ids 时由 forwarded_input_ids 验证纯文本父节点；多模态与纯文本同父分叉共享父节点且只监督一次。
        async def scenario():
            server = _make_tito_session_server(trace_store, _DriftMockTokenizer())
            server.enable_return_routed_experts = server.supports_routed_experts_start_len = False
            sid = "shared-parent-branch"

            first = make_openai_request([], session_id=sid)
            prompt = (await server.on_request(first, FMT_OPENAI))["input_ids"]
            choice1 = _plain_choice("read", [20])
            await server.on_response(
                {"choices": [choice1]},
                FMT_OPENAI,
                first,
                lease=RequestLease("read", sid, 1, 1),
                forwarded_input_ids=prompt,
            )

            img = image_uri()

            async def branch(images):
                req = {
                    **first,
                    "messages": [*first["messages"], choice1["message"], make_openai_request(images)["messages"][0]],
                }
                return req, (await server.on_request(req, FMT_OPENAI))["input_ids"]

            image_req, image_ids = await branch([img])
            assert image_ids[: len(prompt) + 1] == [*prompt, 20]
            await server.on_response(
                {"prompt_token_ids": image_ids, "choices": [_plain_choice("view", [21])]},
                FMT_OPENAI,
                image_req,
                lease=RequestLease("view", sid, 1, 2),
            )

            text_req, text_ids = await branch([])
            assert text_ids[: len(prompt) + 1] == [*prompt, 20]
            await server.on_response(
                {"prompt_token_ids": text_ids, "choices": [_plain_choice("text", [22])]},
                FMT_OPENAI,
                text_req,
                lease=RequestLease("text", sid, 1, 3),
                forwarded_input_ids=text_ids,
            )

            branches = await trace_store.export_session.remote(sid, ["read", "view", "text"])
            assert len(branches) == 2
            by_leaf = {b["request_ids"][-1]: b for b in branches}
            image, text = by_leaf["view"], by_leaf["text"]
            assert image["request_ids"] == ["read", "view"] and text["request_ids"] == ["read", "text"]
            assert image["image_data"] == [img] and "image_data" not in text
            image_sup = [x for x in image["labels"] if x != -100]
            text_sup = [x for x in text["labels"] if x != -100]
            assert sorted(image_sup + text_sup) == [20, 21, 22]
            assert (image_sup == [20, 21] and text_sup == [22]) or (image_sup == [21] and text_sup == [20, 22])

        asyncio.run(scenario())


_REAL_GLM53_PATHS = (
    "/mnt/shared-storage-user/llmrazor-share/yushan/models/GLM-5.3-Flash-4layer-custom-tok",
    "/mnt/shared-storage-user/llmrazor-share/model/GLM-5.3-Flash-4layer",
)
_REAL_QWEN3_VL_PATHS = ("/mnt/shared-storage-user/llmrazor-share/model/Qwen3-VL-2B-Instruct",)
_REAL_QWEN36_PATHS = ("/mnt/shared-storage-user/llmrazor-share/model/Qwen3.6-35B-A3B",)


def _find_model_dir(candidates: tuple[str, ...]) -> str | None:
    from pathlib import Path

    for path in candidates:
        if Path(path).is_dir():
            return path
    return None


class TestRealModelMultimodalTito:
    @pytest.mark.parametrize("model_kind", ["glm53", "qwen3_vl"])
    @pytest.mark.parametrize("fmt", [FMT_OPENAI, FMT_ANTHROPIC])
    def test_real_tokenizer_full_vs_incremental_r3_ab(self, trace_store, model_kind, fmt):
        # 行为：使用真实 GLM-5.3-Flash / Qwen3-VL tokenizer，验证全量与增量 R3 导出的 tokens/routes/labels/logprobs 逐元素一致。
        model_dir = _find_model_dir(_REAL_GLM53_PATHS if model_kind == "glm53" else _REAL_QWEN3_VL_PATHS)
        if model_dir is None:
            pytest.skip(f"{model_kind} tokenizer not available locally")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        image_tok = "<|image|>" if model_kind == "glm53" else "<|image_pad|>"
        image_token_id = tok.convert_tokens_to_ids(image_tok)
        assert isinstance(image_token_id, int) and image_token_id >= 0

        def _expand(ids: list[int], repeats: int = 3) -> list[int]:
            out: list[int] = []
            for tid in ids:
                out.extend([image_token_id] * repeats if tid == image_token_id else [tid])
            return out

        async def _run_session(sid: str, *, incremental: bool) -> tuple[dict, np.ndarray]:
            server = SessionServer.__new__(SessionServer)
            server.tokenizer = tok
            server.stop_word = tok.eos_token or ""
            server.store = trace_store
            server.enable_return_routed_experts = True
            server.supports_routed_experts_start_len = incremental
            server.multimodal_trace_image_token_id = image_token_id
            server._lmdeploy_actor = None

            img0, img1 = image_uri("red"), image_uri("blue")
            req1 = _make_tito_turn1_request(fmt, sid, "read", img0)
            await server.on_request(req1, fmt)
            openai_msgs1, openai_tools = (
                anthropic_request_to_openai(req1, merge_inline_system=server._merge_anthropic_system)
                if fmt == FMT_ANTHROPIC
                else (req1["messages"], req1.get("tools"))
            )
            prompt1_text = tok.apply_chat_template(
                openai_msgs1, tools=openai_tools, add_generation_prompt=True, tokenize=False
            )
            t1_prompt = _expand(tok.encode(prompt1_text, add_special_tokens=False), repeats=3)
            t1_out = tok.encode("ok", add_special_tokens=False)
            resp1 = _make_tito_backend_response(
                fmt, t1_prompt, t1_out, is_tool_turn=True, logprob=-0.2, route_offset=100
            )
            await server.on_response(resp1, fmt, req1, lease=RequestLease(f"{sid}-1", sid, 1, 5))

            req2 = _make_tito_turn2_request(fmt, req1, img1)
            w2 = await server.on_request(req2, fmt)
            assert w2["messages"] == [] and w2["image_data"] == [img0, img1]
            start_len = w2.get("routed_experts_start_len", 0)
            if incremental:
                assert start_len == len(t1_prompt) + len(t1_out) - 1
            else:
                assert start_len == 0

            t2_prompt = _expand(w2["input_ids"], repeats=3)
            t2_out = tok.encode("done", add_special_tokens=False)
            full_routes = [[[200 + i]] for i in range(len(t2_prompt) + len(t2_out) - 1)]
            resp2 = _make_tito_backend_response(
                fmt, t2_prompt, t2_out, is_tool_turn=False, logprob=-0.3, route_offset=200
            )
            if fmt == FMT_OPENAI:
                resp2["choices"][0]["routed_experts"] = full_routes[start_len:]
            else:
                resp2["routed_experts"] = full_routes[start_len:]
            await server.on_response(
                resp2, fmt, req2, routed_experts_start_len=start_len, lease=RequestLease(f"{sid}-2", sid, 1, 5)
            )
            [trace] = await trace_store.export_session.remote(
                sid, [f"{sid}-1", f"{sid}-2"], require_routed_experts=True
            )
            routes = np.concatenate(await asyncio.gather(*trace["routed_experts"]))
            return trace, routes

        async def scenario():
            trace_full, routes_full = await _run_session(f"ab-full-{model_kind}-{fmt}", incremental=False)
            trace_inc, routes_inc = await _run_session(f"ab-inc-{model_kind}-{fmt}", incremental=True)
            assert trace_inc["input_ids"] == trace_full["input_ids"]
            assert trace_inc["labels"] == trace_full["labels"]
            assert trace_inc["logprobs"] == trace_full["logprobs"]
            assert trace_inc["image_data"] == trace_full["image_data"]
            np.testing.assert_array_equal(routes_inc, routes_full)

        asyncio.run(scenario())

    @pytest.mark.parametrize("fmt", [FMT_OPENAI, FMT_ANTHROPIC])
    def test_glm_parallel_tool_results_out_of_order_media_alignment(self, trace_store, fmt):
        # 行为：GLM 并行工具调用 [A, B] 而结果乱序返回 [B, A] 时，SessionServer 按后端/模板顺序 [A, B] 对齐图片与 trace。
        model_dir = _find_model_dir(_REAL_GLM53_PATHS)
        if model_dir is None:
            pytest.skip("GLM-5.3-Flash tokenizer not available locally")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        image_token_id = tok.convert_tokens_to_ids("<|image|>")

        async def scenario():
            server = SessionServer.__new__(SessionServer)
            server.tokenizer = tok
            server.stop_word = tok.eos_token or ""
            server.store = trace_store
            server.enable_return_routed_experts = True
            server.supports_routed_experts_start_len = True
            server.multimodal_trace_image_token_id = image_token_id
            server._lmdeploy_actor = None
            assert server._reorders_parallel_tool_results is True

            img_a, img_b = image_uri("red"), image_uri("blue")
            sid = f"glm-oob-tools-{fmt}"
            if fmt == FMT_OPENAI:
                req = {
                    "model": "glm",
                    "session_id": sid,
                    "messages": [
                        {"role": "user", "content": "compare"},
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_a",
                                    "type": "function",
                                    "function": {"name": "view", "arguments": '{"n":"a"}'},
                                },
                                {
                                    "id": "call_b",
                                    "type": "function",
                                    "function": {"name": "view", "arguments": '{"n":"b"}'},
                                },
                            ],
                        },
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
                    ],
                }
            else:
                req = {
                    "model": "glm",
                    "session_id": sid,
                    "max_tokens": 32,
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": "compare"}]},
                        {
                            "role": "assistant",
                            "content": [
                                {"type": "tool_use", "id": "call_a", "name": "view", "input": {"n": "a"}},
                                {"type": "tool_use", "id": "call_b", "name": "view", "input": {"n": "b"}},
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "call_b",
                                    "content": [
                                        {
                                            "type": "image",
                                            "source": {
                                                "type": "base64",
                                                "media_type": "image/png",
                                                "data": img_b.split(",", 1)[1],
                                            },
                                        }
                                    ],
                                },
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "call_a",
                                    "content": [
                                        {
                                            "type": "image",
                                            "source": {
                                                "type": "base64",
                                                "media_type": "image/png",
                                                "data": img_a.split(",", 1)[1],
                                            },
                                        }
                                    ],
                                },
                            ],
                        },
                    ],
                }

            await server.on_request(req, fmt)
            openai_msgs, openai_tools = (
                anthropic_request_to_openai(req, merge_inline_system=server._merge_anthropic_system)
                if fmt == FMT_ANTHROPIC
                else (req["messages"], req.get("tools"))
            )
            from xtuner.v1.rl.rollout.chat_template import canonicalize_messages_for_chat_template

            prompt_text = tok.apply_chat_template(
                canonicalize_messages_for_chat_template(openai_msgs),
                tools=openai_tools,
                add_generation_prompt=True,
                tokenize=False,
            )
            raw_ids = tok.encode(prompt_text, add_special_tokens=False)
            # Backend expands image_a (3 tokens) then image_b (5 tokens) in tool_calls order [A, B].
            seen = 0
            prompt_ids: list[int] = []
            for tid in raw_ids:
                if tid == image_token_id:
                    seen += 1
                    prompt_ids.extend([image_token_id] * (3 if seen == 1 else 5))
                else:
                    prompt_ids.append(tid)
            out_ids = tok.encode("done", add_special_tokens=False)
            resp = _make_tito_backend_response(
                fmt, prompt_ids, out_ids, is_tool_turn=False, logprob=-0.2, route_offset=10
            )
            await server.on_response(resp, fmt, req, lease=RequestLease("oob-1", sid, 1, 5))

            [trace] = await trace_store.export_session.remote(sid, ["oob-1"], require_routed_experts=True)
            assert trace["image_data"] == [img_a, img_b]

            # Turn 2 continuation must hit TITO and replay image_data in [A, B] order.
            req2 = {
                **req,
                "messages": [
                    *req["messages"],
                    {
                        "role": "assistant",
                        "content": "done" if fmt == FMT_OPENAI else [{"type": "text", "text": "done"}],
                    },
                    {"role": "user", "content": "next" if fmt == FMT_OPENAI else [{"type": "text", "text": "next"}]},
                ],
            }
            w2 = await server.on_request(req2, fmt)
            assert w2["messages"] == []
            assert w2["image_data"] == [img_a, img_b]

        asyncio.run(scenario())

    def test_resolve_render_options_preserves_native_semantics(self):
        # 行为：Anthropic 仅映射 thinking -> enable_thinking，忽略 output_config.effort；
        # OpenAI 仅透传 chat_template_kwargs，顶层 enable_thinking / reasoning_effort 不隐式改写渲染参数。
        assert resolve_render_options({}, FMT_ANTHROPIC) == {}
        assert resolve_render_options({"thinking": {"type": "disabled"}}, FMT_ANTHROPIC) == {"enable_thinking": False}
        assert resolve_render_options({"thinking": {"type": "enabled"}}, FMT_ANTHROPIC) == {"enable_thinking": True}
        assert resolve_render_options({"thinking": {}}, FMT_ANTHROPIC) == {"enable_thinking": True}
        assert resolve_render_options({"output_config": {"effort": "low"}}, FMT_ANTHROPIC) == {}
        assert resolve_render_options(
            {"thinking": {"type": "disabled"}, "output_config": {"effort": "low"}}, FMT_ANTHROPIC
        ) == {"enable_thinking": False}
        assert resolve_render_options(
            {"thinking": {"type": "enabled"}, "output_config": {"effort": "high"}}, FMT_ANTHROPIC
        ) == {"enable_thinking": True}

        assert resolve_render_options({}, FMT_OPENAI) == {}
        assert resolve_render_options({"enable_thinking": False}, FMT_OPENAI) == {}
        assert resolve_render_options({"reasoning_effort": "high"}, FMT_OPENAI) == {}
        assert resolve_render_options(
            {
                "enable_thinking": False,
                "reasoning_effort": "high",
                "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
            },
            FMT_OPENAI,
        ) == {"enable_thinking": True, "reasoning_effort": "low"}

    def test_anthropic_empty_reply_preserves_last_image_message(self, trace_store):
        # 行为：Anthropic 空回复（text=""）不得误把最后一条带图 user 消息当作 assistant 切掉。
        async def scenario():
            tok = _DriftMockTokenizer()
            server = SessionServer.__new__(SessionServer)
            server.tokenizer = tok
            server.stop_word = ""
            server.store = trace_store
            server.enable_return_routed_experts = False
            server.supports_routed_experts_start_len = False
            server.multimodal_trace_image_token_id = tok.IMAGE_TOKEN_ID
            server._lmdeploy_actor = None

            img0 = image_uri("red")
            sid = "anthropic-empty-reply"
            req = _make_tito_turn1_request(FMT_ANTHROPIC, sid, "describe", img0)
            resp = {
                "id": "msg_empty",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": ""}],
                "stop_reason": "end_turn",
                "prompt_token_ids": [1, tok.IMAGE_TOKEN_ID, tok.IMAGE_TOKEN_ID, 2],
                "output_ids": [42],
                "output_token_logprobs": [(-0.1, 42)],
            }
            await server.on_response(resp, FMT_ANTHROPIC, req, lease=RequestLease("e-1", sid, 1, 5))
            exported = await trace_store.export_session.remote(sid, ["e-1"])
            assert len(exported) == 1
            assert exported[0]["image_data"] == [img0]
            assert exported[0]["input_ids"] == [1, tok.IMAGE_TOKEN_ID, tok.IMAGE_TOKEN_ID, 2, 42]

        asyncio.run(scenario())


class _FakeImageProcessor:
    merge_size = 2

    def __call__(self, *, images, return_tensors):
        return {
            "pixel_values": torch.ones((4 * len(images), 3)),
            "image_grid_thw": torch.tensor([[1, 2, 2]] * len(images)),
        }


def _fake_ray_object_store(monkeypatch) -> dict[ray.ObjectRef, object]:
    store: dict[ray.ObjectRef, object] = {}

    def put(value):
        ref = ray.ObjectRef.from_random()
        store[ref] = value
        return ref

    monkeypatch.setattr(ray, "put", put)
    monkeypatch.setattr(
        ray,
        "get",
        lambda refs: store[refs] if isinstance(refs, ray.ObjectRef) else [store[ref] for ref in refs],
    )
    # Exercise the no-Ray fallback path deterministically even when a module-level Ray fixture is alive.
    monkeypatch.setattr(ray, "is_initialized", lambda: False)
    return store


def _make_mm_processor(*, use_3d: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        image_token_id=99,
        vision_start_token_id=10 if use_3d else None,
        video_token_id=98,
        image_processor=_FakeImageProcessor(),
        create_mm_token_type_ids=lambda ids: [[int(token == 99) for token in ids[0]]],
    )


def _make_mm_train_batch(
    states: list[RolloutState],
    *,
    pack_max_length: int,
    model_cfg: SimpleNamespace,
    use_3d: bool = False,
    pack_loss_keys: list[str] | None = None,
    with_advantages: bool = True,
) -> TrainBatch:
    indices = tuple(range(len(states)))
    batch = TrainBatch(
        states,
        RankPlan(global_indices=indices, steps=((indices,),)),
        {
            "rollout_idx": 0,
            "use_3d_position_ids": use_3d,
            "pack_loss_keys": [] if pack_loss_keys is None else pack_loss_keys,
            "has_routed_experts": True,
        },
        DistillationTrainerAdapter(None),
        pack_max_length=pack_max_length,
        model_cfg=model_cfg,
        teacher_loss_keys=[],
        distillation_config=None,
    )
    if with_advantages:
        batch.set_advantages([1.0] * len(states))
    return batch


class _SingleImageHttpTrial(Trial):
    async def run(self) -> TrialResult:
        req = make_openai_request([image_uri()], session_id=self.ctx.session_id)
        async with ClientSession(trust_env=False) as client:
            async with client.post(self.ctx.model.url + "/v1/chat/completions", json=req) as resp:
                assert resp.status == 200, await resp.text()
                reply = await resp.json()
        await self.ctx.finish_session()
        return TrialResult(score=1.0, terminal="Submitted", observed_request_ids=[reply["id"]])


class _SingleImageHttpTrialConfig(TrialConfig):
    def build(self, ctx) -> Trial:
        return _SingleImageHttpTrial(self, ctx)


@pytest.fixture(scope="module")
def qwen_trial_processor_dir(tmp_path_factory):
    """Build a minimal local Qwen3VLProcessor directory for TrialAgentLoop
    multimodal tests."""
    vocab = {
        "<unk>": 0,
        "<|endoftext|>": 1,
        "<|im_start|>": 2,
        "<|im_end|>": 3,
        "<|vision_start|>": 4,
        "<|vision_end|>": 5,
        "<|image_pad|>": 6,
        "<|video_pad|>": 7,
        "ok": 8,
    }
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="<unk>")),
        unk_token="<unk>",
        eos_token="<|im_end|>",
    )
    proc = Qwen3VLProcessor(
        image_processor=Qwen2VLImageProcessor(
            patch_size=16,
            merge_size=2,
            min_pixels=4 * 32 * 32,
            max_pixels=16384 * 32 * 32,
        ),
        tokenizer=tok,
        video_processor=Qwen3VLVideoProcessor(patch_size=16, merge_size=2),
    )
    proc_dir = tmp_path_factory.mktemp("trial-qwen-proc")
    proc.save_pretrained(proc_dir)
    return str(proc_dir), proc.image_token_id


class TestTrialAgentLoopMultimodal:
    """TrialAgentLoop 公开链路与多模态训练回放重组行为。"""

    def test_trial_agent_loop_generate_sample_attaches_multimodal_training_inputs(
        self,
        cpu_ray_and_tokenizer,  # noqa: F811
        mm_http_actor,
        qwen_trial_processor_dir,
        tmp_path,
    ):
        # 行为：TrialAgentLoop.generate_sample 经真实 SessionServer 与 TraceStore 导出轨迹并重建像素 ref 与 3D position_ids。
        _actor, _url, backend_url, _obs_dir, handler_box = mm_http_actor
        proc_dir, image_token_id = qwen_trial_processor_dir
        # 64x64 patch=16 merge=2 -> grid=(1,4,4) -> 4 个 image_pad token
        prompt_ids = [4, *[image_token_id] * 4, 5]

        def handle_post(_path: str, _body: dict) -> tuple[int, dict]:
            routes = [[[row + 1]] for row in range(len(prompt_ids))]
            return 200, {
                "id": "backend-trial-1",
                "prompt_token_ids": prompt_ids,
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                        "output_ids": [8],
                        "output_token_logprobs": [[-0.2, 8]],
                        "routed_experts": routes,
                    }
                ],
            }

        handler_box[0] = handle_post

        async def scenario():
            async with concurrent_session_actors(
                [
                    {
                        "backend_url": backend_url,
                        "model_step": 7,
                        "options": {
                            "enable_return_routed_experts": True,
                            "multimodal_trace_image_token_id": image_token_id,
                        },
                    }
                ],
                cpu_ray_and_tokenizer,
            ) as [(actor, url)]:
                cfg = TrialAgentLoopConfig(
                    hf_checkpoint=proc_dir,
                    trial_cfg=_SingleImageHttpTrialConfig(),
                    model_name="test-mm",
                    model_url=url,
                    work_dir=tmp_path / "loop-work",
                    limits=SequenceLimits(context=64, pack=128, max_output=64),
                )
                loop = cfg.build_local(rollout_controller=actor)
                task = TaskInput(("mm", "t1"), "read", {}).to_dict()
                state = RolloutState(
                    message=[],
                    session_id=7001,
                    rollout_id=0,
                    extra_fields={"task": task, "image_processor_kwargs": {"max_pixels": 42}},
                )
                [part] = await loop.generate_sample(state)
                assert part.status == Status.COMPLETED
                assert part.prompt_ids == prompt_ids
                assert part.input_ids == [*prompt_ids, 8]
                assert "image_processor_kwargs" not in part.extra_fields
                assert part.extra_fields["image_data"] == [image_uri()]
                pixel_refs = part.mm_info["pixel_values"]
                assert isinstance(pixel_refs, list) and len(pixel_refs) == 1
                assert isinstance(pixel_refs[0], ray.ObjectRef)
                assert part.mm_info_shared is True
                assert part.mm_info["image_grid_thw"].tolist() == [[1, 4, 4]]
                assert part.position_ids.shape == (3, 1, len(prompt_ids))
                assert part.train_meta.position_layout == "mrope_3d"
                assert "7001" not in await get_store().list_sessions.remote()

        asyncio.run(scenario())

    @pytest.mark.parametrize("qwen_positions", [False, True])
    def test_materialize_training_segments_handles_response_images_and_text_retry_cleanup(
        self, qwen_positions: bool, monkeypatch
    ):
        # 行为：materialize_training_segments 按 image_data_in_response 边界重建像素与位置并放入 Ray，纯文本重试不继承旧媒体字段。
        store = _fake_ray_object_store(monkeypatch)
        proc = SimpleNamespace(
            image_token_id=99,
            image_processor=_FakeImageProcessor(),
            create_mm_token_type_ids=lambda ids: [[int(x == 99) for x in ids[0]]],
        )
        if qwen_positions:
            proc.vision_start_token_id = 10
            proc.video_token_id = 98
        data = {
            "prompt_ids": [10, 99, 11],
            "response_ids": [20, 10, 99, 13],
            "input_ids": [10, 99, 11, 20, 10, 99, 13],
            "labels": [-100, -100, -100, 20, -100, -100, 13],
            "logprobs": [0.0, 0.0, 0.0, -0.3, 0.0, 0.0, -0.4],
            "routed_experts": None,
            "response_model_steps": [2, 2, 2, 2],
            "request_ids": ["r0", "r1"],
            "finish_reason": "stop",
            "image_data": [image_uri(), image_uri("blue")],
            "image_data_in_response": True,
        }
        source = RolloutState(
            message=[],
            extra_fields={"image_token_id": 99, "image_processor_kwargs": {"max_pixels": 42}},
        )
        [part] = materialize_training_segments(
            source, [data], score=1.0, terminal="Submitted", pack=128, processor=proc
        )
        ref = part.mm_info["pixel_values"]
        assert isinstance(ref, ray.ObjectRef)
        assert store[ref].shape == (8, 3)
        assert part.extra_fields["image_data"] == data["image_data"]
        assert "image_processor_kwargs" not in part.extra_fields
        assert part.train_meta.prompt_length == len(data["prompt_ids"])
        if qwen_positions:
            assert "mm_token_type_ids" not in part.mm_info
            assert part.position_ids.shape == (3, 1, len(data["input_ids"]) - 1)
            assert part.train_meta.position_layout == "mrope_3d"
        else:
            assert part.mm_info["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0, 1]]
            assert part.position_ids is None
            assert part.train_meta.position_layout == "1d"

        # 纯文本重试分段不继承 source 上的图片元数据，也不改动 source 自身字段。
        text_source = RolloutState(
            message=[],
            mm_info={"mm_token_type_ids": np.array([[0, 1, 0]])},
            position_ids=np.zeros((3, 1, 3)),
            extra_fields={"image_data": [image_uri()], "image_token_id": 99},
        )
        text_trace = {
            "prompt_ids": [10, 11],
            "response_ids": [20, 21],
            "input_ids": [10, 11, 20, 21],
            "labels": [-100, -100, 20, 21],
            "logprobs": [0.0, 0.0, -0.3, -0.3],
            "routed_experts": None,
            "response_model_steps": [2, 2],
            "request_ids": ["r"],
            "finish_reason": "stop",
        }
        [text_part] = materialize_training_segments(
            text_source, [text_trace], score=1.0, terminal="Submitted", pack=128
        )
        assert text_part.mm_info is None and text_part.position_ids is None
        assert "image_data" not in text_part.extra_fields and "image_token_id" not in text_part.extra_fields
        assert text_source.mm_info["mm_token_type_ids"].tolist() == [[0, 1, 0]]

    def test_materialize_rejects_missing_processor_or_per_image_span_mismatch_and_cleans_refs(self, monkeypatch):
        # 行为：缺少 processor、token 总数或逐图跨度不匹配时抛错拒绝，且异常发生时释放已写入 Ray 的前置分段引用。
        _fake_ray_object_store(monkeypatch)
        freed_refs: list[ray.ObjectRef] = []
        monkeypatch.setattr("xtuner.v1.rl.utils.ray_utils.free_object_refs", lambda refs: freed_refs.extend(refs))

        two_image_proc = SimpleNamespace(
            image_token_id=99,
            image_processor=Mock(
                merge_size=2,
                side_effect=lambda *, images, return_tensors: {
                    "pixel_values": torch.ones((32 if images[0].getpixel((0, 0))[0] > 128 else 16, 3)),
                    "image_grid_thw": torch.tensor([[1, 4, 8] if images[0].getpixel((0, 0))[0] > 128 else [1, 4, 4]]),
                },
            ),
        )
        images = [image_uri(), image_uri("blue")]
        info, positions = image_training_info(two_image_proc, images, [10, *[99] * 8, 11, *[99] * 4, 12])
        assert info["num_img_tokens"] == [32, 16]
        assert info["image_grid_thw"].tolist() == [[1, 4, 8], [1, 4, 4]]
        assert positions is None

        # 总数同为 12 个占位符，但两图跨度对调 (4, 8) vs (8, 4)，必须逐图拒绝。
        with pytest.raises(ValueError, match="per-image token counts.*4, 8.*8, 4"):
            image_training_info(two_image_proc, images, [10, *[99] * 4, 11, *[99] * 8, 12])

        valid_trace = {
            "prompt_ids": [10, 99, 11],
            "response_ids": [20],
            "input_ids": [10, 99, 11, 20],
            "labels": [-100, -100, -100, 20],
            "logprobs": [0.0, 0.0, 0.0, -0.3],
            "routed_experts": None,
            "response_model_steps": [2],
            "request_ids": ["r0"],
            "finish_reason": "stop",
            "image_data": [image_uri()],
        }
        with pytest.raises(ValueError, match="require a multimodal HF processor"):
            materialize_training_segments(
                RolloutState(message=[]), [valid_trace], score=1.0, terminal="Submitted", pack=128, processor=None
            )

        bad_second_trace = {
            **valid_trace,
            "prompt_ids": [10, 11],
            "input_ids": [10, 11, 20],
            "labels": [-100, -100, 20],
            "request_ids": ["r1"],
        }
        proc_ok = SimpleNamespace(image_token_id=99, image_processor=_FakeImageProcessor())
        with pytest.raises(ValueError, match="token count"):
            materialize_training_segments(
                RolloutState(message=[]),
                [valid_trace, bad_second_trace],
                score=1.0,
                terminal="Submitted",
                pack=128,
                processor=proc_ok,
            )
        assert len(freed_refs) == 1 and isinstance(freed_refs[0], ray.ObjectRef)

    def test_materialize_early_validation_error_preserves_source_shared_mm_ref(self, monkeypatch):
        # 行为：materialize_training_segments 在构建早期校验失败时，不得修改或误释放 source 上共享的 mm_info ObjectRef。
        shared_ref = ray.ObjectRef.from_random()
        freed_refs: list[ray.ObjectRef] = []
        monkeypatch.setattr("xtuner.v1.rl.utils.ray_utils.free_object_refs", lambda refs: freed_refs.extend(refs))

        source = RolloutState(
            message=[],
            mm_info={"pixel_values": shared_ref},
            extra_fields={"keep": 1},
        )
        bad_steps_trace = {
            "prompt_ids": [10, 99, 11],
            "response_ids": [20, 21],
            "input_ids": [10, 99, 11, 20, 21],
            "labels": [-100, -100, -100, 20, 21],
            "logprobs": [0.0, 0.0, 0.0, -0.3, -0.3],
            "routed_experts": None,
            "response_model_steps": [2],  # mismatch with len(response_ids) == 2
            "request_ids": ["r0"],
            "finish_reason": "stop",
        }
        with pytest.raises(ValueError, match="response_model_steps"):
            materialize_training_segments(
                source, [bad_steps_trace], score=1.0, terminal="Submitted", pack=128, processor=None
            )
        assert source.mm_info is not None and source.mm_info["pixel_values"] is shared_ref
        assert freed_refs == []

    def test_rollout_teacher_scores_single_and_multibranch_traces(self, monkeypatch):
        # 行为：RolloutTeacherClient 开启前缀缓存时，同时支持单分支、首轮无监督多分支与响应含图轨迹打分；
        # HTTP 传输层将展开图片 token 折叠为每图 1 个占位符，同时 logprob_start_len 与训练标签保持展开坐标。
        monkeypatch.setenv("XTUNER_USE_LMDEPLOY", "1")
        monkeypatch.setenv("XTUNER_USE_SGLANG", "0")
        monkeypatch.setenv("XTUNER_USE_VLLM", "0")
        _fake_ray_object_store(monkeypatch)

        class _FourTokenImageProcessor:
            merge_size = 2

            def __call__(self, *, images, return_tensors):
                return {
                    "pixel_values": torch.zeros((16 * len(images), 3), dtype=torch.float32),
                    "image_grid_thw": torch.tensor([[1, 4, 4]] * len(images), dtype=torch.int64),
                }

        proc = SimpleNamespace(image_token_id=99, image_processor=_FourTokenImageProcessor())
        img1, img2 = image_uri("red"), image_uri("blue")

        # Case 1: 首轮有监督（4 个展开图片 token -> wire 折叠为 1 个）；
        # Case 2: 首轮被祖先遮罩，第二轮才开始有监督；
        # Case 3: 多图且响应区含工具图片（image_data_in_response=True）。
        cases = [
            (
                {
                    "prompt_ids": [10, 99, 99, 99, 99, 11],
                    "response_ids": [20, 21],
                    "input_ids": [10, 99, 99, 99, 99, 11, 20, 21],
                    "labels": [-100, -100, -100, -100, -100, -100, 20, 21],
                    "logprobs": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.3, -0.3],
                    "routed_experts": None,
                    "response_model_steps": [2, 2],
                    "request_ids": ["r0"],
                    "finish_reason": "stop",
                    "image_data": [img1],
                },
                [10, 99, 11, 20, 21],
                6,
                [20, 21],
            ),
            (
                {
                    "prompt_ids": [10, 99, 99, 99, 99, 11],
                    "response_ids": [20, 12, 21, 22],
                    "input_ids": [10, 99, 99, 99, 99, 11, 20, 12, 21, 22],
                    "labels": [-100, -100, -100, -100, -100, -100, -100, -100, 21, 22],
                    "logprobs": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.2, 0.0, -0.3, -0.4],
                    "routed_experts": None,
                    "response_model_steps": [1, 2, 2, 2],
                    "request_ids": ["r0", "r1"],
                    "finish_reason": "stop",
                    "image_data": [img1],
                },
                [10, 99, 11, 20, 12, 21, 22],
                8,
                [21, 22],
            ),
            (
                {
                    "prompt_ids": [10, 99, 99, 99, 99, 11],
                    "response_ids": [20, 12, 99, 99, 99, 99, 13, 21, 22],
                    "input_ids": [10, 99, 99, 99, 99, 11, 20, 12, 99, 99, 99, 99, 13, 21, 22],
                    "labels": [-100, -100, -100, -100, -100, -100, 20, -100, -100, -100, -100, -100, -100, 21, 22],
                    "logprobs": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.3, -0.4],
                    "routed_experts": None,
                    "response_model_steps": [1, 2, 2, 2, 2, 2, 2, 2, 2],
                    "request_ids": ["r0", "r1"],
                    "finish_reason": "stop",
                    "image_data": [img1, img2],
                    "image_data_in_response": True,
                },
                [10, 99, 11, 20, 12, 99, 13, 21, 22],
                6,
                [20, 12, 99, 99, 99, 99, 13, 21, 22],
            ),
        ]

        async def score_case(trace_item, expected_wire_ids, expected_scoring_start, expected_targets):
            [state] = materialize_training_segments(
                RolloutState(message=[]), [trace_item], score=1.0, terminal="Submitted", pack=128, processor=proc
            )

            def respond(request):
                payload = json.loads(request.content)
                assert payload["input_ids"] == trace_item["input_ids"]
                assert payload["image_tokens_expanded"] is True
                assert payload["logprob_start_len"] == expected_scoring_start - 1
                assert payload["image_data"] == trace_item["image_data"]
                assert "mm_processor_kwargs" not in payload
                scored_suffix = trace_item["input_ids"][expected_scoring_start:]
                return httpx.Response(
                    200,
                    json={
                        "meta_info": {
                            "prompt_tokens": len(trace_item["input_ids"]),
                            "input_token_logprobs": [[-0.5 - 0.1 * i, tok] for i, tok in enumerate(scored_suffix)],
                        }
                    },
                )

            client = RolloutTeacherClient(
                RolloutTeacherConfig(
                    name="test",
                    endpoints=["http://teacher.test"],
                    enable_prefix_caching=True,
                    max_retry_per_sample=0,
                ),
                TeacherTargetConfig(mode="sampled_token"),
            )
            await client.aclose()
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client._client:
                await client.compute_logprobs(state)
            assert state.status == Status.COMPLETED, state.error_msg
            assert state.input_ids == trace_item["input_ids"]
            assert state.labels == trace_item["labels"]
            assert state.teacher_targets is not None
            assert state.teacher_targets.tokens == expected_targets
            assert len(state.teacher_targets.logprobs) == len(trace_item["input_ids"]) - expected_scoring_start

        async def run_all():
            for trace_item, expected_wire_ids, start_idx, expected_targets in cases:
                await score_case(trace_item, expected_wire_ids, start_idx, expected_targets)

        asyncio.run(run_all())

    def test_rollout_teacher_topk_length_check_no_prefix_cache_missing_token_id_and_span_failure(self, monkeypatch):
        # 行为：关闭前缀缓存时 Top-K 仍校验展开长度；缺 image_token_id 显式报错且不发请求；span 不匹配仅标单样本 FAILED。
        monkeypatch.setenv("XTUNER_USE_LMDEPLOY", "1")
        monkeypatch.setenv("XTUNER_USE_SGLANG", "0")
        monkeypatch.setenv("XTUNER_USE_VLLM", "0")
        img1, img2 = image_uri("red"), image_uri("blue")

        async def scenario():
            http_calls = 0

            def respond_mismatch(request):
                nonlocal http_calls
                http_calls += 1
                # Student expects 8 total tokens (3 prompt + 5 response), teacher reports 9 with 8 consistent rows.
                return httpx.Response(
                    200,
                    json={
                        "meta_info": {
                            "prompt_tokens": 9,
                            "input_top_logprobs": [[[1, -0.1], [2, -0.9]] for _ in range(8)],
                        }
                    },
                )

            cfg = RolloutTeacherConfig(
                name="test",
                endpoints=["http://teacher.test"],
                enable_prefix_caching=False,
                max_retry_per_sample=0,
            )
            client = RolloutTeacherClient(cfg, TeacherTargetConfig(mode="topk", top_k=2))
            await client.aclose()
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond_mismatch)) as client._client:
                # (a) enable_prefix_caching=False Top-K length mismatch rejected.
                s_mismatch = RolloutState(
                    message=[],
                    input_ids=[10, 99, 11, 20, 12, 99, 13, 21],
                    labels=[-100, -100, -100, 20, -100, -100, -100, 21],
                    extra_fields={"image_data": [img1, img2], "image_token_id": 99},
                )
                await client.compute_logprobs(s_mismatch)
                assert http_calls == 1
                assert s_mismatch.status == Status.FAILED
                assert "expanded prompt length mismatch" in s_mismatch.error_msg

                # (b) LMDeploy sends expanded input_ids directly without requiring image_token_id.
                http_calls = 0
                s_no_tok = RolloutState(
                    message=[],
                    input_ids=[10, 99, 11, 20],
                    labels=[-100, -100, -100, 20],
                    extra_fields={"image_data": [img1]},
                )
                await client.compute_logprobs(s_no_tok)
                assert http_calls == 1

            # (c) SGLang backend still requires image_token_id and validates collapse_image_token_spans locally.
            monkeypatch.setenv("XTUNER_USE_LMDEPLOY", "0")
            monkeypatch.setenv("XTUNER_USE_SGLANG", "1")
            sglang_client = RolloutTeacherClient(cfg, TeacherTargetConfig(mode="sampled_token"))
            await sglang_client.aclose()
            http_calls = 0
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond_mismatch)) as sglang_client._client:
                s_sglang_no_tok = RolloutState(
                    message=[],
                    input_ids=[10, 99, 11, 20],
                    labels=[-100, -100, -100, 20],
                    extra_fields={"image_data": [img1]},
                )
                with pytest.raises(ValueError, match="requires image_token_id"):
                    await sglang_client.compute_logprobs(s_sglang_no_tok)
                assert http_calls == 0

                s_bad_span = RolloutState(
                    message=[],
                    input_ids=[10, 99, 11, 20],
                    labels=[-100, -100, -100, 20],
                    extra_fields={"image_data": [img1, img2], "image_token_id": 99},
                )
                await sglang_client.compute_logprobs(s_bad_span)
                assert http_calls == 0
                assert s_bad_span.status == Status.FAILED
                assert "multimodal wire alignment failed" in s_bad_span.error_msg

        asyncio.run(scenario())

    def test_image_training_info_mutually_exclusive_mrope_and_mm_token_type_ids(self):
        # 行为：vision_start_token_id 与 create_mm_token_type_ids 互斥，Qwen 仅输出 3D position_ids，GLM 仅输出 mm_token_type_ids。
        common = {
            "image_token_id": 99,
            "video_token_id": 98,
            "image_processor": _FakeImageProcessor(),
            "create_mm_token_type_ids": lambda ids: [[int(x == 99) for x in ids[0]]],
        }
        qwen_proc = SimpleNamespace(vision_start_token_id=10, **common)
        qwen_info, qwen_pos = image_training_info(qwen_proc, [image_uri()], [10, 99, 11, 20])
        assert qwen_pos is not None and qwen_pos.shape == (3, 1, 4)
        assert "mm_token_type_ids" not in qwen_info

        glm_proc = SimpleNamespace(vision_start_token_id=None, **common)
        glm_info, glm_pos = image_training_info(glm_proc, [image_uri()], [10, 99, 11, 20])
        assert glm_pos is None
        assert glm_info["mm_token_type_ids"].tolist() == [[0, 1, 0, 0]]

    def test_image_training_info_handles_trailing_vision_start_hallucinated_video_and_glm_video_tag(self):
        # 行为：模型输出尾部 <|vision_start|>、幻觉 <|vision_start|><|video_pad|> 以及 GLM 未闭合
        # <|begin_of_video|> 均不得破坏纯图轨迹的位置编码或 mm_token_type_ids。
        img = image_uri()
        qwen_proc = SimpleNamespace(
            vision_start_token_id=10,
            image_token_id=99,
            video_token_id=98,
            image_processor=_FakeImageProcessor(),
        )
        # 1) 尾部孤立 <|vision_start|> 不越界；2) 幻觉 <|vision_start|><|video_pad|> 不触发 video_grid_thw 断言。
        _, pos_trailing = image_training_info(qwen_proc, [img], [10, 99, 11, 20, 10])
        assert pos_trailing is not None and pos_trailing.shape == (3, 1, 5)
        _, pos_video_hallucination = image_training_info(qwen_proc, [img], [10, 99, 11, 10, 98, 20])
        assert pos_video_hallucination is not None and pos_video_hallucination.shape == (3, 1, 6)

        # 3) GLM 纯图轨迹即使上游 create_mm_token_type_ids 会把未闭合视频后的图片标成 2，仍严格输出 0/1。
        def _leaky_glm_types(batch_ids):
            out = []
            in_video = False
            for tok in batch_ids[0]:
                if tok == 77:  # <|begin_of_video|>
                    in_video = True
                out.append(2 if (tok == 99 and in_video) else int(tok == 99))
            return [out]

        glm_proc = SimpleNamespace(
            vision_start_token_id=None,
            image_token_id=99,
            image_processor=_FakeImageProcessor(),
            create_mm_token_type_ids=_leaky_glm_types,
        )
        glm_info, glm_pos = image_training_info(glm_proc, [img, img], [10, 99, 77, 20, 99, 11])
        assert glm_pos is None
        assert glm_info["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 1, 0]]

    def test_single_image_cache_byte_budget_oversized_skip_and_single_flight(self, monkeypatch):
        # 行为：单图缓存按字节预算淘汰、跳过超限单图，并在并发冷缓存下对同一 key 单飞去重。
        from concurrent.futures import ThreadPoolExecutor

        from xtuner.v1.rl.agent_loop.trial_agent_loop import multimodal as mm_mod

        class _SizedProc:
            merge_size = 2

            def __init__(self, rows: int, gate: threading.Event | None = None):
                self.rows = rows
                self.gate = gate
                self.calls = 0
                self._lock = threading.Lock()

            def __call__(self, *, images, return_tensors):
                with self._lock:
                    self.calls += 1
                if self.gate is not None:
                    self.gate.wait(timeout=5)
                return {
                    "pixel_values": torch.zeros((self.rows, 4), dtype=torch.float32),
                    "image_grid_thw": torch.tensor([[1, 2, 2]], dtype=torch.int64),
                }

        # 每图 pv=(4,4)*4B=64B + grid=(1,3)*8B=24B -> 88B；预算 180B 最多留 2 图。
        small_cache = mm_mod._SingleImageCache(max_bytes=180, max_entries=16)
        monkeypatch.setattr(mm_mod, "_IMAGE_CACHE", small_cache)
        proc = _SizedProc(rows=4)
        u1, u2, u3 = image_uri("red"), image_uri("green"), image_uri("blue")
        mm_mod._process_single_image_cached(proc, u1)
        mm_mod._process_single_image_cached(proc, u2)
        mm_mod._process_single_image_cached(proc, u3)  # 应淘汰 u1
        assert proc.calls == 3
        mm_mod._process_single_image_cached(proc, u2)  # 命中
        assert proc.calls == 3
        mm_mod._process_single_image_cached(proc, u1)  # 已淘汰，重新计算
        assert proc.calls == 4

        # 超限单图（pv=(64,4)*4B=1024B > 180B）不写入缓存。
        big_proc = _SizedProc(rows=64)
        mm_mod._process_single_image_cached(big_proc, u1)
        mm_mod._process_single_image_cached(big_proc, u1)
        assert big_proc.calls == 2

        # 并发冷缓存单飞：8 线程同时请求同一未缓存图片，仅调用一次 processor。
        started = threading.Event()
        release = threading.Event()

        class _BarrierProc(_SizedProc):
            def __call__(self, *, images, return_tensors):
                started.set()
                return super().__call__(images=images, return_tensors=return_tensors)

        sf_cache = mm_mod._SingleImageCache(max_bytes=1024 * 1024, max_entries=16)
        monkeypatch.setattr(mm_mod, "_IMAGE_CACHE", sf_cache)
        sf_proc = _BarrierProc(rows=4, gate=release)
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(mm_mod._process_single_image_cached, sf_proc, u1) for _ in range(8)]
            assert started.wait(timeout=5)
            release.set()
            results = [f.result(timeout=5) for f in futs]
        assert sf_proc.calls == 1
        assert all(r[0].shape == (4, 4) for r in results)

    def test_single_image_cache_gc_reentrancy_no_deadlock_and_non_weakref_skip(self, monkeypatch):
        # 行为：持锁期间 GC 触发 processor 终结器不死锁且在下一次持锁时清理；不可弱引用 processor 跳过缓存避免地址复用串图。
        import gc
        from concurrent.futures import ThreadPoolExecutor

        from xtuner.v1.rl.agent_loop.trial_agent_loop import multimodal as mm_mod

        cache = mm_mod._SingleImageCache(max_bytes=1024 * 1024, max_entries=16)
        u1 = image_uri("red")
        dummy = (np.zeros((2, 2), dtype=np.float32), np.array([[1, 2, 2]], dtype=np.int64))

        class _CyclicProc:
            def __init__(self):
                self.self_ref = self

        dead_proc = _CyclicProc()
        dead_id = id(dead_proc)
        cache.get_or_compute(dead_proc, u1, lambda: dummy)
        assert dead_id in cache._finalizers
        del dead_proc  # only reachable via reference cycle until gc.collect()

        orig_inflight = mm_mod._InFlight

        class _GcTriggerInFlight(orig_inflight):
            def __init__(self) -> None:
                gc.collect()
                super().__init__()

        monkeypatch.setattr(mm_mod, "_InFlight", _GcTriggerInFlight)
        live_proc = _CyclicProc()
        with ThreadPoolExecutor(max_workers=1) as pool:
            res = pool.submit(cache.get_or_compute, live_proc, u1, lambda: dummy).result(timeout=5)
        assert res[0].shape == (2, 2)
        assert dead_id not in cache._finalizers
        assert all(k[0] != dead_id for k in cache._entries)

        # Non-weakrefable __slots__=() processor must bypass cache cleanly.
        class _NoWeakRefProc:
            __slots__ = ()

        calls = 0

        def _count():
            nonlocal calls
            calls += 1
            return dummy

        p1 = _NoWeakRefProc()
        cache.get_or_compute(p1, u1, _count)
        cache.get_or_compute(p1, u1, _count)
        assert calls == 2
        assert all(k[0] != id(p1) for k in cache._entries)

    def test_image_training_info_caches_per_image_across_turns(self):
        # 行为：多轮轨迹重复携带历史图片时，单图 LRU 缓存仅对新增图片调用 image_processor，且拼接输出与全量计算一致。
        class _ColorImageProcessor:
            merge_size = 2

            def __init__(self):
                self.batch_sizes: list[int] = []

            def __call__(self, *, images, return_tensors):
                self.batch_sizes.append(len(images))
                pvs = [torch.full((4, 3), float(img.getpixel((0, 0))[0])) for img in images]
                return {
                    "pixel_values": torch.cat(pvs, dim=0),
                    "image_grid_thw": torch.tensor([[1, 2, 2]] * len(images)),
                }

        img_red, img_blue = image_uri("red"), image_uri("blue")
        cached_proc = SimpleNamespace(image_token_id=99, image_processor=_ColorImageProcessor())
        info_t1, _ = image_training_info(cached_proc, [img_red], [10, 99, 11])
        info_t2, _ = image_training_info(cached_proc, [img_red, img_blue], [10, 99, 11, 99, 12])
        info_t3, _ = image_training_info(cached_proc, [img_red, img_blue], [10, 99, 11, 99, 12])
        assert cached_proc.image_processor.batch_sizes == [1, 1]
        assert info_t1["pixel_values"].shape == (4, 3)

        fresh_proc = SimpleNamespace(image_token_id=99, image_processor=_ColorImageProcessor())
        expected, _ = image_training_info(fresh_proc, [img_red, img_blue], [10, 99, 11, 99, 12])
        np.testing.assert_array_equal(info_t2["pixel_values"], expected["pixel_values"])
        np.testing.assert_array_equal(info_t2["image_grid_thw"], expected["image_grid_thw"])
        np.testing.assert_array_equal(info_t3["pixel_values"], expected["pixel_values"])

    @pytest.mark.parametrize("build_raises", [False, True])
    def test_cancel_during_to_thread_settlement_waits_and_discards_owned_segments(
        self, build_raises, monkeypatch, tmp_path
    ):
        # 行为：多模态 _build_rollout_states 在 to_thread 中执行时若外层被取消，须等线程完成后接管并清理分段再释放会话。
        import threading

        from mini_agent import SequenceLimits

        from xtuner.v1.data_proto.rl_data import SampleParams
        from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Budgets, TaskInput, TrialResult
        from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import TrialAgentLoop

        started = threading.Event()
        release = threading.Event()
        events: list[str] = []
        built_segment = RolloutState(message=[])

        async def fake_execute_trial(*args, **kwargs):
            return TrialResult(score=1.0, terminal="Submitted")

        monkeypatch.setattr(
            "xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop.execute_trial", fake_execute_trial
        )
        monkeypatch.setattr(
            "xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop._discard_training_segments",
            lambda segs: events.append(f"discard:{len(segs)}"),
        )

        loop = TrialAgentLoop.__new__(TrialAgentLoop)
        loop._admission = None
        loop._semaphore = asyncio.Semaphore(1)
        loop.sample_params = SampleParams()
        loop.rollout_ctl = None
        loop.processor = None
        loop.judger = None
        loop.config = SimpleNamespace(
            trial_cfg=SimpleNamespace(harness="dummy"),
            model_url="http://127.0.0.1:8000",
            model_name="m",
            model_template={},
            model_api_key_file=None,
            limits=SequenceLimits(context=128, pack=128, max_output=32),
            budgets=Budgets(),
            work_dir=tmp_path,
            mode="train",
            dispatch_mode="local",
            trial_cpus=1,
            fail_fast=False,
            rate_limit_backoff_s=0.0,
            timeout_reward=0.0,
            observability=None,
        )

        async def fake_export(*args, **kwargs):
            return [{"image_data": [image_uri("red")], "prompt_ids": [1, 2], "input_ids": [1, 2, 3]}]

        async def fake_release(*args, **kwargs):
            events.append("release")

        def slow_build(*args, **kwargs):
            started.set()
            release.wait(timeout=5.0)
            events.append("build_done")
            if build_raises:
                raise RuntimeError("boom")
            return [built_segment]

        loop._export_trace_session = fake_export
        loop._release_trace_session = fake_release
        loop._build_rollout_states = slow_build

        async def scenario():
            task_dict = TaskInput(("mm", "t1"), "read", {}).to_dict()
            state = RolloutState(message=[], session_id=7002, rollout_id=0, extra_fields={"task": task_dict})
            task = asyncio.create_task(loop.generate_sample(state))
            while not started.is_set() and not task.done():
                await asyncio.sleep(0.01)
            if task.done():
                await task
            task.cancel()
            await asyncio.sleep(0.05)
            # Release must NOT have happened while thread is still running.
            assert events == []
            release.set()
            if build_raises:
                with pytest.raises(BaseExceptionGroup) as exc_info:
                    await task
                types = {type(e) for e in exc_info.value.exceptions}
                assert types == {asyncio.CancelledError, RuntimeError}
                assert events == ["build_done", "release", "discard:0"]
            else:
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert events == ["build_done", "release", "discard:1"]

        asyncio.run(scenario())

    def test_qwen_missing_vision_start_token_rejected(self):
        # 行为：Qwen 分支缺少 vision_start_token_id 时必须报错，不能静默退化为线性位置编码。
        proc = SimpleNamespace(
            image_token_id=99,
            video_token_id=98,
            vision_start_token_id=10,
            image_processor=_FakeImageProcessor(),
        )
        with pytest.raises(ValueError, match="vision-start boundary"):
            image_training_info(proc, [image_uri("red")], [11, 99, 12])

    @pytest.mark.parametrize("model_kind", ["glm53", "qwen3_vl", "qwen36"])
    def test_real_processor_cold_warm_cache_equivalence_and_glm_mm_token_type_ids(self, model_kind, monkeypatch):
        # 行为：真实 GLM-5.3-Flash / Qwen3-VL / Qwen3.6 processor 冷热缓存与直接批处理逐元素等价，Qwen 验证非线性 3D MRoPE。
        paths = {"glm53": _REAL_GLM53_PATHS, "qwen3_vl": _REAL_QWEN3_VL_PATHS, "qwen36": _REAL_QWEN36_PATHS}[
            model_kind
        ]
        model_dir = _find_model_dir(paths)
        if model_dir is None:
            pytest.skip(f"{model_kind} processor not available locally")
        from contextlib import closing

        from PIL.ImageOps import exif_transpose

        from transformers import AutoProcessor
        from xtuner.v1.datasets.mllm_tokenize_fn.image_data_uri import load_image_data_uri
        from xtuner.v1.datasets.mllm_tokenize_fn.qwenvl_rope2d import get_rope_index_3
        from xtuner.v1.rl.agent_loop.trial_agent_loop.multimodal import _process_single_image_cached

        proc = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        _process_single_image_cached.cache_clear()
        imgs = [image_uri("red"), image_uri("green", size=(64, 32)), image_uri("red")]

        # Reference uncached batch call.
        pil_imgs = []
        for uri in imgs:
            with closing(load_image_data_uri(uri)) as src:
                pil_imgs.append(exif_transpose(src))
        ref_media = proc.image_processor(images=pil_imgs, return_tensors="pt")
        ref_pv = ref_media["pixel_values"].detach().cpu().numpy()
        ref_grid = ref_media["image_grid_thw"].detach().cpu().numpy()
        merge = proc.image_processor.merge_size**2
        per_img_tokens = (ref_grid.prod(axis=-1) // merge).tolist()
        vision_start = getattr(proc, "vision_start_token_id", None)
        vision_end = getattr(proc, "vision_end_token_id", None)
        input_ids: list[int] = [10]
        for cnt in per_img_tokens:
            if vision_start is not None:
                input_ids.append(vision_start)
            input_ids.extend([proc.image_token_id] * cnt)
            if vision_end is not None:
                input_ids.append(vision_end)
            input_ids.append(11)

        cold_info, cold_pos = image_training_info(proc, imgs, input_ids)
        warm_info, warm_pos = image_training_info(proc, imgs, input_ids)
        np.testing.assert_array_equal(cold_info["pixel_values"], ref_pv)
        np.testing.assert_array_equal(cold_info["image_grid_thw"], ref_grid)
        np.testing.assert_array_equal(warm_info["pixel_values"], ref_pv)
        np.testing.assert_array_equal(warm_info["image_grid_thw"], ref_grid)
        if model_kind != "glm53":
            assert cold_pos is not None and warm_pos is not None
            ref_pos = get_rope_index_3(
                torch.tensor([input_ids]),
                image_grid_thw=torch.as_tensor(ref_grid),
                spatial_merge_size=proc.image_processor.merge_size,
                image_token_id=proc.image_token_id,
                video_token_id=proc.video_token_id,
                vision_start_token_id=vision_start,
            ).numpy()
            np.testing.assert_array_equal(cold_pos, ref_pos)
            np.testing.assert_array_equal(warm_pos, ref_pos)
            assert not np.array_equal(cold_pos[1], cold_pos[2])
        else:
            assert "mm_token_type_ids" in cold_info
            np.testing.assert_array_equal(cold_info["mm_token_type_ids"], warm_info["mm_token_type_ids"])
            # materialize_training_segments produces matching GLM mm_token_type_ids.
            _fake_ray_object_store(monkeypatch)
            src = RolloutState(
                message=[],
                mm_info=dict(cold_info),
                position_ids=None,
                extra_fields={"train_prompt_ids": list(input_ids), "image_data": list(imgs)},
            )
            trace = {
                "prompt_ids": list(input_ids),
                "response_ids": [20],
                "input_ids": [*input_ids, 20],
                "labels": [-100] * len(input_ids) + [20],
                "logprobs": [0.0] * len(input_ids) + [-0.2],
                "routed_experts": None,
                "response_model_steps": [1],
                "request_ids": ["r0"],
                "finish_reason": "stop",
                "image_data": list(imgs),
            }
            [reused] = materialize_training_segments(
                src, [trace], score=1.0, terminal="Submitted", pack=4096, processor=proc
            )
            np.testing.assert_array_equal(reused.mm_info["mm_token_type_ids"], cold_info["mm_token_type_ids"])


class _InputValueCritic(CriticWorker):
    def __init__(self) -> None:
        self.sp_mesh = SimpleNamespace(size=lambda: 1)
        self.device = torch.device("cpu")
        # Composed model config => the critic resolves multimodal inputs.
        self.config = SimpleNamespace(
            offload_rollout_routed_experts=False,
            model_cfg=Qwen3VLDense4BConfig(),
        )
        self.engine = SimpleNamespace(_maybe_precompute_float8_dynamic_scale_for_fsdp=lambda: None)
        self._collect_warmed_up = True
        self.seen_contexts: list = []

    def forward_only(self, seq_ctx):
        self.seen_contexts.append(seq_ctx)
        return seq_ctx.input_ids.float().unsqueeze(-1)


class TestMultimodalTrainingEndToEnd:
    """多模态轨迹经 TrainBatch packing、PackSpec 物化与 CriticWorker 采集 values
    的训练侧端到端行为。"""

    @pytest.mark.parametrize("use_3d", [False, True])
    def test_materialize_train_batch_and_pack_spec_preserve_refs_and_positions(self, use_3d: bool, monkeypatch):
        # 行为：materialize_training_segments 到 TrainBatch.pack 与 PackSpec 物化保持源 ref 不变，并正确拼接像素、模态标记、3D 位置与路由专家（含尾 padding）。
        store = _fake_ray_object_store(monkeypatch)
        proc = _make_mm_processor(use_3d=use_3d)
        routes = np.arange(6, dtype=np.uint16).reshape(-1, 1, 1)
        data = {
            "prompt_ids": [10, 99, 11],
            "response_ids": [20, 21, 22],
            "input_ids": [10, 99, 11, 20, 21, 22],
            "labels": [-100, -100, -100, 20, 21, 22],
            "logprobs": [0.0, 0.0, 0.0, -0.3, -0.3, -0.3],
            "routed_experts": [ray.put(routes)],
            "response_model_steps": [2, 2, 2],
            "request_ids": ["r"],
            "finish_reason": "stop",
            "image_data": [image_uri()],
        }
        parts = materialize_training_segments(
            RolloutState(message=[]), [data], score=1.0, terminal="Submitted", pack=128, processor=proc
        )
        pixel_ref = parts[0].mm_info["pixel_values"]
        assert isinstance(pixel_ref, ray.ObjectRef)
        model_cfg = SimpleNamespace(n_routed_experts=8, num_hidden_layers=1, num_experts_per_tok=1)
        batch = _make_mm_train_batch(
            [parts[0], parts[0]],
            pack_max_length=12,
            model_cfg=model_cfg,
            use_3d=use_3d,
            pack_loss_keys=["rollout_logprobs"],
        )

        for _ in range(2):
            spec = PackSpec(
                need_visual=True,
                need_routed_experts=True,
                position_layout="mrope_3d" if use_3d else "2d",
                device="cpu",
            )
            resolved = batch.pack((0, 1), spec).seq_ctx
            assert parts[0].mm_info["pixel_values"] is pixel_ref
            if use_3d:
                assert resolved.mm_token_type_ids is None
            else:
                assert resolved.mm_token_type_ids.tolist() == [[0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0]]
            # 像素以 bf16 存入 Ray，SP0 广播后仍是 bf16。
            assert isinstance(store[pixel_ref], torch.Tensor) and store[pixel_ref].dtype == torch.bfloat16
            torch.testing.assert_close(resolved.pixel_values, torch.as_tensor(store[pixel_ref]).repeat(2, 1))
            assert resolved.rollout_routed_experts.shape == (12, 1, 1)
            assert resolved.rollout_routed_experts[:10, 0, 0].tolist() == [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
            if use_3d:
                assert resolved.position_ids.shape == (3, 1, 12)

    def test_three_turn_response_images_materialize_and_resolve_with_routes(self, monkeypatch):
        # 行为：包含后缀图片的多轮轨迹在 TrainBatch 与 PackSpec 物化后保留 prompt 与 response 的多图像素与路由张量。
        _fake_ray_object_store(monkeypatch)
        prompt0 = [10, 99, 11]
        prompt2 = [10, 99, 11, 20, 12, 99, 13, 21, 14]
        trace = {
            "prompt_ids": prompt0,
            "response_ids": [20, 12, 99, 13, 21, 14, 22],
            "input_ids": [*prompt2, 22],
            "labels": [-100] * len(prompt0) + [20, -100, -100, -100, 21, -100, 22],
            "logprobs": [0.0] * len(prompt0) + [-0.25, 0.0, 0.0, 0.0, -0.25, 0.0, -0.25],
            "routed_experts": [ray.put(np.arange(len(prompt2) + 1, dtype=np.uint16).reshape(-1, 1, 1) + 10)],
            "response_model_steps": [1, 2, 2, 2, 2, 3, 3],
            "request_ids": ["r0", "r1", "r2"],
            "finish_reason": "stop",
            "image_data": [image_uri(), image_uri("blue")],
            "image_data_in_response": True,
        }
        states = materialize_training_segments(
            RolloutState(message=[]),
            [trace],
            score=1.0,
            terminal="Submitted",
            pack=128,
            processor=_make_mm_processor(),
        )
        model_cfg = SimpleNamespace(n_routed_experts=32, num_hidden_layers=1, num_experts_per_tok=1)
        batch = _make_mm_train_batch(states, pack_max_length=len(prompt2), model_cfg=model_cfg)
        seq_ctx = next(
            batch.iter_packs(
                [(0,)],
                PackSpec(need_visual=True, need_routed_experts=True, device="cpu"),
            )
        ).seq_ctx
        assert seq_ctx.mm_token_type_ids.tolist() == [[0, 1, 0, 0, 0, 1, 0, 0, 0]]
        assert seq_ctx.pixel_values.shape == (8, 3)
        assert seq_ctx.rollout_routed_experts.ravel().tolist() == list(range(11, 11 + len(prompt2)))

    @pytest.mark.parametrize("use_3d", [False, True])
    def test_critic_worker_collect_values_handles_multimodal_batch_with_object_refs(self, use_3d: bool, monkeypatch):
        # 行为：CriticWorker.collect_values 经 PackSpec 解析多模态像素 ref、保留模态/位置标记并丢弃 rollout_routed_experts 后采集完整 value 行。
        store = _fake_ray_object_store(monkeypatch)
        proc = _make_mm_processor(use_3d=use_3d)
        routes = np.arange(5, dtype=np.uint16).reshape(-1, 1, 1)
        data = {
            "prompt_ids": [10, 99, 11],
            "response_ids": [20, 21],
            "input_ids": [10, 99, 11, 20, 21],
            "labels": [-100, -100, -100, 20, 21],
            "logprobs": [0.0, 0.0, 0.0, -0.3, -0.3],
            "routed_experts": [ray.put(routes)],
            "response_model_steps": [1, 1],
            "request_ids": ["r0"],
            "finish_reason": "stop",
            "image_data": [image_uri()],
        }
        [state] = materialize_training_segments(
            RolloutState(message=[]), [data], score=1.0, terminal="Submitted", pack=128, processor=proc
        )
        pixel_ref = state.mm_info["pixel_values"]
        model_cfg = SimpleNamespace(n_routed_experts=8, num_hidden_layers=1, num_experts_per_tok=1)
        batch = _make_mm_train_batch(
            [state],
            pack_max_length=6,
            model_cfg=model_cfg,
            use_3d=use_3d,
            with_advantages=False,
        )
        critic = _InputValueCritic()
        proto = critic.collect_values(batch, return_values=True)
        assert proto is not None
        assert len(critic.seen_contexts) == 1
        seen_seq = critic.seen_contexts[0]
        assert isinstance(store[pixel_ref], torch.Tensor) and store[pixel_ref].dtype == torch.bfloat16
        torch.testing.assert_close(seen_seq.pixel_values, torch.as_tensor(store[pixel_ref]))
        if use_3d:
            assert seen_seq.mm_token_type_ids is None
            assert seen_seq.position_ids.shape == (3, 1, 6)
        else:
            assert seen_seq.mm_token_type_ids.tolist() == [[0, 1, 0, 0, 0, 0]]
        assert seen_seq.rollout_routed_experts is None
        assert [row.tolist() for row in proto.chunk()] == [[10.0, 99.0, 11.0, 20.0]]
