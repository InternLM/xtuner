"""SessionServer 原生多模态透传、协议辅助函数与 RolloutTraceStore 前缀去重测试。

覆盖的行为（一级为 TestClass，二级为 test 函数）：

- TestMultimodalProtocolHelpers —— 多模态轨迹消息提取、脱敏哈希与图片 token 区间对齐：
  - test_collect_image_data_extracts_embedded_uris_and_rejects_external_or_video
  - test_image_trace_metadata_hashes_options_and_validates_objects
  - test_image_token_spans_aligns_multiple_images_and_rejects_mismatch
- TestNativeMultimodalHTTPTrace —— SessionServer 原生多模态 HTTP 透传、错误边界与跨 actor 复用：
  - test_openai_and_anthropic_http_snapshots_preserve_tokens_and_observability
  - test_multimodal_http_rejects_bad_requests_with_400_and_fails_closed_on_500
  - test_multimodal_prefix_http_shares_named_store_and_preserves_rollback
- TestRolloutTraceStoreMultimodalPrefix —— RolloutTraceStore 多模态前缀匹配、原子提交与导出语义：
  - test_three_turns_export_with_route_and_image_deltas
  - test_partial_lcp_branches_at_last_complete_response
  - test_same_prompt_retry_keeps_both_responses_and_rejects_duplicate_request
  - test_commit_response_without_prompt_delta
  - test_identical_sampled_retries_do_not_guess_ancestor_provenance
  - test_same_tokens_with_changed_image_placement_do_not_reuse
  - test_prefix_is_session_local
  - test_commit_multimodal_turn_validates_invariants
  - test_request_id_collision_preserves_existing_text_trace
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

import numpy as np
import pytest
import ray
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer
from PIL import Image
from test_session_finish_integration import cpu_ray_and_tokenizer, get_store  # noqa: F401

from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.multimodal import collect_image_data, image_token_spans, image_trace_metadata
from xtuner.v1.rl.rollout.session_server import FMT_ANTHROPIC, FMT_OPENAI, SessionServer, SessionServerActor
from xtuner.v1.rl.rollout.trace_store import TokenizedSegment
from xtuner.v1.rl.trace import get_trace_env_vars


def image_uri(color: str = "red") -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_openai_request(images: list[str], *, session_id: str = "s") -> dict:
    return {
        "session_id": session_id,
        "model": "test",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "read"},
                    *[{"type": "image_url", "image_url": {"url": image}} for image in images],
                ],
            }
        ],
    }


def make_anthropic_request(images: list[str], *, session_id: str = "s") -> dict:
    return {
        "session_id": session_id,
        "model": "test",
        "max_tokens": 10,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": "image/png",
                            "data": image.split(",", 1)[1],
                        },
                    }
                    for image in images
                ],
            }
        ],
    }


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@asynccontextmanager
async def concurrent_session_actors(specs: list[dict], tokenizer_path: str):
    """Launch and tear down multiple SessionServerActors concurrently."""
    trace_env = get_trace_env_vars()
    runtime_env = {"env_vars": trace_env} if trace_env else None
    actors = []
    for spec in specs:
        actor = ray.remote(num_cpus=0, num_gpus=0, max_restarts=0, runtime_env=runtime_env)(
            SessionServerActor
        ).remote(
            spec["backend_url"],
            tokenizer_path,
            "127.0.0.1",
            _free_port(),
            spec.get("request_timeout", 2),
            cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(wait_timeout=2),
            **spec.get("options", {}),
        )
        actors.append((actor, spec.get("model_step", 0)))

    urls = await asyncio.gather(*(actor.start.remote() for actor, _ in actors))
    await asyncio.gather(*(actor.seal_requests.remote(1) for actor, _ in actors))
    await asyncio.gather(*(actor.install_request_version.remote(1, step) for actor, step in actors))
    await asyncio.gather(*(actor.reopen_requests.remote(1) for actor, _ in actors))
    try:
        yield [(actor, url) for (actor, _), url in zip(actors, urls)]
    finally:
        await asyncio.gather(*(actor.stop.remote() for actor, _ in actors), return_exceptions=True)
        for actor, _ in actors:
            ray.kill(actor, no_restart=True)


class TestMultimodalProtocolHelpers:
    """原生多模态轨迹协议辅助函数与校验行为（public: collect_image_data / image_trace_metadata / image_token_spans）。"""

    def test_collect_image_data_extracts_embedded_uris_and_rejects_external_or_video(self):
        # 行为：collect_image_data 提取多轮与 tool 消息中的 data:image/ URI，并拒绝外链、video 及非法块结构。
        red, blue = image_uri("red"), image_uri("blue")
        messages = [
            *make_openai_request([red])["messages"],
            {"role": "assistant", "content": "checking tool"},
            {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": blue}}]},
        ]
        assert collect_image_data(messages) == [red, blue]

        for bad_messages in (
            ["not-a-dict"],
            [{"role": "user", "content": ["not-a-block"]}],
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
        low = [{"role": "user", "content": [{"type": "text", "text": "read"}, {"type": "image_url", "image_url": {"url": red, "detail": "low"}}]}]
        high = [{"role": "user", "content": [{"type": "text", "text": "read"}, {"type": "image_url", "image_url": {"url": red, "detail": "high"}}]}]

        transcript_low, keys_low = image_trace_metadata(low)
        transcript_high, keys_high = image_trace_metadata(high)
        assert len(keys_low) == 1 and len(keys_high) == 1
        assert keys_low != keys_high
        assert transcript_low[0]["content"][0] == {"type": "text", "text": "read"}
        assert transcript_low[0]["content"][1]["image_url"]["detail"] == "low"
        assert transcript_low[0]["content"][1]["image_url"]["url"] == f"sha256:{keys_low[0]}"

        for bad_messages in (
            ["not-a-dict"],
            [{"role": "user", "content": ["not-a-block"]}],
            [{"role": "user", "content": [{"type": "image_url", "image_url": "not-a-dict"}]}],
        ):
            with pytest.raises(ValueError):
                image_trace_metadata(bad_messages)

    def test_image_token_spans_aligns_multiple_images_and_rejects_mismatch(self):
        # 行为：image_token_spans 识别多图占位区间并在区间数与图片数不匹配时抛错。
        assert image_token_spans([10, 99, 99, 11, 99, 12], 99, 2) == [(1, 3), (4, 5)]
        assert image_token_spans([99, 99, 11, 99], 99, 2) == [(0, 2), (3, 4)]
        with pytest.raises(ValueError, match="image token spans"):
            image_token_spans([10, 99, 99, 11], 99, 2)


@pytest.fixture(scope="class")
def non_prefix_http_actor(cpu_ray_and_tokenizer, tmp_path_factory):  # noqa: F811
    """Share one non-prefix SessionServerActor and mutable upstream handler across HTTP tests."""
    handler_box: list = [lambda _path, _body: (200, {})]

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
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
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    obs_dir = tmp_path_factory.mktemp("mm-obs")
    backend_url = f"http://127.0.0.1:{server.server_port}"
    trace_env = get_trace_env_vars()
    runtime_env = {"env_vars": trace_env} if trace_env else None
    actor = ray.remote(num_cpus=0, num_gpus=0, max_restarts=0, runtime_env=runtime_env)(
        SessionServerActor
    ).remote(
        backend_url,
        cpu_ray_and_tokenizer,
        "127.0.0.1",
        _free_port(),
        2,
        enable_return_routed_experts=True,
        supports_routed_experts_start_len=True,
        cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(wait_timeout=2),
        observation_dir=str(obs_dir),
        run_id="mm-http-test",
    )
    url = ray.get(actor.start.remote())
    ray.get(actor.seal_requests.remote(1))
    ray.get(actor.install_request_version.remote(1, 7))
    ray.get(actor.reopen_requests.remote(1))
    try:
        yield actor, url, backend_url, obs_dir, handler_box
    finally:
        try:
            ray.get(actor.stop.remote())
        finally:
            ray.kill(actor, no_restart=True)
            server.shutdown()
            server.server_close()


class TestNativeMultimodalHTTPTrace:
    """SessionServer 原生多模态 HTTP 透传、错误边界与跨 actor 复用行为。"""

    def test_openai_and_anthropic_http_snapshots_preserve_tokens_and_observability(self, non_prefix_http_actor):
        # 行为：OpenAI 与 Anthropic 多模态 HTTP 请求共享同一 SessionServerActor 按 sid 透传与剥离注入字段，非前缀路径原子落盘且记录 input_tokens。
        actor, url, _backend_url, obs_dir, handler_box = non_prefix_http_actor

        async def scenario():
            image_history = [[image_uri()], [image_uri(), image_uri("blue")], [image_uri()]]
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
                prompt = [10, *[token for _ in image_history[index] for token in (99, 11)]]
                output = [20 + index]
                routes = [[[row + 1]] for row in range(len(prompt))]
                fields = {
                    "output_ids": output,
                    "output_token_logprobs": [[-0.25, output[0]]],
                    "routed_experts": routes,
                }
                if fmt == FMT_OPENAI:
                    payload = {
                        "choices": [
                            {
                                **fields,
                                "finish_reason": "stop",
                                "message": {"role": "assistant", "content": "rendered differently"},
                            }
                        ]
                    }
                else:
                    payload = {
                        **fields,
                        "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": "rendered differently"}],
                    }
                return 200, {"id": "external-id", "prompt_token_ids": prompt, **payload}

            handler_box[0] = handle_post
            step = 7
            async with ClientSession(trust_env=False) as client:
                store = get_store()
                for fmt, path in ((FMT_OPENAI, "/v1/chat/completions"), (FMT_ANTHROPIC, "/v1/messages")):
                    sid = f"native-{fmt}"
                    request_ids = []
                    for images in image_history:
                        req = (
                            make_openai_request(images, session_id=sid)
                            if fmt == FMT_OPENAI
                            else make_anthropic_request(images, session_id=sid)
                        )
                        req.update(input_ids=[7], routed_experts_start_len=100, image_data=["client-stale"])
                        sent_by_fmt[fmt].append(req["messages"])
                        async with client.post(url + path, json=req) as response:
                            assert response.status == 200, await response.text()
                            reply = await response.json()
                        assert "prompt_token_ids" not in reply
                        request_ids.append(reply["id"])

                    await actor.finish_agent_session.remote(sid, 2)
                    exported, stats = await store.export_session.remote(
                        sid, request_ids, require_routed_experts=True, return_stats=True
                    )
                    assert await store.release_sessions.remote([sid]) == [sid]
                    assert stats["supervised_tokens"] == len(image_history)
                    by_id = {part["request_ids"][0]: part for part in exported}
                    for i, (rid, images) in enumerate(zip(request_ids, image_history)):
                        part = by_id[rid]
                        assert part["image_data"] == images
                        assert part["prompt_ids"] == [10, *[token for _ in images for token in (99, 11)]]
                        assert part["input_ids"] == part["prompt_ids"] + [20 + i]
                        assert part["labels"] == [-100] * len(part["prompt_ids"]) + [20 + i]
                        assert part["logprobs"] == [0.0] * len(part["prompt_ids"]) + [-0.25]
                        assert part["response_model_steps"] == [step]
                        routes = np.concatenate([await ref for ref in part["routed_experts"]])
                        np.testing.assert_array_equal(routes[:, 0, 0], np.arange(len(part["input_ids"])))

                # 验证可观测性指标回填了后端返回的 prompt_token_ids 长度（input_tokens 非空）。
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
                assert len(request_events) == 2 * len(image_history)
                expected_lengths = [1 + 2 * len(imgs) for imgs in image_history]
                assert sorted(ev["data"]["input_tokens"] for ev in request_events) == sorted(expected_lengths * 2)

        asyncio.run(scenario())

    def test_multimodal_http_rejects_bad_requests_with_400_and_fails_closed_on_500(
        self, cpu_ray_and_tokenizer, non_prefix_http_actor  # noqa: F811
    ):
        # 行为：SessionServer 对非法多模态请求返回 HTTP 400（不透传上游），对缺失必需字段的后端响应返回 HTTP 500 且不污染 trace store。
        with pytest.raises(ValueError, match="request leases"):
            SessionServer("http://127.0.0.1:1", cpu_ray_and_tokenizer, multimodal_trace_image_token_id=99)
        for bad_token_id in (-1, True):
            with pytest.raises(ValueError, match="image_token_id"):
                SessionServer(
                    "http://127.0.0.1:1",
                    cpu_ray_and_tokenizer,
                    cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(wait_timeout=1),
                    multimodal_trace_image_token_id=bad_token_id,
                )

        _actor, url, backend_url, _obs_dir, handler_box = non_prefix_http_actor

        async def scenario():
            upstream_calls = []
            next_backend_payload: dict = {}

            def handle_post(_path: str, body: dict) -> tuple[int, dict]:
                upstream_calls.append(body)
                return 200, dict(next_backend_payload)

            handler_box[0] = handle_post

            async with ClientSession(trust_env=False) as client:
                # 1. 无 request_gate 的 SessionServer 也应对 multimodal stream=True 返回 HTTP 400。
                nongate_server = SessionServer(
                    backend_url,
                    cpu_ray_and_tokenizer,
                    host="127.0.0.1",
                    port=_free_port(),
                )
                await nongate_server.start()
                try:
                    stream_req = {**make_openai_request([image_uri()], session_id="bad-stream"), "stream": True}
                    async with client.post(nongate_server.url + "/v1/chat/completions", json=stream_req) as resp:
                        assert resp.status == 400
                finally:
                    await nongate_server.stop()

                # 2. 经由带租约的 SessionServerActor，客户端校验错误均映射为 HTTP 400，且不触达后端。
                bad_requests = [
                    ("/v1/chat/completions", {**make_openai_request([image_uri()], session_id="bad-1"), "stream": True}),
                    (
                        "/v1/chat/completions",
                        {**make_openai_request([image_uri()], session_id="bad-2"), "mm_processor_kwargs": {"max_pixels": 64}},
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
                    (
                        "/v1/messages",
                        {
                            "session_id": "bad-6",
                            "model": "test",
                            "max_tokens": 10,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "image",
                                            "source": {"type": "base64", "media_type": "image/png", "data": ""},
                                        }
                                    ],
                                }
                            ],
                        },
                    ),
                ]
                for path, payload in bad_requests:
                    async with client.post(url + path, json=payload) as resp:
                        assert resp.status == 400, f"expected 400 for {payload['session_id']}, got {resp.status}"
                assert upstream_calls == []

                # 3. 后端响应缺失 prompt_token_ids / output_ids / routed_experts 时 fail-closed 返回 500，且不留脏 trace。
                bad_responses = [
                    (
                        "missing-prompt",
                        {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "output_ids": [2], "output_token_logprobs": [[-0.1, 2]], "routed_experts": [[[1]], [[2]]]}]},
                    ),
                    (
                        "missing-output",
                        {"prompt_token_ids": [10, 99], "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]},
                    ),
                    (
                        "missing-routes",
                        {"prompt_token_ids": [10, 99], "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop", "output_ids": [2], "output_token_logprobs": [[-0.1, 2]]}]},
                    ),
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

        asyncio.run(scenario())

    def test_multimodal_prefix_http_shares_named_store_and_preserves_rollback(
        self, cpu_ray_and_tokenizer  # noqa: F811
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
                if body.get("model") == "bad-placeholder":
                    return web.json_response(
                        {
                            "id": "backend-bad",
                            "prompt_token_ids": first_prompt,
                            "choices": [
                                {
                                    "message": {"role": "assistant", "content": "bad"},
                                    "finish_reason": "stop",
                                    "output_ids": [99],
                                    "output_token_logprobs": [[-0.25, 99]],
                                }
                            ],
                        }
                    )
                token = 19 + len(calls)
                return web.json_response(
                    {
                        "id": "backend-id",
                        "prompt_token_ids": next(prompts),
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
                            "model_step": 7,
                            "options": {"multimodal_trace_image_token_id": 99},
                        },
                        {
                            "backend_url": str(upstream.make_url("/")),
                            "model_step": 8,
                            "options": {"multimodal_trace_image_token_id": 99},
                        },
                    ],
                    cpu_ray_and_tokenizer,
                ) as [(first_actor, first_url), (second_actor, second_url)],
                ClientSession(trust_env=False) as client,
            ):
                async with client.post(first_url + path, json=req) as resp:
                    assert resp.status == 200, await resp.text()
                    first = await resp.json()
                req["messages"].extend([first["choices"][0]["message"], make_openai_request([blue])["messages"][0]])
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
    spans = image_token_spans(prompt, image_token_id, len(images))
    transcript, image_keys = image_trace_metadata([*messages, assistant_msg])
    expert_layout = (routes.shape[1], routes.shape[2], routes.dtype.str) if routes is not None else None
    prefix, matched_len, matched_images = ray.get(
        store.find_multimodal_prefix.remote(session_id, prompt, spans, image_keys, expert_layout)
    )
    prompt_seg = None
    if matched_len < len(prompt):
        prompt_seg = TokenizedSegment(
            text="",
            token_ids=prompt[matched_len:],
            image_data=images[matched_images:],
            image_keys=image_keys[matched_images:],
            expert_key=ray.put(routes[matched_len : len(prompt)]) if routes is not None else None,
            expert_layout=expert_layout,
            request_id=rid,
            model_step=step,
            routed_experts_shared=True,
        )
    response_seg = TokenizedSegment(
        text="",
        token_ids=output,
        labels=output,
        logprobs=[-0.25] * len(output),
        tool_call_count=0,
        messages=transcript,
        finish_reason="stop",
        request_id=rid,
        model_step=step,
        expert_key=ray.put(routes[len(prompt) :]) if routes is not None else None,
        expert_layout=expert_layout,
        image_keys=[],
        routed_experts_shared=True,
    )
    ray.get(store.commit_multimodal_turn.remote(session_id, prefix, prompt_seg, response_seg))
    return assistant_msg


class TestRolloutTraceStoreMultimodalPrefix:
    """RolloutTraceStore 多模态前缀匹配、原子提交、分叉去重与导出语义。"""

    def test_three_turns_export_with_route_and_image_deltas(self, trace_store):
        # 行为：三轮多模态增量写入仅存增量路由与增量图片，导出拼接完整序列、标志与共享 refs。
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

        route_refs = trace["routed_experts"]
        assert [part.ravel().tolist() for part in ray.get(route_refs)] == [
            [100, 101, 102],
            [103],
            [204, 205, 206],
            [207],
            [308],
            [309],
        ]
        partial = ray.get(trace_store.export_partial_training_trace.remote("s"))
        assert partial["input_ids"] == trace["input_ids"]
        assert ray.get(trace_store.release_sessions.remote(["s"])) == ["s"]
        assert ray.get(trace_store.export_partial_training_trace.remote("s"))["input_ids"] == []
        assert ray.get(route_refs[-1]).item() == 309

    def test_partial_lcp_branches_at_last_complete_response(self, trace_store):
        # 行为：部分重叠前缀只在最后一个已提交完整回复处分叉，并将共享祖先监督标签置为 -100。
        messages = make_openai_request([image_uri()])["messages"]
        initial = [10, 99, 11]
        shared = [*initial, 20]
        _commit_store_turn(trace_store, "r0", initial, [20], messages)
        _commit_store_turn(trace_store, "r1", [*shared, 12], [21, 22], messages)
        _commit_store_turn(trace_store, "r2", [*shared, 12, 21, 23], [24], messages)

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
        with pytest.raises(ValueError, match="Conflicting trace write"):
            _commit_store_turn(trace_store, "r0", [*prompt, 21, 12], [22], messages, step=3)
        traces = ray.get(trace_store.export_session.remote("s", ["r0", "r1"]))
        assert [trace["request_ids"] for trace in traces] == [["r0"], ["r1"]]
        assert [trace["input_ids"] for trace in traces] == [[*prompt, 20], [*prompt, 21]]
        assert ray.get(trace_store.export_partial_training_trace.remote("s"))["input_ids"] == [*prompt, 21]

    def test_commit_response_without_prompt_delta(self, trace_store):
        # 行为：无新增 prompt token 增量时支持 prompt=None 直接衔接上一轮回复。
        messages = make_openai_request([image_uri()])["messages"]
        prompt = [10, 99, 11]
        _commit_store_turn(trace_store, "r0", prompt, [20], messages)
        _commit_store_turn(trace_store, "r1", [*prompt, 20], [21], messages)
        [trace] = ray.get(trace_store.export_session.remote("s", ["r0", "r1"]))
        assert trace["request_ids"] == ["r0", "r1"]
        assert trace["labels"] == [-100, -100, -100, 20, 21]

    def test_identical_sampled_retries_do_not_guess_ancestor_provenance(self, trace_store):
        # 行为：同长度且相同输出 token 的重复采样产生歧义时，后续轮不猜测祖先来源。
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

    def test_commit_multimodal_turn_validates_invariants(self, trace_store):
        # 行为：commit_multimodal_turn 校验 prompt 溯源与根节点全 -100 标签，失败时不落盘脏会话。
        bad_prompt_cases = [
            TokenizedSegment(text="", token_ids=[10, 11], image_keys=[], request_id="other", model_step=1),
            TokenizedSegment(text="", token_ids=[10, 11], image_keys=None, request_id="r0", model_step=1),
            TokenizedSegment(text="", token_ids=[10, 11], labels=[-100, 11], image_keys=[], request_id="r0", model_step=1),
        ]
        for bad_prompt in bad_prompt_cases:
            response = TokenizedSegment(
                text="",
                token_ids=[20],
                labels=[20],
                messages=[{"role": "user", "content": "hi"}],
                finish_reason="stop",
                request_id="r0",
                model_step=1,
                image_keys=[],
            )
            with pytest.raises(ValueError, match="Multimodal trace"):
                ray.get(trace_store.commit_multimodal_turn.remote("s-inv", "", bad_prompt, response))
        assert "s-inv" not in ray.get(trace_store.list_sessions.remote())

    def test_request_id_collision_preserves_existing_text_trace(self, trace_store):
        # 行为：同会话已有纯文本轨迹时，冲突的 request_id 写入被拒绝且原纯文本轨迹保持完整。
        prompt_key = "<user>hi<assistant>"
        full_key = prompt_key + "ok"
        ray.get(
            trace_store.insert.remote(
                "s",
                prompt_key,
                TokenizedSegment(text=prompt_key, token_ids=[10, 11], request_id="r0", model_step=1),
            )
        )
        ray.get(
            trace_store.insert.remote(
                "s",
                full_key,
                TokenizedSegment(
                    text="ok",
                    token_ids=[20],
                    labels=[20],
                    messages=[{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}],
                    finish_reason="stop",
                    request_id="r0",
                    model_step=1,
                ),
            )
        )
        with pytest.raises(ValueError, match="Conflicting trace write"):
            _commit_store_turn(trace_store, "r0", [10, 99, 11], [20], make_openai_request([image_uri()])["messages"])
        [exported] = ray.get(trace_store.export_session.remote("s", ["r0"]))
        assert exported["input_ids"] == [10, 11, 20]
