"""SessionServer 原生多模态透传与协议辅助函数测试。

覆盖的行为（一级为 TestClass，二级为 test 函数）：

- TestMultimodalProtocolHelpers —— 多模态轨迹消息提取、脱敏哈希与图片 token 区间对齐：
  - test_collect_image_data_extracts_embedded_uris_and_rejects_external_or_video
  - test_image_trace_metadata_hashes_options_and_validates_objects
  - test_image_token_spans_aligns_multiple_images_and_rejects_mismatch
- TestNativeMultimodalHTTPTrace —— SessionServer 原生多模态 HTTP 透传、错误边界与快照落盘：
  - test_openai_and_anthropic_http_snapshots_preserve_tokens_and_observability
  - test_multimodal_http_rejects_bad_requests_with_400_and_fails_closed_on_500
"""

import asyncio
import base64
import io
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import ray
from aiohttp import ClientSession
from PIL import Image
from test_session_finish_integration import cpu_ray_and_tokenizer, get_store  # noqa: F401

from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.multimodal import collect_image_data, image_token_spans, image_trace_metadata
from xtuner.v1.rl.rollout.session_server import FMT_ANTHROPIC, FMT_OPENAI, SessionServer, SessionServerActor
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
                    (
                        "/v1/messages",
                        {
                            "session_id": "bad-7",
                            "model": "test",
                            "max_tokens": 10,
                            "messages": [
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "image",
                                            "source": {"type": "url", "url": "https://example.com/a.png"},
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
