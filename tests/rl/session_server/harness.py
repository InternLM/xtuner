"""Black-box localhost HTTP harness for ``SessionServer`` and
``RolloutTraceStore``.

Only real production code under test runs here: a real ``SessionServer`` serves
localhost HTTP and a real ``RolloutTraceStore`` implementation (its Ray remote
base class) backs the public store RPC surface. Doubles live strictly at system
boundaries:

* ``FakeBackend`` -- local aiohttp inference backend;
* ``LocalRayStoreProxy`` -- thin ``.remote`` proxy over the real store impl;
* ``FakeRayBoundary`` -- in-memory ``ray.put`` / ``ray.get`` / ``ray.internal.free``;
* ``make_tokenizer_dir`` -- persisted real ``PreTrainedTokenizerFast``.
"""

from __future__ import annotations

import base64
import inspect
import io
import json
import socket
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable

import aiohttp
import numpy as np
import pytest
import ray
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image
from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from tokenizers.pre_tokenizers import ByteLevel

from transformers import PreTrainedTokenizerFast
from xtuner.v1.rl.rollout import session_server as session_server_module
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore


# ---------------------------------------------------------------------------
# Unified deterministic token / symbol constants
# ---------------------------------------------------------------------------

IGN = -100
IMG = 90
USR = 97
OBS = 98
EOS = 99

A1 = [21, 22]
A2 = [23, 24]
A3 = [25]
A4 = [26]

FAKE_BACKEND_RECORD_KEY: web.RequestKey[dict[str, Any]] = web.RequestKey("fake_backend_record", dict)


def make_png_data_uri(color: str = "red") -> str:
    """Return an 8x8 solid-color PNG encoded as a ``data:image/png;base64,...``
    URI."""
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def make_routed_experts(
    total_tokens: int,
    *,
    start_len: int = 0,
    num_layers: int = 2,
    top_k: int = 2,
    seed: int = 1,
) -> list:
    """Generate deterministic R3 rows matching ``rows = max(total_tokens - 1, 0) - start_len``."""
    rows = max(max(total_tokens - 1, 0) - start_len, 0)
    rng = np.random.default_rng(seed)
    routes = rng.integers(0, 8, size=(rows, num_layers, top_k), dtype=np.uint16)
    return routes.tolist()


# ---------------------------------------------------------------------------
# In-memory Ray boundary
# ---------------------------------------------------------------------------


class FakeObjectRef:
    """Value holder standing in for a remote ``ray.ObjectRef``."""

    def __init__(self, value: Any) -> None:
        self.value = value

    def __await__(self):
        async def _done():
            return self.value

        return _done().__await__()

    def __repr__(self) -> str:
        return f"FakeObjectRef({self.value!r})"


class FakeRayBoundary:
    """Replace Ray object-store calls with in-memory equivalents and record
    frees."""

    def __init__(self) -> None:
        self.put_calls: list[FakeObjectRef] = []
        self.free_calls: list[Any] = []
        self._monkeypatch: pytest.MonkeyPatch | None = None

    def _fake_put(self, value: Any) -> FakeObjectRef:
        ref = FakeObjectRef(value)
        self.put_calls.append(ref)
        return ref

    def _fake_get(self, ref: Any) -> Any:
        return self._resolve(ref)

    def _fake_free(self, *args: Any, **kwargs: Any) -> None:
        refs = args[0] if args else kwargs.get("refs")
        self.free_calls.append(refs)
        return None

    def install(self) -> FakeRayBoundary:
        if self._monkeypatch is not None:
            return self
        mp = pytest.MonkeyPatch()
        mp.setattr(ray, "put", self._fake_put)
        mp.setattr(ray, "get", self._fake_get)
        mp.setattr(ray, "ObjectRef", FakeObjectRef)
        if hasattr(ray.internal, "free"):
            mp.setattr(ray.internal, "free", self._fake_free)
        self._monkeypatch = mp
        return self

    def uninstall(self) -> None:
        if self._monkeypatch is not None:
            self._monkeypatch.undo()
            self._monkeypatch = None

    def _resolve(self, ref: Any) -> Any:
        if isinstance(ref, FakeObjectRef):
            return ref.value
        if isinstance(ref, list):
            return [self._resolve(item) for item in ref]
        if isinstance(ref, tuple):
            return tuple(self._resolve(item) for item in ref)
        if isinstance(ref, dict):
            return {key: self._resolve(value) for key, value in ref.items()}
        return ref

    def __enter__(self) -> FakeRayBoundary:
        return self.install()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall()


# ---------------------------------------------------------------------------
# Thin ``.remote`` proxy over a real RolloutTraceStore implementation
# ---------------------------------------------------------------------------


class LocalRayStoreProxy:
    """Expose a real store implementation through Ray-style ``.remote``
    calls."""

    def __init__(self, store_impl: Any) -> None:
        self.impl = store_impl
        self.rpc_log: list[tuple[str, tuple, dict]] = []

    def __getattr__(self, name: str) -> SimpleNamespace:
        if name.startswith("__"):
            raise AttributeError(name)

        def remote(*args: Any, **kwargs: Any) -> Any:
            self.rpc_log.append((name, args, kwargs))
            result = getattr(self.impl, name)(*args, **kwargs)
            if inspect.isawaitable(result):

                async def _await_result() -> Any:
                    return await result

                return _await_result()
            return FakeObjectRef(result)

        return SimpleNamespace(remote=remote)

    def clear_rpc_log(self) -> None:
        self.rpc_log.clear()

    def calls_for(self, session_id: str | None = None) -> list[tuple[str, tuple, dict]]:
        if session_id is None:
            return list(self.rpc_log)
        return [entry for entry in self.rpc_log if entry[1] and entry[1][0] == session_id]


# ---------------------------------------------------------------------------
# Real tokenizer directory + chat templates
# ---------------------------------------------------------------------------

_TEMPLATE_MARKERS = (
    "<|system|>",
    "<|assistant|>",
    "<tool_call>",
    "</tool_call>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "<think>",
    "</think>",
    "<tool_response>",
    "</tool_response>",
)

_RENDER_MACROS = (
    "{%- macro render_content(content) -%}"
    "{%- if content is string -%}{{ content }}"
    "{%- elif content is not none and content is iterable and content is not mapping -%}"
    "{%- for part in content -%}"
    "{%- if part is string -%}{{ part }}"
    "{%- elif part is mapping -%}"
    "{%- if part.get('type') == 'text' -%}{{ part.get('text', '') }}"
    "{%- elif part.get('type') in ['image_url', 'image', 'video_url', 'video'] -%}<|image|>"
    "{%- else -%}{{ part.get('text', '') or (part | tojson) }}"
    "{%- endif -%}"
    "{%- else -%}{{ part }}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- elif content is not none -%}{{ content }}"
    "{%- endif -%}"
    "{%- endmacro -%}"
    "{%- macro render_tool_call(tc) -%}"
    "{%- set fn = tc.get('function', tc) -%}"
    "<tool_call>{{ fn.get('name', '') }}"
    "{%- set args = fn.get('arguments', {}) -%}"
    "{%- if args is mapping -%}"
    "{%- for k, v in args.items() -%}"
    "<arg_key>{{ k }}</arg_key><arg_value>{%- if v is string -%}{{ v }}{%- else -%}{{ v | tojson }}{%- endif -%}</arg_value>"
    "{%- endfor -%}"
    "{%- elif args is not none and args != '' -%}"
    "<arg_key>arguments</arg_key><arg_value>{{ args }}</arg_value>"
    "{%- endif -%}"
    "</tool_call>"
    "{%- endmacro -%}"
)


def _build_full_chat_template(*, sort_tools: bool, inline_system: bool) -> str:
    flags = (
        "{%- set sort_tools = " + ("true" if sort_tools else "false") + " -%}"
        "{%- set inline_system = " + ("true" if inline_system else "false") + " -%}"
    )
    body = (
        "{%- set thinking_enabled = enable_thinking if enable_thinking is defined else true -%}"
        + _RENDER_MACROS
        + "{%- macro render_tool_result(content) -%}"
        "<tool_response>{{ render_content(content) }}</tool_response>"
        "{%- endmacro -%}"
        "{%- if tools -%}<|system|>Tools:{{ tools | tojson }}{%- endif -%}"
        "{%- for message in messages -%}"
        "{%- set role = message.get('role') -%}"
        "{%- if role == 'system' -%}"
        "{%- if inline_system or loop.first -%}<|system|>{{ render_content(message.get('content')) }}{%- endif -%}"
        "{%- elif role == 'user' -%}"
        "<|user|>{{ render_content(message.get('content')) }}"
        "{%- elif role == 'assistant' -%}"
        "<|assistant|>{% if thinking_enabled %}<think>{{ message.get('reasoning_content') or '' }}</think>{% endif %}"
        "{{ render_content(message.get('content')) }}"
        "{% for tc in (message.get('tool_calls') or []) %}{{ render_tool_call(tc) }}{% endfor %}"
        "{%- elif role == 'tool' -%}"
        "{%- if loop.first or messages[loop.index0 - 1].get('role') != 'tool' -%}"
        "{%- set ns = namespace(end=loop.index0) -%}"
        "{%- for bm in messages[loop.index0:] -%}"
        "{%- if bm.get('role') != 'tool' -%}{% break %}{%- endif -%}"
        "{%- set ns.end = ns.end + 1 -%}"
        "{%- endfor -%}"
        "{%- set block = messages[loop.index0:ns.end] -%}"
        "<|observation|>"
        "{%- if sort_tools -%}"
        "{%- set cns = namespace(ids=[], ok=true) -%}"
        "{%- if loop.index0 > 0 and messages[loop.index0 - 1].get('role') == 'assistant' -%}"
        "{%- for tc in messages[loop.index0 - 1].get('tool_calls') or [] -%}"
        "{%- set tc_id = tc.get('id', '') -%}"
        "{%- if not tc_id or tc_id in cns.ids -%}{%- set cns.ok = false -%}{%- else -%}{%- set cns.ids = cns.ids + [tc_id] -%}{%- endif -%}"
        "{%- endfor -%}"
        "{%- else -%}{%- set cns.ok = false -%}{%- endif -%}"
        "{%- if (cns.ids | length) == 0 -%}{%- set cns.ok = false -%}{%- endif -%}"
        "{%- set rns = namespace(ids=[]) -%}"
        "{%- for bm in block -%}"
        "{%- set rid = bm.get('tool_call_id') or bm.get('id') or '' -%}"
        "{%- if not rid or rid in rns.ids or rid not in cns.ids -%}{%- set cns.ok = false -%}{%- endif -%}"
        "{%- set rns.ids = rns.ids + [rid] -%}"
        "{%- endfor -%}"
        "{%- if cns.ok -%}"
        "{%- for cid in cns.ids -%}"
        "{%- for bm in block -%}"
        "{%- if (bm.get('tool_call_id') or bm.get('id')) == cid -%}{{ render_tool_result(bm.get('content')) }}{%- endif -%}"
        "{%- endfor -%}"
        "{%- endfor -%}"
        "{%- else -%}"
        "{%- for bm in block -%}{{ render_tool_result(bm.get('content')) }}{%- endfor -%}"
        "{%- endif -%}"
        "{%- else -%}"
        "{%- for bm in block -%}{{ render_tool_result(bm.get('content')) }}{%- endfor -%}"
        "{%- endif -%}"
        "{%- endif -%}"
        "{%- else -%}"
        "<|{{ role }}|>{{ render_content(message.get('content')) }}"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}<|assistant|>{% if thinking_enabled %}<think>{% endif %}{%- endif -%}"
    )
    return flags + body


def _chat_template_for_style(style: str) -> str:
    if style in {"glm", "no_eos"}:
        return _build_full_chat_template(sort_tools=True, inline_system=True)
    if style in {"qwen_merge_sys", "qwen3_5"}:
        return _build_full_chat_template(sort_tools=False, inline_system=False)
    raise ValueError(f"Unknown tokenizer style: {style!r}")


def make_tokenizer_dir(tmp_path: Path, *, style: str = "glm") -> str:
    """Build and persist a real ``PreTrainedTokenizerFast`` directory."""
    if style not in {"glm", "qwen_merge_sys", "qwen3_5", "no_eos"}:
        raise ValueError(f"Unknown tokenizer style: {style!r}")

    byte_alphabet = ByteLevel.alphabet()
    vocab: dict[str, int] = {"<unk>": 0}
    for token_id in range(1, 80):
        vocab[f"tok{token_id}"] = token_id
    marker_ids = list(range(80, 90)) + list(range(91, 97))
    for marker, token_id in zip(_TEMPLATE_MARKERS, marker_ids):
        vocab[marker] = token_id
    vocab["<|image|>"] = IMG
    vocab["<|user|>"] = USR
    vocab["<|observation|>"] = OBS
    vocab["<|endoftext|>"] = EOS
    if style == "qwen3_5":
        vocab["<|im_start|>"] = 94
        vocab["<|im_end|>"] = 95
    for offset, char in enumerate(byte_alphabet):
        vocab[char] = 100 + offset

    backend = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.decoder = decoders.ByteLevel()
    special_tokens = ["<unk>", "<|image|>", "<|user|>", "<|observation|>", "<|endoftext|>"]
    if style == "qwen3_5":
        special_tokens.extend(["<|im_start|>", "<|im_end|>"])
    backend.add_special_tokens([AddedToken(tok, special=True) for tok in special_tokens])
    backend.add_tokens([AddedToken(marker, special=False) for marker in _TEMPLATE_MARKERS])

    additional_special_tokens = ["<|image|>", "<|user|>", "<|observation|>"]
    if style == "no_eos":
        eos_token = None
        additional_special_tokens.append("<|endoftext|>")
    elif style == "qwen3_5":
        eos_token = "<|im_end|>"
        additional_special_tokens.extend(["<|endoftext|>", "<|im_start|>"])
    else:
        eos_token = "<|endoftext|>"

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="<unk>",
        eos_token=eos_token,
        additional_special_tokens=additional_special_tokens,
        chat_template=_chat_template_for_style(style),
    )

    target = Path(tmp_path) / f"tokenizer_{style}"
    target.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(target))
    generation_config = target / "generation_config.json"
    if style == "no_eos":
        if generation_config.exists():
            generation_config.unlink()
    elif style == "qwen3_5":
        generation_config.write_text(json.dumps({"eos_token_id": [95, EOS, USR, OBS]}), encoding="utf-8")
    else:
        generation_config.write_text(json.dumps({"eos_token_id": [EOS, USR, OBS]}), encoding="utf-8")
    return str(target)


# ---------------------------------------------------------------------------
# Fake aiohttp inference backend
# ---------------------------------------------------------------------------


class FakeBackend:
    """Local aiohttp test server standing in for the inference worker."""

    def __init__(self, responders: Iterable[Any] | None = None) -> None:
        self.requests: list[dict[str, Any]] = []
        self._responders: deque[Any] = deque()
        self._server: TestServer | None = None
        if responders:
            for responder in responders:
                self.enqueue(responder)

    def enqueue(self, responder: Any) -> None:
        self._responders.append(responder)

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("FakeBackend has not been started")
        return f"http://{self._server.host}:{self._server.port}"

    @property
    def url(self) -> str:
        return self.base_url

    async def start(self) -> FakeBackend:
        if self._server is not None:
            return self
        app = web.Application(client_max_size=64 * 1024**2)
        app.router.add_route("*", "/{path:.*}", self._handle)
        self._server = TestServer(app, host="127.0.0.1")
        await self._server.start_server()
        return self

    async def close(self) -> None:
        if self._server is not None:
            await self._server.close()
            self._server = None

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        body_bytes = await request.read()
        try:
            parsed = json.loads(body_bytes) if body_bytes else None
        except (json.JSONDecodeError, UnicodeDecodeError):
            parsed = None
        record = {
            "method": request.method,
            "path": request.path,
            "query": request.query_string,
            "headers": dict(request.headers),
            "body_bytes": body_bytes,
            "json": parsed,
        }
        self.requests.append(record)
        request[FAKE_BACKEND_RECORD_KEY] = record
        if not self._responders:
            return web.json_response({"error": "FakeBackend responder queue is empty"}, status=500)
        responder = self._responders.popleft()
        if callable(responder):
            responder = responder(request)
            if inspect.isawaitable(responder):
                responder = await responder
        response = self._as_response(responder)
        if isinstance(response, web.StreamResponse) and not isinstance(response, web.Response):
            if not response.prepared:
                await response.prepare(request)
                await response.write_eof()
        return response

    @staticmethod
    def _as_response(responder: Any) -> web.StreamResponse:
        if isinstance(responder, web.StreamResponse):
            return responder
        if isinstance(responder, dict):
            return web.json_response(responder)
        if isinstance(responder, str):
            return web.Response(text=responder)
        if isinstance(responder, (bytes, bytearray)):
            return web.Response(body=bytes(responder))
        if isinstance(responder, tuple) and len(responder) == 2 and isinstance(responder[0], int):
            status, payload = responder
            if isinstance(payload, dict):
                return web.json_response(payload, status=status)
            if isinstance(payload, str):
                return web.Response(status=status, text=payload)
            if isinstance(payload, (bytes, bytearray)):
                return web.Response(status=status, body=bytes(payload))
        raise TypeError(f"Unsupported FakeBackend responder: {type(responder)!r}")

    @staticmethod
    def openai_reply(
        content: str = "ok",
        *,
        output_ids: list[int] | None = None,
        logprobs: list[float] | None = None,
        finish_reason: str = "stop",
        tool_calls: list[dict] | None = None,
        reasoning_content: str | None = None,
        routed_experts: Any = None,
        prompt_token_ids: list[int] | None = None,
        req_id: str | None = None,
    ) -> dict:
        if output_ids is None:
            if logprobs is not None:
                output_ids = list(range(21, 21 + len(logprobs)))
            else:
                output_ids = [21] if content else []
        if logprobs is None:
            logprobs = [-0.1] * len(output_ids)
        logprob_pairs = [[lp, tid] for lp, tid in zip(logprobs, output_ids)]

        message: dict[str, Any] = {"role": "assistant", "content": content}
        if tool_calls is not None:
            message["tool_calls"] = tool_calls
        if reasoning_content is not None:
            message["reasoning_content"] = reasoning_content

        choice: dict[str, Any] = {
            "index": 0,
            "message": message,
            "finish_reason": finish_reason,
            "output_ids": list(output_ids),
            "output_token_logprobs": logprob_pairs,
        }
        if routed_experts is not None:
            if hasattr(routed_experts, "tolist"):
                routed_experts = routed_experts.tolist()
            choice["routed_experts"] = routed_experts

        response: dict[str, Any] = {
            "id": req_id or "chatcmpl-fake-backend",
            "object": "chat.completion",
            "created": 0,
            "model": "fake-model",
            "choices": [choice],
        }
        if prompt_token_ids is not None:
            response["prompt_token_ids"] = list(prompt_token_ids)
        return response

    @staticmethod
    def anthropic_reply(
        content_blocks: list[dict] | None = None,
        *,
        text: str = "ok",
        output_ids: list[int] | None = None,
        logprobs: list[float] | None = None,
        stop_reason: str = "end_turn",
        routed_experts: Any = None,
        prompt_token_ids: list[int] | None = None,
        req_id: str | None = None,
    ) -> dict:
        if content_blocks is None:
            content_blocks = [{"type": "text", "text": text}]
        if output_ids is None:
            if logprobs is not None:
                output_ids = list(range(21, 21 + len(logprobs)))
            else:
                output_ids = [21] if (content_blocks or text) else []
        if logprobs is None:
            logprobs = [-0.1] * len(output_ids)
        logprob_pairs = [[lp, tid] for lp, tid in zip(logprobs, output_ids)]

        response: dict[str, Any] = {
            "id": req_id or "msg_fake_backend",
            "type": "message",
            "role": "assistant",
            "model": "fake-model",
            "content": content_blocks,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": len(output_ids)},
            "output_ids": list(output_ids),
            "output_token_logprobs": logprob_pairs,
        }
        if routed_experts is not None:
            if hasattr(routed_experts, "tolist"):
                routed_experts = routed_experts.tolist()
            response["routed_experts"] = routed_experts
        if prompt_token_ids is not None:
            response["prompt_token_ids"] = list(prompt_token_ids)
        return response


# ---------------------------------------------------------------------------
# Acceptance environment
# ---------------------------------------------------------------------------


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class AcceptanceEnv:
    """Bundle of the real server/store plus public HTTP and store helpers."""

    def __init__(
        self,
        *,
        tmp_path: Path,
        tokenizer_dir: str,
        backend: FakeBackend,
        ray_boundary: FakeRayBoundary,
        store: LocalRayStoreProxy,
        server: SessionServer,
        client: aiohttp.ClientSession,
        leased: bool,
        model_step: int,
    ) -> None:
        self.tmp_path = tmp_path
        self.tokenizer_dir = tokenizer_dir
        self.backend = backend
        self.ray = ray_boundary
        self.store = store
        self.server = server
        self.client = client
        self.leased = leased
        self.model_step = model_step
        self.tokenizer = server.tokenizer
        self.url = server.url

    async def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        data: Any = None,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[int, bytes, Any]:
        url = path if path.startswith("http") else self.url + path
        async with self.client.request(
            method,
            url,
            json=json_body,
            data=data,
            headers=headers,
            params=params,
        ) as response:
            body = await response.read()
            return response.status, body, response.headers

    async def post(
        self,
        path: str,
        payload: Any,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[int, Any, Any]:
        status, body_bytes, response_headers = await self.request(
            "POST", path, json_body=payload, headers=headers, params=params
        )
        if not body_bytes:
            return status, body_bytes, response_headers
        try:
            body: Any = json.loads(body_bytes)
        except (json.JSONDecodeError, UnicodeDecodeError):
            body = body_bytes
        return status, body, response_headers

    async def chat(
        self,
        session_id: str,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        path_prefix: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> tuple[int, Any, Any]:
        payload: dict[str, Any] = {"session_id": session_id, "messages": messages}
        if tools is not None:
            payload["tools"] = tools
        if extra:
            payload.update(extra)
        path = f"/sessions/{session_id}/v1/chat/completions" if path_prefix else "/v1/chat/completions"
        return await self.post(path, payload)

    async def anthropic(
        self,
        session_id: str,
        messages: list[dict],
        *,
        system: Any = None,
        tools: list[dict] | None = None,
        path_prefix: bool = False,
        extra: dict[str, Any] | None = None,
    ) -> tuple[int, Any, Any]:
        payload: dict[str, Any] = {
            "model": "fake-model",
            "max_tokens": 128,
            "session_id": session_id,
            "messages": messages,
        }
        if system is not None:
            payload["system"] = system
        if tools is not None:
            payload["tools"] = tools
        if extra:
            payload.update(extra)
        path = f"/sessions/{session_id}/v1/messages" if path_prefix else "/v1/messages"
        return await self.post(path, payload)

    async def finish_session(self, session_id: str, timeout: float = 5.0) -> None:
        gate = self.server.request_gate
        if gate is not None:
            await gate.finish_agent_session(session_id, timeout)
        finalize_session = getattr(self.store.impl, "finalize_session", None)
        if finalize_session is not None:
            result = finalize_session(session_id)
            if inspect.isawaitable(result):
                await result

    def export_session(self, session_id: str, observed_request_ids: Any = None, **kwargs: Any) -> Any:
        return self.store.impl.export_session(session_id, observed_request_ids, **kwargs)

    def export_training_trace(self, session_id: str, *args: Any, **kwargs: Any) -> Any:
        return self.store.impl.export_training_trace(session_id, *args, **kwargs)

    def export_partial_training_trace(self, session_id: str, **kwargs: Any) -> Any:
        return self.store.impl.export_partial_training_trace(session_id, **kwargs)

    def release_sessions(self, session_ids: list[str], *, discard: bool = False) -> Any:
        return self.store.impl.release_sessions(session_ids, discard=discard)

    def get_turn_tokens(self, session_id: str, request_id: str) -> Any:
        return self.store.impl.get_turn_tokens(session_id, request_id)


@asynccontextmanager
async def create_env(
    tmp_path: Path,
    tokenizer_style: str = "glm",
    leased: bool = True,
    model_step: int = 0,
    enable_return_routed_experts: bool = False,
    supports_routed_experts_start_len: bool = False,
    multimodal_trace_image_token_id: int | None = None,
    client_max_size: int | None = None,
    request_timeout: float = 5.0,
    store_kwargs: dict | None = None,
    observation_dir: str | None = None,
    run_id: str | None = None,
    trace_store_matcher: str | None = None,
):
    """Start a real ``SessionServer`` over localhost HTTP and tear it down
    cleanly."""
    tokenizer_dir = make_tokenizer_dir(tmp_path, style=tokenizer_style)
    backend = FakeBackend()
    await backend.start()
    ray_boundary = FakeRayBoundary().install()
    monkeypatch = pytest.MonkeyPatch()
    server: SessionServer | None = None
    client: aiohttp.ClientSession | None = None
    try:
        store_cls = RolloutTraceStore.__ray_metadata__.modified_class
        store: LocalRayStoreProxy | None = None
        if store_kwargs is not None:
            store = LocalRayStoreProxy(store_cls(**store_kwargs))

        def fake_get_store(matcher=None):
            nonlocal store
            if store is None:
                if matcher is not None:
                    store = LocalRayStoreProxy(store_cls(matcher=matcher))
                else:
                    store = LocalRayStoreProxy(store_cls())
            return store

        monkeypatch.setattr(session_server_module, "get_store", fake_get_store)
        port = _find_free_port()
        server_kwargs: dict[str, Any] = {
            "worker_base_url": backend.url,
            "tokenizer_path": tokenizer_dir,
            "host": "127.0.0.1",
            "port": port,
            "request_timeout": request_timeout,
            "enable_return_routed_experts": enable_return_routed_experts,
            "supports_routed_experts_start_len": supports_routed_experts_start_len,
            "multimodal_trace_image_token_id": multimodal_trace_image_token_id,
        }
        if client_max_size is not None:
            server_kwargs["client_max_size"] = client_max_size
        if observation_dir is not None:
            server_kwargs["observation_dir"] = observation_dir
        if run_id is not None:
            server_kwargs["run_id"] = run_id
        if trace_store_matcher is not None:
            server_kwargs["trace_store_matcher"] = trace_store_matcher
        if leased:
            server_kwargs["cross_weight_update_rollout"] = CrossWeightUpdateRolloutConfig(
                wait_timeout=30.0,
                freeze_timeout=10.0,
                drain_timeout=10.0,
            )
        server = SessionServer(**server_kwargs)
        if store is None:
            store = LocalRayStoreProxy(store_cls())
        await server.start()
        if leased:
            assert server.request_gate is not None
            await server.request_gate.seal(1)
            await server.request_gate.install_version(1, model_step)
            await server.request_gate.reopen(1)
        client = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=10))
        env = AcceptanceEnv(
            tmp_path=tmp_path,
            tokenizer_dir=tokenizer_dir,
            backend=backend,
            ray_boundary=ray_boundary,
            store=store,
            server=server,
            client=client,
            leased=leased,
            model_step=model_step,
        )
        yield env
    finally:
        if client is not None:
            await client.close()
        if server is not None:
            await server.stop()
        await backend.close()
        monkeypatch.undo()
        ray_boundary.uninstall()
