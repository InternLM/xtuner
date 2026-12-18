import asyncio
import json
import re
import time
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import cached_property, partial
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List, Literal, Optional

import numpy as np
import ray
from aiohttp import (
    ClientConnectionResetError,
    ClientConnectorError,
    ClientSession,
    ClientTimeout,
    ConnectionTimeoutError,
    TraceConfig,
    web,
)
from jinja2 import TemplateError

from transformers import AutoTokenizer
from xtuner.v1.data_proto.messages.glm53_chat import sort_tool_messages
from xtuner.v1.rl.observability import Observation, observe_phase, otel
from xtuner.v1.rl.observability.model import ModelRequest, current_model_request
from xtuner.v1.rl.trace import close_trace, current_trace_runtime
from xtuner.v1.utils import get_logger

from .chat_template import canonicalize_messages_for_chat_template
from .cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from .multimodal import (
    collapse_image_token_spans,
    collect_image_data,
    image_token_spans,
    image_trace_metadata,
)
from .request_gate import (
    FORWARD_TIMEOUT,
    PendingBackendError,
    RequestGate,
    RequestLease,
    SessionRetiredError,
    SettlementReceipt,
)
from .session_routing import (
    DEFAULT_SESSION_HTTP_MAX_BODY_BYTES,
    bind_session_id,
    split_session_path,
    validate_client_max_size,
)
from .trace_selection import _trace_message_key
from .trace_store import (
    _MULTIMODAL_PREFIX,
    TextPrefix,
    TokenizedSegment,
    _matches_multimodal_prefix_contract,
    get_store,
    slice_delta_after_prefix,
    unpack_token_ids,
)
from .utils import routed_expert_row_count


FMT_OPENAI = "openai"
FMT_ANTHROPIC = "anthropic"

# Fields the SessionServer consumes locally and never forwards upstream.
_SESSION_SERVER_ONLY_KEYS = {"session_id", "_xt_request_id", "_xt_model_step"}


def _normalize_path(req_path: str) -> str:
    """Return a leading-slash path without a query string."""
    return "/" + req_path.split("?", 1)[0].lstrip("/")


def _is_generation_endpoint(method: str, req_path: str) -> bool:
    """Whether this request uses the SessionServer generation hooks."""
    path = _normalize_path(req_path)
    return method.upper() == "POST" and (path.endswith("/v1/messages") or path.endswith("/v1/chat/completions"))


def _detect_format(req_path: str) -> str:
    path = _normalize_path(req_path)
    if path.endswith("/messages") or "/v1/messages" in path:
        return FMT_ANTHROPIC
    return FMT_OPENAI


def _is_error_payload(payload: dict) -> bool:
    return payload.get("error") is not None or payload.get("type") == "error" or payload.get("object") == "error"


_CONTEXT_LENGTH_REJECTION_RE = re.compile(
    r"Input length \(([0-9]{1,20})\) must be smaller than the model context length \(([0-9]{1,20})\)\."
)
_PREPROCESS_FAILED_400_RE = re.compile(r"Request preprocessing failed(?:\.|: [^\r\n]+)")
_PRE_GENERATION_MEDIA_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"absolute aspect ratio must be smaller than\s+[0-9]+(?:,\s*got\s+(?:[0-9.eE+-]+|inf))?\.?",
        r"height:\s*[0-9]+\s+(?:and|or)\s+width:\s*[0-9]+\s+must be larger than factor:\s*[0-9]+\.?",
        r"max_pixels=[0-9]+\s+is too small[^\r\n]*",
        r"cannot identify image file(?:\s+[^\r\n]+)?",
        r"image file is truncated(?:\s*\([0-9]+\s+bytes not processed\))?\.?",
        r"(?:image|video) placeholder count\b[^\r\n]*does not match[^\r\n]*",
    )
)
# Unpatched LMDeploy HTTP 500s require an exact known exception type prefix and a single-line diagnostic;
# generic 500s (e.g. OOM, "Internal Server Error", custom engine errors, multi-line tracebacks) stay unsafe.
_PREPROCESS_EXCEPTION_RE = re.compile(r"(?:ValueError|(?:PIL\.)?UnidentifiedImageError|OSError):\s*([^\r\n]+)")
_GENERATION_EVIDENCE_KEYS = (
    "choices",
    "stop_reason",
    "content",
    "output_ids",
    "output_token_logprobs",
    "routed_experts",
    "finish_reason",
)


def _is_multimodal_request(req_body: dict | None, fmt: str) -> bool:
    """Whether the original request payload carries multimodal content
    blocks."""
    if not isinstance(req_body, dict):
        return False
    messages = req_body.get("messages")
    if not isinstance(messages, list):
        return False
    if fmt == FMT_ANTHROPIC:
        return _count_anthropic_image_blocks(messages) > 0
    return any(
        isinstance(block, dict) and block.get("type") in {"image_url", "image", "video", "video_url"}
        for msg in messages
        if isinstance(msg, dict) and isinstance(msg.get("content"), list)
        for block in msg["content"]
    )


def _is_lmdeploy_pre_generation_rejection(
    status: int,
    body: bytes,
    fmt: str = FMT_OPENAI,
    *,
    is_multimodal: bool = False,
) -> bool:
    """Recognize LMDeploy errors proven to happen before engine generation
    starts.

    Covers HTTP 400 context-length rejections for all requests, and HTTP 400 / unpatched HTTP 500 image/media processor
    failures for multimodal requests only; unknown errors, multi-line diagnostics, and responses carrying generation
    fields remain fail-closed.
    """
    if status not in (HTTPStatus.BAD_REQUEST, HTTPStatus.INTERNAL_SERVER_ERROR):
        return False
    is_500 = status == HTTPStatus.INTERNAL_SERVER_ERROR
    if is_500 and not is_multimodal:
        return False
    try:
        payload = json.loads(body)
    except (ValueError, UnicodeDecodeError):
        message = body.decode("utf-8", errors="replace").strip() if is_500 else None
    else:
        if not isinstance(payload, dict) or any(key in payload for key in _GENERATION_EVIDENCE_KEYS):
            return False
        if fmt == FMT_ANTHROPIC:
            expected_type = "api_error" if is_500 else "invalid_request_error"
            error = payload.get("error")
            if payload.get("type") != "error" or not isinstance(error, dict) or error.get("type") != expected_type:
                return False
            message = error.get("message")
        else:
            expected_type = "server_error" if is_500 else "invalid_request_error"
            if any(payload.get(k) != v for k, v in (("object", "error"), ("type", expected_type), ("code", status))):
                return False
            message = payload.get("message")
    if not isinstance(message, str) or not message or "\n" in message or "\r" in message:
        return False
    if is_500:
        exc_match = _PREPROCESS_EXCEPTION_RE.fullmatch(message)
        return exc_match is not None and any(
            pattern.fullmatch(exc_match[1]) for pattern in _PRE_GENERATION_MEDIA_PATTERNS
        )
    if (match := _CONTEXT_LENGTH_REJECTION_RE.fullmatch(message)) is not None:
        return int(match[1]) >= int(match[2]) > 0
    if not is_multimodal:
        return False
    return _PREPROCESS_FAILED_400_RE.fullmatch(message) is not None or any(
        pattern.fullmatch(message) for pattern in _PRE_GENERATION_MEDIA_PATTERNS
    )


COMPLETE_TURN_FINISH_REASONS = {"stop", "length", "tool_calls"}
ANTHROPIC_COMPLETE_TURN_STOP_REASONS = {"end_turn", "max_tokens", "stop_sequence", "tool_use", "pause_turn"}


def _is_complete_turn(response: dict | None, fmt: str = FMT_OPENAI) -> bool:
    """Whether a parsed non-stream generation response is one successful
    complete turn."""
    if response is None:
        return False
    if fmt == FMT_ANTHROPIC:
        return (
            response.get("type") == "message" and response.get("stop_reason") in ANTHROPIC_COMPLETE_TURN_STOP_REASONS
        )
    choices = response.get("choices")
    if not choices:
        return False
    return all(choice.get("finish_reason") in COMPLETE_TURN_FINISH_REASONS for choice in choices)


def _extract_turn_finish_reason(response: dict | None, fmt: str) -> Literal["stop", "length"] | None:
    """Normalize successful protocol terminals without changing backend
    settlement rules."""
    if response is None or _is_error_payload(response):
        return None
    if fmt == FMT_ANTHROPIC:
        reason = response.get("stop_reason")
        if reason in {"end_turn", "tool_use", "stop_sequence", "max_tokens"}:
            return "length" if reason == "max_tokens" else "stop"
        return None
    if not _is_complete_turn(response):
        return None
    return "length" if any(choice["finish_reason"] == "length" for choice in response["choices"]) else "stop"


class _UpstreamResponseError(RuntimeError):
    """Internal marker for an error explicitly returned by the upstream."""


class _BadRequestError(ValueError):
    """Client request validation failure mapped to HTTP 400."""


def _count_anthropic_image_blocks(messages: Any) -> int:
    """Count explicit ``image`` blocks (including nested in ``tool_result``) in
    raw Anthropic messages."""
    if not isinstance(messages, list):
        return 0
    total = 0
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "image":
                total += 1
            elif btype == "tool_result" and isinstance(block.get("content"), list):
                total += sum(isinstance(n, dict) and n.get("type") == "image" for n in block["content"])
    return total


def _error_payload(fmt: str, message: str, status: int = 500, error_type: str = "internal_server_error") -> dict:
    """Error body in the caller's native shape.

    The downstream SessionClient recorder drops a turn only when it recognizes the
    error shape: Anthropic keys on top-level ``type == "error"``, OpenAI/lmdeploy on
    ``object == "error"``. Emitting the matching shape keeps a turn the SessionServer
    dropped (e.g. an ``on_response`` that raised on missing routed experts) out of the
    client's records, so the trace store stays a superset of them and export never
    sees a trajectory whose nodes were never written.
    """
    if fmt == FMT_ANTHROPIC:
        return {"type": "error", "error": {"type": error_type, "message": message}}
    return {"message": message, "type": error_type, "code": status, "object": "error"}


def _bool_request_value(value: Any, default: bool = False) -> bool:
    """Coerce an opaque request-body value (bool / int / str / None) to bool.

    Mirrors how lmdeploy validates flag-style fields — accepts ``"true"``, ``"1"`` etc. as true, ``"false"``, ``"0"``,
    ``""`` etc. as false, and falls back to the default value for unrecognized strings.
    """
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return bool(value)


def _request_uses_trace_store(req_body: dict) -> bool:
    """Whether this request should drive the trace_store / token-in-token-out
    path.

    Evaluate-mode callers opt out by setting ``return_token_ids=False`` on the request body; tracing then becomes a
    passthrough proxy with parameter-name hygiene (``logprobs`` → ``return_logprob``) and the upstream worker handles
    its own tokenization.
    """
    if req_body.get("session_id") is None or "messages" not in req_body:
        return False
    return _bool_request_value(req_body.get("return_token_ids"), True)


def _extract_output_logprobs(output_token_logprobs: Optional[list], output_token_ids: list[int]) -> list[float]:
    if not output_token_ids:
        return []

    if output_token_logprobs is None:
        raise RuntimeError(
            "SessionServer response has no output_token_logprobs; "
            "the return_logprob protocol is required for training traces."
        )

    logprob_token_ids = [item[1] for item in output_token_logprobs]
    if logprob_token_ids != output_token_ids:
        raise RuntimeError(
            "SessionServer response has mismatched output_token_logprobs: "
            f"output_ids_len={len(output_token_ids)}, logprob_ids_len={len(logprob_token_ids)}"
        )
    return [item[0] for item in output_token_logprobs]


def _maybe_json_loads(value):
    """Parse a JSON string, falling back to the original value on error."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _normalize_tool_call_arguments(messages) -> None:
    """In-place: parse ``tool_calls[].function.arguments`` strings into dicts.

    lmdeploy stringifies tool-call arguments; the standard OpenAI/chat_template path expects dicts. Normalize so both
    paths share one shape.
    """
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        for tc in msg.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            if isinstance(fn, dict) and "arguments" in fn:
                fn["arguments"] = _maybe_json_loads(fn["arguments"])


def _resolve_stop_words(tokenizer_path: str, tokenizer: Any) -> tuple[str, ...]:
    """Collect stop-word strings from ``tokenizer.eos_token`` and
    ``generation_config.json`` ``eos_token_id`` (deduplicated, longest
    first)."""
    candidates: list[str] = []
    eos_token = getattr(tokenizer, "eos_token", None)
    if isinstance(eos_token, str) and eos_token.strip():
        candidates.append(eos_token)

    if tokenizer_path:
        gen_cfg_path = Path(tokenizer_path) / "generation_config.json"
        try:
            raw = json.loads(gen_cfg_path.read_text(encoding="utf-8")) if gen_cfg_path.is_file() else None
        except (OSError, ValueError):
            raw = None
        if isinstance(raw, dict):
            eos_ids = raw.get("eos_token_id")
            if isinstance(eos_ids, int) and not isinstance(eos_ids, bool):
                eos_id_list = [eos_ids]
            elif isinstance(eos_ids, list):
                eos_id_list = [tid for tid in eos_ids if isinstance(tid, int) and not isinstance(tid, bool)]
            else:
                eos_id_list = []
            if eos_id_list and hasattr(tokenizer, "decode"):
                for tid in eos_id_list:
                    try:
                        decoded = tokenizer.decode([tid], skip_special_tokens=False)
                    except Exception:
                        continue
                    if isinstance(decoded, str) and decoded.strip():
                        candidates.append(decoded)

    return tuple(sorted(set(candidates), key=lambda s: (-len(s), s)))


def _strip_stop_words(content: Any, stop_words: tuple[str, ...]) -> tuple[Any, bool]:
    """Strip trailing ``stop_words`` from a message ``content`` field (string
    or list of typed parts).

    Only trailing stop words are removed (never mid-text occurrences). For list
    ``content`` (OpenAI multi-part or Anthropic content blocks), only the last
    non-empty text block is trimmed so literal stop words in earlier blocks are
    preserved.

    Returns ``(content, modified)`` without mutating the input containers.
    """
    if not stop_words or content is None:
        return content, False
    if isinstance(content, str):
        cur = content
        while cur:
            for sw in stop_words:
                if sw and cur.endswith(sw):
                    cur = cur[: -len(sw)]
                    break
            else:
                break
        if cur != content:
            return cur, True
        return content, False
    if isinstance(content, list):
        for idx in range(len(content) - 1, -1, -1):
            part = content[idx]
            if isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"]:
                stripped, changed = _strip_stop_words(part["text"], stop_words)
                if changed:
                    new_parts = list(content)
                    new_parts[idx] = {**part, "text": stripped}
                    return new_parts, True
                return content, False
        return content, False
    return content, False


def _strip_messages_stop_words(messages: list[dict], stop_words: tuple[str, ...]) -> list[dict]:
    """Strip trailing ``stop_words`` from assistant message ``content`` fields
    without mutating the input list or message dicts."""
    if not stop_words:
        return list(messages)
    cleaned = list(messages)
    for idx, msg in enumerate(cleaned):
        if isinstance(msg, dict) and msg.get("role") == "assistant" and "content" in msg:
            stripped, changed = _strip_stop_words(msg["content"], stop_words)
            if changed:
                cleaned[idx] = {**msg, "content": stripped}
    return cleaned


@dataclass(frozen=True, slots=True)
class _PreparedPrompt:
    """Immutable prompt facts handed from ``on_request`` to ``on_response``.

    ``prefix`` carries the compact ``TextPrefix`` with packed token bytes
    stripped; multimodal-enabled servers additionally keep the pristine
    prefix id list so the receipt check needs no second trie walk.
    """

    old_prompt: str
    messages: list[dict[str, Any]]
    tools: Any
    prefix: TextPrefix
    delta_text: str
    delta_ids: list[int]
    prefix_ids: list[int] | None = None


def _anthropic_response_to_assistant_message(response: dict) -> dict:
    """Wrap an Anthropic ``MessagesResponse`` body as an anthropic-shaped
    assistant message.

    The returned dict can be appended to ``MessagesRequest.messages`` so the full conversation (input + this assistant
    turn) survives a round-trip through ``MessagesRequest.model_validate`` + ``to_openai_messages``.
    """
    blocks = response.get("content") or []
    normalized: List[dict] = []
    for block in blocks:
        btype = block.get("type")
        if btype == "text":
            normalized.append({"type": "text", "text": block.get("text", "")})
        elif btype == "thinking":
            nb: dict = {"type": "thinking", "thinking": block.get("thinking", "")}
            if "signature" in block:
                nb["signature"] = block["signature"]
            normalized.append(nb)
        elif btype == "tool_use":
            tool_id = block.get("id")
            name = block.get("name")
            if not tool_id or not name:
                raise ValueError(f"tool_use block missing id/name: {block}")
            normalized.append({"type": "tool_use", "id": tool_id, "name": name, "input": block.get("input", {})})
    return {"role": "assistant", "content": normalized}


def _anthropic_request_to_openai(
    req_body: dict, *, merge_inline_system: bool
) -> tuple[list[dict], Optional[list[dict]]]:
    """Anthropic request body → OpenAI (messages, tools).

    Uses lmdeploy's ``MessagesRequest`` + ``to_openai_messages`` / ``to_openai_tools`` to keep all anthropic content-
    block / tool-use / tool-result / system handling consistent with what the worker would do.
    """
    from lmdeploy.serve.anthropic.adapter import to_openai_messages, to_openai_tools
    from lmdeploy.serve.anthropic.protocol import MessagesRequest

    req = MessagesRequest.model_validate(req_body)
    messages = to_openai_messages(req, merge_inline_system=merge_inline_system)
    converted_tools = to_openai_tools(req.tools)
    tools = [t.model_dump() for t in converted_tools] if converted_tools else None
    _normalize_tool_call_arguments(messages)
    return messages, tools


def _filter_anthropic_user_tools(tools) -> Optional[list]:
    """Drop Anthropic server-side tools (``web_search_*`` / ``computer_*`` /
    ``bash_*`` / ``text_editor_*``).

    ``ToolParam`` in lmdeploy's anthropic protocol requires ``input_schema``; server-side built-ins are managed by
    Anthropic itself and only carry ``type`` + ``name``, so they fail ``MessagesRequest.model_validate`` and the worker
    can't execute them anyway. Keep only entries that have an ``input_schema`` (= user-defined tools the worker can
    route to).

    Returns the filtered list (possibly empty), or ``None`` if input was None.
    """
    if tools is None:
        return None
    if not isinstance(tools, list):
        return tools
    kept = [t for t in tools if isinstance(t, dict) and "input_schema" in t]
    if len(kept) != len(tools):
        dropped = [t.get("type") or t.get("name") for t in tools if t not in kept]
        get_logger().debug(f"Dropped {len(tools) - len(kept)} anthropic server-side tool(s): {dropped}")
    return kept


def resolve_render_options(body: dict, fmt: str) -> dict:
    """Use the same native template semantics at all three TITO boundaries."""
    if fmt == FMT_ANTHROPIC:
        thinking = body.get("thinking")
        return {"enable_thinking": thinking.get("type") != "disabled"} if isinstance(thinking, dict) else {}
    raw_kwargs = body.get("chat_template_kwargs")
    if raw_kwargs is not None and not isinstance(raw_kwargs, dict):
        raise _BadRequestError("chat_template_kwargs must be a JSON object")
    return dict(raw_kwargs or {})


class SessionServer:
    """SessionServer intercepts and records requests sent to a remote LLM API
    worker.

    It acts as a reverse-proxy in front of an already running worker (lmdeploy,
    sglang, vllm). Each supported endpoint is transparently forwarded along
    its native path with its native response shape — only the on_request and
    on_response hooks normalize messages to OpenAI form so the tokenizer +
    ``trace_store`` always see one shape.

    Supported endpoints:

    - ``POST /v1/chat/completions`` — passthrough
    - ``POST /v1/messages`` (Anthropic) — passthrough; hooks render the
      request via the lmdeploy adapter to drive prefix-cache lookup, swap
      ``messages``/``system`` out for raw
      ``input_ids`` on the wire (lmdeploy requires this when ``input_ids`` is
      set), then re-assemble the OpenAI-shaped trace from the anthropic
      response.

    The ``/v1/responses`` endpoint is intentionally rejected (501) because the
    upstream worker does not implement it.

    Args:
        worker_base_url (str): The base URL of the real worker (e.g. "http://127.0.0.1:8000")
        tokenizer_path (str): The path to the tokenizer model.
        host (str): Host for this session server to listen on.
        port (int): Port for this session server to listen on.
        request_timeout (float): Total timeout in seconds for forwarding requests to the worker.
        read_bufsize (int): Buffer limit for line reader in ClientSession. Default is 64MB (2**26).
        client_max_size (int): Maximum incoming request body size in bytes. Defaults to 16 MiB.
        enable_return_routed_experts (bool): Whether the worker collects routing data.
        supports_routed_experts_start_len (bool): Whether the worker accepts routing offsets.
    """

    supports_routed_experts_start_len: bool = False
    multimodal_trace_image_token_id: int | None = None
    request_gate: RequestGate | None = None
    defer_forward_timeouts: bool = False
    observation_dir: str | None = None
    run_id: str | None = None
    stop_word: str = ""
    stop_words: tuple[str, ...] = ()

    def __init__(
        self,
        worker_base_url: str,
        tokenizer_path: str,
        host: str = "127.0.0.1",
        port: int = 8080,
        request_timeout: float = 1200.0,
        read_bufsize: int = 2**26,
        enable_return_routed_experts: bool = False,
        supports_routed_experts_start_len: bool = False,
        cross_weight_update_rollout: CrossWeightUpdateRolloutConfig | None = None,
        defer_forward_timeouts: bool = False,
        observation_dir: str | None = None,
        run_id: str | None = None,
        *,
        client_max_size: int = DEFAULT_SESSION_HTTP_MAX_BODY_BYTES,
        multimodal_trace_image_token_id: int | None = None,
    ):
        self.client_max_size = validate_client_max_size(client_max_size)
        if multimodal_trace_image_token_id is not None and (
            type(multimodal_trace_image_token_id) is not int or multimodal_trace_image_token_id < 0
        ):
            raise ValueError("multimodal_trace_image_token_id must be a non-negative int")
        self.multimodal_trace_image_token_id = multimodal_trace_image_token_id
        self.worker_base_url = worker_base_url.rstrip("/")
        self.observation_dir = observation_dir
        self.run_id = run_id
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
        self.host = host
        self.port = port
        self.request_timeout = request_timeout
        self.read_bufsize = read_bufsize
        self.enable_return_routed_experts = enable_return_routed_experts
        self.supports_routed_experts_start_len = supports_routed_experts_start_len
        self.defer_forward_timeouts = defer_forward_timeouts
        # Cross-weight-update rollout servers are born closed: no request may observe version zero before the first publish.
        self.request_gate = (
            RequestGate(wait_timeout=cross_weight_update_rollout.wait_timeout, initially_open=False)
            if cross_weight_update_rollout is not None
            else None
        )
        self.store = get_store()
        self.stop_word = self.tokenizer.eos_token or ""
        self.stop_words = _resolve_stop_words(tokenizer_path, self.tokenizer)

        self._app: Optional[web.Application] = None
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None
        self._lmdeploy_actor: Optional[ray.actor.ActorHandle] = None

    @property
    def _active_stop_words(self) -> tuple[str, ...]:
        return self.stop_words or ((self.stop_word,) if self.stop_word else ())

    @cached_property
    def _merge_anthropic_system(self) -> bool:
        from lmdeploy.serve.anthropic.adapter import detect_inline_system_support

        # Match LMDeploy's native route before replacing messages with raw
        # tokens. Qwen needs one leading system turn; inline-capable templates
        # retain message order. Probe once, only when Anthropic is used.
        template = SimpleNamespace(
            messages2prompt=partial(self.tokenizer.apply_chat_template, tokenize=False, add_generation_prompt=True)
        )
        return not detect_inline_system_support(template)

    @cached_property
    def _reorders_parallel_tool_results(self) -> bool:
        """Detect whether the chat template reorders contiguous tool results to
        match preceding tool_calls.

        Mirrors the custom tokenizer/processor ``can_sort`` rule (e.g. GLM-5.3 ``chat_template.jinja`` /
        ``processing_glm5.py``) and backend media extraction: when parallel ``tool_calls`` [A, B] receive out-of-order
        tool results [B, A] containing images, SessionServer must sort via ``sort_tool_messages`` before extracting
        ``image_data`` so trace storage and multimodal TITO replay stay aligned with the backend's ``<|image|>``
        placeholder order.
        """
        probe = [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "call_a", "type": "function", "function": {"name": "f", "arguments": {}}},
                    {"id": "call_b", "type": "function", "function": {"name": "f", "arguments": {}}},
                ],
            },
            {"role": "tool", "tool_call_id": "call_b", "content": "__XTUNER_PROBE_B__"},
            {"role": "tool", "tool_call_id": "call_a", "content": "__XTUNER_PROBE_A__"},
        ]
        try:
            rendered = self.tokenizer.apply_chat_template(probe, tokenize=False, add_generation_prompt=False)
        except Exception:
            return False
        if not isinstance(rendered, str):
            return False
        pos_a = rendered.find("__XTUNER_PROBE_A__")
        pos_b = rendered.find("__XTUNER_PROBE_B__")
        return 0 <= pos_a < pos_b

    @observe_phase("model/prepare")
    async def on_request(
        self,
        req_body: dict,
        fmt: str,
        *,
        trace_enabled: bool = True,
        request_state: dict[str, Any] | None = None,
    ) -> dict:
        """Normalize the request to drive the prefix cache + inject extension
        fields. Trace requests derive routing offsets from complete retained
        nodes; evaluation requests strip caller-provided routing offsets.

        When ``trace_enabled`` is False (evaluate mode), forward the request
        without token-in-token-out rewriting, so the upstream worker handles
        tokenization. Parameter names are normalized, and routed experts are
        forced off when the engine was started without routed-expert support.

        Args:
            req_body (dict): The original client request body.
            fmt (str): The detected request format (one of ``FMT_OPENAI`` /
                ``FMT_ANTHROPIC``).
            trace_enabled (bool): Whether the request should populate the
                trace_store. Disabled when the caller sets
                ``return_token_ids=False`` (evaluate path).
            request_state (dict | None): Internal ``_forward_request`` hand-off
                for the multimodal flag and frozen prompt facts.

        Returns:
            dict: The forward-ready request body. The wire shape still
            matches ``fmt``; in trace mode it carries ``input_ids`` plus the
            ``return_*`` extension flags.
        """
        # Evaluate path: forward unchanged except for the legacy ``logprobs``
        # → ``return_logprob`` rename and stripping the SessionServer-only
        # ``session_id`` field.
        if not trace_enabled:
            worker_req = {
                k: v for k, v in req_body.items() if k not in _SESSION_SERVER_ONLY_KEYS | {"routed_experts_start_len"}
            }
            if "logprobs" in worker_req:
                worker_req.setdefault("return_logprob", worker_req.pop("logprobs"))
            if not _bool_request_value(worker_req.get("return_logprob"), False):
                worker_req.pop("top_logprobs", None)
                worker_req["return_logprob"] = False
            worker_req["return_token_ids"] = False
            if self.enable_return_routed_experts:
                worker_req.setdefault("return_routed_experts", True)
            else:
                # Engines started without routed experts reject the flag with HTTP 400.
                worker_req["return_routed_experts"] = False
            return worker_req

        session_id = req_body["session_id"]

        # 1. Render the request as OpenAI chat-template input to drive the
        #    string-prefix cache. For non-OpenAI formats we convert in-memory;
        #    we do NOT mutate req_body["messages"] in those cases — the wire
        #    body keeps its native shape.
        if fmt == FMT_ANTHROPIC:
            try:
                openai_messages, openai_tools = _anthropic_request_to_openai(
                    req_body, merge_inline_system=self._merge_anthropic_system
                )
            except ValueError as exc:
                raise _BadRequestError(str(exc)) from exc
        else:
            openai_messages = req_body["messages"]
            openai_tools = req_body.get("tools", None)

        multimodal_req = await self._prepare_multimodal_request(
            session_id, req_body, fmt, openai_messages, openai_tools
        )
        if multimodal_req is not None:
            if request_state is not None:
                request_state["is_multimodal"] = True
            return multimodal_req
        if request_state is not None:
            request_state["is_multimodal"] = False

        # Defensive scrub: an earlier round may have leaked a stop word into
        # an assistant text block (e.g. via ``include_stop_str_in_output``); if
        # the client echoes that block back to us, the chat template would emit
        # the stop word twice (or escape it) and break tokenization/prefix matching.
        openai_messages = _strip_messages_stop_words(openai_messages, self._active_stop_words)

        # The backend receives raw input_ids, so template options must already
        # be applied here and at both response cache boundaries below.
        prompt_text = self.tokenizer.apply_chat_template(
            canonicalize_messages_for_chat_template(openai_messages),
            tools=openai_tools,
            add_generation_prompt=True,
            tokenize=False,
            **resolve_render_options(req_body, fmt),
        )

        # 2. Prefix-cache lookup. The actor returns a compact ``TextPrefix``
        #    (matched length, int32-packed token ids, routing completeness, and
        #    on multimodal servers the TITO eligibility summary), never the Trie
        #    graph. The delta tail is NOT persisted here: writing a node before
        #    generation would leave it with ``expert_key=None`` (routed experts
        #    don't exist yet), which is exactly the orphan the trace store must
        #    never keep. ``delta_ids`` is only needed locally to build
        #    ``input_ids``; ``on_response`` re-derives and persists the delta node
        #    once its routed experts are known (single-phase write).
        use_mm_prepare = self.multimodal_trace_image_token_id is not None and request_state is not None
        prefix = await self.store.search_text.remote(
            session_id, prompt_text, "prepare_mm" if use_mm_prepare else "prepare"
        )
        if prefix.matched_chars:
            get_logger().debug(f"Hit prefix cache for session {session_id}")
        matched_len = prefix.matched_chars
        prefix_len = prefix.token_count
        all_have_experts = prefix.routed
        delta_text = slice_delta_after_prefix(prompt_text, matched_len, prefix.shared_stop_text)
        delta_ids = self.tokenizer.encode(delta_text, add_special_tokens=False) if delta_text else []
        prefix_ids = unpack_token_ids(prefix.token_ids_bytes)
        if use_mm_prepare:
            # Keep ``prefix_ids`` pristine (prefix-only) so on_response verifies
            # ``expected_ids = prefix_token_ids + delta_ids`` exactly; the
            # forwarded input_ids get their own copy.
            input_ids = prefix_ids + delta_ids
        else:
            input_ids = prefix_ids
            input_ids.extend(delta_ids)

        # Freeze this request's render and prefix facts; gated on_response reuses
        # them to skip the second full-history render and prefix lookup (prefix
        # drift is re-verified fail-closed by commit_turn). The compact prefix
        # drops its packed bytes, which already live in the forwarded input_ids.
        if request_state is not None:
            request_state["prepared"] = _PreparedPrompt(
                old_prompt=prompt_text,
                messages=openai_messages,
                tools=openai_tools,
                prefix=replace(prefix, token_ids_bytes=b""),
                delta_text=delta_text,
                delta_ids=delta_ids,
                prefix_ids=prefix_ids if use_mm_prepare else None,
            )

        # 3. Inject extension fields on the forwarded request. The body still
        #    follows ``fmt``'s native schema. ``logprobs``/``top_logprobs`` are
        #    dropped because we always force ``return_logprob=True`` to drive
        #    the trace_store; their original values would just shadow ours.
        return self._build_worker_request(
            req_body,
            fmt=fmt,
            routed_experts_prefix_len=prefix_len if all_have_experts else 0,
            input_ids=input_ids,
            messages=[],
        )

    @observe_phase("model/trace")
    async def on_response(
        self,
        worker_resp: dict,
        fmt: str,
        orig_req_body: dict,
        *,
        routed_experts_start_len: int = 0,
        forwarded_input_ids: list[int] | None = None,
        lease: RequestLease | None = None,
        is_multimodal: bool | None = None,
        prepared: _PreparedPrompt | None = None,
    ) -> dict:
        """Trace the assistant turn into ``trace_store`` (always in OpenAI
        shape).

        Args:
            worker_resp (dict): The parsed upstream response (still in
                ``fmt`` shape).
            fmt (str): The request format that produced this response.
            orig_req_body (dict): The original client request body, before
                ``on_request`` rewrote it. Needed to reconstruct the full
                conversation for OpenAI-shape tracing because the wire body
                forwarded to the worker no longer carries ``messages`` /
                ``system`` / ``tools``.
            routed_experts_start_len (int): Expanded routing rows skipped by the worker.
            lease (RequestLease | None): Admission lease of this request. Its identity is written to every
                trace node; a non-``None`` lease makes routed-expert refs shared with sibling segments.
            is_multimodal (bool | None): Whether the request carried multimodal content (from ``on_request``).
            prepared (_PreparedPrompt | None): Prompt facts frozen by ``on_request``. With a lease they
                remove the second render/prefix lookup and are re-verified by ``commit_turn``.

        Returns:
            dict: The (possibly trimmed) response — currently unused by the
            caller but kept for symmetry.
        """
        turn_finish = _extract_turn_finish_reason(worker_resp, fmt)
        if lease is not None and turn_finish is None:
            # A leased request may only commit a successful generation terminal. An error terminal is a safe
            # failure handled by the forwarding layer, not a trainable trace node.
            reason = (
                worker_resp.get("stop_reason")
                if fmt == FMT_ANTHROPIC
                else [choice.get("finish_reason") for choice in worker_resp.get("choices", [])]
            )
            raise RuntimeError(f"Backend returned an unsuccessful generation terminal: {reason}")
        session_id = orig_req_body["session_id"]

        # Step 1: extract this turn's response artifacts. Anthropic converts only
        # the new single assistant message instead of re-converting the history.
        if fmt == FMT_ANTHROPIC:
            output_token_ids = worker_resp.get("output_ids")
            output_token_logprobs = worker_resp.get("output_token_logprobs")
            raw_routed_expert = worker_resp.get("routed_experts")
            assistant_anthropic_msg = _anthropic_response_to_assistant_message(worker_resp)
            single_req = {
                "model": orig_req_body.get("model", ""),
                "max_tokens": orig_req_body.get("max_tokens", 1),
                "messages": [assistant_anthropic_msg],
            }
            converted, _ = _anthropic_request_to_openai(single_req, merge_inline_system=self._merge_anthropic_system)
            # lmdeploy drops empty assistant content (e.g. empty text blocks); keep an
            # empty assistant message so the transcript tail still contains this turn.
            assistant_msg = converted[-1] if converted else {"role": "assistant", "content": ""}
        else:
            choice = worker_resp["choices"][0]
            output_token_ids = choice.get("output_ids")
            output_token_logprobs = choice.get("output_token_logprobs")
            raw_routed_expert = choice.get("routed_experts")
            assistant_msg = choice["message"]

        stop_words = self._active_stop_words
        if isinstance(assistant_msg.get("content"), (str, list)):
            stripped_content, changed = _strip_stop_words(assistant_msg["content"], stop_words)
            if changed:
                assistant_msg = {**assistant_msg, "content": stripped_content}

        if not isinstance(output_token_ids, list):
            raise RuntimeError(
                "SessionServer response has no output_ids; cannot export a training trace for this assistant turn."
            )
        output_logprobs = _extract_output_logprobs(output_token_logprobs, output_token_ids)

        # Step 2: history (messages, tools, old_prompt) forks once here. Prepared
        # prompt facts skip history conversion/render and the store lookup.
        if prepared is not None:
            messages, tools = prepared.messages, prepared.tools
        else:
            if fmt == FMT_ANTHROPIC:
                messages, tools = _anthropic_request_to_openai(
                    orig_req_body, merge_inline_system=self._merge_anthropic_system
                )
            else:
                messages = orig_req_body["messages"]
                tools = orig_req_body.get("tools", None)
            messages = _strip_messages_stop_words(messages, stop_words)

        # Store the canonical (template-rendered) tool-result order on both paths so text and multimodal
        # transcripts share one message-key contract; the template sorts anyway, so rendering is unchanged.
        if self._reorders_parallel_tool_results:
            messages = sort_tool_messages(messages)
        images = [] if is_multimodal is False or prepared is not None else collect_image_data(messages)
        if images:
            image_token_id = self.multimodal_trace_image_token_id
            if lease is None or image_token_id is None:
                raise RuntimeError("Multimodal traces require a SessionServer request lease and image_token_id")
            prompt_ids = worker_resp.get("prompt_token_ids")
            if (
                not isinstance(prompt_ids, list)
                or not prompt_ids
                or any(type(t) is not int or t < 0 for t in (*prompt_ids, *output_token_ids))
            ):
                raise RuntimeError("Multimodal traces require actual prompt_token_ids and output_ids from the backend")
            if image_token_id in output_token_ids:
                raise ValueError(
                    "Native multimodal response contains an image placeholder without replayable image data"
                )
            routes = await self._decode_trace_routed_experts(
                raw_routed_expert,
                len(prompt_ids) + len(output_token_ids),
                routed_experts_start_len,
                self.enable_return_routed_experts,
                require_3d=True,
            )
            expert_layout = (routes.shape[1], routes.shape[2], routes.dtype.str) if routes is not None else None
            spans, transcript, image_keys = await asyncio.to_thread(
                lambda: (
                    image_token_spans(prompt_ids, image_token_id, len(images)),
                    *image_trace_metadata([*messages, assistant_msg]),
                )
            )
            if len(image_keys) != len(images):
                raise ValueError("Native multimodal response adds unsupported image data")
            message_keys = [
                _trace_message_key(m, ignore_reasoning=(m.get("role") == "assistant")) for m in transcript[:-1]
            ]
            prefix, matched_len, matched_images = await self.store.find_multimodal_prefix.remote(
                session_id, prompt_ids, spans, image_keys, expert_layout, message_keys, tools
            )
            if routed_experts_start_len and routed_experts_start_len != routed_expert_row_count(matched_len):
                raise ValueError("Incremental R3 requires an unchanged, complete multimodal trace prefix")
            route_base = 0 if routed_experts_start_len else matched_len
            delta_len = len(prompt_ids) - matched_len
            common = {
                "text": "",
                "expert_layout": expert_layout,
                "multimodal_prefix_eligible": True,
                "request_id": lease.request_id,
                "model_step": lease.model_step,
                "routed_experts_shared": True,
            }
            prompt = (
                TokenizedSegment(
                    **common,
                    token_ids=prompt_ids[matched_len:],
                    image_data=images[matched_images:],
                    image_keys=image_keys[matched_images:],
                    expert_key=ray.put(routes[route_base : route_base + delta_len]) if routes is not None else None,
                )
                if matched_len < len(prompt_ids)
                else None
            )
            rendered_prompt = await asyncio.to_thread(
                self._try_render_multimodal_prompt,
                transcript,
                tools,
                orig_req_body,
                fmt,
                add_generation_prompt=False,
            )
            response = TokenizedSegment(
                **common,
                token_ids=output_token_ids,
                labels=output_token_ids,
                logprobs=output_logprobs,
                expert_key=ray.put(routes[route_base + delta_len :]) if routes is not None else None,
                image_keys=[],
                rendered_prompt=rendered_prompt,
                tool_call_count=len(assistant_msg.get("tool_calls") or []),
                messages=transcript,
                tools=tools,
                finish_reason=turn_finish,
                shared_stop_text=self._shared_stop_text(output_token_ids, turn_finish, rendered_prompt),
            )
            edge = f"{lease.request_id.encode().hex()}:"
            base = prefix or _MULTIMODAL_PREFIX
            prompt_key = base + (f"{edge}p/" if prompt is not None else "")
            if prompt is not None:
                prompt.text = f"{edge}p/"
                await self.store.insert.remote(session_id, key=prompt_key, value=prompt)
            response.text = f"{edge}r/"
            await self.store.insert.remote(session_id, key=prompt_key + f"{edge}r/", value=response)
            return worker_resp

        # Render OpenAI prompts for the prefix-cache key boundary.
        if prepared is not None:
            old_prompt = prepared.old_prompt
        else:
            old_prompt = self.tokenizer.apply_chat_template(
                canonicalize_messages_for_chat_template(messages),
                tools=tools,
                add_generation_prompt=True,
                tokenize=False,
                **resolve_render_options(orig_req_body, fmt),
            )

        full_messages = [*messages, assistant_msg]
        new_prompt = (
            self.tokenizer.apply_chat_template(
                canonicalize_messages_for_chat_template(full_messages),
                tools=tools,
                add_generation_prompt=False,
                tokenize=False,
                **resolve_render_options(orig_req_body, fmt),
            )
        ).rstrip()
        # Templates such as GLM's do not append tokenizer.eos_token to assistant turns.
        # Rendered text defines cache boundaries; raw output IDs define the training trace.
        if not new_prompt.startswith(old_prompt):
            raise RuntimeError("SessionServer response template does not preserve the generation prompt prefix.")

        # Prefix metadata: gated + prepared path reuses on_request's facts (RequestGate
        # guarantees per-session exclusivity) for pure-text AND multimodal-enabled
        # servers — zero second trie walks either way. Without prepared facts, one
        # compact ``search_text`` lookup replaces the legacy whole-node ``search``
        # round trip: no TreeNode graph ever crosses the RPC again.
        mm_prefix: TextPrefix | None = None
        prefix_token_ids: list[int] | None = None
        if prepared is not None and lease is not None:
            prefix = prepared.prefix
            matched_len = prefix.matched_chars
            prefix_len = prefix.token_count
            all_have_experts = prefix.routed
            delta_text = prepared.delta_text
            delta_ids = prepared.delta_ids
            if self.multimodal_trace_image_token_id is not None:
                mm_prefix = prefix
                prefix_token_ids = prepared.prefix_ids
        else:
            check_mm = lease is not None and self.multimodal_trace_image_token_id is not None
            prefix = await self.store.search_text.remote(session_id, old_prompt, "trace_mm" if check_mm else "trace")
            matched_len = prefix.matched_chars
            prefix_len = prefix.token_count
            all_have_experts = prefix.routed
            delta_text = slice_delta_after_prefix(old_prompt, matched_len, prefix.shared_stop_text)
            delta_ids = self.tokenizer.encode(delta_text, add_special_tokens=False) if delta_text else []
            if check_mm:
                mm_prefix = prefix
                prefix_token_ids = unpack_token_ids(prefix.token_ids_bytes)
        delta_len = len(delta_ids)

        delta_expert: Any = None
        response_expert: Any = None
        routes = await self._decode_trace_routed_experts(
            raw_routed_expert,
            prefix_len + delta_len + len(output_token_ids),
            routed_experts_start_len,
            self.enable_return_routed_experts
            and (lease is not None or _bool_request_value(orig_req_body.get("return_routed_experts"), True)),
        )
        if routes is not None:
            if routed_experts_start_len and (
                routed_experts_start_len != routed_expert_row_count(prefix_len) or not all_have_experts
            ):
                raise ValueError("Incremental R3 requires an unchanged, complete trace prefix")
            route_base = 0 if routed_experts_start_len else prefix_len
            if delta_len > 0:
                delta_expert = ray.put(routes[route_base : route_base + delta_len])
            response_expert = ray.put(routes[route_base + delta_len :])

        # Single-phase write: nodes are persisted only now, already carrying their
        # final ``expert_key`` (a valid ref for MoE, None for dense). Every assert /
        # raise above runs before any write, so a dropped turn leaves nothing
        # half-written in the store (and no orphan placeholder to clean up).
        text_expert_layout = (
            (routes.shape[1], routes.shape[2], routes.dtype.str)
            if routes is not None and routes.ndim == 3 and all(routes.shape[1:])
            else None
        )
        if (
            lease is not None
            and self.multimodal_trace_image_token_id is not None
            and (routes is None or text_expert_layout is not None)
            and mm_prefix is not None
            and prefix_token_ids is not None
        ):
            multimodal_prefix_eligible = self._is_text_turn_multimodal_eligible(
                prompt_receipts=(worker_resp.get("prompt_token_ids"), forwarded_input_ids),
                prefix=mm_prefix,
                prefix_token_ids=prefix_token_ids,
                delta_ids=delta_ids,
                output_token_ids=output_token_ids,
                expert_layout=text_expert_layout,
                messages=messages,
                tools=tools,
            )
        else:
            multimodal_prefix_eligible = False
        request_id = lease.request_id if lease is not None else None
        model_step = lease.model_step if lease is not None else None
        response_suffix = new_prompt[len(old_prompt) :]
        empty_turn = bool(delta_ids) and not output_token_ids and new_prompt == old_prompt
        delta_segment: TokenizedSegment | None = None
        if delta_ids:
            delta_segment = TokenizedSegment(
                text=delta_text,
                token_ids=delta_ids,
                expert_key=delta_expert,
                expert_layout=text_expert_layout,
                multimodal_prefix_eligible=multimodal_prefix_eligible,
                request_id=request_id,
                model_step=model_step,
                routed_experts_shared=lease is not None,
            )
            if empty_turn:
                # A zero-token response can end at the input's text boundary.
                # Keep its terminal on this new delta rather than writing a
                # second value at the same key. Cached nodes stay immutable.
                delta_segment.tool_call_count = len(assistant_msg.get("tool_calls") or [])
                delta_segment.messages = full_messages if lease is not None else None
                delta_segment.tools = tools if lease is not None else None
                delta_segment.finish_reason = turn_finish if lease is not None else None
        response_segment: TokenizedSegment | None = None
        if not empty_turn:
            response_segment = TokenizedSegment(
                text=response_suffix,
                token_ids=output_token_ids,
                logprobs=output_logprobs,
                labels=output_token_ids,
                expert_key=response_expert,
                expert_layout=text_expert_layout,
                multimodal_prefix_eligible=multimodal_prefix_eligible,
                tool_call_count=len(assistant_msg.get("tool_calls") or []),
                request_id=request_id,
                model_step=model_step,
                routed_experts_shared=lease is not None,
                length=len(output_token_ids),
                messages=full_messages if lease is not None else None,
                tools=tools if lease is not None else None,
                finish_reason=turn_finish if lease is not None else None,
                shared_stop_text=self._shared_stop_text(output_token_ids, turn_finish, new_prompt),
            )
        # Single atomic RPC; every text commit re-verifies prefix bounds and R3 completeness.
        await self.store.commit_turn.remote(
            session_id,
            old_prompt,
            delta_segment,
            response_suffix,
            response_segment,
            expected_matched_len=matched_len,
            expected_prefix_len=prefix_len,
            require_complete_experts=bool(routed_experts_start_len),
        )

        return worker_resp

    def _is_text_turn_multimodal_eligible(
        self,
        *,
        prompt_receipts: tuple[Any, ...],
        prefix: TextPrefix,
        prefix_token_ids: list[int],
        delta_ids: list[int],
        output_token_ids: list[int],
        expert_layout: tuple[int, int, str] | None,
        messages: list[dict[str, Any]],
        tools: Any,
    ) -> bool:
        """Return whether a committed plain-text turn is safe to reuse as a
        multimodal TITO prefix."""
        image_token_id = self.multimodal_trace_image_token_id
        receipts = [r for r in prompt_receipts if r is not None]
        expected_ids = prefix_token_ids + delta_ids
        if (
            not receipts
            or any(r != expected_ids for r in receipts)
            or image_token_id in expected_ids
            or image_token_id in output_token_ids
        ):
            return False
        if not prefix.multimodal_eligible or (prefix.segment_count and prefix.expert_layout != expert_layout):
            return False
        if not prefix.has_terminal:
            return True
        message_keys = [_trace_message_key(m, ignore_reasoning=(m.get("role") == "assistant")) for m in messages]
        return _matches_multimodal_prefix_contract(prefix, message_keys, tools)

    def _build_worker_request(
        self,
        req_body: dict,
        *,
        fmt: str | None = None,
        routed_experts_prefix_len: int = 0,
        **extra: Any,
    ) -> dict:
        drop = _SESSION_SERVER_ONLY_KEYS | {
            "input_ids",
            "logprobs",
            "top_logprobs",
            "routed_experts_start_len",
            "image_data",
        }
        worker_req = {
            **{k: v for k, v in req_body.items() if k not in drop},
            "return_token_ids": True,
            "return_routed_experts": self.enable_return_routed_experts,
            "return_logprob": True,
            "include_stop_str_in_output": True,
            **extra,
        }
        if (
            self.supports_routed_experts_start_len
            and self.enable_return_routed_experts
            and routed_experts_prefix_len > 0
        ):
            # Full responses are shifted by one dummy row below; start at prefix_len - 1.
            start_len = routed_expert_row_count(routed_experts_prefix_len)
            if start_len > 0:
                worker_req["routed_experts_start_len"] = start_len
        if fmt == FMT_ANTHROPIC and "input_ids" in extra:
            # Raw tokens replace message rendering. Retain the tool schema
            # and choice: LMDeploy still needs them to parse/validate output
            # tool calls, even though their prompt is already in input_ids.
            worker_req.pop("system", None)
            # LMDeploy rejects output_config coexisting with raw input_ids.
            worker_req.pop("output_config", None)
        return worker_req

    def _try_render_multimodal_prompt(
        self, transcript: list[dict], tools: Any, req_body: dict, fmt: str, *, add_generation_prompt: bool
    ) -> str | None:
        canonical = _strip_messages_stop_words(
            canonicalize_messages_for_chat_template(transcript), self._active_stop_words
        )
        render_options = resolve_render_options(req_body, fmt)
        try:
            rendered = self.tokenizer.apply_chat_template(
                canonical,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                tokenize=False,
                **render_options,
            )
        except (TemplateError, TypeError, ValueError) as exc:
            get_logger().warning(
                f"Multimodal chat template render failed ({type(exc).__name__}: {exc}); "
                "falling back without rendered prompt prefix."
            )
            return None
        if not isinstance(rendered, str):
            return None
        return rendered if add_generation_prompt else rendered.rstrip()

    def _shared_stop_text(
        self, output_token_ids: list[int], turn_finish: str | None, rendered_prompt: str | None
    ) -> str:
        if turn_finish != "stop" or not output_token_ids or not hasattr(self.tokenizer, "decode"):
            return ""
        last_token_id = output_token_ids[-1]
        if last_token_id == getattr(self, "multimodal_trace_image_token_id", None):
            return ""
        last_tok_str = self.tokenizer.decode([last_token_id], skip_special_tokens=False)
        if not isinstance(last_tok_str, str) or not last_tok_str.strip():
            return ""
        special_ids = getattr(self.tokenizer, "all_special_ids", ()) or ()
        is_special = last_token_id in special_ids or (last_tok_str.startswith("<|") and last_tok_str.endswith("|>"))
        if not is_special:
            return ""
        if rendered_prompt is not None and rendered_prompt.endswith(last_tok_str):
            return ""
        return last_tok_str

    async def _prepare_multimodal_request(
        self, session_id: str, req_body: dict, fmt: str, openai_messages: list[dict], openai_tools: Any
    ) -> dict | None:
        """Validate native multimodal requests and build a TITO or passthrough
        worker payload."""
        try:
            images = collect_image_data(openai_messages)
        except ValueError as exc:
            raise _BadRequestError(str(exc)) from exc
        if fmt == FMT_ANTHROPIC and _count_anthropic_image_blocks(req_body.get("messages")) != len(images):
            raise _BadRequestError("Anthropic multimodal training traces require valid non-empty base64 image blocks")
        if not images:
            return None
        if self._reorders_parallel_tool_results:
            openai_messages = sort_tool_messages(openai_messages)
            images = collect_image_data(openai_messages)
        if req_body.get("stream") or req_body.get("mm_processor_kwargs") or req_body.get("media_io_kwargs"):
            raise _BadRequestError(
                "Multimodal training traces require non-stream generation with default image processing"
            )
        image_token_id = self.multimodal_trace_image_token_id
        if image_token_id is not None:

            def _prepare_prefix_lookup() -> tuple[list[str], str | None, list[str]]:
                transcript, keys = image_trace_metadata(openai_messages)
                cleaned_transcript = _strip_messages_stop_words(transcript, self._active_stop_words)
                msg_keys = [
                    _trace_message_key(m, ignore_reasoning=(m.get("role") == "assistant")) for m in cleaned_transcript
                ]
                rendered = self._try_render_multimodal_prompt(
                    cleaned_transcript, openai_tools, req_body, fmt, add_generation_prompt=True
                )
                return keys, rendered, msg_keys

            image_keys, prompt_text, message_keys = await asyncio.to_thread(_prepare_prefix_lookup)
            if prompt_text:
                (
                    matched_text,
                    prefix_ids,
                    matched_images,
                    prefix_expert_ready,
                    shared_stop_text,
                ) = await self.store.find_multimodal_text_prefix.remote(
                    session_id, prompt_text, image_keys, message_keys, openai_tools
                )
                if matched_text and prefix_ids:

                    def _build_tito_input_ids() -> list[int] | None:
                        try:
                            collapsed = collapse_image_token_spans(prefix_ids, image_token_id, matched_images)
                        except ValueError:
                            return None
                        delta_text = slice_delta_after_prefix(prompt_text, matched_text, shared_stop_text)
                        delta_ids = self.tokenizer.encode(delta_text, add_special_tokens=False) if delta_text else []
                        return collapsed + delta_ids

                    input_ids = await asyncio.to_thread(_build_tito_input_ids)
                    if input_ids and input_ids.count(image_token_id) == len(images):
                        return self._build_worker_request(
                            req_body,
                            fmt=fmt,
                            routed_experts_prefix_len=len(prefix_ids) if prefix_expert_ready else 0,
                            input_ids=input_ids,
                            image_data=images,
                            messages=[],
                        )
        return self._build_worker_request(req_body)

    async def _decode_trace_routed_experts(
        self,
        raw_routed_expert: Any,
        total_tokens: int,
        routed_experts_start_len: int,
        require_routed_experts: bool,
        *,
        require_3d: bool = False,
    ) -> np.ndarray | None:
        if raw_routed_expert is None:
            if require_routed_experts:
                raise RuntimeError(
                    "SessionServer response is missing routed_experts, but enable_return_routed_experts is True."
                )
            return None
        routes = await self._decode_routed_experts(raw_routed_expert)
        expected_len = routed_expert_row_count(total_tokens) - routed_experts_start_len
        if len(routes) != expected_len or (require_3d and (routes.ndim != 3 or not all(routes.shape[1:]))):
            raise ValueError("R3 response shape does not match the expected token count")
        if not routed_experts_start_len and (len(routes) > 0 or require_3d):
            routes = np.concatenate([np.zeros((1, *routes.shape[1:]), dtype=routes.dtype), routes], axis=0)
        return routes

    @property
    def url(self) -> str:
        """The bound URL for the SessionServer."""
        return f"http://{self.host}:{self.port}"

    async def start(self):
        """Start the SessionServer proxy application."""
        if self._site is not None:
            return

        self._app = web.Application(client_max_size=self.client_max_size)
        self._app.router.add_route("*", "/{path:.*}", self._handle_request)

        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self.host, self.port)
        await self._site.start()
        get_logger().info(f"SessionServer listening on {self.url} (Forwarding to {self.worker_base_url})")

    async def stop(self):
        """Cleanly stop the SessionServer application."""
        if self._runner:
            await self._runner.cleanup()
        self._site = None
        self._runner = None
        self._app = None
        get_logger().info("SessionServer stopped.")

    async def _handle_request(self, request: web.Request) -> web.Response:
        """Admit generation requests behind the gate; forward everything else
        directly."""
        bound_body: dict[str, object] | None = None
        try:
            path_session, path = split_session_path(request.path)
            path = path.lstrip("/")
            if path_session is not None and request.method == "POST":
                bound_body = bind_session_id(await request.json(), path_session)
        except (ValueError, UnicodeDecodeError) as exc:
            return web.json_response({"error": {"message": str(exc)}}, status=400)
        if self.request_gate is None or not _is_generation_endpoint(request.method, path):
            return await self._forward_request(request, path=path, bound_body=bound_body)
        fmt = _detect_format(path)
        try:
            body = bound_body if bound_body is not None else await request.json()
        except (ValueError, UnicodeDecodeError):
            return web.json_response(_error_payload(fmt, "Invalid generation JSON", 400), status=400)
        # TODO(stream-support): Stream mode is currently rejected, but a streamed response can still be a complete
        # turn when it ends normally. Support stream mode end-to-end while still recording a complete-turn settlement
        # (backend ended + trace committed) before releasing the lease. (Review on PR #2297.)
        if not isinstance(body, dict) or body.get("stream") or not _request_uses_trace_store(body):
            return web.json_response(
                _error_payload(fmt, "cross-weight-update rollout requires nonstream traced generation", 400),
                status=400,
            )
        tracing = otel.enabled()
        observation = (
            Observation(
                Path(self.observation_dir) if self.observation_dir else None,
                {"run_id": self.run_id or body.get("model", ""), "session_id": str(body["session_id"])},
                "model",
            )
            if self.observation_dir or tracing
            else None
        )
        parent_carrier = otel.filter_carrier(request.headers) if tracing else None
        try:
            with (
                observation.activate(parent_carrier=parent_carrier) if observation else nullcontext(),
                ModelRequest(observation) if observation else nullcontext() as metrics,
            ):
                async with self.request_gate.request(str(body["session_id"])) as lease:
                    if metrics is not None:
                        metrics.admitted(lease.request_id, lease.model_step)
                    response = await self._forward_request(request, path=path, bound_body=body, lease=lease)
                    if metrics is not None:
                        metrics.data["http_status"] = response.status
                    return response
        except SessionRetiredError:
            return web.json_response(_error_payload(fmt, "Agent session is retired", 410), status=410)
        except PendingBackendError as exc:
            return web.json_response(_error_payload(fmt, str(exc), 409), status=409)

    @asynccontextmanager
    async def _forwarding_client(self, lease: RequestLease | None, *, fmt: str):
        timeout = ClientTimeout(total=self.request_timeout, sock_connect=30)
        headers_sent = False
        trace_configs = []
        if lease is not None:

            async def mark_headers_sent(*_):
                nonlocal headers_sent
                headers_sent = True

            trace = TraceConfig()
            trace.on_request_headers_sent.append(mark_headers_sent)
            trace_configs.append(trace)

        try:
            async with ClientSession(
                read_bufsize=self.read_bufsize, timeout=timeout, trace_configs=trace_configs
            ) as client:
                yield client
        except ClientConnectorError as exc:
            if lease is None or headers_sent:
                raise
            # 未发送请求头且 leased POST 不跳转或重试，连接异常可确认后端未启动。
            lease.settlement = SettlementReceipt(True, "not_started_connector_error")
            diagnostic = {
                "request_id": lease.request_id,
                "exception_type": type(exc).__name__,
                "backend_headers_sent": False,
                "upstream_status": None,
            }
            get_logger().warning("request_connector_error {}", json.dumps(diagnostic))
            metrics = current_model_request()
            if metrics is not None:
                metrics.data.update(http_status=HTTPStatus.BAD_GATEWAY, backend_ended=True)
            raise web.HTTPBadGateway(
                text=json.dumps(_error_payload(fmt, "Upstream connection failed", HTTPStatus.BAD_GATEWAY)),
                content_type="application/json",
            ) from exc
        except (asyncio.TimeoutError, TimeoutError) as exc:
            if lease is not None:
                if isinstance(exc, ConnectionTimeoutError) and not headers_sent:
                    lease.settlement = SettlementReceipt(True, "not_started_connect_timeout")
                elif self.defer_forward_timeouts:
                    lease.settlement = SettlementReceipt(False, FORWARD_TIMEOUT)
                get_logger().warning(
                    f"request_forward_timeout id={lease.request_id} "
                    f"outcome={lease.settlement.outcome if lease.settlement else 'unsettled'}"
                )
            raise

    async def _forward_request(
        self,
        request: web.Request,
        *,
        path: str,
        bound_body: dict[str, object] | None,
        lease: RequestLease | None = None,
    ) -> web.Response:
        """Proxy handler: detect format, run hooks, forward, stream back."""
        request_start = time.perf_counter()
        prepare_s = forward_s = trace_s = 0.0

        is_generation_endpoint = _is_generation_endpoint(request.method, path)
        fmt = _detect_format(path)

        # Reject /v1/responses outright — upstream worker doesn't implement it.
        if path.endswith("/responses") or "/v1/responses" in path:
            return web.json_response(
                _error_payload(
                    fmt,
                    "/v1/responses is not supported by SessionServer (upstream worker has no responses endpoint).",
                    status=HTTPStatus.NOT_IMPLEMENTED,
                    error_type="not_implemented",
                ),
                status=HTTPStatus.NOT_IMPLEMENTED,
            )

        request_data = None
        orig_req_body: Optional[dict] = None
        prepared: _PreparedPrompt | None = None
        trace_enabled = False
        request_is_multimodal: bool | None = None
        orig_return_logprob = orig_return_token_ids = False
        orig_return_routed_experts = True
        if not is_generation_endpoint:
            if bound_body is not None:
                request_data = (
                    {k: v for k, v in bound_body.items() if k not in _SESSION_SERVER_ONLY_KEYS}
                    if _SESSION_SERVER_ONLY_KEYS.intersection(bound_body)
                    else bound_body
                )
                request_body = json.dumps(request_data).encode("utf-8")
            else:
                request_body = await request.read()
                # Only inspect object-shaped JSON. Lists, scalars and malformed
                # bodies stay byte-for-byte untouched for the upstream validator.
                if request_body and request_body.lstrip().startswith(b"{"):
                    try:
                        parsed_request_data = json.loads(request_body)
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        pass
                    else:
                        if isinstance(parsed_request_data, dict):
                            request_data = parsed_request_data
                            if _SESSION_SERVER_ONLY_KEYS.intersection(request_data):
                                request_data = {
                                    key: value
                                    for key, value in request_data.items()
                                    if key not in _SESSION_SERVER_ONLY_KEYS
                                }
                                request_body = json.dumps(request_data).encode("utf-8")
        else:
            request_body = b"" if bound_body is not None else await request.read()
            if bound_body is not None or request_body:
                try:
                    parsed_request_data = bound_body if bound_body is not None else json.loads(request_body)
                    if isinstance(parsed_request_data, dict):
                        request_data = parsed_request_data
                        # Anthropic server-side built-ins (web_search_*, computer_, ...)
                        # don't carry ``input_schema`` and the lmdeploy worker can't
                        # route them anyway — drop them before anything downstream
                        # (orig_req_body / on_request / wire forward) sees them.
                        if fmt == FMT_ANTHROPIC and "tools" in request_data:
                            filtered = _filter_anthropic_user_tools(request_data["tools"])
                            if filtered:
                                request_data["tools"] = filtered
                            else:
                                request_data.pop("tools", None)
                        orig_req_body = request_data

                        trace_enabled = _request_uses_trace_store(request_data)
                        # Accept either ``return_logprob`` (canonical) or the legacy
                        # ``logprobs`` alias when deciding whether the client wanted
                        # logprobs forwarded back.
                        orig_return_logprob = _bool_request_value(
                            request_data.get("return_logprob", request_data.get("logprobs")), False
                        )
                        orig_return_token_ids = _bool_request_value(request_data.get("return_token_ids"), False)
                        orig_return_routed_experts = _bool_request_value(
                            request_data.get("return_routed_experts"), True
                        )

                        request_state: dict[str, Any] = {}
                        prepare_start = time.perf_counter()
                        request_data = await self.on_request(
                            request_data, fmt, trace_enabled=trace_enabled, request_state=request_state
                        )
                        prepare_s = time.perf_counter() - prepare_start
                        request_is_multimodal = request_state.get("is_multimodal")
                        prepared = request_state.get("prepared")
                        request_body = json.dumps(request_data).encode("utf-8")
                except (json.JSONDecodeError, UnicodeDecodeError):
                    pass
                except _BadRequestError as exc:
                    message = f"SessionServer invalid request: {exc}"
                    get_logger().warning(message)
                    if lease is not None:
                        lease.settlement = SettlementReceipt(backend_ended=True, outcome="not_started")
                    return web.json_response(
                        _error_payload(
                            fmt, message, status=HTTPStatus.BAD_REQUEST, error_type="invalid_request_error"
                        ),
                        status=HTTPStatus.BAD_REQUEST,
                    )
                except Exception as exc:
                    message = f"SessionServer request hook failed: {type(exc).__name__}: {exc}"
                    get_logger().error(message)
                    if lease is not None:
                        # Preparation failed before any backend send.
                        lease.settlement = SettlementReceipt(backend_ended=True, outcome="not_started")
                    return web.json_response(_error_payload(fmt, message), status=500)

        trace_active = is_generation_endpoint and trace_enabled

        # Build forwarding headers, dropping original Host / Content-Length.
        forward_headers = dict(request.headers)
        forward_headers.pop("Host", None)
        forward_headers.pop("host", None)
        forward_headers.pop("Content-Length", None)
        forward_headers.pop("content-length", None)
        if fmt == FMT_ANTHROPIC:
            forward_headers["anthropic-version"] = "2023-06-01"

        # Path is forwarded verbatim — each endpoint keeps its native shape.
        target_url = f"{self.worker_base_url}/{path}"
        if request.query_string:
            target_url += f"?{request.query_string}"

        is_stream = request_data.get("stream", False) if request_data else False

        # Build the per-format stream cleaner (strips lmdeploy-injected
        # extension fields that the client didn't ask for, and removes the
        # stop word from any user-visible text).
        clean_data = (
            self._build_data_cleaner(
                fmt,
                orig_return_logprob=orig_return_logprob,
                orig_return_token_ids=orig_return_token_ids,
                orig_return_routed_experts=orig_return_routed_experts,
            )
            if is_generation_endpoint and request_data is not None
            else None
        )

        # on_request() may have awaited the prefix cache while training closed the
        # gate: an already admitted request must not start a new backend generation
        # after the SessionServer is permanently retired.
        if lease is not None and self.request_gate is not None and self.request_gate.is_closed:
            lease.settlement = SettlementReceipt(backend_ended=True, outcome="not_started_gate_closed")
            return web.json_response(_error_payload(fmt, "Agent session is retired", 410), status=410)

        forward_start = time.perf_counter()
        # Only non-stream generation takes a lease, so this timeout scope owns
        # upstream I/O and excludes downstream streaming and trace hooks.
        async with self._forwarding_client(lease if not is_stream else None, fmt=fmt) as client:
            async with client.request(
                method=request.method,
                url=target_url,
                headers=forward_headers,
                data=request_body,
                allow_redirects=lease is None,
            ) as resp:
                upstream_status = resp.status
                is_success_response = HTTPStatus.OK <= upstream_status < HTTPStatus.MULTIPLE_CHOICES
                trace_response = trace_active and is_success_response
                if is_stream:
                    response_chunks: list[bytes] = []
                    response = web.StreamResponse(
                        status=resp.status,
                        headers={
                            k: v
                            for k, v in resp.headers.items()
                            if k.lower() not in ("transfer-encoding", "content-length", "content-encoding")
                        },
                    )
                    # If the downstream client closes the socket mid-stream
                    # (e.g. AsyncAPIClient bails out on a finish_reason=='error'
                    # chunk after the prompt overflowed the session window),
                    # keep draining the upstream so the trace is still recorded
                    # in full but stop attempting to write to the closed socket.
                    try:
                        await response.prepare(request)
                    except (ConnectionError, ClientConnectionResetError):
                        client_alive = False
                    else:
                        client_alive = True
                    skip_blank_after_done = False
                    async for line in resp.content:
                        # Only retain chunks when we'll actually need to parse
                        # them for tracing; evaluate-mode requests skip this
                        # so memory does not grow with stream length.
                        if trace_response:
                            response_chunks.append(line)

                        if (
                            is_success_response
                            and clean_data is not None
                            and request_data is not None
                            and line.startswith(b"data: ")
                            and line.strip() != b"data: [DONE]"
                        ):
                            try:
                                text = line.decode("utf-8")
                                data = json.loads(text[6:])
                                if isinstance(data, dict) and not _is_error_payload(data) and clean_data(data):
                                    line = ("data: " + json.dumps(data) + "\n").encode("utf-8")
                            except Exception:
                                pass

                        # Delay [DONE] only while a training trace still needs to be exported.
                        if trace_response and skip_blank_after_done:
                            if not line.strip():
                                continue
                            skip_blank_after_done = False
                        if line.strip() == b"data: [DONE]":
                            if trace_response:
                                skip_blank_after_done = True
                                continue
                        if client_alive:
                            try:
                                await response.write(line)
                            except (ConnectionError, ClientConnectionResetError):
                                client_alive = False

                    raw_response = b"".join(response_chunks) if trace_response else b""
                else:
                    raw_response = await resp.read()
                    resp_headers = {
                        k: v
                        for k, v in resp.headers.items()
                        if k.lower() not in ("transfer-encoding", "content-length", "content-encoding")
                    }
                    parsed_non_stream: Any = None
                    parse_error: Exception | None = None
                    if is_success_response and request_data is not None and (clean_data is not None or trace_response):
                        try:
                            parsed_non_stream = json.loads(raw_response)
                        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                            parse_error = exc

        forward_s = time.perf_counter() - forward_start
        # Apply abstract on_response processing
        response_data: Optional[dict] = None
        skip_done = bool(is_stream and not trace_response)
        session_error_msg: Optional[str] = None
        if trace_response and request_data and orig_req_body is not None:
            if is_stream:
                try:
                    response_data = self._parse_stream_response(raw_response, fmt)
                    if response_data is None:
                        raise RuntimeError("Upstream SSE stream ended without a complete response.")
                except _UpstreamResponseError:
                    # An explicit upstream error is already part of the wire
                    # response. Do not wrap it in a second SessionServer error.
                    skip_done = b"data: [DONE]" not in raw_response
                except Exception as exc:
                    session_error_msg = f"SessionServer stream trace failed: {type(exc).__name__}: {exc}"
                    skip_done = True
            else:
                if parse_error is not None:
                    session_error_msg = (
                        f"SessionServer response trace failed: {type(parse_error).__name__}: {parse_error}"
                    )
                elif not isinstance(parsed_non_stream, dict):
                    session_error_msg = (
                        "SessionServer response trace failed: TypeError: "
                        f"generation response body must be a JSON object; got {type(parsed_non_stream).__name__}"
                    )
                elif not _is_error_payload(parsed_non_stream):
                    response_data = parsed_non_stream

            if response_data is not None:
                try:
                    trace_start = time.perf_counter()
                    await self.on_response(
                        response_data,
                        fmt,
                        orig_req_body,
                        lease=lease,
                        forwarded_input_ids=request_data.get("input_ids"),
                        routed_experts_start_len=request_data.get("routed_experts_start_len") or 0,
                        is_multimodal=request_is_multimodal,
                        prepared=prepared,
                    )
                    trace_s = time.perf_counter() - trace_start
                except Exception as exc:
                    session_error_msg = f"SessionServer response hook failed: {type(exc).__name__}: {exc}"

        inject_request_id = False
        if lease is not None:
            # A lease only exists for non-stream traced generation. ``response_data`` is therefore either a parsed
            # successful non-error object or None (non-2xx / error payload); entry and parsing guarantees cover the
            # streaming, HTTP-status and error-payload checks that used to be repeated here.
            complete = _extract_turn_finish_reason(response_data, fmt) is not None
            # A known pre-generation rejection is a safely ended failed attempt, not a successful trace and not an
            # ambiguous in-flight request.
            rejected_before_generation = (
                False
                if complete or upstream_status not in (HTTPStatus.BAD_REQUEST, HTTPStatus.INTERNAL_SERVER_ERROR)
                else _is_lmdeploy_pre_generation_rejection(
                    upstream_status,
                    raw_response,
                    fmt,
                    is_multimodal=(
                        request_is_multimodal
                        if request_is_multimodal is not None
                        else _is_multimodal_request(orig_req_body, fmt)
                    ),
                )
            )
            terminal = "trace_committed" if complete and not session_error_msg else "failed"
            backend_ended = complete or rejected_before_generation
            metrics = current_model_request()
            if metrics is not None:
                choices = response_data.get("choices", []) if response_data else []
                outputs = [response_data] if fmt == FMT_ANTHROPIC and response_data else choices
                output_ids = [_maybe_json_loads(part.get("output_ids")) for part in outputs]
                prompt_ids = (response_data or {}).get("prompt_token_ids") or (
                    request_data.get("input_ids") if request_data else None
                )
                metrics.data.update(
                    backend_ended=backend_ended,
                    trace_committed=terminal == "trace_committed",
                    input_tokens=len(prompt_ids) if isinstance(prompt_ids, list) else None,
                    generated_tokens=sum(len(ids) for ids in output_ids)
                    if output_ids and all(isinstance(ids, list) for ids in output_ids)
                    else None,
                    error={"code": "MODEL_RESPONSE", "phase": "model/trace", "detail": session_error_msg}
                    if session_error_msg
                    else None,
                    timing={"prepare_s": prepare_s, "forward_s": forward_s, "trace_s": trace_s},
                )
            get_logger().info(
                f"request_terminal id={lease.request_id} outcome={terminal} backend_ended={backend_ended} "
                f"session={lease.session_id} version={lease.model_step}"
            )
            # The receipt is assigned only after the terminal outcome above is handled; its presence means
            # "terminal recorded", so only the backend outcome needs to be judged by the gate.
            lease.settlement = SettlementReceipt(backend_ended=backend_ended, outcome=terminal)
            inject_request_id = terminal == "trace_committed"

        if session_error_msg:
            get_logger().error(session_error_msg)

        if is_stream:
            try:
                if client_alive:
                    if session_error_msg:
                        error_payload = _error_payload(fmt, session_error_msg)
                        error_line = "data: " + json.dumps(error_payload, ensure_ascii=False) + "\n\n"
                        # Anthropic SSE carries a named ``event: error`` line; the recorder keys on the ``data:`` JSON
                        # either way, but a real Anthropic SDK consumer needs the event name.
                        if fmt == FMT_ANTHROPIC:
                            error_line = "event: error\n" + error_line
                        await response.write(error_line.encode("utf-8"))
                        skip_done = True
                    elif trace_response and not skip_done:
                        await response.write(b"data: [DONE]\n\n")
                    await response.write_eof()
            except (ConnectionError, ClientConnectionResetError):
                pass
            return response

        final_raw_response = raw_response
        if (
            not session_error_msg
            and is_success_response
            and isinstance(parsed_non_stream, dict)
            and not _is_error_payload(parsed_non_stream)
        ):
            modified = False
            if clean_data is not None:
                try:
                    modified = bool(clean_data(parsed_non_stream))
                except Exception:
                    pass
            if inject_request_id and lease is not None:
                parsed_non_stream["id"] = lease.request_id
                modified = True
            if modified:
                final_raw_response = json.dumps(parsed_non_stream).encode("utf-8")

        if lease is not None:
            get_logger().info(
                f"request_timing id={lease.request_id} prepare_s={prepare_s:.6f} "
                f"forward_s={forward_s:.6f} trace_s={trace_s:.6f} "
                f"total_s={time.perf_counter() - request_start:.6f}"
            )

        if session_error_msg:
            return web.json_response(_error_payload(fmt, session_error_msg), status=500)

        return web.Response(status=upstream_status, headers=resp_headers, body=final_raw_response)

    async def _decode_routed_experts(self, routed_experts: Any) -> np.ndarray:
        if isinstance(routed_experts, str):
            if self._lmdeploy_actor is None:
                self._lmdeploy_actor = ray.get_actor("shared_store", namespace="lmdeploy")
            assert self._lmdeploy_actor is not None, "LMDeploy actor should be available in the shared store."
            routed_experts_data = await self._lmdeploy_actor.get.remote(routed_experts)
            return np.asarray(routed_experts_data)
        return np.asarray(routed_experts)

    def _build_data_cleaner(
        self, fmt: str, *, orig_return_logprob: bool, orig_return_token_ids: bool, orig_return_routed_experts: bool
    ):
        """Return a per-format ``data -> bool`` cleaner stripping injected
        fields."""
        drops = {
            "output_token_logprobs": not orig_return_logprob,
            "output_ids": not orig_return_token_ids,
            "prompt_token_ids": not orig_return_token_ids,
            "routed_experts": not orig_return_routed_experts,
        }
        stop_words = self._active_stop_words

        if fmt == FMT_ANTHROPIC:

            def clean(data: dict) -> bool:
                modified = False
                # Non-stream MessagesResponse and stream MessageDeltaEvent put
                # extension fields at the top level. ContentBlockDeltaEvent
                # carries output_ids/output_token_logprobs on the event itself.
                for key, drop in drops.items():
                    if drop and key in data:
                        data.pop(key)
                        modified = True
                # Stop-word scrubbing for text deltas / text content blocks.
                if stop_words:
                    delta = data.get("delta")
                    if isinstance(delta, dict) and isinstance(delta.get("text"), str):
                        delta["text"], changed = _strip_stop_words(delta["text"], stop_words)
                        if changed:
                            modified = True
                    content = data.get("content")
                    if isinstance(content, list):
                        data["content"], changed = _strip_stop_words(content, stop_words)
                        if changed:
                            modified = True
                return modified

            return clean

        # FMT_OPENAI
        def clean_openai(data: dict) -> bool:
            modified = False
            for key, drop in drops.items():
                if drop and key in data:
                    data.pop(key)
                    modified = True
                if drop:
                    for c in data.get("choices", []):
                        if key in c:
                            c.pop(key)
                            modified = True

            for c in data.get("choices", []):
                if "logprobs" in c:
                    c.pop("logprobs")
                    modified = True

            if stop_words:
                for c in data.get("choices", []):
                    msg = c.get("message")
                    if isinstance(msg, dict) and "content" in msg:
                        msg["content"], changed = _strip_stop_words(msg["content"], stop_words)
                        if changed:
                            modified = True
                    delta = c.get("delta")
                    if isinstance(delta, dict) and "content" in delta:
                        delta["content"], changed = _strip_stop_words(delta["content"], stop_words)
                        if changed:
                            modified = True

            return modified

        return clean_openai

    @staticmethod
    def _parse_stream_response(raw: bytes, fmt: str) -> Optional[dict]:
        """Parse an SSE stream and reconstruct the final response object.

        Returns ``None`` when no complete response can be reconstructed. The caller treats that as a local trace
        failure for trace-enabled requests.
        """
        text = raw.decode("utf-8", errors="replace")
        events: list[dict] = []
        saw_done = False
        for line in text.split("\n"):
            line = line.strip()
            if line == "data: [DONE]":
                saw_done = True
                continue
            if line.startswith("data: "):
                event = json.loads(line[6:])
                if _is_error_payload(event):
                    raise _UpstreamResponseError(
                        f"Upstream SSE stream returned error: {json.dumps(event, ensure_ascii=False)}"
                    )
                events.append(event)

        if not events:
            return None

        if fmt == FMT_ANTHROPIC:
            return SessionServer._parse_anthropic_stream(events)
        return SessionServer._parse_openai_stream(events, saw_done=saw_done)

    @staticmethod
    def _parse_openai_stream(events: list[dict], *, saw_done: bool) -> Optional[dict]:
        if not any(event.get("choices") for event in events):
            raise RuntimeError(f"Upstream SSE stream ended without choices: {json.dumps(events, ensure_ascii=False)}")

        message: dict[str, Any] = {"choices": [{"message": {"role": "assistant", "content": ""}}]}
        content_parts: list[str] = []
        tool_calls_map: dict[int, dict[str, Any]] = {}
        usage: dict[str, Any] = {}

        for event in events:
            if event.get("id") and "id" not in message:
                message["id"] = event["id"]
            if event.get("model"):
                message["model"] = event["model"]

            for choice in event.get("choices", []):
                if choice.get("finish_reason") == "error":
                    raise _UpstreamResponseError(
                        f"Upstream SSE choice finished with error: {json.dumps(event, ensure_ascii=False)}"
                    )
                delta = choice.get("delta", {})

                if delta.get("content"):
                    content_parts.append(delta["content"])

                if choice.get("output_ids") is not None:
                    message["choices"][0].setdefault("output_ids", []).extend(choice["output_ids"])

                if choice.get("routed_experts") is not None:
                    message["choices"][0]["routed_experts"] = choice["routed_experts"]

                if choice.get("output_token_logprobs") is not None:
                    message["choices"][0].setdefault("output_token_logprobs", []).extend(
                        choice["output_token_logprobs"]
                    )

                if delta.get("reasoning_content"):
                    assistant_msg = message["choices"][0]["message"]
                    assistant_msg["reasoning_content"] = (
                        assistant_msg.get("reasoning_content", "") + delta["reasoning_content"]
                    )

                for tc_delta in delta.get("tool_calls") or []:
                    idx = tc_delta.get("index", 0)
                    if idx not in tool_calls_map:
                        tool_calls_map[idx] = {
                            "id": tc_delta.get("id", ""),
                            "type": tc_delta.get("type", "function"),
                            "function": {"name": "", "arguments": ""},
                        }
                    tc = tool_calls_map[idx]
                    fn = tc_delta.get("function", {})
                    if fn.get("name"):
                        tc["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        tc["function"]["arguments"] += fn["arguments"]

                if choice.get("finish_reason"):
                    message["choices"][0]["finish_reason"] = choice["finish_reason"]

            if event.get("usage") is not None:
                usage = event["usage"]

        msg = message["choices"][0]["message"]
        msg["content"] = "".join(content_parts)
        if tool_calls_map:
            msg["tool_calls"] = [tool_calls_map[i] for i in sorted(tool_calls_map)]
        if usage:
            message["usage"] = usage

        assistant_choice = message["choices"][0]
        if not saw_done:
            raise RuntimeError("Upstream SSE stream ended without [DONE].")
        if not assistant_choice.get("finish_reason"):
            raise RuntimeError("Upstream SSE stream ended without terminal finish_reason.")
        if assistant_choice.get("output_ids") is None:
            raise RuntimeError("Upstream SSE stream ended without output_ids.")

        return message

    @staticmethod
    def _parse_anthropic_stream(events: list[dict]) -> Optional[dict]:
        """Aggregate Anthropic SSE events into a ``MessagesResponse``-shaped
        dict.

        Extension fields:
        - ``output_ids`` / ``output_token_logprobs`` live on each
          ``content_block_delta`` event and are concatenated in order.
        - ``routed_experts`` lives on the terminal ``message_delta`` event.

        Returns ``None`` when no ``message_stop`` was seen — that means the
        upstream stream was aborted before producing a complete turn.
        """
        message: dict[str, Any] = {"role": "assistant", "type": "message", "content": []}
        content_blocks: list[dict] = []
        current_block: Optional[dict] = None
        output_ids: list[int] = []
        output_token_logprobs: list = []
        routed_experts = None
        usage: dict[str, Any] = {}
        saw_message_stop = False

        for event in events:
            etype = event.get("type", "")

            if etype == "message_start":
                msg = event.get("message", {})
                if msg.get("id"):
                    message["id"] = msg["id"]
                if msg.get("model"):
                    message["model"] = msg["model"]
                if msg.get("usage"):
                    usage = dict(msg["usage"])
                if msg.get("role"):
                    message["role"] = msg["role"]

            elif etype == "content_block_start":
                current_block = dict(event.get("content_block") or {})

            elif etype == "content_block_delta":
                delta = event.get("delta") or {}
                dtype = delta.get("type")
                if current_block is None:
                    current_block = {}
                if dtype == "text_delta":
                    current_block.setdefault("type", "text")
                    current_block["text"] = current_block.get("text", "") + delta.get("text", "")
                elif dtype == "thinking_delta":
                    current_block.setdefault("type", "thinking")
                    current_block["thinking"] = current_block.get("thinking", "") + delta.get("thinking", "")
                elif dtype == "signature_delta":
                    current_block["signature"] = current_block.get("signature", "") + delta.get("signature", "")
                elif dtype == "input_json_delta":
                    current_block.setdefault("type", "tool_use")
                    current_block["_partial_json"] = current_block.get("_partial_json", "") + delta.get(
                        "partial_json", ""
                    )

                if event.get("output_ids"):
                    output_ids.extend(event["output_ids"])
                if event.get("output_token_logprobs"):
                    output_token_logprobs.extend(event["output_token_logprobs"])

            elif etype == "content_block_stop":
                if current_block is not None:
                    if "_partial_json" in current_block:
                        raw = current_block.pop("_partial_json")
                        try:
                            current_block["input"] = json.loads(raw) if raw else {}
                        except json.JSONDecodeError:
                            # Keep truncated arguments so trace keys match the agent transcript.
                            current_block["input"] = raw
                    content_blocks.append(current_block)
                    current_block = None

            elif etype == "message_delta":
                d = event.get("delta") or {}
                if d.get("stop_reason"):
                    message["stop_reason"] = d["stop_reason"]
                if d.get("stop_sequence") is not None:
                    message["stop_sequence"] = d["stop_sequence"]
                u = event.get("usage") or {}
                for k, v in u.items():
                    if isinstance(v, (int, float)):
                        usage[k] = usage.get(k, 0) + v
                    else:
                        usage[k] = v
                if event.get("routed_experts") is not None:
                    routed_experts = event["routed_experts"]

            elif etype == "message_stop":
                saw_message_stop = True

        if not saw_message_stop:
            return None
        if not output_ids:
            raise RuntimeError("Upstream anthropic SSE stream ended without output_ids.")

        message["content"] = content_blocks
        message["output_ids"] = output_ids
        message["output_token_logprobs"] = output_token_logprobs or None
        message["routed_experts"] = routed_experts
        if usage:
            message["usage"] = usage
        return message


class SessionServerActor:
    """Ray actor wrapper that owns one SessionServer instance."""

    def __init__(
        self,
        worker_base_url: str,
        tokenizer_path: str,
        host: str,
        port: int,
        request_timeout: float,
        enable_return_routed_experts: bool = False,
        supports_routed_experts_start_len: bool = False,
        cross_weight_update_rollout: CrossWeightUpdateRolloutConfig | None = None,
        defer_forward_timeouts: bool = False,
        observation_dir: str | None = None,
        run_id: str | None = None,
        *,
        client_max_size: int = DEFAULT_SESSION_HTTP_MAX_BODY_BYTES,
        multimodal_trace_image_token_id: int | None = None,
    ):
        self.client_max_size = validate_client_max_size(client_max_size)
        self.worker_base_url = worker_base_url
        self.tokenizer_path = tokenizer_path
        self.host = host
        self.port = port
        self.request_timeout = request_timeout
        self.enable_return_routed_experts = enable_return_routed_experts
        self.supports_routed_experts_start_len = supports_routed_experts_start_len
        self.defer_forward_timeouts = defer_forward_timeouts
        self.cross_weight_update_rollout = cross_weight_update_rollout
        self.observation_dir = observation_dir
        self.run_id = run_id
        self.multimodal_trace_image_token_id = multimodal_trace_image_token_id
        self.server: SessionServer | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    async def start(self) -> str:
        if self.server is not None:
            return self.url

        self.server = SessionServer(
            worker_base_url=self.worker_base_url,
            tokenizer_path=self.tokenizer_path,
            host=self.host,
            port=self.port,
            request_timeout=self.request_timeout,
            enable_return_routed_experts=self.enable_return_routed_experts,
            supports_routed_experts_start_len=self.supports_routed_experts_start_len,
            cross_weight_update_rollout=self.cross_weight_update_rollout,
            defer_forward_timeouts=self.defer_forward_timeouts,
            observation_dir=self.observation_dir,
            run_id=self.run_id,
            client_max_size=self.client_max_size,
            multimodal_trace_image_token_id=self.multimodal_trace_image_token_id,
        )
        await self.server.start()
        return self.server.url

    def _gate(self) -> RequestGate:
        if self.server is None or self.server.request_gate is None:
            raise RuntimeError("cross-weight-update rollout gate is not enabled")
        return self.server.request_gate

    async def request_status(self) -> dict:
        return self._gate().snapshot()

    async def finish_agent_session(self, session_id: str, timeout: float) -> None:
        await self._gate().finish_agent_session(session_id, timeout)

    async def seal_requests(self, epoch: int) -> None:
        await self._gate().seal(epoch)

    async def close_requests(self) -> None:
        await self._gate().close()

    async def drain_requests(self, timeout: float) -> dict:
        return await self._gate().drain(timeout)

    async def confirm_offload(self, epoch: int) -> None:
        await self._gate().confirm_offload(epoch)

    async def install_request_version(self, epoch: int, model_step: int) -> None:
        await self._gate().install_version(epoch, model_step)

    async def reopen_requests(self, epoch: int) -> None:
        await self._gate().reopen(epoch)

    async def stop(self) -> None:
        if self.server is not None:
            await self.server.stop()
            self.server = None
        runtime = current_trace_runtime()
        if runtime is not None and runtime.mode == "inherited":
            # The rollout worker kills this actor after stop returns. Drain its trace queue here.
            await asyncio.to_thread(close_trace)
