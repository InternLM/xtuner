"""OpenAI / Anthropic 协议边界：路径分类、请求转换、终态与 logprob 校验、流式解析与假 SSE。

不依赖 Ray / aiohttp / TraceStore；SessionServer 只做代理、门控与 2-RPC 编排。
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Callable, Literal

from .multimodal import collect_image_data, image_trace_metadata
from .turn_codec import strip_stop_words


FMT_OPENAI = "openai"
FMT_ANTHROPIC = "anthropic"

# 单一真源（J-02）：pause_turn 不在白名单内，前后端终态判定从同一映射表派生。
ANTHROPIC_FINISH_MAP: dict[str, Literal["stop", "length"]] = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "tool_use": "stop",
    "max_tokens": "length",
}
ANTHROPIC_COMPLETE_TURN_STOP_REASONS = frozenset(ANTHROPIC_FINISH_MAP)
OPENAI_FINISH_MAP: dict[str, Literal["stop", "length"]] = {
    "stop": "stop",
    "tool_calls": "stop",
    "function_call": "stop",
    "length": "length",
}
COMPLETE_TURN_FINISH_REASONS = frozenset(OPENAI_FINISH_MAP)

SESSION_SERVER_ONLY_KEYS = frozenset({"session_id", "_xt_request_id", "_xt_model_step"})
_WORKER_REQUEST_DROP_KEYS = SESSION_SERVER_ONLY_KEYS | frozenset(
    {"input_ids", "logprobs", "top_logprobs", "routed_experts_start_len", "image_data"}
)

logger = logging.getLogger(__name__)


class BadRequestError(ValueError):
    """客户端请求校验失败，映射为 HTTP 400。"""


class UpstreamResponseError(RuntimeError):
    """上游显式返回的错误响应。"""


def normalize_path(req_path: str) -> str:
    """返回去掉查询串并带前导斜杠的路径。"""
    return "/" + req_path.split("?", 1)[0].lstrip("/")


def is_generation_endpoint(method: str, req_path: str) -> bool:
    """该请求是否经过 SessionServer 的生成钩子。"""
    path = normalize_path(req_path)
    return method.upper() == "POST" and (path.endswith("/v1/messages") or path.endswith("/v1/chat/completions"))


def detect_format(req_path: str) -> str:
    path = normalize_path(req_path)
    if path.endswith("/messages") or "/v1/messages" in path:
        return FMT_ANTHROPIC
    return FMT_OPENAI


def is_error_payload(payload: dict) -> bool:
    return payload.get("error") is not None or payload.get("type") == "error" or payload.get("object") == "error"


def bool_request_value(value: Any, default: bool = False) -> bool:
    """把请求体中的开关字段按 lmdeploy 语义转成 bool。"""
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() not in {"", "0", "false", "no", "off"}
    return bool(value)


def request_uses_trace_store(req_body: dict) -> bool:
    """请求是否驱动 trace_store / TITO 路径；评估模式显式传 return_token_ids=False。"""
    if req_body.get("session_id") is None or "messages" not in req_body:
        return False
    return bool_request_value(req_body.get("return_token_ids"), True)


def error_payload(fmt: str, message: str, status: int = 500, error_type: str = "internal_server_error") -> dict:
    """按调用方协议输出错误信封：Anthropic 顶层 type=error，OpenAI object=error。"""
    if fmt == FMT_ANTHROPIC:
        return {"type": "error", "error": {"type": error_type, "message": message}}
    return {"message": message, "type": error_type, "code": status, "object": "error"}


def resolve_render_options(body: dict, fmt: str) -> dict:
    """三类 TITO 边界统一使用原生模板语义，不注入 reasoning_effort。"""
    if fmt == FMT_ANTHROPIC:
        thinking = body.get("thinking")
        return {"enable_thinking": thinking.get("type") != "disabled"} if isinstance(thinking, dict) else {}
    raw_kwargs = body.get("chat_template_kwargs")
    if raw_kwargs is not None and not isinstance(raw_kwargs, dict):
        raise BadRequestError("chat_template_kwargs must be a JSON object")
    return dict(raw_kwargs or {})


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
        r"multimodal input is not supported by this model\.?",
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


def count_anthropic_image_blocks(messages: Any) -> int:
    """统计原始 Anthropic 消息中的显式 image 块（含 tool_result 内嵌）。"""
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


def is_multimodal_request(req_body: dict | None, fmt: str) -> bool:
    """原始请求载荷是否包含多模态内容块。"""
    if not isinstance(req_body, dict):
        return False
    messages = req_body.get("messages")
    if not isinstance(messages, list):
        return False
    if fmt == FMT_ANTHROPIC:
        return count_anthropic_image_blocks(messages) > 0
    return any(
        isinstance(block, dict) and block.get("type") in {"image_url", "image", "video", "video_url"}
        for msg in messages
        if isinstance(msg, dict) and isinstance(msg.get("content"), list)
        for block in msg["content"]
    )


def is_lmdeploy_pre_generation_rejection(
    status: int,
    body: bytes,
    fmt: str = FMT_OPENAI,
    *,
    is_multimodal: bool = False,
) -> bool:
    """识别已证明发生在引擎生成之前的 LMDeploy 错误，未知错误保持 fail-closed。"""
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


def is_complete_turn(response: dict | None, fmt: str = FMT_OPENAI) -> bool:
    """解析出的非流式响应是否为一次成功完整轮次；由单一终态映射表派生。"""
    if not isinstance(response, dict):
        return False
    if fmt == FMT_ANTHROPIC:
        return (
            response.get("type") == "message" and response.get("stop_reason") in ANTHROPIC_COMPLETE_TURN_STOP_REASONS
        )
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    return all(
        isinstance(choice, dict) and choice.get("finish_reason") in COMPLETE_TURN_FINISH_REASONS for choice in choices
    )


def extract_turn_finish_reason(response: dict | None, fmt: str) -> Literal["stop", "length"] | None:
    """按协议映射把成功终态归一化为 stop / length；错误载荷与非完整终态返回 None。"""
    if not isinstance(response, dict) or is_error_payload(response):
        return None
    if fmt == FMT_ANTHROPIC:
        reason = response.get("stop_reason")
        return ANTHROPIC_FINISH_MAP.get(reason) if isinstance(reason, str) else None
    if not is_complete_turn(response, fmt):
        return None
    return "length" if any(choice["finish_reason"] == "length" for choice in response["choices"]) else "stop"


def extract_output_logprobs(output_token_logprobs: Any, output_token_ids: list[int]) -> tuple[float, ...]:
    """按 I7 严格校验 ``[logprob, token_id]`` 二元组；0-token 空回复返回 ()。"""
    if not output_token_ids:
        return ()
    if not isinstance(output_token_logprobs, list):
        raise RuntimeError(
            "SessionServer response has no output_token_logprobs; "
            "the return_logprob protocol is required for training traces."
        )
    if len(output_token_logprobs) != len(output_token_ids):
        raise RuntimeError(
            "SessionServer response has mismatched output_token_logprobs: "
            f"output_ids_len={len(output_token_ids)}, logprob_ids_len={len(output_token_logprobs)}"
        )
    logprobs: list[float] = []
    for item, expected_tid in zip(output_token_logprobs, output_token_ids):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise RuntimeError(f"SessionServer response has malformed output_token_logprobs entry: {item!r}")
        lp, tid = item
        if isinstance(tid, bool) or not isinstance(tid, int) or tid != expected_tid:
            raise RuntimeError(
                "SessionServer response has mismatched output_token_logprobs: "
                f"expected token_id={expected_tid}, got {tid!r}"
            )
        if isinstance(lp, bool) or not isinstance(lp, (int, float)):
            raise RuntimeError(f"SessionServer response has malformed output_token_logprobs entry: {item!r}")
        lp_val = float(lp)
        if not math.isfinite(lp_val):
            raise RuntimeError(f"SessionServer response has non-finite output_token_logprobs: {lp!r}")
        logprobs.append(lp_val)
    return tuple(logprobs)


def _filter_anthropic_user_tools(tools) -> list | None:
    """丢弃无 ``input_schema`` 的 Anthropic 服务端内置工具（worker 也无法路由）。"""
    if tools is None:
        return None
    if not isinstance(tools, list):
        return tools
    kept = [t for t in tools if isinstance(t, dict) and "input_schema" in t]
    if len(kept) != len(tools):
        dropped = [t.get("type") or t.get("name") for t in tools if t not in kept]
        logger.debug(f"Dropped {len(tools) - len(kept)} anthropic server-side tool(s): {dropped}")
    return kept


def _maybe_json_loads(value: Any) -> Any:
    """解析 JSON 字符串；失败时保留原始值。"""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _normalize_tool_call_arguments(messages) -> None:
    """原地把 ``tool_calls[].function.arguments`` 的合法 JSON 字符串解析为结构化值。"""
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        for tool_call in msg.get("tool_calls") or []:
            if not isinstance(tool_call, dict):
                continue
            function = tool_call.get("function")
            if isinstance(function, dict) and "arguments" in function:
                function["arguments"] = _maybe_json_loads(function["arguments"])


def anthropic_request_to_openai(
    req_body: dict, *, merge_inline_system: bool = False
) -> tuple[list[dict], list[dict] | None]:
    """Anthropic 请求体转 OpenAI messages/tools，复用 lmdeploy adapter 保持块语义一致。"""
    from lmdeploy.serve.anthropic.adapter import MessagesRequest, to_openai_messages, to_openai_tools

    payload = dict(req_body)
    if "tools" in payload:
        filtered = _filter_anthropic_user_tools(payload["tools"])
        if filtered:
            payload["tools"] = filtered
        else:
            payload.pop("tools")
    req = MessagesRequest.model_validate(payload)
    messages = to_openai_messages(req, merge_inline_system=merge_inline_system)
    converted_tools = to_openai_tools(req.tools)
    tools = [tool.model_dump() for tool in converted_tools] if converted_tools else None
    _normalize_tool_call_arguments(messages)
    return messages, tools


def anthropic_single_assistant_to_openai(worker_resp: dict[str, Any]) -> dict[str, Any]:
    """O(1) 只转换本轮 Anthropic 响应块为单条 OpenAI assistant 消息，不重转历史。"""
    blocks = worker_resp.get("content")
    if isinstance(blocks, str):
        return {"role": "assistant", "content": blocks}
    if not isinstance(blocks, list):
        blocks = []

    content_parts: list[dict[str, Any]] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for block in blocks:
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            text = block.get("text")
            if text:
                content_parts.append({"type": "text", "text": text})
        elif block_type == "thinking":
            thinking = block.get("thinking")
            if thinking is not None:
                if not isinstance(thinking, str):
                    raise ValueError("Anthropic thinking block text must be a string")
                reasoning_parts.append(thinking)
        elif block_type == "tool_use":
            tool_id = block.get("id")
            name = block.get("name")
            if not tool_id or not name:
                raise ValueError(f"tool_use block missing id/name: {block}")
            raw_input = block.get("input")
            if isinstance(raw_input, str):
                # 流式截断的 tool_use input 保留原始字符串，供 harness transcript 严格匹配。
                arguments: Any = raw_input
            else:
                try:
                    arguments = json.dumps(raw_input or {})
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid tool_use input: {exc}") from exc
            tool_calls.append(
                {
                    "id": tool_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )

    message: dict[str, Any] = {"role": "assistant"}
    if reasoning_parts:
        message["reasoning_content"] = "".join(reasoning_parts)
    if tool_calls:
        message["tool_calls"] = tool_calls
        _normalize_tool_call_arguments([message])
    if content_parts:
        if len(content_parts) == 1 and content_parts[0]["type"] == "text":
            message["content"] = content_parts[0]["text"]
        else:
            message["content"] = content_parts
    if not any(key in message for key in ("content", "tool_calls", "reasoning_content")):
        return {"role": "assistant", "content": ""}
    return message


def build_worker_request(
    req_body: dict,
    *,
    fmt: str | None = None,
    enable_return_routed_experts: bool = False,
    supports_routed_experts_start_len: bool = False,
    routed_experts_prefix_len: int = 0,
    force_non_stream: bool = False,
    **extra: Any,
) -> dict:
    """构造 trace 路径的 worker 请求：剥离客户端字段并注入 raw input_ids 与增量 R3 偏移。"""
    worker_req = {
        **{k: v for k, v in req_body.items() if k not in _WORKER_REQUEST_DROP_KEYS},
        "return_token_ids": True,
        "return_routed_experts": enable_return_routed_experts,
        "return_logprob": True,
        "include_stop_str_in_output": True,
        **extra,
    }
    if force_non_stream:
        worker_req["stream"] = False
    if supports_routed_experts_start_len and enable_return_routed_experts and routed_experts_prefix_len > 0:
        # Full responses are shifted by one dummy row below; start at prefix_len - 1.
        start_len = max(routed_experts_prefix_len - 1, 0)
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


def build_passthrough_request(req_body: dict, *, enable_return_routed_experts: bool = False) -> dict:
    """构造 trace 关闭时的透传请求：仅做参数名与引擎能力清理。"""
    worker_req = {
        k: v for k, v in req_body.items() if k not in SESSION_SERVER_ONLY_KEYS | {"routed_experts_start_len"}
    }
    if "logprobs" in worker_req:
        worker_req.setdefault("return_logprob", worker_req.pop("logprobs"))
    if not bool_request_value(worker_req.get("return_logprob"), False):
        worker_req.pop("top_logprobs", None)
        worker_req["return_logprob"] = False
    worker_req["return_token_ids"] = False
    if enable_return_routed_experts:
        worker_req.setdefault("return_routed_experts", True)
    else:
        # Engines started without routed experts reject the flag with HTTP 400.
        worker_req["return_routed_experts"] = False
    return worker_req


def build_data_cleaner(
    fmt: str,
    *,
    orig_return_logprob: bool,
    orig_return_token_ids: bool,
    orig_return_routed_experts: bool,
    stop_words: tuple[str, ...],
) -> Callable[[dict], bool]:
    """按协议构造响应清洗器：剥离客户端未请求的注入字段并去除尾部停机符。"""
    drops = {
        "output_token_logprobs": not orig_return_logprob,
        "output_ids": not orig_return_token_ids,
        "prompt_token_ids": not orig_return_token_ids,
        "routed_experts": not orig_return_routed_experts,
    }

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
                    delta["text"], changed = strip_stop_words(delta["text"], stop_words)
                    if changed:
                        modified = True
                content = data.get("content")
                if isinstance(content, list):
                    data["content"], changed = strip_stop_words(content, stop_words)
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
                for choice in data.get("choices", []):
                    if key in choice:
                        choice.pop(key)
                        modified = True

        for choice in data.get("choices", []):
            if "logprobs" in choice:
                choice.pop("logprobs")
                modified = True

        if stop_words:
            for choice in data.get("choices", []):
                msg = choice.get("message")
                if isinstance(msg, dict) and "content" in msg:
                    msg["content"], changed = strip_stop_words(msg["content"], stop_words)
                    if changed:
                        modified = True
                delta = choice.get("delta")
                if isinstance(delta, dict) and "content" in delta:
                    delta["content"], changed = strip_stop_words(delta["content"], stop_words)
                    if changed:
                        modified = True

        return modified

    return clean_openai


def parse_stream_response(raw: bytes, fmt: str) -> dict | None:
    """解析 SSE 流并重建最终响应对象；无法完整重建时返回 None。"""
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
            if is_error_payload(event):
                raise UpstreamResponseError(
                    f"Upstream SSE stream returned error: {json.dumps(event, ensure_ascii=False)}"
                )
            events.append(event)

    if not events:
        return None

    if fmt == FMT_ANTHROPIC:
        return parse_anthropic_stream(events)
    return parse_openai_stream(events, saw_done=saw_done)


def parse_openai_stream(events: list[dict], *, saw_done: bool) -> dict | None:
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
                raise UpstreamResponseError(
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
                message["choices"][0].setdefault("output_token_logprobs", []).extend(choice["output_token_logprobs"])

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


def parse_anthropic_stream(events: list[dict]) -> dict | None:
    """聚合 Anthropic SSE 事件为 MessagesResponse 形状，保留截断工具参数原文。"""
    message: dict[str, Any] = {"role": "assistant", "type": "message", "content": []}
    content_blocks: list[dict] = []
    current_block: dict | None = None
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
                current_block["_partial_json"] = current_block.get("_partial_json", "") + delta.get("partial_json", "")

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


def wrap_fake_sse(worker_resp: dict[str, Any], *, fmt: str) -> list[bytes]:
    """把非流式后端响应封装为标准 SSE 帧，供 stream=True 客户端消费。"""
    if fmt == FMT_ANTHROPIC:
        return _anthropic_fake_sse(worker_resp)
    return _openai_fake_sse(worker_resp)


def _openai_fake_sse(worker_resp: dict[str, Any]) -> list[bytes]:
    choices = worker_resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        raise RuntimeError("Backend OpenAI response has no choices")
    choice = choices[0]
    raw_message = choice.get("message")
    message: dict[str, Any] = raw_message if isinstance(raw_message, dict) else {}
    base = {
        "id": worker_resp.get("id", "chatcmpl-fake"),
        "object": "chat.completion.chunk",
        "created": worker_resp.get("created", 0),
        "model": worker_resp.get("model", ""),
    }

    def frame(
        delta: dict[str, Any], finish_reason: Any = None, *, extra_choice: dict[str, Any] | None = None
    ) -> bytes:
        payload_choice: dict[str, Any] = {
            "index": choice.get("index", 0),
            "delta": delta,
            "finish_reason": finish_reason,
        }
        if extra_choice:
            payload_choice.update(extra_choice)
        payload = {**base, "choices": [payload_choice]}
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()

    deltas: list[dict[str, Any]] = []
    reasoning = message.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        deltas.append({"reasoning_content": reasoning})
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"
        )
    if isinstance(content, str) and content:
        deltas.append({"content": content})
    tool_calls = message.get("tool_calls") or []
    for index, tool_call in enumerate(tool_calls):
        if not isinstance(tool_call, dict):
            continue
        raw_function = tool_call.get("function")
        function: dict[str, Any] = raw_function if isinstance(raw_function, dict) else {}
        arguments = function.get("arguments", "")
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments if arguments is not None else {}, ensure_ascii=False)
        deltas.append(
            {
                "tool_calls": [
                    {
                        "index": index,
                        "id": tool_call.get("id", ""),
                        "type": tool_call.get("type", "function"),
                        "function": {"name": function.get("name", ""), "arguments": arguments},
                    }
                ]
            }
        )
    if not deltas:
        deltas.append({"content": ""})
    deltas[0] = {"role": "assistant", **deltas[0]}

    frames = [frame(delta) for delta in deltas]
    finish_reason = choice.get("finish_reason") or ("tool_calls" if tool_calls else "stop")
    extra_choice = {
        key: choice[key]
        for key in ("output_ids", "output_token_logprobs", "routed_experts")
        if choice.get(key) is not None
    }
    frames.append(frame({}, finish_reason, extra_choice=extra_choice))
    frames.append(b"data: [DONE]\n\n")
    return frames


def _anthropic_fake_sse(worker_resp: dict[str, Any]) -> list[bytes]:
    blocks = worker_resp.get("content")
    if not isinstance(blocks, list):
        blocks = []
    raw_usage = worker_resp.get("usage")
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    start_usage = dict(usage)
    start_usage.setdefault("input_tokens", 0)
    start_usage["output_tokens"] = 0
    events: list[tuple[str, dict[str, Any]]] = [
        (
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": worker_resp.get("id", "msg_fake"),
                    "type": "message",
                    "role": "assistant",
                    "model": worker_resp.get("model", ""),
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": start_usage,
                },
            },
        )
    ]

    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        block_type = block.get("type")
        if block_type == "text":
            events.append(
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
                )
            )
            events.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "text_delta", "text": block.get("text", "")},
                    },
                )
            )
        elif block_type == "thinking":
            events.append(
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                )
            )
            events.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {"type": "thinking_delta", "thinking": block.get("thinking", "")},
                    },
                )
            )
            signature = block.get("signature")
            if isinstance(signature, str) and signature:
                events.append(
                    (
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": index,
                            "delta": {"type": "signature_delta", "signature": signature},
                        },
                    )
                )
        elif block_type == "tool_use":
            events.append(
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": index,
                        "content_block": {
                            "type": "tool_use",
                            "id": block.get("id", ""),
                            "name": block.get("name", ""),
                            "input": {},
                        },
                    },
                )
            )
            events.append(
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": index,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": json.dumps(block.get("input") or {}, ensure_ascii=False),
                        },
                    },
                )
            )
        else:
            events.append(
                (
                    "content_block_start",
                    {"type": "content_block_start", "index": index, "content_block": dict(block)},
                )
            )
        events.append(("content_block_stop", {"type": "content_block_stop", "index": index}))

    output_ids = worker_resp.get("output_ids")
    output_logprobs = worker_resp.get("output_token_logprobs")
    if output_ids is not None or output_logprobs is not None:
        for event_name, payload in reversed(events):
            if event_name == "content_block_delta":
                if output_ids is not None:
                    payload["output_ids"] = output_ids
                if output_logprobs is not None:
                    payload["output_token_logprobs"] = output_logprobs
                break

    delta_payload: dict[str, Any] = {
        "type": "message_delta",
        "delta": {
            "stop_reason": worker_resp.get("stop_reason"),
            "stop_sequence": worker_resp.get("stop_sequence"),
        },
        "usage": {"output_tokens": usage.get("output_tokens", 0)},
    }
    if worker_resp.get("routed_experts") is not None:
        delta_payload["routed_experts"] = worker_resp["routed_experts"]
    events.append(("message_delta", delta_payload))
    events.append(("message_stop", {"type": "message_stop"}))

    return [
        f"event: {event_name}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()
        for event_name, payload in events
    ]


@dataclass(frozen=True, slots=True)
class CanonicalTurnRequest:
    """规范化后的请求形态（OpenAI messages + 内嵌媒体载荷）。"""

    session_id: str
    fmt: str
    messages: list[dict[str, Any]]
    tools: Any
    template_args: dict[str, Any]
    media_keys: tuple[str, ...]
    media_data: tuple[Any, ...]
    client_stream: bool
    raw_body: dict[str, Any]


@dataclass(frozen=True, slots=True)
class AssistantTurnArtifact:
    """一次后端响应轮的不可变校验产物（fail-closed）。"""

    assistant_message: dict[str, Any]
    output_ids: tuple[int, ...]
    output_logprobs: tuple[float, ...]
    finish_reason: Literal["stop", "length"] | None
    tool_call_count: int
    raw_routed_experts: Any | None


class ProtocolAdapter:
    """OpenAI / Anthropic 协议壳：请求归一化、响应提取与假 SSE。"""

    def __init__(
        self,
        *,
        merge_anthropic_system: bool = False,
        enable_return_routed_experts: bool = False,
        supports_routed_experts_start_len: bool = False,
    ) -> None:
        self.merge_anthropic_system = merge_anthropic_system
        self.enable_return_routed_experts = enable_return_routed_experts
        self.supports_routed_experts_start_len = supports_routed_experts_start_len

    def parse_request(
        self,
        req_body: dict[str, Any],
        *,
        fmt: str,
        merge_anthropic_system: bool = False,
    ) -> CanonicalTurnRequest:
        """归一化 OpenAI 或 Anthropic 请求为 CanonicalTurnRequest。"""
        if not isinstance(req_body, dict):
            raise BadRequestError("Request body must be a JSON object")
        raw_messages = req_body.get("messages")
        if not isinstance(raw_messages, list):
            raise BadRequestError("Request body must contain a messages list")
        session_id = req_body.get("session_id")
        if session_id is None:
            raise BadRequestError("Request body must contain session_id")

        if fmt == FMT_ANTHROPIC:
            messages, tools = anthropic_request_to_openai(
                req_body,
                merge_inline_system=merge_anthropic_system or self.merge_anthropic_system,
            )
        else:
            messages, tools = list(raw_messages), req_body.get("tools")
        media_data = tuple(collect_image_data(messages))
        media_keys: tuple[str, ...] = ()
        if media_data:
            _, keys = image_trace_metadata(messages)
            media_keys = tuple(keys)
        return CanonicalTurnRequest(
            session_id=str(session_id),
            fmt=fmt,
            messages=messages,
            tools=tools,
            template_args=resolve_render_options(req_body, fmt),
            media_keys=media_keys,
            media_data=media_data,
            client_stream=bool(req_body.get("stream", False)),
            raw_body=req_body,
        )

    def extract_assistant_turn(
        self,
        worker_resp: dict[str, Any],
        *,
        fmt: str,
        strip_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        require_complete_finish: bool = True,
    ) -> AssistantTurnArtifact:
        """提取本轮 assistant 消息与采样字段；Anthropic 仅转换单条消息。"""
        if fmt == FMT_ANTHROPIC:
            raw_reason: Any = worker_resp.get("stop_reason")
            assistant_msg = anthropic_single_assistant_to_openai(worker_resp)
            output_ids = worker_resp.get("output_ids")
            raw_lps = worker_resp.get("output_token_logprobs")
            raw_routes = worker_resp.get("routed_experts")
        else:
            choices = worker_resp.get("choices") or []
            if not choices:
                raise RuntimeError("Backend OpenAI response has no choices")
            choice = choices[0] if isinstance(choices[0], dict) else {}
            raw_reason = [c.get("finish_reason") if isinstance(c, dict) else None for c in choices]
            message = choice.get("message")
            if not isinstance(message, dict):
                raise RuntimeError("Backend OpenAI response choice has no message")
            assistant_msg = message
            output_ids = choice.get("output_ids")
            raw_lps = choice.get("output_token_logprobs")
            raw_routes = choice.get("routed_experts")

        finish = extract_turn_finish_reason(worker_resp, fmt)
        if require_complete_finish and finish is None:
            raise RuntimeError(f"Backend returned an unsuccessful generation terminal: {raw_reason}")
        if not isinstance(output_ids, list):
            raise RuntimeError("SessionServer response has no output_ids")
        output_logprobs = extract_output_logprobs(raw_lps, output_ids)
        if strip_fn is not None:
            assistant_msg = strip_fn(assistant_msg)
        return AssistantTurnArtifact(
            assistant_message=assistant_msg,
            output_ids=tuple(output_ids),
            output_logprobs=output_logprobs,
            finish_reason=finish,
            tool_call_count=len(assistant_msg.get("tool_calls") or ()),
            raw_routed_experts=raw_routes,
        )

    def build_worker_request(
        self,
        req: CanonicalTurnRequest,
        *,
        input_ids: list[int],
        force_non_stream: bool = True,
        **extra: Any,
    ) -> dict[str, Any]:
        """构造 trace 路径 worker 请求；可透传额外字段（含显式 R3 偏移）。"""
        return build_worker_request(
            req.raw_body,
            fmt=req.fmt,
            enable_return_routed_experts=self.enable_return_routed_experts,
            supports_routed_experts_start_len=self.supports_routed_experts_start_len,
            force_non_stream=force_non_stream,
            input_ids=input_ids,
            messages=[],
            **extra,
        )

    def build_passthrough_request(self, req: CanonicalTurnRequest) -> dict[str, Any]:
        """构造 trace 关闭时的透传请求。"""
        return build_passthrough_request(
            req.raw_body,
            enable_return_routed_experts=self.enable_return_routed_experts,
        )

    def wrap_fake_sse(self, worker_resp: dict[str, Any], *, fmt: str) -> list[bytes]:
        """把非流式后端响应封装为 SSE 帧。"""
        return wrap_fake_sse(worker_resp, fmt=fmt)
