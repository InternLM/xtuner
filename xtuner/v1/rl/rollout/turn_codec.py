"""模型族 chat template、停机符边界与多模态占位编解码层（TurnCodec）。

集中隐藏模板渲染、stop token 去重、并行 tool_result 排序探针与多模态 TITO 占位折叠； 不依赖 Ray / aiohttp，供 SessionServer 与后续森林链路共用。
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, Sequence

from jinja2 import TemplateError

from xtuner.v1.data_proto.messages.glm53_chat import sort_tool_messages

from .chat_template import canonicalize_messages_for_chat_template
from .multimodal import collapse_image_token_spans, image_token_spans


_MAX_STOP_PROBE_CACHE = 256


@dataclass(frozen=True, slots=True)
class EncodedDelta:
    """单轮新增上下文的编码结果（对应 TurnNode.prompt_delta_ids 与媒体载荷）。"""

    token_ids: tuple[int, ...]
    messages: tuple[dict[str, Any], ...]
    media_keys: tuple[str, ...]
    media_data: tuple[Any, ...]


class TurnCodec:
    """将结构化消息编码为真实增量 token_ids，绝不重分词父节点已采样 token（I1）。"""

    def __init__(
        self,
        tokenizer: Any,
        *,
        tokenizer_path: str | None = None,
        stop_words: tuple[str, ...] | None = None,
        multimodal_trace_image_token_id: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.multimodal_trace_image_token_id = multimodal_trace_image_token_id
        # 显式传入 stop_words 时完全按调用方配置；否则对齐现网解析 eos_token 与 generation_config。
        self.stop_words = resolve_stop_words(tokenizer_path, tokenizer) if stop_words is None else tuple(stop_words)
        # 按 (last_tok_str, has_tool_calls, has_tools, template_args_json) 缓存模板尾停机符探针结果，
        # 避免每轮 commit 重复渲染百轮全历史；有界 LRU 防动态 chat_template_kwargs 导致缓存无限增长。
        # 事件循环主线程（同步快路径）与 to_thread 工作线程共享该缓存，复合读写必须持锁防 TOCTOU。
        self._shared_stop_probe_lock = threading.Lock()
        self._shared_stop_probe_cache: OrderedDict[tuple[str, bool, bool, str], bool] = OrderedDict()

    @cached_property
    def reorders_parallel_tool_results(self) -> bool:
        """探测模板是否按前置 tool_calls 重排连续 tool 结果（对齐 GLM can_sort 规则）。"""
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

    def normalize_incoming_messages(
        self, messages: list[dict[str, Any]], *, reorder_tool_results: bool = True
    ) -> list[dict[str, Any]]:
        """只读归一化客户端历史：剥离 assistant 尾停机符，并按模板约定排序并行 tool_result。"""
        cleaned = [
            self._strip_assistant_tail(msg) if isinstance(msg, dict) and msg.get("role") == "assistant" else msg
            for msg in messages
        ]
        # 仅模板本身会重排并行 tool_result 时才提前排序，避免无排序模板的提示词顺序被改写。
        if reorder_tool_results and self.reorders_parallel_tool_results:
            return sort_tool_messages(cleaned)
        return cleaned

    def strip_stop_words(self, content: Any) -> tuple[Any, bool]:
        """剥离任意消息内容尾部的连续停机符，返回只读替换结果。"""
        return strip_stop_words(content, self.stop_words)

    def strip_assistant_response(self, assistant_msg: dict[str, Any]) -> dict[str, Any]:
        """剥离单条助手响应尾部跨 block 连续停机符（不修改入参）。"""
        return self._strip_assistant_tail(assistant_msg)

    def trailing_special_token_text(
        self,
        output_ids: Sequence[int],
        finish_reason: Literal["stop", "length"] | None,
    ) -> str:
        """返回正常 stop 终态末尾特殊停机符的文本；不满足条件时返回空串。"""
        if finish_reason != "stop" or not output_ids or not hasattr(self.tokenizer, "decode"):
            return ""
        last_token_id = output_ids[-1]
        # 图像占位符不是停机符，避免把多模态占位误当文本去重。
        if last_token_id == self.multimodal_trace_image_token_id:
            return ""
        last_tok_str = self.tokenizer.decode([last_token_id], skip_special_tokens=False)
        if not isinstance(last_tok_str, str) or not last_tok_str.strip():
            return ""
        special_ids = getattr(self.tokenizer, "all_special_ids", ()) or ()
        is_special = last_token_id in special_ids or (last_tok_str.startswith("<|") and last_tok_str.endswith("|>"))
        if not is_special:
            return ""
        return last_tok_str

    def shared_stop_text(
        self,
        output_ids: Sequence[int],
        finish_reason: Literal["stop", "length"] | None,
        rendered_prompt: str | None = None,
    ) -> str:
        """返回本轮以特殊停机符结束且模板未渲染时的共享停机符文本，供下轮 delta 去重。"""
        last_tok_str = self.trailing_special_token_text(output_ids, finish_reason)
        if not last_tok_str:
            return ""
        # 模板已把该停机符渲染进 prompt 时无需再去重，否则会误删后续文本。
        if rendered_prompt is not None and rendered_prompt.endswith(last_tok_str):
            return ""
        return last_tok_str

    def _probe_template_ends_with_stop(
        self,
        *,
        last_tok_str: str,
        messages: Sequence[dict[str, Any]],
        tools: Any,
        template_args: dict[str, Any],
    ) -> bool | None:
        """用极短 2 条探针消息检测模板是否已渲染该尾停机符，异常或不可缓存时返回 None 走全量回退。"""
        if not messages or not isinstance(messages[-1], dict) or messages[-1].get("role") != "assistant":
            return None
        try:
            args_key = json.dumps(template_args, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            return None
        has_tool_calls = bool(messages[-1].get("tool_calls"))
        has_tools = bool(tools)
        cache_key = (last_tok_str, has_tool_calls, has_tools, args_key)
        with self._shared_stop_probe_lock:
            cached = self._shared_stop_probe_cache.get(cache_key)
            if cached is not None:
                self._shared_stop_probe_cache.move_to_end(cache_key)
                return cached

        if has_tool_calls:
            probe_assistant: dict[str, Any] = {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_0", "type": "function", "function": {"name": "f", "arguments": {}}}],
            }
        else:
            probe_assistant = {"role": "assistant", "content": "__XTUNER_STOP_PROBE__"}
        probe_messages = [{"role": "user", "content": "__XTUNER_STOP_PROBE__"}, probe_assistant]
        probe_tools = (
            [
                {
                    "type": "function",
                    "function": {
                        "name": "f",
                        "description": "",
                        "parameters": {"type": "object", "properties": {}},
                    },
                }
            ]
            if has_tools
            else None
        )
        try:
            rendered = self.render_messages(
                probe_messages, tools=probe_tools, template_args=template_args, add_generation_prompt=False
            )
        except Exception:
            return None
        if not isinstance(rendered, str):
            return None
        ends_with = rendered.endswith(last_tok_str)
        with self._shared_stop_probe_lock:
            self._shared_stop_probe_cache[cache_key] = ends_with
            self._shared_stop_probe_cache.move_to_end(cache_key)
            while len(self._shared_stop_probe_cache) > _MAX_STOP_PROBE_CACHE:
                self._shared_stop_probe_cache.popitem(last=False)
        return ends_with

    def compute_shared_stop_text(
        self,
        *,
        messages: Sequence[dict[str, Any]],
        tools: Any,
        template_args: dict[str, Any],
        output_ids: Sequence[int],
        finish_reason: Literal["stop", "length"] | None,
        rendered_prompt: str | None = None,
    ) -> str:
        """按需判定共享停机符：优先走已渲染文本与缓存 2 消息探针，异常时回退全历史渲染。"""
        last_tok_str = self.trailing_special_token_text(output_ids, finish_reason)
        if not last_tok_str:
            return ""
        if rendered_prompt is not None:
            return "" if rendered_prompt.endswith(last_tok_str) else last_tok_str
        ends_with = self._probe_template_ends_with_stop(
            last_tok_str=last_tok_str,
            messages=messages,
            tools=tools,
            template_args=template_args,
        )
        if ends_with is not None:
            return "" if ends_with else last_tok_str
        rendered_prompt = self.render_messages(
            list(messages), tools=tools, template_args=template_args, add_generation_prompt=False
        )
        if rendered_prompt.endswith(last_tok_str):
            return ""
        return last_tok_str

    def cached_shared_stop_text(
        self,
        *,
        assistant_msg: dict[str, Any],
        tools: Any,
        template_args: dict[str, Any],
        output_ids: Sequence[int],
        finish_reason: Literal["stop", "length"] | None,
    ) -> str | None:
        """O(1) 同步快路径：无尾随特殊 token 返回 ""，探针命中缓存直接返回结果，未命中返回 None 交由线程渲染。"""
        if not isinstance(assistant_msg, dict) or assistant_msg.get("role") != "assistant":
            return None
        last_tok_str = self.trailing_special_token_text(output_ids, finish_reason)
        if not last_tok_str:
            return ""
        try:
            args_key = json.dumps(template_args, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            return None
        key = (last_tok_str, bool(assistant_msg.get("tool_calls")), bool(tools), args_key)
        with self._shared_stop_probe_lock:
            cached = self._shared_stop_probe_cache.get(key)
            if cached is None:
                return None
            self._shared_stop_probe_cache.move_to_end(key)
        return "" if cached else last_tok_str

    def render_messages(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: Any,
        template_args: dict[str, Any],
        add_generation_prompt: bool,
    ) -> str:
        """规范化消息副本后渲染模板文本；训练前缀渲染去掉尾部空白。"""
        canonical = canonicalize_messages_for_chat_template(messages)
        rendered = self.tokenizer.apply_chat_template(
            canonical,
            tools=tools,
            add_generation_prompt=add_generation_prompt,
            tokenize=False,
            **template_args,
        )
        return rendered if add_generation_prompt else rendered.rstrip()

    def try_render_messages(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Any,
        template_args: dict[str, Any],
        add_generation_prompt: bool,
    ) -> str | None:
        """容错渲染模板：失败时返回 None 供多模态提交路径降级。"""
        canonical = canonicalize_messages_for_chat_template(list(messages))
        canonical = strip_messages_stop_words(canonical, self.stop_words)
        try:
            rendered = self.tokenizer.apply_chat_template(
                canonical,
                tools=tools,
                add_generation_prompt=add_generation_prompt,
                tokenize=False,
                **template_args,
            )
        except (TemplateError, TypeError, ValueError):
            return None
        if not isinstance(rendered, str):
            return None
        return rendered if add_generation_prompt else rendered.rstrip()

    def encode_full(
        self,
        *,
        messages: Sequence[dict[str, Any]],
        tools: Any,
        template_args: dict[str, Any],
        media_keys: tuple[str, ...] = (),
        media_data: tuple[Any, ...] = (),
    ) -> EncodedDelta:
        """无父节点时全量渲染并编码（add_special_tokens=False）。"""
        rendered = self.render_messages(
            list(messages), tools=tools, template_args=template_args, add_generation_prompt=True
        )
        token_ids = tuple(self.tokenizer.encode(rendered, add_special_tokens=False)) if rendered else ()
        return EncodedDelta(
            token_ids=token_ids,
            messages=tuple(messages),
            media_keys=tuple(media_keys),
            media_data=tuple(media_data),
        )

    def encode_delta_with_text(
        self,
        *,
        parent_messages: Sequence[dict[str, Any]],
        parent_finish_reason: Literal["stop", "length"] | None,
        parent_shared_stop_text: str,
        delta_messages: list[dict[str, Any]],
        tools: Any,
        template_args: dict[str, Any],
        new_media_keys: tuple[str, ...] = (),
        new_media_data: tuple[Any, ...] = (),
    ) -> tuple[EncodedDelta, str]:
        """有父节点时仅编码新增后缀并返回增量文本，父节点已采样 token 零重分词（I1）。"""
        delta_text = self._render_delta_text(
            parent_messages,
            parent_finish_reason,
            parent_shared_stop_text,
            delta_messages,
            tools,
            template_args,
        )
        token_ids = tuple(self.tokenizer.encode(delta_text, add_special_tokens=False)) if delta_text else ()
        encoded = EncodedDelta(
            token_ids=token_ids,
            messages=tuple(delta_messages),
            media_keys=tuple(new_media_keys),
            media_data=tuple(new_media_data),
        )
        return encoded, delta_text

    def build_multimodal_tito(
        self,
        *,
        prefix_ids: Sequence[int],
        matched_images: int,
        parent_messages: Sequence[dict[str, Any]],
        parent_finish_reason: Literal["stop", "length"] | None,
        parent_shared_stop_text: str,
        delta_messages: list[dict[str, Any]],
        tools: Any,
        template_args: dict[str, Any],
        total_images: int,
    ) -> tuple[list[int], str, list[int], bool] | None:
        """构造多模态 TITO 输入：无新图时直接透传展开前缀，新增图片时折叠前缀回退常规展开。"""
        image_token_id = self.multimodal_trace_image_token_id
        if image_token_id is None:
            return None
        images_unchanged = total_images > 0 and matched_images == total_images
        try:
            if images_unchanged:
                prefix_wire_ids = list(prefix_ids)
                image_token_spans(prefix_wire_ids, image_token_id, matched_images)
            else:
                prefix_wire_ids = collapse_image_token_spans(list(prefix_ids), image_token_id, matched_images)
            delta_text = self._render_delta_text(
                parent_messages,
                parent_finish_reason,
                parent_shared_stop_text,
                delta_messages,
                tools,
                template_args,
            )
            delta_ids = self.tokenizer.encode(delta_text, add_special_tokens=False) if delta_text else []
            if images_unchanged and image_token_id in delta_ids:
                return None
            input_ids = [*prefix_wire_ids, *delta_ids]
        except (TemplateError, TypeError, ValueError):
            return None
        if not images_unchanged and input_ids.count(image_token_id) != total_images:
            return None
        return input_ids, delta_text, delta_ids, images_unchanged

    def _render_delta_text(
        self,
        parent_messages: Sequence[dict[str, Any]],
        parent_finish_reason: Literal["stop", "length"] | None,
        parent_shared_stop_text: str,
        delta_messages: Sequence[dict[str, Any]],
        tools: Any,
        template_args: dict[str, Any],
    ) -> str:
        """渲染父前缀与完整提示，切出增量文本并仅对正常 stop 去重共享停机符。"""
        parent_list = list(parent_messages)
        base_text = self.render_messages(
            parent_list, tools=tools, template_args=template_args, add_generation_prompt=False
        )
        full_text = self.render_messages(
            [*parent_list, *delta_messages], tools=tools, template_args=template_args, add_generation_prompt=True
        )
        if not full_text.startswith(base_text):
            raise ValueError("Template did not preserve parent rendered prefix")
        delta_text = full_text[len(base_text) :]
        # length 截断或无租约未知终态下，首 token 是合法续写，绝不去重共享停机符。
        # 仅当去前导换行后确实以共享停机符开头时才去重。
        if parent_finish_reason == "stop" and parent_shared_stop_text and delta_text:
            stripped = delta_text.lstrip("\n")
            if stripped.startswith(parent_shared_stop_text):
                delta_text = stripped[len(parent_shared_stop_text) :]
        return delta_text

    def _strip_assistant_tail(self, msg: dict[str, Any]) -> dict[str, Any]:
        """从末尾循环剥离连续停机符；支持 str 与多 block list（跨块继续剥离）。"""
        stripped, changed = strip_stop_words(msg.get("content"), self.stop_words)
        return {**msg, "content": stripped} if changed else msg


def resolve_stop_words(tokenizer_path: str | None, tokenizer: Any) -> tuple[str, ...]:
    """对齐现网解析逻辑：汇总 tokenizer eos_token 与 generation_config
    eos_token_id（去重，长词优先）。"""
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


def strip_stop_words(content: Any, stop_words: tuple[str, ...]) -> tuple[Any, bool]:
    """剥离消息内容尾部连续 stop_words（字符串或 content block 列表），返回 (content, changed)。"""
    if not stop_words or content is None:
        return content, False
    if isinstance(content, str):
        cur = content
        while cur:
            for stop_word in stop_words:
                if stop_word and cur.endswith(stop_word):
                    cur = cur[: -len(stop_word)]
                    break
            else:
                break
        return (cur, True) if cur != content else (content, False)
    if isinstance(content, list):
        new_parts: list[Any] | None = None
        seen_text = False
        # 自尾向前剥离：跳过尾部非文本块找到最后文本块，但已见文本后遇非文本块立即停止，保持空块占位不删除。
        for idx in range(len(content) - 1, -1, -1):
            part = content[idx]
            if not (
                isinstance(part, dict) and part.get("type", "text") == "text" and isinstance(part.get("text"), str)
            ):
                if seen_text:
                    break
                continue
            seen_text = True
            if part["text"] == "":
                continue
            stripped, changed = strip_stop_words(part["text"], stop_words)
            if changed:
                if new_parts is None:
                    new_parts = list(content)
                new_parts[idx] = {**part, "text": stripped}
            if stripped:
                break
        if new_parts is not None:
            return new_parts, True
        return content, False
    return content, False


def strip_messages_stop_words(messages: list[dict], stop_words: tuple[str, ...]) -> list[dict]:
    """剥离 assistant 消息尾部 stop_words，不修改入参列表与消息 dict。"""
    if not stop_words:
        return list(messages)
    cleaned = list(messages)
    for idx, msg in enumerate(cleaned):
        if isinstance(msg, dict) and msg.get("role") == "assistant" and "content" in msg:
            stripped, changed = strip_stop_words(msg["content"], stop_words)
            if changed:
                cleaned[idx] = {**msg, "content": stripped}
    return cleaned
