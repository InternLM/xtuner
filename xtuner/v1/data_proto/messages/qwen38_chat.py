# Copyright (c) OpenMMLab. All rights reserved.
"""Qwen3.8 chat template.

Follows the official ``chat_template.jinja`` shipped with Qwen/Qwen3.8-27B (revision ``1d4bf0f2``).
Qwen3.8 checkpoints keep ``model_type: qwen3_5`` and the Qwen3.5 tokenizer, so the control tokens and
the tool / ``<think>`` layout are those of :mod:`qwen35_chat`. What differs from the Qwen3.5 template:

1. ``reasoning_effort`` selects a reasoning instruction that is prepended to the system block. The
   official template accepts ``xhigh`` (the default), ``medium`` (no instruction) and ``low``. This
   renderer also accepts the ``max`` / ``high`` labels used by the in-house agent data recipes and
   maps ``max -> xhigh`` and ``high -> medium`` (``low`` is unchanged). Disabling thinking
   (``enable_thinking=False``) drops the instruction, as the template does.
2. ``preserve_thinking`` (default ``True``) keeps the ``<think>`` block of every assistant turn. The
   Qwen3.5 template only kept it after the last user query; ``False`` restores that behaviour.
3. ``<think>...</think>`` found inside ``content`` stays where it is: the template no longer moves it
   to ``reasoning_content``.
4. Tool-call arguments that are not strings are serialized as JSON (``true`` / ``null`` instead of
   Python's ``True`` / ``None``) and empty arguments render no ``<parameter>`` block.
5. A system message after the first turn is rendered in place, like the Qwen3.5 renderer and the GLM
   templates do. The agent trajectories of the in-house data record harness injections as
   mid-conversation system messages (token-budget reminders, environment updates), and the in-house
   evaluation adapts the chat template accordingly. ``keep_mid_system_messages=False`` restores the
   official contract, which rejects such a conversation with ``ValueError``.

Loss ownership follows the generation contract. Everything the model emits for an assistant turn
(reasoning, ``</think>``, content, tool calls and the closing ``<|im_end|>``) is supervised unless the
message carries ``loss=False``. Role scaffolding, the ``<think>`` opener of the generation prompt,
tool results and the newline after ``<|im_end|>`` stay masked.

``literal_special_tokens`` (default ``True``) encodes caller-supplied text that happens to spell a
control token (for example a tool output containing ``<|endoftext|>``) as plain text instead of that
token's id; only the control tokens emitted by this renderer keep their ids. This is the rule the
GLM-5.3-Flash pipelines use on their training and inference sides, and it covers the system, user
and tool text, the assistant content and reasoning, the tool definitions, the function names and the
parameter keys. ``False`` keeps the stock tokenizer behaviour, i.e. what an engine does that
tokenizes the rendered prompt with the official tokenizer.
"""

import copy
import json
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.templates import HybridChatTemplate

from .glm52_chat import _encode_glm_text
from .qwen35_chat import _QWEN35_TOOL_INSTRUCTIONS, _QWEN35_TOOL_SYSTEM, render_content


ReasoningEffort = Literal["xhigh", "medium", "low", "max", "high"]

_REASONING_INSTRUCTIONS = {
    "xhigh": (
        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, and "
        "clarity in the final answer."
    ),
    "medium": "",
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly to "
        "the conclusion without unnecessary elaboration."
    ),
}
# Labels of the in-house data recipes (shared with the GLM templates) -> official Qwen3.8 levels.
_REASONING_EFFORT_ALIASES = {"max": "xhigh", "high": "medium"}

_MEDIA_TYPES = ("image", "image_url", "video", "video_url")


def resolve_reasoning_effort(reasoning_effort: Optional[ReasoningEffort]) -> Literal["xhigh", "medium", "low"]:
    """Map ``reasoning_effort`` onto the three levels the official template
    accepts.

    ``None`` means the template default (``xhigh``). Any other unsupported value raises ``ValueError``
    so the sample is dropped through the dataset's dirty-sample channel.
    """
    if reasoning_effort is None:
        return "xhigh"
    resolved = _REASONING_EFFORT_ALIASES.get(reasoning_effort, reasoning_effort)
    if resolved not in _REASONING_INSTRUCTIONS:
        supported = sorted(set(_REASONING_INSTRUCTIONS) | set(_REASONING_EFFORT_ALIASES))
        raise ValueError(f"Unsupported reasoning_effort {reasoning_effort!r}; expected one of {supported}.")
    return resolved  # type: ignore[return-value]


def _is_media_item(item: Any) -> bool:
    return isinstance(item, dict) and (item.get("type") in _MEDIA_TYPES or any(key in item for key in _MEDIA_TYPES))


def _has_media(content: Any) -> bool:
    return isinstance(content, list) and any(_is_media_item(item) for item in content)


def render_qwen38_chat(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    add_generation_prompt: bool = False,
    add_vision_id: bool = False,
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[ReasoningEffort] = None,
    preserve_thinking: bool = True,
    keep_mid_system_messages: bool = True,
    _literal_spans: list[tuple[int, int]] | None = None,
) -> tuple[str, list[bool]]:
    """Render a Qwen3.8 conversation and the per-character loss mask of the
    training sample.

    ``enable_thinking=None`` derives the flag from the messages (thinking when any assistant message
    carries ``reasoning_content``), as the Qwen3.5 renderer does. ``_literal_spans`` collects the
    character spans of message text for :func:`_encode_glm_text`.
    """
    if not messages:
        raise ValueError("No messages provided.")
    if enable_thinking is None:
        enable_thinking = any("reasoning_content" in message for message in messages)

    reasoning_instructions = ""
    if enable_thinking:
        reasoning_instructions = _REASONING_INSTRUCTIONS[resolve_reasoning_effort(reasoning_effort)]

    image_count = 0
    video_count = 0
    text = ""
    loss_mask: list[bool] = []

    def _render(content: Any, do_vision_count: bool, is_system: bool = False) -> str:
        nonlocal image_count, video_count
        if is_system and _has_media(content):
            raise ValueError("System message cannot contain images or videos.")
        rendered, image_count, video_count = render_content(
            content if content is not None else "", do_vision_count, image_count, video_count, add_vision_id
        )
        return rendered

    def append(value: str, is_loss: bool, *, literal: bool = False) -> None:
        nonlocal text
        if _literal_spans is not None and literal and value:
            _literal_spans.append((len(text), len(text) + len(value)))
        text += value
        loss_mask.extend([is_loss] * len(value))

    def append_content(content: Any, is_loss: bool, *, do_vision_count: bool = True, is_system: bool = False) -> str:
        """Append one message's content as the template does
        (``render_content`` then ``trim``) and return the trimmed text.

        Literal mode needs the provenance of each piece: caller text is
        literal, the media placeholders and their ``Picture N:`` labels are written by the template
        and must keep their control ids (the VL pipeline finds the images by them).
        """
        nonlocal image_count, video_count
        if is_system and _has_media(content):
            raise ValueError("System message cannot contain images or videos.")
        pieces = []
        for item in content if isinstance(content, list) else [content if content is not None else ""]:
            if isinstance(item, dict):
                rendered, image_count, video_count = render_content(
                    [item], do_vision_count, image_count, video_count, add_vision_id
                )
                pieces.append((rendered, not _is_media_item(item)))
            else:
                rendered, image_count, video_count = render_content(
                    item, do_vision_count, image_count, video_count, add_vision_id
                )
                pieces.append((rendered, True))
        full = "".join(rendered for rendered, _ in pieces)
        keep_start, keep_end = len(full) - len(full.lstrip()), len(full.rstrip())
        position = 0
        for rendered, is_literal in pieces:
            start, end = position, position + len(rendered)
            position = end
            piece = full[max(start, keep_start) : min(end, keep_end)]
            if piece:
                append(piece, is_loss, literal=is_literal)
        return full[keep_start:keep_end]

    # ── system / tools block ─────────────────────────────────────────────────
    if tools:
        append("<|im_start|>system\n", False)
        if reasoning_instructions:
            append(reasoning_instructions + "\n\n", False)
        append(_QWEN35_TOOL_SYSTEM, False)
        for tool in tools:
            # Caller-supplied text (a description may quote a control-token spelling): literal.
            append("\n", False)
            append(json.dumps(tool, ensure_ascii=False), False, literal=True)
        append(_QWEN35_TOOL_INSTRUCTIONS, False)
        if messages[0].get("role") == "system":
            if _render(messages[0].get("content"), False, is_system=True).strip():
                append("\n\n", False)
                append_content(messages[0].get("content"), False, do_vision_count=False, is_system=True)
        append("<|im_end|>\n", False)
    elif messages[0].get("role") == "system":
        if _render(messages[0].get("content"), False, is_system=True).strip():
            prefix = "<|im_start|>system\n" + (reasoning_instructions + "\n\n" if reasoning_instructions else "")
            append(prefix, False)
            append_content(messages[0].get("content"), False, do_vision_count=False, is_system=True)
            append("<|im_end|>\n", False)
        elif reasoning_instructions:
            append("<|im_start|>system\n" + reasoning_instructions + "<|im_end|>\n", False)
    elif reasoning_instructions:
        append("<|im_start|>system\n" + reasoning_instructions + "<|im_end|>\n", False)

    # ── index of the last user query (a user message that is not a tool response) ──
    multi_step_tool = True
    last_query_index = len(messages) - 1
    for index in range(len(messages) - 1, -1, -1):
        message = messages[index]
        if multi_step_tool and message.get("role") == "user":
            content = _render(message.get("content"), False).strip()
            if not (content.startswith("<tool_response>") and content.endswith("</tool_response>")):
                multi_step_tool = False
                last_query_index = index
    if multi_step_tool:
        raise ValueError("No user query found in messages.")

    # ── messages ─────────────────────────────────────────────────────────────
    for index, message in enumerate(messages):
        role = message.get("role")
        is_last = index == len(messages) - 1

        if role == "system":
            if index != 0:
                if not keep_mid_system_messages:
                    raise ValueError("System message must be at the beginning.")
                # Harness injections recorded as system messages (Qwen3.5 / GLM behaviour).
                append("<|im_start|>system\n", False)
                append_content(message.get("content"), False, is_system=True)
                append("<|im_end|>\n", False)
        elif role == "user":
            append("<|im_start|>user\n", False)
            append_content(message.get("content"), False)
            append("<|im_end|>\n", False)
        elif role == "assistant":
            reasoning_content = message.get("reasoning_content")
            reasoning_content = reasoning_content.strip() if isinstance(reasoning_content, str) else ""
            is_loss = bool(message.get("loss", True))

            append("<|im_start|>assistant\n", False)
            if preserve_thinking or index > last_query_index:
                # The generation prompt ends with ``<think>\n``: the opener is scaffolding, the model's
                # output starts at the reasoning (or at ``</think>`` when it produced none).
                append("<think>\n", False)
                if reasoning_content:
                    append(reasoning_content + "\n", is_loss, literal=True)
                    append("</think>\n\n", is_loss)
                else:
                    append("\n", False)  # merges with the opener's newline; never supervised
                    append("</think>\n\n", is_loss if enable_thinking else False)
            content = append_content(message.get("content"), is_loss)

            for tool_call_index, tool_call in enumerate(message.get("tool_calls") or []):
                call = tool_call.get("function", tool_call) if isinstance(tool_call, dict) else tool_call
                name = call.get("name") if isinstance(call, dict) else None
                if not isinstance(name, str):
                    raise ValueError(f"tool_call must provide a string `name`, got {name!r}.")
                if tool_call_index == 0:
                    separator = "\n\n" if content else ""
                else:
                    separator = "\n"
                append(f"{separator}<tool_call>\n<function=", is_loss)
                append(name, is_loss, literal=True)  # caller-supplied name: literal
                append(">\n", is_loss)
                arguments = call.get("arguments")
                if arguments is not None and arguments != "":
                    if not isinstance(arguments, dict):
                        raise ValueError(
                            "Qwen3.8 tool_call `arguments` must be a dict; parse the JSON string first. "
                            f"Got {type(arguments).__name__}."
                        )
                    for args_name, args_value in arguments.items():
                        append("<parameter=", is_loss)
                        append(str(args_name), is_loss, literal=True)  # caller-supplied key: literal
                        append(">\n", is_loss)
                        append(
                            args_value if isinstance(args_value, str) else json.dumps(args_value, ensure_ascii=False),
                            is_loss,
                            literal=True,
                        )
                        append("\n</parameter>\n", is_loss)
                append("</function>\n</tool_call>", is_loss)
            append("<|im_end|>", is_loss)
            append("\n", False)
        elif role == "tool":
            if index == 0 or messages[index - 1].get("role") != "tool":
                append("<|im_start|>user", False)
            append("\n<tool_response>\n", False)
            append_content(message.get("content"), False)
            append("\n</tool_response>", False)
            if is_last or messages[index + 1].get("role") != "tool":
                append("<|im_end|>\n", False)
        else:
            raise ValueError(f"Unexpected message role {role!r}.")

    if add_generation_prompt:
        append("<|im_start|>assistant\n", False)
        append("<think>\n\n</think>\n\n" if not enable_thinking else "<think>\n", False)

    return text, loss_mask


def qwen38_tokenize_fn_fastspeed(
    tokenizer: PreTrainedTokenizer,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    add_generation_prompt: bool = False,
    add_vision_id: bool = False,
    enable_thinking: Optional[bool] = None,
    reasoning_effort: Optional[ReasoningEffort] = None,
    preserve_thinking: bool = True,
    literal_special_tokens: bool = True,
    keep_mid_system_messages: bool = True,
    **kwargs,
) -> tuple[list[int], list[int]]:
    literal_spans: list[tuple[int, int]] | None = [] if literal_special_tokens else None
    text, loss_mask = render_qwen38_chat(
        messages,
        tools=tools,
        add_generation_prompt=add_generation_prompt,
        add_vision_id=add_vision_id,
        enable_thinking=enable_thinking,
        reasoning_effort=reasoning_effort,
        preserve_thinking=preserve_thinking,
        keep_mid_system_messages=keep_mid_system_messages,
        _literal_spans=literal_spans,
    )
    input_ids, offset_mapping = _encode_glm_text(tokenizer, text, literal_spans)
    labels = []
    for token_id, (start, end) in zip(input_ids, offset_mapping):
        if start == end or not any(loss_mask[start:end]):
            labels.append(-100)
        else:
            labels.append(token_id)
    return input_ids, labels


class Qwen38ChatMessages(BaseModel):
    """One conversation, its tools and the rendering options of the Qwen3.8
    template.

    ``tokenize`` keeps the signature of the other message wrappers; the rendering options are
    given when the wrapper is built.
    """

    model_config = ConfigDict(extra="forbid")
    messages: List[dict]
    tools: Optional[List[Dict]] = None
    reasoning_effort: Optional[ReasoningEffort] = None
    preserve_thinking: bool = True
    literal_special_tokens: bool = True
    keep_mid_system_messages: bool = True

    def tokenize(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: HybridChatTemplate,
        add_vision_id=False,
        add_generation_prompt=False,
        enable_thinking=None,
        **kwargs,
    ) -> Dict:
        if len(self.messages) == 1 and self.messages[0].get("role") == "pretrain":
            text, _, _ = render_content(
                self.messages[0]["content"],
                do_vision_count=True,
                image_count=0,
                video_count=0,
                add_vision_id=add_vision_id,
            )
            input_ids = tokenizer.encode(text, add_special_tokens=False)
            return {"input_ids": input_ids, "labels": copy.deepcopy(input_ids)}

        # replace system message
        if chat_template.default_system is not None:
            if self.messages[0].get("role") == "system":
                self.messages[0]["content"] = chat_template.default_system
            else:
                self.messages.insert(0, {"role": "system", "content": chat_template.default_system})

        token_ids, label_ids = qwen38_tokenize_fn_fastspeed(
            tokenizer,
            self.messages,
            tools=self.tools,
            add_vision_id=add_vision_id,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=self.reasoning_effort,
            preserve_thinking=self.preserve_thinking,
            literal_special_tokens=self.literal_special_tokens,
            keep_mid_system_messages=self.keep_mid_system_messages,
        )
        return {"input_ids": token_ids, "labels": label_ids}
