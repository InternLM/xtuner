# Copyright (c) OpenMMLab. All rights reserved.
"""Chat template of DeepSeek-V4.1-Flash for chat, thinking and tool use.

This is the layout the AutoModel recipes fine-tune with::

    <｜begin▁of▁sentence｜><｜System｜>{system}<｜User｜>{user}<｜Assistant｜></think>{answer}
    <｜end▁of▁sentence｜><｜User｜>{user}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>…

Every message is rendered in place: a system message, also in the middle of a conversation, is
``<｜System｜>`` and its content; a user message is ``<｜User｜>`` and its content; an assistant message
is the prompt ``<｜Assistant｜></think>`` followed by its content and ``<｜end▁of▁sentence｜>``.

Only the content of an assistant message and its ``<｜end▁of▁sentence｜>`` are supervised. The prompt
``<｜Assistant｜></think>`` is what the model is given at inference and stays outside the supervised
span.

In thinking mode the prompt ends with ``<think>``. The assistant generates its reasoning,
``</think>``, answer, DSML calls and EOS. Tool definitions and results stay outside the loss.

The text backbone rejects images, including images in tool replies.
"""

from collections.abc import Mapping
from typing import Any, Dict, List, Literal, NamedTuple, Optional

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.templates import HybridChatTemplate
from xtuner.v1.utils import IGNORE_INDEX

from .deepseek_v41_tools import iter_content_parts, merge_tool_results, render_tool_calls, render_tool_schemas


BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>"
USER = "<｜User｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
THINK_START = "<think>"
THINK_END = "</think>"
ASSISTANT = ASSISTANT_TOKEN + THINK_END
SPECIAL_TOKENS = (BOS, SYSTEM, USER, ASSISTANT_TOKEN, THINK_END, EOS, THINK_START)

_ROLES = ("system", "user", "assistant", "tool", "latest_reminder")
_EFFORT = {"low": 50, "high": 75, "max": 100}
ThinkingMode = Literal["chat", "thinking"]


class Piece(NamedTuple):
    """One stretch of the rendered conversation.

    Attributes:
        text (str): A special token, or text between special tokens.
        supervised (bool): Whether the tokens count towards the loss.
        special (bool): Whether ``text`` is one special token.
    """

    text: str
    supervised: bool
    special: bool


def _reject_placeholder(text: str) -> None:
    if "<｜deepseek_image｜>" in text:
        raise ValueError("DeepSeek-V4.1 text SFT cannot process an image placeholder")


def _reasoning(message: dict[str, Any]) -> str:
    primary, alias = message.get("reasoning_content"), message.get("thinking")
    if primary is not None and alias is not None and primary != alias:
        raise ValueError("Conflicting reasoning_content and thinking")
    value = primary if primary is not None else alias
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("DeepSeek-V4.1 reasoning_content must be a string")
    _reject_placeholder(value)
    return value


def _effort_prefix(effort: str | int | None) -> str:
    if effort is None:
        effort = "high"
    budget = _EFFORT.get(effort) if isinstance(effort, str) else effort
    if type(budget) is not int or not 1 <= budget <= 100:
        raise ValueError("reasoning_effort must be low, high, max, or an integer from 1 to 100")
    return f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"


def _prepare_messages(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    for message in messages:
        role = message.get("role")
        if role not in _ROLES:
            raise NotImplementedError(f"Unknown DeepSeek-V4.1 role: {role!r}")
        if role != "assistant" and (message.get("tool_calls") or _reasoning(message)):
            raise ValueError("Only an assistant may supply reasoning or tool calls")
        if role != "system" and message.get("tools"):
            raise ValueError("Put tool schemas on a system message or the sample")
    if tools:
        if not messages:
            raise ValueError("A sample with tools must contain messages")
        if messages[0]["role"] == "system":
            if messages[0].get("tools") and messages[0]["tools"] != tools:
                raise ValueError("Conflicting tools on the sample and first system message")
            messages = [{**messages[0], "tools": tools}, *messages[1:]]
        else:
            messages = [{"role": "system", "content": "", "tools": tools}, *messages]
    for message in messages:
        if message["role"] == "tool" or message.get("tool_calls") or message.get("content_blocks"):
            return merge_tool_results(messages)
        # A result can also appear in user content without a standalone tool message.
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(b, Mapping) and b.get("type") == "tool_result" for b in content
        ):
            return merge_tool_results(messages)
    return messages


def render_deepseek_v41_chat(
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    tools: list[dict[str, Any]] | None = None,
    thinking_mode: ThinkingMode | None = None,
    reasoning_effort: str | int | None = None,
    drop_thinking: bool = True,
) -> list[Piece]:
    """Render the prompt and its assistant supervision boundaries.

    Args:
        messages (list[dict[str, Any]]): OpenAI messages with optional assistant ``loss`` flags.
        add_generation_prompt (bool): Append an unsupervised assistant header.
        tools (list[dict[str, Any]] | None): Function schemas for the first system message.
        thinking_mode (ThinkingMode | None): Infer thinking from reasoning or effort when omitted.
        reasoning_effort (str | int | None): Budget from 1 to 100, low, high (default) or max.
        drop_thinking (bool): Drop historical reasoning in conversations without tool schemas.

    Returns:
        list[Piece]: Rendered conversation, beginning with BOS.
    """
    if thinking_mode not in (None, "chat", "thinking"):
        raise ValueError("thinking_mode must be chat or thinking")
    messages = _prepare_messages(messages, tools)
    thinking = thinking_mode == "thinking" or (
        thinking_mode is None and (reasoning_effort is not None or any(_reasoning(m) for m in messages))
    )
    effort = _effort_prefix(reasoning_effort)
    drop_history = drop_thinking and not any(m.get("tools") for m in messages)
    last_user = max(
        (i for i, m in enumerate(messages) if m["role"] == "user" or (i > 0 and m["role"] == "system")),
        default=-1,
    )
    pieces = [Piece(BOS, False, True)]
    if thinking and messages and messages[0]["role"] != "system":
        pieces += [Piece(SYSTEM, False, True), Piece(effort, False, False)]
    for i, message in enumerate(messages):
        role = message["role"]
        text = "".join(iter_content_parts(message))
        _reject_placeholder(text)
        if role == "user":
            pieces += [Piece(USER, False, True), Piece(text, False, False)]
        elif role == "system":
            if thinking and i == 0:
                text = effort + text
            if message.get("tools"):
                text += "\n\n" + render_tool_schemas(message["tools"])
            _reject_placeholder(text)
            pieces += [Piece(SYSTEM, False, True), Piece(text, False, False)]
        elif role == "latest_reminder":
            pieces.append(Piece(f"<｜latest_reminder｜>{text}", False, False))
        else:
            supervised = bool(message.get("loss", True))
            reason = _reasoning(message)
            keep = thinking and (not drop_history or i > last_user)
            pieces += [Piece(ASSISTANT_TOKEN, False, True), Piece(THINK_START if keep else THINK_END, False, True)]
            if keep:
                pieces += [Piece(reason, supervised, False), Piece(THINK_END, supervised, True)]
            # Encode the answer and calls together: the leading newlines may merge with the answer.
            text += render_tool_calls(message.get("tool_calls") or [])
            _reject_placeholder(text)
            pieces.append(Piece(text, supervised, False))
            if not message.get("wo_eos", False):
                pieces.append(Piece(EOS, supervised, True))
    if add_generation_prompt:
        pieces += [Piece(ASSISTANT_TOKEN, False, True), Piece(THINK_START if thinking else THINK_END, False, True)]
    return pieces


def check_special_tokens(tokenizer: PreTrainedTokenizer) -> None:
    """Fail early, with ``ValueError``, when the tokenizer does not carry the
    special tokens as single added tokens.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
    """
    added = tokenizer.get_added_vocab()
    for token in SPECIAL_TOKENS:
        ids = tokenizer.encode(token, add_special_tokens=False)
        if token not in added or len(ids) != 1 or ids[0] != added[token]:
            raise ValueError(f"The tokenizer does not carry {token} as a single added token")


def tokenize_deepseek_v41_chat(
    tokenizer: PreTrainedTokenizer,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    tools: list[dict[str, Any]] | None = None,
    thinking_mode: ThinkingMode | None = None,
    reasoning_effort: str | int | None = None,
    drop_thinking: bool = True,
) -> tuple[list[int], list[int]]:
    """Tokenize a text-only conversation.

    Args:
        tokenizer (PreTrainedTokenizer): DeepSeek-V4.1 tokenizer.
        messages (list[dict[str, Any]]): OpenAI messages.
        add_generation_prompt (bool): Append an unsupervised assistant header.
        tools (list[dict[str, Any]] | None): Function schemas.
        thinking_mode (ThinkingMode | None): Chat or thinking mode, inferred if absent.
        reasoning_effort (str | int | None): Reasoning budget.
        drop_thinking (bool): Drop historical reasoning without tool schemas.

    Returns:
        tuple[list[int], list[int]]: Input IDs and assistant-only labels.
    """
    pieces = render_deepseek_v41_chat(
        messages,
        add_generation_prompt=add_generation_prompt,
        tools=tools,
        thinking_mode=thinking_mode,
        reasoning_effort=reasoning_effort,
        drop_thinking=drop_thinking,
    )
    check_special_tokens(tokenizer)
    input_ids: List[int] = []
    labels: List[int] = []
    for text, supervised, special in pieces:
        if special:
            ids = [tokenizer.convert_tokens_to_ids(text)]
        elif text:
            ids = tokenizer.encode(text, add_special_tokens=False)
        else:
            continue
        input_ids.extend(ids)
        labels.extend(ids if supervised else [IGNORE_INDEX] * len(ids))
    return input_ids, labels


class DeepseekV41ChatMessages(BaseModel):
    """A DeepSeek-V4.1-Flash chat or thinking conversation.

    Args:
        messages (List[Dict[str, Any]]): Chat messages, see :func:`render_deepseek_v41_chat`.
        tools (list[dict[str, Any]] | None): Function definitions for the system prompt.
        thinking_mode (ThinkingMode | None): Infer the mode from the sample when omitted.
        reasoning_effort (str | int | None): Numeric effort or low/high/max.
        drop_thinking (bool): Drop earlier reasoning when no tools are defined.
    """

    model_config = ConfigDict(extra="forbid")
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    thinking_mode: ThinkingMode | None = None
    reasoning_effort: StrictInt | str | None = None
    drop_thinking: StrictBool = True

    @classmethod
    def from_sample(cls, messages: list[dict[str, Any]], sample: dict[str, Any]) -> "DeepseekV41ChatMessages":
        """Read rendering options alongside the messages in a JSONL row.

        Args:
            messages (list[dict[str, Any]]): The message list extracted from the dataset row.
            sample (dict[str, Any]): The original JSONL row.

        Returns:
            DeepseekV41ChatMessages: The conversation with its rendering options.
        """
        return cls(
            messages=messages,
            tools=sample.get("tools"),
            thinking_mode=sample.get("thinking_mode"),
            reasoning_effort=sample.get("reasoning_effort"),
            drop_thinking=sample.get("drop_thinking", True),
        )

    def get_prompt(self, chat_template=None, add_generation_prompt: bool = False) -> str:
        """Render the conversation.

        Args:
            chat_template (Optional[HybridChatTemplate]): Unused; the layout is fixed.
            add_generation_prompt (bool): Append the assistant prompt after the last message.

        Returns:
            str: The rendered conversation.
        """
        pieces = render_deepseek_v41_chat(
            self.messages,
            add_generation_prompt=add_generation_prompt,
            tools=self.tools,
            thinking_mode=self.thinking_mode,
            reasoning_effort=self.reasoning_effort,
            drop_thinking=self.drop_thinking,
        )
        return "".join(piece.text for piece in pieces)

    def tokenize(
        self, tokenizer: PreTrainedTokenizer, chat_template=None, *, add_generation_prompt: bool = False, **kwargs
    ) -> Dict[str, List[int]]:
        """Tokenize the conversation with the labels of the supervised tokens.

        Args:
            tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
            chat_template (Optional[HybridChatTemplate]): Its ``only_last_assistant_loss`` keeps the
                loss on the last assistant message only.
            add_generation_prompt (bool): Append the assistant prompt after the last message.

        Returns:
            Dict[str, List[int]]: ``input_ids`` and ``labels`` of the conversation.
        """
        input_ids, labels = tokenize_deepseek_v41_chat(
            tokenizer,
            self._loss_messages(chat_template),
            add_generation_prompt=add_generation_prompt,
            tools=self.tools,
            thinking_mode=self.thinking_mode,
            reasoning_effort=self.reasoning_effort,
            drop_thinking=self.drop_thinking,
        )
        return {"input_ids": input_ids, "labels": labels}

    def sft_cutoff(self, labels: list[int], max_length: int) -> int:
        """Find a safe prefix for an overlong SFT row.

        Plain chat keeps its historical token limit. For thinking and tools, a
        supervised run is a whole assistant response including its reasoning,
        calls and optional EOS. Assistant headers always separate runs. Use the
        mask so that literal special tokens cannot manufacture a cutoff.

        Args:
            labels (list[int]): Untruncated labels, after applying turn loss flags.
            max_length (int): Token budget of this row.

        Returns:
            int: Prefix length, or zero if no supervised response fits.
        """
        if max_length < 0:
            raise ValueError("max_length must be non-negative")
        if len(labels) <= max_length:
            return len(labels)
        structured = (
            self.tools
            or self.thinking_mode == "thinking"
            or self.reasoning_effort is not None
            or any(
                m.get("tools") or m.get("tool_calls") or m.get("role") == "tool" or _reasoning(m)
                for m in self.messages
            )
        )
        if not structured:
            return max_length

        # If the first omitted token is supervised, back up past its entire response.
        end = max_length
        while end and labels[end] != IGNORE_INDEX:
            end -= 1
        # Also remove any trailing prompts and results (including their image spans).
        while end and labels[end - 1] == IGNORE_INDEX:
            end -= 1
        return end

    def _loss_messages(self, chat_template: Optional[HybridChatTemplate]) -> List[Dict[str, Any]]:
        """The messages, with the loss kept on the last assistant message only
        when the chat template says so.

        The caller's messages are not modified.
        """
        messages = self.messages
        if chat_template is not None and getattr(chat_template, "only_last_assistant_loss", False):
            messages = [dict(message) for message in messages]
            assistants = [message for message in messages if message.get("role") == "assistant"]
            for message in assistants[:-1]:
                message["loss"] = False
        return messages
