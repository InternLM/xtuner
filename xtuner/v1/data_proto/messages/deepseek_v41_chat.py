# Copyright (c) OpenMMLab. All rights reserved.
"""Chat template of DeepSeek-V4.1-Flash in its standard chat mode.

This is the layout the AutoModel recipes fine-tune with::

    <｜begin▁of▁sentence｜><｜System｜>{system}<｜User｜>{user}<｜Assistant｜></think>{answer}
    <｜end▁of▁sentence｜><｜User｜>{user}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>…

Every message is rendered in place: a system message, also in the middle of a conversation, is
``<｜System｜>`` and its content; a user message is ``<｜User｜>`` and its content; an assistant message
is the prompt ``<｜Assistant｜></think>`` followed by its content and ``<｜end▁of▁sentence｜>``.

Only the content of an assistant message and its ``<｜end▁of▁sentence｜>`` are supervised. The prompt
``<｜Assistant｜></think>`` is what the model is given at inference and stays outside the supervised
span.

Thinking mode and tool calls have their own markup (a reasoning-effort budget in the first system
message, ``<think>`` blocks, ``｜DSML｜`` calls) that this template does not render. They are rejected
rather than dropped silently. Images are not supported by the text backbone.
"""

from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from pydantic import BaseModel, ConfigDict

from transformers import PreTrainedTokenizer
from xtuner.v1.utils import IGNORE_INDEX


BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>"
USER = "<｜User｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
THINK_END = "</think>"
ASSISTANT = ASSISTANT_TOKEN + THINK_END
SPECIAL_TOKENS = (BOS, SYSTEM, USER, ASSISTANT_TOKEN, THINK_END, EOS)

_ROLES = ("system", "user", "assistant")
# Fields whose markup this template does not render.
_DROPPED_FIELDS = ("tool_calls", "thinking", "reasoning_content")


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


def _content_text(message: Dict[str, Any]) -> str:
    """The content of one message as text; text blocks are joined by blank
    lines."""
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if block.get("type") != "text":
            raise NotImplementedError(
                f"DeepSeek-V4.1 chat template renders text blocks only, got a {block.get('type')!r} block"
            )
        parts.append(block.get("text") or "")
    return "\n\n".join(parts)


def render_deepseek_v41_chat(messages: List[Dict[str, Any]], *, add_generation_prompt: bool = False) -> List[Piece]:
    """Render a conversation into pieces.

    Args:
        messages (List[Dict[str, Any]]): Chat messages with ``role`` and ``content``. An assistant
            message may carry ``loss`` (default ``True``).
        add_generation_prompt (bool): Append the assistant prompt after the last message.

    Returns:
        List[Piece]: The pieces of the conversation, beginning with ``<｜begin▁of▁sentence｜>``.

    Raises:
        NotImplementedError: For a role, a field or a content block this template does not render.
    """
    pieces = [Piece(BOS, False, True)]
    for message in messages:
        role = message.get("role")
        if role not in _ROLES:
            raise NotImplementedError(
                f"DeepSeek-V4.1 chat template renders system, user and assistant messages, got {role!r}"
            )
        for field in _DROPPED_FIELDS:
            if message.get(field):
                raise NotImplementedError(
                    f"DeepSeek-V4.1 chat template does not render {field}; pre-render it with the official encoder"
                )
        text = _content_text(message)
        if role == "assistant":
            supervised = bool(message.get("loss", True))
            pieces += [
                Piece(ASSISTANT_TOKEN, False, True),
                Piece(THINK_END, False, True),
                Piece(text, supervised, False),
                Piece(EOS, supervised, True),
            ]
        else:
            pieces += [Piece(SYSTEM if role == "system" else USER, False, True), Piece(text, False, False)]
    if add_generation_prompt:
        pieces += [Piece(ASSISTANT_TOKEN, False, True), Piece(THINK_END, False, True)]
    return pieces


def check_special_tokens(tokenizer: PreTrainedTokenizer) -> None:
    """Fail early when the tokenizer does not carry the special tokens as
    single added tokens.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.

    Raises:
        ValueError: If a special token is missing or is not one token.
    """
    added = tokenizer.get_added_vocab()
    for token in SPECIAL_TOKENS:
        ids = tokenizer.encode(token, add_special_tokens=False)
        if token not in added or len(ids) != 1 or ids[0] != added[token]:
            raise ValueError(f"The tokenizer does not carry {token} as a single added token")


def tokenize_deepseek_v41_chat(
    tokenizer: PreTrainedTokenizer, messages: List[Dict[str, Any]], *, add_generation_prompt: bool = False
) -> Tuple[List[int], List[int]]:
    """Tokenize a conversation and mark the supervised tokens.

    Each piece is encoded on its own. The pieces are separated by special tokens, which the tokenizer
    splits out before anything else, so the result equals the tokenization of the whole conversation.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
        messages (List[Dict[str, Any]]): Chat messages, see :func:`render_deepseek_v41_chat`.
        add_generation_prompt (bool): Append the assistant prompt after the last message.

    Returns:
        Tuple[List[int], List[int]]: The token IDs, and the labels: a token ID where the token is
        supervised, ``IGNORE_INDEX`` elsewhere.
    """
    check_special_tokens(tokenizer)
    input_ids: List[int] = []
    labels: List[int] = []
    for text, supervised, special in render_deepseek_v41_chat(messages, add_generation_prompt=add_generation_prompt):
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
    """A conversation in the standard chat mode of DeepSeek-V4.1-Flash.

    Args:
        messages (List[Dict[str, Any]]): Chat messages, see :func:`render_deepseek_v41_chat`.
        tools (Optional[List[Dict[str, Any]]]): Unused: tools are rejected.
    """

    model_config = ConfigDict(extra="forbid")
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None

    def get_prompt(self, chat_template=None, add_generation_prompt: bool = False) -> str:
        """Render the conversation.

        Args:
            chat_template (Optional[HybridChatTemplate]): Unused; the layout is fixed.
            add_generation_prompt (bool): Append the assistant prompt after the last message.

        Returns:
            str: The rendered conversation.
        """
        self._reject_tools()
        pieces = render_deepseek_v41_chat(self.messages, add_generation_prompt=add_generation_prompt)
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
        self._reject_tools()
        messages = self.messages
        if chat_template is not None and getattr(chat_template, "only_last_assistant_loss", False):
            messages = [dict(message) for message in messages]
            assistants = [message for message in messages if message.get("role") == "assistant"]
            for message in assistants[:-1]:
                message["loss"] = False
        input_ids, labels = tokenize_deepseek_v41_chat(
            tokenizer, messages, add_generation_prompt=add_generation_prompt
        )
        return {"input_ids": input_ids, "labels": labels}

    def _reject_tools(self) -> None:
        if self.tools:
            raise NotImplementedError(
                "DeepSeek-V4.1 chat template does not render tools; pre-render them with the official encoder"
            )
