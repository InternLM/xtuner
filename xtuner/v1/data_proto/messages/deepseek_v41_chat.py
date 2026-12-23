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
rather than dropped silently.

An image block of a user message renders as the image placeholder ``<｜deepseek_image｜>``, with the
text blocks around it joined by blank lines as the official encoder does. The text backbone takes no
images, so :func:`tokenize_deepseek_v41_chat` rejects the placeholder. The VL tokenize function of the
dataset pipeline gives each one its image span with :func:`tokenize_deepseek_v41_pieces`.
"""

from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from pydantic import BaseModel, ConfigDict

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.templates import HybridChatTemplate
from xtuner.v1.utils import IGNORE_INDEX


BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>"
USER = "<｜User｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
THINK_END = "</think>"
ASSISTANT = ASSISTANT_TOKEN + THINK_END
SPECIAL_TOKENS = (BOS, SYSTEM, USER, ASSISTANT_TOKEN, THINK_END, EOS)
# One image block of the content, before it is expanded into its image span.
IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"

# Token types of the image span, for ``mm_token_type_ids``. The language model sees one image as
# ``[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]``, every position of
# it carrying the image token id. These are the reference's numbers shifted by one: the reference
# numbers text ``-1`` and the span ``0`` to ``3``, but ``0`` has to stay "text" here, because
# ``mm_token_type_ids`` is padded with ``0`` under sequence parallelism and when packs are concatenated.
TEXT = 0
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(1, 5)

_ROLES = ("system", "user", "assistant")
# Images travel in user messages, where the dataset's media collector looks for them.
_IMAGE_TYPES = ("image", "image_url")
# Fields whose markup this template does not render.
_DROPPED_FIELDS = ("tool_calls", "thinking", "reasoning_content")


class Piece(NamedTuple):
    """One stretch of the rendered conversation.

    Attributes:
        text (str): A special token, or text between special tokens.
        supervised (bool): Whether the tokens count towards the loss.
        special (bool): Whether ``text`` is one special token.
        image (bool): Whether ``text`` is the placeholder of one image, to be expanded into its
            image span.
    """

    text: str
    supervised: bool
    special: bool
    image: bool = False


def _reject_placeholder(text: str) -> None:
    """Refuse a text that spells the image placeholder: an image is an image
    block."""
    if IMAGE_PLACEHOLDER in text:
        raise ValueError(
            f"Text contains the image placeholder {IMAGE_PLACEHOLDER!r}: give the image as an image block"
        )


def _content_pieces(message: Dict[str, Any]) -> List[Piece]:
    """The content of one message as pieces; text blocks are joined by blank
    lines and an image block is the image placeholder.

    The text between two images stays one piece, so that the special tokens and the placeholders split the conversation
    and encoding piece by piece changes nothing.
    """
    content = message.get("content", "")
    if isinstance(content, str):
        _reject_placeholder(content)
        return [Piece(content, False, False)]
    pieces: List[Piece] = []
    texts: List[str] = []
    # The blank line that separates a part from the image before it.
    leading = ""
    for block in content or []:
        if not isinstance(block, Mapping):
            # Refused with the error the callers survive, as is any block this template does not render.
            raise NotImplementedError(
                f"DeepSeek-V4.1 chat template renders text and image blocks, got a {type(block).__name__}"
            )
        if block.get("type") in _IMAGE_TYPES:
            if message.get("role") != "user":
                raise NotImplementedError(
                    "DeepSeek-V4.1 chat template renders image blocks in user messages only, got a "
                    f"{message.get('role')!r} message"
                )
            if texts:
                pieces.append(Piece(leading + "\n\n".join(texts) + "\n\n", False, False))
                texts = []
            elif leading:
                pieces.append(Piece("\n\n", False, False))
            pieces.append(Piece(IMAGE_PLACEHOLDER, False, True, image=True))
            leading = "\n\n"
            continue
        if block.get("type") != "text":
            raise NotImplementedError(
                f"DeepSeek-V4.1 chat template renders text and image blocks, got a {block.get('type')!r} block"
            )
        text = block.get("text") or ""
        _reject_placeholder(text)
        texts.append(text)
    if texts:
        pieces.append(Piece(leading + "\n\n".join(texts), False, False))
    return pieces


def render_deepseek_v41_chat(messages: List[Dict[str, Any]], *, add_generation_prompt: bool = False) -> List[Piece]:
    """Render a conversation into pieces.

    A role, a field or a content block this template does not render raises ``NotImplementedError``;
    a text that spells the image placeholder raises ``ValueError``.

    Args:
        messages (List[Dict[str, Any]]): Chat messages with ``role`` and ``content``. An assistant
            message may carry ``loss`` (default ``True``; ``None`` is the default too).
        add_generation_prompt (bool): Append the assistant prompt after the last message.

    Returns:
        List[Piece]: The pieces of the conversation, beginning with ``<｜begin▁of▁sentence｜>``.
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
        content = _content_pieces(message)
        if role == "assistant":
            loss = message.get("loss")
            # A serialized message writes a key it does not carry as null: that is the default.
            supervised = True if loss is None else bool(loss)
            pieces += [Piece(ASSISTANT_TOKEN, False, True), Piece(THINK_END, False, True)]
            pieces += [piece._replace(supervised=supervised) for piece in content]
            pieces.append(Piece(EOS, supervised, True))
        else:
            pieces += [Piece(SYSTEM if role == "system" else USER, False, True), *content]
    if add_generation_prompt:
        pieces += [Piece(ASSISTANT_TOKEN, False, True), Piece(THINK_END, False, True)]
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


def llm_grid(n_vit_h: int, n_vit_w: int, downsample_ratio: int) -> Tuple[int, int]:
    """The token grid the aligner produces from a patch grid: it merges
    ``downsample_ratio x downsample_ratio`` patches into one token and pads an
    incomplete square at the right and bottom edges.

    Args:
        n_vit_h (int): Patch rows of the image.
        n_vit_w (int): Patch columns of the image.
        downsample_ratio (int): Edge of the patch square that becomes one token.

    Returns:
        Tuple[int, int]: Token rows and token columns of the image.
    """
    return -(-n_vit_h // downsample_ratio), -(-n_vit_w // downsample_ratio)


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    """Tokens of one image span: the tokens of the grid, one ``[IMAGE_NEW_LINE]``
    per row, ``[IMAGE_START]`` and ``[IMAGE_END]``.

    Args:
        n_llm_h (int): Token rows of the image.
        n_llm_w (int): Token columns of the image.

    Returns:
        int: Length of the span.
    """
    return n_llm_h * (n_llm_w + 1) + 2


def image_span(n_llm_h: int, n_llm_w: int, image_token_id: int) -> Tuple[List[int], List[int]]:
    """The token IDs and token types of one image span, in the order of the
    text: ``[IMAGE_START]``, the token rows each followed by ``[IMAGE_NEW_LINE]``,
    ``[IMAGE_END]``.

    Args:
        n_llm_h (int): Token rows of the image.
        n_llm_w (int): Token columns of the image.
        image_token_id (int): Token ID every position of the span carries.

    Returns:
        Tuple[List[int], List[int]]: ``image_token_id`` once per position of the span, and the token
        types.
    """
    types = [IMAGE_START]
    for _ in range(n_llm_h):
        types += [IMAGE] * n_llm_w + [IMAGE_NEW_LINE]
    types.append(IMAGE_END)
    return [image_token_id] * len(types), types


def tokenize_deepseek_v41_pieces(
    tokenizer: PreTrainedTokenizer,
    pieces: Sequence[Piece],
    image_spans: Sequence[Tuple[List[int], List[int]]] = (),
) -> Tuple[List[int], List[int], List[int]]:
    """Tokenize rendered pieces and mark the supervised tokens.

    Each piece is encoded on its own. The pieces are separated by special tokens and image
    placeholders, which the tokenizer splits out before anything else, so the result equals the
    tokenization of the whole conversation. A special token written inside a text piece is split
    out the same way, as in the official encoder: it is not kept as plain text.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
        pieces (Sequence[Piece]): Rendered conversation, see :func:`render_deepseek_v41_chat`.
        image_spans (Sequence[Tuple[List[int], List[int]]]): Token IDs and token types of the images,
            in the order of their placeholders; see :func:`image_span`. Empty for a conversation
            without images.

    Returns:
        Tuple[List[int], List[int], List[int]]: The token IDs; the labels, a token ID where the token
        is supervised and ``IGNORE_INDEX`` elsewhere; and the token types, ``TEXT`` outside the image
        spans.
    """
    placeholders = sum(piece.image for piece in pieces)
    if placeholders != len(image_spans):
        if placeholders and not image_spans:
            raise NotImplementedError(
                "DeepSeek-V4.1 text chat template takes no images; use DeepseekV41VLTokenizeFunction"
            )
        raise RuntimeError(
            f"The conversation has {placeholders} image placeholders, got {len(image_spans)} image spans"
        )
    check_special_tokens(tokenizer)
    input_ids: List[int] = []
    labels: List[int] = []
    token_types: List[int] = []
    next_image = 0
    for piece in pieces:
        if piece.image:
            ids, types = image_spans[next_image]
            next_image += 1
        elif piece.special:
            ids, types = [tokenizer.convert_tokens_to_ids(piece.text)], []
        elif piece.text:
            ids, types = tokenizer.encode(piece.text, add_special_tokens=False), []
        else:
            continue
        input_ids.extend(ids)
        labels.extend(ids if piece.supervised else [IGNORE_INDEX] * len(ids))
        token_types.extend(types or [TEXT] * len(ids))
    return input_ids, labels, token_types


def tokenize_deepseek_v41_chat(
    tokenizer: PreTrainedTokenizer, messages: List[Dict[str, Any]], *, add_generation_prompt: bool = False
) -> Tuple[List[int], List[int]]:
    """Tokenize a conversation and mark the supervised tokens.

    Each piece is encoded on its own. The pieces are separated by special tokens, which the tokenizer
    splits out before anything else, so the result equals the tokenization of the whole conversation.
    An image block raises ``NotImplementedError``: the text backbone takes no images.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
        messages (List[Dict[str, Any]]): Chat messages, see :func:`render_deepseek_v41_chat`.
        add_generation_prompt (bool): Append the assistant prompt after the last message.

    Returns:
        Tuple[List[int], List[int]]: The token IDs, and the labels: a token ID where the token is
        supervised, ``IGNORE_INDEX`` elsewhere.
    """
    pieces = render_deepseek_v41_chat(messages, add_generation_prompt=add_generation_prompt)
    input_ids, labels, _ = tokenize_deepseek_v41_pieces(tokenizer, pieces)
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
        messages = self._loss_messages(chat_template)
        input_ids, labels = tokenize_deepseek_v41_chat(
            tokenizer, messages, add_generation_prompt=add_generation_prompt
        )
        return {"input_ids": input_ids, "labels": labels}

    def tokenize_with_images(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: Optional[HybridChatTemplate] = None,
        *,
        image_spans: Sequence[Tuple[List[int], List[int]]],
    ) -> Dict[str, List[int]]:
        """Tokenize the conversation with its images expanded into their spans.

        Args:
            tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
            chat_template (Optional[HybridChatTemplate]): Its ``only_last_assistant_loss`` keeps the
                loss on the last assistant message only.
            image_spans (Sequence[Tuple[List[int], List[int]]]): Token IDs and token types of the
                images, in the order of the image blocks; see :func:`image_span`.

        Returns:
            Dict[str, List[int]]: ``input_ids``, ``labels`` and ``mm_token_type_ids`` (the token
            types) of the conversation.
        """
        self._reject_tools()
        pieces = render_deepseek_v41_chat(self._loss_messages(chat_template))
        input_ids, labels, token_types = tokenize_deepseek_v41_pieces(tokenizer, pieces, image_spans)
        return {"input_ids": input_ids, "labels": labels, "mm_token_type_ids": token_types}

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

    def _reject_tools(self) -> None:
        if self.tools:
            raise NotImplementedError(
                "DeepSeek-V4.1 chat template does not render tools; pre-render them with the official encoder"
            )
