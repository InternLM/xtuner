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

An image block of a user message renders as the image placeholder ``<｜deepseek_image｜>``, with the
text blocks around it joined by blank lines as the official encoder does. The text backbone takes no
images, so :func:`tokenize_deepseek_v41_chat` rejects the placeholder. The VL tokenize function of the
dataset pipeline gives each one its image span with :func:`tokenize_deepseek_v41_pieces`.
"""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Dict, List, Literal, NamedTuple, Optional, Tuple

import torch
from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt
from torch.distributed.device_mesh import DeviceMesh
from typing_extensions import Self

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.data_proto.templates import HybridChatTemplate
from xtuner.v1.data_proto.utils import split_for_sequence_parallel
from xtuner.v1.utils import IGNORE_INDEX

from .deepseek_v41_tools import (
    append_assistant_literal,
    iter_content_parts,
    merge_tool_results,
    render_tool_calls,
    render_tool_schemas,
)
from .literal_tokens import encode_with_literal_spans


BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>"
USER = "<｜User｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
THINK_START = "<think>"
THINK_END = "</think>"
ASSISTANT = ASSISTANT_TOKEN + THINK_END
SPECIAL_TOKENS = (BOS, SYSTEM, USER, ASSISTANT_TOKEN, THINK_END, EOS, THINK_START)
# One image block of the content, before it is expanded into its image span.
IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"

# DeepSeek-V4.1 native ``token_types``, carried in per-item ``token_types`` and
# ``V41ImageMarkersExtra`` (``extras["v41_image_markers"]``). The language model sees one image as
# ``[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]``, every position of
# it carrying ``image_token_id`` in ``input_ids`` and distinguished by ``token_types`` (``TEXT=-1`` elsewhere).
# ``SequenceContext.mm_token_type_ids`` separately keeps the shared ``ModalityId`` values (0=text, 1=image).
TEXT = -1
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)

_ROLES = ("system", "user", "assistant", "tool", "latest_reminder")
# Images travel in user messages, where the dataset's media collector looks for them.
_IMAGE_TYPES = ("image", "image_url")
_EFFORT = {"low": 50, "high": 75, "max": 100}
ThinkingMode = Literal["chat", "thinking"]


class V41ImageMarkersExtra:
    """DeepSeek-V4.1 image span markers carried in
    ``SequenceContext.extras["v41_image_markers"]``.

    Plain ``__slots__`` class (never ``@dataclass``) implementing ``ContextExtra`` so FSDP2 and ``sp_batch_broadcast``
    handle it without ``dataclasses.replace`` or pickling tensors. After ``split_sp``, ``raw_markers`` retains the full
    padded row (with SP ``TEXT`` padding, matching ``raw_input_ids``) so vision SP merging can read
    ``unsharded_markers`` without an SP ``all_gather``.
    """

    __slots__ = ("markers", "raw_markers")
    is_visual: ClassVar[bool] = True

    def __init__(self, markers: torch.Tensor, raw_markers: torch.Tensor | None = None) -> None:
        self.markers = markers
        self.raw_markers = raw_markers

    @property
    def unsharded_markers(self) -> torch.Tensor:
        """Global markers before SP sharding (``raw_markers`` when present,
        else ``markers``)."""
        return self.raw_markers if self.raw_markers is not None else self.markers

    def to(self, device: torch.device | str) -> Self:
        return type(self)(
            self.markers.to(device),
            self.raw_markers.to(device) if self.raw_markers is not None else None,
        )

    def split_sp(self, sp_mesh: DeviceMesh, *, pad_len: int) -> Self:
        if pad_len < 0:
            raise ValueError(f"V41ImageMarkersExtra.split_sp pad_len must be >= 0, got {pad_len}")
        # Pad with TEXT (-1) like SequenceContext.split() pads input_ids; raw_markers keeps the whole padded row.
        padded = torch.nn.functional.pad(self.markers, (0, pad_len), value=TEXT) if pad_len > 0 else self.markers
        return type(self)(split_for_sequence_parallel(padded, dim=-1, sp_mesh=sp_mesh), raw_markers=padded)

    @classmethod
    def fill_missing(cls, seq_ctx: SequenceContext, reference: Self) -> Self:
        """Fill TEXT (-1) for a text/padding segment missing this extra; reject
        visual segments."""
        if seq_ctx.pixel_values is not None or seq_ctx.image_grid_thw is not None:
            raise ValueError("Cannot pack a visual sequence without v41_image_markers")
        if seq_ctx.input_ids is not None:
            token_shape = seq_ctx.input_ids.shape
        elif seq_ctx.inputs_embeds is not None:
            token_shape = seq_ctx.inputs_embeds.shape[:-1]
        else:
            raise ValueError("Filling missing v41_image_markers requires input_ids or inputs_embeds")
        return cls(reference.markers.new_full(token_shape, TEXT), raw_markers=None)

    def to_broadcast_payload(self) -> dict[str, Any]:
        return {"markers": self.markers, "raw_markers": self.raw_markers}

    @classmethod
    def from_broadcast_payload(cls, payload: Mapping[str, Any]) -> Self:
        return cls(markers=payload["markers"], raw_markers=payload.get("raw_markers"))

    @classmethod
    def cat(cls, extras: Sequence[Self], seq_ctxs: Sequence[SequenceContext]) -> Self:
        if not extras:
            raise ValueError("Cannot concatenate an empty V41ImageMarkersExtra sequence")
        if any(e.markers.ndim == 0 for e in extras):
            raise ValueError("V41ImageMarkersExtra.cat requires at least 1D markers, got 0D tensor")
        batch_shape = extras[0].markers.shape[:-1]
        if any(e.markers.shape[:-1] != batch_shape for e in extras):
            raise ValueError(
                f"V41ImageMarkersExtra.cat requires matching non-sequence shapes, "
                f"got {[tuple(e.markers.shape) for e in extras]}"
            )
        if seq_ctxs:
            if len(seq_ctxs) != len(extras):
                raise ValueError(
                    f"V41ImageMarkersExtra.cat got {len(extras)} extras for {len(seq_ctxs)} sequence contexts"
                )
            for e, ctx in zip(extras, seq_ctxs):
                if ctx.input_ids is not None:
                    ctx_len = ctx.input_ids.shape[-1]
                elif ctx.inputs_embeds is not None:
                    ctx_len = ctx.inputs_embeds.shape[-2]
                else:
                    raise ValueError("V41ImageMarkersExtra.cat requires input_ids or inputs_embeds on each context")
                if e.markers.shape[-1] != ctx_len:
                    raise ValueError(
                        f"V41ImageMarkersExtra markers length {e.markers.shape[-1]} != "
                        f"SequenceContext token length {ctx_len}"
                    )
        # cat 只在未切分的上下文上运行，合并后的负载回到未切分语义（raw_markers=None）。
        return cls(torch.cat([e.markers for e in extras], dim=-1), raw_markers=None)


class Piece(NamedTuple):
    """One stretch of the rendered conversation.

    Attributes:
        text (str): A special token, or text between special tokens.
        supervised (bool): Whether the tokens count towards the loss.
        special (bool): Whether ``text`` is one special token.
        image (bool): Whether ``text`` is the placeholder of one image, to be expanded into its
            image span.
        literal_spans (list[tuple[int, int]] | None): Data fields in the piece, excluding controls
            introduced by the template.
    """

    text: str
    supervised: bool
    special: bool
    image: bool = False
    literal_spans: list[tuple[int, int]] | None = None


def _reject_placeholder(text: str) -> None:
    if IMAGE_PLACEHOLDER in text:
        raise ValueError(
            f"Text contains the image placeholder {IMAGE_PLACEHOLDER!r}: give the image as an image block"
        )


def _literal_spans(text: str, enabled: bool, offset: int = 0) -> list[tuple[int, int]] | None:
    if not enabled:
        return None
    return [(offset, offset + len(text))] if text else []


def _content_pieces(message: dict[str, Any], literal_special_tokens: bool) -> list[Piece]:
    # Keep adjacent text (including tool_result tags) together so that BPE sees every token boundary.
    pieces = []
    texts: list[str] = []

    def flush_text() -> None:
        if texts:
            text = "".join(texts)
            pieces.append(Piece(text, False, False, literal_spans=_literal_spans(text, literal_special_tokens)))
            texts.clear()

    for part in iter_content_parts(message):
        if isinstance(part, str):
            texts.append(part)
            continue
        if part.get("type") not in _IMAGE_TYPES:
            raise NotImplementedError(
                f"DeepSeek-V4.1 chat template renders text and image blocks, got a {part.get('type')!r} block"
            )
        if message.get("role") != "user":
            raise NotImplementedError(
                "DeepSeek-V4.1 chat template renders image blocks in user messages only, got a "
                f"{message.get('role')!r} message"
            )
        flush_text()
        pieces.append(Piece(IMAGE_PLACEHOLDER, False, True, image=True))
    flush_text()
    return pieces


def _reasoning(message: dict[str, Any]) -> str:
    primary, alias = message.get("reasoning_content"), message.get("thinking")
    if primary is not None and alias is not None and primary != alias:
        raise ValueError("Conflicting reasoning_content and thinking")
    value = primary if primary is not None else alias
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("DeepSeek-V4.1 reasoning_content must be a string")
    return value


def _effort_prefix(effort: str | int | None) -> str:
    if effort is None:
        effort = "max"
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
    literal_special_tokens: bool = True,
) -> list[Piece]:
    """Render the prompt and its assistant supervision boundaries.

    Args:
        messages (list[dict[str, Any]]): OpenAI messages with optional assistant ``loss`` flags.
        add_generation_prompt (bool): Append an unsupervised assistant header.
        tools (list[dict[str, Any]] | None): Function schemas for the first system message.
        thinking_mode (ThinkingMode | None): Infer thinking from reasoning or effort when omitted.
        reasoning_effort (str | int | None): Budget from 1 to 100, low, high or max (default in thinking mode).
        drop_thinking (bool): Drop historical reasoning in conversations without tool schemas.
        literal_special_tokens (bool): Encode added-token spellings in data as ordinary text.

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
        content = _content_pieces(message, literal_special_tokens)
        if role == "user":
            pieces += [Piece(USER, False, True), *content]
            continue
        text = "".join(piece.text for piece in content)
        if role == "system":
            prefix = effort if thinking and i == 0 else ""
            spans = _literal_spans(text, literal_special_tokens, len(prefix))
            text = prefix + text
            if message.get("tools"):
                text += "\n\n"
                text += render_tool_schemas(message["tools"], literal_spans=spans, offset=len(text))
            pieces += [Piece(SYSTEM, False, True), Piece(text, False, False, literal_spans=spans)]
        elif role == "latest_reminder":
            prefix = "<｜latest_reminder｜>"
            spans = _literal_spans(text, literal_special_tokens, len(prefix))
            pieces.append(Piece(prefix + text, False, False, literal_spans=spans))
        else:
            # A missing loss flag can be serialized as null. Both forms keep supervision.
            loss = message.get("loss")
            supervised = True if loss is None else bool(loss)
            reason = _reasoning(message)
            _reject_placeholder(reason)
            keep = thinking and (not drop_history or i > last_user)
            pieces += [Piece(ASSISTANT_TOKEN, False, True), Piece(THINK_START if keep else THINK_END, False, True)]
            if keep:
                spans = [] if literal_special_tokens else None
                append_assistant_literal("", reason, spans)
                pieces += [Piece(reason, supervised, False, literal_spans=spans), Piece(THINK_END, supervised, True)]
            # 答案和工具调用共享 BPE 边界，仅模板生成的 DSML 标记与 8 个 Grounding 标记保留控制符 ID。
            spans = [] if literal_special_tokens else None
            append_assistant_literal("", text, spans)
            text += render_tool_calls(message.get("tool_calls") or [], literal_spans=spans, offset=len(text))
            pieces.append(Piece(text, supervised, False, literal_spans=spans))
            if not message.get("wo_eos", False):
                pieces.append(Piece(EOS, supervised, True))
    if add_generation_prompt:
        pieces += [Piece(ASSISTANT_TOKEN, False, True), Piece(THINK_START if thinking else THINK_END, False, True)]
    for piece in pieces:
        if not piece.image:
            _reject_placeholder(piece.text)
    return pieces


def check_special_tokens(tokenizer: PreTrainedTokenizer, added_vocab: Mapping[str, int] | None = None) -> set[int]:
    """Fail early, with ``ValueError``, when the tokenizer does not carry the
    special tokens as single added tokens.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
        added_vocab (Mapping[str, int] | None): Pre-fetched added vocabulary, if available.

    Returns:
        set[int]: All added IDs for checking literal data fields across the conversation.
    """
    added = tokenizer.get_added_vocab() if added_vocab is None else added_vocab
    for token in SPECIAL_TOKENS:
        if token not in added:
            raise ValueError(f"The tokenizer does not carry {token} as a single added token")
        if hasattr(tokenizer, "backend_tokenizer"):
            ids, _ = encode_with_literal_spans(tokenizer, token, None)
        else:
            ids = tokenizer.encode(token, add_special_tokens=False)
        if len(ids) != 1 or ids[0] != added[token]:
            raise ValueError(f"The tokenizer does not carry {token} as a single added token")
    return set(added.values())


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
    """Tokens of one image span: the tokens of the grid, one
    ``[IMAGE_NEW_LINE]`` per row, ``[IMAGE_START]`` and ``[IMAGE_END]``.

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
    added_vocab = tokenizer.get_added_vocab()
    added_ids = check_special_tokens(tokenizer, added_vocab)
    input_ids: List[int] = []
    labels: List[int] = []
    token_types: List[int] = []
    next_image = 0
    for piece in pieces:
        if piece.image:
            ids, types = image_spans[next_image]
            next_image += 1
        elif piece.special:
            token_id = added_vocab.get(piece.text)
            if token_id is None:
                raise ValueError(f"Tokenizer does not define control token {piece.text!r}")
            ids, types = [token_id], []
        elif piece.text and (piece.literal_spans is not None or hasattr(tokenizer, "backend_tokenizer")):
            ids, _ = encode_with_literal_spans(tokenizer, piece.text, piece.literal_spans, added_ids=added_ids)
            types = []
        elif piece.text:
            ids, types = tokenizer.encode(piece.text, add_special_tokens=False), []
        else:
            continue
        input_ids.extend(ids)
        labels.extend(ids if piece.supervised else [IGNORE_INDEX] * len(ids))
        token_types.extend(types or [TEXT] * len(ids))
    return input_ids, labels, token_types


def tokenize_deepseek_v41_chat(
    tokenizer: PreTrainedTokenizer,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    tools: list[dict[str, Any]] | None = None,
    thinking_mode: ThinkingMode | None = None,
    reasoning_effort: str | int | None = None,
    drop_thinking: bool = True,
    literal_special_tokens: bool = True,
) -> tuple[list[int], list[int]]:
    """Tokenize a text-only conversation.

    Args:
        tokenizer (PreTrainedTokenizer): DeepSeek-V4.1 tokenizer.
        messages (list[dict[str, Any]]): OpenAI messages.
        add_generation_prompt (bool): Append an unsupervised assistant header.
        tools (list[dict[str, Any]] | None): Function schemas.
        thinking_mode (ThinkingMode | None): Chat or thinking mode, inferred if absent.
        reasoning_effort (str | int | None): Reasoning budget, defaulting to max in thinking mode.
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
        literal_special_tokens=literal_special_tokens,
    )
    input_ids, labels, _ = tokenize_deepseek_v41_pieces(tokenizer, pieces)
    return input_ids, labels


class DeepseekV41ChatMessages(BaseModel):
    """A DeepSeek-V4.1-Flash chat or thinking conversation.

    Args:
        messages (List[Dict[str, Any]]): Chat messages, see :func:`render_deepseek_v41_chat`.
        tools (list[dict[str, Any]] | None): Function definitions for the system prompt.
        thinking_mode (ThinkingMode | None): Infer the mode from the sample when omitted.
        reasoning_effort (str | int | None): Numeric effort or low/high/max (default when thinking).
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
        """Read the same per-sample options on the text and image paths.

        Args:
            messages (list[dict[str, Any]]): Messages after any dataset system prompt insertion.
            sample (dict[str, Any]): The original JSONL row.

        Returns:
            DeepseekV41ChatMessages: The conversation with its rendering options.
        """
        chat = cls(
            messages=messages,
            tools=sample.get("tools"),
            thinking_mode=sample.get("thinking_mode"),
            reasoning_effort=sample.get("reasoning_effort"),
            drop_thinking=sample.get("drop_thinking", True),
        )
        # Some SFT datasets spell non-thinking chat as an explicit "none" effort.
        if chat.reasoning_effort == "none":
            if chat.thinking_mode == "thinking" or any(_reasoning(m) for m in chat.messages):
                raise ValueError("reasoning_effort='none' conflicts with thinking mode or reasoning content")
            chat.thinking_mode = "chat"
            chat.reasoning_effort = None
        return chat

    def get_prompt(self, chat_template=None, add_generation_prompt: bool = False) -> str:
        """Render the conversation.

        Args:
            chat_template (Optional[HybridChatTemplate]): Unused; the layout is fixed.
            add_generation_prompt (bool): Append the assistant prompt after the last message.

        Returns:
            str: The rendered conversation.
        """
        pieces = self._render(chat_template, add_generation_prompt)
        return "".join(piece.text for piece in pieces)

    def tokenize(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template=None,
        *,
        add_generation_prompt: bool = False,
        literal_special_tokens: bool = True,
        **kwargs,
    ) -> Dict[str, List[int]]:
        """Tokenize the conversation with the labels of the supervised tokens.

        Args:
            tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
            chat_template (Optional[HybridChatTemplate]): Its ``only_last_assistant_loss`` keeps the
                loss on the last assistant message only.
            add_generation_prompt (bool): Append the assistant prompt after the last message.
            literal_special_tokens (bool): Encode control-token spellings in data as ordinary text by default.

        Returns:
            Dict[str, List[int]]: ``input_ids`` and ``labels`` of the conversation.
        """
        pieces = self._render(chat_template, add_generation_prompt, literal_special_tokens=literal_special_tokens)
        input_ids, labels, _ = tokenize_deepseek_v41_pieces(tokenizer, pieces)
        return {"input_ids": input_ids, "labels": labels}

    def tokenize_with_images(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: Optional[HybridChatTemplate] = None,
        *,
        image_spans: Sequence[Tuple[List[int], List[int]]],
        literal_special_tokens: bool = True,
    ) -> Dict[str, List[int]]:
        """Tokenize the conversation with its images expanded into their spans.

        Args:
            tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
            chat_template (Optional[HybridChatTemplate]): Its ``only_last_assistant_loss`` keeps the
                loss on the last assistant message only.
            image_spans (Sequence[Tuple[List[int], List[int]]]): Token IDs and token types of the
                images, in the order of the image blocks; see :func:`image_span`.
            literal_special_tokens (bool): Preserve literal control-token spellings in data.

        Returns:
            Dict[str, List[int]]: ``input_ids``, ``labels`` and ``token_types`` (native DeepSeek-V4.1
            token types: ``TEXT=-1`` for text and ``0..3`` inside image spans, carried into
            ``V41ImageMarkersExtra`` by ``deepseek_v41_vl_sft_collator``) of the conversation.
        """
        pieces = self._render(chat_template, literal_special_tokens=literal_special_tokens)
        input_ids, labels, token_types = tokenize_deepseek_v41_pieces(tokenizer, pieces, image_spans)
        return {"input_ids": input_ids, "labels": labels, "token_types": token_types}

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

    def _render(
        self,
        chat_template: HybridChatTemplate | None,
        add_generation_prompt: bool = False,
        *,
        literal_special_tokens: bool = True,
    ) -> list[Piece]:
        return render_deepseek_v41_chat(
            self._loss_messages(chat_template),
            add_generation_prompt=add_generation_prompt,
            tools=self.tools,
            thinking_mode=self.thinking_mode,
            reasoning_effort=self.reasoning_effort,
            drop_thinking=self.drop_thinking,
            literal_special_tokens=literal_special_tokens,
        )
