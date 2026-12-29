# Copyright (c) OpenMMLab. All rights reserved.
"""Chat template of DeepSeek-V4.1-Flash for chat, thinking and tool use.

This is the layout the AutoModel recipes fine-tune with::

    <｜begin▁of▁sentence｜><｜System｜>{system}<｜User｜>{user}<｜Assistant｜></think>{answer}
    <｜end▁of▁sentence｜><｜User｜>{user}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>…

Every message is rendered in place: a system message, also in the middle of a conversation, is
``<｜System｜>`` and its content; a user message is ``<｜User｜>`` and its content; an assistant message
is the prompt ``<｜Assistant｜></think>`` followed by its content and ``<｜end▁of▁sentence｜>``.

Only the text of an assistant message and its ``<｜end▁of▁sentence｜>`` are supervised. The prompt
``<｜Assistant｜></think>`` is what the model is given at inference and stays outside the supervised
span.

In thinking mode the prompt ends with ``<think>``. The assistant generates its ``reasoning_content``,
``</think>``, answer, DSML calls and EOS. Tool definitions and results stay outside the loss.

An image block renders as an unsupervised placeholder ``<｜deepseek_image｜>``, with the
text blocks around it joined by blank lines as the official encoder does. Text containing the
placeholder is rejected regardless of ``literal_special_tokens``. The text backbone takes no
images, so :func:`tokenize_deepseek_v41_chat` rejects the placeholder. The VL tokenize function of the
dataset pipeline gives each one its image span with :func:`tokenize_deepseek_v41_pieces`.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Dict, List, Literal, NamedTuple, Optional, Tuple

import torch
from pydantic import BaseModel, ConfigDict, PrivateAttr, StrictBool, StrictInt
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
from .literal_tokens import append_literal, encode_with_literal_spans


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
_IMAGE_TYPES = ("image", "image_url")
_EFFORT = {"low": 50, "high": 75, "max": 100}
_TASK_TOKENS = {
    "action": "<｜action｜>",
    "query": "<｜query｜>",
    "authority": "<｜authority｜>",
    "domain": "<｜domain｜>",
    "title": "<｜title｜>",
    "read_url": "<｜read_url｜>",
}
ThinkingMode = Literal["chat", "thinking"]


class V41ImageMarkersExtra:
    """DeepSeek-V4.1 image span markers carried in
    ``SequenceContext.extras["v41_image_markers"]``.

    Plain ``__slots__`` class (never ``@dataclass``) implementing ``ContextExtra`` so FSDP2 and ``sp_batch_broadcast``
    handle it without ``dataclasses.replace`` or pickling tensors. After ``split_sp``, ``raw_markers`` retains the full
    padded row (with SP ``TEXT`` padding, matching ``raw_input_ids``) so vision SP merging can read
    ``unsharded_markers`` without an SP ``all_gather``.
    """

    __slots__ = ("markers", "raw_markers", "image_count", "non_text_count")
    is_visual: ClassVar[bool] = True

    def __init__(
        self,
        markers: torch.Tensor,
        raw_markers: torch.Tensor | None = None,
        *,
        image_count: int | None = None,
        non_text_count: int | None = None,
    ) -> None:
        self.markers = markers
        self.raw_markers = raw_markers
        unsharded = raw_markers if raw_markers is not None else markers
        if (image_count is None or non_text_count is None) and unsharded.device.type == "cpu":
            # Python int counts cached at CPU construction (and carried through `to`/`split_sp`/`cat`)
            # so the model never pays a host sync to read them from a GPU tensor.
            if image_count is None:
                image_count = int((unsharded == IMAGE).sum().item())
            if non_text_count is None:
                non_text_count = int((unsharded != TEXT).sum().item())
        self.image_count = image_count
        self.non_text_count = non_text_count

    @property
    def unsharded_markers(self) -> torch.Tensor:
        """Global markers before SP sharding (``raw_markers`` when present,
        else ``markers``)."""
        return self.raw_markers if self.raw_markers is not None else self.markers

    def to(self, device: torch.device | str) -> Self:
        return type(self)(
            self.markers.to(device),
            self.raw_markers.to(device) if self.raw_markers is not None else None,
            image_count=self.image_count,
            non_text_count=self.non_text_count,
        )

    def split_sp(self, sp_mesh: DeviceMesh, *, pad_len: int) -> Self:
        if pad_len < 0:
            raise ValueError(f"V41ImageMarkersExtra.split_sp pad_len must be >= 0, got {pad_len}")
        # Pad with TEXT (-1) like SequenceContext.split() pads input_ids; raw_markers keeps the whole padded row.
        padded = torch.nn.functional.pad(self.markers, (0, pad_len), value=TEXT) if pad_len > 0 else self.markers
        return type(self)(
            split_for_sequence_parallel(padded, dim=-1, sp_mesh=sp_mesh),
            raw_markers=padded,
            image_count=self.image_count,
            non_text_count=self.non_text_count,
        )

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
        return cls(reference.markers.new_full(token_shape, TEXT), raw_markers=None, image_count=0, non_text_count=0)

    def to_broadcast_payload(self) -> dict[str, Any]:
        return {
            "markers": self.markers,
            "raw_markers": self.raw_markers,
            "image_count": self.image_count,
            "non_text_count": self.non_text_count,
        }

    @classmethod
    def from_broadcast_payload(cls, payload: Mapping[str, Any]) -> Self:
        return cls(
            markers=payload["markers"],
            raw_markers=payload.get("raw_markers"),
            image_count=payload.get("image_count"),
            non_text_count=payload.get("non_text_count"),
        )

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
        image_count: int | None
        non_text_count: int | None
        if all(e.raw_markers is None and e.image_count is not None and e.non_text_count is not None for e in extras):
            image_count = sum(e.image_count or 0 for e in extras)
            non_text_count = sum(e.non_text_count or 0 for e in extras)
        else:
            image_count = non_text_count = None
        return cls(
            torch.cat([e.markers for e in extras], dim=-1),
            raw_markers=None,
            image_count=image_count,
            non_text_count=non_text_count,
        )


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
        reply_end (bool): Last piece of a complete assistant reply.
    """

    text: str
    supervised: bool
    special: bool
    image: bool = False
    literal_spans: list[tuple[int, int]] | None = None
    reply_end: bool = False


def _reject_placeholder(text: str) -> None:
    if IMAGE_PLACEHOLDER in text:
        raise ValueError(
            f"Text contains the image placeholder {IMAGE_PLACEHOLDER!r}: give the image as an image block"
        )


def _starts_turn(index: int, message: dict[str, Any]) -> bool:
    """Match official find_last_user_index: mid-system starts a turn; pure
    tool_result user does not."""
    role = message["role"]
    if role == "system":
        return index > 0
    if role != "user":
        return False
    blocks = message.get("content_blocks")
    if blocks is None:
        blocks = message.get("content")
    return (
        not isinstance(blocks, list)
        or not blocks
        or any(isinstance(b, Mapping) and b.get("type") in ("text", *_IMAGE_TYPES) for b in blocks)
    )


def _content_pieces(
    message: dict[str, Any], literal_special_tokens: bool, *, prefix: str = "", supervised: bool = False
) -> list[Piece]:
    # 图片切分 BPE 文本段，模板前缀和工具后缀分别与首尾正文一起编码。
    role = message["role"]
    append_text = append_assistant_literal if role == "assistant" else append_literal
    pieces: list[Piece] = []
    texts: list[str] = []

    def flush_text(*, final: bool = False) -> None:
        spans: list[tuple[int, int]] | None = [] if literal_special_tokens else None
        text = append_text("" if pieces else prefix, "".join(texts), spans)
        texts.clear()
        if final and role == "system":
            if message.get("tools"):
                text += "\n\n"
                text += render_tool_schemas(message["tools"], literal_spans=spans, offset=len(text))
            if message.get("response_format"):
                text += "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n"
                text = append_literal(text, json.dumps(message["response_format"], ensure_ascii=False), spans, 0)
        if final and role == "assistant" and message.get("tool_calls"):
            text += render_tool_calls(message["tool_calls"], literal_spans=spans, offset=len(text))
        if text:
            pieces.append(Piece(text, supervised, False, literal_spans=spans))

    for part in iter_content_parts(message):
        if isinstance(part, str):
            texts.append(part)
            continue
        if part.get("type") not in _IMAGE_TYPES:
            raise NotImplementedError(
                f"DeepSeek-V4.1 chat template renders text and image blocks, got a {part.get('type')!r} block"
            )
        if role == "latest_reminder":
            raise NotImplementedError("DeepSeek-V4.1 latest_reminder accepts text only")
        flush_text()
        pieces.append(Piece(IMAGE_PLACEHOLDER, False, True, image=True))
    flush_text(final=True)
    return pieces


def _reasoning(message: dict[str, Any]) -> str:
    if message.get("thinking") is not None:
        raise ValueError("Unsupported message field 'thinking'. Use 'reasoning_content' instead.")
    value = message.get("reasoning_content")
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
        # content_blocks 可能覆盖原正文，合并前先检查占位符。
        content = message.get("content")
        if isinstance(content, str) and "content_blocks" in message:
            _reject_placeholder(content)
        elif isinstance(content, list) and "content_blocks" in message:
            for part in iter_content_parts({"role": message.get("role"), "content": content}):
                if isinstance(part, str):
                    _reject_placeholder(part)
        role = message.get("role")
        if role not in _ROLES:
            raise NotImplementedError(f"Unknown DeepSeek-V4.1 role: {role!r}")
        if role != "assistant" and (_reasoning(message) or message.get("tool_calls")):
            raise ValueError("Only an assistant may supply reasoning or tool calls")
        if role != "system" and message.get("tools"):
            raise ValueError("Put tool schemas on a system message or the sample")
        if message.get("task") is not None and (role != "user" or message["task"] not in _TASK_TOKENS):
            raise ValueError(f"Invalid DeepSeek-V4.1 task {message['task']!r} on role {role!r}")
    if tools:
        if not messages:
            raise ValueError("A sample with tools must contain messages")
        if messages[0]["role"] == "system":
            if messages[0].get("tools") and messages[0]["tools"] != tools:
                raise ValueError("Conflicting tools on the sample and first system message")
            messages = [{**messages[0], "tools": tools}, *messages[1:]]
        else:
            messages = [{"role": "system", "content": "", "tools": tools}, *messages]
    return merge_tool_results(messages)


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
        thinking_mode (ThinkingMode | None): Defaults to ``"thinking"`` when omitted (official DeepSeek-V4.1 default).
        reasoning_effort (str | int | None): Budget from 1 to 100, low, high or max (default in thinking mode).
        drop_thinking (bool): Drop historical reasoning in conversations without tool schemas.
        literal_special_tokens (bool): Encode control-token spellings in data as ordinary text by default.

    Returns:
        list[Piece]: Rendered conversation, beginning with BOS.
    """
    chat = DeepseekV41ChatMessages(
        messages=messages,
        tools=tools,
        thinking_mode=thinking_mode,
        reasoning_effort=reasoning_effort,
        drop_thinking=drop_thinking,
    )
    return chat._render(None, add_generation_prompt, literal_special_tokens=literal_special_tokens)


def _render_prepared(
    messages: list[dict[str, Any]],
    *,
    thinking_mode: ThinkingMode | None,
    reasoning_effort: str | int | None,
    drop_thinking: bool,
    add_generation_prompt: bool,
    literal_special_tokens: bool,
) -> list[Piece]:
    thinking = thinking_mode != "chat"
    effort = _effort_prefix(reasoning_effort)
    drop_history = drop_thinking and not any(m.get("tools") for m in messages)
    last_user = max((i for i, m in enumerate(messages) if _starts_turn(i, m)), default=-1)
    pieces = [Piece(BOS, False, True)]
    if thinking and messages and messages[0]["role"] != "system":
        pieces += [
            Piece(SYSTEM, False, True),
            Piece(effort, False, False, literal_spans=[] if literal_special_tokens else None),
        ]
    for i, message in enumerate(messages):
        role = message["role"]
        next_role = messages[i + 1]["role"] if i + 1 < len(messages) else None
        if role == "user":
            pieces.append(Piece(USER, False, True))
            pieces.extend(_content_pieces(message, literal_special_tokens))
        elif role == "system":
            pieces.append(Piece(SYSTEM, False, True))
            prefix = effort if thinking and i == 0 else ""
            pieces.extend(_content_pieces(message, literal_special_tokens, prefix=prefix))
        elif role == "latest_reminder":
            pieces.extend(_content_pieces(message, literal_special_tokens, prefix="<｜latest_reminder｜>"))
        else:
            prev_has_task = i > 0 and messages[i - 1].get("task") is not None
            reason = _reasoning(message)
            # 历史推理可能不生成 Piece，丢弃前也要检查占位符。
            _reject_placeholder(reason)
            keep = thinking and not prev_has_task and (not drop_history or i > last_user)
            # A missing loss flag can be serialized as null. Both forms keep supervision.
            # Do not supervise historical thinking turns whose reasoning was stripped (prefix is </think>, not <think>).
            loss = message.get("loss")
            supervised = (
                (True if loss is None else bool(loss))
                and message.get("mask", 1) != 0
                and (not thinking or prev_has_task or keep)
            )
            if keep:
                spans: list[tuple[int, int]] | None = [] if literal_special_tokens else None
                append_assistant_literal("", reason, spans)
                pieces += [Piece(reason, supervised, False, literal_spans=spans), Piece(THINK_END, supervised, True)]
            pieces.extend(_content_pieces(message, literal_special_tokens, supervised=supervised))
            if not message.get("wo_eos", False):
                pieces.append(Piece(EOS, supervised, True))
            # 仅无 EOS 且紧邻另一条助手消息时，下一段仍属于本次回复。
            if not (message.get("wo_eos") and next_role == "assistant"):
                pieces[-1] = pieces[-1]._replace(reply_end=True)

        if next_role not in (None, "assistant", "latest_reminder"):
            continue
        task = message.get("task")
        needs_header = role == "user" or (role == "system" and i > 0)
        if next_role is None:
            needs_header = add_generation_prompt and role != "latest_reminder"
        if task == "action" or (task is None and needs_header):
            start_thinking = thinking and (task == "action" or not drop_history or i >= last_user)
            pieces += [
                Piece(ASSISTANT_TOKEN, False, True),
                Piece(THINK_START if start_thinking else THINK_END, False, True),
            ]
        if task is not None:
            pieces.append(Piece(_TASK_TOKENS[task], False, True))
    for piece in pieces:
        if not piece.image:
            _reject_placeholder(piece.text)
    return pieces


def check_special_tokens(tokenizer: PreTrainedTokenizer, added_vocab: Mapping[str, int] | None = None) -> set[int]:
    """Fail early, with ``ValueError``, when the tokenizer does not carry the
    special tokens as single added tokens.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
        added_vocab (Mapping[str, int] | None): Added vocabulary already read by the caller.

    Returns:
        set[int]: All added IDs for checking literal data fields across the conversation.
    """
    if added_vocab is None:
        added_vocab = tokenizer.get_added_vocab()
    for token in SPECIAL_TOKENS:
        if token not in added_vocab:
            raise ValueError(f"The tokenizer does not carry {token} as a single added token")
        ids, _ = encode_with_literal_spans(tokenizer, token)
        if len(ids) != 1 or ids[0] != added_vocab[token]:
            raise ValueError(f"The tokenizer does not carry {token} as a single added token")
    return set(added_vocab.values())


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
    *,
    completed_ends: list[int] | None = None,
) -> Tuple[List[int], List[int], List[int]]:
    """Tokenize rendered pieces and mark the supervised tokens.

    Each piece is encoded on its own. Image placeholders expand before reply offsets are recorded.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
        pieces (Sequence[Piece]): Rendered conversation, see :func:`render_deepseek_v41_chat`.
        image_spans (Sequence[Tuple[List[int], List[int]]]): Token IDs and token types of the images,
            in the order of their placeholders; see :func:`image_span`. Empty for a conversation
            without images.
        completed_ends (list[int] | None): Output offsets of complete supervised replies.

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
    reply_has_loss = False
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
        reply_has_loss |= piece.supervised and bool(ids)
        if piece.reply_end:
            if reply_has_loss and completed_ends is not None:
                completed_ends.append(len(input_ids))
            reply_has_loss = False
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
        thinking_mode (ThinkingMode | None): Defaults to thinking when omitted.
        reasoning_effort (str | int | None): Reasoning budget, defaulting to max in thinking mode.
        drop_thinking (bool): Drop historical reasoning without tool schemas.
        literal_special_tokens (bool): Encode control-token spellings in data as ordinary text by default.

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
        thinking_mode (ThinkingMode | None): Defaults to thinking when omitted.
        reasoning_effort (str | int | None): Numeric effort or low/high/max (default when thinking).
        drop_thinking (bool): Drop earlier reasoning when no tools are defined.
    """

    model_config = ConfigDict(extra="forbid")
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    thinking_mode: ThinkingMode | None = None
    reasoning_effort: StrictInt | str | None = None
    drop_thinking: StrictBool = True
    _completed_ends: list[int] = PrivateAttr(default_factory=list)

    @property
    def ordered_messages(self) -> list[dict[str, Any]]:
        """One validated tool-result order for both media collection and
        rendering."""
        return _prepare_messages(self.messages, self.tools)

    @classmethod
    def from_sample(
        cls,
        messages: list[dict[str, Any]],
        sample: dict[str, Any],
        *,
        default_drop_thinking: bool = True,
    ) -> "DeepseekV41ChatMessages":
        """Read the same per-sample options on the text and image paths.

        Args:
            messages (list[dict[str, Any]]): Messages after any dataset system prompt insertion.
            sample (dict[str, Any]): The original JSONL row.
            default_drop_thinking (bool): Fallback when ``sample`` omits ``drop_thinking``.

        Returns:
            DeepseekV41ChatMessages: The conversation with its rendering options.
        """
        for key in ("thinking", "enable_thinking"):
            if sample.get(key) is not None:
                raise ValueError(f"Unsupported top-level {key!r}. Use 'thinking_mode' instead.")
        chat = cls(
            messages=messages,
            tools=sample.get("tools"),
            thinking_mode=sample.get("thinking_mode"),
            reasoning_effort=sample.get("reasoning_effort"),
            drop_thinking=sample.get("drop_thinking", default_drop_thinking),
        )
        # 逐条校验，避免前一条推理内容使后续消息的 thinking 别名漏检。
        has_reasoning = False
        for message in chat.messages:
            if _reasoning(message):
                has_reasoning = True
        # Some SFT datasets spell non-thinking chat as an explicit "none" effort.
        if chat.reasoning_effort == "none":
            if chat.thinking_mode == "thinking" or has_reasoning:
                raise ValueError("reasoning_effort='none' conflicts with thinking mode or reasoning content")
            chat.thinking_mode = "chat"
            chat.reasoning_effort = None
        elif chat.reasoning_effort is not None:
            _effort_prefix(chat.reasoning_effort)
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
        self._completed_ends = []
        input_ids, labels, _ = tokenize_deepseek_v41_pieces(tokenizer, pieces, completed_ends=self._completed_ends)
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
            literal_special_tokens (bool): Encode control-token spellings in data as ordinary text by default.

        Returns:
            Dict[str, List[int]]: ``input_ids``, ``labels`` and ``token_types`` (native DeepSeek-V4.1
            token types: ``TEXT=-1`` for text and ``0..3`` inside image spans, carried into
            ``V41ImageMarkersExtra`` by ``deepseek_v41_vl_sft_collator``) of the conversation.
        """
        pieces = self._render(chat_template, literal_special_tokens=literal_special_tokens)
        self._completed_ends = []
        input_ids, labels, token_types = tokenize_deepseek_v41_pieces(
            tokenizer, pieces, image_spans, completed_ends=self._completed_ends
        )
        return {"input_ids": input_ids, "labels": labels, "token_types": token_types}

    def sft_cutoff(self, labels: list[int], max_length: int) -> int:
        """Find a safe prefix for an overlong SFT row.

        Use the reply ends from this conversation's most recent tokenization. Neither masked image positions nor
        literal EOS tokens delimit replies.
        """
        if max_length < 0:
            raise ValueError("max_length must be non-negative")
        if len(labels) <= max_length:
            return len(labels)
        if self.thinking_mode == "chat" and not any(
            m.get("tools") or m.get("tool_calls") or m.get("role") == "tool" for m in self.ordered_messages
        ):
            return max_length
        return max((end for end in self._completed_ends if end <= max_length), default=0)

    def _loss_messages(self, chat_template: Optional[HybridChatTemplate]) -> List[Dict[str, Any]]:
        """The messages, with the loss kept on the last assistant message only
        when the chat template says so.

        The caller's messages are not modified.
        """
        messages = self.ordered_messages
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
        return _render_prepared(
            self._loss_messages(chat_template),
            add_generation_prompt=add_generation_prompt,
            thinking_mode=self.thinking_mode,
            reasoning_effort=self.reasoning_effort,
            drop_thinking=self.drop_thinking,
            literal_special_tokens=literal_special_tokens,
        )
