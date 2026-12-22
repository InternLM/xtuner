# Copyright (c) OpenMMLab. All rights reserved.
"""Chat template of DeepSeek-V4.1-Flash in its chat and thinking-with-tools
modes.

This is the layout the AutoModel recipes fine-tune with. Chat mode::

    <｜begin▁of▁sentence｜><｜System｜>{system}<｜User｜>{user}<｜Assistant｜></think>{answer}
    <｜end▁of▁sentence｜><｜User｜>{user}<｜Assistant｜></think>{answer}<｜end▁of▁sentence｜>…

Thinking mode with tools (``enable_thinking=True``, what agent corpora train with) adds the
numeric reasoning-effort budget to the first system token, renders every assistant's
``reasoning_content`` inside ``<think>…</think>`` and its ``tool_calls`` as a ``｜DSML｜``
block, and merges ``tool`` messages into the next user turn as ``<tool_result>`` parts::

    <｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 100 (range 1-100, …)\\n\\n{system}
    ## Tools…<｜User｜>{user}<｜Assistant｜><think>{reasoning}</think>{answer}
    <｜DSML｜ calls>…</｜DSML｜ calls><｜end▁of▁sentence｜><｜User｜><tool_result>…</tool_result>
    <｜Assistant｜><think>…

The tool schemas ride on the first message and render after its content when it is a system
message; a conversation that carries tools but starts with anything else loses them, as it does
with the official encoder, unless ``synthesize_system_for_tools`` puts an empty system message in
front of it.

Every markup string is copied from the release's ``encoding/encoding.py``; the golden check of
``.dev_scripts/dsv41_golden_check.py`` pins the rendered text of both modes to it.

Only the reasoning, the content, the tool calls and the closing ``</think>``/EOS of an
assistant message are supervised; the prompts (``<｜Assistant｜>``, ``<think>``) and every
other role's content stay outside the loss, as at inference.

A special-token spelling inside the text of the sample is a literal, not markup: with
``literal_special_tokens=True`` (the default) that text is encoded through a plain-BPE backend
without the added tokens, so ``<think>`` written in a tool output stays three ordinary tokens.
The template's own markup — the ``## Tools`` section, the DSML block — encodes through the
tokenizer itself, so the spellings it carries stay whole. The flag off matches such spellings
everywhere, as the release tokenizer does at inference.

An image block of a user message, and an image inside a tool result, render as the image
placeholder ``<｜deepseek_image｜>``, with the text blocks around it joined by blank lines as the
official encoder does. The text backbone takes no images, so :func:`tokenize_deepseek_v41_chat`
rejects the placeholder. The VL tokenize function of the dataset pipeline gives each one its image
span with :func:`tokenize_deepseek_v41_pieces`.
"""

import copy
import json
from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, NamedTuple, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.templates import HybridChatTemplate
from xtuner.v1.utils import IGNORE_INDEX


BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"
SYSTEM = "<｜System｜>"
USER = "<｜User｜>"
ASSISTANT_TOKEN = "<｜Assistant｜>"
THINK_START = "<think>"
THINK_END = "</think>"
ASSISTANT = ASSISTANT_TOKEN + THINK_END
SPECIAL_TOKENS = (BOS, SYSTEM, USER, ASSISTANT_TOKEN, THINK_START, THINK_END, EOS)
# One image block of the content, before it is expanded into its image span.
IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"

# Token types of the image span, for ``mm_token_type_ids``. The language model sees one image as
# ``[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]``, every position of
# it carrying the image token id. These are the reference's numbers shifted by one: the reference
# numbers text ``-1`` and the span ``0`` to ``3``, but ``0`` has to stay "text" here, because
# ``mm_token_type_ids`` is padded with ``0`` under sequence parallelism and when packs are concatenated.
TEXT = 0
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(1, 5)

# The DSML markup of the thinking-with-tools mode, verbatim from the official encoder.
DSML_TOKEN = "｜DSML｜"
TOOL_CALLS_BLOCK_NAME = " calls"
TOOL_CALL_TAG_NAME = " invoke"
TOOL_PARAMETER_TAG_NAME = " parameter"
TOOL_CALLS_TEMPLATE = "<{dsml_token}{tc_block_name}>\n{tool_calls}\n</{dsml_token}{tc_block_name}>"
TOOLS_TEMPLATE = """## Tools

You have access to a set of tools to help answer the user's question. You can invoke tools by writing a "<{dsml_token}{tc_block_name}>" block like the following:

<{dsml_token}{tc_block_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME">
<{dsml_token}{tool_parameter_tag_name} name="$PARAMETER_NAME" string="true|false">$PARAMETER_VALUE</{dsml_token}{tool_parameter_tag_name}>
...
</{dsml_token}{tool_call_tag_name}>
<{dsml_token}{tool_call_tag_name} name="$TOOL_NAME2">
...
</{dsml_token}{tool_call_tag_name}>
</{dsml_token}{tc_block_name}>

String parameters should be specified as is and set `string="true"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string="false"`.

If thinking_mode is enabled (triggered by {thinking_start_token}), you MUST output your complete reasoning inside {thinking_start_token}...{thinking_end_token} BEFORE any tool calls or final response.

Otherwise, output directly after {thinking_end_token} with tool calls or final response.

### Available Tool Schemas

{tool_schemas}

You MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.
"""
# The section's own text around the schemas of the sample; see :func:`_tool_schema_pieces`.
_TOOLS_TEMPLATE_PARTS = TOOLS_TEMPLATE.partition("{tool_schemas}")[::2]
REASONING_EFFORT_TEMPLATE = (
    "Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)
REASONING_EFFORT_MAPPINGS = {"low": 50, "high": 75, "max": 100}
DEFAULT_REASONING_EFFORT = "high"

_ROLES = ("system", "user", "assistant")
# Images travel in user messages, where the dataset's media collector looks for them.
_IMAGE_TYPES = ("image", "image_url")
# Fields whose markup this template does not render.
_UNSUPPORTED_FIELDS = ("task", "wo_eos", "response_format", "latest_reminder")


class Piece(NamedTuple):
    """One stretch of the rendered conversation.

    Attributes:
        text (str): A special token, or text between special tokens.
        supervised (bool): Whether the tokens count towards the loss.
        special (bool): Whether ``text`` is one special token.
        image (bool): Whether ``text`` is the placeholder of one image, to be expanded into its
            image span.
        template (bool): Whether the text is the template's own markup. It encodes through the
            tokenizer itself, so the special-token spellings it carries stay whole; the escape of
            ``literal_special_tokens`` applies to the text that comes from the sample only.
    """

    text: str
    supervised: bool
    special: bool
    image: bool = False
    template: bool = False


def _reject_placeholder(text: str) -> None:
    """Refuse a text that spells the image placeholder: an image is an image
    block."""
    if IMAGE_PLACEHOLDER in text:
        raise ValueError(
            f"Text contains the image placeholder {IMAGE_PLACEHOLDER!r}: give the image as an image block"
        )


def _to_json(value: Any) -> str:
    """Serialize like the official encoder: ``json.dumps`` without ASCII
    escaping, falling back to the escaped form when the value cannot hold
    unicode."""
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, UnicodeEncodeError):
        return json.dumps(value, ensure_ascii=True)


def _split_tool_name(name: str, namespace: Optional[str] = None) -> Tuple[Optional[str], str]:
    """Split a ``namespace::name`` and reject a conflicting explicit namespace."""
    prefix, separator, bare_name = name.partition("::")
    if separator:
        assert namespace in (None, prefix), f"Conflicting tool namespaces: {namespace} != {prefix}"
        namespace, name = prefix, bare_name
    assert "::" not in name, f"Tool name must not contain '::': {name}"
    assert namespace is None or "::" not in namespace, f"Tool namespace must not contain '::': {namespace}"
    return namespace, name


def _tool_name_for_encoding(tool: Dict[str, Any]) -> str:
    """The encoded name of a tool: ``namespace::name`` when namespaced."""
    namespace = tool.get("namespace")
    if isinstance(namespace, dict):
        namespace = namespace["name"]
    namespace, name = _split_tool_name(tool["name"], namespace)
    return name if namespace is None else f"{namespace}::{name}"


def _tools_from_openai_format(tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """OpenAI tool schemas to the flat function dicts the renderer prints."""
    functions = []
    for tool in tools:
        function = dict(tool["function"])
        if tool.get("namespace") is not None:
            function["namespace"] = tool["namespace"]
        function["name"] = _tool_name_for_encoding(function)
        namespace = function.pop("namespace", None)
        if isinstance(namespace, dict) and namespace.get("description"):
            function["description"] = namespace["description"] + "\n" + (function.get("description") or "")
        functions.append(function)
    return functions


def _tool_calls_from_openai_format(tool_calls: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """OpenAI tool calls to the internal ``name``/``arguments`` dicts."""
    calls = []
    for tool_call in tool_calls:
        function = tool_call["function"]
        namespace, name = _split_tool_name(function["name"], tool_call.get("namespace") or function.get("namespace"))
        call = {"name": name, "arguments": function["arguments"]}
        if namespace is not None:
            call["namespace"] = namespace
        calls.append(call)
    return calls


def _merge_tool_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fold ``tool`` messages into the user turn that follows them.

    V4.1 has no standalone tool role: results render as ``<tool_result>`` parts of a user
    message's ``content_blocks``, exactly as the official ``merge_tool_messages`` builds them.
    """
    merged: List[Dict[str, Any]] = []
    for msg in messages:
        msg = copy.deepcopy(msg)
        role = msg.get("role")
        if role == "tool":
            tool_block = {
                "type": "tool_result",
                "tool_use_id": msg.get("tool_call_id", ""),
                "content": msg.get("content", ""),
            }
            if merged and merged[-1].get("role") == "user" and "content_blocks" in merged[-1]:
                merged[-1]["content_blocks"].append(tool_block)
            else:
                merged.append({"role": "user", "content_blocks": [tool_block]})
        elif role == "user":
            content_blocks = msg.get("content_blocks")
            if content_blocks is None:
                # The official pipeline extracts images to text tags before merging; here the
                # block list becomes parts of the same kinds instead, rendered identically.
                content = msg.get("content", "")
                if isinstance(content, list):
                    content_blocks = []
                    for block in content:
                        if isinstance(block, Mapping) and block.get("type") in _IMAGE_TYPES:
                            content_blocks.append({"type": "image"})
                        elif isinstance(block, Mapping) and block.get("type") == "text":
                            content_blocks.append({"type": "text", "text": block.get("text") or ""})
                        else:
                            raise NotImplementedError(
                                "DeepSeek-V4.1 chat template renders text and image blocks, got a "
                                f"{type(block).__name__ if not isinstance(block, Mapping) else block.get('type')!r} block"
                            )
                else:
                    content_blocks = [{"type": "text", "text": content}]
            if merged and merged[-1].get("role") == "user" and "content_blocks" in merged[-1]:
                merged[-1]["content_blocks"].extend(content_blocks)
            else:
                msg["content_blocks"] = content_blocks
                merged.append(msg)
        else:
            merged.append(msg)
    return merged


def _sort_tool_results_by_call_order(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Order a turn's ``<tool_result>`` parts like the calls that asked for
    them."""
    last_tool_call_order: Dict[str, int] = {}
    for msg in messages:
        role = msg.get("role")
        if role == "assistant" and msg.get("tool_calls"):
            last_tool_call_order = {}
            for idx, tc in enumerate(msg["tool_calls"]):
                tc_id = tc.get("id") or tc.get("function", {}).get("id", "")
                if tc_id:
                    last_tool_call_order[tc_id] = idx
        elif role == "user" and msg.get("content_blocks"):
            tool_blocks = [b for b in msg["content_blocks"] if b.get("type") == "tool_result"]
            if len(tool_blocks) > 1 and last_tool_call_order:
                sorted_blocks = sorted(
                    tool_blocks, key=lambda b: last_tool_call_order.get(b.get("tool_use_id", ""), 0)
                )
                sorted_idx = 0
                new_blocks = []
                for block in msg["content_blocks"]:
                    if block.get("type") == "tool_result":
                        new_blocks.append(sorted_blocks[sorted_idx])
                        sorted_idx += 1
                    else:
                        new_blocks.append(block)
                msg["content_blocks"] = new_blocks
    return messages


def _tool_schema_pieces(tools: List[Dict[str, Any]]) -> List[Piece]:
    """Tool schemas as the ``## Tools`` section of the system message.

    The section's fixed text is the template's own markup — it encodes through the tokenizer, so its ｜DSML｜ and think
    spellings stay whole under the literal escape — while the schemas are the sample's text and keep the escape.
    """
    head, tail = (
        part.format(
            dsml_token=DSML_TOKEN,
            tc_block_name=TOOL_CALLS_BLOCK_NAME,
            tool_call_tag_name=TOOL_CALL_TAG_NAME,
            tool_parameter_tag_name=TOOL_PARAMETER_TAG_NAME,
            thinking_start_token=THINK_START,
            thinking_end_token=THINK_END,
        )
        for part in _TOOLS_TEMPLATE_PARTS
    )
    schemas = "\n".join(_to_json(tool) for tool in tools)
    return [
        Piece("\n\n" + head, False, False, template=True),
        Piece(schemas, False, False),
        Piece(tail, False, False, template=True),
    ]


def _argument_pieces(arguments: Any, supervised: bool) -> List[Piece]:
    """One tool call's arguments as DSML parameter tags around their values.

    The tags are the template's markup; the values are the sample's text and keep the literal escape.
    """
    if not isinstance(arguments, dict):
        for _ in range(2):
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    break
            else:
                break
        if not isinstance(arguments, dict):
            arguments = {"arguments": arguments}
    pieces: List[Piece] = []
    for key, value in arguments.items():
        if pieces:
            pieces.append(Piece("\n", supervised, False, template=True))
        is_str = "true" if isinstance(value, str) else "false"
        pieces.append(
            Piece(
                f'<{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME} name="{key}" string="{is_str}">',
                supervised,
                False,
                template=True,
            )
        )
        pieces.append(Piece(value if isinstance(value, str) else _to_json(value), supervised, False))
        pieces.append(Piece(f"</{DSML_TOKEN}{TOOL_PARAMETER_TAG_NAME}>", supervised, False, template=True))
    return pieces


def _tool_call_pieces(tool_calls: List[Dict[str, Any]], supervised: bool) -> List[Piece]:
    """An assistant's tool calls as one DSML block, with the official leading
    blank lines."""
    pieces: List[Piece] = [Piece(f"\n\n<{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>\n", supervised, False, template=True)]
    for index, tool_call in enumerate(_tool_calls_from_openai_format(tool_calls)):
        if index:
            pieces.append(Piece("\n", supervised, False, template=True))
        name = _tool_name_for_encoding(tool_call)
        pieces.append(Piece(f'<{DSML_TOKEN}{TOOL_CALL_TAG_NAME} name="{name}">\n', supervised, False, template=True))
        pieces += _argument_pieces(tool_call["arguments"], supervised)
        pieces.append(Piece(f"\n</{DSML_TOKEN}{TOOL_CALL_TAG_NAME}>", supervised, False, template=True))
    pieces.append(Piece(f"\n</{DSML_TOKEN}{TOOL_CALLS_BLOCK_NAME}>", supervised, False, template=True))
    return pieces


def _render_reasoning_effort(thinking_mode: bool, effort: Union[str, int, None]) -> str:
    """The numeric budget line of the first system token, thinking mode
    only."""
    if not thinking_mode:
        return ""
    if effort is None:
        effort = DEFAULT_REASONING_EFFORT
    assert (type(effort) is int and 1 <= effort <= 100) or effort in REASONING_EFFORT_MAPPINGS, (
        f"Invalid reasoning effort for deepseek_v41: {effort!r}, should be an int within [1, 100] "
        f"or one of {list(REASONING_EFFORT_MAPPINGS)}"
    )
    if isinstance(effort, str):
        effort = REASONING_EFFORT_MAPPINGS[effort]
    return REASONING_EFFORT_TEMPLATE.format(budget=effort)


def _find_last_user_index(messages: List[Dict[str, Any]]) -> int:
    """The last user turn; a mid-conversation system message counts as one."""
    for idx in range(len(messages) - 1, -1, -1):
        role = messages[idx].get("role")
        if role == "user" or (role == "system" and idx > 0):
            return idx
    return -1


def _text_block_pieces(block: Mapping) -> List[Piece]:
    text = block.get("text") or ""
    _reject_placeholder(text)
    return [Piece(text, False, False)]


def _image_block_pieces() -> List[Piece]:
    return [Piece(IMAGE_PLACEHOLDER, False, True, image=True)]


def _tool_result_pieces(content: Any) -> List[Piece]:
    """A tool result in its wrapper, its images as placeholders, as the official
    encoder renders them: ``<tool_result>shot\\n\\n<｜deepseek_image｜></tool_result>``."""
    blocks: List[List[Piece]] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                blocks.append(_text_block_pieces(block))
            elif isinstance(block, Mapping) and block.get("type") in _IMAGE_TYPES:
                blocks.append(_image_block_pieces())
    else:
        blocks.append(_text_block_pieces({"text": content}))
    return [Piece("<tool_result>", False, False), *_join_blocks(blocks), Piece("</tool_result>", False, False)]


def _join_blocks(blocks: List[List[Piece]]) -> List[Piece]:
    """The blocks of one message joined by blank lines, the official layout
    around the image placeholders.

    The blank lines glue to the neighbouring text pieces, so the text between two placeholders stays one piece and
    encoding piece by piece changes nothing.
    """
    pieces: List[Piece] = []
    for index, block in enumerate(blocks):
        if index:
            if pieces and not pieces[-1].special and not pieces[-1].image:
                pieces[-1] = pieces[-1]._replace(text=pieces[-1].text + "\n\n")
            elif block and not block[0].special and not block[0].image:
                block = [block[0]._replace(text="\n\n" + block[0].text), *block[1:]]
            else:
                pieces.append(Piece("\n\n", False, False))
        pieces += block
    return pieces


def _content_pieces(message: Dict[str, Any]) -> List[Piece]:
    """The content of one message as pieces; text parts are joined by blank
    lines, a ``tool_result`` part is wrapped in its tags with its images as
    placeholders and an image block is the image placeholder."""
    blocks: List[List[Piece]] = []
    content_blocks = message.get("content_blocks")
    if content_blocks:
        for block in content_blocks:
            if block.get("type") == "text":
                blocks.append(_text_block_pieces(block))
            elif block.get("type") == "tool_result":
                blocks.append(_tool_result_pieces(block.get("content", "")))
            elif block.get("type") == "image":
                blocks.append(_image_block_pieces())
            else:
                raise NotImplementedError(
                    f"DeepSeek-V4.1 chat template renders text, image and tool_result blocks, got a "
                    f"{block.get('type')!r} block"
                )
    else:
        content = message.get("content", "")
        if isinstance(content, str):
            blocks.append(_text_block_pieces({"text": content}))
        else:
            for block in content or []:
                if not isinstance(block, Mapping):
                    raise NotImplementedError(
                        f"DeepSeek-V4.1 chat template renders text and image blocks, got a {type(block).__name__}"
                    )
                if block.get("type") in _IMAGE_TYPES:
                    if message.get("role") != "user":
                        raise NotImplementedError(
                            "DeepSeek-V4.1 chat template renders image blocks in user messages only, got a "
                            f"{message.get('role')!r} message"
                        )
                    blocks.append(_image_block_pieces())
                elif block.get("type") == "text":
                    blocks.append(_text_block_pieces(block))
                else:
                    raise NotImplementedError(
                        f"DeepSeek-V4.1 chat template renders text and image blocks, got a {block.get('type')!r} block"
                    )
    return _join_blocks(blocks)


def render_deepseek_v41_chat(
    messages: List[Dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = False,
    reasoning_effort: Union[str, int, None] = None,
    tools: Optional[List[Dict[str, Any]]] = None,
    drop_thinking: bool = False,
    synthesize_system_for_tools: bool = False,
) -> List[Piece]:
    """Render a conversation into pieces.

    A role, a field or a content block this template does not render raises ``NotImplementedError``;
    a text that spells the image placeholder raises ``ValueError``.

    Args:
        messages (List[Dict[str, Any]]): Chat messages with ``role`` and ``content``. An assistant
            message may carry ``reasoning_content``, ``tool_calls`` and ``loss`` (default
            ``True``); a ``tool`` message carries ``tool_call_id``.
        add_generation_prompt (bool): Append the assistant prompt after the last message.
        enable_thinking (bool): The thinking layout: every assistant renders its
            ``reasoning_content`` inside ``<think>…</think>``. Chat mode rejects
            ``reasoning_content`` instead of silently dropping it.
        reasoning_effort (Union[str, int, None]): The numeric budget of the first system token,
            an int within [1, 100] or one of ``low``/``high``/``max``. Thinking mode only.
        tools (Optional[List[Dict[str, Any]]]): OpenAI tool schemas, rendered after the content of
            the first message when it is a system message; otherwise they are dropped, as the
            official encoder drops them.
        drop_thinking (bool): Keep only the reasoning after the last user turn, as the official
            inference default does. Training passes ``False``.
        synthesize_system_for_tools (bool): Put an empty system message in front of a conversation
            that carries tools but does not start with a system message, so that the schemas
            render. The output is the official encoding of the conversation with that message.

    Returns:
        List[Piece]: The pieces of the conversation, beginning with ``<｜begin▁of▁sentence｜>``.
    """
    if tools and not (messages and messages[0].get("role") == "system"):
        # The official encoder hangs the schemas on the first message and renders them when it is
        # a system message; with any other first message it drops them. The schemas are the
        # caller's, not the message's, so they are not put on a system message of the middle.
        if synthesize_system_for_tools:
            messages = [{"role": "system", "content": ""}, *messages]
        else:
            tools = None
    for message in messages:
        # A field of false is the default the template already renders (`wo_eos: False` keeps
        # the EOS); only a true one asks for markup it does not carry.
        for field in _UNSUPPORTED_FIELDS:
            if message.get(field):
                raise NotImplementedError(f"DeepSeek-V4.1 chat template does not render {field}")
        if message.get("thinking"):
            raise NotImplementedError("DeepSeek-V4.1 chat template does not render thinking")
        reasoning = message.get("reasoning_content")
        if isinstance(reasoning, str):
            _reject_placeholder(reasoning)
    effort_prompt = _render_reasoning_effort(enable_thinking, reasoning_effort)
    messages = _sort_tool_results_by_call_order(_merge_tool_messages(messages))
    last_user_idx = _find_last_user_index(messages)

    pieces: List[Piece] = [Piece(BOS, False, True)]
    for index, message in enumerate(messages):
        role = message.get("role")
        if role not in _ROLES:
            raise NotImplementedError(
                f"DeepSeek-V4.1 chat template renders system, user and assistant messages, got {role!r}"
            )
        if role != "assistant" and (message.get("tool_calls") or message.get("reasoning_content")):
            raise NotImplementedError(
                "DeepSeek-V4.1 chat template renders tool_calls and reasoning_content on assistant messages only"
            )
        head: List[Piece] = []
        if index == 0:
            if effort_prompt or role == "system":
                head.append(Piece(SYSTEM, False, True))
            if effort_prompt:
                head.append(Piece(effort_prompt, False, False))
        if role == "system":
            if index > 0:
                head.append(Piece(SYSTEM, False, True))
            head += _content_pieces(message)
            # The schemas ride on the first message, the only one the official encoder reads
            # them off; a mid-conversation system (a token-budget reminder, say) renders bare
            # and the next assistant header follows at once.
            if tools and index == 0:
                head += _tool_schema_pieces(_tools_from_openai_format(tools))
        elif role == "user":
            head.append(Piece(USER, False, True))
            head += _content_pieces(message)
        else:
            if not enable_thinking and message.get("reasoning_content"):
                raise NotImplementedError(
                    "DeepSeek-V4.1 chat mode does not render reasoning_content; pass enable_thinking=True"
                )
            supervised = bool(message.get("loss", True))
            head.append(Piece(ASSISTANT_TOKEN, False, True))
            # The header's think token mirrors the official rule for the user turn before this
            # assistant: <think> unless inference drops the reasoning of turns this early.
            header_think = THINK_END
            if enable_thinking and (not drop_thinking or index > last_user_idx):
                header_think = THINK_START
            head.append(Piece(header_think, False, True))
            if enable_thinking and (not drop_thinking or index > last_user_idx):
                head.append(Piece(message.get("reasoning_content") or "", supervised, False))
                head.append(Piece(THINK_END, supervised, True))
            head += [piece._replace(supervised=supervised) for piece in _content_pieces(message)]
            if message.get("tool_calls"):
                head += _tool_call_pieces(message["tool_calls"], supervised)
            head.append(Piece(EOS, supervised, True))
        pieces += head
    # The official encoder closes every user turn with the assistant generation header, a final
    # one included: an episode that ends on a tool result still ends in <｜Assistant｜><think>.
    ends_on_user_turn = bool(messages) and (
        messages[-1].get("role") == "user" or (messages[-1].get("role") == "system" and len(messages) > 1)
    )
    if add_generation_prompt or ends_on_user_turn:
        pieces += [Piece(ASSISTANT_TOKEN, False, True)]
        pieces.append(Piece(THINK_START if enable_thinking and not drop_thinking else THINK_END, False, True))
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


def _plain_backend(tokenizer: PreTrainedTokenizer):
    """A BPE backend without the added tokens, for encoding special-token
    literals as plain text.

    Built once per tokenizer by removing the added tokens from the serialized backend; the
    release tokenizer matches every added spelling on encode (the library's
    ``encode_special_tokens`` switch does not change that), so plain text needs a vocabulary
    without them.
    """
    backend = getattr(tokenizer, "_dsv41_plain_backend", None)
    if backend is None:
        document = json.loads(tokenizer.backend_tokenizer.to_str())
        document.pop("added_tokens", None)
        backend = type(tokenizer.backend_tokenizer).from_str(json.dumps(document))
        backend.no_padding()
        backend.no_truncation()
        tokenizer._dsv41_plain_backend = backend
    return backend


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
    *,
    literal_special_tokens: bool = True,
) -> Tuple[List[int], List[int], List[int]]:
    """Tokenize rendered pieces and mark the supervised tokens.

    Each piece is encoded on its own. The pieces are separated by special tokens and image
    placeholders, which the tokenizer splits out before anything else, so the result equals the
    tokenization of the whole conversation.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
        pieces (Sequence[Piece]): Rendered conversation, see :func:`render_deepseek_v41_chat`.
        image_spans (Sequence[Tuple[List[int], List[int]]]): Token IDs and token types of the images,
            in the order of their placeholders; see :func:`image_span`. Empty for a conversation
            without images.
        literal_special_tokens (bool): Encode the text of the sample through the plain-BPE backend,
            so a special-token spelling in it stays plain text. The template's own markup and the
            flag off match such spellings, as the release tokenizer does at inference.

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
    # Neighbouring text pieces of one supervision merge into one before encoding: BPE may join
    # across their boundary (the effort line into the system text, the content into the DSML
    # block), and only the special tokens and the placeholders are guaranteed split points. Under
    # the literal escape the template's markup and the sample's text encode differently and merge
    # separately; with the escape off they encode the same way and merge again.
    merged: List[Piece] = []
    for piece in pieces:
        if (
            merged
            and not piece.special
            and not piece.image
            and not merged[-1].special
            and not merged[-1].image
            and merged[-1].supervised == piece.supervised
            and (merged[-1].template == piece.template or not literal_special_tokens)
        ):
            merged[-1] = merged[-1]._replace(text=merged[-1].text + piece.text)
        else:
            merged.append(piece)
    pieces = merged
    plain = _plain_backend(tokenizer) if literal_special_tokens else None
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
            if plain is not None and not piece.template:
                ids, types = plain.encode(piece.text, add_special_tokens=False).ids, []
            else:
                ids, types = tokenizer.encode(piece.text, add_special_tokens=False), []
        else:
            continue
        input_ids.extend(ids)
        labels.extend(ids if piece.supervised else [IGNORE_INDEX] * len(ids))
        token_types.extend(types or [TEXT] * len(ids))
    return input_ids, labels, token_types


def tokenize_deepseek_v41_chat(
    tokenizer: PreTrainedTokenizer,
    messages: List[Dict[str, Any]],
    *,
    add_generation_prompt: bool = False,
    literal_special_tokens: bool = True,
    **render_kwargs: Any,
) -> Tuple[List[int], List[int]]:
    """Tokenize a conversation and mark the supervised tokens.

    Each piece is encoded on its own. The pieces are separated by special tokens, which the tokenizer
    splits out before anything else, so the result equals the tokenization of the whole conversation.
    An image block raises ``NotImplementedError``: the text backbone takes no images.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
        messages (List[Dict[str, Any]]): Chat messages, see :func:`render_deepseek_v41_chat`.
        add_generation_prompt (bool): Append the assistant prompt after the last message.
        literal_special_tokens (bool): Escape special-token spellings in the text, see
            :func:`tokenize_deepseek_v41_pieces`.
        **render_kwargs: Forwarded to :func:`render_deepseek_v41_chat` (``enable_thinking``,
            ``reasoning_effort``, ``tools``, ``drop_thinking``).

    Returns:
        Tuple[List[int], List[int]]: The token IDs, and the labels: a token ID where the token is
        supervised and ``IGNORE_INDEX`` elsewhere.
    """
    pieces = render_deepseek_v41_chat(messages, add_generation_prompt=add_generation_prompt, **render_kwargs)
    input_ids, labels, _ = tokenize_deepseek_v41_pieces(
        tokenizer, pieces, literal_special_tokens=literal_special_tokens
    )
    return input_ids, labels


class DeepseekV41ChatMessages(BaseModel):
    """A conversation in the chat or thinking-with-tools mode of
    DeepSeek-V4.1-Flash.

    Args:
        messages (List[Dict[str, Any]]): Chat messages, see :func:`render_deepseek_v41_chat`.
        tools (Optional[List[Dict[str, Any]]]): OpenAI tool schemas, rendered after the content of
            the first message when it is a system message, dropped otherwise.
        synthesize_system_for_tools (bool): Put an empty system message in front of a conversation
            that carries tools but does not start with a system message, so that the schemas
            render instead of being dropped.
    """

    model_config = ConfigDict(extra="forbid")
    messages: List[Dict[str, Any]]
    tools: Optional[List[Dict[str, Any]]] = None
    synthesize_system_for_tools: bool = False

    def get_prompt(
        self,
        chat_template=None,
        add_generation_prompt: bool = False,
        *,
        enable_thinking: bool = False,
        reasoning_effort: Union[str, int, None] = None,
        drop_thinking: bool = False,
    ) -> str:
        """Render the conversation.

        Args:
            chat_template (Optional[HybridChatTemplate]): Unused; the layout is fixed.
            add_generation_prompt (bool): Append the assistant prompt after the last message.
            enable_thinking (bool): The thinking layout, see :func:`render_deepseek_v41_chat`.
            reasoning_effort (Union[str, int, None]): The numeric budget of the first system
                token.
            drop_thinking (bool): Keep only the reasoning after the last user turn.

        Returns:
            str: The rendered conversation.
        """
        pieces = render_deepseek_v41_chat(
            self.messages,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            tools=self.tools,
            drop_thinking=drop_thinking,
            synthesize_system_for_tools=self.synthesize_system_for_tools,
        )
        return "".join(piece.text for piece in pieces)

    def tokenize(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template=None,
        *,
        add_generation_prompt: bool = False,
        enable_thinking: bool = False,
        reasoning_effort: Union[str, int, None] = None,
        literal_special_tokens: bool = True,
        **kwargs: Any,
    ) -> Dict[str, List[int]]:
        """Tokenize the conversation with the labels of the supervised tokens.

        Args:
            tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
            chat_template (Optional[HybridChatTemplate]): Its ``only_last_assistant_loss`` keeps the
                loss on the last assistant message only.
            add_generation_prompt (bool): Append the assistant prompt after the last message.
            enable_thinking (bool): The thinking layout, see :func:`render_deepseek_v41_chat`.
            reasoning_effort (Union[str, int, None]): The numeric budget of the first system
                token.
            literal_special_tokens (bool): Escape special-token spellings in the text, see
                :func:`tokenize_deepseek_v41_pieces`.
            **kwargs (Any): Unused; accepted for signature parity with the other chat messages.

        Returns:
            Dict[str, List[int]]: ``input_ids`` and ``labels`` of the conversation.
        """
        pieces = render_deepseek_v41_chat(
            self._loss_messages(chat_template),
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            tools=self.tools,
            synthesize_system_for_tools=self.synthesize_system_for_tools,
        )
        input_ids, labels, _ = tokenize_deepseek_v41_pieces(
            tokenizer, pieces, literal_special_tokens=literal_special_tokens
        )
        return {"input_ids": input_ids, "labels": labels}

    def tokenize_with_images(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: Optional[HybridChatTemplate] = None,
        *,
        image_spans: Sequence[Tuple[List[int], List[int]]],
        enable_thinking: bool = False,
        reasoning_effort: Union[str, int, None] = None,
        literal_special_tokens: bool = True,
    ) -> Dict[str, List[int]]:
        """Tokenize the conversation with its images expanded into their spans.

        Args:
            tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
            chat_template (Optional[HybridChatTemplate]): Its ``only_last_assistant_loss`` keeps the
                loss on the last assistant message only.
            image_spans (Sequence[Tuple[List[int], List[int]]]): Token IDs and token types of the
                images, in the order of the image blocks; see :func:`image_span`.
            enable_thinking (bool): The thinking layout, see :func:`render_deepseek_v41_chat`.
            reasoning_effort (Union[str, int, None]): The numeric budget of the first system
                token.
            literal_special_tokens (bool): Escape special-token spellings in the text, see
                :func:`tokenize_deepseek_v41_pieces`.

        Returns:
            Dict[str, List[int]]: ``input_ids``, ``labels`` and ``mm_token_type_ids`` (the token
            types) of the conversation.
        """
        pieces = render_deepseek_v41_chat(
            self._loss_messages(chat_template),
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            tools=self.tools,
            synthesize_system_for_tools=self.synthesize_system_for_tools,
        )
        input_ids, labels, token_types = tokenize_deepseek_v41_pieces(
            tokenizer, pieces, image_spans, literal_special_tokens=literal_special_tokens
        )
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
