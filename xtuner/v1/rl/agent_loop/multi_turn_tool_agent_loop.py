"""Generic multi-turn tool-calling agent loop for in-process Python tools.

Scope and boundaries:
- Designed for lightweight, sandbox-free multi-turn RL tasks whose tools run
  in-process via an injected :class:`ToolExecutor` factory (text or multimodal).
- Produces a single linear trajectory per sample; does not record MoE
  ``routed_experts`` or manage external sandbox containers.

Design:
- Each turn calls ``rollout_ctl.generate`` in the rollout token space (single
  image placeholder per image); the inference engine expands placeholders on the
  fly so mid-trajectory tool images require no rollout-side change.
- Training fields are assembled from ``train_prompt_ids`` (expanded dataset
  prompt) plus per-turn generation and tool-wrapper tokens. Labels supervise
  generated tokens only (``-100`` on prompt and tool wrappers), and logprobs
  align per generated token with ``0.0`` elsewhere.
- Tool results carrying ``image_data`` expand in-place to ``N`` visual tokens
  (``N = prod(grid) / merge_size**2``) in the training token space and extend
  ``state.mm_info`` (``pixel_values``, ``image_grid_thw``, ``num_img_tokens``,
  and for GLM profiles a full-sequence ``mm_token_type_ids`` aligned with
  ``TrainBatch`` input ``state.input_ids[:-1]``).
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import traceback
import uuid
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import ray
import torch
from pydantic import Field

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.datasets.mllm_tokenize_fn.image_data_uri import load_image_data_uri
from xtuner.v1.datasets.mllm_tokenize_fn.qwenvl_rope2d import get_rope_index_3
from xtuner.v1.rl.agent_loop.agent_loop import AgentLoop, AgentLoopConfig
from xtuner.v1.rl.agent_loop_manager.sampler import put_to_ray
from xtuner.v1.rl.judger import Judger
from xtuner.v1.rl.rollout import RolloutController
from xtuner.v1.rl.trace.rollout_api import trace_rollout_remote


@dataclass
class ToolResult:
    """Result returned by a single tool invocation.

    Args:
        text (str): Text returned to the policy.
        image_data (str | list[str] | None): Optional canonical image data URI
            or ordered list of URIs (``data:image/<subtype>;base64,<payload>``).
    """

    text: str
    image_data: str | list[str] | None = None


class ToolExecutor(Protocol):
    """Per-sample callable tool set used by :class:`MultiTurnToolAgentLoop`."""

    def call(self, name: str, arguments: dict[str, str]) -> ToolResult: ...

    def close(self) -> None: ...


@runtime_checkable
class AsyncToolExecutor(Protocol):
    """Asynchronous tool execution with per-sample resource cleanup."""

    async def acall(self, name: str, arguments: dict[str, str]) -> ToolResult: ...

    async def aclose(self) -> None: ...


ToolExecutorFactory = Callable[[RolloutState], ToolExecutor | AsyncToolExecutor]


async def _close_tool_executor(tools: ToolExecutor | AsyncToolExecutor) -> None:
    if not isinstance(tools, AsyncToolExecutor):
        tools.close()
        return
    closing = asyncio.create_task(tools.aclose())
    cancelled = False
    try:
        while not closing.done():
            try:
                await asyncio.shield(closing)
            except asyncio.CancelledError:
                if closing.cancelled():
                    raise
                cancelled = True
        closing.result()
    finally:
        if cancelled:
            raise asyncio.CancelledError


ToolCallParser = Callable[[str], tuple[str, dict[str, str]] | None]

TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*([A-Za-z_][\w]*)\s*((?:<arg_key>.*?</arg_key>\s*<arg_value>.*?</arg_value>\s*)*)</tool_call>",
    re.S,
)
ARG_RE = re.compile(r"<arg_key>\s*(.*?)\s*</arg_key>\s*<arg_value>\s*(.*?)\s*</arg_value>", re.S)
QWEN_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S)
FORCE_CALL_RE = re.compile(r"^([A-Za-z_]\w*)\(([^)]*)\)$")

FINAL_TURN_WRAPUP_NOTE = (
    "\n\n[Note: Tool budget exhausted. Do not output any <tool_call>; "
    "provide your complete final answer directly based on all information gathered so far.]"
)
_MIN_TURN_TOKENS = 64


def parse_tool_call(text: str) -> tuple[str, dict[str, str]] | None:
    """Parse the first GLM-style XML tool call from generated text."""
    match = TOOL_CALL_RE.search(text)
    if match is None:
        return None
    return match.group(1), dict(ARG_RE.findall(match.group(2)))


def parse_qwen_tool_call(text: str) -> tuple[str, dict[str, str]] | None:
    """Parse the first Qwen-style JSON tool call from generated text."""
    match = QWEN_TOOL_CALL_RE.search(text)
    if match is None:
        return None
    try:
        obj = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return None
    arguments = obj.get("arguments") or {}
    if not isinstance(arguments, dict):
        return None
    return name, {str(k): str(v) for k, v in arguments.items()}


@dataclass(frozen=True)
class _FormatProfile:
    """Model-family chat boundary and tool-parsing conventions."""

    name: str
    stop_token: str
    tool_wrap: str
    img_wrap_prefix: str
    img_wrap_suffix: str
    image_markup: str
    has_mm_flags: bool
    tool_separator: str
    parser: ToolCallParser


PROFILES: dict[str, _FormatProfile] = {
    "glm53": _FormatProfile(
        name="glm53",
        stop_token="<|observation|>",
        tool_wrap="<|observation|><tool_response>{}</tool_response><|assistant|><think>",
        img_wrap_prefix="<|observation|><tool_response>{}<|begin_of_image|>",
        img_wrap_suffix="<|end_of_image|></tool_response><|assistant|><think>",
        image_markup="<|begin_of_image|><|image|><|end_of_image|>",
        has_mm_flags=True,
        tool_separator="",
        parser=parse_tool_call,
    ),
    "qwen35_vl": _FormatProfile(
        name="qwen35_vl",
        stop_token="<|im_end|>",
        tool_wrap="<|im_end|>\n<|im_start|>user\n<tool_response>\n{}\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n",
        img_wrap_prefix="<|im_end|>\n<|im_start|>user\n<tool_response>\n{}\n<|vision_start|>",
        img_wrap_suffix="<|vision_end|>\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n",
        image_markup="<|vision_start|><|image_pad|><|vision_end|>",
        has_mm_flags=False,
        tool_separator="\n",
        parser=parse_qwen_tool_call,
    ),
}


def _parse_forced_call(spec: str) -> tuple[str, dict[str, str]]:
    """Parse a smoke-test forced call entry like ``get_page_image(page=1)``."""
    match = FORCE_CALL_RE.match(spec.strip())
    if match is None:
        raise ValueError(f"invalid force_tool_calls entry: {spec!r}")
    args: dict[str, str] = {}
    for part in match.group(2).split(","):
        part = part.strip()
        if not part:
            continue
        key, sep, value = part.partition("=")
        if not sep:
            raise ValueError(f"invalid force_tool_calls arg {part!r} in {spec!r}")
        args[key.strip()] = value.strip()
    return match.group(1), args


def process_tool_image(
    processor: Any, merge_unit: int, data_uri: str, image_options: dict[str, int] | None = None
) -> tuple[np.ndarray, np.ndarray, int]:
    """Decode an image data URI and run the vision processor to match dataset
    expansion."""
    image = load_image_data_uri(data_uri)
    options: dict[str, Any] = dict(image_options or {})
    if "min_pixels" in options or "max_pixels" in options:
        size = dict(processor.image_processor.size)
        if "min_pixels" in options:
            size["shortest_edge"] = options.pop("min_pixels")
        if "max_pixels" in options:
            size["longest_edge"] = options.pop("max_pixels")
        options["size"] = size
    output = processor.image_processor(images=[image], return_tensors="pt", **options)
    pixel_values = output["pixel_values"]
    if pixel_values.ndim == 3 and pixel_values.shape[0] == 1:
        pixel_values = pixel_values[0]
    grid = output["image_grid_thw"][0].numpy()
    num_tokens = int(np.prod(grid)) // merge_unit
    return pixel_values.numpy(), grid, num_tokens


def extend_multimodal_info(
    state: RolloutState,
    *,
    has_mm_flags: bool,
    tail_flags: list[int],
    tail_pixels: list[np.ndarray],
    tail_grids: list[np.ndarray],
    tail_num_tokens: list[int],
) -> None:
    """Merge mid-trajectory tool image fields into ``state.mm_info``.

    For ``has_mm_flags=True`` (GLM), ``mm_token_type_ids`` is extended to cover
    ``state.input_ids[:-1]`` with shape ``(1, seq_len - 1)``. Existing Ray-backed
    ``pixel_values`` are resolved before concatenation and re-stored via
    :func:`put_to_ray` when Ray is initialized.
    """
    if state.input_ids is None or state.prompt_ids is None:
        raise ValueError("extend_multimodal_info requires assembled input_ids and prompt_ids")
    base: dict[str, Any] = dict(state.mm_info or {})
    seq_len = len(state.input_ids)
    prompt_len = len(state.prompt_ids)
    if has_mm_flags:
        base_mm = base.get("mm_token_type_ids")
        if base_mm is not None:
            prompt_flags = np.asarray(base_mm).reshape(-1)
            if prompt_flags.shape[0] != prompt_len:
                raise ValueError(f"mm_token_type_ids prompt length mismatch: {prompt_flags.shape[0]} vs {prompt_len}")
        else:
            prompt_flags = np.zeros(prompt_len, dtype=np.int64)
        full_flags = np.concatenate([prompt_flags, np.asarray(tail_flags, dtype=np.int64)])[None, :]
        if full_flags.shape[1] != seq_len:
            raise ValueError(f"full mm_token_type_ids length mismatch: {full_flags.shape[1]} vs {seq_len}")
        if full_flags[0, -1] != 0:
            raise ValueError("last token must be generated text with modality flag 0")
        base["mm_token_type_ids"] = full_flags[:, :-1]
    base["num_img_tokens"] = list(base.get("num_img_tokens") or []) + tail_num_tokens
    if tail_pixels:
        new_pixels = np.concatenate(tail_pixels, axis=0)
        base_pixels = base.get("pixel_values")
        if isinstance(base_pixels, ray.ObjectRef):
            base_pixels = ray.get(base_pixels)
        base["pixel_values"] = (
            new_pixels if base_pixels is None else np.concatenate([np.asarray(base_pixels), new_pixels], axis=0)
        )
        new_grids = np.stack(tail_grids, axis=0)
        base["image_grid_thw"] = (
            new_grids
            if base.get("image_grid_thw") is None
            else np.concatenate([np.asarray(base["image_grid_thw"]), new_grids], axis=0)
        )
    state.mm_info = base  # type: ignore[assignment]
    if tail_pixels and ray.is_initialized():
        put_to_ray(state)


@dataclass
class _TrajectoryBuffer:
    """Mutable per-sample rollout and training sequence accumulator."""

    train_prompt: list[int]
    cumulative: list[int]
    prompt_image_data: list[str]
    forced_queue: list[tuple[str, dict[str, str]]]
    image_processor_kwargs: dict[str, int] = field(default_factory=dict)
    appended: list[int] = field(default_factory=list)
    labels_tail: list[int] = field(default_factory=list)
    logprobs_tail: list[float] = field(default_factory=list)
    tail_mm_flags: list[int] = field(default_factory=list)
    tail_pixels: list[np.ndarray] = field(default_factory=list)
    tail_grids: list[np.ndarray] = field(default_factory=list)
    tail_num_tokens: list[int] = field(default_factory=list)
    tool_images: list[dict[str, Any]] = field(default_factory=list)
    n_forced: int = 0
    n_tool_calls: int = 0
    n_truncated_turns: int = 0
    last_finish_reason: str = "stop"
    final_text: str = ""

    @property
    def train_len(self) -> int:
        return len(self.train_prompt) + len(self.appended)

    def append_generation(self, gen_ids: list[int], gen_logprobs: list[float]) -> None:
        self.appended.extend(gen_ids)
        self.labels_tail.extend(gen_ids)
        self.logprobs_tail.extend(gen_logprobs)
        self.tail_mm_flags.extend([0] * len(gen_ids))
        self.cumulative.extend(gen_ids)

    def append_wrapper(self, wrapper_ids: list[int], rollout_wrapper_ids: list[int], flags: list[int]) -> None:
        self.appended.extend(wrapper_ids)
        self.labels_tail.extend([-100] * len(wrapper_ids))
        self.logprobs_tail.extend([0.0] * len(wrapper_ids))
        self.tail_mm_flags.extend(flags)
        self.cumulative.extend(rollout_wrapper_ids)


class MultiTurnToolAgentLoopConfig(AgentLoopConfig):
    """Configuration for :class:`MultiTurnToolAgentLoop`.

    Args:
        max_turns (int): Maximum number of generation turns. Defaults to 6.
        force_tool_calls (list[str]): Smoke/contract-test hook injecting tool
            calls when the policy emits no parseable call. Defaults to empty.
        model_family (str): Key in :data:`PROFILES` for tool-result wrappers.
            Defaults to ``"glm53"``.
        max_total_tokens (int | None): Optional hard cap on assembled training
            trajectory length. Defaults to None.
        final_turn_hint (bool): Append a wrap-up hint on the penultimate turn.
            Defaults to False.
        strict_think_tool_parse (bool): Parse tool calls only after a closed
            ``<think>...</think>`` block. Defaults to False.
    """

    max_turns: int = 6
    force_tool_calls: list[str] = Field(default_factory=list)
    model_family: str = "glm53"
    max_total_tokens: int | None = None
    final_turn_hint: bool = False
    strict_think_tool_parse: bool = False

    @abstractmethod
    def build_tool_executor_factory(self) -> ToolExecutorFactory:
        """Build a per-sample tool executor factory."""

    def build_local(
        self,
        rollout_controller: RolloutController | None = None,
        judger: Judger | None = None,
        logger=None,
    ) -> MultiTurnToolAgentLoop:
        return MultiTurnToolAgentLoop(
            rollout_controller,
            self.sample_params,
            self.hf_checkpoint,
            judger=judger,
            logger=logger,
            enable_batch_judge=self.enable_batch_judge,
            max_turns=self.max_turns,
            force_tool_calls=list(self.force_tool_calls),
            model_family=self.model_family,
            max_total_tokens=self.max_total_tokens,
            final_turn_hint=self.final_turn_hint,
            strict_think_tool_parse=self.strict_think_tool_parse,
            tool_executor_factory=self.build_tool_executor_factory(),
        )


class MultiTurnToolAgentLoop(AgentLoop):
    """Run a sandbox-free multi-turn tool-calling rollout and assemble training
    fields."""

    def __init__(
        self,
        rollout_ctl: RolloutController | None,
        sample_params,
        hf_checkpoint: str,
        judger: Judger | None = None,
        logger=None,
        enable_batch_judge: bool = False,
        max_turns: int = 6,
        force_tool_calls: list[str] | None = None,
        model_family: str = "glm53",
        max_total_tokens: int | None = None,
        final_turn_hint: bool = False,
        strict_think_tool_parse: bool = False,
        tool_executor_factory: ToolExecutorFactory | None = None,
    ):
        super().__init__(rollout_ctl, sample_params, hf_checkpoint, judger, logger, enable_batch_judge)
        if tool_executor_factory is None:
            raise ValueError("MultiTurnToolAgentLoop requires a tool_executor_factory.")
        if max_turns < 1:
            raise ValueError(f"max_turns must be >= 1, got {max_turns}")
        if model_family not in PROFILES:
            raise ValueError(f"unknown model_family {model_family!r}, expected one of {sorted(PROFILES)}")
        self.tool_executor_factory = tool_executor_factory
        self.max_turns = max_turns
        self.max_total_tokens = max_total_tokens
        self.final_turn_hint = final_turn_hint
        self.strict_think_tool_parse = strict_think_tool_parse
        self._forced_specs = [_parse_forced_call(spec) for spec in (force_tool_calls or [])]
        self._fmt = PROFILES[model_family]
        self._parse = self._fmt.parser
        self._stop_id = self.tokenizer.convert_tokens_to_ids(self._fmt.stop_token)
        self._think_start_id = self._single_token_id("<think>")
        self._think_end_id = self._single_token_id("</think>")
        self._tool_end_id = self._single_token_id("</tool_call>")

        probe = self.tokenizer.encode(self._fmt.tool_wrap.format("x"), add_special_tokens=False)
        if not probe or probe[0] != self._stop_id:
            raise ValueError(f"tool wrapper encoding misaligned with stop_token: {probe[:4]}")

        self._image_token_id: int | None = None
        self._merge_unit: int | None = None
        if self.processor is not None and hasattr(self.processor, "image_token_id"):
            self._image_token_id = int(self.processor.image_token_id)
            self._merge_unit = int(self.processor.image_processor.merge_size) ** 2
            markup_ids = self.tokenizer.encode(self._fmt.image_markup, add_special_tokens=False)
            if markup_ids.count(self._image_token_id) != 1:
                raise ValueError(f"image markup encoding misaligned: {markup_ids}")

    def _single_token_id(self, token_str: str) -> int | None:
        ids = self.tokenizer.encode(token_str, add_special_tokens=False)
        return ids[0] if len(ids) == 1 else None

    def _fail(self, state: RolloutState, msg: str) -> RolloutState:
        state.status = Status.FAILED
        state.finish_reason = "error"
        state.error_msg = msg
        self.logger.warning(f"[MultiTurnToolAgentLoop] sample rollout_id={state.rollout_id} failed: {msg}")
        return state

    def _prepare_turn_state(self, state: RolloutState, buf: _TrajectoryBuffer, turn: int) -> RolloutState:
        turn_state = state.model_copy(deep=False)
        turn_state.extra_fields = dict(state.extra_fields)
        turn_state.tokens = list(buf.cumulative)
        turn_state.response_ids = None
        turn_state.logprobs = None
        turn_state.routed_experts = None
        if self.final_turn_hint and turn == self.max_turns and self.max_turns >= 2:
            turn_state.tools = None
            turn_state.tool_choice = None
        sample_params = turn_state.sample_params
        if self.max_total_tokens is not None:
            remaining = self.max_total_tokens - buf.train_len
            if remaining < _MIN_TURN_TOKENS:
                raise ValueError(
                    f"turn {turn}: trajectory length {buf.train_len} exhausted max_total_tokens {self.max_total_tokens}"
                )
            if remaining < sample_params.max_tokens:
                turn_state.sample_params = sample_params.model_copy(update={"max_tokens": remaining})
        image_data = buf.prompt_image_data + [item["image_data"] for item in buf.tool_images]
        if image_data:
            turn_state.extra_fields["image_data"] = image_data
        return turn_state

    def _parse_turn_output(
        self, turn_state: RolloutState, buf: _TrajectoryBuffer, turn: int
    ) -> tuple[list[int], list[float], list[tuple[str, dict[str, str]]]]:
        gen_ids = list(turn_state.response_ids or [])
        gen_logprobs = list(turn_state.logprobs or [])
        if len(gen_logprobs) != len(gen_ids) or any(not math.isfinite(value) for value in gen_logprobs):
            raise ValueError(f"turn {turn}: missing, misaligned or non-finite generation logprobs")
        if gen_ids and gen_ids[-1] == self._stop_id:
            gen_ids = gen_ids[:-1]
            gen_logprobs = gen_logprobs[:-1]
        if not gen_ids:
            raise ValueError(f"turn {turn}: empty generation")

        start = 0
        if self.strict_think_tool_parse and self._think_start_id is not None and self._think_end_id is not None:
            in_think = self._think_start_id in buf.cumulative[-3:] or self._think_start_id in gen_ids[:3]
            if self._think_end_id in gen_ids:
                start = gen_ids.index(self._think_end_id) + 1
            elif in_think:
                start = len(gen_ids)
        text = self.tokenizer.decode(gen_ids[start:], skip_special_tokens=False)
        calls = []
        last_end = 0
        for match in TOOL_CALL_BLOCK_RE.finditer(text):
            call = self._parse(match.group())
            if call is not None:
                calls.append(call)
                last_end = match.end()
        if calls and self.strict_think_tool_parse and self._tool_end_id is not None:
            closers = text[:last_end].count("</tool_call>")
            for index in range(start, len(gen_ids)):
                if gen_ids[index] == self._tool_end_id:
                    closers -= 1
                    if closers == 0:
                        gen_ids, gen_logprobs = gen_ids[: index + 1], gen_logprobs[: index + 1]
                        break
        if not calls and buf.forced_queue:
            calls.append(buf.forced_queue.pop(0))
            buf.n_forced += 1
            self.logger.info(
                f"[MultiTurnToolAgentLoop] rollout_id={turn_state.rollout_id} turn {turn}: "
                f"no parseable tool call, force-injecting {calls[0][0]}({calls[0][1]})"
            )
        return gen_ids, gen_logprobs, calls

    def _append_tool_result(
        self,
        buf: _TrajectoryBuffer,
        name: str,
        args: dict[str, str],
        result: ToolResult,
        turn: int,
        *,
        first_in_turn: bool = True,
        last_in_turn: bool = True,
    ) -> None:
        tool_text = result.text
        if self.final_turn_hint and turn == self.max_turns - 1 and last_in_turn:
            tool_text = tool_text + FINAL_TURN_WRAPUP_NOTE

        images = result.image_data
        if images is None:
            images = []
        elif isinstance(images, str):
            images = [images]
        if not isinstance(images, list) or any(not isinstance(image, str) for image in images):
            raise TypeError("tool image_data must be a data URI string, a list of strings, or None")
        prefix = self._fmt.img_wrap_prefix.format(tool_text) if images else self._fmt.tool_wrap.format(tool_text)
        suffix = self._fmt.img_wrap_suffix if images else ""
        role_start = self._fmt.tool_wrap.split("<tool_response>")[0]
        role_end = self._fmt.tool_wrap.split("</tool_response>")[1]
        if not first_in_turn:
            prefix = self._fmt.tool_separator + prefix.removeprefix(role_start)
        if not last_in_turn:
            if images:
                suffix = suffix.removesuffix(role_end)
            else:
                prefix = prefix.removesuffix(role_end)
        prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)
        suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)
        wrapper_ids = list(prefix_ids)
        rollout_wrapper_ids = list(prefix_ids)
        flags = [0] * len(prefix_ids)
        if images:
            if self.processor is None or self._image_token_id is None or self._merge_unit is None:
                raise RuntimeError("Tool returned image_data but this model checkpoint has no vision processor")
            markup_ids = self.tokenizer.encode(self._fmt.image_markup, add_special_tokens=False)
            image_index = markup_ids.index(self._image_token_id)
            # Close the preceding image and open the next within the same tool response.
            separator_ids = markup_ids[image_index + 1 :] + markup_ids[:image_index]
            for index, image in enumerate(images):
                if index:
                    wrapper_ids.extend(separator_ids)
                    rollout_wrapper_ids.extend(separator_ids)
                    flags.extend([0] * len(separator_ids))
                pixel_values, grid, num_tokens = process_tool_image(
                    self.processor, self._merge_unit, image, buf.image_processor_kwargs
                )
                wrapper_ids.extend([self._image_token_id] * num_tokens)
                rollout_wrapper_ids.append(self._image_token_id)
                flags.extend([1] * num_tokens)
                buf.tail_pixels.append(pixel_values)
                buf.tail_grids.append(grid)
                buf.tail_num_tokens.append(int(np.prod(grid)))
                image_record = {"tool": name, "arguments": dict(args), "image_data": image}
                if "page" in args:
                    image_record["page"] = args["page"]
                buf.tool_images.append(image_record)
        wrapper_ids.extend(suffix_ids)
        rollout_wrapper_ids.extend(suffix_ids)
        flags.extend([0] * len(suffix_ids))
        self._check_wrapper_budget(buf, len(wrapper_ids), turn)
        buf.append_wrapper(wrapper_ids, rollout_wrapper_ids, flags)

    def _check_wrapper_budget(self, buf: _TrajectoryBuffer, wrapper_len: int, turn: int) -> None:
        if self.max_total_tokens is not None and (
            buf.train_len + wrapper_len + _MIN_TURN_TOKENS > self.max_total_tokens
        ):
            raise ValueError(
                f"turn {turn}: tool wrapper ({wrapper_len} tokens) exceeds max_total_tokens {self.max_total_tokens}"
            )

    def _finalize_state(self, state: RolloutState, buf: _TrajectoryBuffer, turns: int) -> RolloutState:
        state.input_ids = list(buf.train_prompt) + buf.appended
        state.labels = [-100] * len(buf.train_prompt) + buf.labels_tail
        state.prompt_ids = list(buf.train_prompt)
        state.response_ids = list(buf.appended)
        state.logprobs = [0.0] * len(buf.train_prompt) + buf.logprobs_tail
        state.response = buf.final_text
        state.status = Status.COMPLETED
        state.finish_reason = buf.last_finish_reason
        state.extra_fields["agent_turns"] = turns
        state.extra_fields["agent_tool_calls"] = buf.n_tool_calls
        if buf.n_truncated_turns:
            state.extra_fields["agent_truncated_turns"] = buf.n_truncated_turns
        if buf.n_forced:
            state.extra_fields["agent_forced_tool_calls"] = buf.n_forced
        if buf.tool_images:
            state.extra_fields["agent_tool_images"] = buf.tool_images
            extend_multimodal_info(
                state,
                has_mm_flags=self._fmt.has_mm_flags,
                tail_flags=buf.tail_mm_flags,
                tail_pixels=buf.tail_pixels,
                tail_grids=buf.tail_grids,
                tail_num_tokens=buf.tail_num_tokens,
            )
            if self._fmt.name == "qwen35_vl" and state.position_ids is not None and state.position_ids.ndim == 3:
                assert state.mm_info is not None and self.processor is not None and self._image_token_id is not None
                image_grid = state.mm_info.get("image_grid_thw")
                state.position_ids = get_rope_index_3(
                    torch.tensor([state.input_ids[:-1]]),
                    image_grid_thw=torch.as_tensor(image_grid) if image_grid is not None else None,
                    image_token_id=self._image_token_id,
                    video_token_id=self.tokenizer.convert_tokens_to_ids("<|video_pad|>"),
                    vision_start_token_id=self.tokenizer.convert_tokens_to_ids("<|vision_start|>"),
                    spatial_merge_size=self.processor.image_processor.merge_size,
                ).numpy()
        return state

    async def generate_sample(self, rollout_state: RolloutState, **kwargs) -> RolloutState:
        state = rollout_state
        if "sample_params" not in state.model_fields_set:
            state.sample_params = self.sample_params
        train_prompt = state.extra_fields.get("train_prompt_ids") or state.prompt_ids
        if not train_prompt or not state.prompt_ids:
            return self._fail(state, "prompt_ids missing")
        if state.session_id is None:
            state.session_id = uuid.uuid4().int

        try:
            tools = self.tool_executor_factory(state)
        except Exception as exc:
            return self._fail(state, f"tool executor init failed: {exc}")

        buf = _TrajectoryBuffer(
            train_prompt=list(train_prompt),
            cumulative=list(state.prompt_ids),
            prompt_image_data=list(state.extra_fields.get("image_data") or []),
            forced_queue=list(self._forced_specs),
            image_processor_kwargs=dict(state.extra_fields.get("image_processor_kwargs") or {}),
        )
        try:
            turn = 0
            for turn in range(1, self.max_turns + 1):
                turn_state = self._prepare_turn_state(state, buf, turn)
                if self.rollout_ctl is None:
                    raise RuntimeError("rollout_ctl is required to generate samples")
                turn_state = await trace_rollout_remote(self.rollout_ctl.generate, turn_state)
                if turn_state.status != Status.COMPLETED:
                    return self._fail(
                        state, f"turn {turn} generate failed: {turn_state.error_msg or turn_state.status}"
                    )
                buf.last_finish_reason = (turn_state.finish_reason or "stop").strip().lower()
                if buf.last_finish_reason in {"abort", "aborted", "cancelled", "canceled", "timeout", "error"}:
                    raise ValueError(f"turn {turn}: engine stopped with {buf.last_finish_reason}")
                if buf.last_finish_reason == "length":
                    buf.n_truncated_turns += 1

                gen_ids, gen_logprobs, calls = self._parse_turn_output(turn_state, buf, turn)
                buf.append_generation(gen_ids, gen_logprobs)
                if not calls:
                    buf.final_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                    break
                if turn == self.max_turns:
                    break
                for index, (name, args) in enumerate(calls):
                    buf.n_tool_calls += 1
                    result = (
                        await tools.acall(name, args)
                        if isinstance(tools, AsyncToolExecutor)
                        else tools.call(name, args)
                    )
                    self._append_tool_result(
                        buf,
                        name,
                        args,
                        result,
                        turn,
                        first_in_turn=index == 0,
                        last_in_turn=index == len(calls) - 1,
                    )

            if not buf.final_text:
                return self._fail(state, f"no final answer within {self.max_turns} turns")
            state = self._finalize_state(state, buf, turn)
        except Exception as exc:
            self.logger.warning(
                f"[MultiTurnToolAgentLoop] rollout_id={state.rollout_id} traceback:\n{traceback.format_exc()}"
            )
            return self._fail(state, f"{type(exc).__name__}: {exc}")
        finally:
            await _close_tool_executor(tools)

        if self.judger is not None and not self.enable_batch_judge:
            state = await self.run_judger(state)
        return state
