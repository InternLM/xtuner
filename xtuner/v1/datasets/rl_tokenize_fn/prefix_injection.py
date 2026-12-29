# Copyright (c) OpenMMLab. All rights reserved.
"""Opt-in runtime teacher <think> prefix injection for Prefix-Guided MOPD."""

from __future__ import annotations

import random
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from transformers import PreTrainedTokenizerBase
from xtuner.v1.data_proto.messages.glm52_chat import _encode_glm_text


DEFAULT_PREFIX_SCHEDULE = "0.0:0.4,0.15:0.3,0.4:0.3"
DEFAULT_PREFIX_MIN_CHARS = 16
DEFAULT_PREFIX_MAX_RATIO = 0.85

# Sentence/paragraph boundary delimiters ordered by preference.
_SENTENCE_DELIMITERS = ("\n\n", "\n", ". ", "? ", "! ", "。", "？", "！", "；", "; ")


class TeacherPrefixConfig(BaseModel):
    """Opt-in runtime teacher ``<think>`` prefix injection configuration.

    Omit this config (``None``) on a tokenize-fn config to disable prefix injection.
    """

    model_config = ConfigDict(title="Runtime teacher <think> prefix injection config", extra="forbid", frozen=True)

    schedule: tuple[tuple[float, float], ...] = Field(default=((0.0, 0.4), (0.15, 0.3), (0.4, 0.3)))
    min_chars: int = Field(default=DEFAULT_PREFIX_MIN_CHARS, ge=1)
    max_ratio: float = Field(default=DEFAULT_PREFIX_MAX_RATIO, gt=0.0, lt=1.0)
    seed: int | None = None

    @field_validator("schedule", mode="before")
    @classmethod
    def _validate_schedule(cls, value: str | Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
        return parse_prefix_schedule(value)

    def build(self, tokenizer: PreTrainedTokenizerBase) -> TeacherPrefixInjector:
        return TeacherPrefixInjector(self, tokenizer)


class TeacherPrefixInjector:
    """Injects a truncated ``extra_info.teacher_think`` prefix after
    ``<think>`` at runtime."""

    def __init__(self, config: TeacherPrefixConfig, tokenizer: PreTrainedTokenizerBase) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self._rng = random.Random(config.seed) if config.seed is not None else None

    def inject(
        self,
        raw_prompt: str,
        extra_info: dict[str, Any] | None,
        *,
        current_num_tokens: int,
        max_length: int | None = None,
        rng: random.Random | None = None,
    ) -> tuple[str, list[int], float]:
        """Build an optional runtime ``<think>`` prefix for samples carrying
        ``extra_info.teacher_think``."""
        if not extra_info:
            return "", [], 0.0
        teacher_think = extra_info.get("teacher_think")
        if not isinstance(teacher_think, str) or not teacher_think.strip():
            return "", [], 0.0
        if not raw_prompt.rstrip().endswith("<think>"):
            return "", [], 0.0

        ratio = self.sample_ratio(rng=rng)
        if ratio <= 0.0:
            return "", [], 0.0

        prefix_text = self.truncate(teacher_think, ratio)
        if not prefix_text:
            return "", [], 0.0

        room = None if max_length is None else (max_length - current_num_tokens)
        prefix_text, prefix_ids = self.encode(prefix_text, max_tokens=room)
        if not prefix_ids:
            return "", [], 0.0
        return prefix_text, prefix_ids, ratio

    def sample_ratio(self, rng: random.Random | None = None) -> float:
        """Sample a truncation ratio according to the configured schedule."""
        source = rng if rng is not None else self._rng
        u = source.random() if source is not None else random.random()
        acc = 0.0
        for ratio, prob in self.config.schedule:
            acc += prob
            if u < acc:
                return ratio
        return self.config.schedule[-1][0]

    def truncate(self, teacher_think: str, ratio: float) -> str:
        """Truncate ``teacher_think`` near ``ratio`` of its length on a natural
        sentence boundary."""
        return truncate_teacher_think(
            teacher_think,
            ratio,
            min_chars=self.config.min_chars,
            max_ratio=self.config.max_ratio,
        )

    def encode(self, prefix_text: str, max_tokens: int | None = None) -> tuple[str, list[int]]:
        """Tokenize ``prefix_text`` strictly as literal text (never
        interpreting special/control tokens)."""
        return encode_teacher_prefix(self.tokenizer, prefix_text, max_tokens=max_tokens)


def parse_prefix_schedule(
    spec: str | Sequence[tuple[float, float]] = DEFAULT_PREFIX_SCHEDULE,
) -> tuple[tuple[float, float], ...]:
    """Parse ``ratio:prob`` string or sequence of ``(ratio, prob)`` pairs into
    normalized weights."""
    raw_pairs: list[tuple[float, float]] = []
    if isinstance(spec, str):
        for chunk in spec.split(","):
            chunk = chunk.strip()
            if not chunk:
                continue
            if ":" not in chunk:
                raise ValueError(f"Invalid teacher prefix schedule item {chunk!r}; expected ratio:prob")
            r_str, p_str = chunk.split(":", 1)
            raw_pairs.append((float(r_str.strip()), float(p_str.strip())))
    else:
        for item in spec:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(f"Invalid teacher prefix schedule item {item!r}; expected (ratio, prob)")
            raw_pairs.append((float(item[0]), float(item[1])))

    pairs: list[tuple[float, float]] = []
    for ratio, prob in raw_pairs:
        if not (0.0 <= ratio <= 1.0):
            raise ValueError(f"Prefix ratio out of [0, 1]: {ratio}")
        if prob < 0.0:
            raise ValueError(f"Prefix probability must be non-negative: {prob}")
        if prob > 0.0:
            pairs.append((ratio, prob))

    total_p = sum(p for _, p in pairs)
    if total_p <= 0.0:
        raise ValueError(f"Teacher prefix schedule has zero total probability: {spec!r}")
    return tuple((r, p / total_p) for r, p in pairs)


def truncate_teacher_think(
    teacher_think: str,
    ratio: float,
    min_chars: int = DEFAULT_PREFIX_MIN_CHARS,
    max_ratio: float = DEFAULT_PREFIX_MAX_RATIO,
) -> str:
    """Truncate ``teacher_think`` near ``ratio`` of its length on a natural
    sentence boundary."""
    if ratio <= 0.0 or not isinstance(teacher_think, str) or not teacher_think:
        return ""

    text = _sanitize_teacher_think(teacher_think)
    n = len(text)
    if n < max(2, min_chars):
        return ""

    # Never inject the full thinking trace; always leave room for student continuation & </think>.
    max_cut = min(n - 1, max(min_chars, int(n * max_ratio)))
    target = max(1, min(max_cut, int(round(n * ratio))))

    lo = max(min(min_chars, target), int(target * 0.65))
    hi = min(max_cut, max(target, int(target * 1.25)))

    best_pos: int | None = None
    best_dist = n + 1
    for delim in _SENTENCE_DELIMITERS:
        start = lo
        while start <= hi:
            idx = text.find(delim, start, hi + len(delim))
            if idx == -1:
                break
            end_pos = idx + len(delim)
            if lo <= end_pos <= hi:
                dist = abs(end_pos - target)
                if dist < best_dist:
                    best_dist = dist
                    best_pos = end_pos
            start = idx + 1

    if best_pos is not None:
        cut = best_pos
    else:
        # Fallback: nearest whitespace at or before target within [lo, target].
        ws_pos = -1
        for ch in (" ", "\t", "\n"):
            p = text.rfind(ch, lo, target + 1)
            if p > ws_pos:
                ws_pos = p
        cut = (ws_pos + 1) if ws_pos >= lo else target

    prefix = text[:cut]
    if len(prefix.strip()) < 1:
        return ""
    return prefix


def encode_teacher_prefix(
    tokenizer: PreTrainedTokenizerBase,
    prefix_text: str,
    max_tokens: int | None = None,
) -> tuple[str, list[int]]:
    """Tokenize ``prefix_text`` strictly as literal text (never interpreting
    special/control tokens)."""
    if not prefix_text:
        return "", []
    if max_tokens is not None and max_tokens <= 0:
        return "", []

    prefix_ids = _encode_literal_text(tokenizer, prefix_text)
    if not prefix_ids:
        return "", []
    if max_tokens is not None and len(prefix_ids) > max_tokens:
        prefix_ids = prefix_ids[:max_tokens]
        prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=False)
    return prefix_text, prefix_ids


def _sanitize_teacher_think(teacher_think: str) -> str:
    """Remove any accidental ``<think>`` / ``</think>`` tags so injected prefix
    stays strictly inside ``<think>``."""
    text = teacher_think
    if "</think>" in text:
        text = text.split("</think>", 1)[0]
    if "<think>" in text:
        text = text.replace("<think>", "")
    return text.strip("\r").strip()


def _encode_literal_text(tokenizer: PreTrainedTokenizerBase, text: str) -> list[int]:
    """Encode ``text`` without interpreting added/special tokens as control
    IDs."""
    if hasattr(tokenizer, "backend_tokenizer"):
        prefix_ids, _ = _encode_glm_text(tokenizer, text, [(0, len(text))])
        return prefix_ids

    # 慢速 tokenizer 无 backend_tokenizer：仅允许通过 split_special_tokens=True 做字面编码，
    # 且校验产物未泄漏任何已注册 added/special token ID，绝不静默回退到普通编码。
    try:
        encoded = tokenizer(text, add_special_tokens=False, split_special_tokens=True)
    except TypeError as exc:
        raise ValueError(
            "Teacher prefix literal encoding requires a fast tokenizer or one supporting split_special_tokens=True."
        ) from exc

    prefix_ids = list(encoded["input_ids"])
    added_ids = set(tokenizer.get_added_vocab().values()) if hasattr(tokenizer, "get_added_vocab") else set()
    leaked_ids = added_ids.intersection(prefix_ids)
    if leaked_ids:
        raise ValueError(
            f"Teacher prefix literal encoding leaked added/special token IDs {sorted(leaked_ids)}; "
            "use a tokenizer that splits special tokens into literal text."
        )
    return prefix_ids
