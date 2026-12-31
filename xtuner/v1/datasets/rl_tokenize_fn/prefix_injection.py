# Copyright (c) OpenMMLab. All rights reserved.
"""Opt-in runtime teacher <think> prefix injection for Prefix-Guided MOPD."""

from __future__ import annotations

import math
import os
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator

from transformers import PreTrainedTokenizerBase
from xtuner.v1.data_proto.messages.literal_tokens import encode_literal_text


DEFAULT_PREFIX_MIN_CHARS = 16
DEFAULT_PREFIX_MAX_RATIO = 0.85

# Sentence/paragraph boundary delimiters ordered by preference.
_SENTENCE_DELIMITERS = ("\n\n", "\n", ". ", "? ", "! ", "。", "？", "！", "；", "; ")


@dataclass(frozen=True)
class PrefixInjection:
    """Runtime teacher ``<think>`` prefix ready to be appended to a prompt."""

    text: str
    token_ids: list[int]
    ratio: float

    def extra_fields(self) -> dict[str, float | int]:
        return {
            "teacher_prefix_ratio": self.ratio,
            "teacher_prefix_tokens": len(self.token_ids),
        }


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
        return _parse_prefix_schedule(value)

    def build(self, tokenizer: PreTrainedTokenizerBase) -> TeacherPrefixInjector:
        return TeacherPrefixInjector(self, tokenizer)


class _NoopTeacherPrefixInjector:
    """Null-object injector used when ``teacher_prefix`` is disabled."""

    def apply_extra(
        self,
        raw_prompt: str,
        extra_info: dict[str, Any],
        *,
        current_num_tokens: int,
        max_length: int | None = None,
        rng: random.Random | None = None,
    ) -> PrefixInjection | None:
        return None


class TeacherPrefixInjector:
    """Injects a truncated ``extra_info.teacher_think`` prefix after
    ``<think>`` at runtime."""

    def __init__(self, config: TeacherPrefixConfig, tokenizer: PreTrainedTokenizerBase) -> None:
        self.config = config
        self.tokenizer = tokenizer
        self._rng: random.Random | None = None
        self._rng_pid: int | None = None

    def _get_rng(self) -> random.Random | None:
        if self.config.seed is None:
            return None
        pid = os.getpid()
        if self._rng is None or self._rng_pid != pid:
            worker_info = torch.utils.data.get_worker_info()
            seed_input: int | str = (
                self.config.seed if worker_info is None else f"{self.config.seed}:worker:{worker_info.id}"
            )
            self._rng = random.Random(seed_input)
            self._rng_pid = pid
        return self._rng

    def inject(
        self,
        raw_prompt: str,
        extra_info: dict[str, Any] | None,
        *,
        current_num_tokens: int,
        max_length: int | None = None,
        rng: random.Random | None = None,
    ) -> PrefixInjection | None:
        """Build an optional runtime ``<think>`` prefix for samples carrying
        ``extra_info.teacher_think``."""
        if not extra_info:
            return None
        teacher_think = extra_info.get("teacher_think")
        if teacher_think is None:
            return None
        if not isinstance(teacher_think, str):
            raise TypeError(f"extra_info['teacher_think'] must be str or None, got {type(teacher_think).__name__}")
        if not teacher_think.strip():
            return None
        if not raw_prompt.rstrip().endswith("<think>"):
            return None

        ratio = self.sample_ratio(rng=rng)
        if ratio <= 0.0:
            return None

        prefix_text = _truncate_teacher_think(
            teacher_think,
            ratio,
            min_chars=self.config.min_chars,
            max_ratio=self.config.max_ratio,
        )
        if not prefix_text:
            return None

        room = None if max_length is None else (max_length - current_num_tokens)
        prefix_text, prefix_ids = _encode_teacher_prefix(self.tokenizer, prefix_text, max_tokens=room)
        if not prefix_ids:
            return None
        return PrefixInjection(text=prefix_text, token_ids=prefix_ids, ratio=ratio)

    def apply_extra(
        self,
        raw_prompt: str,
        extra_info: dict[str, Any],
        *,
        current_num_tokens: int,
        max_length: int | None = None,
        rng: random.Random | None = None,
    ) -> PrefixInjection | None:
        """Compute prefix injection, strip source ``teacher_think`` from
        ``extra_info``, and record injection stats."""
        try:
            injected = self.inject(
                raw_prompt,
                extra_info,
                current_num_tokens=current_num_tokens,
                max_length=max_length,
                rng=rng,
            )
        finally:
            # 开启态统一剥离源 teacher_think（无论是否实际注入），避免大段文本随 prompt_repeat_k 与 Ray IPC 放大内存。
            extra_info.pop("teacher_think", None)
        if injected is not None:
            extra_info.update(injected.extra_fields())
        return injected

    def sample_ratio(self, rng: random.Random | None = None) -> float:
        """Sample a truncation ratio according to the configured schedule."""
        source = rng if rng is not None else self._get_rng()
        u = source.random() if source is not None else random.random()
        acc = 0.0
        for ratio, prob in self.config.schedule:
            acc += prob
            if u < acc:
                return ratio
        return self.config.schedule[-1][0]


def build_teacher_prefix_injector(
    config: TeacherPrefixConfig | None,
    tokenizer: PreTrainedTokenizerBase,
) -> TeacherPrefixInjector | _NoopTeacherPrefixInjector:
    """Build an active injector when configured, or a zero-overhead no-op
    injector when disabled."""
    return config.build(tokenizer) if config is not None else _NoopTeacherPrefixInjector()


def _parse_prefix_schedule(spec: str | Sequence[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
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
        if not math.isfinite(ratio) or not (0.0 <= ratio <= 1.0):
            raise ValueError(f"Prefix ratio must be finite and in [0, 1]: {ratio}")
        if not math.isfinite(prob) or prob < 0.0:
            raise ValueError(f"Prefix probability must be finite and non-negative: {prob}")
        if prob > 0.0:
            pairs.append((ratio, prob))

    total_p = sum(p for _, p in pairs)
    if not math.isfinite(total_p) or total_p <= 0.0:
        raise ValueError(f"Teacher prefix schedule has invalid total probability: {spec!r}")
    return tuple((r, p / total_p) for r, p in pairs)


def _truncate_teacher_think(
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
    max_cut = min(n - 1, max(1, int(n * max_ratio)))
    target = max(1, min(max_cut, int(round(n * ratio))))

    lo = max(1, min(min_chars, target), int(target * 0.65))
    hi = min(max_cut, max(target, int(target * 1.25)))

    best_pos: int | None = None
    best_dist = n + 1
    for delim in _SENTENCE_DELIMITERS:
        start = max(0, lo - len(delim))
        while start < hi:
            idx = text.find(delim, start, hi)
            if idx == -1:
                break
            if delim == "\n" and idx + 1 < n and text[idx + 1] == "\n":
                start = idx + 1
                continue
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


def _encode_teacher_prefix(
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
        orig_ends_with_fffd = prefix_text.endswith("\ufffd")
        prefix_ids = prefix_ids[:max_tokens]
        prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=False)
        if not orig_ends_with_fffd:
            # UTF-8 单字符最多占 4 字节，至多回退 3 个 byte token 即可对齐完整字符边界。
            for _ in range(3):
                if not prefix_ids or not prefix_text.endswith("\ufffd"):
                    break
                prefix_ids = prefix_ids[:-1]
                prefix_text = tokenizer.decode(prefix_ids, skip_special_tokens=False) if prefix_ids else ""
        if not prefix_ids:
            return "", []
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
    if getattr(tokenizer, "backend_tokenizer", None) is not None:
        return encode_literal_text(tokenizer, text)

    # 慢速 tokenizer 无 backend_tokenizer：仅允许通过 split_special_tokens=True 做字面编码，
    # 且校验产物未泄漏任何已注册 added/special token ID（排除 unk），绝不静默回退到普通编码。
    try:
        encoded = tokenizer(text, add_special_tokens=False, split_special_tokens=True)
    except TypeError as exc:
        raise ValueError(
            "Teacher prefix literal encoding requires a fast tokenizer or one supporting split_special_tokens=True."
        ) from exc

    prefix_ids = list(encoded["input_ids"])
    added_ids = set(tokenizer.get_added_vocab().values()) if hasattr(tokenizer, "get_added_vocab") else set()
    special_ids = set(getattr(tokenizer, "all_special_ids", ()))
    unk_id = getattr(tokenizer, "unk_token_id", None)
    forbidden_ids = (added_ids | special_ids) - ({unk_id} if unk_id is not None else set())
    leaked_ids = forbidden_ids.intersection(prefix_ids)
    if leaked_ids:
        raise ValueError(
            f"Teacher prefix literal encoding leaked added/special token IDs {sorted(leaked_ids)}; "
            "use a tokenizer that splits special tokens into literal text."
        )
    return prefix_ids
