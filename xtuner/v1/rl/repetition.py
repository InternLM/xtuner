"""Detect runs of repeated words in supervised reasoning, before packing."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator
from itertools import accumulate
from typing import Any, Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from xtuner.v1.data_proto.rl_data import RolloutState


_SEPARATOR = re.compile(r"[\s.,:;!?…。，、？！：；—–\-]+")
_WORD = re.compile(r"\b[^\W\d_]+\b")
_REPEATED = re.compile(r"\b([^\W\d_]+)\b(?:" + _SEPARATOR.pattern + r"\1\b)+", re.IGNORECASE)


class _Run(NamedTuple):
    start: int
    stop: int
    word_positions: list[int]


class ReasoningRepetitionConfig(BaseModel):
    """Opt-in per-task policy. Omit the config or words to disable detection."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: Literal["audit", "mask"] = "audit"
    min_count: int = Field(default=8, ge=2)
    words: tuple[str, ...] | Literal["all"] | None = None

    @field_validator("words")
    @classmethod
    def validate_words(cls, words: tuple[str, ...] | Literal["all"] | None) -> tuple[str, ...] | Literal["all"] | None:
        if isinstance(words, tuple):
            if not words or any(not word.isalpha() for word in words):
                raise ValueError("words must contain one or more alphabetic words")
            return tuple(dict.fromkeys(word.casefold() for word in words))
        return words

    def build(self, tokenizer: Any) -> ReasoningRepetitionDetector:
        return ReasoningRepetitionDetector(self, tokenizer)


class ReasoningRepetitionDetector:
    """Use original, unshifted target coordinates, never re-encode a transcript."""

    def __init__(self, config: ReasoningRepetitionConfig, tokenizer: Any):
        self.config = config
        if config.words is None:
            return
        self.tokenizer = tokenizer
        vocab = tokenizer.get_vocab()
        self.open = vocab.get("<think>")
        self.close = vocab.get("</think>")
        self.tool = vocab.get("<tool_call>")
        if self.open is None or self.close is None or self.open == self.close:
            raise ValueError("Reasoning repetition detection requires distinct <think> and </think> tokens")
        self.pieces: dict[int, str] = {}

    def apply(self, state: RolloutState) -> None:
        """Record each run once, keeping the first word and everything after the last."""
        if self.config.words is None or "reasoning_repetition" in state.extra_fields:
            return
        ids, labels, response = state.input_ids, state.labels, state.response_ids
        if ids is None or labels is None or state.train_meta is None:
            raise ValueError("Reasoning repetition detection requires published training fields")
        offset = len(labels) - len(response or [])
        aligned = bool(response) and offset >= 0 and ids[offset:] == response
        runs = list(self._runs(ids, labels, max(1, offset))) if aligned else []
        candidates = sum(run.stop - run.start for run in runs)
        before = state.train_meta.supervised_tokens
        if runs and self.config.mode == "mask":
            keep = [True] * (len(labels) - offset)
            for run in runs:
                start, end = run.start - offset, run.stop - offset
                keep[start:end] = [False] * (end - start)
            state.apply_response_mask(keep)
        state.extra_fields["reasoning_repetition"] = {
            "skipped_segments": int(not aligned),
            "runs": len(runs),
            "candidate_tokens": candidates,
            "masked_tokens": before - state.train_meta.supervised_tokens,
            "word_positions": [pos for run in runs for pos in run.word_positions]
            if self.config.mode == "audit"
            else [],
        }

    def _runs(self, ids: list[int], labels: list[int], start: int) -> Iterator[_Run]:
        """Split on ignored labels before looking for thinking and tool boundaries."""
        if self.config.words is None:
            return
        targets = np.fromiter(labels, dtype=np.int64, count=len(labels))
        targets[:start] = -100
        limits = np.flatnonzero(np.diff(targets != -100, prepend=False, append=False))
        for begin, end in limits.reshape(-1, 2).tolist():
            if end - begin < self.config.min_count:
                continue
            block = ids[begin:end]
            if self.tool in block:
                block = block[: block.index(self.tool)]
            if self.close in block:
                block = block[: block.index(self.close)]
            elif self.open not in block and ids[begin - 1] != self.open:
                continue
            first = begin + (block.index(self.open) + 1 if self.open in block else 0)
            stop = begin + len(block)
            if ids[first:stop] == labels[first:stop]:
                yield from self._word_runs(ids[first:stop], first, self.config.words)

    def _word_runs(self, ids: list[int], offset: int, selected: tuple[str, ...] | Literal["all"]) -> Iterator[_Run]:
        """Map complete words to original tokens, rejecting ambiguous boundaries."""
        for index in set(ids):
            if index not in self.pieces:
                self.pieces[index] = (
                    self.tokenizer.decode([index], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                    or "\ufffd"
                )
        pieces = [self.pieces[index] for index in ids]
        text = "".join(pieces)
        ends = None
        for match in _REPEATED.finditer(text):
            word = match[1].casefold()
            if not word.isalpha() or (selected != "all" and word not in selected):
                continue
            words = list(_WORD.finditer(text, match.start(), match.end()))
            if len(words) < self.config.min_count or any(item[0].casefold() != word for item in words):
                continue
            if ends is None:
                ends = list(accumulate(map(len, pieces)))
            starts = [bisect_right(ends, item.start()) for item in words]
            first_end = bisect_right(ends, words[0].end())
            stop = bisect_right(ends, match.end())
            if not first_end or ends[first_end - 1] != words[0].end() or ends[stop - 1] != match.end():
                continue
            if any(
                text[ends[pos - 1] if pos else 0 : item.start()].strip()
                for pos, item in zip(starts, words, strict=True)
            ):
                continue
            left = starts[0] if pieces[starts[0]][0].isspace() else max(0, starts[0] - 1)
            right = min(len(ids), stop + 1)
            decoded = self.tokenizer.decode(
                ids[left:right], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            if "\ufffd" in decoded or decoded != "".join(pieces[left:right]):
                continue
            yield _Run(offset + first_end, offset + stop, [offset + pos for pos in starts[1:]])
