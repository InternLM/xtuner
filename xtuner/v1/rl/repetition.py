"""Detect runs of repeated words in supervised reasoning, before packing."""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator
from itertools import accumulate
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from xtuner.v1.data_proto.rl_data import RolloutState


_SEPARATOR = re.compile(r"[\s.,:;!?…。，、？！：；—–\-]+")
_WORD = re.compile(r"\b[^\W\d_]+\b")
_REPEATED = re.compile(r"\b([^\W\d_]+)\b(?:" + _SEPARATOR.pattern + r"\1\b)+", re.IGNORECASE)
_WORD_NEIGHBOR = re.compile(r"[\w\ufffd]")


class ReasoningRepetitionConfig(BaseModel):
    """Opt-in per-task policy.

    Omit the entire config to disable detection.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: Literal["audit", "mask"] = "audit"
    min_count: int = Field(default=8, ge=2)
    words: tuple[str, ...] | Literal["all"]

    @field_validator("words")
    @classmethod
    def validate_words(cls, words: tuple[str, ...] | Literal["all"]) -> tuple[str, ...] | Literal["all"]:
        if isinstance(words, tuple):
            if not words or any(not word.isalpha() for word in words):
                raise ValueError("words must contain one or more alphabetic words")
            return tuple(dict.fromkeys(word.casefold() for word in words))
        return words

    def build(self, tokenizer: Any) -> ReasoningRepetitionDetector:
        return ReasoningRepetitionDetector(self, tokenizer)


class ReasoningRepetitionDetector:
    """Use original, unshifted target coordinates, never re-encode a
    transcript."""

    def __init__(self, config: ReasoningRepetitionConfig, tokenizer: Any):
        self.config = config
        self.tokenizer = tokenizer
        vocab = tokenizer.get_vocab()
        self.open = vocab.get("<think>")
        self.close = vocab.get("</think>")
        self.tool = vocab.get("<tool_call>")
        if self.open is None or self.close is None or self.open == self.close:
            raise ValueError("Reasoning repetition detection requires distinct <think> and </think> tokens")
        self.pieces: dict[int, str] = {}

    def apply(self, state: RolloutState) -> dict[str, int]:
        """Return segment counts and optionally mask the tail of each run."""
        ids, labels, response = state.input_ids, state.labels, state.response_ids
        if ids is None or labels is None or state.train_meta is None:
            raise ValueError("Reasoning repetition detection requires published training fields")
        offset = len(labels) - (len(response) if response is not None else 0)
        aligned = response is not None and len(response) > 0 and offset >= 0 and np.array_equal(ids[offset:], response)
        runs = list(self._runs(ids, labels, max(1, offset))) if aligned else []
        candidates = sum(stop - start for start, stop in runs)
        before = state.train_meta.supervised_tokens
        if runs and self.config.mode == "mask":
            keep = [True] * (len(labels) - offset)
            for start, stop in runs:
                keep[start - offset : stop - offset] = [False] * (stop - start)
            state.apply_response_mask(keep)
        return {
            "segments": 1,
            "skipped_segments": int(not aligned),
            "runs": len(runs),
            "candidate_tokens": candidates,
            "masked_tokens": before - state.train_meta.supervised_tokens,
        }

    def _runs(self, ids: np.ndarray, labels: np.ndarray, start: int) -> Iterator[tuple[int, int]]:
        """Split on ignored labels before looking for thinking and tool
        boundaries."""
        targets = labels.astype(np.int64, copy=True)
        targets[:start] = -100
        limits = np.flatnonzero(np.diff(targets != -100, prepend=False, append=False))
        ids_list = ids.tolist()
        labels_list = labels.tolist()
        for begin, end in limits.reshape(-1, 2).tolist():
            if end - begin < self.config.min_count:
                continue
            block = ids_list[begin:end]
            if self.tool in block:
                block = block[: block.index(self.tool)]
            if self.close in block:
                block = block[: block.index(self.close)]
            elif self.open not in block:
                previous = begin - 1
                while previous >= 0 and self._piece(ids_list[previous]).isspace():
                    previous -= 1
                if previous < 0 or ids_list[previous] != self.open:
                    continue
            first = begin + (block.index(self.open) + 1 if self.open in block else 0)
            stop = begin + len(block)
            if ids_list[first:stop] == labels_list[first:stop]:
                yield from self._word_runs(ids_list, first, stop)

    def _word_runs(self, ids: list[int], first: int, stop: int) -> Iterator[tuple[int, int]]:
        """Map complete words to original tokens, rejecting ambiguous
        boundaries."""
        selected = self.config.words
        pieces = [self._piece(index) for index in ids[first:stop]]
        text = "".join(pieces)
        ends = None
        for match in _REPEATED.finditer(text):
            word = match[1].casefold()
            if not word.isalpha() or (selected != "all" and word not in selected):
                continue
            words = list(_WORD.finditer(text, match.start(), match.end()))
            if match.start() == 0 and first and _WORD_NEIGHBOR.match(self._piece(ids[first - 1])[-1]):
                words = words[1:]
            if match.end() == len(text) and stop < len(ids) and _WORD_NEIGHBOR.match(self._piece(ids[stop])[0]):
                words = words[:-1]
            if len(words) < self.config.min_count or any(item[0].casefold() != word for item in words):
                continue
            if ends is None:
                ends = list(accumulate(map(len, pieces)))
            starts = [bisect_right(ends, item.start()) for item in words]
            first_end = bisect_right(ends, words[0].end())
            last_end = bisect_right(ends, words[-1].end())
            if not first_end or ends[first_end - 1] != words[0].end() or ends[last_end - 1] != words[-1].end():
                continue
            if any(
                text[ends[pos - 1] if pos else 0 : item.start()].strip()
                for pos, item in zip(starts, words, strict=True)
            ):
                continue
            left = starts[0] if pieces[starts[0]][0].isspace() else max(0, starts[0] - 1)
            right = min(len(pieces), last_end + 1)
            decoded = self.tokenizer.decode(
                ids[first + left : first + right], skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            if "\ufffd" in decoded or decoded != "".join(pieces[left:right]):
                continue
            yield first + first_end, first + last_end

    def _piece(self, index: int) -> str:
        if index not in self.pieces:
            self.pieces[index] = (
                self.tokenizer.decode([index], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                or "\ufffd"
            )
        return self.pieces[index]
