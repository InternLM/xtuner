"""Detect runs of complete Hmm tokens in supervised reasoning, before packing."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from xtuner.v1.data_proto.rl_data import RolloutState


_SEPARATOR = re.compile(r"[\s.,:;!?…。，、？！：；—–\-]+")


class ReasoningRepetitionConfig(BaseModel):
    """Opt-in per-task policy. Omit the config to disable detection."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    mode: Literal["audit", "mask"] = "audit"
    min_count: int = Field(default=8, ge=2)

    def build(self, tokenizer: Any) -> ReasoningRepetitionDetector:
        return ReasoningRepetitionDetector(self, tokenizer)


class ReasoningRepetitionDetector:
    """Use original, unshifted target coordinates, never re-encode a transcript."""

    def __init__(self, config: ReasoningRepetitionConfig, tokenizer: Any):
        self.config = config
        self.tokenizer = tokenizer
        vocab = tokenizer.get_vocab()
        self.open = vocab.get("<think>")
        self.close = vocab.get("</think>")
        self.tool = vocab.get("<tool_call>")
        if self.open is None or self.close is None or self.open == self.close:
            raise ValueError("Reasoning repetition detection requires distinct <think> and </think> tokens")
        self.words: dict[int, bool] = {}
        self.separators: dict[int, bool] = {}
        for token, index in vocab.items():
            if token.lower().endswith("hmm"):
                piece = self._decode(index)
                if piece.lstrip().lower() == "hmm":
                    self.words[index] = piece[0].isspace()
        if not self.words:
            raise ValueError("Reasoning repetition detection requires a complete Hmm token")

    def apply(self, state: RolloutState) -> None:
        """Record each run once, keeping the first word and everything after the last."""
        if "reasoning_repetition" in state.extra_fields:
            return
        ids, labels, response = state.input_ids, state.labels, state.response_ids
        if ids is None or labels is None or state.train_meta is None:
            raise ValueError("Reasoning repetition detection requires published training fields")
        offset = len(labels) - len(response or [])
        aligned = bool(response) and offset >= 0 and ids[offset:] == response
        runs = list(self._runs(ids, labels, max(1, offset))) if aligned else []
        candidates = sum(run[-1] - run[0] for run in runs)
        before = state.train_meta.supervised_tokens
        if runs and self.config.mode == "mask":
            keep = [True] * (len(labels) - offset)
            for run in runs:
                start, end = run[0] + 1 - offset, run[-1] + 1 - offset
                keep[start:end] = [False] * (end - start)
            state.apply_response_mask(keep)
        state.extra_fields["reasoning_repetition"] = {
            "skipped_segments": int(not aligned),
            "runs": len(runs),
            "candidate_tokens": candidates,
            "masked_tokens": before - state.train_meta.supervised_tokens,
            "word_positions": [pos for run in runs for pos in run[1:]] if self.config.mode == "audit" else [],
        }

    def _runs(self, ids: list[int], labels: list[int], start: int) -> Iterator[list[int]]:
        """Split on ignored labels before looking for thinking and tool boundaries."""
        targets = np.fromiter(labels, dtype=np.int64, count=len(labels))
        targets[:start] = -100
        words = np.zeros(len(labels), dtype=bool)
        for word in self.words:
            words |= targets == word
        positions = np.flatnonzero(words)
        if len(positions) < self.config.min_count:
            return
        if any(ids[pos] != labels[pos] for pos in positions):
            return
        limits = np.flatnonzero(np.diff(targets != -100, prepend=False, append=False))
        slices = positions.searchsorted(limits)
        for (begin, end), (left, right) in zip(limits.reshape(-1, 2), slices.reshape(-1, 2), strict=True):
            if right - left < self.config.min_count:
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
            run: list[int] = []
            for position in positions[left:right].tolist():
                if position < first or position >= stop:
                    continue
                if run:
                    previous = run[-1]
                    if not self._separated(ids, previous, position):
                        if len(run) >= self.config.min_count:
                            yield run
                        run = []
                run.append(position)
            if len(run) >= self.config.min_count:
                yield run

    def _separated(self, ids: list[int], previous: int, position: int) -> bool:
        if previous + 1 == position:
            return self.words[ids[position]]
        return all(self._is_separator(ids[pos]) for pos in range(previous + 1, position))

    def _decode(self, index: int) -> str:
        return self.tokenizer.decode([index], skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def _is_separator(self, index: int) -> bool:
        if index not in self.separators:
            self.separators[index] = _SEPARATOR.fullmatch(self._decode(index)) is not None
        return self.separators[index]
