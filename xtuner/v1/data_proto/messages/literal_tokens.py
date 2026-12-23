# Copyright (c) OpenMMLab. All rights reserved.
"""Keep added-token spellings in data distinct from template controls."""

import copy
from functools import lru_cache

from .qwen35_chat import get_offset_mapping


def append_literal(text: str, value: str, spans: list[tuple[int, int]] | None, offset: int = 0) -> str:
    """Record the half-open character range of a data field while rendering a
    template."""
    if spans is not None and value:
        spans.append((offset + len(text), offset + len(text) + len(value)))
    return text + value


@lru_cache(maxsize=8)
def _content_tokenizer(tokenizer):
    """Private encode-only backend; do not change the tokenizer used for decode
    or VL."""
    if not hasattr(tokenizer, "backend_tokenizer"):
        raise ValueError("Special-token literals require a fast tokenizer with a tokenizers backend.")
    backend = copy.deepcopy(tokenizer.backend_tokenizer)
    backend.add_special_tokens(list(tokenizer.added_tokens_decoder.values()))
    assert all(token.special for token in backend.get_added_tokens_decoder().values()), (
        "The content tokenizer must mark every added token as special before encoding literals."
    )
    backend.encode_special_tokens = True
    backend.no_padding()
    backend.no_truncation()
    return backend


def encode_with_literal_spans(
    tokenizer,
    text: str,
    literal_spans: list[tuple[int, int]] | None = None,
    *,
    added_ids: set[int] | None = None,
):
    """Encode as usual unless a tokenizer-added token overlaps a literal data
    field."""
    raw_backend = getattr(tokenizer, "backend_tokenizer", None)
    if raw_backend is not None and (raw_backend.padding is not None or raw_backend.truncation is not None):
        # Match official encoding.py: never let caller batch padding/truncation corrupt single pieces.
        clean = type(raw_backend).from_str(raw_backend.to_str())
        clean.no_padding()
        clean.no_truncation()
        encoded = clean.encode(text, add_special_tokens=False)
        input_ids, offsets = encoded.ids, encoded.offsets
    else:
        try:
            encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
            input_ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
        except Exception:
            input_ids, offsets = get_offset_mapping(tokenizer, text)
    if not literal_spans:
        return input_ids, offsets

    if added_ids is None:
        added_ids = set(tokenizer.get_added_vocab().values())
    if added_ids.isdisjoint(input_ids):
        return input_ids, offsets
    controls = []
    span_index = 0
    has_literal = False
    for token_id, (start, end) in zip(input_ids, offsets):
        if token_id not in added_ids or start == end:
            continue
        while span_index < len(literal_spans) and literal_spans[span_index][1] <= start:
            span_index += 1
        if span_index < len(literal_spans) and literal_spans[span_index][0] < end:
            has_literal = True
        else:
            controls.append((token_id, start, end))
    if not has_literal:
        return input_ids, offsets

    # Only genuine controls delimit BPE runs. Literal spellings stay with their context.
    backend = _content_tokenizer(tokenizer)
    if raw_backend is not None and (
        backend.get_vocab_size(with_added_tokens=False) != raw_backend.get_vocab_size(with_added_tokens=False)
        or len(backend.get_added_tokens_decoder()) != len(raw_backend.get_added_tokens_decoder())
    ):
        _content_tokenizer.cache_clear()
        backend = _content_tokenizer(tokenizer)
    input_ids, offsets = [], []
    cursor = 0
    for token_id, start, end in [*controls, (None, len(text), len(text))]:
        if cursor < start:
            content = backend.encode(text[cursor:start], add_special_tokens=False)
            input_ids.extend(content.ids)
            offsets.extend((cursor + left, cursor + right) for left, right in content.offsets)
        if token_id is not None:
            input_ids.append(token_id)
            offsets.append((start, end))
        cursor = end
    return input_ids, offsets
