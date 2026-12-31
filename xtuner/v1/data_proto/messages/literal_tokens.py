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


def _backend_version(backend):
    return backend, backend.get_vocab_size(with_added_tokens=False), len(backend.get_added_tokens_decoder())


@lru_cache(maxsize=8)
def _clean_tokenizer(backend, base_vocab_size, added_len):
    """Snapshot without caller batch settings, retaining normal control
    tokens."""
    clean = copy.deepcopy(backend)
    clean.no_padding()
    clean.no_truncation()
    return clean


@lru_cache(maxsize=8)
def _content_tokenizer(backend, base_vocab_size, added_len):
    """A separate snapshot that treats added tokens as ordinary content."""
    content = copy.deepcopy(backend)
    content.add_special_tokens(list(backend.get_added_tokens_decoder().values()))
    assert all(token.special for token in content.get_added_tokens_decoder().values()), (
        "The content tokenizer must mark every added token as special before encoding literals."
    )
    content.encode_special_tokens = True
    content.no_padding()
    content.no_truncation()
    return content


def encode_literal_text(tokenizer, text: str) -> list[int]:
    """Encode ``text`` strictly as literal content without matching
    added/special control tokens."""
    if not text:
        return []
    raw_backend = getattr(tokenizer, "backend_tokenizer", None)
    if raw_backend is None:
        raise ValueError("Special-token literals require a fast tokenizer with a tokenizers backend.")
    backend = _content_tokenizer(*_backend_version(raw_backend))
    return list(backend.encode(text, add_special_tokens=False).ids)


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
        clean = _clean_tokenizer(*_backend_version(raw_backend))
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
    if raw_backend is None:
        raise ValueError("Special-token literals require a fast tokenizer with a tokenizers backend.")
    backend = _content_tokenizer(*_backend_version(raw_backend))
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
