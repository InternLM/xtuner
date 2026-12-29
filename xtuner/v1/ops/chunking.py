# Copyright (c) OpenMMLab. All rights reserved.
"""Chunk sizes for the float32 expert path, overridable from the
environment."""

import os


_CHUNK_DISABLE = ("", "0", "none", "null")


def resolve_chunk_size(env_name: str, default: int) -> int | None:
    """Resolve a chunk size from ``env_name``, falling back to ``default``.

    ``0``/``none``/``null`` (or an empty value) disable chunking and return ``None`` so the
    caller keeps its whole-tensor expression. Any other value must be a positive integer.
    """
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _CHUNK_DISABLE:
        return None
    try:
        chunk_size = int(value)
    except ValueError as exc:
        raise ValueError(f"{env_name} must be a positive integer or 0/none") from exc
    if chunk_size <= 0:
        raise ValueError(f"{env_name} must be a positive integer or 0/none")
    return chunk_size
