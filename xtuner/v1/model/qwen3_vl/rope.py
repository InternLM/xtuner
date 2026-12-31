"""Qwen3-VL text rotary embedding specialization over Rank-4 ``InterleavedMRoPEEmbedding``."""

from xtuner.v1.module.rope import InterleavedMRoPEEmbedding


class Qwen3VLTextRotaryEmbedding(InterleavedMRoPEEmbedding):
    """Qwen3-VL interleaved 3D mRoPE text rotary embedding."""


__all__ = ["Qwen3VLTextRotaryEmbedding"]
