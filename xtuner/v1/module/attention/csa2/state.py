# Copyright (c) OpenMMLab. All rights reserved.
"""Cross-layer state of the DeepSeek-V4.1 CSA² attention.

The state is registered as a ``torch`` pytree node (see the end of this file). XTuner wraps its
decoder layers in reentrant activation checkpointing through a pytree bridge: only tensors that
the bridge can reach are handed back their autograd connection. A plain dataclass is an opaque
leaf, so the main KV hidden inside it would lose its gradient under checkpointing and the later
layers' gradients would never reach the compressor of the Full layer that produced it.
"""

import dataclasses
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from torch.utils import _pytree


if TYPE_CHECKING:
    from .sequence import ShardAlignedRow


@dataclass(frozen=True)
class CSA2State:
    """Main KV, indexer keys and selection shared by the layers of one forward.

    Full-mode layers publish a main KV and index keys; Reindex layers replace the selection;
    Reuse layers consume both unchanged. Every layer returns a new state and never mutates the one
    it received, so a consumer's checkpoint recompute sees the same inputs again. Tensor fields
    keep their autograd history: gradients of a Reuse layer reach the compressor of the Full layer
    that produced the main KV.

    Args:
        token_valid (torch.Tensor | None): Bool tensor of shape ``[batch, sequence]`` marking
            real tokens.
        seq_ids (torch.Tensor | None): Document IDs of shape ``[batch, sequence]``, zero for
            padding. ``None`` only before the first layer numbers the documents of the row.
        image_mask (torch.Tensor | None): Bool tensor of shape ``[batch, sequence]``, ``True`` at
            every token of an image span. The router reads its image-token bias there, and Engram
            keeps off these tokens.
        compressed_kv (torch.Tensor | None): Main KV of shape ``[batch, main_width, head_dim]``.
        index_keys (torch.Tensor | None): Indexer keys of shape
            ``[batch, main_width, index_head_dim]``.
        compressed_valid (torch.Tensor | None): Bool tensor of shape ``[batch, main_width]``
            marking complete compression groups.
        compression_ratio (int): Tokens per main-KV position; zero before the first Full layer.
        topk_indices (torch.Tensor | None): Selected main-KV positions of shape
            ``[batch, sequence, index_topk]`` with ``-1`` for absent slots.
        candidates (torch.Tensor | None): Candidate-block mask of shape
            ``[batch, sequence, blocks]`` of the hierarchical indexer.
        doc_offsets (tuple[int, ...] | None): Cumulative starts of the documents of the packed
            row, padding excluded.
        engram_hash_ids (torch.Tensor | None): Logical Engram table rows of shape ``[batch,
            sequence, engram_layers, hash_heads]``, hashed once per forward.
        row_token_valid (torch.Tensor | None): Under sequence parallelism, the validity of the
            tokens of the whole aligned row, of shape ``[batch, row_length]``; the other token
            fields then cover only this rank's stretch of the row.
        row_seq_ids (torch.Tensor | None): Under sequence parallelism, the document IDs of the
            whole aligned row, of shape ``[batch, row_length]``.
        query_start (int): Position of this rank's first token on the aligned row.
        shard (ShardAlignedRow | None): Under sequence parallelism, the rank's stretch of the
            aligned row, with the maps that gather the ranks' stretches.
        position_ids (torch.Tensor | None): Document-local positions of the queries in this
            layer's stretch (or aligned row). Falls back to ``seq_ctx.position_ids`` when None.
    """

    token_valid: torch.Tensor | None = None
    seq_ids: torch.Tensor | None = None
    image_mask: torch.Tensor | None = None
    compressed_kv: torch.Tensor | None = None
    index_keys: torch.Tensor | None = None
    compressed_valid: torch.Tensor | None = None
    compression_ratio: int = 0
    topk_indices: torch.Tensor | None = None
    candidates: torch.Tensor | None = None
    doc_offsets: tuple[int, ...] | None = None
    engram_hash_ids: torch.Tensor | None = None
    row_token_valid: torch.Tensor | None = None
    row_seq_ids: torch.Tensor | None = None
    query_start: int = 0
    shard: "ShardAlignedRow | None" = None
    position_ids: torch.Tensor | None = None
    window_cos: torch.Tensor | None = None
    window_sin: torch.Tensor | None = None
    row_cos: torch.Tensor | None = None
    row_sin: torch.Tensor | None = None
    doc_real_spans: tuple[tuple[int, int], ...] | None = None
    valid_query_rows: torch.Tensor | None = None
    has_invalid_query: bool | None = None
    all_invalid_query: bool = False
    window_slots: torch.Tensor | None = None
    window_compacted_topk_idxs: torch.Tensor | None = None
    window_topk_length: torch.Tensor | None = None
    slots: torch.Tensor | None = None
    compacted_topk_idxs: torch.Tensor | None = None
    topk_length: torch.Tensor | None = None


def _flatten_state(state: CSA2State) -> tuple[list[Any], list[str]]:
    """List the state's fields and the names needed to rebuild it."""
    names = [field.name for field in dataclasses.fields(CSA2State)]
    return [getattr(state, name) for name in names], names


def _unflatten_state(values: Iterable[Any], context: list[str]) -> CSA2State:
    return CSA2State(**dict(zip(context, values)))


_pytree.register_pytree_node(CSA2State, _flatten_state, _unflatten_state)
