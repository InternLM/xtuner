# Copyright (c) OpenMMLab. All rights reserved.
"""KPool indexer top-k selection for GLM-5.3-Flash's NoPE DSA (design doc
F5.a).

GLM-5.3-Flash's indexer scores *pools* of ``index_kpool`` (4) consecutive tokens instead of
individual tokens, then expands the selected pools back into raw token ids and appends the
current (still-incomplete) trailing pool as a "tail". The production path below has three
segments:

  A. :func:`build_pools`    -- ``O(S * Di)`` pool construction, pure PyTorch.
  B. the per-query top-k over pools -- reuses
     :func:`xtuner.v1.ops.sparse_mla.tilelang._tilelang_dsa_topk_indices_from_ranges`
     unmodified: that kernel's key-sequence length is fully dynamic (``T.dynamic("seq_len_kv")``
     in ``tl_indexer_fwd_impl``), so passing pool keys in place of token keys and pool-space
     causal ranges in place of token-space ones needs no kernel change (design doc 3.5.2/F5.a).
  C. :func:`expand_pools_and_tail` -- one gather to expand pool ids back to token ids, plus the
     tail append.

Ground truth is HF's ``transformers.models.glm5_next.modeling_glm5_next.Glm5NextTextIndexer``
(``get_pooled_states`` / ``get_visible_tokens`` / ``append_visible_tail``). The one deliberate
difference: HF assumes a single left-padded ``[B, S]`` batch and starts pooling at each row's
first real token; XTuner runs bsz=1 packed multi-document sequences, so pool numbering (and the
causal/tail windows) restarts at *every* document boundary from ``seq_ctx.cu_seq_lens_q``,
not just once per batch row. This keeps pools from straddling documents.

Coordinate system under sequence parallelism: ``SequenceContext.split`` leaves
``cu_seq_lens_q`` **global** and records the local shard's offset in ``shard_start``, so every
token id in this module is global. Concretely that splits the work in two:

- **pool side is whole-sequence** -- ``k``/``gate_scores`` are gathered across the SP mesh
  *before* :func:`build_pools`, because a pool can straddle the shard seam (documents start at
  arbitrary offsets) and no rank can build such a pool alone;
- **query side stays sharded** -- :func:`pool_causal_ranges` and :func:`_visible_tail_tokens`
  map the local queries onto that global grid by adding ``shard_start``, exactly like
  :meth:`SequenceContext.packed_causal_query_ranges`.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.ops.comm import gather_for_sequence_parallel

from .sequence_parallel_indexer import get_indexer_sp_partition, redistribute_indexer_queries
from .tilelang import tilelang_indexer_topk_from_ranges


_TREE_KPOOL_CACHE_ATTR = "_tree_kpool_device_cache"
# Bound on concatenated pool-key rows per batched selector call (~16 MiB at d=128 BF16).
_MAX_CHUNK_POOLS = 65536


@dataclass
class _TreeKPoolDeviceTables:
    """Per-(TreeKPoolMeta, device) lookup tables cached across
    layers/forwards."""

    device: torch.device
    flat_path_pool_ids: Tensor
    path_offsets: tuple[int, ...]
    pool_index_i64: Tensor
    tail_tokens_i32: Tensor


def _tree_kpool_device_tables(km, device) -> _TreeKPoolDeviceTables:
    target = torch.device(device)
    cache: dict[torch.device, _TreeKPoolDeviceTables] | None = getattr(km, _TREE_KPOOL_CACHE_ATTR, None)
    if cache is not None:
        cached = cache.get(target)
        if cached is not None:
            return cached
    offsets = [0]
    parts: list[Tensor] = []
    for ids in km.seg_path_pool_ids:
        if ids.numel():
            part = ids.to(device=target, dtype=torch.long)
            parts.append(part)
            offsets.append(offsets[-1] + int(part.numel()))
        else:
            offsets.append(offsets[-1])
    flat_path_pool_ids = torch.cat(parts) if parts else torch.empty((0,), dtype=torch.long, device=target)
    tables = _TreeKPoolDeviceTables(
        device=target,
        flat_path_pool_ids=flat_path_pool_ids,
        path_offsets=tuple(offsets),
        pool_index_i64=km.pool_index.to(device=target, dtype=torch.long),
        tail_tokens_i32=km.tail_tokens.to(device=target, dtype=torch.int32),
    )
    if cache is None:
        cache = {}
        setattr(km, _TREE_KPOOL_CACHE_ATTR, cache)
    cache[target] = tables
    return tables


def kpool_output_width(index_topk: int, index_kpool: int, alignment: int) -> int:
    """Output buffer width: semantic width ``index_topk + index_kpool - 1``, padded up to the
    selected SparseMLA forward's alignment requirement (design doc: FlashMLA -> 512 -> 2560;
    TileLang -> block_I=64 -> 2112). Padding slots are filled with ``-1``.

    The FlashMLA path therefore carries 509 dead slots per query -- ~20% of a
    ``[S, 1, 2560]`` int32 buffer, 168 MB at pack=16384, plus the invalid-slot branches the
    kernel takes on them. Worth revisiting if a 64-aligned FlashMLA path appears.
    """
    width = index_topk + index_kpool - 1
    return -(-width // alignment) * alignment  # ceil_div(width, alignment) * alignment


def gather_kpool_features(k: Tensor, gate_scores: Tensor, seq_ctx: SequenceContext) -> tuple[Tensor, Tensor]:
    """Gather whole-sequence features before pooling; queries retain local
    ownership."""
    mesh = seq_ctx.sequence_parallel_mesh
    return (
        gather_for_sequence_parallel(k.squeeze(0), dim=0, sp_mesh=mesh),
        gather_for_sequence_parallel(gate_scores.squeeze(0), dim=0, sp_mesh=mesh),
    )


def _doc_pool_layout(cu_seq_lens_q: Tensor, index_kpool: int) -> tuple[Tensor, Tensor]:
    """Per-document pool bookkeeping shared by :func:`build_pools` and
    :func:`pool_causal_ranges`/:func:`_visible_tail_tokens`.

    Returns:
        tuple[Tensor, Tensor]: ``(num_pools_per_doc, doc_pool_start)``, both ``[D]`` int64,
        where ``doc_pool_start`` is the exclusive cumulative sum (first global pool id of
        each document).
    """
    cu = cu_seq_lens_q.to(torch.int64)
    doc_lens = cu[1:] - cu[:-1]
    num_pools_per_doc = (doc_lens + index_kpool - 1) // index_kpool
    doc_pool_start = torch.cumsum(num_pools_per_doc, dim=0) - num_pools_per_doc
    return num_pools_per_doc, doc_pool_start


def _token_doc_layout(cu_seq_lens_q: Tensor, start: int, count: int, device) -> tuple[Tensor, Tensor, Tensor]:
    """Per-token document assignment for ``count`` tokens starting at
    **global** position ``start``.

    ``start`` is the only coordinate-system conversion point in this module: under sequence
    parallelism ``SequenceContext.split`` keeps ``cu_seq_lens_q`` global and records the local
    shard's offset in ``shard_start``, so query-side callers must pass that offset here exactly
    like :meth:`SequenceContext.packed_causal_query_ranges` does. Pool-side callers pass ``0``
    because pools are built over the whole (gathered) sequence.

    Returns:
        tuple[Tensor, Tensor, Tensor]: ``(token_ids, doc_of_token, local_pos)``, all ``[count]``
        int64, with ``token_ids`` in global coordinates.
    """
    cu = cu_seq_lens_q.to(device=device, dtype=torch.int64)
    token_ids = torch.arange(count, device=device, dtype=torch.int64) + start
    doc_of_token = torch.searchsorted(cu, token_ids, right=True) - 1
    local_pos = token_ids - cu[doc_of_token]
    return token_ids, doc_of_token, local_pos


def _tree_kpool_tables(seq_ctx: SequenceContext, index_kpool: int):
    """Return ``(tree_meta, kpool_meta)`` after validating tree KPool
    configuration."""
    tree_meta = seq_ctx.tree_meta
    if tree_meta is None:
        raise ValueError("Expected SequenceContext.tree_meta for tree KPool")
    km = tree_meta.kpool_meta
    if km is None:
        raise ValueError("SequenceContext.tree_meta is missing kpool_meta")
    if km.index_kpool != index_kpool:
        raise ValueError(f"tree kpool_meta was built for index_kpool={km.index_kpool}, caller requested {index_kpool}")
    return tree_meta, km


@torch.no_grad()
def build_pool_index(seq_ctx: SequenceContext, seq_len: int, index_kpool: int, device) -> Tensor:
    """Assign every token to a pool, restarting pool numbering at each document
    boundary.

    Returns:
        Tensor: ``pool_index``, shape ``[P_max, index_kpool]`` int64. ``pool_index[p, slot]`` is
            the global token id at that slot, or ``-1`` if its document ended. Any unused
            trailing pools are all ``-1`` and never enter a causal selection range.
    """
    if seq_ctx.tree_meta is not None:
        tree_meta, km = _tree_kpool_tables(seq_ctx, index_kpool)
        if seq_len != tree_meta.num_tokens:
            raise ValueError(f"tree KPool expects seq_len={tree_meta.num_tokens}, got {seq_len}")
        return km.pool_index.to(device=device, dtype=torch.int64)
    cu = seq_ctx.cu_seq_lens_q.to(device=device)
    _, doc_pool_start = _doc_pool_layout(cu, index_kpool)
    # start=0: pools always cover the whole sequence, never a shard (see build_pools).
    token_ids, doc_of_token, local_pos = _token_doc_layout(cu, 0, seq_len, device)

    pool_id = doc_pool_start[doc_of_token] + local_pos // index_kpool
    slot = local_pos % index_kpool

    # sum(ceil(doc_len/k)) <= ceil(seq_len/k) + num_docs - 1. Computing the
    # exact count with .item() synchronizes GPU to host, and its data-dependent
    # pool dimension makes torch.compile recompile when the count changes.
    # Allocate this shape-only bound; causal ranges skip unused trailing rows.
    max_pools = (seq_len + index_kpool - 1) // index_kpool + cu.shape[0] - 2
    pool_index = torch.full((max_pools, index_kpool), -1, device=device, dtype=torch.int64)
    pool_index[pool_id, slot] = token_ids
    return pool_index


@torch.no_grad()
def build_pools(
    k: Tensor,
    gate_scores: Tensor,
    kpool_ape: Tensor,
    seq_ctx: SequenceContext,
    *,
    index_kpool: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Build per-pool keys by a softmax(gate + positional-ape)-weighted average
    over each pool's (up to ``index_kpool``) tokens.

    Pool construction is a **whole-sequence** operation, so ``k``/``gate_scores`` must already
    span every token of the packed sequence. Under sequence parallelism that means the caller
    gathers them first: pools restart at document boundaries and documents start at arbitrary
    offsets, so a pool can straddle the shard seam and no rank can build it alone. (Requiring
    ``shard_size % index_kpool == 0`` would *not* help -- e.g. document lengths ``[5, 11]`` with
    ``sp_size=2`` still puts pool ``[5,6,7,8]`` across the seam.)

    Args:
        k (Tensor): Indexer key features for the whole sequence, shape ``[S, index_head_dim]``.
        gate_scores (Tensor): ``index_kpool_compress_gate(hidden_states)``, whole sequence,
            shape ``[S, index_head_dim]``.
        kpool_ape (Tensor): Per-slot positional bias, shape ``[index_kpool, index_head_dim]``.
        seq_ctx (SequenceContext): Packed-sequence metadata (document boundaries).
        index_kpool (int): Pool size.

    Returns:
        tuple[Tensor, Tensor, Tensor]:
            - ``pool_key`` ``[P_max, index_head_dim]``, same dtype as ``k``.
            - ``pool_index`` ``[P_max, index_kpool]`` int32 (global token ids, ``-1`` if invalid).
            - ``pool_complete`` ``[P_max]`` bool (all ``index_kpool`` slots valid).
    """
    seq_len, device = k.shape[0], k.device
    # Reading `cu_seq_lens_q[-1]` is a host sync, and under `torch.compile` it is also a graph
    # break in every DSA layer. What it guards against -- a caller that forgot to gather across
    # the SP mesh -- is a programming error, not a data condition, so eager (which every test and
    # the first training step exercise) is where it is worth paying for.
    if not torch.compiler.is_compiling():
        global_len = (
            seq_ctx._raw_input_ids.shape[1]
            if seq_ctx._raw_input_ids is not None
            else int(seq_ctx.cu_seq_lens_q[-1].item())
        )
        if seq_len != global_len:
            raise RuntimeError(
                f"build_pools needs key features for the whole sequence ({global_len} tokens) but "
                f"got {seq_len}; gather them across the sequence-parallel mesh before calling."
            )
    pool_index = build_pool_index(seq_ctx, seq_len, index_kpool, device)

    valid = pool_index >= 0
    safe = pool_index.clamp(min=0)
    grouped_k = k[safe]
    grouped_gate = gate_scores[safe]

    logits = grouped_gate.float() + kpool_ape.float().unsqueeze(0)
    logits = logits.masked_fill(~valid.unsqueeze(-1), float("-inf"))
    # Trailing padding pools have only -inf logits; map their NaN softmax to zero keys.
    probs = torch.nan_to_num(logits.softmax(dim=1)).to(grouped_k.dtype)
    pool_key = (probs * grouped_k).sum(dim=1)
    pool_complete = valid.all(dim=-1)

    return pool_key, pool_index.to(torch.int32), pool_complete


def pool_causal_ranges(
    seq_ctx: SequenceContext,
    pool_index: Tensor,
    query_len: int,
    device,
) -> tuple[Tensor, Tensor]:
    """Per-query causal visibility window in **pool-index space**.

    A pool is selectable by a query iff it is complete and its (necessarily last, since pools
    are built in token order within a document) token is causally visible. Because pools are
    assigned sequentially per document with no gaps, the set of visible+complete pools for a
    query is always a prefix of that document's pool range -- i.e. a contiguous
    ``[doc_pool_start, doc_pool_start + num_complete_visible)`` interval, with
    ``num_complete_visible = (local_pos + 1) // index_kpool``. Completeness is therefore implied
    by the range itself and needs no separate mask.

    Args:
        seq_ctx (SequenceContext): Packed-sequence metadata; ``shard_start`` locates this rank's
            queries inside the global sequence.
        pool_index (Tensor): From :func:`build_pools`, shape ``[P_max, index_kpool]``, covering the
            **whole** sequence with any unused pools at the end.
        query_len (int): Number of local queries on this rank.
        device: Device to build the range tensors on.

    Returns:
        tuple[Tensor, Tensor]: ``(starts, ends)``, each ``[query_len]`` int32, half-open
        ``[start, end)`` ranges in global pool-index space -- the same contract
        :meth:`SequenceContext.packed_causal_query_ranges` uses in token space.
    """
    index_kpool = pool_index.shape[1]
    cu = seq_ctx.cu_seq_lens_q.to(device=device)
    _, doc_pool_start = _doc_pool_layout(cu, index_kpool)
    _, doc_of_query, local_pos = _token_doc_layout(cu, seq_ctx.shard_start, query_len, device)

    starts = doc_pool_start[doc_of_query]
    ends = starts + (local_pos + 1) // index_kpool
    return starts.to(torch.int32), ends.to(torch.int32)


def _visible_tail_tokens(seq_ctx: SequenceContext, query_len: int, index_kpool: int, device) -> Tensor:
    """The <= ``index_kpool - 1`` most recent tokens in the query's document that haven't yet
    formed a complete pool, most-recent-last, ``-1``-padded. Shape ``[query_len, index_kpool - 1]``
    int32. Mirrors HF's ``Glm5NextTextIndexer.append_visible_tail``."""
    max_tail_width = index_kpool - 1
    if max_tail_width == 0:
        return torch.empty((query_len, 0), device=device, dtype=torch.int32)

    cu = seq_ctx.cu_seq_lens_q.to(device=device)
    token_ids, _, local_pos = _token_doc_layout(cu, seq_ctx.shard_start, query_len, device)
    tail_count = (local_pos + 1) % index_kpool

    tail_offsets = torch.arange(max_tail_width, device=device, dtype=torch.int64)
    tail_start = token_ids - tail_count + 1
    tail_ids = tail_start.unsqueeze(-1) + tail_offsets.unsqueeze(0)
    tail_valid = tail_offsets.unsqueeze(0) < tail_count.unsqueeze(-1)
    return tail_ids.masked_fill(~tail_valid, -1).to(torch.int32)


@torch.compile
@torch.no_grad()
def expand_pools_and_tail(
    selected_pool_ids: Tensor,
    pool_index: Tensor,
    seq_ctx: SequenceContext,
    *,
    index_topk: int,
    index_kpool: int,
    always_select_tail: bool,
    alignment: int,
) -> Tensor:
    """Expand selected pool ids back into raw token ids and append the visible
    tail.

    Args:
        selected_pool_ids (Tensor): Top-k pool ids from the indexer kernel, shape
            ``[S, 1, index_topk // index_kpool]``, ``-1`` for unfilled slots.
        pool_index (Tensor): From :func:`build_pools`, shape ``[P_max, index_kpool]``.
        seq_ctx (SequenceContext): Packed-sequence metadata.
        index_topk (int): Semantic token budget (e.g. 2048).
        index_kpool (int): Pool size.
        always_select_tail (bool): Whether to append the incomplete trailing pool.
        alignment (int): Output width alignment, from the chosen SparseMLA backend.

    Returns:
        Tensor: ``[S, 1, kpool_output_width(...)]`` int32 token ids, ``-1``-padded.
    """
    seq_len, device = selected_pool_ids.shape[0], selected_pool_ids.device
    width = kpool_output_width(index_topk, index_kpool, alignment)
    out = selected_pool_ids.new_full((seq_len, width), -1, dtype=torch.int32)

    # Top-k order is not semantic, but changes the sparse attention reduction order.
    # Canonicalize pools before expansion so identical selections agree across SP sizes.
    selected = selected_pool_ids.squeeze(1).sort(dim=-1).values.to(torch.int64)
    valid_sel = selected >= 0
    safe_sel = selected.clamp(min=0)
    expanded = pool_index[safe_sel].masked_fill(~valid_sel.unsqueeze(-1), -1)  # [S, select_k, kpool]
    expanded = expanded.reshape(seq_len, -1)  # [S, index_topk] (select_k * kpool == index_topk)
    out[:, : expanded.shape[-1]] = expanded

    if always_select_tail:
        tail = _visible_tail_tokens(seq_ctx, seq_len, index_kpool, device)
        out[:, index_topk : index_topk + index_kpool - 1] = tail

    return out.unsqueeze(1)


def _expand_tree_pools_and_tail(
    selected_pool_ids: Tensor,
    tree_meta,
    seq_ctx: SequenceContext,
    *,
    index_topk: int,
    index_kpool: int,
    always_select_tail: bool,
    alignment: int,
) -> Tensor:
    """Tree counterpart of :func:`expand_pools_and_tail` using precomputed
    KPool tables."""
    if tree_meta.kpool_meta is None:
        raise ValueError("tree_meta is missing kpool_meta")
    seq_len, device = selected_pool_ids.shape[0], selected_pool_ids.device
    width = kpool_output_width(index_topk, index_kpool, alignment)
    out = selected_pool_ids.new_full((seq_len, width), -1, dtype=torch.int32)
    if seq_len == 0:
        return out.unsqueeze(1)
    selected = selected_pool_ids.squeeze(1).sort(dim=-1).values.to(torch.int64)
    valid_sel = selected >= 0
    safe_sel = selected.clamp(min=0)
    tables = _tree_kpool_device_tables(tree_meta.kpool_meta, device)
    pool_index = tables.pool_index_i64
    if pool_index.shape[0] == 0:
        expanded = torch.full((seq_len, selected.shape[1], index_kpool), -1, dtype=torch.int32, device=device)
    else:
        expanded = pool_index[safe_sel].masked_fill(~valid_sel.unsqueeze(-1), -1)
    expanded = expanded.reshape(seq_len, -1).to(torch.int32)
    out[:, : expanded.shape[-1]] = expanded
    if always_select_tail:
        tail_table = tables.tail_tokens_i32
        start = int(seq_ctx.shard_start)
        if start < 0 or start + seq_len > tail_table.shape[0]:
            raise ValueError(
                f"Tree KPool tail slice [{start}, {start + seq_len}) exceeds tree length {tail_table.shape[0]}"
            )
        out[:, index_topk : index_topk + index_kpool - 1] = tail_table[start : start + seq_len]
    return out.unsqueeze(1)


@torch._dynamo.disable
@torch.no_grad()
def _tree_kpool_topk_indices(
    q: Tensor,
    k: Tensor,
    gate_scores: Tensor,
    weights: Tensor,
    kpool_ape: Tensor,
    seq_ctx: SequenceContext,
    *,
    index_head_dim: int,
    index_topk: int,
    index_kpool: int,
    always_select_tail: bool,
    alignment: int,
    query_chunk_size: int | None,
    selector: Literal["torch", "deep_select"],
    build_pools_fn: Callable[..., tuple[Tensor, Tensor, Tensor]],
) -> Tensor:
    """Per-Segment Path-Compact KPool selection over tree-packed queries."""
    tree_meta, km = _tree_kpool_tables(seq_ctx, index_kpool)
    k, gate_scores = gather_kpool_features(k, gate_scores, seq_ctx)
    pool_key, pool_index, _ = build_pools_fn(k, gate_scores, kpool_ape, seq_ctx, index_kpool=index_kpool)
    if pool_key.shape[0] != km.pool_index.shape[0] or pool_index.shape != km.pool_index.shape:
        raise ValueError(
            f"Tree KPool pool builder returned {tuple(pool_key.shape)} / {tuple(pool_index.shape)}, "
            f"expected {km.pool_index.shape[0]} pools matching tree kpool_meta"
        )

    q_local = q.squeeze(0).contiguous()
    local_len = q_local.shape[0]
    index_n_heads = q_local.shape[1]
    scaled_weights = (weights.squeeze(0) * (index_n_heads**-0.5) * (index_head_dim**-0.5)).contiguous()
    select_k = index_topk // index_kpool
    device = q_local.device
    shard_start = int(seq_ctx.shard_start)
    shard_end = shard_start + local_len
    if shard_end > tree_meta.num_tokens:
        raise ValueError(
            f"Tree KPool query shard [{shard_start}, {shard_end}) exceeds tree length {tree_meta.num_tokens}"
        )
    selected_global = torch.full((local_len, select_k), -1, dtype=torch.int32, device=device)

    tables = _tree_kpool_device_tables(km, device)
    flat_path_ids = tables.flat_path_pool_ids
    path_offsets = tables.path_offsets
    entries: list[tuple[int, int, int, int, int]] = []
    for seg_id in range(tree_meta.num_segments):
        seg_start = km.seg_tok_start[seg_id]
        seg_end = km.seg_tok_end[seg_id]
        if seg_end <= shard_start or seg_start >= shard_end:
            continue
        local_lo = max(seg_start, shard_start) - shard_start
        local_hi = min(seg_end, shard_end) - shard_start
        if local_hi <= local_lo:
            continue
        flat_lo, flat_hi = path_offsets[seg_id], path_offsets[seg_id + 1]
        if flat_hi <= flat_lo:
            continue
        entries.append((local_lo, local_hi, seg_id, flat_lo, flat_hi))

    chunks: list[list[tuple[int, int, int, int, int]]] = []
    current_chunk: list[tuple[int, int, int, int, int]] = []
    current_pools = 0
    for entry in entries:
        rows = entry[4] - entry[3]
        if current_chunk and current_pools + rows > _MAX_CHUNK_POOLS:
            chunks.append(current_chunk)
            current_chunk = []
            current_pools = 0
        current_chunk.append(entry)
        current_pools += rows
    if current_chunk:
        chunks.append(current_chunk)

    for chunk in chunks:
        chunk_q_lo = chunk[0][0]
        chunk_q_hi = chunk[0][1]
        q_contiguous = True
        for local_lo, local_hi, *_ in chunk[1:]:
            if local_lo != chunk_q_hi:
                q_contiguous = False
                break
            chunk_q_hi = local_hi
        if q_contiguous:
            q_chunk = q_local[chunk_q_lo:chunk_q_hi]
            w_chunk = scaled_weights[chunk_q_lo:chunk_q_hi]
            query_global = torch.arange(
                shard_start + chunk_q_lo, shard_start + chunk_q_hi, device=device, dtype=torch.int64
            )
        else:
            q_chunk = torch.cat([q_local[lo:hi] for lo, hi, *_ in chunk], dim=0)
            w_chunk = torch.cat([scaled_weights[lo:hi] for lo, hi, *_ in chunk], dim=0)
            query_global = torch.cat(
                [
                    torch.arange(shard_start + lo, shard_start + hi, device=device, dtype=torch.int64)
                    for lo, hi, *_ in chunk
                ],
                dim=0,
            )
        counts = torch.tensor([hi - lo for lo, hi, *_ in chunk], device=device, dtype=torch.long)
        seg_starts = torch.tensor([km.seg_tok_start[entry[2]] for entry in chunk], device=device, dtype=torch.long)
        start_depths = torch.tensor([km.seg_start_depth[entry[2]] for entry in chunk], device=device, dtype=torch.long)
        anc_nums = torch.tensor([km.seg_anc_pool_num[entry[2]] for entry in chunk], device=device, dtype=torch.long)
        chunk_flat_lo = chunk[0][3]
        chunk_flat_hi = chunk[-1][4]
        bases = torch.tensor([entry[3] - chunk_flat_lo for entry in chunk], device=device, dtype=torch.long)
        q_seg_start = torch.repeat_interleave(seg_starts, counts, output_size=q_chunk.shape[0])
        q_start_depth = torch.repeat_interleave(start_depths, counts, output_size=q_chunk.shape[0])
        q_anc_num = torch.repeat_interleave(anc_nums, counts, output_size=q_chunk.shape[0])
        q_base = torch.repeat_interleave(bases, counts, output_size=q_chunk.shape[0])
        local_pos = query_global - q_seg_start
        own_complete = (q_start_depth + local_pos + 1) // index_kpool - (q_start_depth // index_kpool)
        starts = q_base.to(torch.int32)
        ends = (q_base + q_anc_num + own_complete).to(torch.int32)
        chunk_global_ids = flat_path_ids[chunk_flat_lo:chunk_flat_hi]
        k_chunk = pool_key.index_select(0, chunk_global_ids).contiguous()
        if selector == "deep_select":
            padding = -k_chunk.shape[0] % 256
            if padding:
                k_chunk = F.pad(k_chunk, (0, 0, 0, padding))
        local_ids = tilelang_indexer_topk_from_ranges(
            q_chunk.contiguous(),
            k_chunk,
            w_chunk.contiguous(),
            starts,
            ends,
            select_k,
            query_chunk_size=query_chunk_size,
            selector=selector,
        ).squeeze(1)
        valid = (local_ids >= starts.unsqueeze(1)) & (local_ids < ends.unsqueeze(1))
        safe_local = local_ids.clamp(min=0, max=max(chunk_global_ids.numel() - 1, 0)).to(torch.long)
        global_ids = chunk_global_ids[safe_local].to(torch.int32)
        global_ids = torch.where(valid, global_ids, torch.full_like(global_ids, -1))
        width = global_ids.shape[1]
        if width < select_k:
            global_ids = torch.cat(
                [global_ids, torch.full((q_chunk.shape[0], select_k - width), -1, dtype=torch.int32, device=device)],
                dim=1,
            )
        global_ids = global_ids[:, :select_k]
        if q_contiguous:
            selected_global[chunk_q_lo:chunk_q_hi] = global_ids
        else:
            row = 0
            for local_lo, local_hi, *_ in chunk:
                n_queries = local_hi - local_lo
                selected_global[local_lo:local_hi] = global_ids[row : row + n_queries]
                row += n_queries

    selected_pool_ids = selected_global.unsqueeze(1)
    return _expand_tree_pools_and_tail(
        selected_pool_ids,
        tree_meta,
        seq_ctx,
        index_topk=index_topk,
        index_kpool=index_kpool,
        always_select_tail=always_select_tail,
        alignment=alignment,
    )


@torch.no_grad()
def kpool_topk_indices(
    q: Tensor,
    k: Tensor,
    gate_scores: Tensor,
    weights: Tensor,
    kpool_ape: Tensor,
    seq_ctx: SequenceContext,
    *,
    index_head_dim: int,
    index_topk: int,
    index_kpool: int = 4,
    always_select_tail: bool = True,
    alignment: int = 512,
    query_chunk_size: int | None = None,
    scorer: Literal["original", "cooperative"] = "original",
    selector: Literal["torch", "deep_select"] = "torch",
    balance_sp: bool = False,
    sp_full_pool_work_ratio: float = 0.5,
    build_pools_fn: Callable[..., tuple[Tensor, Tensor, Tensor]] = build_pools,
) -> Tensor:
    """Build pools (A), score/select pools (B), expand to token ids + tail (C).

    ``scorer="original"`` uses TileLang scoring with the selected TopK kernel;
    ``"cooperative"`` uses its fused scoring and selection path.

    Args:
        q (Tensor): Index query, shape ``[1, S, index_n_heads, index_head_dim]``, bf16.
        k (Tensor): Index key, shape ``[1, S, index_head_dim]``, bf16.
        gate_scores (Tensor): ``index_kpool_compress_gate(hidden_states)``, shape
            ``[1, S, index_head_dim]``.
        weights (Tensor): ``weights_proj(hidden_states)``, shape ``[1, S, index_n_heads]``,
            **unscaled** raw projection output (this function applies the
            ``index_n_heads**-0.5 * index_head_dim**-0.5`` scaling).
        kpool_ape (Tensor): ``index_kpool_compress_ape``, shape ``[index_kpool, index_head_dim]``.
        seq_ctx (SequenceContext): Packed-sequence and SP metadata.
        index_head_dim (int): Indexer head dimension (scaling only; kernel infers dims from q/k).
        index_topk (int): Semantic token budget (e.g. 2048); must be divisible by ``index_kpool``.
        always_select_tail (bool): Whether to append the incomplete trailing pool.
        alignment (int): Output width alignment (FlashMLA: 512; TileLang: 64).
        selector (Literal["torch", "deep_select"]): TopK kernel for original TileLang scoring.
        balance_sp (bool): Redistribute query scoring work with neighbor P2P, then
            restore attention ownership before token expansion and tail selection.
        sp_full_pool_work_ratio (float): Fixed per-query selection/launch estimate
            relative to the full pool width. Must be finite and nonnegative.
        build_pools_fn (Callable): Pool builder resolved by the backend. The native
            default is pure PyTorch; the explicit LMDeploy BF16 adapter supplies
            serving compression while retaining this scoring/selection pipeline.

    Returns:
        Tensor: ``[S, 1, kpool_output_width(index_topk, index_kpool, alignment)]`` int32.
    """
    assert index_topk % index_kpool == 0
    if scorer == "cooperative" and selector != "torch":
        raise ValueError("selector is only supported with the original KPool scorer")
    if not math.isfinite(sp_full_pool_work_ratio) or sp_full_pool_work_ratio < 0:
        raise ValueError("sp_full_pool_work_ratio must be finite and nonnegative")
    tree_meta = seq_ctx.tree_meta
    if tree_meta is not None:
        if build_pools_fn is not build_pools:
            from .lmdeploy_kpool import build_pools_lmdeploy_bf16

            if build_pools_fn is not build_pools_lmdeploy_bf16:
                raise NotImplementedError(
                    "Tree-Packing KPool only supports native build_pools and build_pools_lmdeploy_bf16"
                )
        if balance_sp:
            raise NotImplementedError("Tree-Packing KPool does not support balance_sp=True")
        if scorer != "original":
            raise NotImplementedError("Tree-Packing KPool supports only scorer='original'")
        return _tree_kpool_topk_indices(
            q,
            k,
            gate_scores,
            weights,
            kpool_ape,
            seq_ctx,
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            index_kpool=index_kpool,
            always_select_tail=always_select_tail,
            alignment=alignment,
            query_chunk_size=query_chunk_size,
            selector=selector,
            build_pools_fn=build_pools_fn,
        )
    # SP: queries stay sharded; the key side gathers *before* pooling, because a pool can
    # straddle the shard seam (see build_pools). This costs 2 x [S, index_head_dim] per layer
    # instead of the [P, index_head_dim] a post-pooling gather would move -- the price of
    # pooling being a whole-sequence operation.
    sp_mesh = seq_ctx.sequence_parallel_mesh
    k, gate_scores = gather_kpool_features(k, gate_scores, seq_ctx)

    pool_key, pool_index, _ = build_pools_fn(k, gate_scores, kpool_ape, seq_ctx, index_kpool=index_kpool)

    q_local = q.squeeze(0).contiguous()
    index_n_heads = q_local.shape[1]
    scaled_weights = (weights.squeeze(0) * (index_n_heads**-0.5) * (index_head_dim**-0.5)).contiguous()
    # Account for fixed selection/launch overhead so short-prefix queries do not
    # take an oversized shard. This tunable estimate is borrowed from the original
    # dense selector; DeepSelect uses causal ends and need not scan the full width.
    # A global-width estimate conservatively limits movement for packed short docs.
    query_alignment = 4 if scorer == "cooperative" else (128 // index_n_heads if 128 % index_n_heads == 0 else 1)
    partition = None
    if balance_sp:
        partition = get_indexer_sp_partition(
            seq_ctx,
            index_kpool,
            query_alignment,
            round(pool_key.shape[0] * sp_full_pool_work_ratio),
            query_len=q_local.shape[0],
        )
    query_ctx = seq_ctx
    if partition is not None:
        assert sp_mesh is not None
        q_local, scaled_weights = redistribute_indexer_queries(
            (q_local, scaled_weights), partition.attention, partition.indexer, sp_mesh
        )
        query_ctx = seq_ctx.copy(shard_start=partition.indexer[sp_mesh.get_local_rank()], shard_size=q_local.shape[0])

    select_k = index_topk // index_kpool
    if scorer == "cooperative":
        from .cooperative_kpool import cooperative_kpool_topk

        selected_pool_ids = cooperative_kpool_topk(
            q_local,
            pool_key.contiguous(),
            scaled_weights,
            query_ctx.cu_seq_lens_q,
            query_ctx.shard_start,
            index_kpool,
            select_k,
            1024 if query_chunk_size is None else query_chunk_size,
        )
    elif scorer == "original":
        starts, ends = pool_causal_ranges(query_ctx, pool_index, q_local.shape[0], q.device)
        if selector == "deep_select":
            # DeepSelect requires a 1024-byte logits row stride. Pad the small BF16
            # key table before scoring; causal ends still exclude the added pools.
            padding = -pool_key.shape[0] % 256
            if padding:
                pool_key = F.pad(pool_key, (0, 0, 0, padding))
        selected_pool_ids = tilelang_indexer_topk_from_ranges(
            q_local,
            pool_key.contiguous(),
            scaled_weights,
            starts,
            ends,
            select_k,
            query_chunk_size=query_chunk_size,
            selector=selector,
        )
    else:
        raise ValueError(f"Unsupported KPool scorer: {scorer}")
    if partition is not None:
        assert sp_mesh is not None
        (selected_pool_ids,) = redistribute_indexer_queries(
            (selected_pool_ids,), partition.indexer, partition.attention, sp_mesh
        )

    return expand_pools_and_tail(
        selected_pool_ids,
        pool_index,
        seq_ctx,
        index_topk=index_topk,
        index_kpool=index_kpool,
        always_select_tail=always_select_tail,
        alignment=alignment,
    )


@torch.no_grad()
def torch_kpool_topk_indices(
    q: Tensor,
    k: Tensor,
    gate_scores: Tensor,
    weights: Tensor,
    kpool_ape: Tensor,
    seq_ctx: SequenceContext,
    *,
    index_head_dim: int,
    index_topk: int,
    index_kpool: int = 4,
    always_select_tail: bool = True,
    alignment: int = 512,
    query_chunk_size: int | None = None,
    balance_sp: bool = False,
    sp_full_pool_work_ratio: float = 0.5,
) -> Tensor:
    """Reference-only KPool top-k (correctness anchor for tests / small shapes
    / CPU).

    **Not for production**: the ``einsum`` materializes a dense ``[S, index_n_heads, P]`` fp32
    score tensor -- 8.6 GB at ``S=16384``. Uses the same pool-space causal-range logic as the
    production path but computes scores densely instead of via the DSA indexer kernel.

    ``query_chunk_size`` is accepted for signature parity with the production path (both are
    reached through the same protocol) and ignored: this path exists to be obviously correct,
    and bounding its memory is what the production path is for.
    """
    # Keep the reference's uniform query ownership as an independent anchor.
    tree_meta = seq_ctx.tree_meta
    if tree_meta is not None and balance_sp:
        raise NotImplementedError("Tree-Packing KPool does not support balance_sp=True")
    del query_chunk_size, balance_sp, sp_full_pool_work_ratio
    assert index_topk % index_kpool == 0
    sp_mesh = seq_ctx.sequence_parallel_mesh
    k = gather_for_sequence_parallel(k.squeeze(0), dim=0, sp_mesh=sp_mesh)
    gate_scores = gather_for_sequence_parallel(gate_scores.squeeze(0), dim=0, sp_mesh=sp_mesh)

    pool_key, pool_index, _ = build_pools(k, gate_scores, kpool_ape, seq_ctx, index_kpool=index_kpool)

    q_local = q.squeeze(0)  # [S, Ni, Di]
    if tree_meta is not None:
        _, km = _tree_kpool_tables(seq_ctx, index_kpool)
        q_global = torch.arange(q_local.shape[0], device=q_local.device, dtype=torch.int64) + int(seq_ctx.shard_start)
        if q_global.numel() > 0 and int(q_global[-1].item()) >= tree_meta.num_tokens:
            raise ValueError(f"Tree KPool query shard exceeds tree length {tree_meta.num_tokens}")
        q_tin = tree_meta.tok_tin.to(device=q_local.device, dtype=torch.int64)[q_global]
        pool_tin = km.pool_tin.to(device=q_local.device, dtype=torch.int64).unsqueeze(0)
        pool_tout = km.pool_tout.to(device=q_local.device, dtype=torch.int64).unsqueeze(0)
        pool_end_tok = km.pool_end_tok.to(device=q_local.device, dtype=torch.int64).unsqueeze(0)
        visible = (
            (pool_tin <= q_tin.unsqueeze(-1))
            & (q_tin.unsqueeze(-1) < pool_tout)
            & (pool_end_tok <= q_global.unsqueeze(-1))
        )  # [S, P]
    else:
        starts, ends = pool_causal_ranges(seq_ctx, pool_index, q_local.shape[0], q_local.device)
        pool_ids = torch.arange(pool_key.shape[0], device=q_local.device).unsqueeze(0)  # [1, P]
        visible = (pool_ids >= starts.unsqueeze(-1)) & (pool_ids < ends.unsqueeze(-1))  # [S, P]

    # scores: [S, Ni, P]
    scores = torch.relu(torch.einsum("shd,pd->shp", q_local.float(), pool_key.float()) * (index_head_dim**-0.5))
    index_n_heads = q_local.shape[1]
    scaled_weights = weights.squeeze(0).float() * (index_n_heads**-0.5)  # [S, Ni]
    index_scores = torch.einsum("shp,sh->sp", scores, scaled_weights)  # [S, P]

    num_pools = pool_key.shape[0]
    index_scores = index_scores.masked_fill(~visible, float("-inf"))

    target_select_k = index_topk // index_kpool if tree_meta is not None else min(index_topk // index_kpool, num_pools)
    select_k = min(target_select_k, num_pools)
    if select_k == 0:
        selected_pool_ids = torch.full(
            (q_local.shape[0], 1, target_select_k), -1, dtype=torch.int32, device=q_local.device
        )
    else:
        selected = index_scores.topk(select_k, dim=-1)
        selected_pool_ids = selected.indices.masked_fill(selected.values == float("-inf"), -1)
        selected_pool_ids = selected_pool_ids.to(torch.int32).unsqueeze(1)  # [S, 1, select_k]
        if select_k < target_select_k:
            pad = torch.full(
                (q_local.shape[0], 1, target_select_k - select_k),
                -1,
                dtype=torch.int32,
                device=q_local.device,
            )
            selected_pool_ids = torch.cat([selected_pool_ids, pad], dim=-1)

    if tree_meta is not None:
        return _expand_tree_pools_and_tail(
            selected_pool_ids,
            tree_meta,
            seq_ctx,
            index_topk=index_topk,
            index_kpool=index_kpool,
            always_select_tail=always_select_tail,
            alignment=alignment,
        )
    return expand_pools_and_tail(
        selected_pool_ids,
        pool_index,
        seq_ctx,
        index_topk=index_topk,
        index_kpool=index_kpool,
        always_select_tail=always_select_tail,
        alignment=alignment,
    )
