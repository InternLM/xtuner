# Copyright (c) OpenMMLab. All rights reserved.
"""Document layout of a packed sequence for the DeepSeek-V4.1 CSA²
attention."""

import math
from bisect import bisect_right
from typing import Any, NamedTuple, cast

import torch
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.data_proto import SequenceContext


class CSA2StaticMeta:
    """Plain ``__slots__`` per-forward metadata of one CSA² stack.

    Holds row layout, document IDs, masks, shard maps and Engram hash rows. None of it carries
    gradients or gets updated across layers, so it stays opaque to FSDP2 and reentrant activation
    checkpointing instead of becoming a PyTree ``@dataclass``.
    """

    __slots__ = (
        "doc_offsets",
        "doc_spans",
        "engram_hash_ids",
        "image_mask",
        "position_ids",
        "query_start",
        "row_seq_ids",
        "row_token_valid",
        "seq_ids",
        "shard",
        "token_valid",
    )

    def __init__(
        self,
        *,
        token_valid: torch.Tensor | None = None,
        seq_ids: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        doc_offsets: tuple[int, ...] | None = None,
        doc_spans: tuple[tuple[int, int], ...] | None = None,
        engram_hash_ids: torch.Tensor | None = None,
        row_token_valid: torch.Tensor | None = None,
        row_seq_ids: torch.Tensor | None = None,
        query_start: int = 0,
        shard: "ShardAlignedRow | None" = None,
        position_ids: torch.Tensor | None = None,
    ) -> None:
        self.token_valid = token_valid
        self.seq_ids = seq_ids
        self.image_mask = image_mask
        self.doc_offsets = doc_offsets
        self.doc_spans = doc_spans
        self.engram_hash_ids = engram_hash_ids
        self.row_token_valid = row_token_valid
        self.row_seq_ids = row_seq_ids
        self.query_start = query_start
        self.shard = shard
        self.position_ids = position_ids

    def replace(self, **changes: Any) -> "CSA2StaticMeta":
        """Return a copy with the given slots changed."""
        values = {name: getattr(self, name) for name in CSA2StaticMeta.__slots__}
        values.update(changes)
        return CSA2StaticMeta(**values)


class CSA2Carry(NamedTuple):
    """Pure-tensor cross-layer payload of one CSA² forward (native PyTree).

    The tensor fields stay in a ``NamedTuple`` so reentrant activation checkpointing restores the
    autograd edges of a consumer's recompute to the compressor of the Full layer that published
    the main KV.
    """

    compressed_kv: torch.Tensor | None = None
    index_keys: torch.Tensor | None = None
    compressed_valid: torch.Tensor | None = None
    topk_indices: torch.Tensor | None = None
    candidates: torch.Tensor | None = None


def document_offsets(seq_ctx: SequenceContext) -> tuple[int, ...]:
    """Return the start offsets of the documents of a packed row.

    Padding sits at the tail of a row. The last document is cut at its last valid token.

    Args:
        seq_ctx (SequenceContext): Sequence context of one packed row.

    Returns:
        tuple[int, ...]: ``[0, end_1, end_2, ...]`` in tokens, read from the CPU copy of the
        offsets when the collator kept one.
    """
    cu_seq_lens = seq_ctx.cu_seq_lens_q_cpu
    if cu_seq_lens is not None:
        offsets = [int(offset) for offset in cu_seq_lens.tolist()]
    else:
        offsets = [int(offset) for offset in seq_ctx.cu_seq_lens_q.tolist()]
    if seq_ctx.input_ids is not None:
        length = seq_ctx.input_ids.shape[-1]
    elif seq_ctx.inputs_embeds is not None:
        length = seq_ctx.inputs_embeds.shape[1]
    else:
        length = 0
    last_valid = length - seq_ctx.num_padding
    offsets = [offset for offset in offsets if offset <= last_valid]
    if offsets[-1] != last_valid:
        offsets.append(last_valid)
    return tuple(offsets)


def document_ids(offsets: tuple[int, ...], sequence: int, token_valid: torch.Tensor) -> torch.Tensor:
    """Number the documents of a packed sequence token by token.

    Args:
        offsets (tuple[int, ...]): Cumulative document starts from :func:`document_offsets`.
        sequence (int): Number of tokens of the row.
        token_valid (torch.Tensor): Bool tensor of shape ``[1, sequence]``.

    Returns:
        torch.Tensor: Document IDs of shape ``[1, sequence]``: one plus the document index, and
        zero at padding tokens.
    """
    positions = torch.arange(sequence, device=token_valid.device)
    boundaries = torch.tensor(offsets[1:], device=token_valid.device, dtype=torch.long)
    ids = torch.searchsorted(boundaries, positions, right=True) + 1
    return torch.where(token_valid, ids.unsqueeze(0), torch.zeros_like(ids).unsqueeze(0))


def initial_state(seq_ctx: SequenceContext) -> CSA2StaticMeta:
    """Build the per-forward CSA² static metadata a decoder stack starts from.

    Args:
        seq_ctx (SequenceContext): Sequence context of one packed row.

    Returns:
        CSA2StaticMeta: Token validity, document IDs and document offsets of the row.
    """
    token_valid = seq_ctx.mask
    offsets = document_offsets(seq_ctx)
    doc_spans = tuple(zip(offsets[:-1], offsets[1:]))
    return CSA2StaticMeta(
        token_valid=token_valid,
        seq_ids=document_ids(offsets, token_valid.shape[-1], token_valid),
        doc_offsets=offsets,
        doc_spans=doc_spans,
    )


def uniform_padding_experts(
    length: int, top_k: int, n_routed_experts: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Deterministic slot spread over all routed experts for padding positions.

    Padding and alignment-inserted slots take ``((pos * top_k + k) % n_routed_experts)`` so every
    token gets ``top_k`` distinct experts and every expert (hence every EP rank) receives the same
    number of padding rows instead of piling them onto rank 0.
    """
    positions = torch.arange(length, device=device, dtype=torch.long)
    slots = torch.arange(top_k, device=device, dtype=torch.long)
    return ((positions[:, None] * top_k + slots[None, :]) % n_routed_experts).to(dtype)


class AlignedRowMaps(NamedTuple):
    """Index maps between the caller's row and its compression-aligned row."""

    source: torch.Tensor
    target: torch.Tensor
    cu_seq_lens: torch.IntTensor
    offsets: tuple[int, ...]
    length: int
    documents: tuple[tuple[int, int, int], ...]


def aligned_row_maps(
    cu_seq_lens: torch.IntTensor,
    length: int,
    last_valid: int,
    alignment: int,
    device: torch.device,
    *,
    minimum_tail: int = 0,
) -> AlignedRowMaps:
    """Map a packed row to the row that starts every document on a compression-
    group boundary.

    Args:
        cu_seq_lens (torch.IntTensor): Cumulative document lengths of the row, read on the CPU.
        length (int): Number of tokens of the row, padding included.
        last_valid (int): Number of tokens of the row that are kept; the tokens after it belong to
            no document.
        alignment (int): Tokens per compression group.
        device (torch.device): Device of the maps.
        minimum_tail (int): Reserve one invalid slot per padding-only SP rank.

    Returns:
        AlignedRowMaps: ``source`` of shape ``[1, aligned_length]`` with the caller's position of
        every token of the aligned row and ``-1`` where padding was inserted; ``target`` of shape
        ``[1, length]`` with the aligned position of every kept token and ``-1`` elsewhere; the
        document lengths of the aligned row; the cumulative starts of its documents, closed by its
        length; its length; and ``(first token, aligned start, tokens)`` of every document.
    """
    starts = [int(offset) for offset in cu_seq_lens.tolist()]
    documents = []
    cursor = 0
    for start, end in zip(starts[:-1], starts[1:]):
        end = min(end, last_valid)
        if end <= start:
            continue
        aligned_start = (cursor + alignment - 1) // alignment * alignment
        documents.append((start, aligned_start, end - start))
        cursor = aligned_start + end - start
    # 和 AutoModel 一样保留调用方的最小行宽，最后一篇文档也要补全压缩组。
    # 完整物理行宽会影响压缩、稀疏索引和矩阵运算的分块。
    width = max(length, cursor + minimum_tail)
    aligned_length = (width + alignment - 1) // alignment * alignment if documents else 0
    source = torch.full((1, aligned_length), -1, dtype=torch.long, device=device)
    for start, aligned_start, tokens in documents:
        source[0, aligned_start : aligned_start + tokens] = torch.arange(start, start + tokens, device=device)
    kept = source.view(-1) >= 0
    kept_source = source.view(-1)[kept]
    target = torch.full((1, length), -1, dtype=torch.long, device=device)
    target.view(-1)[kept_source] = torch.arange(aligned_length, device=device)[kept]
    # The invalid slots after a document stay in its physical span.
    offsets = (*tuple(aligned_start for _, aligned_start, _ in documents), aligned_length)
    cu_aligned = cast(torch.IntTensor, torch.tensor(offsets, dtype=torch.int32))
    return AlignedRowMaps(source, target, cu_aligned, offsets, aligned_length, tuple(documents))


class AlignedRow(NamedTuple):
    """A packed row re-laid out so that every document starts on a compression-
    group boundary.

    Attributes:
        source (torch.Tensor): Long tensor of shape ``[1, aligned_length]`` with the caller's
            position of every token of the aligned row, ``-1`` where padding was inserted.
        target (torch.Tensor): Long tensor of shape ``[1, length]`` with the aligned position
            of every token of the caller's row, ``-1`` at its padding.
        alignment (int): Tokens per compression group.
        context (SequenceContext): Context of the aligned row. The padding of the caller's row
            is not part of it; :attr:`state` marks the inserted padding.
        state (CSA2StaticMeta): Token validity, document IDs and document offsets of the aligned row.
    """

    source: torch.Tensor
    target: torch.Tensor
    alignment: int
    context: SequenceContext
    state: CSA2StaticMeta

    def gather(self, values: torch.Tensor) -> torch.Tensor:
        """Bring a ``[batch, length, ...]`` tensor of the caller's row to the
        aligned row.

        Args:
            values (torch.Tensor): Tensor whose second axis is the caller's row.

        Returns:
            torch.Tensor: The same tensor on the aligned row, zero at the inserted padding.
        """
        gathered = values[:, self.source[0].clamp_min(0)]
        return gathered.masked_fill((self.source < 0).view(1, -1, *([1] * (values.ndim - 2))), 0)

    def restore(self, values: torch.Tensor) -> torch.Tensor:
        """Bring a ``[batch, aligned_length, ...]`` tensor back to the caller's
        row.

        Args:
            values (torch.Tensor): Tensor whose second axis is the aligned row.

        Returns:
            torch.Tensor: The same tensor on the caller's row, zero at its padding.
        """
        return values[:, self.target[0].clamp_min(0)].masked_fill(
            (self.target < 0).view(1, -1, *([1] * (values.ndim - 2))), 0
        )

    def restore_tokens(self, values: torch.Tensor) -> torch.Tensor:
        """Bring an ``[aligned_length, ...]`` tensor back to the caller's row.

        Args:
            values (torch.Tensor): Tensor whose first axis is the tokens of the aligned row.

        Returns:
            torch.Tensor: The same tensor on the caller's row, zero at its padding.
        """
        return values[self.target[0].clamp_min(0)].masked_fill(
            (self.target < 0).view(-1, *([1] * (values.ndim - 1))), 0
        )

    def aligned_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Map positions of the caller's row to the aligned row.

        Args:
            positions (torch.Tensor): Long tensor of positions of real tokens.

        Returns:
            torch.Tensor: The same tokens' positions on the aligned row.
        """
        return self.target[0][positions]

    def map_routed_experts(self, layer_routed: torch.Tensor, n_routed_experts: int) -> torch.Tensor:
        """Bring one layer's ``[length, top_k]`` routed-expert ids to the
        aligned row.

        Real tokens keep their ids; alignment-inserted slots and the caller's padding tokens take a uniform spread over
        all experts.
        """
        top_k = layer_routed.shape[-1]
        source = self.source[0]
        assert self.state.token_valid is not None
        keep = (source >= 0) & self.state.token_valid[0]
        gathered = layer_routed[source.clamp_min(0)]
        spread = uniform_padding_experts(
            source.shape[0], top_k, n_routed_experts, layer_routed.device, layer_routed.dtype
        )
        return torch.where(keep.unsqueeze(-1), gathered, spread)


def compression_aligned_row(seq_ctx: SequenceContext, alignment: int) -> AlignedRow | None:
    """Re-lay out a packed row so that every document starts on a compression-
    group boundary.

    The CSA² indexer addresses a main-KV position by physical position divided by the compression
    ratio, which is only meaningful when the first token of a document opens a compression group.
    Padding tokens are inserted after a document when its span would leave the next one off a
    boundary. They belong to no document: they are never a key nor a query, and Engram does not
    look across them. The caller's padding contributes only to the minimum width of the row.

    Args:
        seq_ctx (SequenceContext): Context of one packed row.
        alignment (int): Tokens per compression group.

    Returns:
        AlignedRow | None: The aligned row, or ``None`` when neither the starts nor the width change.
    """
    if alignment <= 1:
        return None
    assert seq_ctx.position_ids is not None
    row_tensor = seq_ctx.input_ids if seq_ctx.input_ids is not None else seq_ctx.inputs_embeds
    assert row_tensor is not None
    cu_seq_lens = seq_ctx.cu_seq_lens_q_cpu
    if cu_seq_lens is None:
        cu_seq_lens = seq_ctx.cu_seq_lens_q
    length = row_tensor.shape[1]
    last_valid = length - seq_ctx.num_padding
    device = row_tensor.device
    maps = aligned_row_maps(cu_seq_lens, length, last_valid, alignment, device)
    documents = maps.documents
    if not documents or (maps.length == length and all(new == start for start, new, _ in documents)):
        return None

    aligned_length = maps.length
    source = maps.source
    kept = source.view(-1) >= 0
    kept_source = source.view(-1)[kept]
    cu_aligned = maps.cu_seq_lens
    cu_device = cast(torch.IntTensor, cu_aligned.to(device))
    longest = int((cu_aligned[1:] - cu_aligned[:-1]).max())
    gather = source.clamp_min(0)
    kept_row = kept.view(1, -1)
    context = SequenceContext(
        input_ids=(
            cast(torch.LongTensor, torch.where(kept_row, seq_ctx.input_ids[0, gather], 0))
            if seq_ctx.input_ids is not None
            else None
        ),
        cu_seq_lens_q=cu_device,
        cu_seq_lens_k=cu_device,
        cu_seq_lens_q_cpu=cu_aligned,
        max_length_q=longest,
        max_length_k=longest,
        device=seq_ctx.device,
        position_ids=cast(torch.LongTensor, torch.where(kept_row, seq_ctx.position_ids[0, gather], 0)),
    )
    token_valid = torch.zeros(1, aligned_length, dtype=torch.bool, device=device)
    token_valid.view(-1)[kept] = seq_ctx.mask.view(-1)[kept_source]
    doc_spans = tuple((aligned_start, aligned_start + tokens) for _, aligned_start, tokens in documents)
    state = CSA2StaticMeta(
        token_valid=token_valid,
        seq_ids=document_ids(maps.offsets, aligned_length, token_valid),
        doc_offsets=maps.offsets,
        doc_spans=doc_spans,
    )
    return AlignedRow(source, maps.target, alignment, context, state)


class ShardAlignedRow(NamedTuple):
    """The stretch of the aligned row that one sequence-parallel rank runs on.

    Real tokens stay on their original rank. Ranks with only padding each get a nonempty part of the invalid tail.
    """

    maps: AlignedRowMaps
    start: int
    length: int
    capacity: int
    num_padding: int
    gather_index: torch.Tensor
    inserted: torch.Tensor
    restore_index: torch.Tensor
    caller_padding: torch.Tensor
    row_index: torch.Tensor
    sp_mesh: DeviceMesh

    def gather(self, values: torch.Tensor) -> torch.Tensor:
        """Bring a tensor of the caller's shard, ``[batch, tokens of the shard,
        ...]``, to the rank's stretch of the aligned row by an indexing on this
        rank alone, with no communication between the ranks; not
        ``all_gather_stretch``, which collects what the ranks hold.

        Args:
            values (torch.Tensor): Tensor whose second axis is the tokens of the caller's shard.

        Returns:
            torch.Tensor: The same tensor on the aligned row, zero at the inserted padding.
        """
        gathered = values[:, self.gather_index]
        return gathered.masked_fill(self.inserted.view(1, -1, *([1] * (values.ndim - 2))), 0)

    def restore(self, values: torch.Tensor) -> torch.Tensor:
        """Bring a ``[batch, length, ...]`` tensor of the rank's stretch back
        to the caller's shard.

        Args:
            values (torch.Tensor): Tensor whose second axis is the tokens of the stretch.

        Returns:
            torch.Tensor: The same tensor on the caller's shard, zero at its padding.
        """
        return values[:, self.restore_index].masked_fill(
            self.caller_padding.view(1, -1, *([1] * (values.ndim - 2))), 0
        )

    def restore_tokens(self, values: torch.Tensor) -> torch.Tensor:
        """Bring a ``[length, ...]`` tensor of the rank's stretch back to the
        caller's shard.

        Args:
            values (torch.Tensor): Tensor whose first axis is the tokens of the stretch.

        Returns:
            torch.Tensor: The same tensor on the caller's shard, zero at its padding.
        """
        return values[self.restore_index].masked_fill(self.caller_padding.view(-1, *([1] * (values.ndim - 1))), 0)

    def aligned_positions(self, positions: torch.Tensor) -> torch.Tensor:
        """Map positions of real tokens of the caller's shard to the rank's
        stretch.

        Args:
            positions (torch.Tensor): Long tensor of positions of real tokens of the shard.

        Returns:
            torch.Tensor: The same tokens' positions on the stretch.
        """
        return self.restore_index[positions]

    def map_routed_experts(self, layer_routed: torch.Tensor, n_routed_experts: int) -> torch.Tensor:
        """Bring one layer's ``[shard_length, top_k]`` routed-expert ids to
        this rank's stretch.

        Real tokens keep their ids; inserted alignment slots and the caller's padding tokens take a uniform spread over
        all experts.
        """
        top_k = layer_routed.shape[-1]
        gathered = layer_routed[self.gather_index]
        invalid = self.inserted | self.caller_padding[self.gather_index]
        positions = torch.arange(self.length, device=layer_routed.device, dtype=torch.long) + self.start
        slots = torch.arange(top_k, device=layer_routed.device, dtype=torch.long)
        spread = ((positions[:, None] * top_k + slots[None, :]) % n_routed_experts).to(layer_routed.dtype)
        return torch.where(invalid.unsqueeze(-1), spread, gathered)

    def context(self, seq_ctx: SequenceContext) -> SequenceContext:
        """The rank's stretch of the aligned row as a sequence context.

        Args:
            seq_ctx (SequenceContext): Context of the caller's shard.

        Returns:
            SequenceContext: Context of the stretch: its tokens and positions, the document
            lengths of the whole aligned row and the sequence-parallel mesh.
        """
        assert seq_ctx.position_ids is not None
        cu_seq_lens = self.maps.cu_seq_lens
        device = seq_ctx.position_ids.device
        longest = int((cu_seq_lens[1:] - cu_seq_lens[:-1]).max())
        cu_device = cast(torch.IntTensor, cu_seq_lens.to(device))
        return SequenceContext(
            input_ids=(
                cast(torch.LongTensor, self.gather(seq_ctx.input_ids)) if seq_ctx.input_ids is not None else None
            ),
            cu_seq_lens_q=cu_device,
            cu_seq_lens_k=cu_device,
            cu_seq_lens_q_cpu=cu_seq_lens,
            max_length_q=longest,
            max_length_k=longest,
            device=seq_ctx.device,
            position_ids=cast(torch.LongTensor, self.gather(seq_ctx.position_ids)),
            sequence_parallel_mesh=self.sp_mesh,
        )


def shard_aligned_row(seq_ctx: SequenceContext, alignment: int, sp_mesh: DeviceMesh) -> ShardAlignedRow:
    """Describe the stretch of the aligned row that this rank runs on.

    Every rank derives the same maps of the whole row from the document lengths, which ``split``
    keeps in global coordinates. The shard's global offset/width and the row's total padding come
    straight from the ``SequenceContext`` split metadata (``shard_start``, ``shard_size``,
    ``raw_num_padding``), so deriving the stretch boundaries needs no SP collective and no GPU sync.

    Args:
        seq_ctx (SequenceContext): Context of the caller's shard produced by ``SequenceContext.split``.
        alignment (int): Tokens per compression group.
        sp_mesh (DeviceMesh): Mesh of the sequence-parallel ranks.

    Returns:
        ShardAlignedRow: The rank's stretch, with the index maps to and from its shard and the row
        of the gathered shards behind every token of the aligned row.
    """
    assert seq_ctx.position_ids is not None
    cu_seq_lens = seq_ctx.cu_seq_lens_q_cpu
    if cu_seq_lens is None:
        cu_seq_lens = seq_ctx.cu_seq_lens_q
    shard_length = seq_ctx.shard_size
    assert shard_length > 0, "shard_aligned_row expects a SequenceContext produced by split()"
    device = seq_ctx.position_ids.device
    shard_start = seq_ctx.shard_start
    world = sp_mesh.size()
    length = shard_length * world
    num_padding = seq_ctx.raw_num_padding
    last_valid = length - num_padding
    # split 已将整行补到 world 的倍数。只含 padding 的分片仍需分到非空的无效尾部。
    occupied = math.ceil(last_valid / shard_length)
    empty = world - occupied
    maps = aligned_row_maps(cu_seq_lens, length, last_valid, max(alignment, 1), device, minimum_tail=empty)
    if maps.length == 0:
        raise ValueError("Sequence parallelism needs a row with at least one document")

    # 每个含真实 token 的分片首 token 的 caller 位置是 r * shard_length；按 CPU 文档区间换算到对齐行坐标。
    doc_starts = [doc_start for doc_start, _, _ in maps.documents]
    starts: list[int] = []
    for caller_pos in range(0, last_valid, shard_length):
        doc_idx = bisect_right(doc_starts, caller_pos) - 1
        doc_start, aligned_start, _ = maps.documents[doc_idx]
        starts.append(aligned_start + (caller_pos - doc_start))
    if empty:
        _, offset, size = maps.documents[-1]
        tail = offset + size
        starts.extend(tail + i * (maps.length - tail) // empty for i in range(empty))
    starts.append(maps.length)
    start, stop = starts[seq_ctx.sp_rank], starts[seq_ctx.sp_rank + 1]
    capacity = max(end - begin for begin, end in zip(starts, starts[1:]))

    source = maps.source[0]
    local = source[start:stop] - shard_start
    target = maps.target[0, shard_start : shard_start + shard_length] - start
    row_index = torch.empty(maps.length, dtype=torch.long, device=device)
    for rank in range(world):
        begin, end = starts[rank], starts[rank + 1]
        if end > begin:
            row_index[begin:end] = rank * capacity + torch.arange(end - begin, device=device)
    return ShardAlignedRow(
        maps=maps,
        start=start,
        length=stop - start,
        capacity=capacity,
        num_padding=num_padding,
        gather_index=local.clamp_min(0),
        inserted=local < 0,
        restore_index=target.clamp_min(0),
        caller_padding=~seq_ctx.mask[0],
        row_index=row_index,
        sp_mesh=sp_mesh,
    )
