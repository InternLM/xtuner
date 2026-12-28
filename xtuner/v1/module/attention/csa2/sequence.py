# Copyright (c) OpenMMLab. All rights reserved.
"""Document layout of a packed sequence for the DeepSeek-V4.1 CSA²
attention."""

import math
from typing import NamedTuple, cast

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.data_proto import SequenceContext

from .state import CSA2State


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


def initial_state(seq_ctx: SequenceContext) -> CSA2State:
    """Build the per-forward CSA² state a decoder stack starts from.

    Args:
        seq_ctx (SequenceContext): Sequence context of one packed row.

    Returns:
        CSA2State: Token validity, document IDs and document offsets of the row.
    """
    token_valid = seq_ctx.mask
    offsets = document_offsets(seq_ctx)
    return CSA2State(
        token_valid=token_valid, seq_ids=document_ids(offsets, token_valid.shape[-1], token_valid), doc_offsets=offsets
    )


class AlignedRowMaps(NamedTuple):
    """Index maps between the caller's row and its compression-aligned row."""

    source: torch.Tensor
    target: torch.Tensor
    cu_seq_lens: torch.IntTensor
    offsets: tuple[int, ...]
    length: int
    documents: tuple[tuple[int, int, int], ...]


def aligned_row_maps(
    cu_seq_lens: torch.IntTensor, length: int, last_valid: int, alignment: int, device: torch.device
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
    aligned_length = cursor
    source = torch.full((1, aligned_length), -1, dtype=torch.long, device=device)
    for start, aligned_start, tokens in documents:
        source[0, aligned_start : aligned_start + tokens] = torch.arange(start, start + tokens, device=device)
    kept = source.view(-1) >= 0
    kept_source = source.view(-1)[kept]
    target = torch.full((1, length), -1, dtype=torch.long, device=device)
    target.view(-1)[kept_source] = torch.arange(aligned_length, device=device)[kept]
    # Every document owns the padding inserted after it; the last one has none.
    ends = [aligned_start for _, aligned_start, _ in documents[1:]] + [aligned_length]
    cu_aligned = cast(torch.IntTensor, torch.tensor([0, *ends], dtype=torch.int32))
    offsets = (*tuple(aligned_start for _, aligned_start, _ in documents), aligned_length)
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
        state (CSA2State): Token validity, document IDs and document offsets of the aligned row.
    """

    source: torch.Tensor
    target: torch.Tensor
    alignment: int
    context: SequenceContext
    state: CSA2State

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


def compression_aligned_row(seq_ctx: SequenceContext, alignment: int) -> AlignedRow | None:
    """Re-lay out a packed row so that every document starts on a compression-
    group boundary.

    The CSA² indexer addresses a main-KV position by physical position divided by the compression
    ratio, which is only meaningful when the first token of a document opens a compression group.
    Padding tokens are inserted after a document when its span would leave the next one off a
    boundary. They belong to no document: they are never a key nor a query, and Engram does not
    look across them. The padding at the tail of the caller's row is left out of the aligned row.

    Args:
        seq_ctx (SequenceContext): Context of one packed row.
        alignment (int): Tokens per compression group.

    Returns:
        AlignedRow | None: The aligned row, or ``None`` when every document already starts on a
        boundary.
    """
    if alignment <= 1:
        return None
    assert seq_ctx.input_ids is not None and seq_ctx.position_ids is not None
    cu_seq_lens = seq_ctx.cu_seq_lens_q_cpu
    if cu_seq_lens is None:
        cu_seq_lens = seq_ctx.cu_seq_lens_q
    length = seq_ctx.input_ids.shape[-1]
    last_valid = length - seq_ctx.num_padding
    device = seq_ctx.input_ids.device
    maps = aligned_row_maps(cu_seq_lens, length, last_valid, alignment, device)
    documents = maps.documents
    if all(aligned_start == start for start, aligned_start, _ in documents):
        return None
    if seq_ctx.rollout_routed_experts is not None:
        # The stack runs on the aligned row and its context carries no routed experts: the decoder
        # would silently route an aligned row of a rollout as a fresh one.
        raise NotImplementedError(
            "A row of a rollout whose documents sit off compression boundaries would lose its routed "
            "experts to the alignment"
        )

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
        input_ids=cast(torch.LongTensor, torch.where(kept_row, seq_ctx.input_ids[0, gather], 0)),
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
    state = CSA2State(
        token_valid=token_valid,
        seq_ids=document_ids(maps.offsets, aligned_length, token_valid),
        doc_offsets=maps.offsets,
    )
    return AlignedRow(source, maps.target, alignment, context, state)


class ShardAlignedRow(NamedTuple):
    """The stretch of the aligned row that one sequence-parallel rank runs on.

    The rank keeps the tokens of its own shard of the caller's row. The padding stays in the aligned row as invalid
    tokens, so that a rank whose shard holds nothing else still has a stretch to run on.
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

    def context(self, seq_ctx: SequenceContext) -> SequenceContext:
        """The rank's stretch of the aligned row as a sequence context.

        Args:
            seq_ctx (SequenceContext): Context of the caller's shard.

        Returns:
            SequenceContext: Context of the stretch: its tokens and positions, the document
            lengths of the whole aligned row and the sequence-parallel mesh.
        """
        assert seq_ctx.input_ids is not None and seq_ctx.position_ids is not None
        cu_seq_lens = self.maps.cu_seq_lens
        device = seq_ctx.input_ids.device
        longest = int((cu_seq_lens[1:] - cu_seq_lens[:-1]).max())
        cu_device = cast(torch.IntTensor, cu_seq_lens.to(device))
        return SequenceContext(
            input_ids=cast(torch.LongTensor, self.gather(seq_ctx.input_ids)),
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

    Every rank derives the same maps of the whole row from the document lengths, which the split
    keeps in global coordinates, and keeps the tokens whose caller position falls in its own shard.
    The stretches differ in length by the padding inserted inside them, so the ranks agree on the
    longest one with one all-gather; it is the width every shard is padded to before a gather.

    Args:
        seq_ctx (SequenceContext): Context of the caller's shard; ``split`` gave it the whole row's
            input ids, document lengths and the position of the shard.
        alignment (int): Tokens per compression group.
        sp_mesh (DeviceMesh): Mesh of the sequence-parallel ranks.

    Returns:
        ShardAlignedRow: The rank's stretch, with the index maps to and from its shard and the row
        of the gathered shards behind every token of the aligned row.
    """
    assert seq_ctx.input_ids is not None
    if seq_ctx.rollout_routed_experts is not None:
        # The stretch's context carries no routed experts whatever the row's alignment (see
        # compression_aligned_row), and the ranks would slice them besides.
        raise NotImplementedError("Sequence parallelism does not carry the routed experts of a rollout")
    raw_input_ids = seq_ctx.raw_input_ids
    assert raw_input_ids is not None
    cu_seq_lens = seq_ctx.cu_seq_lens_q_cpu
    if cu_seq_lens is None:
        cu_seq_lens = seq_ctx.cu_seq_lens_q
    device = seq_ctx.input_ids.device
    length = raw_input_ids.shape[-1]
    shard_start, shard_length = seq_ctx.shard_start, seq_ctx.input_ids.shape[-1]
    maps = aligned_row_maps(cu_seq_lens, length, length, max(alignment, 1), device)
    if maps.length == 0:
        raise ValueError("Sequence parallelism needs a row with at least one document")
    source = maps.source[0]
    world = sp_mesh.size()
    step = math.ceil(length / world)
    starts = [_first_true(source >= rank * step, maps.length) for rank in range(world + 1)]
    start, stop = starts[seq_ctx.sp_rank], starts[seq_ctx.sp_rank + 1]

    # One exchange for the two numbers only the ranks know together: the longest stretch, and the
    # row's number of padding tokens, which is the sum over the shards. (A shard that is all padding
    # reports its own start as the end of the real tokens, so the end is not a maximum over ranks.)
    stats = torch.tensor([seq_ctx.num_padding, stop - start], dtype=torch.long, device=device)
    gathered = [torch.empty_like(stats) for _ in range(world)]
    dist.all_gather(gathered, stats, group=sp_mesh.get_group())
    capacity = max(int(entry[1].item()) for entry in gathered)
    num_padding = sum(int(entry[0].item()) for entry in gathered)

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


def _first_true(mask: torch.Tensor, default: int) -> int:
    found = torch.nonzero(mask)
    return int(found[0]) if found.numel() else default
