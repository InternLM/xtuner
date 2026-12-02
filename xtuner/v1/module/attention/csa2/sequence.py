# Copyright (c) OpenMMLab. All rights reserved.
"""Document layout of a packed sequence for the DeepSeek-V4.1 CSA²
attention."""

from typing import NamedTuple, cast

import torch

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
    last_valid = seq_ctx.input_ids.shape[-1] - seq_ctx.num_padding if seq_ctx.input_ids is not None else 0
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
    starts = [int(offset) for offset in cu_seq_lens.tolist()]
    length = seq_ctx.input_ids.shape[-1]
    last_valid = length - seq_ctx.num_padding
    # (first token, first token on the aligned row, number of tokens) of every real document.
    documents = []
    cursor = 0
    for start, end in zip(starts[:-1], starts[1:]):
        end = min(end, last_valid)
        if end <= start:
            continue
        aligned_start = (cursor + alignment - 1) // alignment * alignment
        documents.append((start, aligned_start, end - start))
        cursor = aligned_start + end - start
    if all(aligned_start == start for start, aligned_start, _ in documents):
        return None

    device = seq_ctx.input_ids.device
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
    # Cumulative starts, closed by the end of the row as the indexers expect.
    offsets = (*tuple(aligned_start for _, aligned_start, _ in documents), aligned_length)
    state = CSA2State(
        token_valid=token_valid, seq_ids=document_ids(offsets, aligned_length, token_valid), doc_offsets=offsets
    )
    return AlignedRow(source, target, alignment, context, state)
