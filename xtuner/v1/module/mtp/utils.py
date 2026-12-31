"""Utility functions for Multi-Token Prediction (MTP)."""

import torch

from xtuner.v1.data_proto import SequenceContext


def local_packed_future_embeddings(
    raw_inputs_embeds: torch.Tensor,
    cu_seq_lens: torch.IntTensor,
    *,
    depth: int,
    shard_start: int,
    shard_size: int,
) -> torch.Tensor:
    """Materialize an owned local embedding buffer for one MTP depth.

    For global query position ``i``, read ``i + depth`` only within the same
    packed sequence, otherwise fill zero. This equals repeated pack-aware
    left rolls followed by an SP slice, without allocating full rolled copies.
    The full input uses the existing SequenceContext gather and its existing
    autograd semantics; this function does not detach or communicate tensors.
    """
    if depth < 1:
        raise ValueError("MTP future depth must be positive")
    if shard_start < 0 or shard_size < 0 or shard_start + shard_size > raw_inputs_embeds.shape[1]:
        raise ValueError("Local MTP shard must lie within the full embedding sequence")
    if shard_size == 0:
        return raw_inputs_embeds[:, :0].clone()

    positions = torch.arange(shard_start, shard_start + shard_size, device=raw_inputs_embeds.device)
    # right=True skips empty packs and assigns a boundary position to its next pack.
    ends = cu_seq_lens[1:].to(device=positions.device)
    pack_indices = torch.searchsorted(ends, positions, right=True)
    pack_ends = ends.index_select(0, pack_indices)
    source_positions = positions + depth
    valid = source_positions < pack_ends
    # Invalid positions still need an in-bounds index before masking (last SP rank).
    source_indices = source_positions.clamp_max(raw_inputs_embeds.shape[1] - 1)
    future = raw_inputs_embeds.index_select(1, source_indices)
    future.masked_fill_(~valid[None, :, None], 0)
    return future


def roll_packed_tensor(
    tensor: torch.Tensor,
    cu_seq_lens: torch.IntTensor,
    shifts: int = -1,
    dim: int = -1,
    fill_value: float | int = 0,
) -> torch.Tensor:
    """Roll a packed tensor along the specified dimension.

    This function respects sequence boundaries in packed sequences, shifting each
    sequence independently without crossing boundaries.

    Args:
        tensor (torch.Tensor): Input packed tensor to roll.
        cu_seq_lens (torch.IntTensor): Cumulative sequence lengths defining packed
            sequence boundaries. Shape [num_sequences + 1].
        shifts (int): Number of positions to shift. Use -1 for left shift (default).
            Only negative shifts are supported.
        dim (int): Dimension along which to roll. The ``cu_seq_lens`` boundaries
            are applied on this dimension. Default is -1 (last dimension).
        fill_value (float | int): Value used to fill boundary positions after rolling.
            Defaults to 0. Use the loss ignore index (e.g., -100) when rolling label
            tensors to ensure boundary positions are excluded from loss computation.

    Returns:
        torch.Tensor: Rolled tensor with boundary positions filled with ``fill_value``.

    Example:
        For packed sequences [1,2,3] and [4,5,6] with shifts=-1, dim=-1:
        >>> tensor = torch.tensor([[1, 2, 3, 4, 5, 6]])
        >>> cu_seq_lens = torch.tensor([0, 3, 6], dtype=torch.int32)
        >>> rolled = roll_packed_tensor(tensor, cu_seq_lens, shifts=-1, dim=-1)
        >>> rolled  # [[2, 3, 0, 5, 6, 0]]

        For a 3D tensor with dim=-2 (e.g., inputs_embeds of shape [1, seq_len, hidden]):
        >>> tensor = torch.arange(12).reshape(1, 6, 2)
        >>> cu_seq_lens = torch.tensor([0, 3, 6], dtype=torch.int32)
        >>> rolled = roll_packed_tensor(tensor, cu_seq_lens, shifts=-1, dim=-2)
        >>> rolled[0, 2]  # tensor([0, 0])  (boundary filled with fill_value=0)
    """
    assert shifts <= 0, "Only negative shift is supported"

    dim = dim % tensor.dim()
    total_len = tensor.size(dim)
    if shifts == 0 or total_len == 0 or cu_seq_lens.numel() <= 1:
        return tensor.clone()

    device = tensor.device
    cu = cu_seq_lens.to(device=device)
    positions = torch.arange(total_len, device=device, dtype=torch.long)
    ends = cu[1:]
    starts = cu[:-1]
    # right=True skips empty packs and assigns boundary positions to the next non-empty pack.
    pack_idx = torch.searchsorted(ends, positions, right=True)
    in_range = (positions >= cu[0]) & (pack_idx < ends.numel())
    safe_pack_idx = pack_idx.clamp_max(ends.numel() - 1)
    pack_ends = ends.index_select(0, safe_pack_idx)
    pack_starts = starts.index_select(0, safe_pack_idx)
    in_pack = in_range & (positions >= pack_starts) & (positions < pack_ends)

    source_positions = positions + (-shifts)
    valid_shift = in_pack & (source_positions < pack_ends)
    need_fill = in_pack & ~valid_shift
    gather_idx = torch.where(valid_shift, source_positions, positions).clamp(0, total_len - 1)

    rolled = tensor.index_select(dim, gather_idx)
    mask_shape = [1] * tensor.dim()
    mask_shape[dim] = total_len
    return rolled.masked_fill(need_fill.view(mask_shape), fill_value)


def roll_sequence_context(
    seq_ctx: SequenceContext,
    shifts: int = -1,
) -> SequenceContext:
    """Roll the sequence context to get future tokens for MTP prediction.

    This function respects sequence boundaries in packed sequences, shifting each
    sequence independently without crossing boundaries. Returns a new
    ``SequenceContext`` — the original is never modified.

    Args:
        seq_ctx (SequenceContext): Input sequence context with packed sequences.
        shifts (int): Number of positions to shift. Use -1 for left shift (default).
            Only -1 is currently supported.

    Returns:
        SequenceContext: A new sequence context with shifted input_ids (and/or
            inputs_embeds). Positions at sequence boundaries are zeroed to prevent
            information leakage.

    Example:
        For packed sequences [1,2,3] and [4,5,6] with shifts=-1:
        Original input_ids:  [1, 2, 3, 4, 5, 6]
        Rolled input_ids:    [2, 3, 0, 5, 6, 0]
    """
    overrides: dict = {}

    # 当 inputs_embeds 已存在时，MTP 的未来 token 输入直接取滚动后的 inputs_embeds（见 MTPBlock._embed_future），
    # 无需再对 raw_input_ids 做 SP all_gather + roll；保留本地 input_ids 原样供下游读取且不触发额外通信。
    if seq_ctx.inputs_embeds is None:
        raw_input_ids = seq_ctx.raw_input_ids
        if raw_input_ids is not None:
            rolled = roll_packed_tensor(tensor=raw_input_ids, cu_seq_lens=seq_ctx.cu_seq_lens_q, shifts=shifts, dim=-1)
            overrides["raw_input_ids"] = rolled
            overrides["input_ids"] = seq_ctx.slice_sp_tokens(rolled, seq_dim=1)

    raw_inputs_embeds = seq_ctx.raw_inputs_embeds
    if raw_inputs_embeds is not None:
        rolled_e = roll_packed_tensor(
            tensor=raw_inputs_embeds, cu_seq_lens=seq_ctx.cu_seq_lens_q, shifts=shifts, dim=-2
        )
        overrides["raw_inputs_embeds"] = rolled_e
        overrides["inputs_embeds"] = seq_ctx.slice_sp_tokens(rolled_e, seq_dim=1)

    return seq_ctx.copy(**overrides)
