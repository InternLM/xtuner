# Copyright (c) OpenMMLab. All rights reserved.
"""Sparse-attention core of the DeepSeek-V4.1 CSA² attention.

Every query attends to its sliding window and to the main-KV positions the indexer selected. The two key sets are
expressed as slot indices into one K/V tensor that concatenates the window KV and the main KV along the key axis, so
any backend that gathers by index can run the attention.
"""

import torch

from xtuner.v1.ops.sparse_mla import SparseMLAOp, resolve_sparse_mla_op
from xtuner.v1.ops_core.base import use_hf_oracle

from .config import CSA2SparseAttnBackend


def plan_sparse_slots(
    *,
    token_valid: torch.Tensor,
    seq_ids: torch.Tensor | None,
    position_ids: torch.Tensor,
    positions: torch.Tensor,
    window_size: int,
    window_length: int,
    topk_indices: torch.Tensor | None,
    kv_token_valid: torch.Tensor | None = None,
    kv_seq_ids: torch.Tensor | None = None,
    pad_multiple: int = 128,
) -> torch.Tensor:
    """List the K/V slots every query attends to.

    The released slot order is kept: the window first, then the selected main-KV positions
    shifted past the window keys. Absent slots are ``-1``.

    Args:
        token_valid (torch.Tensor): Bool tensor of shape ``[batch, sequence]``; padded queries
            get no slot.
        seq_ids (torch.Tensor | None): Document IDs of shape ``[batch, sequence]``; a query never
            looks across a document boundary. ``None`` for unpacked sequences.
        position_ids (torch.Tensor): Document-local positions of shape ``[batch, sequence]``.
        positions (torch.Tensor): Global physical positions of shape ``[sequence]``: the first
            token of the row is at zero.
        window_size (int): Causal window width, including the query's own token.
        window_length (int): Number of window K/V rows of the row the queries are taken from: one
            per token of the row, the whole row under sequence parallelism whatever stretch of it
            the queries cover.
        topk_indices (torch.Tensor | None): Selected main-KV positions of shape
            ``[batch, sequence, index_topk]`` with ``-1`` for absent slots; ``None`` for a layer
            that attends to its window only. The K/V tensor puts the main KV after the window KV.
        kv_token_valid (torch.Tensor | None): Validity of the window K/V rows, of shape
            ``[batch, window_length]``; ``token_valid`` when the queries cover the whole row.
        kv_seq_ids (torch.Tensor | None): Document IDs of the window K/V rows, of shape
            ``[batch, window_length]``; ``seq_ids`` when the queries cover the whole row.
        pad_multiple (int): The slot count per query is padded to a multiple of this. The sparse
            prefill kernel of FlashMLA reads the slots in blocks of 128.

    Returns:
        torch.Tensor: Slot indices of shape ``[batch, sequence, padded_slots]`` with ``-1`` for
        absent or padded slots.
    """
    batch, sequence = token_valid.shape
    if kv_token_valid is None:
        kv_token_valid = token_valid
    if kv_seq_ids is None and seq_ids is not None:
        kv_seq_ids = seq_ids
    starts = (positions - window_size + 1).clamp_min(0).expand(batch, -1)
    if seq_ids is not None:
        starts = torch.maximum(starts, positions.unsqueeze(0) - position_ids)
    slots = starts.unsqueeze(-1) + torch.arange(min(window_length, window_size), device=positions.device)
    visible = (slots <= positions.view(1, -1, 1)) & (slots < window_length)
    safe_slots = slots.clamp_max(window_length - 1)
    visible = visible & kv_token_valid.gather(1, safe_slots.flatten(1)).view_as(slots)
    if seq_ids is not None:
        assert kv_seq_ids is not None
        key_seq_ids = kv_seq_ids.gather(1, safe_slots.flatten(1)).view_as(slots)
        visible = visible & (key_seq_ids == seq_ids.unsqueeze(-1))
    indices = torch.where(visible, slots, -1)
    if topk_indices is not None:
        # Main-KV rows follow the window rows in the K/V tensor.
        indices = torch.cat((indices, torch.where(topk_indices >= 0, topk_indices + window_length, -1)), dim=-1)
    indices = indices.masked_fill(~token_valid.unsqueeze(-1), -1)
    return torch.nn.functional.pad(indices, (0, -indices.shape[-1] % pad_multiple), value=-1)


def sparse_attention(
    query: torch.Tensor,
    kv: torch.Tensor,
    slots: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    *,
    backend: CSA2SparseAttnBackend = "torch",
    op: SparseMLAOp | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the sparse attention with a pre-resolved op or the requested backend.

    Args:
        query (torch.Tensor): Queries of shape ``[batch, sequence, heads, head_dim]``.
        kv (torch.Tensor): Shared K/V of shape ``[batch, kv_length, head_dim]``.
        slots (torch.Tensor): Slot indices of shape ``[batch, sequence, n_slots]``.
        sinks (torch.Tensor): Per-head sink logits of shape ``[heads]``.
        scale (float): Multiplier of the query-key dot products.
        backend (Literal["torch", "flash_mla_cudnn"]): Kernel of the attention core when ``op`` is ``None``.
        op (SparseMLAOp | None): Pre-resolved sparse MLA op (preferred hot-path entry from ``CSA2Attention``).

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The attention output of shape
        ``[batch, sequence, heads, head_dim]`` and the sink-extended log-sum-exp of shape
        ``[batch, sequence, heads]``.

    A backend that is not wired up, or more than one row on a backend that runs one packed row at
    a time, raises ``NotImplementedError``.
    """
    batch = query.shape[0]
    if op is None:
        if backend not in ("torch", "flash_mla_cudnn"):
            raise NotImplementedError(f"Unknown CSA2 sparse attention backend: {backend!r}")
        if batch != 1 and backend != "torch" and not use_hf_oracle():
            raise NotImplementedError("The flash_mla_cudnn backend of DeepSeek-V4.1 runs one packed row at a time")
        if batch == 0:
            return query.new_empty(query.shape), torch.empty(query.shape[:3], device=query.device, dtype=torch.float32)
        op = resolve_sparse_mla_op(backend, device=query.device, with_sink=True)
    else:
        if batch != 1 and op.name != "torch":
            raise NotImplementedError("The flash_mla_cudnn backend of DeepSeek-V4.1 runs one packed row at a time")
        if batch == 0:
            return query.new_empty(query.shape), torch.empty(query.shape[:3], device=query.device, dtype=torch.float32)

    sink_fp32 = sinks.float()
    head_dim = query.shape[-1]
    if batch == 1:
        outputs = op(query[0], kv[0].unsqueeze(1), slots[0].unsqueeze(1), scale, head_dim, attn_sink=sink_fp32)
        return outputs.raw_output.unsqueeze(0), outputs.softmax_lse.unsqueeze(0)

    raw_outputs: list[torch.Tensor] = []
    softmax_lses: list[torch.Tensor] = []
    for b in range(batch):
        outputs = op(query[b], kv[b].unsqueeze(1), slots[b].unsqueeze(1), scale, head_dim, attn_sink=sink_fp32)
        raw_outputs.append(outputs.raw_output)
        softmax_lses.append(outputs.softmax_lse)
    return torch.stack(raw_outputs, dim=0), torch.stack(softmax_lses, dim=0)
