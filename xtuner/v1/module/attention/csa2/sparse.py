# Copyright (c) OpenMMLab. All rights reserved.
"""Sparse-attention core of the DeepSeek-V4.1 CSA² attention.

Every query attends to its sliding window and to the main-KV positions the indexer selected. The two key sets are
expressed as slot indices into one K/V tensor that concatenates the window KV and the main KV along the key axis, so
any backend that gathers by index can run the attention.
"""

import torch

from .config import CSA2SparseAttnBackend


def compact_cudnn_topk_indices(indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Stable-partition the valid (non ``-1``) slots of ``[rows, topk]``
    indices to the prefix and count them per row.

    Args:
        indices (torch.Tensor): Slot indices of shape ``[rows, topk]`` with ``-1`` for absent slots.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: Compacted ``int32`` indices of shape ``[rows, topk]`` and
        per-row valid counts of shape ``[rows]`` in ``int32``.
    """
    valid = indices != -1
    topk_length = valid.sum(dim=-1, dtype=torch.int32).contiguous()
    # Stable partition preserves valid-key order and multiplicity without a host sync.
    order = torch.argsort((~valid).to(torch.int32), dim=-1, stable=True)
    topk_idxs = indices.gather(-1, order).clamp_min(0).to(torch.int32).contiguous()
    return topk_idxs, topk_length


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


def torch_sparse_attention(
    query: torch.Tensor,
    kv: torch.Tensor,
    slots: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    *,
    row_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the gathered sparse attention in plain torch.

    A query whose slots are all absent puts its whole probability on the sink and returns zeros.

    Args:
        query (torch.Tensor): Queries of shape ``[batch, sequence, heads, head_dim]``.
        kv (torch.Tensor): Shared K/V of shape ``[batch, kv_length, head_dim]``; the same vector
            is the key and the value.
        slots (torch.Tensor): Slot indices of shape ``[batch, sequence, n_slots]`` with ``-1`` for
            absent slots.
        sinks (torch.Tensor): Per-head sink logits of shape ``[heads]``.
        scale (float): Multiplier of the query-key dot products.
        row_chunk (int): Queries gathered per chunk, bounding the gathered K/V memory.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The attention output of shape
        ``[batch, sequence, heads, head_dim]`` in the query dtype, and the natural-log
        log-sum-exp of the sink-extended softmax of shape ``[batch, sequence, heads]`` in FP32.
    """
    batch, sequence, heads, head_dim = query.shape
    if slots.dtype != torch.long:
        slots = slots.long()
    outputs = []
    log_sums = []
    for begin in range(0, sequence, row_chunk):
        chunk_slots = slots[:, begin : begin + row_chunk]
        valid = chunk_slots >= 0
        width = chunk_slots.shape[-1]
        gathered = kv.gather(1, chunk_slots.clamp_min(0).reshape(batch, -1, 1).expand(-1, -1, head_dim))
        keys = gathered.view(batch, -1, width, head_dim).float()
        logits = torch.einsum("bshd,bskd->bshk", query[:, begin : begin + row_chunk].float(), keys) * scale
        logits = logits.masked_fill(~valid.unsqueeze(2), float("-inf"))
        # One extra logit per head: the sink, whose value vector is zero.
        sink_logits = sinks.float().view(1, 1, heads, 1).expand(batch, logits.shape[1], heads, 1)
        logits = torch.cat((logits, sink_logits), dim=-1)
        log_sum = torch.logsumexp(logits, dim=-1)
        probabilities = torch.exp(logits - log_sum.unsqueeze(-1))
        outputs.append(torch.einsum("bshk,bskd->bshd", probabilities[..., :-1], keys).to(query.dtype))
        log_sums.append(log_sum)
    return torch.cat(outputs, dim=1), torch.cat(log_sums, dim=1)


def sparse_attention(
    query: torch.Tensor,
    kv: torch.Tensor,
    slots: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    *,
    backend: CSA2SparseAttnBackend,
    compacted_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
    valid_query_rows: torch.Tensor | None = None,
    has_invalid_query: bool | None = None,
    all_invalid_query: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the sparse attention with the requested backend.

    Args:
        query (torch.Tensor): Queries of shape ``[batch, sequence, heads, head_dim]``.
        kv (torch.Tensor): Shared K/V of shape ``[batch, kv_length, head_dim]``.
        slots (torch.Tensor): Slot indices of shape ``[batch, sequence, n_slots]``.
        sinks (torch.Tensor): Per-head sink logits of shape ``[heads]``.
        scale (float): Multiplier of the query-key dot products.
        backend (Literal["torch", "flash_mla_cudnn"]): Kernel of the attention core.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The attention output of shape
        ``[batch, sequence, heads, head_dim]`` and the sink-extended log-sum-exp of shape
        ``[batch, sequence, heads]``.

    A backend that is not wired up, or more than one row on a backend that runs one packed row at
    a time, raises ``NotImplementedError``.
    """
    if backend == "torch":
        return torch_sparse_attention(query, kv, slots, sinks, scale)
    if backend == "flash_mla_cudnn":
        return flash_mla_cudnn_sparse_attention(
            query,
            kv,
            slots,
            sinks,
            scale,
            compacted_topk=compacted_topk,
            valid_query_rows=valid_query_rows,
            has_invalid_query=has_invalid_query,
            all_invalid_query=all_invalid_query,
        )
    raise NotImplementedError(f"Unknown CSA2 sparse attention backend: {backend!r}")


def flash_mla_cudnn_sparse_attention(
    query: torch.Tensor,
    kv: torch.Tensor,
    slots: torch.Tensor,
    sinks: torch.Tensor,
    scale: float,
    *,
    compacted_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
    valid_query_rows: torch.Tensor | None = None,
    has_invalid_query: bool | None = None,
    all_invalid_query: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the attention core with FlashMLA's sparse prefill kernel and cuDNN's
    backward.

    The kernels take the released shape: BF16, one packed row, 64 heads of width 512 and a slot
    count that is a multiple of 128. Queries, K/V and slots are handed over as they are. The kernel
    reads ``-1`` as an absent slot, and a query without a single valid slot, a padded token, gets a
    zero output.

    Args:
        query (torch.Tensor): Queries of shape ``[1, sequence, heads, head_dim]``.
        kv (torch.Tensor): Shared K/V of shape ``[1, kv_length, head_dim]``.
        slots (torch.Tensor): Slot indices of shape ``[1, sequence, n_slots]``.
        sinks (torch.Tensor): Per-head sink logits of shape ``[heads]``.
        scale (float): Multiplier of the query-key dot products.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The same as :func:`torch_sparse_attention`; more than
        one row raises ``NotImplementedError``.
    """
    from xtuner.v1.ops.sparse_mla.flash_mla_cudnn import flash_mla_cudnn_sparse_mla

    batch = query.shape[0]
    if batch != 1:
        raise NotImplementedError("The flash_mla_cudnn backend of DeepSeek-V4.1 runs one packed row at a time")
    outputs = flash_mla_cudnn_sparse_mla(
        query[0],
        kv[0].unsqueeze(1),
        slots[0].unsqueeze(1),
        scale,
        query.shape[-1],
        attn_sink=sinks.float(),
        compacted_topk=compacted_topk,
        valid_query_rows=valid_query_rows,
        has_invalid_query=has_invalid_query,
        all_invalid_query=all_invalid_query,
    )
    return outputs.raw_output.unsqueeze(0), outputs.softmax_lse.unsqueeze(0)
