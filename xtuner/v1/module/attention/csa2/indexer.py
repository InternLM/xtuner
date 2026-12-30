# Copyright (c) OpenMMLab. All rights reserved.
"""Frozen indexer and hierarchical position selection of the DeepSeek-V4.1 CSA²
attention."""

import math
from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from xtuner.v1.module.attention.csa2.compressor import linear_as_input
from xtuner.v1.module.attention.csa2.config import CSA2Config
from xtuner.v1.module.attention.csa2.rope import apply_tail_rope
from xtuner.v1.module.attention.csa2.state import CSA2State
from xtuner.v1.module.linear import build_linear
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.ops.csa2_indexer_triton import can_use_triton_mqa_logits, fused_bf16_mqa_logits
from xtuner.v1.ops.kv_cache_quant import quantize_cache


def indexer_scores(
    queries: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    allowed: torch.Tensor,
    *,
    match_fused_indexer: bool = False,
) -> torch.Tensor:
    """Score query rows against key positions with the released formula.

    Args:
        queries (torch.Tensor): Indexer queries of shape ``[1, n_queries, heads, head_dim]``.
        keys (torch.Tensor): Indexer keys of shape ``[1, n_keys, head_dim]``.
        weights (torch.Tensor): Per-head weights of shape ``[1, n_queries, heads]``.
        allowed (torch.Tensor): Bool visibility of shape ``[n_queries, n_keys]``.
        match_fused_indexer (bool): Match the fused indexer's key tile and FP32 head reduction
            for 8, 16, 32 or 64 BF16 heads. Other shapes and dtypes retain the PyTorch reduction.

    Returns:
        torch.Tensor: Scores of shape ``[1, n_queries, n_keys]``, ``-inf`` where not allowed.
    """
    fused = (
        match_fused_indexer
        and queries.dtype == keys.dtype == weights.dtype == torch.bfloat16
        and queries.size(2) in (8, 16, 32, 64)
    )
    # A partial key tile can change the BF16 GEMM. Restore the document width *before*
    # selection, since top-k breaks ties differently on an extended row.
    width = keys.size(1)
    if fused and width % 128:
        keys = F.pad(keys, (0, 0, 0, -width % 128))
    scores = torch.einsum("bshd,btd->bsht", queries, keys)
    if keys.size(1) != width:
        scores = scores[..., :width]
    scores = scores.relu() * weights.unsqueeze(-1)
    scores = _fused_head_sum(scores) if fused else scores.sum(dim=2)
    return scores.masked_fill(~allowed, float("-inf"))


def _fused_head_sum(per_head: torch.Tensor) -> torch.Tensor:
    """Match the four-lane reduction of the AutoModel TileLang indexer."""
    # A one-ULP change at the BF16 cutoff can replace a key in the top-k. Each lane owns a
    # pair per eight heads, accumulating all first elements before all second elements.
    groups = per_head.split(8, dim=2)
    lanes = torch.zeros_like(groups[0][:, :, ::2], dtype=torch.float32)
    for offset in (0, 1):
        for group in groups:
            lanes.add_(group[:, :, offset::2])
    # The warp reduction uses XOR offsets 2 then 1. Round only its final result to BF16.
    a, b, c, d = lanes.unbind(dim=2)
    return ((a + c) + (b + d)).to(per_head.dtype)


def select_candidate_blocks(
    scores: torch.Tensor, visible_lengths: torch.Tensor, *, topk_blocks: int, block_size: int
) -> torch.Tensor:
    """Keep the highest-scoring blocks and always the latest visible block.

    Args:
        scores (torch.Tensor): Scores of shape ``[1, n_queries, n_keys]``.
        visible_lengths (torch.Tensor): Number of visible keys per query, shape
            ``[1, n_queries, 1]``.
        topk_blocks (int): Maximum number of blocks kept per query.
        block_size (int): Keys per block.

    Returns:
        torch.Tensor: Bool mask of shape ``[1, n_queries, ceil(n_keys / block_size)]``.
    """
    width = scores.shape[-1]
    block_scores = torch.nn.functional.pad(scores, (0, -width % block_size), value=float("-inf"))
    block_scores = block_scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    last_block = (visible_lengths - 1) // block_size
    block_ids = torch.arange(block_scores.shape[-1], device=scores.device)
    block_scores = block_scores.masked_fill(block_ids == last_block, float("inf"))
    selected = block_scores.topk(min(topk_blocks, block_scores.shape[-1]), dim=-1)
    keep = torch.zeros_like(block_scores, dtype=torch.bool)
    return keep.scatter(-1, selected.indices, selected.values > float("-inf"))


def select_topk(scores: torch.Tensor, key_ids: torch.Tensor, topk: int) -> torch.Tensor:
    """Select the ``topk`` highest-scoring keys of every query row.

    Args:
        scores (torch.Tensor): Scores of shape ``[1, n_queries, n_keys]``.
        key_ids (torch.Tensor): Global position of every key column, shape ``[n_keys]``.
        topk (int): Number of keys to select.

    Returns:
        torch.Tensor: Selected global key positions of shape ``[1, n_queries, min(topk, n_keys)]``,
        ascending, ``-1`` where no key was visible.
    """
    chosen = scores.topk(min(topk, key_ids.numel()), dim=-1, sorted=False).indices
    ordered = chosen.sort(-1).values
    valid = torch.isfinite(scores.gather(-1, ordered))
    return torch.where(valid, key_ids[ordered], torch.full_like(ordered, -1))


class CSA2Indexer(nn.Module):
    """Frozen indexer of one Full or Reindex layer.

    The module never trains: the hard top-k gives the language-model loss no gradient, and the
    released checkpoint ships without indexer distillation.

    Args:
        hidden_size (int): Model hidden size.
        config (CSA2Config): CSA² configuration of the stack.
        layer_idx (int): Index of the decoder layer that owns the indexer.
    """

    def __init__(self, hidden_size: int, config: CSA2Config, *, layer_idx: int) -> None:
        super().__init__()
        self.owns_keys = layer_idx in config.kv_source_layer_ids
        self.is_candidate_source = layer_idx == config.candidate_source_layer_id
        self.uses_candidates = 0 <= config.candidate_source_layer_id < layer_idx
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk = config.index_topk
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        self.wq_b = build_linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.weights_proj = build_linear(hidden_size, self.num_heads, bias=False)
        if self.owns_keys:
            self.wk = build_linear(config.head_dim, self.head_dim, bias=False)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.requires_grad_(False)

    @torch.compiler.disable
    @torch.no_grad()
    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        query_latent: torch.Tensor,
        latent: torch.Tensor | None,
        angles: torch.Tensor,
        compressed_angles: torch.Tensor,
        state: CSA2State,
        positions: torch.Tensor,
        offsets: tuple[int, ...],
        query_start: int = 0,
        projection_rows: int | None = None,
        match_fused_indexer: bool = False,
    ) -> CSA2State:
        """Publish the index keys of a Full layer, then replace the selection.

        Args:
            hidden_states (torch.Tensor): Tensor of shape ``[batch, sequence, hidden_size]``.
            query_latent (torch.Tensor): Query bottleneck of shape ``[batch, sequence, q_lora_rank]``.
            latent (torch.Tensor | None): Unrotated main KV of shape ``[batch, main_width, head_dim]``,
                required when this layer owns the keys.
            angles (torch.Tensor): Rotary angles of shape ``[batch, sequence, rotary_pairs]``.
            compressed_angles (torch.Tensor): Rotary angles of the main-KV positions of shape
                ``[batch, main_width, rotary_pairs]``.
            state (CSA2State): State published by the preceding layers.
            positions (torch.Tensor): Physical positions of the queries on the row, of shape
                ``[sequence]``.
            offsets (tuple[int, ...]): Cumulative starts of the documents, padding excluded.
            projection_rows (int | None): Optional unsharded row count for query and weight projections.
                Extra rows are discarded before quantization and selection.
            match_fused_indexer (bool): Match the fused BF16 indexer when comparing to AutoModel.
            query_start (int): Position of the first query on the row. Under sequence parallelism
                the keys, the document offsets and the validity cover the whole row and the rank
                scores the queries of its own stretch of every document; the selection of a query
                is the same as if one rank held the row.

        Returns:
            CSA2State: The state with the index keys this layer produced (or reused) and the new
            selection. The compressed KV is passed through untouched.

        A Reindex layer that has no keys or candidate pool to reuse, or a document that does not
        start on a compression-group boundary, raises ``ValueError``.
        """
        if offsets is None:
            raise ValueError("The CSA2 indexer requires the document offsets of the packed row")
        keys = state.index_keys
        if self.owns_keys:
            if latent is None:
                raise ValueError("A Full CSA2 layer must provide its unrotated main KV")
            keys = apply_tail_rope(self.k_norm(linear_as_input(self.wk, latent)), compressed_angles)
            keys = quantize_cache(keys, format="mxfp4", block_size=32)
        if keys is None:
            raise ValueError("A Reindex CSA2 layer requires index keys from a preceding Full layer")
        batch, sequence, _ = hidden_states.shape
        if batch != 1:
            raise NotImplementedError(f"CSA² takes one row at a time, got a batch of {batch}")
        width = keys.shape[1]
        ratio = state.compression_ratio
        candidates = state.candidates
        block_count = math.ceil(width / self.candidate_block_size)
        if self.uses_candidates and (candidates is None or candidates.shape != (batch, sequence, block_count)):
            raise ValueError("A hierarchical Reindex layer requires a candidate pool from its source layer")
        indices = torch.full(
            (batch, sequence, min(self.topk, width)), -1, dtype=torch.long, device=hidden_states.device
        )
        if width == 0:
            if self.is_candidate_source:
                candidates = torch.zeros(batch, sequence, 0, dtype=torch.bool, device=hidden_states.device)
            return replace(state, index_keys=keys, topk_indices=indices, candidates=candidates)
        if projection_rows is not None and projection_rows > sequence:
            padding = (0, 0, 0, projection_rows - sequence)
            query_latent = F.pad(query_latent, padding)
            hidden_states = F.pad(hidden_states, padding)
        queries = self.wq_b(query_latent)[:, :sequence].unflatten(-1, (self.num_heads, self.head_dim))
        queries = quantize_cache(apply_tail_rope(queries, angles), format="mxfp4", block_size=32)
        weights = linear_as_input(self.weights_proj, hidden_states)[:, :sequence]
        weights = weights * (self.head_dim**-0.5 * self.num_heads**-0.5)
        if self.is_candidate_source:
            candidates = torch.zeros(batch, sequence, block_count, dtype=torch.bool, device=hidden_states.device)
        # Only real tokens are queries. On an aligned row the padding that follows a document closes
        # its span; counting it would widen the score tensor and change how top-k breaks ties.
        assert state.token_valid is not None
        row_valid = state.row_token_valid if state.row_token_valid is not None else state.token_valid
        real_prefix = torch.cat((row_valid.new_zeros(1, dtype=torch.long), row_valid[0].cumsum(0)))
        real_before = [int(count) for count in real_prefix.tolist()]
        use_triton = can_use_triton_mqa_logits(queries, keys, weights, match_fused_indexer=match_fused_indexer)
        for begin, end in zip(offsets[:-1], offsets[1:]):
            end = begin + real_before[end] - real_before[begin]
            key_begin, key_end = begin // ratio, end // ratio
            if key_begin * ratio != begin or key_end < key_begin:
                raise ValueError(
                    f"Document starting at token {begin} is not aligned to compression groups of {ratio} tokens"
                )
            if key_end == key_begin:
                continue
            # The queries of this rank's stretch of the document.
            first, last = max(begin, query_start), min(end, query_start + sequence)
            if last <= first:
                continue
            key_ids = torch.arange(key_begin, key_end, device=hidden_states.device)
            document_keys = keys[:, key_begin:key_end]
            document_valid = None
            if state.compressed_valid is not None:
                document_valid = state.compressed_valid[:, key_begin:key_end]
            # Keep the whole document key width: top-k tie-breaking depends on it. Only the query
            # axis is tiled, bounding the score storage on long documents.
            if use_triton:
                # Fused Triton never materializes [tile, H, K] in HBM; [tile, K] BF16 is 32x smaller.
                tile = max(256, min(1024, 32 * 1024 * 1024 // key_ids.numel()))
            else:
                tile = max(128, 1024 * 1024 // key_ids.numel())
            for query_begin in range(first, last, tile):
                query_end = min(query_begin + tile, last)
                local = slice(query_begin - query_start, query_end - query_start)
                visible = (positions[local] + 1) // ratio
                if use_triton:
                    cand_slice = None
                    if self.uses_candidates:
                        assert candidates is not None, "checked above for a consumer of the candidate pool"
                        cand_slice = candidates[0, local]
                    scores = fused_bf16_mqa_logits(
                        queries[:, local],
                        document_keys,
                        weights[:, local],
                        visible - key_begin,
                        doc_valid=document_valid,
                        candidates=cand_slice,
                        candidate_block_size=self.candidate_block_size,
                    )
                else:
                    allowed = key_ids.unsqueeze(0) < visible.unsqueeze(1)
                    if document_valid is not None:
                        allowed = allowed & document_valid.unsqueeze(1)
                    scores = indexer_scores(
                        queries[:, local],
                        document_keys,
                        weights[:, local],
                        allowed,
                        match_fused_indexer=match_fused_indexer,
                    )
                if self.is_candidate_source:
                    assert candidates is not None, "allocated above for the candidate source"
                    block_visible = torch.isfinite(scores).sum(-1, keepdim=True)
                    keep = select_candidate_blocks(
                        scores,
                        block_visible,
                        topk_blocks=self.candidate_topk_blocks,
                        block_size=self.candidate_block_size,
                    )
                    candidates[0, local, : keep.shape[-1]] = keep[0]
                elif self.uses_candidates and not use_triton:
                    assert candidates is not None, "checked above for a consumer of the candidate pool"
                    block_ids = torch.arange(key_ids.numel(), device=hidden_states.device)
                    block_ids = block_ids // self.candidate_block_size
                    keep = candidates[0, local][:, block_ids]
                    scores = scores.masked_fill(~keep.unsqueeze(0), float("-inf"))
                chosen = select_topk(scores, key_ids, self.topk)
                indices[0, local, : chosen.shape[-1]] = chosen[0]
        return replace(state, index_keys=keys, topk_indices=indices, candidates=candidates)
