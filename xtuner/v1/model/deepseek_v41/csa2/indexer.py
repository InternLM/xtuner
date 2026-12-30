# Copyright (c) OpenMMLab. All rights reserved.
"""Frozen indexer and hierarchical position selection of the DeepSeek-V4.1 CSA²
attention."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from xtuner.v1.model.core.runtime_compile import reuse_during_recompute
from xtuner.v1.module.linear import build_linear
from xtuner.v1.module.rms_norm import RMSNorm
from xtuner.v1.ops.base import OpBackendConfig

from ..ops import quantize_cache, quantize_fp8_ue8m0
from .compressor import linear_as_input
from .config import CSA2Config
from .rope import apply_tail_rope
from .sequence import CSA2Carry, CSA2StaticMeta


def indexer_scores(
    queries: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    allowed: torch.Tensor,
    *,
    match_fused_indexer: bool = False,
    fp32_scores: bool = False,
) -> torch.Tensor:
    """Score query rows against key positions with the released formula.

    Args:
        queries (torch.Tensor): Indexer queries of shape ``[1, n_queries, heads, head_dim]``.
        keys (torch.Tensor): Indexer keys of shape ``[1, n_keys, head_dim]``.
        weights (torch.Tensor): Per-head weights of shape ``[1, n_queries, heads]``.
        allowed (torch.Tensor): Bool visibility of shape ``[n_queries, n_keys]``.
        match_fused_indexer (bool): Match the fused indexer's key tile and FP32 head reduction
            for 8, 16, 32 or 64 BF16 heads. Other shapes and dtypes retain the PyTorch reduction.
        fp32_scores (bool): Accumulate dot products and head reductions in FP32 to match LMDeploy
            Hopper FP8 WGMMA / ``fp8_index`` MQA scoring.

    Returns:
        torch.Tensor: Scores of shape ``[1, n_queries, n_keys]``, ``-inf`` where not allowed.
    """
    if fp32_scores:
        scores = torch.einsum("bshd,btd->bsht", queries.float(), keys.float())
        scores = (scores.relu() * weights.float().unsqueeze(-1)).sum(dim=2)
        return scores.masked_fill(~allowed, float("-inf"))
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


@torch.no_grad()
def _csa2_select_indices(
    indexer: "CSA2Indexer",
    hidden_states: torch.Tensor,
    *,
    query_latent: torch.Tensor,
    latent: torch.Tensor | None,
    angles: torch.Tensor,
    compressed_angles: torch.Tensor,
    static_meta: CSA2StaticMeta,
    carry: CSA2Carry,
    positions: torch.Tensor,
    offsets: tuple[int, ...],
    query_start: int = 0,
    projection_rows: int | None = None,
    match_fused_indexer: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Compute frozen CSA² index keys, top-k positions, and optional candidate
    pool.

    Module-level stable callable passed to ``reuse_during_recompute`` so reentrant activation
    checkpointing matches the same bucket key on replay and caches only newly produced no-grad
    tensors ``(new_keys, indices, new_candidates)`` while keeping gradient-carrying
    ``CSA2Carry.compressed_kv`` and upstream checkpoint outputs outside the replay cache.
    """
    if offsets is None:
        raise ValueError("The CSA2 indexer requires the document offsets of the packed row")
    keys = carry.index_keys
    if indexer.owns_keys:
        if latent is None:
            raise ValueError("A Full CSA2 layer must provide its unrotated main KV")
        keys = apply_tail_rope(indexer.k_norm(linear_as_input(indexer.wk, latent)), compressed_angles)
        if indexer.cache_quant_profile == "lmdeploy_sm90":
            keys = quantize_fp8_ue8m0(keys, block_size=indexer.head_dim, amax_min=1e-4)
        else:
            keys = quantize_cache(keys, format="mxfp4", block_size=32)
    if keys is None:
        raise ValueError("A Reindex CSA2 layer requires index keys from a preceding Full layer")
    batch, sequence, _ = hidden_states.shape
    if batch != 1:
        raise NotImplementedError(f"CSA² takes one row at a time, got a batch of {batch}")
    width = keys.shape[1]
    ratio = indexer.compression_ratio
    candidates = carry.candidates
    block_count = math.ceil(width / indexer.candidate_block_size)
    if indexer.uses_candidates and (candidates is None or candidates.shape != (batch, sequence, block_count)):
        raise ValueError("A hierarchical Reindex layer requires a candidate pool from its source layer")
    indices = torch.full(
        (batch, sequence, min(indexer.topk, width)), -1, dtype=torch.long, device=hidden_states.device
    )
    if width == 0:
        if indexer.is_candidate_source:
            candidates = torch.zeros(batch, sequence, 0, dtype=torch.bool, device=hidden_states.device)
        return (
            keys if indexer.owns_keys else None,
            indices,
            candidates if indexer.is_candidate_source else None,
        )
    if projection_rows is not None and projection_rows > sequence:
        padding = (0, 0, 0, projection_rows - sequence)
        query_latent = F.pad(query_latent, padding)
        hidden_states = F.pad(hidden_states, padding)
    queries = indexer.wq_b(query_latent)[:, :sequence].unflatten(-1, (indexer.num_heads, indexer.head_dim))
    rotated_queries = apply_tail_rope(queries, angles)
    if indexer.cache_quant_profile == "lmdeploy_sm90":
        queries = quantize_fp8_ue8m0(rotated_queries, block_size=indexer.head_dim, amax_min=1e-6)
    else:
        queries = quantize_cache(rotated_queries, format="mxfp4", block_size=32)
    weights = linear_as_input(indexer.weights_proj, hidden_states)[:, :sequence]
    weights = weights * (indexer.head_dim**-0.5 * indexer.num_heads**-0.5)
    if indexer.is_candidate_source:
        candidates = torch.zeros(batch, sequence, block_count, dtype=torch.bool, device=hidden_states.device)
    # 生产路径已由 CSA2StaticMeta.doc_spans 在 CPU 预填，零 cumsum / 零 .tolist() 同步；
    # 仅外部单测直接构造且未提供 doc_spans 时按 offsets 推导兜底。
    doc_spans = static_meta.doc_spans if static_meta.doc_spans is not None else tuple(zip(offsets[:-1], offsets[1:]))
    for begin, end in doc_spans:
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
        if carry.compressed_valid is not None:
            document_valid = carry.compressed_valid[:, key_begin:key_end]
        # Keep the whole document key width: top-k tie-breaking depends on it. Only the query
        # axis is tiled, bounding the score storage on long documents.
        tile = max(128, 1024 * 1024 // key_ids.numel())
        for query_begin in range(first, last, tile):
            query_end = min(query_begin + tile, last)
            local = slice(query_begin - query_start, query_end - query_start)
            visible = (positions[local] + 1) // ratio
            allowed = key_ids.unsqueeze(0) < visible.unsqueeze(1)
            if document_valid is not None:
                allowed = allowed & document_valid.unsqueeze(1)
            scores = indexer_scores(
                queries[:, local],
                document_keys,
                weights[:, local],
                allowed,
                match_fused_indexer=match_fused_indexer,
                fp32_scores=(indexer.cache_quant_profile == "lmdeploy_sm90"),
            )
            if indexer.is_candidate_source:
                assert candidates is not None, "allocated above for the candidate source"
                block_visible = torch.isfinite(scores).sum(-1, keepdim=True)
                keep = select_candidate_blocks(
                    scores,
                    block_visible,
                    topk_blocks=indexer.candidate_topk_blocks,
                    block_size=indexer.candidate_block_size,
                )
                candidates[0, local, : keep.shape[-1]] = keep[0]
            elif indexer.uses_candidates:
                assert candidates is not None, "checked above for a consumer of the candidate pool"
                block_ids = torch.arange(key_ids.numel(), device=hidden_states.device)
                block_ids = block_ids // indexer.candidate_block_size
                keep = candidates[0, local][:, block_ids]
                scores = scores.masked_fill(~keep.unsqueeze(0), float("-inf"))
            chosen = select_topk(scores, key_ids, indexer.topk)
            indices[0, local, : chosen.shape[-1]] = chosen[0]
    return (
        keys if indexer.owns_keys else None,
        indices,
        candidates if indexer.is_candidate_source else None,
    )


class CSA2Indexer(nn.Module):
    """Frozen indexer of one Full or Reindex layer.

    The module never trains: the hard top-k gives the language-model loss no gradient, and the
    released checkpoint ships without indexer distillation.

    Args:
        hidden_size (int): Model hidden size.
        config (CSA2Config): CSA² configuration of the stack.
        layer_idx (int): Index of the decoder layer that owns the indexer.
    """

    def __init__(
        self,
        hidden_size: int,
        config: CSA2Config,
        *,
        layer_idx: int,
        op_cfg: OpBackendConfig | None = None,
    ) -> None:
        super().__init__()
        self.owns_keys = layer_idx in config.kv_source_layer_ids
        self.is_candidate_source = layer_idx == config.candidate_source_layer_id
        self.uses_candidates = 0 <= config.candidate_source_layer_id < layer_idx
        self.compression_ratio = config.compress_ratios[layer_idx]
        self.num_heads = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.topk = config.index_topk
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        self.cache_quant_profile = config.cache_quant_profile
        self.wq_b = build_linear(config.q_lora_rank, self.num_heads * self.head_dim, bias=False)
        self.weights_proj = build_linear(hidden_size, self.num_heads, bias=False)
        if self.owns_keys:
            self.wk = build_linear(config.head_dim, self.head_dim, bias=False)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, op_cfg=op_cfg)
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
        static_meta: CSA2StaticMeta,
        carry: CSA2Carry,
        positions: torch.Tensor,
        offsets: tuple[int, ...],
        query_start: int = 0,
        projection_rows: int | None = None,
        match_fused_indexer: bool = False,
    ) -> CSA2Carry:
        """Publish the index keys of a Full layer, then replace the selection.

        Args:
            hidden_states (torch.Tensor): Tensor of shape ``[batch, sequence, hidden_size]``.
            query_latent (torch.Tensor): Query bottleneck of shape ``[batch, sequence, q_lora_rank]``.
            latent (torch.Tensor | None): Unrotated main KV of shape ``[batch, main_width, head_dim]``,
                required when this layer owns the keys.
            angles (torch.Tensor): Rotary angles of shape ``[batch, sequence, rotary_pairs]``.
            compressed_angles (torch.Tensor): Rotary angles of the main-KV positions of shape
                ``[batch, main_width, rotary_pairs]``.
            static_meta (CSA2StaticMeta): Read-only per-forward metadata of the row.
            carry (CSA2Carry): Tensor payload published by the preceding layers.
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
            CSA2Carry: The carry with the index keys this layer produced (or reused) and the new
            selection. The compressed KV is passed through untouched.

        A Reindex layer that has no keys or candidate pool to reuse, or a document that does not
        start on a compression-group boundary, raises ``ValueError``.
        """
        new_keys, indices, new_candidates = reuse_during_recompute(
            _csa2_select_indices,
            self,
            hidden_states,
            query_latent=query_latent,
            latent=latent,
            angles=angles,
            compressed_angles=compressed_angles,
            static_meta=static_meta,
            carry=carry,
            positions=positions,
            offsets=offsets,
            query_start=query_start,
            projection_rows=projection_rows,
            match_fused_indexer=match_fused_indexer,
        )
        # 须返回独立 Tensor 视图（detach），避免 PyTorch reentrant CheckpointFunction.apply 原地给
        # 缓存帧内的 new_keys 挂上 grad_fn 引发反向重算自环，同时切断上游 checkpoint 在 index_keys 上的伪梯度边。
        if new_keys is not None:
            index_keys: torch.Tensor | None = new_keys.detach()
        elif carry.index_keys is not None and carry.index_keys.requires_grad:
            index_keys = carry.index_keys.detach()
        else:
            index_keys = carry.index_keys
        candidates = new_candidates if new_candidates is not None else carry.candidates
        return CSA2Carry(
            compressed_kv=carry.compressed_kv,
            index_keys=index_keys,
            compressed_valid=carry.compressed_valid,
            topk_indices=indices,
            candidates=candidates,
        )
