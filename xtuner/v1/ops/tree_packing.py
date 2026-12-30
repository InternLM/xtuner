# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch.nn.attention.flex_attention import BlockMask


DEFAULT_BLOCK_SIZE = 128
DEFAULT_FALLBACK_COMPRESSION_RATIO = 1.15


def build_tree_block_mask_from_meta(meta: TreeAttentionMeta, block_size: int = DEFAULT_BLOCK_SIZE) -> BlockMask:
    """Build an exact FlexAttention ``BlockMask`` from Segment-Euler tree
    metadata.

    Token ``q`` attends to token ``kv`` iff
    ``(q_idx >= kv_idx) & (tok_tin[q_idx] >= tok_tin[kv_idx]) & (tok_tin[q_idx] < tok_tout[kv_idx])``.
    Only per-tile Euler extrema are combined, so construction stays ``O((L / block_size) ** 2)``.
    ``kernel_options`` is intentionally left unset (never ``ROWS_GUARANTEED_SAFE=True``).

    Args:
        meta (TreeAttentionMeta): Tree metadata produced by :func:`pack_samples_to_tree` (or
            produced/merged by :meth:`SequenceContext.cat` / ``split``).
        block_size (int): Tile size for both queries and keys. Defaults to 128.

    Returns:
        BlockMask: Sparse mask with partial/full block tables, ``mask_mod`` and backward
        ``q``-blocks precomputed.
    """
    tin = meta.tok_tin.to(dtype=torch.int32)
    tout = meta.tok_tout.to(dtype=torch.int32)
    seq_len = tin.numel()
    if seq_len == 0:
        raise ValueError("tree meta must not be empty")
    num_blocks = (seq_len + block_size - 1) // block_size
    padded_len = num_blocks * block_size
    if padded_len > seq_len:
        extra = torch.arange(seq_len, padded_len, dtype=torch.int32, device=tin.device)
        pad_base = meta.num_segments + meta.num_padding
        tin = torch.cat([tin, (pad_base + extra).to(torch.int32)], dim=0)
        tout = torch.cat([tout, (pad_base + extra + 1).to(torch.int32)], dim=0)

    tin_tiles = tin.view(num_blocks, block_size)
    tout_tiles = tout.view(num_blocks, block_size)
    q_tin_min = tin_tiles.amin(dim=-1).unsqueeze(1)
    q_tin_max = tin_tiles.amax(dim=-1).unsqueeze(1)
    kv_tin_min = tin_tiles.amin(dim=-1).unsqueeze(0)
    kv_tin_max = tin_tiles.amax(dim=-1).unsqueeze(0)
    kv_tout_min = tout_tiles.amin(dim=-1).unsqueeze(0)
    kv_tout_max = tout_tiles.amax(dim=-1).unsqueeze(0)

    blk_idx = torch.arange(num_blocks, dtype=torch.int32, device=tin.device)
    q_blk = blk_idx.unsqueeze(1)
    kv_blk = blk_idx.unsqueeze(0)
    lower_tri = q_blk > kv_blk
    full_2d = lower_tri & (q_tin_min >= kv_tin_max) & (q_tin_max < kv_tout_min)
    any_2d = (q_blk == kv_blk) | (lower_tri & (q_tin_max >= kv_tin_min) & (q_tin_min < kv_tout_max))
    part_2d = any_2d & (~full_2d)

    def _dense_to_ordered(dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        dense_i32 = dense.to(torch.int32)
        num_blocks_in_row = dense_i32.sum(dim=-1).to(torch.int32)
        col_indices = torch.argsort(dense_i32, dim=-1, descending=True, stable=True).to(torch.int32)
        return num_blocks_in_row.unsqueeze(0).unsqueeze(0), col_indices.unsqueeze(0).unsqueeze(0)

    partial_num, partial_idx = _dense_to_ordered(part_2d)
    full_num, full_idx = _dense_to_ordered(full_2d)

    def tree_segment_mask_mod(b, h, q_idx, kv_idx):
        t_q = tin[q_idx]
        return (q_idx >= kv_idx) & (t_q >= tin[kv_idx]) & (t_q < tout[kv_idx])

    return BlockMask.from_kv_blocks(
        kv_num_blocks=partial_num,
        kv_indices=partial_idx,
        full_kv_num_blocks=full_num,
        full_kv_indices=full_idx,
        BLOCK_SIZE=block_size,
        mask_mod=tree_segment_mask_mod,
        seq_lengths=(seq_len, seq_len),
        compute_q_blocks=True,  # type: ignore[call-arg]
    )


def eager_tree_attention_from_meta(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    meta: TreeAttentionMeta,
    softmax_scale: float | None = None,
) -> torch.Tensor:
    """Dense FP32-softmax tree attention using Segment-Euler ``(tok_tin,
    tok_tout)``.

    Args:
        q (torch.Tensor): Query states ``(b, num_q_heads, seq_len, head_dim)``.
        k (torch.Tensor): Key states ``(b, num_kv_heads, seq_len, head_dim)``.
        v (torch.Tensor): Value states ``(b, num_kv_heads, seq_len, head_dim)``.
        meta (TreeAttentionMeta): Level-order tree metadata.
        softmax_scale (float | None): Attention scale; defaults to ``head_dim ** -0.5``.

    Returns:
        torch.Tensor: Output ``(b, seq_len, num_q_heads, head_dim)``.
    """
    num_q_heads = q.size(1)
    num_kv_heads = k.size(1)
    if num_kv_heads != num_q_heads:
        if num_q_heads % num_kv_heads != 0:
            raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        n_rep = num_q_heads // num_kv_heads
        k = k.repeat_interleave(n_rep, dim=1)
        v = v.repeat_interleave(n_rep, dim=1)
    seq_len = q.size(-2)
    if meta.num_tokens != seq_len:
        raise ValueError(f"tree meta length ({meta.num_tokens}) must match seq_len ({seq_len})")
    if softmax_scale is None:
        softmax_scale = q.size(-1) ** -0.5
    tin = meta.tok_tin.to(device=q.device, dtype=torch.long)
    tout = meta.tok_tout.to(device=q.device, dtype=torch.long)
    idx = torch.arange(seq_len, device=q.device)
    t_q = tin.unsqueeze(1)
    allow = (idx.unsqueeze(1) >= idx.unsqueeze(0)) & (t_q >= tin.unsqueeze(0)) & (t_q < tout.unsqueeze(0))
    attn_bias = torch.where(allow, 0.0, float("-inf")).to(q.dtype)[None, None]
    scores = torch.matmul(q, k.transpose(-2, -1)) * softmax_scale + attn_bias
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(probs, v).transpose(1, 2).contiguous()


class _RadixSeg:
    __slots__ = (
        "parent",
        "depth",
        "length",
        "tok_in",
        "tok_next",
        "match_in",
        "match_next",
        "exp_u8",
        "routed_experts",
        "mm_tag",
        "pos_3d",
        "mm_type",
        "img_records",
        "shifted_label",
        "loss_weight",
        "advantage",
        "rollout_logprob",
        "src_sample",
        "src_offset",
        "owner_count",
        "children",
        "child_buckets",
        "subtree_mass",
        "split_next",
        "phys_start",
        "final_id",
    )

    def __init__(
        self,
        *,
        parent: _RadixSeg | None,
        depth: int,
        tok_in: np.ndarray,
        tok_next: np.ndarray,
        match_in: np.ndarray,
        match_next: np.ndarray,
        exp_u8: np.ndarray | None,
        routed_experts: torch.Tensor | None,
        ignore_idx: int,
        b_idx: int,
        start_offset: int,
        has_logprobs: bool,
        mm_tag: np.ndarray | None = None,
        pos_3d: np.ndarray | None = None,
        mm_type: np.ndarray | None = None,
        img_records: list[tuple[int, int, int, int]] | None = None,
    ) -> None:
        self.parent = parent
        self.depth = depth
        length = int(tok_in.shape[0])
        self.length = length
        self.tok_in = tok_in
        self.tok_next = tok_next
        self.match_in = match_in
        self.match_next = match_next
        self.exp_u8 = exp_u8
        self.routed_experts = routed_experts
        self.mm_tag = mm_tag
        self.pos_3d = pos_3d
        self.mm_type = mm_type
        self.img_records: list[tuple[int, int, int, int]] = img_records if img_records is not None else []
        self.shifted_label = np.full(length, ignore_idx, dtype=np.int64)
        self.loss_weight = np.zeros(length, dtype=np.float64)
        self.advantage = np.zeros(length, dtype=np.float32)
        self.rollout_logprob = np.zeros(length, dtype=np.float32) if has_logprobs else None
        self.src_sample = np.full(length, b_idx, dtype=np.int64)
        self.src_offset = np.arange(start_offset, start_offset + length, dtype=np.int64)
        self.owner_count = np.zeros(length, dtype=np.int32)
        self.children: list[_RadixSeg] = []
        self.child_buckets: dict[tuple, list[_RadixSeg]] = {}
        self.subtree_mass = 0
        self.split_next: _RadixSeg | None = None
        self.phys_start = -1
        self.final_id = -1


def _edge_key_value(
    tok_in: int,
    tok_next: int,
    exp_key: bytes | None,
    rl_mode: bool,
    has_experts: bool,
    mm_tag: int = 0,
    has_mm_tags: bool = False,
    *,
    real_in: int | None = None,
    real_next: int | None = None,
) -> tuple:
    if has_mm_tags:
        if rl_mode:
            if real_in is not None:
                return (real_in, tok_in, mm_tag, exp_key) if has_experts else (real_in, tok_in, mm_tag)
            return (tok_in, mm_tag, exp_key) if has_experts else (tok_in, mm_tag)
        if real_in is not None:
            return (
                (real_in, tok_in, real_next, tok_next, mm_tag, exp_key)
                if has_experts
                else (real_in, tok_in, real_next, tok_next, mm_tag)
            )
        return (tok_in, tok_next, mm_tag, exp_key) if has_experts else (tok_in, tok_next, mm_tag)
    if rl_mode:
        if real_in is not None:
            return (real_in, tok_in, exp_key) if has_experts else (real_in, tok_in)
        return (tok_in, exp_key) if has_experts else (tok_in,)
    if real_in is not None:
        return (
            (real_in, tok_in, real_next, tok_next, exp_key) if has_experts else (real_in, tok_in, real_next, tok_next)
        )
    return (tok_in, tok_next, exp_key) if has_experts else (tok_in, tok_next)


def _seg_edge_key(
    seg: _RadixSeg,
    rl_mode: bool,
    has_experts: bool,
    has_mm_tags: bool = False,
    *,
    has_match: bool = False,
) -> tuple:
    if has_experts:
        if seg.exp_u8 is None:
            raise RuntimeError("Internal error: routed_experts missing on a radix segment")
        exp_key: bytes | None = seg.exp_u8[0].tobytes()
    else:
        exp_key = None
    tok_next = 0 if rl_mode else int(seg.match_next[0])
    real_in = int(seg.tok_in[0]) if has_match else None
    real_next = (0 if rl_mode else int(seg.tok_next[0])) if has_match else None
    mm_tag = int(seg.mm_tag[0]) if (has_mm_tags and seg.mm_tag is not None) else 0
    return _edge_key_value(
        int(seg.match_in[0]),
        tok_next,
        exp_key,
        rl_mode,
        has_experts,
        mm_tag,
        has_mm_tags,
        real_in=real_in,
        real_next=real_next,
    )


def _split_radix_seg(
    seg: _RadixSeg,
    k: int,
    rl_mode: bool,
    has_experts: bool,
    has_mm_tags: bool = False,
    *,
    has_match: bool = False,
) -> _RadixSeg:
    suffix = _RadixSeg.__new__(_RadixSeg)
    suffix.parent = seg
    suffix.depth = seg.depth + k
    suffix.length = seg.length - k
    suffix.tok_in = seg.tok_in[k:]
    seg.tok_in = seg.tok_in[:k]
    suffix.tok_next = seg.tok_next[k:]
    seg.tok_next = seg.tok_next[:k]
    suffix.match_in = seg.match_in[k:]
    seg.match_in = seg.match_in[:k]
    suffix.match_next = seg.match_next[k:]
    seg.match_next = seg.match_next[:k]
    if seg.exp_u8 is not None:
        suffix.exp_u8 = seg.exp_u8[k:]
        seg.exp_u8 = seg.exp_u8[:k]
    else:
        suffix.exp_u8 = None
    if seg.routed_experts is not None:
        suffix.routed_experts = seg.routed_experts[k:]
        seg.routed_experts = seg.routed_experts[:k]
    else:
        suffix.routed_experts = None
    if seg.mm_tag is not None:
        suffix.mm_tag = seg.mm_tag[k:]
        seg.mm_tag = seg.mm_tag[:k]
    else:
        suffix.mm_tag = None
    if seg.pos_3d is not None:
        suffix.pos_3d = seg.pos_3d[:, k:]
        seg.pos_3d = seg.pos_3d[:, :k]
    else:
        suffix.pos_3d = None
    if seg.mm_type is not None:
        suffix.mm_type = seg.mm_type[k:]
        seg.mm_type = seg.mm_type[:k]
    else:
        suffix.mm_type = None
    if seg.img_records:
        left_imgs: list[tuple[int, int, int, int]] = []
        right_imgs: list[tuple[int, int, int, int]] = []
        for off, slen, b_idx, m_idx in seg.img_records:
            if off + slen <= k:
                left_imgs.append((off, slen, b_idx, m_idx))
            elif off >= k:
                right_imgs.append((off - k, slen, b_idx, m_idx))
            else:
                raise RuntimeError(
                    f"Internal error: radix split at {k} bisected atomic image span [{off}, {off + slen})"
                )
        seg.img_records = left_imgs
        suffix.img_records = right_imgs
    else:
        suffix.img_records = []
    suffix.shifted_label = seg.shifted_label[k:]
    seg.shifted_label = seg.shifted_label[:k]
    suffix.loss_weight = seg.loss_weight[k:]
    seg.loss_weight = seg.loss_weight[:k]
    suffix.advantage = seg.advantage[k:]
    seg.advantage = seg.advantage[:k]
    if seg.rollout_logprob is not None:
        suffix.rollout_logprob = seg.rollout_logprob[k:]
        seg.rollout_logprob = seg.rollout_logprob[:k]
    else:
        suffix.rollout_logprob = None
    suffix.src_sample = seg.src_sample[k:]
    seg.src_sample = seg.src_sample[:k]
    suffix.src_offset = seg.src_offset[k:]
    seg.src_offset = seg.src_offset[:k]
    suffix.owner_count = seg.owner_count[k:]
    seg.owner_count = seg.owner_count[:k]
    suffix.children = seg.children
    suffix.child_buckets = seg.child_buckets
    for child in suffix.children:
        child.parent = suffix
    suffix.split_next = seg.split_next
    suffix.subtree_mass = 0
    suffix.phys_start = -1
    suffix.final_id = -1
    seg.children = [suffix]
    seg.child_buckets = {_seg_edge_key(suffix, rl_mode, has_experts, has_mm_tags, has_match=has_match): [suffix]}
    seg.split_next = suffix
    seg.length = k
    seg.subtree_mass = 0
    return suffix


def _seg_sort_key(seg: _RadixSeg) -> tuple[int, int, int, int, int]:
    return (
        -seg.subtree_mass,
        int(seg.tok_in[0]),
        int(seg.tok_next[0]),
        int(seg.src_sample[0]),
        int(seg.src_offset[0]),
    )


def _compute_subtree_masses(roots: Sequence[_RadixSeg]) -> None:
    stack: list[tuple[_RadixSeg, bool]] = [(root, False) for root in reversed(roots)]
    while stack:
        seg, visited = stack.pop()
        if visited:
            mass = seg.length
            for child in seg.children:
                mass += child.subtree_mass
            seg.subtree_mass = mass
        else:
            stack.append((seg, True))
            for child in reversed(seg.children):
                stack.append((child, False))


@dataclass
class TreeLevelMeta:
    """One topological segment level (zero-copy contiguous slice ``[start,
    end)``).

    Attributes:
        start (int): Inclusive first physical token of this level.
        end (int): Exclusive physical token index after this level.
        cu_seqlens (torch.Tensor): Local segment offsets ``[n_d + 1]`` on the compute device.
        cu_seqlens_cpu (torch.Tensor): CPU copy used by FLA chunk-table preparation.
        parent_local_idx (torch.Tensor | None): ``[n_d]`` parent segment index inside the
            previous level; ``None`` for root level runs.
        parent_level_idx (int | None): Index in ``TreeAttentionMeta.levels`` of the run whose
            segments own the parents; ``None`` for roots. Equals ``d - 1`` for a single pack,
            and may skip over another pack's levels after ``SequenceContext.cat``.
    """

    start: int
    end: int
    cu_seqlens: torch.Tensor
    cu_seqlens_cpu: torch.Tensor
    parent_local_idx: torch.Tensor | None
    parent_level_idx: int | None = None

    def to(self, device: torch.device | str) -> TreeLevelMeta:
        return TreeLevelMeta(
            start=self.start,
            end=self.end,
            cu_seqlens=self.cu_seqlens.to(device),
            cu_seqlens_cpu=self.cu_seqlens_cpu.to("cpu"),
            parent_local_idx=self.parent_local_idx.to(device) if self.parent_local_idx is not None else None,
            parent_level_idx=self.parent_level_idx,
        )


@dataclass
class TreeKPoolMeta:
    """Cross-fork exact ``depth % index_kpool == index_kpool - 1`` KPool tables.

    Attributes:
        index_kpool (int): Pool size (4 for GLM-5.3-Flash).
        pool_index (torch.Tensor): ``[P, index_kpool]`` global token ids of complete pools.
        pool_tin (torch.Tensor): ``[P]`` owning segment Euler tin (inclusive).
        pool_tout (torch.Tensor): ``[P]`` owning segment Euler tout (exclusive).
        pool_end_tok (torch.Tensor): ``[P]`` physical token index of the pool's anchor
            token (the ``depth % k == k - 1`` node).
        seg_path_pool_ids (tuple[torch.Tensor, ...]): Per-segment ancestor+own global pool
            ids, ancestor pools first then own pools in anchor order.
        seg_anc_pool_num (tuple[int, ...]): Number of ancestor pools in ``seg_path_pool_ids``.
        seg_tok_start (tuple[int, ...]): Per-segment inclusive physical token start.
        seg_tok_end (tuple[int, ...]): Per-segment exclusive physical token end.
        seg_start_depth (tuple[int, ...]): Tree depth of each segment's first token.
        tail_tokens (torch.Tensor): ``[L, index_kpool - 1]`` visible incomplete tail tokens,
            ``-1`` padded; padding tokens self-attend ``[p, -1, ...]``.
    """

    index_kpool: int
    pool_index: torch.Tensor
    pool_tin: torch.Tensor
    pool_tout: torch.Tensor
    pool_end_tok: torch.Tensor
    seg_path_pool_ids: tuple[torch.Tensor, ...]
    seg_anc_pool_num: tuple[int, ...]
    seg_tok_start: tuple[int, ...]
    seg_tok_end: tuple[int, ...]
    seg_start_depth: tuple[int, ...]
    tail_tokens: torch.Tensor

    def to(self, device: torch.device | str) -> TreeKPoolMeta:
        return TreeKPoolMeta(
            index_kpool=self.index_kpool,
            pool_index=self.pool_index.to(device),
            pool_tin=self.pool_tin.to(device),
            pool_tout=self.pool_tout.to(device),
            pool_end_tok=self.pool_end_tok.to(device),
            seg_path_pool_ids=tuple(ids.to(device) for ids in self.seg_path_pool_ids),
            seg_anc_pool_num=self.seg_anc_pool_num,
            seg_tok_start=self.seg_tok_start,
            seg_tok_end=self.seg_tok_end,
            seg_start_depth=self.seg_start_depth,
            tail_tokens=self.tail_tokens.to(device),
        )


@dataclass
class TreeAttentionMeta:
    """Topological level-order frontier metadata for hybrid tree packing.

    Attributes:
        num_real_tokens (int): Number of unique trie nodes (real tokens).
        num_padding (int): Number of padding tokens in the packed sequence.
        num_segments (int): Number of maximal unary-chain real segments.
        visible_kv_area (int): Exact visible KV pairs of real tokens, ``sum(depth + 1)``.
        tok_tin (torch.Tensor): ``[L]`` segment-Euler tin per token; padding tokens carry
            unique singleton intervals after ``num_segments``.
        tok_tout (torch.Tensor): ``[L]`` segment-Euler tout per token.
        all_seg_cu_seqlens (torch.Tensor): ``[N_all + 1]`` gap-free physical segment offsets
            covering ``[0, L)``; a trailing padding segment is appended when ``num_padding > 0``.
        all_seg_cu_seqlens_cpu (torch.Tensor): CPU copy of ``all_seg_cu_seqlens``.
        levels (tuple[TreeLevelMeta, ...]): Contiguous level slices ordered by physical position.
        conv_patch_pos (torch.Tensor): ``[M_patch]`` physical positions of non-root segment
            leading tokens (``<= 3`` per child segment).
        conv_patch_win (torch.Tensor): ``[M_patch, 4]`` windows ``[anc_3, anc_2, anc_1, t]``
            with ``-1`` before the root.
        kpool_meta (TreeKPoolMeta | None): Precomputed KPool tree table.
    """

    num_real_tokens: int
    num_padding: int
    num_segments: int
    visible_kv_area: int
    tok_tin: torch.Tensor
    tok_tout: torch.Tensor
    all_seg_cu_seqlens: torch.Tensor
    all_seg_cu_seqlens_cpu: torch.Tensor
    levels: tuple[TreeLevelMeta, ...]
    conv_patch_pos: torch.Tensor
    conv_patch_win: torch.Tensor
    kpool_meta: TreeKPoolMeta | None = None

    @property
    def kpool_index(self) -> torch.Tensor:
        if self.kpool_meta is None:
            raise ValueError("TreeAttentionMeta has no kpool_meta")
        return self.kpool_meta.pool_index

    @property
    def kpool_tail_tokens(self) -> torch.Tensor:
        if self.kpool_meta is None:
            raise ValueError("TreeAttentionMeta has no kpool_meta")
        return self.kpool_meta.tail_tokens

    @property
    def tail_tokens(self) -> torch.Tensor:
        return self.kpool_tail_tokens

    @property
    def seg_path_pool_ids(self) -> tuple[torch.Tensor, ...]:
        if self.kpool_meta is None:
            raise ValueError("TreeAttentionMeta has no kpool_meta")
        return self.kpool_meta.seg_path_pool_ids

    @property
    def num_tokens(self) -> int:
        return int(self.tok_tin.numel())

    def to(self, device: torch.device | str) -> TreeAttentionMeta:
        if self.tok_tin.device == torch.device(device):
            return self
        return TreeAttentionMeta(
            num_real_tokens=self.num_real_tokens,
            num_padding=self.num_padding,
            num_segments=self.num_segments,
            visible_kv_area=self.visible_kv_area,
            tok_tin=self.tok_tin.to(device),
            tok_tout=self.tok_tout.to(device),
            all_seg_cu_seqlens=self.all_seg_cu_seqlens.to(device),
            all_seg_cu_seqlens_cpu=self.all_seg_cu_seqlens_cpu.to("cpu"),
            levels=tuple(level.to(device) for level in self.levels),
            conv_patch_pos=self.conv_patch_pos.to(device),
            conv_patch_win=self.conv_patch_win.to(device),
            kpool_meta=self.kpool_meta.to(device) if self.kpool_meta is not None else None,
        )

    def pad_to(self, new_len: int) -> TreeAttentionMeta:
        """Extend the packed sequence with self-attending tail padding
        tokens."""
        old_len = self.num_tokens
        if new_len < old_len:
            raise ValueError(f"Cannot shrink tree meta from {old_len} to {new_len}")
        if new_len == old_len:
            return self
        delta = new_len - old_len
        device = self.tok_tin.device
        pad_ids = torch.arange(old_len, new_len, device=device, dtype=torch.int32)
        pad_tin = (pad_ids - old_len) + (self.num_segments + self.num_padding)
        pad_tout = pad_tin + 1
        new_tin = torch.cat([self.tok_tin, pad_tin.to(torch.int32)], dim=0)
        new_tout = torch.cat([self.tok_tout, pad_tout.to(torch.int32)], dim=0)

        lengths = (self.all_seg_cu_seqlens_cpu[1:] - self.all_seg_cu_seqlens_cpu[:-1]).tolist()
        tail_is_padding = self.num_padding > 0 and bool((self.tok_tin[-1] >= self.num_segments).item())
        if tail_is_padding and lengths:
            lengths[-1] += delta
        else:
            lengths.append(delta)
        cu_cpu = torch.zeros(len(lengths) + 1, dtype=torch.int32)
        cu_cpu[1:] = torch.cumsum(torch.tensor(lengths, dtype=torch.int64), dim=0).to(torch.int32)
        cu = cu_cpu.to(device)

        new_kpool: TreeKPoolMeta | None = None
        if self.kpool_meta is not None:
            km = self.kpool_meta
            tail_width = km.index_kpool - 1
            pad_tail = torch.full((delta, tail_width), -1, dtype=torch.int32, device=km.tail_tokens.device)
            if tail_width > 0:
                pad_tail[:, 0] = torch.arange(old_len, new_len, dtype=torch.int32, device=km.tail_tokens.device)
            new_tail = torch.cat([km.tail_tokens, pad_tail], dim=0)
            new_kpool = TreeKPoolMeta(
                index_kpool=km.index_kpool,
                pool_index=km.pool_index,
                pool_tin=km.pool_tin,
                pool_tout=km.pool_tout,
                pool_end_tok=km.pool_end_tok,
                seg_path_pool_ids=km.seg_path_pool_ids,
                seg_anc_pool_num=km.seg_anc_pool_num,
                seg_tok_start=km.seg_tok_start,
                seg_tok_end=km.seg_tok_end,
                seg_start_depth=km.seg_start_depth,
                tail_tokens=new_tail,
            )
        return TreeAttentionMeta(
            num_real_tokens=self.num_real_tokens,
            num_padding=self.num_padding + delta,
            num_segments=self.num_segments,
            visible_kv_area=self.visible_kv_area,
            tok_tin=new_tin,
            tok_tout=new_tout,
            all_seg_cu_seqlens=cu,
            all_seg_cu_seqlens_cpu=cu_cpu,
            levels=self.levels,
            conv_patch_pos=self.conv_patch_pos,
            conv_patch_win=self.conv_patch_win,
            kpool_meta=new_kpool,
        )

    @classmethod
    def cat(cls, metas: Sequence[TreeAttentionMeta]) -> TreeAttentionMeta:
        """Concatenate level-order packs, shifting token/segment/pool
        offsets."""
        if not metas:
            raise ValueError("TreeAttentionMeta.cat requires at least one meta")
        device = metas[0].tok_tin.device
        lengths = [meta.num_tokens for meta in metas]
        token_offsets: list[int] = []
        seg_offsets: list[int] = []
        running_tok = 0
        running_seg = 0
        for length, meta in zip(lengths, metas):
            token_offsets.append(running_tok)
            seg_offsets.append(running_seg)
            running_tok += length
            running_seg += meta.num_segments
        total_segs = running_seg
        total_padding = sum(meta.num_padding for meta in metas)

        # Euler intervals: real tokens shift by their segment offset; padding tokens get fresh
        # singleton intervals after all real segments.
        tin_parts: list[torch.Tensor] = []
        tout_parts: list[torch.Tensor] = []
        pad_rank = 0
        for meta, length, seg_off in zip(metas, lengths, seg_offsets):
            is_pad = meta.tok_tin >= meta.num_segments
            seg_off_t = torch.tensor(seg_off, dtype=torch.int32, device=meta.tok_tin.device)
            real_tin = meta.tok_tin + seg_off_t
            real_tout = meta.tok_tout + seg_off_t
            if meta.num_padding > 0:
                ranks = torch.cumsum(is_pad.to(torch.int64), dim=0) - 1
                pad_base = total_segs + pad_rank
                new_tin = (pad_base + ranks).to(torch.int32)
                new_tout = new_tin + 1
                pad_rank += meta.num_padding
            else:
                new_tin = real_tin
                new_tout = real_tout
            tin_parts.append(torch.where(is_pad, new_tin, real_tin))
            tout_parts.append(torch.where(is_pad, new_tout, real_tout))
        tok_tin = torch.cat(tin_parts, dim=0).to(torch.int32)
        tok_tout = torch.cat(tout_parts, dim=0).to(torch.int32)
        if tok_tin.numel() != running_tok:
            raise RuntimeError("Tree attention metadata token count mismatch after cat")

        # Physical segment offsets concatenate pack-by-pack (each pack is gap-free).
        seg_lengths: list[int] = []
        for meta in metas:
            cu_cpu = meta.all_seg_cu_seqlens_cpu
            seg_lengths.extend((cu_cpu[1:] - cu_cpu[:-1]).tolist())
        cu_cpu = torch.zeros(len(seg_lengths) + 1, dtype=torch.int32)
        cu_cpu[1:] = torch.cumsum(torch.tensor(seg_lengths, dtype=torch.int64), dim=0).to(torch.int32)

        # Levels: append pack levels and remap parent run indices.
        levels: list[TreeLevelMeta] = []
        for meta, tok_off in zip(metas, token_offsets):
            base = len(levels)
            for local_idx, level in enumerate(meta.levels):
                if level.parent_local_idx is None:
                    parent_level_idx = None
                else:
                    parent_local = level.parent_level_idx if level.parent_level_idx is not None else local_idx - 1
                    parent_level_idx = base + parent_local
                levels.append(
                    TreeLevelMeta(
                        start=level.start + tok_off,
                        end=level.end + tok_off,
                        cu_seqlens=level.cu_seqlens,
                        cu_seqlens_cpu=level.cu_seqlens_cpu,
                        parent_local_idx=level.parent_local_idx,
                        parent_level_idx=parent_level_idx,
                    )
                )

        # Conv boundary patch offsets.
        pos_parts: list[torch.Tensor] = []
        win_parts: list[torch.Tensor] = []
        for meta, tok_off in zip(metas, token_offsets):
            pos_parts.append(meta.conv_patch_pos + tok_off)
            win = meta.conv_patch_win
            win_parts.append(torch.where(win >= 0, win + tok_off, win))
        conv_patch_pos = torch.cat(pos_parts, dim=0).to(torch.int64)
        conv_patch_win = torch.cat(win_parts, dim=0).to(torch.int64)

        kpool_metas = [meta.kpool_meta for meta in metas]
        merged_kpool: TreeKPoolMeta | None = None
        if any(km is not None for km in kpool_metas):
            if not all(km is not None for km in kpool_metas):
                raise ValueError("Cannot concatenate tree metas with mixed kpool_meta presence")
            first = kpool_metas[0]
            assert first is not None
            index_kpool = first.index_kpool
            pool_running = 0
            pool_index_parts: list[torch.Tensor] = []
            pool_tin_parts: list[torch.Tensor] = []
            pool_tout_parts: list[torch.Tensor] = []
            pool_end_parts: list[torch.Tensor] = []
            tail_parts: list[torch.Tensor] = []
            path_ids_out: list[torch.Tensor] = []
            anc_out: list[int] = []
            start_out: list[int] = []
            end_out: list[int] = []
            depth_out: list[int] = []
            for meta, km, tok_off, seg_off in zip(metas, kpool_metas, token_offsets, seg_offsets):
                assert km is not None
                if km.index_kpool != index_kpool:
                    raise ValueError("Cannot concatenate tree metas with different index_kpool")
                p_count = km.pool_index.shape[0]
                pool_index_parts.append(km.pool_index + tok_off)
                pool_tin_parts.append(km.pool_tin + seg_off)
                pool_tout_parts.append(km.pool_tout + seg_off)
                pool_end_parts.append(km.pool_end_tok + tok_off)
                tail = km.tail_tokens
                tail_parts.append(torch.where(tail >= 0, tail + tok_off, tail))
                pool_shift = torch.tensor(pool_running, dtype=torch.int32, device=km.pool_index.device)
                path_ids_out.extend(ids + pool_shift for ids in km.seg_path_pool_ids)
                anc_out.extend(km.seg_anc_pool_num)
                start_out.extend(s + tok_off for s in km.seg_tok_start)
                end_out.extend(e + tok_off for e in km.seg_tok_end)
                depth_out.extend(km.seg_start_depth)
                pool_running += p_count
            merged_kpool = TreeKPoolMeta(
                index_kpool=index_kpool,
                pool_index=torch.cat(pool_index_parts, dim=0).to(torch.int32),
                pool_tin=torch.cat(pool_tin_parts, dim=0).to(torch.int32),
                pool_tout=torch.cat(pool_tout_parts, dim=0).to(torch.int32),
                pool_end_tok=torch.cat(pool_end_parts, dim=0).to(torch.int32),
                seg_path_pool_ids=tuple(path_ids_out),
                seg_anc_pool_num=tuple(anc_out),
                seg_tok_start=tuple(start_out),
                seg_tok_end=tuple(end_out),
                seg_start_depth=tuple(depth_out),
                tail_tokens=torch.cat(tail_parts, dim=0).to(torch.int32),
            )

        return cls(
            num_real_tokens=sum(meta.num_real_tokens for meta in metas),
            num_padding=total_padding,
            num_segments=total_segs,
            visible_kv_area=sum(meta.visible_kv_area for meta in metas),
            tok_tin=tok_tin,
            tok_tout=tok_tout,
            all_seg_cu_seqlens=cu_cpu.to(device),
            all_seg_cu_seqlens_cpu=cu_cpu,
            levels=tuple(levels),
            conv_patch_pos=conv_patch_pos,
            conv_patch_win=conv_patch_win,
            kpool_meta=merged_kpool,
        )


@dataclass
class TreePackedOutput:
    """Result of :func:`pack_samples_to_tree`.

    Args:
        input_ids (torch.Tensor): Packed token ids of shape ``(1, pack_max_length)``.
        position_ids (torch.Tensor): Tree-depth position ids of shape
            ``(1, pack_max_length)``.
        tree_meta (TreeAttentionMeta): Level-order segment metadata.
        shifted_labels (torch.Tensor): Shifted labels of shape ``(1, pack_max_length)``.
        loss_weight (torch.Tensor): Aggregated per-token loss weights of shape
            ``(1, pack_max_length)``.
        advantages (torch.Tensor): Per-token advantages of shape ``(1, pack_max_length)``.
        rollout_logprobs (torch.Tensor | None): Aligned rollout logprobs of shape
            ``(1, pack_max_length)`` when any sample provided logprobs.
        routed_experts (torch.Tensor | None): Aligned routed experts of shape
            ``(pack_max_length, layers, topk)`` when any sample provided experts.
        sample_token_indices (list[torch.Tensor]): Per-sample map from input position to
            physical index in the packed sequence.
        tree_node_source (tuple[torch.Tensor, torch.Tensor]): Per physical position
            ``(src_sample_idx, src_token_offset)`` in the input pack order, ``-1`` on padding.
        num_real_tokens (int): Number of unique trie nodes occupying the front of the pack.
        num_padding (int): Number of self-attending tail padding tokens.
        visible_kv_area (int): Exact visible KV pairs of real tokens, ``sum(depth + 1)``.
        linear_tokens (int): Total input positions across all unmerged samples.
        compression_ratio (float): ``linear_tokens / num_real_tokens``.
        suggest_fallback (bool): Whether ``compression_ratio`` is below the fallback threshold.
    """

    input_ids: torch.Tensor
    position_ids: torch.Tensor
    tree_meta: TreeAttentionMeta
    shifted_labels: torch.Tensor
    loss_weight: torch.Tensor
    advantages: torch.Tensor
    rollout_logprobs: torch.Tensor | None
    routed_experts: torch.Tensor | None
    sample_token_indices: list[torch.Tensor]
    tree_node_source: tuple[torch.Tensor, torch.Tensor]
    num_real_tokens: int
    num_padding: int
    visible_kv_area: int
    linear_tokens: int
    compression_ratio: float
    suggest_fallback: bool
    mm_token_type_ids: torch.Tensor | None = None
    surviving_images: tuple[tuple[int, int, int], ...] = ()


def _decompose_radix_layout(
    roots: list[_RadixSeg],
    total_real_tokens: int,
    pack_max_length: int,
    index_kpool: int,
) -> tuple[TreeAttentionMeta, list[_RadixSeg]]:
    """Decompose a compressed radix tree into maximal unary-chain physical
    segments in topological level order."""
    num_padding = pack_max_length - total_real_tokens

    # 1. Maximal unary-chain final segments, created in DFS pre-order.
    final_chains: list[list[_RadixSeg]] = []
    stack: list[_RadixSeg] = list(reversed(roots))
    while stack:
        seg = stack.pop()
        if seg.final_id != -1:
            raise RuntimeError("Segment chain revisited an assigned node")
        chain: list[_RadixSeg] = [seg]
        cur = seg
        while len(cur.children) == 1:
            cur = cur.children[0]
            if cur.final_id != -1:
                raise RuntimeError("Segment chain revisited an assigned node")
            chain.append(cur)
        fid = len(final_chains)
        for radix in chain:
            radix.final_id = fid
        final_chains.append(chain)
        last = chain[-1]
        sorted_children = sorted(last.children, key=_seg_sort_key)
        for child in reversed(sorted_children):
            stack.append(child)
    n_seg = len(final_chains)
    if n_seg == 0:
        raise RuntimeError("Tree pack has zero concrete tokens")

    seg_lengths = [sum(radix.length for radix in chain) for chain in final_chains]
    seg_start_depth = [final_chains[s][0].depth for s in range(n_seg)]
    seg_parent = [-1] * n_seg
    seg_level = [0] * n_seg
    seg_children: list[list[int]] = [[] for _ in range(n_seg)]
    seg_roots: list[int] = []
    for s, chain in enumerate(final_chains):
        head = chain[0]
        if head.parent is None:
            seg_parent[s] = -1
            seg_level[s] = 0
            seg_roots.append(s)
        else:
            parent_seg = head.parent.final_id
            if parent_seg < 0 or parent_seg >= s:
                raise RuntimeError("Segment parent must precede child in DFS pre-order")
            seg_parent[s] = parent_seg
            seg_level[s] = seg_level[parent_seg] + 1
            seg_children[parent_seg].append(s)

    # 2. Segment-forest Euler tour (seg_tin / seg_tout).
    seg_tin = [0] * n_seg
    seg_tout = [0] * n_seg
    euler_counter = 0
    for root_s in seg_roots:
        euler_stack: list[tuple[int, bool]] = [(root_s, False)]
        while euler_stack:
            s, exiting = euler_stack.pop()
            if exiting:
                seg_tout[s] = euler_counter
                continue
            seg_tin[s] = euler_counter
            euler_counter += 1
            euler_stack.append((s, True))
            for child_s in reversed(seg_children[s]):
                euler_stack.append((child_s, False))
    if euler_counter != n_seg:
        raise RuntimeError("Segment Euler tour did not visit every segment")

    # 3. Topological level-order physical layout (same level sorted by seg_tin).
    max_level = max(seg_level)
    levels_seg_ids: list[list[int]] = []
    seg_phys_start = [0] * n_seg
    seg_phys_end = [0] * n_seg
    phys_segs: list[_RadixSeg] = []
    cursor = 0
    for level in range(max_level + 1):
        ids = sorted((s for s in range(n_seg) if seg_level[s] == level), key=lambda s: seg_tin[s])
        levels_seg_ids.append(ids)
        for s in ids:
            seg_phys_start[s] = cursor
            for radix in final_chains[s]:
                radix.phys_start = cursor
                phys_segs.append(radix)
                cursor += radix.length
            seg_phys_end[s] = cursor
    if cursor != total_real_tokens:
        raise RuntimeError(f"Level-order cursor mismatch: {cursor} != {total_real_tokens}")

    # 4. Token Euler intervals (padding tokens get unique singleton intervals).
    length = pack_max_length
    tok_tin = torch.zeros(length, dtype=torch.int32)
    tok_tout = torch.zeros(length, dtype=torch.int32)
    for s in range(n_seg):
        start, end = seg_phys_start[s], seg_phys_end[s]
        tok_tin[start:end] = seg_tin[s]
        tok_tout[start:end] = seg_tout[s]
    if num_padding > 0:
        pad_offsets = torch.arange(num_padding, dtype=torch.int32)
        tok_tin[total_real_tokens:] = n_seg + pad_offsets
        tok_tout[total_real_tokens:] = n_seg + pad_offsets + 1

    # 5. Gap-free physical segment offsets (plus trailing padding segment).
    flat_lengths = [seg_lengths[s] for ids in levels_seg_ids for s in ids]
    if num_padding > 0:
        flat_lengths.append(num_padding)
    cu_vals = [0]
    for seg_len in flat_lengths:
        cu_vals.append(cu_vals[-1] + seg_len)
    if cu_vals[-1] != length:
        raise RuntimeError(f"all_seg_cu_seqlens covers {cu_vals[-1]} tokens, expected {length}")
    all_seg_cu = torch.tensor(cu_vals, dtype=torch.int32)
    all_seg_cu_cpu = all_seg_cu.clone()

    # 6. Per-level contiguous slices with local parent indices.
    level_metas: list[TreeLevelMeta] = []
    level_local_maps: list[dict[int, int]] = []
    for level, ids in enumerate(levels_seg_ids):
        lengths = [seg_lengths[s] for s in ids]
        cu: list[int] = [0]
        for seg_len in lengths:
            cu.append(cu[-1] + seg_len)
        cu_t = torch.tensor(cu, dtype=torch.int32)
        start = seg_phys_start[ids[0]]
        end = seg_phys_end[ids[-1]]
        if end - start != cu[-1]:
            raise RuntimeError("Level segments are not physically contiguous")
        if level == 0:
            parent_local: torch.Tensor | None = None
            parent_level_idx: int | None = None
        else:
            prev_map = level_local_maps[level - 1]
            parent_local = torch.tensor([prev_map[seg_parent[s]] for s in ids], dtype=torch.int64)
            parent_level_idx = level - 1
        level_local_maps.append({s: i for i, s in enumerate(ids)})
        level_metas.append(
            TreeLevelMeta(
                start=start,
                end=end,
                cu_seqlens=cu_t,
                cu_seqlens_cpu=cu_t.clone(),
                parent_local_idx=parent_local,
                parent_level_idx=parent_level_idx,
            )
        )

    def ancestor_phys(seg_id: int, local_off: int, back: int) -> int:
        cur_seg = seg_id
        cur_off = local_off
        for _ in range(back):
            if cur_off > 0:
                cur_off -= 1
            else:
                parent_seg = seg_parent[cur_seg]
                if parent_seg < 0:
                    return -1
                cur_seg = parent_seg
                cur_off = seg_lengths[parent_seg] - 1
        return seg_phys_start[cur_seg] + cur_off

    # 7. Conv boundary patch windows (<= 3 leading tokens of every non-root segment).
    patch_pos: list[int] = []
    patch_windows: list[list[int]] = []
    for ids in levels_seg_ids:
        for s in ids:
            if seg_parent[s] < 0:
                continue
            for local_offset in range(min(3, seg_lengths[s])):
                pidx = seg_phys_start[s] + local_offset
                anc1 = ancestor_phys(s, local_offset, 1)
                anc2 = ancestor_phys(s, local_offset, 2)
                anc3 = ancestor_phys(s, local_offset, 3)
                patch_pos.append(pidx)
                patch_windows.append([anc3, anc2, anc1, pidx])
    conv_patch_pos = torch.tensor(patch_pos, dtype=torch.int64) if patch_pos else torch.empty((0,), dtype=torch.int64)
    conv_patch_win = (
        torch.tensor(patch_windows, dtype=torch.int64) if patch_windows else torch.empty((0, 4), dtype=torch.int64)
    )

    # 8. Cross-fork exact KPool tables (depth % index_kpool == index_kpool - 1).
    kpool = index_kpool
    tail_width = kpool - 1
    pool_row_parts: list[torch.Tensor] = []
    pool_tin_parts: list[torch.Tensor] = []
    pool_tout_parts: list[torch.Tensor] = []
    pool_end_parts: list[torch.Tensor] = []
    seg_pool_ids: list[torch.Tensor] = [torch.empty((0,), dtype=torch.int32) for _ in range(n_seg)]
    pool_count = 0
    for s in (s for ids in levels_seg_ids for s in ids):
        start = seg_phys_start[s]
        end = seg_phys_end[s]
        seg_len = seg_lengths[s]
        d0 = seg_start_depth[s]
        base = pool_count
        row_parts: list[torch.Tensor] = []
        end_parts: list[torch.Tensor] = []
        r = (kpool - 1 - d0) % kpool
        if r < kpool - 1 and r < seg_len:
            row_vals = []
            for c in range(kpool):
                anc = ancestor_phys(s, r, kpool - 1 - c)
                if anc < 0:
                    raise RuntimeError("Complete KPool anchor lacks enough ancestors")
                row_vals.append(anc)
            row_parts.append(torch.tensor([row_vals], dtype=torch.int32))
            end_parts.append(torch.tensor([start + r], dtype=torch.int32))
        first_interior = r if r >= kpool - 1 else r + kpool
        if first_interior < seg_len:
            anchors = torch.arange(start + first_interior, end, step=kpool, dtype=torch.int32)
            rows = anchors.unsqueeze(1) - torch.arange(kpool - 1, -1, -1, dtype=torch.int32).unsqueeze(0)
            row_parts.append(rows)
            end_parts.append(anchors)
        if row_parts:
            rows_s = torch.cat(row_parts, dim=0)
            ends_s = torch.cat(end_parts, dim=0)
            count = int(ends_s.numel())
            pool_row_parts.append(rows_s)
            pool_tin_parts.append(torch.full((count,), seg_tin[s], dtype=torch.int32))
            pool_tout_parts.append(torch.full((count,), seg_tout[s], dtype=torch.int32))
            pool_end_parts.append(ends_s)
            seg_pool_ids[s] = torch.arange(base, base + count, dtype=torch.int32)
            pool_count += count
        else:
            seg_pool_ids[s] = torch.empty((0,), dtype=torch.int32)
    if pool_row_parts:
        pool_index = torch.cat(pool_row_parts, dim=0)
    else:
        pool_index = torch.empty((0, kpool), dtype=torch.int32)
    pool_tin = torch.cat(pool_tin_parts, dim=0) if pool_tin_parts else torch.tensor([], dtype=torch.int32)
    pool_tout = torch.cat(pool_tout_parts, dim=0) if pool_tout_parts else torch.tensor([], dtype=torch.int32)
    pool_end_tok = torch.cat(pool_end_parts, dim=0) if pool_end_parts else torch.tensor([], dtype=torch.int32)

    path_ids: list[torch.Tensor] = []
    anc_pool_nums: list[int] = []
    for s in range(n_seg):
        ancestor_segs: list[int] = []
        cur_seg = seg_parent[s]
        while cur_seg >= 0:
            ancestor_segs.append(cur_seg)
            cur_seg = seg_parent[cur_seg]
        ancestor_segs.reverse()
        path_parts: list[torch.Tensor] = []
        anc_num = 0
        for ancestor_seg in ancestor_segs:
            ancestor_ids = seg_pool_ids[ancestor_seg]
            path_parts.append(ancestor_ids)
            anc_num += int(ancestor_ids.numel())
        path_parts.append(seg_pool_ids[s])
        path_ids.append(torch.cat(path_parts, dim=0))
        anc_pool_nums.append(anc_num)

    if tail_width > 0:
        tail_tokens = torch.full((length, tail_width), -1, dtype=torch.int32)
        for s in range(n_seg):
            start = seg_phys_start[s]
            end = seg_phys_end[s]
            seg_len = seg_lengths[s]
            d0 = seg_start_depth[s]
            max_boundary = min(kpool - 2, seg_len - 1)
            for off in range(max_boundary + 1):
                tail_count = (d0 + off + 1) % kpool
                if tail_count == 0:
                    continue
                pidx = start + off
                for c in range(tail_count):
                    anc = ancestor_phys(s, off, tail_count - 1 - c)
                    if anc < 0:
                        raise RuntimeError("Tail window lacks enough ancestors")
                    tail_tokens[pidx, c] = anc
            for rem in range(1, kpool):
                base_off = (rem - 1 - d0) % kpool
                first_off = base_off if base_off >= kpool - 1 else base_off + kpool
                if first_off >= seg_len:
                    continue
                idxs = torch.arange(start + first_off, end, step=kpool, dtype=torch.int64)
                for c in range(rem):
                    tail_tokens[idxs, c] = (idxs - (rem - 1 - c)).to(torch.int32)
        if num_padding > 0:
            tail_tokens[total_real_tokens:, 0] = torch.arange(total_real_tokens, length, dtype=torch.int32)
    else:
        tail_tokens = torch.empty((length, 0), dtype=torch.int32)

    kpool_meta = TreeKPoolMeta(
        index_kpool=kpool,
        pool_index=pool_index,
        pool_tin=pool_tin,
        pool_tout=pool_tout,
        pool_end_tok=pool_end_tok,
        seg_path_pool_ids=tuple(path_ids),
        seg_anc_pool_num=tuple(anc_pool_nums),
        seg_tok_start=tuple(seg_phys_start),
        seg_tok_end=tuple(seg_phys_end),
        seg_start_depth=tuple(seg_start_depth),
        tail_tokens=tail_tokens,
    )

    visible_kv_area = 0
    for s in range(n_seg):
        seg_len = seg_lengths[s]
        visible_kv_area += seg_len * (seg_start_depth[s] + 1) + seg_len * (seg_len - 1) // 2
    meta = TreeAttentionMeta(
        num_real_tokens=total_real_tokens,
        num_padding=num_padding,
        num_segments=n_seg,
        visible_kv_area=visible_kv_area,
        tok_tin=tok_tin,
        tok_tout=tok_tout,
        all_seg_cu_seqlens=all_seg_cu,
        all_seg_cu_seqlens_cpu=all_seg_cu_cpu,
        levels=tuple(level_metas),
        conv_patch_pos=conv_patch_pos,
        conv_patch_win=conv_patch_win,
        kpool_meta=kpool_meta,
    )
    return meta, phys_segs


def pack_samples_to_tree(
    full_tokens_list: Sequence[Sequence[int] | torch.Tensor],
    full_labels_list: Sequence[Sequence[int] | torch.Tensor],
    pack_max_length: int,
    *,
    advantages_list: Sequence[float | Sequence[float] | torch.Tensor | None] | None = None,
    rollout_logprobs_list: Sequence[Sequence[float] | torch.Tensor | None] | None = None,
    routed_experts_list: Sequence[torch.Tensor | np.ndarray | None] | None = None,
    match_input_ids_list: Sequence[Sequence[int] | torch.Tensor] | None = None,
    image_spans_list: Sequence[Sequence[tuple[int, int, Hashable]]] | None = None,
    position_ids_list: Sequence[torch.Tensor | np.ndarray | None] | None = None,
    mm_token_type_ids_list: Sequence[torch.Tensor | np.ndarray | None] | None = None,
    loss_reduction: Literal["token", "sample", "square"] = "token",
    ignore_idx: int = -100,
    pad_token_id: int = 0,
    index_kpool: int = 4,
    fallback_compression_ratio: float = DEFAULT_FALLBACK_COMPRESSION_RATIO,
    pad_to_length_fn: Callable[[int], int] | None = None,
) -> TreePackedOutput:
    """Pack token-aligned samples into a level-order prefix forest with exact
    1-token forks.

    Each sample contributes transitions ``tokens[t] -> tokens[t + 1]`` (for
    ``0 <= t < len(tokens) - 1``) keyed by ``(tokens[t], tokens[t + 1])`` (plus the
    aligned routed-experts row for MoE R3). Two trajectories share a trie node only when
    their whole ancestor path and transition edge match, so a fork point automatically
    emits one copy of the parent's last token per child branch. Labels, advantages and
    rollout logprobs are supplied token-aligned (length ``L``; entry ``t`` belongs to
    token ``t``); arrays of length ``L - 1`` are accepted as already shifted-aligned.
    Routed experts accept the session-chain raw form of length ``L`` (leading dummy row,
    unshifted by ``[1:]``) or an already aligned ``L - 1`` tensor.

    In RL mode (``advantages_list`` or ``rollout_logprobs_list`` is provided), nodes are
    bucketed by token id only so shared unsupervised prefixes (prompt, ``SessionForest``
    ancestors) always merge. When two trajectories both supervise the same shared token,
    the later trajectory forks a fresh sibling node instead of collapsing or rejecting, so
    every node keeps at most one policy-gradient owner (``owner_count <= 1``).

    Args:
        full_tokens_list (Sequence[Sequence[int] | torch.Tensor]): Token sequences per sample.
        full_labels_list (Sequence[Sequence[int] | torch.Tensor]): Token-aligned labels per
            sample; ``labels[t]`` is the target for predicting token ``t``.
        pack_max_length (int): Padded pack capacity.
        advantages_list (Sequence[float | Sequence[float] | torch.Tensor | None] | None):
            Optional per-sample scalar or per-token advantages.
        rollout_logprobs_list (Sequence[Sequence[float] | torch.Tensor | None] | None):
            Optional per-sample token-aligned rollout logprobs.
        routed_experts_list (Sequence[torch.Tensor | np.ndarray | None] | None): Optional per-sample
            raw routed experts ``(L, layers, topk)`` (or aligned ``(L - 1, layers, topk)``); input
            integer dtype (e.g. ``uint16``) is preserved without an ``int64`` upcast.
        match_input_ids_list (Sequence[Sequence[int] | torch.Tensor] | None): Optional per-sample
            comparison tokens (length ``L`` or ``L - 1``) used for trie edge lookup and splitting;
            real ``full_tokens_list`` values are always written to the packed output. ``None``
            compares raw ``full_tokens_list`` on every sample.
        loss_reduction (Literal["token", "sample", "square"]): SFT loss weight reduction;
            multi-owner shared supervised nodes accumulate weights across passing samples.
        ignore_idx (int): Ignore label index. Defaults to -100.
        pad_token_id (int): Token id used for tail padding. Defaults to 0.
        index_kpool (int): KPool size used to precompute ``tree_meta.kpool_meta``. Defaults to 4.
        fallback_compression_ratio (float): Threshold below which ``suggest_fallback`` is set.
        pad_to_length_fn (Callable[[int], int] | None): Optional callback mapping
            ``num_real_tokens`` to the final padded pack length (within
            ``[num_real_tokens, pack_max_length]``). Keeps real-token trie capacity on
            ``pack_max_length`` while avoiding a full-capacity allocation when the caller
            selects a dynamic coarse bucket.

    Returns:
        TreePackedOutput: Packed tensors and layout metadata.
    """
    if pack_max_length <= 0:
        raise ValueError(f"pack_max_length ({pack_max_length}) must be positive")
    if index_kpool <= 0:
        raise ValueError(f"index_kpool ({index_kpool}) must be positive")
    num_samples = len(full_tokens_list)
    if num_samples == 0 or num_samples != len(full_labels_list):
        raise ValueError("full_tokens_list and full_labels_list must be non-empty and of equal length")

    if advantages_list is not None:
        if len(advantages_list) != num_samples:
            raise ValueError("advantages_list length mismatch")
        present = [adv is not None for adv in advantages_list]
        if any(present) and not all(present):
            raise ValueError("advantages must be all-present or all-absent")
    if rollout_logprobs_list is not None and len(rollout_logprobs_list) != num_samples:
        raise ValueError("rollout_logprobs_list length mismatch")
    if routed_experts_list is not None and len(routed_experts_list) != num_samples:
        raise ValueError("routed_experts_list length mismatch")
    if match_input_ids_list is not None and len(match_input_ids_list) != num_samples:
        raise ValueError("match_input_ids_list length mismatch")
    if image_spans_list is not None and len(image_spans_list) != num_samples:
        raise ValueError("image_spans_list length mismatch")
    if position_ids_list is not None and len(position_ids_list) != num_samples:
        raise ValueError("position_ids_list length mismatch")
    if mm_token_type_ids_list is not None and len(mm_token_type_ids_list) != num_samples:
        raise ValueError("mm_token_type_ids_list length mismatch")
    has_logprobs = rollout_logprobs_list is not None and all(lp is not None for lp in rollout_logprobs_list)
    if rollout_logprobs_list is not None and any(lp is not None for lp in rollout_logprobs_list) and not has_logprobs:
        raise ValueError("rollout_logprobs must be all-present or all-absent")
    has_experts = routed_experts_list is not None and all(exp is not None for exp in routed_experts_list)
    if routed_experts_list is not None and any(exp is not None for exp in routed_experts_list) and not has_experts:
        raise ValueError("routed_experts must be all-present or all-absent")
    has_mm_tags = image_spans_list is not None and any(bool(spans) for spans in image_spans_list)
    has_pos_3d = position_ids_list is not None and all(p is not None for p in position_ids_list)
    if position_ids_list is not None and any(p is not None for p in position_ids_list) and not has_pos_3d:
        raise ValueError("position_ids_list must be all-present or all-absent")
    has_mm_type = mm_token_type_ids_list is not None and any(m is not None for m in mm_token_type_ids_list)
    rl_mode = advantages_list is not None or rollout_logprobs_list is not None
    img_uid_map: dict[Hashable, int] = {}

    root_segs: list[_RadixSeg] = []
    root_buckets: dict[tuple, list[_RadixSeg]] = {}
    sample_raw_spans: list[list[tuple[_RadixSeg, int]]] = []
    total_real_tokens = 0
    linear_tokens = 0

    for b_idx in range(num_samples):
        ids_all = _as_int_array(full_tokens_list[b_idx])
        labels_all = _as_int_array(full_labels_list[b_idx])
        num_tokens = int(ids_all.shape[0])
        if num_tokens < 2 or int(labels_all.shape[0]) != num_tokens:
            raise ValueError(f"Sample {b_idx} needs at least 2 tokens and matching labels")
        num_edges = num_tokens - 1
        ids_in = ids_all[:num_edges]
        ids_next = ids_all[1:]
        if match_input_ids_list is None:
            match_all = ids_all
        else:
            match_all = _as_int_array(match_input_ids_list[b_idx])
            if int(match_all.shape[0]) == num_edges:
                match_all = np.concatenate([match_all, ids_all[-1:]], axis=0)
            if int(match_all.shape[0]) != num_tokens:
                raise ValueError(
                    f"Sample {b_idx} match_input_ids length {int(match_all.shape[0])} must be "
                    f"{num_tokens} or {num_edges}"
                )
        match_in = match_all[:num_edges]
        match_next = match_all[1:]
        shifted_labels = labels_all[1:]
        sup_mask = shifted_labels != ignore_idx
        n_grad = int(np.count_nonzero(sup_mask))
        base_w = _sample_loss_weight(loss_reduction, n_grad)
        adv_arr = _normalize_aux_array(
            advantages_list[b_idx] if advantages_list is not None else None, num_tokens, b_idx, "advantage"
        )
        lp_source = rollout_logprobs_list[b_idx] if rollout_logprobs_list is not None else None
        lp_arr = _normalize_aux_array(lp_source if has_logprobs else None, num_tokens, b_idx, "rollout_logprobs")
        routed_source = routed_experts_list[b_idx] if routed_experts_list is not None else None
        expert_tensor, exp_u8_all = _normalize_routed_experts_array(
            routed_source if has_experts else None, num_tokens, b_idx
        )
        bad_positions = np.flatnonzero(sup_mask & (shifted_labels != ids_next))
        if bad_positions.size:
            bad_t = int(bad_positions[0])
            raise ValueError(
                f"Sample {b_idx} position {bad_t}: shifted label {int(shifted_labels[bad_t])} "
                f"does not match next token {int(ids_next[bad_t])}"
            )

        def apply_supervised(seg: _RadixSeg, start: int, span: int) -> None:
            idx = np.flatnonzero(sup_mask[start : start + span])
            if not idx.size:
                return
            seg.src_sample[idx] = b_idx
            seg.src_offset[idx] = start + idx
            seg.shifted_label[idx] = shifted_labels[start + idx]
            seg.loss_weight[idx] += base_w
            if adv_arr is not None:
                seg.advantage[idx] = adv_arr[start + idx]
            else:
                seg.advantage[idx] = 0.0
            if has_logprobs:
                assert lp_arr is not None and seg.rollout_logprob is not None
                seg.rollout_logprob[idx] = lp_arr[start + idx]
            if rl_mode:
                seg.owner_count[idx] = 1
            else:
                seg.owner_count[idx] += 1

        sample_spans = list(image_spans_list[b_idx]) if image_spans_list is not None else []
        mm_tag_b: np.ndarray | None = None
        span_start_b: np.ndarray | None = None
        span_end_b: np.ndarray | None = None
        if has_mm_tags:
            mm_tag_b = np.zeros(num_edges, dtype=np.int64)
            span_start_b = np.full(num_edges, -1, dtype=np.int64)
            span_end_b = np.full(num_edges, -1, dtype=np.int64)
            prev_end = 0
            for s, e, img_key in sample_spans:
                if s < prev_end or e <= s or e > num_edges:
                    raise ValueError(
                        f"Sample {b_idx} has invalid or overlapping image span [{s}, {e}) for num_edges={num_edges}"
                    )
                uid_id = img_uid_map.setdefault(img_key, len(img_uid_map) + 1)
                mm_tag_b[s:e] = (uid_id << 32) | np.arange(e - s, dtype=np.int64)
                span_start_b[s:e] = s
                span_end_b[s:e] = e
                prev_end = e

        pos_3d_b: np.ndarray | None = None
        if has_pos_3d:
            assert position_ids_list is not None
            raw_pos = position_ids_list[b_idx]
            assert raw_pos is not None
            pos_arr = raw_pos.detach().cpu().numpy() if isinstance(raw_pos, torch.Tensor) else np.asarray(raw_pos)
            if pos_arr.ndim == 3 and pos_arr.shape[1] == 1:
                pos_arr = pos_arr[:, 0, :]
            if pos_arr.ndim != 2 or pos_arr.shape[0] != 3 or pos_arr.shape[1] < num_edges:
                raise ValueError(
                    f"Sample {b_idx} 3D position_ids shape {pos_arr.shape} incompatible with num_edges={num_edges}"
                )
            pos_3d_b = np.ascontiguousarray(pos_arr[:, :num_edges], dtype=np.int64)

        mm_type_b: np.ndarray | None = None
        if has_mm_type:
            assert mm_token_type_ids_list is not None
            raw_mm_type = mm_token_type_ids_list[b_idx]
            if raw_mm_type is None:
                mm_type_b = np.zeros(num_edges, dtype=np.int64)
            else:
                mm_type_arr = (
                    raw_mm_type.detach().cpu().numpy()
                    if isinstance(raw_mm_type, torch.Tensor)
                    else np.asarray(raw_mm_type)
                )
                if mm_type_arr.ndim == 2 and mm_type_arr.shape[0] == 1:
                    mm_type_arr = mm_type_arr[0]
                if mm_type_arr.ndim != 1 or mm_type_arr.shape[0] < num_edges:
                    raise ValueError(
                        f"Sample {b_idx} mm_token_type_ids shape {mm_type_arr.shape} incompatible with num_edges={num_edges}"
                    )
                mm_type_b = np.ascontiguousarray(mm_type_arr[:num_edges], dtype=np.int64)

        has_match = match_input_ids_list is not None

        def _match_prefix_len(cand_seg: _RadixSeg, pos: int) -> int:
            rem = num_edges - pos
            m_len = min(cand_seg.length, rem)
            eq_mask = cand_seg.match_in[:m_len] == match_in[pos : pos + m_len]
            if has_match:
                eq_mask &= cand_seg.tok_in[:m_len] == ids_in[pos : pos + m_len]
            if mm_tag_b is not None:
                assert cand_seg.mm_tag is not None
                eq_mask &= cand_seg.mm_tag[:m_len] == mm_tag_b[pos : pos + m_len]
            if pos_3d_b is not None:
                assert cand_seg.pos_3d is not None
                eq_mask &= np.all(cand_seg.pos_3d[:, :m_len] == pos_3d_b[:, pos : pos + m_len], axis=0)
            if mm_type_b is not None:
                assert cand_seg.mm_type is not None
                eq_mask &= cand_seg.mm_type[:m_len] == mm_type_b[pos : pos + m_len]
            if exp_u8_all is not None:
                assert cand_seg.exp_u8 is not None
                eq_mask &= np.all(cand_seg.exp_u8[:m_len] == exp_u8_all[pos : pos + m_len], axis=1)
            if not rl_mode:
                eq_mask &= cand_seg.match_next[:m_len] == match_next[pos : pos + m_len]
                if has_match:
                    eq_mask &= cand_seg.tok_next[:m_len] == ids_next[pos : pos + m_len]
            else:
                eq_mask &= ~((cand_seg.owner_count[:m_len] > 0) & sup_mask[pos : pos + m_len])
            mm_idx = np.flatnonzero(~eq_mask)
            k_len = int(mm_idx[0]) if mm_idx.size else m_len
            # Atomic image-span invariant: never bisect [s, e) on R3/MRoPE/supervision mismatch.
            if span_start_b is not None and k_len > 0 and pos + k_len < num_edges:
                s0 = int(span_start_b[pos + k_len])
                if s0 != -1 and s0 < pos + k_len:
                    k_len = s0 - pos
            return k_len

        spans: list[tuple[_RadixSeg, int]] = []
        cur_seg: _RadixSeg | None = None
        cur_children: list[_RadixSeg] = root_segs
        cur_buckets: dict[tuple, list[_RadixSeg]] = root_buckets
        t = 0
        while t < num_edges:
            supervised = bool(sup_mask[t])
            exp_bytes_t = exp_u8_all[t].tobytes() if exp_u8_all is not None else None
            mm_tag_t = int(mm_tag_b[t]) if mm_tag_b is not None else 0
            key0 = _edge_key_value(
                int(match_in[t]),
                int(match_next[t]) if not rl_mode else 0,
                exp_bytes_t,
                rl_mode,
                has_experts,
                mm_tag_t,
                has_mm_tags,
                real_in=int(ids_in[t]) if has_match else None,
                real_next=(int(ids_next[t]) if not rl_mode else 0) if has_match else None,
            )
            bucket = cur_buckets.get(key0)
            cand: _RadixSeg | None = None
            precomputed_k: int | None = None
            if span_start_b is not None and int(span_start_b[t]) == t:
                assert span_end_b is not None
                req_span = int(span_end_b[t]) - t
                if bucket:
                    iter_bucket = reversed(bucket) if (rl_mode and not supervised) else iter(bucket)
                    for c in iter_bucket:
                        if rl_mode and supervised and int(c.owner_count[0]) != 0:
                            continue
                        if c.length < req_span:
                            continue
                        k_try = _match_prefix_len(c, t)
                        if k_try >= req_span:
                            cand = c
                            precomputed_k = k_try
                            break
            elif rl_mode:
                if not supervised:
                    if bucket:
                        if len(bucket) == 1:
                            cand = bucket[0]
                        else:
                            if t + 1 < num_edges:
                                next_tok = int(match_in[t + 1])
                                next_real = int(ids_in[t + 1]) if has_match else None
                                next_exp_bytes = exp_u8_all[t + 1].tobytes() if exp_u8_all is not None else None
                                next_mm_tag = int(mm_tag_b[t + 1]) if mm_tag_b is not None else 0
                                next_key = _edge_key_value(
                                    next_tok,
                                    0,
                                    next_exp_bytes,
                                    True,
                                    has_experts,
                                    next_mm_tag,
                                    has_mm_tags,
                                    real_in=next_real,
                                    real_next=0 if has_match else None,
                                )
                                for c in reversed(bucket):
                                    if c.length > 1:
                                        if int(c.match_in[1]) != next_tok:
                                            continue
                                        if has_match and int(c.tok_in[1]) != next_real:
                                            continue
                                        if mm_tag_b is not None:
                                            assert c.mm_tag is not None
                                            if int(c.mm_tag[1]) != next_mm_tag:
                                                continue
                                        if exp_u8_all is not None:
                                            assert c.exp_u8 is not None
                                            if not np.array_equal(c.exp_u8[1], exp_u8_all[t + 1]):
                                                continue
                                        cand = c
                                        break
                                    if next_key in c.child_buckets:
                                        cand = c
                                        break
                            if cand is None:
                                cand = bucket[-1]
                else:
                    if bucket:
                        for c in bucket:
                            if int(c.owner_count[0]) == 0:
                                cand = c
                                break
            else:
                if bucket:
                    cand = bucket[0]
            if cand is not None and precomputed_k is None:
                k_try = _match_prefix_len(cand, t)
                if k_try == 0:
                    # 3D position_ids / mm_type mismatch at offset 0: try remaining siblings before forking.
                    cand = None
                    if bucket:
                        iter_bucket = reversed(bucket) if (rl_mode and not supervised) else iter(bucket)
                        for c in iter_bucket:
                            if rl_mode and supervised and int(c.owner_count[0]) != 0:
                                continue
                            k_alt = _match_prefix_len(c, t)
                            if k_alt > 0:
                                cand = c
                                precomputed_k = k_alt
                                break
                else:
                    precomputed_k = k_try
            if cand is None:
                remaining = num_edges - t
                seg_imgs = [(s - t, e - s, b_idx, m_idx) for m_idx, (s, e, _) in enumerate(sample_spans) if s >= t]
                new_seg = _RadixSeg(
                    parent=cur_seg,
                    depth=t,
                    tok_in=ids_in[t:],
                    tok_next=ids_next[t:],
                    match_in=match_in[t:],
                    match_next=match_next[t:],
                    exp_u8=exp_u8_all[t:] if exp_u8_all is not None else None,
                    routed_experts=expert_tensor[t:] if expert_tensor is not None else None,
                    ignore_idx=ignore_idx,
                    b_idx=b_idx,
                    start_offset=t,
                    has_logprobs=has_logprobs,
                    mm_tag=mm_tag_b[t:] if mm_tag_b is not None else None,
                    pos_3d=pos_3d_b[:, t:] if pos_3d_b is not None else None,
                    mm_type=mm_type_b[t:] if mm_type_b is not None else None,
                    img_records=seg_imgs,
                )
                cur_children.append(new_seg)
                cur_buckets.setdefault(key0, []).append(new_seg)
                total_real_tokens += new_seg.length
                apply_supervised(new_seg, t, remaining)
                spans.append((new_seg, new_seg.length))
                break
            assert precomputed_k is not None and precomputed_k >= 1
            k = precomputed_k
            if k < cand.length:
                _split_radix_seg(cand, k, rl_mode, has_experts, has_mm_tags, has_match=has_match)
            apply_supervised(cand, t, k)
            spans.append((cand, k))
            t += k
            cur_seg = cand
            cur_children = cand.children
            cur_buckets = cand.child_buckets
        sample_raw_spans.append(spans)
        linear_tokens += num_edges
    if total_real_tokens > pack_max_length:
        raise ValueError(f"Tree packed tokens ({total_real_tokens}) exceed pack_max_length ({pack_max_length})")
    output_length = pack_max_length
    if pad_to_length_fn is not None:
        output_length = int(pad_to_length_fn(total_real_tokens))
        if not total_real_tokens <= output_length <= pack_max_length:
            raise ValueError(
                f"pad_to_length_fn returned {output_length}, expected in [{total_real_tokens}, {pack_max_length}]"
            )

    _compute_subtree_masses(root_segs)
    root_list = sorted(root_segs, key=_seg_sort_key)
    tree_meta, phys_segs = _decompose_radix_layout(root_list, total_real_tokens, output_length, index_kpool)

    input_ids = torch.full((1, output_length), pad_token_id, dtype=torch.long)
    position_ids = (
        torch.zeros((3, 1, output_length), dtype=torch.long)
        if has_pos_3d
        else torch.zeros((1, output_length), dtype=torch.long)
    )
    mm_token_type_ids_t = torch.zeros((1, output_length), dtype=torch.long) if has_mm_type else None
    surviving_images: list[tuple[int, int, int]] = []
    shifted_labels_t = torch.full((1, output_length), ignore_idx, dtype=torch.long)
    loss_weight_t = torch.zeros((1, output_length), dtype=torch.float32)
    advantages_t = torch.zeros((1, output_length), dtype=torch.float32)
    rollout_logprobs_t = torch.zeros((1, output_length), dtype=torch.float32) if has_logprobs else None
    src_sample_t = torch.full((output_length,), -1, dtype=torch.long)
    src_offset_t = torch.full((output_length,), -1, dtype=torch.long)
    expert_chunks: list[torch.Tensor] = []

    for seg in phys_segs:
        p0 = seg.phys_start
        p1 = p0 + seg.length
        input_ids[0, p0:p1] = torch.from_numpy(seg.tok_in)
        if has_pos_3d:
            assert seg.pos_3d is not None
            position_ids[:, 0, p0:p1] = torch.from_numpy(seg.pos_3d)
        else:
            position_ids[0, p0:p1] = torch.arange(seg.depth, seg.depth + seg.length, dtype=torch.long)
        if mm_token_type_ids_t is not None:
            assert seg.mm_type is not None
            mm_token_type_ids_t[0, p0:p1] = torch.from_numpy(seg.mm_type)
        for local_off, _, src_b, src_m in seg.img_records:
            surviving_images.append((p0 + local_off, src_b, src_m))
        shifted_labels_t[0, p0:p1] = torch.from_numpy(seg.shifted_label)
        loss_weight_t[0, p0:p1] = torch.from_numpy(seg.loss_weight.astype(np.float32))
        advantages_t[0, p0:p1] = torch.from_numpy(seg.advantage)
        src_sample_t[p0:p1] = torch.from_numpy(seg.src_sample)
        src_offset_t[p0:p1] = torch.from_numpy(seg.src_offset)
        if rollout_logprobs_t is not None:
            assert seg.rollout_logprob is not None
            rollout_logprobs_t[0, p0:p1] = torch.from_numpy(seg.rollout_logprob)
        if has_experts:
            if seg.routed_experts is None:
                raise RuntimeError("Internal error: routed_experts missing on a real trie node")
            expert_chunks.append(seg.routed_experts)

    num_padding = output_length - total_real_tokens
    routed_experts_t: torch.Tensor | None = None
    if has_experts:
        real_experts = torch.cat(expert_chunks, dim=0)
        if num_padding > 0:
            pad_experts = real_experts.new_zeros((num_padding, *real_experts.shape[1:]))
            real_experts = torch.cat([real_experts, pad_experts], dim=0)
        routed_experts_t = real_experts

    sample_token_indices: list[torch.Tensor] = []
    for spans in sample_raw_spans:
        parts: list[torch.Tensor] = []
        for seg, span_len in spans:
            remaining_span = span_len
            cur: _RadixSeg | None = seg
            while remaining_span > 0:
                if cur is None:
                    raise RuntimeError("Internal error: sample span split chain ended early")
                take = min(remaining_span, cur.length)
                parts.append(torch.arange(cur.phys_start, cur.phys_start + take, dtype=torch.long))
                remaining_span -= take
                cur = cur.split_next
        if len(parts) == 1:
            sample_token_indices.append(parts[0])
        elif parts:
            sample_token_indices.append(torch.cat(parts, dim=0))
        else:
            sample_token_indices.append(torch.empty((0,), dtype=torch.long))
    compression_ratio = linear_tokens / total_real_tokens
    return TreePackedOutput(
        input_ids=input_ids,
        position_ids=position_ids,
        tree_meta=tree_meta,
        shifted_labels=shifted_labels_t,
        loss_weight=loss_weight_t,
        advantages=advantages_t,
        rollout_logprobs=rollout_logprobs_t,
        routed_experts=routed_experts_t,
        sample_token_indices=sample_token_indices,
        tree_node_source=(src_sample_t, src_offset_t),
        num_real_tokens=total_real_tokens,
        num_padding=num_padding,
        visible_kv_area=tree_meta.visible_kv_area,
        linear_tokens=linear_tokens,
        compression_ratio=compression_ratio,
        suggest_fallback=compression_ratio < fallback_compression_ratio,
        mm_token_type_ids=mm_token_type_ids_t,
        surviving_images=tuple(surviving_images),
    )


def _as_int_array(values: Sequence[int] | torch.Tensor) -> np.ndarray:
    if isinstance(values, torch.Tensor):
        tensor = values.detach().reshape(-1)
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if tensor.dtype != torch.int64:
            tensor = tensor.to(torch.int64)
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        return np.asarray(tensor.numpy(), dtype=np.int64)
    return np.asarray(values, dtype=np.int64)


def _sample_loss_weight(loss_reduction: str, n_grad: int) -> float:
    if loss_reduction == "token":
        return 1.0 if n_grad > 0 else 0.0
    if n_grad <= 0:
        raise ValueError(f"loss_reduction={loss_reduction!r} requires at least one supervised token per sample")
    if loss_reduction == "sample":
        return 1.0 / n_grad
    if loss_reduction == "square":
        return 1.0 / (n_grad**0.5)
    raise NotImplementedError(f"Unsupported loss_reduction: {loss_reduction}")


def _normalize_aux_array(
    values: float | int | Sequence[float] | torch.Tensor | None,
    num_tokens: int,
    sample_idx: int,
    name: str,
) -> np.ndarray | None:
    if values is None:
        return None
    num_edges = num_tokens - 1
    if isinstance(values, (int, float)):
        return np.full(num_edges, float(values), dtype=np.float32)
    if isinstance(values, torch.Tensor) and values.ndim == 0:
        return np.full(num_edges, float(values.item()), dtype=np.float32)
    if isinstance(values, torch.Tensor):
        tensor = values.detach().reshape(-1)
        if tensor.device.type != "cpu":
            tensor = tensor.cpu()
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        raw = np.asarray(tensor.numpy(), dtype=np.float32)
    else:
        raw = np.asarray(values, dtype=np.float64).astype(np.float32)
    raw_len = int(raw.shape[0]) if raw.ndim > 0 else 0
    if raw_len == num_tokens:
        return raw[1:]
    if raw_len == num_edges:
        return raw
    raise ValueError(f"Sample {sample_idx} {name} length {raw_len} must be {num_tokens} or {num_tokens - 1}")


def _normalize_routed_experts_array(
    experts: torch.Tensor | np.ndarray | None,
    num_tokens: int,
    sample_idx: int,
) -> tuple[torch.Tensor | None, np.ndarray | None]:
    if experts is None:
        return None, None
    if not isinstance(experts, torch.Tensor):
        experts = torch.as_tensor(experts)
    if experts.ndim < 2:
        raise ValueError(f"Sample {sample_idx} routed_experts must have at least 2 dims, got {tuple(experts.shape)}")
    if experts.shape[0] == num_tokens:
        aligned = experts[1:]
    elif experts.shape[0] == num_tokens - 1:
        aligned = experts
    else:
        raise ValueError(
            f"Sample {sample_idx} routed_experts has {experts.shape[0]} rows; expected {num_tokens} "
            f"(raw chain with leading dummy) or {num_tokens - 1} (already unshifted)"
        )
    aligned = aligned.detach().cpu().contiguous()
    arr = aligned.numpy()
    num_rows = int(arr.shape[0])
    row_bytes = int(np.prod(arr.shape[1:])) * arr.dtype.itemsize if arr.ndim > 1 else 0
    exp_u8 = np.ascontiguousarray(arr).view(np.uint8).reshape(num_rows, row_bytes)
    return aligned, exp_u8
