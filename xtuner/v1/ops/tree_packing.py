# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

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


class _TrieNode:
    __slots__ = (
        "token_id",
        "next_token_id",
        "depth",
        "parent",
        "children",
        "child_buckets",
        "subtree_mass",
        "shifted_label",
        "loss_weight",
        "advantage",
        "rollout_logprob",
        "routed_experts",
        "owner_count",
        "phys_idx",
        "seg_id",
        "src_sample",
        "src_offset",
    )

    def __init__(
        self,
        token_id: int,
        next_token_id: int,
        depth: int,
        routed_experts: torch.Tensor | None,
        parent: _TrieNode | None = None,
        ignore_idx: int = -100,
    ) -> None:
        self.token_id = token_id
        self.next_token_id = next_token_id
        self.depth = depth
        self.parent = parent
        self.children: list[_TrieNode] = []
        self.child_buckets: dict[tuple, list[_TrieNode]] = {}
        self.subtree_mass = 0
        self.shifted_label = ignore_idx
        self.loss_weight = 0.0
        self.advantage = 0.0
        self.rollout_logprob = 0.0
        self.routed_experts = routed_experts
        self.owner_count = 0
        self.phys_idx = -1
        self.seg_id = -1
        self.src_sample = -1
        self.src_offset = -1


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


def _dfs_preorder(roots: Sequence[_TrieNode]) -> list[_TrieNode]:
    ordered: list[_TrieNode] = []
    stack: list[_TrieNode] = list(reversed(roots))
    while stack:
        node = stack.pop()
        ordered.append(node)
        children = sorted(
            node.children,
            key=lambda child: (
                -child.subtree_mass,
                child.token_id,
                child.next_token_id,
                child.src_sample,
                child.src_offset,
            ),
        )
        stack.extend(reversed(children))
    return ordered


def _decompose_level_layout(
    all_nodes: list[_TrieNode],
    roots: Sequence[_TrieNode],
    pack_max_length: int,
    index_kpool: int,
) -> tuple[TreeAttentionMeta, list[_TrieNode]]:
    """Decompose a trie into maximal unary-chain segments in topological level
    order.

    Sets ``node.phys_idx`` for every real node and returns the level-order metadata plus the
    real nodes sorted by physical index.
    """
    total_real = len(all_nodes)
    num_padding = pack_max_length - total_real
    preorder = _dfs_preorder(roots)
    if len(preorder) != total_real:
        raise RuntimeError("Trie pre-order traversal did not visit every node")

    # 1. Maximal unary-chain segments, created in DFS pre-order.
    segments: list[list[_TrieNode]] = []
    for node in preorder:
        if node.seg_id != -1:
            continue
        seg_id = len(segments)
        chain: list[_TrieNode] = []
        cur = node
        while True:
            if cur.seg_id != -1:
                raise RuntimeError("Segment chain revisited an assigned node")
            cur.seg_id = seg_id
            chain.append(cur)
            if len(cur.children) == 1:
                cur = cur.children[0]
            else:
                break
        segments.append(chain)
    n_seg = len(segments)
    if n_seg == 0:
        raise RuntimeError("Tree pack has zero concrete tokens")

    seg_parent = [-1] * n_seg
    seg_level = [0] * n_seg
    seg_children: list[list[int]] = [[] for _ in range(n_seg)]
    seg_roots: list[int] = []
    for s, chain in enumerate(segments):
        first = chain[0]
        if first.parent is None:
            seg_parent[s] = -1
            seg_level[s] = 0
            seg_roots.append(s)
        else:
            parent_seg = first.parent.seg_id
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
        stack: list[tuple[int, bool]] = [(root_s, False)]
        while stack:
            s, exiting = stack.pop()
            if exiting:
                seg_tout[s] = euler_counter
                continue
            seg_tin[s] = euler_counter
            euler_counter += 1
            stack.append((s, True))
            for child_s in reversed(seg_children[s]):
                stack.append((child_s, False))
    if euler_counter != n_seg:
        raise RuntimeError("Segment Euler tour did not visit every segment")

    # 3. Topological level-order physical layout (same level sorted by seg_tin).
    max_level = max(seg_level)
    levels_seg_ids: list[list[int]] = []
    seg_phys_start = [0] * n_seg
    seg_phys_end = [0] * n_seg
    phys_nodes: list[_TrieNode] = []
    cursor = 0
    for level in range(max_level + 1):
        ids = sorted((s for s in range(n_seg) if seg_level[s] == level), key=lambda s: seg_tin[s])
        levels_seg_ids.append(ids)
        for s in ids:
            seg_phys_start[s] = cursor
            for node in segments[s]:
                node.phys_idx = cursor
                phys_nodes.append(node)
                cursor += 1
            seg_phys_end[s] = cursor
    if cursor != total_real:
        raise RuntimeError(f"Level-order cursor mismatch: {cursor} != {total_real}")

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
        tok_tin[total_real:] = n_seg + pad_offsets
        tok_tout[total_real:] = n_seg + pad_offsets + 1

    # 5. Gap-free physical segment offsets (plus trailing padding segment).
    flat_lengths: list[int] = []
    for ids in levels_seg_ids:
        for s in ids:
            flat_lengths.append(seg_phys_end[s] - seg_phys_start[s])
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
        lengths = [seg_phys_end[s] - seg_phys_start[s] for s in ids]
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

    # 7. Conv boundary patch windows (<= 3 leading tokens of every non-root segment).
    patch_pos: list[int] = []
    patch_windows: list[list[int]] = []
    for ids in levels_seg_ids:
        for s in ids:
            if seg_parent[s] < 0:
                continue
            chain = segments[s]
            for local_offset in range(min(3, len(chain))):
                node = chain[local_offset]
                ancestors: list[int] = []
                parent_node = node.parent
                for _ in range(3):
                    ancestors.append(parent_node.phys_idx if parent_node is not None else -1)
                    parent_node = parent_node.parent if parent_node is not None else None
                patch_pos.append(node.phys_idx)
                patch_windows.append([ancestors[2], ancestors[1], ancestors[0], node.phys_idx])
    conv_patch_pos = torch.tensor(patch_pos, dtype=torch.int64) if patch_pos else torch.empty((0,), dtype=torch.int64)
    conv_patch_win = (
        torch.tensor(patch_windows, dtype=torch.int64) if patch_windows else torch.empty((0, 4), dtype=torch.int64)
    )

    # 8. Cross-fork exact KPool tables (depth % index_kpool == index_kpool - 1).
    kpool = index_kpool
    pool_rows: list[list[int]] = []
    pool_tin_vals: list[int] = []
    pool_tout_vals: list[int] = []
    pool_end_vals: list[int] = []
    seg_pool_ids: list[list[int]] = [[] for _ in range(n_seg)]
    for node in phys_nodes:
        if node.depth % kpool != kpool - 1:
            continue
        ancestors_nodes = [node]
        parent_node = node.parent
        for _ in range(kpool - 1):
            if parent_node is None:
                raise RuntimeError("Complete KPool anchor lacks enough ancestors")
            ancestors_nodes.append(parent_node)
            parent_node = parent_node.parent
        ancestors_nodes.reverse()
        pool_id = len(pool_rows)
        pool_rows.append([n.phys_idx for n in ancestors_nodes])
        pool_tin_vals.append(seg_tin[node.seg_id])
        pool_tout_vals.append(seg_tout[node.seg_id])
        pool_end_vals.append(node.phys_idx)
        seg_pool_ids[node.seg_id].append(pool_id)
    pool_index = (
        torch.tensor(pool_rows, dtype=torch.int32) if pool_rows else torch.empty((0, kpool), dtype=torch.int32)
    )
    pool_tin = torch.tensor(pool_tin_vals, dtype=torch.int32)
    pool_tout = torch.tensor(pool_tout_vals, dtype=torch.int32)
    pool_end_tok = torch.tensor(pool_end_vals, dtype=torch.int32)

    path_ids: list[torch.Tensor] = []
    anc_pool_nums: list[int] = []
    for s in range(n_seg):
        ancestor_segs: list[int] = []
        cur_seg = seg_parent[s]
        while cur_seg >= 0:
            ancestor_segs.append(cur_seg)
            cur_seg = seg_parent[cur_seg]
        ancestor_segs.reverse()
        ancestor_pools: list[int] = []
        for ancestor_seg in ancestor_segs:
            ancestor_pools.extend(seg_pool_ids[ancestor_seg])
        own_pools = seg_pool_ids[s]
        path_ids.append(torch.tensor(ancestor_pools + own_pools, dtype=torch.int32))
        anc_pool_nums.append(len(ancestor_pools))

    tail_width = kpool - 1
    tail_tokens = (
        torch.full((length, tail_width), -1, dtype=torch.int32)
        if tail_width > 0
        else torch.empty((length, 0), dtype=torch.int32)
    )
    if tail_width > 0:
        for node in phys_nodes:
            tail_count = (node.depth + 1) % kpool
            if tail_count == 0:
                continue
            tail_nodes = [node]
            parent_node = node.parent
            for _ in range(tail_count - 1):
                if parent_node is None:
                    raise RuntimeError("Tail window lacks enough ancestors")
                tail_nodes.append(parent_node)
                parent_node = parent_node.parent
            tail_nodes.reverse()
            for slot, tail_node in enumerate(tail_nodes):
                tail_tokens[node.phys_idx, slot] = tail_node.phys_idx
        if num_padding > 0:
            tail_tokens[total_real:, 0] = torch.arange(total_real, length, dtype=torch.int32)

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
        seg_start_depth=tuple(segments[s][0].depth for s in range(n_seg)),
        tail_tokens=tail_tokens,
    )

    visible_kv_area = sum(node.depth + 1 for node in all_nodes)
    meta = TreeAttentionMeta(
        num_real_tokens=total_real,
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
    return meta, phys_nodes


def pack_samples_to_tree(
    full_tokens_list: Sequence[Sequence[int] | torch.Tensor],
    full_labels_list: Sequence[Sequence[int] | torch.Tensor],
    pack_max_length: int,
    *,
    advantages_list: Sequence[float | Sequence[float] | torch.Tensor | None] | None = None,
    rollout_logprobs_list: Sequence[Sequence[float] | torch.Tensor | None] | None = None,
    routed_experts_list: Sequence[torch.Tensor | None] | None = None,
    loss_reduction: Literal["token", "sample", "square"] = "token",
    ignore_idx: int = -100,
    pad_token_id: int = 0,
    index_kpool: int = 4,
    fallback_compression_ratio: float = DEFAULT_FALLBACK_COMPRESSION_RATIO,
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
        routed_experts_list (Sequence[torch.Tensor | None] | None): Optional per-sample raw
            routed experts ``(L, layers, topk)`` (or aligned ``(L - 1, layers, topk)``).
        loss_reduction (Literal["token", "sample", "square"]): SFT loss weight reduction;
            multi-owner shared supervised nodes accumulate weights across passing samples.
        ignore_idx (int): Ignore label index. Defaults to -100.
        pad_token_id (int): Token id used for tail padding. Defaults to 0.
        index_kpool (int): KPool size used to precompute ``tree_meta.kpool_meta``. Defaults to 4.
        fallback_compression_ratio (float): Threshold below which ``suggest_fallback`` is set.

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
    has_logprobs = rollout_logprobs_list is not None and all(lp is not None for lp in rollout_logprobs_list)
    if rollout_logprobs_list is not None and any(lp is not None for lp in rollout_logprobs_list) and not has_logprobs:
        raise ValueError("rollout_logprobs must be all-present or all-absent")
    has_experts = routed_experts_list is not None and all(exp is not None for exp in routed_experts_list)
    if routed_experts_list is not None and any(exp is not None for exp in routed_experts_list) and not has_experts:
        raise ValueError("routed_experts must be all-present or all-absent")
    rl_mode = advantages_list is not None or rollout_logprobs_list is not None

    root_nodes: list[_TrieNode] = []
    root_buckets: dict[tuple, list[_TrieNode]] = {}
    all_nodes: list[_TrieNode] = []
    sample_nodes: list[list[_TrieNode]] = []
    linear_tokens = 0

    for b_idx in range(num_samples):
        ids = _as_int_list(full_tokens_list[b_idx])
        labels = _as_int_list(full_labels_list[b_idx])
        num_tokens = len(ids)
        if num_tokens < 2 or len(labels) != num_tokens:
            raise ValueError(f"Sample {b_idx} needs at least 2 tokens and matching labels")
        shifted_labels = labels[1:]
        n_grad = sum(1 for label in shifted_labels if label != ignore_idx)
        base_w = _sample_loss_weight(loss_reduction, n_grad)
        adv_values = _normalize_aux_values(
            advantages_list[b_idx] if advantages_list is not None else None, num_tokens, b_idx, "advantage"
        )
        lp_source = rollout_logprobs_list[b_idx] if rollout_logprobs_list is not None else None
        lp_values = _normalize_aux_values(lp_source if has_logprobs else None, num_tokens, b_idx, "rollout_logprobs")
        routed_source = routed_experts_list[b_idx] if routed_experts_list is not None else None
        expert_rows, expert_keys = _normalize_routed_experts(routed_source if has_experts else None, num_tokens, b_idx)

        cur_children = root_nodes
        cur_buckets = root_buckets
        cur_node: _TrieNode | None = None
        refs: list[_TrieNode] = []
        for t in range(num_tokens - 1):
            tok_in = ids[t]
            tok_next = ids[t + 1]
            exp_row = expert_rows[t] if expert_rows is not None else None
            exp_key = expert_keys[t] if expert_keys is not None else None
            label = shifted_labels[t]
            supervised = label != ignore_idx
            if supervised and label != tok_next:
                raise ValueError(
                    f"Sample {b_idx} position {t}: shifted label {label} does not match next token {tok_next}"
                )
            if rl_mode:
                edge_key = (tok_in, exp_key) if exp_key is not None else (tok_in,)
                bucket = cur_buckets.get(edge_key)
                node = None
                if not supervised:
                    if bucket:
                        if len(bucket) == 1:
                            node = bucket[0]
                        else:
                            if t + 1 < num_tokens - 1:
                                next_key = (
                                    (ids[t + 1], expert_keys[t + 1]) if expert_keys is not None else (ids[t + 1],)
                                )
                                for cand in reversed(bucket):
                                    if next_key in cand.child_buckets:
                                        node = cand
                                        break
                            if node is None:
                                node = bucket[-1]
                    else:
                        node = _TrieNode(tok_in, tok_next, t, exp_row, parent=cur_node, ignore_idx=ignore_idx)
                        node.src_sample = b_idx
                        node.src_offset = t
                        cur_children.append(node)
                        cur_buckets.setdefault(edge_key, []).append(node)
                        all_nodes.append(node)
                else:
                    if bucket:
                        for cand in bucket:
                            if cand.owner_count == 0:
                                node = cand
                                break
                    if node is None:
                        node = _TrieNode(tok_in, tok_next, t, exp_row, parent=cur_node, ignore_idx=ignore_idx)
                        node.src_sample = b_idx
                        node.src_offset = t
                        cur_children.append(node)
                        cur_buckets.setdefault(edge_key, []).append(node)
                        all_nodes.append(node)
                    node.src_sample = b_idx
                    node.src_offset = t
                    node.shifted_label = label
                    node.loss_weight += base_w
                    node.advantage = adv_values[t] if adv_values is not None else 0.0
                    if has_logprobs:
                        assert lp_values is not None
                        node.rollout_logprob = lp_values[t]
                    node.owner_count = 1
            else:
                sft_edge_key = (tok_in, tok_next, exp_key) if exp_key is not None else (tok_in, tok_next)
                bucket = cur_buckets.get(sft_edge_key)
                node = bucket[0] if bucket else None
                if node is None:
                    node = _TrieNode(tok_in, tok_next, t, exp_row, parent=cur_node, ignore_idx=ignore_idx)
                    node.src_sample = b_idx
                    node.src_offset = t
                    cur_children.append(node)
                    cur_buckets.setdefault(sft_edge_key, []).append(node)
                    all_nodes.append(node)
                if supervised:
                    node.src_sample = b_idx
                    node.src_offset = t
                    node.shifted_label = label
                    node.loss_weight += base_w
                    node.advantage = adv_values[t] if adv_values is not None else 0.0
                    if has_logprobs:
                        assert lp_values is not None
                        node.rollout_logprob = lp_values[t]
                    node.owner_count += 1
            refs.append(node)
            cur_node = node
            cur_children = node.children
            cur_buckets = node.child_buckets
        sample_nodes.append(refs)
        linear_tokens += num_tokens - 1

    total_real_tokens = len(all_nodes)
    if total_real_tokens > pack_max_length:
        raise ValueError(f"Tree packed tokens ({total_real_tokens}) exceed pack_max_length ({pack_max_length})")

    for node in reversed(all_nodes):
        node.subtree_mass = 1 + sum(child.subtree_mass for child in node.children)

    root_list = sorted(
        root_nodes,
        key=lambda node: (
            -node.subtree_mass,
            node.token_id,
            node.next_token_id,
            node.src_sample,
            node.src_offset,
        ),
    )
    tree_meta, phys_nodes = _decompose_level_layout(all_nodes, root_list, pack_max_length, index_kpool)
    if len(phys_nodes) != total_real_tokens:
        raise RuntimeError("Level layout lost real trie nodes")

    input_ids = torch.full((1, pack_max_length), pad_token_id, dtype=torch.long)
    position_ids = torch.zeros((1, pack_max_length), dtype=torch.long)
    shifted_labels_t = torch.full((1, pack_max_length), ignore_idx, dtype=torch.long)
    loss_weight_t = torch.zeros((1, pack_max_length), dtype=torch.float32)
    advantages_t = torch.zeros((1, pack_max_length), dtype=torch.float32)
    rollout_logprobs_t = torch.zeros((1, pack_max_length), dtype=torch.float32) if has_logprobs else None
    src_sample_t = torch.full((pack_max_length,), -1, dtype=torch.long)
    src_offset_t = torch.full((pack_max_length,), -1, dtype=torch.long)
    expert_rows_out: list[torch.Tensor] = []

    for node in phys_nodes:
        pidx = node.phys_idx
        input_ids[0, pidx] = node.token_id
        position_ids[0, pidx] = node.depth
        shifted_labels_t[0, pidx] = node.shifted_label
        loss_weight_t[0, pidx] = node.loss_weight
        advantages_t[0, pidx] = node.advantage
        src_sample_t[pidx] = node.src_sample
        src_offset_t[pidx] = node.src_offset
        if rollout_logprobs_t is not None:
            rollout_logprobs_t[0, pidx] = node.rollout_logprob
        if has_experts:
            if node.routed_experts is None:
                raise RuntimeError("Internal error: routed_experts missing on a real trie node")
            expert_rows_out.append(node.routed_experts)

    num_padding = pack_max_length - total_real_tokens
    routed_experts_t: torch.Tensor | None = None
    if has_experts:
        real_experts = torch.stack(expert_rows_out, dim=0)
        if num_padding > 0:
            pad_experts = real_experts.new_zeros((num_padding, *real_experts.shape[1:]))
            real_experts = torch.cat([real_experts, pad_experts], dim=0)
        routed_experts_t = real_experts

    sample_token_indices = [torch.tensor([node.phys_idx for node in refs], dtype=torch.long) for refs in sample_nodes]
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
        visible_kv_area=sum(node.depth + 1 for node in all_nodes),
        linear_tokens=linear_tokens,
        compression_ratio=compression_ratio,
        suggest_fallback=compression_ratio < fallback_compression_ratio,
    )


def _as_int_list(values: Sequence[int] | torch.Tensor) -> list[int]:
    if isinstance(values, torch.Tensor):
        return [int(x) for x in values.detach().reshape(-1).tolist()]
    return [int(x) for x in values]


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


def _normalize_aux_values(
    values: float | int | Sequence[float] | torch.Tensor | None,
    num_tokens: int,
    sample_idx: int,
    name: str,
) -> list[float] | None:
    if values is None:
        return None
    if isinstance(values, (int, float)):
        return [float(values)] * (num_tokens - 1)
    if isinstance(values, torch.Tensor) and values.ndim == 0:
        return [float(values.item())] * (num_tokens - 1)
    if isinstance(values, torch.Tensor):
        raw = [float(x) for x in values.detach().reshape(-1).tolist()]
    else:
        raw = [float(x) for x in values]
    if len(raw) == num_tokens:
        return raw[1:]
    if len(raw) == num_tokens - 1:
        return raw
    raise ValueError(f"Sample {sample_idx} {name} length {len(raw)} must be {num_tokens} or {num_tokens - 1}")


def _normalize_routed_experts(
    experts: torch.Tensor | None,
    num_tokens: int,
    sample_idx: int,
) -> tuple[list[torch.Tensor] | None, list[bytes] | None]:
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
    aligned = aligned.detach().cpu()
    rows = [aligned[idx] for idx in range(aligned.shape[0])]
    keys = [row.contiguous().numpy().tobytes() for row in rows]
    return rows, keys
