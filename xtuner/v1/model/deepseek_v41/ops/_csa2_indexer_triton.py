# Copyright (c) OpenMMLab. All rights reserved.
"""Private Triton leaf for single-pass fused CSA² indexer ``bf16_mqa_logits``."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _bf16_mqa_logits_kernel(
    q_ptr,
    k_ptr,
    w_ptr,
    vis_ptr,
    doc_valid_ptr,
    cand_ptr,
    out_ptr,
    stride_qq,
    stride_qh,
    stride_qd,
    stride_kk,
    stride_kd,
    stride_wq,
    stride_wh,
    stride_cq,
    stride_cb,
    stride_oq,
    stride_ok,
    K_len,
    num_cand_blocks,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_DOC_VALID: tl.constexpr,
    HAS_CANDIDATES: tl.constexpr,
    CAND_BLOCK_SIZE: tl.constexpr,
):
    pid_q = tl.program_id(0).to(tl.int64)
    pid_k = tl.program_id(1)

    k_start = pid_k * BLOCK_K
    offs_k = k_start + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K_len

    vis_q = tl.load(vis_ptr + pid_q)
    out_row_ptr = out_ptr + pid_q * stride_oq + offs_k * stride_ok
    neg_inf = tl.full([BLOCK_K], float("-inf"), dtype=tl.float32).to(tl.bfloat16)

    # Fast path 1: entire K tile is beyond causal visibility for this query.
    if k_start >= vis_q:
        tl.store(out_row_ptr, neg_inf, mask=k_mask)
        return

    valid = k_mask & (offs_k < vis_q)

    # Fast path 2: hierarchical reindex layer with candidate block mask — skip tile if all visible blocks inactive.
    if HAS_CANDIDATES:
        cand_blocks = offs_k // CAND_BLOCK_SIZE
        cand_active = tl.load(
            cand_ptr + pid_q * stride_cq + cand_blocks * stride_cb,
            mask=valid & (cand_blocks < num_cand_blocks),
            other=False,
        )
        if tl.sum(cand_active.to(tl.int32), axis=0) == 0:
            tl.store(out_row_ptr, neg_inf, mask=k_mask)
            return
        valid = valid & cand_active

    # Fast path 3: all visible candidate keys in this tile are masked by document validity.
    if HAS_DOC_VALID:
        doc_ok = tl.load(doc_valid_ptr + offs_k, mask=valid, other=False)
        if tl.sum(doc_ok.to(tl.int32), axis=0) == 0:
            tl.store(out_row_ptr, neg_inf, mask=k_mask)
            return
        valid = valid & doc_ok

    offs_h = tl.arange(0, H)
    offs_d = tl.arange(0, D)

    # Q: [H, D] bf16, K: [BLOCK_K, D] bf16 -> dots: [H, BLOCK_K] fp32
    q_tile = tl.load(q_ptr + pid_q * stride_qq + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd)
    k_tile = tl.load(
        k_ptr + offs_k[:, None].to(tl.int64) * stride_kk + offs_d[None, :] * stride_kd,
        mask=k_mask[:, None],
        other=0.0,
    )
    w_tile = tl.load(w_ptr + pid_q * stride_wq + offs_h * stride_wh).to(tl.float32)

    dots = tl.dot(q_tile, tl.trans(k_tile), out_dtype=tl.float32)
    # Match eager BF16 einsum -> relu -> mul(weights) -> FP32 head-sum rounding boundaries
    # so top-k cutoffs stay aligned with indexer_scores.
    dots = tl.maximum(dots, 0.0).to(tl.bfloat16).to(tl.float32)
    weighted = (dots * w_tile[:, None]).to(tl.bfloat16).to(tl.float32)
    summed = tl.sum(weighted, axis=0)

    out = tl.where(valid, summed, float("-inf")).to(tl.bfloat16)
    tl.store(out_row_ptr, out, mask=k_mask)


def bf16_mqa_logits(
    queries: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    visible_rel: torch.Tensor,
    doc_valid: torch.Tensor | None = None,
    candidates: torch.Tensor | None = None,
    candidate_block_size: int = 8,
) -> torch.Tensor:
    """Launch the fused single-pass Triton MQA indexer logits kernel.

    Args:
        queries: ``[1, Q, H, D]`` BF16.
        keys: ``[1, K, D]`` BF16.
        weights: ``[1, Q, H]`` BF16.
        visible_rel: ``[Q]`` int32/int64 number of causally visible keys relative to ``key_begin``.
        doc_valid: Optional ``[1, K]`` or ``[K]`` bool validity mask of keys.
        candidates: Optional ``[Q, num_blocks]`` bool candidate-block mask (document-local block ids).
        candidate_block_size: Keys per candidate block.

    Returns:
        ``[1, Q, K]`` BF16 scores with ``-inf`` at invalid/masked positions.
    """
    if queries.ndim != 4 or keys.ndim != 3 or weights.ndim != 3:
        raise ValueError(
            f"Expected queries [1, Q, H, D], keys [1, K, D], weights [1, Q, H]; "
            f"got {tuple(queries.shape)}, {tuple(keys.shape)}, {tuple(weights.shape)}"
        )
    if not (queries.shape[0] == keys.shape[0] == weights.shape[0] == 1):
        raise ValueError(
            f"Expected batch size 1 for queries/keys/weights; "
            f"got {queries.shape[0]}, {keys.shape[0]}, {weights.shape[0]}"
        )
    if not (queries.dtype == keys.dtype == weights.dtype == torch.bfloat16):
        raise ValueError(f"Expected bfloat16 queries/keys/weights; got {queries.dtype}, {keys.dtype}, {weights.dtype}")
    if not (queries.device == keys.device == weights.device):
        raise ValueError(
            f"Expected queries/keys/weights on the same device; got {queries.device}, {keys.device}, {weights.device}"
        )
    q_2 = queries[0].contiguous()
    k_2 = keys[0].contiguous()
    w_2 = weights[0].contiguous()
    vis_1 = visible_rel.reshape(-1).to(torch.int32).contiguous()

    q_len, heads, head_dim = q_2.shape
    k_len = k_2.shape[0]
    if k_2.shape[1] != head_dim or w_2.shape[0] != q_len or w_2.shape[1] != heads:
        raise ValueError(
            f"Mismatched indexer shapes: queries={tuple(queries.shape)}, "
            f"keys={tuple(keys.shape)}, weights={tuple(weights.shape)}"
        )
    if heads not in (16, 32, 64) or head_dim not in (64, 128):
        raise ValueError(
            f"Unsupported indexer head geometry (H={heads}, D={head_dim}); expected H in (16, 32, 64), D in (64, 128)"
        )
    if vis_1.numel() != q_len:
        raise ValueError(f"visible_rel must have {q_len} elements, got {vis_1.numel()}")
    if doc_valid is not None and doc_valid.numel() != k_len:
        raise ValueError(f"doc_valid must have {k_len} elements, got {doc_valid.numel()}")
    if candidates is not None:
        if candidate_block_size <= 0:
            raise ValueError(f"candidate_block_size must be positive, got {candidate_block_size}")
        if candidates.ndim != 2 or candidates.shape[0] != q_len:
            raise ValueError(f"candidates must have shape [{q_len}, num_blocks], got {tuple(candidates.shape)}")

    out = torch.empty((1, q_len, k_len), dtype=torch.bfloat16, device=q_2.device)
    if q_len == 0 or k_len == 0:
        return out

    has_doc_valid = doc_valid is not None
    doc_v = doc_valid.reshape(-1).to(torch.bool).contiguous() if doc_valid is not None else vis_1

    has_cand = candidates is not None
    cand_2 = candidates.to(torch.bool).contiguous() if candidates is not None else vis_1.unsqueeze(-1)
    num_cand_blocks = cand_2.shape[1] if has_cand else 0
    stride_cq = cand_2.stride(0) if has_cand else 0
    stride_cb = cand_2.stride(1) if has_cand else 0

    block_k = 128
    grid = (q_len, triton.cdiv(k_len, block_k))
    _bf16_mqa_logits_kernel[grid](
        q_2,
        k_2,
        w_2,
        vis_1,
        doc_v,
        cand_2,
        out[0],
        q_2.stride(0),
        q_2.stride(1),
        q_2.stride(2),
        k_2.stride(0),
        k_2.stride(1),
        w_2.stride(0),
        w_2.stride(1),
        stride_cq,
        stride_cb,
        out[0].stride(0),
        out[0].stride(1),
        k_len,
        num_cand_blocks,
        H=heads,
        D=head_dim,
        BLOCK_K=block_k,
        HAS_DOC_VALID=has_doc_valid,
        HAS_CANDIDATES=has_cand,
        CAND_BLOCK_SIZE=candidate_block_size,
        num_warps=4,
        num_stages=3,
    )
    return out
