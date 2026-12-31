# Copyright (c) OpenMMLab. All rights reserved.
"""Single-pass fused Triton kernel for DeepSeek-V4.1 CSA² indexer MQA logits.

Replaces the unfused ``einsum("bshd,btd->bsht") -> relu -> mul(weights) -> sum(dim=2) -> masked_fill``
loop that materializes ``[1, tile, H, K]`` in HBM. Computes ``[Q, K]`` directly in SRAM with:
- Causal tile early-exit (skips all ``k_start >= visible[q]`` blocks with zero Q/K loads or dot FLOPs);
- Optional candidate-pool block skip (skips inactive tiles on hierarchical reindex layers);
- L2-friendly grid ``(Q, cdiv(K, BLOCK_K))`` so adjacent SMs reuse the same ``[BLOCK_K, D]`` key tile.
"""

from __future__ import annotations

import torch


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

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


def can_use_triton_mqa_logits(
    queries: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    *,
    match_fused_indexer: bool = False,
) -> bool:
    """Return whether ``fused_bf16_mqa_logits`` can score these indexer
    inputs."""
    if not _HAS_TRITON or match_fused_indexer:
        return False
    if not (queries.is_cuda and keys.is_cuda and weights.is_cuda):
        return False
    if not (queries.device == keys.device == weights.device):
        return False
    if torch.is_grad_enabled() and (queries.requires_grad or keys.requires_grad or weights.requires_grad):
        return False
    if not (queries.dtype == keys.dtype == weights.dtype == torch.bfloat16):
        return False
    if queries.ndim != 4 or keys.ndim != 3 or weights.ndim != 3:
        return False
    if not (queries.shape[0] == keys.shape[0] == weights.shape[0] == 1):
        return False
    _, n_queries, heads, head_dim = queries.shape
    if weights.shape[1] != n_queries or weights.shape[2] != heads or keys.shape[2] != head_dim:
        return False
    return heads in (16, 32, 64) and head_dim in (64, 128)


def fused_bf16_mqa_logits(
    queries: torch.Tensor,
    keys: torch.Tensor,
    weights: torch.Tensor,
    visible_rel: torch.Tensor,
    doc_valid: torch.Tensor | None = None,
    candidates: torch.Tensor | None = None,
    candidate_block_size: int = 8,
) -> torch.Tensor:
    """Fused single-pass Triton MQA indexer logits.

    Args:
        queries: ``[1, Q, H, D]`` BF16.
        keys: ``[1, K, D]`` BF16.
        weights: ``[1, Q, H]`` BF16.
        visible_rel: ``[Q]`` int32/int64 number of causally visible keys relative to ``key_begin``.
        doc_valid: Optional ``[1, K]`` or ``[K]`` bool validity mask of keys.
        candidates: Optional ``[Q, num_blocks]`` bool candidate-block mask for hierarchical reindex.
        candidate_block_size: Keys per candidate block.

    Returns:
        ``[1, Q, K]`` BF16 scores with ``-inf`` at invalid/masked positions.
    """
    if not _HAS_TRITON:
        raise RuntimeError("Triton is required for fused_bf16_mqa_logits")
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

    Q, H, D = q_2.shape
    K = k_2.shape[0]
    if k_2.shape[1] != D or w_2.shape[0] != Q or w_2.shape[1] != H:
        raise ValueError(
            f"Mismatched indexer shapes: queries={tuple(queries.shape)}, "
            f"keys={tuple(keys.shape)}, weights={tuple(weights.shape)}"
        )
    if H not in (16, 32, 64) or D not in (64, 128):
        raise ValueError(
            f"Unsupported indexer head geometry (H={H}, D={D}); expected H in (16, 32, 64), D in (64, 128)"
        )
    if vis_1.numel() != Q:
        raise ValueError(f"visible_rel must have {Q} elements, got {vis_1.numel()}")
    if doc_valid is not None and doc_valid.numel() != K:
        raise ValueError(f"doc_valid must have {K} elements, got {doc_valid.numel()}")
    if candidates is not None:
        if candidate_block_size <= 0:
            raise ValueError(f"candidate_block_size must be positive, got {candidate_block_size}")
        if candidates.ndim != 2 or candidates.shape[0] != Q:
            raise ValueError(f"candidates must have shape [{Q}, num_blocks], got {tuple(candidates.shape)}")

    out = torch.empty((1, Q, K), dtype=torch.bfloat16, device=q_2.device)
    if Q == 0 or K == 0:
        return out

    has_doc_valid = doc_valid is not None
    doc_v = doc_valid.reshape(-1).to(torch.bool).contiguous() if doc_valid is not None else vis_1

    has_cand = candidates is not None
    cand_2 = candidates.to(torch.bool).contiguous() if candidates is not None else vis_1.unsqueeze(-1)
    num_cand_blocks = cand_2.shape[1] if has_cand else 0
    stride_cq = cand_2.stride(0) if has_cand else 0
    stride_cb = cand_2.stride(1) if has_cand else 0

    BLOCK_K = 128
    grid = (Q, triton.cdiv(K, BLOCK_K))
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
        K,
        num_cand_blocks,
        H=H,
        D=D,
        BLOCK_K=BLOCK_K,
        HAS_DOC_VALID=has_doc_valid,
        HAS_CANDIDATES=has_cand,
        CAND_BLOCK_SIZE=candidate_block_size,
        num_warps=4,
        num_stages=3,
    )
    return out
