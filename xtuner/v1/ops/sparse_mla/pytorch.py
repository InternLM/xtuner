# Copyright (c) OpenMMLab. All rights reserved.

import torch

from xtuner.v1.data_proto import SequenceContext

from .protocol import SparseMLAOutputs


def torch_sparse_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    scaling: float | None,
    value_dim: int | None = None,
    *,
    attn_sink: torch.Tensor | None = None,
    row_chunk: int = 256,
) -> SparseMLAOutputs:
    """Correctness-first PyTorch SparseMLA backend.

    Supports ``-1`` invalid slots, all-``-1`` padding queries (zero output, NaN-free grads),
    optional per-head ``attn_sink`` logits, and static ``row_chunk`` chunking to bound gathered
    K/V memory while remaining compatible with ``torch.compile(fullgraph=True)``.
    """
    seq_len, heads, dim_plus_tail_dim = q.shape
    kv_len, kv_group, _ = kv.shape
    if heads % kv_group != 0:
        raise ValueError(f"heads ({heads}) must be divisible by kv_group ({kv_group})")
    if row_chunk <= 0:
        raise ValueError(f"row_chunk must be positive, got {row_chunk}")
    if attn_sink is not None and (attn_sink.ndim != 1 or attn_sink.shape[0] != heads):
        raise ValueError(f"attn_sink must have shape ({heads},), got {tuple(attn_sink.shape)}")

    head_kv = heads // kv_group
    v_dim = value_dim if value_dim is not None else dim_plus_tail_dim
    scale = float(scaling) if scaling is not None else dim_plus_tail_dim**-0.5

    if seq_len == 0:
        return SparseMLAOutputs(
            raw_output=q.new_empty((0, heads, v_dim)),
            softmax_lse=torch.empty((0, heads), device=q.device, dtype=torch.float32),
        )

    sink_fp32 = attn_sink.float() if attn_sink is not None else None
    chunk_outs: list[torch.Tensor] = []
    chunk_lses: list[torch.Tensor] = []

    # 按 row_chunk=256 分块 gather，避免长序列 + head_dim=512 一次性物化数十 GB FP32 张量；纯静态 range 兼容 fullgraph
    for start in range(0, seq_len, row_chunk):
        end = min(start + row_chunk, seq_len)
        idx_chunk = indices[start:end]
        group_outs: list[torch.Tensor] = []
        group_lses: list[torch.Tensor] = []

        for group_idx in range(kv_group):
            h_start = group_idx * head_kv
            h_end = h_start + head_kv
            group_indices = idx_chunk[:, group_idx, :]
            valid = (group_indices >= 0) & (group_indices < kv_len)
            safe_indices = group_indices.clamp(min=0, max=max(kv_len - 1, 0)).to(torch.long)

            gathered_kv = kv[:, group_idx, :][safe_indices].float()
            q_group = q[start:end, h_start:h_end, :].float()
            valid_h = valid.unsqueeze(1)  # [c, 1, k]
            has_valid = valid_h.any(dim=-1, keepdim=True)  # [c, 1, 1]

            scores = torch.einsum("shd,skd->shk", q_group, gathered_kv).mul(scale)
            scores = scores.masked_fill(~valid_h, float("-inf"))

            if sink_fp32 is not None:
                sink_g = sink_fp32[h_start:h_end].view(1, head_kv, 1).expand(end - start, -1, 1)
                ext_scores = torch.cat((scores, sink_g), dim=-1)
                # 全 -1 行且 sink 为 -inf 时避免 -inf - (-inf) 产生 NaN，同时保持有限 sink 的 LSE 等于 sink 本身
                has_any = has_valid | torch.isfinite(sink_g)
                safe_ext = torch.where(has_any, ext_scores, torch.zeros_like(ext_scores))
                lse_raw = torch.logsumexp(safe_ext, dim=-1)
                probs = torch.softmax(safe_ext, dim=-1)[..., :-1] * valid_h.to(scores.dtype)
                lse = torch.where(has_any.squeeze(-1), lse_raw, torch.full_like(lse_raw, float("-inf")))
            else:
                # 全 -1 padding 行：softmax 输入先置 0 防前/反向 NaN，再按 valid 掩码输出全 0、LSE 为 -inf
                safe_scores = torch.where(has_valid, scores, torch.zeros_like(scores))
                lse_raw = torch.logsumexp(safe_scores, dim=-1)
                probs = torch.softmax(safe_scores, dim=-1) * valid_h.to(scores.dtype)
                lse = torch.where(has_valid.squeeze(-1), lse_raw, torch.full_like(lse_raw, float("-inf")))

            out = torch.einsum("shk,skd->shd", probs, gathered_kv[..., :v_dim])
            group_outs.append(out.to(q.dtype))
            group_lses.append(lse)

        chunk_outs.append(torch.cat(group_outs, dim=1))
        chunk_lses.append(torch.cat(group_lses, dim=1))

    return SparseMLAOutputs(raw_output=torch.cat(chunk_outs, dim=0), softmax_lse=torch.cat(chunk_lses, dim=0))


def torch_dsa_topk_indices(
    q: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    seq_ctx: SequenceContext,
    *,
    index_head_dim: int,
    index_topk: int,
    query_chunk_size: int | None = None,
) -> torch.Tensor:
    _, query_len, index_n_heads, _ = q.shape
    weights = (weights * (index_n_heads**-0.5)).contiguous()
    if query_chunk_size is not None:
        raise ValueError("query-chunk Indexer selection requires a TileLang selector")
    kv_len = k.shape[1]
    scores = torch.einsum("bshd,btd->bsht", q.float(), k.float()) * (index_head_dim**-0.5)
    scores = torch.relu(scores)
    index_scores = torch.einsum("bsht,bsh->bst", scores, weights)

    packed_mask = _packed_causal_mask(seq_ctx, query_len, kv_len, q.device)
    index_scores = index_scores.masked_fill(~packed_mask.unsqueeze(0), float("-inf"))

    topk = min(index_topk, kv_len)
    topk_scores, topk_indices = index_scores.topk(topk, dim=-1)
    topk_indices = topk_indices.masked_fill(topk_scores == -torch.inf, -1)
    return topk_indices.squeeze(0).unsqueeze(1).to(torch.int32)


def _packed_causal_mask(seq_ctx: SequenceContext, query_len: int, kv_len: int, device: torch.device) -> torch.Tensor:
    starts, ends = seq_ctx.packed_causal_query_ranges(query_len, device)
    cols = torch.arange(kv_len, device=device)[None, :]
    return (cols >= starts[:, None]) & (cols < ends[:, None])
