# Copyright (c) OpenMMLab. All rights reserved.
"""Segment-level Hopper FlashAttention-3 (``Tree-FA3``) for hybrid tree
packing.

A tree pack's Segment-Euler mask is exactly the union of:

* one causal self-attention call over every physical segment (plus padding), and
* one non-causal cross-attention call per ancestor depth ``d``, where each depth-``d``
  ancestor segment's keys are attended by all of its deeper descendants.

Running those calls through XTuner's already-registered FA3 varlen ops and merging the
outputs with an FP32 online-softmax LSE merge avoids Triton ``flex_attention`` compilation,
``BlockMask`` construction, and any KV duplication. The backward pass is exact in a single
pass per stage by feeding FA3 the merged ``(out_total, lse_total)`` ring-attention identity.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

from xtuner.v1.ops.attn_imp import AttnOpOutputs
from xtuner.v1.ops.tree_packing import TreeAttentionMeta


Fa3ForwardFn = Callable[
    [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float, bool],
    tuple[torch.Tensor, torch.Tensor],
]
Fa3BackwardFn = Callable[..., None]

_PLAN_CACHE_ATTR = "_tree_fa3_plan_cache"


@dataclass
class TreeFA3Stage:
    """One depth-``d`` non-causal cross-attention varlen stage.

    Args:
        cu_q (torch.Tensor): Query segment offsets ``[n_groups + 1]`` on the compute device.
        cu_k (torch.Tensor): Key/value segment offsets ``[n_groups + 1]`` on the compute device.
        max_q_t (torch.Tensor): 0-d CPU ``int32`` scalar of the longest query group.
        max_k_t (torch.Tensor): 0-d CPU ``int32`` scalar of the longest ancestor segment.
        q_slices (tuple[tuple[int, int], ...]): Coalesced physical query slices matching ``cu_q`` order.
        k_slices (tuple[tuple[int, int], ...]): Coalesced physical key/value slices matching ``cu_k`` order.
    """

    cu_q: torch.Tensor
    cu_k: torch.Tensor
    max_q_t: torch.Tensor
    max_k_t: torch.Tensor
    q_slices: tuple[tuple[int, int], ...]
    k_slices: tuple[tuple[int, int], ...]


@dataclass
class TreeFA3Plan:
    """Compiled segment-level attention plan for one :class:`TreeAttentionMeta`
    and device.

    Args:
        all_seg_cu (torch.Tensor): ``int32`` offsets covering every real segment and padding.
        max_seg_len_t (torch.Tensor): 0-d CPU ``int32`` scalar of the longest physical segment.
        cross_stages (tuple[TreeFA3Stage, ...]): Non-causal ancestor-depth stages in order.
        seg_starts (tuple[int, ...]): Physical start token of every real segment.
        seg_ends (tuple[int, ...]): Physical exclusive end token of every real segment.
        seg_parents (tuple[int, ...]): Parent real-segment index, ``-1`` for roots.
        seg_depths (tuple[int, ...]): Topological level of every real segment.
    """

    all_seg_cu: torch.Tensor
    max_seg_len_t: torch.Tensor
    cross_stages: tuple[TreeFA3Stage, ...]
    seg_starts: tuple[int, ...] = ()
    seg_ends: tuple[int, ...] = ()
    seg_parents: tuple[int, ...] = ()
    seg_depths: tuple[int, ...] = ()


def build_tree_fa3_plan(meta: TreeAttentionMeta, device: torch.device | str) -> TreeFA3Plan:
    """Build (and cache per device) the exact segment-level Tree-FA3 plan.

    The plan reconstructs every real segment's parent/depth from ``meta.levels``, so it
    supports both single packs and ``SequenceContext.cat`` concatenated multi-packs.

    Args:
        meta (TreeAttentionMeta): Tree metadata holding ``levels`` and segment offsets.
        device (torch.device | str): Target device for the varlen offset tensors.

    Returns:
        TreeFA3Plan: Cached plan ready for :func:`tree_flash_attn_v3`.
    """
    target = torch.device(device)
    cache: dict[torch.device, TreeFA3Plan] | None = getattr(meta, _PLAN_CACHE_ATTR, None)
    if cache is not None and target in cache:
        return cache[target]
    plan = _build_tree_fa3_plan(meta, target)
    if cache is None:
        cache = {}
        setattr(meta, _PLAN_CACHE_ATTR, cache)
    cache[target] = plan
    return plan


@torch._dynamo.disable
def is_tree_fa3_available() -> bool:
    """Return whether the native Hopper FA3 varlen ops are enabled and
    importable.

    Returns:
        bool: ``True`` only when ``XTUNER_USE_FA3=1`` and the registered FA3 varlen ops
        are present.
    """
    if os.environ.get("XTUNER_USE_FA3", "0") != "1" or not torch.cuda.is_available():
        return False
    try:
        fa3_gpu = importlib.import_module("xtuner.v1.ops.flash_attn.gpu")
    except (ImportError, AttributeError, RuntimeError):
        return False
    return getattr(fa3_gpu, "_flash_attn_varlen_forward_v3", None) is not None and (
        getattr(fa3_gpu, "_flash_attn_varlen_backward_v3", None) is not None
    )


@torch._dynamo.disable
def tree_flash_attn_v3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    meta: TreeAttentionMeta,
    softmax_scale: float | None = None,
    deterministic: bool = False,
    *,
    fwd_op: Fa3ForwardFn | None = None,
    bwd_op: Fa3BackwardFn | None = None,
) -> AttnOpOutputs:
    """Exact segment-level Hopper FA3 tree attention for ``(1, H, L, D)``
    states.

    Args:
        q (torch.Tensor): Query states ``(1, H_q, L, D)``.
        k (torch.Tensor): Key states ``(1, H_kv, L, D)`` supporting GQA.
        v (torch.Tensor): Value states ``(1, H_kv, L, D)`` supporting GQA.
        meta (TreeAttentionMeta): Tree metadata whose token length matches ``L``.
        softmax_scale (float | None): Attention scale; defaults to ``D ** -0.5``.
        deterministic (bool): Forwarded to the FA3 backward kernel.
        fwd_op (Fa3ForwardFn | None): Optional varlen forward primitive override.
        bwd_op (Fa3BackwardFn | None): Optional varlen backward primitive override.

    Returns:
        AttnOpOutputs: ``{"raw_output": (1, L, H_q, D), "softmax_lse": (H_q, L)}``.
    """
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError(
            f"tree_flash_attn_v3 expects (1, H, L, D) tensors; got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    if q.size(0) != 1 or k.size(0) != 1 or v.size(0) != 1:
        raise ValueError("tree_flash_attn_v3 only supports batch size 1")
    if q.size(2) != meta.num_tokens or k.size(2) != meta.num_tokens or v.size(2) != meta.num_tokens:
        raise ValueError(
            f"tree meta length ({meta.num_tokens}) must match q/k/v sequence length "
            f"({q.size(2)}, {k.size(2)}, {v.size(2)})"
        )
    if softmax_scale is None:
        softmax_scale = q.size(-1) ** -0.5
    if fwd_op is None:
        fwd_op = _default_fwd_op
    if bwd_op is None:
        bwd_op = _default_bwd_op

    plan = build_tree_fa3_plan(meta, q.device)
    q3 = q.transpose(1, 2).squeeze(0)
    k3 = k.transpose(1, 2).squeeze(0)
    v3 = v.transpose(1, 2).squeeze(0)
    out3, lse = _TreeFlashAttnFn.apply(q3, k3, v3, plan, float(softmax_scale), bool(deterministic), fwd_op, bwd_op)
    raw_output = out3.unsqueeze(0).contiguous()
    return {"raw_output": raw_output, "softmax_lse": lse.detach()}


def _build_tree_fa3_plan(meta: TreeAttentionMeta, device: torch.device) -> TreeFA3Plan:
    seg_starts: list[int] = []
    seg_ends: list[int] = []
    seg_parents: list[int] = []
    seg_depths: list[int] = []
    level_first_seg: list[int] = []
    level_seg_counts: list[int] = []

    for lv_idx, lv in enumerate(meta.levels):
        level_first_seg.append(len(seg_starts))
        cu = lv.cu_seqlens_cpu.tolist()
        n_s = len(cu) - 1
        if n_s < 1:
            level_seg_counts.append(0)
            continue
        if int(cu[-1]) != lv.end - lv.start:
            raise ValueError(
                f"Tree level {lv_idx} cu_seqlens end ({int(cu[-1])}) does not match slice length ({lv.end - lv.start})"
            )
        parent_local: list[int] | None = None
        if lv.parent_local_idx is not None:
            if lv.parent_level_idx is None:
                raise ValueError("Non-root tree level requires parent_level_idx")
            if lv.parent_level_idx < 0 or lv.parent_level_idx >= lv_idx:
                raise ValueError(f"Tree level {lv_idx} parent_level_idx {lv.parent_level_idx} must precede the level")
            parent_local = [int(x) for x in lv.parent_local_idx.tolist()]
            if len(parent_local) != n_s:
                raise ValueError(
                    f"Tree level {lv_idx} parent_local_idx length ({len(parent_local)}) does not match "
                    f"segment count ({n_s})"
                )
        for i in range(n_s):
            start = lv.start + int(cu[i])
            end = lv.start + int(cu[i + 1])
            if end <= start:
                raise ValueError(f"Tree level {lv_idx} segment {i} has non-positive length ({start}, {end})")
            seg_starts.append(start)
            seg_ends.append(end)
            if parent_local is None:
                seg_parents.append(-1)
                seg_depths.append(0)
            else:
                assert lv.parent_level_idx is not None
                p_local = parent_local[i]
                if p_local < 0 or p_local >= level_seg_counts[lv.parent_level_idx]:
                    raise ValueError(
                        f"Tree level {lv_idx} segment {i} parent_local_idx {p_local} out of range "
                        f"[0, {level_seg_counts[lv.parent_level_idx]})"
                    )
                parent = level_first_seg[lv.parent_level_idx] + p_local
                seg_parents.append(parent)
                seg_depths.append(seg_depths[parent] + 1)
        level_seg_counts.append(n_s)

    all_seg_cu = meta.all_seg_cu_seqlens.to(device=device, dtype=torch.int32).contiguous()
    cu_cpu = meta.all_seg_cu_seqlens_cpu
    if cu_cpu.numel() > 1:
        max_seg_len = int((cu_cpu[1:] - cu_cpu[:-1]).max().item())
    else:
        max_seg_len = 1
    if max_seg_len < 1:
        max_seg_len = 1
    max_seg_len_t = torch.tensor(max_seg_len, dtype=torch.int32)

    max_depth = max(seg_depths) if seg_depths else 0
    stages: list[TreeFA3Stage] = []
    for d in range(max_depth):
        groups: dict[int, list[int]] = {}
        for s, depth in enumerate(seg_depths):
            if depth <= d:
                continue
            ancestor = s
            while seg_depths[ancestor] > d:
                ancestor = seg_parents[ancestor]
            if ancestor < 0:
                raise ValueError(f"Tree segment {s} has no ancestor at depth {d}")
            groups.setdefault(ancestor, []).append(s)
        if not groups:
            continue

        cu_q_list = [0]
        cu_k_list = [0]
        q_raw: list[tuple[int, int]] = []
        k_raw: list[tuple[int, int]] = []
        for ancestor in sorted(groups, key=lambda idx: seg_starts[idx]):
            k_raw.append((seg_starts[ancestor], seg_ends[ancestor]))
            cu_k_list.append(cu_k_list[-1] + seg_ends[ancestor] - seg_starts[ancestor])
            group_q_len = 0
            for s in sorted(groups[ancestor], key=lambda idx: seg_starts[idx]):
                q_raw.append((seg_starts[s], seg_ends[s]))
                group_q_len += seg_ends[s] - seg_starts[s]
            cu_q_list.append(cu_q_list[-1] + group_q_len)

        max_q_d = max(cu_q_list[i + 1] - cu_q_list[i] for i in range(len(cu_q_list) - 1))
        max_k_d = max(cu_k_list[i + 1] - cu_k_list[i] for i in range(len(cu_k_list) - 1))
        stages.append(
            TreeFA3Stage(
                cu_q=torch.tensor(cu_q_list, dtype=torch.int32, device=device).contiguous(),
                cu_k=torch.tensor(cu_k_list, dtype=torch.int32, device=device).contiguous(),
                max_q_t=torch.tensor(max_q_d, dtype=torch.int32),
                max_k_t=torch.tensor(max_k_d, dtype=torch.int32),
                q_slices=_coalesce_slices(q_raw),
                k_slices=_coalesce_slices(k_raw),
            )
        )

    return TreeFA3Plan(
        all_seg_cu=all_seg_cu,
        max_seg_len_t=max_seg_len_t,
        cross_stages=tuple(stages),
        seg_starts=tuple(seg_starts),
        seg_ends=tuple(seg_ends),
        seg_parents=tuple(seg_parents),
        seg_depths=tuple(seg_depths),
    )


def _coalesce_slices(slices: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    merged: list[tuple[int, int]] = []
    for lo, hi in slices:
        if hi <= lo:
            continue
        if merged and merged[-1][1] == lo:
            merged[-1] = (merged[-1][0], hi)
        else:
            merged.append((lo, hi))
    return tuple(merged)


def _gather_dim0(x: torch.Tensor, slices: tuple[tuple[int, int], ...]) -> torch.Tensor:
    if not slices:
        return x.new_empty((0, *x.shape[1:]))
    if len(slices) == 1:
        lo, hi = slices[0]
        return x[lo:hi]
    return torch.cat([x[lo:hi] for lo, hi in slices], dim=0)


def _gather_dim1(x: torch.Tensor, slices: tuple[tuple[int, int], ...]) -> torch.Tensor:
    if not slices:
        return x.new_empty((x.shape[0], 0))
    if len(slices) == 1:
        lo, hi = slices[0]
        return x[:, lo:hi]
    return torch.cat([x[:, lo:hi] for lo, hi in slices], dim=1)


def _write_slices_dim0(dst: torch.Tensor, slices: tuple[tuple[int, int], ...], src: torch.Tensor) -> None:
    offset = 0
    for lo, hi in slices:
        n = hi - lo
        dst[lo:hi] = src[offset : offset + n]
        offset += n
    if offset != src.shape[0]:
        raise RuntimeError(f"slice write length mismatch: wrote {offset}, source has {src.shape[0]}")


def _write_slices_dim1(dst: torch.Tensor, slices: tuple[tuple[int, int], ...], src: torch.Tensor) -> None:
    offset = 0
    for lo, hi in slices:
        n = hi - lo
        dst[:, lo:hi] = src[:, offset : offset + n]
        offset += n
    if offset != src.shape[1]:
        raise RuntimeError(f"slice write length mismatch: wrote {offset}, source has {src.shape[1]}")


def _add_slices_dim0(dst: torch.Tensor, slices: tuple[tuple[int, int], ...], src: torch.Tensor) -> None:
    offset = 0
    for lo, hi in slices:
        n = hi - lo
        dst[lo:hi].add_(src[offset : offset + n])
        offset += n
    if offset != src.shape[0]:
        raise RuntimeError(f"slice accumulate length mismatch: read {offset}, source has {src.shape[0]}")


def _maybe_contiguous(x: torch.Tensor) -> torch.Tensor:
    return x if x.is_contiguous() else x.contiguous()


def _causal_allow(nq: int, nk: int, device: torch.device) -> torch.Tensor:
    q_idx = torch.arange(nq, device=device).unsqueeze(1)
    k_idx = torch.arange(nk, device=device).unsqueeze(0)
    return k_idx <= q_idx + (nk - nq)


def _cpu_varlen_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q_t: torch.Tensor,
    max_k_t: torch.Tensor,
    softmax_scale: float,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    del max_q_t, max_k_t
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    n_rep = num_q_heads // num_kv_heads
    out = torch.empty_like(q)
    lse = torch.empty((num_q_heads, q.shape[0]), dtype=torch.float32, device=q.device)
    cu_q_list = cu_q.tolist()
    cu_k_list = cu_k.tolist()
    for seg in range(len(cu_q_list) - 1):
        q_lo, q_hi = int(cu_q_list[seg]), int(cu_q_list[seg + 1])
        k_lo, k_hi = int(cu_k_list[seg]), int(cu_k_list[seg + 1])
        if q_hi <= q_lo:
            continue
        nq = q_hi - q_lo
        nk = k_hi - k_lo
        q_s = q[q_lo:q_hi].float()
        k_s = k[k_lo:k_hi].float()
        v_s = v[k_lo:k_hi].float()
        if n_rep != 1:
            k_s = k_s.repeat_interleave(n_rep, dim=1)
            v_s = v_s.repeat_interleave(n_rep, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q_s, k_s) * softmax_scale
        if causal:
            allow = _causal_allow(nq, nk, q.device)
            scores = scores.masked_fill(~allow, float("-inf"))
        all_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
        safe_scores = scores.masked_fill(all_masked, 0.0)
        lse_seg = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(safe_scores, dim=-1).masked_fill(all_masked, 0.0)
        out_seg = torch.einsum("hqk,khd->qhd", probs, v_s)
        out[q_lo:q_hi] = out_seg.to(q.dtype)
        lse[:, q_lo:q_hi] = lse_seg
    return out, lse


def _cpu_varlen_bwd(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q_t: torch.Tensor,
    max_k_t: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    deterministic: bool = False,
) -> None:
    del max_q_t, max_k_t, deterministic
    num_q_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        raise ValueError(f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    n_rep = num_q_heads // num_kv_heads
    dq.zero_()
    dk.zero_()
    dv.zero_()
    cu_q_list = cu_q.tolist()
    cu_k_list = cu_k.tolist()
    for seg in range(len(cu_q_list) - 1):
        q_lo, q_hi = int(cu_q_list[seg]), int(cu_q_list[seg + 1])
        k_lo, k_hi = int(cu_k_list[seg]), int(cu_k_list[seg + 1])
        if q_hi <= q_lo:
            continue
        nq = q_hi - q_lo
        nk = k_hi - k_lo
        q_s = q[q_lo:q_hi].float()
        k_s = k[k_lo:k_hi].float()
        v_s = v[k_lo:k_hi].float()
        do_s = dout[q_lo:q_hi].float()
        out_s = out[q_lo:q_hi].float()
        lse_s = softmax_lse[:, q_lo:q_hi].float()
        if n_rep != 1:
            k_s = k_s.repeat_interleave(n_rep, dim=1)
            v_s = v_s.repeat_interleave(n_rep, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q_s, k_s) * softmax_scale
        if causal:
            allow = _causal_allow(nq, nk, q.device)
            scores = scores.masked_fill(~allow, float("-inf"))
        finite_lse = torch.isfinite(lse_s)
        safe_lse = torch.where(finite_lse, lse_s, torch.zeros_like(lse_s))
        probs = torch.exp(scores - safe_lse.unsqueeze(-1))
        d_p = torch.einsum("qhd,khd->hqk", do_s, v_s)
        delta = (out_s * do_s).sum(dim=-1).transpose(0, 1)
        d_s = probs * (d_p - delta.unsqueeze(-1))
        dq_s = (softmax_scale * torch.einsum("hqk,khd->qhd", d_s, k_s)).to(dq.dtype)
        dk_full = softmax_scale * torch.einsum("hqk,qhd->khd", d_s, q_s)
        dv_full = torch.einsum("hqk,qhd->khd", probs, do_s)
        dk_s = dk_full.reshape(nk, num_kv_heads, n_rep, -1).sum(dim=2).to(dk.dtype)
        dv_s = dv_full.reshape(nk, num_kv_heads, n_rep, -1).sum(dim=2).to(dv.dtype)
        dq[q_lo:q_hi] = dq_s
        dk[k_lo:k_hi] = dk_s
        dv[k_lo:k_hi] = dv_s


def _default_fwd_op(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q_t: torch.Tensor,
    max_k_t: torch.Tensor,
    softmax_scale: float,
    causal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    if q.device.type == "cpu":
        return _cpu_varlen_fwd(q, k, v, cu_q, cu_k, max_q_t, max_k_t, softmax_scale, causal)
    from xtuner.v1.ops.flash_attn.gpu import _flash_attn_varlen_forward_v3

    return _flash_attn_varlen_forward_v3(q, k, v, cu_q, cu_k, max_q_t, max_k_t, softmax_scale, causal)


def _default_bwd_op(
    dout: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    softmax_lse: torch.Tensor,
    cu_q: torch.Tensor,
    cu_k: torch.Tensor,
    max_q_t: torch.Tensor,
    max_k_t: torch.Tensor,
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    softmax_scale: float,
    causal: bool,
    deterministic: bool = False,
) -> None:
    if q.device.type == "cpu":
        _cpu_varlen_bwd(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            cu_q,
            cu_k,
            max_q_t,
            max_k_t,
            dq,
            dk,
            dv,
            softmax_scale,
            causal,
            deterministic,
        )
        return
    from xtuner.v1.ops.flash_attn.gpu import _flash_attn_varlen_backward_v3

    _flash_attn_varlen_backward_v3(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        cu_q,
        cu_k,
        max_q_t,
        max_k_t,
        dq,
        dk,
        dv,
        softmax_scale,
        causal,
        -1,
        -1,
        0.0,
        deterministic,
    )


class _TreeFlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        plan: TreeFA3Plan,
        softmax_scale: float,
        deterministic: bool,
        fwd_op: Fa3ForwardFn,
        bwd_op: Fa3BackwardFn,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = _maybe_contiguous(q)
        k = _maybe_contiguous(k)
        v = _maybe_contiguous(v)
        out_self, lse_self = fwd_op(
            q,
            k,
            v,
            plan.all_seg_cu,
            plan.all_seg_cu,
            plan.max_seg_len_t,
            plan.max_seg_len_t,
            softmax_scale,
            True,
        )
        if not plan.cross_stages:
            out_total = out_self
            lse_total = lse_self
        else:
            out_acc = out_self.float()
            lse_acc = lse_self.float().clone()
            for st in plan.cross_stages:
                q_d = _gather_dim0(q, st.q_slices)
                k_d = _gather_dim0(k, st.k_slices)
                v_d = _gather_dim0(v, st.k_slices)
                out_d, lse_d = fwd_op(
                    q_d,
                    k_d,
                    v_d,
                    st.cu_q,
                    st.cu_k,
                    st.max_q_t,
                    st.max_k_t,
                    softmax_scale,
                    False,
                )
                out_cur = _gather_dim0(out_acc, st.q_slices)
                lse_cur = _gather_dim1(lse_acc, st.q_slices)
                lse_new = torch.logaddexp(lse_cur, lse_d)
                w_d = torch.sigmoid(lse_d - lse_cur).transpose(0, 1).unsqueeze(-1)
                out_new = out_cur * (1.0 - w_d) + out_d.float() * w_d
                _write_slices_dim0(out_acc, st.q_slices, out_new)
                _write_slices_dim1(lse_acc, st.q_slices, lse_new)
            out_total = out_acc.to(q.dtype).contiguous()
            lse_total = lse_acc.contiguous()
        ctx.save_for_backward(q, k, v, out_total, lse_total)
        ctx.plan = plan
        ctx.softmax_scale = softmax_scale
        ctx.deterministic = deterministic
        ctx.bwd_op = bwd_op
        return out_total, lse_total

    @staticmethod
    def backward(
        ctx: Any,
        dout: torch.Tensor,
        _dlse: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, None, None, None, None, None]:
        q, k, v, out_total, lse_total = ctx.saved_tensors
        plan: TreeFA3Plan = ctx.plan
        softmax_scale: float = ctx.softmax_scale
        deterministic: bool = ctx.deterministic
        bwd_op: Fa3BackwardFn = ctx.bwd_op
        dout = _maybe_contiguous(dout)
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        bwd_op(
            dout,
            q,
            k,
            v,
            out_total,
            lse_total,
            plan.all_seg_cu,
            plan.all_seg_cu,
            plan.max_seg_len_t,
            plan.max_seg_len_t,
            dq,
            dk,
            dv,
            softmax_scale,
            True,
            deterministic=deterministic,
        )
        for st in plan.cross_stages:
            dout_d = _gather_dim0(dout, st.q_slices).contiguous()
            q_d = _gather_dim0(q, st.q_slices).contiguous()
            out_d = _gather_dim0(out_total, st.q_slices).contiguous()
            lse_d = _gather_dim1(lse_total, st.q_slices).contiguous()
            k_d = _gather_dim0(k, st.k_slices).contiguous()
            v_d = _gather_dim0(v, st.k_slices).contiguous()
            dq_d = torch.empty_like(q_d)
            dk_d = torch.empty_like(k_d)
            dv_d = torch.empty_like(v_d)
            bwd_op(
                dout_d,
                q_d,
                k_d,
                v_d,
                out_d,
                lse_d,
                st.cu_q,
                st.cu_k,
                st.max_q_t,
                st.max_k_t,
                dq_d,
                dk_d,
                dv_d,
                softmax_scale,
                False,
                deterministic=deterministic,
            )
            _add_slices_dim0(dq, st.q_slices, dq_d)
            _add_slices_dim0(dk, st.k_slices, dk_d)
            _add_slices_dim0(dv, st.k_slices, dv_d)
        return dq, dk, dv, None, None, None, None, None
