# Copyright (c) OpenMMLab. All rights reserved.
"""Shared tree-packed linear-attention helpers for GatedDeltaNet and KDA.

Two small pieces make hybrid tree packing exact without touching any FLA kernel:

* :func:`apply_tree_conv1d_boundary_patch` overwrites the ``<= 3`` leading boundary tokens of
  every non-root segment with the exact 4-tap FIR convolution over their tree ancestors (the
  zero-state varlen ``causal_conv1d`` already computes every other token exactly).
* :func:`tree_chunk_linear_attn` dispatches each topological level as a contiguous zero-copy
  slice, passing ``prev_states.index_select(0, parent_local_idx)`` as the FP32 initial state so
  autograd accumulates ``dht[parent] = sum(dh0[children])`` automatically.
"""

from __future__ import annotations

import os
from collections.abc import Callable

import torch
import torch.nn.functional as F

from xtuner.v1.ops.tree_packing import TreeAttentionMeta


def _apply_boundary_activation(acc: torch.Tensor, activation: str | None) -> torch.Tensor:
    if activation is None:
        return acc
    if activation in ("silu", "swish"):
        return F.silu(acc)
    raise ValueError(f"Unsupported tree conv activation: {activation!r}")


def _effective_weight(weight: torch.Tensor, x_dtype: torch.dtype, round_weight_dtype: bool) -> torch.Tensor:
    if not round_weight_dtype:
        return weight
    w_fwd = weight.to(x_dtype)
    if w_fwd.dtype == weight.dtype:
        return weight
    # Straight-through estimator: forward value is the activation-dtype-rounded weight
    # promoted back to the master dtype, while the gradient flows identity to the FP32 master.
    return weight + (w_fwd.to(weight.dtype) - weight).detach()


class _TreeConvBoundaryOverwrite(torch.autograd.Function):
    """Zero-copy in-place boundary overwrite on a freshly produced conv output.

    Does not call ``ctx.mark_dirty(y_base)`` so outputs that are views created inside a custom
    ``autograd.Function`` (such as FLA's ``CausalConv1dFunction`` returning ``y.view(shape)``)
    still overwrite their backing storage without tripping PyTorch's view+inplace-on-custom-
    Function check. Mutating ``y_base.detach()`` still bumps the underlying version counter so
    an upstream node that erroneously saved ``y_base`` for backward is still caught.
    """

    @staticmethod
    def forward(ctx, y_base: torch.Tensor, y_patch: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(pos)
        out = y_base.detach()
        out[0, pos] = y_patch
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (pos,) = ctx.saved_tensors
        grad_patch = grad_out[0, pos].clone()
        # ``grad_out`` may be shared with sibling branches or owned by the caller
        # (e.g. ``torch.autograd.grad(..., grad_outputs=g)``); always clone before zeroing.
        grad_base = grad_out.clone()
        grad_base[0, pos] = 0
        return grad_base, grad_patch, None


def apply_tree_conv1d_boundary_patch(
    y_base: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    meta: TreeAttentionMeta,
    round_weight_dtype: bool = False,
    inplace: bool = False,
) -> torch.Tensor:
    """Overwrite non-root segment leading tokens with exact ancestor 4-tap
    convolution.

    ``y_base`` is the output of a zero-state varlen ``causal_conv1d`` over ``x`` using
    ``meta.all_seg_cu_seqlens``. For every non-root segment only its first ``<= 3`` tokens have
    ancestors outside the segment; those rows are recomputed from ``meta.conv_patch_win``
    (``[anc_3, anc_2, anc_1, t]``, ``-1`` before the root) with FP32 accumulation plus the
    configured activation, then scattered over ``y_base``. Autograd zeroes the baseline gradient
    on overwritten rows and accumulates multi-branch ``dx/dw/db`` onto shared ancestors.

    Args:
        y_base (torch.Tensor): Baseline conv output of shape ``(1, L, D)``.
        x (torch.Tensor): Conv input of shape ``(1, L, D)``.
        weight (torch.Tensor): Depthwise conv weight of shape ``(D, W)``.
        bias (torch.Tensor | None): Optional per-channel bias of shape ``(D,)``.
        activation (str | None): ``"silu"``/``"swish"`` or ``None``.
        meta (TreeAttentionMeta): Tree metadata holding ``conv_patch_pos``/``conv_patch_win``.
        round_weight_dtype (bool): Use KDA's FP32-master-weight BF16-rounding forward contract
            through an STE so weight gradients stay in the master dtype.
        inplace (bool): Overwrite a verified fresh, contiguous ``y_base`` in place instead of
            allocating a full clone via ``scatter``. Only safe when ``y_base`` is not saved by
            an upstream autograd node and has no other consumer.

    Returns:
        torch.Tensor: Patched output of shape ``(1, L, D)``.
    """
    pos = meta.conv_patch_pos.to(device=x.device, dtype=torch.long)
    if pos.numel() == 0:
        return y_base
    win = meta.conv_patch_win.to(device=x.device, dtype=torch.long)
    if x.shape[1] != meta.num_tokens:
        raise ValueError(f"conv input length ({x.shape[1]}) does not match tree meta ({meta.num_tokens})")
    if weight.shape[-1] != win.shape[-1]:
        raise ValueError(f"conv weight width ({weight.shape[-1]}) does not match patch window ({win.shape[-1]})")

    w_eff = _effective_weight(weight, x.dtype, round_weight_dtype)
    valid = win >= 0
    safe_win = torch.where(valid, win, torch.zeros_like(win))
    x_win = x[0][safe_win] * valid.unsqueeze(-1).to(x.dtype)

    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    acc = torch.einsum("mwd,dw->md", x_win.to(acc_dtype), w_eff.to(acc_dtype))
    if bias is not None:
        b_eff = _effective_weight(bias, x.dtype, round_weight_dtype)
        acc = acc + b_eff.to(acc_dtype).unsqueeze(0)
    y_patch = _apply_boundary_activation(acc, activation).to(y_base.dtype)
    if inplace and not torch.compiler.is_compiling() and y_base.is_contiguous():
        base = y_base._base if y_base._is_view() else None
        is_grad_leaf = (y_base.is_leaf and y_base.requires_grad) or (
            base is not None and base.is_leaf and base.requires_grad
        )
        if not is_grad_leaf:
            if not torch.is_grad_enabled():
                y_base[0, pos] = y_patch
                return y_base
            return _TreeConvBoundaryOverwrite.apply(y_base, y_patch, pos)
    scatter_idx = pos.view(1, -1, 1).expand(1, -1, y_base.shape[-1])
    return y_base.scatter(1, scatter_idx, y_patch.unsqueeze(0))


@torch._dynamo.disable
def tree_chunk_linear_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    meta: TreeAttentionMeta,
    chunk_fn: Callable[..., tuple[torch.Tensor, torch.Tensor | None]],
    **kwargs,
) -> torch.Tensor:
    """Run a chunked linear-recurrence kernel level-by-level over a tree pack.

    Each ``meta.levels`` entry is a contiguous ``[start, end)`` slice, so all linear inputs are
    zero-copy views. Non-root levels receive ``prev_states.index_select(0, parent_local_idx)``
    as the FP32 ``initial_state``; levels that own children request ``output_final_state=True``.
    Gaps not covered by any level (tail padding, or mid-pack padding produced by
    ``SequenceContext.cat``) are filled with zeros.

    Args:
        q (torch.Tensor): Queries of shape ``(1, L, H, K)``.
        k (torch.Tensor): Keys of shape ``(1, L, H, K)``.
        v (torch.Tensor): Values of shape ``(1, L, H, V)``.
        g (torch.Tensor): Log-space forget gate of shape ``(1, L, H)`` or ``(1, L, H, K)``.
        beta (torch.Tensor): Betas of shape ``(1, L, H)``.
        meta (TreeAttentionMeta): Topological level-order tree metadata.
        chunk_fn (Callable): Kernel accepting ``initial_state``/``output_final_state`` and
            returning ``(output, final_state)``.
        **kwargs: Extra keyword arguments forwarded to ``chunk_fn`` on every level call.

    Returns:
        torch.Tensor: Output of shape ``(1, L, H, V)``.
    """
    if os.environ.get("FLA_USE_TMA", "0").strip() == "1":
        raise RuntimeError(
            "FLA_USE_TMA=1 is unsafe for tree-packed short segments (solve_tril TMA store race); "
            "export FLA_USE_TMA=0 before running tree linear attention"
        )
    if q.shape[1] != meta.num_tokens:
        raise ValueError(f"linear-attention input length ({q.shape[1]}) does not match tree meta ({meta.num_tokens})")
    levels = meta.levels
    child_levels: dict[int, list[int]] = {}
    for idx, level in enumerate(levels):
        if level.parent_local_idx is not None:
            if level.parent_level_idx is None:
                raise ValueError("Non-root tree level requires parent_level_idx")
            child_levels.setdefault(level.parent_level_idx, []).append(idx)

    states: dict[int, torch.Tensor] = {}
    outputs: list[tuple[int, int, torch.Tensor]] = []
    for idx, level in enumerate(levels):
        lo, hi = level.start, level.end
        if hi <= lo:
            continue
        h0: torch.Tensor | None = None
        if level.parent_local_idx is not None:
            parent_idx = level.parent_level_idx
            if parent_idx is None or parent_idx not in states:
                raise RuntimeError("Tree level parent state is unavailable")
            parent_states = states[parent_idx]
            parent_local = level.parent_local_idx.to(parent_states.device)
            h0 = parent_states.index_select(0, parent_local)
        need_final = idx in child_levels
        result = chunk_fn(
            q=q[:, lo:hi],
            k=k[:, lo:hi],
            v=v[:, lo:hi],
            g=g[:, lo:hi],
            beta=beta[:, lo:hi],
            initial_state=h0,
            output_final_state=need_final,
            cu_seqlens=level.cu_seqlens.to(q.device),
            cu_seqlens_cpu=level.cu_seqlens_cpu,
            **kwargs,
        )
        if isinstance(result, tuple):
            o_lvl, final_state = result[0], result[1]
        else:
            o_lvl, final_state = result, None
        if need_final:
            if final_state is None:
                raise RuntimeError("chunk_fn did not return a final state for a parent tree level")
            states[idx] = final_state
        outputs.append((lo, hi, o_lvl))

    total_len = q.shape[1]
    if not outputs:
        return v.new_zeros((v.shape[0], total_len, v.shape[2], v.shape[3]))
    outputs.sort(key=lambda item: item[0])
    template = outputs[0][2]
    pieces: list[torch.Tensor] = []
    cursor = 0
    for lo, hi, o_lvl in outputs:
        if lo < cursor:
            raise RuntimeError("Tree level slices must not overlap")
        if lo > cursor:
            pieces.append(template.new_zeros((template.shape[0], lo - cursor, *template.shape[2:])))
        pieces.append(o_lvl)
        cursor = hi
    if cursor < total_len:
        pieces.append(template.new_zeros((template.shape[0], total_len - cursor, *template.shape[2:])))
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
