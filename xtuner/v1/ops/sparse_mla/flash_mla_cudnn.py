# Copyright (c) OpenMMLab. All rights reserved.
"""FlashMLA forward + cuDNN backward SparseMLA backend for GLM-5.3-Flash's NoPE
DSA, with the attention sink of DeepSeek-V4.1 as an option.

Design doc section 3.5.2: NoPE's absorbed latent is 512-wide (``qk_rope_head_dim=0``, no
rope tail to concatenate), which FlashMLA supports natively (Automodel's
``_SUPPORTED_ATTENTION_HEAD_DIMS = (512, 576)``) and XTuner's existing cuDNN backward has no
head-dim hardcoding either. Neither of XTuner's existing two-kernel backends works as-is:
``flash_mla`` pairs FlashMLA fwd with a **TileLang** bwd (``tail_dim=0`` triggers
``next_power_of_2(0) == 2`` in that kernel), and ``cudnn_dsa`` pairs a **TileLang** fwd with
cuDNN bwd (same ``tail_dim=0`` problem, on the forward side). This backend pairs the two
halves that don't touch TileLang at all, so no kernel needs the NoPE ``tail_dim=0`` fix.

This module intentionally does not import ``flash_mla.py``'s ``_flash_mla_sparse_forward`` --
that op's ``register_autograd`` is permanently wired to the TileLang backward. Instead it
calls the same underlying ``flash_mla_sparse_fwd`` kernel through its own custom op, paired
with cuDNN's backward custom op from ``cudnn_dsa.py``.

The attention sink (``attn_sink``) is one more logit in every query's softmax, per head, with
a zero value vector. FlashMLA's forward takes it and returns the output already weighing the
sink; cuDNN's backward returns the gradients of the query, of the K/V and of the sink. Without
``attn_sink`` nothing changes for GLM.
"""

import inspect
from typing import Any

import torch
from torch import Tensor

from .cudnn_dsa import (
    _cudnn_dsa_sparse_mla_backward_op,
    _cudnn_dsa_sparse_mla_backward_with_sink_op,
    ensure_cudnn_dsa_runtime_available,
)
from .flash_mla import _FLASH_MLA_HEAD_ALIGNMENT, ensure_flash_mla_runtime_available
from .protocol import SparseMLAOutputs
from .tilelang import validate_sparse_mla_inputs


def flash_mla_cudnn_sparse_mla(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    scaling: float | None,
    value_dim: int | None = None,
    *,
    attn_sink: torch.Tensor | None = None,
    compacted_topk: tuple[torch.Tensor, torch.Tensor] | None = None,
    valid_query_rows: torch.Tensor | None = None,
    has_invalid_query: bool | None = None,
    all_invalid_query: bool = False,
) -> SparseMLAOutputs:
    """FlashMLA forward + cuDNN backward, for NoPE (512-wide) absorbed latents.

    Args:
        q (torch.Tensor): BF16 queries of shape ``(seq_len, heads, head_dim)``. ``heads`` is a
            multiple of 64.
        kv (torch.Tensor): BF16 shared K/V of shape ``(kv_len, kv_group, head_dim)`` with
            ``kv_group == 1``.
        indices (torch.Tensor): Selected K/V rows of shape ``(seq_len, kv_group, topk)``, ``-1``
            for an absent slot; ``topk`` is a multiple of 64.
        scaling (float | None): Multiplier of the query-key dot products; the default is
            ``head_dim ** -0.5``.
        value_dim (int | None): Width of the value vectors, 512 or ``None``.
        attn_sink (torch.Tensor | None): FP32 logits of shape ``(heads,)``: one more entry in
            every query's softmax, with a zero value vector. ``None`` leaves the softmax to the
            keys.

    Returns:
        SparseMLAOutputs: ``raw_output`` of shape ``(seq_len, heads, value_dim)`` in the dtype
        of ``q``, zero at a query without a single valid slot; and ``softmax_lse`` of shape
        ``(seq_len, heads)`` in FP32, the natural-log logsumexp of the scores, sink included
        when there is one.

    Shapes or dtypes that are not the kernels' raise ``RuntimeError``, and so does, in
    deterministic mode, the backward of a sink.
    """
    num_q_heads = q.shape[1]
    if num_q_heads % _FLASH_MLA_HEAD_ALIGNMENT != 0:
        raise RuntimeError(
            f"FlashMLA sparse prefill requires query heads to be aligned to "
            f"{_FLASH_MLA_HEAD_ALIGNMENT}, but got {num_q_heads} heads."
        )
    validate_sparse_mla_inputs(q, kv, indices, value_dim)
    if kv.shape[1] != 1 or indices.shape[1] != 1:
        raise RuntimeError("flash_mla_cudnn SparseMLA currently supports kv_group=1 only.")
    if attn_sink is not None and (attn_sink.dtype != torch.float32 or attn_sink.shape != (num_q_heads,)):
        raise RuntimeError(f"attn_sink must be an FP32 tensor of shape ({num_q_heads},), got {attn_sink.shape}.")
    # FlashMLA reads the slots of a query in pairs of 64; the shared check above asks for 64.
    if indices.shape[-1] % 128 != 0:
        raise RuntimeError(f"FlashMLA requires topk to be divisible by 128, got {indices.shape[-1]}.")

    indices = indices.to(torch.int32).contiguous()
    scale = float(scaling) if scaling is not None else q.shape[-1] ** -0.5
    sink = None if attn_sink is None else attn_sink.contiguous()
    compacted_topk_idxs, topk_length = (None, None) if compacted_topk is None else compacted_topk

    raw_output, softmax_lse, _ = _flash_mla_cudnn_forward(
        q,
        kv,
        indices,
        scale,
        value_dim or 512,
        sink,
        compacted_topk_idxs,
        topk_length,
        valid_query_rows,
        has_invalid_query,
        all_invalid_query,
    )
    if sink is not None:
        softmax_lse = _sink_extended_lse(softmax_lse, sink)
    return SparseMLAOutputs(raw_output=raw_output, softmax_lse=softmax_lse)


def _sink_extended_lse(keys_lse: torch.Tensor, attn_sink: torch.Tensor) -> torch.Tensor:
    """Natural-log logsumexp of the scores and the sink.

    The kernel's LSE covers the keys only. It reports ``+inf`` for a query without a single valid
    slot; such a query has nothing but the sink.
    """
    sink = attn_sink.view(1, -1)
    return torch.where(torch.isinf(keys_lse), sink, torch.logaddexp(keys_lse, sink))


@torch.library.custom_op("sparse_mla::flash_mla_cudnn_forward", mutates_args=(), device_types="cuda")
def _flash_mla_cudnn_forward(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    scaling: float,
    value_dim: int,
    attn_sink: Tensor | None = None,
    compacted_topk_idxs: Tensor | None = None,
    topk_length: Tensor | None = None,
    valid_query_rows: Tensor | None = None,
    has_invalid_query: bool | None = None,
    all_invalid_query: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    del compacted_topk_idxs, topk_length, valid_query_rows, has_invalid_query, all_invalid_query
    from flash_mla import flash_mla_sparse_fwd

    # FlashMLA returns a natural-log LSE over the keys, sink or not. cuDNN's backward (below) takes that
    # one, since b03bf018 switched _cudnn_dsa_sparse_mla_backward_op off the log2 contract; the third
    # slot keeps the legacy log2 value only for custom-op schema stability.
    # An installed FlashMLA without the sink does not take the argument: it goes in with a sink only.
    forward_kwargs: dict[str, Any] = {"d_v": value_dim}
    if attn_sink is not None:
        forward_kwargs["attn_sink"] = attn_sink
    raw_output, _, softmax_lse = flash_mla_sparse_fwd(
        q.contiguous(), kv.contiguous(), indices.to(torch.int32).contiguous(), scaling, **forward_kwargs
    )
    return raw_output, softmax_lse, softmax_lse * 1.4426950408889634


@_flash_mla_cudnn_forward.register_fake
def _(
    q: Tensor,
    kv: Tensor,
    indices: Tensor,
    scaling: float,
    value_dim: int,
    attn_sink: Tensor | None = None,
    compacted_topk_idxs: Tensor | None = None,
    topk_length: Tensor | None = None,
    valid_query_rows: Tensor | None = None,
    has_invalid_query: bool | None = None,
    all_invalid_query: bool = False,
) -> tuple[Tensor, Tensor, Tensor]:
    del compacted_topk_idxs, topk_length, valid_query_rows, has_invalid_query, all_invalid_query
    out = q.new_empty((*q.shape[:-1], value_dim))
    softmax_lse = q.new_empty(q.shape[:-1], dtype=torch.float32)
    lse_log2 = q.new_empty(q.shape[:-1], dtype=torch.float32)
    return out, softmax_lse, lse_log2


def _setup_flash_mla_cudnn_context(ctx, inputs, output) -> None:
    (
        q,
        kv,
        indices,
        scaling,
        _,
        attn_sink,
        compacted_topk_idxs,
        topk_length,
        valid_query_rows,
        has_invalid_query,
        all_invalid_query,
    ) = inputs
    raw_output, softmax_lse, _ = output
    ctx.scaling = scaling
    ctx.has_invalid_query = has_invalid_query
    ctx.all_invalid_query = all_invalid_query
    ctx.save_for_backward(
        q,
        kv,
        indices,
        raw_output,
        softmax_lse,
        attn_sink,
        compacted_topk_idxs,
        topk_length,
        valid_query_rows,
    )


def _flash_mla_cudnn_backward(ctx, grad_output: Tensor, grad_lse: Tensor, grad_lse_log2: Tensor):
    (
        q,
        kv,
        indices,
        raw_output,
        softmax_lse,
        attn_sink,
        compacted_topk_idxs,
        topk_length,
        valid_query_rows,
    ) = ctx.saved_tensors
    grad_output = grad_output.contiguous()
    if attn_sink is None:
        dq, dkv = _cudnn_dsa_sparse_mla_backward_op(q, kv, raw_output, grad_output, indices, softmax_lse, ctx.scaling)
        return dq, dkv, None, None, None, None, None, None, None, None, None
    dq, dkv, d_sink = _cudnn_dsa_sparse_mla_backward_with_sink_op(
        q,
        kv,
        raw_output,
        grad_output,
        indices,
        softmax_lse,
        ctx.scaling,
        attn_sink,
        compacted_topk_idxs,
        topk_length,
        valid_query_rows,
        ctx.has_invalid_query,
        ctx.all_invalid_query,
    )
    return dq, dkv, None, None, None, d_sink, None, None, None, None, None


_flash_mla_cudnn_forward.register_autograd(
    _flash_mla_cudnn_backward,
    setup_context=_setup_flash_mla_cudnn_context,
)


def ensure_flash_mla_cudnn_runtime_available(attn_sink: bool = False) -> None:
    """Say whether the flash_mla_cudnn backend can run on this machine.

    Args:
        attn_sink (bool): Whether the model passes an attention sink, which the installed FlashMLA has to take.
    """
    ensure_flash_mla_runtime_available()
    ensure_cudnn_dsa_runtime_available()
    if attn_sink:
        from flash_mla import flash_mla_sparse_fwd

        try:
            takes_the_sink = "attn_sink" in inspect.signature(flash_mla_sparse_fwd).parameters
        except ValueError:
            takes_the_sink = False
        if not takes_the_sink:
            raise RuntimeError("The attention sink needs a flash_mla whose flash_mla_sparse_fwd takes attn_sink.")
