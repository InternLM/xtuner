# Copyright (c) OpenMMLab. All rights reserved.
"""Private Triton leaf for single-pass FP32 MoE token unpermute sum."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor


_UNPERMUTE_BLOCK_H = 512


@triton.jit
def _unpermute_sum_from_map_fwd_kernel(
    in_ptr,
    map_ptr,
    out_ptr,
    num_rows,
    num_tokens,
    hidden,
    topk: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    hb = tl.program_id(1)
    offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for k in tl.static_range(topk):
        r = tl.load(map_ptr + k * num_tokens + n).to(tl.int64)
        valid = (r >= 0) & (r < num_rows)
        safe_r = tl.where(valid, r, 0)
        vals = tl.load(in_ptr + safe_r * hidden + offs, mask=mask & valid, other=0.0).to(tl.float32)
        acc += vals
    tl.store(out_ptr + n.to(tl.int64) * hidden + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _unpermute_sum_from_map_bwd_kernel(
    grad_ptr,
    map_ptr,
    grad_in_ptr,
    num_rows,
    num_tokens,
    hidden,
    topk: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    hb = tl.program_id(1)
    offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    g = tl.load(grad_ptr + n.to(tl.int64) * hidden + offs, mask=mask, other=0.0)
    for k in tl.static_range(topk):
        r = tl.load(map_ptr + k * num_tokens + n).to(tl.int64)
        valid = (r >= 0) & (r < num_rows)
        safe_r = tl.where(valid, r, 0)
        tl.store(grad_in_ptr + safe_r * hidden + offs, g, mask=mask & valid)


@triton.jit
def _unpermute_sum_fwd_kernel(
    in_ptr,
    rows_ptr,
    out_ptr,
    hidden,
    topk: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    hb = tl.program_id(1)
    offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    row_base = n.to(tl.int64) * topk
    for k in tl.static_range(topk):
        r = tl.load(rows_ptr + row_base + k).to(tl.int64)
        acc += tl.load(in_ptr + r * hidden + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + n.to(tl.int64) * hidden + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _unpermute_sum_bwd_kernel(
    grad_ptr,
    rows_ptr,
    grad_in_ptr,
    hidden,
    topk: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    hb = tl.program_id(1)
    offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < hidden
    g = tl.load(grad_ptr + n.to(tl.int64) * hidden + offs, mask=mask, other=0.0)
    row_base = n.to(tl.int64) * topk
    for k in tl.static_range(topk):
        r = tl.load(rows_ptr + row_base + k).to(tl.int64)
        tl.store(grad_in_ptr + r * hidden + offs, g, mask=mask)


@torch.library.custom_op("xtuner::token_unpermute_sum_from_map_cuda", mutates_args=(), device_types="cuda")
def _unpermute_from_map_cuda(input_act: Tensor, row_ids_map: Tensor, num_tokens: int, topk: int) -> Tensor:
    if row_ids_map.numel() != num_tokens * topk:
        raise ValueError(
            f"row_ids_map.numel() ({row_ids_map.numel()}) must equal num_tokens * topk ({num_tokens * topk})"
        )
    input_act = input_act.contiguous()
    row_ids_map = row_ids_map.contiguous()
    num_rows = input_act.size(0)
    out = torch.empty((num_tokens, *input_act.shape[1:]), dtype=input_act.dtype, device=input_act.device)
    if num_tokens == 0 or num_rows == 0 or input_act.numel() == 0:
        out.zero_()
        return out
    hidden = input_act.numel() // num_rows
    grid = (num_tokens, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))
    _unpermute_sum_from_map_fwd_kernel[grid](
        input_act.view(num_rows, hidden),
        row_ids_map,
        out.view(num_tokens, hidden),
        num_rows,
        num_tokens,
        hidden,
        topk=topk,
        BLOCK_H=_UNPERMUTE_BLOCK_H,
    )
    return out


@_unpermute_from_map_cuda.register_fake
def _(input_act: Tensor, row_ids_map: Tensor, num_tokens: int, topk: int) -> Tensor:
    del row_ids_map, topk
    return input_act.new_empty((num_tokens, *input_act.shape[1:]))


@torch.library.custom_op("xtuner::token_unpermute_sum_from_map_cuda_bwd", mutates_args=(), device_types="cuda")
def _unpermute_from_map_cuda_bwd(
    grad_output: Tensor, row_ids_map: Tensor, num_rows: int, num_tokens: int, topk: int
) -> Tensor:
    if row_ids_map.numel() != num_tokens * topk:
        raise ValueError(
            f"row_ids_map.numel() ({row_ids_map.numel()}) must equal num_tokens * topk ({num_tokens * topk})"
        )
    grad_output = grad_output.contiguous()
    row_ids_map = row_ids_map.contiguous()
    hidden = math.prod(grad_output.shape[1:])
    grad_in = torch.zeros((num_rows, hidden), dtype=grad_output.dtype, device=grad_output.device)
    if num_rows == 0 or num_tokens == 0 or hidden == 0:
        return grad_in
    grid = (num_tokens, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))
    _unpermute_sum_from_map_bwd_kernel[grid](
        grad_output.view(num_tokens, hidden),
        row_ids_map,
        grad_in,
        num_rows,
        num_tokens,
        hidden,
        topk=topk,
        BLOCK_H=_UNPERMUTE_BLOCK_H,
    )
    return grad_in


@_unpermute_from_map_cuda_bwd.register_fake
def _(grad_output: Tensor, row_ids_map: Tensor, num_rows: int, num_tokens: int, topk: int) -> Tensor:
    del row_ids_map, num_tokens, topk
    hidden = math.prod(grad_output.shape[1:])
    return grad_output.new_empty((num_rows, hidden))


def _setup_unpermute_from_map_context(ctx, inputs, output) -> None:
    del output
    input_act, row_ids_map, num_tokens, topk = inputs
    ctx.save_for_backward(row_ids_map)
    ctx.input_shape = tuple(input_act.shape)
    ctx.num_tokens = num_tokens
    ctx.topk = topk


def _unpermute_from_map_backward(ctx, grad_output: Tensor):
    (row_ids_map,) = ctx.saved_tensors
    grad_flat = _unpermute_from_map_cuda_bwd(
        grad_output, row_ids_map, ctx.input_shape[0], ctx.num_tokens, ctx.topk
    )
    return grad_flat.reshape(ctx.input_shape), None, None, None


_unpermute_from_map_cuda.register_autograd(
    _unpermute_from_map_backward, setup_context=_setup_unpermute_from_map_context
)


@torch.library.custom_op("xtuner::token_unpermute_sum_cuda", mutates_args=(), device_types="cuda")
def _unpermute_sum_cuda(input_act: Tensor, row_of_slot: Tensor, num_tokens: int, topk: int) -> Tensor:
    input_act = input_act.contiguous()
    row_of_slot = row_of_slot.contiguous()
    out = torch.empty((num_tokens, *input_act.shape[1:]), dtype=input_act.dtype, device=input_act.device)
    if num_tokens == 0 or input_act.numel() == 0:
        return out
    hidden = input_act.numel() // input_act.size(0)
    grid = (num_tokens, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))
    _unpermute_sum_fwd_kernel[grid](
        input_act.view(input_act.size(0), hidden),
        row_of_slot,
        out.view(num_tokens, hidden),
        hidden,
        topk=topk,
        BLOCK_H=_UNPERMUTE_BLOCK_H,
    )
    return out


@_unpermute_sum_cuda.register_fake
def _(input_act: Tensor, row_of_slot: Tensor, num_tokens: int, topk: int) -> Tensor:
    del row_of_slot, topk
    return input_act.new_empty((num_tokens, *input_act.shape[1:]))


@torch.library.custom_op("xtuner::token_unpermute_sum_cuda_bwd", mutates_args=(), device_types="cuda")
def _unpermute_sum_cuda_bwd(
    grad_output: Tensor, row_of_slot: Tensor, num_rows: int, num_tokens: int, topk: int
) -> Tensor:
    grad_output = grad_output.contiguous()
    row_of_slot = row_of_slot.contiguous()
    hidden = math.prod(grad_output.shape[1:])
    grad_in = torch.empty((num_rows, hidden), dtype=grad_output.dtype, device=grad_output.device)
    if num_rows == 0 or num_tokens == 0 or hidden == 0:
        return grad_in
    grid = (num_tokens, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))
    _unpermute_sum_bwd_kernel[grid](
        grad_output.view(num_tokens, hidden),
        row_of_slot,
        grad_in,
        hidden,
        topk=topk,
        BLOCK_H=_UNPERMUTE_BLOCK_H,
    )
    return grad_in


@_unpermute_sum_cuda_bwd.register_fake
def _(grad_output: Tensor, row_of_slot: Tensor, num_rows: int, num_tokens: int, topk: int) -> Tensor:
    del row_of_slot, num_tokens, topk
    hidden = math.prod(grad_output.shape[1:])
    return grad_output.new_empty((num_rows, hidden))


def _setup_unpermute_sum_context(ctx, inputs, output) -> None:
    del output
    input_act, row_of_slot, num_tokens, topk = inputs
    ctx.save_for_backward(row_of_slot)
    ctx.input_shape = tuple(input_act.shape)
    ctx.num_tokens = num_tokens
    ctx.topk = topk


def _unpermute_sum_backward(ctx, grad_output: Tensor):
    (row_of_slot,) = ctx.saved_tensors
    grad_flat = _unpermute_sum_cuda_bwd(grad_output, row_of_slot, ctx.input_shape[0], ctx.num_tokens, ctx.topk)
    return grad_flat.reshape(ctx.input_shape), None, None, None


_unpermute_sum_cuda.register_autograd(_unpermute_sum_backward, setup_context=_setup_unpermute_sum_context)


def triton_unpermute_sum_fp32(input_act: Tensor, row_of_slot: Tensor, topk: int) -> Tensor:
    if input_act.size(0) == 0:
        return input_act[:0].reshape(0, *input_act.shape[1:])
    return _unpermute_sum_cuda(input_act, row_of_slot, input_act.size(0) // topk, topk)


def triton_unpermute_sum_fp32_from_map(
    input_act: Tensor, row_ids_map: Tensor, num_tokens: int, topk: int
) -> Tensor:
    if num_tokens == 0:
        return input_act[:0]
    if input_act.size(0) == 0:
        return input_act.new_zeros((num_tokens, *input_act.shape[1:])) + (input_act.sum() * 0).to(input_act.dtype)
    return _unpermute_from_map_cuda(input_act, row_ids_map, num_tokens, topk)
