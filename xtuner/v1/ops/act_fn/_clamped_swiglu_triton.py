# Copyright (c) OpenMMLab. All rights reserved.
"""Private Triton leaf for fused FP32 clamped SwiGLU with per-row routing weights."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _routed_forward(x, weights, y, rows, width, bound, ROWS: tl.constexpr, COLS: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    valid = row < rows
    weight = tl.load(weights + row, valid, 0.0).to(tl.float32)
    limit = bound.to(tl.float32)
    for start in range(0, width, COLS):
        column = tl.arange(0, COLS) + start
        mask = valid[:, None] & (column[None, :] < width)
        offset = 2 * width * row[:, None] + column[None, :]
        a = tl.load(x + offset, mask, 0.0).to(tl.float32)
        b = tl.load(x + offset + width, mask, 0.0).to(tl.float32)
        gate = tl.minimum(a, limit)
        up = tl.minimum(tl.maximum(b, -limit), limit)
        out = (gate * tl.sigmoid(gate)) * up * weight[:, None]
        tl.store(y + width * row[:, None] + column[None, :], out.to(y.dtype.element_ty), mask)


@triton.jit
def _routed_backward(x, weights, dy, dx, dw, rows, width, bound, ROWS: tl.constexpr, COLS: tl.constexpr):
    # One program owns the complete dot product for each of its rows. Reducing
    # contiguous 512-column tiles preserves the rounding of the routing derivative.
    row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    valid = row < rows
    weight = tl.load(weights + row, valid, 0.0).to(tl.float32)
    dot = tl.full((ROWS,), 0.0, tl.float32)
    limit = bound.to(tl.float32)
    for start in range(0, width, COLS):
        column = tl.arange(0, COLS) + start
        mask = valid[:, None] & (column[None, :] < width)
        offset = 2 * width * row[:, None] + column[None, :]
        a = tl.load(x + offset, mask, 0.0).to(tl.float32)
        b = tl.load(x + offset + width, mask, 0.0).to(tl.float32)
        grad = tl.load(dy + width * row[:, None] + column[None, :], mask, 0.0).to(tl.float32)
        gate = tl.minimum(a, limit)
        up = tl.minimum(tl.maximum(b, -limit), limit)
        sigmoid = tl.sigmoid(gate)
        activation = gate * sigmoid
        dot += tl.sum(grad * activation * up, 1)
        scaled = grad * weight[:, None]
        gate_grad = scaled * up * (sigmoid * (1.0 + gate * (1.0 - sigmoid)))
        tl.store(dx + offset, tl.where(a <= limit, gate_grad, 0.0).to(dx.dtype.element_ty), mask)
        tl.store(
            dx + offset + width, tl.where(tl.abs(b) <= limit, scaled * activation, 0.0).to(dx.dtype.element_ty), mask
        )
    tl.store(dw + row, dot.to(dw.dtype.element_ty), valid)


@torch.library.custom_op("xtuner::routed_clamped_swiglu_fwd", mutates_args=())
def _routed_clamped_swiglu_fwd_op(x: torch.Tensor, weights: torch.Tensor, limit: float) -> torch.Tensor:
    if x.ndim != 2 or x.shape[1] % 2 != 0 or weights.shape != (x.shape[0],):
        raise ValueError("Expected [rows, 2 * width] inputs and one router weight per row")
    rows, two_width = x.shape
    width = two_width // 2
    x_c = x.contiguous()
    w_c = weights.contiguous()
    y = torch.empty((rows, width), device=x_c.device, dtype=x_c.dtype)
    if rows and width:
        _routed_forward[(triton.cdiv(rows, 4),)](x_c, w_c, y, rows, width, float(limit), 4, 512, num_warps=8)
    return y


@_routed_clamped_swiglu_fwd_op.register_fake
def _(x: torch.Tensor, weights: torch.Tensor, limit: float) -> torch.Tensor:
    return x.new_empty((x.shape[0], x.shape[1] // 2))


@torch.library.custom_op("xtuner::routed_clamped_swiglu_bwd", mutates_args=())
def _routed_clamped_swiglu_bwd_op(
    x: torch.Tensor, weights: torch.Tensor, grad_out: torch.Tensor, limit: float
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = grad_out.shape
    if x.shape != (rows, 2 * width) or weights.shape != (rows,):
        raise ValueError("Expected [rows, 2 * width] inputs and one router weight per row")
    x_c = x.contiguous()
    w_c = weights.contiguous()
    g_c = grad_out.contiguous()
    dx = torch.empty_like(x_c)
    dw = torch.empty_like(w_c)
    if rows and width:
        _routed_backward[(triton.cdiv(rows, 4),)](
            x_c, w_c, g_c, dx, dw, rows, width, float(limit), 4, 512, num_warps=8
        )
    else:
        dx.zero_()
        dw.zero_()
    return dx, dw


@_routed_clamped_swiglu_bwd_op.register_fake
def _(
    x: torch.Tensor, weights: torch.Tensor, grad_out: torch.Tensor, limit: float
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(weights)


def _setup_context(ctx, inputs, output) -> None:
    x, weights, limit = inputs
    ctx.save_for_backward(x, weights)
    ctx.limit = limit


def _backward(ctx, grad_out: torch.Tensor):
    x, weights = ctx.saved_tensors
    dx, dw = _routed_clamped_swiglu_bwd_op(x, weights, grad_out.contiguous(), ctx.limit)
    return dx, dw, None


_routed_clamped_swiglu_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def routed_clamped_swiglu(x: torch.Tensor, weights: torch.Tensor, limit: float) -> torch.Tensor:
    return _routed_clamped_swiglu_fwd_op(x, weights, float(limit))
