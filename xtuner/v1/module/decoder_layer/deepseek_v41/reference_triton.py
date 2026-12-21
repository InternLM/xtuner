# Copyright (c) OpenMMLab. All rights reserved.
"""Backward for the reference arithmetic of DeepSeek V4.1's routed activation."""

import torch
import triton
import triton.language as tl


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
        tl.store(dx + offset, tl.where(a <= limit, gate_grad, 0.0), mask)
        tl.store(dx + offset + width, tl.where(tl.abs(b) <= limit, scaled * activation, 0.0), mask)
    tl.store(dw + row, dot, valid)


def routed_backward(
    x: torch.Tensor, weights: torch.Tensor, grad: torch.Tensor, limit: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiate clamped SwiGLU with one routing probability per contiguous fused row."""
    rows, width = grad.shape
    if x.shape != (rows, 2 * width) or weights.shape != (rows,):
        raise ValueError("Expected [rows, 2 * width] inputs and one router weight per row")
    dx = torch.empty_like(x)
    dw = torch.empty_like(weights)
    if rows and width:
        _routed_backward[(triton.cdiv(rows, 4),)](
            x, weights, grad, dx, dw, rows, width, float(limit), 4, 512, num_warps=8
        )
    else:
        dw.zero_()
    return dx, dw
