"""Bounded-memory MSE reductions for ConceptLM auxiliary objectives."""

import os

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def auxiliary_chunk_size() -> int:
    size = int(os.environ.get("NCP_AUX_LOSS_CHUNK_SIZE", "1024"))
    if size <= 0:
        raise ValueError("NCP_AUX_LOSS_CHUNK_SIZE must be positive")
    return size


def _masked_mse_sum(left: Tensor, right: Tensor, mask: Tensor | None) -> Tensor:
    values = F.mse_loss(left.float(), right.float(), reduction="none").mean(dim=-1)
    return values.sum() if mask is None else values.masked_select(mask).sum()


def chunked_masked_mse_sum(left: Tensor, right: Tensor, mask: Tensor | None, *, sequence_dim: int) -> Tensor:
    """Keep source tensors, recomputing bounded FP32 MSE temporaries in
    backward."""
    if left.shape != right.shape:
        raise ValueError("MSE inputs must have the same shape")
    size = auxiliary_chunk_size()
    total = left.new_zeros((), dtype=torch.float32)
    for start in range(0, left.shape[sequence_dim], size):
        length = min(size, left.shape[sequence_dim] - start)
        lhs = left.narrow(sequence_dim, start, length)
        rhs = right.narrow(sequence_dim, start, length)
        valid = None if mask is None else mask.narrow(sequence_dim, start, length)
        if torch.is_grad_enabled() and (lhs.requires_grad or rhs.requires_grad):
            part = checkpoint(
                _masked_mse_sum,
                lhs,
                rhs,
                valid,
                use_reentrant=False,
                preserve_rng_state=False,
            )
        else:
            part = _masked_mse_sum(lhs, rhs, valid)
        total = total + part
    return total
