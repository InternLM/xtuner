# Copyright (c) OpenMMLab. All rights reserved.
"""Single-pass manifold-constrained hyper-connections (mHC) of
DeepSeek-V4.1."""

from typing import NamedTuple

import torch
from pydantic import BaseModel, ConfigDict, Field

from xtuner.v1.ops.fp32_linear import fp32_linear


class SinglePassHCConfig(BaseModel):
    """Single-pass mHC residual streams.

    Args:
        hc_mult (int): Number of residual streams.
        hc_eps (float): Stabilizer of the Sinkhorn normalization and of the input-mixing weights.
        hc_sinkhorn_iters (int): Rounds of Sinkhorn normalization applied to the mixing matrix.
        projection_block_size (int): Row count of every GEMM of the FP32 coefficient projection;
            zero keeps the native row count. A positive size runs every GEMM with that many rows,
            so the projection's forward does not depend on the stretch of the row a GPU holds under
            sequence parallelism (the mechanism GLM-5.3-Flash uses, PR #2167). It does not make the
            gradient independent of ``sp_size``: measured on a 20-token row, the gradient differences
            under sequence parallelism are the same with and without it.
    """

    model_config = ConfigDict(extra="forbid")

    hc_mult: int = 4
    hc_eps: float = 1e-6
    hc_sinkhorn_iters: int = 20
    projection_block_size: int = Field(default=0, ge=0)


class HCMix(NamedTuple):
    """FP32 coefficients one site predicts from the streams entering it."""

    pre: torch.Tensor  # [batch, sequence, hc_mult]: weights the next site collapses with
    post: torch.Tensor  # [batch, sequence, hc_mult]: weights this site's sublayer output
    comb: torch.Tensor  # [batch, sequence, hc_mult, hc_mult]: mixes the residual streams


def sinkhorn_normalize(logits: torch.Tensor, iters: int, eps: float) -> torch.Tensor:
    """Normalize mixing logits into an approximately doubly stochastic matrix.

    Args:
        logits (torch.Tensor): Logits of shape ``[..., hc_mult, hc_mult]``.
        iters (int): Number of row/column normalization rounds.
        eps (float): Additive stabilizer of every normalization denominator.

    Returns:
        torch.Tensor: Tensor with the shape and dtype of ``logits``.
    """
    value = torch.softmax(logits, dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


def hc_coefficients(
    streams: torch.Tensor,
    fn: torch.Tensor,
    base: torch.Tensor,
    scale: torch.Tensor,
    *,
    hc_mult: int,
    norm_eps: float,
    iters: int,
    eps: float,
    projection_block_size: int = 0,
) -> HCMix:
    """Predict one site's residual-mixing coefficients in FP32.

    The arithmetic order follows the reference implementation: project the flattened streams,
    then apply the RMS rescale, then the fused affine transform. With a positive
    ``projection_block_size`` the projection runs in GEMMs of that many token rows, padded at
    the end, so that it rounds the same whatever stretch of the row this rank holds.

    Args:
        streams (torch.Tensor): Residual streams of shape ``[batch, sequence, hc_mult, hidden]``.
        fn (torch.Tensor): Projection of shape ``[(2 + hc_mult) * hc_mult, hc_mult * hidden]``.
        base (torch.Tensor): Affine offsets of shape ``[(2 + hc_mult) * hc_mult]``.
        scale (torch.Tensor): Per-group scales of shape ``[3]``.
        hc_mult (int): Number of residual streams.
        norm_eps (float): Epsilon of the RMS rescale of the flattened streams.
        iters (int): Sinkhorn rounds.
        eps (float): Sinkhorn stabilizer, also added to the input-mixing weights.
        projection_block_size (int): Row count of every GEMM of the projection; zero keeps the
            native row count.

    Returns:
        HCMix: The ``pre``, ``post`` and ``comb`` coefficients, all FP32.
    """
    flat = streams.flatten(2).float()
    projected = fp32_linear(flat, fn.float(), block_size=projection_block_size)
    mixes = projected * torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    scales = torch.cat((scale[0].expand(hc_mult), scale[1].expand(hc_mult), scale[2].expand(hc_mult * hc_mult)))
    logits = torch.addcmul(base, mixes, scales)
    pre = torch.sigmoid(logits[..., :hc_mult]) + eps
    post = 2 * torch.sigmoid(logits[..., hc_mult : 2 * hc_mult])
    comb = sinkhorn_normalize(logits[..., 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult)), iters, eps)
    return HCMix(pre, post, comb)


def hc_collapse(streams: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Collapse the residual streams into the single vector a sublayer
    consumes.

    Args:
        streams (torch.Tensor): Residual streams of shape ``[batch, sequence, hc_mult, hidden]``.
        pre (torch.Tensor): FP32 weights of shape ``[batch, sequence, hc_mult]``.

    Returns:
        torch.Tensor: Tensor of shape ``[batch, sequence, hidden]`` in the stream dtype.
    """
    return (pre.unsqueeze(-1) * streams.float()).sum(2).to(streams.dtype)
