# Copyright (c) OpenMMLab. All rights reserved.
#
# The structural reference for the Hyper-Connections wrapper (``hc_pre`` / ``hc_post``
# semantics, parameter shapes, and per-block forward order) is DeepSeek-V4-Flash's
# ``inference/model.py::Block`` (MIT-licensed), ported into XTuner for DeepSeek-V4 in
# ``xtuner/v1/module/decoder_layer/deepseek_v4/{hc_block,hc_sinkhorn}.py`` (dsv4 branch,
# commit 01c31a833). GLM-5.3-Flash's mHC uses the identical math (confirmed against HF's
# ``transformers.models.glm5_next.modeling_glm5_next.Glm5NextTextHyperConnection`` /
# ``Glm5NextTextDecoderLayer.forward``), so this module ports that implementation as the
# shared, model-agnostic ``xtuner/v1/module/decoder_layer/mhc.py`` the design doc calls for
# (doc/xtuner_glm5p3flash_design.md F4), dropping the DeepSeek-V4-specific
# ``XTUNER_V4_HF_PARITY`` global toggle and the optional ``quack`` fused-RMSNorm fast path
# (neither exists on this branch). The post expansion retains FP32 coefficients and
# intermediates, rather than reproducing HF's intermediate BF16 rounding.
"""Manifold-Constrained Hyper-Connections (mHC) primitives.

The HC machinery keeps ``hc_mult`` copies of the hidden state and replaces the plain
``x = x + block(norm(x))`` residual with a learned mix:

1. :func:`hc_pre` reduces the ``hc_mult`` streams to one weighted stream that an attention
   or FFN sub-block consumes.
2. :func:`hc_post` re-expands the sub-block output into ``hc_mult`` streams using a learned
   doubly-stochastic combination of the original streams plus the sub-block output.

Consumed by ``StandardDecoderLayer`` with ``HyperConnection``, which wraps its attention and
FFN sub-blocks with this ``hc_pre`` / sub_block / ``hc_post`` pattern, and by the single-pass
mHC connectors in ``residual_connector.py`` via :func:`sinkhorn_normalize` and :func:`hc_post`.
"""

from typing import Literal

import torch
from pydantic import ConfigDict, Field
from torch import Tensor, nn

from xtuner.v1.module_core.decoder_layer.contract import ResidualConfig
from xtuner.v1.ops import hc_post as hc_post_ops
from xtuner.v1.ops.fp32_linear import fp32_linear
from xtuner.v1.ops_core.base import MHCBackendName, OpBackendConfig, resolve_device_type, use_hf_oracle
from xtuner.v1.utils.compile import maybe_compile


__all__ = ["MHCConfig", "resolve_mhc_backend", "sinkhorn_normalize", "hc_split_sinkhorn", "hc_pre", "hc_post"]


def resolve_mhc_backend(
    backend: MHCBackendName = "auto",
    *,
    device: str | torch.device | None = None,
) -> Literal["torch", "triton_post"]:
    """Resolve and statically validate the mHC ``hc_post`` backend at build time."""
    dev = resolve_device_type(device)
    if backend == "tile_kernels":
        raise RuntimeError(
            "mhc backend 'tile_kernels' (DeepSeek TileKernels mHC) is reserved for Stage 3 and is not "
            "wired in Stage 2. Use 'auto', 'torch', or 'triton_post'."
        )
    if backend == "torch":
        return "torch"
    if backend == "triton_post":
        if dev != "cuda" or not hc_post_ops.is_available():
            raise RuntimeError(
                f"mhc backend 'triton_post' requires CUDA and Triton (got device={dev!r}, "
                f"triton_available={hc_post_ops.is_available()})."
            )
        if not torch.compiler.is_compiling():
            hc_post_ops.resolve_hc_post_fused()
        return "triton_post"
    if backend == "auto":
        if dev == "cuda" and hc_post_ops.is_available():
            if not torch.compiler.is_compiling():
                hc_post_ops.resolve_hc_post_fused()
            return "triton_post"
        return "torch"
    raise ValueError(f"Unsupported mhc backend: {backend!r}")


class MHCConfig(ResidualConfig):
    """Configuration for the mHC residual-mix pattern.

    Mirrors the three HC-related fields of the GLM-5.3-Flash config: ``hc_mult``,
    ``hc_eps``, ``hc_sinkhorn_iters``.

    Args:
        hc_mult (int): Number of hyper-connection streams. ``1`` makes the HC math
            degenerate to a plain pre-norm residual block (used as a structural parity
            anchor in tests).
        hc_eps (float): Stabilizer used inside the Sinkhorn normalization.
        hc_sinkhorn_iters (int): Number of Sinkhorn iterations.
    """

    model_config = ConfigDict(extra="forbid")

    hc_mult: int
    hc_eps: float = 1e-6
    hc_sinkhorn_iters: int = 20
    norm_eps: float | None = None
    projection_block_size: int = Field(default=0, ge=0)

    def build(
        self,
        hidden_size: int,
        layer_idx: int = 0,
        *,
        op_cfg: OpBackendConfig | None = None,
    ) -> nn.Module:
        from .hyper_connection import HyperConnection

        del layer_idx
        return HyperConnection(
            hidden_size,
            mhc_cfg=self,
            norm_eps=self.norm_eps if self.norm_eps is not None else 1e-6,
            op_cfg=op_cfg,
        )


def sinkhorn_normalize(logits: Tensor, iters: int, eps: float) -> Tensor:
    """Normalize mixing logits into an approximately doubly stochastic matrix.

    The first round matches HF ``Glm5NextTextHyperConnection.forward`` exactly: using
    ``torch.softmax`` (not a hand-rolled amax/exp/sum chain) matters -- an earlier
    mathematically-equivalent manual softmax differed from HF by ~6e-8 fp32 ULP, enough to
    flip a bf16 rounding boundary downstream (see the DeepSeek-V4 port's hc_sinkhorn.py).

    Args:
        logits (Tensor): Mixing logits of shape ``[..., hc_mult, hc_mult]``.
        iters (int): Number of row/column normalization rounds.
        eps (float): Additive stabilizer of every normalization denominator.

    Returns:
        Tensor: Tensor with the shape and dtype of ``logits``.
    """
    value = torch.softmax(logits, dim=-1) + eps
    value = value / (value.sum(dim=-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        value = value / (value.sum(dim=-1, keepdim=True) + eps)
        value = value / (value.sum(dim=-2, keepdim=True) + eps)
    return value


def hc_split_sinkhorn(
    mixes: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int,
    iters: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Compute mHC ``pre``/``post``/``comb`` weights via split-sinkhorn.

    Matches HF's ``Glm5NextTextHyperConnection.forward`` bitwise: the first ``hc_mult``
    slots of ``mixes`` produce the per-stream ``pre`` weights, the next ``hc_mult`` slots
    produce ``post``, and the remaining ``hc_mult * hc_mult`` slots produce a
    doubly-stochastic ``comb`` matrix via ``iters`` rounds of Sinkhorn-Knopp normalization
    (row softmax + col norm, then alternating row/col).

    Computation is upcast to fp32 internally and cast back to the input dtype on output,
    which keeps the ``20`` Sinkhorn iterations stable under bf16.

    Args:
        mixes (Tensor): Pre-activation mixing scores, shape ``[..., (2 + hc_mult) * hc_mult]``.
        hc_scale (Tensor): Three scalars scaling the pre/post/comb sub-blocks, shape ``[3]``.
        hc_base (Tensor): Per-slot bias, shape ``[(2 + hc_mult) * hc_mult]``.
        hc_mult (int): Number of hyper-connection streams (``H``).
        iters (int): Number of Sinkhorn iterations on the ``comb`` block.
        eps (float): Stabilizer added to ``pre`` and to row/col sums during Sinkhorn.

    Returns:
        tuple[Tensor, Tensor, Tensor]: ``(pre, post, comb)`` where
            - ``pre`` has shape ``[..., hc_mult]`` (sigmoid-gated, plus ``eps``),
            - ``post`` has shape ``[..., hc_mult]`` (``2 * sigmoid``, no eps),
            - ``comb`` has shape ``[..., hc_mult, hc_mult]`` (doubly-stochastic +
              ``eps``-stabilized).
    """
    orig_dtype = mixes.dtype
    assert mixes.dtype == torch.float32, f"hc_split_sinkhorn expects fp32 mixes; got {mixes.dtype}"

    pre_logits = mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]
    pre = torch.sigmoid(pre_logits) + eps

    post_logits = mixes[..., hc_mult : 2 * hc_mult] * hc_scale[1] + hc_base[hc_mult : 2 * hc_mult]
    post = 2.0 * torch.sigmoid(post_logits)

    comb_flat = mixes[..., 2 * hc_mult :] * hc_scale[2] + hc_base[2 * hc_mult :]
    comb = sinkhorn_normalize(comb_flat.reshape(comb_flat.shape[:-1] + (hc_mult, hc_mult)), iters, eps)

    return pre.to(orig_dtype), post.to(orig_dtype), comb.to(orig_dtype)


@maybe_compile
def hc_pre(
    x: Tensor,
    hc_fn: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int,
    iters: int,
    eps: float,
    norm_eps: float = 1e-6,
    projection_block_size: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Reduce ``hc_mult`` streams down to one, returning the reduced state and
    the ``post``/``comb`` weights that the matching :func:`hc_post` call will
    consume.

    Faithful port of HF's ``Glm5NextTextHyperConnection.forward``: apply an unweighted
    RMS rescale to the flattened streams, project to ``mixes`` via ``hc_fn``, run
    :func:`hc_split_sinkhorn`, then take a weighted sum over the stream axis with ``pre``
    as the weights.

    The HC parameters are expected to arrive as plain :class:`torch.Tensor` (not
    :class:`DTensor`); the enclosing decoder layer materializes the locals via
    :func:`~xtuner.v1.utils.dtensor.materialize_full` outside the compile boundary, so this
    function stays a clean compile region without one graph break per parameter.

    Args:
        x (Tensor): Hidden states, shape ``[B, S, hc_mult, hidden_size]``.
        hc_fn (Tensor): Mixing projection, shape ``[(2 + hc_mult) * hc_mult, hc_mult * hidden_size]``.
        hc_scale (Tensor): Sub-block scales, shape ``[3]``.
        hc_base (Tensor): Per-slot bias, shape ``[(2 + hc_mult) * hc_mult]``.
        hc_mult (int): Number of streams (``H``).
        iters (int): Sinkhorn iterations.
        eps (float): Sinkhorn stabilizer.
        norm_eps (float): RMS-norm stabilizer applied before projecting to ``mixes``.

    Returns:
        tuple[Tensor, Tensor, Tensor]:
            - ``y`` (``[B, S, hidden_size]``): reduced stream consumed by the inner block.
            - ``post`` (``[B, S, hc_mult]``): post weights used by :func:`hc_post`.
            - ``comb`` (``[B, S, hc_mult, hc_mult]``): combination weights used by :func:`hc_post`.
    """
    shape, dtype = x.size(), x.dtype
    x_flat = x.flatten(2)
    # HF keeps both the unweighted norm and mixing projection in fp32. Match its exact
    # rsqrt(mean(x^2)+eps) reduction order instead of the fused rms_norm kernel.
    x_flat_f = x_flat.float()
    flat_normed = x_flat_f * torch.rsqrt(x_flat_f.square().mean(-1, keepdim=True) + norm_eps)
    mixes = fp32_linear(flat_normed, hc_fn, block_size=projection_block_size)

    pre, post, comb = hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, iters, eps)

    # Weighted reduce over the hc_mult axis: y[..., d] = sum_h pre[..., h] * x[..., h, d].
    y = torch.sum(pre.unsqueeze(-1) * x_flat.view(shape), dim=-2)
    return y.to(dtype), post, comb


def hc_post(
    x: Tensor,
    residual: Tensor,
    post: Tensor,
    comb: Tensor,
    *,
    backend: MHCBackendName = "auto",
) -> Tensor:
    """Expand the single-stream block output back into ``hc_mult`` streams.

    ``out[..., h, d] = post[..., h] * x[..., d] + sum_{h'} comb[..., h', h] * residual[..., h', d]``,
    with the mathematical contraction::

        out = post.float().unsqueeze(-1) * x.float().unsqueeze(-2)
        out += torch.matmul(comb.float().transpose(-1, -2), residual.float())

    ``comb`` is doubly-stochastic but **not symmetric**, so the ``transpose(-1, -2)`` (the
    reduction runs over the *first* hc axis of ``comb``) is semantically required, not a
    perf rearrangement.

    CUDA BF16 inputs use the fused kernel unless ``backend='torch'``. Coefficients and
    intermediates stay FP32 until the final output cast; the eager path uses the same
    precision policy.

    Args:
        x (Tensor): Inner-block output, shape ``[B, S, hidden_size]``.
        residual (Tensor): HC-expanded residual saved before :func:`hc_pre`, shape
            ``[B, S, hc_mult, hidden_size]``.
        post (Tensor): Post weights from :func:`hc_pre`, shape ``[B, S, hc_mult]``.
        comb (Tensor): Combination matrix from :func:`hc_pre`, shape
            ``[B, S, hc_mult, hc_mult]``.
        backend (MHCBackendName): Resolved mHC backend (``"auto"``, ``"torch"``,
            ``"triton_post"``, or Stage-3 placeholder ``"tile_kernels"``).

    Returns:
        Tensor: Updated HC-expanded streams, shape ``[B, S, hc_mult, hidden_size]``, cast
            back to ``residual.dtype``.
    """
    if backend == "tile_kernels":
        raise RuntimeError(
            "mhc backend 'tile_kernels' (DeepSeek TileKernels mHC) is reserved for Stage 3 and is not "
            "wired in Stage 2. Use 'auto', 'torch', or 'triton_post'."
        )
    if use_hf_oracle():
        # 对账模式：严格按流维广播在 FP32 内归约，避免 Triton 融合核或 cuBLAS matmul 的 1-ULP 差异
        mixed = (comb.float().unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=-3)
        return (post.float().unsqueeze(-1) * x.float().unsqueeze(-2) + mixed).to(residual.dtype)
    if backend == "torch":
        return _hc_post_eager(x, residual, post, comb)
    if (
        residual.is_cuda
        and residual.dtype == torch.bfloat16
        and (backend == "triton_post" or hc_post_ops.is_available())
    ):
        return hc_post_ops.hc_post_fused(x, residual, post, comb)
    return _hc_post_eager(x, residual, post, comb)


@maybe_compile
def _hc_post_eager(x: Tensor, residual: Tensor, post: Tensor, comb: Tensor) -> Tensor:
    """FP32-coefficient fallback with one final output cast (same matmul form as HF)."""
    out = post.float().unsqueeze(-1) * x.float().unsqueeze(-2) + torch.matmul(
        comb.float().transpose(-1, -2), residual.float()
    )
    return out.to(residual.dtype)
