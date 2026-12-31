# Copyright (c) OpenMMLab. All rights reserved.
"""Horizontal mHC residual connectors (HyperConnection, SinglePassHC) built on
Rank-3 module contracts."""

from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

import torch
import torch.nn as nn

from xtuner.v1.module.decoder_layer.residual_connector import ResidualConnector
from xtuner.v1.module.residual.mhc import (
    MHCConfig,
    _hc_post_eager,
    hc_post,
    hc_pre,
    resolve_mhc_backend,
    sinkhorn_normalize,
)
from xtuner.v1.ops import use_hf_oracle
from xtuner.v1.ops.base import MHCBackendName, OpBackendConfig, resolve_backend_choice
from xtuner.v1.ops.fp32_linear import fp32_linear
from xtuner.v1.utils.compile import maybe_compile
from xtuner.v1.utils.dtensor import materialize_full
from xtuner.v1.utils.init_weight import init_params


__all__ = [
    "MHCConfig",
    "SinglePassHCConfig",
    "HCMix",
    "HyperConnection",
    "SinglePassHC",
    "hc_coefficients",
    "hc_collapse",
]


class SinglePassHCConfig(MHCConfig):
    """Single-pass mHC residual streams: the fields of :class:`MHCConfig`, with
    the four streams of DeepSeek-V4.1 by default."""

    hc_mult: int = 4

    def build(
        self,
        hidden_size: int,
        layer_idx: int = 0,
        *,
        op_cfg: OpBackendConfig | None = None,
    ) -> SinglePassHC:
        del layer_idx
        return SinglePassHC(hidden_size, mhc_cfg=self, op_cfg=op_cfg)


class HCMix(NamedTuple):
    """FP32 coefficients one site predicts from the streams entering it."""

    pre: torch.Tensor  # [batch, sequence, hc_mult]: weights the next site collapses with
    post: torch.Tensor  # [batch, sequence, hc_mult]: weights this site's sublayer output
    comb: torch.Tensor  # [batch, sequence, hc_mult, hc_mult]: mixes the residual streams


class HyperConnection(ResidualConnector):
    """GLM-5.3 mHC residual connector built on :mod:`.mhc` ``hc_pre`` /
    ``hc_post`` math.

    Args:
        hidden_size (int): Hidden dimension of a single residual stream.
        mhc_cfg (MHCConfig | None): Optional mHC config supplying ``hc_mult``, ``hc_eps``,
            ``hc_sinkhorn_iters`` and ``projection_block_size``. When ``None``, the explicit
            keyword arguments below are used.
        hc_mult (int): Number of residual streams.
        norm_eps (float): RMS-norm epsilon bound at construction (typically the sub-block norm eps).
        hc_eps (float): Sinkhorn stabilizer epsilon.
        hc_sinkhorn_iters (int): Number of Sinkhorn normalization rounds.
        projection_block_size (int): Fixed GEMM row block size for SP invariance; 0 disables padding.
    """

    def __init__(
        self,
        hidden_size: int,
        mhc_cfg: MHCConfig | None = None,
        *,
        hc_mult: int = 4,
        norm_eps: float = 1e-6,
        hc_eps: float = 1e-6,
        hc_sinkhorn_iters: int = 20,
        projection_block_size: int = 0,
        op_cfg: OpBackendConfig | None = None,
        mhc_backend: MHCBackendName | None = None,
    ) -> None:
        super().__init__()
        if mhc_cfg is not None:
            hc_mult = mhc_cfg.hc_mult
            hc_eps = mhc_cfg.hc_eps
            hc_sinkhorn_iters = mhc_cfg.hc_sinkhorn_iters
            projection_block_size = mhc_cfg.projection_block_size
        self.hc_mult = hc_mult
        self.norm_eps = norm_eps
        self.hc_eps = hc_eps
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.projection_block_size = projection_block_size
        chosen_mhc: MHCBackendName = resolve_backend_choice(op_cfg, "mhc", module_local_choice=mhc_backend)
        self.mhc_backend = resolve_mhc_backend(chosen_mhc)

        width = (2 + hc_mult) * hc_mult
        self.fn = nn.Parameter(torch.zeros(width, hc_mult * hidden_size, dtype=torch.float32))
        self.base = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        self.scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        # base/scale 以 FP32 存盘并参与副本梯度归约；fn 由 hc_pre 内部 FP32 计算处理，与 GLM-5.3 保持一致
        self.fp32_param_names = ("base", "scale")

    def default_compile_targets(self) -> dict[Any, Any]:
        return {
            hc_pre: {"fullgraph": True},
            _hc_post_eager: {"fullgraph": True},
        }

    def init_weights(self) -> None:
        init_params(self.fn, partial(torch.nn.init.normal_, mean=0.0, std=0.02))
        init_params(self.base, torch.nn.init.zeros_)
        init_params(self.scale, torch.nn.init.ones_)

    def pre(self, x: torch.Tensor) -> tuple[torch.Tensor, _HCState]:
        # 在 @maybe_compile 边界外解开 Replicate DTensor，避免 hc_pre 内每个参数触发 graph break
        fn = materialize_full(self.fn, name="fn")
        scale = materialize_full(self.scale, name="scale")
        base = materialize_full(self.base, name="base")
        y, post, comb = hc_pre(
            x,
            fn,
            scale,
            base,
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.hc_eps,
            norm_eps=self.norm_eps,
            projection_block_size=self.projection_block_size,
        )
        return y, _HCState(x, post, comb)

    def post(self, delta: torch.Tensor, state: _HCState) -> torch.Tensor:
        if use_hf_oracle():
            # HF oracle 模式下对齐 GLM-5.3（Glm5NextTextDecoderLayer）的 torch.matmul 残差写回（BF16 与 FP32 均一致）；
            # 生产模式直接走融合 hc_post 核，DeepSeek-V4.1 的 SinglePassHC 仍经 hc_post 走广播归约 oracle。
            dtype = delta.dtype
            return state.post.to(dtype).unsqueeze(-1) * delta.unsqueeze(-2) + torch.matmul(
                state.comb.to(dtype).transpose(-1, -2), state.streams
            )
        return hc_post(delta, state.streams, state.post, state.comb, backend=self.mhc_backend)


class SinglePassHC(ResidualConnector):
    """DeepSeek-V4.1 single-pass mHC residual connector (site-local self-
    contained module).

    ``pre`` predicts this site's ``(pre, post, comb)`` once: ``post``/``comb`` stay in ``state``
    for this site's write-back, while ``state.next_pre`` is handed to the next site to collapse
    its input (``incoming_pre``). A 1-arg ``pre(x)`` without ``incoming_pre`` collapses with the
    site's own ``next_pre``, keeping Layer 1's self-contained contract unchanged.

    Args:
        hidden_size (int): Hidden dimension of a single residual stream.
        mhc_cfg (MHCConfig | None): Optional config supplying ``hc_mult``, ``hc_eps``,
            ``hc_sinkhorn_iters`` and ``projection_block_size``. When ``None``, explicit
            keyword arguments are used.
        hc_mult (int): Number of residual streams.
        norm_eps (float): RMS rescale epsilon bound at construction.
        hc_eps (float): Sinkhorn stabilizer epsilon.
        hc_sinkhorn_iters (int): Number of Sinkhorn normalization rounds.
        projection_block_size (int): Fixed GEMM row block size; 0 disables padding.
        initializer_range (float): Standard deviation of ``fn`` normal init in ``init_weights``.
    """

    def __init__(
        self,
        hidden_size: int,
        mhc_cfg: MHCConfig | None = None,
        *,
        hc_mult: int = 4,
        norm_eps: float = 1e-6,
        hc_eps: float = 1e-6,
        hc_sinkhorn_iters: int = 20,
        projection_block_size: int = 0,
        initializer_range: float = 0.02,
        op_cfg: OpBackendConfig | None = None,
        mhc_backend: MHCBackendName | None = None,
    ) -> None:
        super().__init__()
        if mhc_cfg is not None:
            hc_mult = mhc_cfg.hc_mult
            hc_eps = mhc_cfg.hc_eps
            hc_sinkhorn_iters = mhc_cfg.hc_sinkhorn_iters
            projection_block_size = mhc_cfg.projection_block_size
        self.hc_mult = hc_mult
        self.norm_eps = norm_eps
        self.hc_eps = hc_eps
        self.hc_sinkhorn_iters = hc_sinkhorn_iters
        self.projection_block_size = projection_block_size
        self.initializer_range = initializer_range
        chosen_mhc: MHCBackendName = resolve_backend_choice(op_cfg, "mhc", module_local_choice=mhc_backend)
        self.mhc_backend = resolve_mhc_backend(chosen_mhc)

        width = (2 + hc_mult) * hc_mult
        self.fn = nn.Parameter(torch.zeros(width, hc_mult * hidden_size, dtype=torch.float32))
        self.base = nn.Parameter(torch.zeros(width, dtype=torch.float32))
        self.scale = nn.Parameter(torch.ones(3, dtype=torch.float32))
        # 与 DeepSeek-V4.1 对齐：fn/base/scale 全部钉在 FP32（世界 Replicate + ignored_params 存盘为 FP32）；
        # fn 是 2D 投影矩阵，不加入 get_muon_excluded_params，沿用 Muon 路由（与 orig-04/orig-08 一致）。
        self.fp32_param_names = ("fn", "base", "scale")

    def default_compile_targets(self) -> dict[Any, Any]:
        return {
            hc_collapse: {"fullgraph": True, "dynamic": True},
            _hc_post_eager: {"fullgraph": True},
        }

    def init_weights(self) -> None:
        init_params(self.fn, partial(torch.nn.init.normal_, mean=0.0, std=self.initializer_range))
        init_params(self.base, torch.nn.init.zeros_)
        init_params(self.scale, torch.nn.init.ones_)

    def pre(
        self,
        x: torch.Tensor,
        *,
        incoming_pre: torch.Tensor | None = None,
        projection_block_size: int | None = None,
    ) -> tuple[torch.Tensor, _SinglePassHCState]:
        # 在 @maybe_compile 边界外解开 Replicate DTensor
        fn = materialize_full(self.fn, name="fn")
        scale = materialize_full(self.scale, name="scale")
        base = materialize_full(self.base, name="base")
        mix = _single_pass_hc_pre(
            x,
            fn,
            scale,
            base,
            self.hc_mult,
            self.norm_eps,
            self.hc_sinkhorn_iters,
            self.hc_eps,
            self.projection_block_size if projection_block_size is None else projection_block_size,
        )
        # 有上游 incoming_pre 时用它折叠当前流（单遍跨站交接）；否则退回本站 next_pre（Layer 1 默认）。
        y = hc_collapse(x, incoming_pre if incoming_pre is not None else mix.pre)
        return y, _SinglePassHCState(x, mix.post, mix.comb, mix.pre)

    def post(self, delta: torch.Tensor, state: _SinglePassHCState) -> torch.Tensor:
        return hc_post(delta, state.streams, state.post, state.comb, backend=self.mhc_backend)


def hc_coefficients(
    streams: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    *,
    hc_mult: int,
    norm_eps: float,
    iters: int,
    eps: float,
    projection_block_size: int = 0,
) -> HCMix:
    """Predict one site's residual-mixing coefficients in FP32.

    DeepSeek-V4.1 单遍系数算术顺序：先投影再做 RMS 缩放，随后 addcmul，最后对 comb 做 Sinkhorn， 与参考实现逐位对齐。
    """
    flat = streams.flatten(2).float()
    projected = fp32_linear(flat, fn.float(), block_size=projection_block_size)
    mixes = projected * torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    scales = torch.cat((scale[0].expand(hc_mult), scale[1].expand(hc_mult), scale[2].expand(hc_mult * hc_mult)))
    logits = torch.addcmul(base, mixes, scales)
    pre = torch.sigmoid(logits[..., :hc_mult]) + eps
    post = 2.0 * torch.sigmoid(logits[..., hc_mult : 2 * hc_mult])
    comb = sinkhorn_normalize(logits[..., 2 * hc_mult :].unflatten(-1, (hc_mult, hc_mult)), iters, eps)
    return HCMix(pre, post, comb)


@maybe_compile
def hc_collapse(streams: torch.Tensor, pre: torch.Tensor) -> torch.Tensor:
    """Collapse ``[..., hc_mult, hidden]`` streams with FP32 weights ``pre``
    into one stream."""
    return (pre.unsqueeze(-1) * streams.float()).sum(2).to(streams.dtype)


class _HCState(NamedTuple):
    """Tensor-only residual payload passed from ``pre`` to ``post`` (PyTree-
    safe)."""

    streams: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor


class _SinglePassHCState(NamedTuple):
    """Tensor-only single-pass residual payload passed from ``pre`` to
    ``post``."""

    streams: torch.Tensor
    post: torch.Tensor
    comb: torch.Tensor
    next_pre: torch.Tensor


@torch.compiler.disable
def _single_pass_hc_pre(
    streams: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    hc_mult: int,
    norm_eps: float,
    iters: int,
    eps: float,
    projection_block_size: int,
) -> HCMix:
    return hc_coefficients(
        streams,
        fn,
        scale,
        base,
        hc_mult=hc_mult,
        norm_eps=norm_eps,
        iters=iters,
        eps=eps,
        projection_block_size=projection_block_size,
    )
