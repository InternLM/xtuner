from __future__ import annotations

from typing import Literal

import torch
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.ops import CausalConv1dOp, use_hf_oracle
from xtuner.v1.ops_core.comm import causal_halo_exchange


def local_shard_cu_seqlens(
    cu_seqlens: torch.Tensor,
    shard_start: int,
    shard_length: int,
) -> torch.Tensor:
    """Map global packed offsets onto a contiguous local sequence shard.

    Interior document boundaries shift by ``shard_start``; out-of-shard entries are
    folded into trailing zero-length documents so the output keeps a static length
    (compile-friendly) and remains a valid non-decreasing offset array.
    """
    shifted = cu_seqlens - shard_start
    mask = (shifted > 0) & (shifted < shard_length)
    counts = mask.long().cumsum(0)
    idx = torch.where(mask, counts, torch.zeros_like(counts))
    vals = torch.where(mask, shifted, torch.zeros_like(shifted))
    local = torch.full_like(cu_seqlens, shard_length)
    local.scatter_(0, idx, vals)
    local[0] = 0
    return local


def active_causal_conv1d_op(
    op: CausalConv1dOp,
    device_type: str | None = None,
) -> CausalConv1dOp:
    del device_type
    # 热路径仅保留 XTUNER_HF_IMPL 实时布尔分支；设备与依赖可用性在构造期一次锁死。
    return op.oracle_op() if use_hf_oracle() else op


def run_causal_conv1d(
    op: CausalConv1dOp,
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: Literal["silu", "swish"] | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    sp_mesh: DeviceMesh | None = None,
    shard_start: int = 0,
    halo_prefix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the resolved causal conv op on a full sequence or a local SP shard."""
    if sp_mesh is not None and sp_mesh.size() > 1:
        if halo_prefix is None:
            halo_prefix = causal_halo_exchange(
                x,
                cu_seqlens,
                kernel_size=weight.size(-1),
                sp_mesh=sp_mesh,
                shard_start=shard_start,
            )
        cu_seqlens = local_shard_cu_seqlens(cu_seqlens, shard_start, x.size(1))
        if cu_seqlens_cpu is not None:
            cu_seqlens_cpu = local_shard_cu_seqlens(cu_seqlens_cpu, shard_start, x.size(1))
    return op(
        x,
        weight,
        cu_seqlens=cu_seqlens.to(device=x.device),
        bias=bias,
        activation=activation,
        cu_seqlens_cpu=cu_seqlens_cpu,
        halo_prefix=halo_prefix,
    )
