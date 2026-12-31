from typing import Literal

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.float8.float8_gmm_tile_wise import TileWiseFloat8GroupedLinear
from xtuner.v1.ops import Float8GroupGemmOp, GroupGemmOp, resolve_fp8_group_gemm_op, resolve_group_gemm_op
from xtuner.v1.ops.base import GroupGemmBackendName, resolve_device_type, use_hf_oracle
from xtuner.v1.utils.interleaved_shard import InterleavedShard


GroupedLinearParallelStyle = Literal["column", "row"]


class GroupedLinear(nn.Module):
    # TODO:Missng example docs
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_routed_experts: int,
        moe_bias: bool = False,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        parallel_style: GroupedLinearParallelStyle | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
        num_fused_projections: int = 1,
        group_gemm_backend: GroupGemmBackendName | GroupGemmOp = "auto",
        device: str | torch.device | None = None,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_routed_experts = num_routed_experts

        self.ep_mesh = ep_mesh
        self.expert_tp_mesh = expert_tp_mesh
        self.parallel_style: GroupedLinearParallelStyle | None = parallel_style
        self.ep_size = ep_mesh.size() if ep_mesh is not None else 1
        self.tp_size = expert_tp_mesh.size() if expert_tp_mesh is not None else 1
        self.ep_rank = ep_mesh.get_local_rank() if ep_mesh is not None else 0
        self.tp_rank = expert_tp_mesh.get_local_rank() if expert_tp_mesh is not None else 0
        self.tp_enabled = self.expert_tp_mesh is not None and self.tp_size > 1 and self.parallel_style is not None
        if self.expert_tp_mesh is not None and self.expert_tp_mesh.size() > 1 and self.parallel_style is None:
            raise ValueError("parallel_style must be set when expert_tp_mesh size is greater than 1.")
        if self.num_routed_experts % self.ep_size != 0:
            raise ValueError(
                f"num_routed_experts ({self.num_routed_experts}) must be divisible by ep_size ({self.ep_size})."
            )

        self.local_num_routed_experts = self.num_routed_experts // self.ep_size
        self.local_expert_start = self.ep_rank * self.local_num_routed_experts
        self.local_expert_end = self.local_expert_start + self.local_num_routed_experts
        self.local_in_features = in_features
        self.local_out_features = out_features
        use_dtensor = False
        if self.tp_enabled:
            if self.parallel_style == "column":
                if out_features % self.tp_size != 0:
                    raise ValueError(f"out_features ({out_features}) must be divisible by tp_size ({self.tp_size}).")
                self.local_out_features = out_features // self.tp_size
            elif self.parallel_style == "row":
                if in_features % self.tp_size != 0:
                    raise ValueError(f"in_features ({in_features}) must be divisible by tp_size ({self.tp_size}).")
                self.local_in_features = in_features // self.tp_size
            else:
                raise ValueError(f"Unsupported parallel_style: {self.parallel_style}.")

            # When the caller provides the (ep, tp) 2D sub-mesh, wrap the weight in a DTensor so HF save / load
            # know how this rank's slice maps back to the global tensor. Choice of placement depends on
            # parallel_style:
            #   * column-parallel: TP cuts `out_features` inside every local expert → use InterleavedShard
            #     (per-expert column parallel). EP and TP both slice tensor dim 0.
            #   * row-parallel:    TP cuts `in_features` → just Shard(1). EP still slices dim 0. Two different
            #     tensor dims, no shard_order conflict.
            # Without ep_tp_mesh we fall back to a plain tensor (legacy behavior); the param stays sharded but
            # cannot be unsharded for HF save.
            use_dtensor = ep_tp_mesh is not None and self.tp_size > 1
            if use_dtensor:
                assert ep_tp_mesh is not None  # for type narrowing
                assert ep_tp_mesh.ndim == 2, f"ep_tp_mesh must be a 2D (ep, tp) sub-mesh, got ndim={ep_tp_mesh.ndim}"
                local = torch.empty(
                    self.local_num_routed_experts * self.local_out_features,
                    self.local_in_features,
                )
                if self.parallel_style == "column":
                    # `from_local` (not `distribute_tensor`) — the latter goes through redistribute, which
                    # crashes on the `(Shard, InterleavedShard)` combo (shard_order is None).
                    # For a fused weight (e.g. fused_w1w3 packing gate_proj + up_proj per expert), the
                    # per-rank dim has `local_experts * num_fused_projections` stripes — one per (expert,
                    # fused projection). InterleavedShard must cut INSIDE each stripe so each TP rank ends
                    # up with the same half of every projection. Passing `num_experts_per_ep` here instead
                    # of `local_experts * num_fused_projections` swaps the fused projections between TP
                    # ranks and silently corrupts ``silu(gate) * up``.
                    num_local_stripes = self.local_num_routed_experts * num_fused_projections
                    placements: tuple = (
                        Shard(0),
                        InterleavedShard(0, num_local_stripes=num_local_stripes),
                    )
                else:  # row
                    placements = (Shard(0), Shard(1))
                self.weight = nn.Parameter(DTensor.from_local(local, ep_tp_mesh, placements, run_check=False))
            else:
                weight = torch.empty(
                    self.local_num_routed_experts * self.local_out_features,
                    self.local_in_features,
                )
                self.weight = nn.Parameter(weight)
        else:
            weight = torch.empty(num_routed_experts * out_features, in_features)
            if self.ep_mesh is not None and self.ep_mesh.size() > 1:
                self.weight = nn.Parameter(distribute_tensor(weight, ep_mesh, [Shard(0)]))
            else:
                self.weight = nn.Parameter(weight)

        self.moe_bias = moe_bias
        # 构造期解析并预热生产分组 GEMM 算子；前向仅保留 XTUNER_HF_IMPL 实时布尔分支。
        self.group_gemm_op: GroupGemmOp = resolve_group_gemm_op(
            group_gemm_backend,
            device=device,
            respect_hf_oracle=False,
        )
        # 编译外构建时按需预热生产分组 GEMM kernel，避免 fullgraph 首次追踪触发冷启动。
        if not torch.compiler.is_compiling() and not use_hf_oracle() and resolve_device_type(device) == "cuda":
            self.group_gemm_op.warmup()
        if self.moe_bias:
            if self.parallel_style == "column":
                # Keep column-parallel bias flattened like the weight's output dimension. This lets EP and Expert TP
                # reuse the same (Shard, InterleavedShard) ownership map, while forward restores the per-expert view.
                if use_dtensor:
                    assert ep_tp_mesh is not None
                    local_bias = torch.zeros(self.local_num_routed_experts * self.local_out_features)
                    bias_placements = (
                        Shard(0),
                        InterleavedShard(
                            0,
                            num_local_stripes=self.local_num_routed_experts * num_fused_projections,
                        ),
                    )
                    self.bias = nn.Parameter(
                        DTensor.from_local(local_bias, ep_tp_mesh, bias_placements, run_check=False)
                    )
                elif self.tp_enabled:
                    self.bias = nn.Parameter(torch.zeros(self.local_num_routed_experts * self.local_out_features))
                else:
                    bias = torch.zeros(num_routed_experts * out_features)
                    if self.ep_mesh is not None and self.ep_mesh.size() > 1:
                        self.bias = nn.Parameter(distribute_tensor(bias, self.ep_mesh, [Shard(0)]))
                    else:
                        self.bias = nn.Parameter(bias)
            else:
                bias = torch.zeros(num_routed_experts, out_features)
                if use_dtensor:
                    assert ep_tp_mesh is not None
                    local_bias = torch.zeros(self.local_num_routed_experts, out_features)
                    self.bias = nn.Parameter(
                        DTensor.from_local(
                            local_bias,
                            ep_tp_mesh,
                            (Shard(0), Replicate()),
                            run_check=False,
                        )
                    )
                elif self.tp_enabled:
                    self.bias = nn.Parameter(torch.zeros(self.local_num_routed_experts, out_features))
                elif self.ep_mesh is not None and self.ep_mesh.size() > 1:
                    self.bias = nn.Parameter(distribute_tensor(bias, ep_mesh, [Shard(0)]))
                else:
                    self.bias = nn.Parameter(bias)

    def forward(self, x: torch.Tensor, tokens_per_expert: torch.Tensor, decoding: bool = False):
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        weight = weight.view(-1, self.local_out_features, self.local_in_features)
        active_op: GroupGemmOp = self.group_gemm_op.oracle_op() if use_hf_oracle() else self.group_gemm_op
        out = active_op(x, weight, tokens_per_expert)

        if self.moe_bias:
            bias = self.bias.to_local() if isinstance(self.bias, DTensor) else self.bias
            bias = bias.view(self.local_num_routed_experts, -1)
            if self.tp_enabled and self.parallel_style == "row" and self.tp_rank != 0:
                return out
            out = out + bias.repeat_interleave(tokens_per_expert.long(), dim=0)  # TODO: 无法 compile
        return out


def build_grouped_linear(
    in_features: int,
    out_features: int,
    num_routed_experts: int,
    moe_bias: bool = False,
    ep_mesh: DeviceMesh | None = None,
    expert_tp_mesh: DeviceMesh | None = None,
    parallel_style: GroupedLinearParallelStyle | None = None,
    float8_cfg: Float8Config | None = None,
    ep_tp_mesh: DeviceMesh | None = None,
    num_fused_projections: int = 1,
    group_gemm_backend: GroupGemmBackendName | GroupGemmOp | Float8GroupGemmOp = "auto",
    device: str | torch.device | None = None,
):
    """Build a grouped linear layer with optional float8 support."""
    if float8_cfg is None or float8_cfg.scaling_granularity_grouped_gemm is None:
        if isinstance(group_gemm_backend, Float8GroupGemmOp):
            raise TypeError("BF16 GroupedLinear expects a GroupGemmBackendName or GroupGemmOp, got Float8GroupGemmOp")
        return GroupedLinear(
            in_features,
            out_features,
            num_routed_experts,
            moe_bias=moe_bias,
            ep_mesh=ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            parallel_style=parallel_style,
            ep_tp_mesh=ep_tp_mesh,
            num_fused_projections=num_fused_projections,
            group_gemm_backend=group_gemm_backend,
            device=device,
        )
    elif float8_cfg.scaling_granularity_grouped_gemm == ScalingGranularity.TILEWISE:
        if isinstance(group_gemm_backend, GroupGemmOp):
            raise TypeError(
                "TileWiseFloat8GroupedLinear expects a GroupGemmBackendName or Float8GroupGemmOp, got GroupGemmOp"
            )
        fp8_backend: GroupGemmBackendName | Float8GroupGemmOp = group_gemm_backend
        if device is not None and isinstance(fp8_backend, str):
            fp8_backend = resolve_fp8_group_gemm_op(fp8_backend, device=device, respect_hf_oracle=False)
        return TileWiseFloat8GroupedLinear(
            in_features,
            out_features,
            num_routed_experts,
            moe_bias=moe_bias,
            ep_mesh=ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            parallel_style=parallel_style,
            ep_tp_mesh=ep_tp_mesh,
            num_fused_projections=num_fused_projections,
            group_gemm_backend=fp8_backend,
        )
    else:
        raise NotImplementedError(
            f"Unsupported float8 grouped GEMM scaling granularity: {float8_cfg.scaling_granularity_grouped_gemm}"
        )
