# Copyright (c) OpenMMLab. All rights reserved.

import importlib.util
import math
import sys
from typing import Literal, Optional, Tuple

import torch
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.nn import init

from xtuner.v1.float8.distributed_utils import tensor_already_casted_to_fp8
from xtuner.v1.float8.float8_tensor import Float8Tensor, ScalingGranularity
from xtuner.v1.float8.float8_utils import EPS, to_fp8_saturated
from xtuner.v1.float8.fsdp_utils import WeightWithDynamicTilewiseFloat8CastTensor
from xtuner.v1.float8.triton_kernels import warmup_triton_kernels
from xtuner.v1.ops.moe import (
    Float8GroupGemmOp,
    resolve_fp8_group_gemm_op,
)
from xtuner.v1.ops.moe.fp8_group_gemm import _AdaptiveGemmFP8GroupGemmFn
from xtuner.v1.ops_core.base import GroupGemmBackendName, use_hf_oracle
from xtuner.v1.utils.interleaved_shard import InterleavedShard


def _has_adaptive_gemm_spec() -> bool:
    if "adaptive_gemm" in sys.modules:
        return sys.modules["adaptive_gemm"] is not None
    try:
        return importlib.util.find_spec("adaptive_gemm") is not None
    except (ImportError, ValueError):
        return False


# 兼容既有单测的只读安装标志（不触发顶层裸 import adaptive_gemm）；运行时解析统一走 ADAPTIVE_GEMM_DEP
ADAPTIVEGEMM_INSTALLED: bool = _has_adaptive_gemm_spec()


# Use torch._dynamo.allow_in_graph to allow the fwd out is a Float8Tensor but the
# bwd input is a bf16 tensor in compiled graph.
@torch._dynamo.allow_in_graph
class weight_to_per_block_float8_dynamic(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        w: torch.Tensor,  # ne, dout, din
        float8_dtype: torch.dtype,
        group_size: int = 128,
    ):
        assert group_size == 128, "Only group_size=128 is supported for now."
        ne, dout, din = w.shape
        w = (
            w.view(ne, dout // group_size, group_size, din // group_size, group_size)
            .transpose(2, 3)
            .reshape(-1, group_size * group_size)
        )
        w_amax = w.abs().amax(-1, True)

        # torch.compile and eager show different numerics for 1.0 / float32,
        # upcast to float64 to ensure same numeric between compile and eager
        w_amax = w_amax.to(torch.float64)
        w_scales = torch.clamp(w_amax, EPS) / torch.finfo(float8_dtype).max
        w_scales = w_scales.to(torch.float32)
        w_scaled = w.float() / w_scales
        w_bits_fp8 = to_fp8_saturated(w_scaled, float8_dtype)
        w_bits_fp8 = (
            w_bits_fp8.view(ne, dout // group_size, din // group_size, group_size, group_size)
            .transpose(2, 3)
            .reshape(ne, dout, din)
        )
        w_scales = w_scales.view(ne, dout // group_size, din // group_size)

        return Float8Tensor(
            w_bits_fp8,
            w_scales,
            w.dtype,
            scaling_granularity=ScalingGranularity.BLOCKWISE,
            group_size=group_size,
        )

    @staticmethod
    def backward(ctx, g):
        return g, None, None


class fp8_gmm_weight_per_block_act_per_tile(torch.autograd.Function):
    """Backward-compatible autograd alias delegating directly to `_AdaptiveGemmFP8GroupGemmFn`."""

    @staticmethod
    def forward(ctx, x, w_fp8, tokens_per_expert):
        return _AdaptiveGemmFP8GroupGemmFn.forward(ctx, x, w_fp8, tokens_per_expert, 128, None)

    @staticmethod
    def backward(ctx, grad_output_hp):
        dx, dw, _, _, _ = _AdaptiveGemmFP8GroupGemmFn.backward(ctx, grad_output_hp)
        return dx, dw, None


# Use torch._dynamo.allow_in_graph to allow the fwd out is a Float8Tensor but the
# bwd input is a bf16 tensor in compiled graph.
@torch._dynamo.allow_in_graph
class slice_weight(torch.autograd.Function):
    """We expand the out_features (dim0) of GroupedLinear modules to make fsdp
    compatible with block-wise fp8 in Float8Handler.convert_to_float8_training.

    We have to slice the original weight during forward and pad the grad_output during backward.
    """

    @staticmethod
    def forward(
        ctx,
        w_fp8: Float8Tensor,
        ori_shape: Tuple[int, int, int],
    ):
        ne, dout, din = ori_shape
        pad_shape = w_fp8._data.shape
        num_features_padded, din = pad_shape
        assert w_fp8._scale.shape == (num_features_padded // 128, din // 128), (
            f"w_fp8._scale.shape {w_fp8._scale.shape} != {(num_features_padded // 128, din // 128)}"
        )
        w_fp8_data = w_fp8._data[: (ne * dout)]  # .view(ne, dout, din)
        assert (ne * dout) % 128 == 0, f"(ne * dout) {ne * dout} % 128 != 0"
        w_fp8_scale = w_fp8._scale[: (ne * dout // 128)]  # .view(ne, dout // 128, din // 128)
        w_fp8 = Float8Tensor(
            w_fp8_data,
            w_fp8_scale,
            w_fp8._orig_dtype,
            w_fp8._scaling_granularity,
            w_fp8._group_size,
        )
        ctx.pad_shape = pad_shape
        return w_fp8

    @staticmethod
    def backward(ctx, g):
        pad_len = ctx.pad_shape[0] - g.shape[0]
        g_padded = torch.nn.functional.pad(g, (0, 0, 0, pad_len))
        return g_padded, None


# view op of Float8Tensor is not autograd compatible
@torch._dynamo.allow_in_graph
class view_weight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w_fp8: Float8Tensor, ori_shape: Tuple):
        ctx.input_shape = w_fp8.shape
        ctx.output_shape = ori_shape
        w_fp8 = w_fp8.view(*ori_shape)  # type: ignore
        return w_fp8

    @staticmethod
    def backward(ctx, g):
        assert g.shape == ctx.output_shape, f"g.shape {g.shape} != ctx.output_shape {ctx.output_shape}"
        g = g.view(*ctx.input_shape)
        return g, None


class TileWiseFloat8GroupedLinear(torch.nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_routed_experts: int,
        moe_bias: bool = False,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        parallel_style: Literal["column", "row"] | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
        num_fused_projections: int = 1,
        group_gemm_backend: GroupGemmBackendName | Float8GroupGemmOp = "auto",
    ) -> None:
        super().__init__()

        assert moe_bias is False, "TileWiseFloat8GroupedLinear only supports moe_bias=False for now."

        self.fp8_group_gemm_op: Float8GroupGemmOp = resolve_fp8_group_gemm_op(
            group_gemm_backend,
            respect_hf_oracle=False,
        )
        if self.fp8_group_gemm_op.name == "adaptive_gemm" and not torch.compiler.is_compiling():
            warmup_triton_kernels()

        self.in_features = in_features
        self.out_features = out_features
        self.num_routed_experts = num_routed_experts
        self.ep_mesh = ep_mesh
        self.expert_tp_mesh = expert_tp_mesh
        self.parallel_style = parallel_style
        self.ep_size = ep_mesh.size() if ep_mesh is not None else 1
        self.tp_size = expert_tp_mesh.size() if expert_tp_mesh is not None else 1
        self.tp_enabled = self.expert_tp_mesh is not None and self.tp_size > 1 and self.parallel_style is not None
        self.num_fused_projections = num_fused_projections
        if self.expert_tp_mesh is not None and self.expert_tp_mesh.size() > 1 and self.parallel_style is None:
            raise ValueError("parallel_style must be set when expert_tp_mesh size is greater than 1.")
        if self.num_routed_experts % self.ep_size != 0:
            raise ValueError(
                f"num_routed_experts ({self.num_routed_experts}) must be divisible by ep_size ({self.ep_size})."
            )

        self.local_num_routed_experts = self.num_routed_experts // self.ep_size
        self.local_in_features = in_features
        self.local_out_features = out_features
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

        self.ori_shape = (num_routed_experts, out_features, in_features)
        self.ori_local_shape = (
            self.local_num_routed_experts,
            self.local_out_features,
            self.local_in_features,
        )

        # We have padded the dim0 of GroupedLinear's weight to make fsdp compatible with block-wise fp8.
        local_shape = (self.local_num_routed_experts * self.local_out_features, self.local_in_features)
        if ep_tp_mesh is not None and self.tp_enabled:
            weight = WeightWithDynamicTilewiseFloat8CastTensor(
                torch.empty(local_shape),
                torch.float8_e4m3fn,
                (num_routed_experts * out_features, in_features),
            )
            self.weight = nn.Parameter(
                DTensor.from_local(weight, ep_tp_mesh, self._weight_placements(), run_check=False)
            )
        elif ep_mesh is not None and ep_mesh.size() > 1:
            weight = WeightWithDynamicTilewiseFloat8CastTensor(
                torch.empty(num_routed_experts * out_features, in_features),
                torch.float8_e4m3fn,
                (num_routed_experts * out_features, in_features),
            )
            self.weight = nn.Parameter(distribute_tensor(weight, ep_mesh, [Shard(0)]))
        else:
            weight = WeightWithDynamicTilewiseFloat8CastTensor(
                torch.empty(local_shape),
                torch.float8_e4m3fn,
                (num_routed_experts * out_features, in_features),
            )
            self.weight = nn.Parameter(weight)

        self.pad_shape: Optional[Tuple[int, int]] = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        init.kaiming_uniform_(weight, a=math.sqrt(5))

    def _weight_placements(self):
        if self.tp_enabled:
            if self.parallel_style == "column":
                # fused_w1w3 has one stripe per (expert, fused projection); TP cuts inside every stripe.
                num_local_stripes = self.local_num_routed_experts * self.num_fused_projections
                return (
                    Shard(0),
                    InterleavedShard(0, num_local_stripes=num_local_stripes),
                )
            return (Shard(0), Shard(1))
        return (Shard(0),)

    def _dim_shard_size(self, dim: int) -> int:
        if dim == 0:
            return self.ep_size * (self.tp_size if self.tp_enabled and self.parallel_style == "column" else 1)
        if dim == 1:
            return self.tp_size if self.tp_enabled and self.parallel_style == "row" else 1
        return 1

    def _check_shape(self, weight):
        if self.is_padded:
            assert weight.shape == (
                self.pad_shape[0] // self._dim_shard_size(0),
                self.pad_shape[1] // self._dim_shard_size(1),
            ), (
                f"Expected weight shape "
                f"{(self.pad_shape[0] // self._dim_shard_size(0), self.pad_shape[1] // self._dim_shard_size(1))}, "
                f"but got {weight.shape}."
            )
        else:
            assert weight.shape == (
                self.ori_local_shape[0] * self.ori_local_shape[1],
                self.ori_local_shape[2],
            ), (
                f"Expected weight shape {(self.ori_local_shape[0] * self.ori_local_shape[1], self.ori_local_shape[2])}, "
                f"but got {weight.shape}."
            )

    def forward(self, input: torch.Tensor, tokens_per_expert, decoding: bool = False) -> torch.Tensor:
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight

        self._check_shape(weight)

        if tensor_already_casted_to_fp8(weight):
            # If we use fsdp, the weight is already casted to fp8.
            # FSDP padding only extends flattened dim0; trim it before restoring
            # the local (expert, out, in) grouped-GEMM layout.
            weight_fp8 = slice_weight.apply(weight, self.ori_local_shape) if self.is_padded else weight
            weight_fp8 = view_weight.apply(weight_fp8, self.ori_local_shape)
        else:
            weight = weight.view(*self.ori_local_shape)
            weight_fp8 = weight_to_per_block_float8_dynamic.apply(weight, torch.float8_e4m3fn, 128)

        orig_shape = input.shape
        num_tokens = input.numel() // input.shape[-1]
        input = input.view(num_tokens, input.shape[-1])
        active_op = self.fp8_group_gemm_op.oracle_op() if use_hf_oracle() else self.fp8_group_gemm_op
        out = active_op(input, weight_fp8, tokens_per_expert)
        out = out.view(*orig_shape[:-1], self.local_out_features)
        return out

    @property
    def is_padded(self) -> bool:
        return self.pad_shape is not None

    def pad_for_fsdp(self, padded_out_features: int) -> None:
        """Pad the weight to make it compatible with fsdp."""
        assert padded_out_features >= self.weight.shape[0], (
            f"Expected padded_out_features {padded_out_features} >= self.weight.shape[0] {self.weight.shape[0]}."
        )
        assert padded_out_features % 128 == 0, (
            f"padded_out_features {padded_out_features} must be divisible by 128 for tile-wise fp8."
        )
        assert self.in_features % 128 == 0, (
            f"self.in_features {self.in_features} must be divisible by 128 for tile-wise fp8."
        )
        if padded_out_features == self.weight.shape[0]:
            return

        ori_local_weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        local_shape = (
            padded_out_features // self._dim_shard_size(0),
            self.in_features // self._dim_shard_size(1),
        )
        weight = torch.empty(
            local_shape if isinstance(self.weight, DTensor) else (padded_out_features, self.in_features),
            dtype=self.weight.dtype,
            layout=self.weight.layout,
            device=self.weight.device,
        )
        weight = WeightWithDynamicTilewiseFloat8CastTensor(
            weight,
            torch.float8_e4m3fn,
            (self.num_routed_experts * self.out_features, self.in_features),
        )
        if isinstance(self.weight, DTensor):
            weight = DTensor.from_local(weight, self.weight.device_mesh, self._weight_placements(), run_check=False)
            local_weight = weight._local_tensor
            local_weight[: ori_local_weight.shape[0]].data.copy_(ori_local_weight.data)  # copy the original weight
            local_weight[ori_local_weight.shape[0] :].data.copy_(0.0)  # type: ignore  # zero pad the weight
        else:
            weight[: self.weight.shape[0]].data.copy_(self.weight.data)  # copy the original weight
            weight[self.weight.shape[0] :].data.copy_(0.0)  # type: ignore  # zero pad the weight
        self.register_parameter("weight", nn.Parameter(weight))
        self.pad_shape = (padded_out_features, self.in_features)

    def extra_repr(self) -> str:
        out = (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"num_routed_experts={self.num_routed_experts}"
        )
        if self.is_padded:
            out += f", padded_out_features={self.pad_shape[0]}"  # type: ignore
        return out
