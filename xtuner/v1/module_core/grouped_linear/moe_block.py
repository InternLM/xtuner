from typing import Callable, Literal

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict, model_validator
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.float8 import Float8Config
from xtuner.v1.module_core.grouped_linear.moe_group_linear import build_grouped_linear
from xtuner.v1.ops import ActFnOp, Float8GroupGemmOp, GroupGemmOp, resolve_act_op, use_hf_oracle
from xtuner.v1.ops_core.base import GroupGemmBackendName, OpBackendConfig, resolve_backend_choice


MoEActFn = ActFnOp


class MoEActFnConfig(BaseModel):
    """Activation of the routed experts, applied to the fused gate-up output.

    Args:
        act_type: Formula; ``clamped_swiglu_fp32`` computes the clamped SwiGLU in float32 and rounds
            once. It alone takes the routing weight of every row into the activation.
        clip_alpha: Slope of GPT-OSS's clipped SwiGLU.
        clip_limit: The clamp bound of every clipped or clamped variant.
    """

    model_config = ConfigDict(extra="forbid")
    act_type: Literal["clipped_swiglu", "clamped_swiglu", "clamped_swiglu_fp32", "swiglu"] = "swiglu"

    clip_alpha: float | None = None
    clip_limit: float | None = None

    @property
    def takes_router_weights(self) -> bool:
        """Whether the activation multiplies the per-row routing weight in float32."""
        return self.act_type == "clamped_swiglu_fp32"

    @model_validator(mode="after")
    def _check_clip_limit(self) -> "MoEActFnConfig":
        # Without it the activation reaches `clamp(max=None)`, whose RuntimeError says nothing
        # about the misconfiguration; fail where the mistake was made.
        if self.act_type in ("clipped_swiglu", "clamped_swiglu", "clamped_swiglu_fp32") and self.clip_limit is None:
            raise ValueError(f"act_type={self.act_type!r} requires clip_limit")
        return self

    def build(self, *, device: str | torch.device | None = "auto") -> MoEActFn:
        if self.act_type == "clipped_swiglu":
            return resolve_act_op(
                "clipped_swiglu", alpha=self.clip_alpha, limit=self.clip_limit, device=device, respect_hf_oracle=False
            )
        if self.act_type in ("clamped_swiglu", "clamped_swiglu_fp32"):
            return resolve_act_op(self.act_type, limit=self.clip_limit, device=device, respect_hf_oracle=False)
        return resolve_act_op(self.act_type, device=device, respect_hf_oracle=False)


class MoEBlock(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        moe_intermediate_size: int,
        n_routed_experts: int,
        moe_bias: bool = False,
        ep_mesh: DeviceMesh | None = None,
        expert_tp_mesh: DeviceMesh | None = None,
        float8_cfg: Float8Config | None = None,
        moe_act_fn_cfg: MoEActFnConfig | None = None,
        ep_tp_mesh: DeviceMesh | None = None,
        is_gated: bool = True,
        act_fn: Callable[..., torch.Tensor] | None = None,
        act_takes_router_weights: bool | None = None,
        op_cfg: OpBackendConfig | None = None,
        group_gemm_backend: GroupGemmBackendName | GroupGemmOp | Float8GroupGemmOp | None = None,
        device: str | torch.device | None = "auto",
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = moe_intermediate_size
        self.num_routed_experts = n_routed_experts
        self.ep_mesh = ep_mesh
        # 预留非门控 2-proj MoE（False 时切单投影 fused_w1）与开放激活协议；默认 True + moe_act_fn_cfg SwiGLU
        self.is_gated = is_gated
        self.act_fn: Callable[..., torch.Tensor] | None = act_fn
        act_cfg = moe_act_fn_cfg or MoEActFnConfig()
        resolved_group_gemm: GroupGemmBackendName | GroupGemmOp | Float8GroupGemmOp = (
            resolve_backend_choice(op_cfg, "group_gemm", module_local_choice=group_gemm_backend)
            if group_gemm_backend is None or isinstance(group_gemm_backend, str)
            else group_gemm_backend
        )
        self.fused_w1w3 = (
            build_grouped_linear(
                self.hidden_size,
                2 * self.intermediate_size,
                self.num_routed_experts,
                moe_bias=moe_bias,
                ep_mesh=self.ep_mesh,
                expert_tp_mesh=expert_tp_mesh,
                parallel_style="column",
                float8_cfg=float8_cfg,
                ep_tp_mesh=ep_tp_mesh,
                num_fused_projections=2,
                group_gemm_backend=resolved_group_gemm,
                device=device,
            )
            if is_gated
            else None
        )
        self.fused_w1 = (
            build_grouped_linear(
                self.hidden_size,
                self.intermediate_size,
                self.num_routed_experts,
                moe_bias=moe_bias,
                ep_mesh=self.ep_mesh,
                expert_tp_mesh=expert_tp_mesh,
                parallel_style="column",
                float8_cfg=float8_cfg,
                ep_tp_mesh=ep_tp_mesh,
                num_fused_projections=1,
                group_gemm_backend=resolved_group_gemm,
                device=device,
            )
            if not is_gated
            else None
        )
        self.fused_w2 = build_grouped_linear(
            self.intermediate_size,
            self.hidden_size,
            self.num_routed_experts,
            moe_bias=moe_bias,
            ep_mesh=self.ep_mesh,
            expert_tp_mesh=expert_tp_mesh,
            parallel_style="row",
            float8_cfg=float8_cfg,
            ep_tp_mesh=ep_tp_mesh,
            group_gemm_backend=resolved_group_gemm,
            device=device,
        )
        self.moe_act: MoEActFn = act_cfg.build(device=device)
        self.non_gated_act: MoEActFn | None = resolve_act_op("relu2", device=device) if not is_gated else None
        self.act_takes_router_weights = (
            act_cfg.takes_router_weights if act_takes_router_weights is None else act_takes_router_weights
        )

    def forward(
        self,
        x: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        decoding: bool = False,
        *,
        permuted_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.is_gated:
            assert self.fused_w1w3 is not None
            gate_up_out = self.fused_w1w3(x, tokens_per_expert, decoding)
        else:
            assert self.fused_w1 is not None
            gate_up_out = self.fused_w1(x, tokens_per_expert, decoding)
        weights_in_act = permuted_weights is not None and self.act_takes_router_weights
        oracle = use_hf_oracle()
        if self.act_fn is not None:
            out = (
                self.act_fn(gate_up_out, router_weights=permuted_weights)
                if weights_in_act
                else self.act_fn(gate_up_out)
            )
        elif self.is_gated:
            moe_act = self.moe_act.oracle_op() if oracle else self.moe_act
            # 激活内 FP32 乘入路由权重并只舍入一次（clamped_swiglu_fp32），combine 仅做 FP32 归约
            out = (
                moe_act(gate_up_out, split_dim=-1, router_weights=permuted_weights)
                if weights_in_act
                else moe_act(gate_up_out, split_dim=-1)
            )
        else:
            assert self.non_gated_act is not None
            non_gated_act = self.non_gated_act.oracle_op() if oracle else self.non_gated_act
            out = non_gated_act(gate_up_out)
        if permuted_weights is not None and not weights_in_act:
            # 路由权重在激活上乘入（仅逐元素乘，fullgraph=True 安全）；combine 处不再重复乘 probs
            out = out * permuted_weights.unsqueeze(-1).to(out.dtype)
        res = self.fused_w2(out, tokens_per_expert, decoding)
        return res
