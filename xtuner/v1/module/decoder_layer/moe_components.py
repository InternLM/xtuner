from collections.abc import Callable
from functools import partial
from typing import Literal, cast

import torch
import torch.nn as nn
from torch.autograd.function import Function
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from xtuner.v1.float8 import Float8Config
from xtuner.v1.module.decoder_layer.contract import Router, RouterConfig, RouterResults
from xtuner.v1.module.grouped_linear.moe_block import MoEActFn, MoEActFnConfig, MoEBlock
from xtuner.v1.module.linear import build_linear
from xtuner.v1.ops import ActFnName, ActFnOp, resolve_act_op
from xtuner.v1.ops.fp32_linear import fp32_linear


__all__ = [
    "MoEBlock",
    "MoEActFn",
    "MoEActFnConfig",
    "MoEMLP",
    "MoEGate",
    "backward_sync",
]


class MoEMLP(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        n_shared_experts: int,
        moe_intermediate_size: int,
        hidden_act: str,
        mlp_bias: bool = False,
        swiglu_limit: float | None = None,
        act_in_fp32: bool = False,
        float8_cfg: Float8Config | None = None,
    ):
        super().__init__()
        if act_in_fp32 and swiglu_limit is None:
            raise ValueError("act_in_fp32 needs a swiglu_limit: without one there is nothing to compute in float32")
        self.hidden_size = hidden_size
        self.intermediate_size = moe_intermediate_size * n_shared_experts
        self.gate_proj = build_linear(self.hidden_size, self.intermediate_size, bias=mlp_bias, float8_cfg=float8_cfg)
        self.up_proj = build_linear(self.hidden_size, self.intermediate_size, bias=mlp_bias, float8_cfg=float8_cfg)
        self.down_proj = build_linear(self.intermediate_size, self.hidden_size, bias=mlp_bias, float8_cfg=float8_cfg)
        self.act_op: MoEActFn
        self.act_fn: Callable[..., torch.Tensor]
        if swiglu_limit is not None and hidden_act == "silu":
            act_type: Literal["clamped_swiglu_fp32", "clamped_swiglu"] = (
                "clamped_swiglu_fp32" if act_in_fp32 else "clamped_swiglu"
            )
            self.act_op = resolve_act_op(act_type, limit=swiglu_limit, respect_hf_oracle=False)
            self.act_fn = self.act_op.call_split
        elif swiglu_limit is not None:
            self.act_op = resolve_act_op(cast(ActFnName, hidden_act), respect_hf_oracle=False)
            self.act_fn = partial(_gate_times_up_limited, self.act_op, swiglu_limit, act_in_fp32)
        else:
            self.act_op = resolve_act_op(cast(ActFnName, hidden_act), respect_hf_oracle=False)
            if self.act_op.is_gated:
                self.act_fn = self.act_op.call_split
            else:
                self.act_fn = partial(_gate_times_up, self.act_op)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x), self.up_proj(x)))


class MoEGate(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int,
        n_routed_experts: int,
        num_experts_per_tok: int,
        router_config: RouterConfig | None = None,
        gate_bias: bool = False,
        router_compute_dtype: Literal["float32", "native"] = "float32",
        router_projection_block_size: int = 0,
    ):
        super().__init__()
        self.n_routed_experts = n_routed_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.router_compute_dtype = router_compute_dtype
        self.router_projection_block_size = router_projection_block_size
        if router_projection_block_size and router_compute_dtype != "float32":
            raise ValueError("Fixed router projections require router_compute_dtype='float32'")

        self.gating_dim = hidden_size
        self.weight = nn.Parameter(torch.empty((self.n_routed_experts, self.gating_dim)))

        self.router: Router = (
            router_config.build(
                n_routed_experts=self.n_routed_experts,
                num_experts_per_tok=num_experts_per_tok,
            )
            if router_config is not None
            else _SoftmaxTopKRouter(self.n_routed_experts, num_experts_per_tok)
        )

        self.gate_bias = gate_bias
        if self.gate_bias:
            self.bias = nn.Parameter(torch.zeros(self.n_routed_experts))

    def forward(
        self,
        hidden_states: torch.Tensor,
        rollout_routed_experts: torch.Tensor | None = None,
        *,
        projection_block_size: int | None = None,
    ) -> RouterResults:
        _, _, h = hidden_states.shape
        ### compute gating score
        hidden_states = hidden_states.view(-1, h)

        if isinstance(self.weight, DTensor):
            weight = self.weight.to_local()
        else:
            weight = self.weight

        bias = None
        if self.gate_bias:
            bias = self.bias.to_local() if isinstance(self.bias, DTensor) else self.bias

        if self.router_compute_dtype == "native":
            logits = F.linear(hidden_states, weight, bias)
        else:
            bias = bias.float() if bias is not None else None
            block_size = self.router_projection_block_size if projection_block_size is None else projection_block_size
            logits = fp32_linear(hidden_states, weight, bias, block_size=block_size)
        return self.router(logits, rollout_routed_experts)


class _BackwardSync(Function):
    @staticmethod
    def forward(
        ctx,
        input_tensor: torch.Tensor,
        previous_backward_event: torch.cuda.Event | None = None,
        finished_backward_event: torch.cuda.Event | None = None,
        name=None,
    ) -> torch.Tensor:
        ctx.previous_backward_event = previous_backward_event
        ctx.finished_backward_event = finished_backward_event
        ctx.name = name
        return input_tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        current_stream = torch.cuda.current_stream()

        if ctx.previous_backward_event is not None:
            current_stream.wait_event(ctx.previous_backward_event)
        if ctx.finished_backward_event is not None:
            current_stream.record_event(ctx.finished_backward_event)

        return grad_output, None, None, None


backward_sync = _BackwardSync.apply


def _prepare_rollout_routed_experts_for_router(
    rollout_routed_experts: torch.Tensor,
    hidden_states: torch.Tensor,
    *,
    offload_rollout_routed_experts: bool,
) -> torch.Tensor:
    """Move one layer's routed-expert IDs to the router index dtype."""
    if offload_rollout_routed_experts and rollout_routed_experts.device != hidden_states.device:
        rollout_routed_experts = rollout_routed_experts.contiguous()
    return rollout_routed_experts.to(device=hidden_states.device, dtype=torch.long)


def _gate_times_up(act_op: ActFnOp, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return act_op(gate) * up


def _gate_times_up_limited(
    act_op: ActFnOp, limit: float, act_in_fp32: bool, gate: torch.Tensor, up: torch.Tensor
) -> torch.Tensor:
    if act_in_fp32:
        return (act_op(gate.float().clamp(max=limit)) * up.float().clamp(min=-limit, max=limit)).to(gate.dtype)
    return act_op(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


class _SoftmaxTopKRouter(Router):
    """Default softmax top-k router when ``MoEFFNConfig.router_config`` is
    omitted."""

    def __init__(self, n_routed_experts: int, num_experts_per_tok: int) -> None:
        super().__init__()
        self.n_routed_experts = n_routed_experts
        self.top_k = num_experts_per_tok

    def forward(self, logits: torch.Tensor, rollout_routed_experts: torch.Tensor | None = None) -> RouterResults:
        routing_weights = F.softmax(logits, dim=1, dtype=torch.float)
        if rollout_routed_experts is not None:
            topk_ids = rollout_routed_experts
            topk_weights = routing_weights.gather(dim=1, index=topk_ids)
        else:
            topk_weights, topk_ids = torch.topk(routing_weights, self.top_k, dim=-1)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        # CPU torch.histc 不支持 int64；转 float 计数后转回原 dtype，与 CUDA 一致保留 -1 哨兵过滤
        tokens_per_expert = torch.histc(
            topk_ids.float() if topk_ids.device.type == "cpu" else topk_ids,
            bins=self.n_routed_experts,
            min=0,
            max=self.n_routed_experts,
        ).to(topk_ids.dtype)
        return {
            "logits": logits,
            "router_weights": routing_weights,
            "topk_weights": topk_weights,
            "topk_ids": topk_ids,
            "tokens_per_expert": tokens_per_expert,
        }
