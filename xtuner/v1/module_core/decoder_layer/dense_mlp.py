from collections.abc import Callable
from functools import partial
from typing import cast

import torch
import torch.nn as nn
from pydantic import BaseModel, ConfigDict

from xtuner.v1.float8.config import Float8Config
from xtuner.v1.module_core.linear import build_linear
from xtuner.v1.ops import ActFnName, ActFnOp, resolve_act_op


class DenseMLPConfig(BaseModel):
    """Declarative configuration of :class:`DenseMLP` static hyperparameters."""

    model_config = ConfigDict(extra="forbid")

    hidden_size: int | None = None
    intermediate_size: int
    bias: bool = False
    is_gated: bool = True
    hidden_act: str = "silu"
    swiglu_limit: float | None = None

    def build(self, *, hidden_size: int | None = None, float8_cfg: Float8Config | None = None) -> "DenseMLP":
        resolved_hidden_size = hidden_size if hidden_size is not None else self.hidden_size
        if resolved_hidden_size is None:
            raise ValueError("DenseMLPConfig.build requires hidden_size")
        config = (
            self
            if self.hidden_size == resolved_hidden_size
            else self.model_copy(update={"hidden_size": resolved_hidden_size})
        )
        return DenseMLP(config, float8_cfg=float8_cfg)


class DenseMLP(nn.Module):
    gate_proj: nn.Module | None

    # 预留非门控 2-proj MLP（is_gated=False 时仅注册 up/down 投影与单输入激活）；默认 True 保持 gate/up/down + SwiGLU
    def __init__(self, config: DenseMLPConfig, *, float8_cfg: Float8Config | None = None) -> None:
        super().__init__()
        if config.hidden_size is None:
            raise ValueError("DenseMLP requires config.hidden_size")
        hidden_size = config.hidden_size
        intermediate_size = config.intermediate_size
        bias = config.bias
        is_gated = config.is_gated
        hidden_act = config.hidden_act
        swiglu_limit = config.swiglu_limit
        self.is_gated = is_gated
        self.act_op: ActFnOp
        self.act_fn: Callable[..., torch.Tensor]
        if is_gated:
            self.gate_proj = build_linear(hidden_size, intermediate_size, bias=bias, float8_cfg=float8_cfg)
            self.up_proj = build_linear(hidden_size, intermediate_size, bias=bias, float8_cfg=float8_cfg)
            if swiglu_limit is not None and hidden_act == "silu":
                self.act_op = resolve_act_op("clamped_swiglu", limit=swiglu_limit)
                self.act_fn = self.act_op.call_split
            elif swiglu_limit is not None:
                self.act_op = resolve_act_op(cast(ActFnName, hidden_act))
                self.act_fn = partial(_apply_gated_act_limited, self.act_op, swiglu_limit)
            else:
                self.act_op = resolve_act_op(cast(ActFnName, hidden_act))
                self.act_fn = partial(_apply_gated_act, self.act_op)
        else:
            self.gate_proj = None
            self.up_proj = build_linear(hidden_size, intermediate_size, bias=bias, float8_cfg=float8_cfg)
            self.act_op = resolve_act_op(cast(ActFnName, hidden_act))
            self.act_fn = partial(_apply_unary_act, self.act_op)
        self.down_proj = build_linear(intermediate_size, hidden_size, bias=bias, float8_cfg=float8_cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_gated:
            assert self.gate_proj is not None
            return self.down_proj(self.act_fn(self.gate_proj(x), self.up_proj(x)))
        return self.down_proj(self.act_fn(self.up_proj(x)))


def _apply_gated_act(act_op: ActFnOp, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if act_op.is_gated:
        return act_op.call_split(gate, up)
    return act_op(gate) * up


def _apply_gated_act_limited(act_op: ActFnOp, limit: float, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return act_op(gate.clamp(max=limit)) * up.clamp(min=-limit, max=limit)


def _apply_unary_act(act_op: ActFnOp, x: torch.Tensor) -> torch.Tensor:
    return act_op(x)
