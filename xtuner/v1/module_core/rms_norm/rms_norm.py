# Copyright (c) OpenMMLab. All rights reserved.
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict
from torch import nn
from torch.distributed.tensor import DTensor

from xtuner.v1.ops import RMSNormBackendName, RMSNormOp, resolve_rms_norm_op, use_hf_oracle
from xtuner.v1.ops.rms_norm import TorchRMSNormOp
from xtuner.v1.ops_core.base import OpBackendConfig, resolve_backend_choice


class RMSNormConfig(BaseModel):
    """Declarative configuration of :class:`RMSNorm`."""

    model_config = ConfigDict(extra="forbid")

    hidden_size: int | None = None
    eps: float = 1e-6
    type: Literal["default", "zero_centered"] = "default"
    op_backend: RMSNormBackendName = "auto"
    cast_before_affine: bool = False

    def build(
        self,
        *,
        hidden_size: int | None = None,
        op_cfg: OpBackendConfig | None = None,
        device: str | torch.device | None = None,
    ) -> "RMSNorm":
        resolved_hidden_size = hidden_size if hidden_size is not None else self.hidden_size
        if resolved_hidden_size is None:
            raise ValueError("RMSNormConfig.build requires hidden_size")
        resolved_backend: RMSNormBackendName = resolve_backend_choice(
            op_cfg,
            "rms_norm",
            module_local_choice=self.op_backend,
        )
        return RMSNorm(
            hidden_size=resolved_hidden_size,
            eps=self.eps,
            type=self.type,
            op_backend=resolved_backend,
            cast_before_affine=self.cast_before_affine,
            device=device,
        )


class RMSNorm(nn.Module):
    weight: torch.Tensor
    zero_centered: bool

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        type: Literal["default", "zero_centered"] = "default",
        op_backend: RMSNormBackendName | RMSNormOp = "auto",
        cast_before_affine: bool = False,
        *,
        op_cfg: OpBackendConfig | None = None,
        device: str | torch.device | None = None,
    ):
        """RMSNorm is equivalent to T5LayerNorm."""
        super().__init__()

        if type not in ("default", "zero_centered"):
            raise ValueError(f"Unsupported RMSNorm type: {type}")
        self.zero_centered = type == "zero_centered"
        self.cast_before_affine = cast_before_affine
        # Zero-centered RMSNorm (e.g. HF Qwen3NextRMSNorm) computes x * (1 + weight), so the
        # raw weight must start at 0 to make the effective scale start at 1.
        init_value = 0.0 if self.zero_centered else 1.0
        self.weight = nn.Parameter(torch.full((hidden_size,), init_value))
        self.variance_epsilon = eps
        self._type = type

        if cast_before_affine and self.zero_centered:
            raise ValueError("cast_before_affine=True is incompatible with zero_centered RMSNorm")
        resolved_backend: RMSNormBackendName | RMSNormOp = (
            resolve_backend_choice(op_cfg, "rms_norm", module_local_choice=op_backend)
            if isinstance(op_backend, str)
            else op_backend
        )
        # 构造期始终解析生产融合算子（忽略瞬时 XTUNER_HF_IMPL）；HF oracle 另存为 _oracle_op。
        self.rms_norm_op: RMSNormOp = resolve_rms_norm_op(
            "zero_centered" if type == "zero_centered" else resolved_backend,
            device=device,
            respect_hf_oracle=False,
        )
        self._oracle_op: RMSNormOp = (
            TorchRMSNormOp(cast_before_affine=True) if cast_before_affine else self.rms_norm_op.oracle_op()
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if isinstance(self.weight, DTensor):
            weight = self.weight.to_local()
        else:
            weight = self.weight

        # 热路径仅保留 XTUNER_HF_IMPL 实时布尔分支；设备与依赖可用性在构造期一次锁死。
        active_op: RMSNormOp = self._oracle_op if use_hf_oracle() else self.rms_norm_op
        return active_op(hidden_states, weight, self.variance_epsilon)

    def init_weights(self):
        init_value = 0.0 if self.zero_centered else 1.0
        self.weight.data.fill_(init_value)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, type={self._type}, eps={self.variance_epsilon}"
