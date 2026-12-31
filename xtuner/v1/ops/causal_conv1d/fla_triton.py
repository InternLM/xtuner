# modified from fla/modules/conv/causal_conv1d.py (fla-org/flash-linear-attention v0.4.2)
# to support torch.compile and preserve FP32 master parameter gradients.
"""Compile-friendly KDA/FLA causal short convolution (zero kernel math
rewrite)."""

from __future__ import annotations

from typing import Any, Literal

import torch

from xtuner.v1.ops.base import OptionalDep

from .protocol import CausalConv1dOp
from .torch import TORCH_CAUSAL_CONV1D, TorchCausalConv1dOp


_FLA_CONV_EXT = OptionalDep(
    "fla.modules.conv.triton.ops",
    install_hint="pip install -U fla-core",
)

LIBRARY_NAME = "xtuner_kda"


@torch.library.custom_op(
    f"{LIBRARY_NAME}::causal_conv1d_fwd",
    mutates_args=(),
    schema="(Tensor x, Tensor weight, Tensor? bias, str? activation, Tensor? cu_seqlens, "
    "Tensor? cu_seqlens_cpu) -> Tensor",
)
def causal_conv1d_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
) -> torch.Tensor:
    _fla = _FLA_CONV_EXT.require()
    y, _ = _fla.causal_conv1d_fwd(
        x=x,
        weight=weight.to(x.dtype),
        bias=None if bias is None else bias.to(x.dtype),
        residual=None,
        initial_state=None,
        output_final_state=False,
        activation=activation,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    return y


@causal_conv1d_fwd.register_fake
def _causal_conv1d_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op(
    f"{LIBRARY_NAME}::causal_conv1d_bwd",
    mutates_args=(),
    schema="(Tensor x, Tensor dy, Tensor weight, Tensor? bias, str? activation, Tensor? cu_seqlens, "
    "Tensor? cu_seqlens_cpu) "
    "-> (Tensor, Tensor, Tensor?)",
)
def causal_conv1d_bwd(
    x: torch.Tensor,
    dy: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    _fla = _FLA_CONV_EXT.require()
    dx, dw, db, _, _ = _fla.causal_conv1d_bwd(
        x=x,
        dy=dy,
        dht=None,
        weight=weight.to(x.dtype).to(weight.dtype),
        bias=None if bias is None else bias.to(x.dtype).to(bias.dtype),
        residual=None,
        initial_state=None,
        activation=activation,
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
    )
    return dx, dw, db


@causal_conv1d_bwd.register_fake
def _causal_conv1d_bwd_fake(
    x: torch.Tensor,
    dy: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: str | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    return (
        torch.empty_like(x),
        torch.empty_like(weight),
        None if bias is None else torch.empty_like(bias),
    )


class CausalConv1dFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        activation: str | None,
        cu_seqlens: torch.Tensor | None,
        cu_seqlens_cpu: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x.contiguous()
        weight = weight.contiguous()
        y = torch.ops.xtuner_kda.causal_conv1d_fwd(x, weight, bias, activation, cu_seqlens, cu_seqlens_cpu)
        ctx.save_for_backward(x, weight, bias, cu_seqlens, cu_seqlens_cpu)
        ctx.activation = activation
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, weight, bias, cu_seqlens, cu_seqlens_cpu = ctx.saved_tensors
        dx, dw, db = torch.ops.xtuner_kda.causal_conv1d_bwd(
            x, dy.contiguous(), weight, bias, ctx.activation, cu_seqlens, cu_seqlens_cpu
        )
        return dx, dw, db, None, None, None


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    cu_seqlens: torch.Tensor | None = None,
    *,
    cu_seqlens_cpu: torch.Tensor | None = None,
    backend: str = "triton",
    residual: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool | None = False,
    cp_context: Any | None = None,
) -> tuple[torch.Tensor, None]:
    """Causal depthwise short convolution, traceable by `torch.compile` (legacy
    KDA signature)."""
    if backend != "triton":
        raise NotImplementedError("xtuner's causal_conv1d supports only backend='triton'.")
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"Unsupported causal_conv1d activation: {activation!r}")
    for unsupported, value in (("residual", residual), ("initial_state", initial_state), ("cp_context", cp_context)):
        if value is not None:
            raise NotImplementedError(
                f"xtuner's compile-friendly causal_conv1d does not support {unsupported!r}; use "
                "fla.modules.conv.causal_conv1d directly."
            )
    if output_final_state is not None and output_final_state is not False:
        raise NotImplementedError(
            "xtuner's compile-friendly causal_conv1d does not support 'output_final_state'; use "
            "fla.modules.conv.causal_conv1d directly."
        )
    return CausalConv1dFunction.apply(x, weight, bias, activation, cu_seqlens, cu_seqlens_cpu), None


class FLACausalConv1dOp(CausalConv1dOp):
    """FLA Triton `CausalConv1dOp` wrapper supporting `k=7`, `activation` and
    SP `halo_prefix`."""

    name = "fla_triton"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "cuda" and _FLA_CONV_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise RuntimeError(f"FLACausalConv1dOp requires cuda, got {device}")
        _FLA_CONV_EXT.require()

    def oracle_op(self) -> TorchCausalConv1dOp:
        return TORCH_CAUSAL_CONV1D

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: Literal["silu", "swish"] | None = None,
        cu_seqlens_cpu: torch.Tensor | None = None,
        halo_prefix: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.require_available(x.device.type)
        cu_seqlens = cu_seqlens.to(device=x.device)
        if activation not in (None, "silu", "swish"):
            raise ValueError(f"Unsupported causal_conv1d activation: {activation!r}")
        if halo_prefix is not None:
            # 零内核改写拼接 SP halo：扩展首段文档长度并切掉前缀输出，autograd 自动回传 halo 梯度
            k = weight.shape[-1]
            pad_len = k - 1
            ext_x = torch.cat([halo_prefix.to(x.dtype), x], dim=1).contiguous()
            ext_cu = torch.cat([cu_seqlens[:1], cu_seqlens[1:] + pad_len]).to(cu_seqlens.dtype).contiguous()
            out, _ = causal_conv1d(ext_x, weight, bias, activation, ext_cu, cu_seqlens_cpu=None)
            return out[:, pad_len:, :].contiguous()
        out, _ = causal_conv1d(
            x.contiguous(),
            weight,
            bias,
            activation,
            cu_seqlens,
            cu_seqlens_cpu=cu_seqlens_cpu,
        )
        return out
