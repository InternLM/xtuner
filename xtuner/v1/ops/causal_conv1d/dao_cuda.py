# Copyright (c) 2024, Tri Dao.
# Thin OptionalDep + custom_op wrapper around causal_conv1d_cuda (zero kernel math rewrite).
from __future__ import annotations

from typing import Literal

import torch

from xtuner.v1.ops_core.base import OptionalDep

from .protocol import CausalConv1dOp
from .torch import TORCH_CAUSAL_CONV1D, TorchCausalConv1dOp


_DAO_CONV_EXT = OptionalDep(
    "causal_conv1d_cuda",
    install_hint="pip install causal-conv1d",
)
LIBRARY_NAME = "xtuner"


class DaoCausalConv1dOp(CausalConv1dOp):
    """Tri Dao `causal_conv1d_cuda` wrapper (`kernel_size <= 4`, `seq_idx`, SP `halo_prefix`)."""

    name = "dao_cuda"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "cuda" and _DAO_CONV_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise RuntimeError(f"DaoCausalConv1dOp requires cuda, got {device}")
        _DAO_CONV_EXT.require()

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
        _ = cu_seqlens_cpu
        self.require_available(x.device.type)
        cu_seqlens = cu_seqlens.to(device=x.device)
        kernel_size = weight.shape[-1]
        if not (2 <= kernel_size <= 4):
            raise ValueError(f"DaoCausalConv1dOp only supports 2 <= kernel_size <= 4, got {kernel_size}")
        if activation not in (None, "silu", "swish"):
            raise ValueError(f"Unsupported causal_conv1d activation: {activation!r}")

        run_x = x
        run_cu = cu_seqlens
        if halo_prefix is not None:
            # 将前缀拼入 x 并把首段文档结束位置右移 pad_len，doc 1+ 不会读到 halo_prefix
            pad_len = kernel_size - 1
            run_x = torch.cat([halo_prefix.to(x.dtype), x], dim=1)
            run_cu = torch.cat([cu_seqlens[:1], cu_seqlens[1:] + pad_len]).to(cu_seqlens.dtype)
        run_x = run_x.contiguous()
        seq_idx = _seq_idx_from_cu(run_x.size(1), run_cu)
        out = causal_conv1d_fn(x=run_x, weight=weight, bias=bias, seq_idx=seq_idx, activation=activation)
        if halo_prefix is not None:
            return out[:, kernel_size - 1 :, :].contiguous()
        return out


class CausalConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        weight,
        bias=None,
        seq_idx=None,
        initial_states=None,
        return_final_states=False,
        final_states_out=None,
        activation=None,
    ):
        if activation not in [None, "silu", "swish"]:
            raise NotImplementedError("activation must be None, silu, or swish")
        if x.stride(2) != 1 and x.stride(1) != 1:
            x = x.contiguous()
        bias = bias.contiguous() if bias is not None else None
        if seq_idx is not None:
            assert initial_states is None, "initial_states must be None if seq_idx is not None"
            assert not return_final_states, "If seq_idx is not None, we don't return final_states_out"
        seq_idx = seq_idx.contiguous() if seq_idx is not None else None
        if initial_states is not None and (initial_states.stride(2) != 1 and initial_states.stride(1) != 1):
            initial_states = initial_states.contiguous()
        if return_final_states:
            assert x.stride(1) == 1, "Only channel-last layout support returning final_states_out"
            if final_states_out is not None:
                assert final_states_out.stride(2) == 1 or final_states_out.stride(1) == 1
            else:
                batch, dim, seqlen = x.shape
                width = weight.shape[1]
                final_states_out = torch.empty(batch, width - 1, dim, device=x.device, dtype=x.dtype).transpose(1, 2)
        else:
            final_states_out = None
        ctx.activation = activation in ["silu", "swish"]
        out = causal_conv1d_fwd_function(x, weight, bias, seq_idx, initial_states, final_states_out, ctx.activation)
        ctx.save_for_backward(x, weight, bias, seq_idx, initial_states)
        ctx.return_final_states = return_final_states
        ctx.return_dinitial_states = initial_states is not None and initial_states.requires_grad
        return out if not return_final_states else (out, final_states_out)

    @staticmethod
    def backward(ctx, dout, *args):
        x, weight, bias, seq_idx, initial_states = ctx.saved_tensors
        dfinal_states = args[0] if ctx.return_final_states else None
        if dout.stride(2) != 1 and dout.stride(1) != 1:
            dout = dout.contiguous()
        dx, dweight, dbias, dinitial_states = causal_conv1d_bwd_function(
            x,
            weight,
            bias,
            dout,
            seq_idx,
            initial_states,
            dfinal_states,
            None,
            ctx.return_dinitial_states,
            ctx.activation,
        )
        return (
            dx,
            dweight,
            dbias if bias is not None else None,
            None,
            dinitial_states if initial_states is not None else None,
            None,
            None,
            None,
        )


def causal_conv1d_fn(
    x,
    weight,
    bias=None,
    seq_idx=None,
    initial_states=None,
    return_final_states=False,
    final_states_out=None,
    activation=None,
):
    return CausalConv1dFn.apply(
        x,
        weight,
        bias,
        seq_idx,
        initial_states,
        return_final_states,
        final_states_out,
        activation,
    )


def causal_conv1d_fwd_function(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    final_states_out: torch.Tensor | None,
    silu_activation: bool,
) -> torch.Tensor:
    out = torch.empty_like(x)
    _causal_conv1d_fwd_cpp(
        x=x,
        weight=weight,
        bias=bias,
        seq_idx=seq_idx,
        initial_states=initial_states,
        out=out,
        final_states_out=final_states_out,
        silu_activation=silu_activation,
    )
    return out


def causal_conv1d_bwd_function(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dout: torch.Tensor,
    seq_idx: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dfinal_states: torch.Tensor | None,
    dx: torch.Tensor | None,
    return_dinitial_states: bool,
    silu_activation: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    if seq_idx is None:
        batch_size, dim = x.size()[:2]
    else:
        batch_size, _, dim = x.size()[:3]
    width = weight.size(-1)

    if dx is None:
        dx = torch.empty_like(x)
    dweight = torch.zeros_like(weight, dtype=torch.float32)
    dbias = None
    if bias is not None:
        dbias = torch.zeros_like(bias, dtype=torch.float32)
    dinitial_states = None
    if return_dinitial_states:
        dinitial_states = torch.empty(batch_size, width - 1, dim, device=x.device, dtype=x.dtype).transpose(1, 2)

    _causal_conv1d_bwd_cpp(
        x=x,
        weight=weight,
        bias=bias,
        dout=dout,
        seq_idx=seq_idx,
        initial_states=initial_states,
        dfinal_states=dfinal_states,
        dx=dx,
        dweight=dweight,
        dbias=dbias,
        dinitial_states=dinitial_states,
        silu_activation=silu_activation,
    )

    dweight = dweight.type_as(weight)
    if dbias is not None:
        assert bias is not None
        dbias = dbias.type_as(bias)
    return dx, dweight, dbias, dinitial_states


def _seq_idx_from_cu(seq_len: int, cu_seqlens: torch.Tensor) -> torch.Tensor:
    pos = torch.arange(seq_len, device=cu_seqlens.device, dtype=cu_seqlens.dtype)
    return (torch.searchsorted(cu_seqlens, pos, right=True) - 1).unsqueeze(0).to(torch.int32)


@torch.library.custom_op(f"{LIBRARY_NAME}::_causal_conv1d_fwd_cpp", mutates_args={"out", "final_states_out"})
def _causal_conv1d_fwd_cpp(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    seq_idx: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    out: torch.Tensor,
    final_states_out: torch.Tensor | None,
    silu_activation: bool,
) -> None:
    causal_conv1d_cuda = _DAO_CONV_EXT.require()
    if seq_idx is not None:
        x = x.transpose(1, 2)
        out = out.transpose(1, 2)
    causal_conv1d_cuda.causal_conv1d_fwd(
        x,
        weight,
        bias,
        seq_idx,
        initial_states,
        out,
        final_states_out,
        silu_activation,
    )


@torch.library.custom_op(
    f"{LIBRARY_NAME}::_causal_conv1d_bwd_cpp",
    mutates_args={
        "dfinal_states",
        "dx",
        "dweight",
        "dbias",
        "dinitial_states",
    },
)
def _causal_conv1d_bwd_cpp(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    dout: torch.Tensor,
    seq_idx: torch.Tensor | None,
    initial_states: torch.Tensor | None,
    dfinal_states: torch.Tensor | None,
    dx: torch.Tensor,
    dweight: torch.Tensor,
    dbias: torch.Tensor | None,
    dinitial_states: torch.Tensor | None,
    silu_activation: bool,
) -> None:
    causal_conv1d_cuda = _DAO_CONV_EXT.require()
    if seq_idx is not None:
        x = x.transpose(1, 2)
        dout = dout.transpose(1, 2)
        dx = dx.transpose(1, 2)
    causal_conv1d_cuda.causal_conv1d_bwd(
        x,
        weight,
        bias,
        dout,
        seq_idx,
        initial_states,
        dfinal_states,
        dx,
        dweight,
        dbias,
        dinitial_states,
        silu_activation,
    )
