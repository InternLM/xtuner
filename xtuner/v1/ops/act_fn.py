from functools import partial
from typing import Callable

import torch
from torch.nn import functional as F

from .chunking import resolve_chunk_size


def native_swiglu(fused_x: torch.Tensor, split_dim=-1) -> torch.Tensor:
    x1, x2 = torch.chunk(fused_x, 2, dim=split_dim)
    return F.silu(x1) * x2


def npu_swiglu(fused_x: torch.Tensor, split_dim: int = -1) -> torch.Tensor:
    import torch_npu

    return torch_npu.npu_swiglu(fused_x, dim=split_dim)


def native_clipped_swiglu(fused_x: torch.Tensor, split_dim=-1, alpha=1.702, limit=7) -> torch.Tensor:
    gate, up = torch.chunk(fused_x, 2, dim=split_dim)
    gate = gate.clamp(min=None, max=limit)
    up = up.clamp(min=-limit, max=limit)
    glu = gate * torch.sigmoid(gate * alpha)
    gated_output = (up + 1) * glu
    return gated_output


def native_clamped_swiglu(fused_x: torch.Tensor, split_dim=-1, limit=10.0) -> torch.Tensor:
    """GLM-5.3-Flash's clamped SwiGLU: ``silu(clamp_max(gate, limit)) *
    clamp(up, -limit, limit)``.

    Distinct from :func:`native_clipped_swiglu` (GPT-OSS's ``(up+1) * gate * sigmoid(alpha*gate)``)
    -- same activation family, different formula, so this is a separate function rather than a
    parameterization of the existing one.
    """
    gate, up = torch.chunk(fused_x, 2, dim=split_dim)
    gate = gate.clamp(max=limit)
    up = up.clamp(min=-limit, max=limit)
    return F.silu(gate) * up


# Rows per chunk for the float32 clamped SwiGLU. The eager product materializes gate, up and the
# activation as full `[rows, intermediate]` float32 tensors; on the routed experts at 512K / SP16 /
# EP8 those blocks pin several GiB per layer. Running one chunk at a time keeps the float32
# arithmetic identical to the whole-tensor expression and leaves only the chunk-sized temporaries
# alive (the backward pass recomputes one chunk from the saved low-precision inputs).
CLAMPED_SWIGLU_FP32_CHUNK_ROWS = 8192
# Environment override for CLAMPED_SWIGLU_FP32_CHUNK_ROWS; 0/none disables chunking.
CLAMPED_SWIGLU_FP32_CHUNK_ROWS_ENV = "XTUNER_FP32_SWIGLU_CHUNK_ROWS"


def _clamped_swiglu_fp32_core(
    fused_x: torch.Tensor,
    split_dim: int,
    limit: float,
    router_weights: torch.Tensor | None,
) -> torch.Tensor:
    gate, up = torch.chunk(fused_x, 2, dim=split_dim)
    gate = gate.float().clamp(max=limit)
    up = up.float().clamp(min=-limit, max=limit)
    activated = F.silu(gate) * up
    if router_weights is not None:
        activated = activated * router_weights.to(torch.float32).unsqueeze(-1)
    return activated.to(fused_x.dtype)


def _separate_clamped_swiglu_fp32_core(
    gate: torch.Tensor, up: torch.Tensor, limit: float, act_fn: Callable[[torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    return (act_fn(gate.float().clamp(max=limit)) * up.float().clamp(min=-limit, max=limit)).to(gate.dtype)


class _ClampedSwiGLUFP32Chunked(torch.autograd.Function):
    """Chunked float32 clamped SwiGLU for a fused gate-up tensor and an
    optional routing weight.

    Forward saves only the low-precision inputs; backward recomputes each chunk in float32 and asks autograd for its
    gradients, so the result and the gradients match the eager expression bit for bit.
    """

    @staticmethod
    def forward(
        ctx,
        fused_x: torch.Tensor,
        limit: float,
        router_weights: torch.Tensor | None,
        chunk_rows: int,
    ) -> torch.Tensor:
        rows = fused_x.shape[0]
        outputs = [
            _clamped_swiglu_fp32_core(
                fused_x[start : start + chunk_rows],
                -1,
                limit,
                router_weights[start : start + chunk_rows] if router_weights is not None else None,
            )
            for start in range(0, rows, chunk_rows)
        ]
        ctx.limit = limit
        ctx.chunk_rows = chunk_rows
        ctx.has_router_weights = router_weights is not None
        if router_weights is not None:
            ctx.save_for_backward(fused_x, router_weights)
        else:
            ctx.save_for_backward(fused_x)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, torch.Tensor | None, None]:
        router_weights: torch.Tensor | None
        if ctx.has_router_weights:
            fused_x, router_weights = ctx.saved_tensors
        else:
            (fused_x,) = ctx.saved_tensors
            router_weights = None
        rows = fused_x.shape[0]
        grad_x_chunks: list[torch.Tensor] = []
        grad_w_chunks: list[torch.Tensor] = []
        with torch.enable_grad():
            for start in range(0, rows, ctx.chunk_rows):
                end = min(start + ctx.chunk_rows, rows)
                x_chunk = fused_x[start:end].detach().requires_grad_(True)
                if router_weights is not None:
                    w_chunk = router_weights[start:end].detach().requires_grad_(True)
                    out_chunk = _clamped_swiglu_fp32_core(x_chunk, -1, ctx.limit, w_chunk)
                    grad_x, grad_w = torch.autograd.grad(out_chunk, (x_chunk, w_chunk), grad_output[start:end])
                    grad_w_chunks.append(grad_w)
                else:
                    out_chunk = _clamped_swiglu_fp32_core(x_chunk, -1, ctx.limit, None)
                    (grad_x,) = torch.autograd.grad(out_chunk, (x_chunk,), grad_output[start:end])
                grad_x_chunks.append(grad_x)
        grad_x = torch.cat(grad_x_chunks, dim=0)
        grad_weights = torch.cat(grad_w_chunks, dim=0) if router_weights is not None else None
        return grad_x, None, grad_weights, None


class _SeparateClampedSwiGLUFP32Chunked(torch.autograd.Function):
    """Chunked float32 clamped SwiGLU for separate gate and up projections."""

    @staticmethod
    def forward(
        ctx,
        gate: torch.Tensor,
        up: torch.Tensor,
        limit: float,
        act_fn: Callable[[torch.Tensor], torch.Tensor],
        chunk_rows: int,
    ) -> torch.Tensor:
        rows = gate.shape[0]
        outputs = [
            _separate_clamped_swiglu_fp32_core(
                gate[start : start + chunk_rows],
                up[start : start + chunk_rows],
                limit,
                act_fn,
            )
            for start in range(0, rows, chunk_rows)
        ]
        ctx.limit = limit
        ctx.act_fn = act_fn
        ctx.chunk_rows = chunk_rows
        ctx.save_for_backward(gate, up)
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        gate, up = ctx.saved_tensors
        rows = gate.shape[0]
        grad_gate_chunks: list[torch.Tensor] = []
        grad_up_chunks: list[torch.Tensor] = []
        with torch.enable_grad():
            for start in range(0, rows, ctx.chunk_rows):
                end = min(start + ctx.chunk_rows, rows)
                gate_chunk = gate[start:end].detach().requires_grad_(True)
                up_chunk = up[start:end].detach().requires_grad_(True)
                out_chunk = _separate_clamped_swiglu_fp32_core(gate_chunk, up_chunk, ctx.limit, ctx.act_fn)
                grad_gate, grad_up = torch.autograd.grad(out_chunk, (gate_chunk, up_chunk), grad_output[start:end])
                grad_gate_chunks.append(grad_gate)
                grad_up_chunks.append(grad_up)
        return torch.cat(grad_gate_chunks, dim=0), torch.cat(grad_up_chunks, dim=0), None, None, None


def native_clamped_swiglu_fp32(
    fused_x: torch.Tensor,
    split_dim: int = -1,
    limit: float = 10.0,
    router_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """The clamped SwiGLU computed in float32 and rounded once, as
    DeepSeek-V4's reference ``Expert.forward``.

    Same formula as :func:`native_clamped_swiglu`. That one clamps, activates and multiplies in the
    activation's dtype, so in bfloat16 ``silu`` and the product each round to eight mantissa bits;
    the reference upcasts ``gate`` and ``up`` first and rounds only the result. Large two-dimensional
    inputs are processed in :data:`CLAMPED_SWIGLU_FP32_CHUNK_ROWS`-row chunks (override with
    ``XTUNER_FP32_SWIGLU_CHUNK_ROWS``; ``0``/``none`` disables chunking) with the same float32
    arithmetic, which bounds the float32 temporaries; torch.compiled callers keep the whole-tensor
    expression so the graph stays fullgraph-compatible.

    Args:
        fused_x (torch.Tensor): ``[..., 2 * intermediate]``, the gate before the up along ``split_dim``.
        split_dim (int): Dimension along which the gate and the up projections are concatenated.
        limit (float): The gate is clamped at ``limit`` from above, the up to ``[-limit, limit]``.
        router_weights (torch.Tensor | None): The routing weight of every row, ``[rows]``. Given, it
            is multiplied into the activation in float32, before the down projection, as the
            reference does.

    Returns:
        torch.Tensor: The activated intermediate, in the dtype of ``fused_x``.
    """
    if (
        not torch.compiler.is_compiling()
        and fused_x.ndim == 2
        and split_dim in (-1, 1)
        and (router_weights is None or router_weights.shape == (fused_x.shape[0],))
    ):
        chunk_rows = resolve_chunk_size(CLAMPED_SWIGLU_FP32_CHUNK_ROWS_ENV, CLAMPED_SWIGLU_FP32_CHUNK_ROWS)
        if chunk_rows is not None and fused_x.shape[0] > chunk_rows:
            return _ClampedSwiGLUFP32Chunked.apply(fused_x, limit, router_weights, chunk_rows)
    return _clamped_swiglu_fp32_core(fused_x, split_dim, limit, router_weights)


def get_gated_act_fn(
    hidden_act: str, swiglu_limit: float | None = None, act_in_fp32: bool = False
) -> Callable[..., torch.Tensor]:
    """Build the gated activation for MLPs that keep gate/up in **separate**
    projections.

    The fused-``gate_up`` counterpart is :class:`~xtuner.v1.module.decoder_layer.moe_decoder_layer.MoEActFnConfig`
    (routed experts); this is its unfused twin, used by ``DenseMLP`` / ``MoEMLP``. Resolving the
    variant once here keeps the formula -- and the branch -- out of every MLP's forward.

    Args:
        hidden_act (str): Elementwise activation applied to the gate, as named in
            ``transformers.activations.ACT2CLS``.
        swiglu_limit (float | None): ``None`` gives the plain ``act_fn(gate) * up`` every model
            uses. A float selects GLM-5.3-Flash's clamped SwiGLU,
            ``act_fn(clamp_max(gate, limit)) * clamp(up, -limit, limit)``.
        act_in_fp32 (bool): With a limit, clamp, activate and multiply in float32 and round once,
            as DeepSeek-V4's reference does (:func:`native_clamped_swiglu_fp32`). Without a limit
            there is nothing to compute in float32, so the two together are an error rather than a
            silently ignored request.

    Returns:
        Callable[..., torch.Tensor]: ``(gate, up) -> activated``.
    """
    act_fn = get_act_fn(hidden_act)
    if swiglu_limit is None:
        if act_in_fp32:
            raise ValueError("act_in_fp32 needs a swiglu_limit: without one there is nothing to compute in float32")
        return lambda gate, up: act_fn(gate) * up
    if act_in_fp32:
        limit = swiglu_limit

        def _clamped_swiglu_fp32(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
            if not torch.compiler.is_compiling() and gate.ndim == 2 and up.shape == gate.shape:
                chunk_rows = resolve_chunk_size(CLAMPED_SWIGLU_FP32_CHUNK_ROWS_ENV, CLAMPED_SWIGLU_FP32_CHUNK_ROWS)
                if chunk_rows is not None and gate.shape[0] > chunk_rows:
                    return _SeparateClampedSwiGLUFP32Chunked.apply(gate, up, limit, act_fn, chunk_rows)
            return _separate_clamped_swiglu_fp32_core(gate, up, limit, act_fn)

        return _clamped_swiglu_fp32
    return lambda gate, up: act_fn(gate.clamp(max=swiglu_limit)) * up.clamp(min=-swiglu_limit, max=swiglu_limit)


def native_gelu(x: torch.Tensor, approximate: str | None = None) -> torch.Tensor:
    if approximate is not None:
        return F.gelu(x, approximate=approximate)
    return F.gelu(x)


def npu_gelu(x: torch.Tensor, approximate: str | None = None) -> torch.Tensor:
    import torch_npu

    if approximate is not None:
        return torch_npu.npu_gelu(x, approximate=approximate)
    return torch_npu.npu_gelu(x)


def npu_clipped_swiglu(fused_x: torch.Tensor, split_dim=-1, alpha=1.702, limit=7) -> torch.Tensor:
    raise NotImplementedError


def native_silu(x: torch.Tensor) -> torch.Tensor:
    return F.silu(x)


act_fn_type_map_cuda = {
    "swiglu": native_swiglu,
    "clipped_swiglu": native_clipped_swiglu,
    "clamped_swiglu": native_clamped_swiglu,
    "clamped_swiglu_fp32": native_clamped_swiglu_fp32,
    "gelu": native_gelu,
    "gelu_pytorch_tanh": partial(native_gelu, approximate="tanh"),
    "silu": native_silu,
}
act_fn_type_map_npu = {
    "swiglu": npu_swiglu,
    "clipped_swiglu": npu_clipped_swiglu,
    "clamped_swiglu": native_clamped_swiglu,
    "clamped_swiglu_fp32": native_clamped_swiglu_fp32,
    "gelu": npu_gelu,
    "gelu_pytorch_tanh": partial(npu_gelu, approximate="tanh"),
    "silu": native_silu,
}


def get_act_fn(act_type):
    from xtuner.v1.utils.device import get_device

    device = get_device()
    if device == "npu":
        return act_fn_type_map_npu[act_type]
    else:
        return act_fn_type_map_cuda[act_type]
