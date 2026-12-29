from functools import partial
from typing import Callable

import torch
from torch import Tensor
from torch.nn import functional as F


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - triton is present on CUDA environments
    _HAS_TRITON = False


if _HAS_TRITON:
    _CLAMPED_SWIGLU_ROWS = 4
    _CLAMPED_SWIGLU_COLS = 512

    @triton.jit
    def _clamped_swiglu_fp32_fwd_kernel(
        gate_ptr,
        up_ptr,
        weights_ptr,
        out_ptr,
        stride_g_row,
        stride_u_row,
        stride_o_row,
        up_col_offset,
        rows,
        width,
        bound,
        HAS_WEIGHTS: tl.constexpr,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        col = tl.program_id(1).to(tl.int64) * COLS + tl.arange(0, COLS)
        valid_row = row < rows
        mask = valid_row[:, None] & (col[None, :] < width)
        g = tl.load(gate_ptr + row[:, None] * stride_g_row + col[None, :], mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + row[:, None] * stride_u_row + col[None, :] + up_col_offset, mask=mask, other=0.0).to(
            tl.float32
        )
        g_c = tl.minimum(g, bound, propagate_nan=tl.PropagateNan.ALL)
        u_c = tl.minimum(
            tl.maximum(u, -bound, propagate_nan=tl.PropagateNan.ALL),
            bound,
            propagate_nan=tl.PropagateNan.ALL,
        )
        act = (g_c * tl.sigmoid(g_c)) * u_c
        if HAS_WEIGHTS:
            w = tl.load(weights_ptr + row, mask=valid_row, other=0.0).to(tl.float32)
            act = act * w[:, None]
        tl.store(
            out_ptr + row[:, None] * stride_o_row + col[None, :],
            act.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _clamped_swiglu_fp32_bwd_kernel(
        gate_ptr,
        up_ptr,
        weights_ptr,
        grad_out_ptr,
        grad_gate_ptr,
        grad_up_ptr,
        grad_w_ptr,
        stride_g_row,
        stride_u_row,
        stride_o_row,
        up_col_offset,
        rows,
        bound,
        width: tl.constexpr,
        HAS_WEIGHTS: tl.constexpr,
        WRITE_GATE_GRAD: tl.constexpr,
        WRITE_UP_GRAD: tl.constexpr,
        WRITE_W_GRAD: tl.constexpr,
        ROWS: tl.constexpr,
        COLS: tl.constexpr,
    ):
        # One program owns the full row reduction for grad_w, avoiding atomics while matching
        # reference 512-column tile rounding.
        row = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
        valid_row = row < rows
        if HAS_WEIGHTS:
            w = tl.load(weights_ptr + row, mask=valid_row, other=0.0).to(tl.float32)
        if WRITE_W_GRAD:
            dw_acc = tl.zeros((ROWS,), dtype=tl.float32)
        for start in range(0, width, COLS):
            col = tl.arange(0, COLS) + start
            mask = valid_row[:, None] & (col[None, :] < width)
            g_off = row[:, None] * stride_g_row + col[None, :]
            u_off = row[:, None] * stride_u_row + col[None, :] + up_col_offset
            o_off = row[:, None] * stride_o_row + col[None, :]
            g_raw = tl.load(gate_ptr + g_off, mask=mask, other=0.0).to(tl.float32)
            u_raw = tl.load(up_ptr + u_off, mask=mask, other=0.0).to(tl.float32)
            dy = tl.load(grad_out_ptr + o_off, mask=mask, other=0.0).to(tl.float32)
            g_c = tl.minimum(g_raw, bound, propagate_nan=tl.PropagateNan.ALL)
            u_c = tl.minimum(
                tl.maximum(u_raw, -bound, propagate_nan=tl.PropagateNan.ALL),
                bound,
                propagate_nan=tl.PropagateNan.ALL,
            )
            sig = tl.sigmoid(g_c)
            silu_g = g_c * sig
            if WRITE_W_GRAD:
                dw_acc += tl.sum(dy * (silu_g * u_c), axis=1)
            if WRITE_GATE_GRAD or WRITE_UP_GRAD:
                if HAS_WEIGHTS:
                    scaled = dy * w[:, None]
                else:
                    scaled = dy
            if WRITE_GATE_GRAD:
                dg_c = scaled * u_c * (sig * (1.0 + g_c * (1.0 - sig)))
                dg = tl.where(g_raw <= bound, dg_c, 0.0)
                tl.store(grad_gate_ptr + g_off, dg.to(grad_gate_ptr.dtype.element_ty), mask=mask)
            if WRITE_UP_GRAD:
                du = tl.where((u_raw >= -bound) & (u_raw <= bound), scaled * silu_g, 0.0)
                tl.store(grad_up_ptr + u_off, du.to(grad_up_ptr.dtype.element_ty), mask=mask)
        if WRITE_W_GRAD:
            tl.store(grad_w_ptr + row, dw_acc.to(grad_w_ptr.dtype.element_ty), mask=valid_row)

    @torch.library.custom_op("xtuner::clamped_swiglu_fp32_cuda", mutates_args=(), device_types="cuda")
    def _clamped_swiglu_fp32_cuda(fused_x: Tensor, router_weights: Tensor | None, limit: float) -> Tensor:
        half_d = fused_x.size(-1) // 2
        out = torch.empty((*fused_x.shape[:-1], half_d), dtype=fused_x.dtype, device=fused_x.device)
        rows = out.numel() // half_d if half_d > 0 else 0
        if rows == 0 or half_d == 0:
            return out
        fused_2d = fused_x.reshape(rows, 2 * half_d).contiguous()
        out_2d = out.view(rows, half_d)
        has_weights = router_weights is not None
        w_1d = router_weights.reshape(rows).contiguous() if router_weights is not None else fused_2d
        grid = (triton.cdiv(rows, _CLAMPED_SWIGLU_ROWS), triton.cdiv(half_d, _CLAMPED_SWIGLU_COLS))
        _clamped_swiglu_fp32_fwd_kernel[grid](
            fused_2d,
            fused_2d,
            w_1d,
            out_2d,
            2 * half_d,
            2 * half_d,
            half_d,
            half_d,
            rows,
            half_d,
            float(limit),
            HAS_WEIGHTS=has_weights,
            ROWS=_CLAMPED_SWIGLU_ROWS,
            COLS=_CLAMPED_SWIGLU_COLS,
            num_warps=8,
        )
        return out

    @_clamped_swiglu_fp32_cuda.register_fake
    def _(fused_x: Tensor, router_weights: Tensor | None, limit: float) -> Tensor:
        del router_weights, limit
        return fused_x.new_empty((*fused_x.shape[:-1], fused_x.size(-1) // 2))

    @torch.library.custom_op("xtuner::clamped_swiglu_fp32_cuda_bwd", mutates_args=(), device_types="cuda")
    def _clamped_swiglu_fp32_cuda_bwd(
        grad_output: Tensor,
        fused_x: Tensor,
        router_weights: Tensor | None,
        limit: float,
        need_x_grad: bool,
        need_w_grad: bool,
    ) -> tuple[Tensor, Tensor]:
        half_d = fused_x.size(-1) // 2
        rows = fused_x.numel() // (2 * half_d) if half_d > 0 else 0
        grad_x = (
            torch.empty(fused_x.shape, dtype=fused_x.dtype, device=fused_x.device)
            if need_x_grad
            else fused_x.new_empty((0,))
        )
        if need_w_grad and router_weights is not None:
            grad_w = torch.empty(router_weights.shape, dtype=router_weights.dtype, device=router_weights.device)
        else:
            grad_w = fused_x.new_empty((0,))
        if rows == 0 or half_d == 0:
            if need_w_grad and router_weights is not None:
                grad_w.zero_()
            return grad_x, grad_w
        fused_2d = fused_x.reshape(rows, 2 * half_d).contiguous()
        grad_out_2d = grad_output.reshape(rows, half_d).contiguous()
        grad_x_2d = grad_x.view(rows, 2 * half_d) if need_x_grad else grad_out_2d
        has_weights = router_weights is not None
        w_1d = router_weights.reshape(rows).contiguous() if router_weights is not None else fused_2d
        grad_w_1d = grad_w.view(rows) if (need_w_grad and router_weights is not None) else grad_out_2d
        grid = (triton.cdiv(rows, _CLAMPED_SWIGLU_ROWS),)
        _clamped_swiglu_fp32_bwd_kernel[grid](
            fused_2d,
            fused_2d,
            w_1d,
            grad_out_2d,
            grad_x_2d,
            grad_x_2d,
            grad_w_1d,
            2 * half_d,
            2 * half_d,
            half_d,
            half_d,
            rows,
            float(limit),
            width=half_d,
            HAS_WEIGHTS=has_weights,
            WRITE_GATE_GRAD=need_x_grad,
            WRITE_UP_GRAD=need_x_grad,
            WRITE_W_GRAD=need_w_grad and has_weights,
            ROWS=_CLAMPED_SWIGLU_ROWS,
            COLS=_CLAMPED_SWIGLU_COLS,
            num_warps=8,
        )
        return grad_x, grad_w

    @_clamped_swiglu_fp32_cuda_bwd.register_fake
    def _(
        grad_output: Tensor,
        fused_x: Tensor,
        router_weights: Tensor | None,
        limit: float,
        need_x_grad: bool,
        need_w_grad: bool,
    ) -> tuple[Tensor, Tensor]:
        del grad_output, limit
        grad_x = (
            torch.empty(fused_x.shape, dtype=fused_x.dtype, device=fused_x.device)
            if need_x_grad
            else fused_x.new_empty((0,))
        )
        if need_w_grad and router_weights is not None:
            grad_w = torch.empty(router_weights.shape, dtype=router_weights.dtype, device=router_weights.device)
        else:
            grad_w = fused_x.new_empty((0,))
        return grad_x, grad_w

    def _setup_clamped_swiglu_fp32_context(ctx, inputs, output) -> None:
        del output
        fused_x, router_weights, limit = inputs
        ctx.save_for_backward(fused_x, router_weights)
        ctx.limit = limit

    def _clamped_swiglu_fp32_backward(ctx, grad_output: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        fused_x, router_weights = ctx.saved_tensors
        need_x_grad = bool(ctx.needs_input_grad[0])
        need_w_grad = router_weights is not None and bool(ctx.needs_input_grad[1])
        if not need_x_grad and not need_w_grad:
            return None, None, None
        grad_x, grad_w = _clamped_swiglu_fp32_cuda_bwd(
            grad_output, fused_x, router_weights, ctx.limit, need_x_grad, need_w_grad
        )
        return (grad_x if need_x_grad else None), (grad_w if need_w_grad else None), None

    _clamped_swiglu_fp32_cuda.register_autograd(
        _clamped_swiglu_fp32_backward, setup_context=_setup_clamped_swiglu_fp32_context
    )

    @torch.library.custom_op("xtuner::clamped_swiglu_fp32_unfused_cuda", mutates_args=(), device_types="cuda")
    def _clamped_swiglu_fp32_unfused_cuda(gate: Tensor, up: Tensor, limit: float) -> Tensor:
        out = torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)
        width = gate.size(-1)
        rows = gate.numel() // width if width > 0 else 0
        if rows == 0 or width == 0:
            return out
        gate_2d = gate.reshape(rows, width).contiguous()
        up_2d = up.reshape(rows, width).contiguous()
        out_2d = out.view(rows, width)
        grid = (triton.cdiv(rows, _CLAMPED_SWIGLU_ROWS), triton.cdiv(width, _CLAMPED_SWIGLU_COLS))
        _clamped_swiglu_fp32_fwd_kernel[grid](
            gate_2d,
            up_2d,
            gate_2d,
            out_2d,
            width,
            width,
            width,
            0,
            rows,
            width,
            float(limit),
            HAS_WEIGHTS=False,
            ROWS=_CLAMPED_SWIGLU_ROWS,
            COLS=_CLAMPED_SWIGLU_COLS,
            num_warps=8,
        )
        return out

    @_clamped_swiglu_fp32_unfused_cuda.register_fake
    def _(gate: Tensor, up: Tensor, limit: float) -> Tensor:
        del up, limit
        return torch.empty(gate.shape, dtype=gate.dtype, device=gate.device)

    @torch.library.custom_op("xtuner::clamped_swiglu_fp32_unfused_cuda_bwd", mutates_args=(), device_types="cuda")
    def _clamped_swiglu_fp32_unfused_cuda_bwd(
        grad_output: Tensor,
        gate: Tensor,
        up: Tensor,
        limit: float,
        need_gate_grad: bool,
        need_up_grad: bool,
    ) -> tuple[Tensor, Tensor]:
        width = gate.size(-1)
        rows = gate.numel() // width if width > 0 else 0
        grad_gate = (
            torch.empty(gate.shape, dtype=gate.dtype, device=gate.device) if need_gate_grad else gate.new_empty((0,))
        )
        grad_up = torch.empty(up.shape, dtype=up.dtype, device=up.device) if need_up_grad else up.new_empty((0,))
        if rows == 0 or width == 0:
            return grad_gate, grad_up
        gate_2d = gate.reshape(rows, width).contiguous()
        up_2d = up.reshape(rows, width).contiguous()
        grad_out_2d = grad_output.reshape(rows, width).contiguous()
        grad_gate_2d = grad_gate.view(rows, width) if need_gate_grad else grad_out_2d
        grad_up_2d = grad_up.view(rows, width) if need_up_grad else grad_out_2d
        grid = (triton.cdiv(rows, _CLAMPED_SWIGLU_ROWS),)
        _clamped_swiglu_fp32_bwd_kernel[grid](
            gate_2d,
            up_2d,
            gate_2d,
            grad_out_2d,
            grad_gate_2d,
            grad_up_2d,
            grad_out_2d,
            width,
            width,
            width,
            0,
            rows,
            float(limit),
            width=width,
            HAS_WEIGHTS=False,
            WRITE_GATE_GRAD=need_gate_grad,
            WRITE_UP_GRAD=need_up_grad,
            WRITE_W_GRAD=False,
            ROWS=_CLAMPED_SWIGLU_ROWS,
            COLS=_CLAMPED_SWIGLU_COLS,
            num_warps=8,
        )
        return grad_gate, grad_up

    @_clamped_swiglu_fp32_unfused_cuda_bwd.register_fake
    def _(
        grad_output: Tensor,
        gate: Tensor,
        up: Tensor,
        limit: float,
        need_gate_grad: bool,
        need_up_grad: bool,
    ) -> tuple[Tensor, Tensor]:
        del grad_output, limit
        grad_gate = (
            torch.empty(gate.shape, dtype=gate.dtype, device=gate.device) if need_gate_grad else gate.new_empty((0,))
        )
        grad_up = torch.empty(up.shape, dtype=up.dtype, device=up.device) if need_up_grad else up.new_empty((0,))
        return grad_gate, grad_up

    def _setup_clamped_swiglu_fp32_unfused_context(ctx, inputs, output) -> None:
        del output
        gate, up, limit = inputs
        ctx.save_for_backward(gate, up)
        ctx.limit = limit

    def _clamped_swiglu_fp32_unfused_backward(ctx, grad_output: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
        gate, up = ctx.saved_tensors
        need_gate_grad = bool(ctx.needs_input_grad[0])
        need_up_grad = bool(ctx.needs_input_grad[1])
        if not need_gate_grad and not need_up_grad:
            return None, None, None
        grad_gate, grad_up = _clamped_swiglu_fp32_unfused_cuda_bwd(
            grad_output, gate, up, ctx.limit, need_gate_grad, need_up_grad
        )
        return (grad_gate if need_gate_grad else None), (grad_up if need_up_grad else None), None

    _clamped_swiglu_fp32_unfused_cuda.register_autograd(
        _clamped_swiglu_fp32_unfused_backward, setup_context=_setup_clamped_swiglu_fp32_unfused_context
    )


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
    the reference upcasts ``gate`` and ``up`` first and rounds only the result.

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
    norm_dim = split_dim if split_dim >= 0 else fused_x.ndim + split_dim
    if (
        _HAS_TRITON
        and fused_x.is_cuda
        and fused_x.ndim >= 1
        and norm_dim == fused_x.ndim - 1
        and fused_x.size(-1) % 2 == 0
        and (router_weights is None or (router_weights.is_cuda and router_weights.shape == fused_x.shape[:-1]))
    ):
        return _clamped_swiglu_fp32_cuda(fused_x, router_weights, float(limit))
    gate, up = torch.chunk(fused_x, 2, dim=split_dim)
    gate = gate.float().clamp(max=limit)
    up = up.float().clamp(min=-limit, max=limit)
    activated = F.silu(gate) * up
    if router_weights is not None:
        activated = activated * router_weights.to(torch.float32).unsqueeze(-1)
    return activated.to(fused_x.dtype)


def _clamped_swiglu_fp32_unfused(gate: Tensor, up: Tensor, *, limit: float) -> Tensor:
    """Single-pass FP32 clamped SwiGLU for separate ``gate`` / ``up``
    projections."""
    if (
        _HAS_TRITON
        and gate.is_cuda
        and up.is_cuda
        and gate.ndim >= 1
        and gate.shape == up.shape
        and gate.dtype == up.dtype
    ):
        return _clamped_swiglu_fp32_unfused_cuda(gate, up, float(limit))
    return (F.silu(gate.float().clamp(max=limit)) * up.float().clamp(min=-limit, max=limit)).to(gate.dtype)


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
        if hidden_act == "silu":
            return partial(_clamped_swiglu_fp32_unfused, limit=swiglu_limit)
        return lambda gate, up: (
            act_fn(gate.float().clamp(max=swiglu_limit)) * up.float().clamp(min=-swiglu_limit, max=swiglu_limit)
        ).to(gate.dtype)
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
