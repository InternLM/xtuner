# Copyright (c) OpenMMLab. All rights reserved.
"""L1 FP8 tilewise-activation / blockwise-weight grouped GEMM backends and
static resolver."""

from __future__ import annotations

from typing import Any, Literal, assert_never, cast

import torch
import torch.nn.functional as F

from xtuner.v1.ops.base import (
    GroupGemmBackendName,
    OptionalDep,
    resolve_device_type,
    use_hf_oracle,
)

from .protocol import Float8GroupGemmOp


_FP8_EPS = 1e-12
_LOGGED_AUTO_FALLBACK = False


def _validate_adaptive_gemm(mod: Any) -> None:
    missing = [
        sym
        for sym in (
            "m_grouped_varlen_gemm_fp8_fp8_bf16_nt_contiguous",
            "k_grouped_gemm_dw_fp8_fp8_bf16_tn_contiguous",
        )
        if not hasattr(mod, sym)
    ]
    if missing:
        raise RuntimeError(f"adaptive_gemm is missing required grouped GEMM symbols: {', '.join(missing)}")


ADAPTIVE_GEMM_DEP = OptionalDep(
    "adaptive_gemm",
    install_hint=(
        "git clone --recursive https://github.com/InternLM/AdaptiveGEMM.git "
        "&& cd AdaptiveGEMM && python setup.py develop"
    ),
    validator=_validate_adaptive_gemm,
)


def _quant_block_weight_fp8(w: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[ne, dout, din]` weight tensor into FP8 E4M3 `block_size x
    block_size` blocks and FP32 scales."""
    ne, dout, din = w.shape
    if dout % block_size != 0 or din % block_size != 0:
        raise ValueError(f"Weight shape ({dout}, {din}) must be divisible by block_size={block_size}")
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    blocks = (
        w.view(ne, dout // block_size, block_size, din // block_size, block_size)
        .transpose(2, 3)
        .reshape(-1, block_size * block_size)
    )
    amax = blocks.abs().amax(dim=-1, keepdim=True).to(torch.float64)
    scales = (amax.clamp_min(_FP8_EPS) / fp8_max).to(torch.float32)
    q = (blocks.float() / scales).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    w_data = (
        q.view(ne, dout // block_size, din // block_size, block_size, block_size)
        .transpose(2, 3)
        .reshape(ne, dout, din)
    )
    w_scale = scales.view(ne, dout // block_size, din // block_size)
    return w_data, w_scale


def _dequant_block_weight_fp32(w_data: torch.Tensor, w_scale: torch.Tensor, block_size: int) -> torch.Tensor:
    """Dequantize `[ne, dout, din]` FP8 weights with `[ne, dout//B, din//B]`
    FP32 scales into FP32."""
    ne, dout, din = w_data.shape
    if dout % block_size != 0 or din % block_size != 0:
        raise ValueError(f"Weight shape ({dout}, {din}) must be divisible by block_size={block_size}")
    w_blocks = w_data.to(torch.float32).view(ne, dout // block_size, block_size, din // block_size, block_size)
    s_blocks = w_scale.to(torch.float32).view(ne, dout // block_size, 1, din // block_size, 1)
    return (w_blocks * s_blocks).reshape(ne, dout, din)


def _quant_dequant_act_tile_fp32(x: torch.Tensor, block_size: int) -> torch.Tensor:
    """Quantize and dequantize `[seq, din]` activations in `1 x block_size` FP8
    E4M3 tiles (returns FP32)."""
    rows, cols = x.shape
    if cols % block_size != 0:
        raise ValueError(f"Activation din={cols} must be divisible by block_size={block_size}")
    fp8_max = torch.finfo(torch.float8_e4m3fn).max
    blocks = x.float().view(rows, cols // block_size, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).to(torch.float64)
    scales = (amax.clamp_min(_FP8_EPS) / fp8_max).to(torch.float32)
    q = (blocks / scales).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return (q.float() * scales).reshape(rows, cols)


class _TorchBlockQuantSteFn(torch.autograd.Function):
    """Differentiable STE FP8 E4M3 `1xB` / `BxB` quantize-dequantize reference
    (CPU & GPU safe)."""

    @staticmethod
    def forward(
        ctx: Any,
        tensor: torch.Tensor,
        mode: Literal["tile_1xB", "block_BxB"],
        block_size: int,
    ) -> torch.Tensor:
        ctx.orig_dtype = tensor.dtype
        if mode == "tile_1xB":
            return _quant_dequant_act_tile_fp32(tensor, block_size)
        w_data, w_scale = _quant_block_weight_fp8(tensor, block_size)
        return _dequant_block_weight_fp32(w_data, w_scale, block_size)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        return grad_out.to(ctx.orig_dtype), None, None


class _TorchFP8PreQuantGroupGemmFn(torch.autograd.Function):
    """Pure-PyTorch autograd function supporting duck-typed `Float8Tensor` (and
    `(w_fp8, w_scale)`) weights.

    Avoids dispatching PyTorch ops on `Float8Tensor` directly and returns plain BF16/FP32 `(dx, dw)`
    gradients compatible with FSDP2 `view_weight` / `slice_weight` and dynamic quantization backward.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        block_size: int,
        w_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        w_data = getattr(w, "_data", w)
        scale = getattr(w, "_scale", w_scale)
        if scale is None:
            raise ValueError("Pre-quantized FP8 weight must provide `_scale` or explicit `w_scale`")

        seq, din = x.shape
        ne, dout, w_din = w_data.shape
        if din != w_din:
            raise ValueError(f"Input feature dim {din} does not match weight din {w_din}")

        ctx.zero_token_dispatch = seq == 0
        ctx.input_shape = x.shape
        ctx.input_dtype = x.dtype
        ctx.weight_shape = (ne, dout, w_din)
        ctx.weight_orig_dtype = getattr(w, "_orig_dtype", x.dtype)

        if ctx.zero_token_dispatch:
            return x.new_empty((0, dout))

        x_deq = _quant_dequant_act_tile_fp32(x, block_size)
        w_deq = _dequant_block_weight_fp32(w_data, scale, block_size)
        counts = [int(c) for c in tokens_per_expert.detach().cpu().tolist()]
        if len(counts) != ne:
            raise ValueError(f"tokens_per_expert length ({len(counts)}) must equal num_experts ({ne})")

        outs: list[torch.Tensor] = []
        cursor = 0
        for e, cnt in enumerate(counts):
            if cnt > 0:
                outs.append(F.linear(x_deq[cursor : cursor + cnt], w_deq[e]))
                cursor += cnt
        if cursor != seq:
            raise ValueError(f"sum(tokens_per_expert)={cursor} does not match x.shape[0]={seq}")

        ctx.counts = counts
        ctx.save_for_backward(x_deq, w_deq)
        return (torch.cat(outs, dim=0) if outs else x_deq.new_empty((0, dout))).to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        if ctx.zero_token_dispatch:
            dx_empty = grad_output.new_empty(ctx.input_shape, dtype=ctx.input_dtype)
            dw_zeros = grad_output.new_zeros(ctx.weight_shape, dtype=ctx.weight_orig_dtype)
            return dx_empty, dw_zeros, None, None, None

        x_deq, w_deq = ctx.saved_tensors
        g_f32 = grad_output.float()
        dx_f32 = g_f32.new_empty(ctx.input_shape)
        dw_f32 = g_f32.new_zeros(ctx.weight_shape)
        cursor = 0
        for e, cnt in enumerate(ctx.counts):
            if cnt > 0:
                g_slice = g_f32[cursor : cursor + cnt]
                x_slice = x_deq[cursor : cursor + cnt]
                dx_f32[cursor : cursor + cnt] = g_slice @ w_deq[e]
                dw_f32[e] = g_slice.transpose(0, 1) @ x_slice
                cursor += cnt
        return dx_f32.to(ctx.input_dtype), dw_f32.to(ctx.weight_orig_dtype), None, None, None


class TorchFloat8BlockGroupGemmOp(Float8GroupGemmOp):
    """Pure-PyTorch `1xB` act x `BxB` weight FP8 block-dequant grouped GEMM
    oracle (CPU & GPU)."""

    name = "torch"
    # tokens_per_expert.tolist() 在纯 PyTorch 参考路径中触发主机读取，如实声明不支持 fullgraph
    supports_fullgraph_compile = False

    def oracle_op(self) -> TorchFloat8BlockGroupGemmOp:
        return self

    def __call__(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        *,
        block_size: int = 128,
        w_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (hasattr(w, "_data") and hasattr(w, "_scale")) or w_scale is not None:
            return cast(
                torch.Tensor,
                _TorchFP8PreQuantGroupGemmFn.apply(x, w, tokens_per_expert, block_size, w_scale),
            )

        ne, dout, _ = w.shape
        if x.shape[0] == 0:
            return x.new_empty((0, dout)) + (x.sum() * 0.0) + (w.sum() * 0.0).to(x.dtype)

        xq = cast(torch.Tensor, _TorchBlockQuantSteFn.apply(x, "tile_1xB", block_size))
        wq = cast(torch.Tensor, _TorchBlockQuantSteFn.apply(w, "block_BxB", block_size))
        counts = [int(c) for c in tokens_per_expert.detach().cpu().tolist()]
        if len(counts) != ne:
            raise ValueError(f"tokens_per_expert length ({len(counts)}) must equal num_experts ({ne})")

        outs: list[torch.Tensor] = []
        cursor = 0
        for e, cnt in enumerate(counts):
            if cnt > 0:
                outs.append(F.linear(xq[cursor : cursor + cnt], wq[e]))
                cursor += cnt
        if cursor != x.shape[0]:
            raise ValueError(f"sum(tokens_per_expert)={cursor} does not match x.shape[0]={x.shape[0]}")
        if not outs:
            return x.new_empty((0, dout)) + (xq.sum() * 0.0).to(x.dtype) + (wq.sum() * 0.0).to(x.dtype)
        return torch.cat(outs, dim=0).to(x.dtype)


class _AdaptiveGemmFP8GroupGemmFn(torch.autograd.Function):
    """Autograd bridge wrapping AdaptiveGEMM CUDA FP8 grouped GEMM with lazy
    triton_kernels imports."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        w: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        block_size: int,
        w_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        if block_size != 128:
            raise ValueError(f"AdaptiveGemmFloat8GroupGemmOp only supports block_size=128, got {block_size}")

        has_fp8_attrs = hasattr(w, "_data") and hasattr(w, "_scale")
        if has_fp8_attrs:
            w_data = getattr(w, "_data")
            scale = getattr(w, "_scale")
            w_orig_dtype = getattr(w, "_orig_dtype", x.dtype)
        elif w_scale is not None:
            w_data = w
            scale = w_scale
            w_orig_dtype = x.dtype
        else:
            w_data, scale = _quant_block_weight_fp8(w, block_size)
            w_orig_dtype = w.dtype

        seq, _ = x.shape
        ne, dout, din = w_data.shape
        ctx.zero_token_dispatch = seq == 0
        ctx.input_shape = x.shape
        ctx.input_dtype = x.dtype
        ctx.weight_shape = (ne, dout, din)
        ctx.weight_orig_dtype = w_orig_dtype

        if ctx.zero_token_dispatch:
            return x.new_empty((seq, dout))

        adaptive_mod = ADAPTIVE_GEMM_DEP.require()
        from xtuner.v1.float8.triton_kernels import (
            per_tile_quant,
            trans_per_block_quant_expand_128x,
        )

        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        x_fp8, x_scale = per_tile_quant(x_bf16)
        x_trans_quant_fp8, x_trans_quant_scale, _ = trans_per_block_quant_expand_128x(
            x_bf16, tokens_per_expert, group_size=128, dtype=torch.float8_e4m3fn
        )

        out = adaptive_mod.m_grouped_varlen_gemm_fp8_fp8_bf16_nt_contiguous(
            (x_fp8, x_scale), (w_data, scale), tokens_per_expert
        )
        ctx.save_for_backward(x_trans_quant_fp8, x_trans_quant_scale, w_data, scale, tokens_per_expert)
        return out if out.dtype == x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output_hp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, None, None, None]:
        if ctx.zero_token_dispatch:
            dx = grad_output_hp.new_empty(ctx.input_shape, dtype=ctx.input_dtype)
            dw = grad_output_hp.new_zeros(ctx.weight_shape, dtype=ctx.weight_orig_dtype)
            return dx, dw, None, None, None

        x_trans_quant_fp8, x_trans_quant_scale, w_data, scale, tokens_per_expert = ctx.saved_tensors
        ne, dout, din = ctx.weight_shape

        adaptive_mod = ADAPTIVE_GEMM_DEP.require()
        from xtuner.v1.float8.triton_kernels import (
            per_tile_quant,
            trans_per_tile_quant_expand_128x,
        )

        grad_bf16 = grad_output_hp if grad_output_hp.dtype == torch.bfloat16 else grad_output_hp.to(torch.bfloat16)
        grad_out_fp8, grad_out_scale = per_tile_quant(grad_bf16)
        dx = adaptive_mod.m_grouped_varlen_gemm_fp8_fp8_bf16_nt_contiguous(
            (grad_out_fp8, grad_out_scale),
            (
                w_data.transpose(1, 2).contiguous(),
                scale.transpose(1, 2).contiguous(),
            ),
            tokens_per_expert,
        )

        grad_out_trans_fp8, grad_out_trans_scale, tokens_per_expert_expand = trans_per_tile_quant_expand_128x(
            grad_bf16, tokens_per_expert
        )
        dw = grad_bf16.new_empty((ne, dout, din))
        adaptive_mod.k_grouped_gemm_dw_fp8_fp8_bf16_tn_contiguous(
            grad_out_trans_fp8,
            grad_out_trans_scale,
            x_trans_quant_fp8,
            x_trans_quant_scale,
            dw,
            tokens_per_expert_expand.int(),
        )
        if dx.dtype != ctx.input_dtype:
            dx = dx.to(ctx.input_dtype)
        if dw.dtype != ctx.weight_orig_dtype:
            dw = dw.to(ctx.weight_orig_dtype)
        return dx, dw, None, None, None


class AdaptiveGemmFloat8GroupGemmOp(Float8GroupGemmOp):
    """CUDA FP8 tilewise-act / blockwise-weight grouped GEMM backed by
    `adaptive_gemm`."""

    name = "adaptive_gemm"
    # adaptive_gemm C++ 扩展尚未注册为 torch.library.custom_op，如实声明不支持 fullgraph
    supports_fullgraph_compile = False

    def is_available(self, device: str = "cuda") -> bool:
        return str(device).split(":", 1)[0] == "cuda" and ADAPTIVE_GEMM_DEP.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if str(device).split(":", 1)[0] != "cuda":
            raise RuntimeError(f"AdaptiveGemmFloat8GroupGemmOp requires cuda, got {device!r}")
        ADAPTIVE_GEMM_DEP.require()
        self.warmup()

    def warmup(self) -> None:
        if not torch.compiler.is_compiling():
            from xtuner.v1.float8.triton_kernels import warmup_triton_kernels

            warmup_triton_kernels()

    def oracle_op(self) -> TorchFloat8BlockGroupGemmOp:
        return TORCH_FP8_GROUP_GEMM

    def __call__(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        *,
        block_size: int = 128,
        w_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.require_available(x.device.type)
        return cast(
            torch.Tensor,
            _AdaptiveGemmFP8GroupGemmFn.apply(x, w, tokens_per_expert, block_size, w_scale),
        )


class DeepGemmFloat8GroupGemmOp(Float8GroupGemmOp):
    """Stage 2 placeholder slot for Stage 3 DeepGEMM FP8 grouped GEMM (always
    unavailable at build time)."""

    name = "deep_gemm"

    def is_available(self, device: str = "cuda") -> bool:
        return False

    def require_available(self, device: str = "cuda") -> None:
        raise RuntimeError(
            "DeepGemmFloat8GroupGemmOp ('deep_gemm') is reserved for Stage 3 onboarding "
            f"(device={device!r}); use 'adaptive_gemm', 'torch', or 'auto' in Stage 2."
        )

    def oracle_op(self) -> TorchFloat8BlockGroupGemmOp:
        return TORCH_FP8_GROUP_GEMM

    def __call__(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        *,
        block_size: int = 128,
        w_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self.require_available(x.device.type)
        raise AssertionError("unreachable")


TORCH_FP8_GROUP_GEMM = TorchFloat8BlockGroupGemmOp()
ADAPTIVE_GEMM_FP8_GROUP_GEMM = AdaptiveGemmFloat8GroupGemmOp()
DEEP_GEMM_FP8_GROUP_GEMM = DeepGemmFloat8GroupGemmOp()


def resolve_fp8_group_gemm_op(
    backend: GroupGemmBackendName | Float8GroupGemmOp = "auto",
    *,
    device: str | torch.device | None = "auto",
    respect_hf_oracle: bool = True,
) -> Float8GroupGemmOp:
    """Static `match` resolver for FP8 grouped GEMM backends with build-time
    validation."""
    global _LOGGED_AUTO_FALLBACK
    dev = resolve_device_type(device)
    hf_oracle = respect_hf_oracle and use_hf_oracle()
    if not isinstance(backend, str):
        backend.require_available(dev)
        return backend.oracle_op() if hf_oracle else backend
    if hf_oracle and backend in ("auto", "torch", "adaptive_gemm"):
        return TORCH_FP8_GROUP_GEMM
    match backend:
        case "torch":
            return TORCH_FP8_GROUP_GEMM
        case "adaptive_gemm":
            ADAPTIVE_GEMM_FP8_GROUP_GEMM.require_available(dev)
            return ADAPTIVE_GEMM_FP8_GROUP_GEMM
        case "deep_gemm":
            DEEP_GEMM_FP8_GROUP_GEMM.require_available(dev)
            return DEEP_GEMM_FP8_GROUP_GEMM
        case "auto":
            if ADAPTIVE_GEMM_FP8_GROUP_GEMM.is_available(dev):
                ADAPTIVE_GEMM_FP8_GROUP_GEMM.warmup()
                return ADAPTIVE_GEMM_FP8_GROUP_GEMM
            if not _LOGGED_AUTO_FALLBACK:
                _LOGGED_AUTO_FALLBACK = True
                from xtuner.v1.utils import log_rank0

                log_rank0.warning(
                    f"FP8 grouped GEMM backend='auto' falling back to 'torch' on device={dev!r} "
                    "(adaptive_gemm unavailable or non-CUDA device)."
                )
            return TORCH_FP8_GROUP_GEMM
        case "triton" | "cutlass" | "npu":
            raise RuntimeError(
                f"FP8 TileWise grouped GEMM does not support BF16-only backend {backend!r}; "
                "use 'auto', 'torch', 'adaptive_gemm', or 'deep_gemm'."
            )
        case _ as unreachable:
            assert_never(unreachable)


__all__ = [
    "ADAPTIVE_GEMM_DEP",
    "Float8GroupGemmOp",
    "TorchFloat8BlockGroupGemmOp",
    "AdaptiveGemmFloat8GroupGemmOp",
    "DeepGemmFloat8GroupGemmOp",
    "TORCH_FP8_GROUP_GEMM",
    "ADAPTIVE_GEMM_FP8_GROUP_GEMM",
    "DEEP_GEMM_FP8_GROUP_GEMM",
    "resolve_fp8_group_gemm_op",
]
