# modified from
# https://github.com/fla-org/flash-linear-attention/tree/v0.4.2/fla/ops/kda/chunk.py
# to support torch.compile
"""Compile-friendly ``chunk_kda``.

FLA's public ``fla.ops.kda.chunk_kda`` is decorated ``@torch.compiler.disable``, and its forward
derives the chunk table with ``prepare_chunk_indices``. Without CPU offsets, that function calls
``.tolist()`` on GPU ``cu_seqlens`` -- dynamo traces it as ``aten._local_scalar_dense`` and
inductor refuses to lower it.

This module takes the route ``xtuner/v1/ops/gated_deltanet`` already took for GatedDeltaNet: call
FLA's forward stages/``chunk_kda_bwd`` behind ``torch.library.custom_op``. Dynamo treats a
custom op as an opaque node, while preserved CPU offsets avoid a GPU readback when preparing the
chunk table.

Only the call shape GLM-5.3-Flash uses is supported -- no ``initial_state``/``output_final_state``
(the gate is computed outside the kernel by ``fused_kda_gate``, so ``use_gate_in_kernel`` is never
set) and no FLA context parallelism. Anything else should keep using FLA's own entry point.
"""

import torch
from fla.ops.common.chunk_delta_h import chunk_gated_delta_rule_fwd_h
from fla.ops.gla.chunk import chunk_gla_fwd_o_gk
from fla.ops.kda.chunk_bwd import chunk_kda_bwd as _fla_chunk_kda_bwd
from fla.ops.kda.chunk_intra import chunk_kda_fwd_intra
from fla.ops.utils.constant import RCP_LN2
from fla.ops.utils.index import prepare_chunk_indices
from fla.utils import autocast_custom_bwd, autocast_custom_fwd, input_guard

from ..fla_compat import fla_state_layout_kwargs
from ..l2norm import l2norm_bwd, l2norm_fwd
from .chunk_cumsum import chunk_cumsum


LIBRARY_NAME = "xtuner_kda"
# FLA's KDA kernels are specialized on this chunk width; it is not a tunable.
_CHUNK_SIZE = 64


def _chunk_indices(cu_seqlens: torch.Tensor | None, cu_seqlens_cpu: torch.Tensor | None) -> torch.Tensor | None:
    # The CPU source avoids a GPU readback; the custom op still hides the
    # data-dependent chunk-table shape from Dynamo.
    # Recomputed in backward rather than carried across the op boundary: its length depends on the
    # packed document lengths, and returning a data-dependent shape would reintroduce exactly the
    # dynamic-shape problem this module exists to avoid.
    return (
        prepare_chunk_indices(cu_seqlens, _CHUNK_SIZE, cu_seqlens_cpu=cu_seqlens_cpu)
        if cu_seqlens is not None
        else None
    )


@torch.library.custom_op(
    f"{LIBRARY_NAME}::chunk_kda_fwd",
    mutates_args=(),
    schema="(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, float scale, Tensor? cu_seqlens, "
    "Tensor? cu_seqlens_cpu, bool safe_gate, float? lower_bound, bool transpose_state_layout, "
    "Tensor? initial_state, bool output_final_state) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?)",
)
def chunk_kda_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    transpose_state_layout: bool,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    # L2-norming q/k here rather than through the kernel's own flag mirrors FLA's
    # `ChunkKDAFunction`, which does it outside the kernel and keeps `rstd` for the backward.
    q_l2, q_rstd = l2norm_fwd(q)
    k_l2, k_rstd = l2norm_fwd(k)
    chunk_indices = _chunk_indices(cu_seqlens, cu_seqlens_cpu)
    g_cumsum = chunk_cumsum(g, cu_seqlens, chunk_indices, RCP_LN2)
    # Reuse FLA's forward stages with the fixed-layout prefix. The public FLA
    # forward computes its own autotuned prefix and cannot accept one externally.
    w, u, _, kg, Aqk, Akk = chunk_kda_fwd_intra(
        q=q_l2,
        k=k_l2,
        v=v,
        gk=g_cumsum,
        beta=beta,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=_CHUNK_SIZE,
        safe_gate=safe_gate,
    )
    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=kg,
        w=w,
        u=u,
        gk=g_cumsum,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        **fla_state_layout_kwargs(chunk_gated_delta_rule_fwd_h, transpose_state_layout),
    )
    o = chunk_gla_fwd_o_gk(
        q=q_l2,
        v=v_new,
        g=g_cumsum,
        A=Aqk,
        h=h,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_size=_CHUNK_SIZE,
        **fla_state_layout_kwargs(chunk_gla_fwd_o_gk, transpose_state_layout),
    )
    # Backward recomputes w/u/qg/kg/v_new/h from this exact prefix; only these
    # five tensors have to cross the op boundary.
    return o, g_cumsum, Aqk, Akk, q_l2, q_rstd, k_l2, k_rstd, final_state


@chunk_kda_fwd.register_fake
def _chunk_kda_fwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    transpose_state_layout: bool,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    batch, seq_len, num_heads, _ = q.shape
    rstd_shape = (batch, seq_len, num_heads)
    head_dim = q.shape[-1]
    value_dim = v.shape[-1]
    if output_final_state:
        if cu_seqlens is not None:
            num_states = cu_seqlens.shape[0] - 1
        elif initial_state is not None:
            num_states = initial_state.shape[0]
        else:
            num_states = batch
        state_shape = (
            (num_states, num_heads, value_dim, head_dim)
            if transpose_state_layout
            else (num_states, num_heads, head_dim, value_dim)
        )
        final_state: torch.Tensor | None = torch.empty(state_shape, device=q.device, dtype=torch.float32)
    else:
        final_state = None
    return (
        torch.empty_like(v),
        torch.empty_like(g, dtype=torch.float32),
        q.new_empty((batch, seq_len, num_heads, _CHUNK_SIZE)),
        q.new_empty((batch, seq_len, num_heads, _CHUNK_SIZE)),
        torch.empty_like(q),
        q.new_empty(rstd_shape, dtype=torch.float32),
        torch.empty_like(k),
        k.new_empty(rstd_shape, dtype=torch.float32),
        final_state,
    )


@torch.library.custom_op(
    f"{LIBRARY_NAME}::chunk_kda_bwd",
    mutates_args=(),
    schema="(Tensor q, Tensor k, Tensor v, Tensor g, Tensor beta, Tensor Aqk, Tensor Akk, Tensor do, "
    "float scale, Tensor? initial_state, Tensor? dht, Tensor? cu_seqlens, Tensor? cu_seqlens_cpu, "
    "bool safe_gate, float? lower_bound, bool transpose_state_layout) "
    "-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?)",
)
def chunk_kda_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    do: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    transpose_state_layout: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    dq, dk, dv, db, dg, dh0 = _fla_chunk_kda_bwd(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        Aqk=Aqk,
        Akk=Akk,
        scale=scale,
        initial_state=initial_state,
        do=do,
        dht=dht,
        cu_seqlens=cu_seqlens,
        chunk_indices=_chunk_indices(cu_seqlens, cu_seqlens_cpu),
        chunk_size=_CHUNK_SIZE,
        safe_gate=safe_gate,
        lower_bound=lower_bound,
        **fla_state_layout_kwargs(_fla_chunk_kda_bwd, transpose_state_layout),
    )[:6]
    return dq, dk, dv, db, dg, dh0


@chunk_kda_bwd.register_fake
def _chunk_kda_bwd_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    Aqk: torch.Tensor,
    Akk: torch.Tensor,
    do: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor | None,
    dht: torch.Tensor | None,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_cpu: torch.Tensor | None,
    safe_gate: bool,
    lower_bound: float | None,
    transpose_state_layout: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    dh0 = (
        torch.empty(initial_state.shape, device=initial_state.device, dtype=torch.float32)
        if initial_state is not None
        else None
    )
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(beta),
        torch.empty_like(g),
        dh0,
    )


class ChunkKDAFunction(torch.autograd.Function):
    @staticmethod
    @input_guard
    @autocast_custom_fwd
    def forward(
        ctx,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        scale: float,
        cu_seqlens: torch.Tensor | None,
        cu_seqlens_cpu: torch.Tensor | None,
        safe_gate: bool,
        lower_bound: float | None,
        transpose_state_layout: bool,
        initial_state: torch.Tensor | None = None,
        output_final_state: bool = False,
    ):
        o, g_cumsum, Aqk, Akk, q_l2, q_rstd, k_l2, k_rstd, final_state = torch.ops.xtuner_kda.chunk_kda_fwd(
            q,
            k,
            v,
            g,
            beta,
            scale,
            cu_seqlens,
            cu_seqlens_cpu,
            safe_gate,
            lower_bound,
            transpose_state_layout,
            initial_state,
            output_final_state,
        )
        # Only the L2-normed q/k are kept, exactly as FLA's `ChunkKDAFunction` does: it rebinds
        # `q`/`k` to the normed tensors before saving, and its backward feeds those same normed
        # tensors to both the kernel and `l2norm_bwd`.
        ctx.save_for_backward(
            q_l2, q_rstd, k_l2, k_rstd, v, g_cumsum, beta, Aqk, Akk, cu_seqlens, cu_seqlens_cpu, initial_state
        )
        ctx.scale = scale
        ctx.safe_gate = safe_gate
        ctx.lower_bound = lower_bound
        ctx.transpose_state_layout = transpose_state_layout
        return o.type_as(q), final_state

    @staticmethod
    @input_guard
    @autocast_custom_bwd
    def backward(ctx, do: torch.Tensor, dht: torch.Tensor | None):
        (
            q_l2,
            q_rstd,
            k_l2,
            k_rstd,
            v,
            g_cumsum,
            beta,
            Aqk,
            Akk,
            cu_seqlens,
            cu_seqlens_cpu,
            initial_state,
        ) = ctx.saved_tensors
        # The kernel consumed the L2-normed q/k, so its gradients are w.r.t. those; `l2norm_bwd`
        # maps them back onto the original projections.
        dq, dk, dv, db, dg, dh0 = torch.ops.xtuner_kda.chunk_kda_bwd(
            q_l2,
            k_l2,
            v,
            g_cumsum,
            beta,
            Aqk,
            Akk,
            do,
            ctx.scale,
            initial_state,
            dht,
            cu_seqlens,
            cu_seqlens_cpu,
            ctx.safe_gate,
            ctx.lower_bound,
            ctx.transpose_state_layout,
        )
        dq = l2norm_bwd(q_l2, q_rstd, dq)
        dk = l2norm_bwd(k_l2, k_rstd, dk)
        return (
            dq.to(q_l2),
            dk.to(k_l2),
            dv.to(v),
            dg,
            db.to(beta),
            None,
            None,
            None,
            None,
            None,
            None,
            dh0,
            None,
        )


def chunk_kda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    cu_seqlens_cpu: torch.Tensor | None = None,
    safe_gate: bool = False,
    lower_bound: float | None = None,
    transpose_state_layout: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Chunked Kimi Delta Attention, traceable by ``torch.compile``.

    Uses FLA's forward/backward stages behind custom ops, with a fixed-layout FP32 gate prefix
    so changing the Ulysses head count does not change the scan's addition order.

    Args:
        q (torch.Tensor): Queries of shape ``[B, T, H, K]``.
        k (torch.Tensor): Keys of shape ``[B, T, H, K]``.
        v (torch.Tensor): Values of shape ``[B, T, H, V]``.
        g (torch.Tensor): Forget gate in log space, ``[B, T, H, K]``, already built by
            ``fused_kda_gate``.
        beta (torch.Tensor): Betas of shape ``[B, T, H]``.
        scale (float | None): Attention scale; defaults to ``K ** -0.5``.
        cu_seqlens (torch.Tensor | None): Packed-sequence offsets, as in the varlen attention API.
        cu_seqlens_cpu (torch.Tensor | None): Matching CPU offsets for FLA's chunk table.
        safe_gate (bool): Use FLA's numerically safe intra-chunk computation for bounded gates.
        lower_bound (float | None): Forwarded to FLA backward for API compatibility. Gate activation
            is precomputed by the caller; this argument does not clamp ``g``.
        transpose_state_layout (bool): Use the ``[N, H, V, K]`` state layout.
        use_qk_l2norm_in_kernel (bool): Must stay ``True``; GLM-5.3-Flash always L2-norms q/k, and
            the backward depends on the ``rstd`` that path produces.
        initial_state (torch.Tensor | None): Optional FP32 initial state ``[N, H, V, K]`` (or
            ``[N, H, K, V]`` without transposed layout).
        output_final_state (bool): Whether to return the FP32 final state per segment.

    Returns:
        tuple[torch.Tensor, torch.Tensor | None]: Outputs ``[B, T, H, V]`` and the final state
        (or ``None`` when ``output_final_state=False``).
    """
    if not use_qk_l2norm_in_kernel:
        raise NotImplementedError(
            "xtuner's compile-friendly chunk_kda always L2-norms q/k; use fla.ops.kda.chunk_kda "
            "directly if a caller needs it disabled."
        )
    for unsupported in ("cp_context", "A_log", "dt_bias"):
        if kwargs.get(unsupported) is not None:
            raise NotImplementedError(
                f"xtuner's compile-friendly chunk_kda does not support {unsupported!r}; use "
                "fla.ops.kda.chunk_kda directly."
            )
    if cu_seqlens is not None and initial_state is not None and initial_state.shape[0] != len(cu_seqlens) - 1:
        raise ValueError(
            f"The number of initial states is expected to be equal to the number of input sequences, "
            f"i.e., {len(cu_seqlens) - 1} rather than {initial_state.shape[0]}."
        )
    if scale is None:
        scale = q.shape[-1] ** -0.5
    return ChunkKDAFunction.apply(
        q,
        k,
        v,
        g,
        beta,
        scale,
        cu_seqlens,
        cu_seqlens_cpu,
        safe_gate,
        lower_bound,
        transpose_state_layout,
        initial_state,
        output_final_state,
    )
