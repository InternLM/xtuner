"""Compatibility helpers for flash-linear-attention (FLA) 0.4.2 and 0.5.2.

XTuner vendors FLA-derived kernels under ``xtuner/v1/ops`` that call into installed FLA Python
wrappers and Triton kernels. FLA 0.5.2 renamed the state-layout flag
(``transpose_state_layout`` -> ``state_v_first``) and split the query/value head counts into the
``H``/``HV`` constexprs, so this module centralizes that adaptation for ``xtuner/v1/ops/kda`` and
``xtuner/v1/ops/gated_deltanet``.

Every other keyword XTuner passes is accepted unchanged by both supported versions. Unknown
signatures raise instead of silently dropping the flag, so a future FLA rename fails loudly at the
call site rather than changing numerics.
"""

from __future__ import annotations

import inspect
import threading
from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import Any, ClassVar

import torch

from xtuner.v1.ops.base import OptionalDep


_FLA_UTILS_DEP = OptionalDep("fla.utils", install_hint="pip install flash-linear-attention")
_FLA_TILELANG_GUARDS_INSTALLED = False
_FLA_TILELANG_GUARDS_LOCK = threading.Lock()


def use_cuda_graph() -> bool:
    # FLA 0.5.2 移除了全局 USE_CUDA_GRAPH 开关；仅在私有内核访问时经 OptionalDep 读取
    if _FLA_UTILS_DEP.is_available():
        return bool(getattr(_FLA_UTILS_DEP.require(), "USE_CUDA_GRAPH", False))
    return False


def fla_state_layout_kwargs(
    func: Callable,
    transpose_state_layout: bool,
    *,
    q: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
) -> dict[str, bool | int]:
    """Translate XTuner's state-layout flag to the installed FLA API of
    ``func``.

    ``func`` must be the FLA callable itself: passing one of XTuner's own functions whose
    signature happens to contain ``transpose_state_layout`` would silently produce the FLA 0.4.2
    form without adapting anything.

    Args:
        func (Callable): FLA Python wrapper or Triton kernel whose signature is inspected.
        transpose_state_layout (bool): Whether XTuner uses the ``[N, H, V, K]`` state layout.
        q (torch.Tensor | None): Query-side tensor of shape ``[B, T, H, K]``. Only required when
            ``func`` is a Triton kernel that takes the query-head count ``H``.
        v (torch.Tensor | None): Value-side tensor of shape ``[B, T, HV, V]``. Only required when
            ``func`` is a Triton kernel that models grouped value attention with ``HV``.

    Returns:
        dict[str, bool | int]: Keyword arguments using the API contract of ``func``.
    """
    parameters = _signature_parameters(func)

    # FLA 0.5.2 Python wrappers renamed the layout flag to ``state_v_first``.
    if "state_v_first" in parameters:
        return {"state_v_first": transpose_state_layout}

    # FLA 0.5.2 Triton kernels use uppercase constexprs and model grouped value attention with a
    # separate value-head count. ``merge_fwd_bwd_kernel`` is the exception and only takes ``HV``.
    if "STATE_V_FIRST" in parameters:
        kwargs: dict[str, bool | int] = {"HV": _head_count(v, "v"), "STATE_V_FIRST": transpose_state_layout}
        if "H" in parameters:
            kwargs["H"] = _head_count(q, "q")
        return kwargs

    # FLA 0.4.2 Triton kernels use ``TRANSPOSE_STATE`` and the query-head count ``H``.
    if "TRANSPOSE_STATE" in parameters:
        kwargs = {"TRANSPOSE_STATE": transpose_state_layout}
        if "H" in parameters:
            kwargs["H"] = _head_count(q, "q")
        return kwargs

    # FLA 0.4.2 Python wrappers use the lowercase flag. Some internal functions additionally expose
    # ``use_exp2``; XTuner's KDA gates always use exp2, so enable it when the install accepts it.
    if "transpose_state_layout" in parameters:
        kwargs = {"transpose_state_layout": transpose_state_layout}
        if "use_exp2" in parameters:
            kwargs["use_exp2"] = True
        return kwargs

    raise _unsupported_installation_error(func)


def _head_count(tensor: torch.Tensor | None, name: str) -> int:
    if tensor is None:
        raise TypeError(f"fla_state_layout_kwargs needs `{name}=` to pass the head count to this FLA Triton kernel")
    return tensor.shape[-2]


def _unwrap_triton(func: Callable) -> Callable:
    # ``@triton.heuristics`` / ``@triton.autotune`` / ``@triton.jit`` wrappers are not plain
    # callables, so ``inspect.signature`` on them raises TypeError. Unwrap the ``.fn`` chain down to
    # the underlying Python function, which carries the constexpr names used for branching above.
    fn = func
    while hasattr(fn, "fn"):
        fn = fn.fn
    return fn


@lru_cache(maxsize=None)
def _signature_parameters(func: Callable) -> Mapping[str, inspect.Parameter]:
    # The callables are module-level FLA objects, so caching by identity is safe; this keeps the
    # per-layer signature probe (and the ``.fn`` unwrap) off the training hot path.
    return inspect.signature(_unwrap_triton(func)).parameters


def _unsupported_installation_error(func: Callable) -> TypeError:
    try:
        import fla

        version = getattr(fla, "__version__", "") or "<unknown>"
    except ImportError:
        version = "<unknown>"
    return TypeError(
        f"{_unwrap_triton(func).__name__} uses none of the state-layout APIs known to xtuner's "
        f"FLA compat layer; installed flash-linear-attention version: {version}, "
        "supported: 0.4.2, 0.5.2"
    )


def _is_strict_ieee_fp32(q: Any) -> bool:
    return isinstance(q, torch.Tensor) and q.dtype == torch.float32 and not bool(torch.backends.cuda.matmul.allow_tf32)


def _prepare_varlen_chunk_pairs(
    cu_seqlens: torch.Tensor,
    chunk_size: int,
    chunk_indices: torch.Tensor | None,
) -> tuple[list[int], list[tuple[int, int]]]:
    cu_list = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
    if chunk_indices is not None:
        pairs = [(int(row[0]), int(row[1])) for row in chunk_indices.detach().cpu().tolist()]
    else:
        pairs = [
            (seq_idx, chunk_idx)
            for seq_idx in range(len(cu_list) - 1)
            for chunk_idx in range((cu_list[seq_idx + 1] - cu_list[seq_idx] + chunk_size - 1) // chunk_size)
        ]
    return cu_list, pairs


def _kda_bwd_wy_dqkg_block(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    vn_c: torch.Tensor,
    g_c: torch.Tensor,
    beta_c: torch.Tensor,
    a_c_t: torch.Tensor,
    h_vk: torch.Tensor,
    dh_vk: torch.Tensor,
    do_c: torch.Tensor,
    dv_c: torch.Tensor,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact IEEE FP32 block math matching
    ``chunk_kda_bwd_kernel_wy_dqkg_fused``."""
    chunk_len = q_c.shape[-2]
    b_dgk = (h_vk * dh_vk).sum(dim=-2)
    b_dq = torch.matmul(do_c, h_vk)
    b_dk = torch.matmul(vn_c, dh_vk)
    b_dw = -torch.matmul(dv_c, h_vk)

    b_dA = torch.matmul(dv_c, v_c.transpose(-1, -2))
    b_dvb = torch.matmul(a_c_t, dv_c)
    b_dv2 = b_dvb * beta_c.unsqueeze(-1)
    b_db = (b_dvb * v_c).sum(dim=-1)

    gn = g_c[..., -1, :]
    gk_exp = torch.exp2(g_c)
    gb = gk_exp * beta_c.unsqueeze(-1)
    b_dgk = b_dgk * torch.exp2(gn)
    b_dq = b_dq * gk_exp * scale
    b_dk = b_dk * torch.exp2(gn.unsqueeze(-2) - g_c)
    b_kg = k_c * gk_exp

    b_dA = b_dA + torch.matmul(b_dw, b_kg.transpose(-1, -2))
    b_dkgb = torch.matmul(a_c_t, b_dw)
    b_db = b_db + (b_dkgb * b_kg).sum(dim=-1)

    b_kdk = k_c * b_dk
    b_dgk = b_dgk + b_kdk.sum(dim=-2)
    b_dg = q_c * b_dq - b_kdk + b_kg * b_dkgb * beta_c.unsqueeze(-1)
    b_dg[..., -1, :] = b_dg[..., -1, :] + b_dgk
    b_dk = b_dk + b_dkgb * gb

    tril_strict = torch.tril(torch.ones((chunk_len, chunk_len), dtype=torch.bool, device=q_c.device), diagonal=-1)
    b_dA = torch.where(tril_strict, b_dA * beta_c.unsqueeze(-2), 0.0)
    b_dA = torch.matmul(b_dA, a_c_t)
    b_dA = torch.matmul(a_c_t, b_dA)
    b_dA = torch.where(tril_strict, -b_dA, 0.0)
    return b_dq, b_dk, b_dv2, b_db, b_dg, b_dA


def _pytorch_chunk_kda_bwd_wy_dqkg_fused(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    A: torch.Tensor,
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch IEEE FP32 implementation of FLA's
    ``chunk_kda_bwd_wy_dqkg_fused``."""
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size
    if scale is None:
        scale = K**-0.5

    dq = torch.empty((B, T, HV, K), dtype=torch.float32, device=q.device)
    dk = torch.empty((B, T, HV, K), dtype=torch.float32, device=q.device)
    dv2 = torch.empty_like(v)
    db = torch.empty_like(beta, dtype=torch.float32)
    dg = torch.empty_like(g, dtype=torch.float32)
    dA = torch.zeros_like(A, dtype=torch.float32)
    if T == 0:
        return dq, dk, dv2, db, dg, dA

    group = HV // H
    q_f = q.float() if group == 1 else q.float().repeat_interleave(group, dim=2)
    k_f = k.float() if group == 1 else k.float().repeat_interleave(group, dim=2)
    v_f = v.float()
    vn_f = v_new.float()
    g_f = g.float()
    beta_f = beta.float()
    a_f = A.float()
    do_f = do.float()
    dv_f = dv.float()

    h_chunks = h.reshape(-1, HV, h.shape[-2], h.shape[-1]).float()
    dh_chunks = dh.reshape(-1, HV, dh.shape[-2], dh.shape[-1]).float()
    if not state_v_first:
        h_chunks = h_chunks.transpose(-1, -2)
        dh_chunks = dh_chunks.transpose(-1, -2)

    if cu_seqlens is None:
        nt = (T + BT - 1) // BT
        h_b = h_chunks.reshape(B, nt, HV, V, K)
        dh_b = dh_chunks.reshape(B, nt, HV, V, K)
        n_full = T // BT
        t_full = n_full * BT
        if n_full > 0:
            q_full = q_f[:, :t_full].reshape(B, n_full, BT, HV, K).permute(0, 1, 3, 2, 4)
            k_full = k_f[:, :t_full].reshape(B, n_full, BT, HV, K).permute(0, 1, 3, 2, 4)
            v_full = v_f[:, :t_full].reshape(B, n_full, BT, HV, V).permute(0, 1, 3, 2, 4)
            vn_full = vn_f[:, :t_full].reshape(B, n_full, BT, HV, V).permute(0, 1, 3, 2, 4)
            g_full = g_f[:, :t_full].reshape(B, n_full, BT, HV, K).permute(0, 1, 3, 2, 4)
            beta_full = beta_f[:, :t_full].reshape(B, n_full, BT, HV).permute(0, 1, 3, 2)
            a_full_t = a_f[:, :t_full].reshape(B, n_full, BT, HV, BT).permute(0, 1, 3, 4, 2)
            do_full = do_f[:, :t_full].reshape(B, n_full, BT, HV, V).permute(0, 1, 3, 2, 4)
            dv_full = dv_f[:, :t_full].reshape(B, n_full, BT, HV, V).permute(0, 1, 3, 2, 4)
            o_dq, o_dk, o_dv2, o_db, o_dg, o_dA = _kda_bwd_wy_dqkg_block(
                q_full,
                k_full,
                v_full,
                vn_full,
                g_full,
                beta_full,
                a_full_t,
                h_b[:, :n_full],
                dh_b[:, :n_full],
                do_full,
                dv_full,
                scale,
            )
            dq[:, :t_full] = o_dq.permute(0, 1, 3, 2, 4).reshape(B, t_full, HV, K)
            dk[:, :t_full] = o_dk.permute(0, 1, 3, 2, 4).reshape(B, t_full, HV, K)
            dv2[:, :t_full] = o_dv2.permute(0, 1, 3, 2, 4).reshape(B, t_full, HV, V).to(v.dtype)
            db[:, :t_full] = o_db.permute(0, 1, 3, 2).reshape(B, t_full, HV)
            dg[:, :t_full] = o_dg.permute(0, 1, 3, 2, 4).reshape(B, t_full, HV, K)
            dA[:, :t_full] = o_dA.permute(0, 1, 3, 2, 4).reshape(B, t_full, HV, BT)

        rem = T - t_full
        if rem > 0:
            o_dq, o_dk, o_dv2, o_db, o_dg, o_dA = _kda_bwd_wy_dqkg_block(
                q_f[:, t_full:].transpose(1, 2),
                k_f[:, t_full:].transpose(1, 2),
                v_f[:, t_full:].transpose(1, 2),
                vn_f[:, t_full:].transpose(1, 2),
                g_f[:, t_full:].transpose(1, 2),
                beta_f[:, t_full:].transpose(1, 2),
                a_f[:, t_full:, :, :rem].permute(0, 2, 3, 1),
                h_b[:, n_full],
                dh_b[:, n_full],
                do_f[:, t_full:].transpose(1, 2),
                dv_f[:, t_full:].transpose(1, 2),
                scale,
            )
            dq[:, t_full:] = o_dq.transpose(1, 2)
            dk[:, t_full:] = o_dk.transpose(1, 2)
            dv2[:, t_full:] = o_dv2.transpose(1, 2).to(v.dtype)
            db[:, t_full:] = o_db.transpose(1, 2)
            dg[:, t_full:] = o_dg.transpose(1, 2)
            dA[:, t_full:, :, :rem] = o_dA.permute(0, 2, 1, 3)
        return dq, dk, dv2, db, dg, dA

    cu_list, chunk_pairs = _prepare_varlen_chunk_pairs(cu_seqlens, BT, chunk_indices)
    for i_tg, (seq_idx, chunk_idx) in enumerate(chunk_pairs):
        bos = cu_list[seq_idx]
        eos = cu_list[seq_idx + 1]
        start = bos + chunk_idx * BT
        end = min(eos, start + BT)
        chunk_len = end - start
        if chunk_len <= 0:
            continue
        sl = slice(start, end)
        o_dq, o_dk, o_dv2, o_db, o_dg, o_dA = _kda_bwd_wy_dqkg_block(
            q_f[0, sl].transpose(0, 1),
            k_f[0, sl].transpose(0, 1),
            v_f[0, sl].transpose(0, 1),
            vn_f[0, sl].transpose(0, 1),
            g_f[0, sl].transpose(0, 1),
            beta_f[0, sl].transpose(0, 1),
            a_f[0, sl, :, :chunk_len].permute(1, 2, 0),
            h_chunks[i_tg],
            dh_chunks[i_tg],
            do_f[0, sl].transpose(0, 1),
            dv_f[0, sl].transpose(0, 1),
            scale,
        )
        dq[0, sl] = o_dq.transpose(0, 1)
        dk[0, sl] = o_dk.transpose(0, 1)
        dv2[0, sl] = o_dv2.transpose(0, 1).to(v.dtype)
        db[0, sl] = o_db.transpose(0, 1)
        dg[0, sl] = o_dg.transpose(0, 1)
        dA[0, sl, :, :chunk_len] = o_dA.permute(1, 0, 2)
    return dq, dk, dv2, db, dg, dA


def _common_bwd_dqkwg_block(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    v_c: torch.Tensor,
    do_c: torch.Tensor,
    h_vk: torch.Tensor,
    dh_vk: torch.Tensor,
    *,
    dv_c: torch.Tensor | None,
    g_c: torch.Tensor | None,
    g_gamma_c: torch.Tensor | None,
    scale: float,
    compute_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Exact IEEE FP32 block math matching ``chunk_bwd_kernel_dqkwg``."""
    chunk_len = q_c.shape[-2]
    b_ds = torch.matmul(do_c, v_c.transpose(-1, -2))
    b_dq = torch.matmul(do_c, h_vk)
    b_dk = torch.matmul(v_c, dh_vk)
    b_dw = -torch.matmul(dv_c, h_vk) if (compute_dw and dv_c is not None) else None

    tril_incl = torch.tril(torch.ones((chunk_len, chunk_len), dtype=torch.bool, device=q_c.device), diagonal=0)
    b_dg: torch.Tensor | None = None

    if g_c is not None:
        b_g_last = g_c[..., -1]
        b_dg_last = (h_vk * dh_vk).sum(dim=(-2, -1)) * torch.exp2(b_g_last)
        b_dq = b_dq * torch.exp2(g_c).unsqueeze(-1) * scale
        b_dk = b_dk * torch.exp2(b_g_last.unsqueeze(-1) - g_c).unsqueeze(-1)
        b_dg_last = b_dg_last + (b_dk * k_c).sum(dim=(-2, -1))

        # 对角项 i == j 的 exp2(g_i - g_i) = 1 与 g 无关，在 b_dg 中代数相消；
        # 强衰减头下先并入 b_dq/b_dk 再相减会引发 FP32 灾难性抵消，故仅用严格下三角求 b_dg，再加回对角项到 b_dq/b_dk。
        tril_strict = torch.tril(torch.ones((chunk_len, chunk_len), dtype=torch.bool, device=q_c.device), diagonal=-1)
        g_diff = torch.where(tril_strict, g_c.unsqueeze(-1) - g_c.unsqueeze(-2), 0.0)
        b_ds_strict = torch.where(tril_strict, b_ds * torch.exp2(g_diff), 0.0) * scale
        b_dq = b_dq + torch.matmul(b_ds_strict, k_c)
        b_dk = b_dk + torch.matmul(b_ds_strict.transpose(-1, -2), q_c)

        b_dg = (b_dq * q_c).sum(dim=-1) - (b_dk * k_c).sum(dim=-1)
        b_dg[..., -1] = b_dg[..., -1] + b_dg_last
        b_ds_diag = (torch.diagonal(b_ds, dim1=-2, dim2=-1) * scale).unsqueeze(-1)
        b_dq = b_dq + b_ds_diag * k_c
        b_dk = b_dk + b_ds_diag * q_c
    elif g_gamma_c is not None:
        pos = torch.arange(1, chunk_len + 1, device=q_c.device, dtype=torch.float32)
        b_g = g_gamma_c.unsqueeze(-1) * pos
        b_g_last = g_gamma_c * float(chunk_len)
        b_dq = b_dq * torch.exp2(b_g).unsqueeze(-1) * scale
        b_dk = b_dk * torch.exp2(b_g_last.unsqueeze(-1) - b_g).unsqueeze(-1)
        g_diff = torch.where(tril_incl, b_g.unsqueeze(-1) - b_g.unsqueeze(-2), 0.0)
        b_ds_scaled = torch.where(tril_incl, b_ds * torch.exp2(g_diff), 0.0) * scale
        b_dq = b_dq + torch.matmul(b_ds_scaled, k_c)
        b_dk = b_dk + torch.matmul(b_ds_scaled.transpose(-1, -2), q_c)
    else:
        b_ds_masked = torch.where(tril_incl, b_ds, 0.0)
        b_dq = (b_dq + torch.matmul(b_ds_masked, k_c)) * scale
        b_dk = b_dk + torch.matmul(b_ds_masked.transpose(-1, -2), q_c) * scale

    return b_dq, b_dk, b_dw, b_dg


def _pytorch_chunk_bwd_dqkwg(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Pure-PyTorch IEEE FP32 implementation of FLA's ``chunk_bwd_dqkwg``."""
    B, T, H, K = k.shape
    HV, V = v.shape[2], v.shape[-1]
    BT = chunk_size
    if scale is None:
        scale = K**-0.5
    compute_dw = w is not None
    if compute_dw and dv is None:
        raise ValueError("chunk_bwd_dqkwg requires `dv` when `w` is provided")

    dq_hv = torch.empty((B, T, HV, K), dtype=torch.float32, device=q.device)
    dk_hv = torch.empty((B, T, HV, K), dtype=torch.float32, device=k.device)
    dw = torch.empty_like(w, dtype=torch.float32) if w is not None else None
    dg = torch.empty(g.shape, dtype=torch.float32, device=g.device) if g is not None else None
    if T == 0:
        dq_out = dq_hv.view(B, T, H, HV // H, K).sum(dim=3) if H != HV else dq_hv
        dk_out = dk_hv.view(B, T, H, HV // H, K).sum(dim=3) if H != HV else dk_hv
        return (
            dq_out.to(q.dtype),
            dk_out.to(k.dtype),
            (dw.to(w.dtype) if (dw is not None and w is not None) else None),
            dg,
        )

    group = HV // H
    q_f = q.float() if group == 1 else q.float().repeat_interleave(group, dim=2)
    k_f = k.float() if group == 1 else k.float().repeat_interleave(group, dim=2)
    v_f = v.float()
    do_f = do.float()
    dv_f = dv.float() if (compute_dw and dv is not None) else None
    g_f = g.float() if g is not None else None
    g_gamma_f = g_gamma.float() if g_gamma is not None else None

    h_chunks = h.reshape(-1, HV, h.shape[-2], h.shape[-1]).float()
    dh_chunks = dh.reshape(-1, HV, dh.shape[-2], dh.shape[-1]).float()
    if not state_v_first:
        h_chunks = h_chunks.transpose(-1, -2)
        dh_chunks = dh_chunks.transpose(-1, -2)

    if cu_seqlens is None:
        nt = (T + BT - 1) // BT
        h_b = h_chunks.reshape(B, nt, HV, V, K)
        dh_b = dh_chunks.reshape(B, nt, HV, V, K)
        n_full = T // BT
        t_full = n_full * BT
        if n_full > 0:
            q_full = q_f[:, :t_full].reshape(B, n_full, BT, HV, K).permute(0, 1, 3, 2, 4)
            k_full = k_f[:, :t_full].reshape(B, n_full, BT, HV, K).permute(0, 1, 3, 2, 4)
            v_full = v_f[:, :t_full].reshape(B, n_full, BT, HV, V).permute(0, 1, 3, 2, 4)
            do_full = do_f[:, :t_full].reshape(B, n_full, BT, HV, V).permute(0, 1, 3, 2, 4)
            dv_full = (
                dv_f[:, :t_full].reshape(B, n_full, BT, HV, V).permute(0, 1, 3, 2, 4) if dv_f is not None else None
            )
            g_full = g_f[:, :t_full].reshape(B, n_full, BT, HV).permute(0, 1, 3, 2) if g_f is not None else None
            o_dq, o_dk, o_dw, o_dg = _common_bwd_dqkwg_block(
                q_full,
                k_full,
                v_full,
                do_full,
                h_b[:, :n_full],
                dh_b[:, :n_full],
                dv_c=dv_full,
                g_c=g_full,
                g_gamma_c=g_gamma_f,
                scale=scale,
                compute_dw=compute_dw,
            )
            dq_hv[:, :t_full] = o_dq.permute(0, 1, 3, 2, 4).reshape(B, t_full, HV, K)
            dk_hv[:, :t_full] = o_dk.permute(0, 1, 3, 2, 4).reshape(B, t_full, HV, K)
            if dw is not None and o_dw is not None:
                dw[:, :t_full] = o_dw.permute(0, 1, 3, 2, 4).reshape(B, t_full, HV, K)
            if dg is not None and o_dg is not None:
                dg[:, :t_full] = o_dg.permute(0, 1, 3, 2).reshape(B, t_full, HV)

        rem = T - t_full
        if rem > 0:
            o_dq, o_dk, o_dw, o_dg = _common_bwd_dqkwg_block(
                q_f[:, t_full:].transpose(1, 2),
                k_f[:, t_full:].transpose(1, 2),
                v_f[:, t_full:].transpose(1, 2),
                do_f[:, t_full:].transpose(1, 2),
                h_b[:, n_full],
                dh_b[:, n_full],
                dv_c=dv_f[:, t_full:].transpose(1, 2) if dv_f is not None else None,
                g_c=g_f[:, t_full:].transpose(1, 2) if g_f is not None else None,
                g_gamma_c=g_gamma_f,
                scale=scale,
                compute_dw=compute_dw,
            )
            dq_hv[:, t_full:] = o_dq.transpose(1, 2)
            dk_hv[:, t_full:] = o_dk.transpose(1, 2)
            if dw is not None and o_dw is not None:
                dw[:, t_full:] = o_dw.transpose(1, 2)
            if dg is not None and o_dg is not None:
                dg[:, t_full:] = o_dg.transpose(1, 2)
    else:
        cu_list, chunk_pairs = _prepare_varlen_chunk_pairs(cu_seqlens, BT, chunk_indices)
        for i_tg, (seq_idx, chunk_idx) in enumerate(chunk_pairs):
            bos = cu_list[seq_idx]
            eos = cu_list[seq_idx + 1]
            start = bos + chunk_idx * BT
            end = min(eos, start + BT)
            if end <= start:
                continue
            sl = slice(start, end)
            o_dq, o_dk, o_dw, o_dg = _common_bwd_dqkwg_block(
                q_f[0, sl].transpose(0, 1),
                k_f[0, sl].transpose(0, 1),
                v_f[0, sl].transpose(0, 1),
                do_f[0, sl].transpose(0, 1),
                h_chunks[i_tg],
                dh_chunks[i_tg],
                dv_c=dv_f[0, sl].transpose(0, 1) if dv_f is not None else None,
                g_c=g_f[0, sl].transpose(0, 1) if g_f is not None else None,
                g_gamma_c=g_gamma_f,
                scale=scale,
                compute_dw=compute_dw,
            )
            dq_hv[0, sl] = o_dq.transpose(0, 1)
            dk_hv[0, sl] = o_dk.transpose(0, 1)
            if dw is not None and o_dw is not None:
                dw[0, sl] = o_dw.transpose(0, 1)
            if dg is not None and o_dg is not None:
                dg[0, sl] = o_dg.transpose(0, 1)

    if H != HV:
        dq_out = dq_hv.view(B, T, H, group, K).sum(dim=3)
        dk_out = dk_hv.view(B, T, H, group, K).sum(dim=3)
    else:
        dq_out, dk_out = dq_hv, dk_hv
    dw_out = dw.to(w.dtype) if (dw is not None and w is not None) else None
    return dq_out.to(q.dtype), dk_out.to(k.dtype), dw_out, dg


def _wrap_kda_tilelang_verifier(kda_tilelang_cls: type[Any]) -> None:
    orig_verifier = getattr(kda_tilelang_cls, "chunk_kda_bwd_wy_dqkg_fused_verifier", None)
    if orig_verifier is None or getattr(orig_verifier, "_xtuner_tilelang_guarded", False):
        return

    def _guarded_kda_verifier(self: Any, *args: Any, **kwargs: Any) -> tuple[bool, str | None]:
        q = args[0] if len(args) > 0 else kwargs.get("q")
        k = args[1] if len(args) > 1 else kwargs.get("k")
        v = args[2] if len(args) > 2 else kwargs.get("v")
        # 16-bit 且 min(K, V) <= 16 时 TileLang 32B 共享内存排布冲突，回退 Triton
        if (
            isinstance(q, torch.Tensor)
            and isinstance(k, torch.Tensor)
            and isinstance(v, torch.Tensor)
            and q.dtype in (torch.float16, torch.bfloat16)
            and (k.shape[-1] <= 16 or v.shape[-1] <= 16)
        ):
            return (
                False,
                "FLA 0.5.2 KDATileLangBackend hits TileLang LayoutInference conflict "
                "on 16-bit K/V <= 16; fall back to Triton",
            )
        # 严守 IEEE FP32 契约：禁用 TF32 时拒绝把 FP32 GEMM 硬编译为 TF32 MMA 的 TileLang 后端
        if _is_strict_ieee_fp32(q):
            return (
                False,
                "FLA 0.5.2 KDATileLangBackend lowers FP32 GEMMs to hardcoded TF32 MMA; require IEEE FP32",
            )
        return orig_verifier(self, *args, **kwargs)

    _guarded_kda_verifier._xtuner_tilelang_guarded = True  # type: ignore[attr-defined]
    _guarded_kda_verifier._xtuner_orig_verifier = orig_verifier  # type: ignore[attr-defined]
    kda_tilelang_cls.chunk_kda_bwd_wy_dqkg_fused_verifier = _guarded_kda_verifier


def _wrap_common_tilelang_verifier(common_tilelang_cls: type[Any]) -> None:
    orig_verifier = getattr(common_tilelang_cls, "chunk_bwd_dqkwg_verifier", None)
    if orig_verifier is None or getattr(orig_verifier, "_xtuner_tilelang_guarded", False):
        return

    def _guarded_common_verifier(self: Any, *args: Any, **kwargs: Any) -> tuple[bool, str | None]:
        q = args[0] if len(args) > 0 else kwargs.get("q")
        # 严守 IEEE FP32 契约：禁用 TF32 时拒绝硬编码 TF32 MMA 的 TileLang 后端
        if _is_strict_ieee_fp32(q):
            return (
                False,
                "FLA 0.5.2 TileLangBackend lowers FP32 GEMMs to hardcoded TF32 MMA; require IEEE FP32",
            )
        return orig_verifier(self, *args, **kwargs)

    _guarded_common_verifier._xtuner_tilelang_guarded = True  # type: ignore[attr-defined]
    _guarded_common_verifier._xtuner_orig_verifier = orig_verifier  # type: ignore[attr-defined]
    common_tilelang_cls.chunk_bwd_dqkwg_verifier = _guarded_common_verifier


def _make_ieee_fp32_kda_backend(base_backend_cls: type) -> Any:
    class _XTunerIEEEFP32KDABackend(base_backend_cls):
        backend_type: ClassVar[str] = "xtuner_ieee_fp32_kda"
        default_enable: ClassVar[bool] = True
        priority: ClassVar[int] = 1

        @classmethod
        def is_available(cls) -> bool:
            return True

        @classmethod
        def is_enabled(cls) -> bool:
            return True

        def chunk_kda_bwd_wy_dqkg_fused_verifier(self, *args: Any, **kwargs: Any) -> tuple[bool, str | None]:
            q = args[0] if len(args) > 0 else kwargs.get("q")
            if _is_strict_ieee_fp32(q):
                return True, None
            return False, "only active for IEEE FP32 with TF32 disabled"

        def chunk_kda_bwd_wy_dqkg_fused(
            self,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            v_new: torch.Tensor,
            g: torch.Tensor,
            beta: torch.Tensor,
            A: torch.Tensor,
            h: torch.Tensor,
            do: torch.Tensor,
            dh: torch.Tensor,
            dv: torch.Tensor,
            scale: float | None = None,
            state_v_first: bool = False,
            cu_seqlens: torch.LongTensor | None = None,
            chunk_size: int = 64,
            chunk_indices: torch.LongTensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            return _pytorch_chunk_kda_bwd_wy_dqkg_fused(
                q=q,
                k=k,
                v=v,
                v_new=v_new,
                g=g,
                beta=beta,
                A=A,
                h=h,
                do=do,
                dh=dh,
                dv=dv,
                scale=scale,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                chunk_indices=chunk_indices,
            )

    return _XTunerIEEEFP32KDABackend()


def _make_ieee_fp32_common_backend(base_backend_cls: type) -> Any:
    class _XTunerIEEEFP32CommonBackend(base_backend_cls):
        backend_type: ClassVar[str] = "xtuner_ieee_fp32_common"
        default_enable: ClassVar[bool] = True
        priority: ClassVar[int] = 1

        @classmethod
        def is_available(cls) -> bool:
            return True

        @classmethod
        def is_enabled(cls) -> bool:
            return True

        def chunk_bwd_dqkwg_verifier(self, *args: Any, **kwargs: Any) -> tuple[bool, str | None]:
            q = args[0] if len(args) > 0 else kwargs.get("q")
            if _is_strict_ieee_fp32(q):
                return True, None
            return False, "only active for IEEE FP32 with TF32 disabled"

        def chunk_bwd_dqkwg(
            self,
            q: torch.Tensor,
            k: torch.Tensor,
            v: torch.Tensor,
            do: torch.Tensor,
            h: torch.Tensor,
            dh: torch.Tensor,
            w: torch.Tensor | None = None,
            g: torch.Tensor | None = None,
            g_gamma: torch.Tensor | None = None,
            dv: torch.Tensor | None = None,
            scale: float | None = None,
            state_v_first: bool = False,
            cu_seqlens: torch.LongTensor | None = None,
            chunk_size: int = 64,
            chunk_indices: torch.LongTensor | None = None,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
            return _pytorch_chunk_bwd_dqkwg(
                q=q,
                k=k,
                v=v,
                do=do,
                h=h,
                dh=dh,
                w=w,
                g=g,
                g_gamma=g_gamma,
                dv=dv,
                scale=scale,
                state_v_first=state_v_first,
                cu_seqlens=cu_seqlens,
                chunk_size=chunk_size,
                chunk_indices=chunk_indices,
            )

    return _XTunerIEEEFP32CommonBackend()


def install_fla_tilelang_guards() -> None:
    """Idempotently guard FLA 0.5.2 TileLang backends and register exact IEEE
    FP32 fallbacks.

    Guards two real hardware/math contracts while keeping production 16-bit ``K, V > 16`` kernels
    100% on TileLang:
      1. Reject 16-bit ``min(K, V) <= 16`` in ``KDATileLangBackend`` (avoids 32B shared-memory
         TileLang ``LayoutInference`` conflict; falls back to Triton).
      2. Enforce IEEE FP32 when ``allow_tf32=False`` by rejecting TileLang's hardcoded TF32 MMA
         lowering and dispatching ``chunk_kda_bwd_wy_dqkg_fused`` and ``chunk_bwd_dqkwg`` to exact
         pure-PyTorch FP32 ``torch.matmul`` backends with zero Triton compilation overhead.

    Safe no-op when ``fla`` is not installed or is an older release without ``fla.ops.backends``.
    """
    global _FLA_TILELANG_GUARDS_INSTALLED
    if _FLA_TILELANG_GUARDS_INSTALLED:
        return
    with _FLA_TILELANG_GUARDS_LOCK:
        if _FLA_TILELANG_GUARDS_INSTALLED:
            return
        try:
            from fla.ops.backends import BackendRegistry, BaseBackend
        except ImportError:
            return

        BackendRegistry.ensure_initialized("kda")
        BackendRegistry.ensure_initialized("common")

        try:
            from fla.ops.kda.backends import kda_registry
            from fla.ops.kda.backends.tilelang import KDATileLangBackend
        except ImportError:
            kda_registry = None
            KDATileLangBackend = None

        if KDATileLangBackend is not None:
            _wrap_kda_tilelang_verifier(KDATileLangBackend)
        if kda_registry is not None and "xtuner_ieee_fp32_kda" not in kda_registry._backends:
            kda_registry.register(_make_ieee_fp32_kda_backend(BaseBackend))

        try:
            from fla.ops.common.backends import common_registry
            from fla.ops.common.backends.tilelang import TileLangBackend
        except ImportError:
            common_registry = None
            TileLangBackend = None

        if TileLangBackend is not None:
            _wrap_common_tilelang_verifier(TileLangBackend)
        if common_registry is not None and "xtuner_ieee_fp32_common" not in common_registry._backends:
            common_registry.register(_make_ieee_fp32_common_backend(BaseBackend))

        _FLA_TILELANG_GUARDS_INSTALLED = True
