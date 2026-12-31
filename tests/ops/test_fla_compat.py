"""FLA 0.5.2 TileLang 守卫与 IEEE FP32 纯 PyTorch 后端公开行为测试。

- TestFlaTileLangGuardsLifecycle
  - test_install_guards_is_idempotent_and_noop_without_fla
- TestFlaTileLangVerifiers
  - test_kda_tilelang_verifier_guards_small_16bit_and_strict_fp32
  - test_common_tilelang_verifier_guards_strict_fp32
- TestFlaIEEEFP32BackendNumericals
  - test_kda_bwd_wy_dqkg_fused_matches_fp64_autograd_reference
  - test_common_bwd_dqkwg_matches_fp64_autograd_reference
  - test_common_bwd_dqkwg_fast_decay_dg_matches_fp64  强衰减头（逐步 log2 门控 ∈ [-30,-20]、do~1e6）dq/dk/dg 与 FP64 oracle 相对误差 < 1e-5
- TestFlaDispatchRouting
  - test_backend_registry_routes_strict_fp32_to_xtuner_and_keeps_bf16_on_tilelang
"""

from __future__ import annotations

import builtins
import math
import sys
from typing import Any

import pytest
import torch

import xtuner.v1.ops.fla_compat as fla_compat_mod
from xtuner.v1.ops.fla_compat import install_fla_tilelang_guards


def _has_fla_v052_backends() -> bool:
    try:
        import fla.ops.backends  # noqa: F401
        import fla.ops.common.backends  # noqa: F401
        import fla.ops.kda.backends  # noqa: F401

        return True
    except ImportError:
        return False


_REQUIRES_FLA_052 = pytest.mark.skipif(not _has_fla_v052_backends(), reason="requires fla >= 0.5.2 backends")


def _make_lower_unit_a_inv(
    shape_prefix: tuple[int, ...], chunk_len: int, bt: int, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build random strictly lower-triangular ``A_raw`` and its inverse ``A_inv
    = (I + A_raw)^{-1}``."""
    raw = torch.randn(*shape_prefix, chunk_len, chunk_len, generator=gen, dtype=torch.float64) * 0.15
    raw = torch.tril(raw, diagonal=-1)
    eye = torch.eye(chunk_len, dtype=torch.float64)
    a_inv = torch.linalg.inv(eye + raw)
    a_padded = torch.zeros(*shape_prefix, chunk_len, bt, dtype=torch.float64)
    a_padded[..., :chunk_len] = a_inv
    return raw, a_padded


def _fp64_kda_wy_dqkg_autograd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_new: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    a_raw_chunks: list[tuple[int, int, int, torch.Tensor]],
    h: torch.Tensor,
    do: torch.Tensor,
    dh: torch.Tensor,
    dv: torch.Tensor,
    *,
    scale: float,
    state_v_first: bool,
    chunk_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Independent FP64 autograd oracle of KDA inter-chunk + WY forward
    equations."""
    B, T, H, _K = q.shape
    HV = v.shape[2]
    group = HV // H
    ln2 = math.log(2.0)

    q_hv = (q.double() if group == 1 else q.double().repeat_interleave(group, dim=2)).detach().requires_grad_(True)
    k_hv = (k.double() if group == 1 else k.double().repeat_interleave(group, dim=2)).detach().requires_grad_(True)
    v_64 = v.double().detach().requires_grad_(True)
    beta_64 = beta.double().detach().requires_grad_(True)
    # 传入 FLA 的 g 已乘 1/ln(2) 配合 exp2；以自然对数 g_nat = g * ln(2) 求导即与 FLA dg 同纲量
    g_nat = (g.double() * ln2).detach().requires_grad_(True)

    h_chunks = h.reshape(-1, HV, h.shape[-2], h.shape[-1]).double()
    dh_chunks = dh.reshape(-1, HV, dh.shape[-2], dh.shape[-1]).double()
    if state_v_first:
        h_chunks = h_chunks.transpose(-1, -2)
        dh_chunks = dh_chunks.transpose(-1, -2)

    a_raw_vars: list[tuple[int, int, int, torch.Tensor]] = []
    loss = torch.zeros((), dtype=torch.float64)
    for i_tg, (b_idx, start, end, raw_chunk) in enumerate(a_raw_chunks):
        chunk_len = end - start
        raw_var = raw_chunk.clone().detach().requires_grad_(True)
        a_raw_vars.append((b_idx, start, end, raw_var))
        eye = torch.eye(chunk_len, dtype=torch.float64)
        a_inv = torch.linalg.inv(eye + raw_var)  # [HV, L, L]

        q_c = q_hv[b_idx, start:end].transpose(0, 1)  # [HV, L, K]
        k_c = k_hv[b_idx, start:end].transpose(0, 1)
        v_c = v_64[b_idx, start:end].transpose(0, 1)
        vn_c = v_new[b_idx, start:end].double().transpose(0, 1)
        g_c = g_nat[b_idx, start:end].transpose(0, 1)
        beta_c = beta_64[b_idx, start:end].transpose(0, 1)
        do_c = do[b_idx, start:end].double().transpose(0, 1)
        dv_c = dv[b_idx, start:end].double().transpose(0, 1)
        h_c = h_chunks[i_tg]  # [HV, K, V]
        dh_c = dh_chunks[i_tg]  # [HV, K, V]

        gn = g_c[:, -1, :]  # [HV, K]
        u = torch.matmul(a_inv, v_c * beta_c.unsqueeze(-1))
        w = torch.matmul(a_inv, k_c * torch.exp(g_c) * beta_c.unsqueeze(-1))
        o_inter = torch.matmul(q_c * torch.exp(g_c), h_c) * scale
        kg_tail = k_c * torch.exp(gn.unsqueeze(-2) - g_c)
        h_next = h_c * torch.exp(gn).unsqueeze(-1) + torch.matmul(kg_tail.transpose(-1, -2), vn_c)
        v_corr = u - torch.matmul(w, h_c)
        loss = loss + (o_inter * do_c).sum() + (h_next * dh_c).sum() + (v_corr * dv_c).sum()

    grads = torch.autograd.grad(loss, [q_hv, k_hv, v_64, beta_64, g_nat, *[v_raw for *_, v_raw in a_raw_vars]])
    dq_ref, dk_ref, dv_ref, db_ref, dg_ref = grads[:5]
    dA_ref = torch.zeros((B, T, HV, chunk_size), dtype=torch.float64)
    for (b_idx, start, end, _), grad_raw in zip(a_raw_vars, grads[5:], strict=True):
        chunk_len = end - start
        tril_strict = torch.tril(torch.ones((chunk_len, chunk_len), dtype=torch.bool), diagonal=-1)
        dA_ref[b_idx, start:end, :, :chunk_len] = torch.where(tril_strict, grad_raw, 0.0).permute(1, 0, 2)
    return dq_ref, dk_ref, dv_ref, db_ref, dg_ref, dA_ref


def _fp64_common_dqkwg_autograd_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    *,
    w: torch.Tensor | None,
    g: torch.Tensor | None,
    g_gamma: torch.Tensor | None,
    dv: torch.Tensor | None,
    scale: float,
    state_v_first: bool,
    chunk_spans: list[tuple[int, int, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Independent FP64 autograd oracle of ``chunk_fwd_o`` + state update +
    delta-rule ``w`` term."""
    H = q.shape[2]
    HV = v.shape[2]
    group = HV // H
    ln2 = math.log(2.0)

    q_64 = q.double().detach().requires_grad_(True)
    k_64 = k.double().detach().requires_grad_(True)
    w_64 = w.double().detach().requires_grad_(True) if w is not None else None
    g_nat = (g.double() * ln2).detach().requires_grad_(True) if g is not None else None

    q_hv = q_64 if group == 1 else q_64.repeat_interleave(group, dim=2)
    k_hv = k_64 if group == 1 else k_64.repeat_interleave(group, dim=2)

    h_chunks = h.reshape(-1, HV, h.shape[-2], h.shape[-1]).double()
    dh_chunks = dh.reshape(-1, HV, dh.shape[-2], dh.shape[-1]).double()
    if state_v_first:
        h_chunks = h_chunks.transpose(-1, -2)
        dh_chunks = dh_chunks.transpose(-1, -2)

    loss = torch.zeros((), dtype=torch.float64)
    for i_tg, (b_idx, start, end) in enumerate(chunk_spans):
        chunk_len = end - start
        q_c = q_hv[b_idx, start:end].transpose(0, 1)  # [HV, L, K]
        k_c = k_hv[b_idx, start:end].transpose(0, 1)
        v_c = v[b_idx, start:end].double().transpose(0, 1)
        do_c = do[b_idx, start:end].double().transpose(0, 1)
        h_c = h_chunks[i_tg]  # [HV, K, V]
        dh_c = dh_chunks[i_tg]  # [HV, K, V]

        tril_incl = torch.tril(torch.ones((chunk_len, chunk_len), dtype=torch.bool), diagonal=0)
        qk = torch.matmul(q_c, k_c.transpose(-1, -2))
        if g_nat is not None:
            g_c = g_nat[b_idx, start:end].transpose(0, 1)  # [HV, L]
            g_last = g_c[:, -1]
            g_diff = torch.where(tril_incl, g_c.unsqueeze(-1) - g_c.unsqueeze(-2), 0.0)
            a_intra = torch.where(tril_incl, qk * torch.exp(g_diff), 0.0)
            o_c = (torch.matmul(q_c * torch.exp(g_c).unsqueeze(-1), h_c) + torch.matmul(a_intra, v_c)) * scale
            h_next = h_c * torch.exp(g_last)[:, None, None] + torch.matmul(
                (k_c * torch.exp(g_last.unsqueeze(-1) - g_c).unsqueeze(-1)).transpose(-1, -2), v_c
            )
        elif g_gamma is not None:
            pos = torch.arange(1, chunk_len + 1, dtype=torch.float64)
            g_c = g_gamma.double().unsqueeze(-1) * ln2 * pos
            g_last = g_gamma.double() * ln2 * float(chunk_len)
            g_diff = torch.where(tril_incl, g_c.unsqueeze(-1) - g_c.unsqueeze(-2), 0.0)
            a_intra = torch.where(tril_incl, qk * torch.exp(g_diff), 0.0)
            o_c = (torch.matmul(q_c * torch.exp(g_c).unsqueeze(-1), h_c) + torch.matmul(a_intra, v_c)) * scale
            h_next = h_c * torch.exp(g_last)[:, None, None] + torch.matmul(
                (k_c * torch.exp(g_last.unsqueeze(-1) - g_c).unsqueeze(-1)).transpose(-1, -2), v_c
            )
        else:
            a_intra = torch.where(tril_incl, qk, 0.0)
            o_c = (torch.matmul(q_c, h_c) + torch.matmul(a_intra, v_c)) * scale
            h_next = h_c + torch.matmul(k_c.transpose(-1, -2), v_c)

        loss = loss + (o_c * do_c).sum() + (h_next * dh_c).sum()
        if w_64 is not None and dv is not None:
            w_c = w_64[b_idx, start:end].transpose(0, 1)
            dv_c = dv[b_idx, start:end].double().transpose(0, 1)
            loss = loss + (-torch.matmul(w_c, h_c) * dv_c).sum()

    targets: list[torch.Tensor] = [q_64, k_64]
    if w_64 is not None:
        targets.append(w_64)
    if g_nat is not None:
        targets.append(g_nat)
    grads = torch.autograd.grad(loss, targets)
    idx = 2
    dw_ref = grads[idx] if w_64 is not None else None
    if w_64 is not None:
        idx += 1
    dg_ref = grads[idx] if g_nat is not None else None
    return grads[0], grads[1], dw_ref, dg_ref


class TestFlaTileLangGuardsLifecycle:
    """``install_fla_tilelang_guards`` 幂等性与缺依赖安全退化测试。"""

    def test_install_guards_is_idempotent_and_noop_without_fla(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 缺少 fla 时无副作用静默返回；在 FLA 0.5.2 下多次调用不重复包装 verifier 且不重复注册后端
        # 示例:
        #   fla 不可导入 -> install_fla_tilelang_guards() 无异常且状态标志维持 False
        #   FLA 0.5.2 下连续调用两次（含重置标志后再调用）-> verifier 对象与 registry 后端集合完全不变
        monkeypatch.setattr(fla_compat_mod, "_FLA_TILELANG_GUARDS_INSTALLED", False)
        orig_import = builtins.__import__

        def _block_fla(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "fla" or name.startswith("fla."):
                raise ImportError("simulated missing fla")
            return orig_import(name, *args, **kwargs)

        with monkeypatch.context() as ctx:
            for mod_name in [m for m in list(sys.modules) if m == "fla" or m.startswith("fla.")]:
                ctx.delitem(sys.modules, mod_name, raising=False)
            ctx.setattr(builtins, "__import__", _block_fla)
            install_fla_tilelang_guards()
            assert fla_compat_mod._FLA_TILELANG_GUARDS_INSTALLED is False

        if not _has_fla_v052_backends():
            return

        from fla.ops.common.backends import common_registry
        from fla.ops.common.backends.tilelang import TileLangBackend
        from fla.ops.kda.backends import kda_registry
        from fla.ops.kda.backends.tilelang import KDATileLangBackend

        install_fla_tilelang_guards()
        kda_v1 = KDATileLangBackend.chunk_kda_bwd_wy_dqkg_fused_verifier
        common_v1 = TileLangBackend.chunk_bwd_dqkwg_verifier
        kda_be1 = kda_registry._backends["xtuner_ieee_fp32_kda"]
        common_be1 = common_registry._backends["xtuner_ieee_fp32_common"]

        # 即使重置快速短路标志再次安装，仍不得二次包装 verifier 或替换已注册后端
        fla_compat_mod._FLA_TILELANG_GUARDS_INSTALLED = False
        install_fla_tilelang_guards()
        install_fla_tilelang_guards()

        assert KDATileLangBackend.chunk_kda_bwd_wy_dqkg_fused_verifier is kda_v1
        assert TileLangBackend.chunk_bwd_dqkwg_verifier is common_v1
        assert kda_registry._backends["xtuner_ieee_fp32_kda"] is kda_be1
        assert common_registry._backends["xtuner_ieee_fp32_common"] is common_be1
        assert kda_be1.priority == 1 and common_be1.priority == 1


@_REQUIRES_FLA_052
class TestFlaTileLangVerifiers:
    """FLA 0.5.2 ``KDATileLangBackend`` 与 ``TileLangBackend`` 守卫判定契约测试。"""

    def test_kda_tilelang_verifier_guards_small_16bit_and_strict_fp32(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # KDATileLangBackend 拒绝 16-bit min(K,V)<=16 与 fp32+allow_tf32=False，放行 bf16 (32,32)/(128,128) 与 fp32+allow_tf32=True
        # 示例:
        #   (bf16, K=16, V=16) / (bf16, K=16, V=24) / (fp16, K=24, V=16) -> (False, "...LayoutInference...")
        #   (fp32, allow_tf32=False) -> (False, "...IEEE FP32...")
        #   (bf16, K=128, V=128) & (fp32, allow_tf32=True) -> (True, None)
        install_fla_tilelang_guards()
        from fla.ops.kda.backends.tilelang import KDATileLangBackend

        backend = KDATileLangBackend()

        def _dummy_args(dtype: torch.dtype, k_dim: int, v_dim: int) -> dict[str, Any]:
            return dict(
                q=torch.empty(1, 8, 2, k_dim, dtype=dtype),
                k=torch.empty(1, 8, 2, k_dim, dtype=dtype),
                v=torch.empty(1, 8, 2, v_dim, dtype=dtype),
                v_new=torch.empty(1, 8, 2, v_dim, dtype=dtype),
                g=torch.empty(1, 8, 2, k_dim, dtype=torch.float32),
                beta=torch.empty(1, 8, 2, dtype=torch.float32),
                A=torch.empty(1, 8, 2, 64, dtype=dtype),
                h=torch.empty(1, 1, 2, k_dim, v_dim, dtype=dtype),
                do=torch.empty(1, 8, 2, v_dim, dtype=dtype),
                dh=torch.empty(1, 1, 2, k_dim, v_dim, dtype=dtype),
                dv=torch.empty(1, 8, 2, v_dim, dtype=dtype),
            )

        for dtype in (torch.bfloat16, torch.float16):
            for k_dim, v_dim in ((16, 16), (16, 24), (24, 16)):
                ok, reason = backend.chunk_kda_bwd_wy_dqkg_fused_verifier(**_dummy_args(dtype, k_dim, v_dim))
                assert not ok and reason is not None and "LayoutInference" in reason

        for k_dim, v_dim in ((32, 32), (128, 128)):
            ok, reason = backend.chunk_kda_bwd_wy_dqkg_fused_verifier(**_dummy_args(torch.bfloat16, k_dim, v_dim))
            assert ok and reason is None

        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        ok_strict, reason_strict = backend.chunk_kda_bwd_wy_dqkg_fused_verifier(**_dummy_args(torch.float32, 32, 32))
        assert not ok_strict and reason_strict is not None and "IEEE FP32" in reason_strict

        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
        ok_tf32, reason_tf32 = backend.chunk_kda_bwd_wy_dqkg_fused_verifier(**_dummy_args(torch.float32, 32, 32))
        assert ok_tf32 and reason_tf32 is None

    def test_common_tilelang_verifier_guards_strict_fp32(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # TileLangBackend.chunk_bwd_dqkwg_verifier 在 fp32+allow_tf32=False 时拒绝，在 bf16 与 fp32+allow_tf32=True 时放行
        install_fla_tilelang_guards()
        from fla.ops.common.backends.tilelang import TileLangBackend

        backend = TileLangBackend()

        def _dummy_args(dtype: torch.dtype) -> dict[str, Any]:
            return dict(
                q=torch.empty(1, 8, 2, 32, dtype=dtype),
                k=torch.empty(1, 8, 2, 32, dtype=dtype),
                v=torch.empty(1, 8, 2, 32, dtype=dtype),
                do=torch.empty(1, 8, 2, 32, dtype=dtype),
                h=torch.empty(1, 1, 2, 32, 32, dtype=dtype),
                dh=torch.empty(1, 1, 2, 32, 32, dtype=dtype),
                g=torch.empty(1, 8, 2, dtype=torch.float32),
            )

        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        ok_strict, reason_strict = backend.chunk_bwd_dqkwg_verifier(**_dummy_args(torch.float32))
        assert not ok_strict and reason_strict is not None and "IEEE FP32" in reason_strict

        ok_bf16, reason_bf16 = backend.chunk_bwd_dqkwg_verifier(**_dummy_args(torch.bfloat16))
        assert ok_bf16 and reason_bf16 is None

        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
        ok_tf32, reason_tf32 = backend.chunk_bwd_dqkwg_verifier(**_dummy_args(torch.float32))
        assert ok_tf32 and reason_tf32 is None


@_REQUIRES_FLA_052
class TestFlaIEEEFP32BackendNumericals:
    """IEEE FP32 纯 PyTorch KDA / Common 反向后端相对独立 FP64 autograd 数值精度测试。"""

    @pytest.mark.parametrize("varlen", [False, True])
    @pytest.mark.parametrize("state_v_first", [False, True])
    @pytest.mark.parametrize("heads_kv", [(2, 2, 12, 16), (2, 4, 10, 14)])
    def test_kda_bwd_wy_dqkg_fused_matches_fp64_autograd_reference(
        self,
        varlen: bool,
        state_v_first: bool,
        heads_kv: tuple[int, int, int, int],
    ) -> None:
        # 覆盖定长含尾块/变长多序列、state_v_first、H==HV 与 GVA(H!=HV)、K!=V，全 6 路输出与独立 FP64 autograd 误差 < 1e-5
        install_fla_tilelang_guards()
        from fla.ops.kda.backends import kda_registry

        backend = kda_registry._backends["xtuner_ieee_fp32_kda"]
        H, HV, K, V = heads_kv
        BT = 8
        gen = torch.Generator().manual_seed(17 + int(varlen) * 3 + int(state_v_first) * 7 + HV)

        if varlen:
            B = 1
            cu_list = [0, 11, 16, 25]
            T = cu_list[-1]
            cu_seqlens = torch.tensor(cu_list, dtype=torch.long)
            chunk_indices = torch.tensor([[0, 0], [0, 1], [1, 0], [2, 0], [2, 1]], dtype=torch.long)
            nt = len(chunk_indices)
            spans = [
                (0, cu_list[s] + c * BT, min(cu_list[s + 1], cu_list[s] + (c + 1) * BT))
                for s, c in chunk_indices.tolist()
            ]
        else:
            B, T = 2, 13  # 1 个满块(8) + 1 个部分尾块(5)
            cu_seqlens = None
            chunk_indices = None
            nt = (T + BT - 1) // BT
            spans = [(b, c * BT, min(T, (c + 1) * BT)) for b in range(B) for c in range(nt)]

        q = torch.randn(B, T, H, K, generator=gen, dtype=torch.float32) * 0.5
        k = torch.randn(B, T, H, K, generator=gen, dtype=torch.float32) * 0.5
        v = torch.randn(B, T, HV, V, generator=gen, dtype=torch.float32) * 0.5
        v_new = torch.randn(B, T, HV, V, generator=gen, dtype=torch.float32) * 0.5
        # 门控衰减值保持在负区间并按块累加，贴近真实 KDA 前向分布
        g = torch.empty(B, T, HV, K, dtype=torch.float32)
        for b_idx, start, end in spans:
            step_g = -torch.rand(end - start, HV, K, generator=gen, dtype=torch.float32) * 0.25
            g[b_idx, start:end] = step_g.cumsum(dim=0)
        beta = torch.rand(B, T, HV, generator=gen, dtype=torch.float32) * 0.8 + 0.1
        do = torch.randn(B, T, HV, V, generator=gen, dtype=torch.float32) * 0.5
        dv = torch.randn(B, T, HV, V, generator=gen, dtype=torch.float32) * 0.5

        h_shape = (B, nt, HV, V, K) if state_v_first else (B, nt, HV, K, V)
        h = torch.randn(*h_shape, generator=gen, dtype=torch.float32) * 0.4
        dh = torch.randn(*h_shape, generator=gen, dtype=torch.float32) * 0.4

        A = torch.zeros(B, T, HV, BT, dtype=torch.float32)
        a_raw_chunks: list[tuple[int, int, int, torch.Tensor]] = []
        for b_idx, start, end in spans:
            chunk_len = end - start
            raw_c, a_pad = _make_lower_unit_a_inv((HV,), chunk_len, BT, gen)
            a_raw_chunks.append((b_idx, start, end, raw_c))
            A[b_idx, start:end] = a_pad.permute(1, 0, 2).float()

        scale = K**-0.5
        dq, dk, dv2, db, dg, dA = backend.chunk_kda_bwd_wy_dqkg_fused(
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
            scale=None,  # 同时验证默认 scale = K ** -0.5
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,
            chunk_size=BT,
            chunk_indices=chunk_indices,
        )
        # 验证显式省略 chunk_indices 时 varlen 自动推导与显式传入完全一致
        if varlen:
            auto_out = backend.chunk_kda_bwd_wy_dqkg_fused(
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
                chunk_size=BT,
                chunk_indices=None,
            )
            for actual, expected in zip(auto_out, (dq, dk, dv2, db, dg, dA), strict=True):
                assert torch.equal(actual, expected)

        assert dq.shape == (B, T, HV, K) and dq.dtype == torch.float32
        assert dk.shape == (B, T, HV, K) and dk.dtype == torch.float32
        assert dv2.shape == (B, T, HV, V) and dv2.dtype == v.dtype
        assert db.shape == (B, T, HV) and db.dtype == torch.float32
        assert dg.shape == (B, T, HV, K) and dg.dtype == torch.float32
        assert dA.shape == (B, T, HV, BT) and dA.dtype == torch.float32

        refs = _fp64_kda_wy_dqkg_autograd_ref(
            q,
            k,
            v,
            v_new,
            g,
            beta,
            a_raw_chunks,
            h,
            do,
            dh,
            dv,
            scale=scale,
            state_v_first=state_v_first,
            chunk_size=BT,
        )
        for name, actual, expected in zip(
            ("dq", "dk", "dv", "db", "dg", "dA"), (dq, dk, dv2, db, dg, dA), refs, strict=True
        ):
            max_err = float((actual.double() - expected).abs().max().item())
            assert max_err < 1e-5, f"KDA {name} max_err={max_err:.3e} >= 1e-5"

    @pytest.mark.parametrize("varlen", [False, True])
    @pytest.mark.parametrize("state_v_first", [False, True])
    @pytest.mark.parametrize("gate_mode", ["g", "g_gamma", "none"])
    @pytest.mark.parametrize("use_w", [True, False])
    @pytest.mark.parametrize("heads_kv", [(2, 2, 12, 16), (2, 4, 10, 14)])
    def test_common_bwd_dqkwg_matches_fp64_autograd_reference(
        self,
        varlen: bool,
        state_v_first: bool,
        gate_mode: str,
        use_w: bool,
        heads_kv: tuple[int, int, int, int],
    ) -> None:
        # 覆盖定长含尾块/变长、state_v_first、H==HV 与 GVA(H!=HV)、g/g_gamma/None 及 w/dv 开关，与独立 FP64 autograd 误差 < 1e-5
        install_fla_tilelang_guards()
        from fla.ops.common.backends import common_registry

        backend = common_registry._backends["xtuner_ieee_fp32_common"]
        H, HV, K, V = heads_kv
        BT = 8
        gen = torch.Generator().manual_seed(41 + int(varlen) * 5 + int(state_v_first) * 11 + int(use_w) * 13 + HV)

        if varlen:
            B = 1
            cu_list = [0, 10, 18, 23]
            T = cu_list[-1]
            cu_seqlens = torch.tensor(cu_list, dtype=torch.long)
            chunk_indices = torch.tensor([[0, 0], [0, 1], [1, 0], [2, 0]], dtype=torch.long)
            nt = len(chunk_indices)
            spans = [
                (0, cu_list[s] + c * BT, min(cu_list[s + 1], cu_list[s] + (c + 1) * BT))
                for s, c in chunk_indices.tolist()
            ]
        else:
            B, T = 2, 13
            cu_seqlens = None
            chunk_indices = None
            nt = (T + BT - 1) // BT
            spans = [(b, c * BT, min(T, (c + 1) * BT)) for b in range(B) for c in range(nt)]

        q = torch.randn(B, T, H, K, generator=gen, dtype=torch.float32) * 0.5
        k = torch.randn(B, T, H, K, generator=gen, dtype=torch.float32) * 0.5
        v = torch.randn(B, T, HV, V, generator=gen, dtype=torch.float32) * 0.5
        do = torch.randn(B, T, HV, V, generator=gen, dtype=torch.float32) * 0.5
        h_shape = (B, nt, HV, V, K) if state_v_first else (B, nt, HV, K, V)
        h = torch.randn(*h_shape, generator=gen, dtype=torch.float32) * 0.4
        dh = torch.randn(*h_shape, generator=gen, dtype=torch.float32) * 0.4

        w = torch.randn(B, T, HV, K, generator=gen, dtype=torch.float32) * 0.5 if use_w else None
        dv = torch.randn(B, T, HV, V, generator=gen, dtype=torch.float32) * 0.5 if use_w else None

        g = None
        g_gamma = None
        if gate_mode == "g":
            g = torch.empty(B, T, HV, dtype=torch.float32)
            for b_idx, start, end in spans:
                step_g = -torch.rand(end - start, HV, generator=gen, dtype=torch.float32) * 0.25
                g[b_idx, start:end] = step_g.cumsum(dim=0)
        elif gate_mode == "g_gamma":
            g_gamma = -torch.rand(HV, generator=gen, dtype=torch.float32) * 0.2 - 0.05

        scale = K**-0.5
        dq, dk, dw, dg = backend.chunk_bwd_dqkwg(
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
            chunk_size=BT,
            chunk_indices=chunk_indices,
        )

        assert dq.shape == (B, T, H, K) and dq.dtype == q.dtype
        assert dk.shape == (B, T, H, K) and dk.dtype == k.dtype
        if use_w:
            assert w is not None and dw is not None and dw.shape == (B, T, HV, K) and dw.dtype == w.dtype
        else:
            assert dw is None
        if gate_mode == "g":
            assert dg is not None and dg.shape == (B, T, HV) and dg.dtype == torch.float32
        else:
            assert dg is None

        dq_ref, dk_ref, dw_ref, dg_ref = _fp64_common_dqkwg_autograd_ref(
            q,
            k,
            v,
            do,
            h,
            dh,
            w=w,
            g=g,
            g_gamma=g_gamma,
            dv=dv,
            scale=scale,
            state_v_first=state_v_first,
            chunk_spans=spans,
        )
        for name, actual, expected in (
            ("dq", dq, dq_ref),
            ("dk", dk, dk_ref),
            ("dw", dw, dw_ref),
            ("dg", dg, dg_ref),
        ):
            if expected is None:
                assert actual is None, name
                continue
            assert actual is not None, name
            max_err = float((actual.double() - expected).abs().max().item())
            assert max_err < 1e-5, f"Common {name} ({gate_mode}, use_w={use_w}) max_err={max_err:.3e} >= 1e-5"

    def test_common_bwd_dqkwg_fast_decay_dg_matches_fp64(self) -> None:
        # 强衰减头（逐步 log2 门控 ∈ [-30,-20]、do~1e6）验证严格 FP32 dq/dk/dg 无对角项灾难性抵消，rel_l2 均 < 1e-5
        install_fla_tilelang_guards()
        from fla.ops.common.backends import common_registry

        backend = common_registry._backends["xtuner_ieee_fp32_common"]
        B, T, H, HV, K, V = 1, 64, 4, 4, 64, 64
        scale = K**-0.5
        gen = torch.Generator().manual_seed(2026)

        q = torch.randn(B, T, H, K, generator=gen, dtype=torch.float32) * 0.5
        k = torch.randn(B, T, H, K, generator=gen, dtype=torch.float32) * 0.5
        v = torch.randn(B, T, HV, V, generator=gen, dtype=torch.float32) * 0.5
        do = torch.randn(B, T, HV, V, generator=gen, dtype=torch.float32) * 1e6
        h = torch.randn(B, 1, HV, K, V, generator=gen, dtype=torch.float32) * 0.4
        dh = torch.randn(B, 1, HV, K, V, generator=gen, dtype=torch.float32) * 0.4
        # 逐步衰减门控落在 [-30, -20]（对应 exp(A_log)~70 的快衰减头），cumsum 成块内前缀门控传入 chunk_bwd_dqkwg
        step_g = -(20.0 + 10.0 * torch.rand(B, T, HV, generator=gen, dtype=torch.float32))
        g = step_g.cumsum(dim=1)

        dq, dk, _dw, dg = backend.chunk_bwd_dqkwg(
            q=q,
            k=k,
            v=v,
            do=do,
            h=h,
            dh=dh,
            g=g,
            scale=scale,
            state_v_first=False,
            chunk_size=64,
        )
        dq_ref, dk_ref, _dw_ref, dg_ref = _fp64_common_dqkwg_autograd_ref(
            q,
            k,
            v,
            do,
            h,
            dh,
            w=None,
            g=g,
            g_gamma=None,
            dv=None,
            scale=scale,
            state_v_first=False,
            chunk_spans=[(0, 0, T)],
        )
        assert dg_ref is not None and dg is not None
        ref_dg_norm = float(dg_ref.norm().item())
        assert ref_dg_norm > 0.0
        assert float(dq_ref.norm().item()) > 0.0 and float(dk_ref.norm().item()) > 0.0

        rel_dq = float(((dq.double() - dq_ref).norm() / dq_ref.norm()).item())
        rel_dk = float(((dk.double() - dk_ref).norm() / dk_ref.norm()).item())
        rel_dg = float(((dg.double() - dg_ref).norm() / dg_ref.norm()).item())
        assert rel_dg < 1e-5 and rel_dq < 1e-5 and rel_dk < 1e-5, (
            f"fast-decay dq/dk/dg rel_l2 must be < 1e-5, got dq={rel_dq:.4e}, dk={rel_dk:.4e}, dg={rel_dg:.4e}"
        )


@_REQUIRES_FLA_052
class TestFlaDispatchRouting:
    """``BackendRegistry`` 在 ``allow_tf32`` 开关与 ``fp32``/``bf16``
    组合下的真实路由测试。"""

    def test_backend_registry_routes_strict_fp32_to_xtuner_and_keeps_bf16_on_tilelang(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 严格 IEEE FP32(allow_tf32=False) 路由至 xtuner IEEE FP32 后端；BF16 与 allow_tf32=True 放行原 TileLang 路径
        # 示例:
        #   fp32 + allow_tf32=False -> kda/common 均命中 xtuner_ieee_fp32_*（TileLang 被 verifier 拒绝）
        #   fp32 + allow_tf32=True  -> xtuner_ieee_fp32_* 拒绝，TileLang 命中
        #   bf16 (K=V=32)           -> xtuner_ieee_fp32_* 拒绝，TileLang 命中
        #   bf16 (K=V=16)           -> xtuner_ieee_fp32_* 与 KDATileLangBackend 均拒绝（落回 Triton 默认实现）
        install_fla_tilelang_guards()
        from fla.ops.common.backends import common_registry
        from fla.ops.kda.backends import kda_registry

        def _select_backend(registry: Any, func_name: str, **kwargs: Any) -> str | None:
            for be in registry._get_sorted_backends():
                if not (be.is_available() and be.is_enabled()):
                    continue
                can_use, _ = be.verify(func_name, **kwargs)
                if can_use and hasattr(be, func_name):
                    return be.backend_type
            return None

        def _kda_kwargs(dtype: torch.dtype, dim: int) -> dict[str, Any]:
            return dict(
                q=torch.empty(1, 8, 2, dim, dtype=dtype),
                k=torch.empty(1, 8, 2, dim, dtype=dtype),
                v=torch.empty(1, 8, 2, dim, dtype=dtype),
                v_new=torch.empty(1, 8, 2, dim, dtype=dtype),
                g=torch.empty(1, 8, 2, dim, dtype=torch.float32),
                beta=torch.empty(1, 8, 2, dtype=torch.float32),
                A=torch.empty(1, 8, 2, 64, dtype=dtype),
                h=torch.empty(1, 1, 2, dim, dim, dtype=dtype),
                do=torch.empty(1, 8, 2, dim, dtype=dtype),
                dh=torch.empty(1, 1, 2, dim, dim, dtype=dtype),
                dv=torch.empty(1, 8, 2, dim, dtype=dtype),
            )

        def _common_kwargs(dtype: torch.dtype, dim: int = 32) -> dict[str, Any]:
            return dict(
                q=torch.empty(1, 8, 2, dim, dtype=dtype),
                k=torch.empty(1, 8, 2, dim, dtype=dtype),
                v=torch.empty(1, 8, 2, dim, dtype=dtype),
                do=torch.empty(1, 8, 2, dim, dtype=dtype),
                h=torch.empty(1, 1, 2, dim, dim, dtype=dtype),
                dh=torch.empty(1, 1, 2, dim, dim, dtype=dtype),
                g=torch.empty(1, 8, 2, dtype=torch.float32),
            )

        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        assert _select_backend(kda_registry, "chunk_kda_bwd_wy_dqkg_fused", **_kda_kwargs(torch.float32, 32)) == (
            "xtuner_ieee_fp32_kda"
        )
        assert _select_backend(common_registry, "chunk_bwd_dqkwg", **_common_kwargs(torch.float32)) == (
            "xtuner_ieee_fp32_common"
        )

        # 模拟 TileLang 可用且开启（避免依赖当前 CPU 进程环境变量），验证非严格 FP32 路由到 TileLang、小维 16-bit 回落 None(Triton)
        kda_tl = kda_registry._backends["tilelang"]
        common_tl = common_registry._backends["tilelang"]
        monkeypatch.setattr(type(kda_tl), "is_available", classmethod(lambda cls: True))
        monkeypatch.setattr(type(kda_tl), "is_enabled", classmethod(lambda cls: True))
        monkeypatch.setattr(type(common_tl), "is_available", classmethod(lambda cls: True))
        monkeypatch.setattr(type(common_tl), "is_enabled", classmethod(lambda cls: True))

        assert _select_backend(kda_registry, "chunk_kda_bwd_wy_dqkg_fused", **_kda_kwargs(torch.bfloat16, 16)) is None
        assert (
            _select_backend(kda_registry, "chunk_kda_bwd_wy_dqkg_fused", **_kda_kwargs(torch.bfloat16, 32))
            == "tilelang"
        )
        assert _select_backend(common_registry, "chunk_bwd_dqkwg", **_common_kwargs(torch.bfloat16)) == "tilelang"

        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", True)
        assert (
            _select_backend(kda_registry, "chunk_kda_bwd_wy_dqkg_fused", **_kda_kwargs(torch.float32, 32))
            == "tilelang"
        )
        assert _select_backend(common_registry, "chunk_bwd_dqkwg", **_common_kwargs(torch.float32)) == "tilelang"
