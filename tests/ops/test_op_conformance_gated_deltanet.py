"""GatedDeltaNet OpBackend、独立 FP64 数学真值一致性与 IEEE FP32 `dqkwg` 反向后端真值 Good
Tests。

- TestGDNBackendBehavior
  - test_resolver_oracle_and_hf_env_contract  解析器静态分发、oracle 锚点与 XTUNER_HF_IMPL 切换契约
  - test_unpacked_and_l2norm_toggle_match_fp64_gold  非打包 batch 与 L2-norm 开关前反向匹配独立 FP64 递推
  - test_packed_equals_per_doc_and_legacy_export  packed 多文档与逐文档等价且 get_chunk_gated_delta_rule_fn 保留
  - test_fla_op_wraps_xtuner_prod_kernel_and_options  FLAChunkGatedDeltaRuleOp 在 XTUNER_HF_IMPL=true 下仍直调 XTuner _chunk_gated_delta_rule
  - test_torch_packed_final_state_and_options  TorchChunkGatedDeltaRuleOp packed 终态 (N,H,K,V) 逐篇对账、FLA 终态对账与参数守卫
  - test_torch_packed_final_state_empty_doc_edges  TorchChunkGatedDeltaRuleOp T=0、前导/中间空文档终态置零及 batch!=1 ValueError 守卫
- TestTorchChunkGatedDeltaRuleConformance
  - 继承 OpConformanceSuite O1~O3 与 Gate 1~7：CPU 上锚定独立 `_gated_delta_rule_fp64_gold`
- TestFLAChunkGatedDeltaRuleConformance
  - 继承 OpConformanceSuite O1~O3 与 Gate 1~7（dtypes=(bfloat16,)，Gate 1 零覆写）：BF16 生产 `FLA_CHUNK_GATED_DELTA_RULE` 锚定 `_gated_delta_rule_fp64_gold`
  - test_fla_fp32_strict_matches_fp64_gold  allow_tf32=False FP32 正常与压力输入锚定 FP64 Gold 并对账 Torch oracle
  - test_fla_multichunk_matches_fp64_gold  GPU 生产 chunk_gated_delta_rule 跨多 chunk（T>64）前反向匹配独立 FP64 真值
- TestGatedDeltaNetBackwardMathTruth
  - test_chunk_bwd_dqkwg_matches_fp64_autograd  `_pytorch_chunk_bwd_dqkwg` 的 dq/dk/dw/dg 对账含 g 与 w/dv 项的 FP64 autograd（atol<=1e-5）
"""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from xtuner._testing.op_conformance import (
    OpConformanceSpec,
    OpConformanceSuite,
    verify_external_gold_anchors,
    verify_oracle_fwd_bwd_parity,
)
from xtuner.v1.ops.fla_compat import _pytorch_chunk_bwd_dqkwg, install_fla_tilelang_guards
from xtuner.v1.ops.gated_deltanet import (
    FLA_CHUNK_GATED_DELTA_RULE,
    TORCH_CHUNK_GATED_DELTA_RULE,
    ChunkGatedDeltaRuleOp,
    FLAChunkGatedDeltaRuleOp,
    TorchChunkGatedDeltaRuleOp,
    get_chunk_gated_delta_rule_fn,
    resolve_chunk_gated_delta_rule_op,
)


def _gated_delta_rule_fp64_gold(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
) -> torch.Tensor:
    """Independent textbook per-timestep FP64 GatedDeltaNet recurrence (zero
    `fla` calls).

    Per document/head, state `S` (`[K, V]`) updates with scalar log-decay `g_t` per head:
      `S <- exp(g_t) S`, `delta_t = beta_t (v_t - k_t^T S)`, `S <- S + k_t delta_t^T`,
      `o_t = scale * q_t^T S`, with optional Q/K L2 normalization.
    """
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    g64 = g.to(torch.float64)
    b64 = beta.to(torch.float64)
    batch, seq_len, heads, k_dim = q64.shape
    v_dim = v64.shape[-1]
    scale = float(k_dim) ** -0.5
    if use_qk_l2norm_in_kernel:
        q64 = q64 / torch.sqrt(q64.square().sum(dim=-1, keepdim=True) + 1e-6)
        k64 = k64 / torch.sqrt(k64.square().sum(dim=-1, keepdim=True) + 1e-6)

    if cu_seqlens is None:
        doc_ranges = [(b, 0, seq_len) for b in range(batch)]
    else:
        cu_list = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
        doc_ranges = [(0, cu_list[i], cu_list[i + 1]) for i in range(len(cu_list) - 1)]

    out = torch.zeros((batch, seq_len, heads, v_dim), dtype=torch.float64, device=q.device)
    for b, start, end in doc_ranges:
        for h in range(heads):
            state = torch.zeros((k_dim, v_dim), dtype=torch.float64, device=q.device)
            for t in range(start, end):
                state = state * torch.exp(g64[b, t, h])
                k_t = k64[b, t, h]
                v_t = v64[b, t, h]
                pred_v = k_t @ state
                delta_v = b64[b, t, h] * (v_t - pred_v)
                state = state + torch.outer(k_t, delta_v)
                out[b, t, h] = scale * (q64[b, t, h] @ state)
    return out


def _make_gdn_inputs(
    dtype: torch.dtype,
    device: str,
    *,
    cu_list: tuple[int, ...] = (0, 12, 24),
    heads: int = 2,
    k_dim: int = 32,
    v_dim: int = 32,
    seed: int | None = None,
) -> tuple[torch.Tensor, ...]:
    if seed is not None:
        torch.manual_seed(seed)
    cu_vals = list(cu_list)
    seq_len = cu_vals[-1]
    batch = 1
    cu = torch.tensor(cu_vals, device=device, dtype=torch.long)
    q = torch.randn(batch, seq_len, heads, k_dim, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(batch, seq_len, heads, k_dim, device=device, dtype=dtype, requires_grad=True)
    v = torch.randn(batch, seq_len, heads, v_dim, device=device, dtype=dtype, requires_grad=True)
    g = (-0.05 - 0.45 * torch.rand(batch, seq_len, heads, device=device)).to(dtype).requires_grad_(True)
    beta = (0.1 + 0.4 * torch.rand(batch, seq_len, heads, device=device)).to(dtype).requires_grad_(True)
    return q, k, v, g, beta, cu


def _call_gdn(op: ChunkGatedDeltaRuleOp, ins: tuple[torch.Tensor, ...]) -> torch.Tensor:
    q, k, v, g, beta, cu = ins
    return op(q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)


def _call_gdn_gold(*ins: torch.Tensor) -> torch.Tensor:
    q, k, v, g, beta, cu = ins
    return _gated_delta_rule_fp64_gold(q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)


def _gdn_edge_inputs(device: str, dtype: torch.dtype) -> list[tuple[str, tuple[torch.Tensor, ...]]]:
    cases = []
    for label, cu_list in (("single_token", [0, 1]), ("ragged_odd", [0, 3, 4, 11]), ("two_docs_32", [0, 9, 32])):
        cases.append((label, _make_gdn_inputs(dtype, device, cu_list=tuple(cu_list), seed=3141)))
    return cases


def _gdn_packed_call(op: ChunkGatedDeltaRuleOp, x: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
    seq_len = x.shape[1]
    q = x[..., :64].reshape(1, seq_len, 2, 32)
    k = x[..., 64:128].reshape(1, seq_len, 2, 32)
    v = x[..., 128:192].reshape(1, seq_len, 2, 32)
    g = torch.full((1, seq_len, 2), -0.2, device=x.device, dtype=torch.float32)
    beta = torch.full((1, seq_len, 2), 0.25, device=x.device, dtype=torch.float32)
    return op(q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float(((actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-12)).item())


class TestGDNBackendBehavior:
    """GatedDeltaNet L1 解析器、oracle 契约与纯 PyTorch 递推数值行为测试。"""

    def test_resolver_oracle_and_hf_env_contract(self) -> None:
        # 验证静态 match 解析、oracle_op 自指/锚点、非法后端与设备报错以及 XTUNER_HF_IMPL 切换
        assert isinstance(TORCH_CHUNK_GATED_DELTA_RULE, TorchChunkGatedDeltaRuleOp)
        assert isinstance(FLA_CHUNK_GATED_DELTA_RULE, FLAChunkGatedDeltaRuleOp)
        assert TORCH_CHUNK_GATED_DELTA_RULE.oracle_op() is TORCH_CHUNK_GATED_DELTA_RULE
        assert FLA_CHUNK_GATED_DELTA_RULE.oracle_op() is TORCH_CHUNK_GATED_DELTA_RULE
        assert resolve_chunk_gated_delta_rule_op("torch", device="cpu") is TORCH_CHUNK_GATED_DELTA_RULE
        assert resolve_chunk_gated_delta_rule_op("auto", device="cpu") is TORCH_CHUNK_GATED_DELTA_RULE
        assert TORCH_CHUNK_GATED_DELTA_RULE.is_available("cpu") is True
        assert FLA_CHUNK_GATED_DELTA_RULE.is_available("cpu") is False
        with pytest.raises(RuntimeError, match="requires cuda"):
            FLA_CHUNK_GATED_DELTA_RULE.require_available("cpu")
        with pytest.raises(ValueError, match="Unknown chunk gated_delta_rule backend"):
            resolve_chunk_gated_delta_rule_op("bogus", device="cpu")

        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
            assert resolve_chunk_gated_delta_rule_op("auto", device="cuda") is TORCH_CHUNK_GATED_DELTA_RULE
            assert resolve_chunk_gated_delta_rule_op("fla", device="cuda") is TORCH_CHUNK_GATED_DELTA_RULE
            assert (
                resolve_chunk_gated_delta_rule_op("fla", device="cuda", respect_hf_oracle=False)
                is FLA_CHUNK_GATED_DELTA_RULE
            )
        assert callable(get_chunk_gated_delta_rule_fn)

    def test_unpacked_and_l2norm_toggle_match_fp64_gold(self) -> None:
        # 验证非打包多 batch（cu_seqlens=None）与 L2-norm 开/关两种模式下前反向匹配独立 FP64 递推
        torch.manual_seed(55)
        q = torch.randn(2, 18, 2, 16, dtype=torch.float64, requires_grad=True)
        k = torch.randn(2, 18, 2, 16, dtype=torch.float64, requires_grad=True)
        v = torch.randn(2, 18, 2, 20, dtype=torch.float64, requires_grad=True)
        g = (-0.05 - 0.4 * torch.rand(2, 18, 2, dtype=torch.float64)).requires_grad_(True)
        beta = (0.1 + 0.4 * torch.rand(2, 18, 2, dtype=torch.float64)).requires_grad_(True)
        d_out = torch.linspace(
            -0.3, 0.3, steps=q.shape[0] * q.shape[1] * 2 * v.shape[-1], dtype=torch.float64
        ).reshape(2, 18, 2, 20)
        for l2norm in (True, False):
            out = TORCH_CHUNK_GATED_DELTA_RULE(q, k, v, g, beta, use_qk_l2norm_in_kernel=l2norm)
            gold = _gated_delta_rule_fp64_gold(q, k, v, g, beta, use_qk_l2norm_in_kernel=l2norm)
            assert out.dtype == torch.float64
            torch.testing.assert_close(out, gold, atol=1e-12, rtol=1e-11)
            g_out = torch.autograd.grad(out, (q, k, v, g, beta), d_out)
            g_gold = torch.autograd.grad(gold, (q, k, v, g, beta), d_out)
            for actual, ref in zip(g_out, g_gold, strict=True):
                assert ref.norm().item() > 0
                torch.testing.assert_close(actual, ref, atol=1e-11, rtol=1e-10)

    def test_packed_equals_per_doc_and_legacy_export(self) -> None:
        # 验证 packed 多文档与逐文档独立运行等价，且 _hf_impl_enabled 与 use_hf_oracle 真值表一致
        torch.manual_seed(9)
        q = torch.randn(1, 18, 2, 32, dtype=torch.float32, requires_grad=True)
        k = torch.randn(1, 18, 2, 32, dtype=torch.float32, requires_grad=True)
        v = torch.randn(1, 18, 2, 32, dtype=torch.float32, requires_grad=True)
        g = (-0.1 * torch.rand(1, 18, 2, dtype=torch.float32)).requires_grad_(True)
        beta = torch.full((1, 18, 2), 0.3, dtype=torch.float32, requires_grad=True)
        cu = torch.tensor([0, 5, 18], dtype=torch.long)
        y_pack = TORCH_CHUNK_GATED_DELTA_RULE(q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
        y_a = TORCH_CHUNK_GATED_DELTA_RULE(
            q[:, :5], k[:, :5], v[:, :5], g[:, :5], beta[:, :5], use_qk_l2norm_in_kernel=True
        )
        y_b = TORCH_CHUNK_GATED_DELTA_RULE(
            q[:, 5:], k[:, 5:], v[:, 5:], g[:, 5:], beta[:, 5:], use_qk_l2norm_in_kernel=True
        )
        torch.testing.assert_close(y_pack, torch.cat([y_a, y_b], dim=1), atol=1e-6, rtol=1e-6)

        import xtuner.v1.ops.gated_deltanet as gdn_pkg

        for val in ("true", "1", "yes", "on"):
            with patch.dict("os.environ", {"XTUNER_HF_IMPL": val}):
                assert gdn_pkg._hf_impl_enabled() is True
        for val in ("false", "0", ""):
            with patch.dict("os.environ", {"XTUNER_HF_IMPL": val}):
                assert gdn_pkg._hf_impl_enabled() is False

    def test_fla_op_wraps_xtuner_prod_kernel_and_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 XTUNER_HF_IMPL=true 时直接调用 FLAChunkGatedDeltaRuleOp 仍走 XTuner 生产 _chunk_gated_delta_rule 且默认返回 Tensor
        import fla.ops.gated_delta_rule as fla_gdn

        import xtuner.v1.ops.gated_deltanet._chunk_gated_delta_rule as prod_gdn_mod

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        op = FLAChunkGatedDeltaRuleOp()
        monkeypatch.setattr(op, "require_available", lambda device="cuda": None)

        calls: list[dict] = []
        sentinel_state = torch.ones(1, 2, 32, 32)

        def _fake_prod_chunk(q, k, v, g, beta, **kw):
            calls.append(kw)
            return q + k + v, sentinel_state

        def _forbidden_bare_fla(*args, **kwargs):
            raise AssertionError(
                "FLAChunkGatedDeltaRuleOp must not call bare fla.ops.gated_delta_rule.chunk_gated_delta_rule"
            )

        monkeypatch.setattr(prod_gdn_mod, "chunk_gated_delta_rule", _fake_prod_chunk)
        monkeypatch.setattr(fla_gdn, "chunk_gated_delta_rule", _forbidden_bare_fla)

        q, k, v, g, beta, cu = _make_gdn_inputs(torch.float32, "cpu")
        out = op(q, k, v, g, beta, scale=0.5, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
        assert isinstance(out, torch.Tensor)
        torch.testing.assert_close(out, q + k + v)
        assert len(calls) == 1 and calls[0]["scale"] == 0.5
        assert calls[0]["use_qk_l2norm_in_kernel"] is True and calls[0]["output_final_state"] is False

        out_with_state = op(q, k, v, g, beta, use_qk_l2norm_in_kernel=False, output_final_state=True)
        assert isinstance(out_with_state, tuple) and out_with_state[1] is sentinel_state
        assert calls[-1]["use_qk_l2norm_in_kernel"] is False and calls[-1]["output_final_state"] is True

        assert isinstance(TORCH_CHUNK_GATED_DELTA_RULE(q, k, v, g, beta, cu_seqlens=cu), torch.Tensor)

    def test_torch_packed_final_state_and_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 TorchChunkGatedDeltaRuleOp packed 终态 (N,H,K,V) 与逐篇独立终态一致、CUDA 下与 FLA_CHUNK_* 终态一致且参数 fail-fast
        q, k, v, g, beta, cu = _make_gdn_inputs(torch.float32, "cpu", cu_list=(0, 12, 24), seed=201)
        out, state = TORCH_CHUNK_GATED_DELTA_RULE(
            q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True, output_final_state=True
        )
        assert state is not None
        n_docs, heads, k_dim, v_dim = cu.shape[0] - 1, q.shape[2], q.shape[3], v.shape[3]
        assert state.shape == (n_docs, heads, k_dim, v_dim) and out.shape == q.shape
        _, s0 = TORCH_CHUNK_GATED_DELTA_RULE(
            q[:, :12],
            k[:, :12],
            v[:, :12],
            g[:, :12],
            beta[:, :12],
            use_qk_l2norm_in_kernel=True,
            output_final_state=True,
        )
        _, s1 = TORCH_CHUNK_GATED_DELTA_RULE(
            q[:, 12:],
            k[:, 12:],
            v[:, 12:],
            g[:, 12:],
            beta[:, 12:],
            use_qk_l2norm_in_kernel=True,
            output_final_state=True,
        )
        assert s0 is not None and s1 is not None
        torch.testing.assert_close(state, torch.cat([s0, s1], dim=0))

        with pytest.raises(NotImplementedError):
            TORCH_CHUNK_GATED_DELTA_RULE(q, k, v, g, beta, initial_state=torch.ones(1, heads, k_dim, v_dim))
        with pytest.raises(NotImplementedError):
            TORCH_CHUNK_GATED_DELTA_RULE(q, k, v, g, beta, transpose_state_layout=True)
        with pytest.raises(TypeError):
            TORCH_CHUNK_GATED_DELTA_RULE(q, k, v, g, beta, unknown_option=True)  # type: ignore[call-overload]

        if torch.cuda.is_available() and FLA_CHUNK_GATED_DELTA_RULE.is_available("cuda"):
            monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
            qc, kc, vc, gc, bc, cuc = _make_gdn_inputs(torch.float32, "cuda", cu_list=(0, 12, 24), seed=202)
            t_out, t_state = TORCH_CHUNK_GATED_DELTA_RULE(
                qc, kc, vc, gc, bc, cu_seqlens=cuc, use_qk_l2norm_in_kernel=True, output_final_state=True
            )
            fla_out, fla_state = FLA_CHUNK_GATED_DELTA_RULE(
                qc,
                kc,
                vc,
                gc,
                bc,
                cu_seqlens=cuc,
                cu_seqlens_cpu=cuc.cpu(),
                use_qk_l2norm_in_kernel=True,
                output_final_state=True,
            )
            assert t_state is not None and fla_state is not None
            assert t_state.shape == (2, heads, k_dim, v_dim) and fla_state.shape == t_state.shape
            torch.testing.assert_close(t_out, fla_out, atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(t_state, fla_state, atol=2e-3, rtol=2e-3)

    def test_torch_packed_final_state_empty_doc_edges(self) -> None:
        # 验证 TorchChunkGatedDeltaRuleOp 在 T=0、前导/中间空文档下终态精确置零且非空文档匹配单篇独立终态，batch!=1 抛 ValueError
        for cu_list in ((0,), (0, 0)):
            q, k, v, g, beta, cu = _make_gdn_inputs(torch.float32, "cpu", cu_list=cu_list, seed=401)
            out, state = TORCH_CHUNK_GATED_DELTA_RULE(
                q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True, output_final_state=True
            )
            assert state is not None
            assert out.shape == (1, 0, 2, 32) and state.shape == (len(cu_list) - 1, 2, 32, 32)
            assert torch.count_nonzero(state).item() == 0

        q, k, v, g, beta, cu = _make_gdn_inputs(torch.float32, "cpu", cu_list=(0, 0, 4), seed=402)
        out_lead, state_lead = TORCH_CHUNK_GATED_DELTA_RULE(
            q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True, output_final_state=True
        )
        assert state_lead is not None and state_lead.shape == (2, 2, 32, 32)
        assert out_lead.shape == q.shape and torch.count_nonzero(state_lead[0]).item() == 0
        _, s_lead = TORCH_CHUNK_GATED_DELTA_RULE(
            q[:, 0:4],
            k[:, 0:4],
            v[:, 0:4],
            g[:, 0:4],
            beta[:, 0:4],
            use_qk_l2norm_in_kernel=True,
            output_final_state=True,
        )
        assert s_lead is not None
        torch.testing.assert_close(state_lead[1], s_lead[0])

        q, k, v, g, beta, cu = _make_gdn_inputs(torch.float32, "cpu", cu_list=(0, 2, 2, 4), seed=403)
        _, state_mid = TORCH_CHUNK_GATED_DELTA_RULE(
            q, k, v, g, beta, cu_seqlens=cu, use_qk_l2norm_in_kernel=True, output_final_state=True
        )
        assert state_mid is not None and state_mid.shape == (3, 2, 32, 32)
        assert torch.count_nonzero(state_mid[1]).item() == 0
        _, s0 = TORCH_CHUNK_GATED_DELTA_RULE(
            q[:, 0:2],
            k[:, 0:2],
            v[:, 0:2],
            g[:, 0:2],
            beta[:, 0:2],
            use_qk_l2norm_in_kernel=True,
            output_final_state=True,
        )
        _, s2 = TORCH_CHUNK_GATED_DELTA_RULE(
            q[:, 2:4],
            k[:, 2:4],
            v[:, 2:4],
            g[:, 2:4],
            beta[:, 2:4],
            use_qk_l2norm_in_kernel=True,
            output_final_state=True,
        )
        assert s0 is not None and s2 is not None
        torch.testing.assert_close(state_mid[0], s0[0])
        torch.testing.assert_close(state_mid[2], s2[0])

        q2, k2, v2 = torch.randn(2, 4, 2, 32), torch.randn(2, 4, 2, 32), torch.randn(2, 4, 2, 32)
        g2, b2, cu2 = torch.full((2, 4, 2), -0.1), torch.full((2, 4, 2), 0.5), torch.tensor([0, 4])
        with pytest.raises(ValueError, match="cu_seqlens requires batch size 1, got 2"):
            TORCH_CHUNK_GATED_DELTA_RULE(q2, k2, v2, g2, b2, cu_seqlens=cu2, use_qk_l2norm_in_kernel=True)
        with pytest.raises(ValueError, match="cu_seqlens requires batch size 1, got 2"):
            TORCH_CHUNK_GATED_DELTA_RULE(
                q2, k2, v2, g2, b2, cu_seqlens=cu2, use_qk_l2norm_in_kernel=True, output_final_state=True
            )


class TestTorchChunkGatedDeltaRuleConformance(OpConformanceSuite):
    """TorchChunkGatedDeltaRuleOp 在 CPU 上锚定独立 FP64 逐帧递推真值的 OpConformance 门禁。"""

    SPEC = OpConformanceSpec(
        name="torch_chunk_gated_delta_rule_cpu",
        op=TORCH_CHUNK_GATED_DELTA_RULE,
        make_inputs=lambda dtype, dev: _make_gdn_inputs(dtype, dev),
        call_op=_call_gdn,
        fp64_math_gold_fn=_call_gdn_gold,
        packed_op_fn=lambda x, cu: _gdn_packed_call(TORCH_CHUNK_GATED_DELTA_RULE, x, cu),
        packed_dim=192,
        make_edge_inputs=lambda dev: _gdn_edge_inputs(dev, torch.float32),
        resolve_with_env_fn=lambda: resolve_chunk_gated_delta_rule_op("auto", device="cpu"),
    )


@pytest.mark.gpu
class TestFLAChunkGatedDeltaRuleConformance(OpConformanceSuite):
    """生产 FLA_CHUNK_GATED_DELTA_RULE 的 GPU BF16 OpConformance 门禁与独立 FP32
    严格核验（allow_tf32=False）。"""

    SPEC = OpConformanceSpec(
        name="fla_chunk_gated_delta_rule_gpu",
        op=FLA_CHUNK_GATED_DELTA_RULE,
        make_inputs=lambda dtype, dev: _make_gdn_inputs(dtype, dev),
        call_op=_call_gdn,
        fp64_math_gold_fn=_call_gdn_gold,
        dtypes=(torch.bfloat16,),
        device="cuda",
        packed_op_fn=lambda x, cu: _gdn_packed_call(FLA_CHUNK_GATED_DELTA_RULE, x, cu),
        packed_dim=192,
        make_edge_inputs=lambda dev: _gdn_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_chunk_gated_delta_rule_op("fla", device="cuda"),
        run_determinism=False,
    )

    def setup_method(self, method) -> None:
        self._prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False

    def teardown_method(self, method) -> None:
        torch.backends.cuda.matmul.allow_tf32 = self._prev_tf32

    def test_fla_fp32_strict_matches_fp64_gold(self) -> None:
        # 严格 allow_tf32=False FP32 下用正常与 O2 尖峰压力输入验证候选锚定独立 FP64 Gold（TF32 级 3e-3 rel_l2），
        # 并与 Torch oracle 做有符号上游梯度（linspace）前反向对账（atol=3e-3, rtol=1e-2）且全部梯度非零有限
        spec = self._conformance_spec()
        if self._checked_device(self.SPEC) is None:
            return
        assert torch.backends.cuda.matmul.allow_tf32 is False
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed + 17)
            normal_ins = spec.make_inputs(torch.float32, "cuda")
            stress_ins = self._default_stress_inputs(spec, torch.float32, "cuda")

        for label, ins in (("normal", normal_ins), ("stress", stress_ins)):
            verify_external_gold_anchors(spec, ins, fp64_rel_l2_tol=3e-3)
            verify_oracle_fwd_bwd_parity(
                lambda *xs: _call_gdn(spec.op, xs),
                lambda *xs: _call_gdn(spec.op.oracle_op(), xs),
                ins,
                atol=3e-3,
                rtol=1e-2,
            )
            leaves = tuple(t.detach().clone().requires_grad_(True) if t.is_floating_point() else t for t in ins)
            out = _call_gdn(spec.op, leaves)
            dout = torch.linspace(-0.5, 0.5, steps=out.numel(), device=out.device, dtype=out.dtype).reshape(out.shape)
            for gr in torch.autograd.grad(out, leaves[:5], dout):
                assert torch.isfinite(gr).all() and gr.float().norm().item() > 0, (
                    f"{spec.name} {label} FP32 candidate grad non-finite or zero"
                )

    def test_fla_multichunk_matches_fp64_gold(self) -> None:
        # GPU 生产 chunk_gated_delta_rule 在 T=130（含 64-token 满块与尾块）多文档下前反向匹配独立 FP64 真值
        spec = self._conformance_spec()
        if self._checked_device(spec) is None:
            return
        ins = _make_gdn_inputs(torch.bfloat16, "cuda", cu_list=(0, 65, 130), seed=3141)
        out = _call_gdn(FLA_CHUNK_GATED_DELTA_RULE, ins)
        leaves64 = tuple(t.detach().double().requires_grad_(True) if t.is_floating_point() else t for t in ins)
        gold = _call_gdn_gold(*leaves64)
        assert out.isfinite().all() and gold.isfinite().all()
        assert _rel_l2(out, gold) <= 2e-2

        dout = torch.linspace(-0.5, 0.5, steps=out.numel(), dtype=torch.float64, device=out.device).reshape(out.shape)
        grads_out = torch.autograd.grad(out, ins[:5], dout.to(out.dtype))
        grads_gold = torch.autograd.grad(gold, leaves64[:5], dout)
        for actual, expected in zip(grads_out, grads_gold, strict=True):
            assert actual.float().norm().item() > 0 and expected.norm().item() > 0
            assert _rel_l2(actual, expected) <= 2e-2


def _gdn_dqkwg_fp64_loss(q, k, v, do, h_var, dh, w_var, dv, g_nat, *, scale, state_v_first, spans):
    """`chunk_fwd_o` + 状态递推 + delta-rule `w` 项的纯 FP64 标量目标（对应
    `chunk_bwd_dqkwg`）。"""
    HV = v.shape[2]
    h_chunks = h_var.double().reshape(-1, HV, h_var.shape[-2], h_var.shape[-1])
    dh_chunks = dh.reshape(-1, HV, dh.shape[-2], dh.shape[-1]).double()
    if state_v_first:
        h_chunks = h_chunks.transpose(-1, -2)
        dh_chunks = dh_chunks.transpose(-1, -2)

    loss = torch.zeros((), dtype=torch.float64, device=q.device)
    for i_tg, (b_idx, start, end) in enumerate(spans):
        chunk_len = end - start
        q_c = q[b_idx, start:end].double().transpose(0, 1)
        k_c = k[b_idx, start:end].double().transpose(0, 1)
        v_c = v[b_idx, start:end].double().transpose(0, 1)
        do_c = do[b_idx, start:end].double().transpose(0, 1)
        h_c = h_chunks[i_tg]
        dh_c = dh_chunks[i_tg]
        tril_incl = torch.tril(torch.ones((chunk_len, chunk_len), dtype=torch.bool, device=q.device), diagonal=0)
        qk = torch.matmul(q_c, k_c.transpose(-1, -2))
        if g_nat is not None:
            g_c = g_nat[b_idx, start:end].transpose(0, 1)
            g_last = g_c[:, -1]
            g_diff = torch.where(tril_incl, g_c.unsqueeze(-1) - g_c.unsqueeze(-2), 0.0)
            a_intra = torch.where(tril_incl, qk * torch.exp(g_diff), torch.zeros_like(qk))
            o_c = (torch.matmul(q_c * torch.exp(g_c).unsqueeze(-1), h_c) + torch.matmul(a_intra, v_c)) * scale
            kg_tail = k_c * torch.exp(g_last.unsqueeze(-1) - g_c).unsqueeze(-1)
            h_next = h_c * torch.exp(g_last)[:, None, None] + torch.matmul(kg_tail.transpose(-1, -2), v_c)
        else:
            a_intra = torch.where(tril_incl, qk, torch.zeros_like(qk))
            o_c = (torch.matmul(q_c, h_c) + torch.matmul(a_intra, v_c)) * scale
            h_next = h_c + torch.matmul(k_c.transpose(-1, -2), v_c)
        loss = loss + (o_c * do_c).sum() + (h_next * dh_c).sum()
        if w_var is not None and dv is not None:
            w_c = w_var[b_idx, start:end].double().transpose(0, 1)
            dv_c = dv[b_idx, start:end].double().transpose(0, 1)
            loss = loss + (-torch.matmul(w_c, h_c) * dv_c).sum()
    return loss


class TestGatedDeltaNetBackwardMathTruth:
    """`_pytorch_chunk_bwd_dqkwg` 对独立 FP64 GatedDeltaNet 递推目标 autograd
    的数学真值测试。"""

    @pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    @pytest.mark.parametrize("varlen", [False, True])
    @pytest.mark.parametrize("use_w", [True, False])
    @pytest.mark.parametrize("use_g", [True, False])
    @pytest.mark.parametrize("state_v_first", [False, True])
    def test_chunk_bwd_dqkwg_matches_fp64_autograd(
        self, device: str, varlen: bool, use_w: bool, use_g: bool, state_v_first: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 覆盖 state_v_first 两种状态布局、g 衰减开关、w/dv 项开关与定长/打包 cu_seqlens，验证 dq、dk、dw、dg 对账 FP64（atol<=1e-5）
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        install_fla_tilelang_guards()
        bt, heads, k_dim, v_dim = 8, 2, 16, 16
        scale = float(k_dim) ** -0.5
        gen = torch.Generator(device="cpu").manual_seed(
            211 + int(varlen) * 5 + int(use_w) * 11 + int(use_g) * 17 + int(state_v_first) * 23
        )

        if varlen:
            batch = 1
            cu_list = [0, 10, 18, 29]
            seq_len = cu_list[-1]
            cu_seqlens = torch.tensor(cu_list, dtype=torch.long, device=device)
            doc_chunk_pairs = [
                (s, c) for s in range(len(cu_list) - 1) for c in range((cu_list[s + 1] - cu_list[s] + bt - 1) // bt)
            ]
            chunk_indices = torch.tensor(doc_chunk_pairs, dtype=torch.long, device=device)
            spans = [
                (0, cu_list[s] + c * bt, min(cu_list[s + 1], cu_list[s] + (c + 1) * bt)) for s, c in doc_chunk_pairs
            ]
        else:
            batch = 2
            seq_len = 19
            cu_seqlens = None
            chunk_indices = None
            spans = [(b, start, min(seq_len, start + bt)) for b in range(batch) for start in range(0, seq_len, bt)]
        nt = len(spans) // batch

        q = F.normalize(torch.randn(batch, seq_len, heads, k_dim, generator=gen) * 0.8, p=2, dim=-1).to(device)
        k = F.normalize(torch.randn(batch, seq_len, heads, k_dim, generator=gen) * 0.8, p=2, dim=-1).to(device)
        v = (torch.randn(batch, seq_len, heads, v_dim, generator=gen) * 0.6).to(device)
        do = (torch.randn(batch, seq_len, heads, v_dim, generator=gen) * 0.5).to(device)
        h_shape = (batch, nt, heads, v_dim, k_dim) if state_v_first else (batch, nt, heads, k_dim, v_dim)
        h = (torch.randn(*h_shape, generator=gen) * 0.4).to(device)
        dh = (torch.randn(*h_shape, generator=gen) * 0.4).to(device)
        w = (torch.randn(batch, seq_len, heads, k_dim, generator=gen) * 0.5).to(device) if use_w else None
        dv = (torch.randn(batch, seq_len, heads, v_dim, generator=gen) * 0.5).to(device) if use_w else None

        # 每 chunk 标量自然对数步衰减累加后转为 log2 累计门控（FLA `chunk_local_cumsum(scale=RCP_LN2)` 口径）
        g_log2 = None
        if use_g:
            g_log2 = torch.zeros(batch, seq_len, heads, dtype=torch.float32)
            for b_idx, start, end in spans:
                step_g_nat = -0.05 - 0.4 * torch.rand(end - start, heads, generator=gen)
                g_log2[b_idx, start:end] = (step_g_nat.cumsum(dim=0) / math.log(2.0)).float()
            g_log2 = g_log2.to(device)

        dq, dk, dw, dg = _pytorch_chunk_bwd_dqkwg(
            q=q,
            k=k,
            v=v,
            do=do,
            h=h,
            dh=dh,
            w=w,
            g=g_log2,
            g_gamma=None,
            dv=dv,
            scale=scale,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,  # type: ignore[arg-type]
            chunk_size=bt,
            chunk_indices=chunk_indices,  # type: ignore[arg-type]
        )
        assert dq.shape == q.shape and dk.shape == k.shape
        if use_w:
            assert dw is not None and dw.shape == (batch, seq_len, heads, k_dim)
        else:
            assert dw is None
        if use_g:
            assert dg is not None and dg.shape == (batch, seq_len, heads)
        else:
            assert dg is None

        q_l = q.double().detach().requires_grad_(True)
        k_l = k.double().detach().requires_grad_(True)
        w_l = w.double().detach().requires_grad_(True) if w is not None else None
        g_nat_l = (g_log2.double() * math.log(2.0)).detach().requires_grad_(True) if g_log2 is not None else None

        loss = _gdn_dqkwg_fp64_loss(
            q_l, k_l, v, do, h, dh, w_l, dv, g_nat_l, scale=scale, state_v_first=state_v_first, spans=spans
        )
        targets: list[torch.Tensor] = [q_l, k_l]
        if w_l is not None:
            targets.append(w_l)
        if g_nat_l is not None:
            targets.append(g_nat_l)
        grads = torch.autograd.grad(loss, targets)
        dq_ref, dk_ref = grads[0], grads[1]
        dw_ref = grads[2] if w_l is not None else None
        dg_ref = grads[-1] if g_nat_l is not None else None

        assert dq_ref.norm().item() > 0 and dk_ref.norm().item() > 0
        for name, actual, expected in (("dq", dq, dq_ref), ("dk", dk, dk_ref)):
            max_err = (actual.double() - expected).abs().max().item()
            assert max_err <= 1e-5, f"GDN {name} max_err={max_err:.3e} > 1e-5"
        if dw_ref is not None:
            assert dw is not None and dw_ref.norm().item() > 0
            max_dw_err = (dw.double() - dw_ref).abs().max().item()
            assert max_dw_err <= 1e-5, f"GDN dw max_err={max_dw_err:.3e} > 1e-5"
        if dg_ref is not None:
            assert dg is not None and dg_ref.norm().item() > 0
            max_dg_err = (dg.double() - dg_ref).abs().max().item()
            assert max_dg_err <= 1e-5, f"GDN dg max_err={max_dg_err:.3e} > 1e-5"
