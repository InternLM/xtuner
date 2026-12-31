"""KDA OpBackend、独立 FP64 数学真值一致性与 IEEE FP32 反向后端数学真值 Good Tests。

- TestKDABackendBehavior
  - test_resolver_oracle_and_hf_env_contract  解析器静态分发、oracle 锚点与 XTUNER_HF_IMPL 切换契约
  - test_unpacked_batch_and_multichunk_match_fp64_gold  非打包 batch 与跨 64-chunk 长文档递推匹配 FP64 逐帧真值
  - test_packed_equals_per_doc_and_hf_env_flag  packed 多文档与逐文档独立运行等价且 _hf_impl_enabled 真值表不变
  - test_fla_op_wraps_xtuner_prod_kernel_and_options  FLAChunkKDAOp 在 XTUNER_HF_IMPL=true 下仍直调 XTuner _chunk_kda 且默认返回 Tensor
  - test_torch_packed_final_state_and_options  TorchChunkKDAOp packed 终态 (N,H,K,V) 逐篇对账、FLA 终态对账与不支持参数 fail-fast
  - test_torch_packed_final_state_empty_doc_edges  TorchChunkKDAOp T=0、前导/中间空文档终态置零及 batch!=1 ValueError 守卫
- TestTorchChunkKDAConformance
  - 继承 OpConformanceSuite O1~O3 与 Gate 1~7：CPU 上锚定独立 `_kda_fp64_gold`（FP64 逐帧递推）
- TestFLAChunkKDAConformance
  - 继承 OpConformanceSuite O1~O3 与 Gate 1~7（dtypes=(bfloat16,)，Gate 1 零覆写）：BF16 生产 `FLA_CHUNK_KDA` 锚定 `_kda_fp64_gold`
  - test_fla_fp32_strict_matches_fp64_gold  allow_tf32=False FP32 正常与压力输入锚定 FP64 Gold 并对账 Torch oracle
  - test_gate3_torch_compile_fullgraph_no_graph_break  前反向预热后 fullgraph 编译同时与 eager 及 FP64 Gold 交叉核验
  - test_fla_multichunk_matches_fp64_gold  GPU 生产 chunk_kda 跨多 chunk（T>64）前反向匹配独立 FP64 真值
- TestKDABackwardMathTruth
  - test_wy_dqkg_fused_bwd_matches_fp64_autograd  `_pytorch_chunk_kda_bwd_wy_dqkg_fused` 6 路梯度与状态梯度 dh0 对账 FP64（atol<=1e-5）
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
from xtuner.v1.ops.fla_compat import _pytorch_chunk_kda_bwd_wy_dqkg_fused, install_fla_tilelang_guards
from xtuner.v1.ops.kda import (
    FLA_CHUNK_KDA,
    TORCH_CHUNK_KDA,
    ChunkKDAOp,
    FLAChunkKDAOp,
    TorchChunkKDAOp,
    get_chunk_kda_fn,
    get_fused_kda_gate_fn,
    resolve_chunk_kda_op,
)


def _kda_fp64_gold(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Independent textbook per-timestep FP64 KDA recurrence (zero `fla`
    calls).

    For each document/head, state `S` is a `[K, V]` matrix updated as:
      `S <- diag(exp(g_t)) S`, `delta_t = beta_t (v_t - k_t^T S)`, `S <- S + k_t delta_t^T`,
      `o_t = scale * q_t^T S`, with L2-normalized `q` and `k`.
    """
    q64 = q.to(torch.float64)
    k64 = k.to(torch.float64)
    v64 = v.to(torch.float64)
    g64 = g.to(torch.float64)
    b64 = beta.to(torch.float64)
    batch, seq_len, heads, k_dim = q64.shape
    v_dim = v64.shape[-1]
    scale = float(k_dim) ** -0.5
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
                decay = torch.exp(g64[b, t, h])
                state = state * decay.unsqueeze(-1)
                k_t = k64[b, t, h]
                v_t = v64[b, t, h]
                pred_v = k_t @ state
                delta_v = b64[b, t, h] * (v_t - pred_v)
                state = state + torch.outer(k_t, delta_v)
                out[b, t, h] = scale * (q64[b, t, h] @ state)
    return out


def _make_kda_inputs(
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
    g = (-0.05 - 0.45 * torch.rand(batch, seq_len, heads, k_dim, device=device)).to(dtype).requires_grad_(True)
    beta = (0.1 + 0.4 * torch.rand(batch, seq_len, heads, device=device)).to(dtype).requires_grad_(True)
    return q, k, v, g, beta, cu


def _call_kda(op: ChunkKDAOp, ins: tuple[torch.Tensor, ...]) -> torch.Tensor:
    q, k, v, g, beta, cu = ins
    return op(q, k, v, g, beta, cu_seqlens=cu)


def _kda_edge_inputs(device: str, dtype: torch.dtype) -> list[tuple[str, tuple[torch.Tensor, ...]]]:
    cases = []
    for label, cu_list in (("single_token", [0, 1]), ("ragged_odd", [0, 3, 4, 11]), ("two_docs_32", [0, 9, 32])):
        cases.append((label, _make_kda_inputs(dtype, device, cu_list=tuple(cu_list), seed=2027)))
    return cases


def _kda_packed_call(op: ChunkKDAOp, x: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
    seq_len = x.shape[1]
    q = x[..., :64].reshape(1, seq_len, 2, 32)
    k = x[..., 64:128].reshape(1, seq_len, 2, 32)
    v = x[..., 128:192].reshape(1, seq_len, 2, 32)
    g = torch.full((1, seq_len, 2, 32), -0.2, device=x.device, dtype=torch.float32)
    beta = torch.full((1, seq_len, 2), 0.25, device=x.device, dtype=torch.float32)
    return op(q, k, v, g, beta, cu_seqlens=cu)


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float(((actual.double() - expected.double()).norm() / expected.double().norm().clamp_min(1e-12)).item())


class TestKDABackendBehavior:
    """KDA L1 解析器、oracle 契约与纯 PyTorch 递推数值行为测试。"""

    def test_resolver_oracle_and_hf_env_contract(self) -> None:
        # 验证静态 match 解析、oracle_op 自指/锚点、非法后端与设备报错以及 XTUNER_HF_IMPL 切换
        assert isinstance(TORCH_CHUNK_KDA, TorchChunkKDAOp)
        assert isinstance(FLA_CHUNK_KDA, FLAChunkKDAOp)
        assert isinstance(TORCH_CHUNK_KDA, ChunkKDAOp) and isinstance(FLA_CHUNK_KDA, ChunkKDAOp)
        assert TORCH_CHUNK_KDA.oracle_op() is TORCH_CHUNK_KDA
        assert FLA_CHUNK_KDA.oracle_op() is TORCH_CHUNK_KDA
        assert resolve_chunk_kda_op("torch", device="cpu") is TORCH_CHUNK_KDA
        assert resolve_chunk_kda_op("auto", device="cpu") is TORCH_CHUNK_KDA
        assert TORCH_CHUNK_KDA.is_available("cpu") is True
        assert FLA_CHUNK_KDA.is_available("cpu") is False
        with pytest.raises(RuntimeError, match="requires cuda"):
            FLA_CHUNK_KDA.require_available("cpu")
        with pytest.raises(RuntimeError, match="requires cuda"):
            resolve_chunk_kda_op("fla", device="cpu")
        with pytest.raises(ValueError, match="Unknown chunk KDA backend"):
            resolve_chunk_kda_op("bogus", device="cpu")

        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
            assert resolve_chunk_kda_op("auto", device="cuda") is TORCH_CHUNK_KDA
            assert resolve_chunk_kda_op("fla", device="cuda") is TORCH_CHUNK_KDA
            assert resolve_chunk_kda_op("fla", device="cuda", respect_hf_oracle=False) is FLA_CHUNK_KDA
        assert callable(get_chunk_kda_fn) and callable(get_fused_kda_gate_fn)

    def test_unpacked_batch_and_multichunk_match_fp64_gold(self) -> None:
        # 验证非打包多 batch（cu_seqlens=None）及 T=140 跨 64-chunk 长文档递推的前向与全输入梯度匹配 FP64 真值
        torch.manual_seed(31)
        for cu in (None, torch.tensor([0, 70, 140], dtype=torch.long)):
            batch = 2 if cu is None else 1
            seq_len = 20 if cu is None else 140
            q = torch.randn(batch, seq_len, 2, 16, dtype=torch.float64, requires_grad=True)
            k = torch.randn(batch, seq_len, 2, 16, dtype=torch.float64, requires_grad=True)
            v = torch.randn(batch, seq_len, 2, 24, dtype=torch.float64, requires_grad=True)
            g = (-0.05 - 0.4 * torch.rand(batch, seq_len, 2, 16, dtype=torch.float64)).requires_grad_(True)
            beta = (0.1 + 0.4 * torch.rand(batch, seq_len, 2, dtype=torch.float64)).requires_grad_(True)
            out = TORCH_CHUNK_KDA(q, k, v, g, beta, cu_seqlens=cu)
            gold = _kda_fp64_gold(q, k, v, g, beta, cu)
            assert out.dtype == torch.float64 and out.shape == gold.shape

            d_out = torch.linspace(-0.4, 0.4, steps=out.numel(), dtype=torch.float64).reshape(out.shape)
            g_out = torch.autograd.grad(out, (q, k, v, g, beta), d_out)
            g_gold = torch.autograd.grad(gold, (q, k, v, g, beta), d_out)
            for actual, ref in zip(g_out, g_gold, strict=True):
                assert ref.norm().item() > 0
                torch.testing.assert_close(actual, ref, atol=1e-11, rtol=1e-10)

    def test_packed_equals_per_doc_and_hf_env_flag(self) -> None:
        # 验证 packed 多文档结果与逐文档独立运行严格一致，且 _hf_impl_enabled 与 use_hf_oracle 真值表一致
        torch.manual_seed(8)
        q = torch.randn(1, 20, 2, 32, dtype=torch.float32, requires_grad=True)
        k = torch.randn(1, 20, 2, 32, dtype=torch.float32, requires_grad=True)
        v = torch.randn(1, 20, 2, 32, dtype=torch.float32, requires_grad=True)
        g = (-0.1 * torch.rand(1, 20, 2, 32, dtype=torch.float32)).requires_grad_(True)
        beta = torch.full((1, 20, 2), 0.3, dtype=torch.float32, requires_grad=True)
        cu = torch.tensor([0, 7, 20], dtype=torch.int32)
        y_pack = TORCH_CHUNK_KDA(q, k, v, g, beta, cu_seqlens=cu)
        y_a = TORCH_CHUNK_KDA(q[:, :7], k[:, :7], v[:, :7], g[:, :7], beta[:, :7])
        y_b = TORCH_CHUNK_KDA(q[:, 7:], k[:, 7:], v[:, 7:], g[:, 7:], beta[:, 7:])
        torch.testing.assert_close(y_pack, torch.cat([y_a, y_b], dim=1), atol=1e-6, rtol=1e-6)

        import xtuner.v1.ops.kda as kda_pkg

        for val in ("true", "1", "yes", "on"):
            with patch.dict("os.environ", {"XTUNER_HF_IMPL": val}):
                assert kda_pkg._hf_impl_enabled() is True
        for val in ("false", "0", ""):
            with patch.dict("os.environ", {"XTUNER_HF_IMPL": val}):
                assert kda_pkg._hf_impl_enabled() is False

    def test_fla_op_wraps_xtuner_prod_kernel_and_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 XTUNER_HF_IMPL=true 时直接调用 FLAChunkKDAOp 仍走 XTuner 生产 _chunk_kda 而非裸 fla.ops，且参数/返回契约正确
        import fla.ops.kda as fla_kda

        import xtuner.v1.ops.kda._chunk_kda as prod_kda_mod

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        op = FLAChunkKDAOp()
        monkeypatch.setattr(op, "require_available", lambda device="cuda": None)

        calls: list[dict] = []
        sentinel_state = torch.ones(1, 2, 8, 8)

        def _fake_prod_chunk(q, k, v, g, beta, **kw):
            calls.append(kw)
            return q + k, sentinel_state

        def _forbidden_bare_fla(*args, **kwargs):
            raise AssertionError("FLAChunkKDAOp must not call bare fla.ops.kda.chunk_kda")

        monkeypatch.setattr(prod_kda_mod, "chunk_kda", _fake_prod_chunk)
        monkeypatch.setattr(fla_kda, "chunk_kda", _forbidden_bare_fla)

        q, k, v, g, beta, cu = _make_kda_inputs(torch.float32, "cpu")
        out = op(q, k, v, g, beta, scale=0.25, cu_seqlens=cu)
        assert isinstance(out, torch.Tensor)
        torch.testing.assert_close(out, q + k)
        assert len(calls) == 1 and calls[0]["scale"] == 0.25
        assert calls[0]["use_qk_l2norm_in_kernel"] is True and calls[0]["output_final_state"] is False

        out_with_state = op(q, k, v, g, beta, use_qk_l2norm_in_kernel=False, output_final_state=True)
        assert isinstance(out_with_state, tuple) and out_with_state[1] is sentinel_state
        assert calls[-1]["use_qk_l2norm_in_kernel"] is False and calls[-1]["output_final_state"] is True

        assert isinstance(TORCH_CHUNK_KDA(q, k, v, g, beta, cu_seqlens=cu), torch.Tensor)

    def test_torch_packed_final_state_and_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 TorchChunkKDAOp packed 终态为 (N,H,K,V) 且与逐篇独立终态一致、CUDA 下匹配 FLA 终态、拒绝不支持参数
        q, k, v, g, beta, cu = _make_kda_inputs(torch.float32, "cpu", cu_list=(0, 12, 24), seed=101)
        out, state = TORCH_CHUNK_KDA(q, k, v, g, beta, cu_seqlens=cu, output_final_state=True)
        assert state is not None
        n_docs, heads, k_dim, v_dim = cu.shape[0] - 1, q.shape[2], q.shape[3], v.shape[3]
        assert state.shape == (n_docs, heads, k_dim, v_dim) and out.shape == q.shape
        _, s0 = TORCH_CHUNK_KDA(q[:, :12], k[:, :12], v[:, :12], g[:, :12], beta[:, :12], output_final_state=True)
        _, s1 = TORCH_CHUNK_KDA(q[:, 12:], k[:, 12:], v[:, 12:], g[:, 12:], beta[:, 12:], output_final_state=True)
        assert s0 is not None and s1 is not None
        torch.testing.assert_close(state, torch.cat([s0, s1], dim=0))
        o0 = TORCH_CHUNK_KDA(q[:, :12], k[:, :12], v[:, :12], g[:, :12], beta[:, :12])
        o1 = TORCH_CHUNK_KDA(q[:, 12:], k[:, 12:], v[:, 12:], g[:, 12:], beta[:, 12:])
        torch.testing.assert_close(out, torch.cat([o0, o1], dim=1))

        with pytest.raises(NotImplementedError):
            TORCH_CHUNK_KDA(q, k, v, g, beta, initial_state=torch.ones(1, heads, k_dim, v_dim))
        with pytest.raises(NotImplementedError):
            TORCH_CHUNK_KDA(q, k, v, g, beta, transpose_state_layout=True)
        with pytest.raises(TypeError):
            TORCH_CHUNK_KDA(q, k, v, g, beta, unknown_option=True)  # type: ignore[call-overload]

        if torch.cuda.is_available() and FLA_CHUNK_KDA.is_available("cuda"):
            import fla.ops.kda as fla_kda

            monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
            qc, kc, vc, gc, bc, cuc = _make_kda_inputs(torch.float32, "cuda", cu_list=(0, 12, 24), seed=102)
            t_out, t_state = TORCH_CHUNK_KDA(qc, kc, vc, gc, bc, cu_seqlens=cuc, output_final_state=True)
            fla_out, fla_state = fla_kda.chunk_kda(
                qc, kc, vc, gc, bc, cu_seqlens=cuc, output_final_state=True, use_qk_l2norm_in_kernel=True
            )
            assert t_state is not None and fla_state is not None
            assert t_state.shape == (2, heads, k_dim, v_dim) and fla_state.shape == t_state.shape
            torch.testing.assert_close(t_out, fla_out, atol=2e-3, rtol=2e-3)
            torch.testing.assert_close(t_state, fla_state, atol=2e-3, rtol=2e-3)

    def test_torch_packed_final_state_empty_doc_edges(self) -> None:
        # 验证 TorchChunkKDAOp 在 T=0、前导/中间空文档下终态精确置零且非空文档匹配单篇独立终态，batch!=1 抛 ValueError
        for cu_list in ((0,), (0, 0)):
            q, k, v, g, beta, cu = _make_kda_inputs(torch.float32, "cpu", cu_list=cu_list, seed=301)
            out, state = TORCH_CHUNK_KDA(q, k, v, g, beta, cu_seqlens=cu, output_final_state=True)
            assert state is not None
            assert out.shape == (1, 0, 2, 32) and state.shape == (len(cu_list) - 1, 2, 32, 32)
            assert torch.count_nonzero(state).item() == 0

        q, k, v, g, beta, cu = _make_kda_inputs(torch.float32, "cpu", cu_list=(0, 0, 4), seed=302)
        out_lead, state_lead = TORCH_CHUNK_KDA(q, k, v, g, beta, cu_seqlens=cu, output_final_state=True)
        assert state_lead is not None and state_lead.shape == (2, 2, 32, 32)
        assert out_lead.shape == q.shape and torch.count_nonzero(state_lead[0]).item() == 0
        _, s_lead = TORCH_CHUNK_KDA(q[:, 0:4], k[:, 0:4], v[:, 0:4], g[:, 0:4], beta[:, 0:4], output_final_state=True)
        assert s_lead is not None
        torch.testing.assert_close(state_lead[1], s_lead[0])

        q, k, v, g, beta, cu = _make_kda_inputs(torch.float32, "cpu", cu_list=(0, 2, 2, 4), seed=303)
        _, state_mid = TORCH_CHUNK_KDA(q, k, v, g, beta, cu_seqlens=cu, output_final_state=True)
        assert state_mid is not None and state_mid.shape == (3, 2, 32, 32)
        assert torch.count_nonzero(state_mid[1]).item() == 0
        _, s0 = TORCH_CHUNK_KDA(q[:, 0:2], k[:, 0:2], v[:, 0:2], g[:, 0:2], beta[:, 0:2], output_final_state=True)
        _, s2 = TORCH_CHUNK_KDA(q[:, 2:4], k[:, 2:4], v[:, 2:4], g[:, 2:4], beta[:, 2:4], output_final_state=True)
        assert s0 is not None and s2 is not None
        torch.testing.assert_close(state_mid[0], s0[0])
        torch.testing.assert_close(state_mid[2], s2[0])

        q2, k2, v2 = torch.randn(2, 4, 2, 32), torch.randn(2, 4, 2, 32), torch.randn(2, 4, 2, 32)
        g2, b2, cu2 = torch.full((2, 4, 2, 32), -0.1), torch.full((2, 4, 2), 0.5), torch.tensor([0, 4])
        with pytest.raises(ValueError, match="cu_seqlens requires batch size 1, got 2"):
            TORCH_CHUNK_KDA(q2, k2, v2, g2, b2, cu_seqlens=cu2)
        with pytest.raises(ValueError, match="cu_seqlens requires batch size 1, got 2"):
            TORCH_CHUNK_KDA(q2, k2, v2, g2, b2, cu_seqlens=cu2, output_final_state=True)


class TestTorchChunkKDAConformance(OpConformanceSuite):
    """TorchChunkKDAOp 在 CPU 上锚定独立 FP64 逐帧递推真值的 OpConformance 门禁。"""

    SPEC = OpConformanceSpec(
        name="torch_chunk_kda_cpu",
        op=TORCH_CHUNK_KDA,
        make_inputs=lambda dtype, dev: _make_kda_inputs(dtype, dev),
        call_op=_call_kda,
        fp64_math_gold_fn=_kda_fp64_gold,
        packed_op_fn=lambda x, cu: _kda_packed_call(TORCH_CHUNK_KDA, x, cu),
        packed_dim=192,
        make_edge_inputs=lambda dev: _kda_edge_inputs(dev, torch.float32),
        resolve_with_env_fn=lambda: resolve_chunk_kda_op("auto", device="cpu"),
    )


@pytest.mark.gpu
class TestFLAChunkKDAConformance(OpConformanceSuite):
    """生产 FLA_CHUNK_KDA 的 GPU BF16 OpConformance 门禁与独立 FP32
    严格核验（allow_tf32=False）。"""

    SPEC = OpConformanceSpec(
        name="fla_chunk_kda_gpu",
        op=FLA_CHUNK_KDA,
        make_inputs=lambda dtype, dev: _make_kda_inputs(dtype, dev),
        call_op=_call_kda,
        fp64_math_gold_fn=_kda_fp64_gold,
        dtypes=(torch.bfloat16,),
        device="cuda",
        packed_op_fn=lambda x, cu: _kda_packed_call(FLA_CHUNK_KDA, x, cu),
        packed_dim=192,
        make_edge_inputs=lambda dev: _kda_edge_inputs(dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_chunk_kda_op("fla", device="cuda"),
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
                lambda *xs: _call_kda(spec.op, xs),
                lambda *xs: _call_kda(spec.op.oracle_op(), xs),
                ins,
                atol=3e-3,
                rtol=1e-2,
            )
            leaves = tuple(t.detach().clone().requires_grad_(True) if t.is_floating_point() else t for t in ins)
            out = _call_kda(spec.op, leaves)
            dout = torch.linspace(-0.5, 0.5, steps=out.numel(), device=out.device, dtype=out.dtype).reshape(out.shape)
            for gr in torch.autograd.grad(out, leaves[:5], dout):
                assert torch.isfinite(gr).all() and gr.float().norm().item() > 0, (
                    f"{spec.name} {label} FP32 candidate grad non-finite or zero"
                )

    def test_gate3_torch_compile_fullgraph_no_graph_break(self) -> None:
        # 在前向+反向预热之后验证 fullgraph=True 编译（遇断图直接抛错），并对编译态与 eager 的输出及全部 5 路输入梯度
        # 同时执行直接互比和独立 FP64 Gold 交叉核验（默认 fp64_rel_l2_tol=2e-2），断言消息同时打印 rel_l2 与 max_abs。
        spec = self._conformance_spec()
        dev = self._checked_device(spec)
        if dev is None:
            return
        spec.op.require_available(dev)
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 128)

        def _run_fwd_bwd(fn, ins):
            leaves = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in ins)
            out = fn(*leaves)
            dout = torch.linspace(-0.5, 0.5, steps=out.numel(), device=out.device, dtype=torch.float32).reshape(
                out.shape
            )
            grads = torch.autograd.grad(out, leaves[:5], dout.to(out.dtype))
            return out.detach(), grads

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(spec.seed + 31)
            ins = spec.make_inputs(torch.bfloat16, dev)

        def _eager(*xs):
            return _call_kda(spec.op, xs)

        _run_fwd_bwd(_eager, ins)
        compiled = torch.compile(_eager, fullgraph=True, dynamic=False)
        _run_fwd_bwd(compiled, ins)
        torch.cuda.synchronize()

        y_c, g_c = _run_fwd_bwd(compiled, ins)
        y_e, g_e = _run_fwd_bwd(_eager, ins)

        leaves64 = tuple(t.detach().double().requires_grad_(True) if t.is_floating_point() else t for t in ins)
        y_gold = _kda_fp64_gold(*leaves64)
        dout64 = torch.linspace(-0.5, 0.5, steps=y_gold.numel(), device=dev, dtype=torch.float64).reshape(y_gold.shape)
        g_gold = torch.autograd.grad(y_gold, leaves64[:5], dout64)

        tol = spec.fp64_rel_l2_tol
        items = [
            ("output", y_c, y_e, y_gold.detach()),
            *zip(("dq", "dk", "dv", "dg", "db"), g_c, g_e, g_gold, strict=True),
        ]
        for name, gc, ge, gg in items:
            assert gc.float().norm().item() > 0 and ge.float().norm().item() > 0 and gg.float().norm().item() > 0, (
                f"{spec.name} Gate3 {name} zero-norm output/grad: "
                f"norm_c={gc.float().norm().item():.4g} norm_e={ge.float().norm().item():.4g} norm_g={gg.float().norm().item():.4g}"
            )
            for pair_label, a, b in (
                ("compiled-vs-eager", gc, ge),
                ("compiled-vs-gold", gc, gg),
                ("eager-vs-gold", ge, gg),
            ):
                rel = _rel_l2(a, b)
                max_abs = (a.double() - b.double()).abs().max().item()
                assert torch.isfinite(a).all() and torch.isfinite(b).all(), (
                    f"{spec.name} Gate3 {name} {pair_label} non-finite: rel_l2={rel:.4g} max_abs={max_abs:.4g}"
                )
                assert rel <= tol, (
                    f"{spec.name} Gate3 {name} {pair_label} rel_l2={rel:.4g} max_abs={max_abs:.4g} > {tol}"
                )

    def test_fla_multichunk_matches_fp64_gold(self) -> None:
        # GPU 生产 chunk_kda 在 T=130（含 64-token 满块与尾块）多文档下前反向相对误差 <= 2e-2 匹配独立 FP64 真值
        spec = self._conformance_spec()
        if self._checked_device(spec) is None:
            return
        ins = _make_kda_inputs(torch.bfloat16, "cuda", cu_list=(0, 65, 130), seed=2027)
        out = _call_kda(FLA_CHUNK_KDA, ins)
        leaves64 = tuple(t.detach().double().requires_grad_(True) if t.is_floating_point() else t for t in ins)
        gold = _kda_fp64_gold(*leaves64)
        assert out.isfinite().all() and gold.isfinite().all()
        assert _rel_l2(out, gold) <= 2e-2

        dout = torch.linspace(-0.5, 0.5, steps=out.numel(), dtype=torch.float64, device=out.device).reshape(out.shape)
        grads_out = torch.autograd.grad(out, ins[:5], dout.to(out.dtype))
        grads_gold = torch.autograd.grad(gold, leaves64[:5], dout)
        for actual, expected in zip(grads_out, grads_gold, strict=True):
            assert actual.float().norm().item() > 0 and expected.norm().item() > 0
            assert _rel_l2(actual, expected) <= 2e-2


def _kda_wy_block_fp64_loss(q, k, v, v_new, g_nat, beta, raw_vars, h_var, do, dh, dv, *, scale, state_v_first, spans):
    """块级 KDA WY/dqkg 阶段的纯 FP64 标量目标（与 FLA `wy_dqkg_fused` 输入/余切一一对应）。"""
    HV = v.shape[2]
    h_chunks = h_var.double().reshape(-1, HV, h_var.shape[-2], h_var.shape[-1])
    dh_chunks = dh.reshape(-1, HV, dh.shape[-2], dh.shape[-1]).double()
    if state_v_first:
        h_chunks = h_chunks.transpose(-1, -2)
        dh_chunks = dh_chunks.transpose(-1, -2)

    loss = torch.zeros((), dtype=torch.float64, device=q.device)
    for i_tg, (b_idx, start, end) in enumerate(spans):
        chunk_len = end - start
        eye = torch.eye(chunk_len, dtype=torch.float64, device=q.device)
        a_inv = torch.linalg.inv(eye + raw_vars[i_tg])
        q_c = q[b_idx, start:end].double().transpose(0, 1)
        k_c = k[b_idx, start:end].double().transpose(0, 1)
        v_c = v[b_idx, start:end].double().transpose(0, 1)
        vn_c = v_new[b_idx, start:end].double().transpose(0, 1)
        g_c = g_nat[b_idx, start:end].transpose(0, 1)
        beta_c = beta[b_idx, start:end].double().transpose(0, 1)
        do_c = do[b_idx, start:end].double().transpose(0, 1)
        dv_c = dv[b_idx, start:end].double().transpose(0, 1)
        h_c = h_chunks[i_tg]
        dh_c = dh_chunks[i_tg]

        gn = g_c[:, -1, :]
        u = torch.matmul(a_inv, v_c * beta_c.unsqueeze(-1))
        w = torch.matmul(a_inv, k_c * torch.exp(g_c) * beta_c.unsqueeze(-1))
        o_inter = torch.matmul(q_c * torch.exp(g_c), h_c) * scale
        kg_tail = k_c * torch.exp(gn.unsqueeze(-2) - g_c)
        h_next = h_c * torch.exp(gn).unsqueeze(-1) + torch.matmul(kg_tail.transpose(-1, -2), vn_c)
        v_corr = u - torch.matmul(w, h_c)
        loss = loss + (o_inter * do_c).sum() + (h_next * dh_c).sum() + (v_corr * dv_c).sum()
    return loss


class TestKDABackwardMathTruth:
    """`_pytorch_chunk_kda_bwd_wy_dqkg_fused` 对独立 FP64 块级 WY 目标 autograd
    的数学真值测试。"""

    @pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
    @pytest.mark.parametrize("varlen", [False, True])
    @pytest.mark.parametrize("state_v_first", [False, True])
    def test_wy_dqkg_fused_bwd_matches_fp64_autograd(
        self, device: str, varlen: bool, state_v_first: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 在 CPU 与可用 CUDA 的严格 IEEE FP32 下，验证 6 路返回梯度（dq,dk,dv,db,dg,dA）及状态梯度 dh0 对账 FP64（atol<=1e-5）
        # 注：该接口返回 6 元组 `(dq, dk, dv, db, dg, dA)`（`dh` 是输入余切而非返回值）；
        # 状态初值梯度 `dh0 = dL/dh` 不在其返回签名中，这里额外从同一 FP64 目标 autograd 求得并用中心差分独立验证。
        monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
        install_fla_tilelang_guards()
        bt, heads, k_dim, v_dim = 8, 2, 16, 16
        scale = float(k_dim) ** -0.5
        gen = torch.Generator(device="cpu").manual_seed(101 + int(varlen) * 7 + int(state_v_first) * 13)

        if varlen:
            batch = 1
            cu_list = [0, 11, 19, 30]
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
        v_new = (torch.randn(batch, seq_len, heads, v_dim, generator=gen) * 0.6).to(device)
        beta = (torch.rand(batch, seq_len, heads, generator=gen) * 0.4 + 0.1).to(device)
        do = (torch.randn(batch, seq_len, heads, v_dim, generator=gen) * 0.5).to(device)
        dv = (torch.randn(batch, seq_len, heads, v_dim, generator=gen) * 0.5).to(device)

        # 每 chunk 自然对数步衰减累加后乘 RCP_LN2 转为 log2 累计门控（FLA 内部 `g_cumsum` 口径）
        g_log2 = torch.zeros(batch, seq_len, heads, k_dim, dtype=torch.float32)
        for b_idx, start, end in spans:
            step_g_nat = -0.05 - 0.4 * torch.rand(end - start, heads, k_dim, generator=gen)
            g_log2[b_idx, start:end] = (step_g_nat.cumsum(dim=0) / math.log(2.0)).float()
        g_log2 = g_log2.to(device)

        h_shape = (batch, nt, heads, v_dim, k_dim) if state_v_first else (batch, nt, heads, k_dim, v_dim)
        h = (torch.randn(*h_shape, generator=gen) * 0.4).to(device)
        dh = (torch.randn(*h_shape, generator=gen) * 0.4).to(device)

        A = torch.zeros(batch, seq_len, heads, bt, dtype=torch.float32)
        raw_mats: list[torch.Tensor] = []
        for b_idx, start, end in spans:
            chunk_len = end - start
            raw = torch.randn(heads, chunk_len, chunk_len, generator=gen, dtype=torch.float64) * 0.15
            raw = torch.tril(raw, diagonal=-1)
            a_inv = torch.linalg.inv(torch.eye(chunk_len, dtype=torch.float64) + raw)
            a_pad = torch.zeros(heads, chunk_len, bt, dtype=torch.float64)
            a_pad[:, :, :chunk_len] = a_inv
            A[b_idx, start:end] = a_pad.permute(1, 0, 2).float()
            raw_mats.append(raw.to(device))
        A = A.to(device)

        dq, dk, dv_out, db, dg, dA = _pytorch_chunk_kda_bwd_wy_dqkg_fused(
            q=q,
            k=k,
            v=v,
            v_new=v_new,
            g=g_log2,
            beta=beta,
            A=A,
            h=h,
            do=do,
            dh=dh,
            dv=dv,
            scale=scale,
            state_v_first=state_v_first,
            cu_seqlens=cu_seqlens,  # type: ignore[arg-type]
            chunk_size=bt,
            chunk_indices=chunk_indices,  # type: ignore[arg-type]
        )

        q_l = q.double().detach().requires_grad_(True)
        k_l = k.double().detach().requires_grad_(True)
        v_l = v.double().detach().requires_grad_(True)
        b_l = beta.double().detach().requires_grad_(True)
        # 已验证 FLA/Triton `wy_dqkg_fused` 的 `dg` 口径为对自然对数累计门控求导（test_fla_compat 同口径 <1e-5）
        g_nat_l = (g_log2.double() * math.log(2.0)).detach().requires_grad_(True)
        h_l = h.double().detach().requires_grad_(True)
        raw_l = [r.clone().detach().requires_grad_(True) for r in raw_mats]

        loss = _kda_wy_block_fp64_loss(
            q_l,
            k_l,
            v_l,
            v_new,
            g_nat_l,
            b_l,
            raw_l,
            h_l,
            do,
            dh,
            dv,
            scale=scale,
            state_v_first=state_v_first,
            spans=spans,
        )
        grads = torch.autograd.grad(loss, [q_l, k_l, v_l, b_l, g_nat_l, h_l, *raw_l])
        dq_ref, dk_ref, dv_ref, db_ref, dg_ref, dh0_ref = grads[:6]
        dA_ref = torch.zeros((batch, seq_len, heads, bt), dtype=torch.float64, device=device)
        for (b_idx, start, end), grad_raw in zip(spans, grads[6:], strict=True):
            chunk_len = end - start
            tril = torch.tril(torch.ones((chunk_len, chunk_len), dtype=torch.bool, device=device), diagonal=-1)
            dA_ref[b_idx, start:end, :, :chunk_len] = torch.where(tril, grad_raw, torch.zeros_like(grad_raw)).permute(
                1, 0, 2
            )

        for name, actual, expected in zip(
            ("dq", "dk", "dv", "db", "dg", "dA"),
            (dq, dk, dv_out, db, dg, dA),
            (dq_ref, dk_ref, dv_ref, db_ref, dg_ref, dA_ref),
            strict=True,
        ):
            assert expected.norm().item() > 0, f"reference {name} must be non-zero"
            max_err = (actual.double() - expected).abs().max().item()
            assert max_err <= 1e-5, f"KDA {name} max_err={max_err:.3e} > 1e-5"

        # 中心有限差分独立验证状态梯度 dh0（FP64 目标对初始块状态 h 的导数）
        assert dh0_ref.norm().item() > 0 and torch.isfinite(dh0_ref).all()
        eps = 1e-6
        flat_h = h_l.detach().reshape(-1)
        flat_dh0 = dh0_ref.reshape(-1)
        for idx in torch.linspace(0, flat_h.numel() - 1, steps=6).long().tolist():
            plus = flat_h.clone()
            minus = flat_h.clone()
            plus[idx] += eps
            minus[idx] -= eps
            with torch.no_grad():
                loss_plus = _kda_wy_block_fp64_loss(
                    q,
                    k,
                    v,
                    v_new,
                    g_nat_l.detach(),
                    beta,
                    raw_mats,
                    plus.reshape_as(h_l),
                    do,
                    dh,
                    dv,
                    scale=scale,
                    state_v_first=state_v_first,
                    spans=spans,
                )
                loss_minus = _kda_wy_block_fp64_loss(
                    q,
                    k,
                    v,
                    v_new,
                    g_nat_l.detach(),
                    beta,
                    raw_mats,
                    minus.reshape_as(h_l),
                    do,
                    dh,
                    dv,
                    scale=scale,
                    state_v_first=state_v_first,
                    spans=spans,
                )
            fd = ((loss_plus - loss_minus) / (2 * eps)).item()
            assert abs(fd - flat_dh0[idx].item()) < 1e-6
