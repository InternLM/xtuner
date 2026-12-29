"""RoPE 与 QueryScale L1 算子族一致性 Good Tests。

- TestRoPEVariantsBehavior
  - test_split_half_matches_hf_llama_bitwise  SplitHalfRoPEOp 与 HF Llama apply_rotary_pos_emb BF16 逐位一致
  - test_interleaved_and_inverse_roundtrip  InterleavedComplexRoPEOp 与 InverseRoPEOp 互逆且支持 partial 与 k=None
  - test_partial_and_fope_and_legacy_getter  PartialSplitHalfRoPEOp、FoPESepHeadRoPEOp 与 get_apply_rotary_emb 分支兼容
  - test_resolve_rope_npu_guard_and_oracle_switch  NPU partial 限制与 XTUNER_HF_IMPL 下自决 Oracle 切换
  - test_ssmax_query_scale_matches_doc_local_formula  SSMaxQueryScaleOp 精确实现 scale*log(doc_local_pos+2) 且打包零泄漏
  - test_ssmax_query_scale_first_token_of_packed_docs_nonzero  每个打包文档首 token 乘 log(2) 而非归零
- TestSplitHalfRoPEConformance / TestPartialSplitHalfRoPEConformance / TestFoPESepHeadRoPEConformance
  - CPU 上对 SplitHalfRoPEOp / PartialSplitHalfRoPEOp / FoPESepHeadRoPEOp 跑 O1/O2 与 Gate 1~7
- TestInterleavedRoPEConformance / TestInverseRoPEConformance
  - CPU 上对 InterleavedComplexRoPEOp / InverseRoPEOp 跑 O1b FP64 复数乘法 Gold 与 Gate 1~7
- TestSSMaxQueryScaleConformance
  - CPU 上对 SSMaxQueryScaleOp 跑 O1b FP64 log(local_pos+2) Gold、打包零泄漏与 Gate 1~7
"""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest
import torch

from transformers.models.llama.modeling_llama import apply_rotary_pos_emb as hf_apply_rotary_pos_emb
from xtuner._testing.op_conformance import (
    OpConformanceSpec,
    OpConformanceSuite,
    verify_packed_zero_doc_leakage,
)
from xtuner.v1.ops.rotary_emb import (
    FOPE_SEP_HEAD_ROPE,
    INTERLEAVED_ROPE,
    INVERSE_ROPE,
    PARTIAL_SPLIT_HALF_ROPE,
    SPLIT_HALF_ROPE,
    SSMAX_QUERY_SCALE,
    QueryScaleOp,
    SSMaxQueryScaleOp,
    resolve_rope_op,
    rotate_half,
)


def _make_rope_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(21)
    q = torch.randn(1, 4, 12, 16, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, 4, 12, 16, device=device, dtype=dtype, requires_grad=True)
    pos = torch.arange(12, device=device, dtype=torch.float32).unsqueeze(-1)
    inv_freq = torch.linspace(0.5, 2.0, 8, device=device).unsqueeze(0)
    ang = pos * inv_freq
    cos_half, sin_half = ang.cos(), ang.sin()
    cos = torch.cat([cos_half, cos_half], dim=-1).unsqueeze(0).to(dtype)
    sin = torch.cat([sin_half, sin_half], dim=-1).unsqueeze(0).to(dtype)
    return q, k, cos, sin


def _make_interleaved_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(22)
    q = torch.randn(1, 4, 12, 16, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, 4, 12, 16, device=device, dtype=dtype, requires_grad=True)
    pos = torch.arange(12, device=device, dtype=torch.float32).unsqueeze(-1)
    inv_freq = torch.linspace(0.5, 2.0, 4, device=device).unsqueeze(0)
    ang = pos * inv_freq
    # 邻对重复布局 [..., cos0, cos0, cos1, cos1, ...]
    cos = ang.cos().repeat_interleave(2, dim=-1).unsqueeze(0).to(dtype)
    sin = ang.sin().repeat_interleave(2, dim=-1).unsqueeze(0).to(dtype)
    return q, k, cos, sin


def _rope_call(op, ins):
    q_out, k_out = op(ins[0], ins[1], ins[2], ins[3])
    assert k_out is not None
    return q_out + k_out


def _hf_rope_q_gold(q, k, cos, sin):
    qo, ko = hf_apply_rotary_pos_emb(q, k, cos, sin)
    return qo + ko


def _complex_interleaved_gold(q, k, cos, sin, sign=1.0):
    rot_dim = cos.shape[-1]
    c = cos[..., 0::2]
    s = sin[..., 0::2] * sign

    def _rot_one(t):
        tr = t[..., :rot_dim]
        ev, od = tr[..., 0::2], tr[..., 1::2]
        out_ev = ev * c - od * s
        out_od = od * c + ev * s
        inter = torch.stack([out_ev, out_od], dim=-1).flatten(-2)
        return torch.cat([inter, t[..., rot_dim:]], dim=-1) if rot_dim < t.shape[-1] else inter

    # 主输出同时包含 q 与 k 的旋转和，确保 q/k 梯度均被检查
    return _rot_one(q) + _rot_one(k)


class TestRoPEVariantsBehavior:
    """验证各族 RoPE 变体语义、互逆关系、NPU 限制与 SSMax 缩放公式。"""

    def test_split_half_matches_hf_llama_bitwise(self) -> None:
        # 验证 SplitHalfRoPEOp 在 BF16 下与 HF Llama apply_rotary_pos_emb 逐位一致
        q, k, cos, sin = _make_rope_inputs(torch.bfloat16, "cpu")
        qo, ko = SPLIT_HALF_ROPE(q, k, cos, sin)
        qh, kh = hf_apply_rotary_pos_emb(q, k, cos, sin)
        assert ko is not None and kh is not None
        assert torch.equal(qo, qh) and torch.equal(ko, kh)
        assert torch.equal(rotate_half(q), torch.cat([-q[..., 8:], q[..., :8]], dim=-1))

    def test_interleaved_and_inverse_roundtrip(self) -> None:
        # 验证 InterleavedComplexRoPEOp 经 InverseRoPEOp 还原输入，partial 维度与非空 k=None 路径正常
        q = torch.randn(2, 4, 7, 16, dtype=torch.float32, requires_grad=True)
        pos = torch.arange(7, dtype=torch.float32).view(1, 7, 1) * 0.3
        cos = pos.cos().repeat_interleave(2, dim=-1)
        sin = pos.sin().repeat_interleave(2, dim=-1)
        rot, k_none = INTERLEAVED_ROPE(q, None, cos, sin)
        assert k_none is None
        back, _ = INVERSE_ROPE(rot, None, cos, sin)
        torch.testing.assert_close(back, q, atol=1e-6, rtol=1e-6)

        cos_p, sin_p = cos[..., :8], sin[..., :8]
        rot_p, _ = INTERLEAVED_ROPE(q, None, cos_p, sin_p)
        assert torch.equal(rot_p[..., 8:], q[..., 8:])
        back_p, _ = INVERSE_ROPE(rot_p, None, cos_p, sin_p)
        torch.testing.assert_close(back_p, q, atol=1e-6, rtol=1e-6)

    def test_partial_and_fope_and_legacy_getter(self) -> None:
        # 验证 PartialSplitHalfRoPEOp 透传非旋转维、FoPE 分离头 repeat_kv 逻辑及 get_apply_rotary_emb 全部旧分支
        from xtuner.v1.ops.rotary_emb import get_apply_rotary_emb

        q = torch.randn(1, 4, 6, 16)
        k = torch.randn(1, 2, 6, 16)
        cos_full = torch.randn(1, 6, 16).cos()
        sin_full = torch.randn(1, 6, 16).sin()
        cos_p, sin_p = cos_full[..., :8], sin_full[..., :8]

        qp, kp = PARTIAL_SPLIT_HALF_ROPE(q, k, cos_p, sin_p)
        assert qp is not None and kp is not None
        assert torch.equal(qp[..., 8:], q[..., 8:]) and torch.equal(kp[..., 8:], k[..., 8:])

        # FoPE sep head: cos 形状对应 KV head 数 (Hkv=2, D=16)，q 为 4 头，自动 repeat_kv 到 4 头
        # 直接构造 [1, 6, 32] 随机 cos/sin 验证 FoPE 与旧函数逐位一致
        c_kv, s_kv = torch.randn(1, 2, 6, 16).cos(), torch.randn(1, 2, 6, 16).sin()
        qf, kf = FOPE_SEP_HEAD_ROPE(q, k, c_kv, s_kv)
        assert kf is not None
        q_legacy, k_legacy = get_apply_rotary_emb(fope_sep_head=True, enable_partial_rotary=False)(q, k, c_kv, s_kv)
        assert torch.equal(qf, q_legacy) and torch.equal(kf, k_legacy)
        qp_l, kp_l = get_apply_rotary_emb(fope_sep_head=False, enable_partial_rotary=True)(q, k, cos_p, sin_p)
        assert torch.equal(qp_l, qp) and torch.equal(kp_l, kp)

    def test_resolve_rope_npu_guard_and_oracle_switch(self) -> None:
        # 验证 resolve_rope_op 显式样式解析、NPU 不支持 partial 的报错以及对象直传自决 Oracle
        for style in ("split_half", "partial_split_half", "interleaved", "inverse", "fope_sep_head"):
            op = resolve_rope_op(style, device="cpu")  # type: ignore[arg-type]
            assert op.name == style
        with pytest.raises(AssertionError, match="Partial rotary"):
            resolve_rope_op("partial_split_half", device="npu")
        with patch.dict("os.environ", {"XTUNER_HF_IMPL": "true"}):
            assert resolve_rope_op(INTERLEAVED_ROPE, device="cpu") is INTERLEAVED_ROPE

    def test_ssmax_query_scale_matches_doc_local_formula(self) -> None:
        # 验证 SSMaxQueryScaleOp 满足 q * (s*log(local_pos+2)) 精确公式、协议实例检查与文档边界隔离
        assert isinstance(SSMAX_QUERY_SCALE, QueryScaleOp)
        q = torch.ones(1, 2, 12, 8, dtype=torch.float64, requires_grad=True)
        cu = torch.tensor([0, 4, 12], dtype=torch.long)
        out = SSMaxQueryScaleOp(scale=2.0)(q, cu)
        local_pos = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.float64)
        expected = (2.0 * torch.log(local_pos + 2.0)).view(1, 1, 12, 1).expand_as(q)
        torch.testing.assert_close(out, expected, atol=1e-6, rtol=1e-6)
        verify_packed_zero_doc_leakage(
            lambda x, c: SSMAX_QUERY_SCALE(x.unsqueeze(1), c).squeeze(1), cu_seqlens=torch.tensor([0, 1, 7, 16]), dim=8
        )

    def test_ssmax_query_scale_first_token_of_packed_docs_nonzero(self) -> None:
        # 验证打包文档每个首 token 乘 log(2)*scale 且严格非零
        q = torch.ones(1, 2, 8, 4, dtype=torch.float64)
        cu = torch.tensor([0, 3, 8], dtype=torch.long)
        out = SSMaxQueryScaleOp(scale=1.5)(q, cu)
        first_tokens = out[:, :, [0, 3], :]
        assert torch.all(first_tokens != 0)
        expected = torch.full_like(first_tokens, 1.5 * math.log(2.0))
        torch.testing.assert_close(first_tokens, expected, atol=1e-6, rtol=1e-6)


def _rope_packed(op, interleaved: bool):
    def packed(x: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
        pos = torch.arange(x.size(1), device=x.device, dtype=torch.float32).unsqueeze(-1)
        freq = torch.linspace(0.2, 0.8, 4, device=x.device).unsqueeze(0)
        ang = pos * freq
        if interleaved:
            c = ang.cos().repeat_interleave(2, dim=-1).unsqueeze(0)
            sn = ang.sin().repeat_interleave(2, dim=-1).unsqueeze(0)
        else:
            c = torch.cat([ang.cos(), ang.cos()], dim=-1).unsqueeze(0)
            sn = torch.cat([ang.sin(), ang.sin()], dim=-1).unsqueeze(0)
        return op(x.unsqueeze(1), None, c, sn)[0].squeeze(1)

    return packed


def _first_token_edge(factory, device: str):
    ins = factory(torch.float32, device)
    return tuple(t[:, :, :1] if t.ndim == 4 else t[:, :1] for t in ins)


class TestSplitHalfRoPEConformance(OpConformanceSuite):
    """CPU 上 SplitHalfRoPEOp 对 HF Llama apply_rotary_pos_emb 的全套一致性门禁。"""

    SPEC = OpConformanceSpec(
        name="split_half_rope_cpu",
        op=SPLIT_HALF_ROPE,
        make_inputs=_make_rope_inputs,
        call_op=_rope_call,
        hf_submodule_gold_fn=_hf_rope_q_gold,
        hf_atol=0.0,
        oracle_atol=1e-3,
        oracle_rtol=1e-3,
        packed_op_fn=_rope_packed(SPLIT_HALF_ROPE, False),
        packed_dim=8,
        make_edge_inputs=lambda dev: [("single_token", _first_token_edge(_make_rope_inputs, dev))],
        resolve_with_env_fn=lambda: resolve_rope_op("split_half", device="cpu"),
    )


class TestInterleavedRoPEConformance(OpConformanceSuite):
    """CPU 上 InterleavedComplexRoPEOp 对 FP64 复数旋转 Gold 的一致性门禁。"""

    SPEC = OpConformanceSpec(
        name="interleaved_rope_cpu",
        op=INTERLEAVED_ROPE,
        make_inputs=_make_interleaved_inputs,
        call_op=_rope_call,
        fp64_math_gold_fn=_complex_interleaved_gold,
        fp64_rel_l2_tol=2e-2,
        oracle_atol=1e-3,
        oracle_rtol=1e-3,
        packed_op_fn=_rope_packed(INTERLEAVED_ROPE, True),
        packed_dim=8,
        make_edge_inputs=lambda dev: [("single_token", _first_token_edge(_make_interleaved_inputs, dev))],
        resolve_with_env_fn=lambda: resolve_rope_op("interleaved", device="cpu"),
    )


def _make_partial_rope_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(23)
    q = torch.randn(1, 4, 12, 16, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, 4, 12, 16, device=device, dtype=dtype, requires_grad=True)
    pos = torch.arange(12, device=device, dtype=torch.float32).unsqueeze(-1)
    inv_freq = torch.linspace(0.5, 2.0, 4, device=device).unsqueeze(0)
    ang = pos * inv_freq
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1).unsqueeze(0).to(dtype)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1).unsqueeze(0).to(dtype)
    return q, k, cos, sin


def _partial_split_half_gold(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot_dim = cos.shape[-1]
    c, s = cos.unsqueeze(1), sin.unsqueeze(1)

    def _rot(t: torch.Tensor) -> torch.Tensor:
        tr, tp = t[..., :rot_dim], t[..., rot_dim:]
        half = rot_dim // 2
        rot_h = torch.cat((-tr[..., half:], tr[..., :half]), dim=-1)
        return torch.cat((tr * c + rot_h * s, tp), dim=-1)

    return _rot(q) + _rot(k)


class TestPartialSplitHalfRoPEConformance(OpConformanceSuite):
    """CPU 上 PartialSplitHalfRoPEOp 对 FP64 部分旋转公式的一致性门禁。"""

    SPEC = OpConformanceSpec(
        name="partial_split_half_rope_cpu",
        op=PARTIAL_SPLIT_HALF_ROPE,
        make_inputs=_make_partial_rope_inputs,
        call_op=_rope_call,
        fp64_math_gold_fn=_partial_split_half_gold,
        fp64_rel_l2_tol=2e-2,
        oracle_atol=1e-3,
        oracle_rtol=1e-3,
        packed_op_fn=_rope_packed(PARTIAL_SPLIT_HALF_ROPE, False),
        packed_dim=8,
        make_edge_inputs=lambda dev: [("single_token", _first_token_edge(_make_partial_rope_inputs, dev))],
        resolve_with_env_fn=lambda: resolve_rope_op("partial_split_half", device="cpu"),
    )


def _make_fope_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(24)
    q = torch.randn(1, 4, 12, 16, device=device, dtype=dtype, requires_grad=True)
    k = torch.randn(1, 2, 12, 16, device=device, dtype=dtype, requires_grad=True)
    pos = torch.arange(12, device=device, dtype=torch.float32).view(1, 1, 12, 1)
    freq = torch.linspace(0.4, 1.8, 8, device=device).view(1, 1, 1, 8)
    head_shift = torch.tensor([0.0, 0.25], device=device).view(1, 2, 1, 1)
    ang = pos * freq + head_shift
    cos = torch.cat([ang.cos(), ang.cos()], dim=-1).to(dtype)
    sin = torch.cat([ang.sin(), ang.sin()], dim=-1).to(dtype)
    return q, k, cos, sin


def _fope_call(op, ins):
    q_out, k_out = op(ins[0], ins[1], ins[2], ins[3])
    assert k_out is not None
    # 汇总 Q 与 repeat 后的 K 输出，保证 Q/K 两路梯度均受检查
    return q_out + k_out.repeat_interleave(q_out.size(1) // k_out.size(1), dim=1)


def _fope_fp64_gold(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    n_rep = q.size(1) // k.size(1)
    cos_q = cos.repeat_interleave(n_rep, dim=1)
    sin_q = sin.repeat_interleave(n_rep, dim=1)
    half = q.shape[-1] // 2
    q_rot = q * cos_q + torch.cat((-q[..., half:], q[..., :half]), dim=-1) * sin_q
    k_rot = k * cos + torch.cat((-k[..., half:], k[..., :half]), dim=-1) * sin
    return q_rot + k_rot.repeat_interleave(n_rep, dim=1)


class TestFoPESepHeadRoPEConformance(OpConformanceSuite):
    """CPU 上 FoPESepHeadRoPEOp 对 FP64 分离头旋转公式的一致性门禁。"""

    SPEC = OpConformanceSpec(
        name="fope_sep_head_rope_cpu",
        op=FOPE_SEP_HEAD_ROPE,
        make_inputs=_make_fope_inputs,
        call_op=_fope_call,
        fp64_math_gold_fn=_fope_fp64_gold,
        fp64_rel_l2_tol=2e-2,
        oracle_atol=1e-3,
        oracle_rtol=1e-3,
        make_edge_inputs=lambda dev: [("single_token", _first_token_edge(_make_fope_inputs, dev))],
        resolve_with_env_fn=lambda: resolve_rope_op("fope_sep_head", device="cpu"),
    )


class TestInverseRoPEConformance(OpConformanceSuite):
    """CPU 上 InverseRoPEOp 对 FP64 逆复数旋转 Gold 的一致性门禁。"""

    SPEC = OpConformanceSpec(
        name="inverse_rope_cpu",
        op=INVERSE_ROPE,
        make_inputs=_make_interleaved_inputs,
        call_op=_rope_call,
        fp64_math_gold_fn=lambda q, k, cos, sin: _complex_interleaved_gold(q, k, cos, sin, sign=-1.0),
        fp64_rel_l2_tol=2e-2,
        oracle_atol=1e-3,
        oracle_rtol=1e-3,
        packed_op_fn=_rope_packed(INVERSE_ROPE, True),
        packed_dim=8,
        make_edge_inputs=lambda dev: [("single_token", _first_token_edge(_make_interleaved_inputs, dev))],
        resolve_with_env_fn=lambda: resolve_rope_op("inverse", device="cpu"),
    )


def _make_ssmax_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(25)
    q = torch.randn(1, 2, 12, 8, device=device, dtype=dtype, requires_grad=True)
    cu = torch.tensor([0, 4, 12], device=device, dtype=torch.long)
    return q, cu


def _ssmax_fp64_gold(q: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
    seq_len = q.size(2)
    pos = torch.arange(seq_len, device=q.device, dtype=torch.long)
    doc = torch.searchsorted(cu, pos, right=True) - 1
    local_pos = (pos - cu[doc]).to(torch.float64)
    factor = torch.log(local_pos + 2.0).view(1, 1, seq_len, 1)
    return q * factor


class TestSSMaxQueryScaleConformance(OpConformanceSuite):
    """CPU 上 SSMaxQueryScaleOp 对 FP64 文档内位置对数缩放 Gold 的一致性门禁。"""

    SPEC = OpConformanceSpec(
        name="ssmax_query_scale_cpu",
        op=SSMAX_QUERY_SCALE,
        make_inputs=_make_ssmax_inputs,
        call_op=lambda op, ins: op(ins[0], ins[1]),
        fp64_math_gold_fn=_ssmax_fp64_gold,
        fp64_rel_l2_tol=2e-2,
        oracle_atol=1e-3,
        oracle_rtol=1e-3,
        packed_op_fn=lambda x, cu: SSMAX_QUERY_SCALE(x.unsqueeze(1), cu).squeeze(1),
        packed_dim=8,
        make_edge_inputs=lambda dev: [
            (
                "single_token",
                (
                    torch.randn(1, 2, 1, 8, device=dev, dtype=torch.float32, requires_grad=True),
                    torch.tensor([0, 1], device=dev, dtype=torch.long),
                ),
            ),
            (
                "ragged_docs",
                (
                    torch.randn(1, 2, 7, 8, device=dev, dtype=torch.float32, requires_grad=True),
                    torch.tensor([0, 1, 3, 7], device=dev, dtype=torch.long),
                ),
            ),
        ],
    )
