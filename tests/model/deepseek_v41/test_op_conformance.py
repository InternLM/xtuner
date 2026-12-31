"""L2 模型私有算子（DeepSeek-V4.1 ``ops/`` CacheQuantOp）``OpConformanceSuite`` 外部 Gold
锚定与 Gate 1~7 Good Tests。

- TestDeepSeekV41CacheQuantContract
  - test_cache_quant_is_op_backend_and_supports_all_formats  验证 CacheQuantOp 继承 OpBackend 且 fp8/mxfp4/nvfp4 与非法入参契约完整
- TestDeepSeekV41CacheQuantConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CPU 上验证 DeepSeek-V4.1 KV 缓存量化相对独立 FP64 参考锚点及 Gate 1~7 契约）
- TestDeepSeekV41TritonCacheQuantConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CUDA 上验证 TritonCacheQuantOp 0-bit 对齐 Torch oracle 与 FP64 Gold 及 Gate 1~7）
- TestDeepSeekV41CSA2IndexerScoreContract
  - test_sparse_indexer_static_resolution_and_stage3_fail_fast  验证 sparse_indexer 静态解析、HF oracle 实时切换与 Stage 3 预留名 fail-fast
  - test_can_score_gating_matrix_and_torch_score_bitwise  验证 can_score 门控矩阵（含 no_grad 下 requires_grad 放行）与 Torch 打分逐位一致
- TestDeepSeekV41TorchCSA2IndexerScoreConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CPU 上验证 TorchCSA2IndexerScoreOp 相对 FP64 Gold 有限投影打分与 Gate 1~7）
- TestDeepSeekV41TritonCSA2IndexerScoreConformance
  - 继承 OpConformanceSuite 全部 9 个测试（CUDA 上验证 TritonCSA2IndexerScoreOp 默认容差对齐 FP64 Gold/Torch oracle 与 Gate 1~7）
"""

from __future__ import annotations

import math
import os
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils.checkpoint import checkpoint

from xtuner._testing.op_conformance import OpConformanceSpec, OpConformanceSuite
from xtuner.v1.model.deepseek_v41.csa2.indexer import indexer_scores
from xtuner.v1.model.deepseek_v41.ops import (
    KV_CACHE_QUANT,
    TORCH_CSA2_INDEXER_SCORE,
    TRITON_CACHE_QUANT,
    TRITON_CSA2_INDEXER_SCORE,
    CacheQuantOp,
    CSA2IndexerScoreOp,
    resolve_cache_quant_op,
    resolve_csa2_indexer_score_op,
)
from xtuner.v1.ops.base import OpBackend


def _make_kv_quant_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
    torch.manual_seed(17)
    values = (torch.randn(2, 64, device=device, dtype=torch.float32) * torch.logspace(-3, 2, 64, device=device)).to(
        dtype
    )
    return (values.requires_grad_(True),)


def _kv_quant_call(op: CacheQuantOp, ins: tuple[torch.Tensor, ...]) -> torch.Tensor:
    return op(ins[0], format="mxfp4", block_size=32)


def _kv_quant_fp64_gold(values: torch.Tensor) -> torch.Tensor:
    """Independent FP64 FP4-E2M1 block rounder with straight-through
    gradient."""
    fp4_levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    magnitude = values.detach().to(device="cpu", dtype=torch.float64)
    channels = magnitude.shape[-1]
    rows = magnitude.reshape(-1, channels)
    rounded = torch.empty_like(rows)
    for row_idx in range(rows.shape[0]):
        for block_start in range(0, channels, 32):
            block = rows[row_idx, block_start : min(block_start + 32, channels)]
            amax = float(block.abs().max().item())
            _, exponent = math.frexp(max(amax, 6 * 2.0**-126) / 6.0)
            below = math.ldexp(1.0, exponent - 1)
            scale = below if max(amax, 6 * 2.0**-126) / 6.0 == below else math.ldexp(1.0, exponent)
            for offset, raw in enumerate(block.tolist()):
                normalized = min(max(raw / scale, -6.0), 6.0)
                distances = [abs(abs(normalized) - level) for level in fp4_levels]
                closest = min(distances)
                candidates = [i for i, d in enumerate(distances) if d == closest]
                if len(candidates) > 1:
                    candidates = [i for i in candidates if i % 2 == 0]
                rounded[row_idx, block_start + offset] = math.copysign(fp4_levels[candidates[0]], normalized) * scale
    quantized = rounded.reshape(values.shape).to(device=values.device)
    return values + (quantized - values.detach())


def _kv_quant_edge_inputs(device: str) -> list[tuple[str, tuple[torch.Tensor, ...]]]:
    cases: list[tuple[str, tuple[torch.Tensor, ...]]] = []
    for label, shape in (("partial_8", (1, 8)), ("exact_32", (1, 32)), ("two_blocks", (2, 70))):
        values = torch.randn(*shape, device=device, dtype=torch.float32, requires_grad=True)
        cases.append((label, (values,)))
    return cases


class TestDeepSeekV41CacheQuantContract:
    """验证 CacheQuantOp 遵守 L2 OpBackend 协议、三种缓存量化格式直通梯度及非法入参快速失败。"""

    def test_cache_quant_is_op_backend_and_supports_all_formats(self) -> None:
        # CacheQuantOp 继承 OpBackend，fp8/mxfp4/nvfp4 前向有限且反向直通输入梯度，非法参数抛 ValueError
        # 示例:
        #   values = [2, 32] fp32 -> fp8(block=32) / mxfp4(block=32) / nvfp4(block=16) 均有限且 grad == grad_out
        #   format="int4" 或 block_size=0 -> 立即抛 ValueError
        assert isinstance(KV_CACHE_QUANT, OpBackend)
        assert isinstance(KV_CACHE_QUANT, CacheQuantOp)
        assert KV_CACHE_QUANT.oracle_op() is KV_CACHE_QUANT
        assert KV_CACHE_QUANT.is_available("cpu") is True

        for fmt, block_size in (("fp8", 32), ("mxfp4", 32), ("nvfp4", 16)):
            x = torch.randn(2, 32, dtype=torch.float32, requires_grad=True)
            y = KV_CACHE_QUANT(x, format=fmt, block_size=block_size)  # type: ignore[arg-type]
            assert y.shape == x.shape and torch.isfinite(y).all()
            grad_out = torch.randn_like(y)
            y.backward(grad_out)
            assert x.grad is not None and torch.equal(x.grad, grad_out)

        with pytest.raises(ValueError, match="block_size"):
            KV_CACHE_QUANT(torch.randn(1, 16), format="fp8", block_size=0)
        with pytest.raises(ValueError, match="fp8/mxfp4/nvfp4"):
            KV_CACHE_QUANT(torch.randn(1, 16), format="int4", block_size=16)  # type: ignore[arg-type]


class TestDeepSeekV41CacheQuantConformance(OpConformanceSuite):
    """CPU 上验证 DeepSeek-V4.1 KV/索引缓存量化（CacheQuantOp）的 FP64 参考锚点与 Gate 1~7
    契约。"""

    SPEC = OpConformanceSpec(
        name="deepseek_v41_kv_cache_quant_cpu",
        op=KV_CACHE_QUANT,
        make_inputs=_make_kv_quant_inputs,
        call_op=_kv_quant_call,
        fp64_math_gold_fn=_kv_quant_fp64_gold,
        fp64_rel_l2_tol=1e-6,
        dtypes=(torch.float32,),
        oracle_atol=0.0,
        oracle_rtol=0.0,
        make_edge_inputs=_kv_quant_edge_inputs,
    )


def _kv_quant_triton_edge_inputs(device: str) -> list[tuple[str, tuple[torch.Tensor, ...]]]:
    cases = _kv_quant_edge_inputs(device)
    empty = torch.empty(1, 0, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
    non_contig = torch.randn(32, 4, device=device, dtype=torch.bfloat16).t().requires_grad_(True)
    cases.extend([("empty_channels", (empty,)), ("non_contiguous", (non_contig,))])
    return cases


class TestDeepSeekV41TritonCacheQuantConformance(OpConformanceSuite):
    """CUDA 上验证 TritonCacheQuantOp 与纯 Torch KV_CACHE_QUANT oracle 0-bit 一致并通过
    FP64 Gold 与 Gate 1~7。"""

    SPEC = OpConformanceSpec(
        name="triton_kv_cache_quant_cuda",
        op=TRITON_CACHE_QUANT,
        device="cuda",
        make_inputs=_make_kv_quant_inputs,
        call_op=_kv_quant_call,
        fp64_math_gold_fn=_kv_quant_fp64_gold,
        dtypes=(torch.bfloat16, torch.float32),
        oracle_atol=0.0,
        oracle_rtol=0.0,
        make_edge_inputs=_kv_quant_triton_edge_inputs,
        resolve_with_env_fn=lambda: resolve_cache_quant_op("triton"),
    )


_INDEXER_SCORE_H, _INDEXER_SCORE_D, _INDEXER_CAND_BS = 16, 64, 8


def _indexer_score_mask(
    vis: torch.Tensor,
    doc_valid: torch.Tensor,
    cand: torch.Tensor,
    n_k: int,
    candidate_block_size: int = _INDEXER_CAND_BS,
) -> torch.Tensor:
    offs_k = torch.arange(n_k, device=vis.device)
    allowed = offs_k.unsqueeze(0) < vis.reshape(-1).unsqueeze(1)
    if doc_valid is not None:
        allowed = allowed & doc_valid.reshape(1, n_k).to(torch.bool)
    if cand is not None:
        cb = offs_k // candidate_block_size
        num_blocks = cand.shape[1]
        if num_blocks > 0:
            safe_cb = cb.clamp(max=num_blocks - 1)
            cand_mask = torch.where(cb.unsqueeze(0) < num_blocks, cand[:, safe_cb].to(torch.bool), False)
        else:
            cand_mask = torch.zeros_like(allowed)
        allowed = allowed & cand_mask
    return allowed


def _make_indexer_score_inputs(dtype: torch.dtype, device: str) -> tuple[torch.Tensor, ...]:
    gen = torch.Generator(device="cpu").manual_seed(31)
    q_len, k_len = 8, 192
    scale = (_INDEXER_SCORE_H * _INDEXER_SCORE_D) ** -0.5
    q = torch.randn((1, q_len, _INDEXER_SCORE_H, _INDEXER_SCORE_D), generator=gen).to(dtype=dtype)
    k = torch.randn((1, k_len, _INDEXER_SCORE_D), generator=gen).to(dtype=dtype)
    w = (torch.randn((1, q_len, _INDEXER_SCORE_H), generator=gen) * scale).to(dtype)
    vis = torch.tensor([0, 1, 37, 128, 192, 192, 64, 100], dtype=torch.int32)
    doc_valid = torch.ones(1, k_len, dtype=torch.bool)
    doc_valid[0, 32:40] = False
    cand = torch.rand((q_len, math.ceil(k_len / _INDEXER_CAND_BS)), generator=gen) > 0.4
    cand[3].zero_()
    return (
        q.to(device),
        k.to(device),
        w.to(device),
        vis.to(device),
        doc_valid.to(device),
        cand.to(device),
    )


def _indexer_score_call(op: CSA2IndexerScoreOp, ins: tuple[torch.Tensor, ...]) -> torch.Tensor:
    q, k, w, vis, doc_valid, cand = ins
    scores = op(
        q,
        k,
        w,
        visible_rel=vis,
        doc_valid=doc_valid,
        candidates=cand,
        candidate_block_size=_INDEXER_CAND_BS,
        match_fused_indexer=False,
    )
    expected_allowed = _indexer_score_mask(vis, doc_valid, cand, k.shape[1])
    # OpConformanceSuite 硬断言输出全部有限：先逐位核对 -inf 掩码精确无误，再把 -inf 投影为 0.0。
    assert torch.equal(torch.isneginf(scores), ~expected_allowed.unsqueeze(0))
    return torch.where(torch.isneginf(scores), torch.zeros_like(scores), scores)


def _indexer_score_fp64_gold(
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    vis: torch.Tensor,
    doc_valid: torch.Tensor,
    cand: torch.Tensor,
) -> torch.Tensor:
    allowed = _indexer_score_mask(vis, doc_valid, cand, k.shape[1])
    raw = (torch.einsum("bshd,btd->bsht", q.double(), k.double()).relu() * w.double().unsqueeze(-1)).sum(dim=2)
    return torch.where(allowed.unsqueeze(0), raw, torch.zeros_like(raw))


def _indexer_score_edge_inputs(device: str) -> list[tuple[str, tuple[torch.Tensor, ...]]]:
    scale = (_INDEXER_SCORE_H * _INDEXER_SCORE_D) ** -0.5
    q = torch.randn(1, 4, _INDEXER_SCORE_H, _INDEXER_SCORE_D, device=device).to(torch.bfloat16)
    k = torch.randn(1, 64, _INDEXER_SCORE_D, device=device).to(torch.bfloat16)
    w = (torch.randn(1, 4, _INDEXER_SCORE_H, device=device) * scale).to(torch.bfloat16)
    vis = torch.tensor([64, 17, 0, 5], dtype=torch.int32, device=device)
    dv = torch.ones(1, 64, dtype=torch.bool, device=device)
    empty_cand = torch.zeros(4, 0, dtype=torch.bool, device=device)
    narrow_cand = torch.ones(4, 1, dtype=torch.bool, device=device)
    q_empty = torch.empty(1, 0, _INDEXER_SCORE_H, _INDEXER_SCORE_D, device=device, dtype=torch.bfloat16)
    w_empty = torch.empty(1, 0, _INDEXER_SCORE_H, device=device, dtype=torch.bfloat16)
    k_empty = torch.empty(1, 0, _INDEXER_SCORE_D, device=device, dtype=torch.bfloat16)
    return [
        ("empty_q", (q_empty, k, w_empty, torch.empty(0, dtype=torch.int32, device=device), dv, empty_cand[:0])),
        (
            "empty_k",
            (
                q,
                k_empty,
                w,
                torch.zeros(4, dtype=torch.int32, device=device),
                torch.empty(1, 0, dtype=torch.bool, device=device),
                empty_cand,
            ),
        ),
        ("zero_candidate_blocks_all_masked", (q, k, w, vis, dv, empty_cand)),
        ("narrow_candidate_blocks", (q, k, w, vis, dv, narrow_cand)),
    ]


def _indexer_score_ac_check(spec: OpConformanceSpec) -> None:
    ins = spec.make_inputs(spec.dtypes[0], spec.device)
    eager = spec.call_op(spec.op, ins)
    replayed = checkpoint(lambda *xs: spec.call_op(spec.op, xs), *ins, use_reentrant=False)
    assert torch.equal(eager, replayed), f"{spec.name}: indexer score AC replay drifted from eager"


class TestDeepSeekV41CSA2IndexerScoreContract:
    """验证 CSA2IndexerScoreOp 静态解析、can_score 门控矩阵与 Torch oracle 打分逐位对齐
    indexer_scores。"""

    def test_sparse_indexer_static_resolution_and_stage3_fail_fast(self) -> None:
        # 验证 sparse_indexer 各静态分支返回对应单例、Stage 3 预留名抛 NotImplementedError、HF oracle 实时回切 Torch
        assert isinstance(TORCH_CSA2_INDEXER_SCORE, OpBackend) and isinstance(
            TORCH_CSA2_INDEXER_SCORE, CSA2IndexerScoreOp
        )
        assert TORCH_CSA2_INDEXER_SCORE.oracle_op() is TORCH_CSA2_INDEXER_SCORE
        assert TRITON_CSA2_INDEXER_SCORE.oracle_op() is TORCH_CSA2_INDEXER_SCORE
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "false"}):
            assert resolve_csa2_indexer_score_op("torch", device="cpu") is TORCH_CSA2_INDEXER_SCORE
            assert resolve_csa2_indexer_score_op("auto", device="cpu") is TORCH_CSA2_INDEXER_SCORE
            assert resolve_csa2_indexer_score_op("triton", device="cuda") is TRITON_CSA2_INDEXER_SCORE
            assert resolve_csa2_indexer_score_op("auto", device="cuda") is TRITON_CSA2_INDEXER_SCORE
            assert resolve_csa2_indexer_score_op(TORCH_CSA2_INDEXER_SCORE, device="cpu") is TORCH_CSA2_INDEXER_SCORE
            for reserved in ("tilelang", "deep_gemm_fp8", "cute_dsl", "tilelang_deepselect"):
                with pytest.raises(NotImplementedError, match="Stage 3"):
                    resolve_csa2_indexer_score_op(reserved, device="cuda")  # type: ignore[arg-type]
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            assert resolve_csa2_indexer_score_op("triton", device="cuda") is TORCH_CSA2_INDEXER_SCORE
            assert resolve_csa2_indexer_score_op("auto", device="cuda") is TORCH_CSA2_INDEXER_SCORE
            assert resolve_csa2_indexer_score_op(TRITON_CSA2_INDEXER_SCORE, device="cuda") is TORCH_CSA2_INDEXER_SCORE

    def test_can_score_gating_matrix_and_torch_score_bitwise(self) -> None:
        # 验证 can_score 对几何/dtype/设备/grad/match_fused_indexer/HF oracle 的门控，及 Torch 打分与 indexer_scores 0-bit 一致
        TRITON_CSA2_INDEXER_SCORE.require_available("cuda")
        with FakeTensorMode():
            for heads in (16, 32, 64):
                for head_dim in (64, 128):
                    q = torch.empty((1, 4, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                    k = torch.empty((1, 16, head_dim), dtype=torch.bfloat16, device="cuda")
                    w = torch.empty((1, 4, heads), dtype=torch.bfloat16, device="cuda")
                    assert TRITON_CSA2_INDEXER_SCORE.can_score(q, k, w) is True
                    assert TRITON_CSA2_INDEXER_SCORE.can_score(q, k, w, match_fused_indexer=True) is False
            q = torch.empty((1, 4, 32, 128), dtype=torch.bfloat16, device="cuda")
            k = torch.empty((1, 16, 128), dtype=torch.bfloat16, device="cuda")
            w = torch.empty((1, 4, 32), dtype=torch.bfloat16, device="cuda")
            assert TRITON_CSA2_INDEXER_SCORE.can_score(q.float(), k.float(), w.float()) is False
            k_req = k.clone().requires_grad_(True)
            assert TRITON_CSA2_INDEXER_SCORE.can_score(q, k_req, w) is False
            with torch.no_grad():
                assert TRITON_CSA2_INDEXER_SCORE.can_score(q, k_req, w) is True
            q_cpu = torch.empty((1, 4, 32, 128), dtype=torch.bfloat16, device="cpu")
            k_cpu = torch.empty((1, 16, 128), dtype=torch.bfloat16, device="cpu")
            w_cpu = torch.empty((1, 4, 32), dtype=torch.bfloat16, device="cpu")
            assert TRITON_CSA2_INDEXER_SCORE.can_score(q_cpu, k_cpu, w_cpu) is False
            assert (
                TRITON_CSA2_INDEXER_SCORE.can_score(
                    torch.empty((1, 4, 8, 128), dtype=torch.bfloat16, device="cuda"),
                    torch.empty((1, 16, 128), dtype=torch.bfloat16, device="cuda"),
                    torch.empty((1, 4, 8), dtype=torch.bfloat16, device="cuda"),
                )
                is False
            )
            assert (
                TRITON_CSA2_INDEXER_SCORE.can_score(q, k, torch.empty((1, 5, 32), dtype=torch.bfloat16, device="cuda"))
                is False
            )
            with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
                assert TRITON_CSA2_INDEXER_SCORE.can_score(q, k, w) is False

        assert TORCH_CSA2_INDEXER_SCORE.preferred_query_tile(2_000_000) == 128
        assert TORCH_CSA2_INDEXER_SCORE.preferred_query_tile(1024) == 1024
        assert TRITON_CSA2_INDEXER_SCORE.preferred_query_tile(1_000_000) == 256
        assert TRITON_CSA2_INDEXER_SCORE.preferred_query_tile(65536) == 512
        assert TRITON_CSA2_INDEXER_SCORE.preferred_query_tile(16384) == 1024

        torch.manual_seed(5)
        n_q, n_k = 6, 40
        q_t = torch.randn(1, n_q, 16, 64, dtype=torch.bfloat16)
        k_t = torch.randn(1, n_k, 64, dtype=torch.bfloat16)
        w_t = (torch.randn(1, n_q, 16) / 32).to(torch.bfloat16)
        vis_t = torch.tensor([40, 0, 17, 33, 40, 9], dtype=torch.int32)
        dv_t = torch.rand(1, n_k) > 0.2
        for bs in (3, 8):
            cand_t = torch.rand(n_q, math.ceil(n_k / bs)) > 0.5
            cand_t[1].zero_()
            got = TORCH_CSA2_INDEXER_SCORE(
                q_t, k_t, w_t, visible_rel=vis_t, doc_valid=dv_t, candidates=cand_t, candidate_block_size=bs
            )
            allowed = _indexer_score_mask(vis_t, dv_t, cand_t, n_k, candidate_block_size=bs)
            ref = indexer_scores(q_t, k_t, w_t, allowed)
            assert torch.equal(got, ref)


class TestDeepSeekV41TorchCSA2IndexerScoreConformance(OpConformanceSuite):
    """CPU 上验证 TorchCSA2IndexerScoreOp 相对独立 FP64 Gold 的有限投影打分与 Gate 1~7 契约。"""

    SPEC = OpConformanceSpec(
        name="torch_csa2_indexer_score_cpu",
        op=TORCH_CSA2_INDEXER_SCORE,
        device="cpu",
        make_inputs=_make_indexer_score_inputs,
        call_op=_indexer_score_call,
        fp64_math_gold_fn=_indexer_score_fp64_gold,
        dtypes=(torch.bfloat16,),
        make_edge_inputs=_indexer_score_edge_inputs,
        ac_check_fn=_indexer_score_ac_check,
        resolve_with_env_fn=lambda: resolve_csa2_indexer_score_op("torch"),
    )


class TestDeepSeekV41TritonCSA2IndexerScoreConformance(OpConformanceSuite):
    """CUDA 上验证 TritonCSA2IndexerScoreOp 在默认锁定容差下对齐 FP64 Gold / Torch oracle 与
    Gate 1~7。"""

    SPEC = OpConformanceSpec(
        name="triton_csa2_indexer_score_gpu",
        op=TRITON_CSA2_INDEXER_SCORE,
        device="cuda",
        make_inputs=_make_indexer_score_inputs,
        call_op=_indexer_score_call,
        fp64_math_gold_fn=_indexer_score_fp64_gold,
        dtypes=(torch.bfloat16,),
        make_edge_inputs=_indexer_score_edge_inputs,
        ac_check_fn=_indexer_score_ac_check,
        resolve_with_env_fn=lambda: resolve_csa2_indexer_score_op("triton"),
    )
