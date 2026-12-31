# Copyright (c) OpenMMLab. All rights reserved.
"""Tests for the fused Triton CSA² indexer ``bf16_mqa_logits`` kernel and L2
dispatch.

- TestCSA2IndexerTritonKernel
  - test_leaf_validation_and_empty_slices  验证私有叶子入参校验与空 Q/K 早退（无需 GPU）
  - test_kernel_interpret_masks_guards_and_top512_witness  TRITON_INTERPRET=1 下核掩码/早退/OOB 防护与 Top-512 平票见证精确对齐
  - test_cpu_auto_dispatch_and_live_fallback  验证 CPU 上 auto 静态解析到 Triton 门面但运行时回落 Torch oracle 及 HF oracle 实时回退
  - test_indexer_interpret_doc_spans_reentrant_and_fallback  解释器下 CSA2Indexer 多文档 doc_spans 零 tolist、重入 AC requires_grad keys 与回退行为
  - test_cuda_kernel_witness_and_live_oracle  真实 CUDA 上 PTX 核见证/掩码对齐与 XTUNER_HF_IMPL=true 实时回退
  - test_cuda_csa2_indexer_sparse_indexer_triton_matches_torch  真实 CUDA 上 CSA2Indexer 经 sparse_indexer="triton" 与 "torch" 选择结果逐位一致
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.model.deepseek_v41.csa2.config import CSA2Config
from xtuner.v1.model.deepseek_v41.csa2.indexer import CSA2Indexer, indexer_scores
from xtuner.v1.model.deepseek_v41.csa2.rope import rope_angles
from xtuner.v1.model.deepseek_v41.csa2.sequence import CSA2Carry, CSA2StaticMeta
from xtuner.v1.model.deepseek_v41.ops import (
    TORCH_CSA2_INDEXER_SCORE,
    TRITON_CSA2_INDEXER_SCORE,
    TritonCSA2IndexerScoreOp,
    quantize_cache,
)
from xtuner.v1.ops.base import OpBackendConfig


_BF16_INTERPRET_PRELUDE = r"""
import numpy as np
import torch
import triton.language as tl
import triton.runtime.interpreter as interp

# Triton 3.5.x 的 CPU 解释器存在两处 BF16 缺陷：create_dot 未解码 uint16 BF16 输入，
# cast_impl 以 RTZ 截断 FP32->BF16。仅在隔离测试子进程内补丁解释器，生产 BF16 Tensor Core 核完全不动。
_orig_create_dot = interp.InterpreterBuilder.create_dot
_orig_cast_impl = interp.InterpreterBuilder.cast_impl


def _bf16_safe_create_dot(self, a, b, d, input_precision, max_num_imprecise_acc):
    if a.dtype.scalar == tl.bfloat16 or b.dtype.scalar == tl.bfloat16:
        a_f32 = (
            interp._convert_float(a.data, a.dtype, tl.float32, None).view(np.float32)
            if a.dtype.scalar == tl.bfloat16
            else a.data
        )
        b_f32 = (
            interp._convert_float(b.data, b.dtype, tl.float32, None).view(np.float32)
            if b.dtype.scalar == tl.bfloat16
            else b.data
        )
        return interp.TensorHandle(np.matmul(a_f32, b_f32, dtype=d.data.dtype) + d.data, d.dtype.scalar)
    return _orig_create_dot(self, a, b, d, input_precision, max_num_imprecise_acc)


def _rtne_bf16_cast_impl(self, src, dst_type):
    if src.dtype.scalar == tl.float32 and dst_type.scalar == tl.bfloat16:
        arr = np.ascontiguousarray(src.data, dtype=np.float32)
        bf16_u16 = torch.from_numpy(arr).to(torch.bfloat16).view(torch.uint16).numpy().copy()
        return interp.TensorHandle(bf16_u16, dst_type.scalar)
    return _orig_cast_impl(self, src, dst_type)


interp.InterpreterBuilder.create_dot = _bf16_safe_create_dot
interp.InterpreterBuilder.cast_impl = _rtne_bf16_cast_impl
"""


def _run_interpret_subprocess(script: str, marker: str) -> None:
    repo_root = Path(__file__).resolve().parents[3]
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert marker in result.stdout


def _indexer_cfg(**overrides: Any) -> CSA2Config:
    values: dict[str, Any] = dict(
        num_attention_heads=4,
        head_dim=64,
        qk_rope_head_dim=32,
        q_lora_rank=32,
        o_lora_rank=32,
        o_groups=1,
        sliding_window=8,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        compress_ratios=[0, 0, 2, 2, 1, 1],
        compress_rope_theta=160000.0,
        kv_source_layer_ids=[2, 4],
        index_source_layer_ids=[2, 4, 5],
        index_n_heads=16,
        index_head_dim=64,
        index_topk=4,
        candidate_source_layer_id=4,
        candidate_topk_blocks=2,
        candidate_block_size=4,
    )
    values.update(overrides)
    return CSA2Config(**values)


class TestCSA2IndexerTritonKernel:
    """CSA² Triton bf16_mqa_logits 核、CSA2IndexerScoreOp 门面与 sparse_indexer
    分派行为测试。"""

    def test_leaf_validation_and_empty_slices(self) -> None:
        # 验证私有叶子对非法形状/dtype/几何/掩码长度抛 ValueError，对空 Q 或空 K 直接早退返回合法空张量
        from xtuner.v1.model.deepseek_v41.ops._csa2_indexer_triton import bf16_mqa_logits

        q_empty = torch.empty((1, 0, 16, 64), dtype=torch.bfloat16)
        k = torch.empty((1, 16, 64), dtype=torch.bfloat16)
        w_empty = torch.empty((1, 0, 16), dtype=torch.bfloat16)
        out_q = bf16_mqa_logits(q_empty, k, w_empty, torch.empty((0,), dtype=torch.int32))
        assert out_q.shape == (1, 0, 16) and out_q.dtype == torch.bfloat16

        q = torch.empty((1, 3, 16, 64), dtype=torch.bfloat16)
        k_empty = torch.empty((1, 0, 64), dtype=torch.bfloat16)
        w = torch.empty((1, 3, 16), dtype=torch.bfloat16)
        out_k = bf16_mqa_logits(q, k_empty, w, torch.zeros((3,), dtype=torch.int32))
        assert out_k.shape == (1, 3, 0) and out_k.dtype == torch.bfloat16

        with pytest.raises(ValueError, match="Unsupported indexer head geometry"):
            bf16_mqa_logits(
                torch.empty((1, 2, 8, 64), dtype=torch.bfloat16),
                k,
                torch.empty((1, 2, 8), dtype=torch.bfloat16),
                torch.ones((2,), dtype=torch.int32),
            )
        with pytest.raises(ValueError, match="Mismatched indexer shapes"):
            bf16_mqa_logits(
                torch.empty((1, 2, 32, 128), dtype=torch.bfloat16),
                torch.empty((1, 4, 64), dtype=torch.bfloat16),
                torch.empty((1, 2, 32), dtype=torch.bfloat16),
                torch.ones((2,), dtype=torch.int32),
            )
        with pytest.raises(ValueError, match="Expected batch size 1"):
            bf16_mqa_logits(
                torch.empty((2, 3, 16, 64), dtype=torch.bfloat16),
                torch.empty((2, 16, 64), dtype=torch.bfloat16),
                torch.empty((2, 3, 16), dtype=torch.bfloat16),
                torch.ones((3,), dtype=torch.int32),
            )
        with pytest.raises(ValueError, match="Expected bfloat16"):
            bf16_mqa_logits(q.float(), k.float(), w.float(), torch.ones((3,), dtype=torch.int32))
        with pytest.raises(ValueError, match="visible_rel"):
            bf16_mqa_logits(q, k, w, torch.ones((2,), dtype=torch.int32))
        with pytest.raises(ValueError, match="doc_valid"):
            bf16_mqa_logits(q, k, w, torch.ones((3,), dtype=torch.int32), doc_valid=torch.ones(8, dtype=torch.bool))
        with pytest.raises(ValueError, match="candidate_block_size"):
            bf16_mqa_logits(
                q,
                k,
                w,
                torch.ones(3, dtype=torch.int32),
                candidates=torch.ones(3, 2, dtype=torch.bool),
                candidate_block_size=0,
            )
        with pytest.raises(ValueError, match="candidates"):
            bf16_mqa_logits(q, k, w, torch.ones(3, dtype=torch.int32), candidates=torch.ones(2, 2, dtype=torch.bool))

    def test_kernel_interpret_masks_guards_and_top512_witness(self) -> None:
        # 验证解释器下真实 Triton kernel 的因果/doc_valid/候选块掩码、三级早退、0/窄候选块防越界与 Top-512 切点精确对齐
        script = (
            _BF16_INTERPRET_PRELUDE
            + r"""
import math
import torch
from xtuner.v1.model.deepseek_v41.csa2.indexer import indexer_scores, select_topk
from xtuner.v1.model.deepseek_v41.ops import KV_CACHE_QUANT
from xtuner.v1.model.deepseek_v41.ops._csa2_indexer_triton import bf16_mqa_logits

torch.manual_seed(42)
for K in (1, 17, 128, 300):
    for H, D in ((16, 64), (32, 128)):
        vis_vals = [-1, 0, 1, K // 2, min(128, K), min(129, K), K, K + 5]
        Q = len(vis_vals)
        scale = (D ** -0.5) * (H ** -0.5)
        q = torch.randn(1, Q, H, D, dtype=torch.bfloat16)
        k = torch.randn(1, K, D, dtype=torch.bfloat16)
        w = (torch.randn(1, Q, H) * scale).to(torch.bfloat16)
        vis = torch.tensor(vis_vals, dtype=torch.int64)
        key_pos = torch.arange(K)
        base_allowed = key_pos.unsqueeze(0) < vis.unsqueeze(1)

        got = bf16_mqa_logits(q, k, w, vis)
        ref = indexer_scores(q, k, w, base_allowed)
        assert torch.equal(torch.isneginf(got), torch.isneginf(ref)), f"causal mask mismatch K={K}"
        fin = torch.isfinite(ref)
        if fin.any():
            torch.testing.assert_close(got[fin], ref[fin], rtol=2e-2, atol=2e-2)

        doc_valid = torch.rand(1, K) > 0.3
        if K >= 256:
            doc_valid[0, 128:256] = False
        got_dv = bf16_mqa_logits(q, k, w, vis, doc_valid=doc_valid)
        ref_dv = indexer_scores(q, k, w, base_allowed & doc_valid)
        assert torch.equal(torch.isneginf(got_dv), torch.isneginf(ref_dv)), f"doc_valid mask mismatch K={K}"
        fin_dv = torch.isfinite(ref_dv)
        if fin_dv.any():
            torch.testing.assert_close(got_dv[fin_dv], ref_dv[fin_dv], rtol=2e-2, atol=2e-2)

        for bs in (3, 8, 256):
            nblk = math.ceil(K / bs)
            cand = torch.rand(Q, nblk) > 0.5
            cand[2].zero_()  # force Fast Path 2 all-inactive tile early exit
            got_c = bf16_mqa_logits(
                q, k, w, vis, doc_valid=doc_valid[0], candidates=cand, candidate_block_size=bs
            )
            allowed_c = base_allowed & doc_valid & cand[:, key_pos // bs]
            ref_c = indexer_scores(q, k, w, allowed_c)
            assert torch.equal(torch.isneginf(got_c), torch.isneginf(ref_c)), f"cand mask mismatch K={K}, bs={bs}"
            fin_c = torch.isfinite(ref_c)
            if fin_c.any():
                torch.testing.assert_close(got_c[fin_c], ref_c[fin_c], rtol=2e-2, atol=2e-2)

# 全掩码 / 0-block / 窄候选块防越界边界
q = torch.randn(1, 3, 16, 64, dtype=torch.bfloat16)
k = torch.randn(1, 20, 64, dtype=torch.bfloat16)
w = (torch.randn(1, 3, 16) * 0.03).to(torch.bfloat16)
vis = torch.tensor([20, 10, 0], dtype=torch.int32)
assert torch.isneginf(bf16_mqa_logits(q, k, w, vis, doc_valid=torch.zeros(20, dtype=torch.bool))).all()
assert torch.isneginf(
    bf16_mqa_logits(q, k, w, vis, candidates=torch.zeros(3, 0, dtype=torch.bool), candidate_block_size=4)
).all()
narrow_cand = torch.tensor([[True, False], [False, True], [True, True]], dtype=torch.bool)
got_narrow = bf16_mqa_logits(q, k, w, vis, candidates=narrow_cand, candidate_block_size=4)
expanded = torch.zeros(3, 20, dtype=torch.bool)
expanded[:, :8] = narrow_cand[:, torch.arange(8) // 4]
ref_narrow = indexer_scores(q, k, w, (torch.arange(20).unsqueeze(0) < vis.unsqueeze(1)) & expanded)
assert torch.equal(torch.isneginf(got_narrow), torch.isneginf(ref_narrow))

# Top-512 BF16 舍入边界见证：切点平票必须与 eager indexer_scores 逐位一致
q_cut = KV_CACHE_QUANT(torch.eye(32, 128, dtype=torch.bfloat16)[None, None], format="mxfp4", block_size=32)
k_cut = torch.zeros(1, 513, 128, dtype=torch.bfloat16)
k_cut[0, 0, 0], k_cut[0, 0, 1] = 1.5, 1.5
k_cut[0, 1, 2] = 1.0
k_cut[0, 2:, 2] = 2.0
k_cut = KV_CACHE_QUANT(k_cut, format="mxfp4", block_size=32)
w_cut = torch.zeros(1, 1, 32, dtype=torch.bfloat16)
w_cut[0, 0, 0] = (129 / 128) / 64
w_cut[0, 0, 1] = -1.0 / 64
w_cut[0, 0, 2] = (7 / 512) / 64
got_cut = bf16_mqa_logits(q_cut, k_cut, w_cut, torch.tensor([513], dtype=torch.int32))
ref_cut = indexer_scores(q_cut, k_cut, w_cut, torch.ones(1, 513, dtype=torch.bool))
assert torch.equal(got_cut, ref_cut), (got_cut[0, 0, :3], ref_cut[0, 0, :3])
assert torch.equal(select_topk(got_cut, torch.arange(513), 512), select_topk(ref_cut, torch.arange(513), 512))
print("INTERPRET_KERNEL_OK")
"""
        )
        _run_interpret_subprocess(script, "INTERPRET_KERNEL_OK")

    def test_cpu_auto_dispatch_and_live_fallback(self) -> None:
        # 验证 auto 静态解析与运行时线性分派：CPU 张量自动回落 Torch oracle、XTUNER_HF_IMPL=true 实时回 Torch oracle
        torch_op_cfg = OpBackendConfig(rms_norm="torch", sparse_indexer="torch")
        auto_cfg = OpBackendConfig(rms_norm="torch")  # sparse_indexer=None -> fallback="auto"
        torch.manual_seed(11)
        idx_torch = CSA2Indexer(16, _indexer_cfg(), layer_idx=2, op_cfg=torch_op_cfg)
        idx_auto = CSA2Indexer(16, _indexer_cfg(), layer_idx=2, op_cfg=auto_cfg)
        assert idx_torch.indexer_score_op is TORCH_CSA2_INDEXER_SCORE
        assert isinstance(idx_auto.indexer_score_op, TritonCSA2IndexerScoreOp)
        for p in idx_torch.parameters():
            with torch.no_grad():
                p.copy_(torch.randn_like(p) * 0.3)
        idx_auto.load_state_dict(idx_torch.state_dict())

        sequence = 12
        position_ids = torch.arange(sequence).unsqueeze(0)
        kwargs = dict(
            hidden_states=torch.randn(1, sequence, 16),
            query_latent=torch.randn(1, sequence, 32),
            latent=torch.randn(1, sequence // 2, 64),
            angles=rope_angles(position_ids, dim=32, theta=160000.0, scaling=None),
            compressed_angles=rope_angles(position_ids[:, ::2], dim=32, theta=160000.0, scaling=None),
            static_meta=CSA2StaticMeta(
                token_valid=torch.ones(1, sequence, dtype=torch.bool),
                seq_ids=torch.ones(1, sequence, dtype=torch.long),
                doc_offsets=(0, sequence),
                doc_spans=((0, sequence),),
            ),
            carry=CSA2Carry(compressed_kv=torch.randn(1, sequence // 2, 64)),
            positions=torch.arange(sequence),
            offsets=(0, sequence),
        )
        out_torch = idx_torch(**kwargs)
        out_auto = idx_auto(**kwargs)  # CPU BF16/FP32 非 CUDA -> can_score False -> 自动回 Torch oracle
        assert torch.equal(out_torch.topk_indices, out_auto.topk_indices)

        # XTUNER_HF_IMPL=true 下即便传入 CUDA BF16 兼容形状也强制回 Torch oracle
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            out_oracle = idx_auto(**kwargs, match_fused_indexer=False)
        assert torch.equal(out_oracle.topk_indices, out_torch.topk_indices)

    def test_indexer_interpret_doc_spans_reentrant_and_fallback(self) -> None:
        # 验证解释器下 CSA2Indexer 在 doc_spans 循环中零 Tensor.tolist()，且重入 AC requires_grad keys 的 Reindex 仍命中 Triton 并与 Torch 逐位一致
        script = r"""
import os
from unittest.mock import patch
import torch
from torch.utils.checkpoint import checkpoint

from xtuner.v1.model.deepseek_v41.csa2.indexer import CSA2Indexer
from xtuner.v1.model.deepseek_v41.csa2.rope import rope_angles
from xtuner.v1.model.deepseek_v41.csa2.sequence import CSA2Carry, CSA2StaticMeta
from xtuner.v1.model.deepseek_v41.csa2.config import CSA2Config
from xtuner.v1.model.deepseek_v41.ops import TritonCSA2IndexerScoreOp
from xtuner.v1.ops.base import OpBackendConfig, use_hf_oracle
from xtuner.v1.model.deepseek_v41.ops._csa2_indexer_triton import bf16_mqa_logits

class _CpuInterpreterScoreOp(TritonCSA2IndexerScoreOp):
    def __init__(self):
        self.calls = 0

    def can_score(self, queries, keys, weights, *, match_fused_indexer=False):
        if match_fused_indexer or use_hf_oracle():
            return False
        if torch.is_grad_enabled() and (queries.requires_grad or keys.requires_grad or weights.requires_grad):
            return False
        if not (queries.dtype == keys.dtype == weights.dtype == torch.bfloat16):
            return False
        if queries.ndim != 4 or keys.ndim != 3 or weights.ndim != 3:
            return False
        if not (queries.shape[0] == keys.shape[0] == weights.shape[0] == 1):
            return False
        _, n_q, n_h, d_head = queries.shape
        if weights.shape[1] != n_q or weights.shape[2] != n_h or keys.shape[2] != d_head:
            return False
        return n_h in (16, 32, 64) and d_head in (64, 128)

    def __call__(self, queries, keys, weights, visible_rel, **kwargs):
        self.calls += 1
        return bf16_mqa_logits(
            queries, keys, weights, visible_rel,
            doc_valid=kwargs.get("doc_valid"),
            candidates=kwargs.get("candidates"),
            candidate_block_size=kwargs.get("candidate_block_size", 8),
        )

cfg = CSA2Config(
    num_attention_heads=4, head_dim=64, qk_rope_head_dim=32, q_lora_rank=32, o_lora_rank=32, o_groups=1,
    sliding_window=8, rms_norm_eps=1e-6, rope_theta=10000.0,
    compress_ratios=[0, 0, 2, 2, 1, 1], compress_rope_theta=160000.0,
    kv_source_layer_ids=[2, 4], index_source_layer_ids=[2, 4, 5],
    index_n_heads=16, index_head_dim=64, index_topk=4,
    candidate_source_layer_id=4, candidate_topk_blocks=2, candidate_block_size=4,
)
torch.manual_seed(7)
torch_op_cfg = OpBackendConfig(rms_norm="torch", sparse_indexer="torch")
src_torch = CSA2Indexer(64, cfg, layer_idx=4, op_cfg=torch_op_cfg).to(torch.bfloat16)
reidx_torch = CSA2Indexer(64, cfg, layer_idx=5, op_cfg=torch_op_cfg).to(torch.bfloat16)
for mod in (src_torch, reidx_torch):
    for p in mod.parameters():
        with torch.no_grad():
            p.copy_(torch.randn_like(p) * 0.2)
src_triton = CSA2Indexer(64, cfg, layer_idx=4, op_cfg=torch_op_cfg).to(torch.bfloat16)
reidx_triton = CSA2Indexer(64, cfg, layer_idx=5, op_cfg=torch_op_cfg).to(torch.bfloat16)
src_triton.load_state_dict(src_torch.state_dict())
reidx_triton.load_state_dict(reidx_torch.state_dict())

sim_op = _CpuInterpreterScoreOp()
src_triton.indexer_score_op = sim_op
reidx_triton.indexer_score_op = sim_op

total_seq, query_start, local_seq = 24, 8, 16
hidden = torch.randn(1, local_seq, 64, dtype=torch.bfloat16)
q_latent = torch.randn(1, local_seq, 32, dtype=torch.bfloat16)
latent = torch.randn(1, total_seq, 64, dtype=torch.bfloat16)
pos = torch.arange(query_start, query_start + local_seq)
angles = rope_angles(pos.unsqueeze(0), dim=32, theta=160000.0, scaling=None)
comp_angles = rope_angles(torch.arange(total_seq).unsqueeze(0), dim=32, theta=160000.0, scaling=None)
comp_valid = torch.ones(1, total_seq, dtype=torch.bool)
comp_valid[0, 12] = False
init_carry = CSA2Carry(compressed_valid=comp_valid)
meta = CSA2StaticMeta(
    token_valid=torch.ones(1, local_seq, dtype=torch.bool),
    seq_ids=torch.ones(1, local_seq, dtype=torch.long),
    doc_offsets=(0, 8, 24),
    doc_spans=((0, 8), (8, 24)),
    query_start=query_start,
)

common = dict(
    hidden_states=hidden, query_latent=q_latent, angles=angles, compressed_angles=comp_angles,
    static_meta=meta, positions=pos, offsets=(0, 8, 24), query_start=query_start,
)

with patch.object(torch.Tensor, "tolist", side_effect=AssertionError("CSA2Indexer must not call Tensor.tolist()")):
    ref_s4 = src_torch(latent=latent, carry=init_carry, **common)
    ref_s5 = reidx_torch(latent=None, carry=ref_s4, **common)

    got_s4 = src_triton(latent=latent, carry=init_carry, **common)
    # 模拟重入 AC 把跨层 index_keys 标为 requires_grad=True
    ckpt_in = torch.zeros(1, dtype=torch.bfloat16, requires_grad=True)
    ckpt_keys = checkpoint(lambda z: got_s4.index_keys + z * 0.0, ckpt_in, use_reentrant=True)
    assert ckpt_keys.requires_grad
    got_s4_ckpt = got_s4._replace(index_keys=ckpt_keys)
    got_s5 = reidx_triton(latent=None, carry=got_s4_ckpt, **common)

assert sim_op.calls == 2, f"expected 2 Triton kernel calls (L4 + L5), got {sim_op.calls}"

# match_fused_indexer=True 强制回退 Torch oracle，不调用 Triton
before = sim_op.calls
with patch.object(torch.Tensor, "tolist", side_effect=AssertionError("no tolist")):
    _ = src_triton(latent=latent, carry=init_carry, match_fused_indexer=True, **common)
assert sim_op.calls == before

assert torch.equal(got_s4.candidates, ref_s4.candidates)
assert torch.equal(got_s4.topk_indices, ref_s4.topk_indices)
assert torch.equal(got_s5.topk_indices, ref_s5.topk_indices)

# XTUNER_HF_IMPL=true 实时回退到 Torch oracle，不经 Triton 核
before = sim_op.calls
with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
    got_oracle = reidx_triton(latent=None, carry=got_s4, **common)
assert sim_op.calls == before
assert torch.equal(got_oracle.topk_indices, ref_s5.topk_indices)
print("INDEXER_E2E_INTERPRET_OK")
"""
        # 前置 BF16 解释器补丁后执行集成脚本
        _run_interpret_subprocess(_BF16_INTERPRET_PRELUDE + script, "INDEXER_E2E_INTERPRET_OK")

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_kernel_witness_and_live_oracle(self) -> None:
        # 验证真实 H200 PTX 编译核的掩码/候选块打分精度与 Top-512 切点见证，以及 XTUNER_HF_IMPL=true 下不触发 Triton 核
        from xtuner.v1.model.deepseek_v41.ops import csa2_indexer as csa2_indexer_mod
        from xtuner.v1.model.deepseek_v41.ops._csa2_indexer_triton import bf16_mqa_logits

        TRITON_CSA2_INDEXER_SCORE.require_available("cuda")
        torch.manual_seed(42)
        n_k, h_dim, d_dim = 300, 32, 128
        q = torch.randn(1, 8, h_dim, d_dim, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, n_k, d_dim, device="cuda", dtype=torch.bfloat16)
        w = (torch.randn(1, 8, h_dim, device="cuda") * (h_dim * d_dim) ** -0.5).to(torch.bfloat16)
        vis = torch.tensor([0, 1, 50, 128, 300, 300, 77, 12], dtype=torch.int32, device="cuda")
        dv = torch.rand(1, n_k, device="cuda") > 0.3
        cand = torch.rand(8, (n_k + 7) // 8, device="cuda") > 0.5
        cand[2].zero_()

        got = TRITON_CSA2_INDEXER_SCORE(
            q, k, w, visible_rel=vis, doc_valid=dv, candidates=cand, candidate_block_size=8
        )
        ref = TORCH_CSA2_INDEXER_SCORE(q, k, w, visible_rel=vis, doc_valid=dv, candidates=cand, candidate_block_size=8)
        assert torch.equal(torch.isneginf(got), torch.isneginf(ref))
        fin = torch.isfinite(ref)
        assert fin.any()
        torch.testing.assert_close(got[fin], ref[fin], rtol=1e-2, atol=1e-2)

        q_cut = quantize_cache(
            torch.eye(32, 128, device="cuda", dtype=torch.bfloat16)[None, None], format="mxfp4", block_size=32
        )
        k_cut = torch.zeros(1, 513, 128, device="cuda", dtype=torch.bfloat16)
        k_cut[0, 0, 0], k_cut[0, 0, 1] = 1.5, 1.5
        k_cut[0, 1, 2] = 1.0
        k_cut[0, 2:, 2] = 2.0
        k_cut = quantize_cache(k_cut, format="mxfp4", block_size=32)
        w_cut = torch.zeros(1, 1, 32, device="cuda", dtype=torch.bfloat16)
        w_cut[0, 0, 0] = (129 / 128) / 64
        w_cut[0, 0, 1] = -1.0 / 64
        w_cut[0, 0, 2] = (7 / 512) / 64
        got_cut = bf16_mqa_logits(q_cut, k_cut, w_cut, torch.tensor([513], device="cuda", dtype=torch.int32))
        ref_cut = indexer_scores(q_cut, k_cut, w_cut, torch.ones(1, 513, dtype=torch.bool, device="cuda"))
        assert torch.equal(got_cut, ref_cut)

        def _forbid_triton(*args, **kwargs):
            raise AssertionError("Triton kernel must not run under XTUNER_HF_IMPL=true")

        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            with patch.object(csa2_indexer_mod, "_triton_bf16_mqa_logits_impl", _forbid_triton):
                out_hf = TRITON_CSA2_INDEXER_SCORE(q, k, w, visible_rel=vis, doc_valid=dv, candidates=cand)
        assert torch.equal(out_hf, ref)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_cuda_csa2_indexer_sparse_indexer_triton_matches_torch(self) -> None:
        # 验证真实 H200 上 CSA2Indexer 以 sparse_indexer="triton" 跑融合核（spy 确认调用 2 次）与 "torch" 逐位选出相同 topk 与候选池
        from xtuner.v1.model.deepseek_v41.ops import _csa2_indexer_triton
        from xtuner.v1.model.deepseek_v41.ops import csa2_indexer as csa2_indexer_mod

        cfg = _indexer_cfg(index_n_heads=32, index_head_dim=128, index_topk=16, compress_ratios=[0, 0, 1, 1, 1, 1])
        torch_op_cfg = OpBackendConfig(rms_norm="torch", sparse_indexer="torch")
        triton_op_cfg = OpBackendConfig(rms_norm="torch", sparse_indexer="triton")
        torch.manual_seed(17)
        src_t = CSA2Indexer(64, cfg, layer_idx=4, op_cfg=torch_op_cfg).to(device="cuda", dtype=torch.bfloat16)
        reidx_t = CSA2Indexer(64, cfg, layer_idx=5, op_cfg=torch_op_cfg).to(device="cuda", dtype=torch.bfloat16)
        src_k = CSA2Indexer(64, cfg, layer_idx=4, op_cfg=triton_op_cfg).to(device="cuda", dtype=torch.bfloat16)
        reidx_k = CSA2Indexer(64, cfg, layer_idx=5, op_cfg=triton_op_cfg).to(device="cuda", dtype=torch.bfloat16)
        src_k.load_state_dict(src_t.state_dict())
        reidx_k.load_state_dict(reidx_t.state_dict())

        seq = 64
        pos_ids = torch.arange(seq, device="cuda").unsqueeze(0)
        common = dict(
            hidden_states=torch.randn(1, seq, 64, device="cuda", dtype=torch.bfloat16),
            query_latent=torch.randn(1, seq, 32, device="cuda", dtype=torch.bfloat16),
            angles=rope_angles(pos_ids, dim=32, theta=160000.0, scaling=None).to("cuda"),
            compressed_angles=rope_angles(pos_ids, dim=32, theta=160000.0, scaling=None).to("cuda"),
            static_meta=CSA2StaticMeta(
                token_valid=torch.ones(1, seq, dtype=torch.bool, device="cuda"),
                seq_ids=torch.ones(1, seq, dtype=torch.long, device="cuda"),
                doc_offsets=(0, seq),
                doc_spans=((0, seq),),
            ),
            positions=torch.arange(seq, device="cuda"),
            offsets=(0, seq),
        )
        latent = torch.randn(1, seq, 64, device="cuda", dtype=torch.bfloat16)
        valid = torch.ones(1, seq, dtype=torch.bool, device="cuda")
        with (
            patch.dict(os.environ, {"XTUNER_HF_IMPL": "false"}),
            patch.object(csa2_indexer_mod, "_triton_bf16_mqa_logits_impl", None),
            patch.object(
                _csa2_indexer_triton, "bf16_mqa_logits", wraps=_csa2_indexer_triton.bf16_mqa_logits
            ) as kernel_spy,
        ):
            c_t4 = src_t(latent=latent, carry=CSA2Carry(compressed_valid=valid), **common)
            c_k4 = src_k(latent=latent, carry=CSA2Carry(compressed_valid=valid), **common)
            assert c_t4.candidates is not None and c_k4.candidates is not None
            c_t5 = reidx_t(latent=None, carry=c_t4, **common)
            c_k5 = reidx_k(latent=None, carry=c_k4, **common)
        assert kernel_spy.call_count == 2, f"expected 2 Triton kernel calls (L4 + L5), got {kernel_spy.call_count}"
        assert torch.equal(c_k4.candidates, c_t4.candidates)
        assert torch.equal(c_k4.topk_indices, c_t4.topk_indices)
        assert torch.equal(c_k5.topk_indices, c_t5.topk_indices)
