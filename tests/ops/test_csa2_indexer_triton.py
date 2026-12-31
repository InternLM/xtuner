# Copyright (c) OpenMMLab. All rights reserved.
"""Unit tests for the fused Triton CSA² indexer MQA logits kernel."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import xtuner
from xtuner.v1.ops import csa2_indexer_triton
from xtuner.v1.ops.csa2_indexer_triton import can_use_triton_mqa_logits, fused_bf16_mqa_logits


def test_can_use_triton_mqa_logits_gating():
    """Verify CUDA, dtype, shape, grad, and match_fused_indexer dispatch
    gates."""
    q_cpu = torch.empty((1, 4, 32, 128), dtype=torch.bfloat16)
    k_cpu = torch.empty((1, 16, 128), dtype=torch.bfloat16)
    w_cpu = torch.empty((1, 4, 32), dtype=torch.bfloat16)
    assert not can_use_triton_mqa_logits(q_cpu, k_cpu, w_cpu)

    if not csa2_indexer_triton._HAS_TRITON:
        pytest.skip("Triton is unavailable")

    with FakeTensorMode():
        for heads in (16, 32, 64):
            for head_dim in (64, 128):
                q = torch.empty((1, 4, heads, head_dim), dtype=torch.bfloat16, device="cuda")
                k = torch.empty((1, 16, head_dim), dtype=torch.bfloat16, device="cuda")
                w = torch.empty((1, 4, heads), dtype=torch.bfloat16, device="cuda")
                assert can_use_triton_mqa_logits(q, k, w)
                assert not can_use_triton_mqa_logits(q, k, w, match_fused_indexer=True)

        q = torch.empty((1, 4, 32, 128), dtype=torch.bfloat16, device="cuda")
        k = torch.empty((1, 16, 128), dtype=torch.bfloat16, device="cuda")
        w = torch.empty((1, 4, 32), dtype=torch.bfloat16, device="cuda")

        # Unsupported dtypes, active autograd tracking, batch > 1, or geometry fall back to PyTorch.
        assert not can_use_triton_mqa_logits(q.float(), k.float(), w.float())
        k_req_grad = k.clone().requires_grad_(True)
        assert not can_use_triton_mqa_logits(q, k_req_grad, w)
        # Under torch.no_grad() (e.g., CSA2Indexer reusing index_keys after reentrant checkpoint),
        # requires_grad=True tensors must still dispatch to Triton.
        with torch.no_grad():
            assert can_use_triton_mqa_logits(q, k_req_grad, w)
        assert not can_use_triton_mqa_logits(
            torch.empty((2, 4, 32, 128), dtype=torch.bfloat16, device="cuda"),
            torch.empty((2, 16, 128), dtype=torch.bfloat16, device="cuda"),
            torch.empty((2, 4, 32), dtype=torch.bfloat16, device="cuda"),
        )
        assert not can_use_triton_mqa_logits(
            torch.empty((1, 4, 8, 128), dtype=torch.bfloat16, device="cuda"),
            k,
            torch.empty((1, 4, 8), dtype=torch.bfloat16, device="cuda"),
        )
        assert not can_use_triton_mqa_logits(
            torch.empty((1, 4, 32, 32), dtype=torch.bfloat16, device="cuda"),
            torch.empty((1, 16, 32), dtype=torch.bfloat16, device="cuda"),
            w,
        )
        assert not can_use_triton_mqa_logits(q, k, torch.empty((1, 5, 32), dtype=torch.bfloat16, device="cuda"))


def test_empty_slices_and_input_validation():
    """Empty Q or K early-returns cleanly; invalid geometry/masks raise
    ValueError."""
    if not csa2_indexer_triton._HAS_TRITON:
        pytest.skip("Triton is unavailable")

    q_empty = torch.empty((1, 0, 16, 64), dtype=torch.bfloat16)
    k = torch.empty((1, 16, 64), dtype=torch.bfloat16)
    w_empty = torch.empty((1, 0, 16), dtype=torch.bfloat16)
    out = fused_bf16_mqa_logits(q_empty, k, w_empty, torch.empty((0,), dtype=torch.int32))
    assert out.shape == (1, 0, 16) and out.dtype == torch.bfloat16

    q = torch.empty((1, 3, 16, 64), dtype=torch.bfloat16)
    k_empty = torch.empty((1, 0, 64), dtype=torch.bfloat16)
    w = torch.empty((1, 3, 16), dtype=torch.bfloat16)
    out = fused_bf16_mqa_logits(q, k_empty, w, torch.zeros((3,), dtype=torch.int32))
    assert out.shape == (1, 3, 0) and out.dtype == torch.bfloat16

    with pytest.raises(ValueError, match="Unsupported indexer head geometry"):
        fused_bf16_mqa_logits(
            torch.empty((1, 2, 8, 64), dtype=torch.bfloat16),
            k,
            torch.empty((1, 2, 8), dtype=torch.bfloat16),
            torch.ones((2,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="Mismatched indexer shapes"):
        fused_bf16_mqa_logits(
            torch.empty((1, 2, 32, 128), dtype=torch.bfloat16),
            torch.empty((1, 4, 64), dtype=torch.bfloat16),
            torch.empty((1, 2, 32), dtype=torch.bfloat16),
            torch.ones((2,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="Mismatched indexer shapes"):
        fused_bf16_mqa_logits(
            torch.empty((1, 2, 32, 128), dtype=torch.bfloat16),
            torch.empty((1, 4, 128), dtype=torch.bfloat16),
            torch.empty((1, 2, 16), dtype=torch.bfloat16),
            torch.ones((2,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="Expected batch size 1"):
        fused_bf16_mqa_logits(
            torch.empty((2, 2, 16, 64), dtype=torch.bfloat16),
            torch.empty((2, 4, 64), dtype=torch.bfloat16),
            torch.empty((2, 2, 16), dtype=torch.bfloat16),
            torch.ones((2,), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="Expected bfloat16"):
        fused_bf16_mqa_logits(q.float(), k.float(), w.float(), torch.ones((3,), dtype=torch.int32))
    with pytest.raises(ValueError, match="visible_rel"):
        fused_bf16_mqa_logits(q, k, w, torch.ones((2,), dtype=torch.int32))
    with pytest.raises(ValueError, match="doc_valid"):
        fused_bf16_mqa_logits(q, k, w, torch.ones((3,), dtype=torch.int32), doc_valid=torch.ones((8,), dtype=torch.bool))
    with pytest.raises(ValueError, match="candidate_block_size"):
        fused_bf16_mqa_logits(
            q, k, w, torch.ones((3,), dtype=torch.int32), candidates=torch.ones((3, 2), dtype=torch.bool), candidate_block_size=0
        )
    with pytest.raises(ValueError, match="candidates"):
        fused_bf16_mqa_logits(
            q, k, w, torch.ones((3,), dtype=torch.int32), candidates=torch.ones((2, 2), dtype=torch.bool)
        )


def test_triton_mqa_logits_interpret_numerical_masks_and_indexer_e2e():
    """Run the real Triton kernel under TRITON_INTERPRET=1 against
    indexer_scores and CSA2Indexer."""
    if not csa2_indexer_triton._HAS_TRITON:
        pytest.skip("Triton is unavailable")

    repo_root = Path(xtuner.__file__).resolve().parent.parent
    script = """
import math
from dataclasses import replace
import numpy as np
import torch
import triton.language as tl
import triton.runtime.interpreter as interp

from xtuner.v1.module.attention.csa2 import indexer as indexer_mod
from xtuner.v1.module.attention.csa2.config import CSA2Config
from xtuner.v1.module.attention.csa2.indexer import CSA2Indexer, indexer_scores, select_topk
from xtuner.v1.module.attention.csa2.rope import rope_angles
from xtuner.v1.module.attention.csa2.state import CSA2State
from xtuner.v1.ops.csa2_indexer_triton import fused_bf16_mqa_logits
from xtuner.v1.ops.kv_cache_quant import quantize_cache

# Triton 3.5.x's CPU interpreter has two BF16 fidelity bugs: create_dot skips decoding uint16 BF16
# inputs, and cast_impl truncates FP32->BF16 (RTZ) instead of GPU's IEEE RTNE. Patch only the test
# interpreter so the production BF16 Tensor Core kernel stays untouched.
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

torch.manual_seed(42)

# 1. Kernel numerical & mask parity across key widths, causal edges, doc_valid, and candidates.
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

        # (a) Causal only.
        got = fused_bf16_mqa_logits(q, k, w, vis)
        ref = indexer_scores(q, k, w, base_allowed)
        assert torch.equal(torch.isneginf(got), torch.isneginf(ref)), f"causal mask mismatch K={K}"
        fin = torch.isfinite(ref)
        if fin.any():
            torch.testing.assert_close(got[fin], ref[fin], rtol=2e-2, atol=2e-2)

        # (b) Causal + doc_valid (with an all-False tile when K >= 256).
        doc_valid = torch.rand(1, K) > 0.3
        if K >= 256:
            doc_valid[0, 128:256] = False
        got_dv = fused_bf16_mqa_logits(q, k, w, vis, doc_valid=doc_valid)
        ref_dv = indexer_scores(q, k, w, base_allowed & doc_valid)
        assert torch.equal(torch.isneginf(got_dv), torch.isneginf(ref_dv)), f"doc_valid mask mismatch K={K}"
        fin_dv = torch.isfinite(ref_dv)
        if fin_dv.any():
            torch.testing.assert_close(got_dv[fin_dv], ref_dv[fin_dv], rtol=2e-2, atol=2e-2)

        # (c) Causal + doc_valid + candidates (non-pow2, standard, and >BLOCK_K block sizes).
        for bs in (3, 8, 256):
            nblk = math.ceil(K / bs)
            cand = torch.rand(Q, nblk) > 0.5
            # Force row 2 to have all-False candidates (Fast Path 2 early exit).
            cand[2].zero_()
            got_c = fused_bf16_mqa_logits(
                q, k, w, vis, doc_valid=doc_valid[0], candidates=cand, candidate_block_size=bs
            )
            allowed_c = base_allowed & doc_valid & cand[:, key_pos // bs]
            ref_c = indexer_scores(q, k, w, allowed_c)
            assert torch.equal(torch.isneginf(got_c), torch.isneginf(ref_c)), f"cand mask mismatch K={K}, bs={bs}"
            fin_c = torch.isfinite(ref_c)
            if fin_c.any():
                torch.testing.assert_close(got_c[fin_c], ref_c[fin_c], rtol=2e-2, atol=2e-2)

# 2. All-masked & narrower/zero-block candidates safety boundaries.
q = torch.randn(1, 3, 16, 64, dtype=torch.bfloat16)
k = torch.randn(1, 20, 64, dtype=torch.bfloat16)
w = (torch.randn(1, 3, 16) * 0.03).to(torch.bfloat16)
vis = torch.tensor([20, 10, 0], dtype=torch.int32)
# All-False doc_valid -> all -inf.
all_false = fused_bf16_mqa_logits(q, k, w, vis, doc_valid=torch.zeros(20, dtype=torch.bool))
assert torch.isneginf(all_false).all()
# Zero candidate blocks -> all -inf without OOB.
zero_cand = fused_bf16_mqa_logits(q, k, w, vis, candidates=torch.zeros((3, 0), dtype=torch.bool), candidate_block_size=4)
assert torch.isneginf(zero_cand).all()
# Narrower candidate tensor (only 2 blocks = 8 keys out of 20) -> keys >= 8 are -inf.
narrow_cand = torch.tensor([[True, False], [False, True], [True, True]], dtype=torch.bool)
got_narrow = fused_bf16_mqa_logits(q, k, w, vis, candidates=narrow_cand, candidate_block_size=4)
expanded = torch.zeros((3, 20), dtype=torch.bool)
expanded[:, :8] = narrow_cand[:, torch.arange(8) // 4]
ref_narrow = indexer_scores(q, k, w, (torch.arange(20).unsqueeze(0) < vis.unsqueeze(1)) & expanded)
assert torch.equal(torch.isneginf(got_narrow), torch.isneginf(ref_narrow))
fin_n = torch.isfinite(ref_narrow)
torch.testing.assert_close(got_narrow[fin_n], ref_narrow[fin_n], rtol=2e-2, atol=2e-2)

# 2b. BF16 rounding-boundary parity: Top-512 cutoff must match eager indexer_scores exactly.
q_cut = quantize_cache(torch.eye(32, 128, dtype=torch.bfloat16)[None, None], format="mxfp4", block_size=32)
k_cut = torch.zeros(1, 513, 128, dtype=torch.bfloat16)
k_cut[0, 0, 0], k_cut[0, 0, 1] = 1.5, 1.5
k_cut[0, 1, 2] = 1.0
k_cut[0, 2:, 2] = 2.0
k_cut = quantize_cache(k_cut, format="mxfp4", block_size=32)
w_cut = torch.zeros(1, 1, 32, dtype=torch.bfloat16)
w_cut[0, 0, 0] = (129 / 128) / 64
w_cut[0, 0, 1] = -1.0 / 64
w_cut[0, 0, 2] = (7 / 512) / 64
got_cut = fused_bf16_mqa_logits(q_cut, k_cut, w_cut, torch.tensor([513], dtype=torch.int32))
ref_cut = indexer_scores(q_cut, k_cut, w_cut, torch.ones(1, 513, dtype=torch.bool))
assert torch.equal(got_cut, ref_cut), (got_cut[0, 0, :3], ref_cut[0, 0, :3])
assert torch.equal(select_topk(got_cut, torch.arange(513), 512), select_topk(ref_cut, torch.arange(513), 512))

# 3. End-to-end CSA2Indexer regression: multi-doc + compressed_valid + SP query_start + candidate source/consumer.
cfg = CSA2Config(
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
torch.manual_seed(7)
src_idx = CSA2Indexer(64, cfg, layer_idx=4).to(torch.bfloat16)
reidx = CSA2Indexer(64, cfg, layer_idx=5).to(torch.bfloat16)
for mod in (src_idx, reidx):
    for p in mod.parameters():
        p.normal_(std=0.2)

total_seq = 24
query_start = 8
local_seq = 16
hidden = torch.randn(1, local_seq, 64, dtype=torch.bfloat16)
q_latent = torch.randn(1, local_seq, 32, dtype=torch.bfloat16)
latent = torch.randn(1, total_seq, 64, dtype=torch.bfloat16)
pos = torch.arange(query_start, query_start + local_seq)
angles = rope_angles(pos.unsqueeze(0), dim=32, theta=160000.0)
comp_angles = rope_angles(torch.arange(total_seq).unsqueeze(0), dim=32, theta=160000.0)
row_valid = torch.ones(1, total_seq, dtype=torch.bool)
comp_valid = torch.ones(1, total_seq, dtype=torch.bool)
comp_valid[0, 12] = False
init_state = CSA2State(
    token_valid=row_valid[:, query_start:],
    row_token_valid=row_valid,
    seq_ids=torch.tensor([[1] * 8 + [2] * 16]),
    doc_offsets=(0, 8, 24),
    compression_ratio=1,
    compressed_valid=comp_valid,
)

# Reference PyTorch path (use_triton=False on CPU).
ref_s4 = src_idx(
    hidden,
    query_latent=q_latent,
    latent=latent,
    angles=angles,
    compressed_angles=comp_angles,
    state=init_state,
    positions=pos,
    offsets=(0, 8, 24),
    query_start=query_start,
)
ref_s5 = reidx(
    hidden,
    query_latent=q_latent,
    latent=None,
    angles=angles,
    compressed_angles=comp_angles,
    state=ref_s4,
    positions=pos,
    offsets=(0, 8, 24),
    query_start=query_start,
)

# Enable Triton path on CPU interpreter (respecting match_fused_indexer=False).
triton_calls = 0
_orig_can = indexer_mod.can_use_triton_mqa_logits
_orig_fused = indexer_mod.fused_bf16_mqa_logits


def _allow_cpu_triton(q, k, w, *, match_fused_indexer=False):
    # Reuse the real dispatch gate semantics except is_cuda so requires_grad/no_grad gating is exercised.
    if match_fused_indexer:
        return False
    if torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or w.requires_grad):
        return False
    return q.dtype == k.dtype == w.dtype == torch.bfloat16


def _counting_fused(*args, **kwargs):
    global triton_calls
    triton_calls += 1
    return _orig_fused(*args, **kwargs)


indexer_mod.can_use_triton_mqa_logits = _allow_cpu_triton
indexer_mod.fused_bf16_mqa_logits = _counting_fused
try:
    got_s4 = src_idx(
        hidden,
        query_latent=q_latent,
        latent=latent,
        angles=angles,
        compressed_angles=comp_angles,
        state=init_state,
        positions=pos,
        offsets=(0, 8, 24),
        query_start=query_start,
    )
    # Simulate reentrant activation checkpointing marking cross-layer index_keys requires_grad=True.
    def _ckpt_pass(x):
        return got_s4.index_keys + x * 0.0

    ckpt_in = torch.zeros(1, dtype=torch.bfloat16, requires_grad=True)
    ckpt_keys = torch.utils.checkpoint.checkpoint(_ckpt_pass, ckpt_in, use_reentrant=True)
    assert ckpt_keys.requires_grad and ckpt_keys.dtype == torch.bfloat16
    got_s4_ckpt = replace(got_s4, index_keys=ckpt_keys)
    got_s5 = reidx(
        hidden,
        query_latent=q_latent,
        latent=None,
        angles=angles,
        compressed_angles=comp_angles,
        state=got_s4_ckpt,
        positions=pos,
        offsets=(0, 8, 24),
        query_start=query_start,
    )
    assert triton_calls == 2, f"expected 2 Triton calls (layer 4 + layer 5), got {triton_calls}"
    assert torch.equal(got_s4.candidates, ref_s4.candidates)
    assert torch.equal(got_s4.topk_indices, ref_s4.topk_indices)
    assert torch.equal(got_s5.topk_indices, ref_s5.topk_indices)

    # match_fused_indexer=True must NOT invoke fused_bf16_mqa_logits.
    before = triton_calls
    _ = src_idx(
        hidden,
        query_latent=q_latent,
        latent=latent,
        angles=angles,
        compressed_angles=comp_angles,
        state=init_state,
        positions=pos,
        offsets=(0, 8, 24),
        query_start=query_start,
        match_fused_indexer=True,
    )
    assert triton_calls == before
finally:
    indexer_mod.can_use_triton_mqa_logits = _orig_can
    indexer_mod.fused_bf16_mqa_logits = _orig_fused

print("INTERPRET_OK")
"""
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "INTERPRET_OK" in result.stdout
