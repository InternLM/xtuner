"""L0 CPU gates for hybrid prefix-tree attention packing (single ``TreeAttentionMeta``).

Covers the topological level-order segment layout, Segment-Euler FlexAttention ``BlockMask``
exactness, fork/RL/SFT equivalence with the tiny dense model and MoE R3 alignment, the FIR
conv1d boundary patch (forward + backward, including KDA FP32-master STE), cross-fork KPool
tables and ``torch_kpool_topk_indices`` bitwise parity, ``SequenceContext`` cat/split/to/mask
metadata conservation, and every fail-fast guard (missing ``block_mask``, RL multi-owner
conflicts, Liger precomputed weights, non-default ``ignore_idx`` and single ``tree_meta``).
"""

from __future__ import annotations

import math
import warnings
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from torch._dynamo.utils import counters
from torch.nn.attention.flex_attention import _ordered_to_dense
from torch.nn.attention.flex_attention import create_block_mask as torch_create_block_mask
from torch.nn.attention.flex_attention import flex_attention as torch_flex_attention

import numpy as np
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss.ce_loss import CELossConfig, CELossContext
from xtuner.v1.loss.rl_loss import LogProbConfig, LogProbContext
from xtuner.v1.model.dense.qwen3 import Qwen3DenseConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.attention.gated_deltanet import GatedDeltaNet
from xtuner.v1.module.attention.kda import KimiDeltaAttention
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.ops import attn_imp
from xtuner.v1.ops.attn_imp import eager_attention, flash_attention, flex_attention
from xtuner.v1.ops.sparse_mla.kpool import build_pools, kpool_topk_indices, torch_kpool_topk_indices
from xtuner.v1.ops.tree_flash_attn import build_tree_fa3_plan, is_tree_fa3_available, tree_flash_attn_v3
from xtuner.v1.ops.tree_linear_attn import apply_tree_conv1d_boundary_patch, tree_chunk_linear_attn
from xtuner.v1.ops.tree_packing import (
    TreeAttentionMeta,
    TreeLevelMeta,
    build_tree_block_mask_from_meta,
    eager_tree_attention_from_meta,
    pack_samples_to_tree,
)
from xtuner.v1.rl.loss.grpo_loss import GRPOLossConfig, GRPOLossContext


IGNORE_IDX = -100


class _IdAllocator:
    def __init__(self, start: int = 3) -> None:
        self.next = start

    def take(self, count: int) -> list[int]:
        start = self.next
        end = start + count
        assert end < 10_000_000, "token id overflow"
        self.next = end
        return list(range(start, end))


def _make_grpo_leaves(prompt_len: int = 10, k: int = 8, resp_lens: list[int] | None = None, seed: int = 0):
    alloc = _IdAllocator(3 + seed * 10000)
    prompt = alloc.take(prompt_len)
    leaves, labels = [], []
    for idx in range(k):
        r = resp_lens[idx] if resp_lens is not None else 1 + (idx % 5)
        response = alloc.take(r)
        leaves.append(prompt + response)
        labels.append([IGNORE_IDX] * prompt_len + response)
    return leaves, labels


def _make_agent_leaves(seed: int = 0):
    alloc = _IdAllocator(3 if seed == 0 else 20000 + seed * 10000)
    prompt = alloc.take(9)
    leaves, labels = [], []
    for branch in range(2):
        a1 = alloc.take(4 + branch)
        t1 = alloc.take(3)
        for leaf in range(2):
            a2 = alloc.take(3 + leaf)
            t2 = alloc.take(2)
            a3 = alloc.take(2)
            tokens = prompt + a1 + t1 + a2 + t2 + a3
            label = [IGNORE_IDX] * len(prompt) + a1 + [IGNORE_IDX] * len(t1) + a2 + [IGNORE_IDX] * len(t2) + a3
            leaves.append(tokens)
            labels.append(label)
    return leaves, labels


def _make_shared_sft_leaves():
    prompts = [1, 2, 3, 4, 5, 6]
    shared_answer = [10, 11, 12, 13, 14]
    shared_user = [20, 21, 22]
    leaves, labels = [], []
    for leaf in range(3):
        tail = list(range(30 + leaf * 5, 30 + leaf * 5 + 2 + leaf))
        tokens = prompts + shared_answer + shared_user + tail
        label = [IGNORE_IDX] * len(prompts) + shared_answer + [IGNORE_IDX] * len(shared_user) + tail
        leaves.append(tokens)
        labels.append(label)
    return leaves, labels


def _make_short_branch_leaves():
    leaves = [
        [1, 2, 10, 100, 1000, 10001],
        [1, 2, 10, 100, 1002, 10002],
        [1, 2, 10, 101, 1003, 10003],
        [1, 2, 11, 110, 1004, 10004],
    ]
    labels = []
    for tokens in leaves:
        label = [IGNORE_IDX] * len(tokens)
        label[-1] = tokens[-1]
        labels.append(label)
    return leaves, labels


def _make_branch_length_leaves():
    return _make_grpo_leaves(prompt_len=12, k=4, resp_lens=[1, 2, 3, 10], seed=7)


def _make_forest_leaves():
    leaves_a, labels_a = _make_grpo_leaves(prompt_len=6, k=3, resp_lens=[2, 4, 5], seed=11)
    leaves_b, labels_b = _make_grpo_leaves(prompt_len=9, k=4, resp_lens=[1, 3, 2, 6], seed=12)
    return leaves_a + leaves_b, labels_a + labels_b


def _make_tree(leaves, labels, pack_max_length: int = 256, **kwargs):
    kwargs.setdefault("loss_reduction", "token")
    tree = pack_samples_to_tree(leaves, labels, pack_max_length, **kwargs)
    assert not hasattr(tree, "subtree_end")
    return tree


def _make_level_ctx(tree, block_mask=None, device: str = "cpu") -> SequenceContext:
    meta = tree.tree_meta
    cu = meta.all_seg_cu_seqlens.clone()
    seg_lens = cu[1:] - cu[:-1]
    max_len = int(seg_lens.max().item())
    ctx = SequenceContext(
        input_ids=tree.input_ids,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=max_len,
        max_length_k=max_len,
        num_padding=tree.num_padding,
        device=device,
        position_ids=tree.position_ids,
        tree_attn_area=tree.visible_kv_area,
        tree_meta=meta,
    )
    if block_mask is not None:
        ctx.block_mask = block_mask
    return ctx


def _parent_map_from_tree(tree) -> dict[int, int]:
    parent: dict[int, int] = {}
    for indices in tree.sample_token_indices:
        idxs = indices.tolist()
        for child, par in zip(idxs[1:], idxs[:-1]):
            if child in parent:
                assert parent[child] == par
            parent[child] = par
    return parent


def _oracle_allow(tree) -> torch.Tensor:
    total = tree.input_ids.shape[1]
    real = tree.num_real_tokens
    parent = _parent_map_from_tree(tree)
    allow = torch.zeros(total, total, dtype=torch.bool)
    for q in range(real):
        cur: int | None = q
        while cur is not None:
            allow[q, cur] = True
            cur = parent.get(cur)
    for p in range(real, total):
        allow[p, p] = True
    return allow


def _dense_allow_from_meta(meta: TreeAttentionMeta) -> torch.Tensor:
    length = meta.num_tokens
    q = torch.arange(length).unsqueeze(1)
    kv = torch.arange(length).unsqueeze(0)
    tin = meta.tok_tin.to(torch.long)
    tout = meta.tok_tout.to(torch.long)
    return (q >= kv) & (tin[q] >= tin[kv]) & (tin[q] < tout[kv])


def _block_classification(allow: torch.Tensor, block_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    seq_len = allow.shape[0]
    assert seq_len % block_size == 0
    num_blocks = seq_len // block_size
    tiles = allow.view(num_blocks, block_size, num_blocks, block_size).permute(0, 2, 1, 3)
    return tiles.any(dim=-1).any(dim=-1), tiles.all(dim=-1).all(dim=-1)


def _block_dense(bm) -> tuple[torch.Tensor, torch.Tensor]:
    partial = _ordered_to_dense(bm.kv_num_blocks[0, 0], bm.kv_indices[0, 0]).bool()
    full = _ordered_to_dense(bm.full_kv_num_blocks[0, 0], bm.full_kv_indices[0, 0]).bool()
    return partial, full


def _conv1d_zero_state(x, weight, bias, activation, cu_seqlens):
    dim = x.shape[-1]
    out = torch.zeros_like(x)
    cu = cu_seqlens.tolist()
    for lo, hi in zip(cu[:-1], cu[1:]):
        if hi <= lo:
            continue
        seg = x[:, lo:hi].transpose(1, 2)
        y = F.conv1d(seg, weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1, groups=dim)
        y = y[..., : hi - lo].transpose(1, 2)
        if activation in ("silu", "swish"):
            y = F.silu(y)
        elif activation is not None:
            raise ValueError(activation)
        out[:, lo:hi] = y
    return out


def _conv1d_single(x, weight, bias, activation=None):
    dim = x.shape[-1]
    y = F.conv1d(x.transpose(1, 2), weight.unsqueeze(1), bias, padding=weight.shape[-1] - 1, groups=dim)
    y = y[..., : x.shape[1]].transpose(1, 2)
    if activation in ("silu", "swish"):
        y = F.silu(y)
    elif activation is not None:
        raise ValueError(activation)
    return y


def _tiny_dense_model(seed: int = 0):
    torch.manual_seed(seed)
    cfg = Qwen3DenseConfig(
        vocab_size=64,
        max_position_embeddings=512,
        eos_token_id=2,
        bos_token_id=1,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        tie_word_embeddings=False,
        rope_parameters_cfg=RopeParametersConfig(rope_theta=10000.0),
        attention=MHAConfig(
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            qk_norm=True,
            attn_impl="flex_attention",
        ),
        compile_cfg=False,
    )
    model = cfg.build()
    model.init_weights()
    return model


def _doc_block_mask(cu: torch.Tensor):
    total = int(cu[-1].item())
    doc_ids = torch.repeat_interleave(torch.arange(cu.numel() - 1), (cu[1:] - cu[:-1]).to(torch.long))

    def mask_mod(b, h, q_idx, kv_idx):
        return (q_idx >= kv_idx) & (doc_ids[q_idx] == doc_ids[kv_idx])

    return torch_create_block_mask(mask_mod, 1, 1, total, total, device="cpu")


def _linear_pack(leaves, labels, advantages_list=None):
    ids: list[int] = []
    shifted: list[int] = []
    positions: list[int] = []
    adv: list[float] = []
    cu = [0]
    lengths: list[int] = []
    for b_idx, (tokens, lbls) in enumerate(zip(leaves, labels)):
        n = len(tokens) - 1
        ids.extend(tokens[:-1])
        shifted.extend(lbls[1:])
        positions.extend(range(n))
        if advantages_list is not None:
            adv_spec = advantages_list[b_idx]
            if isinstance(adv_spec, (int, float)):
                raw = [float(adv_spec)] * n
            else:
                raw = [float(x) for x in (adv_spec.tolist() if isinstance(adv_spec, torch.Tensor) else adv_spec)]
            raw = raw[1:] if len(raw) == len(tokens) else raw
            adv.extend(0.0 if lbls[j + 1] == IGNORE_IDX else raw[j] for j in range(n))
        cu.append(cu[-1] + n)
        lengths.append(n)
    total = len(ids)
    cu_t = torch.tensor(cu, dtype=torch.int32)
    max_len = max(lengths)
    ctx = SequenceContext(
        input_ids=torch.tensor(ids, dtype=torch.long).view(1, -1),
        cu_seq_lens_q=cu_t,
        cu_seq_lens_k=cu_t,
        max_length_q=max_len,
        max_length_k=max_len,
        device="cpu",
        position_ids=torch.tensor(positions, dtype=torch.long).view(1, -1),
    )
    ctx.tree_attn_area = sum(n * (n + 1) // 2 for n in lengths)
    ctx.block_mask = _doc_block_mask(cu_t)
    shifted_t = torch.tensor(shifted, dtype=torch.long).view(1, -1)
    adv_t = torch.tensor(adv, dtype=torch.float32).view(1, -1)
    return ctx, shifted_t, adv_t, lengths, total


def _logprobs_for(model_factory, ctx, shifted_labels):
    model = model_factory()
    loss_ctx = LogProbConfig(mode="eager").build(data={"shifted_labels": shifted_labels}, device="cpu")
    loss_ctx = LogProbContext.build_batches([loss_ctx])[0]
    with torch.no_grad():
        return model(seq_ctx=ctx, loss_ctx={"lm": loss_ctx})["loss"]


def _mapped_logprob_values(logprobs_linear, shifted_linear, logprobs_tree, tree, lengths):
    lin_vals, tree_vals = [], []
    offset = 0
    for n, indices in zip(lengths, tree.sample_token_indices):
        sample_mask = shifted_linear[0, offset : offset + n] != IGNORE_IDX
        lin_vals.append(logprobs_linear[0, offset : offset + n][sample_mask])
        tree_vals.append(logprobs_tree[0, indices][sample_mask])
        offset += n
    return torch.cat(lin_vals), torch.cat(tree_vals)


def _run_sft_step(model_factory, ctx, data):
    model = model_factory()
    data = dict(data)
    loss_cfg = CELossConfig(mode="eager", loss_reduction=data.pop("loss_reduction", "token"))
    loss_ctx = CELossContext.build_batches([loss_cfg.build(data=data, device="cpu")])[0]
    out = model(seq_ctx=ctx, loss_ctx={"lm": loss_ctx})
    out.loss.backward()
    grads = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
    return out.loss.detach(), grads


def _max_grad_diff(grads_a, grads_b):
    assert set(grads_a) == set(grads_b)
    return max((grads_a[name] - grads_b[name]).abs().max().item() for name in grads_a)


def _linearize(tensor, sample_indices):
    return torch.cat([tensor[:, indices] for indices in sample_indices], dim=1)


def _linear_to_tree_mapping(sample_indices):
    total = sum(indices.numel() for indices in sample_indices)
    mapping = torch.full((total,), -1, dtype=torch.long)
    offsets: list[int] = []
    offset = 0
    for indices in sample_indices:
        offsets.append(offset)
        mapping[offset : offset + indices.numel()] = indices
        offset += indices.numel()
    return mapping, offsets


# ---------------------------------------------------------------------------
# 1. Level-order segment layout + Segment-Euler BlockMask
# ---------------------------------------------------------------------------


class TestLevelLayoutAndBlockMask:
    @pytest.mark.parametrize(
        "builder",
        [_make_grpo_leaves, _make_agent_leaves, _make_short_branch_leaves, _make_forest_leaves],
        ids=["grpo", "agent", "short_branch", "forest"],
    )
    def test_layout_invariants_and_conv_windows(self, builder):
        leaves, labels = builder()
        tree = _make_tree(leaves, labels, pack_max_length=256)
        meta = tree.tree_meta
        total = tree.input_ids.shape[1]
        assert meta.num_real_tokens == tree.num_real_tokens
        assert meta.num_padding == tree.num_padding
        assert meta.visible_kv_area == tree.visible_kv_area
        assert meta.num_segments <= 2 * len(leaves) - 1

        cu = meta.all_seg_cu_seqlens.tolist()
        assert cu[0] == 0 and cu[-1] == total
        assert all(b > a for a, b in zip(cu[:-1], cu[1:]))
        assert len(cu) - 1 == meta.num_segments + (1 if meta.num_padding > 0 else 0)
        assert meta.levels[0].start == 0
        for level_idx, level in enumerate(meta.levels):
            assert level.end > level.start
            if level_idx > 0:
                assert level.start == meta.levels[level_idx - 1].end
            local_cu = level.cu_seqlens.tolist()
            assert local_cu[0] == 0 and local_cu[-1] == level.end - level.start
            if level_idx == 0:
                assert level.parent_local_idx is None and level.parent_level_idx is None
            else:
                assert level.parent_local_idx is not None and level.parent_level_idx == level_idx - 1
                assert int(level.parent_local_idx.max()) < len(meta.levels[level_idx - 1].cu_seqlens) - 1
        assert meta.levels[-1].end == meta.num_real_tokens
        assert torch.equal(_dense_allow_from_meta(meta), _oracle_allow(tree))

        parent = _parent_map_from_tree(tree)
        children: dict[int, list[int]] = {}
        for child, par in parent.items():
            children.setdefault(par, []).append(child)
        expected_pos, expected_win = [], []
        for node in range(meta.num_real_tokens):
            par = parent.get(node)
            if par is None or len(children.get(par, [])) == 1:
                continue
            chain = [node]
            cur = node
            while len(children.get(cur, [])) == 1 and len(chain) < 3:
                cur = children[cur][0]
                chain.append(cur)
            for t in chain:
                anc, p = [], parent.get(t)
                for _ in range(3):
                    anc.append(p if p is not None else -1)
                    p = parent.get(p) if p is not None else None
                expected_pos.append(t)
                expected_win.append([anc[2], anc[1], anc[0], t])
        assert meta.conv_patch_pos.tolist() == expected_pos
        assert meta.conv_patch_win.tolist() == expected_win
        assert meta.conv_patch_pos.numel() <= 3 * meta.num_segments
        assert tree.tree_node_source[0].shape == (256,)
        assert int((tree.tree_node_source[0][: tree.num_real_tokens] >= 0).sum()) == tree.num_real_tokens

    @pytest.mark.parametrize("builder", [_make_grpo_leaves, _make_agent_leaves, _make_forest_leaves])
    def test_segment_euler_block_mask_exact(self, builder):
        leaves, labels = builder()
        tree = _make_tree(leaves, labels, pack_max_length=256)
        meta = tree.tree_meta
        bm = build_tree_block_mask_from_meta(meta)
        assert bm.seq_lengths == (256, 256)
        allow = _oracle_allow(tree)
        any_b, full_b = _block_classification(allow, 128)
        partial_dense, full_dense = _block_dense(bm)
        assert not (partial_dense & full_dense).any().item()
        assert torch.equal(partial_dense | full_dense, any_b)
        assert torch.equal(full_dense, full_b)
        tin, tout = meta.tok_tin.to(torch.long), meta.tok_tout.to(torch.long)

        def mask_mod(b, h, q_idx, kv_idx):
            t_q = tin[q_idx]
            return (q_idx >= kv_idx) & (t_q >= tin[kv_idx]) & (t_q < tout[kv_idx])

        ref_bm = torch_create_block_mask(mask_mod, 1, 1, 256, 256, device="cpu")
        assert all(torch.equal(a, b) for a, b in zip(_block_dense(ref_bm), (partial_dense, full_dense)))
        torch.manual_seed(3)
        q = torch.randn(1, 2, 256, 16)
        k = torch.randn(1, 1, 256, 16)
        v = torch.randn(1, 1, 256, 16)
        warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")
        flex_out = torch_flex_attention(q, k, v, block_mask=bm, enable_gqa=True).transpose(1, 2).contiguous()
        eager_out = eager_tree_attention_from_meta(q, k, v, meta)
        torch.testing.assert_close(flex_out, eager_out, atol=1e-6, rtol=1e-5)

    def test_dynamo_reuses_graph_across_topologies(self):
        def run_flex(q, k, v, block_mask):
            return torch_flex_attention(q, k, v, block_mask=block_mask, return_lse=False, kernel_options=None)

        torch._dynamo.reset()
        torch._dynamo.config.cache_size_limit = 128
        compiled = torch.compile(run_flex, dynamic=False, backend="eager")
        seq_len = 512
        torch.manual_seed(0)
        q = torch.randn(1, 2, seq_len, 32)
        k = torch.randn(1, 2, seq_len, 32)
        v = torch.randn(1, 2, seq_len, 32)
        bms = []
        for prompt_len, resp_len, kcount in [(100, 20, 4), (50, 30, 5), (120, 16, 3)]:
            leaves, labels = _make_grpo_leaves(prompt_len=prompt_len, k=kcount, resp_lens=[resp_len] * kcount)
            bms.append(build_tree_block_mask_from_meta(pack_samples_to_tree(leaves, labels, seq_len).tree_meta))
        before = counters["frames"]["ok"]
        warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")
        compiled(q, k, v, bms[0])
        after_first = counters["frames"]["ok"]
        assert after_first == before + 1
        for bm in bms[1:]:
            compiled(q, k, v, bm)
        assert counters["frames"]["ok"] == after_first


# ---------------------------------------------------------------------------
# 2. Pack equivalence: GRPO RL, agent RL, SFT reductions, MoE R3
# ---------------------------------------------------------------------------


class TestPackEquivalence:
    def test_single_turn_grpo_k8_rl_equivalence(self):
        leaves, labels = _make_grpo_leaves()
        advantages = [round(-0.8 + 0.2 * k, 3) for k in range(8)]
        ctx_lin, shifted_lin, adv_lin, lengths, total = _linear_pack(leaves, labels, advantages)
        logprobs_lin = _logprobs_for(_tiny_dense_model, ctx_lin, shifted_lin)
        delta = torch.where(torch.arange(total) % 2 == 0, -1.6, 0.4).view(1, -1)
        old_lp = (logprobs_lin + delta).masked_fill(shifted_lin == IGNORE_IDX, 0.0)
        valid = shifted_lin != IGNORE_IDX
        ratio = torch.exp((logprobs_lin - old_lp).clamp(-20.0, 20.0))
        assert (valid & (ratio < 0.8)).any() and (valid & (ratio > 1.2)).any()
        assert (valid & (ratio > 3.0) & (adv_lin < 0)).any()
        old_lp_samples, offset = [], 0
        for n in lengths:
            old_lp_samples.append(old_lp[0, offset : offset + n].clone())
            offset += n

        tree = _make_tree(leaves, labels, 128, advantages_list=advantages, rollout_logprobs_list=old_lp_samples)
        assert tree.compression_ratio > 2.5 and not tree.suggest_fallback
        ctx_tree = _make_level_ctx(tree, block_mask=build_tree_block_mask_from_meta(tree.tree_meta))
        logprobs_tree = _logprobs_for(_tiny_dense_model, ctx_tree, tree.shifted_labels)
        lin_vals, tree_vals = _mapped_logprob_values(logprobs_lin, shifted_lin, logprobs_tree, tree, lengths)
        assert lin_vals.numel() == tree_vals.numel()
        assert (lin_vals - tree_vals).abs().max().item() < 1e-5
        for b_idx, indices in enumerate(tree.sample_token_indices):
            assert torch.equal(tree.rollout_logprobs[0, indices], old_lp_samples[b_idx])
            expected_adv = adv_lin[0, sum(lengths[:b_idx]) : sum(lengths[: b_idx + 1])]
            assert torch.equal(tree.advantages[0, indices], expected_adv)
            assert torch.equal(
                tree.shifted_labels[0, indices], shifted_lin[0, sum(lengths[:b_idx]) : sum(lengths[: b_idx + 1])]
            )

        cfg = GRPOLossConfig(
            policy_loss_cfg=dict(loss_type="vanilla", cliprange_low=0.2, cliprange_high=0.2, clip_ratio_c=3.0),
            mode="eager",
        )

        def run_rl(ctx, shifted, adv, oldlp):
            model = _tiny_dense_model()
            loss_ctx = GRPOLossContext.build_batches(
                [cfg.build(data={"shifted_labels": shifted, "advantages": adv, "old_logprobs": oldlp}, device="cpu")]
            )[0]
            out = model(seq_ctx=ctx, loss_ctx={"lm": loss_ctx})
            out.loss.backward()
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
            return out.loss.detach(), grads

        loss_lin, grads_lin = run_rl(ctx_lin, shifted_lin, adv_lin, old_lp)
        loss_tree, grads_tree = run_rl(ctx_tree, tree.shifted_labels, tree.advantages, tree.rollout_logprobs)
        assert abs(loss_lin.item() - loss_tree.item()) < 1e-5
        assert _max_grad_diff(grads_lin, grads_tree) < 1e-5

    def test_three_turn_agent_tree_rl_equivalence(self):
        leaves, labels = _make_agent_leaves()
        # Single-owner trace masking: shared assistant prefix is supervised by only one leaf.
        labels_single = [list(lbl) for lbl in labels]
        # Rebuild explicit single-owner masks: leaves are ordered branch0/leaf0, branch0/leaf1, ...
        for branch in range(2):
            l0, l1 = branch * 2, branch * 2 + 1
            shared_len = 4 + branch
            start = 9
            for pos in range(start, start + shared_len):
                labels_single[l1][pos] = IGNORE_IDX
        advantages = [0.5, -0.25, 0.75, -0.5]
        ctx_lin, shifted_lin, adv_lin, lengths, total = _linear_pack(leaves, labels_single, advantages)
        logprobs_lin = _logprobs_for(_tiny_dense_model, ctx_lin, shifted_lin)
        delta = torch.where(torch.arange(total) % 2 == 0, -1.6, 0.4).view(1, -1)
        old_lp = (logprobs_lin + delta).masked_fill(shifted_lin == IGNORE_IDX, 0.0)
        old_lp_samples, offset = [], 0
        for n in lengths:
            old_lp_samples.append(old_lp[0, offset : offset + n].clone())
            offset += n
        tree = _make_tree(
            leaves, labels_single, 128, advantages_list=advantages, rollout_logprobs_list=old_lp_samples
        )
        assert tree.compression_ratio > 1.1
        assert torch.all(tree.loss_weight <= 1.0)
        ctx_tree = _make_level_ctx(tree, block_mask=build_tree_block_mask_from_meta(tree.tree_meta))
        logprobs_tree = _logprobs_for(_tiny_dense_model, ctx_tree, tree.shifted_labels)
        lin_vals, tree_vals = _mapped_logprob_values(logprobs_lin, shifted_lin, logprobs_tree, tree, lengths)
        assert (lin_vals - tree_vals).abs().max().item() < 1e-5
        cfg = GRPOLossConfig(
            policy_loss_cfg=dict(loss_type="vanilla", cliprange_low=0.2, cliprange_high=0.2, clip_ratio_c=3.0),
            mode="eager",
        )

        def run_rl(ctx, shifted, adv, oldlp):
            model = _tiny_dense_model()
            loss_ctx = GRPOLossContext.build_batches(
                [cfg.build(data={"shifted_labels": shifted, "advantages": adv, "old_logprobs": oldlp}, device="cpu")]
            )[0]
            out = model(seq_ctx=ctx, loss_ctx={"lm": loss_ctx})
            out.loss.backward()
            grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
            return out.loss.detach(), grads

        loss_lin, grads_lin = run_rl(ctx_lin, shifted_lin, adv_lin, old_lp)
        loss_tree, grads_tree = run_rl(ctx_tree, tree.shifted_labels, tree.advantages, tree.rollout_logprobs)
        assert abs(loss_lin.item() - loss_tree.item()) < 1e-5
        assert _max_grad_diff(grads_lin, grads_tree) < 1e-5

    @pytest.mark.parametrize("loss_reduction", ["token", "sample", "square"])
    def test_multiturn_sft_equivalence(self, loss_reduction):
        leaves, labels = _make_shared_sft_leaves()
        ctx_lin, shifted_lin, _, lengths, _ = _linear_pack(leaves, labels)
        tree = _make_tree(leaves, labels, 128, loss_reduction=loss_reduction)
        ctx_tree = _make_level_ctx(tree, block_mask=build_tree_block_mask_from_meta(tree.tree_meta))
        lin_weights = CELossConfig(mode="eager", loss_reduction=loss_reduction)._build_loss_weight(shifted_lin, ctx_lin)
        assert abs(tree.loss_weight.sum().item() - lin_weights.sum().item()) < 1e-5
        assert int((tree.shifted_labels != IGNORE_IDX).sum()) < int((shifted_lin != IGNORE_IDX).sum())
        assert torch.unique(tree.loss_weight[tree.shifted_labels != IGNORE_IDX]).numel() > 1
        logprobs_lin = _logprobs_for(_tiny_dense_model, ctx_lin, shifted_lin)
        logprobs_tree = _logprobs_for(_tiny_dense_model, ctx_tree, tree.shifted_labels)
        lin_vals, tree_vals = _mapped_logprob_values(logprobs_lin, shifted_lin, logprobs_tree, tree, lengths)
        assert (lin_vals - tree_vals).abs().max().item() < 1e-5
        loss_lin, grads_lin = _run_sft_step(
            _tiny_dense_model,
            ctx_lin,
            {"shifted_labels": shifted_lin, "seq_ctx": ctx_lin, "loss_reduction": loss_reduction},
        )
        loss_tree, grads_tree = _run_sft_step(
            _tiny_dense_model,
            ctx_tree,
            {"shifted_labels": tree.shifted_labels, "loss_weight": tree.loss_weight, "loss_reduction": loss_reduction},
        )
        assert abs(loss_lin.item() - loss_tree.item()) < 1e-5
        assert _max_grad_diff(grads_lin, grads_tree) < 1e-5

    def test_moe_r3_unshift_tree_alignment(self):
        leaves, labels = _make_shared_sft_leaves()
        num_layers, topk, n_experts = 2, 2, 4

        def expert_row(token: int) -> torch.Tensor:
            return torch.tensor(
                [[(token * 3 + layer + j) % n_experts for j in range(topk)] for layer in range(num_layers)],
                dtype=torch.long,
            )

        raw_experts = []
        for tokens in leaves:
            raw = torch.zeros((len(tokens), num_layers, topk), dtype=torch.long)
            for t in range(len(tokens) - 1):
                raw[t + 1] = expert_row(tokens[t])
            raw_experts.append(raw)
        tree = _make_tree(leaves, labels, 128, routed_experts_list=raw_experts)
        routed = tree.routed_experts
        assert routed is not None and routed.shape == (128, num_layers, topk)
        for b_idx, indices in enumerate(tree.sample_token_indices):
            assert torch.equal(routed[indices], raw_experts[b_idx][1:])
        # Shared-node R3 rows come from the first owner; tree_node_source points at the source token.
        src_sample, src_offset = tree.tree_node_source
        for node in range(tree.num_real_tokens):
            s_idx = int(src_sample[node].item())
            off = int(src_offset[node].item())
            assert torch.equal(routed[node], raw_experts[s_idx][1 + off])

    def test_rl_dual_supervision_forks_siblings_and_matches_linear(self):
        prompt = [1, 2, 3, 4]
        resp_a = [10, 11, 12]
        resp_b = [10, 11, 13]
        leaves = [prompt + resp_a, prompt + resp_b]
        labels = [
            [IGNORE_IDX] * len(prompt) + resp_a,
            [IGNORE_IDX] * len(prompt) + resp_b,
        ]
        advantages = [0.5, -0.5]
        # Both RL-mode triggers (advantages or rollout_logprobs) must fork instead of rejecting.
        for extra in (
            {"advantages_list": advantages},
            {"rollout_logprobs_list": [[0.0] * 6, [0.0] * 6]},
        ):
            tree = _make_tree(leaves, labels, 64, **extra)
            # Shared unsupervised prompt prefix (3 nodes) + 2 forked supervised branches x 3 nodes.
            assert tree.num_real_tokens == 9
            assert abs(tree.compression_ratio - 12.0 / 9.0) < 1e-6
            idx_a, idx_b = [indices.tolist() for indices in tree.sample_token_indices]
            assert idx_a[:3] == idx_b[:3]
            assert idx_a[3] != idx_b[3]
            assert idx_a[4] != idx_b[4] and idx_a[5] != idx_b[5]
            assert len(set(idx_a + idx_b)) == tree.num_real_tokens == 9
            real_weights = tree.loss_weight[0, : tree.num_real_tokens]
            assert set(real_weights.tolist()) == {0.0, 1.0}
            assert int((real_weights == 1.0).sum()) == 6
        # No node has multiple owners: total loss and gradients match the linear expansion.
        tree = _make_tree(leaves, labels, 64, advantages_list=advantages)
        ctx_lin, shifted_lin, _, _, _ = _linear_pack(leaves, labels, advantages)
        ctx_tree = _make_level_ctx(tree, block_mask=build_tree_block_mask_from_meta(tree.tree_meta))
        loss_lin, grads_lin = _run_sft_step(_tiny_dense_model, ctx_lin, {"shifted_labels": shifted_lin})
        loss_tree, grads_tree = _run_sft_step(
            _tiny_dense_model,
            ctx_tree,
            {"shifted_labels": tree.shifted_labels, "loss_weight": tree.loss_weight},
        )
        assert abs(loss_lin.item() - loss_tree.item()) < 1e-5
        assert _max_grad_diff(grads_lin, grads_tree) < 1e-5

    def test_qwen35_same_think_prefix_g8_fork_pack(self):
        prompt = list(range(3, 15))  # 12-token shared prompt
        leaves = []
        labels = []
        for idx in range(8):
            response = [20, 21] + [200 + idx * 10 + j for j in range(4)]
            leaves.append(prompt + response)
            labels.append([IGNORE_IDX] * len(prompt) + response)
        tree = _make_tree(leaves, labels, 128, advantages_list=[float(idx) for idx in range(8)])
        # 11 shared unsupervised prompt nodes + 8 forked branches x 6 supervised nodes.
        assert tree.num_real_tokens == 59
        linear_tokens = 8 * (len(prompt) + 6 - 1)
        assert abs(tree.compression_ratio - linear_tokens / 59.0) < 1e-6
        indices = [item.tolist() for item in tree.sample_token_indices]
        for item in indices[1:]:
            assert item[:11] == indices[0][:11]
        for pos in range(11, 17):
            assert len({item[pos] for item in indices}) == 8
        assert len({node for item in indices for node in item}) == 59
        assert tree.loss_weight[0, :59].max().item() == 1.0
        assert int((tree.loss_weight[0, :59] == 1.0).sum()) == 48

    def test_session_forest_masked_ancestor_deeper_fork(self):
        ancestor = [1, 2, 3, 4]
        trunk_owner = ancestor + [10, 11]
        branch_prefix = [20, 21]
        leaf_a = ancestor + branch_prefix + [30, 31]
        leaf_b = ancestor + branch_prefix + [30, 32]
        leaves = [trunk_owner, leaf_a, leaf_b]
        labels = [
            list(trunk_owner),
            [IGNORE_IDX] * len(ancestor) + [IGNORE_IDX] * len(branch_prefix) + [30, 31],
            [IGNORE_IDX] * len(ancestor) + [IGNORE_IDX] * len(branch_prefix) + [30, 32],
        ]
        tree = _make_tree(leaves, labels, 64, advantages_list=[0.3, -0.2, 0.1])
        idx0, idx1, idx2 = [item.tolist() for item in tree.sample_token_indices]
        assert tree.num_real_tokens == 10
        assert abs(tree.compression_ratio - 19.0 / 10.0) < 1e-6
        # Later branches mask the shared ancestor to -100 but still share its nodes with the owner.
        assert idx0[:4] == idx1[:4] == idx2[:4]
        # Later branches share a deeper prefix, then fork again at the next supervised token.
        assert idx1[:5] == idx2[:5]
        assert idx1[5] != idx2[5]
        assert idx1[6] != idx2[6]
        assert len(set(idx0 + idx1 + idx2)) == 10
        real_weights = tree.loss_weight[0, :10]
        assert set(real_weights.tolist()) == {0.0, 1.0}
        assert int((real_weights == 1.0).sum()) == 9

    def test_sft_shared_supervised_node_accumulates_weight(self):
        prompt = [1, 2, 3, 4]
        leaves = [prompt + [10, 11], prompt + [12, 13]]
        labels = [prompt + [10, 11], prompt + [12, 13]]
        tree = pack_samples_to_tree(leaves, labels, 128, loss_reduction="token")
        # Shared prompt token transitions are supervised in both leaves -> accumulated weight 2.
        assert tree.loss_weight.max().item() == 2.0
        sample_tree = pack_samples_to_tree(leaves, labels, 128, loss_reduction="sample")
        assert abs(sample_tree.loss_weight.sum().item() - 2.0) < 1e-5
        assert tree.compression_ratio > 1.0

    def test_xtuner_dense_model_tree_matches_linear(self):
        leaves, labels = _make_shared_sft_leaves()
        ctx_lin, shifted_lin, _, lengths, _ = _linear_pack(leaves, labels)
        tree = _make_tree(leaves, labels, 128)
        ctx_tree = _make_level_ctx(tree, block_mask=build_tree_block_mask_from_meta(tree.tree_meta))
        loss_lin, grads_lin = _run_sft_step(_tiny_dense_model, ctx_lin, {"shifted_labels": shifted_lin, "seq_ctx": ctx_lin})
        loss_tree, grads_tree = _run_sft_step(
            _tiny_dense_model, ctx_tree, {"shifted_labels": tree.shifted_labels, "loss_weight": tree.loss_weight}
        )
        assert abs(loss_lin.item() - loss_tree.item()) < 1e-5
        assert _max_grad_diff(grads_lin, grads_tree) < 1e-5
        logprobs_lin = _logprobs_for(_tiny_dense_model, ctx_lin, shifted_lin)
        logprobs_tree = _logprobs_for(_tiny_dense_model, ctx_tree, tree.shifted_labels)
        lin_vals, tree_vals = _mapped_logprob_values(logprobs_lin, shifted_lin, logprobs_tree, tree, lengths)
        assert (lin_vals - tree_vals).abs().max().item() < 1e-5

    def test_ignore_idx_non_default_initializes_unused_nodes(self):
        tokens = [[1, 2, 3, 4], [1, 2, 5, 6]]
        labels = [[-1, -1, 3, -1], [-1, -1, 5, -1]]
        tree = pack_samples_to_tree(tokens, labels, 16, ignore_idx=-1)
        assert tree.shifted_labels.shape == (1, 16)
        assert bool((tree.shifted_labels[0, tree.num_real_tokens :] == -1).all())
        # Transition t=1 (2->3/5) is supervised; transition t=0 (1->2) and t=2 (3->4/5->6) ignored.
        real = tree.shifted_labels[0, : tree.num_real_tokens]
        assert int((real != -1).sum()) == 2
        assert sorted(real[real != -1].tolist()) == [3, 5]
        assert int((tree.loss_weight[0, : tree.num_real_tokens] == 0).sum()) == tree.num_real_tokens - 2


# ---------------------------------------------------------------------------
# 3. Tree causal_conv1d boundary patch
# ---------------------------------------------------------------------------


def _tree_vs_linear_conv_grads(tree, activation: str = "silu", seed: int = 0):
    meta = tree.tree_meta
    dim = 8
    torch.manual_seed(seed)
    total = tree.input_ids.shape[1]
    x = torch.randn(1, total, dim)
    weight = torch.randn(dim, 4)
    bias = torch.randn(dim)
    sample_grads = [torch.randn(1, indices.numel(), dim) for indices in tree.sample_token_indices]
    tree_grad = torch.zeros(1, total, dim)
    for indices, sample_grad in zip(tree.sample_token_indices, sample_grads):
        tree_grad[0, indices] += sample_grad[0]
    x_tree, w_tree, b_tree = x.clone().requires_grad_(), weight.clone().requires_grad_(), bias.clone().requires_grad_()
    y_base = _conv1d_zero_state(x_tree, w_tree, b_tree, activation, meta.all_seg_cu_seqlens)
    y_tree = apply_tree_conv1d_boundary_patch(y_base, x_tree, w_tree, b_tree, activation, meta)
    loss_tree = (y_tree * tree_grad).sum()
    loss_tree.backward()
    x_lin, w_lin, b_lin = x.clone().requires_grad_(), weight.clone().requires_grad_(), bias.clone().requires_grad_()
    loss_lin = torch.zeros(())
    for indices, sample_grad in zip(tree.sample_token_indices, sample_grads):
        leaf_base = _conv1d_single(x_lin[0, indices].unsqueeze(0), w_lin, b_lin, activation)
        loss_lin = loss_lin + (leaf_base * sample_grad).sum()
    loss_lin.backward()
    return x_tree, w_tree, b_tree, y_tree, x_lin, w_lin, b_lin, loss_tree, loss_lin


class TestTreeConvBoundaryPatch:
    @pytest.mark.parametrize(
        "builder",
        [_make_branch_length_leaves, _make_short_branch_leaves, _make_agent_leaves],
        ids=["seg_lens_1_2_3_10", "consecutive_one_token", "agent"],
    )
    @pytest.mark.parametrize("activation", ["silu", "swish"])
    def test_forward_backward_matches_linear(self, builder, activation):
        leaves, labels = builder()
        tree = _make_tree(leaves, labels, pack_max_length=256)
        x_tree, w_tree, b_tree, y_tree, x_lin, w_lin, b_lin, loss_tree, loss_lin = _tree_vs_linear_conv_grads(
            tree, activation=activation
        )
        assert abs(loss_tree.item() - loss_lin.item()) < 1e-5
        for indices in tree.sample_token_indices:
            y_leaf = _conv1d_single(x_tree.detach()[0, indices].unsqueeze(0), w_tree.detach(), b_tree.detach(), activation)
            assert (y_tree.detach()[0, indices] - y_leaf[0]).abs().max().item() < 1e-5
        assert torch.isfinite(y_tree).all()
        assert (x_tree.grad - x_lin.grad).abs().max().item() < 1e-5
        assert (w_tree.grad - w_lin.grad).abs().max().item() < 1e-5
        assert (b_tree.grad - b_lin.grad).abs().max().item() < 1e-5

    def test_empty_patch_returns_base(self):
        tokens = list(range(3, 23))
        tree = _make_tree([tokens], [[IGNORE_IDX] * len(tokens)], pack_max_length=128)
        meta = tree.tree_meta
        assert meta.conv_patch_pos.numel() == 0
        x = torch.randn(1, 128, 4)
        y_base = torch.randn(1, 128, 4)
        assert apply_tree_conv1d_boundary_patch(y_base, x, torch.randn(4, 4), None, "silu", meta) is y_base

    def test_ste_round_weight_dtype_matches_kda_contract(self):
        leaves, labels = _make_branch_length_leaves()
        tree = _make_tree(leaves, labels, pack_max_length=256)
        meta = tree.tree_meta
        total = tree.input_ids.shape[1]
        dim = 4
        torch.manual_seed(5)
        x = torch.randn(1, total, dim, dtype=torch.bfloat16)
        weight = torch.randn(dim, 4, dtype=torch.float32)
        bias = torch.randn(dim, dtype=torch.float32)
        x_tree, w_tree, b_tree = x.clone().requires_grad_(), weight.clone().requires_grad_(), bias.clone().requires_grad_()
        w_base = w_tree + (w_tree.to(x.dtype).to(torch.float32) - w_tree).detach()
        b_base = b_tree + (b_tree.to(x.dtype).to(torch.float32) - b_tree).detach()
        y_base = _conv1d_zero_state(x_tree.float(), w_base, b_base, "silu", meta.all_seg_cu_seqlens)
        y_tree = apply_tree_conv1d_boundary_patch(
            y_base.to(x.dtype), x_tree, w_tree, b_tree, "silu", meta, round_weight_dtype=True
        )
        y_tree.float().pow(2).sum().backward()
        w_eff, b_eff = weight.clone().requires_grad_(), bias.clone().requires_grad_()
        w_ste = w_eff + (w_eff.to(x.dtype).to(torch.float32) - w_eff).detach()
        b_ste = b_eff + (b_eff.to(x.dtype).to(torch.float32) - b_eff).detach()
        y_base_ref = _conv1d_zero_state(x.float(), w_ste, b_ste, "silu", meta.all_seg_cu_seqlens)
        x_aug = F.pad(x[0].float(), (0, 0, 0, 1))
        win = meta.conv_patch_win
        x_win = x_aug[torch.where(win >= 0, win, torch.full_like(win, total))]
        acc = torch.einsum("mwd,dw->md", x_win, w_ste) + b_ste.unsqueeze(0)
        y_patch_ref = F.silu(acc).to(x.dtype)
        idx = meta.conv_patch_pos.view(1, -1, 1).expand(1, -1, dim)
        y_ref = y_base_ref.to(x.dtype).scatter(1, idx, y_patch_ref.unsqueeze(0))
        assert torch.equal(y_tree.detach(), y_ref.detach())
        y_ref.float().pow(2).sum().backward()
        assert w_tree.grad is not None and w_tree.grad.dtype == torch.float32
        assert b_tree.grad is not None and b_tree.grad.dtype == torch.float32
        torch.testing.assert_close(w_tree.grad, w_eff.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b_tree.grad, b_eff.grad, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. Cross-fork KPool tables + torch reference
# ---------------------------------------------------------------------------


def _make_linear_ctx_from_leaves(leaves):
    ids: list[int] = []
    positions: list[int] = []
    cu = [0]
    for tokens in leaves:
        n = len(tokens) - 1
        ids.extend(tokens[:-1])
        positions.extend(range(n))
        cu.append(cu[-1] + n)
    cu_t = torch.tensor(cu, dtype=torch.int32)
    max_len = max(cu[i + 1] - cu[i] for i in range(len(cu) - 1))
    return SequenceContext(
        input_ids=torch.tensor(ids, dtype=torch.long).view(1, -1),
        cu_seq_lens_q=cu_t,
        cu_seq_lens_k=cu_t,
        max_length_q=max_len,
        max_length_k=max_len,
        device="cpu",
        position_ids=torch.tensor(positions, dtype=torch.long).view(1, -1),
    )


def _check_kpool_tree_matches_linear(prefix_len: int, seed: int = 0):
    resp_lens = [3, 5, 6, 7, 9]
    leaves, labels = _make_grpo_leaves(prompt_len=prefix_len + 1, k=len(resp_lens), resp_lens=resp_lens, seed=seed)
    tree = _make_tree(leaves, labels, pack_max_length=256)
    meta = tree.tree_meta
    ctx_tree = _make_level_ctx(tree)
    ctx_lin = _make_linear_ctx_from_leaves(leaves)
    torch.manual_seed(100 + seed)
    index_head_dim, index_n_heads, index_kpool, index_topk = 16, 2, 4, 32
    total_tree = tree.input_ids.shape[1]
    q_tree = torch.randn(1, total_tree, index_n_heads, index_head_dim)
    k_tree = torch.randn(1, total_tree, index_head_dim)
    gate_tree = torch.randn(1, total_tree, index_head_dim)
    w_tree = torch.randn(1, total_tree, index_n_heads)
    kpool_ape = torch.randn(index_kpool, index_head_dim)
    sample_indices = tree.sample_token_indices
    q_lin = _linearize(q_tree, sample_indices)
    k_lin = _linearize(k_tree, sample_indices)
    gate_lin = _linearize(gate_tree, sample_indices)
    w_lin = _linearize(w_tree, sample_indices)
    common = dict(
        index_head_dim=index_head_dim,
        index_topk=index_topk,
        index_kpool=index_kpool,
        always_select_tail=True,
        alignment=64,
    )
    out_tree = torch_kpool_topk_indices(q_tree, k_tree, gate_tree, w_tree, kpool_ape, ctx_tree, **common)
    out_lin = torch_kpool_topk_indices(q_lin, k_lin, gate_lin, w_lin, kpool_ape, ctx_lin, **common)
    pk_tree, _, _ = build_pools(k_tree[0], gate_tree[0], kpool_ape, ctx_tree, index_kpool=index_kpool)
    pk_lin, _, _ = build_pools(k_lin[0], gate_lin[0], kpool_ape, ctx_lin, index_kpool=index_kpool)
    km = meta.kpool_meta
    assert km is not None
    pool_end_to_id = {int(t): idx for idx, t in enumerate(km.pool_end_tok.tolist())}
    doc_pool_starts, pool_acc = [], 0
    for tokens in leaves:
        doc_pool_starts.append(pool_acc)
        pool_acc += (len(tokens) - 1 + index_kpool - 1) // index_kpool
    for b, indices in enumerate(sample_indices):
        n = indices.numel()
        for m in range(n // index_kpool):
            anchor = int(indices[index_kpool * m + index_kpool - 1].item())
            torch.testing.assert_close(pk_tree[pool_end_to_id[anchor]], pk_lin[doc_pool_starts[b] + m], atol=1e-6, rtol=1e-6)
    mapping, offsets = _linear_to_tree_mapping(sample_indices)
    for b, indices in enumerate(sample_indices):
        for t in range(indices.numel()):
            tree_pos, lin_pos = int(indices[t].item()), offsets[b] + t
            lin_row = out_lin[lin_pos, 0].to(torch.long)
            mapped = torch.where(lin_row >= 0, mapping[lin_row.clamp(min=0)], torch.full_like(lin_row, -1))
            assert torch.equal(out_tree[tree_pos, 0].to(torch.long), mapped)
    for p in range(tree.num_real_tokens, total_tree):
        row = out_tree[p, 0]
        assert (row[:index_topk] == -1).all()
        assert row[index_topk : index_topk + index_kpool - 1].tolist() == [p, -1, -1]
    assert out_tree.ge(0).any(dim=-1).all()
    return meta, tree


class TestKPoolTree:
    @pytest.mark.parametrize("prefix_mod", [0, 1, 2, 3])
    def test_tree_prefix_len_mod4_matches_linear(self, prefix_mod):
        meta, tree = _check_kpool_tree_matches_linear(prefix_len=5 + prefix_mod, seed=prefix_mod)
        km = meta.kpool_meta
        assert km is not None and km.tail_tokens.shape == (meta.num_tokens, 3)
        parent = _parent_map_from_tree(tree)
        for node in range(meta.num_real_tokens):
            depth = int(tree.position_ids[0, node].item())
            tail_count = (depth + 1) % 4
            row = km.tail_tokens[node].tolist()
            if tail_count == 0:
                assert row == [-1, -1, -1]
            else:
                expected = [node]
                cur = node
                for _ in range(tail_count - 1):
                    cur = parent[cur]
                    expected.append(cur)
                expected.reverse()
                expected += [-1] * (3 - tail_count)
                assert row == expected

    def test_tree_kpool_balance_sp_guard(self):
        leaves, labels = _make_grpo_leaves(prompt_len=6, k=2, seed=4)
        tree = _make_tree(leaves, labels, pack_max_length=128)
        ctx = _make_level_ctx(tree)
        total = tree.input_ids.shape[1]
        args = (
            torch.randn(1, total, 2, 8),
            torch.randn(1, total, 8),
            torch.randn(1, total, 8),
            torch.randn(1, total, 2),
            torch.randn(4, 8),
            ctx,
        )
        kwargs = dict(index_head_dim=8, index_topk=16, index_kpool=4, alignment=64)
        with pytest.raises(NotImplementedError, match="balance_sp"):
            torch_kpool_topk_indices(*args, balance_sp=True, **kwargs)
        with pytest.raises(NotImplementedError, match="balance_sp"):
            kpool_topk_indices(*args, balance_sp=True, **kwargs)

    def test_tree_kpool_rejects_custom_build_pools(self):
        leaves, labels = _make_grpo_leaves(prompt_len=6, k=2, seed=4)
        tree = _make_tree(leaves, labels, pack_max_length=128)
        ctx = _make_level_ctx(tree)
        total = tree.input_ids.shape[1]
        args = (
            torch.randn(1, total, 2, 8),
            torch.randn(1, total, 8),
            torch.randn(1, total, 8),
            torch.randn(1, total, 2),
            torch.randn(4, 8),
            ctx,
        )

        def custom_build_pools(*_args: object, **_kwargs: object):
            raise AssertionError("custom build_pools_fn must not run for tree_meta")

        with pytest.raises(NotImplementedError, match="native build_pools"):
            kpool_topk_indices(
                *args,
                index_head_dim=8,
                index_topk=16,
                index_kpool=4,
                alignment=64,
                build_pools_fn=custom_build_pools,
            )


# ---------------------------------------------------------------------------
# 5. SequenceContext tree metadata cat / split / to / mask
# ---------------------------------------------------------------------------


class TestSequenceContextTreeMeta:
    def test_cpu_to_keeps_block_mask_none_and_copy_preserves_fields(self):
        leaves, labels = _make_grpo_leaves(prompt_len=6, k=3, seed=21)
        tree = _make_tree(leaves, labels, pack_max_length=128)
        ctx = _make_level_ctx(tree)
        assert ctx.block_mask is None
        moved = ctx.to("cpu")
        assert moved.block_mask is None
        assert moved.tree_meta is not None
        copied = moved.copy()
        assert copied.tree_meta is moved.tree_meta
        assert copied.block_mask is None
        assert "tree_meta" in moved.data and "block_mask" in moved.data and "tree_attn_area" in moved.data
        assert "subtree_end" not in moved.data

    def test_cat_merges_metadata_and_keeps_block_mask_none_on_cpu(self):
        leaves_a, labels_a = _make_grpo_leaves(prompt_len=7, k=3, resp_lens=[2, 4, 5], seed=31)
        leaves_b, labels_b = _make_agent_leaves(seed=32)
        tree_a = _make_tree(leaves_a, labels_a, pack_max_length=128)
        tree_b = _make_tree(leaves_b, labels_b, pack_max_length=256)
        ctx_a = _make_level_ctx(tree_a)
        ctx_b = _make_level_ctx(tree_b)
        ctx_a.block_mask = build_tree_block_mask_from_meta(tree_a.tree_meta)
        merged = SequenceContext.cat([ctx_a, ctx_b])
        meta_a, meta_b, meta = tree_a.tree_meta, tree_b.tree_meta, merged.tree_meta
        len_a = tree_a.input_ids.shape[1]
        total = len_a + tree_b.input_ids.shape[1]
        assert meta.num_tokens == total
        assert meta.num_segments == meta_a.num_segments + meta_b.num_segments
        assert meta.num_padding == meta_a.num_padding + meta_b.num_padding
        assert meta.num_real_tokens == meta_a.num_real_tokens + meta_b.num_real_tokens
        assert merged.block_mask is None
        allow_expected = torch.zeros(total, total, dtype=torch.bool)
        allow_expected[:len_a, :len_a] = _oracle_allow(tree_a)
        allow_expected[len_a:, len_a:] = _oracle_allow(tree_b)
        assert torch.equal(_dense_allow_from_meta(meta), allow_expected)
        expected_pos = torch.cat([meta_a.conv_patch_pos, meta_b.conv_patch_pos + len_a])
        assert torch.equal(meta.conv_patch_pos, expected_pos)
        expected_win_b = torch.where(meta_b.conv_patch_win >= 0, meta_b.conv_patch_win + len_a, meta_b.conv_patch_win)
        assert torch.equal(meta.conv_patch_win, torch.cat([meta_a.conv_patch_win, expected_win_b]))
        km_a, km_b, km = meta_a.kpool_meta, meta_b.kpool_meta, meta.kpool_meta
        p_a = km_a.pool_index.shape[0]
        assert torch.equal(km.pool_index[p_a:], km_b.pool_index + len_a)
        assert torch.equal(km.pool_tin[p_a:], km_b.pool_tin + meta_a.num_segments)
        assert km.seg_tok_start[meta_a.num_segments :] == tuple(s + len_a for s in km_b.seg_tok_start)
        direct = TreeAttentionMeta.cat([meta_a, meta_b])
        assert torch.equal(direct.tok_tin, meta.tok_tin)
        assert torch.equal(direct.conv_patch_win, meta.conv_patch_win)

    def test_mask_handles_middle_padding_from_cat(self):
        leaves_a = [[1, 2, 3, 10, 11], [1, 2, 3, 12, 13]]
        labels_a = [[IGNORE_IDX] * 3 + [10, 11], [IGNORE_IDX] * 3 + [12, 13]]
        leaves_b = [[20, 21, 22, 30, 31, 32]]
        labels_b = [[IGNORE_IDX] * 3 + [30, 31, 32]]
        tree_a = _make_tree(leaves_a, labels_a, pack_max_length=128)
        tree_b = _make_tree(leaves_b, labels_b, pack_max_length=128)
        ctx_a, ctx_b = _make_level_ctx(tree_a), _make_level_ctx(tree_b)
        assert ctx_a.num_padding > 0 and ctx_b.num_padding > 0
        merged = SequenceContext.cat([ctx_a, ctx_b])
        mask = merged.mask
        assert mask.shape == (1, 256)
        expected = torch.zeros(1, 256, dtype=torch.bool)
        expected[0, : tree_a.num_real_tokens] = True
        expected[0, 128 : 128 + tree_b.num_real_tokens] = True
        assert torch.equal(mask, expected)
        assert int(mask.sum()) == tree_a.num_real_tokens + tree_b.num_real_tokens
        # Legacy linear suffix check is intentionally disabled for tree contexts.
        assert not bool(mask[0, 128 - 1]) and not bool(mask[0, 255])

    @pytest.mark.parametrize("sp_size", [2, 3])
    def test_split_preserves_global_meta_and_pads_tail(self, monkeypatch, sp_size):
        leaves, labels = _make_grpo_leaves(prompt_len=6, k=3, seed=41)
        tree = _make_tree(leaves, labels, pack_max_length=128)
        meta = tree.tree_meta
        padded_len = ((128 + sp_size - 1) // sp_size) * sp_size
        new_padding = padded_len - 128
        collected = []
        for rank in range(sp_size):
            monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group, r=rank: r)
            mesh = Mock()
            mesh.size.return_value = sp_size
            mesh.get_local_rank.return_value = rank
            ctx = _make_level_ctx(tree).to("cpu")
            global_bm = ctx.block_mask
            assert global_bm is None
            shard = ctx.split(mesh)
            assert shard.tree_meta is not None
            assert shard.tree_meta.num_tokens == padded_len
            assert shard.tree_meta.num_padding == meta.num_padding + new_padding
            assert shard.block_mask is None
            shard_mask = shard.mask
            local_len = padded_len // sp_size
            expected_mask = (shard.tree_meta.tok_tin < shard.tree_meta.num_segments).unsqueeze(0)[
                :, rank * local_len : (rank + 1) * local_len
            ]
            assert torch.equal(shard_mask, expected_mask)
            cu = shard.tree_meta.all_seg_cu_seqlens.tolist()
            assert cu[0] == 0 and cu[-1] == padded_len
            allow = _dense_allow_from_meta(shard.tree_meta)
            expected_allow = torch.zeros(padded_len, padded_len, dtype=torch.bool)
            expected_allow[:128, :128] = _oracle_allow(tree)
            for p in range(128, padded_len):
                expected_allow[p, p] = True
            assert torch.equal(allow, expected_allow)
            collected.append(shard.input_ids)
        assert torch.equal(torch.cat(collected, dim=1)[:, :128], tree.input_ids)

    def test_cat_rejects_mixed_tree_and_linear(self):
        leaves, labels = _make_grpo_leaves(prompt_len=5, k=2, seed=51)
        tree_ctx = _make_level_ctx(_make_tree(leaves, labels, pack_max_length=128))
        linear_ctx = SequenceContext.from_input_ids((torch.tensor([[1, 2, 3]]),), device="cpu")
        with pytest.raises(ValueError, match="tree-packed and non-tree"):
            SequenceContext.cat([tree_ctx, linear_ctx])


# ---------------------------------------------------------------------------
# 6. Level dispatch + GDN/KDA/MHA guards
# ---------------------------------------------------------------------------


def _fake_recurrence_chunk_fn(
    q, k, v, g, beta, initial_state=None, output_final_state=False, cu_seqlens=None, cu_seqlens_cpu=None, **kwargs
):
    assert kwargs.get("flag") is True
    qf, kf, vf, gf, bf = q.float(), k.float(), v.float(), g.float(), beta.float()
    heads, key_dim = qf.shape[2], qf.shape[-1]
    value_dim = vf.shape[-1]
    cu = cu_seqlens.tolist()
    seg_outs, final_states = [], []
    for seg in range(len(cu) - 1):
        lo, hi = cu[seg], cu[seg + 1]
        state = (
            initial_state[seg].float()
            if initial_state is not None
            else torch.zeros(heads, key_dim, value_dim, dtype=torch.float32, device=qf.device)
        )
        outs = []
        for pos in range(lo, hi):
            state = state * torch.exp(gf[0, pos]).view(heads, 1, 1)
            state = state + kf[0, pos].unsqueeze(-1) * vf[0, pos].unsqueeze(-2)
            outs.append(torch.einsum("hk,hkv->hv", qf[0, pos], state) * bf[0, pos].unsqueeze(-1))
        seg_outs.append(torch.stack(outs, dim=0))
        final_states.append(state)
    out = torch.cat(seg_outs, dim=0).unsqueeze(0)
    final_state = torch.stack(final_states, dim=0) if output_final_state else None
    return out.to(q.dtype), final_state


class TestTreeChunkLinearAttn:
    def test_level_dispatch_matches_linear_with_grads(self):
        leaves, labels = _make_grpo_leaves(prompt_len=8, k=4, resp_lens=[2, 1, 4, 3], seed=61)
        tree = _make_tree(leaves, labels, pack_max_length=128)
        meta = tree.tree_meta
        torch.manual_seed(6)
        total, heads, dim = tree.input_ids.shape[1], 2, 4
        q_base = torch.randn(1, total, heads, dim) * 0.1
        k_base = torch.randn(1, total, heads, dim) * 0.1
        v_base = torch.randn(1, total, heads, dim) * 0.1
        g_base, beta_base = -torch.rand(1, total, heads), torch.rand(1, total, heads)
        q, k, v, g, beta = [x.clone().requires_grad_() for x in (q_base, k_base, v_base, g_base, beta_base)]
        out_tree = tree_chunk_linear_attn(q, k, v, g=g, beta=beta, meta=meta, chunk_fn=_fake_recurrence_chunk_fn, flag=True)
        assert (out_tree[:, tree.num_real_tokens :] == 0).all()
        grad_out = torch.randn_like(out_tree)
        tree_grad = torch.zeros_like(out_tree)
        for indices in tree.sample_token_indices:
            tree_grad[:, indices] += grad_out[:, indices]
        (out_tree * tree_grad).sum().backward()
        q_l, k_l, v_l, g_l, beta_l = [x.clone().requires_grad_() for x in (q_base, k_base, v_base, g_base, beta_base)]
        loss_lin = torch.zeros(())
        for indices in tree.sample_token_indices:
            seg_out, _ = _fake_recurrence_chunk_fn(
                q_l[:, indices],
                k_l[:, indices],
                v_l[:, indices],
                g_l[:, indices],
                beta_l[:, indices],
                cu_seqlens=torch.tensor([0, indices.numel()], dtype=torch.int32),
                flag=True,
            )
            loss_lin = loss_lin + (seg_out * grad_out[:, indices]).sum()
        loss_lin.backward()
        for grad, ref in [(q.grad, q_l.grad), (k.grad, k_l.grad), (v.grad, v_l.grad), (g.grad, g_l.grad), (beta.grad, beta_l.grad)]:
            assert (grad - ref).abs().max().item() < 1e-5

    def test_rejects_fla_use_tma(self, monkeypatch):
        leaves, labels = _make_grpo_leaves(prompt_len=4, k=2, seed=62)
        tree = _make_tree(leaves, labels, pack_max_length=128)
        meta = tree.tree_meta
        monkeypatch.setenv("FLA_USE_TMA", "1")
        q = torch.zeros(1, tree.input_ids.shape[1], 1, 2)
        with pytest.raises(RuntimeError, match="FLA_USE_TMA"):
            tree_chunk_linear_attn(q, q, q, g=q.squeeze(-1), beta=q.squeeze(-1), meta=meta, chunk_fn=_fake_recurrence_chunk_fn, flag=True)


class TestTreeGuards:
    def test_gdn_block_mask_only_requires_tree_meta(self):
        layer = GatedDeltaNet(
            hidden_size=32,
            num_value_heads=2,
            num_key_heads=2,
            key_head_dim=8,
            value_head_dim=8,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        )
        ctx = SequenceContext.from_input_ids((torch.zeros(1, 4, dtype=torch.long),), device="cpu")
        ctx.block_mask = object()
        with pytest.raises(ValueError, match="tree_meta") as exc_info:
            layer(torch.zeros(1, 4, 32), ctx)
        assert isinstance(exc_info.value, NotImplementedError)
        assert "GatedDeltaNet" in str(exc_info.value)

    def test_plain_mla_forward_rejects_tree_meta(self):
        from xtuner.v1.module.attention.mla import MultiLatentAttention

        leaves, labels = _make_grpo_leaves(prompt_len=4, k=2, seed=70)
        tree = _make_tree(leaves, labels, pack_max_length=128)
        ctx = _make_level_ctx(tree)
        mla = object.__new__(MultiLatentAttention)
        with pytest.raises(NotImplementedError, match="MultiLatentAttention"):
            MultiLatentAttention.forward(
                mla,
                torch.zeros(1, 4, 4),
                (torch.zeros(1, 4, 4), torch.zeros(1, 4, 4)),
                ctx,
            )
        with pytest.raises(NotImplementedError, match="MultiLatentAttention"):
            MultiLatentAttention.forward_training(
                mla,
                torch.zeros(1, 4, 4),
                (torch.zeros(1, 4, 4), torch.zeros(1, 4, 4)),
                ctx,
            )

    def test_kda_fla_sp_rejects_tree_meta(self):
        layer = KimiDeltaAttention(
            hidden_size=16,
            num_heads=2,
            head_dim=8,
            conv_kernel_size=4,
            gate_lower_bound=-5.0,
            rms_norm_eps=1e-5,
            sp_impl="fla",
        )
        leaves, labels = _make_grpo_leaves(prompt_len=4, k=2, seed=71)
        tree = _make_tree(leaves, labels, pack_max_length=128)
        ctx = _make_level_ctx(tree)
        mesh = Mock()
        mesh.size.return_value = 2
        ctx.sequence_parallel_mesh = mesh
        with pytest.raises(NotImplementedError, match="ulysses"):
            layer(torch.zeros(1, 8, 16), ctx)

    def test_mha_guard_materializes_missing_block_mask(self):
        model = _tiny_dense_model(seed=11)
        leaves, labels = _make_grpo_leaves(prompt_len=6, k=3, resp_lens=[2, 3, 4], seed=0)
        tree = _make_tree(leaves, labels, pack_max_length=128)
        ctx = _make_level_ctx(tree)
        assert ctx.block_mask is None
        loss_ctx = LogProbContext.build_batches(
            [LogProbConfig(mode="eager").build({"shifted_labels": tree.shifted_labels}, device="cpu")]
        )[0]
        warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")
        out = model(seq_ctx=ctx, loss_ctx={"lm": loss_ctx})
        assert ctx.block_mask is not None
        assert ctx.block_mask.seq_lengths == (128, 128)
        assert torch.isfinite(out["loss"]).all()

    def test_liger_rejects_precomputed_loss_weight(self):
        shifted = torch.tensor([[1, 2, -100]], dtype=torch.long)
        weight = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
        with pytest.raises(ValueError, match="liger"):
            CELossConfig(mode="liger").build({"shifted_labels": shifted, "loss_weight": weight}, device="cpu")
        ctx = CELossConfig(mode="eager").build({"shifted_labels": shifted, "loss_weight": weight}, device="cpu")
        assert ctx is not None and torch.equal(ctx.loss_kwargs.loss_weight, weight)

    def test_legacy_dfs_api_removed(self):
        with pytest.raises(TypeError):
            pack_samples_to_tree([[1, 2, 3]], [[-100, 2, 3]], 16, layout="dfs")  # type: ignore[call-arg]
        import xtuner.v1.ops.tree_packing as tree_packing

        assert not hasattr(tree_packing, "build_tree_block_mask_fast")
        assert not hasattr(tree_packing, "eager_tree_attention")
        assert not hasattr(SequenceContext, "subtree_end")


# ---------------------------------------------------------------------------
# 7. 2-D LPT balancer + attention backend guards
# ---------------------------------------------------------------------------


class TestAttentionBackendGuards:
    def _bm(self):
        tree = pack_samples_to_tree([[1, 2, 3, 10, 11]], [[IGNORE_IDX] * 3 + [10, 11]], 128)
        return tree, build_tree_block_mask_from_meta(tree.tree_meta)

    def test_precomputed_block_mask_returns_and_guards(self):
        warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")
        tree, bm = self._bm()
        q = torch.randn(1, 2, 128, 16)
        k = torch.randn(1, 2, 128, 16)
        v = torch.randn(1, 2, 128, 16)
        out = flex_attention(q, k, v, cu_seqlens_q=None, block_mask=bm)
        assert out["softmax_lse"] is None
        torch.testing.assert_close(
            out["raw_output"], eager_tree_attention_from_meta(q, k, v, tree.tree_meta), atol=1e-6, rtol=1e-5
        )
        out_lse = flex_attention(q, k, v, cu_seqlens_q=None, block_mask=bm, return_lse=True)
        assert out_lse["softmax_lse"] is not None and out_lse["softmax_lse"].shape == (1, 2, 128)
        with pytest.raises(NotImplementedError):
            flex_attention(q, k, v, cu_seqlens_q=None, block_mask=bm, window_size=(4, 4))
        with pytest.raises(NotImplementedError):
            eager_attention(q, k, v, cu_seqlens_q=None, softmax_scale=0.25, block_mask=bm)
        with pytest.raises(NotImplementedError):
            flash_attention(q, k, v, block_mask=bm)

    def test_tree_block_mask_does_not_set_rows_guaranteed_safe(self, monkeypatch):
        warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")
        tree, bm = self._bm()
        q = torch.randn(1, 2, 128, 16)
        k = torch.randn(1, 2, 128, 16)
        v = torch.randn(1, 2, 128, 16)
        captured: dict[str, object] = {}

        def fake_compile_friendly(q_, k_, v_, block_mask, score_mod=None, enable_gqa=False, scale=None, return_lse=False, kernel_options=None):
            captured["kernel_options"] = kernel_options
            return torch_flex_attention(
                q_, k_, v_, block_mask=block_mask, score_mod=score_mod, scale=scale,
                enable_gqa=enable_gqa, return_lse=return_lse, kernel_options=kernel_options,
            )

        monkeypatch.setattr(attn_imp, "compile_friendly_flex_attention", fake_compile_friendly)
        out = flex_attention(q, k, v, cu_seqlens_q=None, block_mask=bm)
        assert captured["kernel_options"] is None
        torch.testing.assert_close(
            out["raw_output"], eager_tree_attention_from_meta(q, k, v, tree.tree_meta), atol=1e-6, rtol=1e-5
        )

    def test_mha_flash_attention_dispatches_linear_fa3_tree_flex(self, monkeypatch):
        import xtuner.v1.module.attention.mha as mha_module

        calls: list[tuple[str, bool]] = []

        def fake_get_attn_impl_fn(impl):
            def fake_attn(q, k, v, **kwargs):
                calls.append((impl, kwargs.get("block_mask") is not None))
                return {"raw_output": q.transpose(1, 2).contiguous(), "softmax_lse": None}

            return fake_attn

        monkeypatch.setattr(mha_module, "get_attn_impl_fn", fake_get_attn_impl_fn)
        torch.manual_seed(0)
        cfg = Qwen3DenseConfig(
            vocab_size=64,
            max_position_embeddings=512,
            eos_token_id=2,
            bos_token_id=1,
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            tie_word_embeddings=False,
            rope_parameters_cfg=RopeParametersConfig(rope_theta=10000.0),
            attention=MHAConfig(
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                qk_norm=True,
                attn_impl="flash_attention",
            ),
            compile_cfg=False,
        )
        model = cfg.build()
        model.init_weights()
        attn = next(iter(model.layers.values())).self_attn
        assert attn.attn_impl == "flash_attention"
        assert attn._tree_attn_impl_func is not None

        leaves, labels = _make_grpo_leaves(prompt_len=6, k=2, resp_lens=[2, 3], seed=0)
        ctx_lin, shifted_lin, _, _, _ = _linear_pack(leaves, labels)
        ctx_lin.block_mask = None
        tree = _make_tree(leaves, labels, 64, advantages_list=[0.5, -0.5])
        ctx_tree = _make_level_ctx(tree)
        assert ctx_tree.tree_meta is not None and ctx_tree.block_mask is None

        def run_forward(ctx, shifted):
            loss_ctx = LogProbConfig(mode="eager").build({"shifted_labels": shifted}, device="cpu")
            loss_ctx = LogProbContext.build_batches([loss_ctx])[0]
            with torch.no_grad():
                model(seq_ctx=ctx, loss_ctx={"lm": loss_ctx})

        calls.clear()
        run_forward(ctx_lin, shifted_lin)
        assert calls
        assert all(impl == "flash_attention" and not has_mask for impl, has_mask in calls)
        calls.clear()
        run_forward(ctx_tree, tree.shifted_labels)
        assert ctx_tree.block_mask is not None
        assert calls
        assert all(impl == "flex_attention" and has_mask for impl, has_mask in calls)

    def test_flex_tree_runs_inside_fullgraph_compile(self):
        torch._dynamo.reset()
        warnings.filterwarnings("ignore", message="flex_attention called without torch.compile")
        tree, bm = self._bm()
        q = torch.randn(1, 2, 128, 16)
        k = torch.randn(1, 2, 128, 16)
        v = torch.randn(1, 2, 128, 16)

        def fn(q_, k_, v_):
            return flex_attention(q_, k_, v_, cu_seqlens_q=None, block_mask=bm)["raw_output"]

        compiled = torch.compile(fn, fullgraph=True, dynamic=False, backend="eager")
        torch.testing.assert_close(
            compiled(q, k, v), eager_tree_attention_from_meta(q, k, v, tree.tree_meta), atol=1e-6, rtol=1e-5
        )


# ---------------------------------------------------------------------------
# 8. Compressed radix-segment vectorization edge cases
# ---------------------------------------------------------------------------


def _assert_kpool_matches_oracle(tree, index_kpool: int) -> None:
    meta = tree.tree_meta
    km = meta.kpool_meta
    assert km is not None and km.index_kpool == index_kpool
    pack_len = int(tree.input_ids.shape[1])
    num_real = tree.num_real_tokens
    parent = _parent_map_from_tree(tree)
    depths = tree.position_ids[0, :num_real].tolist()

    anchors: list[int] = []
    rows: list[list[int]] = []
    for pidx in range(num_real):
        if depths[pidx] % index_kpool != index_kpool - 1:
            continue
        ancestors = [pidx]
        cur = pidx
        for _ in range(index_kpool - 1):
            cur = parent[cur]
            ancestors.append(cur)
        ancestors.reverse()
        anchors.append(pidx)
        rows.append(ancestors)
    expected_pool = torch.tensor(rows, dtype=torch.int32) if rows else torch.empty((0, index_kpool), dtype=torch.int32)
    assert torch.equal(km.pool_index, expected_pool)
    assert km.pool_end_tok.tolist() == anchors
    if anchors:
        assert torch.equal(km.pool_tin, meta.tok_tin[anchors].to(torch.int32))
        assert torch.equal(km.pool_tout, meta.tok_tout[anchors].to(torch.int32))
    else:
        assert km.pool_tin.numel() == 0 and km.pool_tout.numel() == 0

    seg_of = [-1] * num_real
    for seg_id, (start, end) in enumerate(zip(km.seg_tok_start, km.seg_tok_end)):
        for pidx in range(start, end):
            assert seg_of[pidx] == -1
            seg_of[pidx] = seg_id
    assert all(seg_id >= 0 for seg_id in seg_of)
    own_pools: list[list[int]] = [[] for _ in range(meta.num_segments)]
    for pool_id, pidx in enumerate(anchors):
        own_pools[seg_of[pidx]].append(pool_id)
    seg_parent = [-1] * meta.num_segments
    for seg_id, start in enumerate(km.seg_tok_start):
        if start in parent:
            seg_parent[seg_id] = seg_of[parent[start]]
    for seg_id in range(meta.num_segments):
        ancestor_segs: list[int] = []
        cur_seg = seg_parent[seg_id]
        while cur_seg >= 0:
            ancestor_segs.append(cur_seg)
            cur_seg = seg_parent[cur_seg]
        ancestor_segs.reverse()
        ancestor_pools: list[int] = []
        for ancestor_seg in ancestor_segs:
            ancestor_pools.extend(own_pools[ancestor_seg])
        expected_ids = torch.tensor(ancestor_pools + own_pools[seg_id], dtype=torch.int32)
        assert torch.equal(km.seg_path_pool_ids[seg_id], expected_ids)
        assert km.seg_anc_pool_num[seg_id] == len(ancestor_pools)

    assert km.tail_tokens.shape == (pack_len, index_kpool - 1)
    if index_kpool == 1:
        assert km.tail_tokens.numel() == 0
        return
    for pidx in range(num_real):
        tail_count = (depths[pidx] + 1) % index_kpool
        expected_row = [-1] * (index_kpool - 1)
        if tail_count > 0:
            tail_vals = [pidx]
            cur = pidx
            for _ in range(tail_count - 1):
                cur = parent[cur]
                tail_vals.append(cur)
            tail_vals.reverse()
            expected_row[:tail_count] = tail_vals
        assert km.tail_tokens[pidx].tolist() == expected_row
    for pidx in range(num_real, pack_len):
        assert km.tail_tokens[pidx].tolist() == [pidx] + [-1] * (index_kpool - 2)


class TestRadixSegmentEdgeCases:
    def test_nested_segment_splits_sample_indices_and_node_source(self):
        prompt = [1, 2, 3, 4, 5, 6]
        leaves = [
            prompt + [100, 101, 102, 103],
            prompt + [100, 101, 200],
            prompt[:3] + [300, 301],
            prompt + [100, 101],
        ]
        labels = [list(tokens) for tokens in leaves]
        tree = _make_tree(leaves, labels, pack_max_length=64)
        assert tree.num_real_tokens == 12
        assert tree.tree_meta.num_segments == 5
        idx_a, idx_b, idx_c, idx_d = [indices.tolist() for indices in tree.sample_token_indices]
        assert idx_a == [0, 1, 2, 3, 4, 5, 6, 9, 10]
        assert idx_b == [0, 1, 2, 3, 4, 5, 6, 11]
        assert idx_c == [0, 1, 7, 8]
        assert idx_d == [0, 1, 2, 3, 4, 5, 6]
        for tokens, indices in zip(leaves, tree.sample_token_indices):
            assert torch.equal(tree.input_ids[0, indices], torch.tensor(tokens[:-1], dtype=torch.long))
        assert sorted(set(idx_a + idx_b + idx_c + idx_d)) == list(range(tree.num_real_tokens))
        assert idx_a[:7] == idx_b[:7] == idx_d[:7]
        assert idx_a[:2] == idx_c[:2]
        assert idx_a[2] != idx_c[2]
        assert tree.input_ids[0, idx_a[2]].item() == tree.input_ids[0, idx_c[2]].item() == 3
        assert idx_a[7] != idx_b[7]
        assert tree.input_ids[0, idx_a[7]].item() == tree.input_ids[0, idx_b[7]].item() == 101
        src_sample, src_offset = tree.tree_node_source
        shared = torch.tensor(idx_a[:7], dtype=torch.long)
        assert src_sample[shared].tolist() == [3] * 7
        assert src_offset[shared].tolist() == list(range(7))
        assert (src_sample[idx_a[7]].item(), src_offset[idx_a[7]].item()) == (0, 7)
        assert (src_sample[idx_a[8]].item(), src_offset[idx_a[8]].item()) == (0, 8)
        assert (src_sample[idx_b[7]].item(), src_offset[idx_b[7]].item()) == (1, 7)
        assert (src_sample[idx_c[2]].item(), src_offset[idx_c[2]].item()) == (2, 2)
        assert (src_sample[idx_c[3]].item(), src_offset[idx_c[3]].item()) == (2, 3)

    def test_rl_dual_supervision_splits_and_one_token_lookahead(self):
        leaf_a = [0, 10, 11, 12]
        leaf_b = [0, 20, 21, 22]
        leaf_c = [0, 5, 6, 7]
        leaf_g = [0, 5, 88]
        leaf_e = [0, 10, 99]
        leaf_f = [0, 77]
        leaves = [leaf_a, leaf_b, leaf_c, leaf_g, leaf_e, leaf_f]
        labels = [
            list(leaf_a),
            [IGNORE_IDX] * len(leaf_b),
            list(leaf_c),
            [IGNORE_IDX] * len(leaf_g),
            [IGNORE_IDX] * len(leaf_e),
            [IGNORE_IDX] * len(leaf_f),
        ]
        advantages = [0.5, -0.5, 0.25, -0.125, 0.75, -0.375]
        logprobs = [[-0.01 * (j + 1) for j in range(len(tokens) - 1)] for tokens in leaves]
        tree = _make_tree(
            leaves,
            labels,
            pack_max_length=64,
            advantages_list=advantages,
            rollout_logprobs_list=logprobs,
        )
        assert tree.num_real_tokens == 8
        assert tree.tree_meta.num_segments == 4
        idx_a, idx_b, idx_c, idx_g, idx_e, idx_f = [indices.tolist() for indices in tree.sample_token_indices]
        assert idx_a == [0, 4, 5]
        assert idx_b == [0, 6, 7]
        assert idx_c == [1, 2, 3]
        # G uses the length>1 candidate tok_in[1] lookahead and splits C's segment at 2.
        assert idx_g == [1, 2]
        # E skips the mismatching length>1 sibling, matches P's child_buckets at length 1,
        # then continues across the segment boundary into A's suffix.
        assert idx_e == [0, 4]
        # F is the last edge (t + 1 == num_edges), so it falls back to bucket[-1].
        assert idx_f == [1]
        assert tree.input_ids[0, :8].tolist() == [0, 0, 5, 6, 10, 11, 20, 21]
        assert tree.position_ids[0, :8].tolist() == [0, 0, 1, 2, 1, 2, 1, 2]
        assert tree.shifted_labels[0, :8].tolist() == [10, 5, 6, 7, 11, 12, IGNORE_IDX, IGNORE_IDX]
        assert tree.loss_weight[0, :8].tolist() == [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
        assert tree.advantages[0, :8].tolist() == [0.5, 0.25, 0.25, 0.25, 0.5, 0.5, 0.0, 0.0]
        assert torch.equal(
            tree.rollout_logprobs[0, :8],
            torch.tensor([-0.01, -0.01, -0.02, -0.03, -0.02, -0.03, 0.0, 0.0], dtype=torch.float32),
        )
        # Shared unsupervised nodes keep the original owner's supervision and labels.
        assert idx_a[0] == idx_b[0] == idx_e[0] == 0
        for tokens, indices in zip(leaves, tree.sample_token_indices):
            assert torch.equal(tree.input_ids[0, indices], torch.tensor(tokens[:-1], dtype=torch.long))

    def test_sft_multi_owner_weight_accumulation_on_partial_splits(self):
        base = [1, 2, 3, 4, 5, 6, 7, 8]
        leaves = [
            base + [10, 11, 12],
            base[:5] + [20, 21],
            base[:5] + [22, 23, 24],
            base[:6],
        ]
        labels = [list(tokens) for tokens in leaves]
        tree = _make_tree(leaves, labels, pack_max_length=64, loss_reduction="token")
        assert tree.num_real_tokens == 15
        idx0, idx1, idx2, idx3 = [indices.tolist() for indices in tree.sample_token_indices]
        assert idx0 == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        assert idx1 == [0, 1, 2, 3, 13, 14]
        assert idx2 == [0, 1, 2, 3, 10, 11, 12]
        assert idx3 == [0, 1, 2, 3, 4]
        assert torch.equal(
            tree.loss_weight[0, :15],
            torch.tensor([4.0] * 4 + [2.0] + [1.0] * 10, dtype=torch.float32),
        )
        assert bool((tree.loss_weight[0, tree.num_real_tokens :] == 0).all())

        n_grads = [10, 6, 7, 5]
        for loss_reduction in ("sample", "square"):
            tree = pack_samples_to_tree(leaves, labels, 64, loss_reduction=loss_reduction)
            if loss_reduction == "sample":
                base_ws = [1.0 / n for n in n_grads]
            else:
                base_ws = [1.0 / math.sqrt(n) for n in n_grads]
            expected = torch.tensor(
                [sum(base_ws)] * 4
                + [base_ws[0] + base_ws[3]]
                + [base_ws[0]] * 5
                + [base_ws[2]] * 3
                + [base_ws[1]] * 2,
                dtype=torch.float32,
            )
            assert torch.equal(tree.loss_weight[0, :15], expected)

    def test_r3_routed_experts_splits_sft_and_rl(self):
        prompt = [1, 2, 3]
        leaf_a = prompt + [10, 11, 12, 13]
        leaf_b = prompt + [10, 11, 14, 15]
        leaf_c = prompt + [10, 21, 22, 23]
        leaves = [leaf_a, leaf_b, leaf_c]
        num_layers, topk, n_experts = 2, 2, 4

        def make_raw(tokens: list[int], mutate_edge: int | None = None) -> torch.Tensor:
            raw = torch.zeros((len(tokens), num_layers, topk), dtype=torch.long)
            for t in range(len(tokens) - 1):
                token = tokens[t]
                row = [[(token + layer + j) % n_experts for j in range(topk)] for layer in range(num_layers)]
                if mutate_edge is not None and t == mutate_edge:
                    row[0][0] = (row[0][0] + 1) % n_experts
                raw[t + 1] = torch.tensor(row, dtype=torch.long)
            return raw

        exps = [make_raw(leaf_a), make_raw(leaf_b, mutate_edge=2), make_raw(leaf_c)]
        labels_sft = [list(tokens) for tokens in leaves]
        tree = _make_tree(leaves, labels_sft, pack_max_length=64, routed_experts_list=exps)
        assert tree.num_real_tokens == 13
        assert tree.tree_meta.num_segments == 5
        idx_a, idx_b, idx_c = [indices.tolist() for indices in tree.sample_token_indices]
        assert idx_a == [0, 1, 2, 7, 8, 9]
        assert idx_b == [0, 1, 3, 4, 5, 6]
        assert idx_c == [0, 1, 2, 10, 11, 12]
        assert tree.routed_experts is not None
        for sample_idx, indices in enumerate(tree.sample_token_indices):
            assert torch.equal(tree.routed_experts[indices], exps[sample_idx][1:])
        assert torch.equal(
            tree.routed_experts[tree.num_real_tokens :], torch.zeros((51, num_layers, topk), dtype=torch.long)
        )
        src_sample, src_offset = tree.tree_node_source
        for pidx in range(tree.num_real_tokens):
            assert torch.equal(
                tree.routed_experts[pidx],
                exps[int(src_sample[pidx].item())][1 + int(src_offset[pidx].item())],
            )
        aligned_tree = pack_samples_to_tree(leaves, labels_sft, 64, routed_experts_list=[e[1:] for e in exps])
        assert torch.equal(tree.routed_experts, aligned_tree.routed_experts)
        assert torch.equal(tree.input_ids, aligned_tree.input_ids)
        for lhs, rhs in zip(tree.sample_token_indices, aligned_tree.sample_token_indices):
            assert torch.equal(lhs, rhs)

        # Expert mismatch at offset 0 creates a separate root sibling.
        exps_diff0 = [exps[0], exps[1], make_raw(leaf_c, mutate_edge=0)]
        tree_diff0 = pack_samples_to_tree(leaves, labels_sft, 64, routed_experts_list=exps_diff0)
        first_a = int(tree_diff0.sample_token_indices[0][0].item())
        first_c = int(tree_diff0.sample_token_indices[2][0].item())
        assert first_a != first_c
        assert int(tree_diff0.input_ids[0, first_a].item()) == int(tree_diff0.input_ids[0, first_c].item()) == 1
        assert torch.equal(tree_diff0.routed_experts[first_c], exps_diff0[2][1])
        assert not torch.equal(tree_diff0.routed_experts[first_a], tree_diff0.routed_experts[first_c])

        labels_rl = [[IGNORE_IDX] * 4 + tokens[4:] for tokens in leaves]
        tree_rl = _make_tree(
            leaves,
            labels_rl,
            pack_max_length=64,
            advantages_list=[0.5, -0.5, 0.25],
            rollout_logprobs_list=[[-0.01 * (j + 1) for j in range(len(t) - 1)] for t in leaves],
            routed_experts_list=exps,
        )
        assert tree_rl.num_real_tokens == 13
        idx_rl_a, idx_rl_b, idx_rl_c = [indices.tolist() for indices in tree_rl.sample_token_indices]
        assert idx_rl_a == [0, 1, 2, 7, 8, 9]
        assert idx_rl_b == [0, 1, 3, 4, 5, 6]
        assert idx_rl_c == [0, 1, 2, 10, 11, 12]
        assert tree_rl.shifted_labels[0, :13].tolist() == [
            IGNORE_IDX,
            IGNORE_IDX,
            IGNORE_IDX,
            IGNORE_IDX,
            11,
            14,
            15,
            11,
            12,
            13,
            21,
            22,
            23,
        ]
        assert tree_rl.advantages[0, :13].tolist() == [
            0.0,
            0.0,
            0.0,
            0.0,
            -0.5,
            -0.5,
            -0.5,
            0.5,
            0.5,
            0.5,
            0.25,
            0.25,
            0.25,
        ]
        assert tree_rl.routed_experts is not None
        for sample_idx, indices in enumerate(tree_rl.sample_token_indices):
            assert torch.equal(tree_rl.routed_experts[indices], exps[sample_idx][1:])
        src_sample_rl, src_offset_rl = tree_rl.tree_node_source
        for pidx in range(tree_rl.num_real_tokens):
            assert torch.equal(
                tree_rl.routed_experts[pidx],
                exps[int(src_sample_rl[pidx].item())][1 + int(src_offset_rl[pidx].item())],
            )

    @pytest.mark.parametrize("index_kpool", [1, 2, 4, 8])
    def test_kpool_matches_oracle_for_kpool_sizes(self, index_kpool):
        chain = list(range(100, 100 + 45))
        leaves = [
            chain,
            chain[:20] + [900, 901, 902, 903],
            chain[:10] + [910] + chain[11:35],
            list(range(700, 709)),
        ]
        labels = [list(tokens) for tokens in leaves]
        tree_sft = _make_tree(leaves, labels, pack_max_length=128, index_kpool=index_kpool)
        _assert_kpool_matches_oracle(tree_sft, index_kpool)
        tree_rl = _make_tree(
            leaves,
            labels,
            pack_max_length=128,
            index_kpool=index_kpool,
            advantages_list=[0.5, -0.5, 0.25, 0.75],
        )
        _assert_kpool_matches_oracle(tree_rl, index_kpool)
        # Short pack without a complete kpool anchor for k > 3.
        short = [[1, 2, 3, 4, 5]]
        short_labels = [[IGNORE_IDX] * 4 + [5]]
        short_tree = pack_samples_to_tree(short, short_labels, 16, index_kpool=index_kpool)
        _assert_kpool_matches_oracle(short_tree, index_kpool)

    def test_ignore_idx_negative_one_and_shifted_label_errors(self):
        tokens = [[1, 2, 3, 10, 11], [1, 2, 3, 12, 13], [1, 2, 3, 10, 14]]
        labels = [[-1, -1, -1, 10, 11], [-1, -1, -1, 12, 13], [-1, -1, -1, 10, 14]]
        tree = pack_samples_to_tree(tokens, labels, 32, ignore_idx=-1)
        num_real = tree.num_real_tokens
        assert bool((tree.shifted_labels[0, num_real:] == -1).all())
        assert bool((tree.loss_weight[0, num_real:] == 0).all())
        real_labels = tree.shifted_labels[0, :num_real]
        real_weights = tree.loss_weight[0, :num_real]
        assert set(real_labels[real_weights > 0].tolist()) == {10, 11, 12, 13, 14}
        assert bool(((real_weights == 0) == (real_labels == -1)).all())
        assert float(real_weights.sum().item()) == 6.0
        assert float(real_weights.max().item()) == 2.0
        tree_rl = pack_samples_to_tree(
            tokens,
            labels,
            32,
            ignore_idx=-1,
            advantages_list=[0.5, -0.5, 0.25],
            rollout_logprobs_list=[[0.0] * (len(t) - 1) for t in tokens],
        )
        assert bool((tree_rl.shifted_labels[0, tree_rl.num_real_tokens :] == -1).all())
        assert set(
            tree_rl.shifted_labels[0, : tree_rl.num_real_tokens][
                tree_rl.loss_weight[0, : tree_rl.num_real_tokens] > 0
            ].tolist()
        ) == {
            10,
            11,
            12,
            13,
            14,
        }
        assert float(tree_rl.loss_weight.sum().item()) == 6.0
        assert float(tree_rl.loss_weight.max().item()) <= 1.0
        with pytest.raises(ValueError, match="Sample 1 position 1: shifted label 9 does not match next token 3"):
            pack_samples_to_tree(
                [[1, 2, 3, 4], [1, 2, 3, 4]],
                [[-1, -1, 3, -1], [-1, -1, 9, 4]],
                16,
                ignore_idx=-1,
            )
        with pytest.raises(ValueError, match="Sample 0 position 2: shifted label 99 does not match next token 4"):
            pack_samples_to_tree([[1, 2, 3, 4, 5]], [[IGNORE_IDX, IGNORE_IDX, 3, 99, 5]], 16)


# ---------------------------------------------------------------------------
# 9. Native Hopper Tree-FA3 and zero-copy conv boundary patch
# ---------------------------------------------------------------------------


def _make_tree_fa3_stub():
    """Build an exact FA3 varlen softmax fwd/bwd stub matching the GPU contract."""
    calls: dict[str, list[dict[str, object]]] = {"fwd": [], "bwd": []}

    def _check_varlen(q, k, v, cu_q, cu_k, max_q_t, max_k_t):
        assert q.ndim == 3 and k.ndim == 3 and v.ndim == 3
        assert k.shape[0] == v.shape[0] and k.shape[2] == v.shape[2]
        assert q.shape[2] == k.shape[2] == v.shape[2]
        assert k.shape[1] > 0 and q.shape[1] % k.shape[1] == 0
        assert q.dtype == k.dtype == v.dtype
        assert q.device == k.device == v.device
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert cu_q.dtype == torch.int32 and cu_k.dtype == torch.int32
        assert cu_q.device == q.device and cu_k.device == q.device
        assert cu_q.is_contiguous() and cu_k.is_contiguous()
        assert cu_q.ndim == 1 and cu_q.shape == cu_k.shape
        for max_t in (max_q_t, max_k_t):
            assert max_t.ndim == 0 and max_t.dtype == torch.int32 and max_t.device.type == "cpu"
        cuq = cu_q.tolist()
        cuk = cu_k.tolist()
        assert cuq[0] == 0 and cuk[0] == 0
        assert cuq[-1] == q.shape[0] and cuk[-1] == k.shape[0]
        if len(cuq) > 1:
            assert int(max_q_t.item()) == max(cuq[i + 1] - cuq[i] for i in range(len(cuq) - 1))
            assert int(max_k_t.item()) == max(cuk[i + 1] - cuk[i] for i in range(len(cuk) - 1))
        return cuq, cuk

    def _allow_matrix(nq, nk, causal, device):
        if not causal:
            return None
        q_idx = torch.arange(nq, device=device).unsqueeze(1)
        k_idx = torch.arange(nk, device=device).unsqueeze(0)
        return k_idx <= q_idx + (nk - nq)

    def fwd(q, k, v, cu_q, cu_k, max_q_t, max_k_t, softmax_scale, causal):
        cuq, cuk = _check_varlen(q, k, v, cu_q, cu_k, max_q_t, max_k_t)
        assert isinstance(softmax_scale, float) and isinstance(causal, bool)
        calls["fwd"].append({"n_seg": len(cuq) - 1, "causal": causal, "q_len": q.shape[0], "k_len": k.shape[0]})
        hq_total, hkv_total = q.shape[1], k.shape[1]
        n_rep = hq_total // hkv_total
        out = torch.empty_like(q)
        lse = torch.empty((hq_total, q.shape[0]), dtype=torch.float32, device=q.device)
        for seg in range(len(cuq) - 1):
            q_lo, q_hi = cuq[seg], cuq[seg + 1]
            k_lo, k_hi = cuk[seg], cuk[seg + 1]
            if q_hi <= q_lo:
                continue
            nq, nk = q_hi - q_lo, k_hi - k_lo
            allow = _allow_matrix(nq, nk, causal, q.device)
            q_s = q[q_lo:q_hi].float()
            k_s = k[k_lo:k_hi].float()
            v_s = v[k_lo:k_hi].float()
            for hq in range(hq_total):
                hkv = hq // n_rep
                scores = q_s[:, hq] @ k_s[:, hkv].T * softmax_scale
                if allow is not None:
                    scores = scores.masked_fill(~allow, float("-inf"))
                all_masked = torch.isneginf(scores).all(dim=-1, keepdim=True)
                safe_scores = scores.masked_fill(all_masked, 0.0)
                lse_h = torch.logsumexp(scores, dim=-1)
                probs = torch.softmax(safe_scores, dim=-1).masked_fill(all_masked, 0.0)
                out[q_lo:q_hi, hq] = (probs @ v_s[:, hkv]).to(q.dtype)
                lse[hq, q_lo:q_hi] = lse_h
        return out, lse

    def bwd(
        dout,
        q,
        k,
        v,
        out,
        softmax_lse,
        cu_q,
        cu_k,
        max_q_t,
        max_k_t,
        dq,
        dk,
        dv,
        softmax_scale,
        causal,
        deterministic=False,
    ):
        assert isinstance(softmax_scale, float) and isinstance(causal, bool) and isinstance(deterministic, bool)
        cuq, cuk = _check_varlen(q, k, v, cu_q, cu_k, max_q_t, max_k_t)
        assert out.shape == q.shape and out.dtype == q.dtype and out.is_contiguous()
        assert softmax_lse.shape == (q.shape[1], q.shape[0]) and softmax_lse.dtype == torch.float32
        assert softmax_lse.is_contiguous()
        assert dout.shape == q.shape and dout.dtype == q.dtype and dout.is_contiguous()
        assert dq.shape == q.shape and dk.shape == k.shape and dv.shape == v.shape
        assert dq.dtype == q.dtype and dk.dtype == k.dtype and dv.dtype == v.dtype
        calls["bwd"].append(
            {"n_seg": len(cuq) - 1, "causal": causal, "deterministic": deterministic, "out_is_merged": out.shape[0]}
        )
        hq_total, hkv_total = q.shape[1], k.shape[1]
        n_rep = hq_total // hkv_total
        dq_f = torch.zeros_like(q, dtype=torch.float32)
        dk_f = torch.zeros_like(k, dtype=torch.float32)
        dv_f = torch.zeros_like(v, dtype=torch.float32)
        for seg in range(len(cuq) - 1):
            q_lo, q_hi = cuq[seg], cuq[seg + 1]
            k_lo, k_hi = cuk[seg], cuk[seg + 1]
            if q_hi <= q_lo:
                continue
            nq, nk = q_hi - q_lo, k_hi - k_lo
            allow = _allow_matrix(nq, nk, causal, q.device)
            q_s = q[q_lo:q_hi].float()
            k_s = k[k_lo:k_hi].float()
            v_s = v[k_lo:k_hi].float()
            do_s = dout[q_lo:q_hi].float()
            out_s = out[q_lo:q_hi].float()
            for hq in range(hq_total):
                hkv = hq // n_rep
                scores = q_s[:, hq] @ k_s[:, hkv].T * softmax_scale
                if allow is not None:
                    scores = scores.masked_fill(~allow, float("-inf"))
                lse_row = softmax_lse[hq, q_lo:q_hi].float()
                finite = torch.isfinite(lse_row)
                safe_lse = torch.where(finite, lse_row, torch.zeros_like(lse_row)).unsqueeze(-1)
                probs = torch.exp(scores - safe_lse)
                d_p = do_s[:, hq] @ v_s[:, hkv].T
                delta = (out_s[:, hq] * do_s[:, hq]).sum(dim=-1, keepdim=True)
                d_s = probs * (d_p - delta)
                dq_f[q_lo:q_hi, hq] += softmax_scale * (d_s @ k_s[:, hkv])
                dk_f[k_lo:k_hi, hkv] += softmax_scale * (d_s.T @ q_s[:, hq])
                dv_f[k_lo:k_hi, hkv] += probs.T @ do_s[:, hq]
        dq.copy_(dq_f.to(dq.dtype))
        dk.copy_(dk_f.to(dk.dtype))
        dv.copy_(dv_f.to(dv.dtype))

    return fwd, bwd, calls


def _meta_from_segment_graph(level_specs, pack_max_length: int) -> TreeAttentionMeta:
    """Build exact TreeAttentionMeta from explicit level segment lengths and parent links."""
    seg_starts: list[int] = []
    seg_ends: list[int] = []
    seg_lengths: list[int] = []
    seg_parent: list[int] = []
    seg_token_depth: list[int] = []
    seg_ids_by_level: list[list[int]] = []
    level_metas: list[TreeLevelMeta] = []
    cursor = 0
    for level_start_index, (lengths, parent_level_idx, parent_local_idx) in enumerate(level_specs):
        if parent_local_idx is None:
            assert parent_level_idx is None
        else:
            assert parent_level_idx is not None and len(parent_local_idx) == len(lengths)
        if not lengths:
            raise ValueError("level must have at least one segment")
        ids: list[int] = []
        level_start = cursor
        for j, length in enumerate(lengths):
            assert length > 0
            sid = len(seg_lengths)
            ids.append(sid)
            seg_starts.append(cursor)
            seg_lengths.append(length)
            cursor += length
            seg_ends.append(cursor)
            if parent_level_idx is None:
                seg_parent.append(-1)
                seg_token_depth.append(0)
            else:
                assert parent_local_idx is not None
                p = seg_ids_by_level[parent_level_idx][parent_local_idx[j]]
                seg_parent.append(p)
                seg_token_depth.append(seg_token_depth[p] + seg_lengths[p])
        cu = [0]
        for length in lengths:
            cu.append(cu[-1] + length)
        cu_t = torch.tensor(cu, dtype=torch.int32)
        level_metas.append(
            TreeLevelMeta(
                start=level_start,
                end=cursor,
                cu_seqlens=cu_t,
                cu_seqlens_cpu=cu_t.clone(),
                parent_local_idx=(
                    torch.tensor(parent_local_idx, dtype=torch.int64) if parent_local_idx is not None else None
                ),
                parent_level_idx=parent_level_idx,
            )
        )
        seg_ids_by_level.append(ids)
    num_segments = len(seg_lengths)
    num_real_tokens = cursor
    if num_real_tokens > pack_max_length:
        raise ValueError("segment graph exceeds pack_max_length")
    num_padding = pack_max_length - num_real_tokens
    tok_tin = torch.zeros(pack_max_length, dtype=torch.int32)
    tok_tout = torch.zeros(pack_max_length, dtype=torch.int32)
    seg_children: list[list[int]] = [[] for _ in range(num_segments)]
    roots: list[int] = []
    for s, p in enumerate(seg_parent):
        if p < 0:
            roots.append(s)
        else:
            seg_children[p].append(s)
    seg_tin = [0] * num_segments
    seg_tout = [0] * num_segments
    counter = 0
    for root in roots:
        stack = [(root, False)]
        while stack:
            s, exiting = stack.pop()
            if exiting:
                seg_tout[s] = counter
                continue
            seg_tin[s] = counter
            counter += 1
            stack.append((s, True))
            for child in reversed(seg_children[s]):
                stack.append((child, False))
    assert counter == num_segments
    for s in range(num_segments):
        tok_tin[seg_starts[s] : seg_ends[s]] = seg_tin[s]
        tok_tout[seg_starts[s] : seg_ends[s]] = seg_tout[s]
    if num_padding > 0:
        pad_offsets = torch.arange(num_padding, dtype=torch.int32)
        tok_tin[num_real_tokens:] = num_segments + pad_offsets
        tok_tout[num_real_tokens:] = num_segments + pad_offsets + 1
    flat_lengths = [seg_lengths[s] for s in range(num_segments)]
    if num_padding > 0:
        flat_lengths.append(num_padding)
    cu_vals = [0]
    for length in flat_lengths:
        cu_vals.append(cu_vals[-1] + length)
    assert cu_vals[-1] == pack_max_length
    all_seg_cu = torch.tensor(cu_vals, dtype=torch.int32)
    visible_kv_area = 0
    for s in range(num_segments):
        seg_len = seg_lengths[s]
        visible_kv_area += seg_len * (seg_token_depth[s] + 1) + seg_len * (seg_len - 1) // 2
    return TreeAttentionMeta(
        num_real_tokens=num_real_tokens,
        num_padding=num_padding,
        num_segments=num_segments,
        visible_kv_area=visible_kv_area,
        tok_tin=tok_tin,
        tok_tout=tok_tout,
        all_seg_cu_seqlens=all_seg_cu,
        all_seg_cu_seqlens_cpu=all_seg_cu.clone(),
        levels=tuple(level_metas),
        conv_patch_pos=torch.empty((0,), dtype=torch.int64),
        conv_patch_win=torch.empty((0, 4), dtype=torch.int64),
        kpool_meta=None,
    )


def _assert_tree_fa3_matches_eager(
    meta: TreeAttentionMeta,
    hq: int,
    hkv: int,
    *,
    d: int = 16,
    seed: int = 0,
    atol: float = 1e-5,
):
    fwd_op, bwd_op, calls = _make_tree_fa3_stub()
    torch.manual_seed(seed)
    length = meta.num_tokens
    real = (meta.tok_tin < meta.num_segments).to(torch.bool)
    q0 = torch.randn(1, hq, length, d)
    k0 = torch.randn(1, hkv, length, d)
    v0 = torch.randn(1, hkv, length, d)
    dout = torch.randn(1, length, hq, d) * real.view(1, length, 1, 1)
    scale = d**-0.5

    q = q0.clone().requires_grad_(True)
    k = k0.clone().requires_grad_(True)
    v = v0.clone().requires_grad_(True)
    out_dict = tree_flash_attn_v3(
        q, k, v, meta, softmax_scale=scale, deterministic=True, fwd_op=fwd_op, bwd_op=bwd_op
    )
    out = out_dict["raw_output"]
    assert out.shape == (1, length, hq, d)
    assert out_dict["softmax_lse"] is not None
    assert out_dict["softmax_lse"].shape == (hq, length)
    assert out_dict["softmax_lse"].dtype == torch.float32
    assert not out_dict["softmax_lse"].requires_grad
    assert torch.isfinite(out).all()
    (out.float() * dout.float()).sum().backward()

    qe = q0.clone().requires_grad_(True)
    ke = k0.clone().requires_grad_(True)
    ve = v0.clone().requires_grad_(True)
    oe = eager_tree_attention_from_meta(qe, ke, ve, meta, softmax_scale=scale)
    (oe.float() * dout.float()).sum().backward()

    real4 = real.view(1, length, 1, 1).expand_as(out)
    torch.testing.assert_close(out[real4], oe[real4], atol=atol, rtol=atol)
    real_h = real.view(1, 1, length, 1)
    for name, grad, ref in (("dq", q.grad, qe.grad), ("dk", k.grad, ke.grad), ("dv", v.grad, ve.grad)):
        assert grad is not None and torch.isfinite(grad).all(), name
        mask = real_h.expand_as(grad)
        torch.testing.assert_close(grad[mask], ref[mask], atol=atol, rtol=atol)
        if bool((~mask).any()):
            assert float(grad[~mask].abs().max().item()) == 0.0, f"{name} leaked into padding tokens"

    plan = build_tree_fa3_plan(meta, torch.device("cpu"))
    assert len(calls["fwd"]) == 1 + len(plan.cross_stages)
    assert len(calls["bwd"]) == 1 + len(plan.cross_stages)
    assert calls["fwd"][0]["causal"] is True and calls["bwd"][0]["causal"] is True
    assert all(call["causal"] is False for call in calls["fwd"][1:])
    assert all(call["causal"] is False for call in calls["bwd"][1:])
    return plan, out, q.grad, k.grad, v.grad


class TestTreeFlashAttnCpuParity:
    def test_build_plan_caches_per_meta_and_device(self):
        graph = [([3], None, None), ([2, 1], 0, [0, 0])]
        meta = _meta_from_segment_graph(graph, pack_max_length=16)
        plan = build_tree_fa3_plan(meta, "cpu")
        assert build_tree_fa3_plan(meta, torch.device("cpu")) is plan
        assert plan.seg_starts == (0, 3, 5)
        assert plan.seg_parents == (-1, 0, 0)
        assert plan.seg_depths == (0, 1, 1)
        assert plan.all_seg_cu.tolist() == [0, 3, 5, 6, 16]
        assert plan.max_seg_len_t.item() == 10
        assert len(plan.cross_stages) == 1
        stage = plan.cross_stages[0]
        assert stage.q_slices == ((3, 6),)
        assert stage.k_slices == ((0, 3),)
        assert stage.cu_q.tolist() == [0, 3]
        assert stage.cu_k.tolist() == [0, 3]
        assert stage.max_q_t.item() == 3 and stage.max_k_t.item() == 3

    @pytest.mark.parametrize("hq,hkv", [(4, 1), (8, 2)])
    def test_one_level_forest_pure_stage0(self, hq, hkv):
        leaves = [[1, 2, 3, 4, 5, 6, 7]]
        labels = [[IGNORE_IDX] * 6 + [7]]
        tree = _make_tree(leaves, labels, pack_max_length=32)
        meta = tree.tree_meta
        assert len(meta.levels) == 1
        plan, *_ = _assert_tree_fa3_matches_eager(meta, hq, hkv, seed=1)
        assert plan.cross_stages == ()

        forest_meta = _meta_from_segment_graph([([4, 7, 1, 3], None, None)], pack_max_length=24)
        assert len(forest_meta.levels) == 1
        plan_forest, *_ = _assert_tree_fa3_matches_eager(forest_meta, hq, hkv, seed=2)
        assert plan_forest.cross_stages == ()
        assert plan_forest.seg_parents == (-1, -1, -1, -1)

    @pytest.mark.parametrize("hq,hkv", [(4, 1), (8, 2)])
    def test_two_level_unbalanced_multiway_fork(self, hq, hkv):
        graph = [([6], None, None), ([4, 1, 7, 2], 0, [0, 0, 0, 0])]
        meta = _meta_from_segment_graph(graph, pack_max_length=48)
        plan, *_ = _assert_tree_fa3_matches_eager(meta, hq, hkv, seed=10)
        assert len(plan.cross_stages) == 1
        assert plan.seg_depths == (0, 1, 1, 1, 1)

    @pytest.mark.parametrize("hq,hkv", [(4, 1), (8, 2)])
    def test_three_level_unbalanced_multiway_fork(self, hq, hkv):
        graph = [
            ([5], None, None),
            ([3, 1, 6], 0, [0, 0, 0]),
            ([2, 4, 1, 3], 1, [0, 0, 1, 2]),
        ]
        meta = _meta_from_segment_graph(graph, pack_max_length=40)
        plan, *_ = _assert_tree_fa3_matches_eager(meta, hq, hkv, seed=20)
        assert len(plan.cross_stages) == 2
        assert plan.seg_depths == (0, 1, 1, 1, 2, 2, 2, 2)

    @pytest.mark.parametrize("hq,hkv", [(4, 1), (8, 2)])
    def test_four_level_unbalanced_multiway_fork(self, hq, hkv):
        graph = [
            ([5], None, None),
            ([3, 1, 4], 0, [0, 0, 0]),
            ([2, 3, 1, 5], 1, [0, 0, 1, 2]),
            ([4, 2, 3], 2, [1, 2, 3]),
        ]
        meta = _meta_from_segment_graph(graph, pack_max_length=64)
        plan, *_ = _assert_tree_fa3_matches_eager(meta, hq, hkv, seed=30)
        assert len(plan.cross_stages) == 3
        assert plan.seg_depths == (0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3)

    @pytest.mark.parametrize("use_advantages", [False, True])
    def test_packed_tree_parity_with_packer_metadata(self, use_advantages):
        leaves, labels = _make_agent_leaves(seed=3)
        kwargs = {"advantages_list": [0.5, -0.5, 0.25, 0.75]} if use_advantages else {}
        tree = _make_tree(leaves, labels, pack_max_length=128, **kwargs)
        meta = tree.tree_meta
        assert meta.num_padding > 0
        plan = build_tree_fa3_plan(meta, torch.device("cpu"))
        assert build_tree_fa3_plan(meta, "cpu") is plan
        _assert_tree_fa3_matches_eager(meta, 4, 1, d=16, seed=40 + int(use_advantages))

    @pytest.mark.parametrize(
        "level_specs",
        [
            # Real pack 0 from debug_rollout_1.pt: 15356 / [1, 43102] / [42965, 29747].
            [([15356], None, None), ([1, 43102], 0, [0, 0]), ([42965, 29747], 1, [0, 0])],
            # Real pack 5 from debug_rollout_1.pt: 12 segments, 4 topological levels.
            [
                ([15356], None, None),
                ([1, 1, 4325, 4048, 3880], 0, [0, 0, 0, 0, 0]),
                ([89873, 3564, 4731, 4099], 1, [0, 0, 1, 1]),
                ([1064, 46], 2, [1, 1]),
            ],
        ],
        ids=["pack0_3levels", "pack5_4levels_12segs"],
    )
    def test_real_claude_code_topology_scaled(self, level_specs):
        scaled = [
            (
                [max(1, (length + 256) // 512) for length in lengths],
                parent_level_idx,
                parent_local_idx,
            )
            for lengths, parent_level_idx, parent_local_idx in level_specs
        ]
        real_tokens = sum(sum(lengths) for lengths, _, _ in scaled)
        pack_max_length = max(64, ((real_tokens + 63) // 64) * 64)
        meta = _meta_from_segment_graph(scaled, pack_max_length=pack_max_length)
        expected_segs = sum(len(lengths) for lengths, _, _ in level_specs)
        assert meta.num_segments == expected_segs
        assert meta.num_padding == pack_max_length - real_tokens
        plan, *_ = _assert_tree_fa3_matches_eager(meta, 4, 1, d=32, seed=80 + expected_segs)
        assert len(plan.cross_stages) == len(level_specs) - 1
        if expected_segs == 12:
            assert plan.seg_depths == (0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3)

    def test_sequence_context_cat_and_pad_to_isolation(self):
        leaves_a, labels_a = _make_grpo_leaves(prompt_len=7, k=3, resp_lens=[2, 4, 5], seed=51)
        leaves_b, labels_b = _make_agent_leaves(seed=52)
        tree_a = _make_tree(leaves_a, labels_a, pack_max_length=128)
        tree_b = _make_tree(leaves_b, labels_b, pack_max_length=128)
        ctx_a = _make_level_ctx(tree_a)
        ctx_b = _make_level_ctx(tree_b)
        merged = SequenceContext.cat([ctx_a, ctx_b])
        meta_cat = merged.tree_meta
        assert meta_cat is not None
        plan_cat, *_ = _assert_tree_fa3_matches_eager(meta_cat, 4, 1, d=16, seed=60)
        roots = [s for s, p in enumerate(plan_cat.seg_parents) if p < 0]
        assert len(roots) >= 2
        assert all(plan_cat.seg_depths[s] == 0 for s in roots)

        meta_pad = meta_cat.pad_to(meta_cat.num_tokens + 17)
        assert meta_pad.num_tokens == meta_cat.num_tokens + 17
        _assert_tree_fa3_matches_eager(meta_pad, 8, 2, d=16, seed=61)

        # Zero cross-pack / padding leakage: perturb every token outside pack A real tokens.
        fwd_op, bwd_op, _ = _make_tree_fa3_stub()
        torch.manual_seed(62)
        length = meta_pad.num_tokens
        hq, hkv, d = 4, 1, 16
        real_a_end = tree_a.num_real_tokens
        q0 = torch.randn(1, hq, length, d)
        k0 = torch.randn(1, hkv, length, d)
        v0 = torch.randn(1, hkv, length, d)
        dout_real = torch.zeros(1, length, hq, d)
        dout_real[:, :real_a_end] = torch.randn(1, real_a_end, hq, d)

        def run(q_, k_, v_, meta_):
            q = q_.clone().requires_grad_(True)
            k = k_.clone().requires_grad_(True)
            v = v_.clone().requires_grad_(True)
            out = tree_flash_attn_v3(q, k, v, meta_, fwd_op=fwd_op, bwd_op=bwd_op)["raw_output"]
            (out.float() * dout_real.float()).sum().backward()
            return out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

        out_ref, dq_ref, dk_ref, dv_ref = run(q0, k0, v0, meta_pad)
        q1, k1, v1 = q0.clone(), k0.clone(), v0.clone()
        q1[:, :, real_a_end:] = torch.randn_like(q1[:, :, real_a_end:]) * 5.0
        k1[:, :, real_a_end:] = torch.randn_like(k1[:, :, real_a_end:]) * 5.0
        v1[:, :, real_a_end:] = torch.randn_like(v1[:, :, real_a_end:]) * 5.0
        out_pert, dq_pert, dk_pert, dv_pert = run(q1, k1, v1, meta_pad)
        torch.testing.assert_close(out_pert[:, :real_a_end], out_ref[:, :real_a_end], atol=0.0, rtol=0.0)
        for grad_pert, grad_ref in ((dq_pert, dq_ref), (dk_pert, dk_ref), (dv_pert, dv_ref)):
            torch.testing.assert_close(
                grad_pert[:, :, :real_a_end], grad_ref[:, :, :real_a_end], atol=0.0, rtol=0.0
            )

    def test_pad_to_creates_tail_padding_segment(self):
        graph = [([4], None, None), ([2, 3], 0, [0, 0])]
        meta = _meta_from_segment_graph(graph, pack_max_length=9)
        assert meta.num_padding == 0
        padded = meta.pad_to(21)
        assert padded.num_padding == 12
        assert padded.num_tokens == 21
        plan, *_ = _assert_tree_fa3_matches_eager(padded, 4, 1, d=16, seed=70)
        assert len(plan.cross_stages) == 1

    def test_cpu_default_varlen_ops_match_eager(self):
        leaves, labels = _make_agent_leaves(seed=5)
        tree = _make_tree(leaves, labels, pack_max_length=128)
        meta = tree.tree_meta
        torch.manual_seed(99)
        length = meta.num_tokens
        real = (meta.tok_tin < meta.num_segments).to(torch.bool)
        hq, hkv, d = 8, 2, 16
        q0 = torch.randn(1, hq, length, d)
        k0 = torch.randn(1, hkv, length, d)
        v0 = torch.randn(1, hkv, length, d)
        dout = torch.randn(1, length, hq, d) * real.view(1, length, 1, 1)
        q = q0.clone().requires_grad_(True)
        k = k0.clone().requires_grad_(True)
        v = v0.clone().requires_grad_(True)
        out = tree_flash_attn_v3(q, k, v, meta)["raw_output"]
        (out.float() * dout.float()).sum().backward()
        qe = q0.clone().requires_grad_(True)
        ke = k0.clone().requires_grad_(True)
        ve = v0.clone().requires_grad_(True)
        oe = eager_tree_attention_from_meta(qe, ke, ve, meta)
        (oe.float() * dout.float()).sum().backward()
        real4 = real.view(1, length, 1, 1).expand_as(out)
        torch.testing.assert_close(out[real4], oe[real4], atol=1e-5, rtol=1e-5)
        real_h = real.view(1, 1, length, 1)
        for grad, ref in ((q.grad, qe.grad), (k.grad, ke.grad), (v.grad, ve.grad)):
            mask = real_h.expand_as(grad)
            torch.testing.assert_close(grad[mask], ref[mask], atol=1e-5, rtol=1e-5)

    def test_invalid_varlen_meta_and_argument_guards(self):
        graph = [([3], None, None)]
        meta = _meta_from_segment_graph(graph, pack_max_length=8)
        q = torch.randn(1, 4, 8, 8)
        k = torch.randn(1, 1, 8, 8)
        v = torch.randn(1, 1, 8, 8)
        with pytest.raises(ValueError, match="batch size 1"):
            tree_flash_attn_v3(torch.randn(2, 4, 8, 8), k, v, meta)
        with pytest.raises(ValueError, match="must match q/k/v sequence length"):
            tree_flash_attn_v3(q[:, :, :4], k[:, :, :4], v[:, :, :4], meta)
        with pytest.raises(ValueError, match="\\(1, H, L, D\\)"):
            tree_flash_attn_v3(q.squeeze(0), k.squeeze(0), v.squeeze(0), meta)


class TestTreeFA3DispatchAndAvailability:
    def _flash_model(self):
        torch.manual_seed(0)
        cfg = Qwen3DenseConfig(
            vocab_size=64,
            max_position_embeddings=512,
            eos_token_id=2,
            bos_token_id=1,
            num_hidden_layers=2,
            hidden_size=32,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            tie_word_embeddings=False,
            rope_parameters_cfg=RopeParametersConfig(rope_theta=10000.0),
            attention=MHAConfig(
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=8,
                qk_norm=True,
                attn_impl="flash_attention",
            ),
            compile_cfg=False,
        )
        model = cfg.build()
        model.init_weights()
        return model

    def test_is_tree_fa3_available_gates_env_cuda_and_ops(self, monkeypatch):
        import importlib

        monkeypatch.setenv("XTUNER_USE_FA3", "0")
        assert not is_tree_fa3_available()
        monkeypatch.setenv("XTUNER_USE_FA3", "1")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert not is_tree_fa3_available()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        fake_gpu = type(
            "FakeFa3Gpu",
            (),
            {"_flash_attn_varlen_forward_v3": object(), "_flash_attn_varlen_backward_v3": object()},
        )()
        monkeypatch.setattr(importlib, "import_module", lambda name: fake_gpu)
        assert is_tree_fa3_available()
        fake_missing = type("FakeFa3Missing", (), {"_flash_attn_varlen_forward_v3": object()})()
        monkeypatch.setattr(importlib, "import_module", lambda name: fake_missing)
        assert not is_tree_fa3_available()

    def test_should_use_tree_fa3_gating(self, monkeypatch):
        import xtuner.v1.module.attention.mha as mha_module

        model = self._flash_model()
        attn = next(iter(model.layers.values())).self_attn
        monkeypatch.delenv("XTUNER_TREE_ATTN_BACKEND", raising=False)
        monkeypatch.setattr(mha_module, "is_tree_fa3_available", lambda: True)
        cuda_query = Mock(is_cuda=True)
        cpu_query = Mock(is_cuda=False)
        assert attn._should_use_tree_fa3(cuda_query)
        assert not attn._should_use_tree_fa3(cpu_query)
        monkeypatch.setenv("XTUNER_TREE_ATTN_BACKEND", "flex")
        assert not attn._should_use_tree_fa3(cuda_query)
        monkeypatch.setenv("XTUNER_TREE_ATTN_BACKEND", "FLEX")
        assert not attn._should_use_tree_fa3(cuda_query)
        monkeypatch.setenv("XTUNER_TREE_ATTN_BACKEND", "fa3")
        assert attn._should_use_tree_fa3(cuda_query)
        monkeypatch.delenv("XTUNER_TREE_ATTN_BACKEND", raising=False)
        monkeypatch.setattr(mha_module, "is_tree_fa3_available", lambda: False)
        assert not attn._should_use_tree_fa3(cuda_query)
        monkeypatch.setattr(mha_module, "is_tree_fa3_available", lambda: True)
        attn.window_size = (4, 4)
        assert not attn._should_use_tree_fa3(cuda_query)
        attn.window_size = (-1, -1)
        attn.with_sink = True
        assert not attn._should_use_tree_fa3(cuda_query)
        attn.with_sink = False
        attn.attn_impl = "flex_attention"
        assert not attn._should_use_tree_fa3(cuda_query)
        attn.attn_impl = "flash_attention"
        assert attn._should_use_tree_fa3(cuda_query)

    def test_mha_tree_meta_dispatch_fa3_vs_flex_and_cpu(self, monkeypatch):
        import xtuner.v1.module.attention.mha as mha_module

        impl_calls: list[tuple[str, bool]] = []

        def fake_get_attn_impl_fn(impl):
            def fake_attn(q, k, v, **kwargs):
                impl_calls.append((impl, kwargs.get("block_mask") is not None))
                return {"raw_output": q.transpose(1, 2).contiguous(), "softmax_lse": None}

            return fake_attn

        tree_calls: list[tuple[int, float, bool]] = []

        def fake_tree_flash(q, k, v, meta, softmax_scale=None, deterministic=False, **kwargs):
            tree_calls.append((meta.num_tokens, float(softmax_scale), bool(deterministic)))
            return {"raw_output": q.transpose(1, 2).contiguous(), "softmax_lse": None}

        monkeypatch.setattr(mha_module, "get_attn_impl_fn", fake_get_attn_impl_fn)
        monkeypatch.setattr(mha_module, "tree_flash_attn_v3", fake_tree_flash)
        monkeypatch.setattr(mha_module, "is_tree_fa3_available", lambda: True)
        monkeypatch.delenv("XTUNER_TREE_ATTN_BACKEND", raising=False)
        model = self._flash_model()
        attn = next(iter(model.layers.values())).self_attn
        num_attn = sum(1 for _ in model.layers.values())

        leaves, labels = _make_grpo_leaves(prompt_len=6, k=2, resp_lens=[2, 3], seed=0)
        tree = _make_tree(leaves, labels, 64, advantages_list=[0.5, -0.5])

        def run_forward(ctx):
            loss_ctx = LogProbConfig(mode="eager").build({"shifted_labels": tree.shifted_labels}, device="cpu")
            loss_ctx = LogProbContext.build_batches([loss_ctx])[0]
            with torch.no_grad():
                model(seq_ctx=ctx, loss_ctx={"lm": loss_ctx})

        ctx_cpu = _make_level_ctx(tree)
        run_forward(ctx_cpu)
        assert tree_calls == []
        assert ctx_cpu.block_mask is not None
        assert impl_calls and all(impl == "flex_attention" and has_mask for impl, has_mask in impl_calls)

        impl_calls.clear()
        tree_calls.clear()
        ctx_fa3 = _make_level_ctx(tree)
        with monkeypatch.context() as patch_ctx:
            patch_ctx.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
            run_forward(ctx_fa3)
        assert ctx_fa3.block_mask is None
        assert len(tree_calls) == num_attn
        assert all(meta_len == tree.tree_meta.num_tokens for meta_len, _, _ in tree_calls)
        assert all(abs(scale - attn.scaling) < 1e-12 for _, scale, _ in tree_calls)
        assert impl_calls == []

        impl_calls.clear()
        tree_calls.clear()
        ctx_flex = _make_level_ctx(tree)
        monkeypatch.setenv("XTUNER_TREE_ATTN_BACKEND", "flex")
        with monkeypatch.context() as patch_ctx:
            patch_ctx.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
            run_forward(ctx_flex)
        assert tree_calls == []
        assert ctx_flex.block_mask is not None
        assert impl_calls and all(impl == "flex_attention" and has_mask for impl, has_mask in impl_calls)


class TestTreeConvBoundaryPatchZeroCopy:
    @pytest.mark.parametrize("dtype,round_weight", [(torch.float32, False), (torch.bfloat16, True)])
    def test_zero_copy_matches_padded_reference(self, monkeypatch, dtype, round_weight):
        leaves, labels = _make_branch_length_leaves()
        tree = _make_tree(leaves, labels, pack_max_length=256)
        meta = tree.tree_meta
        total = tree.input_ids.shape[1]
        dim = 4
        torch.manual_seed(7)
        x0 = -torch.rand(1, total, dim, dtype=dtype) - 0.5
        y0 = torch.randn(1, total, dim, dtype=dtype)
        w0 = torch.randn(dim, 4, dtype=torch.float32 if round_weight else dtype)
        b0 = torch.randn(dim, dtype=torch.float32 if round_weight else dtype)
        pos = meta.conv_patch_pos.to(dtype=torch.long)
        win = meta.conv_patch_win.to(dtype=torch.long)

        def effective_weight(weight, x_dtype):
            if not round_weight:
                return weight
            w_fwd = weight.to(x_dtype)
            return weight + (w_fwd.to(weight.dtype) - weight).detach()

        def padded_reference(y_base, x, weight, bias):
            w_eff = effective_weight(weight, x.dtype)
            x_aug = F.pad(x[0], (0, 0, 0, 1))
            safe_win = torch.where(win >= 0, win, torch.full_like(win, total))
            x_win = x_aug[safe_win]
            acc = torch.einsum("mwd,dw->md", x_win.float(), w_eff.float())
            if bias is not None:
                b_eff = effective_weight(bias, x.dtype)
                acc = acc + b_eff.float().unsqueeze(0)
            y_patch = F.silu(acc).to(y_base.dtype)
            scatter_idx = pos.view(1, -1, 1).expand(1, -1, y_base.shape[-1])
            return y_base.scatter(1, scatter_idx, y_patch.unsqueeze(0))

        x_ref = x0.clone().requires_grad_(True)
        y_ref_base = y0.clone().requires_grad_(True)
        w_ref = w0.clone().requires_grad_(True)
        b_ref = b0.clone().requires_grad_(True)
        y_ref = padded_reference(y_ref_base, x_ref, w_ref, b_ref)
        y_ref.float().pow(2).sum().backward()

        def fail_pad(*args, **kwargs):
            raise AssertionError("apply_tree_conv1d_boundary_patch must not call F.pad")

        monkeypatch.setattr(F, "pad", fail_pad)
        x_new = x0.clone().requires_grad_(True)
        y_new_base = y0.clone().requires_grad_(True)
        w_new = w0.clone().requires_grad_(True)
        b_new = b0.clone().requires_grad_(True)
        y_new = apply_tree_conv1d_boundary_patch(
            y_new_base, x_new, w_new, b_new, "silu", meta, round_weight_dtype=round_weight
        )
        y_new.float().pow(2).sum().backward()

        torch.testing.assert_close(y_new, y_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(x_new.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(w_new.grad, w_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(b_new.grad, b_ref.grad, atol=1e-5, rtol=1e-5)


class TestTreeLMDeployKPoolCPU:
    """CPU parity & fail-fast tests for LMDeploy BF16 / FP8 KPool adapters on tree packs."""

    @staticmethod
    def _install_cpu_lmdeploy_bf16_stubs(monkeypatch: pytest.MonkeyPatch) -> None:
        import importlib
        import sys
        from types import ModuleType

        kpool_mod = importlib.import_module("xtuner.v1.ops.sparse_mla.kpool")
        lmdeploy_kpool_mod = importlib.import_module("xtuner.v1.ops.sparse_mla.lmdeploy_kpool")

        monkeypatch.setattr(lmdeploy_kpool_mod, "require_lmdeploy_kpool_device", lambda *_args, **_kwargs: None)

        def _cpu_kpool_compress(keys: torch.Tensor, scores: torch.Tensor, ape: torch.Tensor, *, mode: str, rotate: bool = True):
            assert mode == "decode" and rotate is False
            logits = scores.float() + ape.float().unsqueeze(0)
            probs = torch.nan_to_num(logits.softmax(dim=1))
            return (probs * keys.float()).sum(dim=1)

        def _cpu_kpool_quantize_fp8(*_args, **_kwargs):
            raise AssertionError("FP8 quantization must not run on lmdeploy_bf16 path")

        lmdeploy_pkg = ModuleType("lmdeploy")
        pytorch_pkg = ModuleType("lmdeploy.pytorch")
        nn_pkg = ModuleType("lmdeploy.pytorch.nn")
        nn_kpool = ModuleType("lmdeploy.pytorch.nn.kpool")
        nn_kpool.kpool_compress = _cpu_kpool_compress  # type: ignore[attr-defined]
        nn_kpool.kpool_quantize_fp8 = _cpu_kpool_quantize_fp8  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "lmdeploy", lmdeploy_pkg)
        monkeypatch.setitem(sys.modules, "lmdeploy.pytorch", pytorch_pkg)
        monkeypatch.setitem(sys.modules, "lmdeploy.pytorch.nn", nn_pkg)
        monkeypatch.setitem(sys.modules, "lmdeploy.pytorch.nn.kpool", nn_kpool)

        def _cpu_tilelang_topk_from_ranges(
            q: torch.Tensor,
            k: torch.Tensor,
            scaled_weights: torch.Tensor,
            starts: torch.Tensor,
            ends: torch.Tensor,
            select_k: int,
            **_kwargs,
        ) -> torch.Tensor:
            # Mirrors TileLang indexer_fwd_interface: sum_h(relu(q_h @ k^T) * scaled_w_h).
            k_eff = min(select_k, k.shape[0])
            if k_eff == 0:
                return torch.empty((q.shape[0], 1, 0), dtype=torch.int32, device=q.device)
            per_head = torch.relu(torch.einsum("shd,pd->shp", q.float(), k.float()))
            logits = torch.einsum("shp,sh->sp", per_head, scaled_weights.float())
            cols = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
            visible = (cols >= starts.unsqueeze(1)) & (cols < ends.unsqueeze(1))
            logits = logits.masked_fill(~visible, float("-inf"))
            vals, idx = logits.topk(k_eff, dim=-1)
            idx = idx.masked_fill(vals == float("-inf"), -1).to(torch.int32)
            return idx.unsqueeze(1)

        monkeypatch.setattr(kpool_mod, "tilelang_indexer_topk_from_ranges", _cpu_tilelang_topk_from_ranges)

    @pytest.mark.parametrize("prefix_len", [5, 6, 7, 8])
    def test_lmdeploy_bf16_tree_matches_linear_bitwise_single_and_sp(self, monkeypatch, prefix_len: int):
        from xtuner.v1.ops.sparse_mla.lmdeploy_kpool import lmdeploy_bf16_kpool_topk_indices
        from xtuner.v1.ops.sparse_mla.pytorch import torch_sparse_mla

        self._install_cpu_lmdeploy_bf16_stubs(monkeypatch)
        torch.manual_seed(100 + prefix_len)
        leaves, labels = _make_grpo_leaves(prompt_len=prefix_len, k=4, resp_lens=[5, 7, 9, 6], seed=prefix_len)
        tree = _make_tree(leaves, labels, pack_max_length=64, advantages_list=[0.0] * len(leaves))
        ctx_tree = _make_level_ctx(tree)

        index_head_dim, index_n_heads, index_kpool, index_topk, alignment = 128, 32, 4, 2048, 512
        total_tree = tree.input_ids.shape[1]
        q_tree = torch.randn(1, total_tree, index_n_heads, index_head_dim, dtype=torch.bfloat16)
        k_tree = torch.randn(1, total_tree, index_head_dim, dtype=torch.bfloat16)
        gate_tree = torch.randn(1, total_tree, index_head_dim, dtype=torch.bfloat16)
        w_tree = torch.randn(1, total_tree, index_n_heads, dtype=torch.float32)
        kpool_ape = torch.randn(index_kpool, index_head_dim, dtype=torch.float32)
        mla_q_tree = torch.randn(total_tree, 4, 64, dtype=torch.bfloat16)
        mla_kv_tree = torch.randn(total_tree, 1, 64, dtype=torch.bfloat16)

        lin_q, lin_k, lin_gate, lin_w, lin_mla_q, lin_mla_kv, lin_seqs = [], [], [], [], [], [], []
        sample_offsets = []
        running = 0
        for indices in tree.sample_token_indices:
            idx = indices.to(torch.long)
            lin_q.append(q_tree[:, idx])
            lin_k.append(k_tree[:, idx])
            lin_gate.append(gate_tree[:, idx])
            lin_w.append(w_tree[:, idx])
            lin_mla_q.append(mla_q_tree[idx])
            lin_mla_kv.append(mla_kv_tree[idx])
            lin_seqs.append(torch.zeros((1, idx.numel()), dtype=torch.long))
            sample_offsets.append((running, idx))
            running += int(idx.numel())
        ctx_lin = SequenceContext.from_input_ids(tuple(lin_seqs), device="cpu")
        q_lin = torch.cat(lin_q, dim=1)
        k_lin = torch.cat(lin_k, dim=1)
        gate_lin = torch.cat(lin_gate, dim=1)
        w_lin = torch.cat(lin_w, dim=1)
        mla_q_lin = torch.cat(lin_mla_q, dim=0)
        mla_kv_lin = torch.cat(lin_mla_kv, dim=0)

        common = dict(
            index_head_dim=index_head_dim,
            index_topk=index_topk,
            index_kpool=index_kpool,
            always_select_tail=True,
            alignment=alignment,
            query_chunk_size=7,
        )
        out_tree = lmdeploy_bf16_kpool_topk_indices(q_tree, k_tree, gate_tree, w_tree, kpool_ape, ctx_tree, **common)
        out_lin = lmdeploy_bf16_kpool_topk_indices(q_lin, k_lin, gate_lin, w_lin, kpool_ape, ctx_lin, **common)
        mla_tree = torch_sparse_mla(mla_q_tree, mla_kv_tree, out_tree, scaling=None)
        mla_lin = torch_sparse_mla(mla_q_lin, mla_kv_lin, out_lin, scaling=None)

        for lin_start, sample_idx in sample_offsets:
            for off, pidx in enumerate(sample_idx.tolist()):
                row_tree = out_tree[pidx, 0]
                row_lin = out_lin[lin_start + off, 0]
                valid_tree = row_tree >= 0
                valid_lin = row_lin >= 0
                assert int(valid_tree.sum()) == int(valid_lin.sum())
                assert torch.equal(valid_tree[index_topk:], valid_lin[index_topk:])
                # Every selected slot (both complete pools and tail) points to the exact same key features in order.
                assert torch.equal(k_tree[0, row_tree[valid_tree].long()], k_lin[0, row_lin[valid_lin].long()])
                assert torch.equal(mla_tree.raw_output[pidx], mla_lin.raw_output[lin_start + off])
                torch.testing.assert_close(
                    mla_tree.softmax_lse[pidx], mla_lin.softmax_lse[lin_start + off], atol=1e-6, rtol=1e-6
                )

        # SP=4 sharded queries with pre-gathered features inside gather_kpool_features stub.
        import importlib

        kpool_mod = importlib.import_module("xtuner.v1.ops.sparse_mla.kpool")
        monkeypatch.setattr(
            kpool_mod,
            "gather_kpool_features",
            lambda _k_shard, _g_shard, _ctx: (k_tree[0], gate_tree[0]),
        )
        sp_parts = []
        shard = total_tree // 4
        for sp_rank in range(4):
            lo, hi = sp_rank * shard, (sp_rank + 1) * shard
            sp_ctx = ctx_tree.copy(
                input_ids=ctx_tree.input_ids[:, lo:hi],
                shard_start=lo,
                shard_size=shard,
            )
            sp_parts.append(
                lmdeploy_bf16_kpool_topk_indices(
                    q_tree[:, lo:hi],
                    k_tree[:, lo:hi],
                    gate_tree[:, lo:hi],
                    w_tree[:, lo:hi],
                    kpool_ape,
                    sp_ctx,
                    **common,
                )
            )
        assert torch.equal(torch.cat(sp_parts, dim=0), out_tree)

    def test_lmdeploy_bf16_topk_truncation_over_2048_tokens_matches_linear_columns(self, monkeypatch):
        from xtuner.v1.ops.sparse_mla.lmdeploy_kpool import lmdeploy_bf16_kpool_topk_indices

        self._install_cpu_lmdeploy_bf16_stubs(monkeypatch)
        torch.manual_seed(2026)
        # Shared 1030-token prompt (not divisible by 4 -> cross-fork pool + tail) + two >1100-token branches
        # so total pools > 512 and queries beyond depth 2048 exercise true top-512 pool truncation.
        leaves, labels = _make_grpo_leaves(prompt_len=1030, k=2, resp_lens=[1120, 1140], seed=19)
        tree = _make_tree(leaves, labels, pack_max_length=3584, advantages_list=[0.5, -0.5])
        ctx_tree = _make_level_ctx(tree)
        total_tree = tree.input_ids.shape[1]
        q_tree = torch.randn(1, total_tree, 32, 128, dtype=torch.bfloat16)
        k_tree = torch.randn(1, total_tree, 128, dtype=torch.bfloat16)
        gate_tree = torch.randn(1, total_tree, 128, dtype=torch.bfloat16)
        w_tree = torch.randn(1, total_tree, 32, dtype=torch.float32)
        ape = torch.randn(4, 128, dtype=torch.float32)

        lin_q, lin_k, lin_gate, lin_w, lin_seqs, sample_offsets = [], [], [], [], [], []
        running = 0
        for indices in tree.sample_token_indices:
            idx = indices.to(torch.long)
            lin_q.append(q_tree[:, idx])
            lin_k.append(k_tree[:, idx])
            lin_gate.append(gate_tree[:, idx])
            lin_w.append(w_tree[:, idx])
            lin_seqs.append(torch.zeros((1, idx.numel()), dtype=torch.long))
            sample_offsets.append((running, idx))
            running += int(idx.numel())
        ctx_lin = SequenceContext.from_input_ids(tuple(lin_seqs), device="cpu")
        common = dict(index_head_dim=128, index_topk=2048, index_kpool=4, always_select_tail=True, alignment=512)
        out_tree = lmdeploy_bf16_kpool_topk_indices(q_tree, k_tree, gate_tree, w_tree, ape, ctx_tree, **common)
        out_lin = lmdeploy_bf16_kpool_topk_indices(
            torch.cat(lin_q, dim=1),
            torch.cat(lin_k, dim=1),
            torch.cat(lin_gate, dim=1),
            torch.cat(lin_w, dim=1),
            ape,
            ctx_lin,
            **common,
        )
        k_lin = torch.cat(lin_k, dim=1)
        # Check sample tail queries (depth > 2100 -> > 512 visible pools, real top-512 truncation).
        for lin_start, sample_idx in sample_offsets:
            for off in (0, 1029, 1030, 1031, 2050, int(sample_idx.numel()) - 1):
                pidx = int(sample_idx[off].item())
                row_tree = out_tree[pidx, 0]
                row_lin = out_lin[lin_start + off, 0]
                assert torch.equal(row_tree >= 0, row_lin >= 0)
                valid = row_tree >= 0
                assert torch.equal(k_tree[0, row_tree[valid].long()], k_lin[0, row_lin[valid].long()])

    def test_lmdeploy_bf16_handles_zero_complete_pools_and_fp8_fails_fast(self, monkeypatch):
        from xtuner.v1.ops.sparse_mla.lmdeploy_kpool import (
            lmdeploy_bf16_kpool_topk_indices,
            lmdeploy_fp8_kpool_topk_indices,
        )

        self._install_cpu_lmdeploy_bf16_stubs(monkeypatch)
        # Short tree where every path has < 4 tokens -> 0 complete pools, only tail tokens.
        tree = pack_samples_to_tree([[1, 2, 3], [1, 2, 4]], [[-100, 2, 3], [-100, 2, 4]], 4, advantages_list=[1.0, -1.0])
        assert tree.tree_meta.kpool_meta is not None and tree.tree_meta.kpool_meta.pool_index.shape == (0, 4)
        ctx = _make_level_ctx(tree)
        q = torch.randn(1, 4, 32, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 4, 128, dtype=torch.bfloat16)
        gate = torch.randn(1, 4, 128, dtype=torch.bfloat16)
        w = torch.randn(1, 4, 32, dtype=torch.float32)
        ape = torch.randn(4, 128, dtype=torch.float32)

        out = lmdeploy_bf16_kpool_topk_indices(
            q, k, gate, w, ape, ctx, index_head_dim=128, index_topk=2048, index_kpool=4, alignment=512
        )
        assert out.shape == (4, 1, 2560)
        assert bool((out[:, 0, :2048] == -1).all())
        # Root token 0 has tail [0, -1, -1]; depth-1 tokens have 2-token tails.
        assert out[0, 0, 2048:2051].tolist() == [0, -1, -1]

        with pytest.raises(NotImplementedError, match="lmdeploy_fp8"):
            lmdeploy_fp8_kpool_topk_indices(
                q, k, gate, w, ape, ctx, index_head_dim=128, index_topk=2048, index_kpool=4, alignment=512
            )


class TestTreeBlindReviewRegressions:
    """Regression suite for dual blind-review catches (compile, InternS1, lazy BlockMask, area)."""

    def test_compiled_mha_tree_fa3_zero_crash_and_constant_graphs(self, monkeypatch):
        import xtuner.v1.module.attention.mha as mha_module
        from xtuner.v1.module.attention.mha import MultiHeadAttention

        torch._dynamo.reset()
        graph_count = 0

        def counting_backend(gm, example_inputs):
            nonlocal graph_count
            graph_count += 1
            return gm

        monkeypatch.setattr(mha_module, "is_tree_fa3_available", lambda: True)
        monkeypatch.delenv("XTUNER_TREE_ATTN_BACKEND", raising=False)

        attn = MultiHeadAttention(
            head_dim=8,
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            attn_impl="flash_attention",
        ).eval()

        orig_fwd = attn.forward

        def run_mha(hidden_states, position_embeddings, seq_ctx):
            return orig_fwd(hidden_states, position_embeddings, seq_ctx)

        compiled_mha = torch.compile(run_mha, backend=counting_backend, fullgraph=False)

        # Route Tree-FA3 through CPU varlen ops while simulating CUDA gating on MHA.
        from xtuner.v1.ops.tree_flash_attn import tree_flash_attn_v3 as real_tree_fa3

        monkeypatch.setattr(mha_module, "tree_flash_attn_v3", real_tree_fa3)
        monkeypatch.setattr(attn, "_should_use_tree_fa3", lambda q: True)

        topologies = [
            _make_grpo_leaves(prompt_len=4, k=2, resp_lens=[2, 2], seed=1),
            _make_grpo_leaves(prompt_len=6, k=3, resp_lens=[2, 3, 2], seed=2),
            _make_branch_length_leaves(),
            _make_grpo_leaves(prompt_len=5, k=4, resp_lens=[2, 2, 3, 2], seed=3),
        ]
        counts_after: list[int] = []
        for leaves, labels in topologies:
            tree = _make_tree(leaves, labels, pack_max_length=64)
            ctx = _make_level_ctx(tree)
            x = torch.randn(1, 64, 32)
            cos = torch.ones(1, 64, 8)
            sin = torch.zeros(1, 64, 8)
            with torch.no_grad():
                out = compiled_mha(x, (cos, sin), ctx)
            assert out["projected_output"].shape == (1, 64, 32)
            assert ctx.block_mask is None
            counts_after.append(graph_count)
        # First run compiles the surrounding projections; subsequent topologies must not recompile.
        assert counts_after[-1] == counts_after[0]
        torch._dynamo.reset()

    def test_compiled_kpool_tree_no_per_topology_recompilation(self, monkeypatch):
        import importlib

        kpool_mod = importlib.import_module("xtuner.v1.ops.sparse_mla.kpool")

        torch._dynamo.reset()
        graph_count = 0

        def counting_backend(gm, example_inputs):
            nonlocal graph_count
            graph_count += 1
            return gm

        def fake_tilelang_topk(q, k_pools, weights, starts, ends, select_k, **kwargs):
            n_q = q.shape[0]
            out = torch.full((n_q, 1, select_k), -1, dtype=torch.int32, device=q.device)
            for i in range(n_q):
                hi = min(int(ends[i].item()), select_k)
                if hi > 0:
                    out[i, 0, :hi] = torch.arange(hi, dtype=torch.int32, device=q.device)
            return out

        monkeypatch.setattr(kpool_mod, "tilelang_indexer_topk_from_ranges", fake_tilelang_topk)

        def call_kpool(q, k, gate, w, ape, seq_ctx):
            return kpool_mod.kpool_topk_indices(
                q, k, gate, w, ape, seq_ctx, index_head_dim=8, index_topk=16, index_kpool=4, alignment=8
            )

        compiled = torch.compile(call_kpool, backend=counting_backend, fullgraph=False)
        topologies = [
            _make_grpo_leaves(prompt_len=8, k=2, resp_lens=[4, 4], seed=10),
            _make_grpo_leaves(prompt_len=8, k=3, resp_lens=[4, 5, 6], seed=11),
            _make_grpo_leaves(prompt_len=10, k=4, resp_lens=[4, 4, 5, 6], seed=12),
            _make_branch_length_leaves(),
        ]
        counts_after: list[int] = []
        for leaves, labels in topologies:
            tree = _make_tree(leaves, labels, pack_max_length=64)
            ctx = _make_level_ctx(tree)
            q = torch.randn(1, 64, 2, 8)
            k = torch.randn(1, 64, 8)
            gate = torch.randn(1, 64, 8)
            w = torch.randn(1, 64, 2)
            ape = torch.randn(4, 8)
            out = compiled(q, k, gate, w, ape, ctx)
            assert out.shape == (64, 1, 24)
            counts_after.append(graph_count)
        assert counts_after[-1] == counts_after[0]
        torch._dynamo.reset()

    def test_qwen35_moe_and_split_compile_cfg_non_fullgraph_tree_targets(self):
        from xtuner.v1.model.moe.qwen3_5_text import (
            MOE_EP_COMPILE_CFG,
            MOE_NON_EP_COMPILE_CFG,
            Qwen3_5_VLTextMoE,
            Qwen3_5_VLTextMoE35BA3BConfig,
        )
        from xtuner.v1.model.moe.qwen3_5_text_split import (
            Qwen3_5_VLTextMoE35BA3BSplitConfig,
            Qwen3_5_VLTextMoESplit,
        )

        for cfg in (MOE_NON_EP_COMPILE_CFG, MOE_EP_COMPILE_CFG):
            assert cfg["xtuner.v1.module.attention.mha.MultiHeadAttention.forward"]["fullgraph"] is False
            assert cfg["xtuner.v1.module.attention.gated_deltanet.GatedDeltaNet.forward"]["fullgraph"] is False
            assert cfg["xtuner.v1.module.decoder_layer.dense_decoder_layer.DenseDecoderLayer.forward"][
                "fullgraph"
            ] is False

        for ep_size, expected in ((1, MOE_NON_EP_COMPILE_CFG), (2, MOE_EP_COMPILE_CFG)):
            moe = object.__new__(Qwen3_5_VLTextMoE)
            moe.config = Qwen3_5_VLTextMoE35BA3BConfig(ep_size=ep_size)
            split = object.__new__(Qwen3_5_VLTextMoESplit)
            split.config = Qwen3_5_VLTextMoE35BA3BSplitConfig(ep_size=ep_size)
            assert moe.default_compile_cfg == expected
            assert split.default_compile_cfg == expected

    def test_intern_s1_preserves_tree_meta_on_text_tree_pack(self):
        from xtuner.v1.model.compose.intern_s1.modeling_intern_s1 import InternS1ForConditionalGeneration

        leaves, labels = _make_grpo_leaves(prompt_len=6, k=2, resp_lens=[3, 3], seed=5)
        tree = _make_tree(leaves, labels, pack_max_length=32)
        ctx = _make_level_ctx(tree)
        captured: list[SequenceContext] = []

        model = object.__new__(InternS1ForConditionalGeneration)
        torch.nn.Module.__init__(model)
        model.image_size = 4
        model.img_context_token_id = 999
        model.extract_feature = lambda pv: torch.zeros((1, 1, 8))

        class _FakeLM(torch.nn.Module):
            def embed_tokens(self, input_ids):
                return torch.zeros((*input_ids.shape, 8), dtype=torch.float32)

            def forward(self, lang_seq_ctx, loss_ctx):
                captured.append(lang_seq_ctx)
                return {"ok": True}

        model.language_model = _FakeLM()
        out = model.forward(ctx, loss_ctx=None)
        assert out == {"ok": True}
        assert len(captured) == 1
        assert captured[0].input_ids is None
        assert captured[0].inputs_embeds is not None
        assert captured[0].tree_meta is ctx.tree_meta
        assert captured[0].tree_attn_area == ctx.tree_attn_area

    def test_sequence_context_to_split_cat_do_not_eagerly_build_block_mask(self, monkeypatch):
        import xtuner.v1.ops.tree_packing as tp_mod

        def _forbid(*args, **kwargs):
            raise AssertionError("SequenceContext.to/split/cat must not eagerly build Flex BlockMask")

        monkeypatch.setattr(tp_mod, "build_tree_block_mask_from_meta", _forbid)

        leaves_a, labels_a = _make_grpo_leaves(prompt_len=5, k=2, resp_lens=[2, 2], seed=7)
        leaves_b, labels_b = _make_grpo_leaves(prompt_len=4, k=2, resp_lens=[3, 2], seed=8)
        ctx_a = _make_level_ctx(_make_tree(leaves_a, labels_a, pack_max_length=32))
        ctx_b = _make_level_ctx(_make_tree(leaves_b, labels_b, pack_max_length=32))

        moved = ctx_a.to("cpu")
        assert moved.block_mask is None
        merged = SequenceContext.cat([ctx_a, ctx_b])
        assert merged.block_mask is None and merged.tree_meta is not None

        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: 0)
        mesh = Mock()
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = 0
        shard = ctx_a.split(mesh)
        assert shard.block_mask is None and shard.tree_meta is not None

    def test_base_model_pre_micro_batch_forward_uses_tree_attn_area(self, monkeypatch):
        import xtuner.v1.model.base as base_mod

        monkeypatch.setattr(base_mod, "DEVICE", "cpu")
        leaves, labels = _make_grpo_leaves(prompt_len=8, k=2, resp_lens=[4, 4], seed=9)
        tree = _make_tree(leaves, labels, pack_max_length=32)
        ctx = _make_level_ctx(tree)
        model = object.__new__(base_mod.BaseModel)
        info = model.pre_micro_batch_forward([{"seq_ctx": ctx, "loss_ctx": None}])
        expected = min(2 * tree.visible_kv_area, 32 * 32) / (32 * 32)
        assert abs(info["efficient_attn_ratio"] - expected) < 1e-6


class TestTreeKPoolBatchedCPU:
    """Batched chunked Tree KPool parity, SP shards, gaps and deep_select alignment."""

    @staticmethod
    def _install_stub(monkeypatch):
        import importlib

        kpool_mod = importlib.import_module("xtuner.v1.ops.sparse_mla.kpool")
        calls: list[tuple[int, int, str]] = []

        def fake_tilelang_topk(q, k, weights, starts, ends, select_k, *, query_chunk_size=None, selector="torch"):
            del query_chunk_size
            calls.append((int(q.shape[0]), int(k.shape[0]), selector))
            if selector == "deep_select":
                assert k.shape[0] % 256 == 0
            k_eff = min(select_k, k.shape[0])
            if k_eff == 0:
                return torch.empty((q.shape[0], 1, 0), dtype=torch.int32, device=q.device)
            per_head = torch.relu(torch.einsum("shd,pd->shp", q.float(), k.float()))
            logits = torch.einsum("shp,sh->sp", per_head, weights.float())
            cols = torch.arange(k.shape[0], device=q.device).unsqueeze(0)
            visible = (cols >= starts.unsqueeze(1)) & (cols < ends.unsqueeze(1))
            logits = logits.masked_fill(~visible, float("-inf"))
            vals, idx = logits.topk(k_eff, dim=-1)
            idx = idx.masked_fill(vals == float("-inf"), -1).to(torch.int32)
            return idx.unsqueeze(1)

        monkeypatch.setattr(kpool_mod, "tilelang_indexer_topk_from_ranges", fake_tilelang_topk)
        return kpool_mod, calls

    @staticmethod
    def _inputs(leaves, labels, pack_max_length=256):
        tree = _make_tree(leaves, labels, pack_max_length=pack_max_length)
        ctx = _make_level_ctx(tree)
        torch.manual_seed(123)
        total = tree.input_ids.shape[1]
        dim, heads, kpool, topk = 8, 2, 4, 16
        args = (
            torch.randn(1, total, heads, dim),
            torch.randn(1, total, dim),
            torch.randn(1, total, dim),
            torch.randn(1, total, heads),
            torch.randn(kpool, dim),
        )
        kwargs = dict(index_head_dim=dim, index_topk=topk, index_kpool=kpool, alignment=8)
        return tree, ctx, args, kwargs

    def test_chunked_call_matches_single_chunk_and_limits_calls(self, monkeypatch):
        kpool_mod, calls = self._install_stub(monkeypatch)
        leaves, labels = _make_grpo_leaves(prompt_len=9, k=5, resp_lens=[3, 5, 6, 7, 8], seed=4)
        tree, ctx, args, kwargs = self._inputs(leaves, labels)
        monkeypatch.setattr(kpool_mod, "_MAX_CHUNK_POOLS", 1 << 20)
        full = kpool_mod.kpool_topk_indices(*args, ctx, **kwargs)
        large_calls = len(calls)
        assert large_calls >= 1
        calls.clear()
        monkeypatch.setattr(kpool_mod, "_MAX_CHUNK_POOLS", 4)
        chunked = kpool_mod.kpool_topk_indices(*args, ctx, **kwargs)
        assert len(calls) > large_calls
        assert torch.equal(full, chunked)
        km = tree.tree_meta.kpool_meta
        assert km is not None
        assert getattr(km, kpool_mod._TREE_KPOOL_CACHE_ATTR, None)

    def test_sp_shards_and_deep_select_padding_match_full(self, monkeypatch):
        kpool_mod, calls = self._install_stub(monkeypatch)
        leaves, labels = _make_grpo_leaves(prompt_len=8, k=4, resp_lens=[4, 5, 6, 7], seed=5)
        tree, ctx, args, kwargs = self._inputs(leaves, labels)
        monkeypatch.setattr(kpool_mod, "_MAX_CHUNK_POOLS", 4)
        monkeypatch.setattr(
            kpool_mod,
            "gather_kpool_features",
            lambda _k, _g, _ctx: (args[1][0], args[2][0]),
        )
        expected = kpool_mod.kpool_topk_indices(*args, ctx, **kwargs)
        shard = tree.input_ids.shape[1] // 4
        parts = []
        for sp_rank in range(4):
            lo, hi = sp_rank * shard, (sp_rank + 1) * shard
            sp_ctx = ctx.copy(input_ids=ctx.input_ids[:, lo:hi], shard_start=lo, shard_size=shard)
            sp_args = (args[0][:, lo:hi], args[1][:, lo:hi], args[2][:, lo:hi], args[3][:, lo:hi], args[4])
            parts.append(kpool_mod.kpool_topk_indices(*sp_args, sp_ctx, **kwargs))
        assert torch.equal(torch.cat(parts, dim=0), expected)

        deep_kwargs = dict(kwargs, selector="deep_select")
        calls.clear()
        monkeypatch.setattr(kpool_mod, "_MAX_CHUNK_POOLS", 4)
        deep_chunked = kpool_mod.kpool_topk_indices(*args, ctx, **deep_kwargs)
        assert calls and all(selector == "deep_select" for _, _, selector in calls)
        calls.clear()
        monkeypatch.setattr(kpool_mod, "_MAX_CHUNK_POOLS", 1 << 20)
        deep_full = kpool_mod.kpool_topk_indices(*args, ctx, **deep_kwargs)
        assert torch.equal(deep_full, deep_chunked)

    def test_empty_segment_stays_unselected_across_chunk_sizes(self, monkeypatch):
        from dataclasses import replace

        kpool_mod, _ = self._install_stub(monkeypatch)
        leaves, labels = _make_grpo_leaves(prompt_len=7, k=3, resp_lens=[4, 6, 8], seed=6)
        tree, ctx, args, kwargs = self._inputs(leaves, labels)
        meta = tree.tree_meta
        km = meta.kpool_meta
        assert km is not None and meta.num_segments >= 2
        target_seg = next(i for i, ids in enumerate(km.seg_path_pool_ids) if ids.numel() > 0)
        empty_ids = tuple(
            torch.empty((0,), dtype=torch.int32) if i == target_seg else ids
            for i, ids in enumerate(km.seg_path_pool_ids)
        )
        km_empty = replace(km, seg_path_pool_ids=empty_ids)
        meta_empty = replace(meta, kpool_meta=km_empty)
        ctx_empty = ctx.copy(tree_meta=meta_empty)
        outputs = []
        for limit in (4, 1 << 20):
            monkeypatch.setattr(kpool_mod, "_MAX_CHUNK_POOLS", limit)
            outputs.append(kpool_mod.kpool_topk_indices(*args, ctx_empty, **kwargs))
        assert torch.equal(outputs[0], outputs[1])
        start, end = km.seg_tok_start[target_seg], km.seg_tok_end[target_seg]
        selected = outputs[0][start:end, 0, : kwargs["index_topk"]]
        assert bool((selected == -1).all())

    def test_uint16_routed_experts_preserved_by_tree_packer(self):
        leaves = [[1, 2, 3, 4, 5], [1, 2, 3, 6, 7]]
        labels = [[IGNORE_IDX, IGNORE_IDX, 3, 4, 5], [IGNORE_IDX, IGNORE_IDX, 3, 6, 7]]
        routes = (np.arange(4 * 2 * 1, dtype=np.uint16).reshape(4, 2, 1) % 4).astype(np.uint16)
        tree = pack_samples_to_tree(
            leaves,
            labels,
            32,
            routed_experts_list=[torch.from_numpy(routes), torch.from_numpy(routes)],
            pad_to_length_fn=lambda n: 16,
        )
        assert tree.routed_experts is not None
        assert tree.routed_experts.dtype == torch.uint16
        assert tree.routed_experts.shape == (16, 2, 1)
        assert tree.input_ids.shape == (1, 16)
        assert tree.num_padding == 16 - tree.num_real_tokens


class TestTreeConvBoundaryPatchInplace:
    """Zero-clone in-place boundary overwrite autograd parity and gradcheck."""

    @staticmethod
    def _meta():
        leaves, labels = _make_branch_length_leaves()
        tree = _make_tree(leaves, labels, pack_max_length=256)
        return tree.tree_meta, tree.input_ids.shape[1]

    def test_inplace_returns_same_storage_and_matches_scatter_multi_consumer(self):
        meta, total = self._meta()
        dim = 4
        torch.manual_seed(17)
        x0 = -torch.rand(1, total, dim, dtype=torch.float64) - 0.5
        y_source = torch.randn(1, total, dim, dtype=torch.float64)
        w0 = torch.randn(dim, 4, dtype=torch.float64)
        b0 = torch.randn(dim, dtype=torch.float64)
        weights = torch.arange(total * dim, dtype=torch.float64).reshape(1, total, dim)
        results = {}
        for inplace in (False, True):
            y_src = y_source.clone().requires_grad_()
            x = x0.clone().requires_grad_()
            w = w0.clone().requires_grad_()
            b = b0.clone().requires_grad_()
            y_base = y_src * 1.0
            ptr = y_base.data_ptr()
            out = apply_tree_conv1d_boundary_patch(
                y_base, x, w, b, "silu", meta, inplace=inplace
            )
            if inplace:
                assert out.data_ptr() == ptr
            else:
                assert out.data_ptr() != ptr
            loss = (out * weights).sum() + out.pow(2).sum() + out[:, 1:4].sum()
            loss.backward()
            results[inplace] = (out.detach(), y_src.grad, x.grad, w.grad, b.grad)
        for index, name in enumerate(("out", "y", "x", "w", "b")):
            torch.testing.assert_close(results[True][index], results[False][index], atol=1e-10, rtol=1e-10)

    def test_overwrite_function_gradcheck_double_and_multi_consumer(self):
        from xtuner.v1.ops.tree_linear_attn import _TreeConvBoundaryOverwrite

        meta, total = self._meta()
        dim = 3
        pos = meta.conv_patch_pos.to(torch.long)
        torch.manual_seed(19)
        y0 = torch.randn(1, total, dim, dtype=torch.float64)
        patch0 = torch.randn(pos.numel(), dim, dtype=torch.float64)

        def apply(y_src, patch):
            return _TreeConvBoundaryOverwrite.apply(y_src * 1.0, patch, pos)

        y = y0.clone().requires_grad_()
        patch = patch0.clone().requires_grad_()
        assert torch.autograd.gradcheck(apply, (y, patch), eps=1e-6, atol=1e-4)

        y_src = y0.clone().requires_grad_()
        patch = patch0.clone().requires_grad_()
        out = apply(y_src, patch)
        loss = out.pow(2).sum() + out.sum() + out[:, 1:4].sum()
        loss.backward()
        y_ref = y0.clone().requires_grad_()
        patch_ref = patch0.clone().requires_grad_()
        scatter_idx = pos.view(1, -1, 1).expand(1, -1, dim)
        out_ref = (y_ref * 1.0).scatter(1, scatter_idx, patch_ref.unsqueeze(0))
        loss_ref = out_ref.pow(2).sum() + out_ref.sum() + out_ref[:, 1:4].sum()
        loss_ref.backward()
        torch.testing.assert_close(out, out_ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(y_src.grad, y_ref.grad, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(patch.grad, patch_ref.grad, atol=1e-10, rtol=1e-10)

    def test_full_patch_inplace_gradcheck_double(self):
        meta, total = self._meta()
        dim = 2
        torch.manual_seed(23)
        x0 = -torch.rand(1, total, dim, dtype=torch.float64) - 0.5
        y0 = torch.randn(1, total, dim, dtype=torch.float64)
        w0 = torch.randn(dim, 4, dtype=torch.float64)
        b0 = torch.randn(dim, dtype=torch.float64)

        def apply(y_src, x, w, b):
            return apply_tree_conv1d_boundary_patch(y_src * 1.0, x, w, b, "silu", meta, inplace=True)

        y = y0.clone().requires_grad_()
        x = x0.clone().requires_grad_()
        w = w0.clone().requires_grad_()
        b = b0.clone().requires_grad_()
        assert torch.autograd.gradcheck(apply, (y, x, w, b), eps=1e-6, atol=1e-4)

    def test_backward_never_mutates_shared_grad_out(self):
        from xtuner.v1.ops.tree_linear_attn import _TreeConvBoundaryOverwrite

        pos = torch.tensor([1], dtype=torch.long)
        patch = torch.full((1, 1), 5.0)

        # Sibling branch created before the overwrite output shares the AddBackward grad tensor;
        # an in-place zero must not leak into ``2 * z``'s gradient.
        z = torch.ones(1, 4, 1, requires_grad=True)
        u = 2 * z
        x = torch.ones(1, 4, 1, requires_grad=True)
        y = _TreeConvBoundaryOverwrite.apply(x * 1.0, patch, pos)
        (y + u).backward(torch.ones_like(y))
        assert z.grad is not None
        assert z.grad.flatten().tolist() == [2.0, 2.0, 2.0, 2.0]

        # Caller-owned grad_outputs passed to autograd.grad must stay untouched.
        x2 = torch.ones(1, 4, 1, requires_grad=True)
        out = _TreeConvBoundaryOverwrite.apply(x2 * 1.0, patch, pos)
        g = torch.ones_like(out)
        grad_x = torch.autograd.grad(out, x2, grad_outputs=g)[0]
        assert g.flatten().tolist() == [1.0, 1.0, 1.0, 1.0]
        assert grad_x.flatten().tolist() == [1.0, 0.0, 1.0, 1.0]

    def test_inplace_leaf_fallback_and_no_grad(self):
        meta, total = self._meta()
        dim = 2
        x = torch.randn(1, total, dim, requires_grad=True)
        w = torch.randn(dim, 4, requires_grad=True)
        y_leaf = torch.randn(1, total, dim, requires_grad=True)
        out = apply_tree_conv1d_boundary_patch(
            y_leaf, x, w, None, "silu", meta, inplace=True
        )
        assert out is not y_leaf
        assert out.data_ptr() != y_leaf.data_ptr()
        out.sum().backward()
        assert y_leaf.grad is not None
        # A view of a leaf requiring grad must also fall back to out-of-place scatter.
        y_leaf2 = torch.randn(1, total, dim, requires_grad=True)
        out_leaf_view = apply_tree_conv1d_boundary_patch(
            y_leaf2.view_as(y_leaf2), x, w, None, "silu", meta, inplace=True
        )
        assert out_leaf_view.data_ptr() != y_leaf2.data_ptr()
        out_leaf_view.sum().backward()
        assert y_leaf2.grad is not None
        # A view created on a non-grad base that later calls requires_grad_() is itself a
        # grad-requiring leaf and must also fall back without mutating the buffer.
        y_view_leaf = torch.randn(total * dim).view(1, total, dim).requires_grad_()
        y_view_leaf_orig = y_view_leaf.detach().clone()
        out_view_leaf = apply_tree_conv1d_boundary_patch(
            y_view_leaf, x, w, None, "silu", meta, inplace=True
        )
        assert out_view_leaf.data_ptr() != y_view_leaf.data_ptr()
        torch.testing.assert_close(y_view_leaf.detach(), y_view_leaf_orig, atol=0.0, rtol=0.0)
        out_view_leaf.sum().backward()
        assert y_view_leaf.grad is not None
        with torch.no_grad():
            y_base = torch.randn(1, total, dim)
            out_ng = apply_tree_conv1d_boundary_patch(
                y_base, x.detach(), w.detach(), None, "silu", meta, inplace=True
            )
            assert out_ng is y_base

    def test_inplace_custom_function_view_checkpoint_and_compile(self):
        from torch.utils.checkpoint import checkpoint

        # Mirrors FLA's ``CausalConv1dFunction`` which returns ``y.view(shape)`` on a freshly
        # allocated output buffer that is not saved for backward.
        class _FakeCausalConvViewFn(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
                ctx.save_for_backward(inp, scale)
                y = (inp * scale).contiguous()
                return y.view(inp.shape)

            @staticmethod
            def backward(ctx, dy: torch.Tensor):
                inp, scale = ctx.saved_tensors
                return dy * scale, (dy * inp).sum(dim=(0, 1), keepdim=True)

        meta, total = self._meta()
        dim = 3
        torch.manual_seed(31)
        x0 = -torch.rand(1, total, dim, dtype=torch.float64) - 0.5
        s0 = torch.randn(1, 1, dim, dtype=torch.float64)
        w0 = torch.randn(dim, 4, dtype=torch.float64)
        b0 = torch.randn(dim, dtype=torch.float64)
        loss_w = torch.randn(1, total, dim, dtype=torch.float64)

        def _forward_once(x, s, w, b, *, inplace: bool, check_ptr: bool):
            y_base = _FakeCausalConvViewFn.apply(x, s)
            assert y_base._is_view()
            ptr = y_base.data_ptr()
            out = apply_tree_conv1d_boundary_patch(y_base, x, w, b, "silu", meta, inplace=inplace)
            if check_ptr:
                assert (out.data_ptr() == ptr) if inplace else (out.data_ptr() != ptr)
            return out

        for mode in ("direct", "ckpt_nonreentrant", "ckpt_reentrant"):
            results = {}
            for inplace in (False, True):
                x = x0.clone().requires_grad_()
                s = s0.clone().requires_grad_()
                w = w0.clone().requires_grad_()
                b = b0.clone().requires_grad_()
                if mode == "direct":
                    out = _forward_once(x, s, w, b, inplace=inplace, check_ptr=True)
                else:
                    use_reentrant = mode == "ckpt_reentrant"
                    out = checkpoint(
                        lambda x_, s_, w_, b_: _forward_once(x_, s_, w_, b_, inplace=inplace, check_ptr=True),
                        x,
                        s,
                        w,
                        b,
                        use_reentrant=use_reentrant,
                    )
                ((out * loss_w).sum() + out.pow(2).sum()).backward()
                results[inplace] = (out.detach(), x.grad, s.grad, w.grad, b.grad)
            for idx in range(5):
                torch.testing.assert_close(results[True][idx], results[False][idx], atol=1e-10, rtol=1e-10)

        # Double-precision gradcheck through the view-returning custom Function.
        x_gc = x0.clone().requires_grad_()
        s_gc = s0.clone().requires_grad_()
        w_gc = w0.clone().requires_grad_()
        b_gc = b0.clone().requires_grad_()
        assert torch.autograd.gradcheck(
            lambda x_, s_, w_, b_: _forward_once(x_, s_, w_, b_, inplace=True, check_ptr=True),
            (x_gc, s_gc, w_gc, b_gc),
            eps=1e-6,
            atol=1e-4,
        )

        # ``torch.compile`` must cleanly fall back to functional scatter without Dynamo view+inplace errors.
        def _compiled_fn(x_, s_, w_, b_):
            return _forward_once(x_, s_, w_, b_, inplace=True, check_ptr=False)

        compiled = torch.compile(_compiled_fn, backend="aot_eager")
        xc = x0.to(torch.float32).clone().requires_grad_()
        sc = s0.to(torch.float32).clone().requires_grad_()
        wc = w0.to(torch.float32).clone().requires_grad_()
        bc = b0.to(torch.float32).clone().requires_grad_()
        oc = compiled(xc, sc, wc, bc)
        oc.sum().backward()
        assert xc.grad is not None and sc.grad is not None and wc.grad is not None and bc.grad is not None

    def test_match_input_ids_never_merges_distinct_real_tokens(self):
        # Distinct real tokens [1, 2, 3] and [9, 2, 4] sharing colliding match_input_ids [-2, 2]
        # must NOT merge edge 0 and corrupt sample 1's real input token 9 into 1.
        out = pack_samples_to_tree(
            [[1, 2, 3], [9, 2, 4]],
            [[IGNORE_IDX, IGNORE_IDX, IGNORE_IDX], [IGNORE_IDX, IGNORE_IDX, 4]],
            pack_max_length=8,
            advantages_list=[0.0, 1.0],
            match_input_ids_list=[[-2, 2, 3], [-2, 2, 4]],
            loss_reduction="token",
        )
        assert out.num_real_tokens == 4
        assert out.input_ids[0, out.sample_token_indices[0]].tolist() == [1, 2]
        assert out.input_ids[0, out.sample_token_indices[1]].tolist() == [9, 2]
        # SFT mode also preserves distinct real tokens even under colliding match_input_ids.
        out_sft = pack_samples_to_tree(
            [[1, 2, 3], [9, 2, 4]],
            [[1, 2, 3], [9, 2, 4]],
            pack_max_length=8,
            match_input_ids_list=[[-2, 2, 3], [-2, 2, 4]],
            loss_reduction="token",
        )
        assert out_sft.num_real_tokens == 4
        assert out_sft.input_ids[0, out_sft.sample_token_indices[0]].tolist() == [1, 2]
        assert out_sft.input_ids[0, out_sft.sample_token_indices[1]].tolist() == [9, 2]


class TestMultimodalTreePackingTier2:
    """CPU correctness & gradient parity tests for Tier 2 image prefix-tree packing."""

    def test_bfs_multi_root_multi_turn_image_permutation_and_3d_mrope(self):
        import numpy as np

        IMG = 99
        # Sample 0: Prompt1 [1, IMG, IMG, 2] -> Turn1 [10, IMG, IMG, 11] (ImgA + ImgB)
        # Sample 1: Prompt1 [1, IMG, IMG, 2] -> Turn1 [20, IMG, IMG, 21] (ImgA + ImgC)
        # Sample 2: Prompt2 [5, IMG, IMG, 6] -> Text [30, 31, 32, 33]   (ImgD only)
        # BFS level order puts Prompt1 (ImgA) & Prompt2 (ImgD) at Level 0, then Branch0 (ImgB) & Branch1 (ImgC) at Level 1!
        s0 = [1, IMG, IMG, 2, 10, IMG, IMG, 11, 12]
        s1 = [1, IMG, IMG, 2, 20, IMG, IMG, 21, 22]
        s2 = [5, IMG, IMG, 6, 30, 31, 32, 33, 34]
        l0 = [-100, -100, -100, -100, -100, -100, -100, 11, 12]
        l1 = [-100, -100, -100, -100, -100, -100, -100, 21, 22]
        l2 = [-100, -100, -100, -100, 30, 31, 32, 33, 34]
        img_spans = [
            [(1, 3, "img_A"), (5, 7, "img_B")],
            [(1, 3, "img_A"), (5, 7, "img_C")],
            [(1, 3, "img_D")],
        ]
        # Build non-trivial 3D MRoPE positions (different T/H/W axes on image tokens).
        def _make_pos3d(n: int, has_second_img: bool, base_id: int) -> np.ndarray:
            pos = np.zeros((3, n), dtype=np.int64)
            for t in range(n):
                pos[:, t] = t
            pos[0, 1:3] = 1
            pos[1, 1:3] = [1, 1]
            pos[2, 1:3] = [1, 2]
            if has_second_img:
                pos[0, 5:7] = 5 + base_id
                pos[1, 5:7] = [2, 2]
                pos[2, 5:7] = [1, 2]
            return pos

        pos_list = [_make_pos3d(8, True, 0), _make_pos3d(8, True, 1), _make_pos3d(8, False, 2)]
        mm_type_list = [
            np.array([0, 1, 1, 0, 0, 1, 1, 0], dtype=np.int64),
            np.array([0, 1, 1, 0, 0, 1, 1, 0], dtype=np.int64),
            np.array([0, 1, 1, 0, 0, 0, 0, 0], dtype=np.int64),
        ]
        out = pack_samples_to_tree(
            [s0, s1, s2],
            [l0, l1, l2],
            pack_max_length=32,
            advantages_list=[0.5, -0.5, 0.25],
            image_spans_list=img_spans,
            position_ids_list=pos_list,
            mm_token_type_ids_list=mm_type_list,
        )
        # 5 input images -> 4 surviving unique images in exact physical BFS order!
        assert len(out.surviving_images) == 4
        # Every surviving image position matches out.input_ids == IMG and out.mm_token_type_ids == 1.
        assert out.mm_token_type_ids is not None
        assert int((out.mm_token_type_ids == 1).sum().item()) == 8
        assert int((out.input_ids == IMG).sum().item()) == 8
        surviving_keys = [img_spans[b][m][2] for _, b, m in out.surviving_images]
        # Level 0 contains both Prompt1 (img_A) and Prompt2 (img_D) BEFORE Level 1 (img_B, img_C)!
        assert set(surviving_keys[:2]) == {"img_A", "img_D"}
        assert set(surviving_keys[2:]) == {"img_B", "img_C"}
        # Physical offsets strictly increasing and aligned with IMG runs.
        phys_positions = [p for p, _, _ in out.surviving_images]
        assert phys_positions == sorted(phys_positions)
        for p in phys_positions:
            assert out.input_ids[0, p : p + 2].tolist() == [IMG, IMG]
            assert out.mm_token_type_ids[0, p : p + 2].tolist() == [1, 1]
        # 3D MRoPE positions match each original sample bitwise along sample_token_indices.
        assert out.position_ids.shape == (3, 1, 32)
        for b, idx in enumerate(out.sample_token_indices):
            gathered = out.position_ids[:, 0, idx].numpy()
            assert np.array_equal(gathered, pos_list[b])

    def test_anti_collision_distinct_images_same_grid_fork_cleanly(self):
        IMG = 99
        # Identical token IDs, identical grid shape, DIFFERENT image keys -> must fork at IMG[0]!
        s0 = [1, 2, IMG, IMG, 3, 4]
        s1 = [1, 2, IMG, IMG, 3, 5]
        l0 = [-100, -100, -100, -100, -100, 4]
        l1 = [-100, -100, -100, -100, -100, 5]
        out = pack_samples_to_tree(
            [s0, s1],
            [l0, l1],
            pack_max_length=16,
            advantages_list=[1.0, -1.0],
            image_spans_list=[[(2, 4, "cat_img")], [(2, 4, "dog_img")]],
        )
        # Prefix [1, 2] shared (2 tokens) + 2 distinct branches of 3 tokens each = 8 tokens total.
        assert out.num_real_tokens == 8
        assert len(out.surviving_images) == 2
        assert int((out.input_ids == IMG).sum().item()) == 4

    def test_moe_r3_mid_image_divergence_atomic_rewind_and_bucket_scan(self):
        import numpy as np

        IMG = 99
        # 3 siblings share prefix [1, IMG, IMG, IMG, IMG, 2] (4-token image at [1, 5)):
        # - Sample 0 and Sample 1 diverge on R3 routed_experts at token 3 (MIDDLE of the 4-token image!)
        # - Sample 2 matches Sample 1's R3 routes across the whole image -> must merge with Sample 1!
        s0 = [1, IMG, IMG, IMG, IMG, 2, 10, 11]
        s1 = [1, IMG, IMG, IMG, IMG, 2, 20, 21]
        s2 = [1, IMG, IMG, IMG, IMG, 2, 30, 31]
        l0 = [-100, -100, -100, -100, -100, -100, 10, 11]
        l1 = [-100, -100, -100, -100, -100, -100, 20, 21]
        l2 = [-100, -100, -100, -100, -100, -100, 30, 31]
        r0 = torch.full((7, 2, 2), 1, dtype=torch.uint16)
        r1 = r0.clone()
        r1[3, 0, 0] = 7  # Diverges at offset 2 INSIDE the 4-token image [1, 5)!
        r2 = r1.clone()  # Matches Sample 1's R3 routes!
        spans = [[(1, 5, "shared_img")], [(1, 5, "shared_img")], [(1, 5, "shared_img")]]
        out = pack_samples_to_tree(
            [s0, s1, s2],
            [l0, l1, l2],
            pack_max_length=32,
            advantages_list=[0.1, 0.2, 0.3],
            routed_experts_list=[r0, r1, r2],
            image_spans_list=spans,
            mm_token_type_ids_list=[
                np.array([0, 1, 1, 1, 1, 0, 0], dtype=np.int64),
                np.array([0, 1, 1, 1, 1, 0, 0], dtype=np.int64),
                np.array([0, 1, 1, 1, 1, 0, 0], dtype=np.int64),
            ],
        )
        # Atomic rewind forks the ENTIRE 4-token image at pos 1 (never fractional!), while Sample 2 merges onto Sample 1!
        assert len(out.surviving_images) == 2
        assert int((out.input_ids == IMG).sum().item()) == 8
        assert out.mm_token_type_ids is not None
        assert int((out.mm_token_type_ids == 1).sum().item()) == 8
        # Verify routed_experts along every sample's physical indices match original R3 exactly.
        assert out.routed_experts is not None
        for idx, ref_r in zip(out.sample_token_indices, (r0, r1, r2)):
            assert torch.equal(out.routed_experts.to(torch.int32)[idx], ref_r.to(torch.int32))

    def test_vit_projector_and_llm_gradient_parity_shared_image_k4(self):
        import numpy as np

        from xtuner.v1.ops.tree_packing import eager_tree_attention_from_meta

        IMG = 15
        torch.manual_seed(42)
        hidden = 16
        # Tiny ViT + Projector + LLM block proving 1x ViT pass in tree == 4x ViT passes in linear!
        vit_proj = torch.nn.Sequential(torch.nn.Linear(4, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden))
        embed = torch.nn.Embedding(32, hidden)
        q_proj = torch.nn.Linear(hidden, hidden, bias=False)
        k_proj = torch.nn.Linear(hidden, hidden, bias=False)
        v_proj = torch.nn.Linear(hidden, hidden, bias=False)
        lm_head = torch.nn.Linear(hidden, 32, bias=False)

        img_pixels = torch.randn(2, 4)  # 2 merged visual tokens
        samples = [
            [1, IMG, IMG, 2, 10 + i, 20 + i]
            for i in range(4)
        ]
        labels = [[-100, -100, -100, -100, 10 + i, 20 + i] for i in range(4)]
        advs = [0.5, -0.25, 0.75, -0.5]
        spans = [[(1, 3, "same_img")] for _ in range(4)]
        mm_types = [np.array([0, 1, 1, 0, 0], dtype=np.int64) for _ in range(4)]
        tree = pack_samples_to_tree(
            samples,
            labels,
            pack_max_length=32,
            advantages_list=advs,
            image_spans_list=spans,
            mm_token_type_ids_list=mm_types,
        )
        assert len(tree.surviving_images) == 1  # ViT runs 1x instead of 4x!

        def _zero_grads():
            for m in (vit_proj, embed, q_proj, k_proj, v_proj, lm_head):
                m.zero_grad()

        # 1. Tree forward + backward (1 ViT pass for all 4 branches).
        _zero_grads()
        vit_feats_tree = vit_proj(img_pixels)  # (2, hidden)
        h_tree = embed(tree.input_ids)
        mask_tree = tree.mm_token_type_ids == 1
        h_tree = h_tree.clone()
        h_tree[mask_tree] = h_tree[mask_tree] * 0.0 + vit_feats_tree
        q_t = q_proj(h_tree).view(1, 32, 2, 8).transpose(1, 2)
        k_t = k_proj(h_tree).view(1, 32, 2, 8).transpose(1, 2)
        v_t = v_proj(h_tree).view(1, 32, 2, 8).transpose(1, 2)
        attn_t = eager_tree_attention_from_meta(q_t, k_t, v_t, tree.tree_meta).reshape(1, 32, hidden)
        logits_t = lm_head(attn_t)
        logp_t = torch.log_softmax(logits_t, dim=-1)
        valid_t = tree.shifted_labels != -100
        safe_lbl_t = tree.shifted_labels.clamp(min=0)
        tok_lp_t = logp_t.gather(-1, safe_lbl_t.unsqueeze(-1)).squeeze(-1)
        loss_tree = -(tok_lp_t * tree.advantages * valid_t.float()).sum()
        loss_tree.backward()
        tree_grads = [p.grad.clone() for m in (vit_proj, embed, q_proj, k_proj, v_proj, lm_head) for p in m.parameters()]

        # 2. Linear reference forward + backward (4 separate ViT passes).
        _zero_grads()
        loss_lin = torch.tensor(0.0)
        for s_toks, s_lbls, adv in zip(samples, labels, advs):
            ids = torch.tensor([s_toks[:-1]], dtype=torch.long)
            lbl = torch.tensor([s_lbls[1:]], dtype=torch.long)
            vit_f = vit_proj(img_pixels)
            h_l = embed(ids).clone()
            m_l = ids == IMG
            h_l[m_l] = h_l[m_l] * 0.0 + vit_f
            L = ids.shape[1]
            q_l = q_proj(h_l).view(1, L, 2, 8).transpose(1, 2)
            k_l = k_proj(h_l).view(1, L, 2, 8).transpose(1, 2)
            v_l = v_proj(h_l).view(1, L, 2, 8).transpose(1, 2)
            attn_l = F.scaled_dot_product_attention(q_l, k_l, v_l, is_causal=True).transpose(1, 2).reshape(1, L, hidden)
            logits_l = lm_head(attn_l)
            logp_l = torch.log_softmax(logits_l, dim=-1)
            valid_l = lbl != -100
            tok_lp_l = logp_l.gather(-1, lbl.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            loss_lin = loss_lin - (tok_lp_l * adv * valid_l.float()).sum()
        loss_lin.backward()
        lin_grads = [p.grad.clone() for m in (vit_proj, embed, q_proj, k_proj, v_proj, lm_head) for p in m.parameters()]

        torch.testing.assert_close(loss_tree, loss_lin, atol=1e-5, rtol=1e-5)
        for gt, gl in zip(tree_grads, lin_grads):
            torch.testing.assert_close(gt, gl, atol=1e-5, rtol=1e-5)

    def test_pack_samples_to_tree_accepts_2d_numpy_mm_token_type_ids(self):
        import numpy as np

        IMG = 15
        out = pack_samples_to_tree(
            [[1, IMG, IMG, 2, 10], [1, IMG, IMG, 2, 11]],
            [[-100, -100, -100, -100, 10], [-100, -100, -100, -100, 11]],
            pack_max_length=16,
            advantages_list=[0.1, -0.1],
            image_spans_list=[[(1, 3, "same")], [(1, 3, "same")]],
            mm_token_type_ids_list=[
                np.array([[0, 1, 1, 0]], dtype=np.int64),
                np.array([[0, 1, 1, 0]], dtype=np.int64),
            ],
        )
        assert out.mm_token_type_ids is not None
        assert out.mm_token_type_ids.shape == (1, 16)
        assert int((out.mm_token_type_ids == 1).sum().item()) == 2
        assert len(out.surviving_images) == 1
