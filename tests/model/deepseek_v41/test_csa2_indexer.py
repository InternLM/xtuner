# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 indexer scoring and hierarchical selection, against hand-
written references.

- TestFusedIndexerScores
  - test_bf16_cutoff: Compare cancellation at the top-k boundary.
  - test_head_pair_order: Retain a small addend after cancellation across groups.
  - test_native_scores: Preserve the unmodified eager reduction.
  - test_fused_scores_match_automodel: Check a partial key tile on CUDA.
- TestCSA2IndexerZeroSyncAndACRecompute
  - test_forward_zero_tolist_sync_with_precomputed_doc_spans
  - test_reentrant_ac_reuses_selection_once_and_preserves_carry_grad
  - test_published_out_handoff_and_replay_tree_spec
  - test_reentrant_ac_cross_layer_index_keys_grad_detached
"""

from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
from torch.utils._pytree import tree_flatten

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core import runtime_compile
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing
from xtuner.v1.model.deepseek_v41.csa2 import indexer as indexer_mod
from xtuner.v1.model.deepseek_v41.csa2.config import CSA2Config
from xtuner.v1.model.deepseek_v41.csa2.indexer import (
    CSA2Indexer,
    indexer_scores,
    select_candidate_blocks,
    select_topk,
)
from xtuner.v1.model.deepseek_v41.csa2.rope import rope_angles
from xtuner.v1.model.deepseek_v41.csa2.sequence import (
    CSA2Carry,
    CSA2StaticMeta,
    compression_aligned_row,
    initial_state,
)
from xtuner.v1.ops.base import OpBackendConfig


def _naive_scores(queries, keys, weights, allowed):
    _, n_queries, heads, _ = queries.shape
    n_keys = keys.shape[1]
    scores = torch.zeros(1, n_queries, n_keys)
    for s in range(n_queries):
        for k in range(n_keys):
            total = 0.0
            for h in range(heads):
                total += max(float(queries[0, s, h] @ keys[0, k]), 0.0) * float(weights[0, s, h])
            scores[0, s, k] = total if allowed[0, s, k] else float("-inf")
    return scores


def test_indexer_scores_sum_relu_over_heads():
    torch.manual_seed(0)
    queries, keys, weights = torch.randn(1, 5, 3, 4), torch.randn(1, 7, 4), torch.rand(1, 5, 3)
    allowed = torch.rand(1, 5, 7) > 0.3
    torch.testing.assert_close(
        indexer_scores(queries, keys, weights, allowed), _naive_scores(queries, keys, weights, allowed)
    )


def test_candidate_blocks_keep_the_top_blocks_and_the_latest_one():
    invisible = float("-inf")
    # 4 blocks of 4 keys. Only the first 3 keys are visible; everything from key 3 on scores -inf.
    scores = torch.tensor(
        [
            [
                [
                    -1.0,
                    9.0,
                    0.1,
                    invisible,
                    invisible,
                    invisible,
                    invisible,
                    invisible,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    -9.0,
                    -9.0,
                    -9.0,
                    -9.0,
                ]
            ]
        ]
    )
    # The first block is both the latest visible block and the highest; the third outranks the rest.
    keep = select_candidate_blocks(scores, torch.tensor([[[3.0]]]), topk_blocks=2, block_size=4)
    assert keep.tolist() == [[[True, False, True, False]]]
    # With the whole row visible the latest block is still kept although it scores lowest.
    keep = select_candidate_blocks(scores, torch.tensor([[[16.0]]]), topk_blocks=2, block_size=4)
    assert keep.tolist() == [[[True, False, False, True]]]


def test_candidate_blocks_always_keep_the_latest_visible_block():
    scores = torch.tensor([[[9.0, 9.0, 9.0, 9.0, 0.1, 0.1, 0.1, 0.1, -9.0, -9.0, -9.0, -9.0]]])
    # Eight visible keys: the latest visible block is the second one, although the first scores
    # far higher. With one block to keep, the latest one wins.
    keep = select_candidate_blocks(scores, torch.tensor([[[8.0]]]), topk_blocks=1, block_size=4)
    assert keep.tolist() == [[[False, True, False]]]


def test_topk_is_ascending_and_marks_invisible_rows():
    invisible = float("-inf")
    scores = torch.tensor([[[0.5, invisible, 2.0, 0.1, invisible]], [[invisible] * 5]])
    key_ids = torch.arange(5)
    chosen = select_topk(scores, key_ids, topk=3)
    assert chosen.tolist() == [[[0, 2, 3]], [[-1, -1, -1]]]
    # Fewer visible keys than ``topk``: the three visible keys, ascending, plus one absent slot.
    chosen = select_topk(scores[:1, :1], key_ids, topk=4)
    assert [key for key in chosen[0, 0].tolist() if key >= 0] == [0, 2, 3]
    assert select_topk(scores, key_ids, topk=10).shape == (2, 1, 5)


def _config(**overrides):
    values = dict(
        num_attention_heads=2,
        head_dim=8,
        qk_rope_head_dim=4,
        q_lora_rank=8,
        o_lora_rank=8,
        o_groups=1,
        sliding_window=4,
        rms_norm_eps=1e-20,
        rope_theta=10000.0,
        compress_ratios=[0, 0, 2, 2, 1, 1],
        compress_rope_theta=160000.0,
        kv_source_layer_ids=[2, 4],
        index_source_layer_ids=[2, 4, 5],
        index_n_heads=2,
        index_head_dim=8,
        index_topk=3,
        candidate_source_layer_id=4,
        candidate_topk_blocks=2,
        candidate_block_size=2,
    )
    values.update(overrides)
    return CSA2Config(**values)


def _inputs(seed, sequence=12, ratio=2):
    torch.manual_seed(seed)
    hidden = 16
    position_ids = torch.arange(sequence).unsqueeze(0)
    return dict(
        hidden_states=torch.randn(1, sequence, hidden),
        query_latent=torch.randn(1, sequence, 8),
        latent=torch.randn(1, sequence // ratio, 8),
        angles=rope_angles(position_ids, dim=4, theta=10000.0, scaling=None),
        compressed_angles=rope_angles(position_ids[:, ::ratio], dim=4, theta=160000.0),
        positions=torch.arange(sequence),
        offsets=(0, sequence),
    )


def _base_meta():
    """The per-forward static metadata of one unpacked row of 12 tokens."""
    return CSA2StaticMeta(
        token_valid=torch.ones(1, 12, dtype=torch.bool),
        seq_ids=torch.ones(1, 12, dtype=torch.long),
        doc_offsets=(0, 12),
    )


def _randomize(module, scale=0.5):
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn_like(parameter) * scale)


def test_full_layer_publishes_keys_and_a_causal_selection():
    config = _config()
    indexer = CSA2Indexer(16, config, layer_idx=2)
    _randomize(indexer)
    inputs = _inputs(0)
    carry = indexer(static_meta=_base_meta(), carry=CSA2Carry(), **inputs)
    assert carry.index_keys.shape == (1, 6, 8)
    assert carry.topk_indices.shape == (1, 12, 3)
    for position in range(12):
        visible = (position + 1) // 2
        chosen = [int(k) for k in carry.topk_indices[0, position].tolist() if k >= 0]
        assert all(0 <= key < visible for key in chosen)
        assert chosen == sorted(chosen)
        # A query with fewer visible keys than index_topk gets -1 slots.
        assert len(chosen) == min(3, visible)
    assert not any(parameter.requires_grad for parameter in indexer.parameters())


def test_candidate_pool_is_built_once_and_bounds_the_reindex_selection():
    config = _config(candidate_topk_blocks=1)
    full = CSA2Indexer(16, config, layer_idx=4)
    _randomize(full)
    inputs = _inputs(1, ratio=1)
    carry = full(static_meta=_base_meta(), carry=CSA2Carry(), **inputs)
    assert carry.candidates.shape == (1, 12, 6)
    reindex = CSA2Indexer(16, config, layer_idx=5)
    _randomize(reindex)
    reindexed = reindex(static_meta=_base_meta(), carry=carry, **inputs)
    assert reindexed.index_keys is carry.index_keys
    assert reindexed.candidates is carry.candidates
    block_of_key = torch.arange(12) // 2  # the block each of the 12 keys belongs to
    for position in range(12):
        kept = carry.candidates[0, position, block_of_key]
        for key in reindexed.topk_indices[0, position].tolist():
            assert key == -1 or bool(kept[key]), (position, key)
        assert int(kept.sum()) <= 2 * 2  # at most one candidate block of two keys


def test_reindex_selection_equals_the_full_selection_when_every_block_is_a_candidate():
    config = _config(candidate_topk_blocks=10)
    full = CSA2Indexer(16, config, layer_idx=4)
    _randomize(full)
    inputs = _inputs(2, ratio=1)
    carry = full(static_meta=_base_meta(), carry=CSA2Carry(), **inputs)
    # Every block that holds a visible key is a candidate; later blocks score -inf and are not.
    block_of_key = torch.arange(12) // 2
    for position in range(12):
        visible_blocks = block_of_key[: position + 1].unique()
        assert bool(carry.candidates[0, position, visible_blocks].all()), position
    reindex = CSA2Indexer(16, config, layer_idx=5)
    reindex.load_state_dict(
        {name: value for name, value in full.state_dict().items() if not name.startswith(("wk", "k_norm"))}
    )
    reindexed = reindex(static_meta=_base_meta(), carry=carry, **inputs)
    assert torch.equal(reindexed.topk_indices, carry.topk_indices)


def test_reindex_layer_needs_keys_from_a_full_layer():
    config = _config()
    reindex = CSA2Indexer(16, config, layer_idx=5)
    assert not hasattr(reindex, "wk")
    with pytest.raises(ValueError, match="index keys"):
        reindex(static_meta=_base_meta(), carry=CSA2Carry(), **_inputs(3, ratio=1))


def test_reindex_layer_needs_a_candidate_pool():
    config = _config()
    full = CSA2Indexer(16, config, layer_idx=2)  # index source before the candidate source layer
    _randomize(full)
    carry = full(static_meta=_base_meta(), carry=CSA2Carry(), **_inputs(4))
    reindex = CSA2Indexer(16, config, layer_idx=5)
    _randomize(reindex)
    with pytest.raises(ValueError, match="candidate pool"):
        reindex(static_meta=_base_meta(), carry=carry, **_inputs(4))


def test_documents_must_start_on_a_compression_group():
    config = _config()
    indexer = CSA2Indexer(16, config, layer_idx=2)
    _randomize(indexer)
    # Two documents, the second one starting at token 3: not a boundary of 2-token groups.
    inputs = {**_inputs(5), "offsets": (0, 3, 12)}
    meta = CSA2StaticMeta(
        token_valid=torch.ones(1, 12, dtype=torch.bool),
        seq_ids=torch.tensor([[1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2]]),
        doc_offsets=(0, 3, 12),
    )
    with pytest.raises(ValueError, match="compression groups"):
        indexer(static_meta=meta, carry=CSA2Carry(), **inputs)


def test_more_than_one_row_is_refused():
    # 接口的形状写着 batch，实现只处理一行：给了两行就明确报错，不是悄悄只算第一行。
    indexer = CSA2Indexer(16, _config(), layer_idx=2)
    _randomize(indexer)
    inputs = {
        name: torch.cat([value, value]) if torch.is_tensor(value) and value.shape[0] == 1 else value
        for name, value in _inputs(0).items()
    }
    meta = CSA2StaticMeta(
        token_valid=torch.ones(2, 12, dtype=torch.bool),
        seq_ids=torch.ones(2, 12, dtype=torch.long),
        doc_offsets=(0, 12),
    )
    with pytest.raises(NotImplementedError, match="one row"):
        indexer(static_meta=meta, carry=CSA2Carry(), **inputs)


class TestFusedIndexerScores:
    """验证 BF16 索引器的求和顺序和可见性。"""

    @pytest.mark.parametrize("heads", [8, 16, 32, 64])
    def test_bf16_cutoff(self, heads: int) -> None:
        # 第 0、4 头先做 FP32 加法，半个 ULP 舍入后再与第 2 头抵消，第二个键胜出。
        queries = torch.eye(heads, 128, dtype=torch.bfloat16)[None, None]
        keys = torch.zeros(1, 3, 128, dtype=torch.bfloat16)
        keys[0, 0, [0, 2]] = 1
        keys[0, 0, 4] = 2**-24
        keys[0, 1, 0] = 2**-25
        keys[0, 2, 0] = 2
        weights = torch.ones(1, 1, heads, dtype=torch.bfloat16)
        weights[..., 2] = -1
        allowed = torch.tensor([[True, True, False]])

        scores = indexer_scores(queries, keys, weights, allowed, match_fused_indexer=True)

        assert scores.tolist() == [[[0.0, 2**-25, -torch.inf]]]
        assert select_topk(scores, torch.arange(3), 1).item() == 1

    def test_head_pair_order(self) -> None:
        # 同一线程先累加第 0、8 头，抵消后再加第 1 头的小数，保留它对分数的贡献。
        queries = torch.ones(1, 1, 32, 1, dtype=torch.bfloat16)
        keys = torch.ones(1, 1, 1, dtype=torch.bfloat16)
        weights = torch.zeros(1, 1, 32, dtype=torch.bfloat16)
        weights[..., 0], weights[..., 8], weights[..., 1] = 1, -1, 2**-24
        scores = indexer_scores(queries, keys, weights, torch.tensor([[True]]), match_fused_indexer=True)
        assert scores.item() == 2**-24

    @pytest.mark.parametrize(
        "heads, dtype, match", [(32, torch.bfloat16, False), (2, torch.bfloat16, True), (32, torch.float32, True)]
    )
    def test_native_scores(self, heads: int, dtype: torch.dtype, match: bool) -> None:
        # 默认路径、微型模型和 FP32 仍按原始公式归约。
        gen = torch.Generator().manual_seed(7)
        queries = torch.randn(1, 3, heads, 16, generator=gen, dtype=dtype)
        keys = torch.randn(1, 7, 16, generator=gen, dtype=dtype)
        weights = torch.randn(1, 3, heads, generator=gen, dtype=dtype)
        allowed = torch.ones(3, 7, dtype=torch.bool).tril()
        expected = (torch.einsum("bshd,btd->bsht", queries, keys).relu() * weights.unsqueeze(-1)).sum(2)
        scores = indexer_scores(queries, keys, weights, allowed, match_fused_indexer=match)
        torch.testing.assert_close(scores, expected.masked_fill(~allowed, -torch.inf), atol=0, rtol=0)

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    def test_fused_scores_match_automodel(self) -> None:
        # 非整块长度同时覆盖 GEMM 尾块、正负权重抵消和遮挡区域。
        automodel_helper = pytest.importorskip("tests.model.deepseek_v41._helpers.deepseek_v41_automodel")
        if not torch.cuda.is_bf16_supported() or not automodel_helper.automodel_deepseek_v41_available():
            pytest.skip("requires CUDA BF16 and the NeMo AutoModel reference")
        gen = torch.Generator(device="cuda").manual_seed(63)
        queries = torch.randn(1, 327, 32, 128, device="cuda", generator=gen).bfloat16()
        keys = torch.randn(1, 3021, 128, device="cuda", generator=gen).bfloat16()
        weights = torch.randn(1, 327, 32, device="cuda", generator=gen).bfloat16()
        allowed = torch.rand(327, 3021, device="cuda", generator=gen) > 0.1
        reference = automodel_helper.load_automodel_deepseek_v41().attention
        expected = reference.indexer_scores(queries, keys, weights, allowed[None])

        scores = indexer_scores(queries, keys, weights, allowed, match_fused_indexer=True)

        torch.testing.assert_close(scores, expected, atol=0, rtol=0)


class TestCSA2IndexerZeroSyncAndACRecompute:
    """CSA2Indexer 零 Tensor.tolist() 主机同步与重入 AC reuse_during_recompute 行为测试。"""

    def test_forward_zero_tolist_sync_with_precomputed_doc_spans(self) -> None:
        # 验证 CSA2Indexer.forward 直接消费预计算 doc_spans（含对齐填充、尾部 padding 与直构兜底），全程 0 次 Tensor.tolist()
        # 示例:
        #   packed=[3, 5] + 3 pad -> aligned len=12, doc_spans=((0, 3), (4, 9))
        #   改前: forward 内对 row_valid cumsum + .tolist() 触发同步 -> 改后: 0 次 .tolist() 且填充槽位 topk == -1
        torch_op_cfg = OpBackendConfig(rms_norm="torch")
        config = _config(compress_ratios=[0, 0, 2, 2, 2, 2])
        full = CSA2Indexer(16, config, layer_idx=4, op_cfg=torch_op_cfg)
        reindex = CSA2Indexer(16, config, layer_idx=5, op_cfg=torch_op_cfg)
        _randomize(full)
        _randomize(reindex)

        cu = cast(torch.IntTensor, torch.tensor([0, 3, 11], dtype=torch.int32))
        packed_ctx = SequenceContext(
            input_ids=cast(torch.LongTensor, torch.arange(11).view(1, 11)),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            cu_seq_lens_q_cpu=cu,
            max_length_q=8,
            max_length_k=8,
            num_padding=3,
            device="cpu",
        )
        layout = compression_aligned_row(packed_ctx, alignment=2)
        assert layout is not None and layout.state.doc_spans == ((0, 3), (4, 9))
        aligned_inputs = _inputs(11, sequence=12, ratio=2)
        aligned_inputs["offsets"] = layout.state.doc_offsets

        plain_cu = cast(torch.IntTensor, torch.tensor([0, 4, 12], dtype=torch.int32))
        aligned_plain_ctx = SequenceContext(
            input_ids=cast(torch.LongTensor, torch.arange(12).view(1, 12)),
            cu_seq_lens_q=plain_cu,
            cu_seq_lens_k=plain_cu,
            cu_seq_lens_q_cpu=plain_cu,
            max_length_q=8,
            max_length_k=8,
            num_padding=2,
            device="cpu",
        )
        init_meta = initial_state(aligned_plain_ctx)
        init_inputs = _inputs(12, sequence=12, ratio=2)
        init_inputs["offsets"] = init_meta.doc_offsets

        with patch.object(
            torch.Tensor, "tolist", side_effect=AssertionError("CSA2Indexer.forward must not call Tensor.tolist()")
        ):
            carry = full(static_meta=layout.state, carry=CSA2Carry(), **aligned_inputs)
            reindexed = reindex(static_meta=layout.state, carry=carry, **aligned_inputs)
            init_carry = full(static_meta=init_meta, carry=CSA2Carry(), **init_inputs)
            fallback_carry = full(static_meta=_base_meta(), carry=CSA2Carry(), **_inputs(13, sequence=12, ratio=2))

        # 插入 padding 位置 (3) 与尾部 padding (9..11) 不作为查询，保持 -1
        assert bool((carry.topk_indices[0, 3] == -1).all())
        assert bool((carry.topk_indices[0, 9:] == -1).all())
        assert bool((reindexed.topk_indices[0, 3] == -1).all())
        assert bool((reindexed.topk_indices[0, 9:] == -1).all())
        assert bool((init_carry.topk_indices[0, 10:] == -1).all())
        assert fallback_carry.topk_indices.shape == (1, 12, 3)

    def test_reentrant_ac_reuses_selection_once_and_preserves_carry_grad(self) -> None:
        # 验证重入 AC 下 CSA2Indexer 通过模块级 _csa2_select_indices 仅执行 1 次，且不破坏 carry.compressed_kv 梯度
        # 示例:
        #   Full 块含可训练 compressor + 冻结 CSA2Indexer -> fwd+bwd 共调用 _csa2_select_indices 1 次（非 2 次）
        #   输出与 compressor 权重梯度与无 AC 逐位一致
        torch.manual_seed(17)
        torch_op_cfg = OpBackendConfig(rms_norm="torch")
        config = _config(compress_ratios=[0, 0, 2, 2, 2, 2])

        class _IndexedBlock(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.compressor = nn.Linear(16, 8, bias=False)
                self.indexer = CSA2Indexer(16, config, layer_idx=4, op_cfg=torch_op_cfg)

            def forward(
                self,
                x: torch.Tensor,
                query_latent: torch.Tensor,
                angles: torch.Tensor,
                compressed_angles: torch.Tensor,
                positions: torch.Tensor,
                static_meta: CSA2StaticMeta,
            ) -> tuple[torch.Tensor, CSA2Carry]:
                latent = self.compressor(x[:, ::2, :])
                carry = CSA2Carry(compressed_kv=latent)
                carry = self.indexer(
                    x,
                    query_latent=query_latent,
                    latent=latent,
                    angles=angles,
                    compressed_angles=compressed_angles,
                    static_meta=static_meta,
                    carry=carry,
                    positions=positions,
                    offsets=static_meta.doc_offsets,  # type: ignore[arg-type]
                )
                assert carry.compressed_kv is not None and carry.topk_indices is not None
                safe = carry.topk_indices.clamp_min(0)
                valid = (carry.topk_indices >= 0).unsqueeze(-1).to(x.dtype)
                gathered = (carry.compressed_kv[0, safe[0]] * valid[0]).mean(dim=1).unsqueeze(0)
                return gathered, carry

        eager = _IndexedBlock()
        _randomize(eager.indexer)
        ckpt = _IndexedBlock()
        ckpt.load_state_dict(eager.state_dict())
        ckpt_wrapped = apply_activation_checkpointing(ckpt)

        raw = _inputs(21, sequence=12, ratio=2)
        meta = CSA2StaticMeta(
            token_valid=torch.ones(1, 12, dtype=torch.bool),
            seq_ids=torch.ones(1, 12, dtype=torch.long),
            doc_offsets=(0, 12),
            doc_spans=((0, 12),),
        )
        x_eager = raw["hidden_states"].clone().requires_grad_(True)
        x_ckpt = raw["hidden_states"].clone().requires_grad_(True)

        out_eager, carry_eager = eager(
            x_eager, raw["query_latent"], raw["angles"], raw["compressed_angles"], raw["positions"], meta
        )
        out_eager.square().sum().backward()

        call_count = 0
        orig_select = indexer_mod._csa2_select_indices

        def _counting_select(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return orig_select(*args, **kwargs)

        with patch.object(indexer_mod, "_csa2_select_indices", side_effect=_counting_select):
            out_ckpt, carry_ckpt = ckpt_wrapped(
                x_ckpt, raw["query_latent"], raw["angles"], raw["compressed_angles"], raw["positions"], meta
            )
            out_ckpt.square().sum().backward()

        assert call_count == 1
        assert torch.equal(out_ckpt, out_eager)
        assert torch.equal(carry_ckpt.topk_indices, carry_eager.topk_indices)
        assert ckpt.compressor.weight.grad is not None and eager.compressor.weight.grad is not None
        assert float(ckpt.compressor.weight.grad.abs().sum()) > 0
        torch.testing.assert_close(ckpt.compressor.weight.grad, eager.compressor.weight.grad, atol=0, rtol=0)
        torch.testing.assert_close(x_ckpt.grad, x_eager.grad, atol=0, rtol=0)

    def test_published_out_handoff_and_replay_tree_spec(self) -> None:
        # 验证 _csa2_select_indices 返回 int64 topk_indices 并发布 (keys, cands)，共享 AC 帧重算仅回放 topk_indices 且 carry 结构一致
        torch_op_cfg = OpBackendConfig(rms_norm="torch", sparse_indexer="torch")
        config = _config(compress_ratios=[0, 0, 2, 2, 1, 1])

        class _Block(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.compressor = nn.Linear(16, 8, bias=False)
                self.full = CSA2Indexer(16, config, layer_idx=4, op_cfg=torch_op_cfg)
                self.reindex = CSA2Indexer(16, config, layer_idx=5, op_cfg=torch_op_cfg)
                self.fwd_carries: list[tuple[CSA2Carry, CSA2Carry]] = []
                self.replay_carries: list[tuple[CSA2Carry, CSA2Carry]] = []

            def forward(
                self,
                h: torch.Tensor,
                query_latent: torch.Tensor,
                angles: torch.Tensor,
                compressed_angles: torch.Tensor,
                positions: torch.Tensor,
                meta: CSA2StaticMeta,
            ) -> torch.Tensor:
                latent = self.compressor(h)
                c4 = self.full(
                    h,
                    query_latent=query_latent,
                    latent=latent,
                    angles=angles,
                    compressed_angles=compressed_angles,
                    static_meta=meta,
                    carry=CSA2Carry(compressed_kv=latent),
                    positions=positions,
                    offsets=(0, 12),
                )
                c5 = self.reindex(
                    h,
                    query_latent=query_latent,
                    latent=None,
                    angles=angles,
                    compressed_angles=compressed_angles,
                    static_meta=meta,
                    carry=c4,
                    positions=positions,
                    offsets=(0, 12),
                )
                state = runtime_compile._CURRENT_ACTIVATION_CHECKPOINT.get()
                if state is not None and state[1]:
                    self.replay_carries.append((c4, c5))
                else:
                    self.fwd_carries.append((c4, c5))
                assert c5.topk_indices is not None and c4.topk_indices is not None
                safe = c5.topk_indices.clamp_min(0)
                return latent[0, safe[0]].mean(dim=1).unsqueeze(0)

        torch.manual_seed(23)
        raw_blk = _Block()
        _randomize(raw_blk.full)
        _randomize(raw_blk.reindex)
        wrapped = apply_activation_checkpointing(raw_blk)
        raw = _inputs(23, sequence=12, ratio=1)
        meta = CSA2StaticMeta(
            token_valid=torch.ones(1, 12, dtype=torch.bool),
            seq_ids=torch.ones(1, 12, dtype=torch.long),
            doc_offsets=(0, 12),
            doc_spans=((0, 12),),
        )

        reuse_ret_fwd: list[torch.Tensor] = []
        reuse_ret_replay: list[torch.Tensor] = []
        real_reuse = indexer_mod.reuse_during_recompute

        def _spy_reuse(fn, *args, **kwargs):
            out = real_reuse(fn, *args, **kwargs)
            state = runtime_compile._CURRENT_ACTIVATION_CHECKPOINT.get()
            if state is not None and state[1]:
                reuse_ret_replay.append(out)
            else:
                reuse_ret_fwd.append(out)
            return out

        x = torch.randn(1, 12, 16, requires_grad=True)
        with patch.object(indexer_mod, "reuse_during_recompute", side_effect=_spy_reuse):
            out = wrapped(x, raw["query_latent"], raw["angles"], raw["compressed_angles"], raw["positions"], meta)
            out.square().sum().backward()

        assert len(reuse_ret_fwd) == 2 and len(reuse_ret_replay) == 2
        for a, b in zip(reuse_ret_fwd, reuse_ret_replay):
            assert a.dtype == torch.long and not a.requires_grad and torch.equal(a, b)
        assert len(raw_blk.fwd_carries) == 1 and len(raw_blk.replay_carries) == 1
        f4, f5 = raw_blk.fwd_carries[0]
        r4, r5 = raw_blk.replay_carries[0]
        assert f4.index_keys is not None and f4.candidates is not None
        assert f5.index_keys is not None and f5.candidates is not None
        # 重算出口：owning/候选源层不再发布 keys/candidates，TreeSpec 与首次前向完全一致（已由 _checkpoint_pytree 强校验）
        assert r4.index_keys is None and r4.candidates is None
        assert tree_flatten(f4)[1] == tree_flatten(r4)[1] and tree_flatten(f5)[1] == tree_flatten(r5)[1]
        assert f4.topk_indices is not None and r4.topk_indices is not None
        assert f5.topk_indices is not None and r5.topk_indices is not None
        assert torch.equal(f4.topk_indices, r4.topk_indices) and torch.equal(f5.topk_indices, r5.topk_indices)
        assert x.grad is not None and x.grad.norm().item() > 0

    def test_reentrant_ac_cross_layer_index_keys_grad_detached(self) -> None:
        # 验证重入 AC 标记 carry.index_keys.requires_grad=True 时 Reindex 输出 index_keys 已 detach 且与无 AC 0-bit 一致
        torch_op_cfg = OpBackendConfig(rms_norm="torch", sparse_indexer="torch")
        config = _config(compress_ratios=[0, 0, 2, 2, 1, 1])

        class _Pair(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.compressor = nn.Linear(16, 8, bias=False)
                self.full = CSA2Indexer(16, config, layer_idx=4, op_cfg=torch_op_cfg)
                self.reindex = CSA2Indexer(16, config, layer_idx=5, op_cfg=torch_op_cfg)

            def forward(
                self,
                x: torch.Tensor,
                query_latent: torch.Tensor,
                angles: torch.Tensor,
                compressed_angles: torch.Tensor,
                positions: torch.Tensor,
                meta: CSA2StaticMeta,
            ) -> torch.Tensor:
                latent = self.compressor(x[:, ::1, :])  # ratio 1
                c4 = self.full(
                    x,
                    query_latent=query_latent,
                    latent=latent,
                    angles=angles,
                    compressed_angles=compressed_angles,
                    static_meta=meta,
                    carry=CSA2Carry(compressed_kv=latent),
                    positions=positions,
                    offsets=(0, 12),
                )
                c5 = self.reindex(
                    x,
                    query_latent=query_latent,
                    latent=None,
                    angles=angles,
                    compressed_angles=compressed_angles,
                    static_meta=meta,
                    carry=c4,
                    positions=positions,
                    offsets=(0, 12),
                )
                assert c5.topk_indices is not None and c4.topk_indices is not None
                safe = c5.topk_indices.clamp_min(0)
                return (latent[0, safe[0]]).sum(dim=-1).unsqueeze(0) + c5.topk_indices.sum(-1, keepdim=True).to(
                    x.dtype
                )

        eager = _Pair()
        _randomize(eager.full)
        _randomize(eager.reindex)
        ckpt = _Pair()
        ckpt.load_state_dict(eager.state_dict())
        ckpt_wrapped = apply_activation_checkpointing(ckpt)
        raw = _inputs(37, sequence=12, ratio=1)
        meta = CSA2StaticMeta(
            token_valid=torch.ones(1, 12, dtype=torch.bool),
            seq_ids=torch.ones(1, 12, dtype=torch.long),
            doc_offsets=(0, 12),
            doc_spans=((0, 12),),
        )
        x_e = raw["hidden_states"].clone().requires_grad_(True)
        x_c = raw["hidden_states"].clone().requires_grad_(True)
        y_e = eager(x_e, raw["query_latent"], raw["angles"], raw["compressed_angles"], raw["positions"], meta)
        y_e.square().sum().backward()
        y_c = ckpt_wrapped(x_c, raw["query_latent"], raw["angles"], raw["compressed_angles"], raw["positions"], meta)
        y_c.square().sum().backward()
        assert torch.equal(y_c, y_e)
        assert x_c.grad is not None and x_e.grad is not None and x_c.grad.norm().item() > 0
        torch.testing.assert_close(x_c.grad, x_e.grad, atol=0, rtol=0)
        torch.testing.assert_close(ckpt.compressor.weight.grad, eager.compressor.weight.grad, atol=0, rtol=0)

        # 直接给 Reindex 传入 requires_grad=True 的上游 index_keys，验证 forward 返回的 carry.index_keys 已 detach
        raw = _inputs(39, sequence=12, ratio=1)
        base_carry = eager.full(
            raw["hidden_states"],
            query_latent=raw["query_latent"],
            latent=raw["latent"],
            angles=raw["angles"],
            compressed_angles=raw["compressed_angles"],
            static_meta=meta,
            carry=CSA2Carry(compressed_kv=raw["latent"]),
            positions=raw["positions"],
            offsets=(0, 12),
        )
        assert base_carry.index_keys is not None
        grad_keys = base_carry.index_keys.clone().requires_grad_(True)
        c_out = eager.reindex(
            raw["hidden_states"],
            query_latent=raw["query_latent"],
            latent=None,
            angles=raw["angles"],
            compressed_angles=raw["compressed_angles"],
            static_meta=meta,
            carry=base_carry._replace(index_keys=grad_keys),
            positions=raw["positions"],
            offsets=(0, 12),
        )
        assert c_out.index_keys is not None and not c_out.index_keys.requires_grad and c_out.index_keys.grad_fn is None
