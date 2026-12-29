# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 indexer scoring and hierarchical selection, against hand-
written references.

TestFusedIndexerScores
    test_bf16_cutoff: Compare cancellation at the top-k boundary.
    test_head_pair_order: Retain a small addend after cancellation across groups.
    test_native_scores: Preserve the unmodified eager reduction.
    test_fused_scores_match_automodel: Check a partial key tile on CUDA.
"""

import pytest
import torch

from xtuner.v1.model.deepseek_v41.csa2.config import CSA2Config
from xtuner.v1.model.deepseek_v41.csa2.indexer import CSA2Indexer, indexer_scores, select_candidate_blocks, select_topk
from xtuner.v1.model.deepseek_v41.csa2.rope import rope_angles
from xtuner.v1.model.deepseek_v41.csa2.sequence import CSA2Carry, CSA2StaticMeta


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
        automodel_helper = pytest.importorskip("xtuner._testing.deepseek_v41_automodel")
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
