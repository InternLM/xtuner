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

from xtuner.v1.module.attention.csa2.config import CSA2Config
from xtuner.v1.module.attention.csa2.indexer import CSA2Indexer, indexer_scores, select_candidate_blocks, select_topk
from xtuner.v1.module.attention.csa2.rope import rope_cos_sin
from xtuner.v1.module.attention.csa2.state import CSA2State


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
    window_cos, window_sin = rope_cos_sin(position_ids, dim=4, theta=10000.0, scaling=None)
    compressed_cos, compressed_sin = rope_cos_sin(position_ids[:, ::ratio], dim=4, theta=160000.0)
    return dict(
        hidden_states=torch.randn(1, sequence, hidden),
        query_latent=torch.randn(1, sequence, 8),
        latent=torch.randn(1, sequence // ratio, 8),
        window_cos=window_cos,
        window_sin=window_sin,
        compressed_cos=compressed_cos,
        compressed_sin=compressed_sin,
        positions=torch.arange(sequence),
        offsets=(0, sequence),
        real_spans=((0, sequence),),
    )


def _base_state(ratio):
    """The per-forward fields of one unpacked row of 12 tokens."""
    return CSA2State(
        token_valid=torch.ones(1, 12, dtype=torch.bool),
        seq_ids=torch.ones(1, 12, dtype=torch.long),
        doc_offsets=(0, 12),
        compression_ratio=ratio,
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
    state = indexer(state=_base_state(2), **inputs)
    assert state.index_keys.shape == (1, 6, 8)
    assert state.topk_indices.shape == (1, 12, 3)
    for position in range(12):
        visible = (position + 1) // 2
        chosen = [int(k) for k in state.topk_indices[0, position].tolist() if k >= 0]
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
    state = full(state=_base_state(1), **inputs)
    assert state.candidates.shape == (1, 12, 6)
    reindex = CSA2Indexer(16, config, layer_idx=5)
    _randomize(reindex)
    reindexed = reindex(state=state, **inputs)
    assert reindexed.index_keys is state.index_keys
    assert reindexed.candidates is state.candidates
    block_of_key = torch.arange(12) // 2  # the block each of the 12 keys belongs to
    for position in range(12):
        kept = state.candidates[0, position, block_of_key]
        for key in reindexed.topk_indices[0, position].tolist():
            assert key == -1 or bool(kept[key]), (position, key)
        assert int(kept.sum()) <= 2 * 2  # at most one candidate block of two keys


def test_reindex_selection_equals_the_full_selection_when_every_block_is_a_candidate():
    config = _config(candidate_topk_blocks=10)
    full = CSA2Indexer(16, config, layer_idx=4)
    _randomize(full)
    inputs = _inputs(2, ratio=1)
    state = full(state=_base_state(1), **inputs)
    # Every block that holds a visible key is a candidate; later blocks score -inf and are not.
    block_of_key = torch.arange(12) // 2
    for position in range(12):
        visible_blocks = block_of_key[: position + 1].unique()
        assert bool(state.candidates[0, position, visible_blocks].all()), position
    reindex = CSA2Indexer(16, config, layer_idx=5)
    reindex.load_state_dict(
        {name: value for name, value in full.state_dict().items() if not name.startswith(("wk", "k_norm"))}
    )
    reindexed = reindex(state=state, **inputs)
    assert torch.equal(reindexed.topk_indices, state.topk_indices)


def test_reindex_layer_needs_keys_from_a_full_layer():
    config = _config()
    reindex = CSA2Indexer(16, config, layer_idx=5)
    assert not hasattr(reindex, "wk")
    with pytest.raises(ValueError, match="index keys"):
        reindex(state=_base_state(1), **_inputs(3, ratio=1))


def test_reindex_layer_needs_a_candidate_pool():
    config = _config()
    full = CSA2Indexer(16, config, layer_idx=2)  # index source before the candidate source layer
    _randomize(full)
    state = full(state=_base_state(2), **_inputs(4))
    reindex = CSA2Indexer(16, config, layer_idx=5)
    _randomize(reindex)
    with pytest.raises(ValueError, match="candidate pool"):
        reindex(state=state, **_inputs(4))


def test_documents_must_start_on_a_compression_group():
    config = _config()
    indexer = CSA2Indexer(16, config, layer_idx=2)
    _randomize(indexer)
    # Two documents, the second one starting at token 3: not a boundary of 2-token groups.
    inputs = {**_inputs(5), "offsets": (0, 3, 12)}
    state = CSA2State(
        token_valid=torch.ones(1, 12, dtype=torch.bool),
        seq_ids=torch.tensor([[1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2]]),
        doc_offsets=(0, 3, 12),
        compression_ratio=2,
    )
    with pytest.raises(ValueError, match="compression groups"):
        indexer(state=state, **inputs)


def test_more_than_one_row_is_refused():
    # 接口的形状写着 batch，实现只处理一行：给了两行就明确报错，不是悄悄只算第一行。
    from dataclasses import replace

    indexer = CSA2Indexer(16, _config(), layer_idx=2)
    _randomize(indexer)
    inputs = {
        name: torch.cat([value, value]) if torch.is_tensor(value) and value.shape[0] == 1 else value
        for name, value in _inputs(0).items()
    }
    state = replace(
        _base_state(2), token_valid=torch.ones(2, 12, dtype=torch.bool), seq_ids=torch.ones(2, 12, dtype=torch.long)
    )
    with pytest.raises(NotImplementedError, match="one row"):
        indexer(state=state, **inputs)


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


def test_reuse_during_recompute_detaches_cached_float_tensors_and_runs_once():
    from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing, reuse_during_recompute

    calls = 0

    def _frozen_selection(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal calls
        calls += 1
        with torch.no_grad():
            return x.detach() * 2.0, torch.arange(x.shape[1], dtype=torch.int32)

    class _Block(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4))

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            cached_float, cached_idx = reuse_during_recompute(_frozen_selection, x)
            assert not cached_float.requires_grad
            return x * self.weight + cached_float + cached_idx.view(1, -1, 1).to(x.dtype), cached_float

    block = apply_activation_checkpointing(_Block())
    x = torch.randn(1, 5, 4, requires_grad=True)
    out, carried_float = block(x)
    # Autograd attaches a grad_fn to float outputs of the checkpointed forward; replaying must
    # still hand back a detached view rather than re-entering the outer CheckpointFunction.
    assert carried_float.requires_grad
    (out.sum() + carried_float.sum() * 0.0).backward()
    assert calls == 1
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_checkpointed_csa2_stack_reuses_frozen_indexer_across_full_reindex_and_reuse():
    from unittest.mock import patch

    from xtuner.v1.data_proto import SequenceContext
    from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing
    from xtuner.v1.module.attention.csa2.attention import CSA2Attention

    config = _config()
    sequence = 12
    position_ids = torch.arange(sequence, dtype=torch.long).unsqueeze(0)
    cu = torch.tensor([0, sequence], dtype=torch.int32)
    seq_ctx = SequenceContext(
        input_ids=torch.arange(sequence, dtype=torch.long).unsqueeze(0),
        position_ids=position_ids,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        cu_seq_lens_q_cpu=cu,
        max_length_q=sequence,
        max_length_k=sequence,
        device="cpu",
    )

    def _build_stack():
        torch.manual_seed(11)
        layers = torch.nn.ModuleList([CSA2Attention(hidden_size=16, layer_idx=i, config=config) for i in range(6)])
        for layer in layers:
            _randomize(layer, scale=0.2)
        return layers

    eager_layers = _build_stack()
    ckpt_layers = _build_stack()
    for i in range(6):
        ckpt_layers[i].load_state_dict(eager_layers[i].state_dict())
    wrapped = torch.nn.ModuleList([apply_activation_checkpointing(layer) for layer in ckpt_layers])

    pos_emb = (torch.empty(0), torch.empty(0))
    torch.manual_seed(17)
    x_eager = torch.randn(1, sequence, 16, requires_grad=True)
    x_ckpt = x_eager.detach().clone().requires_grad_(True)

    h = x_eager
    state = None
    for layer in eager_layers:
        res = layer(h, pos_emb, seq_ctx, csa2_state=state)
        h = res["projected_output"]
        state = res["csa2_state"]
    h.square().mean().backward()

    indexer_by_id = {id(layer.indexer): i for i, layer in enumerate(ckpt_layers) if layer.indexer is not None}
    indexer_calls: list[int] = []
    orig_indexer_forward = CSA2Indexer.forward

    def _counting_indexer_forward(self, *args, **kwargs):
        indexer_calls.append(indexer_by_id[id(self)])
        return orig_indexer_forward(self, *args, **kwargs)

    with patch.object(CSA2Indexer, "forward", _counting_indexer_forward):
        h_ckpt = x_ckpt
        state_ckpt = None
        for layer in wrapped:
            res = layer(h_ckpt, pos_emb, seq_ctx, csa2_state=state_ckpt)
            h_ckpt = res["projected_output"]
            state_ckpt = res["csa2_state"]
        h_ckpt.square().mean().backward()

    # Layers 2 (Full), 4 (Full+Candidate), and 5 (Reindex) each execute the frozen indexer once,
    # never twice during activation checkpoint recompute.
    assert indexer_calls == [2, 4, 5]
    torch.testing.assert_close(h_ckpt, h, atol=1e-6, rtol=1e-5)
    assert x_ckpt.grad is not None and x_eager.grad is not None
    torch.testing.assert_close(x_ckpt.grad, x_eager.grad, atol=1e-6, rtol=1e-5)


def test_compact_cudnn_topk_indices_preserves_valid_order_and_counts():
    from xtuner.v1.module.attention.csa2.sparse import compact_cudnn_topk_indices

    indices = torch.tensor(
        [
            [-1, 5, -1, 2, 5, -1],
            [-1, -1, -1, -1, -1, -1],
            [0, 1, 2, 3, 4, 5],
        ],
        dtype=torch.int32,
    )
    compacted, lengths = compact_cudnn_topk_indices(indices)
    assert compacted.dtype == torch.int32 and lengths.dtype == torch.int32
    assert lengths.tolist() == [3, 0, 6]
    assert compacted[0, :3].tolist() == [5, 2, 5]
    assert compacted[2].tolist() == [0, 1, 2, 3, 4, 5]
