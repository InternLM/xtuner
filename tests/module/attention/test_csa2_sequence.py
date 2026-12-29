# Copyright (c) OpenMMLab. All rights reserved.
"""Compression alignment of a packed row for the DeepSeek-V4.1 CSA²
attention."""

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention.csa2.sequence import compression_aligned_row, document_offsets


def row(lengths, padding=0):
    """One packed row of documents of the given lengths, right-padded with
    ``padding`` tokens."""
    ids = torch.arange(sum(lengths) + padding).view(1, -1)
    segments = [*lengths[:-1], lengths[-1] + padding] if padding else list(lengths)
    cu_seq_lens = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
    return SequenceContext(
        input_ids=ids,
        cu_seq_lens_q=cu_seq_lens,
        cu_seq_lens_k=cu_seq_lens,
        cu_seq_lens_q_cpu=cu_seq_lens,
        max_length_q=max(segments),
        max_length_k=max(segments),
        num_padding=padding,
        device="cpu",
    )


def test_a_row_without_ids_takes_its_length_from_the_embeds():
    ctx = row([4, 8], padding=3).copy(input_ids=None, inputs_embeds=torch.zeros(1, 15, 4))
    assert document_offsets(ctx) == (0, 4, 12)


@pytest.mark.parametrize("shape", [(1, 8, 16), (1, 16, 4)])
def test_compression_aligned_row_without_ids_uses_the_sequence_axis_of_embeds(shape):
    # 无 input_ids 时行宽取 inputs_embeds 的第 1 维：hidden_size 大于或小于 seq_len 都不能拿错维度。
    padding = shape[1] - 8
    ctx = row([3, 5], padding=padding).copy(input_ids=None, inputs_embeds=torch.zeros(shape))
    layout = compression_aligned_row(ctx, alignment=2)
    expected = compression_aligned_row(row([3, 5], padding=padding), alignment=2)
    assert layout is not None and expected is not None
    assert layout.context.input_ids is None
    assert layout.target.shape == (1, shape[1])
    assert layout.source.tolist() == expected.source.tolist()
    assert layout.target.tolist() == expected.target.tolist()
    assert layout.state.doc_offsets == expected.state.doc_offsets
    assert layout.state.token_valid.tolist() == expected.state.token_valid.tolist()
    assert layout.context.position_ids.tolist() == expected.context.position_ids.tolist()


def test_a_misaligned_row_of_a_rollout_maps_its_routed_experts():
    # The second document starts at token 5, off a boundary of 2: the row is re-laid-out and the
    # routed experts follow the aligned row (inserted slots spread over all experts).
    ctx = row([5, 8])
    ctx.rollout_routed_experts = torch.zeros(1)
    layout = compression_aligned_row(ctx, alignment=2)
    assert layout is not None
    routed = torch.arange(13 * 2, dtype=torch.long).view(13, 2)
    mapped = layout.map_routed_experts(routed, n_routed_experts=384)
    assert mapped.shape == (14, 2)
    assert torch.equal(mapped[:5], routed[:5])
    # token 5 is the inserted slot at aligned index 5
    assert mapped[5].tolist() == [(5 * 2 + 0) % 384, (5 * 2 + 1) % 384]
    assert torch.equal(mapped[6:14], routed[5:13])
    # A row already on boundaries keeps its context, rollout experts and all.
    ctx = row([4, 8])
    ctx.rollout_routed_experts = torch.zeros(1)
    assert compression_aligned_row(ctx, alignment=2) is None


@pytest.mark.parametrize("lengths, padding", [([12], 0), ([4, 8], 0), ([4, 8], 2), ([6, 2, 8], 6)])
def test_a_row_whose_documents_start_on_boundaries_is_left_alone(lengths, padding):
    assert compression_aligned_row(row(lengths, padding), alignment=2) is None


def test_every_compression_ratio_of_one_needs_no_alignment():
    assert compression_aligned_row(row([3, 5]), alignment=1) is None


class TestCSA2Tail:
    """验证文档起点已对齐时的末尾压缩组。"""

    @pytest.mark.parametrize("lengths, padding", [([4, 8], 3), ([6, 2, 8], 5), ([3], 0)])
    def test_incomplete_final_group(self, lengths, padding):
        # 最后一篇文档也补齐到压缩组边界，原行 padding 不参与输入或梯度。
        count = sum(lengths)
        layout = compression_aligned_row(row(lengths, padding), alignment=2)
        assert layout.source.tolist() == [[*range(count), *([-1] * (padding + 1))]]
        assert layout.state.doc_offsets[-1] == count + padding + 1
        assert layout.state.seq_ids[0, count:].eq(0).all()
        assert layout.target[0, count:].eq(-1).all()


def test_padding_is_inserted_after_a_document_that_leaves_the_next_one_off_a_boundary():
    layout = compression_aligned_row(row([3, 5], padding=3), alignment=2)
    assert layout.source.tolist() == [[0, 1, 2, -1, 3, 4, 5, 6, 7, -1, -1, -1]]
    assert layout.target.tolist() == [[0, 1, 2, 4, 5, 6, 7, 8, -1, -1, -1]]
    assert layout.state.doc_offsets == (0, 4, 12)
    assert layout.state.token_valid.tolist() == [[True] * 3 + [False] + [True] * 5 + [False] * 3]
    assert layout.state.seq_ids.tolist() == [[1] * 3 + [0] + [2] * 5 + [0] * 3]
    # 末尾三项无效，只为保持行宽并补全最后一个压缩组。
    assert layout.context.cu_seq_lens_q.tolist() == [0, 4, 12]
    assert layout.context.position_ids.tolist() == [[0, 1, 2, 0, 0, 1, 2, 3, 4, 0, 0, 0]]
    assert layout.context.input_ids.tolist() == [[0, 1, 2, 0, 3, 4, 5, 6, 7, 0, 0, 0]]
    assert layout.context.num_padding == 0 and layout.context.mask.all()


def test_only_documents_with_an_odd_span_push_the_next_one():
    layout = compression_aligned_row(row([3, 5, 4], padding=3), alignment=2)
    assert layout.state.doc_offsets == (0, 4, 10, 16)
    assert layout.state.seq_ids.tolist() == [[1] * 3 + [0] + [2] * 5 + [0] + [3] * 4 + [0] * 2]
    assert layout.source.tolist() == [[0, 1, 2, -1, 3, 4, 5, 6, 7, -1, 8, 9, 10, 11, -1, -1]]
    assert layout.context.cu_seq_lens_q.tolist() == [0, 4, 10, 16]


def test_gather_and_restore_round_trip_keeps_real_tokens_and_their_gradients():
    layout = compression_aligned_row(row([3, 5], padding=3), alignment=2)
    values = torch.randn(1, 11, 4, 3, requires_grad=True)
    gathered = layout.gather(values)
    assert gathered.shape == (1, 12, 4, 3)
    assert gathered[0, 9:].eq(0).all()
    assert torch.equal(gathered[0, 3], torch.zeros(4, 3))
    assert torch.equal(gathered[0, [0, 1, 2, 4, 5, 6, 7, 8]], values[0, :8])
    restored = layout.restore(gathered)
    assert torch.equal(restored[0, :8], values[0, :8]) and torch.equal(restored[0, 8:], torch.zeros(3, 4, 3))
    restored.sum().backward()
    assert torch.equal(values.grad[0, :8], torch.ones(8, 4, 3)) and torch.equal(
        values.grad[0, 8:], torch.zeros(3, 4, 3)
    )


def test_token_tensors_and_positions_map_between_the_rows():
    layout = compression_aligned_row(row([3, 5], padding=3), alignment=2)
    tokens = torch.randn(12, 7)
    restored = layout.restore_tokens(tokens)
    assert restored.shape == (11, 7)
    assert torch.equal(restored[[0, 1, 2, 3, 4, 5, 6, 7]], tokens[[0, 1, 2, 4, 5, 6, 7, 8]])
    assert torch.equal(restored[8:], torch.zeros(3, 7))
    assert layout.aligned_positions(torch.tensor([0, 2, 7])).tolist() == [0, 2, 8]


def test_longer_alignments_insert_more_than_one_token():
    layout = compression_aligned_row(row([5, 4]), alignment=4)
    # 5 tokens leave the next document 1 past a boundary of 4: three tokens bring it to 8.
    assert layout.source.tolist() == [[0, 1, 2, 3, 4, -1, -1, -1, 5, 6, 7, 8]]
    assert layout.state.doc_offsets == (0, 8, 12)
