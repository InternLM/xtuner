"""ConceptLM packed 序列变换（``concept_sequence``）回归测试。

这些 helper 决定 token 与"概念"之间怎么换算，参考实现
（``conceptlm/sequence.py``）的语义必须逐条保住，XTuner 侧额外要容忍**不按 chunk 对齐**
的 packed 文档（dolma3 数据里是 ``[8191, 1]`` 这种形状）：

TestConceptSequenceMerge
    test_document_lengths_reads_packed_boundaries: 从 cu_seq_lens 读回每个文档的 token 数。
    test_meanpooling_first_last: 三种归并方式取值与手算一致。
    test_unaligned_document_pools_aligned_prefix: 未对齐文档只归并 chunk 对齐前缀。
    test_short_document_collapses_to_mean: 短于一个 chunk 的文档退化为均值单概念。
TestConceptSequenceExpand
    test_shift_feature_shifts_by_chunk_minus_one: shift_feature 时按 chunk-1 右移（前导补零）。
    test_no_shift_repeats_in_place: 关闭 shift 时概念原地重复。
    test_unaligned_tail_tokens_get_zero_features: 未对齐文档的尾部 token 概念特征为零。
TestConceptSequenceHlm
    test_shift_concepts_left_targets_next_concept: HLM 目标是同文档的下一个概念。
    test_successor_mask_is_batch_major: successor mask 为 batch-major 且文档末尾无效。
TestConceptSequenceContext
    test_concept_context_positions_and_bounds: 概念 context 的位置按 chunk 缩放、边界正确。
"""

import json
from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.concept_sequence import (
    ConceptChunkMerger,
    build_concept_context,
    concept_valid_mask,
    document_lengths,
    expand_concepts,
    merge_chunks,
    next_concept_mse,
    shift_concepts_left,
    successor_mask,
    token_valid_mask,
    validate_concept_documents,
)


def _seq_ctx(lengths: list[int], hidden: torch.Tensor) -> SequenceContext:
    total = sum(lengths)
    boundaries = [0]
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
    cu = torch.tensor(boundaries, dtype=torch.int32)
    return SequenceContext(
        input_ids=None,
        inputs_embeds=hidden,
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=max(lengths),
        max_length_k=max(lengths),
        position_ids=torch.arange(total).unsqueeze(0),
        device=hidden.device,
        num_padding=0,
        sequence_parallel_mesh=None,
    )


class TestConceptSequenceMerge:
    def test_document_lengths_reads_packed_boundaries(self):
        hidden = torch.arange(12, dtype=torch.float32).reshape(1, 12, 1)
        assert document_lengths(_seq_ctx([8, 4], hidden)) == [8, 4]

    def test_meanpooling_first_last(self):
        hidden = torch.arange(12, dtype=torch.float32).reshape(1, 12, 1)
        concepts, concept_lengths = merge_chunks(hidden, [8, 4], chunk_size=4, method="meanpooling")
        assert concept_lengths == [2, 1]
        assert torch.allclose(concepts[0, :, 0], torch.tensor([1.5, 5.5, 9.5]))

        first, _ = merge_chunks(hidden, [8, 4], chunk_size=4, method="first")
        last, _ = merge_chunks(hidden, [8, 4], chunk_size=4, method="last")
        assert torch.allclose(first[0, :, 0], torch.tensor([0.0, 4.0, 8.0]))
        assert torch.allclose(last[0, :, 0], torch.tensor([3.0, 7.0, 11.0]))

    def test_unaligned_document_pools_aligned_prefix(self):
        hidden = torch.arange(9, dtype=torch.float32).reshape(1, 9, 1)
        concepts, concept_lengths = merge_chunks(hidden, [9], chunk_size=4)
        assert concept_lengths == [2]
        assert torch.allclose(concepts[0, :, 0], torch.tensor([1.5, 5.5]))

    def test_short_document_collapses_to_mean(self):
        hidden = torch.arange(4, dtype=torch.float32).reshape(1, 4, 1)
        concepts, concept_lengths = merge_chunks(hidden, [3, 1], chunk_size=4)
        assert concept_lengths == [1, 1]
        assert torch.allclose(concepts[0, :, 0], torch.tensor([1.0, 3.0]))


class TestConceptSequenceExpand:
    def test_shift_feature_shifts_by_chunk_minus_one(self):
        concepts = torch.tensor([1.5, 5.5, 9.5], dtype=torch.float32).reshape(1, 3, 1)
        expanded = expand_concepts(concepts, [8, 4], [2, 1], chunk_size=4, shift_feature=True)
        assert expanded.shape == (1, 12, 1)
        expected = torch.tensor([0.0, 0.0, 0.0, 1.5, 1.5, 1.5, 1.5, 5.5, 0.0, 0.0, 0.0, 9.5])
        assert torch.allclose(expanded[0, :, 0], expected)

    def test_no_shift_repeats_in_place(self):
        concepts = torch.tensor([1.5, 5.5, 9.5], dtype=torch.float32).reshape(1, 3, 1)
        expanded = expand_concepts(concepts, [8, 4], [2, 1], chunk_size=4, shift_feature=False)
        expected = torch.tensor([1.5] * 4 + [5.5] * 4 + [9.5] * 4)
        assert torch.allclose(expanded[0, :, 0], expected)

    def test_unaligned_tail_tokens_get_zero_features(self):
        concepts = torch.tensor([1.5, 5.5], dtype=torch.float32).reshape(1, 2, 1)
        expanded = expand_concepts(concepts, [9], [2], chunk_size=4, shift_feature=True)
        assert expanded.shape == (1, 9, 1)
        assert torch.allclose(expanded[0, :, 0], torch.tensor([0.0, 0.0, 0.0, 1.5, 1.5, 1.5, 1.5, 5.5, 0.0]))


class TestConceptSequenceHlm:
    def test_shift_concepts_left_targets_next_concept(self):
        concepts = torch.tensor([1.5, 5.5, 9.5], dtype=torch.float32).reshape(1, 3, 1)
        target = shift_concepts_left(concepts, [2, 1])
        assert torch.allclose(target[0, :, 0], torch.tensor([5.5, 0.0, 9.5]))

    def test_successor_mask_is_batch_major(self):
        mask = successor_mask([2, 1], batch_size=1, device=torch.device("cpu"))
        assert mask.shape == (1, 3)
        assert mask.tolist() == [[True, False, False]]
        # 只有第一个概念有后继，其余（文档末尾 / 单概念文档）都不参与 HLM
        concepts = torch.tensor([[1.5, 5.5, 9.5]])
        assert concepts[mask].tolist() == [1.5]

    def test_next_concept_mse_ignores_invalid_values_and_zeroes_gradient(self):
        predicted = torch.tensor(
            [[[1.0, 2.0], [1e6, 1e6], [3.0, 4.0], [5.0, 6.0]]],
            dtype=torch.float64,
            requires_grad=True,
        )
        target = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [1e6, 1e6]]], dtype=torch.float64)
        valid_mask = torch.tensor([[True, True, False, False]])
        actual, count = next_concept_mse(predicted, target, [4], valid_mask)
        per_concept = torch.nn.functional.mse_loss(
            predicted.float(), shift_concepts_left(target, [4]).float(), reduction="none"
        ).mean(dim=-1)
        valid = successor_mask([4], 1, predicted.device) & shift_concepts_left(valid_mask, [4])
        assert valid.tolist() == [[True, False, False, False]]
        expected = per_concept.masked_select(valid).sum()
        expected.backward()
        expected_grad = predicted.grad.detach().clone()
        predicted.grad = None
        actual.backward()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(count, valid.sum().to(torch.float32))
        torch.testing.assert_close(predicted.grad, expected_grad)
        assert torch.count_nonzero(predicted.grad[0, 1]) == 0
        assert torch.count_nonzero(predicted.grad[0, 3]) == 0
        assert torch.isfinite(predicted.grad).all()


class TestConceptSequenceContext:
    def test_concept_context_positions_and_bounds(self):
        concepts = torch.zeros(1, 3, 1)
        ctx = build_concept_context(concepts, [2, 1], chunk_size=4)
        assert ctx.cu_seq_lens_q.tolist() == [0, 2, 3]
        assert ctx.position_ids.tolist() == [[0, 4, 0]]
        assert ctx.inputs_embeds.shape == (1, 3, 1)
        assert int(ctx.max_length_q) == 2


class TestNcpConceptBoundary:
    def test_strict_alignment_is_opt_in(self):
        hidden = torch.arange(9, dtype=torch.float32).reshape(1, 9, 1)
        # Existing dense callers retain their partial-tail contract.
        concepts, lengths = merge_chunks(hidden, [9], 4)
        assert lengths == [2]
        torch.testing.assert_close(concepts.flatten(), torch.tensor([1.5, 5.5]))
        with pytest.raises(ValueError, match="divisible by chunk_size"):
            validate_concept_documents(_seq_ctx([8, 1], hidden), 4)
        assert validate_concept_documents(_seq_ctx([8, 4], torch.zeros(1, 12, 1)), 4) == [8, 4]

    @pytest.mark.parametrize("problem", ["sp", "boundaries", "coverage", "batch", "zero_length"])
    def test_invalid_ncp_context_rejected(self, problem):
        context = _seq_ctx([8, 4], torch.zeros(1, 12, 2))
        if problem == "sp":
            context.sequence_parallel_mesh = SimpleNamespace(size=lambda: 2)
        elif problem == "boundaries":
            context.cu_seq_lens_k = torch.tensor([0, 4, 12], dtype=torch.int32)
        elif problem == "coverage":
            context.inputs_embeds = torch.zeros(1, 8, 2)
        elif problem == "batch":
            context.inputs_embeds = torch.zeros(2, 12, 2)
        else:
            context.cu_seq_lens_q = context.cu_seq_lens_k = torch.tensor([0, 8, 8, 12], dtype=torch.int32)
        with pytest.raises(ValueError):
            validate_concept_documents(context, 4)

    def test_single_document_coverage_uses_boundaries_instead_of_max_length(self):
        context = _seq_ctx([12], torch.zeros(1, 8, 2))
        context.max_length_q = context.max_length_k = torch.tensor(8)
        with pytest.raises(ValueError, match="match the input sequence length"):
            validate_concept_documents(context, 4)

    @pytest.mark.parametrize("field", ["max_length_q", "max_length_k"])
    def test_stale_maximum_length_rejected(self, field):
        context = _seq_ctx([8, 4], torch.zeros(1, 12, 2))
        setattr(context, field, torch.tensor(4))
        with pytest.raises(ValueError, match="match the packed document boundaries"):
            validate_concept_documents(context, 4)

    def test_token_and_concept_masks_include_internal_and_trailing_padding(self):
        context = _seq_ctx([8, 4], torch.zeros(1, 12, 1))
        context.num_padding = 2
        labels = torch.tensor([[1, 1, 1, 1, -100, -100, -100, -100, 2, -100, 2, 2]])
        mask = token_valid_mask(context, labels)
        assert mask.tolist() == [[True] * 4 + [False] * 4 + [True] + [False] * 3]
        assert concept_valid_mask(mask, 4).tolist() == [[True, False, True]]
        assert concept_valid_mask(mask, 4, allow_partial=False).tolist() == [[True, False, False]]
        # Combining label masks must not mutate SequenceContext's mask.
        assert token_valid_mask(context).sum() == 10
        with pytest.raises(ValueError, match="token sequence shape"):
            token_valid_mask(context, labels[:, :-1])
        with pytest.raises(ValueError, match="divisible by chunk_size"):
            concept_valid_mask(mask[:, :-1], 4)

    def test_explicit_positions_are_compressed_without_changing_legacy_positions(self):
        concepts = torch.zeros(1, 3, 2)
        source_positions = torch.tensor([[4, 5, 6, 7, 8, 9, 10, 11, 0, 1, 2, 3]])
        context = build_concept_context(concepts, [2, 1], 4, source_positions)
        assert context.position_ids.tolist() == [[1, 2, 0]]
        assert context.cu_seq_lens_q.tolist() == [0, 2, 3]
        assert build_concept_context(concepts, [2, 1], 4).position_ids.tolist() == [[0, 4, 0]]
        source_positions[:, 4] = 9
        with pytest.raises(ValueError, match="concept chunk boundary"):
            build_concept_context(concepts, [2, 1], 4, source_positions)


@pytest.mark.parametrize("method", ["meanpooling", "first", "last"])
def test_stateless_merger_preserves_document_tails_and_gradients(method):
    hidden = torch.arange(12, dtype=torch.float32).reshape(1, 12, 1).requires_grad_()
    merger = ConceptChunkMerger(hidden_size=1, chunk_size=4, method=method)
    calls = []
    handle = merger.register_forward_hook(lambda *args: calls.append(1))
    try:
        actual, lengths = merger(hidden, [9, 3])
    finally:
        handle.remove()
    assert calls == [1]
    assert lengths == [2, 1]
    expected = {
        "meanpooling": [1.5, 5.5, 10.0],
        "first": [0.0, 4.0, 10.0],
        "last": [3.0, 7.0, 10.0],
    }[method]
    torch.testing.assert_close(actual.flatten(), torch.tensor(expected))
    actual.sum().backward()
    expected_grad = torch.zeros_like(hidden)
    if method == "meanpooling":
        expected_grad[:, :8] = 0.25
    elif method == "first":
        expected_grad[:, [0, 4]] = 1
    else:
        expected_grad[:, [3, 7]] = 1
    expected_grad[:, 9:] = 1 / 3
    torch.testing.assert_close(hidden.grad, expected_grad)
    assert merger.state_dict() == {}
    assert merger.init_extra_weights() == set()
    assert merger.extra_parameters == {}


@pytest.mark.parametrize("method,overlap", [("conv", True), ("csa", True), ("csa", False)])
def test_learned_merger_initial_mean_and_initializer(method, overlap):
    torch.manual_seed(19)
    hidden = torch.randn(1, 20, 3)
    merger = ConceptChunkMerger(3, 4, method, csa_overlap=overlap)
    expected, lengths = merge_chunks(hidden, [12, 8], 4)
    actual, actual_lengths = merger(hidden, [12, 8])
    assert actual_lengths == lengths
    assert torch.equal(actual, expected)
    names = set(dict(merger.named_parameters()))
    assert merger.extra_parameters == {name: value.numel() for name, value in merger.named_parameters()}
    assert sum(merger.extra_parameters.values()) == (4 * 3 * 3 + 3 if method == "conv" else 4 * 3 * 3 + 2 * 4 * 3)
    with torch.no_grad():
        for parameter in merger.parameters():
            parameter.fill_(2)
    assert merger.init_extra_weights() == names
    assert all(torch.count_nonzero(parameter) == 0 for parameter in merger.parameters())
    assert torch.equal(merger(hidden, [12, 8])[0], expected)


def _learned_merge_reference(hidden, lengths, size, method, overlap, parameters):
    # Direct per-concept/per-output-channel equation, independent of the vectorized implementation.
    documents = []
    start = 0
    for length in lengths:
        state = hidden[0, start : start + length]
        start += length
        concepts = []
        for offset in range(0, length, size):
            current = state[offset : offset + size]
            mean = current.mean(dim=0)
            if method == "conv":
                delta = sum(current[j] @ parameters["conv_weight"][j] for j in range(size))
                concepts.append(mean + delta + parameters["conv_bias"])
                continue
            scores = [current @ parameters["csa_weight_a"] + parameters["csa_bias_a"]]
            values = [current @ parameters["csa_value_a"]]
            if overlap and offset:
                previous = state[offset - size : offset]
                scores.insert(0, previous @ parameters["csa_weight_b"] + parameters["csa_bias_b"])
                values.insert(0, previous @ parameters["csa_value_b"])
            weights = torch.cat(scores).float().softmax(dim=0).to(hidden.dtype)
            concepts.append(mean + (weights * torch.cat(values)).sum(dim=0))
        documents.append(torch.stack(concepts))
    return torch.cat(documents).unsqueeze(0)


@pytest.mark.parametrize("method,overlap", [("conv", True), ("csa", True), ("csa", False)])
def test_learned_merger_values_and_all_enabled_gradients_match_reference(method, overlap):
    torch.manual_seed(20)
    hidden = torch.randn(1, 15, 3, dtype=torch.float64, requires_grad=True)
    merger = ConceptChunkMerger(3, 3, method, csa_overlap=overlap).double()
    with torch.no_grad():
        for parameter in merger.parameters():
            parameter.normal_(std=0.3)
    reference_hidden = hidden.detach().clone().requires_grad_()
    reference_parameters = {name: value.detach().clone().requires_grad_() for name, value in merger.named_parameters()}
    actual, lengths = merger(hidden, [9, 6])
    expected = _learned_merge_reference(reference_hidden, [9, 6], 3, method, overlap, reference_parameters)
    assert lengths == [3, 2]
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    gradient = torch.randn_like(actual)
    actual.backward(gradient)
    expected.backward(gradient)
    torch.testing.assert_close(hidden.grad, reference_hidden.grad, rtol=1e-6, atol=1e-7)
    for name, parameter in merger.named_parameters():
        expected_gradient = reference_parameters[name].grad
        if method == "csa" and not overlap and name.endswith("_b"):
            assert parameter.grad is None and expected_gradient is None
        else:
            assert parameter.grad is not None and parameter.grad.isfinite().all()
            assert parameter.grad.abs().sum() > 0
            torch.testing.assert_close(parameter.grad, expected_gradient, rtol=2e-6, atol=1e-7)


@pytest.mark.parametrize("method", ["conv", "csa"])
def test_learned_merger_document_isolation_and_state_roundtrip(method):
    torch.manual_seed(21)
    merger = ConceptChunkMerger(2, 2, method)
    with torch.no_grad():
        for parameter in merger.parameters():
            parameter.normal_()
    hidden = torch.randn(1, 10, 2, requires_grad=True)
    packed, lengths = merger(hidden, [6, 4])
    first, _ = merger(hidden[:, :6], [6])
    second, _ = merger(hidden[:, 6:], [4])
    torch.testing.assert_close(packed, torch.cat([first, second], dim=1))
    packed[:, :3].sum().backward()
    assert torch.count_nonzero(hidden.grad[:, 6:]) == 0
    # JSON-compatible construction fields and strict state loading preserve learned behavior.
    config = json.loads(json.dumps({"hidden_size": 2, "chunk_size": 2, "method": method, "csa_overlap": True}))
    restored = ConceptChunkMerger(**config)
    restored.load_state_dict(merger.state_dict(), strict=True)
    torch.testing.assert_close(restored(hidden.detach(), [6, 4])[0], packed.detach())
    assert lengths == [3, 2]


@pytest.mark.parametrize("method", ["conv", "csa"])
def test_learned_merger_rejects_unaligned_documents_before_computation(method):
    merger = ConceptChunkMerger(2, 4, method)
    with pytest.raises(ValueError, match="divisible by chunk_size"):
        merger(torch.zeros(1, 12, 2), [9, 3])


@pytest.mark.parametrize("method", ["conv", "csa"])
def test_learned_merger_meta_materialization_uses_extra_initializer(method):
    with torch.device("meta"):
        merger = ConceptChunkMerger(3, 2, method)
    merger.to_empty(device="cpu")
    names = merger.init_extra_weights()
    assert names == set(dict(merger.named_parameters()))
    assert all(torch.count_nonzero(parameter) == 0 for parameter in merger.parameters())
    states = torch.randn(1, 6, 3)
    assert torch.equal(merger(states, [6])[0], merge_chunks(states, [6], 2)[0])
