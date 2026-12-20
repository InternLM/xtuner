"""MLA FlashAttention numerical parity and deterministic dispatch regressions."""

from types import SimpleNamespace
from typing import cast

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention.concept_ncp_dense_9b import _causal_attention


def _context(lengths: list[int]) -> SequenceContext:
    total = sum(lengths)
    boundaries = [0]
    positions = []
    for length in lengths:
        boundaries.append(boundaries[-1] + length)
        positions.append(torch.arange(length))
    cu = torch.tensor(boundaries, dtype=torch.int32)
    return SequenceContext(
        input_ids=torch.randint(0, 64, (1, total)),
        cu_seq_lens_q=cu,
        cu_seq_lens_k=cu,
        max_length_q=max(lengths),
        max_length_k=max(lengths),
        num_padding=0,
        sequence_parallel_mesh=None,
        device=torch.device("cpu"),
        position_ids=torch.cat(positions).unsqueeze(0),
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA FlashAttention")
class TestMLAFlashAttention:
    @pytest.mark.parametrize("lengths", [[8], [5, 3]])
    @pytest.mark.parametrize("qk_width,value_width", [(12, 8), (8, 16)])
    def test_matches_sdpa_output_and_gradients(self, lengths: list[int], qk_width: int, value_width: int) -> None:
        from xtuner.v1.module.attention.concept_ncp_dense_9b import _causal_attention

        torch.manual_seed(1)
        total = sum(lengths)
        tensors = tuple(
            torch.randn(1, total, 2, width, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for width in (qk_width, qk_width, value_width)
        )
        reference = tuple(tensor.detach().float().requires_grad_() for tensor in tensors)
        doc_ids = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths)).cuda()
        mask = (doc_ids[:, None] == doc_ids[None, :]) & torch.ones(
            total, total, device="cuda", dtype=torch.bool
        ).tril()
        scale = qk_width**-0.5
        expected = torch.nn.functional.scaled_dot_product_attention(
            *(tensor.transpose(1, 2) for tensor in reference), attn_mask=mask, scale=scale
        ).transpose(1, 2)
        actual = _causal_attention(*tensors, _context(lengths).to("cuda"), scale)
        torch.testing.assert_close(actual.float(), expected, rtol=0.02, atol=0.02)
        upstream = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, tensors, upstream)
        expected_grads = torch.autograd.grad(expected, reference, upstream.float())
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad.float(), expected_grad, rtol=0.03, atol=0.02)


class _CpuBackedCudaQuery:
    is_cuda = True

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor
        self.shape = tensor.shape

    def squeeze(self, dim: int) -> torch.Tensor:
        return self.tensor.squeeze(dim)


class TestConceptMLADeterminism:
    @pytest.mark.parametrize("enabled", [False, True])
    @pytest.mark.parametrize("compiled", [False, True])
    def test_flash_attention_follows_global_determinism(
        self, monkeypatch: pytest.MonkeyPatch, enabled: bool, compiled: bool
    ) -> None:
        def flash_attention(query: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            return query * float(bool(kwargs.get("deterministic", False)))

        monkeypatch.setattr("xtuner.v1.ops.flash_attn_varlen_func", flash_attention)
        tensor = torch.ones(1, 4, 2, 8)
        # Exercise CUDA dispatch with CPU-backed tensors; the kernel is a stub.
        query = cast(torch.Tensor, _CpuBackedCudaQuery(tensor))
        offsets = torch.tensor([0, 4], dtype=torch.int32)
        context = cast(
            SequenceContext,
            SimpleNamespace(cu_seq_lens_q=offsets, cu_seq_lens_k=offsets, max_length_q=4, max_length_k=4),
        )
        was_enabled = torch.are_deterministic_algorithms_enabled()
        was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(enabled)
            attention = (
                torch.compile(_causal_attention, backend="eager", fullgraph=True) if compiled else _causal_attention
            )
            actual = attention(query, tensor, tensor, context, 1.0)
            torch.testing.assert_close(actual, tensor * float(enabled), rtol=0, atol=0)
        finally:
            torch.use_deterministic_algorithms(was_enabled, warn_only=was_warn_only)
