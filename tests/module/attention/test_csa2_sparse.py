# Copyright (c) OpenMMLab. All rights reserved.
"""Sparse slots and the gathered sparse-attention core of DeepSeek-V4.1
CSA²."""

import math

import pytest
import torch

from xtuner.v1.module.attention.csa2.sparse import plan_sparse_slots, sparse_attention, torch_sparse_attention


def _tokens(seq_ids, padding=0):
    """Build the validity and document-ID tensors of one packed row."""
    sequence = len(seq_ids)
    token_valid = torch.ones(1, sequence, dtype=torch.bool)
    token_valid[0, sequence - padding :] = False
    return token_valid, torch.tensor([seq_ids], dtype=torch.long)


def test_window_slots_follow_the_causal_window():
    token_valid, seq_ids = _tokens([1] * 6)
    slots = plan_sparse_slots(
        token_valid=token_valid,
        seq_ids=None,
        position_ids=torch.arange(6).unsqueeze(0),
        positions=torch.arange(6),
        window_size=3,
        window_length=6,
        kv_length=6,
        main_width=0,
        topk_indices=None,
        pad_multiple=4,
    )
    expected = [
        [0, -1, -1, -1],
        [0, 1, -1, -1],
        [0, 1, 2, -1],
        [1, 2, 3, -1],
        [2, 3, 4, -1],
        [3, 4, 5, -1],
    ]
    assert slots[0].tolist() == expected


@pytest.mark.parametrize(
    "sequence, main_width, topk", [(170, 85, 85), (384, 192, 192), (1000, 500, 500), (2048, 1024, 512), (100, 0, 0)]
)
def test_the_slot_count_is_a_multiple_of_128_by_default(sequence, main_width, topk):
    """The sparse prefill kernel of FlashMLA reads the slots in blocks of 128.

    A row shorter than
    1024 tokens selects fewer than 512 main-KV positions: with 384 tokens the count is 320, which
    padding to 64 left as it was, and the kernel refused the row.
    """
    token_valid, _ = _tokens([1] * sequence)
    indices = torch.full((1, sequence, topk), -1, dtype=torch.long)
    slots = plan_sparse_slots(
        token_valid=token_valid,
        seq_ids=None,
        position_ids=torch.arange(sequence).unsqueeze(0),
        positions=torch.arange(sequence),
        window_size=128,
        window_length=sequence,
        kv_length=sequence + main_width,
        main_width=main_width,
        topk_indices=indices if topk else None,
    )
    expected = min(sequence, 128) + topk
    assert slots.shape[-1] == -(-expected // 128) * 128


def test_window_never_crosses_a_document_boundary():
    token_valid, seq_ids = _tokens([1, 1, 1, 2, 2, 2])
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 2]])
    slots = plan_sparse_slots(
        token_valid=token_valid,
        seq_ids=seq_ids,
        position_ids=position_ids,
        positions=torch.arange(6),
        window_size=4,
        window_length=6,
        kv_length=6,
        main_width=0,
        topk_indices=None,
        pad_multiple=1,
    )
    # Every query lists min(sequence, window) slots. The first token of the second document only
    # sees itself: the window is cut at the document start.
    assert slots[0].tolist() == [
        [0, -1, -1, -1],
        [0, 1, -1, -1],
        [0, 1, 2, -1],
        [3, -1, -1, -1],
        [3, 4, -1, -1],
        [3, 4, 5, -1],
    ]


def test_main_kv_slots_are_shifted_past_the_window_and_padded_queries_get_nothing():
    token_valid, seq_ids = _tokens([1, 1, 1, 2, 2, 2], padding=1)
    topk_indices = torch.tensor([[[0, -1], [1, 0], [-1, -1], [0, -1], [-1, -1], [1, 1]]])
    slots = plan_sparse_slots(
        token_valid=token_valid,
        seq_ids=seq_ids,
        position_ids=torch.tensor([[0, 1, 2, 0, 1, 2]]),
        positions=torch.arange(6),
        window_size=2,
        window_length=6,
        kv_length=8,
        main_width=2,
        topk_indices=topk_indices,
        pad_multiple=4,
    )
    # Main-KV rows 0 and 1 live at 6 and 7 of the concatenated K/V; the last token is padding.
    # The fourth token starts a document, so its window holds only itself.
    assert slots[0].tolist() == [
        [0, -1, 6, -1],
        [0, 1, 7, 6],
        [1, 2, -1, -1],
        [3, -1, 6, -1],
        [3, 4, -1, -1],
        [-1, -1, -1, -1],
    ]


def _naive_attention(query, kv, slots, sinks, scale):
    batch, sequence, heads, dim = query.shape
    out = torch.zeros(batch, sequence, heads, dim, dtype=torch.float64)
    for b in range(batch):
        for s in range(sequence):
            keys = [int(k) for k in slots[b, s].tolist() if k >= 0]
            for h in range(heads):
                logits = [float(query[b, s, h].double() @ kv[b, k].double()) * scale for k in keys]
                logits.append(float(sinks[h]))
                largest = max(logits)
                exps = [math.exp(value - largest) for value in logits]
                acc = torch.zeros(dim, dtype=torch.float64)
                for weight, k in zip(exps[:-1], keys):
                    acc += weight * kv[b, k].double()
                out[b, s, h] = acc / sum(exps)
    return out


def test_gathered_attention_matches_a_naive_softmax_with_sink():
    torch.manual_seed(0)
    query = torch.randn(2, 7, 3, 8)
    kv = torch.randn(2, 11, 8)
    slots = torch.randint(-1, 11, (2, 7, 6))
    slots[0, 2] = -1  # a query without any key
    sinks = torch.randn(3)
    scale = 8**-0.5
    out, log_sum = torch_sparse_attention(query, kv, slots, sinks, scale, row_chunk=3)
    assert out.shape == query.shape
    torch.testing.assert_close(out.double(), _naive_attention(query, kv, slots, sinks, scale), rtol=1e-5, atol=1e-6)
    assert log_sum.shape == (2, 7, 3)  # [batch, sequence, heads]
    torch.testing.assert_close(out[0, 2], torch.zeros(3, 8), rtol=0, atol=0)


def test_gathered_attention_gradients_match_the_naive_autograd_path():
    torch.manual_seed(1)
    query = torch.randn(1, 5, 2, 6, requires_grad=True)
    kv = torch.randn(1, 9, 6, requires_grad=True)
    sinks = torch.randn(2, requires_grad=True)
    slots = torch.tensor([[[0, 1, -1, 2], [1, 0, 3, -1], [2, 1, 0, -1], [3, 2, 1, 0], [-1, -1, -1, -1]]])
    scale = 6**-0.5
    gradient = torch.randn(1, 5, 2, 6)
    torch_sparse_attention(query, kv, slots, sinks, scale, row_chunk=2)[0].backward(gradient)
    grads = (query.grad.clone(), kv.grad.clone(), sinks.grad.clone())
    for tensor in (query, kv, sinks):
        tensor.grad = None
    _naive_attention_differentiable(query, kv, slots, sinks, scale).backward(gradient)
    for actual, expected in zip(grads, (query.grad, kv.grad, sinks.grad)):
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)


def _naive_attention_differentiable(query, kv, slots, sinks, scale):
    """Dense per-query attention with explicit masking, the autograd
    reference."""
    batch, sequence, heads, dim = query.shape
    width = kv.shape[1]
    logits = torch.einsum("bshd,bkd->bshk", query.float(), kv.float()) * scale
    # One extra dummy column receives every absent slot, so a real key is never written twice.
    valid = torch.zeros(batch, sequence, 1, width + 1)
    valid.scatter_(
        -1, torch.where(slots >= 0, slots, width).unsqueeze(2), torch.ones(batch, sequence, 1, slots.shape[-1])
    )
    logits = logits.masked_fill(valid[..., :width] == 0, float("-inf"))
    logits = torch.cat((logits, sinks.float().view(1, 1, heads, 1).expand(batch, sequence, heads, 1)), dim=-1)
    probabilities = torch.softmax(logits, dim=-1)
    return torch.einsum("bshk,bkd->bshd", probabilities[..., :-1], kv.float())


def test_backend_dispatch():
    torch.manual_seed(0)
    query, kv, slots, sinks = (
        torch.randn(1, 4, 2, 8),
        torch.randn(1, 6, 8),
        torch.zeros(1, 4, 4, dtype=torch.long),
        torch.zeros(2),
    )
    eager, _ = sparse_attention(query, kv, slots, sinks, 8**-0.5, backend="torch")
    direct, _ = torch_sparse_attention(query, kv, slots, sinks, 8**-0.5)
    assert torch.equal(eager, direct)
    # The kernel backend says what it cannot take before it reaches a kernel: CPU tensors, more than
    # one packed row. The GPU comparison of the two backends is in test_csa2_attention.py.
    kernel_shape = (1, 4, 64, 512)
    with pytest.raises(RuntimeError, match="CUDA tensors"):
        sparse_attention(
            torch.randn(*kernel_shape),
            torch.randn(1, 6, 512),
            torch.zeros(1, 4, 128, dtype=torch.long),
            torch.zeros(64),
            512**-0.5,
            backend="flash_mla_cudnn",
        )
    with pytest.raises(NotImplementedError, match="one packed row"):
        sparse_attention(
            torch.randn(2, 4, 64, 512),
            torch.randn(2, 6, 512),
            torch.zeros(2, 4, 128, dtype=torch.long),
            torch.zeros(64),
            512**-0.5,
            backend="flash_mla_cudnn",
        )
