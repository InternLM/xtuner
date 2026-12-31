# Copyright (c) OpenMMLab. All rights reserved.
"""Sparse slots and the gathered sparse-attention core of DeepSeek-V4.1
CSA²."""

import math

import pytest
import torch

from xtuner.v1.model.deepseek_v41.csa2.sparse import plan_sparse_slots, sparse_attention
from xtuner.v1.ops.sparse_mla import torch_sparse_mla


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
    out, log_sum = sparse_attention(query, kv, slots, sinks, scale, backend="torch")
    assert out.shape == query.shape
    torch.testing.assert_close(out.double(), _naive_attention(query, kv, slots, sinks, scale), rtol=1e-5, atol=1e-6)
    assert log_sum.shape == (2, 7, 3)  # [batch, sequence, heads]
    torch.testing.assert_close(out[0, 2], torch.zeros(3, 8), rtol=0, atol=0)
    for b in range(2):
        for row_chunk in (2, 3):
            chunked = torch_sparse_mla(
                query[b], kv[b].unsqueeze(1), slots[b].unsqueeze(1), scale, attn_sink=sinks, row_chunk=row_chunk
            )
            torch.testing.assert_close(chunked.raw_output, out[b], atol=0, rtol=0)
            torch.testing.assert_close(chunked.softmax_lse, log_sum[b], atol=0, rtol=0)


def test_gathered_attention_gradients_match_the_naive_autograd_path():
    torch.manual_seed(1)
    query = torch.randn(1, 5, 2, 6, requires_grad=True)
    kv = torch.randn(1, 9, 6, requires_grad=True)
    sinks = torch.randn(2, requires_grad=True)
    slots = torch.tensor([[[0, 1, -1, 2], [1, 0, 3, -1], [2, 1, 0, -1], [3, 2, 1, 0], [-1, -1, -1, -1]]])
    scale = 6**-0.5
    gradient = torch.randn(1, 5, 2, 6)
    sparse_out, _ = sparse_attention(query, kv, slots, sinks, scale, backend="torch")
    chunked = torch_sparse_mla(
        query[0], kv[0].unsqueeze(1), slots[0].unsqueeze(1), scale, attn_sink=sinks, row_chunk=2
    )
    torch.testing.assert_close(chunked.raw_output, sparse_out[0], atol=0, rtol=0)
    chunked.raw_output.backward(gradient[0])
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
    direct = torch_sparse_mla(query[0], kv[0].unsqueeze(1), slots[0].unsqueeze(1), 8**-0.5, attn_sink=sinks)
    assert torch.equal(eager, direct.raw_output.unsqueeze(0))
    # The kernel backend says what it cannot take before it reaches a kernel: CPU tensors, more than
    # one packed row. The GPU comparison of the two backends is in test_csa2_attention.py.
    kernel_shape = (1, 4, 64, 512)
    with pytest.raises(RuntimeError, match="CUDA tensors|FlashMLA|cuDNN"):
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
    empty_out, empty_lse = sparse_attention(
        torch.empty(0, 4, 2, 8),
        torch.empty(0, 6, 8),
        torch.empty(0, 4, 4, dtype=torch.long),
        sinks,
        8**-0.5,
        backend="torch",
    )
    assert empty_out.shape == (0, 4, 2, 8) and empty_lse.shape == (0, 4, 2)
    assert empty_out.dtype == torch.float32 and empty_lse.dtype == torch.float32


def test_hf_oracle_falls_back_to_torch_for_flash_mla_cudnn(monkeypatch):
    # XTUNER_HF_IMPL=true 下 flash_mla_cudnn 统一回退 Torch SparseMLA，覆盖 batch=1/2 与全 -1 空行。
    monkeypatch.setenv("XTUNER_HF_IMPL", "true")
    torch.manual_seed(0)
    query = torch.randn(2, 7, 3, 8, requires_grad=True)
    kv = torch.randn(2, 11, 8, requires_grad=True)
    slots = torch.randint(-1, 11, (2, 7, 6), dtype=torch.long)
    slots[0, 2] = -1
    sinks = torch.randn(3, requires_grad=True)
    scale = 8**-0.5
    expected_out, expected_lse = sparse_attention(query, kv, slots, sinks, scale, backend="torch")
    actual_out, actual_lse = sparse_attention(query, kv, slots, sinks, scale, backend="flash_mla_cudnn")
    torch.testing.assert_close(actual_out, expected_out, atol=0, rtol=0)
    torch.testing.assert_close(actual_lse, expected_lse, atol=0, rtol=0)
    single_out, single_lse = sparse_attention(query[:1], kv[:1], slots[:1], sinks, scale, backend="flash_mla_cudnn")
    torch.testing.assert_close(single_out, expected_out[:1], atol=0, rtol=0)
    torch.testing.assert_close(single_lse, expected_lse[:1], atol=0, rtol=0)
    torch.testing.assert_close(actual_out[0, 2], torch.zeros(3, 8), atol=0, rtol=0)
    grad = torch.randn_like(actual_out)
    (actual_out * grad).sum().backward()
    assert query.grad is not None and kv.grad is not None and sinks.grad is not None
    assert torch.isfinite(query.grad).all() and torch.isfinite(kv.grad).all() and torch.isfinite(sinks.grad).all()
