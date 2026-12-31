"""PyTorch DSA 算子的 fullgraph compile 行为测试。

TestSparseMLACompile
    test_topk_indices_matches_eager: DSA top-k 编译结果与 eager 一致。
    test_sparse_mla_with_padded_indices_matches_eager: 含 padding 索引的 SparseMLA 编译结果与 eager 一致。
    test_sparse_mla_sink_and_padding_fullgraph_multi_chunk: 带 attn_sink、全 -1 padding 行及 seq_len>row_chunk 多分块下 fullgraph 编译前反向与 eager 一致。
"""

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.ops.sparse_mla import torch_dsa_topk_indices, torch_sparse_mla


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestSparseMLACompile:
    def test_topk_indices_matches_eager(self):
        # 验证 DSA top-k public API 可 fullgraph 编译且数值与 eager 一致。
        seq_len = 6
        q = torch.randn(1, seq_len, 2, 4, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, seq_len, 4, device="cuda", dtype=torch.bfloat16)
        weights = torch.randn(1, seq_len, 2, device="cuda", dtype=torch.float32)
        input_ids = torch.arange(seq_len, device="cuda").view(1, -1)
        seq_ctx = SequenceContext.from_input_ids(input_ids=(input_ids,))

        eager = torch_dsa_topk_indices(q, k, weights, seq_ctx, index_head_dim=4, index_topk=4)
        compiled = torch.compile(torch_dsa_topk_indices, fullgraph=True)

        torch.testing.assert_close(
            compiled(q, k, weights, seq_ctx, index_head_dim=4, index_topk=4),
            eager,
        )

    def test_sparse_mla_with_padded_indices_matches_eager(self):
        # 验证含 -1 padding 的 SparseMLA public API 可 fullgraph 编译且两个输出均与 eager 一致。
        q = torch.randn(6, 2, 4, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(6, 1, 4, device="cuda", dtype=torch.bfloat16)
        indices = torch.tensor(
            [
                [[0, -1, -1, -1]],
                [[1, 0, -1, -1]],
                [[2, 1, 0, -1]],
                [[3, 2, 1, 0]],
                [[4, 3, 2, 1]],
                [[5, 4, 3, 2]],
            ],
            device="cuda",
        )

        eager = torch_sparse_mla(q, kv, indices, scaling=None)
        compiled = torch.compile(torch_sparse_mla, fullgraph=True)
        actual = compiled(q, kv, indices, scaling=None)

        torch.testing.assert_close(actual.raw_output, eager.raw_output)
        torch.testing.assert_close(actual.softmax_lse, eager.softmax_lse)

    @pytest.mark.parametrize("seq_len", [6, 300])
    def test_sparse_mla_sink_and_padding_fullgraph_multi_chunk(self, seq_len: int):
        # 验证 attn_sink、全 -1 padding 行与 seq_len=300 > row_chunk=256 多块分块均可在 fullgraph=True 下编译且前反向一致
        torch.manual_seed(17)
        heads, head_dim, topk = 2, 4, 4
        q = torch.randn(seq_len, heads, head_dim, device="cuda", dtype=torch.bfloat16)
        kv = torch.randn(seq_len, 1, head_dim, device="cuda", dtype=torch.bfloat16)
        idx = torch.full((seq_len, 1, topk), -1, device="cuda", dtype=torch.int32)
        for s in range(seq_len):
            if s % 7 == 0:
                continue
            n_valid = min(topk, s + 1)
            idx[s, 0, :n_valid] = torch.arange(s + 1 - n_valid, s + 1, device="cuda", dtype=torch.int32)
        sink = (torch.randn(heads, device="cuda", dtype=torch.float32) * 0.5).requires_grad_(True)
        scale = head_dim**-0.5

        def run(fn):
            q_ = q.detach().clone().requires_grad_(True)
            kv_ = kv.detach().clone().requires_grad_(True)
            sink_ = sink.detach().clone().requires_grad_(True)
            out = fn(q_, kv_, idx, scaling=scale, attn_sink=sink_)
            grad = (
                torch.linspace(-0.5, 0.5, steps=out.raw_output.numel(), device="cuda", dtype=torch.float32)
                .reshape(out.raw_output.shape)
                .to(out.raw_output.dtype)
            )
            out.raw_output.backward(grad)
            return out, (q_.grad, kv_.grad, sink_.grad)

        eager, eager_grads = run(torch_sparse_mla)
        compiled, compiled_grads = run(torch.compile(torch_sparse_mla, fullgraph=True))
        assert torch.equal(eager.raw_output[0], torch.zeros_like(eager.raw_output[0]))
        torch.testing.assert_close(compiled.raw_output, eager.raw_output, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(compiled.softmax_lse, eager.softmax_lse, atol=2e-2, rtol=2e-2)
        for actual_grad, expected_grad in zip(compiled_grads, eager_grads, strict=True):
            assert actual_grad is not None and expected_grad is not None
            torch.testing.assert_close(actual_grad, expected_grad, atol=2e-2, rtol=2e-2)
