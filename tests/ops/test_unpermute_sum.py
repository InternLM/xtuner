"""The experts' outputs of a token added in float32.

``TestTokenUnpermuteSumFP32``:

- ``test_sums_in_float32_and_rounds_once``：逐次舍入到 bfloat16 会丢的和，这里不丢。
- ``test_gradient_goes_back_to_the_experts_rows``：梯度原样回到每一行。
- ``test_expert_order_rounds_after_each_fp32_add``：参考路径按专家编号顺序累加，反向仍按行返回。
- ``test_permutation_repeats_input_gradients_in_expert_order``：按专家编号重复索引，验证输入的梯度归并。
"""

import torch

from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute_torch, token_unpermute_sum_fp32


class TestTokenUnpermuteSumFP32:
    """一个 token 的几个专家的输出在 float32 里相加，最后转回一次。"""

    def test_sums_in_float32_and_rounds_once(self):
        # 只在最后一步把和舍入到 BF16。
        hidden = torch.arange(8, dtype=torch.bfloat16)  # every column its own value
        rows = torch.tensor([[128.0, 0.5, 0.5, 0.5, 0.5]]).to(torch.bfloat16)
        # Near 128 bfloat16 steps by 1: added one by one in bfloat16 the sum stays 128.
        input_act = rows.view(-1, 1).expand(-1, hidden.numel()).contiguous()
        row_of_slot = torch.arange(5, dtype=torch.int32)  # one token, its five experts in a row
        out = token_unpermute_sum_fp32(input_act, row_of_slot, topk=5)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), torch.full((1, hidden.numel()), 130.0), rtol=0, atol=0)

    def test_expert_order_rounds_after_each_fp32_add(self):
        # 两个 token 的专家行交错，槽位次序会改变一次 FP32 舍入。
        rows = torch.tensor([2**24, 2, 1, 4, -(2**24), 8], dtype=torch.bfloat16).view(6, 1).requires_grad_()
        row_of_slot = torch.tensor([0, 4, 2, 5, 1, 3])
        actual = token_unpermute_sum_fp32(rows, row_of_slot, topk=3, expert_order=True)
        torch.testing.assert_close(actual.float(), torch.tensor([[0.0], [14.0]]), atol=0, rtol=0)
        actual.backward(torch.tensor([[2.0], [-1.0]], dtype=rows.dtype))
        assert rows.grad is not None
        torch.testing.assert_close(rows.grad.flatten().float(), torch.tensor([2.0, -1, 2, -1, 2, -1]), atol=0, rtol=0)

    def test_gradient_goes_back_to_the_experts_rows(self):
        # 每个输入行只贡献给一个 token，梯度应精确回到该行。
        torch.manual_seed(3)
        tokens, topk, hidden = 6, 3, 16
        input_act = torch.randn(tokens * topk, hidden, dtype=torch.bfloat16, requires_grad=True)
        # A permutation of the rows that is not the identity: every token's experts are scattered.
        # for every (token, slot), in that flat order, the row that holds its expert's output
        row_of_slot = torch.randperm(tokens * topk).to(torch.int32)
        out = token_unpermute_sum_fp32(input_act, row_of_slot, topk=topk)
        torch.testing.assert_close(
            out.float(),
            input_act.detach().float()[row_of_slot.long().view(tokens, topk)].sum(dim=1).to(torch.bfloat16).float(),
            rtol=0,
            atol=0,
        )
        upstream = torch.randn(tokens, hidden, dtype=torch.float32)
        out.float().backward(upstream.to(torch.bfloat16))
        expected = torch.zeros_like(input_act, dtype=torch.float32)
        per_expert = upstream.to(torch.bfloat16).float().unsqueeze(1).expand(tokens, topk, hidden).reshape(-1, hidden)
        expected.index_put_((row_of_slot.long(),), per_expert)
        torch.testing.assert_close(input_act.grad.float(), expected, rtol=0, atol=0)

    def test_permutation_repeats_input_gradients_in_expert_order(self):
        # 不同 token 的同一专家要保持原顺序，路由反向要构建原生重复索引的梯度。
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4).requires_grad_()
        ids = torch.tensor([[3, 0, 2], [2, 3, 1]], dtype=torch.int32)
        sorted_rows, slots = cuda_token_permute_torch(x, ids, expert_ordered_backward=True)
        assert slots.tolist() == [1, 5, 2, 3, 0, 4]
        torch.testing.assert_close(sorted_rows, x[[0, 1, 0, 1, 0, 1]], atol=0, rtol=0)
        dy = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        sorted_rows.backward(dy)
        torch.testing.assert_close(x.grad, dy.view(3, 2, 4).sum(0), atol=0, rtol=0)
