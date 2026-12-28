"""The experts' outputs of a token added in float32.

``TestTokenUnpermuteSumFP32``:

- ``test_sums_in_float32_and_rounds_once``：逐次舍入到 bfloat16 会丢的和，这里不丢。
- ``test_gradient_goes_back_to_the_experts_rows``：梯度原样回到每一行。
"""

import torch

from xtuner.v1.ops.moe.cuda.permute_unpermute import token_unpermute_sum_fp32


class TestTokenUnpermuteSumFP32:
    """一个 token 的几个专家的输出在 float32 里相加，最后转回一次。"""

    def test_sums_in_float32_and_rounds_once(self):
        hidden = torch.arange(8, dtype=torch.bfloat16)  # every column its own value
        rows = torch.tensor([[128.0, 0.5, 0.5, 0.5, 0.5]]).to(torch.bfloat16)
        # Near 128 bfloat16 steps by 1: added one by one in bfloat16 the sum stays 128.
        input_act = rows.view(-1, 1).expand(-1, hidden.numel()).contiguous()
        row_of_slot = torch.arange(5, dtype=torch.int32)  # one token, its five experts in a row
        out = token_unpermute_sum_fp32(input_act, row_of_slot, topk=5)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), torch.full((1, hidden.numel()), 130.0), rtol=0, atol=0)

    def test_gradient_goes_back_to_the_experts_rows(self):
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
