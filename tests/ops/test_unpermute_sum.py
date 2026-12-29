"""FP32 expert-output combine primitives (``router_weight_in_activation`` local reduction).

TestTokenUnpermuteSumFP32:
  - test_sums_in_float32_and_rounds_once: 逐次舍入到 BF16 会丢的和在 FP32 求和一次后不丢
  - test_expert_order_rounds_after_each_fp32_add: expert_order=True 按全局专家顺序累加且梯度回行
  - test_gradient_goes_back_to_the_experts_rows: 梯度精确回到每个置换行
  - test_permutation_repeats_input_gradients_in_expert_order: expert_ordered_backward 按专家序聚合重复索引梯度
  - test_chunked_sum_matches_the_whole_tensor: 超过分块行数时两个分支前向与梯度同整张量一致

TestTokenUnpermuteSumFp32FromMap:
  - test_kmajor_minus_one_dropped_slots: k-major row_ids_map 中 -1 丢弃槽位被跳过
  - test_zero_tokens_and_zero_local_rows_preserve_autograd: 0-token 与 0-local-row 保持输出形状和 grad_fn
  - test_bf16_fp32_accumulation_witness: [128, 0.5, 0.5, 0.5, 0.5] BF16 得 130.0 而非 128.0
  - test_nan_inf_dropped_slots_do_not_leak_forward_or_backward: -1 槽位不向有效输出或第 0 行泄漏 NaN/Inf
  - test_backward_gradients_to_valid_rows_only: 梯度仅回传到有效行，-1 与未引用行梯度为 0
  - test_chunked_from_map_matches_the_whole_tensor: 超过分块行数时 -1 掩码、前向与梯度同整张量一致
  - test_chunk_tokens_env_override_and_disable: 环境变量覆盖分块 token 数、0/none 关闭、非法值报错
  - test_torch_fallback_matches_reference: is_cuda_permute=False 走 argsort 反演并与参考一致
  - test_compile_fullgraph: fullgraph=True 编译各分支无 graph break
"""

import pytest
import torch

from xtuner.v1.ops.moe.cuda.permute_unpermute import (
    UNPERMUTE_SUM_FP32_CHUNK_TOKENS,
    cuda_token_permute_torch,
    token_unpermute_sum_fp32,
    token_unpermute_sum_fp32_from_map,
)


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

    def test_chunked_sum_matches_the_whole_tensor(self):
        # 超过分块行数时默认分支和 expert_order 分支的前向与梯度都与整张量计算一致
        torch.manual_seed(13)
        num_tokens, topk, hidden = UNPERMUTE_SUM_FP32_CHUNK_TOKENS + 9, 3, 4
        # 四分之一格的整数让不同累加次序在 float32 里也是精确的。
        input_act = (torch.randint(-8, 9, (num_tokens * topk, hidden)).float() / 4).to(torch.bfloat16)
        row_of_slot = torch.randperm(num_tokens * topk).to(torch.int32)
        for expert_order in (False, True):
            chunk_in = input_act.clone().requires_grad_(True)
            ref_in = input_act.clone().requires_grad_(True)
            out = token_unpermute_sum_fp32(chunk_in, row_of_slot, topk, expert_order=expert_order)
            rows = row_of_slot.long().view(-1, topk)
            if expert_order:
                first, *others = ref_in[rows.sort(dim=-1).values].float().unbind(1)
                ref = first
                for term in others:
                    ref = ref + term
                ref = ref.to(input_act.dtype)
            else:
                ref = ref_in[rows].float().sum(dim=1).to(input_act.dtype)
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            grad = torch.randint(-4, 5, out.shape).to(torch.bfloat16)
            (grad_chunk,) = torch.autograd.grad(out, chunk_in, grad)
            (grad_ref,) = torch.autograd.grad(ref, ref_in, grad)
            torch.testing.assert_close(grad_chunk, grad_ref, rtol=0, atol=0)


class TestTokenUnpermuteSumFp32FromMap:
    """从 permute 的 row_ids_map 直接做 FP32 top-k 归约并处理 -1 丢弃槽位。"""

    def test_kmajor_minus_one_dropped_slots(self):
        # k-major [topk=2, num_tokens=3]：槽位 (0,1) 与 (1,2) 为 -1 丢弃槽位
        input_act = torch.tensor([[10.0], [20.0], [30.0], [40.0]], dtype=torch.bfloat16)
        row_ids_map = torch.tensor([1, 0, -1, 2, -1, 3], dtype=torch.int32)
        out = token_unpermute_sum_fp32_from_map(input_act, row_ids_map, 3, 2, is_cuda_permute=True)
        expected = torch.tensor([[20.0 + 30.0], [10.0], [40.0]], dtype=torch.bfloat16)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)

    def test_zero_tokens_and_zero_local_rows_preserve_autograd(self):
        # num_tokens=0 切片与 input_act 0 行时均保留 grad_fn 且反向不报错
        empty_in = torch.empty(0, 4, dtype=torch.bfloat16, requires_grad=True)
        out_zero_tok = token_unpermute_sum_fp32_from_map(
            empty_in, torch.empty(0, dtype=torch.int32), 0, 2, is_cuda_permute=True
        )
        assert out_zero_tok.shape == (0, 4) and out_zero_tok.grad_fn is not None
        out_zero_tok.sum().backward()
        assert empty_in.grad is not None and empty_in.grad.shape == (0, 4)

        dropped_in = torch.empty(0, 4, dtype=torch.bfloat16, requires_grad=True)
        out_dropped = token_unpermute_sum_fp32_from_map(
            dropped_in, torch.full((6,), -1, dtype=torch.int32), 3, 2, is_cuda_permute=True
        )
        assert out_dropped.shape == (3, 4) and out_dropped.grad_fn is not None
        torch.testing.assert_close(out_dropped.float(), torch.zeros(3, 4), atol=0, rtol=0)
        out_dropped.sum().backward()
        assert dropped_in.grad is not None and dropped_in.grad.shape == (0, 4)

        none_map_in = torch.randn(4, 4, dtype=torch.bfloat16, requires_grad=True)
        out_none = token_unpermute_sum_fp32_from_map(none_map_in, None, 3, 2, is_cuda_permute=True)
        assert out_none.shape == (3, 4) and out_none.grad_fn is not None
        out_none.sum().backward()
        assert none_map_in.grad is not None and torch.all(none_map_in.grad == 0)

    def test_bf16_fp32_accumulation_witness(self):
        # [128.0, 0.5, 0.5, 0.5, 0.5] 在 BF16 逐个累加得 128.0，FP32 累加一次舍入得 130.0
        pure = token_unpermute_sum_fp32_from_map(
            torch.tensor([[128.0], [0.5], [0.5], [0.5], [0.5]], dtype=torch.bfloat16),
            torch.arange(5, dtype=torch.int32),
            1,
            5,
            is_cuda_permute=True,
        )
        assert pure.dtype == torch.bfloat16 and pure.item() == 130.0

        # token 0 取行 [1..5] 的 128+4*0.5；token 1 全为 -1，clamp 到第 0 行时干扰值 999 必须被 valid 掩掉
        input_act = torch.tensor([[999.0], [128.0], [0.5], [0.5], [0.5], [0.5]], dtype=torch.bfloat16)
        row_ids_map = torch.tensor([1, -1, 2, -1, 3, -1, 4, -1, 5, -1], dtype=torch.int32)
        out = token_unpermute_sum_fp32_from_map(input_act, row_ids_map, 2, 5, is_cuda_permute=True)
        torch.testing.assert_close(out.float(), torch.tensor([[130.0], [0.0]]), atol=0, rtol=0)
        assert out.dtype == torch.bfloat16 and out[0, 0].item() != 128.0

    def test_nan_inf_dropped_slots_do_not_leak_forward_or_backward(self):
        # 第 0 行是 -1 槽位 clamp 的占位行：即使含 inf/nan 或上游梯度含 nan/inf，也不得污染有效输出或梯度
        for bad_val in (float("inf"), float("nan")):
            inp = torch.tensor([[bad_val], [5.0], [7.0], [0.5]], dtype=torch.bfloat16, requires_grad=True)
            # token 0 槽位 k0->行1(5.0)、k1->-1；token 1 两槽全 -1；行 0 仅被 -1 clamp 命中
            row_ids_map = torch.tensor([1, -1, -1, -1], dtype=torch.int32)
            out = token_unpermute_sum_fp32_from_map(inp, row_ids_map, 2, 2, is_cuda_permute=True)
            torch.testing.assert_close(out.float(), torch.tensor([[5.0], [0.0]]), atol=0, rtol=0)

            # token 1 的上游梯度给 nan（或 inf），第 0 行梯度仍必须严格为 0.0
            upstream = torch.tensor([[1.0], [bad_val]], dtype=torch.bfloat16)
            out.backward(upstream)
            assert inp.grad is not None
            expected_grad = torch.tensor([[0.0], [1.0], [0.0], [0.0]], dtype=torch.bfloat16)
            torch.testing.assert_close(inp.grad, expected_grad, atol=0, rtol=0)

    def test_backward_gradients_to_valid_rows_only(self):
        # 每个有效行最多被一个槽位引用：梯度精确等于对应 token 的上游梯度，其余行梯度严格为 0
        torch.manual_seed(11)
        num_tokens, topk, hidden = 3, 2, 8
        input_act = torch.randn(5, hidden, dtype=torch.bfloat16, requires_grad=True)
        # k-major [2, 3] 对应 rows(n,k)=[[0,2],[1,-1],[4,3]]：行 0..4 各引用一次，另有 1 个 -1 槽位
        row_ids_map = torch.tensor([0, 1, 4, 2, -1, 3], dtype=torch.int32)
        out = token_unpermute_sum_fp32_from_map(input_act, row_ids_map, num_tokens, topk, is_cuda_permute=True)
        upstream = torch.randn(num_tokens, hidden, dtype=torch.bfloat16)
        out.backward(upstream)
        assert input_act.grad is not None
        expected = torch.zeros(5, hidden, dtype=torch.bfloat16)
        expected[0] = upstream[0]  # (n=0, k=0) -> row 0
        expected[1] = upstream[1]  # (n=1, k=0) -> row 1
        expected[4] = upstream[2]  # (n=2, k=0) -> row 4
        expected[2] = upstream[0]  # (n=0, k=1) -> row 2
        expected[3] = upstream[2]  # (n=2, k=1) -> row 3
        torch.testing.assert_close(input_act.grad, expected, atol=0, rtol=0)

    def test_torch_fallback_matches_reference(self):
        # 纯 torch permute 的 sorted_indices 经 argsort 后应与逐 token 参考求和一致（前后向）
        torch.manual_seed(5)
        tokens, topk, hidden = 4, 3, 6
        x = torch.randn(tokens, hidden, dtype=torch.float32)
        ids = torch.tensor([[2, 0, 1], [1, 2, 0], [0, 0, 2], [2, 1, 1]], dtype=torch.int32)
        _, row_ids_map = cuda_token_permute_torch(x, ids)
        inp = torch.randn(tokens * topk, hidden, dtype=torch.float32, requires_grad=True)
        out = token_unpermute_sum_fp32_from_map(inp, row_ids_map, tokens, topk, is_cuda_permute=False)
        ref = token_unpermute_sum_fp32(inp, row_ids_map.argsort(), topk)
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
        # 显式参考：row_ids_map[p] 是置换第 p 行对应的扁平槽位 s = n*topk + k，按槽位 k 顺序累加
        manual = torch.zeros(tokens, hidden)
        for p, s in enumerate(row_ids_map.tolist()):
            manual[s // topk] += inp.detach()[p]
        torch.testing.assert_close(out, manual, atol=1e-6, rtol=1e-5)
        inp_ref = inp.detach().clone().requires_grad_(True)
        ref = token_unpermute_sum_fp32(inp_ref, row_ids_map.argsort(), topk)
        grad_out = torch.randn_like(out)
        out.backward(grad_out)
        ref.backward(grad_out)
        assert inp.grad is not None and inp_ref.grad is not None
        torch.testing.assert_close(inp.grad, inp_ref.grad, atol=0, rtol=0)

    def test_compile_fullgraph(self):
        # torch.compile(fullgraph=True) 覆盖 cuda 映射（含 -1）、torch 回退与 0 行分支均无 graph break
        compiled = torch.compile(token_unpermute_sum_fp32_from_map, fullgraph=True)
        inp = torch.randn(4, 6, dtype=torch.float32, requires_grad=True)
        kmap = torch.tensor([1, 0, -1, 2, -1, 3], dtype=torch.int32)
        out_c = compiled(inp, kmap, 3, 2, is_cuda_permute=True)
        out_e = token_unpermute_sum_fp32_from_map(inp, kmap, 3, 2, is_cuda_permute=True)
        torch.testing.assert_close(out_c, out_e, atol=0, rtol=0)
        out_c.sum().backward()

        empty_in = torch.empty(0, 6, dtype=torch.float32, requires_grad=True)
        out_empty = compiled(empty_in, torch.full((6,), -1, dtype=torch.int32), 3, 2, is_cuda_permute=True)
        assert out_empty.shape == (3, 6) and out_empty.grad_fn is not None

        tmap = torch.tensor([2, 0, 1], dtype=torch.int32)
        out_torch = compiled(inp[:3], tmap, 1, 3, is_cuda_permute=False)
        out_torch_ref = token_unpermute_sum_fp32_from_map(inp[:3], tmap, 1, 3, is_cuda_permute=False)
        torch.testing.assert_close(out_torch, out_torch_ref, atol=0, rtol=0)

    def test_chunked_from_map_matches_the_whole_tensor(self):
        # 超过分块行数时 k-major 映射的 -1 掩码、前向与梯度都与整张量表达式一致
        torch.manual_seed(17)
        num_tokens, topk, hidden = UNPERMUTE_SUM_FP32_CHUNK_TOKENS + 9, 4, 4
        input_act = (torch.randint(-8, 9, (num_tokens * topk, hidden)).float() / 4).to(torch.bfloat16)
        row_ids_map = torch.arange(num_tokens * topk, dtype=torch.int32)
        row_ids_map[::5] = -1
        chunk_in = input_act.clone().requires_grad_(True)
        ref_in = input_act.clone().requires_grad_(True)
        out = token_unpermute_sum_fp32_from_map(chunk_in, row_ids_map, num_tokens, topk, is_cuda_permute=True)
        rows = row_ids_map.reshape(topk, num_tokens).t().long()
        valid = rows >= 0
        safe_rows = rows.clamp(min=0)
        ref = torch.where(valid.unsqueeze(-1), ref_in[safe_rows].float(), 0.0).sum(dim=1).to(input_act.dtype)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        grad = torch.randint(-4, 5, out.shape).to(torch.bfloat16)
        (grad_chunk,) = torch.autograd.grad(out, chunk_in, grad)
        (grad_ref,) = torch.autograd.grad(ref, ref_in, grad)
        torch.testing.assert_close(grad_chunk, grad_ref, rtol=0, atol=0)

    def test_chunk_tokens_env_override_and_disable(self, monkeypatch):
        # XTUNER_FP32_SUM_CHUNK_TOKENS 覆盖分块 token 数；0/none 关闭分块；非法值报错；结果一致
        torch.manual_seed(29)
        num_tokens, topk, hidden = 11, 2, 4
        input_act = (torch.randint(-8, 9, (num_tokens * topk, hidden)).float() / 4).to(torch.bfloat16)
        row_ids_map = torch.arange(num_tokens * topk, dtype=torch.int32)
        row_of_slot = torch.arange(num_tokens * topk, dtype=torch.int32)
        ref_map = token_unpermute_sum_fp32_from_map(input_act, row_ids_map, num_tokens, topk, is_cuda_permute=True)
        ref_sum = token_unpermute_sum_fp32(input_act, row_of_slot, topk)
        monkeypatch.setenv("XTUNER_FP32_SUM_CHUNK_TOKENS", "4")
        torch.testing.assert_close(
            token_unpermute_sum_fp32_from_map(input_act, row_ids_map, num_tokens, topk, is_cuda_permute=True),
            ref_map,
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(token_unpermute_sum_fp32(input_act, row_of_slot, topk), ref_sum, rtol=0, atol=0)
        for raw in ("0", "none"):
            monkeypatch.setenv("XTUNER_FP32_SUM_CHUNK_TOKENS", raw)
            torch.testing.assert_close(
                token_unpermute_sum_fp32_from_map(input_act, row_ids_map, num_tokens, topk, is_cuda_permute=True),
                ref_map,
                rtol=0,
                atol=0,
            )
        for raw in ("-3", "abc"):
            monkeypatch.setenv("XTUNER_FP32_SUM_CHUNK_TOKENS", raw)
            with pytest.raises(ValueError, match="XTUNER_FP32_SUM_CHUNK_TOKENS"):
                token_unpermute_sum_fp32_from_map(input_act, row_ids_map, num_tokens, topk, is_cuda_permute=True)
