"""FP32 expert-output combine primitives (``router_weight_in_activation`` local
reduction).

TestTokenUnpermuteSumFP32:
  - test_sums_in_float32_and_rounds_once: 逐次舍入到 BF16 会丢的和在 FP32 求和一次后不丢
  - test_weighted_sum_avoids_per_expert_bf16_prerounding: probs 在 FP32 内加权求和并单次舍入且回传双方梯度
  - test_expert_order_rounds_after_each_fp32_add: expert_order=True 按全局专家顺序累加且梯度回行
  - test_gradient_goes_back_to_the_experts_rows: 梯度精确回到每个置换行
  - test_permutation_repeats_input_gradients_in_expert_order: expert_ordered_backward 按专家序聚合重复索引梯度
  - test_empty_input_preserves_shape_and_autograd_before_triton_dispatch: 0 行输入保留形状与梯度图且不触发 Triton 除零

TestFp32CombineDispatcher:
  - test_naive_dispatcher_fp32_combine_matches_single_rounding: NaiveDispatcher 开启 fp32_combine 对齐单次舍入并回传路由梯度

TestTokenUnpermuteSumFp32FromMap:
  - test_kmajor_minus_one_dropped_slots: k-major row_ids_map 中 -1 丢弃槽位被跳过
  - test_zero_tokens_and_zero_local_rows_preserve_autograd: 0-token 与 0-local-row 保持输出形状和 grad_fn
  - test_bf16_fp32_accumulation_witness: [128, 0.5, 0.5, 0.5, 0.5] BF16 得 130.0 而非 128.0
  - test_nan_inf_dropped_slots_do_not_leak_forward_or_backward: -1 槽位不向有效输出或第 0 行泄漏 NaN/Inf
  - test_backward_gradients_to_valid_rows_only: 梯度仅回传到有效行，-1 与未引用行梯度为 0
  - test_torch_fallback_matches_reference: is_cuda_permute=False 走 argsort 反演并与参考一致
  - test_compile_fullgraph: fullgraph=True 编译各分支无 graph break
  - test_triton_unpermute_kernels_zero_bit_on_cpu_interpreter: Triton CPU 解释器校验两套单遍核前后向与参考 0-bit 一致
  - test_cuda_short_map_raises_and_oob_index_is_masked: 真 GPU 校验短 map 报错、OOB/NaN 隔离、oracle 回退与 CudaGroupedGemmPermuteOp 接线
"""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

import xtuner
from xtuner.v1.ops.moe import CUDA_GROUPED_GEMM_PERMUTE
from xtuner.v1.ops.moe.cuda import permute_unpermute as permute_ops
from xtuner.v1.ops.moe.cuda.permute_unpermute import (
    cuda_token_permute_torch,
    resolve_triton_unpermute_sum,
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

    def test_weighted_sum_avoids_per_expert_bf16_prerounding(self):
        # probs 在 FP32 内乘入无权 BF16 专家输出后一次舍入，避免逐专家 BF16 预舍入并向 input_act 与 probs 回传梯度
        input_act = torch.full((6, 2), 16.0, dtype=torch.bfloat16, requires_grad=True)
        probs = torch.full((1, 6), 0.1274, dtype=torch.float32, requires_grad=True)
        row_of_slot = torch.tensor([4, 1, 5, 0, 3, 2], dtype=torch.int32)
        prerounded = (input_act.detach().float() * probs.detach().reshape(-1, 1)).to(torch.bfloat16).float().sum(0)
        assert prerounded[0].item() == 12.1875
        out = token_unpermute_sum_fp32(input_act, row_of_slot, topk=6, probs=probs)
        assert out.dtype == torch.bfloat16
        torch.testing.assert_close(out.float(), torch.full((1, 2), 12.25), rtol=0, atol=0)
        out.float().sum().backward()
        assert input_act.grad is not None and probs.grad is not None
        torch.testing.assert_close(
            input_act.grad.float(), torch.full((6, 2), 0.1274).to(torch.bfloat16).float(), rtol=0, atol=0
        )
        torch.testing.assert_close(probs.grad, torch.full((1, 6), 32.0), rtol=0, atol=0)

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

    def test_empty_input_preserves_shape_and_autograd_before_triton_dispatch(self):
        # 某个 EP rank 分到 0 行时须保留输出形状与梯度图，且在进 Triton CUDA custom_op 前拦截避免除零
        input_act = torch.empty(0, 4, dtype=torch.bfloat16, requires_grad=True)
        row_of_slot = torch.empty(0, dtype=torch.int32)
        out = token_unpermute_sum_fp32(input_act, row_of_slot, topk=2)
        assert out.shape == (0, 4) and out.dtype == input_act.dtype
        assert out.requires_grad and out.grad_fn is not None
        out.sum().backward()
        assert input_act.grad is not None and input_act.grad.shape == (0, 4)

        def _fail(*args, **kwargs):
            raise AssertionError("empty input must not dispatch to Triton")

        with patch.object(permute_ops, "try_triton_unpermute_sum_fp32", _fail):
            guarded = token_unpermute_sum_fp32(input_act, row_of_slot, topk=2)
        assert guarded.shape == (0, 4) and guarded.grad_fn is not None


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

    def test_triton_unpermute_kernels_zero_bit_on_cpu_interpreter(self):
        # 通过 Triton CPU 解释器直接跑前/反向四枚 Triton kernel，验证 FP32 累加、多瓦片切分、-1/NaN 隔离与反向散射。
        # 注：Triton CPU 解释器对 fp32->bf16 的默认 cast 按 RTZ 截断（CUDA 硬件为 cvt.rn.bf16.f32），
        # 故任意随机张量在 float32 核对 0-bit 精确一致，bf16 用 1/4 格精确值 + [128, 0.5*4]=130 见证校验 0-bit。
        if not permute_ops._TRITON_DEP.is_available():
            pytest.skip("triton unpermute kernels are unavailable")
        repo_root = Path(xtuner.__file__).resolve().parent.parent
        script = """
import torch
import triton
from xtuner.v1.ops.moe.cuda._unpermute_triton import (
    _UNPERMUTE_BLOCK_H,
    _unpermute_sum_bwd_kernel,
    _unpermute_sum_from_map_bwd_kernel,
    _unpermute_sum_from_map_fwd_kernel,
    _unpermute_sum_fwd_kernel,
)
from xtuner.v1.ops.moe.cuda.permute_unpermute import (
    token_unpermute_sum_fp32,
    token_unpermute_sum_fp32_from_map,
)

torch.manual_seed(17)
# 1) token_unpermute_sum_fp32: 跨越两个 BLOCK_H 瓦片 (hidden=520 > 512)
num_tokens, topk, hidden = 4, 5, 520
grid = (num_tokens, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))
row_of_slot = torch.arange(num_tokens * topk, dtype=torch.int32)
row_of_slot[5:] = row_of_slot[5:][torch.randperm(num_tokens * topk - 5)]

# 1a) bf16 精确和 + [128, 0.5*4] -> 130.0 FP32 累加见证（BF16 逐次加只会停在 128.0）
inp_bf16 = (torch.randint(-4, 5, (num_tokens * topk, hidden)).float() / 4).to(torch.bfloat16)
inp_bf16[0:5, 0] = torch.tensor([128.0, 0.5, 0.5, 0.5, 0.5], dtype=torch.bfloat16)
ref_in = inp_bf16.clone().requires_grad_(True)
ref_out = token_unpermute_sum_fp32(ref_in, row_of_slot, topk)
out = torch.empty((num_tokens, hidden), dtype=torch.bfloat16)
_unpermute_sum_fwd_kernel[grid](inp_bf16, row_of_slot, out, hidden, topk=topk, BLOCK_H=_UNPERMUTE_BLOCK_H)
assert torch.equal(out.view(torch.int16), ref_out.detach().view(torch.int16))
assert out[0, 0].item() == 130.0
grad_out = torch.randn_like(out)
ref_out.backward(grad_out)
grad_in = torch.empty_like(inp_bf16)
_unpermute_sum_bwd_kernel[grid](grad_out, row_of_slot, grad_in, hidden, topk=topk, BLOCK_H=_UNPERMUTE_BLOCK_H)
assert torch.equal(grad_in.view(torch.int16), ref_in.grad.view(torch.int16))

# 1b) float32 任意随机值（逐项累加顺序对比）
inp_f32 = torch.randn(num_tokens * topk, hidden, dtype=torch.float32)
out_f32 = torch.empty((num_tokens, hidden), dtype=torch.float32)
_unpermute_sum_fwd_kernel[grid](inp_f32, row_of_slot, out_f32, hidden, topk=topk, BLOCK_H=_UNPERMUTE_BLOCK_H)
gathered = inp_f32[row_of_slot.long().view(num_tokens, topk)]
seq_acc = torch.zeros(num_tokens, hidden, dtype=torch.float32)
for k in range(topk):
    seq_acc = seq_acc + gathered[:, k]
assert torch.equal(out_f32.view(torch.int32), seq_acc.view(torch.int32))

# 2) token_unpermute_sum_fp32_from_map: 含 -1 丢弃槽位、行 0 放置 NaN/Inf、上游梯度含 NaN 隔离校验
for bad in (float("nan"), float("inf")):
    inp_m = (torch.randint(-4, 5, (6, hidden)).float() / 4).to(torch.bfloat16)
    inp_m[0, :] = bad
    inp_m[1:6, 0] = torch.tensor([128.0, 0.5, 0.5, 0.5, 0.5], dtype=torch.bfloat16)
    # k-major [topk=5, num_tokens=2]: token 0 取行 1..5，token 1 全 -1
    row_ids_map = torch.tensor([1, -1, 2, -1, 3, -1, 4, -1, 5, -1], dtype=torch.int32)
    ref_m_in = inp_m.clone().requires_grad_(True)
    ref_m_out = token_unpermute_sum_fp32_from_map(ref_m_in, row_ids_map, 2, 5, is_cuda_permute=True)
    out_m = torch.empty((2, hidden), dtype=torch.bfloat16)
    grid_m = (2, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))
    _unpermute_sum_from_map_fwd_kernel[grid_m](
        inp_m, row_ids_map, out_m, inp_m.size(0), 2, hidden, topk=5, BLOCK_H=_UNPERMUTE_BLOCK_H
    )
    assert torch.equal(out_m.view(torch.int16), ref_m_out.detach().view(torch.int16))
    assert out_m[0, 0].item() == 130.0 and bool((out_m[1] == 0).all())
    up_m = torch.randn(2, hidden, dtype=torch.bfloat16)
    up_m[1, :] = bad
    ref_m_out.backward(up_m)
    grad_m = torch.zeros_like(inp_m)
    _unpermute_sum_from_map_bwd_kernel[grid_m](
        up_m, row_ids_map, grad_m, inp_m.size(0), 2, hidden, topk=5, BLOCK_H=_UNPERMUTE_BLOCK_H
    )
    assert torch.equal(grad_m.view(torch.int16), ref_m_in.grad.view(torch.int16))
    assert bool((grad_m[0] == 0).all())

# 3) 越界行索引 (r >= num_rows) 必须被安全掩掉，不得越界读写
oob_map = torch.tensor([1, 99, -1, 6], dtype=torch.int32)
inp_oob = torch.ones((4, hidden), dtype=torch.float32) * 3.0
out_oob = torch.empty((2, hidden), dtype=torch.float32)
_unpermute_sum_from_map_fwd_kernel[(2, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))](
    inp_oob, oob_map, out_oob, inp_oob.size(0), 2, hidden, topk=2, BLOCK_H=_UNPERMUTE_BLOCK_H
)
assert bool((out_oob[0] == 3.0).all()) and bool((out_oob[1] == 0.0).all())
grad_oob = torch.zeros_like(inp_oob)
_unpermute_sum_from_map_bwd_kernel[(2, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))](
    torch.ones((2, hidden), dtype=torch.float32),
    oob_map,
    grad_oob,
    inp_oob.size(0),
    2,
    hidden,
    topk=2,
    BLOCK_H=_UNPERMUTE_BLOCK_H,
)
assert bool((grad_oob[1] == 1.0).all()) and bool((grad_oob[0] == 0.0).all()) and bool((grad_oob[2:] == 0.0).all())
print("OK")
"""
        env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="")
        env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{env.get('PYTHONPATH', '')}"
        result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=300)
        assert result.returncode == 0, result.stdout + result.stderr
        assert "OK" in result.stdout

    @pytest.mark.gpu
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    def test_cuda_short_map_raises_and_oob_index_is_masked(self, monkeypatch: pytest.MonkeyPatch):
        # 真 GPU 校验短 map 报错、OOB/-1 NaN 隔离、XTUNER_HF_IMPL 实时回退以及 CudaGroupedGemmPermuteOp.unpermute 接线与 fullgraph 编译
        monkeypatch.setenv("XTUNER_HF_IMPL", "false")
        resolve_triton_unpermute_sum()
        inp = torch.ones((4, 8), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        with pytest.raises(ValueError, match="row_ids_map.numel"):
            token_unpermute_sum_fp32_from_map(
                inp, torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32), 2, 2, is_cuda_permute=True
            )
        oob_map = torch.tensor([1, 99, -1, 6], device="cuda", dtype=torch.int32)
        out = token_unpermute_sum_fp32_from_map(inp, oob_map, 2, 2, is_cuda_permute=True)
        torch.testing.assert_close(out[0].float(), torch.ones(8, device="cuda"), atol=0, rtol=0)
        torch.testing.assert_close(out[1].float(), torch.zeros(8, device="cuda"), atol=0, rtol=0)
        out.sum().backward()
        assert inp.grad is not None
        assert bool((inp.grad[1] == 1).all()) and bool((inp.grad[0] == 0).all()) and bool((inp.grad[2:] == 0).all())

        # Stage 2 生产入口 CudaGroupedGemmPermuteOp.unpermute(probs=None, sum_fp32=True) 走 Triton 单遍核且与 oracle 一致
        expert_out = torch.tensor(
            [[float("nan")] * 16, [128.0] * 16, [0.5] * 16, [0.5] * 16, [0.5] * 16, [0.5] * 16],
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        row_id_map = torch.tensor([1, -1, 2, -1, 3, -1, 4, -1, 5, -1], device="cuda", dtype=torch.int32)
        triton_out = CUDA_GROUPED_GEMM_PERMUTE.unpermute(
            expert_out, row_id_map, num_tokens=2, topk=5, probs=None, sum_fp32=True, expert_order=False
        )
        assert triton_out[0, 0].item() == 130.0 and bool((triton_out[1] == 0.0).all())
        triton_out.backward(torch.tensor([[1.0] * 16, [float("nan")] * 16], device="cuda", dtype=torch.bfloat16))
        assert expert_out.grad is not None and bool((expert_out.grad[0] == 0.0).all())
        assert bool((expert_out.grad[1:6] == 1.0).all())

        # XTUNER_HF_IMPL=true 时 CudaGroupedGemmPermuteOp.unpermute 实时回退 _sum_rows_fp32 并给出逐位一致结果
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            oracle_out = CUDA_GROUPED_GEMM_PERMUTE.unpermute(
                expert_out.detach(), row_id_map, num_tokens=2, topk=5, probs=None, sum_fp32=True, expert_order=False
            )
        assert torch.equal(triton_out.detach(), oracle_out)

        # fullgraph=True 编译 CudaGroupedGemmPermuteOp.unpermute 无 graph break
        def _run_unpermute(x: torch.Tensor, rm: torch.Tensor) -> torch.Tensor:
            return CUDA_GROUPED_GEMM_PERMUTE.unpermute(
                x, rm, num_tokens=2, topk=5, probs=None, sum_fp32=True, expert_order=False
            )

        compiled = torch.compile(_run_unpermute, fullgraph=True)
        x_comp = expert_out.detach().clone().requires_grad_(True)
        out_comp = compiled(x_comp, row_id_map)
        assert torch.equal(out_comp.detach(), triton_out.detach())
        out_comp.sum().backward()
        assert x_comp.grad is not None and bool((x_comp.grad[0] == 0.0).all())


class TestFp32CombineDispatcher:
    """Dispatcher fp32_combine 单次舍入与路由梯度回传测试。"""

    def test_naive_dispatcher_fp32_combine_matches_single_rounding(self):
        # NaiveDispatcher 开启 fp32_combine 时按 FP32 加权累加单次舍入，并同时回传专家与路由权重梯度
        from xtuner.v1.module.dispatcher.base import NaiveDispatcher

        disp = NaiveDispatcher(
            n_routed_experts=6,
            training_dtype="bf16",
            router_weight_in_activation=False,
            moe_permute_backend="torch",
            device="cpu",
        )
        disp.fp32_combine = True
        hidden = torch.full((1, 4), 16.0, dtype=torch.bfloat16, requires_grad=True)
        topk_ids = torch.tensor([[5, 3, 1, 0, 4, 2]], dtype=torch.int64)
        topk_weights = torch.full((1, 6), 0.1274, dtype=torch.float32, requires_grad=True)
        pre = disp.dispatch_preprocess(hidden_states=hidden, topk_ids=topk_ids, topk_weights=topk_weights)
        d = disp.dispatch(pre_dispatched=pre, topk_weights=topk_weights)
        post = disp.dispatch_postprocess(pre_dispatched=pre, dispatched=d)
        assert post["permuted_weights"] is None
        pre_c = disp.combine_preprocess(
            hidden_states=post["hidden_states"], pre_dispatched=pre, dispatched=d, post_dispatched=post
        )
        comb = disp.combine(pre_dispatched=pre, dispatched=d, post_dispatched=post, pre_combined=pre_c)
        out = disp.combine_postprocess(
            pre_dispatched=pre, dispatched=d, post_dispatched=post, pre_combined=pre_c, combined=comb
        )["hidden_states"]
        torch.testing.assert_close(out.float(), torch.full((1, 4), 12.25), rtol=0, atol=0)
        out.float().sum().backward()
        assert hidden.grad is not None and topk_weights.grad is not None
        torch.testing.assert_close(topk_weights.grad, torch.full((1, 6), 64.0), rtol=0, atol=0)
