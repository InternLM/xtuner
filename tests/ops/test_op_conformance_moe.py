"""MoE Permute/Unpermute 与 GroupGemm L1 算子族一致性 Good Tests（含不透明 row_id_map 与 -1
EP 丢弃）。

- TestMoEBehaviorAndLegacy
  - test_torch_permute_opaque_map_and_drop_minus_one  TorchMoEPermuteOp 过滤 -1 且 row_id_map 为后端私有 dst->src 句柄
  - test_sum_fp32_and_expert_order_rounding_contract  unpermute(sum_fp32=True/expert_order=True) 单次 FP32 舍入与专家顺序
  - test_moe_legacy_functions_and_cpu_protocol_helpers  legacy permute/unpermute/group_gemm 及 cpu_* 纯 PyTorch 辅助函数可用
  - test_expert_ordered_backward_torch_bitwise_matches_helper  CPU TorchMoEPermuteOp 的 expert_ordered_backward 与 cuda_token_permute_torch 逐位一致
  - test_expert_ordered_backward_torch_unpermute_roundtrip  TorchMoEPermuteOp expert_ordered_backward permute->unpermute 含 -1 丢弃槽闭环
- TestCudaUnpermuteFastPath
  - test_sum_rows_fp32_zero_drop_fast_path_matches_token_unpermute_sum  _sum_rows_fp32 无丢弃槽快路径与 token_unpermute_sum_fp32 逐位一致且零 torch.where
  - test_sum_rows_fp32_dropped_slots_match_padded_reference  _sum_rows_fp32 含 -1 丢弃槽与 padding 后的 token_unpermute_sum_fp32 逐位一致并保留 NaN 屏蔽
  - test_cuda_unpermute_probs_none_zero_drop_uses_sum_rows_fast_path  公开 unpermute 在 probs=None 无丢弃槽且 sum_fp32=True/expert_order 两分支均走 _sum_rows_fp32 快路径
  - test_cuda_unpermute_topk1_fast_path_dispatches_cuda_token_unpermute  topk=1 无 probs/无丢弃槽时走 cuda_token_unpermute 且与参考逐位一致（含 fullgraph 前反向编译）
- TestMoEPermuteTopKWeightsAndFastPaths
  - test_torch_permute_topk_weights_1d_2d_and_empty  TorchMoEPermuteOp 支持 1D/2D topk_weights 置换与空/全丢弃输入并保留 autograd 边
  - test_cuda_permute_topk_weights_1d_2d_and_empty  CudaGroupedGemmPermuteOp 支持 1D/2D topk_weights 置换与空/num_out==0 输入并保留 autograd 边
- TestTorchMoEPermuteConformance
  - CPU 上对带 -1 EP 丢弃与激活内路由加权的 MoE 管线跑 O1b FP64 Gold 与 Gate 1~7
- TestTorchGroupGemmConformance
  - CPU 上对 TorchGroupGemmOp 跑 O1b FP64 Gold、FP64 gradcheck（含 0-token 专家槽位）与 Gate 1~7
- TestTritonGroupGemmConformance / TestCutlassGroupGemmConformance
  - GPU 上对 TritonGroupGemmOp 与 CutlassGroupGemmOp 跑 O1b FP64 Gold、Torch Oracle 对比与 Gate 1~6
- TestGpuMoEBackends / TestCudaPermuteConformance
  - GPU 上验证 CudaGroupedGemmPermuteOp（[K,T] src->dst 反向句柄）与 Torch Oracle 等价及 Triton/Cutlass GroupGemm 精度
  - GPU 上验证 CudaGroupedGemmPermuteOp expert_ordered_backward 与 cuda_token_permute_torch 逐位一致
"""

from __future__ import annotations

import io
from contextlib import redirect_stdout
from typing import Literal, cast

import pytest
import torch

from xtuner._testing.op_conformance import (
    OpConformanceSpec,
    OpConformanceSuite,
    verify_oracle_fwd_bwd_parity,
)
from xtuner.v1.ops.moe import (
    CUDA_GROUPED_GEMM_PERMUTE,
    CUTLASS_GROUP_GEMM,
    TORCH_GROUP_GEMM,
    TORCH_MOE_PERMUTE,
    TRITON_GROUP_GEMM,
    resolve_group_gemm_op,
    resolve_moe_permute_op,
)
from xtuner.v1.ops.moe.cuda.permute_unpermute import token_unpermute_sum_fp32_from_map


_FIXED_IDS = torch.tensor([[0, -1], [1, 0], [-1, 1], [0, 1], [2, -1], [-1, 2]], dtype=torch.int64)


def _moe_pipeline(op, ins, *, num_out_tokens=None):
    x, ids, w = ins
    topk = ids.size(1)
    px, pw, rm = op.permute(x, ids, topk_weights=w, num_out_tokens=num_out_tokens)
    h = px * 1.25
    if pw is not None:
        h = h * pw.unsqueeze(-1)
    return op.unpermute(h, rm, num_tokens=x.size(0), topk=topk, probs=None, sum_fp32=True)


def _moe_pipeline_probs(op, ins):
    # 路由权重不在激活内乘入，而是在 unpermute(probs=w) 阶段乘入的路径
    x, ids, w = ins
    topk = ids.size(1)
    px, _, rm = op.permute(x, ids)
    h = px * 1.25
    return op.unpermute(h, rm, num_tokens=x.size(0), topk=topk, probs=w, sum_fp32=True)


def _moe_fp64_gold(x, ids, w):
    # 直接在 FP64 中按 (token, slot) 计算 x * 1.25 * w 并跳过 -1 丢弃槽位
    out = torch.zeros(x.size(0), x.size(1), dtype=torch.float64, device=x.device)
    for n in range(x.size(0)):
        for k in range(ids.size(1)):
            eid = ids[n, k].item()
            if eid >= 0:
                out[n] = out[n] + x[n].to(torch.float64) * 1.25 * w[n, k].to(torch.float64)
    return out


def _make_moe_perm_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(55)
    x = torch.randn(6, 16, device=device, dtype=dtype, requires_grad=True)
    ids = _FIXED_IDS.to(device)
    w = torch.rand(6, 2, device=device, dtype=dtype, requires_grad=True)
    return x, ids, w


def _moe_edge_inputs(device: str):
    return [
        (
            "zero_tokens",
            (
                torch.empty(0, 16, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.empty(0, 2, device=device, dtype=torch.long),
                torch.empty(0, 2, device=device, dtype=torch.bfloat16, requires_grad=True),
            ),
        ),
        (
            "all_dropped",
            (
                torch.randn(3, 16, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.full((3, 2), -1, device=device, dtype=torch.long),
                torch.rand(3, 2, device=device, dtype=torch.bfloat16, requires_grad=True),
            ),
        ),
        (
            "one_token_no_drop",
            (
                torch.randn(1, 16, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.tensor([[0, 2]], device=device, dtype=torch.long),
                torch.rand(1, 2, device=device, dtype=torch.bfloat16, requires_grad=True),
            ),
        ),
    ]


def _group_gemm_gold(x, w, split_sizes):
    outs = []
    start = 0
    for i, sz in enumerate(split_sizes.tolist()):
        end = start + int(sz)
        outs.append(x[start:end].to(torch.float64) @ w[i].to(torch.float64).T)
        start = end
    return torch.cat(outs, dim=0)


def _make_gg_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(66)
    x = torch.randn(24, 16, device=device, dtype=dtype, requires_grad=True)
    w = (torch.randn(4, 20, 16, device=device, dtype=torch.float32) * 0.1).to(dtype).requires_grad_(True)
    sp = torch.tensor([8, 0, 6, 10], device=device, dtype=torch.int64)
    return x, w, sp


class TestMoEBehaviorAndLegacy:
    """验证不透明 row_id_map 契约、FP32 求和精度及 legacy 辅助函数。"""

    def test_torch_permute_opaque_map_and_drop_minus_one(self) -> None:
        # 验证 TorchMoEPermuteOp 过滤 -1 槽位且 row_id_map 为 [N_valid] dst->src 扁平槽位索引
        x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        ids = _FIXED_IDS
        px, pw, rm = TORCH_MOE_PERMUTE.permute(x, ids)
        assert px.shape == (8, 4) and rm is not None and rm.shape == (8,)
        # 所有置换行都来自有效 (token, slot)
        assert (rm >= 0).all() and torch.equal(px, x[rm // 2])
        # row_id_map 不被外部 index_select 解释，仅传回同一后端 unpermute 即可精确还原
        out = TORCH_MOE_PERMUTE.unpermute(px, rm, num_tokens=6, topk=2, probs=None, sum_fp32=True)
        assert out.shape == (6, 4) and torch.isfinite(out).all()

    def test_sum_fp32_and_expert_order_rounding_contract(self) -> None:
        # 验证 BF16 [128, 0.5*4] 在 FP32 单次求和得 130 而非 BF16 逐次累加的 128
        # 直接验证 unpermute 对空行输入的 autograd 连通
        out_tok = torch.empty(0, 4, dtype=torch.bfloat16, requires_grad=True)
        out_z = TORCH_MOE_PERMUTE.unpermute(out_tok, torch.empty(0, dtype=torch.long), num_tokens=3, topk=2)
        assert out_z.shape == (3, 4) and out_z.grad_fn is not None
        out_z.sum().backward()
        assert out_tok.grad is not None
        h5 = torch.tensor([[128.0], [0.5], [0.5], [0.5], [0.5]], dtype=torch.bfloat16, requires_grad=True)
        # 手工构造 dst_to_src=[0,1,2,3,4] 对应 1 个 token 的 5 个槽位需 topk=5；用 token 0 拥有全部 5 行的 map
        m = torch.arange(5, dtype=torch.long)
        y = TORCH_MOE_PERMUTE.unpermute(h5, m, num_tokens=1, topk=5, sum_fp32=True)
        assert y.dtype == torch.bfloat16 and y.item() == 130.0

        # 显式验证 expert_order=True 按排序后的行序逐个 FP32 累加
        eo_rows = torch.tensor([[16777216.0], [1.0], [-16777216.0]], dtype=torch.float32, requires_grad=True)
        # dst_to_src=[1, 0, 2] -> slot_to_row=[1, 0, 2]，sorted row 序对应原值 [row0, row1, row2] = [2**24, 1, -2**24]
        eo_map = torch.tensor([1, 0, 2], dtype=torch.long)
        y_eo = TORCH_MOE_PERMUTE.unpermute(eo_rows, eo_map, num_tokens=1, topk=3, sum_fp32=True, expert_order=True)
        # expert_order 按排序后的 expert_out 行号升序累加，结果等于按行 0,1,2 顺序的 FP32 左结合加法
        expected_loop = torch.zeros(1, 1, dtype=torch.float32)
        for row_idx in (0, 1, 2):
            expected_loop = expected_loop + eo_rows[row_idx].detach()
        torch.testing.assert_close(y_eo, expected_loop.to(eo_rows.dtype), atol=0, rtol=0)

        # 0 行 expert_out 早退时 probs 的梯度图也必须连通
        probs0 = torch.ones(2, 2, requires_grad=True)
        out_p0 = TORCH_MOE_PERMUTE.unpermute(
            torch.empty(0, 4, requires_grad=True),
            torch.full((4,), -1, dtype=torch.long),
            num_tokens=2,
            topk=2,
            probs=probs0,
        )
        assert out_p0.grad_fn is not None
        out_p0.sum().backward()
        assert probs0.grad is not None and torch.all(probs0.grad == 0)

    def test_expert_ordered_backward_torch_bitwise_matches_helper(self) -> None:
        # 验证 TorchMoEPermuteOp expert_ordered_backward 前反向与 cuda_token_permute_torch 辅助函数逐位一致
        from xtuner.v1.ops.moe.cuda.permute_unpermute import cuda_token_permute_torch

        torch.manual_seed(404)
        ids = torch.tensor([[3, 0, 2], [2, 3, 1], [0, 2, 3], [1, 3, 0]], dtype=torch.int32)
        x = torch.randn(4, 16, requires_grad=True)
        w = torch.rand(4, 3, requires_grad=True)
        px, pw, rm = TORCH_MOE_PERMUTE.permute(x, ids, topk_weights=w, expert_ordered_backward=True)
        x_ref = x.detach().clone().requires_grad_()
        px_ref, rm_ref = cuda_token_permute_torch(x_ref, ids, expert_ordered_backward=True)
        assert rm is not None and rm_ref is not None
        assert torch.equal(px, px_ref) and torch.equal(rm, rm_ref)
        assert pw is not None
        torch.testing.assert_close(pw, w.reshape(-1).index_select(0, rm_ref), atol=0, rtol=0)
        grad_x = torch.randn_like(px)
        grad_w = torch.randn_like(pw)
        (px * grad_x).sum().backward()
        (pw * grad_w).sum().backward()
        (px_ref * grad_x).sum().backward()
        assert x.grad is not None and x_ref.grad is not None
        assert torch.equal(x.grad, x_ref.grad)
        w_ref = torch.rand(4, 3, requires_grad=True)
        pw_ref = w_ref.reshape(-1).index_select(0, rm_ref)
        (pw_ref * grad_w).sum().backward()
        assert w.grad is not None and w_ref.grad is not None
        assert torch.equal(w.grad, w_ref.grad)

    def test_expert_ordered_backward_torch_unpermute_roundtrip(self) -> None:
        # 验证 TorchMoEPermuteOp expert_ordered_backward permute->unpermute 含 -1 丢弃槽时与手工参考一致
        torch.manual_seed(405)
        ids = _FIXED_IDS.to(torch.int32)
        x = torch.randn(6, 16, requires_grad=True)
        w = torch.rand(6, 2, requires_grad=True)
        px, pw, rm = TORCH_MOE_PERMUTE.permute(
            x, ids, topk_weights=w, num_out_tokens=8, num_negative_one_in_indices=4, expert_ordered_backward=True
        )
        assert rm is not None and pw is not None
        expert_out = px * 1.25 * pw.unsqueeze(-1)
        actual = TORCH_MOE_PERMUTE.unpermute(expert_out, rm, num_tokens=6, topk=2, sum_fp32=True, expert_order=True)
        expected = torch.zeros(6, 16, dtype=torch.float32)
        for n in range(6):
            valid_slots = sorted((int(ids[n, k]), k) for k in range(2) if int(ids[n, k]) >= 0)
            total = torch.zeros(16)
            for _, k in valid_slots:
                total = total + (x[n].detach().float() * 1.25 * w[n, k].detach().float())
            expected[n] = total
        torch.testing.assert_close(actual.float(), expected, atol=1e-5, rtol=1e-5)

    def test_moe_legacy_functions_and_cpu_protocol_helpers(self) -> None:
        # 验证 moe.protocol 中 cpu_permute/cpu_unpermute/cpu_group_gemm 纯 PyTorch 实现闭环正确
        from xtuner.v1.ops.moe.protocol import cpu_group_gemm, cpu_permute, cpu_unpermute

        h = torch.randn(4, 8)
        ids = torch.tensor([[0, 1], [1, 0], [2, 1], [0, 2]])
        ph, slots = cpu_permute(h, ids)
        assert ph.shape == (8, 8) and slots.shape == (8,)
        merged = cpu_unpermute(ph, slots, probs=torch.ones(4, 2))
        assert merged.shape == (4, 8)
        g = cpu_group_gemm(torch.randn(6, 4), torch.randn(2, 5, 4), torch.tensor([3, 3]))
        assert g.shape == (6, 5)


class TestCudaUnpermuteFastPath:
    """CUDA grouped_gemm 薄壳 unpermute 快路径与 FP32 行求和 Good Tests（CPU 外部后端桩）。"""

    def test_sum_rows_fp32_zero_drop_fast_path_matches_token_unpermute_sum(self) -> None:
        # 验证零丢弃槽时 _sum_rows_fp32 快路径与 token_unpermute_sum_fp32 逐位一致且不产生 torch.where
        from torch.utils._python_dispatch import TorchDispatchMode

        from xtuner.v1.ops.moe.cuda.permute_unpermute import token_unpermute_sum_fp32
        from xtuner.v1.ops.moe.permute import _sum_rows_fp32

        class _WhereCounter(TorchDispatchMode):
            def __init__(self) -> None:
                self.count = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if "where" in str(func):
                    self.count += 1
                return func(*args, **(kwargs or {}))

        torch.manual_seed(1201)
        num_tokens, topk, hidden = 2, 5, 2
        rows = torch.tensor([[4, 0, 2, 1, 3], [9, 5, 7, 6, 8]], dtype=torch.long)
        # 128 + 4*0.5 在 BF16 逐次累加会丢精度，确保 FP32 求和路径被真实覆盖
        witness = torch.tensor([[128.0, 128.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], dtype=torch.bfloat16)
        expert_out = torch.cat([witness, torch.randn(num_tokens * topk - 5, hidden, dtype=torch.bfloat16) * 64], dim=0)
        for expert_order in (False, True):
            actual = _sum_rows_fp32(expert_out, rows, None, expert_order)
            ref = token_unpermute_sum_fp32(expert_out, rows.reshape(-1), topk, expert_order=expert_order)
            assert actual.dtype == ref.dtype == torch.bfloat16
            assert torch.equal(actual, ref)
            with _WhereCounter() as counter:
                _ = _sum_rows_fp32(expert_out, rows, None, expert_order)
            assert counter.count == 0

    def test_sum_rows_fp32_dropped_slots_match_padded_reference(self) -> None:
        # 验证含 -1 丢弃槽时 _sum_rows_fp32 与 padded token_unpermute_sum_fp32 逐位一致并继续屏蔽 NaN
        from torch.utils._python_dispatch import TorchDispatchMode

        from xtuner.v1.ops.moe.cuda.permute_unpermute import token_unpermute_sum_fp32
        from xtuner.v1.ops.moe.permute import _sum_rows_fp32

        class _WhereCounter(TorchDispatchMode):
            def __init__(self) -> None:
                self.count = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if "where" in str(func):
                    self.count += 1
                return func(*args, **(kwargs or {}))

        torch.manual_seed(1202)
        topk, hidden = 2, 3
        rows = torch.tensor([[1, -1], [0, 3], [-1, -1], [2, 4]], dtype=torch.long)
        expert_out = torch.randn(5, hidden, dtype=torch.bfloat16) * 64
        flat = rows.reshape(-1)
        dropped = int((flat < 0).sum().item())
        assert dropped == 3 and expert_out.size(0) + dropped == flat.numel()
        padded = torch.cat([expert_out, expert_out.new_zeros((dropped, hidden))], dim=0)
        neg_rank = torch.cumsum((flat < 0).long(), dim=0) - 1
        row_of_slot = torch.where(flat >= 0, flat, expert_out.size(0) + neg_rank)
        for expert_order in (False, True):
            actual = _sum_rows_fp32(expert_out, rows, None, expert_order)
            ref = token_unpermute_sum_fp32(padded, row_of_slot, topk, expert_order=expert_order)
            assert torch.equal(actual, ref)
            with _WhereCounter() as counter:
                _ = _sum_rows_fp32(expert_out, rows, None, expert_order)
            assert counter.count > 0

        # 第 0 行仅被 -1 clamp 命中时，含 NaN 也不得泄漏到有效 token 输出
        poisoned = torch.tensor([[float("nan")], [2.0], [3.0]], dtype=torch.bfloat16)
        dropped_rows = torch.tensor([[2, -1], [1, -1]], dtype=torch.long)
        for expert_order in (False, True):
            out = _sum_rows_fp32(poisoned, dropped_rows, None, expert_order)
            assert torch.equal(out, torch.tensor([[3.0], [2.0]], dtype=torch.bfloat16))

    def test_cuda_unpermute_probs_none_zero_drop_uses_sum_rows_fast_path(self) -> None:
        # 验证公开 unpermute 在 probs=None 无丢弃槽且 sum_fp32=True/expert_order 两分支均走 _sum_rows_fp32 快路径
        from torch.utils._python_dispatch import TorchDispatchMode

        from xtuner.v1.ops.moe.cuda.permute_unpermute import token_unpermute_sum_fp32

        class _WhereCounter(TorchDispatchMode):
            def __init__(self) -> None:
                self.count = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if "where" in str(func):
                    self.count += 1
                return func(*args, **(kwargs or {}))

        torch.manual_seed(1204)
        num_tokens, topk, hidden = 2, 5, 2
        token_rows = torch.tensor([[4, 0, 2, 1, 3], [9, 5, 7, 6, 8]], dtype=torch.int32)
        row_id_map = token_rows.t().reshape(-1).contiguous()
        witness = torch.tensor([[128.0, 128.0], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]], dtype=torch.bfloat16)
        expert_out = torch.cat([witness, torch.randn(num_tokens * topk - 5, hidden, dtype=torch.bfloat16) * 64], dim=0)
        for expert_order in (False, True):
            actual = CUDA_GROUPED_GEMM_PERMUTE.unpermute(
                expert_out,
                row_id_map,
                num_tokens=num_tokens,
                topk=topk,
                probs=None,
                sum_fp32=True,
                expert_order=expert_order,
            )
            ref = token_unpermute_sum_fp32(expert_out, token_rows.reshape(-1), topk, expert_order=expert_order)
            assert torch.equal(actual, ref)
            assert torch.equal(actual[0], torch.full((hidden,), 130.0, dtype=torch.bfloat16))
            with _WhereCounter() as counter:
                _ = CUDA_GROUPED_GEMM_PERMUTE.unpermute(
                    expert_out,
                    row_id_map,
                    num_tokens=num_tokens,
                    topk=topk,
                    probs=None,
                    sum_fp32=True,
                    expert_order=expert_order,
                )
            assert counter.count == 0

    def test_cuda_unpermute_topk1_fast_path_dispatches_cuda_token_unpermute(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 topk=1 无 probs/无丢弃槽走 cuda_token_unpermute 逐位一致且支持 fullgraph 前反向编译，其余分支不回退快路径
        import importlib

        import xtuner.v1.ops.moe.cuda.permute_unpermute as pu_mod

        permute_mod = importlib.import_module("xtuner.v1.ops.moe.permute")

        class _StubGroupedGemmBackend:
            def require(self) -> _StubGroupedGemmBackend:
                return self

            def unpermute(self, input, row_id_map, prob, max_tokens, num_topK):
                assert prob.numel() == 0 and num_topK == 1 and row_id_map.numel() == max_tokens == input.size(0)
                # grouped_gemm 的 topk=1 map 是 k-major slot->row，无丢弃槽时直接按 token 槽位 gather
                return input.index_select(0, row_id_map.long().reshape(-1))

            def unpermute_bwd(self, input_bwd, input_fwd, row_id_map, prob):
                grad = input_bwd.new_zeros(input_fwd.shape)
                grad[row_id_map.long().reshape(-1)] = input_bwd
                return grad, torch.zeros_like(prob)

        monkeypatch.setattr(pu_mod, "_GROUPED_GEMM_BACKEND", _StubGroupedGemmBackend())
        calls: list[tuple[torch.Tensor | None]] = []
        orig_unpermute = permute_mod.cuda_token_unpermute

        def _spy(expert_out, row_id_map, probs=None):
            calls.append((probs,))
            return orig_unpermute(expert_out, row_id_map, probs)

        with monkeypatch.context() as scoped:
            scoped.setattr(permute_mod, "cuda_token_unpermute", _spy)
            torch.manual_seed(1203)
            token_out = torch.randn(4, 8, dtype=torch.bfloat16)
            token_to_row = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
            expert_out = torch.empty_like(token_out)
            expert_out[token_to_row.long()] = token_out
            actual = CUDA_GROUPED_GEMM_PERMUTE.unpermute(
                expert_out, token_to_row, num_tokens=4, topk=1, probs=None, sum_fp32=False
            )
            assert len(calls) == 1 and calls[0][0] is None
            assert actual.dtype == torch.bfloat16 and torch.equal(actual, token_out)
            ref = token_unpermute_sum_fp32_from_map(expert_out, token_to_row, 4, 1, is_cuda_permute=True)
            assert torch.equal(actual, ref)

            # sum_fp32=True、topk>1 与 -1 丢弃槽不得走 cuda_token_unpermute 快路径（改走 _sum_rows_fp32）
            calls.clear()
            slow_fp32 = CUDA_GROUPED_GEMM_PERMUTE.unpermute(
                expert_out, token_to_row, num_tokens=4, topk=1, probs=None, sum_fp32=True
            )
            assert torch.equal(slow_fp32, token_out)

            topk2_map = torch.tensor([0, 2, 3, 1], dtype=torch.int32)
            topk2_out = torch.randn(4, 8, dtype=torch.bfloat16)
            topk2_result = CUDA_GROUPED_GEMM_PERMUTE.unpermute(topk2_out, topk2_map, num_tokens=2, topk=2, probs=None)
            assert topk2_result.shape == (2, 8) and torch.isfinite(topk2_result).all()
            dropped_map = torch.tensor([1, -1, 0], dtype=torch.int32)
            dropped_out = CUDA_GROUPED_GEMM_PERMUTE.unpermute(
                torch.randn(2, 8, dtype=torch.bfloat16), dropped_map, num_tokens=3, topk=1, probs=None
            )
            assert len(calls) == 0 and dropped_out[1].abs().sum().item() == 0

        def _fast(eo: torch.Tensor, rm: torch.Tensor) -> torch.Tensor:
            return CUDA_GROUPED_GEMM_PERMUTE.unpermute(eo, rm, num_tokens=4, topk=1, probs=None, sum_fp32=False)

        grad_out = torch.randn_like(token_out)
        expected_grad = torch.empty_like(token_out)
        expected_grad[token_to_row.long()] = grad_out
        eager_in = expert_out.clone().requires_grad_(True)
        eager_out = _fast(eager_in, token_to_row)
        eager_out.backward(grad_out)
        assert torch.equal(eager_out, token_out)
        assert eager_in.grad is not None and torch.equal(eager_in.grad, expected_grad)

        compiled = torch.compile(_fast, fullgraph=True, dynamic=False)
        comp_in = expert_out.clone().requires_grad_(True)
        comp_out = compiled(comp_in, token_to_row)
        comp_out.backward(grad_out)
        assert torch.equal(comp_out, token_out)
        assert comp_in.grad is not None and torch.equal(comp_in.grad, expected_grad)


class TestMoEPermuteTopKWeightsAndFastPaths:
    """验证 MoEPermuteOp 1D/2D topk_weights、空/全丢弃输入与 2481739ef 快路径保持。"""

    def test_torch_permute_topk_weights_1d_2d_and_empty(self) -> None:
        # 验证 TorchMoEPermuteOp 在 1D/2D topk_weights 下按稳定专家序置换权重，且空输入/全丢弃保留 autograd 边
        torch.manual_seed(1301)
        x_1d = torch.randn(4, 8, requires_grad=True)
        ids_1d = torch.tensor([2, 0, 3, 1], dtype=torch.long)
        w_1d = torch.rand(4, requires_grad=True)
        px, pw, rm = TORCH_MOE_PERMUTE.permute(x_1d, ids_1d, topk_weights=w_1d)
        order_1d = torch.argsort(ids_1d, stable=True)
        assert pw is not None and rm is not None
        assert torch.equal(px, x_1d.index_select(0, order_1d))
        assert torch.equal(pw, w_1d.index_select(0, order_1d))
        assert torch.equal(rm, order_1d)
        (px.sum() + pw.sum()).backward()
        assert x_1d.grad is not None and w_1d.grad is not None

        x_2d = torch.randn(3, 8, requires_grad=True)
        ids_2d = torch.tensor([[1, 0], [0, 2], [2, 1]], dtype=torch.long)
        w_2d = torch.rand(3, 2, requires_grad=True)
        px2, pw2, rm2 = TORCH_MOE_PERMUTE.permute(x_2d, ids_2d, topk_weights=w_2d)
        order_2d = torch.argsort(ids_2d.reshape(-1), stable=True)
        assert pw2 is not None and rm2 is not None
        assert torch.equal(px2, x_2d.index_select(0, order_2d // 2))
        assert torch.equal(pw2, w_2d.reshape(-1).index_select(0, order_2d))
        assert torch.equal(rm2, order_2d)
        (px2.sum() + pw2.sum()).backward()
        assert x_2d.grad is not None and w_2d.grad is not None

        # 空输入：输出空张量必须带 grad_fn，反向给输入零梯度
        x_empty = torch.empty(0, 8, requires_grad=True)
        w_empty = torch.empty(0, 2, requires_grad=True)
        px_e, pw_e, rm_e = TORCH_MOE_PERMUTE.permute(
            x_empty, torch.empty(0, 2, dtype=torch.long), topk_weights=w_empty
        )
        assert (
            px_e.shape == (0, 8) and pw_e is not None and pw_e.shape == (0,) and rm_e is not None and rm_e.numel() == 0
        )
        assert px_e.grad_fn is not None and pw_e.grad_fn is not None
        (px_e.sum() + pw_e.sum()).backward()
        assert x_empty.grad is not None and w_empty.grad is not None

        # 全部 -1 丢弃槽且 num_out_tokens=0：输出 0 行并保留输入/权重梯度边
        x_drop = torch.randn(3, 8, requires_grad=True)
        w_drop = torch.rand(3, 2, requires_grad=True)
        px_d, pw_d, _ = TORCH_MOE_PERMUTE.permute(
            x_drop,
            torch.full((3, 2), -1, dtype=torch.long),
            topk_weights=w_drop,
            num_out_tokens=0,
        )
        assert px_d.shape == (0, 8) and pw_d is not None and pw_d.shape == (0,)
        assert px_d.grad_fn is not None and pw_d.grad_fn is not None
        (px_d.sum() + pw_d.sum()).backward()
        assert x_drop.grad is not None and torch.all(x_drop.grad == 0)
        assert w_drop.grad is not None and torch.all(w_drop.grad == 0)

    def test_cuda_permute_topk_weights_1d_2d_and_empty(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 CudaGroupedGemmPermuteOp.permute 的 1D/2D topk_weights 目标序与空/num_out==0 autograd 边
        import xtuner.v1.ops.moe.cuda.permute_unpermute as pu_mod

        class _StubGroupedGemmBackend:
            def is_available(self) -> bool:
                return True

            def require(self) -> _StubGroupedGemmBackend:
                return self

            def permute(self, input_act, indices, num_out_tokens, workspace_fw, input_max_expanded_token_num, num_neg):
                num_tokens, topk = indices.shape
                flat = indices.reshape(-1).long()
                max_id = int(flat.max().item()) + 1 if flat.numel() else 0
                order = torch.argsort(flat.masked_fill(flat < 0, max_id), stable=True)
                selected = order[:num_out_tokens]
                dst_of_slot = torch.full((num_tokens * topk,), -1, dtype=torch.int32, device=input_act.device)
                dst_of_slot.scatter_(
                    0, selected, torch.arange(selected.numel(), dtype=torch.int32, device=input_act.device)
                )
                row_id_map = dst_of_slot.view(num_tokens, topk).t().reshape(-1).contiguous()
                return input_act.index_select(0, selected // topk), row_id_map, []

            def unpermute(self, input_bwd, row_id_map, prob, max_tokens, num_topK):
                grads = input_bwd.new_zeros((max_tokens, *input_bwd.shape[1:]))
                rows = row_id_map.reshape(num_topK, max_tokens).t()
                for token in range(max_tokens):
                    for slot in range(num_topK):
                        dst = int(rows[token, slot].item())
                        if dst >= 0:
                            grads[token] = grads[token] + input_bwd[dst]
                return grads

        monkeypatch.setattr(pu_mod, "_GROUPED_GEMM_BACKEND", _StubGroupedGemmBackend())
        monkeypatch.setattr(CUDA_GROUPED_GEMM_PERMUTE, "require_available", lambda device="cuda": None)

        torch.manual_seed(1302)
        x_1d = torch.randn(4, 8, requires_grad=True)
        ids_1d = torch.tensor([2, 0, 3, 1], dtype=torch.int32)
        w_1d = torch.rand(4, requires_grad=True)
        px_1d, pw_1d, _ = CUDA_GROUPED_GEMM_PERMUTE.permute(x_1d, ids_1d, topk_weights=w_1d)
        order_1d = torch.argsort(ids_1d.long(), stable=True)
        assert pw_1d is not None
        assert torch.equal(px_1d, x_1d.index_select(0, order_1d))
        assert torch.equal(pw_1d, w_1d.index_select(0, order_1d))
        (px_1d.sum() + pw_1d.sum()).backward()
        assert x_1d.grad is not None and w_1d.grad is not None

        x_2d = torch.randn(3, 8, requires_grad=True)
        ids_2d = torch.tensor([[1, 0], [0, 2], [2, 1]], dtype=torch.int32)
        w_2d = torch.rand(3, 2, requires_grad=True)
        px_2d, pw_2d, _ = CUDA_GROUPED_GEMM_PERMUTE.permute(x_2d, ids_2d, topk_weights=w_2d)
        order_2d = torch.argsort(ids_2d.reshape(-1).long(), stable=True)
        assert pw_2d is not None
        assert torch.equal(px_2d, x_2d.index_select(0, order_2d // 2))
        assert torch.equal(pw_2d, w_2d.reshape(-1).index_select(0, order_2d))
        (px_2d.sum() + pw_2d.sum()).backward()
        assert x_2d.grad is not None and w_2d.grad is not None

        # 全丢弃 num_out==0：返回 0 行与全 -1 map，且输入/权重仍保留 autograd 边
        x_drop = torch.randn(3, 8, requires_grad=True)
        w_drop = torch.rand(3, 2, requires_grad=True)
        px_drop, pw_drop, rm_drop = CUDA_GROUPED_GEMM_PERMUTE.permute(
            x_drop, torch.full((3, 2), -1, dtype=torch.int32), topk_weights=w_drop
        )
        assert px_drop.shape == (0, 8) and pw_drop is not None and pw_drop.shape == (0,)
        assert rm_drop is not None and rm_drop.shape == (6,) and torch.all(rm_drop == -1)
        assert px_drop.grad_fn is not None and pw_drop.grad_fn is not None
        (px_drop.sum() + pw_drop.sum()).backward()
        assert x_drop.grad is not None and torch.all(x_drop.grad == 0)
        assert w_drop.grad is not None and torch.all(w_drop.grad == 0)

        # 空输入：返回空 map 并保留梯度边
        x_empty = torch.empty(0, 8, requires_grad=True)
        w_empty = torch.empty(0, 2, requires_grad=True)
        px_e, pw_e, rm_e = CUDA_GROUPED_GEMM_PERMUTE.permute(
            x_empty, torch.empty(0, 2, dtype=torch.int32), topk_weights=w_empty
        )
        assert (
            px_e.shape == (0, 8) and pw_e is not None and pw_e.shape == (0,) and rm_e is not None and rm_e.numel() == 0
        )
        assert px_e.grad_fn is not None and pw_e.grad_fn is not None


class TestTorchMoEPermuteConformance(OpConformanceSuite):
    """TorchMoEPermuteOp 管线在 -1 EP 丢弃下的 FP64 数学锚点与 Gate 1~7。"""

    SPEC = OpConformanceSpec(
        name="torch_moe_permute_cpu",
        op=TORCH_MOE_PERMUTE,
        make_inputs=_make_moe_perm_inputs,
        call_op=lambda op, ins: _moe_pipeline(op, ins),
        compile_call_fn=lambda op, ins: _moe_pipeline(op, ins, num_out_tokens=8),
        fp64_math_gold_fn=_moe_fp64_gold,
        fp64_rel_l2_tol=2e-2,
        oracle_atol=1e-4,
        oracle_rtol=1e-4,
        make_edge_inputs=lambda dev: _moe_edge_inputs(dev),
        resolve_with_env_fn=lambda: resolve_moe_permute_op("torch", device="cpu"),
    )

    def test_probs_and_in_act_parity_on_torch_oracle(self) -> None:
        # 验证激活内加权（unpermute probs=None）与 unpermute 后乘 probs 两种路径数值接近
        ins = _make_moe_perm_inputs(torch.float32, "cpu")
        y_in = _moe_pipeline(TORCH_MOE_PERMUTE, ins)
        y_post = _moe_pipeline_probs(TORCH_MOE_PERMUTE, ins)
        torch.testing.assert_close(y_in, y_post, atol=1e-6, rtol=1e-6)


class TestTorchGroupGemmConformance(OpConformanceSuite):
    """TorchGroupGemmOp 的 FP64 锚点、FP64 gradcheck（含 0-token 专家）与编译门禁。"""

    SPEC = OpConformanceSpec(
        name="torch_group_gemm_cpu",
        op=TORCH_GROUP_GEMM,
        make_inputs=_make_gg_inputs,
        call_op=lambda op, ins: op(ins[0], ins[1], ins[2]),
        compile_call_fn=lambda op, ins: op(ins[0], ins[1], [8, 0, 6, 10]),
        fp64_math_gold_fn=_group_gemm_gold,
        fp64_rel_l2_tol=1e-2,
        run_gradcheck=True,
        oracle_atol=1e-4,
        oracle_rtol=1e-4,
        make_edge_inputs=lambda dev: [
            (
                "zero_total_rows",
                (
                    torch.empty(0, 16, device=dev, dtype=torch.float32, requires_grad=True),
                    torch.randn(2, 8, 16, device=dev, dtype=torch.float32, requires_grad=True),
                    torch.tensor([0, 0]),
                ),
            ),
        ],
        resolve_with_env_fn=lambda: resolve_group_gemm_op("torch", device="cpu"),
    )


@pytest.mark.gpu
class TestCudaPermuteConformance(OpConformanceSuite):
    """CUDA `grouped_gemm` Permute 薄壳相对 Torch Oracle（含 -1 EP 过滤）的 GPU 门禁。"""

    SPEC = OpConformanceSpec(
        name="cuda_grouped_gemm_permute",
        op=CUDA_GROUPED_GEMM_PERMUTE,
        make_inputs=lambda dtype, dev: _make_moe_perm_inputs(torch.bfloat16, dev),
        call_op=lambda op, ins: _moe_pipeline(op, ins),
        compile_call_fn=lambda op, ins: _moe_pipeline(op, ins, num_out_tokens=8),
        fp64_math_gold_fn=_moe_fp64_gold,
        fp64_rel_l2_tol=3e-2,
        device="cuda",
        dtypes=(torch.bfloat16,),
        oracle_atol=2e-2,
        oracle_rtol=2e-2,
        make_edge_inputs=lambda dev: _moe_edge_inputs(dev),
        resolve_with_env_fn=lambda: resolve_moe_permute_op("cuda_grouped_gemm", device="cuda"),
        run_determinism=False,
    )

    def test_cuda_map_layout_is_opaque_and_differs_from_torch(self) -> None:
        # 证明 CUDA row_id_map 是 [K,T] src->dst（含 -1）而 Torch 是 [N_valid] dst->src，但二者外部结果一致
        if self._checked_device(self.SPEC) is None:
            return
        x = torch.randn(6, 8, device="cuda", dtype=torch.bfloat16)
        ids = _FIXED_IDS.to("cuda").to(torch.int32)
        _, _, rm_cuda = CUDA_GROUPED_GEMM_PERMUTE.permute(x, ids)
        _, _, rm_torch = TORCH_MOE_PERMUTE.permute(x, ids)
        assert rm_cuda is not None and rm_torch is not None
        assert rm_cuda.numel() == 12 and rm_torch.numel() == 8 and (rm_cuda == -1).sum().item() == 4
        verify_oracle_fwd_bwd_parity(
            lambda x_, w_: _moe_pipeline(CUDA_GROUPED_GEMM_PERMUTE, (x_, ids, w_)),
            lambda x_, w_: _moe_pipeline(TORCH_MOE_PERMUTE, (x_, ids.to(torch.long), w_)),
            (x, torch.rand(6, 2, device="cuda", dtype=torch.bfloat16)),
            atol=2e-2,
            rtol=2e-2,
        )

    def test_unpermute_without_probs_default_sum_and_zero_row_probs_grad(self) -> None:
        # 验证默认 sum_fp32=False + probs=None + topk=2 返回 [num_tokens, H] 且与 FP32 sum 一致，空行时 probs 梯度连通
        if self._checked_device(self.SPEC) is None:
            return
        x = torch.randn(6, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ids = _FIXED_IDS.to("cuda").to(torch.int32)
        px, _, rm = CUDA_GROUPED_GEMM_PERMUTE.permute(x, ids)
        y_default = CUDA_GROUPED_GEMM_PERMUTE.unpermute(px, rm, num_tokens=6, topk=2, probs=None, sum_fp32=False)
        y_fp32 = CUDA_GROUPED_GEMM_PERMUTE.unpermute(px, rm, num_tokens=6, topk=2, probs=None, sum_fp32=True)
        assert y_default.shape == (6, 16) and torch.isfinite(y_default).all()
        torch.testing.assert_close(y_default.float(), y_fp32.float(), atol=1e-2, rtol=1e-2)

        empty_e = torch.empty(0, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        probs = torch.ones(3, 2, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        rm_neg = torch.full((6,), -1, device="cuda", dtype=torch.int32)
        out_empty = CUDA_GROUPED_GEMM_PERMUTE.unpermute(
            empty_e, rm_neg, num_tokens=3, topk=2, probs=probs, sum_fp32=False
        )
        assert out_empty.shape == (3, 16) and out_empty.grad_fn is not None
        out_empty.sum().backward()
        assert probs.grad is not None and torch.all(probs.grad == 0) and empty_e.grad is not None

    def test_expert_ordered_backward_cuda_bitwise_matches_torch_helper(self) -> None:
        # 验证 CudaGroupedGemmPermuteOp expert_ordered_backward 前反向与 Torch op 逐位一致，且 opaque map 可闭环 unpermute
        if self._checked_device(self.SPEC) is None:
            return
        torch.manual_seed(505)
        ids = torch.tensor([[3, 0, 2], [2, 3, 1], [0, 2, 3], [1, 3, 0]], dtype=torch.int32, device="cuda")
        x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.rand(4, 3, device="cuda", dtype=torch.float32, requires_grad=True)
        counts = dict(num_out_tokens=ids.numel(), num_negative_one_in_indices=0)
        px, pw, rm = CUDA_GROUPED_GEMM_PERMUTE.permute(x, ids, topk_weights=w, expert_ordered_backward=True, **counts)
        x_ref = x.detach().clone().requires_grad_()
        w_ref = w.detach().clone().requires_grad_()
        px_ref, pw_ref, rm_ref = TORCH_MOE_PERMUTE.permute(
            x_ref, ids.long(), topk_weights=w_ref, expert_ordered_backward=True, **counts
        )
        assert rm is not None and rm_ref is not None and pw is not None and pw_ref is not None
        assert rm.numel() == ids.numel() and rm_ref.numel() == ids.numel()
        assert torch.equal(px, px_ref) and torch.equal(pw, pw_ref)
        grad_x = torch.randn_like(px)
        grad_w = torch.randn_like(pw)
        (px * grad_x).sum().backward()
        (pw * grad_w).sum().backward()
        (px_ref * grad_x).sum().backward()
        (pw_ref * grad_w).sum().backward()
        assert x.grad is not None and x_ref.grad is not None
        assert torch.equal(x.grad, x_ref.grad)
        assert w.grad is not None and w_ref.grad is not None
        assert torch.equal(w.grad, w_ref.grad)
        # opaque [K,T] src->dst map 必须与 Cuda unpermute 自洽且与 Torch oracle 输出逐位一致
        expert_out = (px.detach() * 1.25).to(torch.bfloat16)
        expected_out = TORCH_MOE_PERMUTE.unpermute(
            (px_ref.detach() * 1.25).to(torch.bfloat16),
            rm_ref,
            num_tokens=4,
            topk=3,
            sum_fp32=True,
            expert_order=True,
        )
        actual_out = CUDA_GROUPED_GEMM_PERMUTE.unpermute(
            expert_out, rm, num_tokens=4, topk=3, sum_fp32=True, expert_order=True
        )
        torch.testing.assert_close(actual_out, expected_out, atol=0, rtol=0)

    def test_expert_ordered_backward_cuda_drops_minus_one_slots_bitwise(self) -> None:
        # 验证含 -1 EP 丢弃槽的 expert_ordered_backward permute->unpermute 与 Torch oracle 逐位一致
        if self._checked_device(self.SPEC) is None:
            return
        torch.manual_seed(506)
        ids = _FIXED_IDS.to(device="cuda", dtype=torch.int32)
        x = torch.randn(6, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.rand(6, 2, device="cuda", dtype=torch.float32, requires_grad=True)
        counts = dict(num_out_tokens=8, num_negative_one_in_indices=4)
        px, pw, rm = CUDA_GROUPED_GEMM_PERMUTE.permute(x, ids, topk_weights=w, expert_ordered_backward=True, **counts)
        x_ref = x.detach().clone().requires_grad_()
        w_ref = w.detach().clone().requires_grad_()
        px_ref, pw_ref, rm_ref = TORCH_MOE_PERMUTE.permute(
            x_ref, ids.long(), topk_weights=w_ref, expert_ordered_backward=True, **counts
        )
        assert rm is not None and rm_ref is not None and pw is not None and pw_ref is not None
        assert torch.equal(px, px_ref) and torch.equal(pw, pw_ref)
        grad_x = torch.randn_like(px)
        grad_w = torch.randn_like(pw)
        (px * grad_x).sum().backward()
        (pw * grad_w).sum().backward()
        (px_ref * grad_x).sum().backward()
        (pw_ref * grad_w).sum().backward()
        assert x.grad is not None and x_ref.grad is not None
        assert torch.equal(x.grad, x_ref.grad)
        assert w.grad is not None and w_ref.grad is not None
        assert torch.equal(w.grad, w_ref.grad)
        expert_out = (px.detach() * 1.25).to(torch.bfloat16)
        expected_out = TORCH_MOE_PERMUTE.unpermute(
            (px_ref.detach() * 1.25).to(torch.bfloat16),
            rm_ref,
            num_tokens=6,
            topk=2,
            sum_fp32=True,
            expert_order=True,
        )
        actual_out = CUDA_GROUPED_GEMM_PERMUTE.unpermute(
            expert_out, rm, num_tokens=6, topk=2, sum_fp32=True, expert_order=True
        )
        torch.testing.assert_close(actual_out, expected_out, atol=0, rtol=0)

    def test_all_dropped_permute_returns_zero_rows_and_minus_one_map(self) -> None:
        # 验证 EP 全丢弃（num_out=0）直接短路返回 0 行 permuted_x/weights 与全 -1 的 row_id_map
        if self._checked_device(self.SPEC) is None:
            return
        x = torch.randn(3, 16, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        ids = torch.full((3, 2), -1, device="cuda", dtype=torch.int32)
        w = torch.ones(3, 2, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        px, pw, rm = CUDA_GROUPED_GEMM_PERMUTE.permute(x, ids, topk_weights=w)
        assert px.shape == (0, 16) and pw is not None and pw.shape == (0,)
        assert rm is not None and rm.shape == (6,) and torch.all(rm == -1)
        px.sum().backward()
        assert x.grad is not None

    def test_topk1_probs_none_fullgraph_compile_fwd_bwd(self) -> None:
        # 验证 CUDA grouped_gemm topk=1 probs=None 快路径在 fullgraph 编译下前反向与 eager 逐位一致
        if self._checked_device(self.SPEC) is None:
            return
        torch.manual_seed(1205)
        x = torch.randn(4, 16, device="cuda", dtype=torch.bfloat16)
        ids = torch.tensor([2, 0, 3, 1], device="cuda", dtype=torch.int32)
        px, _, rm = CUDA_GROUPED_GEMM_PERMUTE.permute(x, ids, num_negative_one_in_indices=0)
        assert rm is not None and rm.numel() == 4

        def _fast(eo: torch.Tensor) -> torch.Tensor:
            return CUDA_GROUPED_GEMM_PERMUTE.unpermute(eo, rm, num_tokens=4, topk=1, probs=None, sum_fp32=False)

        eager_in = px.detach().clone().requires_grad_(True)
        eager_out = _fast(eager_in)
        assert torch.equal(eager_out, x)
        grad_out = torch.randn_like(eager_out)
        eager_out.backward(grad_out)
        assert eager_in.grad is not None

        compiled = torch.compile(_fast, fullgraph=True, dynamic=False)
        comp_in = px.detach().clone().requires_grad_(True)
        comp_out = compiled(comp_in)
        comp_out.backward(grad_out)
        assert torch.equal(comp_out, eager_out)
        assert comp_in.grad is not None and torch.equal(comp_in.grad, eager_in.grad)


def _make_gpu_gg_inputs(dtype: torch.dtype, device: str):
    torch.manual_seed(66)
    x = torch.randn(24, 32, device=device, dtype=dtype, requires_grad=True)
    w = (torch.randn(4, 32, 32, device=device, dtype=torch.float32) * 0.1).to(dtype).requires_grad_(True)
    sp = torch.tensor([8, 0, 6, 10], device=device, dtype=torch.int64)
    return x, w, sp


def _make_gpu_gg_edges(device: str):
    return [
        (
            "zero_total_rows",
            (
                torch.empty(0, 32, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.randn(2, 32, 32, device=device, dtype=torch.bfloat16, requires_grad=True),
                torch.tensor([0, 0], device=device, dtype=torch.int64),
            ),
        ),
    ]


@pytest.mark.gpu
class TestTritonGroupGemmConformance(OpConformanceSuite):
    """GPU 上验证 TritonGroupGemmOp 相对 FP64/Torch Oracle 的前反向与编译门禁。"""

    SPEC = OpConformanceSpec(
        name="triton_group_gemm_cuda",
        op=TRITON_GROUP_GEMM,
        make_inputs=_make_gpu_gg_inputs,
        call_op=lambda op, ins: op(ins[0], ins[1], ins[2]),
        fp64_math_gold_fn=_group_gemm_gold,
        fp64_rel_l2_tol=2e-2,
        dtypes=(torch.bfloat16,),
        device="cuda",
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=_make_gpu_gg_edges,
        resolve_with_env_fn=lambda: resolve_group_gemm_op("triton", device="cuda"),
        run_determinism=False,
    )


@pytest.mark.gpu
class TestCutlassGroupGemmConformance(OpConformanceSuite):
    """GPU 上验证 CutlassGroupGemmOp 相对 FP64/Torch Oracle 的前反向与编译门禁。"""

    SPEC = OpConformanceSpec(
        name="cutlass_group_gemm_cuda",
        op=CUTLASS_GROUP_GEMM,
        make_inputs=_make_gpu_gg_inputs,
        call_op=lambda op, ins: op(ins[0], ins[1], ins[2]),
        fp64_math_gold_fn=_group_gemm_gold,
        fp64_rel_l2_tol=2e-2,
        dtypes=(torch.bfloat16,),
        device="cuda",
        oracle_atol=1e-2,
        oracle_rtol=1e-2,
        make_edge_inputs=_make_gpu_gg_edges,
        resolve_with_env_fn=lambda: resolve_group_gemm_op("cutlass", device="cuda"),
        run_determinism=False,
    )


@pytest.mark.gpu
class TestGpuMoEBackends:
    """验证 Triton 与 Cutlass GroupGemm 薄壳精度及零冗余 print。"""

    def test_triton_and_cutlass_group_gemm_parity_and_no_print(self) -> None:
        # 验证 Triton/Cutlass GroupGemm 与 Torch Oracle 前向数值一致，且 Cutlass 调用不打印调试横幅
        if not torch.cuda.is_available():
            assert TORCH_GROUP_GEMM.is_available("cpu") is True
            return

        x = torch.randn(16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = torch.randn(2, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True) * 0.05
        sp = torch.tensor([6, 10], device="cuda", dtype=torch.int64)
        ref = TORCH_GROUP_GEMM(x, w, sp)
        for name, candidate in (("triton", TRITON_GROUP_GEMM), ("cutlass", CUTLASS_GROUP_GEMM)):
            if not candidate.is_available("cuda"):
                continue
            op = resolve_group_gemm_op(cast(Literal["triton", "cutlass"], name), device="cuda")
            buf = io.StringIO()
            with redirect_stdout(buf):
                out = op(x, w, sp)
            assert buf.getvalue() == "", f"{name} printed unexpected output: {buf.getvalue()!r}"
            torch.testing.assert_close(out.float(), ref.float(), atol=1e-2, rtol=1e-2)
