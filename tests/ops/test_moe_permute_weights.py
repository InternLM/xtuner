"""CudaGroupedGemmPermuteOp.permute 的 topk_weights 置换 Good Tests（PR #2606 纯 CPU 回归）。

- TestCudaGroupedGemmPermuteWeights
  - test_weights_fwd_bwd_bitwise_parity_with_torch_oracle
  - test_weights_empty_and_all_dropped_keep_autograd_edge
  - test_dropped_slot_nan_inf_isolated_in_forward_and_backward
  - test_permute_weights_profiler_has_no_nonzero_argsort_or_item
  - test_permute_weights_torch_compile_fullgraph_matches_eager
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

import xtuner.v1.ops.moe.cuda.permute_unpermute as permute_unpermute_mod
from xtuner.v1.ops.moe import CUDA_GROUPED_GEMM_PERMUTE, TORCH_MOE_PERMUTE


class _CpuGroupedGemmBackend:
    """外部 grouped_gemm.backend C++ 库的 CPU 内存替身：按预算映射执行纯张量读写，自身零排序零同步。"""

    def __init__(self) -> None:
        self.token_of_dst = torch.empty(0, dtype=torch.long)
        self.row_id_map = torch.empty(0, dtype=torch.int32)

    def require(self) -> _CpuGroupedGemmBackend:
        return self

    def is_available(self) -> bool:
        return True

    def permute(
        self,
        input_act: torch.Tensor,
        indices: torch.Tensor,
        num_out_tokens: int,
        workspace_fw: list[torch.Tensor],
        input_max_expanded_token_num: int,
        num_neg: int,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        del workspace_fw, input_max_expanded_token_num, num_neg
        assert indices.numel() == self.row_id_map.numel()
        assert num_out_tokens == self.token_of_dst.numel()
        return input_act.index_select(0, self.token_of_dst), self.row_id_map, []

    def unpermute(
        self,
        input_bwd: torch.Tensor,
        row_id_map: torch.Tensor,
        prob: torch.Tensor,
        max_tokens: int,
        num_topK: int,
    ) -> torch.Tensor:
        del prob
        dst = row_id_map.long()
        gathered = input_bwd[dst.clamp_min(0)]
        km_grad = torch.where((dst >= 0).unsqueeze(-1), gathered, torch.zeros_like(gathered))
        return km_grad.reshape(num_topK, max_tokens, -1).sum(dim=0).to(input_bwd.dtype)


@pytest.fixture
def cpu_grouped_gemm(monkeypatch: pytest.MonkeyPatch) -> Callable[[torch.Tensor, int], None]:
    """在系统边界替换外部 grouped_gemm 后端并在 CPU 上放开硬件 device 门禁，返回用例映射绑定器。"""
    backend = _CpuGroupedGemmBackend()
    monkeypatch.setattr(permute_unpermute_mod, "_GROUPED_GEMM_BACKEND", backend)
    monkeypatch.setattr(CUDA_GROUPED_GEMM_PERMUTE, "require_available", lambda device="cuda": None)

    def _bind(topk_ids: torch.Tensor, num_out: int) -> None:
        # 仅在被测调用之外预算 grouped_gemm 输出的 dst/src 映射；被测调用内部走纯 index_select。
        topk = topk_ids.shape[-1] if topk_ids.dim() == 2 else 1
        flat = topk_ids.reshape(-1).long()
        fill = torch.iinfo(torch.long).max
        order = torch.argsort(flat.masked_fill(flat < 0, fill), stable=True)[:num_out]
        dst_of_slot = torch.full((flat.numel(),), -1, dtype=torch.int32)
        dst_of_slot.scatter_(0, order, torch.arange(num_out, dtype=torch.int32))
        backend.token_of_dst = (order // topk).contiguous()
        backend.row_id_map = dst_of_slot.view(-1, topk).t().reshape(-1).contiguous()

    return _bind


def _randint_exact(shape: tuple[int, ...], dtype: torch.dtype, low: int = -4, high: int = 5) -> torch.Tensor:
    # 小整数在 bf16/fp32 下任意顺序求和均无舍入误差，保证跨索引实现 x.grad 也严格 0-bit 相等。
    return torch.randint(low, high, shape, dtype=torch.int64).to(dtype)


class TestCudaGroupedGemmPermuteWeights:
    """CudaGroupedGemmPermuteOp.permute 的 topk_weights 数值、隔离、零同步与编译公开行为。"""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize(
        "topk_ids, weight_dim",
        [
            (torch.tensor([[2, 0], [1, 3], [0, 2], [3, 1]]), 2),
            (torch.tensor([[2, -1], [0, 1], [-1, 3], [1, -1], [0, 2], [-1, -1]]), 2),
            (torch.tensor([2, -1, 0, 1, -1, 2]), 1),
            (torch.tensor([2, 0, 3, 1]), 1),
        ],
        ids=["2d_no_drop", "2d_with_drop", "1d_with_drop", "1d_no_drop"],
    )
    def test_weights_fwd_bwd_bitwise_parity_with_torch_oracle(
        self,
        cpu_grouped_gemm: Callable[[torch.Tensor, int], None],
        dtype: torch.dtype,
        topk_ids: torch.Tensor,
        weight_dim: int,
    ) -> None:
        # 验证 num_neg==0 快路径与 num_neg>0 路径在 1D/2D topk_weights、fp32/bf16 下前反向与 Torch Oracle 0-bit 一致。
        # 示例:
        #   topk_ids=[[2,-1],[0,1],...] (num_neg=5, num_out=7) -> pw 与 w.grad 同 TORCH_MOE_PERMUTE 逐位相等。
        num_slots = topk_ids.numel()
        num_neg = int((topk_ids < 0).sum().item())
        num_out = num_slots - num_neg
        cpu_grouped_gemm(topk_ids, num_out)
        torch.manual_seed(2606)
        w_shape = (topk_ids.shape[0],) if weight_dim == 1 else tuple(topk_ids.shape)

        x = _randint_exact((topk_ids.shape[0], 8), dtype)
        w = torch.randn(w_shape, dtype=torch.float32).to(dtype)
        x_act, w_act = x.clone().requires_grad_(True), w.clone().requires_grad_(True)
        x_ref, w_ref = x.clone().requires_grad_(True), w.clone().requires_grad_(True)

        px, pw, rm = CUDA_GROUPED_GEMM_PERMUTE.permute(
            x_act, topk_ids, topk_weights=w_act, num_out_tokens=num_out, num_negative_one_in_indices=num_neg
        )
        px_ref, pw_ref, _ = TORCH_MOE_PERMUTE.permute(
            x_ref,
            topk_ids.long(),
            topk_weights=w_ref,
            num_out_tokens=num_out,
            num_negative_one_in_indices=num_neg,
        )
        assert pw is not None and pw_ref is not None and rm is not None
        assert px.shape == px_ref.shape and pw.shape == (num_out,)
        assert torch.equal(px, px_ref) and torch.equal(pw, pw_ref)

        g_px = _randint_exact(tuple(px.shape), dtype, low=-3, high=4)
        g_pw = torch.randn_like(pw)
        ((px_ref * g_px).sum() + (pw_ref * g_pw).sum()).backward()
        assert x_ref.grad is not None and x_ref.grad.norm().item() > 0
        assert w_ref.grad is not None and w_ref.grad.norm().item() > 0

        ((px * g_px).sum() + (pw * g_pw).sum()).backward()
        assert x_act.grad is not None and w_act.grad is not None
        assert torch.equal(x_act.grad, x_ref.grad) and torch.equal(w_act.grad, w_ref.grad)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_weights_empty_and_all_dropped_keep_autograd_edge(
        self,
        cpu_grouped_gemm: Callable[[torch.Tensor, int], None],
        dtype: torch.dtype,
    ) -> None:
        # 验证 num_out==0 全丢弃与 0-token 空输入均返回 0 行/0 元素且保留 autograd 边、反向给出严格全零梯度。
        # 示例:
        #   ids 全 -1 (6 槽, num_out=0) -> px:[0,8], pw:[0], grad_fn 非空, x.grad/w.grad 全 0。
        cases = [
            (
                torch.randn(3, 8, dtype=dtype),
                torch.full((3, 2), -1, dtype=torch.int32),
                torch.randn(3, 2, dtype=dtype),
            ),
            (
                torch.empty(0, 8, dtype=dtype),
                torch.empty(0, 2, dtype=torch.int32),
                torch.empty(0, 2, dtype=dtype),
            ),
            (
                torch.randn(4, 8, dtype=dtype),
                torch.full((4,), -1, dtype=torch.int32),
                torch.randn(4, dtype=dtype),
            ),
            (
                torch.empty(0, 8, dtype=dtype),
                torch.empty(0, dtype=torch.int32),
                torch.empty(0, dtype=dtype),
            ),
        ]
        for x_base, ids, w_base in cases:
            cpu_grouped_gemm(ids, 0)
            x_act, w_act = x_base.clone().requires_grad_(True), w_base.clone().requires_grad_(True)
            x_ref, w_ref = x_base.clone().requires_grad_(True), w_base.clone().requires_grad_(True)

            px, pw, rm = CUDA_GROUPED_GEMM_PERMUTE.permute(
                x_act, ids, topk_weights=w_act, num_out_tokens=0, num_negative_one_in_indices=ids.numel()
            )
            px_ref, pw_ref, _ = TORCH_MOE_PERMUTE.permute(
                x_ref, ids.long(), topk_weights=w_ref, num_out_tokens=0, num_negative_one_in_indices=ids.numel()
            )
            assert pw is not None and pw_ref is not None and rm is not None
            assert px.shape == px_ref.shape and pw.shape == (0,) and pw.dtype == dtype
            assert px.grad_fn is not None and pw.grad_fn is not None
            assert torch.equal(px, px_ref) and torch.equal(pw, pw_ref)

            (px.sum() + pw.sum()).backward()
            (px_ref.sum() + pw_ref.sum()).backward()
            assert x_act.grad is not None and w_act.grad is not None
            assert x_ref.grad is not None and w_ref.grad is not None
            assert torch.equal(w_act.grad, torch.zeros_like(w_act.grad))
            assert torch.equal(x_act.grad, x_ref.grad) and torch.equal(w_act.grad, w_ref.grad)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_dropped_slot_nan_inf_isolated_in_forward_and_backward(
        self,
        cpu_grouped_gemm: Callable[[torch.Tensor, int], None],
        dtype: torch.dtype,
    ) -> None:
        # 验证丢弃槽（rm==-1）携带 NaN/±Inf 时，有效输出与反向梯度零 NaN 且丢弃槽梯度严格 0.0、保留槽非零。
        # 示例:
        #   1D: w=[1.5, NaN, Inf, -2.0, -Inf], ids=[1,-1,-1,0,-1] -> pw=[-2.0, 1.5], w.grad=[-4.0, 0, 0, 3.0, 0]
        #   2D: w=[[1.5,NaN],[Inf,-2.0],[0,-Inf]], ids=[[1,-1],[-1,0],[-1,-1]] -> pw=[-2.0, 1.5]
        nan, inf = float("nan"), float("inf")
        cases = [
            (
                torch.tensor([1, -1, -1, 0, -1], dtype=torch.int32),
                torch.tensor([1.5, nan, inf, -2.0, -inf], dtype=torch.float32).to(dtype),
                torch.tensor([-2.0, 1.5], dtype=torch.float32).to(dtype),
                torch.tensor([-4.0, 0.0, 0.0, 3.0, 0.0], dtype=torch.float32).to(dtype),
            ),
            (
                torch.tensor([[1, -1], [-1, 0], [-1, -1]], dtype=torch.int32),
                torch.tensor([[1.5, nan], [inf, -2.0], [0.0, -inf]], dtype=torch.float32).to(dtype),
                torch.tensor([-2.0, 1.5], dtype=torch.float32).to(dtype),
                torch.tensor([[-4.0, 0.0], [0.0, 3.0], [0.0, 0.0]], dtype=torch.float32).to(dtype),
            ),
        ]
        for ids, w_base, expected_pw, expected_w_grad in cases:
            num_out = int((ids >= 0).sum().item())
            num_neg = ids.numel() - num_out
            cpu_grouped_gemm(ids, num_out)
            w = w_base.clone().requires_grad_(True)
            x = torch.ones(ids.shape[0], 4, dtype=dtype, requires_grad=True)

            _, pw, rm = CUDA_GROUPED_GEMM_PERMUTE.permute(
                x, ids, topk_weights=w, num_out_tokens=num_out, num_negative_one_in_indices=num_neg
            )
            assert pw is not None and rm is not None
            assert torch.equal(rm[rm >= 0].sort().values, torch.arange(num_out, dtype=rm.dtype))
            assert torch.isfinite(pw).all() and torch.isnan(pw).sum().item() == 0
            assert torch.equal(pw, expected_pw)

            grad_out = torch.tensor([3.0, -4.0], dtype=dtype)
            (pw * grad_out).sum().backward()
            assert w.grad is not None and torch.isfinite(w.grad).all() and torch.isnan(w.grad).sum().item() == 0
            assert torch.equal(w.grad, expected_w_grad)
            dropped_grad = w.grad.reshape(-1)[ids.reshape(-1) < 0]
            kept_grad = w.grad.reshape(-1)[ids.reshape(-1) >= 0]
            assert torch.equal(dropped_grad, torch.zeros_like(dropped_grad))
            assert (kept_grad != 0).all() and kept_grad.norm().item() > 0

    @pytest.mark.parametrize(
        "topk_ids, weight_dim",
        [
            (torch.tensor([[2, 0], [1, 3], [0, 2], [3, 1]]), 2),
            (torch.tensor([[2, -1], [0, 1], [-1, 3], [1, -1], [0, 2], [-1, -1]]), 2),
            (torch.tensor([2, -1, 0, 1, -1, 2]), 1),
        ],
        ids=["2d_no_drop", "2d_with_drop", "1d_with_drop"],
    )
    def test_permute_weights_profiler_has_no_nonzero_argsort_or_item(
        self,
        cpu_grouped_gemm: Callable[[torch.Tensor, int], None],
        topk_ids: torch.Tensor,
        weight_dim: int,
    ) -> None:
        # 验证 num_neg==0 与 num_neg>0 的前向与反向各自在 Profiler 中均无 aten::nonzero / aten::argsort / .item()。
        # 示例:
        #   含 -1 的 2D 权重 permute 前向只出现 where/scatter/slice，反向只出现 slice/gather 等纯张量算子。
        num_neg = int((topk_ids < 0).sum().item())
        num_out = topk_ids.numel() - num_neg
        cpu_grouped_gemm(topk_ids, num_out)
        forbidden = {"aten::nonzero", "aten::argsort", "aten::item", "aten::_local_scalar_dense"}

        w_base = torch.randn(topk_ids.shape[0], dtype=torch.float32).to(torch.bfloat16)
        if weight_dim == 2:
            w_base = torch.randn(tuple(topk_ids.shape), dtype=torch.float32).to(torch.bfloat16)
        x = torch.randn(topk_ids.shape[0], 8, dtype=torch.bfloat16)

        # 预热一次，排除首次算子分发初始化噪声。
        w_warm = w_base.clone().requires_grad_(True)
        px_w, pw_w, _ = CUDA_GROUPED_GEMM_PERMUTE.permute(
            x, topk_ids, topk_weights=w_warm, num_out_tokens=num_out, num_negative_one_in_indices=num_neg
        )
        assert pw_w is not None
        (px_w.sum() + pw_w.sum()).backward()

        w = w_base.clone().requires_grad_(True)
        with profile(activities=[ProfilerActivity.CPU]) as prof_fwd:
            px, pw, _ = CUDA_GROUPED_GEMM_PERMUTE.permute(
                x, topk_ids, topk_weights=w, num_out_tokens=num_out, num_negative_one_in_indices=num_neg
            )
        assert pw is not None
        fwd_ops = {evt.key for evt in prof_fwd.key_averages()}
        assert not (fwd_ops & forbidden), f"forward hit forbidden ops: {fwd_ops & forbidden}"

        with profile(activities=[ProfilerActivity.CPU]) as prof_bwd:
            (px.sum() + pw.sum()).backward()
        bwd_ops = {evt.key for evt in prof_bwd.key_averages()}
        assert not (bwd_ops & forbidden), f"backward hit forbidden ops: {bwd_ops & forbidden}"
        assert w.grad is not None and w.grad.norm().item() > 0

    @pytest.mark.parametrize(
        "topk_ids, weight_dim",
        [
            (torch.tensor([[2, 0], [1, 3], [0, 2], [3, 1]]), 2),
            (torch.tensor([[2, -1], [0, 1], [-1, 3], [1, -1], [0, 2], [-1, -1]]), 2),
            (torch.tensor([2, -1, 0, 1, -1, 2]), 1),
            (torch.tensor([2, 0, 3, 1]), 1),
        ],
        ids=["2d_no_drop", "2d_with_drop", "1d_with_drop", "1d_no_drop"],
    )
    def test_permute_weights_torch_compile_fullgraph_matches_eager(
        self,
        cpu_grouped_gemm: Callable[[torch.Tensor, int], None],
        monkeypatch: pytest.MonkeyPatch,
        topk_ids: torch.Tensor,
        weight_dim: int,
    ) -> None:
        # 验证 torch.compile(fullgraph=True, backend="aot_eager") 零断图编译前反向与 eager 0-bit 一致。
        # 示例:
        #   显式传入 int 型 num_out/num_neg 时，num_neg>0 与 num_neg==0 分支前反向均无断图且梯度逐位相等。
        monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", 64)
        num_neg = int((topk_ids < 0).sum().item())
        num_out = topk_ids.numel() - num_neg
        cpu_grouped_gemm(topk_ids, num_out)

        w_shape = (topk_ids.shape[0],) if weight_dim == 1 else tuple(topk_ids.shape)
        w_base = torch.randn(w_shape, dtype=torch.float32).to(torch.bfloat16)
        x_base = torch.randn(topk_ids.shape[0], 8, dtype=torch.bfloat16)

        def _run(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            px, pw, _ = CUDA_GROUPED_GEMM_PERMUTE.permute(
                x, topk_ids, topk_weights=w, num_out_tokens=num_out, num_negative_one_in_indices=num_neg
            )
            assert pw is not None
            return px, pw

        x_e = x_base.clone().requires_grad_(True)
        w_e = w_base.clone().requires_grad_(True)
        px_e, pw_e = _run(x_e, w_e)
        (px_e.sum() + pw_e.sum()).backward()
        assert x_e.grad is not None and w_e.grad is not None
        assert x_e.grad.norm().item() > 0 and w_e.grad.norm().item() > 0

        compiled = torch.compile(_run, fullgraph=True, dynamic=False, backend="aot_eager")
        x_c = x_base.clone().requires_grad_(True)
        w_c = w_base.clone().requires_grad_(True)
        px_c, pw_c = compiled(x_c, w_c)
        (px_c.sum() + pw_c.sum()).backward()
        assert x_c.grad is not None and w_c.grad is not None
        assert torch.equal(px_c, px_e) and torch.equal(pw_c, pw_e)
        assert torch.equal(x_c.grad, x_e.grad) and torch.equal(w_c.grad, w_e.grad)
