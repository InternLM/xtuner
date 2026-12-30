# Copyright (c) OpenMMLab. All rights reserved.
"""Modified from
https://github.com/fanshiqing/grouped_gemm/blob/v1.1.4/grouped_gemm/ops.py
Support torch compile."""

from collections.abc import Callable

import torch
from torch import Tensor

from xtuner.v1.ops.base import OptionalDep, use_hf_oracle
from xtuner.v1.ops.moe.protocol import (  # noqa: F401  # 兼容旧导入路径，调用方改从 ops.moe.protocol 导入
    permuted_rows_of,
    routing_weights_by_row,
)

from ..protocol import GROUPED_GEMM_BACKEND_DEP


_TRITON_DEP = OptionalDep("triton", install_hint="pip install triton")
_UNPERMUTE_TRITON_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_unpermute_sum_triton_impl: Callable[[Tensor, Tensor, int, int], Tensor] | None = None
_unpermute_from_map_triton_impl: Callable[[Tensor, Tensor, int, int], Tensor] | None = None


def resolve_triton_unpermute_sum() -> tuple[
    Callable[[Tensor, Tensor, int, int], Tensor],
    Callable[[Tensor, Tensor, int, int], Tensor],
]:
    """Pre-warm and cache the Triton FP32 unpermute-sum custom ops outside
    ``torch.compile``."""
    global _unpermute_sum_triton_impl, _unpermute_from_map_triton_impl
    _TRITON_DEP.require()
    if _unpermute_sum_triton_impl is not None and _unpermute_from_map_triton_impl is not None:
        return _unpermute_sum_triton_impl, _unpermute_from_map_triton_impl
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "Triton FP32 unpermute-sum was accessed cold inside torch.compile(fullgraph=True). "
            "Call `resolve_triton_unpermute_sum()` or `CudaGroupedGemmPermuteOp.require_available('cuda')` "
            "outside compiled forward."
        )
    from . import _unpermute_triton

    _unpermute_sum_triton_impl = _unpermute_triton._unpermute_sum_cuda
    _unpermute_from_map_triton_impl = _unpermute_triton._unpermute_from_map_cuda
    return _unpermute_sum_triton_impl, _unpermute_from_map_triton_impl


def try_triton_unpermute_sum_fp32(
    input_act: Tensor,
    row_ids: Tensor,
    num_tokens: int,
    topk: int,
    *,
    k_major: bool = True,
) -> Tensor | None:
    """Run the single-pass Triton FP32 unpermute-sum kernel when eligible, else
    return ``None``."""
    if (
        use_hf_oracle()
        or not input_act.is_cuda
        or not row_ids.is_cuda
        or input_act.ndim < 2
        or input_act.dtype not in _UNPERMUTE_TRITON_DTYPES
        or input_act.numel() == 0
        or num_tokens == 0
        or not _TRITON_DEP.is_available()
    ):
        return None
    if k_major:
        impl = _unpermute_from_map_triton_impl
        if impl is None:
            _, impl = resolve_triton_unpermute_sum()
        return impl(input_act, row_ids, num_tokens, topk)
    impl_flat = _unpermute_sum_triton_impl
    if impl_flat is None:
        impl_flat, _ = resolve_triton_unpermute_sum()
    return impl_flat(input_act, row_ids, num_tokens, topk)


class PermuteMoE_topK(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        input_act: Tensor,
        indices: Tensor,
        num_out_tokens: int = 0,
        num_negative_one_in_indices: int = 0,
    ):
        if not input_act.numel():
            return input_act, None

        if indices.dtype != torch.int32:
            indices = indices.to(torch.int32)

        if indices.dim() == 1:
            indices = indices.view(-1, 1)
        if not input_act.is_contiguous():
            input_act = input_act.contiguous()
        if not indices.is_contiguous():
            indices = indices.contiguous()

        num_topK = indices.size(1)

        permuted_act, row_id_map = _permute(
            input_act,
            indices,
            num_topK,
            num_out_tokens,
            num_negative_one_in_indices,
        )

        ctx.row_id_map = row_id_map
        ctx.num_tokens = indices.size(0)
        ctx.num_topK = num_topK
        return permuted_act, row_id_map

    @staticmethod
    def backward(  # type: ignore[override]
        ctx, permuted_act_grad: Tensor, row_id_map_grad: None
    ) -> tuple[Tensor, None, None, None]:
        if not permuted_act_grad.numel():
            return permuted_act_grad, None, None, None

        permuted_act_grad = permuted_act_grad.contiguous()

        row_id_map = ctx.row_id_map
        num_tokens = ctx.num_tokens
        num_topK = ctx.num_topK

        unpermuted_act_grad = _unpermute(permuted_act_grad, row_id_map, torch.tensor([]), num_tokens, num_topK)
        return unpermuted_act_grad, None, None, None


class UnpermuteMoE_topK(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_act: Tensor, row_id_map: Tensor, probs: Tensor | None = None):
        if not input_act.numel():
            ctx.probs = probs
            return input_act

        if not input_act.is_contiguous():
            input_act = input_act.contiguous()
        if not row_id_map.is_contiguous():
            row_id_map = row_id_map.contiguous()
        if probs is not None and not probs.is_contiguous():
            probs = probs.contiguous()

        if probs is not None and probs.dtype != torch.float32:
            probs = probs.to(torch.float32)

        num_tokens = probs.size(0) if probs is not None else input_act.size(0)
        num_topK = probs.size(1) if probs is not None else 1

        unpermuted_output = _unpermute(
            input_act,
            row_id_map,
            probs if probs is not None else torch.tensor([]),
            num_tokens,
            num_topK,
        )

        ctx.save_for_backward(input_act, row_id_map, probs)
        return unpermuted_output

    @staticmethod
    def backward(ctx, unpermuted_act_grad: Tensor) -> tuple[Tensor | None, None, Tensor | None]:  # type: ignore[override]
        if not unpermuted_act_grad.numel():
            return unpermuted_act_grad, None, ctx.probs

        input_act, row_id_map, probs = ctx.saved_tensors

        act_grad = None
        prob_grad = None
        if ctx.needs_input_grad[0]:
            act_grad, prob_grad = _unpermute_bwd(unpermuted_act_grad, input_act, row_id_map, probs)

        if not ctx.needs_input_grad[2]:
            prob_grad = None

        return act_grad, None, prob_grad


def cuda_token_permute(
    input_act, indices, num_topK: int | None = None, num_out_tokens=0, num_negative_one_in_indices=0
) -> tuple[Tensor, Tensor]:
    return PermuteMoE_topK.apply(input_act, indices, num_out_tokens, num_negative_one_in_indices)  # type: ignore[return-value]


def cuda_token_unpermute(input_act, row_id_map, probs=None) -> Tensor:
    return UnpermuteMoE_topK.apply(input_act, row_id_map, probs)  # type: ignore[return-value]


def cuda_token_permute_torch(
    input_act,
    indices,
    num_topK: int | None = None,
    num_out_tokens=0,
    num_negative_one_in_indices=0,
    *,
    expert_ordered_backward: bool = False,
) -> tuple[Tensor, Tensor]:
    assert num_topK is None and num_out_tokens == 0 and num_negative_one_in_indices == 0, (
        f"Unexpected arguments: num_topK={num_topK}, num_out_tokens={num_out_tokens}, num_negative_one_in_indices={num_negative_one_in_indices}"
    )
    if indices.dim() == 1:
        topk = 1
    else:
        topk = indices.size(1)
    flatten_indices = indices.view(-1)
    sorted_indices = torch.argsort(flatten_indices, stable=True)

    # With repeated token indices CUDA advanced indexing accumulates gradients in the
    # sorted row order. index_select and the fused permutation round differently in BF16.
    source = sorted_indices // topk
    permuted_tokens = input_act[source] if expert_ordered_backward else input_act.index_select(0, source)
    return permuted_tokens, sorted_indices


def token_unpermute_sum_fp32(
    input_act: Tensor,
    row_of_slot: Tensor,
    topk: int,
    *,
    probs: Tensor | None = None,
    expert_order: bool = False,
) -> Tensor:
    """The experts' outputs of every token added in float32 and rounded once.

    ``row_of_slot`` is flat, ``[tokens * topk]``: ``input_act[row_of_slot[token * topk + k]]`` is
    expert ``k``'s output for the token. The sum is taken in float32 whatever the dtype of
    ``input_act``, as a reference implementation does; ``cuda_token_unpermute`` adds in the input's
    dtype, which in bfloat16 rounds after every expert. When ``probs`` (``[tokens, topk]``) is
    provided, each expert output is weighted in float32 before summing without intermediate BF16
    rounding. With ``expert_order`` accumulate in increasing global expert ID, matching a reference
    scatter from expert-major rows.
    """
    assert row_of_slot.dim() == 1 and row_of_slot.numel() == input_act.size(0) and row_of_slot.numel() % topk == 0
    if input_act.size(0) == 0:
        # An EP rank may receive zero expert rows; keep the empty shape and the autograd edge.
        out = input_act[:0].reshape(0, *input_act.shape[1:])
        if probs is not None:
            out = out + (probs.sum() * 0).to(input_act.dtype)
        return out
    if probs is None and not expert_order:
        triton_out = try_triton_unpermute_sum_fp32(
            input_act, row_of_slot, input_act.size(0) // topk, topk, k_major=False
        )
        if triton_out is not None:
            return triton_out
    rows = row_of_slot.long().view(-1, topk)
    if probs is not None:
        assert probs.shape == rows.shape, f"Expected probs shape {tuple(rows.shape)}, got {tuple(probs.shape)}"
    if expert_order:
        # Permute orders the rows by global expert ID. After the return all-to-all they are in
        # that order again. A parallel reduction over router slots can round differently even
        # when all the terms are BF16 and the sum is FP32.
        order = rows.argsort(dim=-1)
        sorted_rows = rows.gather(-1, order)
        terms = input_act[sorted_rows].float()
        if probs is not None:
            terms = terms * probs.float().gather(-1, order).unsqueeze(-1)
        first, *others = terms.unbind(1)
        total = first
        for term in others:
            total = total + term
        return total.to(input_act.dtype)
    # gather in the input's dtype (exact), then the fixed-order sum in float32, so the result does
    # not depend on the schedule; gathering first halves the float32 temporary of upcasting first
    terms = input_act[rows].float()
    if probs is not None:
        terms = terms * probs.float().unsqueeze(-1)
        first, *others = terms.unbind(1)
        total = first
        for term in others:
            total = total + term
        return total.to(input_act.dtype)
    return terms.sum(dim=1).to(input_act.dtype)


def token_unpermute_sum_fp32_from_map(
    input_act: Tensor,
    row_ids_map: Tensor | None,
    num_tokens: int,
    topk: int,
    *,
    is_cuda_permute: bool,
) -> Tensor:
    """FP32 top-k sum for weights already applied in activation, from
    ``permute``'s ``row_ids_map``.

    Handles ``-1`` dropped/remote slots and empty local outputs without data-dependent control flow.
    """
    if num_tokens == 0:
        return input_act[:0]
    if input_act.size(0) == 0 or row_ids_map is None:
        # 全丢弃或 0 行输入时用 0 乘和保持 autograd 图连通，保证下游 register_prehook 可挂接
        return input_act.new_zeros((num_tokens, *input_act.shape[1:])) + (input_act.sum() * 0).to(input_act.dtype)
    if is_cuda_permute:
        # grouped_gemm 的 row_ids_map 按 k-major (k * num_tokens + n) 存置换行号，-1 表示丢弃槽位
        triton_out = try_triton_unpermute_sum_fp32(input_act, row_ids_map, num_tokens, topk, k_major=True)
        if triton_out is not None:
            return triton_out
        rows = row_ids_map.reshape(topk, num_tokens).t().long()
        valid = rows >= 0
        safe_rows = rows.clamp(min=0)
        # torch.where 掩码避免 -1 槽位 clamp 到第 0 行后产生 0*inf=nan 或向第 0 行回传 nan 梯度
        return torch.where(valid.unsqueeze(-1), input_act[safe_rows].float(), 0.0).sum(dim=1).to(input_act.dtype)
    row_of_slot = row_ids_map.argsort()
    return token_unpermute_sum_fp32(input_act, row_of_slot, topk)


def cuda_token_unpermute_torch(
    input_act: torch.Tensor,
    row_id_map: torch.Tensor,
    probs: torch.Tensor | None = None,
) -> Tensor:
    assert row_id_map.numel() == input_act.size(0)
    if probs is not None:
        # Unpermute and merge the tokens with their probs
        num_unpermuted_tokens = probs.numel()
        topk = probs.size(1)
    else:
        # Unpermute the tokens without merge
        num_unpermuted_tokens = input_act.size(0)
        topk = 1

    unpermuted_tokens = torch.zeros(
        [num_unpermuted_tokens, input_act.shape[-1]],
        dtype=input_act.dtype,
        device=input_act.device,
    )
    unpermuted_tokens.index_put_((row_id_map,), input_act, accumulate=False)
    unpermuted_tokens = unpermuted_tokens.reshape(-1, topk, input_act.size(-1))
    if probs is not None:
        unpermuted_tokens = unpermuted_tokens * probs.unsqueeze(-1)
    unpermuted_tokens = unpermuted_tokens.sum(dim=1)

    return unpermuted_tokens.to(input_act.dtype)


_GROUPED_GEMM_BACKEND = GROUPED_GEMM_BACKEND_DEP


# TODO: (yehaochen) maybe replace inherit from `torch.autograd.Function` with `register_autograd`


@torch.library.custom_op("moe::permute", mutates_args=())
def _permute(
    input_act: Tensor,
    indices: Tensor,
    num_topK: int,
    num_out_tokens: int,
    num_negative_one_in_indices: int,
) -> tuple[Tensor, Tensor]:
    input_max_expanded_token_num = input_act.size(0) * num_topK
    workspace_fw: list[Tensor] = []
    permuted_act, row_id_map, _ = _GROUPED_GEMM_BACKEND.require().permute(
        input_act,
        indices,
        num_out_tokens,
        workspace_fw,
        input_max_expanded_token_num,
        num_negative_one_in_indices,
    )
    return permuted_act, row_id_map


@_permute.register_fake
def _(
    input_act: Tensor,
    indices: Tensor,
    num_topK: int,
    num_out_tokens: int,
    num_negative_one_in_indices: int,
):
    num_rows = (
        num_out_tokens if num_out_tokens > 0 else max(input_act.shape[0] * num_topK - num_negative_one_in_indices, 0)
    )
    permuted_act = input_act.new_empty((num_rows, *input_act.shape[1:]))
    row_id_map = indices.new_empty((indices.numel(),))
    return permuted_act, row_id_map


@torch.library.custom_op("moe::unpermute", mutates_args=())
def _unpermute(input: Tensor, row_id_map: Tensor, prob: Tensor, max_tokens: int, num_topK: int) -> Tensor:
    if not input.is_contiguous():
        input = input.contiguous()
    return _GROUPED_GEMM_BACKEND.require().unpermute(input, row_id_map, prob, max_tokens, num_topK)


@_unpermute.register_fake
def _(input: Tensor, row_id_map: Tensor, prob: Tensor, max_tokens: int, num_topK: int) -> Tensor:
    return input.new_empty((max_tokens, *input.shape[1:]))


@torch.library.custom_op("moe::unpermute_bwd", mutates_args=())
def _unpermute_bwd(
    input_bwd: Tensor,
    input_fwd: Tensor,
    row_id_map: Tensor,
    prob: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    if not input_bwd.is_contiguous():
        input_bwd = input_bwd.contiguous()
    topk = input_fwd.shape[0] // input_bwd.shape[0]
    if prob is None:
        prob = torch.ones([input_bwd.size(0), topk], dtype=torch.float32, device=input_bwd.device)
    return _GROUPED_GEMM_BACKEND.require().unpermute_bwd(input_bwd, input_fwd, row_id_map, prob)


@_unpermute_bwd.register_fake
def _(
    input_bwd: Tensor,
    input_fwd: Tensor,
    row_id_map: Tensor,
    prob: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    act_grad = torch.empty_like(input_fwd)
    topk = input_fwd.shape[0] // input_bwd.shape[0]
    prob_grad = torch.empty((input_bwd.size(0), topk), dtype=torch.float32, device=input_bwd.device)
    return act_grad, prob_grad
