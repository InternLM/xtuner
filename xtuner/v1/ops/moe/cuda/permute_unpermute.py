# Copyright (c) OpenMMLab. All rights reserved.
"""Modified from
https://github.com/fanshiqing/grouped_gemm/blob/v1.1.4/grouped_gemm/ops.py
Support torch compile."""

import torch
from torch import Tensor


try:
    from grouped_gemm import backend
except ImportError:
    backend = None

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - triton is present on the V4 GPU path
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _unpermute_sum_from_map_fwd_kernel(
        in_ptr,
        map_ptr,
        out_ptr,
        num_rows,
        num_tokens,
        hidden,
        topk: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0)
        hb = tl.program_id(1)
        offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for k in tl.static_range(topk):
            r = tl.load(map_ptr + k * num_tokens + n).to(tl.int64)
            valid = (r >= 0) & (r < num_rows)
            safe_r = tl.where(valid, r, 0)
            vals = tl.load(in_ptr + safe_r * hidden + offs, mask=mask & valid, other=0.0).to(tl.float32)
            acc += vals
        tl.store(out_ptr + n.to(tl.int64) * hidden + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _unpermute_sum_from_map_bwd_kernel(
        grad_ptr,
        map_ptr,
        grad_in_ptr,
        num_rows,
        num_tokens,
        hidden,
        topk: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0)
        hb = tl.program_id(1)
        offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        g = tl.load(grad_ptr + n.to(tl.int64) * hidden + offs, mask=mask, other=0.0)
        for k in tl.static_range(topk):
            r = tl.load(map_ptr + k * num_tokens + n).to(tl.int64)
            valid = (r >= 0) & (r < num_rows)
            safe_r = tl.where(valid, r, 0)
            tl.store(grad_in_ptr + safe_r * hidden + offs, g, mask=mask & valid)

    @triton.jit
    def _unpermute_sum_fwd_kernel(
        in_ptr,
        rows_ptr,
        out_ptr,
        hidden,
        topk: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0)
        hb = tl.program_id(1)
        offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        row_base = n.to(tl.int64) * topk
        for k in tl.static_range(topk):
            r = tl.load(rows_ptr + row_base + k).to(tl.int64)
            acc += tl.load(in_ptr + r * hidden + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + n.to(tl.int64) * hidden + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _unpermute_sum_bwd_kernel(
        grad_ptr,
        rows_ptr,
        grad_in_ptr,
        hidden,
        topk: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        n = tl.program_id(0)
        hb = tl.program_id(1)
        offs = hb * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = offs < hidden
        g = tl.load(grad_ptr + n.to(tl.int64) * hidden + offs, mask=mask, other=0.0)
        row_base = n.to(tl.int64) * topk
        for k in tl.static_range(topk):
            r = tl.load(rows_ptr + row_base + k).to(tl.int64)
            tl.store(grad_in_ptr + r * hidden + offs, g, mask=mask)

    _UNPERMUTE_BLOCK_H = 512

    @torch.library.custom_op("xtuner::token_unpermute_sum_from_map_cuda", mutates_args=(), device_types="cuda")
    def _unpermute_from_map_cuda(input_act: Tensor, row_ids_map: Tensor, num_tokens: int, topk: int) -> Tensor:
        if row_ids_map.numel() != num_tokens * topk:
            raise ValueError(
                f"row_ids_map.numel() ({row_ids_map.numel()}) must equal num_tokens * topk ({num_tokens * topk})"
            )
        input_act = input_act.contiguous()
        row_ids_map = row_ids_map.contiguous()
        num_rows = input_act.size(0)
        hidden = input_act.numel() // num_rows
        out = torch.empty((num_tokens, *input_act.shape[1:]), dtype=input_act.dtype, device=input_act.device)
        grid = (num_tokens, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))
        _unpermute_sum_from_map_fwd_kernel[grid](
            input_act.view(num_rows, hidden),
            row_ids_map,
            out.view(num_tokens, hidden),
            num_rows,
            num_tokens,
            hidden,
            topk=topk,
            BLOCK_H=_UNPERMUTE_BLOCK_H,
        )
        return out

    @_unpermute_from_map_cuda.register_fake
    def _(input_act: Tensor, row_ids_map: Tensor, num_tokens: int, topk: int) -> Tensor:
        del row_ids_map, topk
        return input_act.new_empty((num_tokens, *input_act.shape[1:]))

    @torch.library.custom_op("xtuner::token_unpermute_sum_from_map_cuda_bwd", mutates_args=(), device_types="cuda")
    def _unpermute_from_map_cuda_bwd(
        grad_output: Tensor, row_ids_map: Tensor, num_rows: int, num_tokens: int, topk: int
    ) -> Tensor:
        if row_ids_map.numel() != num_tokens * topk:
            raise ValueError(
                f"row_ids_map.numel() ({row_ids_map.numel()}) must equal num_tokens * topk ({num_tokens * topk})"
            )
        grad_output = grad_output.contiguous()
        row_ids_map = row_ids_map.contiguous()
        hidden = grad_output.numel() // num_tokens
        grad_in = torch.zeros((num_rows, hidden), dtype=grad_output.dtype, device=grad_output.device)
        grid = (num_tokens, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))
        _unpermute_sum_from_map_bwd_kernel[grid](
            grad_output.view(num_tokens, hidden),
            row_ids_map,
            grad_in,
            num_rows,
            num_tokens,
            hidden,
            topk=topk,
            BLOCK_H=_UNPERMUTE_BLOCK_H,
        )
        return grad_in

    @_unpermute_from_map_cuda_bwd.register_fake
    def _(grad_output: Tensor, row_ids_map: Tensor, num_rows: int, num_tokens: int, topk: int) -> Tensor:
        del row_ids_map, topk
        hidden = grad_output.numel() // num_tokens
        return grad_output.new_empty((num_rows, hidden))

    def _setup_unpermute_from_map_context(ctx, inputs, output) -> None:
        input_act, row_ids_map, num_tokens, topk = inputs
        ctx.save_for_backward(row_ids_map)
        ctx.input_shape = tuple(input_act.shape)
        ctx.num_tokens = num_tokens
        ctx.topk = topk

    def _unpermute_from_map_backward(ctx, grad_output: Tensor):
        (row_ids_map,) = ctx.saved_tensors
        grad_flat = _unpermute_from_map_cuda_bwd(
            grad_output, row_ids_map, ctx.input_shape[0], ctx.num_tokens, ctx.topk
        )
        return grad_flat.reshape(ctx.input_shape), None, None, None

    _unpermute_from_map_cuda.register_autograd(
        _unpermute_from_map_backward, setup_context=_setup_unpermute_from_map_context
    )

    @torch.library.custom_op("xtuner::token_unpermute_sum_cuda", mutates_args=(), device_types="cuda")
    def _unpermute_sum_cuda(input_act: Tensor, row_of_slot: Tensor, num_tokens: int, topk: int) -> Tensor:
        input_act = input_act.contiguous()
        row_of_slot = row_of_slot.contiguous()
        hidden = input_act.numel() // input_act.size(0)
        out = torch.empty((num_tokens, *input_act.shape[1:]), dtype=input_act.dtype, device=input_act.device)
        grid = (num_tokens, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))
        _unpermute_sum_fwd_kernel[grid](
            input_act.view(input_act.size(0), hidden),
            row_of_slot,
            out.view(num_tokens, hidden),
            hidden,
            topk=topk,
            BLOCK_H=_UNPERMUTE_BLOCK_H,
        )
        return out

    @_unpermute_sum_cuda.register_fake
    def _(input_act: Tensor, row_of_slot: Tensor, num_tokens: int, topk: int) -> Tensor:
        del row_of_slot, topk
        return input_act.new_empty((num_tokens, *input_act.shape[1:]))

    @torch.library.custom_op("xtuner::token_unpermute_sum_cuda_bwd", mutates_args=(), device_types="cuda")
    def _unpermute_sum_cuda_bwd(
        grad_output: Tensor, row_of_slot: Tensor, num_rows: int, num_tokens: int, topk: int
    ) -> Tensor:
        grad_output = grad_output.contiguous()
        row_of_slot = row_of_slot.contiguous()
        hidden = grad_output.numel() // num_tokens
        grad_in = torch.empty((num_rows, hidden), dtype=grad_output.dtype, device=grad_output.device)
        grid = (num_tokens, triton.cdiv(hidden, _UNPERMUTE_BLOCK_H))
        _unpermute_sum_bwd_kernel[grid](
            grad_output.view(num_tokens, hidden),
            row_of_slot,
            grad_in,
            hidden,
            topk=topk,
            BLOCK_H=_UNPERMUTE_BLOCK_H,
        )
        return grad_in

    @_unpermute_sum_cuda_bwd.register_fake
    def _(grad_output: Tensor, row_of_slot: Tensor, num_rows: int, num_tokens: int, topk: int) -> Tensor:
        del row_of_slot, topk
        hidden = grad_output.numel() // num_tokens
        return grad_output.new_empty((num_rows, hidden))

    def _setup_unpermute_sum_context(ctx, inputs, output) -> None:
        input_act, row_of_slot, num_tokens, topk = inputs
        ctx.save_for_backward(row_of_slot)
        ctx.input_shape = tuple(input_act.shape)
        ctx.num_tokens = num_tokens
        ctx.topk = topk

    def _unpermute_sum_backward(ctx, grad_output: Tensor):
        (row_of_slot,) = ctx.saved_tensors
        grad_flat = _unpermute_sum_cuda_bwd(grad_output, row_of_slot, ctx.input_shape[0], ctx.num_tokens, ctx.topk)
        return grad_flat.reshape(ctx.input_shape), None, None, None

    _unpermute_sum_cuda.register_autograd(_unpermute_sum_backward, setup_context=_setup_unpermute_sum_context)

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
    permuted_act, row_id_map, _ = backend.permute(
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
    permuted_act = input_act.new_empty((input_act.shape[0] * num_topK, *input_act.shape[1:]))
    row_id_map = indices.new_empty((indices.numel(),))
    return permuted_act, row_id_map


@torch.library.custom_op("moe::unpermute", mutates_args=())
def _unpermute(input: Tensor, row_id_map: Tensor, prob: Tensor, max_tokens: int, num_topK: int) -> Tensor:
    if not input.is_contiguous():
        input = input.contiguous()
    return backend.unpermute(input, row_id_map, prob, max_tokens, num_topK)


@_unpermute.register_fake
def _(input: Tensor, row_id_map: Tensor, prob: Tensor, max_tokens: int, num_topK: int) -> Tensor:
    return input.new_empty((input.shape[0] // num_topK, *input.shape[1:]))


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
    return backend.unpermute_bwd(input_bwd, input_fwd, row_id_map, prob)


@_unpermute_bwd.register_fake
def _(
    input_bwd: Tensor,
    input_fwd: Tensor,
    row_id_map: Tensor,
    prob: Tensor,
) -> tuple[Tensor, Tensor]:
    act_grad = torch.empty_like(input_fwd)
    topk = input_fwd.shape[0] // input_bwd.shape[0]
    prob_grad = torch.empty((input_bwd.size(0), topk), dtype=torch.float32, device=input_bwd.device)
    return act_grad, prob_grad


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


def permuted_rows_of(expert_ids: Tensor) -> Tensor:
    """The order ``permute`` gives the rows: expert ascending, then the flat
    (token, slot) index.

    Args:
        expert_ids: Expert ids of shape ``[tokens, topk]``, or already flat.

    Returns:
        Tensor: For every row of ``permute``, the flat (token, slot) it comes from.
    """
    return torch.argsort(expert_ids.reshape(-1).long(), stable=True)


def routing_weights_by_row(topk_ids: Tensor, topk_weights: Tensor) -> tuple[Tensor, Tensor]:
    """The routing weight of every row ``permute`` produces, and the row of
    every (token, slot).

    ``permute`` orders the rows by expert and, within an expert, keeps the (token, slot) pairs in
    their order, which ``cuda_token_permute_torch`` spells out as a stable sort of the expert ids.
    The same order gives every row its routing weight; its inverse gives every (token, slot) the row
    that carries it, which is what ``token_unpermute_sum_fp32`` adds. The dispatchers that apply the
    routing weights inside the experts' activation both take both from here, so the order is known
    in one place.

    Args:
        topk_ids: Expert ids of shape ``[tokens, topk]``.
        topk_weights: Routing weights of the same shape.

    Returns:
        tuple[Tensor, Tensor]: ``router_weights`` of shape ``[tokens * topk]``, the weight of each
        row in ``permute``'s order; ``row_of_slot`` of shape ``[tokens * topk]``, its inverse.
    """
    rows_in_order = permuted_rows_of(topk_ids)
    return topk_weights.reshape(-1)[rows_in_order], rows_in_order.argsort()


def token_unpermute_sum_fp32(
    input_act: Tensor, row_of_slot: Tensor, topk: int, *, expert_order: bool = False
) -> Tensor:
    """The experts' outputs of every token added in float32 and rounded once.

    ``row_of_slot`` is flat, ``[tokens * topk]``: ``input_act[row_of_slot[token * topk + k]]`` is
    expert ``k``'s output for the token. The sum is taken in float32 whatever the dtype of
    ``input_act``, as a reference implementation does; ``cuda_token_unpermute`` adds in the input's
    dtype, which in bfloat16 rounds after every expert. With ``expert_order`` accumulate in
    increasing global expert ID, matching a reference scatter from expert-major rows.
    """
    assert row_of_slot.dim() == 1 and row_of_slot.numel() == input_act.size(0) and row_of_slot.numel() % topk == 0
    if input_act.size(0) == 0:
        # An EP rank may receive zero expert rows; keep the empty shape and the autograd edge.
        return input_act[:0].reshape(0, *input_act.shape[1:])
    if _HAS_TRITON and input_act.is_cuda and not expert_order:
        # One-pass register FP32 sum over k in order, then a single BF16 store; the backward
        # scatters each token's gradient to its (bijective) permuted row without atomics.
        return _unpermute_sum_cuda(input_act, row_of_slot, input_act.size(0) // topk, topk)
    rows = row_of_slot.long().view(-1, topk)
    if expert_order:
        # Permute orders the rows by global expert ID. After the return all-to-all they are in
        # that order again. A parallel reduction over router slots can round differently even
        # when all the terms are BF16 and the sum is FP32.
        first, *others = input_act[rows.sort(dim=-1).values].float().unbind(1)
        total = first
        for term in others:
            total = total + term
        return total.to(input_act.dtype)
    # gather in the input's dtype (exact), then the fixed-order sum in float32, so the result does
    # not depend on the schedule; gathering first halves the float32 temporary of upcasting first
    return input_act[rows].float().sum(dim=1).to(input_act.dtype)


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
        if _HAS_TRITON and input_act.is_cuda:
            if input_act.numel() == 0:
                return input_act.new_zeros((num_tokens, *input_act.shape[1:])) + (input_act.sum() * 0).to(
                    input_act.dtype
                )
            return _unpermute_from_map_cuda(input_act, row_ids_map, num_tokens, topk)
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
