# Copyright (c) OpenMMLab. All rights reserved.
"""Collective lookup and backward gradient kernels for Engram v2 sharded
tables.

Implements three communication topologies with a single D2H sync per hop:
  1. Direct 1-hop global All-to-All (``_DirectAll2AllLookupFn``) with optional local request coalescing.
  2. Hierarchical 2-hop All-to-All (``_HierarchicalAll2AllLookupFn``): intra-node NVLink exchange ->
     proxy ``torch.unique`` deduplication -> inter-node IB exchange, with intra-node FP32 gradient
     pre-aggregation before crossing IB.
  3. Intra-group FSDP2 1-hop NVLink lookup (``_IntraGroupFSDPLookupFn``) paired with inter-group FSDP2.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor
from torch.nn import functional as F


if TYPE_CHECKING:
    from .engram_table import _TableStreamManager


GradAccumDType = Literal["fp32", "table"]


def _exchange_splits(send_counts: torch.Tensor, group: dist.ProcessGroup) -> tuple[list[int], list[int]]:
    """Exchange per-peer split counts with a single host sync per hop."""
    recv_counts = torch.empty_like(send_counts)
    dist.all_to_all_single(recv_counts, send_counts, group=group)
    # 合并发/收计数单次拷回主机，将每跳 D2H 同步从 2 次压为 1 次。
    stacked = torch.stack((send_counts, recv_counts)).cpu().tolist()
    return [int(x) for x in stacked[0]], [int(x) for x in stacked[1]]


def _sum_row_grads(values: torch.Tensor, ids: torch.Tensor, num_rows: int) -> torch.Tensor:
    """Group repeated row IDs on the proxy or owner before summing."""
    return torch.ops.aten.embedding_dense_backward.default(values, ids, num_rows, -1, False)


def _accumulate_local_rows_grad(
    local_ids: torch.Tensor,
    row_grads: torch.Tensor,
    weight_shape: tuple[int, int],
    weight_dtype: torch.dtype,
    divisor: int,
    grad_accum_dtype: GradAccumDType,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scatter-add incoming row gradients into local owner storage and divide
    by ``divisor``.

    When ``out`` is provided, accumulates scaled gradients in-place into ``out`` without allocating
    an extra full-shard gradient buffer.
    """
    weight_grad = out if out is not None else torch.zeros(weight_shape, dtype=weight_dtype, device=row_grads.device)
    if local_ids.numel() == 0:
        return weight_grad
    if os.getenv("DCP_DETERMINISTIC_ROWS") == "1":
        # Work on the touched rows so an existing gradient never needs a second full shard.
        rows, inverse = torch.unique(local_ids, return_inverse=True)
        values = row_grads.float() if grad_accum_dtype == "fp32" else row_grads.to(weight_dtype)
        if out is not None:
            values = (row_grads.float() / divisor).to(values.dtype)
        sums = _sum_row_grads(values, inverse, rows.numel())
        if out is None:
            sums.div_(divisor)
        update = sums.to(weight_dtype)
        if out is not None:
            update = weight_grad.index_select(0, rows) + update
        return weight_grad.index_copy_(0, rows, update)
    if grad_accum_dtype == "fp32":
        if weight_dtype == torch.float32:
            if out is not None:
                weight_grad.index_add_(0, local_ids, row_grads.float() / divisor)
            else:
                weight_grad.index_add_(0, local_ids, row_grads.float())
                weight_grad.div_(divisor)
            return weight_grad
        # 低精度表仅对命中的唯一行开紧凑 FP32 累加缓冲，避免高频 N-gram 在 BF16 下大数吃小数。
        uniq_rows, inverse = torch.unique(local_ids, return_inverse=True)
        sums = torch.zeros((uniq_rows.numel(), weight_shape[1]), dtype=torch.float32, device=row_grads.device)
        sums.index_add_(0, inverse, row_grads.float())
        weight_grad.index_add_(0, uniq_rows, (sums / divisor).to(weight_dtype))
        return weight_grad
    if out is not None:
        weight_grad.index_add_(0, local_ids, (row_grads.float() / divisor).to(weight_dtype))
    else:
        weight_grad.index_add_(0, local_ids, row_grads.to(weight_dtype))
        weight_grad.div_(divisor)
    return weight_grad


def _coalesce_row_grads_fp32(
    row_grads: torch.Tensor,
    inverse: torch.Tensor,
    unique_count: int,
    wire_dtype: torch.dtype,
) -> torch.Tensor:
    """Pre-aggregate duplicate row gradients in FP32 before narrowing to
    ``wire_dtype``."""
    if unique_count == 0:
        return row_grads.new_empty((0, row_grads.shape[1]), dtype=wire_dtype)
    if os.getenv("DCP_DETERMINISTIC_ROWS") == "1":
        return _sum_row_grads(row_grads.float(), inverse, unique_count).to(wire_dtype)
    acc = torch.zeros((unique_count, row_grads.shape[1]), dtype=torch.float32, device=row_grads.device)
    acc.index_add_(0, inverse, row_grads.float())
    return acc.to(wire_dtype)


def _resolve_backward_wire_dtype(
    wire_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    coalesce_requests: bool,
) -> torch.dtype:
    """Choose a globally consistent collective gradient dtype from
    ``coalesce_requests``."""
    # 通信线宽必须由跨卡一致的 coalesce_requests 决定，不能依赖本卡或代理卡局部是否命中非空行（coalesce_inv）。
    if not coalesce_requests:
        return wire_dtype
    return wire_dtype if weight_dtype == torch.bfloat16 else weight_dtype


def _existing_local_grad(weight_param: torch.nn.Parameter) -> torch.Tensor | None:
    """Return existing local gradient storage for in-place accumulation when
    already allocated."""
    grad = weight_param.grad
    if grad is None:
        return None
    return grad._local_tensor if isinstance(grad, DTensor) else grad


def _accumulate_param_grad_async(weight_param: torch.nn.Parameter, local_grad: torch.Tensor) -> None:
    """Accumulate an async-stream local gradient shard directly onto
    ``weight_param.grad``."""
    if weight_param.grad is None:
        if isinstance(weight_param, DTensor):
            weight_param.grad = DTensor.from_local(
                local_grad,
                device_mesh=weight_param.device_mesh,
                placements=weight_param.placements,
                run_check=False,
                shape=weight_param.shape,
                stride=weight_param.stride(),
            )
        else:
            weight_param.grad = local_grad
    elif isinstance(weight_param.grad, DTensor):
        if weight_param.grad._local_tensor is not local_grad:
            weight_param.grad._local_tensor.add_(local_grad)
    elif weight_param.grad is not local_grad:
        weight_param.grad.add_(local_grad)


def _record_saved_on_stream(tensors: tuple[torch.Tensor | None, ...], stream: torch.cuda.Stream) -> None:
    for tensor in tensors:
        if tensor is not None and tensor.is_cuda:
            tensor.record_stream(stream)


def _run_async_param_grad(
    async_param: torch.nn.Parameter,
    stream_manager: _TableStreamManager | None,
    gradient: torch.Tensor,
    saved_tensors: tuple[torch.Tensor | None, ...],
    compute_local_grad: Callable[[torch.Tensor | None], torch.Tensor],
) -> None:
    """Compute and accumulate ``async_param.grad`` on the shared Engram stream
    (with sync fallback)."""
    engram_stream = stream_manager.get_stream(gradient.device) if stream_manager is not None else None
    existing_grad = _existing_local_grad(async_param)
    if engram_stream is not None and gradient.is_cuda:
        assert stream_manager is not None
        compute_stream = torch.cuda.current_stream(gradient.device)
        engram_stream.wait_stream(compute_stream)
        gradient.record_stream(engram_stream)
        _record_saved_on_stream(saved_tensors, engram_stream)
        if existing_grad is not None and existing_grad.is_cuda:
            existing_grad.record_stream(engram_stream)
        with torch.cuda.stream(engram_stream):
            local_grad = compute_local_grad(existing_grad)
            if existing_grad is None:
                _accumulate_param_grad_async(async_param, local_grad)
        stream_manager.track_async_grad_param(async_param)
        return
    # 兜底：若共享流已释放或退回非 CUDA，仍须把梯度写回 async_param.grad，防止绕过 _ToTorchTensor 后丢梯度。
    local_grad = compute_local_grad(existing_grad)
    if existing_grad is None:
        _accumulate_param_grad_async(async_param, local_grad)


class _DirectAll2AllLookupFn(torch.autograd.Function):
    """One-hop global All-to-All lookup with optional local deduplication and
    FP32 owner accumulation."""

    @staticmethod
    @torch.compiler.disable
    def forward(
        ctx: Any,
        weight: torch.Tensor,
        rows: torch.Tensor,
        rows_per_rank: int,
        out_dtype: torch.dtype,
        group: dist.ProcessGroup,
        coalesce_requests: bool,
        grad_accum_dtype: GradAccumDType,
        async_weight_param: torch.nn.Parameter | None,
        stream_manager: _TableStreamManager | None,
    ) -> torch.Tensor:
        world_size = dist.get_world_size(group)
        rank = dist.get_rank(group)
        requests = rows.reshape(-1).long()
        if coalesce_requests and requests.numel() > 0:
            send_ids, coalesce_inv = torch.unique(requests, return_inverse=True)
        else:
            send_ids, coalesce_inv = requests, None

        owners = torch.div(send_ids, rows_per_rank, rounding_mode="floor").clamp_(max=world_size - 1)
        order = torch.argsort(owners, stable=True)
        asked_counts = torch.bincount(owners, minlength=world_size)
        asked_sizes, incoming_sizes = _exchange_splits(asked_counts, group)

        incoming_rows = torch.empty(sum(incoming_sizes), dtype=torch.int64, device=rows.device)
        dist.all_to_all_single(incoming_rows, send_ids[order], incoming_sizes, asked_sizes, group=group)
        local_ids = incoming_rows - rank * rows_per_rank
        values = F.embedding(local_ids, weight).to(out_dtype)

        outgoing = torch.empty((send_ids.numel(), values.shape[1]), dtype=out_dtype, device=rows.device)
        dist.all_to_all_single(outgoing, values, asked_sizes, incoming_sizes, group=group)
        unique_looked_up = torch.empty_like(outgoing)
        unique_looked_up[order] = outgoing
        looked_up = unique_looked_up[coalesce_inv] if coalesce_inv is not None else unique_looked_up

        ctx.save_for_backward(order, local_ids, coalesce_inv)
        ctx.group = group
        ctx.asked_sizes = asked_sizes
        ctx.incoming_sizes = incoming_sizes
        ctx.unique_count = int(send_ids.numel())
        ctx.coalesce_requests = coalesce_requests
        ctx.weight_shape = (int(weight.shape[0]), int(weight.shape[1]))
        ctx.weight_dtype = weight.dtype
        ctx.grad_accum_dtype = grad_accum_dtype
        ctx.async_weight_param = async_weight_param
        ctx.stream_manager = stream_manager
        return looked_up.reshape(*rows.shape, weight.shape[1])

    @staticmethod
    @torch.compiler.disable
    def backward(
        ctx: Any, gradient: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None, None
        order, local_ids, coalesce_inv = ctx.saved_tensors
        width = ctx.weight_shape[1]
        wire_dtype = gradient.dtype
        world_size = dist.get_world_size(ctx.group)

        def _compute_local_grad(out: torch.Tensor | None = None) -> torch.Tensor:
            flat_grad = gradient.reshape(-1, width)
            send_dtype = _resolve_backward_wire_dtype(wire_dtype, ctx.weight_dtype, ctx.coalesce_requests)
            if coalesce_inv is not None:
                send_grads = _coalesce_row_grads_fp32(flat_grad, coalesce_inv, ctx.unique_count, send_dtype)
            else:
                send_grads = flat_grad.to(send_dtype)
            del flat_grad
            ordered_grads = send_grads.index_select(0, order)
            del send_grads
            owned = torch.empty((local_ids.numel(), width), dtype=send_dtype, device=gradient.device)
            dist.all_to_all_single(owned, ordered_grads, ctx.incoming_sizes, ctx.asked_sizes, group=ctx.group)
            del ordered_grads
            return _accumulate_local_rows_grad(
                local_ids, owned, ctx.weight_shape, ctx.weight_dtype, world_size, ctx.grad_accum_dtype, out=out
            )

        async_param: torch.nn.Parameter | None = ctx.async_weight_param
        if async_param is not None:
            _run_async_param_grad(
                async_param, ctx.stream_manager, gradient, (order, local_ids, coalesce_inv), _compute_local_grad
            )
            return None, None, None, None, None, None, None, None, None

        return _compute_local_grad(), None, None, None, None, None, None, None, None


class _HierarchicalAll2AllLookupFn(torch.autograd.Function):
    """Two-hop NVLink -> proxy ``torch.unique`` -> IB lookup for multi-node
    giant tables."""

    @staticmethod
    @torch.compiler.disable
    def forward(
        ctx: Any,
        weight: torch.Tensor,
        rows: torch.Tensor,
        rows_per_rank: int,
        out_dtype: torch.dtype,
        intra_group: dist.ProcessGroup,
        inter_group: dist.ProcessGroup,
        global_rank: int,
        world_size: int,
        coalesce_requests: bool,
        grad_accum_dtype: GradAccumDType,
        async_weight_param: torch.nn.Parameter | None,
        stream_manager: _TableStreamManager | None,
        telemetry_sink: list[int] | None,
    ) -> torch.Tensor:
        intra_size = dist.get_world_size(intra_group)
        inter_size = dist.get_world_size(inter_group)
        my_node = dist.get_rank(inter_group)
        requests = rows.reshape(-1).long()

        # Hop 1（机内 NVLink）：按 owner % intra_group_size 路由到本机同工位代理卡。
        owners1 = torch.div(requests, rows_per_rank, rounding_mode="floor").clamp_(max=world_size - 1)
        dest_lanes = owners1 % intra_size
        order1 = torch.argsort(dest_lanes, stable=True)
        asked1_counts = torch.bincount(dest_lanes, minlength=intra_size)
        asked1_sizes, incoming1_sizes = _exchange_splits(asked1_counts, intra_group)

        hop1_ids = torch.empty(sum(incoming1_sizes), dtype=torch.int64, device=rows.device)
        dist.all_to_all_single(hop1_ids, requests[order1], incoming1_sizes, asked1_sizes, group=intra_group)

        # 代理卡跨机跳前去重：砍掉机内重复请求，跨机 IB 仅传唯一行 ID 与唯一行向量。
        if coalesce_requests and hop1_ids.numel() > 0:
            hop2_send_ids, coalesce_inv = torch.unique(hop1_ids, return_inverse=True)
        else:
            hop2_send_ids, coalesce_inv = hop1_ids, None

        # Hop 2（跨机同工位 IB）：发往对应节点同工位 owner 卡（node * G + lane == global_owner）。
        dest_nodes = (
            torch.div(hop2_send_ids, rows_per_rank, rounding_mode="floor").clamp_(max=world_size - 1) // intra_size
        )
        order2 = torch.argsort(dest_nodes, stable=True)
        asked2_counts = torch.bincount(dest_nodes, minlength=inter_size)
        asked2_sizes, incoming2_sizes = _exchange_splits(asked2_counts, inter_group)
        if telemetry_sink is not None:
            telemetry_sink[0] += sum(cnt for n, cnt in enumerate(asked2_sizes) if n != my_node)

        hop2_inc_ids = torch.empty(sum(incoming2_sizes), dtype=torch.int64, device=rows.device)
        dist.all_to_all_single(hop2_inc_ids, hop2_send_ids[order2], incoming2_sizes, asked2_sizes, group=inter_group)

        local_ids = hop2_inc_ids - global_rank * rows_per_rank
        values2 = F.embedding(local_ids, weight).to(out_dtype)

        # Hop 2 逆路由回机内代理卡，再按 coalesce_inv 还原后走 Hop 1 逆路由回提问卡。
        hop2_recv = torch.empty((hop2_send_ids.numel(), weight.shape[1]), dtype=out_dtype, device=rows.device)
        dist.all_to_all_single(hop2_recv, values2, asked2_sizes, incoming2_sizes, group=inter_group)
        hop2_restored = torch.empty_like(hop2_recv)
        hop2_restored[order2] = hop2_recv
        hop1_replies = hop2_restored[coalesce_inv] if coalesce_inv is not None else hop2_restored

        hop1_recv = torch.empty((requests.numel(), weight.shape[1]), dtype=out_dtype, device=rows.device)
        dist.all_to_all_single(hop1_recv, hop1_replies, asked1_sizes, incoming1_sizes, group=intra_group)
        looked_up = torch.empty_like(hop1_recv)
        looked_up[order1] = hop1_recv

        ctx.save_for_backward(order1, order2, local_ids, coalesce_inv)
        ctx.intra_group = intra_group
        ctx.inter_group = inter_group
        ctx.world_size = world_size
        ctx.asked1_sizes = asked1_sizes
        ctx.incoming1_sizes = incoming1_sizes
        ctx.asked2_sizes = asked2_sizes
        ctx.incoming2_sizes = incoming2_sizes
        ctx.hop1_inc_count = sum(incoming1_sizes)
        ctx.hop2_unique_count = int(hop2_send_ids.numel())
        ctx.coalesce_requests = coalesce_requests
        ctx.weight_shape = (int(weight.shape[0]), int(weight.shape[1]))
        ctx.weight_dtype = weight.dtype
        ctx.grad_accum_dtype = grad_accum_dtype
        ctx.async_weight_param = async_weight_param
        ctx.stream_manager = stream_manager
        return looked_up.reshape(*rows.shape, weight.shape[1])

    @staticmethod
    @torch.compiler.disable
    def backward(
        ctx: Any, gradient: torch.Tensor
    ) -> tuple[torch.Tensor | None, None, None, None, None, None, None, None, None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None, None, None, None, None, None
        order1, order2, local_ids, coalesce_inv = ctx.saved_tensors
        width = ctx.weight_shape[1]
        wire_dtype = gradient.dtype

        def _compute_local_grad(out: torch.Tensor | None = None) -> torch.Tensor:
            # 反向 Hop 1：窄线宽（BF16/表线宽）机内回传到代理卡，用毕立即释放中间缓冲避免与整表梯度叠峰。
            row_grads1 = gradient.reshape(-1, width).to(wire_dtype).index_select(0, order1)
            hop1_inc_grad = torch.empty((ctx.hop1_inc_count, width), dtype=wire_dtype, device=gradient.device)
            dist.all_to_all_single(
                hop1_inc_grad, row_grads1, ctx.incoming1_sizes, ctx.asked1_sizes, group=ctx.intra_group
            )
            del row_grads1

            # 代理卡 FP32 预聚合机内重复行梯度后再转线宽发往跨机 IB（线宽由全局 coalesce_requests 决定）。
            hop2_dtype = _resolve_backward_wire_dtype(wire_dtype, ctx.weight_dtype, ctx.coalesce_requests)
            if coalesce_inv is not None:
                proxy_grad = _coalesce_row_grads_fp32(hop1_inc_grad, coalesce_inv, ctx.hop2_unique_count, hop2_dtype)
            else:
                proxy_grad = hop1_inc_grad.to(hop2_dtype)
            del hop1_inc_grad

            # 反向 Hop 2：跨机 IB 回传到 owner 卡，按 grad_accum_dtype 累加并除以全局 world_size。
            row_grads2 = proxy_grad.index_select(0, order2)
            del proxy_grad
            owned = torch.empty((local_ids.numel(), width), dtype=hop2_dtype, device=gradient.device)
            dist.all_to_all_single(owned, row_grads2, ctx.incoming2_sizes, ctx.asked2_sizes, group=ctx.inter_group)
            del row_grads2
            return _accumulate_local_rows_grad(
                local_ids, owned, ctx.weight_shape, ctx.weight_dtype, ctx.world_size, ctx.grad_accum_dtype, out=out
            )

        async_param: torch.nn.Parameter | None = ctx.async_weight_param
        if async_param is not None:
            _run_async_param_grad(
                async_param,
                ctx.stream_manager,
                gradient,
                (order1, order2, local_ids, coalesce_inv),
                _compute_local_grad,
            )
            return None, None, None, None, None, None, None, None, None, None, None, None, None

        return _compute_local_grad(), None, None, None, None, None, None, None, None, None, None, None, None


class _IntraGroupFSDPLookupFn(torch.autograd.Function):
    """One-hop intra-node NVLink lookup on FSDP2-unsharded owner shards (cross-
    node handled by FSDP2)."""

    @staticmethod
    @torch.compiler.disable
    def forward(
        ctx: Any,
        local_weight: torch.Tensor,
        rows: torch.Tensor,
        rows_per_owner: int,
        out_dtype: torch.dtype,
        owner_group: dist.ProcessGroup,
        coalesce_requests: bool,
        grad_accum_dtype: GradAccumDType,
    ) -> torch.Tensor:
        group_size = dist.get_world_size(owner_group)
        owner_rank = dist.get_rank(owner_group)
        requests = rows.reshape(-1).long()
        if coalesce_requests and requests.numel() > 0:
            send_ids, coalesce_inv = torch.unique(requests, return_inverse=True)
        else:
            send_ids, coalesce_inv = requests, None

        owners = torch.div(send_ids, rows_per_owner, rounding_mode="floor").clamp_(max=group_size - 1)
        order = torch.argsort(owners, stable=True)
        asked_counts = torch.bincount(owners, minlength=group_size)
        asked_sizes, incoming_sizes = _exchange_splits(asked_counts, owner_group)

        incoming_rows = torch.empty(sum(incoming_sizes), dtype=torch.int64, device=rows.device)
        dist.all_to_all_single(incoming_rows, send_ids[order], incoming_sizes, asked_sizes, group=owner_group)
        local_ids = incoming_rows - owner_rank * rows_per_owner
        values = F.embedding(local_ids, local_weight).to(out_dtype)

        outgoing = torch.empty((send_ids.numel(), values.shape[1]), dtype=out_dtype, device=rows.device)
        dist.all_to_all_single(outgoing, values, asked_sizes, incoming_sizes, group=owner_group)
        unique_looked_up = torch.empty_like(outgoing)
        unique_looked_up[order] = outgoing
        looked_up = unique_looked_up[coalesce_inv] if coalesce_inv is not None else unique_looked_up

        ctx.save_for_backward(order, local_ids, coalesce_inv)
        ctx.owner_group = owner_group
        ctx.asked_sizes = asked_sizes
        ctx.incoming_sizes = incoming_sizes
        ctx.unique_count = int(send_ids.numel())
        ctx.coalesce_requests = coalesce_requests
        ctx.weight_shape = (int(local_weight.shape[0]), int(local_weight.shape[1]))
        ctx.weight_dtype = local_weight.dtype
        ctx.grad_accum_dtype = grad_accum_dtype
        return looked_up.reshape(*rows.shape, local_weight.shape[1])

    @staticmethod
    @torch.compiler.disable
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor | None, None, None, None, None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        order, local_ids, coalesce_inv = ctx.saved_tensors
        width = ctx.weight_shape[1]
        wire_dtype = gradient.dtype
        group_size = dist.get_world_size(ctx.owner_group)

        flat_grad = gradient.reshape(-1, width)
        send_dtype = _resolve_backward_wire_dtype(wire_dtype, ctx.weight_dtype, ctx.coalesce_requests)
        if coalesce_inv is not None:
            send_grads = _coalesce_row_grads_fp32(flat_grad, coalesce_inv, ctx.unique_count, send_dtype)
        else:
            send_grads = flat_grad.to(send_dtype)
        del flat_grad
        ordered_grads = send_grads.index_select(0, order)
        del send_grads
        owned = torch.empty((local_ids.numel(), width), dtype=send_dtype, device=gradient.device)
        dist.all_to_all_single(owned, ordered_grads, ctx.incoming_sizes, ctx.asked_sizes, group=ctx.owner_group)
        del ordered_grads
        # 机内除以 intra_group_size，机间平均由 FSDP2 ReduceScatter 在 engram_fsdp 维度完成。
        local_grad = _accumulate_local_rows_grad(
            local_ids, owned, ctx.weight_shape, ctx.weight_dtype, group_size, ctx.grad_accum_dtype
        )
        return local_grad, None, None, None, None, None, None


__all__ = [
    "GradAccumDType",
    "_DirectAll2AllLookupFn",
    "_HierarchicalAll2AllLookupFn",
    "_IntraGroupFSDPLookupFn",
    "_exchange_splits",
]
