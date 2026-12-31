# Copyright (c) OpenMMLab. All rights reserved.
"""Sharded Engram embedding table, adaptive routing topology, and stream-
managed prefetch."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, cast

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard
from torch.nn import functional as F

from xtuner.v1.config import FSDPConfig
from xtuner.v1.utils.dist_utils import get_device_mesh
from xtuner.v1.utils.dtensor import is_sharded_placement, materialize_full
from xtuner.v1.utils.interleaved_shard import RuntimeLayout

from .engram_comm import (
    GradAccumDType,
    _DirectAll2AllLookupFn,
    _HierarchicalAll2AllLookupFn,
    _IntraGroupFSDPLookupFn,
)


TableRoutingPolicy = Literal[
    "auto",
    "replicated",
    "direct_all2all",
    "hierarchical_all2all",
    "intra_group_fsdp",
]
ConcreteRoutingPolicy = Literal[
    "replicated",
    "direct_all2all",
    "hierarchical_all2all",
    "intra_group_fsdp",
]

# Rows a table draws at a time when initializing itself without materializing the full logical table.
_ROWS_PER_BLOCK = 1 << 16


def shard_row_range(rank: int, num_embeddings: int, world_size: int) -> tuple[int, int]:
    """Rows of an embedding table that one rank owns once split by ``Shard(0)``
    (ceiling chunks).

    Args:
        rank (int): Rank inside the group that splits the table.
        num_embeddings (int): Logical rows of the whole table.
        world_size (int): Size of the group that splits the table.

    Returns:
        tuple[int, int]: Half-open ``[start, end)`` range owned by ``rank``.
    """
    if not 0 <= rank < world_size:
        raise ValueError(f"Rank {rank} lies outside a group of {world_size} ranks")
    rows_per_rank = -(-num_embeddings // world_size)
    if (world_size - 1) * rows_per_rank >= num_embeddings:
        raise ValueError(
            f"An embedding table of {num_embeddings} rows cannot give a row to each of {world_size} ranks"
        )
    start = rank * rows_per_rank
    return start, min(start + rows_per_rank, num_embeddings)


@dataclass
class LookupPrefetchHandle:
    """In-flight Engram lookup handle awaiting synchronization on the compute
    stream."""

    target_layer_idx: int
    embeddings: torch.Tensor
    ready_event: torch.cuda.Event | None = None
    consumed: bool = False

    def wait_and_consume(self) -> torch.Tensor:
        """Synchronize the compute stream with ``ready_event`` (if CUDA) and
        return embeddings."""
        if self.ready_event is not None and self.embeddings.is_cuda:
            compute_stream = torch.cuda.current_stream(self.embeddings.device)
            compute_stream.wait_event(self.ready_event)
            self.embeddings.record_stream(compute_stream)
            self.ready_event = None
        self.consumed = True
        return self.embeddings


class _TableStreamManager:
    """Manages a single shared CUDA stream for Engram forward prefetch and
    backward gradient accumulation.

    Forward lookup and backward gradient share the same NCCL process groups and are strictly serialized
    by FIFO order on one stream, avoiding duplicate per-stream caching-allocator pools under
    ``expandable_segments:True``. On CPU/Gloo (or when distributed is uninitialized), degrades to zero
    streams and synchronous execution.
    """

    def __init__(self) -> None:
        self.stream: torch.cuda.Stream | None = None
        self._touched_grad_params: list[torch.nn.Parameter] = []
        self._join_callback_queued: bool = False

    def get_stream(self, device: torch.device) -> torch.cuda.Stream | None:
        if device.type != "cuda" or not torch.cuda.is_available() or not dist.is_initialized():
            return None
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=device)
        return self.stream

    def track_async_grad_param(self, param: torch.nn.Parameter) -> None:
        if all(existing is not param for existing in self._touched_grad_params):
            self._touched_grad_params.append(param)
        if not self._join_callback_queued:
            # 注册 autograd 反向结束回调，保证未调 scale_and_reduce_grad() 的调用方也不出现流竞争。
            try:
                torch.autograd.Variable._execution_engine.queue_callback(self.wait_grad_stream)
                self._join_callback_queued = True
            except RuntimeError:
                pass

    def wait_grad_stream(self) -> None:
        """Join the shared Engram stream back onto the active compute stream
        before norm/clip/step."""
        self._join_callback_queued = False
        if self.stream is not None and torch.cuda.is_available():
            compute_stream = torch.cuda.current_stream(self.stream.device)
            compute_stream.wait_stream(self.stream)
            for param in self._touched_grad_params:
                grad = param.grad
                if grad is None:
                    continue
                local = grad.to_local() if isinstance(grad, DTensor) else grad
                if local.is_cuda:
                    local.record_stream(compute_stream)
        self._touched_grad_params.clear()

    def destroy(self) -> None:
        """Flush and release the owned CUDA stream without touching cached
        process groups."""
        self.wait_grad_stream()
        self.stream = None


def _validate_hierarchical_group(policy: ConcreteRoutingPolicy, intra_group_size: int, world_size: int) -> None:
    if not (1 < intra_group_size < world_size and world_size % intra_group_size == 0):
        raise ValueError(
            f"routing_policy={policy!r} requires 1 < intra_group_size ({intra_group_size}) "
            f"< world_size ({world_size}) dividing world_size evenly"
        )


def _init_row_slice_deterministic(
    local: torch.Tensor,
    *,
    global_start: int,
    valid_end: int,
    local_start: int,
    total_local_rows: int,
    embedding_dim: int,
    std: float,
    seed: int,
    generator: torch.Generator,
) -> None:
    """Fill valid rows ``[global_start, valid_end)`` deterministically in
    blocks and zero padding tail."""
    row = global_start
    while row < valid_end:
        block_first = row - row % _ROWS_PER_BLOCK
        block_last = min(valid_end, block_first + _ROWS_PER_BLOCK)
        generator.manual_seed((seed + block_first) % 2**64)
        # Always draw a full block so host/device RNG shapes stay topology-independent.
        block = torch.empty((_ROWS_PER_BLOCK, embedding_dim), device=local.device, dtype=local.dtype)
        block.normal_(mean=0.0, std=std, generator=generator)
        dst_start = local_start + (row - global_start)
        dst_len = block_last - row
        local.narrow(0, dst_start, dst_len).copy_(block[row - block_first : block_last - block_first])
        row = block_last
    valid_rows = max(0, valid_end - global_start)
    pad_rows = total_local_rows - valid_rows
    if pad_rows > 0:
        local.narrow(0, local_start + valid_rows, pad_rows).zero_()


class EngramTable(nn.Module):
    """One Engram embedding table supporting replicated, 1-hop, 2-hop
    coalesced, and intra-group FSDP2 routing.

    Implements ``HasLogicalRows`` (``dcp_logical_rows``) so DCP strips alignment padding and reshards
    cleanly across world sizes and routing policies.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        initializer_range: float = 0.02,
        *,
        coalesce_requests: bool = True,
        grad_accum_dtype: GradAccumDType = "fp32",
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.initializer_range = initializer_range
        self.coalesce_requests = coalesce_requests
        self.grad_accum_dtype: GradAccumDType = grad_accum_dtype
        self.weight = nn.Parameter(torch.empty((num_embeddings, embedding_dim)))

        self.routing_policy: ConcreteRoutingPolicy = "replicated"
        self.storage_rows: int = num_embeddings
        self.rows_per_rank: int = num_embeddings
        self.rows_per_owner: int = num_embeddings
        self.split_by_rows: bool = False

        self._world_mesh: DeviceMesh | None = None
        self._inter_mesh: DeviceMesh | None = None
        self._intra_mesh: DeviceMesh | None = None
        self._fsdp_mesh: DeviceMesh | None = None
        self._owner_mesh: DeviceMesh | None = None
        self._active_stream_manager: _TableStreamManager | None = None

        # 只读诊断计数：绝不参与任何控制流或数值分支。
        self._lookup_count: int = 0
        self._lookup_comm_count: int = 0
        self._inter_node_lookup_elems: list[int] = [0]

    @property
    def lookup_count(self) -> int:
        """Total number of ``EngramTable.forward`` executions (read-only
        diagnostic)."""
        return self._lookup_count

    @property
    def lookup_comm_count(self) -> int:
        """Total number of distributed lookup executions (read-only
        diagnostic)."""
        return self._lookup_comm_count

    @property
    def inter_node_lookup_elems(self) -> int:
        """Cumulative off-node Hop-2 row IDs transmitted by
        ``hierarchical_all2all`` (read-only diagnostic)."""
        return self._inter_node_lookup_elems[0]

    def reset_diagnostics(self) -> None:
        """Reset read-only lookup counters to zero."""
        self._lookup_count = 0
        self._lookup_comm_count = 0
        self._inter_node_lookup_elems[0] = 0

    def dcp_logical_rows(self) -> Mapping[str, int]:
        """Implement ``HasLogicalRows``: return logical row count for sharded
        or padded tables."""
        if self.is_sharded or self.weight.shape[0] != self.num_embeddings:
            return {"weight": self.num_embeddings}
        return {}

    @property
    def is_sharded(self) -> bool:
        """Whether the rows of the table are split over ranks."""
        weight = self.weight
        return isinstance(weight, DTensor) and any(is_sharded_placement(p) for p in weight.placements)

    def init_weights(self) -> None:
        """Deterministically initialize owned rows in blocks without gathering
        the full table.

        Works identically across unsharded, 1D ``Shard(0)``, and padded 2D ``(_StridedShard, Shard)`` layouts,
        always zeroing alignment padding rows ``[num_embeddings, storage_rows)``.
        """
        weight = self.weight
        local = weight.to_local() if isinstance(weight, DTensor) else weight
        generator = torch.Generator(device=local.device)
        seed = torch.initial_seed()
        with torch.no_grad():
            if isinstance(weight, DTensor) and any(is_sharded_placement(p) for p in weight.placements):
                for run in RuntimeLayout.from_dtensor(weight).owned_runs():
                    g_start = run.global_offset[0]
                    valid_end = min(g_start + run.local_size, self.num_embeddings)
                    _init_row_slice_deterministic(
                        local,
                        global_start=g_start,
                        valid_end=valid_end,
                        local_start=run.local_start,
                        total_local_rows=run.local_size,
                        embedding_dim=self.embedding_dim,
                        std=self.initializer_range,
                        seed=seed,
                        generator=generator,
                    )
            else:
                valid_end = min(local.shape[0], self.num_embeddings)
                _init_row_slice_deterministic(
                    local,
                    global_start=0,
                    valid_end=valid_end,
                    local_start=0,
                    total_local_rows=local.shape[0],
                    embedding_dim=self.embedding_dim,
                    std=self.initializer_range,
                    seed=seed,
                    generator=generator,
                )

    def apply_routing_policy(
        self,
        policy: ConcreteRoutingPolicy,
        *,
        device: str = "cpu",
        mesh_prefix: str = "default",
        intra_group_size: int = 8,
        world_mesh: DeviceMesh | None = None,
        fsdp_config: FSDPConfig | None = None,
        frozen_dtype: torch.dtype | None = None,
    ) -> None:
        """Apply one concrete routing topology (``replicated``,
        ``direct_all2all``, ``hierarchical_all2all``, or ``intra_group_fsdp``)
        using cached meshes from ``get_device_mesh``."""
        if policy == "replicated":
            if self.split_by_rows:
                raise RuntimeError("This Engram table is already sharded and cannot be reset to 'replicated'.")
            self.routing_policy = "replicated"
            return

        if not dist.is_initialized():
            raise RuntimeError(f"routing_policy={policy!r} requires torch.distributed to be initialized")

        if policy == "direct_all2all":
            mesh = self._resolve_flat_mesh(device, mesh_prefix, world_mesh)
            self._apply_1d_owner_shard(
                policy="direct_all2all",
                flat_mesh=mesh,
                inter_mesh=None,
                intra_mesh=None,
                fsdp_config=fsdp_config,
                frozen_dtype=frozen_dtype,
            )
            return

        if policy == "hierarchical_all2all":
            flat_mesh = self._resolve_flat_mesh(device, mesh_prefix, world_mesh)
            world_size = flat_mesh.size()
            _validate_hierarchical_group(policy, intra_group_size, world_size)
            num_groups = world_size // intra_group_size
            mesh_2d = get_device_mesh(
                device,
                (num_groups, intra_group_size),
                mesh_dim_names=(f"{mesh_prefix}.engram_inter", f"{mesh_prefix}.engram_intra"),
            )
            self._apply_1d_owner_shard(
                policy="hierarchical_all2all",
                flat_mesh=flat_mesh,
                inter_mesh=mesh_2d[f"{mesh_prefix}.engram_inter"],
                intra_mesh=mesh_2d[f"{mesh_prefix}.engram_intra"],
                fsdp_config=fsdp_config,
                frozen_dtype=frozen_dtype,
            )
            return

        if policy == "intra_group_fsdp":
            world_size = dist.get_world_size()
            _validate_hierarchical_group(policy, intra_group_size, world_size)
            num_groups = world_size // intra_group_size
            mesh_2d = get_device_mesh(
                device,
                (num_groups, intra_group_size),
                mesh_dim_names=(f"{mesh_prefix}.engram_fsdp", f"{mesh_prefix}.engram_owner"),
            )
            self._apply_intra_group_fsdp(
                mesh_2d=mesh_2d,
                fsdp_mesh=mesh_2d[f"{mesh_prefix}.engram_fsdp"],
                owner_mesh=mesh_2d[f"{mesh_prefix}.engram_owner"],
                fsdp_config=fsdp_config,
                frozen_dtype=frozen_dtype,
            )
            return

        raise ValueError(f"Unsupported Engram routing_policy: {policy!r}")

    def _resolve_flat_mesh(self, device: str, mesh_prefix: str, world_mesh: DeviceMesh | None) -> DeviceMesh:
        if world_mesh is not None:
            if world_mesh.ndim != 1:
                raise ValueError(f"1D Engram sharding takes a one-dimensional mesh, got {world_mesh.ndim} dimensions")
            return world_mesh
        return get_device_mesh(device, (dist.get_world_size(),), mesh_dim_names=(f"{mesh_prefix}.engram",))

    def _target_shard_dtype_and_grad(
        self,
        local_src: torch.Tensor,
        fsdp_config: FSDPConfig | None,
        frozen_dtype: torch.dtype | None,
        *,
        force_trainable_fp32: bool,
    ) -> tuple[torch.dtype, bool]:
        req_grad = self.weight.requires_grad and (fsdp_config is None or fsdp_config.requires_grad)
        if req_grad:
            if force_trainable_fp32 and local_src.dtype != torch.float32:
                return torch.float32, True
            return local_src.dtype, True
        resolved_frozen = (
            frozen_dtype
            if frozen_dtype is not None
            else (fsdp_config.param_dtype if fsdp_config is not None else None)
        )
        return (resolved_frozen if resolved_frozen is not None else local_src.dtype), False

    def _apply_1d_owner_shard(
        self,
        *,
        policy: Literal["direct_all2all", "hierarchical_all2all"],
        flat_mesh: DeviceMesh,
        inter_mesh: DeviceMesh | None,
        intra_mesh: DeviceMesh | None,
        fsdp_config: FSDPConfig | None,
        frozen_dtype: torch.dtype | None,
    ) -> None:
        if self.split_by_rows:
            same_mesh = torch.equal(flat_mesh.mesh, cast(DTensor, self.weight).device_mesh.mesh)
            same_intra = policy != "hierarchical_all2all" or (
                self._intra_mesh is not None
                and intra_mesh is not None
                and torch.equal(self._intra_mesh.mesh, intra_mesh.mesh)
            )
            if self.routing_policy == policy and same_mesh and same_intra:
                return
            raise RuntimeError(f"This Engram table is already sharded under policy={self.routing_policy!r}.")

        world_size = flat_mesh.size()
        start, end = shard_row_range(flat_mesh.get_local_rank(), self.num_embeddings, world_size)
        local_src = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        target_dtype, req_grad = self._target_shard_dtype_and_grad(
            local_src,
            fsdp_config,
            frozen_dtype,
            force_trainable_fp32=bool(fsdp_config is not None and fsdp_config.requires_grad),
        )
        sliced = local_src[start:end].detach()
        if sliced.dtype != target_dtype:
            sliced = sliced.to(target_dtype)
        # 独立拷贝本卡所属行，彻底释放未持有行的存储。
        local_shard = sliced.clone()
        self.register_parameter(
            "weight",
            nn.Parameter(
                DTensor.from_local(
                    local_shard,
                    device_mesh=flat_mesh,
                    placements=(Shard(0),),
                    run_check=False,
                    shape=torch.Size((self.num_embeddings, self.embedding_dim)),
                    stride=(self.embedding_dim, 1),
                ),
                requires_grad=req_grad,
            ),
        )
        self._world_mesh = flat_mesh
        self._inter_mesh = inter_mesh
        self._intra_mesh = intra_mesh
        self._fsdp_mesh = None
        self._owner_mesh = None
        self.storage_rows = self.num_embeddings
        self.rows_per_rank = -(-self.num_embeddings // world_size)
        self.rows_per_owner = self.rows_per_rank
        self.routing_policy = policy
        self.split_by_rows = True

    def _apply_intra_group_fsdp(
        self,
        *,
        mesh_2d: DeviceMesh,
        fsdp_mesh: DeviceMesh,
        owner_mesh: DeviceMesh,
        fsdp_config: FSDPConfig | None,
        frozen_dtype: torch.dtype | None,
    ) -> None:
        if self.split_by_rows:
            if self.routing_policy == "intra_group_fsdp" and torch.equal(
                mesh_2d.mesh, cast(DTensor, self.weight).device_mesh.mesh
            ):
                return
            raise RuntimeError(f"This Engram table is already sharded under policy={self.routing_policy!r}.")

        world_size = mesh_2d.size()
        intra_group_size = owner_mesh.size()
        storage_rows = -(-self.num_embeddings // world_size) * world_size
        rows_per_owner = storage_rows // intra_group_size
        owner_rank = owner_mesh.get_local_rank()
        owner_start = owner_rank * rows_per_owner
        owner_end = owner_start + rows_per_owner

        local_src = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        # FSDPSharder.shard 会在 before_fsdp_shard 后把可训练参数转 fp32（跳过 FP32 与 ignored_params）；
        # 必须在 fully_shard(table) 之前把可训练权重先置为 float32，防止后续 setattr 摧毁 FSDP2 句柄。
        target_dtype, req_grad = self._target_shard_dtype_and_grad(
            local_src,
            fsdp_config,
            frozen_dtype,
            force_trainable_fp32=bool(fsdp_config is not None and fsdp_config.requires_grad),
        )
        if local_src.is_meta:
            owner_local = torch.empty((rows_per_owner, self.embedding_dim), device="meta", dtype=target_dtype)
        else:
            owner_local = torch.zeros(
                (rows_per_owner, self.embedding_dim), device=local_src.device, dtype=target_dtype
            )
            valid_end = min(owner_end, self.num_embeddings)
            if valid_end > owner_start:
                owner_local[: valid_end - owner_start].copy_(
                    local_src[owner_start:valid_end].detach().to(target_dtype)
                )

        self.register_parameter(
            "weight",
            nn.Parameter(
                DTensor.from_local(
                    owner_local,
                    device_mesh=owner_mesh,
                    placements=(Shard(0),),
                    run_check=False,
                    shape=torch.Size((storage_rows, self.embedding_dim)),
                    stride=(self.embedding_dim, 1),
                ),
                requires_grad=req_grad,
            ),
        )
        mp_policy = (
            MixedPrecisionPolicy(param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype)
            if fsdp_config is not None
            else MixedPrecisionPolicy()
        )
        fully_shard(self, mesh=fsdp_mesh, reshard_after_forward=not req_grad, mp_policy=mp_policy)
        if not req_grad:
            # 冻结表反向无需 unshard，关闭 unshard_in_backward 防止外层 FSDP backward prefetch 发射无人等待的 all_gather。
            cast(FSDPModule, self).set_unshard_in_backward(False)

        self._world_mesh = mesh_2d
        self._fsdp_mesh = fsdp_mesh
        self._owner_mesh = owner_mesh
        self._inter_mesh = None
        self._intra_mesh = None
        self.storage_rows = storage_rows
        self.rows_per_owner = rows_per_owner
        self.rows_per_rank = storage_rows // world_size
        self.routing_policy = "intra_group_fsdp"
        self.split_by_rows = True

    def launch_lookup(
        self,
        rows: torch.Tensor,
        *,
        layer_idx: int,
        dtype: torch.dtype | None = None,
        stream_manager: _TableStreamManager | None = None,
        rows_ready_event: torch.cuda.Event | None = None,
    ) -> LookupPrefetchHandle:
        """Launch a table lookup (asynchronously on the shared Engram stream
        for CUDA sparse tables)."""
        use_async_stream = (
            stream_manager is not None
            and self.routing_policy in ("direct_all2all", "hierarchical_all2all")
            and rows.is_cuda
        )
        engram_stream = stream_manager.get_stream(rows.device) if use_async_stream and stream_manager else None
        if engram_stream is not None and stream_manager is not None:
            if rows_ready_event is not None:
                # 仅等待 engram_hash_ids 就绪事件，避免 wait_stream(compute_stream) 迫使主机线程排空全部前置层。
                engram_stream.wait_event(rows_ready_event)
            else:
                compute_stream = torch.cuda.current_stream(rows.device)
                engram_stream.wait_stream(compute_stream)
            rows.record_stream(engram_stream)
            self._active_stream_manager = stream_manager
            try:
                with torch.cuda.stream(engram_stream):
                    embeddings = self(rows, dtype=dtype)
                    ready_event = torch.cuda.Event()
                    ready_event.record(engram_stream)
            finally:
                self._active_stream_manager = None
            return LookupPrefetchHandle(target_layer_idx=layer_idx, embeddings=embeddings, ready_event=ready_event)

        embeddings = self(rows, dtype=dtype)
        return LookupPrefetchHandle(target_layer_idx=layer_idx, embeddings=embeddings, ready_event=None)

    def forward(self, rows: torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Look up logical table rows ``rows`` and return ``[...,
        embedding_dim]`` in ``dtype``."""
        self._lookup_count += 1
        weight = self.weight
        out_dtype = dtype or weight.dtype

        if self.routing_policy == "intra_group_fsdp":
            assert self._owner_mesh is not None
            self._lookup_comm_count += 1
            local_weight = weight.to_local() if isinstance(weight, DTensor) else weight
            return _IntraGroupFSDPLookupFn.apply(
                local_weight,
                rows,
                self.rows_per_owner,
                out_dtype,
                self._owner_mesh.get_group(),
                self.coalesce_requests,
                self.grad_accum_dtype,
            )

        if isinstance(weight, DTensor) and any(is_sharded_placement(p) for p in weight.placements):
            if not self.split_by_rows and weight.device_mesh.size() > 1:
                raise RuntimeError(
                    "The rows of this Engram table are split over the ranks, but not by `apply_routing_policy`: "
                    "`routing_policy` is 'replicated' in the Engram configuration, and outer FSDP split the table, "
                    "which the lookup cannot serve. Use `routing_policy='auto'` or a sharded routing policy otherwise."
                )
            self._lookup_comm_count += 1
            stream_manager = self._active_stream_manager
            async_param = (
                weight
                if (stream_manager is not None and weight.requires_grad and torch.is_grad_enabled() and rows.is_cuda)
                else None
            )
            if async_param is not None:
                # 异步梯度路径由 backward 直接累加到 async_param.grad 并返回 None：
                # 在 no_grad 下取本地分片视图并仅挂叶子 requires_grad，绕过 DTensor._ToTorchTensor
                # （其默认 materialize_grads=True），防止反向返回 None 时物化整表全零张量并跨流 AccumulateGrad。
                with torch.no_grad():
                    local_weight = weight.to_local()
                local_weight = local_weight.detach().requires_grad_(True)
            else:
                local_weight = weight.to_local()
            if self.routing_policy == "hierarchical_all2all":
                assert self._world_mesh is not None and self._intra_mesh is not None and self._inter_mesh is not None
                return _HierarchicalAll2AllLookupFn.apply(
                    local_weight,
                    rows,
                    self.rows_per_rank,
                    out_dtype,
                    self._intra_mesh.get_group(),
                    self._inter_mesh.get_group(),
                    self._world_mesh.get_local_rank(),
                    self._world_mesh.size(),
                    self.coalesce_requests,
                    self.grad_accum_dtype,
                    async_param,
                    stream_manager,
                    self._inter_node_lookup_elems,
                )
            group = self._world_mesh.get_group() if self._world_mesh is not None else weight.device_mesh.get_group()
            return _DirectAll2AllLookupFn.apply(
                local_weight,
                rows,
                self.rows_per_rank,
                out_dtype,
                group,
                self.coalesce_requests,
                self.grad_accum_dtype,
                async_param,
                stream_manager,
            )

        return F.embedding(rows, materialize_full(weight, name="engram.embed")).to(dtype=out_dtype)


__all__ = [
    "ConcreteRoutingPolicy",
    "EngramTable",
    "LookupPrefetchHandle",
    "TableRoutingPolicy",
    "_ROWS_PER_BLOCK",
    "_TableStreamManager",
    "shard_row_range",
]
