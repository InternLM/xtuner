from collections.abc import Sequence
from typing import TypeGuard

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard
from torch.distributed.tensor.placement_types import Placement, _StridedShard
from torch.utils._foreach_utils import (
    _device_has_foreach_support,
    _has_foreach_support,
)


SAFE_FOREACH_NUMEL: int = 1 << 30


def needs_chunked_foreach(
    tensors: Sequence[torch.Tensor],
    *,
    limit: int | None = None,
) -> bool:
    """Return whether local shards exceed the safe foreach element threshold.

    PyTorch CUDA foreach kernels use 32-bit element indexing, so any single local shard
    or combined batch exceeding ``limit`` must fall back to chunked execution.
    """
    effective_limit = SAFE_FOREACH_NUMEL if limit is None else limit
    if effective_limit <= 0:
        raise ValueError(f"limit must be positive, got {effective_limit}")
    total_numel = 0
    for tensor in tensors:
        local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
        numel = local.numel()
        if numel > effective_limit:
            return True
        total_numel += numel
        if total_numel > effective_limit:
            return True
    return False


def _chunked_l2_norm_sq(tensor: torch.Tensor, dtype: torch.dtype, limit: int) -> torch.Tensor:
    if tensor.numel() <= limit or tensor.ndim == 0:
        return torch.linalg.vector_norm(tensor, ord=2.0, dtype=dtype).square()
    dim = max(range(tensor.ndim), key=tensor.size)
    dim_size = tensor.size(dim)
    if dim_size <= 1:
        return torch.linalg.vector_norm(tensor, ord=2.0, dtype=dtype).square()
    half = (dim_size + 1) // 2
    acc = torch.zeros((), device=tensor.device, dtype=dtype)
    for chunk in tensor.split(half, dim=dim):
        acc = acc + _chunked_l2_norm_sq(chunk, dtype, limit)
    return acc


def chunked_l2_norm(
    tensor: torch.Tensor,
    dtype: torch.dtype = torch.float32,
    *,
    limit: int | None = None,
) -> torch.Tensor:
    """Compute a local tensor's L2 norm in chunks bounded by ``limit``
    elements."""
    effective_limit = SAFE_FOREACH_NUMEL if limit is None else limit
    if effective_limit <= 0:
        raise ValueError(f"limit must be positive, got {effective_limit}")
    local = tensor.to_local() if isinstance(tensor, DTensor) else tensor
    numel = local.numel()
    if numel == 0:
        return torch.zeros((), device=local.device, dtype=dtype)
    if numel <= effective_limit:
        return torch.linalg.vector_norm(local, ord=2.0, dtype=dtype)
    if local.is_contiguous():
        flat = local.view(-1)
        acc = torch.zeros((), device=local.device, dtype=dtype)
        for start in range(0, numel, effective_limit):
            chunk = flat.narrow(0, start, min(effective_limit, numel - start))
            acc = acc + torch.linalg.vector_norm(chunk, ord=2.0, dtype=dtype).square()
        return acc.sqrt()
    return _chunked_l2_norm_sq(local, dtype, effective_limit).sqrt()


def _scale_tensor_chunks_(tensor: torch.Tensor, scale: torch.Tensor | float, *, limit: int) -> None:
    if tensor.numel() <= limit or tensor.ndim == 0:
        tensor.mul_(scale)
        return
    dim = max(range(tensor.ndim), key=tensor.size)
    dim_size = tensor.size(dim)
    if dim_size <= 1:
        tensor.mul_(scale)
        return
    half = (dim_size + 1) // 2
    for chunk in tensor.split(half, dim=dim):
        _scale_tensor_chunks_(chunk, scale, limit=limit)


def scale_local_tensors_(
    tensors: Sequence[torch.Tensor],
    scale: torch.Tensor | float,
    *,
    limit: int | None = None,
) -> None:
    """Scale tensors (unwrapping ``DTensor`` locals) in-place with chunked
    fallback above ``limit``."""
    if not tensors:
        return
    effective_limit = SAFE_FOREACH_NUMEL if limit is None else limit
    if effective_limit <= 0:
        raise ValueError(f"limit must be positive, got {effective_limit}")
    local_tensors = [t.to_local() if isinstance(t, DTensor) else t for t in tensors]
    local_scale = scale.to_local() if isinstance(scale, DTensor) else scale
    device = local_tensors[0].device
    if (
        all(t.device == device for t in local_tensors)
        and _device_has_foreach_support(device)
        and not needs_chunked_foreach(local_tensors, limit=effective_limit)
    ):
        torch._foreach_mul_(local_tensors, local_scale)
        return
    for tensor in local_tensors:
        _scale_tensor_chunks_(tensor, local_scale, limit=effective_limit)


def is_sharded_placement(placement: Placement) -> TypeGuard[Shard | _StridedShard]:
    """Check whether a placement splits a tensor dimension across ranks.

    ``_StridedShard`` subclasses ``Shard`` in older PyTorch releases but not in newer ones, so both
    types are named explicitly instead of relying on the class hierarchy.

    Args:
        placement (Placement): Placement to classify.

    Returns:
        TypeGuard[Shard | _StridedShard]: Whether the placement owns a disjoint slice.
    """
    return isinstance(placement, (Shard, _StridedShard))


def materialize_full(param: torch.Tensor, *, name: str = "") -> torch.Tensor:
    """Unwrap a parameter into a plain, whole :class:`torch.Tensor` for a
    kernel that does not understand :class:`DTensor` (Triton, FLA, an absorbed-
    MLA einsum, a compiled region).

    Accepts only parameters that are already whole -- a plain tensor, or a ``Replicate``
    :class:`DTensor` such as FSDP2 hands back after unsharding a module whose parameters were
    replicated on the expert-parallel mesh. A sharded placement raises instead of returning
    the local slice: every call site reshapes by head or channel immediately afterwards, so a
    slice would be silently mis-grouped rather than caught as a shape error.

    Note this is *not* a gradient-synchronization point. Unwrapping ends DTensor's autograd
    contract: ``to_local`` labels the (per-rank different) gradient with the parameter's own
    placement and communicates nothing, and ``full_tensor()`` without ``grad_placements``
    behaves the same way. Replicated gradients are all-reduced separately by
    ``MoE.scale_and_reduce_grad``.

    Args:
        param (torch.Tensor): Parameter to unwrap, possibly a :class:`DTensor`.
        name (str): Parameter name, used only to make the error message locatable.

    Returns:
        torch.Tensor: The whole tensor, local to this rank.
    """
    if not isinstance(param, DTensor):
        return param
    if any(is_sharded_placement(placement) for placement in param.placements):
        raise RuntimeError(
            f"{name or 'parameter'} is still sharded ({param.placements}) where a whole tensor is "
            "required; the local shard would be silently mis-grouped by the reshape that follows."
        )
    return param.to_local()


def group_tensors_by_device_mesh_and_placements(
    tensors: list[DTensor],
) -> dict[tuple[DeviceMesh, tuple[Placement, ...]], list[DTensor]]:
    """Group DTensors by their device_mesh and placements.

    Args:
        tensors (list[DTensor]): List of DTensors to group.

    Returns:
        dict[tuple[DeviceMesh, tuple[Placement, ...]], list[DTensor]]:
            A dictionary mapping (device_mesh, placements) to a list of DTensors.
    """
    grouped_tensors: dict[tuple[DeviceMesh, tuple[Placement, ...]], list[DTensor]] = {}
    for tensor in tensors:
        assert isinstance(tensor, DTensor)
        key = (tensor.device_mesh, tensor.placements)
        if key in grouped_tensors:
            grouped_tensors[key].append(tensor)
        else:
            grouped_tensors[key] = [tensor]
    return grouped_tensors


def cal_total_norm(
    tensors: list[DTensor], norm_type: float = 2.0, foreach: bool | None = None, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Compute the total norm of a list of DTensors.

    All tensors must share the same device_mesh and placements. Supports L2 norm with
    distributed all-reduce across sharded mesh dimensions.

    Args:
        tensors (list[DTensor]): List of DTensors to compute the norm of.
        norm_type (float): Type of the norm. Only 2.0 is supported.
        foreach (bool | None): Whether to use the foreach API. None for auto-detection.
        dtype (torch.dtype): Dtype for norm computation.

    Returns:
        torch.Tensor: The total norm as a scalar tensor.
    """
    norm_type = float(norm_type)
    if len(tensors) == 0:
        return torch.tensor(0.0)

    device_mesh: DeviceMesh = tensors[
        0
    ].device_mesh  # For eg: DeviceMesh('cuda', [0, 1], mesh_dim_names=('default.fsdp',))
    placements = tensors[0].placements  # For eg: (Shard(dim=0),)
    device = tensors[0].device  # For eg: device(type='cuda', index=0)
    local_tensors = [g.to_local() for g in tensors]
    if needs_chunked_foreach(local_tensors):
        if norm_type != 2.0:
            raise NotImplementedError
        local_norm_squared = torch.zeros((), device=device, dtype=dtype)
        for local in local_tensors:
            local_norm_squared = local_norm_squared + chunked_l2_norm(local, dtype=dtype).square()
    else:
        norms: tuple[DTensor, ...]
        if (foreach is None and _has_foreach_support(tensors, device)) or (  # type: ignore
            foreach and _device_has_foreach_support(device)
        ):
            norms = torch._foreach_norm(tensors, norm_type, dtype=dtype)  # type: ignore
            # element of norms is dtensor with placement of _NormPartial
            # For example: norms[0] = DTensor(local_tensor=0.04525977373123169,
            #                                 device_mesh=DeviceMesh('cuda', [0, 1], mesh_dim_names=('default.fsdp',)),
            #                                 placements=(_NormPartial(reduce_op='sum', norm_type=2.0),))
        elif foreach:
            raise RuntimeError(f"foreach=True was passed, but can't use the foreach API on {device.type} tensors")
        else:
            norms = tuple(torch.linalg.vector_norm(g, norm_type, dtype=dtype) for g in tensors)

        local_norm = torch.linalg.vector_norm(torch.stack([norm.to_local() for norm in norms]), norm_type, dtype=dtype)
        if norm_type != 2.0:
            raise NotImplementedError
        local_norm_squared = local_norm**2

    for i, placement in enumerate(placements):
        if is_sharded_placement(placement):
            # Sharded placements own disjoint slices, so their squared norms add up.
            dist.all_reduce(local_norm_squared, group=device_mesh.get_group(i))
        elif isinstance(placement, Replicate):
            pass
        else:
            raise ValueError(f"Unsupported placement type {placement} in clip_grad_norm")
    global_norm = local_norm_squared**0.5
    return global_norm


def is_evenly_distributed(dtensor: DTensor) -> bool:
    """Check if a DTensor is evenly distributed across the device mesh."""
    global_shape = dtensor.shape

    mesh = dtensor.device_mesh
    placements = dtensor.placements

    tensor_dim_to_mesh_dims: dict[int, list[int]] = {}

    for dim_idx, placement in enumerate(placements):
        if is_sharded_placement(placement):
            mesh_dim = placement.dim
            if dim_idx not in tensor_dim_to_mesh_dims:
                tensor_dim_to_mesh_dims[dim_idx] = []
            tensor_dim_to_mesh_dims[dim_idx].append(mesh_dim)

    for tensor_dim, mesh_dims in tensor_dim_to_mesh_dims.items():
        total_devices = 1
        for mesh_dim in mesh_dims:
            total_devices *= mesh.size(mesh_dim)

        if global_shape[tensor_dim] % total_devices != 0:
            return False

    return True
