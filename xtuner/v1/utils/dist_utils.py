# Copyright (c) OpenMMLab. All rights reserved.
"""Utilities for distributed training: local world size, local-rank checks, node process groups, and cached meshes."""

import datetime
import os
from threading import Lock
from typing import cast

from torch import distributed as dist
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from xtuner.v1.utils.device import get_torch_device_module


_LOCK = Lock()
_DEVICE_MESH_LOCK = Lock()
_CPU_WORLD_GROUP_LOCK = Lock()
_LOCAL_PROCESS_GROUP: dist.ProcessGroup | None = None
_DEVICE_MESH_CACHE_WORLD: dist.ProcessGroup | None = None
_DEVICE_MESH_CACHE: dict[tuple[str, tuple[int, ...], tuple[str, ...] | None], DeviceMesh] = {}
_CPU_WORLD_GROUP_WORLD: dist.ProcessGroup | None = None
_CPU_WORLD_GROUP: dist.ProcessGroup | None = None


def get_local_world_size() -> int:
    """Return how many parallel processes are assumed to run on this machine.

    Resolution order when ``torch.distributed`` is initialized: environment
    variable ``LOCAL_WORLD_SIZE``, then ``PROC_PER_NODE``, then the accelerator
    device count from :func:`~xtuner.v1.utils.device.get_torch_device_module`.
    When distributed is not initialized, returns ``1``.

    Returns:
        int: The local (per-node) world size used to map global ranks to nodes.
    """
    if dist.is_initialized():
        env = os.getenv("LOCAL_WORLD_SIZE")
        if env is not None:
            return int(env)
        env = os.getenv("PROC_PER_NODE")
        if env is not None:
            return int(env)
        return int(get_torch_device_module().device_count())
    return 1


def is_local_rank0() -> bool:
    """Return whether this process is local rank 0 within its node.

    When ``torch.distributed`` is initialized, this compares
    ``dist.get_rank()`` to :func:`get_local_world_size` using the same
    contiguous stride mapping as :func:`get_local_process_group`. When
    distributed is not initialized, falls back to the ``LOCAL_RANK`` environment
    variable: ``True`` if unset or equal to ``"0"``, ``False`` otherwise.

    Returns:
        bool: ``True`` if this process is the first rank on its node.
    """
    if not dist.is_initialized():
        return True
    local_rank = os.getenv("LOCAL_RANK")
    if local_rank is not None:
        return int(local_rank) == 0
    return dist.get_rank() % get_local_world_size() == 0


def get_local_process_group() -> dist.ProcessGroup:
    """Return the process group spanning ranks that belong to this node only.

    Global ranks are split into contiguous blocks of length
    :func:`get_local_world_size`; each block is one node's subgroup. The subgroup
    is created once per interpreter and cached so callers (for example multiple
    dataset instances) reuse the same communicator. Prefer this over a global
    barrier when coordinating node-local filesystem paths such as ``/tmp``.

    Returns:
        dist.ProcessGroup: The cached node-local process group for the current rank.
    """
    global _LOCAL_PROCESS_GROUP
    with _LOCK:
        if _LOCAL_PROCESS_GROUP is None:
            if not dist.is_initialized():
                raise RuntimeError("torch.distributed is not initialized.")
            world_size = dist.get_world_size()
            local_ws = get_local_world_size()
            num_nodes = (world_size + local_ws - 1) // local_ws
            timeout = datetime.timedelta(seconds=1800)
            if "gloo" in (backend := dist.get_backend()):
                group_kwargs: dict = {"backend": backend, "timeout": timeout}
            else:
                group_kwargs = {"timeout": timeout}
            node_id = dist.get_rank() // local_ws
            local_group: dist.ProcessGroup | None = None
            for i in range(num_nodes):
                start = i * local_ws
                end = min(start + local_ws, world_size)
                ranks = list(range(start, end))
                g = dist.new_group(ranks=ranks, **group_kwargs)
                if i == node_id:
                    local_group = g
            _LOCAL_PROCESS_GROUP = local_group
    return cast(dist.ProcessGroup, _LOCAL_PROCESS_GROUP)


def get_device_mesh(
    device_type: str,
    mesh_shape: tuple[int, ...],
    *,
    mesh_dim_names: tuple[str, ...] | None = None,
) -> DeviceMesh:
    """Return a cached ``DeviceMesh`` for the requested process topology.

    PyTorch ``init_device_mesh`` allocates new process groups on every call for
    multi-dimensional meshes, and destroying them later leaves stale entries in
    PyTorch's ``DTensor`` sharding-propagator cache. Caching per topology reuses
    the same communicators across repeated model builds without leaks or crashes.

    The cache lives for the lifetime of the current ``dist.group.WORLD`` and is
    cleared automatically if distributed is re-initialized. Returned meshes and
    their underlying process groups are owned by this cache and must not be
    destroyed by callers.

    Args:
        device_type (str): Device type used to build the mesh, e.g. ``"cuda"`` or ``"cpu"``.
        mesh_shape (tuple[int, ...]): Mesh shape for each parallelism dimension.
        mesh_dim_names (tuple[str, ...] | None): Optional names for each mesh dimension.

    Returns:
        DeviceMesh: Cached device mesh shared by callers requesting the same topology.
    """
    global _DEVICE_MESH_CACHE_WORLD
    normalized_device_type = str(device_type)
    normalized_shape = tuple(mesh_shape)
    normalized_names = tuple(mesh_dim_names) if mesh_dim_names is not None else None
    with _DEVICE_MESH_LOCK:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed is not initialized.")
        world = dist.group.WORLD
        # 当分布式默认通信组重建（如单测重新 init_process_group）时自动失效旧缓存。
        if world is not _DEVICE_MESH_CACHE_WORLD:
            _DEVICE_MESH_CACHE.clear()
            _DEVICE_MESH_CACHE_WORLD = world
        key = (normalized_device_type, normalized_shape, normalized_names)
        mesh = _DEVICE_MESH_CACHE.get(key)
        if mesh is None:
            mesh = init_device_mesh(normalized_device_type, normalized_shape, mesh_dim_names=normalized_names)
            _DEVICE_MESH_CACHE[key] = mesh
        return mesh


def get_cpu_world_group() -> dist.ProcessGroup:
    """Return a cached world-spanning process group supporting CPU (Gloo)
    collectives.

    When ``dist.group.WORLD`` already registers a CPU backend (e.g.
    ``backend="cpu:gloo,cuda:nccl"`` or ``backend="gloo"``), ``WORLD`` is reused
    directly so CPU collectives dispatch to its existing Gloo backend without
    creating a second mesh or touching GPU NCCL communicators. When ``WORLD`` has
    no CPU backend (e.g. pure ``"nccl"``), a dedicated world Gloo group is lazily
    created once per ``WORLD`` lifetime and cached.

    The cache resets automatically when ``dist.group.WORLD`` is re-initialized.
    Returned process groups are owned by this cache and must not be destroyed by
    callers.

    Returns:
        dist.ProcessGroup: World process group usable for CPU tensor collectives.
    """
    global _CPU_WORLD_GROUP_WORLD, _CPU_WORLD_GROUP
    with _CPU_WORLD_GROUP_LOCK:
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError("torch.distributed is not initialized.")
        world = dist.group.WORLD
        assert world is not None
        # 当分布式默认通信组重建（如单测重新 init_process_group）时自动失效旧缓存。
        if world is not _CPU_WORLD_GROUP_WORLD:
            _CPU_WORLD_GROUP = None
            _CPU_WORLD_GROUP_WORLD = world
        if _CPU_WORLD_GROUP is None:
            backend_map = dist.BackendConfig(cast("dist.Backend", dist.get_backend_config(world))).device_backend_map
            if "cpu" in backend_map:
                _CPU_WORLD_GROUP = world
            else:
                _CPU_WORLD_GROUP = dist.new_group(backend="gloo", timeout=datetime.timedelta(seconds=1800))
        return _CPU_WORLD_GROUP
