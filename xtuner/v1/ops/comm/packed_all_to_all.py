"""Packed Ulysses exchanges in batch/sequence/channel layout."""

from typing import Any, cast

import torch
from torch.distributed.device_mesh import DeviceMesh


def ulysses_packed_heads_to_sequence(inputs: tuple[torch.Tensor, ...], mesh: DeviceMesh) -> torch.Tensor:
    """Exchange several channel shards with one collective.

    Pack each destination's slice of every input together, preserving source
    rank order along the output sequence. A single output serves GDN's combined
    convolution input without separate Q/K/V unpack-and-concatenate copies.

    Args:
        inputs (tuple[torch.Tensor, ...]): Same-dtype tensors shaped (batch, sequence, channels...).
            Each flattened channel dimension must be divisible by the mesh size.
        mesh (DeviceMesh): One-dimensional sequence-parallel mesh.

    Returns:
        torch.Tensor: Contiguous (batch, sequence * mesh.size(), sum(channels) // mesh.size()) tensor.
    """
    return ulysses_finish_packed_heads_to_sequence(ulysses_start_packed_heads_to_sequence(inputs, mesh))


def ulysses_start_packed_heads_to_sequence(inputs: tuple[torch.Tensor, ...], mesh: DeviceMesh) -> torch.Tensor:
    """Launch a packed exchange without waiting on the compute stream.

    Args:
        inputs (tuple[torch.Tensor, ...]): Same-dtype (batch, sequence, channels...) tensors.
        mesh (DeviceMesh): One-dimensional sequence-parallel mesh.

    Returns:
        torch.Tensor: Pending (world_size, batch, local_sequence, packed_channels) buffer.
            Pass it to ``ulysses_finish_packed_heads_to_sequence`` before reading its values.
    """
    if not inputs:
        raise ValueError("Packed all-to-all requires at least one input")
    world_size = mesh.size()
    batch, sequence = inputs[0].shape[:2]
    shards = []
    for value in inputs:
        if value.ndim < 3 or value.shape[:2] != (batch, sequence):
            raise ValueError("Packed inputs must share batch and sequence dimensions and have channel dimensions")
        if value.dtype != inputs[0].dtype or value.device != inputs[0].device:
            raise ValueError("Packed inputs must share dtype and device")
        channels = value.numel() // (batch * sequence)
        if channels % world_size:
            raise ValueError("Each input's channels must be divisible by the mesh size")
        shards.append(value.reshape(batch, sequence, world_size, channels // world_size).movedim(2, 0))
    packed = torch.cat(shards, dim=-1).contiguous()
    if world_size > 1:
        packed = _AsyncAllToAll.apply(packed, mesh.get_group().group_name, world_size)
    return packed


def ulysses_finish_packed_heads_to_sequence(pending: torch.Tensor) -> torch.Tensor:
    """Wait for a packed exchange and expose its sequence-major layout.

    Args:
        pending (torch.Tensor): Buffer returned by ``ulysses_start_packed_heads_to_sequence``.

    Returns:
        torch.Tensor: Contiguous (batch, global_sequence, packed_channels) tensor.
    """
    world_size, batch, sequence, channels = pending.shape
    output: torch.Tensor = _WaitAllToAll.apply(pending)
    return output.permute(1, 0, 2, 3).reshape(batch, world_size * sequence, channels).contiguous()


class _AsyncAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, input: torch.Tensor, group_name: str, world_size: int) -> torch.Tensor:
        ctx.group_name = group_name
        ctx.world_size = world_size
        # The high-level functional wrapper inserts wait_tensor immediately
        # while tracing. Keep launch and wait separate so independent GEMMs can
        # execute between them in both eager and compiled training.
        return cast(
            torch.Tensor,
            torch.ops._c10d_functional.all_to_all_single(input, [1] * world_size, [1] * world_size, group_name),
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None, None]:
        gradient = torch.ops._c10d_functional.all_to_all_single(
            grad_output.contiguous(), [1] * ctx.world_size, [1] * ctx.world_size, ctx.group_name
        )
        return cast(torch.Tensor, torch.ops._c10d_functional.wait_tensor(gradient)), None, None


class _WaitAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, input: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, torch.ops._c10d_functional.wait_tensor(input))

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output
