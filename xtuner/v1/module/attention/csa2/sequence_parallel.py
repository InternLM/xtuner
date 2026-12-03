# Copyright (c) OpenMMLab. All rights reserved.
"""Bring the sequence-parallel stretches of the DeepSeek-V4.1 aligned row
together."""

import torch
import torch.distributed as dist

from .sequence import ShardAlignedRow


class _GatherStretches(torch.autograd.Function):
    """All-gather the ranks' stretches of one row, padded to the same length.

    The backward is the transpose: the gradient of the concatenated stretches is cut back into
    shards and reduce-scattered, so a rank receives the sum of what every rank's work contributed
    to the tokens of its own stretch. The padding of a shard is left out again.
    """

    @staticmethod
    def forward(ctx, local: torch.Tensor, capacity: int, group: dist.ProcessGroup, dim: int) -> torch.Tensor:
        padding = capacity - local.shape[dim]
        padded = torch.nn.functional.pad(local, [0, 0] * (local.ndim - dim - 1) + [0, padding])
        stretches = [torch.empty_like(padded) for _ in range(dist.get_world_size(group))]
        dist.all_gather(stretches, padded.contiguous(), group=group)
        ctx.capacity = capacity
        ctx.group = group
        ctx.dim = dim
        ctx.length = local.shape[dim]
        return torch.cat(stretches, dim=dim)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        # ``reduce_scatter_tensor`` scatters along the first axis: the row is moved there, so that
        # the shards of a rank's stretch are the ones it gets back, summed over the ranks.
        row = gradient.movedim(ctx.dim, 0)
        reduced = torch.empty([ctx.capacity, *row.shape[1:]], dtype=row.dtype, device=row.device)
        dist.reduce_scatter_tensor(reduced, row.contiguous(), group=ctx.group)
        local = reduced.movedim(0, ctx.dim).narrow(ctx.dim, 0, ctx.length)
        return local.contiguous(), None, None, None


def gather_stretch(stretch: torch.Tensor, shard: ShardAlignedRow, dim: int = 1) -> torch.Tensor:
    """Gather the ranks' stretches of a tensor into the whole aligned row.

    Args:
        stretch (torch.Tensor): This rank's part of the row, of length ``shard.length`` along ``dim``.
        shard (ShardAlignedRow): The rank's stretch of the aligned row.
        dim (int): The axis of the row.

    Returns:
        torch.Tensor: The whole row along ``dim``, ``shard.maps.length`` long, with the gradient of
        the ranks' contributions to the tokens of this rank's stretch flowing back into ``stretch``.
    """
    gathered = _GatherStretches.apply(stretch, shard.capacity, shard.sp_mesh.get_group(), dim)
    return gathered.index_select(dim, shard.row_index)
