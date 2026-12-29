# Copyright (c) OpenMMLab. All rights reserved.
"""Bring the sequence-parallel stretches of the DeepSeek-V4.1 aligned row
together."""

import torch

from xtuner.v1.ops_core.comm import gather_for_sequence_parallel

from .sequence import ShardAlignedRow


def all_gather_stretch(stretch: torch.Tensor, shard: ShardAlignedRow) -> torch.Tensor:
    """All-gather the ranks' stretches of a tensor into the whole aligned row.

    Args:
        stretch (torch.Tensor): This rank's part of the row, of length ``shard.length`` along axis 1.
        shard (ShardAlignedRow): The rank's stretch of the aligned row.

    Returns:
        torch.Tensor: The whole row along axis 1, ``shard.maps.length`` long, with the gradient of the
        ranks' contributions to the tokens of this rank's stretch flowing back into ``stretch``.
    """
    # Every rank sends the same number of tokens, and gets back the gradient of as many.
    padding = shard.capacity - stretch.shape[1]
    padded = torch.nn.functional.pad(stretch, [0, 0] * (stretch.ndim - 2) + [0, padding]).contiguous()
    return gather_for_sequence_parallel(padded, dim=1, sp_mesh=shard.sp_mesh)[:, shard.row_index]
