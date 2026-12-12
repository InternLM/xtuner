# Copyright (c) OpenMMLab. All rights reserved.
"""Grid helper shared by the DeepSeek-V4.1 vision tower and its aligner."""

import torch


def check_image_grid(num_patches: int, grid_thw: torch.Tensor) -> list[tuple[int, int]]:
    """The patch grid of every image of a pack, checked against the patches.

    Args:
        num_patches (int): Patches the grids have to account for.
        grid_thw (torch.Tensor): ``[images, 3]`` rows: frames, patch rows and patch columns. The data
            pipeline writes one frame per image.

    Returns:
        list[tuple[int, int]]: Patch rows and patch columns of each image, in the order of the
        patches.
    """
    if grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
        raise ValueError(f"DeepSeek-V4.1 image grids come as [images, 3] rows, got {tuple(grid_thw.shape)}")
    rows = grid_thw.detach().cpu().tolist()
    grids = [(int(height), int(width)) for _, height, width in rows]
    if not grids:
        raise ValueError("A DeepSeek-V4.1 pack with images needs the grid of at least one image")
    if any(frames != 1 for frames, _, _ in rows):
        raise ValueError("Every image of a DeepSeek-V4.1 pack is one frame")
    if any(height <= 0 or width <= 0 for height, width in grids):
        raise ValueError(f"Image grids need positive patch rows and columns, got {grids}")
    if sum(height * width for height, width in grids) != num_patches:
        raise ValueError(f"Image grids must account for every pixel patch: {num_patches} patches, grids {grids}")
    return grids
