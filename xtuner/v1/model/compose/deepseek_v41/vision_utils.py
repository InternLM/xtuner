# Copyright (c) OpenMMLab. All rights reserved.
"""Grid helpers shared by the DeepSeek-V4.1 vision tower, its aligner and the
vision-language model: the patch grids of a pack are checked against its
patches, and cut into one run of images per rank when the ranks share them."""

from collections.abc import Sequence

import torch

from xtuner.v1.data_proto.messages.deepseek_v41_chat import llm_grid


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


def image_shards(grids: Sequence[tuple[int, int]], num_shards: int) -> list[tuple[int, int]]:
    """Cut the images of a pack into ``num_shards`` runs of neighbouring
    images, so that the run with the most patches has as few as a cut into
    neighbouring runs can leave it.

    An image stays whole in one run, and the runs keep the order of the images, so that the features
    of the runs, one after the other, are the features of the pack. While the images last every run
    takes one, and a pack with fewer images than runs leaves the last ones empty.

    Args:
        grids (Sequence[tuple[int, int]]): Patch rows and patch columns of every image, in the order
            of the patches.
        num_shards (int): The runs to cut the images into; at least one.

    Returns:
        list[tuple[int, int]]: The first image of every run and the image after its last.
    """
    if num_shards < 1:
        raise ValueError(f"The images of a pack are cut into at least one run, got {num_shards}")
    count = len(grids)
    patches = [height * width for height, width in grids]
    # Every run takes an image while they last; the runs beyond the images stay empty.
    runs = min(count, num_shards)

    def runs_under(capacity: int) -> int:
        # The runs the images need when no run holds more patches than the capacity: a run ends where
        # the next image would go over it.
        needed, load = 1, 0
        for size in patches:
            if load + size > capacity:
                needed, load = needed + 1, size
            else:
                load += size
        return needed

    # The least capacity the images fit into the runs under: no other cut leaves the largest run with
    # fewer patches. It lies between the largest image and the whole pack.
    low, high = max(patches, default=0), sum(patches)
    while low < high:
        capacity = (low + high) // 2
        if runs_under(capacity) > runs:
            low = capacity + 1
        else:
            high = capacity
    # Every run takes what it holds under that capacity, and leaves an image to every run after it.
    bounds = [0]
    load = 0
    for image, size in enumerate(patches):
        # The image does not fit the run, or taking it would leave fewer images than there are runs
        # after it: the run ends before the image, unless it is empty or the last one.
        if image > bounds[-1] and len(bounds) < runs and (load + size > low or count - image <= runs - len(bounds)):
            bounds.append(image)
            load = 0
        load += size
    bounds.append(count)
    bounds += [count] * (num_shards + 1 - len(bounds))
    return list(zip(bounds, bounds[1:], strict=False))


def host_grid(grids: Sequence[tuple[int, int]]) -> torch.Tensor:
    """The patch grids of a pack as the data pipeline writes them, on the host.

    The tower and the aligner read the grid of every call. A grid on the host
    costs no wait for the device, where the grid of a row may lie.

    Args:
        grids (Sequence[tuple[int, int]]): Patch rows and patch columns of every image, in the order
            of the patches.

    Returns:
        torch.Tensor: ``[images, 3]`` rows: frames, patch rows and patch columns, one frame per image.
    """
    return torch.tensor([(1, height, width) for height, width in grids], dtype=torch.long)


def merged_tokens(grids: Sequence[tuple[int, int]], ratio: int) -> list[int]:
    """The tokens the aligner makes of every image of a pack: the cells of
    the token grid the data pipeline lays the image span out on
    (``llm_grid``), without the markers of the span.

    Args:
        grids (Sequence[tuple[int, int]]): Patch rows and patch columns of every image, in the order
            of the patches.
        ratio (int): Edge of the patch square the aligner merges into one token.

    Returns:
        list[int]: Tokens of every image, in the order of the images.
    """
    return [rows * columns for rows, columns in (llm_grid(height, width, ratio) for height, width in grids)]
