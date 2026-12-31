# Copyright (c) OpenMMLab. All rights reserved.
"""Grid helpers shared by the DeepSeek-V4.1 vision tower, its aligner and the
vision-language model, and image encoding over sequence parallelism.

Patch grids are checked against the patches on the host. Encoding over sequence parallelism
delegates whole-image partitioning, empty-rank dummy forward and variable-length gather-unpad to
:class:`~xtuner.v1.model.core.compose.ImageFrameSharder`, so the vision-language model only
merges ``AlignedImages`` into its token embeddings.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.model.core.compose import ImageFrameSharder


if TYPE_CHECKING:
    from .aligner import AlignedImages, DeepseekV41Aligner
    from .vision import DeepseekV41VisionModel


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
    # CPU 网格直接读取（0 次 D2H 同步），同时兼容单测直接传入 CUDA grid。
    grid_cpu = grid_thw if grid_thw.device.type == "cpu" else grid_thw.detach().cpu()
    rows = grid_cpu.tolist()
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
    return torch.tensor([(1, height, width) for height, width in grids], dtype=torch.long).reshape(-1, 3)


def merged_tokens(grids: Sequence[tuple[int, int]], ratio: int) -> list[int]:
    """The tokens the aligner makes of every image of a pack: the cells of the
    token grid the data pipeline lays the image span out on (``llm_grid``),
    without the markers of the span.

    Args:
        grids (Sequence[tuple[int, int]]): Patch rows and patch columns of every image, in the order
            of the patches.
        ratio (int): Edge of the patch square the aligner merges into one token.

    Returns:
        list[int]: Tokens of every image, in the order of the images.
    """
    return [(-(-height // ratio)) * (-(-width // ratio)) for height, width in grids]


def empty_image_patch(vision_tower: "DeepseekV41VisionModel") -> tuple[torch.Tensor, torch.Tensor]:
    """One zero patch and its ``[[1, 1, 1]]`` host grid for FSDP-symmetric
    dummy forwards.

    Args:
        vision_tower (DeepseekV41VisionModel): Tower whose device and dtype the patch follows.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: The patch ``[1, 3, patch_size, patch_size]`` and host grid
        ``[1, 3]``.
    """
    weight = vision_tower.patch_embed.proj.weight
    size = vision_tower.config.patch_size
    return (
        torch.zeros(1, 3, size, size, device=weight.device, dtype=weight.dtype),
        torch.ones(1, 3, dtype=torch.long),
    )


def encode_aligned_images(
    vision_tower: "DeepseekV41VisionModel",
    aligner: "DeepseekV41Aligner",
    pixel_values: torch.Tensor,
    grid_thw: torch.Tensor,
    *,
    sp_mesh: DeviceMesh | None = None,
) -> "AlignedImages":
    """Encode images and merge them with the aligner, sharing whole images
    across ``sp_mesh``.

    Each rank runs the tower and aligner once (on its assigned whole images, or on one zero patch
    when it gets none), so FSDP all-gathers are rank-symmetric. Features come back in global image
    order on every rank, and delimiters are whole copies captured inside this rank's forward.

    Args:
        vision_tower (DeepseekV41VisionModel): The vision tower.
        aligner (DeepseekV41Aligner): The aligner merging patches into tokens.
        pixel_values (torch.Tensor): ``[patches, 3, patch_size, patch_size]``, possibly on CPU.
        grid_thw (torch.Tensor): ``[images, 3]`` host or device rows ``(frames, height, width)``.
        sp_mesh (DeviceMesh | None): Sequence-parallel mesh; ``None`` or size 1 encodes unsharded.

    Returns:
        AlignedImages: ``features`` of all merged image tokens in global order (empty ``[0, C]`` for
        zero images), plus the three whole image-span delimiter embeddings.
    """
    # Lazy import avoids the module cycle: aligner imports check_image_grid from here.
    from .aligner import AlignedImages

    if grid_thw.ndim != 2 or grid_thw.shape[1] != 3:
        raise ValueError(f"DeepSeek-V4.1 image grids come as [images, 3] rows, got {tuple(grid_thw.shape)}")
    num_images = grid_thw.shape[0]
    grids_thw: list[tuple[int, int, int]] = []
    if num_images == 0:
        if pixel_values.shape[0] != 0:
            raise ValueError(f"0 image grids need 0 pixel patches, got {pixel_values.shape[0]}")
    else:
        grids = check_image_grid(pixel_values.shape[0], grid_thw)
        grids_thw = [(1, height, width) for height, width in grids]

    ratio = aligner.downsample_ratio
    delimiters: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def encode_fn(local_pv: torch.Tensor, local_grids: list[tuple[int, int, int]]) -> list[torch.Tensor]:
        hw_grids = [(height, width) for _, height, width in local_grids]
        local_grid = host_grid(hw_grids)
        aligned = aligner(vision_tower(local_pv, local_grid), local_grid)
        delimiters.append((aligned.image_start, aligned.image_end, aligned.image_newline))
        # Per-image chunks let ImageFrameSharder regroup them by global image order after the merge.
        return list(aligned.features.split(merged_tokens(hw_grids, ratio), dim=0))

    def dummy_fn() -> torch.Tensor:
        patches, grid = empty_image_patch(vision_tower)
        aligned = aligner(vision_tower(patches, grid), grid)
        delimiters.append((aligned.image_start, aligned.image_end, aligned.image_newline))
        return aligned.features

    features = ImageFrameSharder.run_sharded(
        pixel_values,
        grids_thw,
        encode_fn=encode_fn,
        dummy_fn=dummy_fn,
        sp_mesh=sp_mesh,
    )
    image_start, image_end, image_newline = delimiters[0]
    # FSDP2 only reduce-scatters parameters with non-None grads: link delimiters by * 0.0 so a loss on
    # features alone gives every aligner parameter a gradient on every rank (incl. empty ranks).
    link = (image_start.sum() + image_end.sum() + image_newline.sum()).to(features.dtype) * 0.0
    return AlignedImages(features + link, image_start, image_end, image_newline)
