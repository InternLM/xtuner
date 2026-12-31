# Copyright (c) OpenMMLab. All rights reserved.
"""Image preprocessing of DeepSeek-V4.1: sizing, padding, patches and the
checkpoint's image settings.

The rules are those of the released ``inference/image_processor.py``. An image is padded to a multiple
of the patch size, never stretched, and cut into patches for the vision tower. The span it takes in
the text is laid out by :func:`~xtuner.v1.data_proto.messages.deepseek_v41_chat.image_span`.

The image settings are read from the checkpoint's ``config.json``: the release carries no processor
files, and the sizing has to be the one the checkpoint was trained with.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from PIL import Image, ImageOps

from xtuner.v1.data_proto.messages.deepseek_v41_chat import llm_grid, num_image_tokens


# The largest edge an image has here, the most a dimension takes in the image codecs. A larger size is
# no image's, and on its way to a float it overflows.
_MAX_EDGE = 2**31 - 1


@dataclass(frozen=True)
class ImageSizing:
    """The sizing rules of the released configuration.

    Args:
        patch_size (int): Edge of one patch, in pixels. An image is padded to a multiple of it.
        downsample_ratio (int): Edge of the patch square the aligner merges into one token.
        min_pixels (int): Images with fewer pixels are enlarged to about this many.
        max_image_tokens (int): The largest number of tokens one image may take in the text, the
            two delimiters included.
        max_pixels (int | None): Optional ceiling on the padded canvas, in pixels per image.
    """

    patch_size: int = 14
    downsample_ratio: int = 3
    min_pixels: int = 295936
    max_image_tokens: int = 1024
    max_pixels: int | None = None

    def __post_init__(self) -> None:
        for name in ("patch_size", "downsample_ratio", "min_pixels"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if self.max_image_tokens < 4:
            raise ValueError(f"max_image_tokens must be at least 4, got {self.max_image_tokens}")
        if self.max_pixels is not None and self.max_pixels < self.patch_size**2:
            raise ValueError(f"max_pixels must fit at least one {self.patch_size} x {self.patch_size} patch")


@dataclass(frozen=True)
class ImageGrid:
    """The resize plan of one image.

    Args:
        height (int): Height of the padded image, a multiple of the patch size.
        width (int): Width of the padded image, a multiple of the patch size.
        n_vit_h (int): Patch rows of the padded image.
        n_vit_w (int): Patch columns of the padded image.
        n_llm_h (int): Token rows of the image in the text.
        n_llm_w (int): Token columns of the image in the text.
    """

    height: int
    width: int
    n_vit_h: int
    n_vit_w: int
    n_llm_h: int
    n_llm_w: int

    @property
    def num_patches(self) -> int:
        """int: Patches of the image, the length of the vision tower's input."""
        return self.n_vit_h * self.n_vit_w

    @property
    def num_tokens(self) -> int:
        """int: Tokens of the image span in the text."""
        return num_image_tokens(self.n_llm_h, self.n_llm_w)


def load_image_sizing(
    model_path: str | Path,
    *,
    min_pixels: int | None = None,
    max_pixels: int | None = None,
    max_image_tokens: int | None = None,
) -> Tuple[ImageSizing, int]:
    """Read the image settings from a checkpoint's ``config.json``.

    Args:
        model_path (str | Path): Directory of a released DeepSeek-V4.1 checkpoint.
        min_pixels (int | None): Override the checkpoint's upscaling target.
        max_pixels (int | None): Limit the area after padding to a whole number of patches.
        max_image_tokens (int | None): Override the per-image language token budget.

    Returns:
        Tuple[ImageSizing, int]: The sizing rules, and the ID of the image token every position of an
        image span carries.
    """
    with open(Path(model_path) / "config.json", encoding="utf-8") as file:
        raw = json.load(file)
    if raw.get("model_type") != "deepseek_v41":
        raise ValueError(f"Not a DeepSeek-V4.1 checkpoint: model_type={raw.get('model_type')!r}")
    vision = raw["vision_config"]
    if vision.get("max_wh_ratio") is not None:
        raise NotImplementedError(
            "DeepSeek-V4.1 image preprocessing in XTuner keeps the aspect ratio (max_wh_ratio=None); "
            f"the checkpoint sets max_wh_ratio={vision['max_wh_ratio']!r}"
        )
    if min_pixels is not None and max_pixels is not None and min_pixels > max_pixels:
        raise ValueError("min_pixels must not exceed max_pixels")
    if min_pixels is None:
        min_pixels = vision["min_pixels"] if max_pixels is None else min(vision["min_pixels"], max_pixels)
    sizing = ImageSizing(
        patch_size=vision["patch_size"],
        downsample_ratio=vision["downsample_ratio"],
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        max_image_tokens=vision["max_image_tokens"] if max_image_tokens is None else max_image_tokens,
    )
    return sizing, raw["image_token_id"]


def plan_image_grid(width: int, height: int, sizing: ImageSizing = ImageSizing()) -> ImageGrid:
    """The resize plan of an image: a pure function of its pixel size and of
    the sizing rules, so the token count of a sample can be computed before
    the image is read.

    A small image is enlarged to ``min_pixels`` pixels, then both edges are rounded up to a multiple of
    the patch size. An image whose span would exceed the token budget is shrunk, keeping its aspect
    ratio.

    Args:
        width (int): Width of the image, in pixels.
        height (int): Height of the image, in pixels.
        sizing (ImageSizing): The sizing rules.

    Returns:
        ImageGrid: The plan. The image is padded with gray to ``height x width``.
    """
    # The size is a number of pixels, an integer. What is not one (``Infinity``, ``1e308`` or ``nan``,
    # which JSON takes as they are; a fraction; a string) would fail further on, some of it with an
    # error the cache workers do not survive, and some of it as the plan of an image of no real size.
    # So would an integer larger than any edge: it overflowed on its way to a float, in the division
    # by the patch size.
    if not all(type(value) is int for value in (width, height)) or width <= 0 or height <= 0:
        raise ValueError(f"Images need a positive size in whole pixels, got {width} x {height}")
    if width > _MAX_EDGE or height > _MAX_EDGE:
        raise ValueError(f"Images need an edge of at most {_MAX_EDGE} pixels, got {width} x {height}")
    patch = sizing.patch_size
    if width * height < sizing.min_pixels:
        ratio = (sizing.min_pixels / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / patch) * patch
    best_height = math.ceil(height / patch) * patch
    n_llm_h, n_llm_w = llm_grid(best_height // patch, best_width // patch, sizing.downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > sizing.max_image_tokens:
        best_height, best_width = _solve_resize_ratio(height, width, sizing)
    if sizing.max_pixels is not None and best_height * best_width > sizing.max_pixels:
        # 按补齐后的画布限制 ViT patch 数。两个方向都只缩小，保留至少一行和一列。
        limit = sizing.max_pixels // patch**2
        rows = math.isqrt(limit * best_height // best_width)
        cols = math.isqrt(limit * best_width // best_height)
        best_height = min(limit, max(1, rows)) * patch
        best_width = min(limit, max(1, cols)) * patch
    n_llm_h, n_llm_w = llm_grid(best_height // patch, best_width // patch, sizing.downsample_ratio)
    if min(best_height, best_width) <= 0 or num_image_tokens(n_llm_h, n_llm_w) > sizing.max_image_tokens:
        raise ValueError(f"A {width} x {height} image does not fit in {sizing.max_image_tokens} image tokens")
    return ImageGrid(
        height=best_height,
        width=best_width,
        n_vit_h=best_height // patch,
        n_vit_w=best_width // patch,
        n_llm_h=n_llm_h,
        n_llm_w=n_llm_w,
    )


def preprocess_image(image: Image.Image, sizing: ImageSizing = ImageSizing()) -> Tuple[torch.Tensor, ImageGrid]:
    """Pad, normalize and cut one image into the patches of the vision tower.

    The image is padded with gray to the planned size, keeping its aspect ratio, and its pixels are
    scaled to ``[-1, 1]`` and rounded to bfloat16, as the reference does.

    Args:
        image (PIL.Image.Image): The image, in any mode.
        sizing (ImageSizing): The sizing rules.

    Returns:
        Tuple[torch.Tensor, ImageGrid]: The patches, bfloat16 of shape ``[n_vit_h * n_vit_w, 3,
        patch_size, patch_size]`` in reading order, and the plan they follow.
    """
    image = image.convert("RGB")
    grid = plan_image_grid(image.width, image.height, sizing)
    patch = sizing.patch_size
    image = ImageOps.pad(image, (grid.width, grid.height), color=(127, 127, 127))
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1) / 255
    pixels = ((pixels - 0.5) / 0.5).to(torch.bfloat16)
    patches = (
        pixels.reshape(3, grid.n_vit_h, patch, grid.n_vit_w, patch)
        .permute(1, 3, 0, 2, 4)
        .reshape(grid.n_vit_h * grid.n_vit_w, 3, patch, patch)
    )
    return patches, grid


def _solve_resize_ratio(height: int, width: int, sizing: ImageSizing) -> Tuple[int, int]:
    # The largest aspect-preserving pixel size whose image span still fits in the token budget.
    ratio = height / width
    max_w_float = math.sqrt((sizing.max_image_tokens - 2) / ratio + 0.25) - 0.5
    max_h_float = max_w_float * ratio
    cell = sizing.patch_size * sizing.downsample_ratio
    patch = sizing.patch_size
    if max_w_float < 1.0:  # very tall: a single column of tokens
        return (sizing.max_image_tokens - 2) // 2 * cell, cell
    if max_h_float < 1.0:  # very wide: a single row of tokens
        return cell, (sizing.max_image_tokens - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return math.floor(height * beta / patch) * patch, math.floor(width * beta / patch) * patch
