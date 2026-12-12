# Copyright (c) OpenMMLab. All rights reserved.
"""The vision side of a DeepSeek-V4.1 checkpoint, for the tests of the vision
tower and the aligner.

:func:`write_vision_checkpoint` writes a checkpoint directory whose ``model.safetensors`` carries the
vision tower, the aligner and the three image span delimiters under their released names, the way
the release stores them (all bfloat16).
"""

import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file


RELEASED_VISION_DIMENSIONS = {
    "model_type": "deepseek_v41_vision",
    "num_hidden_layers": 32,
    "hidden_size": 1024,
    "num_attention_heads": 16,
    "intermediate_size": 2816,
    "patch_size": 14,
    "rope_theta": 10000,
    "downsample_ratio": 3,
    "max_image_tokens": 1024,
    "min_pixels": 295936,
    "max_wh_ratio": None,
}

DELIMITERS = ("image_start", "image_end", "image_newline")


def released_vision_raw(vision: dict, text_hidden_size: int, image_token_id: int = 129264) -> dict:
    """A released-style ``config.json`` content for the vision side: the whole
    ``vision_config`` and, of the text backbone, the width the aligner projects
    into.

    Args:
        vision (dict): Entries of ``vision_config`` that replace the released ones.
        text_hidden_size (int): ``hidden_size`` of the text backbone.
        image_token_id (int): ID of the image token.

    Returns:
        dict: The content of the ``config.json``.
    """
    return {
        "model_type": "deepseek_v41",
        "image_token_id": image_token_id,
        "vision_config": RELEASED_VISION_DIMENSIONS | vision,
        "text_config": {"hidden_size": text_hidden_size},
    }


def released_vision_tensors(
    vision: dict, text_hidden_size: int, *, seed: int = 0, dtype: torch.dtype = torch.bfloat16
) -> dict[str, torch.Tensor]:
    """The tensors of the vision side under their released names.

    Args:
        vision (dict): Entries of ``vision_config`` that replace the released ones.
        text_hidden_size (int): ``hidden_size`` of the text backbone.
        seed (int): Seed of the values.
        dtype (torch.dtype): Storage dtype of the tensors.

    Returns:
        dict[str, torch.Tensor]: The vision tower (``vision.*``), the aligner (``aligner.*``) and
        the three delimiters, with the shapes the release has.
    """
    generator = torch.Generator().manual_seed(seed)

    def normal(*shape: int, scale: float = 0.02) -> torch.Tensor:
        return (torch.randn(shape, generator=generator, dtype=torch.float32) * scale).to(dtype)

    dim, inter, patch = vision["hidden_size"], vision["intermediate_size"], vision["patch_size"]
    tensors = {
        "vision.patch_embed.proj.weight": normal(dim, 3 * patch * patch, scale=1 / math.sqrt(3 * patch * patch)),
        "vision.patch_embed.proj.bias": normal(dim),
    }
    for layer in range(vision["num_hidden_layers"]):
        prefix = f"vision.blocks.{layer}."
        tensors |= {
            prefix + "norm1.weight": normal(dim, scale=0.1) + 1,
            prefix + "attn.wqkv.weight": normal(3 * dim, dim, scale=1 / math.sqrt(dim)),
            prefix + "attn.wqkv.bias": normal(3 * dim),
            prefix + "attn.wo.weight": normal(dim, dim, scale=1 / math.sqrt(dim)),
            prefix + "attn.wo.bias": normal(dim),
            prefix + "norm2.weight": normal(dim, scale=0.1) + 1,
            prefix + "mlp.w1.weight": normal(2 * inter, dim, scale=1 / math.sqrt(dim)),
            prefix + "mlp.w2.weight": normal(dim, inter, scale=1 / math.sqrt(inter)),
        }
    tensors["vision.norm.weight"] = normal(dim, scale=0.1) + 1
    merged = dim * vision["downsample_ratio"] ** 2
    tensors |= {
        "aligner.w1.weight": normal(text_hidden_size, merged, scale=1 / math.sqrt(merged)),
        "aligner.w1.bias": normal(text_hidden_size),
        "aligner.w2.weight": normal(text_hidden_size, text_hidden_size, scale=1 / math.sqrt(text_hidden_size)),
        "aligner.w2.bias": normal(text_hidden_size),
        **{name: normal(text_hidden_size) for name in DELIMITERS},
    }
    return {name: tensor.contiguous() for name, tensor in tensors.items()}


def write_vision_checkpoint(
    directory: Path,
    vision: dict,
    text_hidden_size: int,
    *,
    seed: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    without: tuple[str, ...] = (),
    keep: tuple[str, ...] | None = None,
) -> tuple[Path, dict[str, torch.Tensor]]:
    """Write a checkpoint directory with the vision side of a released
    checkpoint.

    Args:
        directory (Path): Directory to write; created with its parents.
        vision (dict): Entries of ``vision_config`` that replace the released ones.
        text_hidden_size (int): ``hidden_size`` of the text backbone.
        seed (int): Seed of the values.
        dtype (torch.dtype): Storage dtype of the tensors.
        without (tuple[str, ...]): Released names to leave out of the files.
        keep (tuple[str, ...] | None): Name prefixes; given, only the names that start with one of
            them are written.

    Returns:
        tuple[Path, dict[str, torch.Tensor]]: The directory, and every tensor the checkpoint is said
        to carry, the ones left out included.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(released_vision_raw(vision, text_hidden_size)), encoding="utf-8")
    tensors = released_vision_tensors(vision, text_hidden_size, seed=seed, dtype=dtype)
    stored = {
        name: tensor
        for name, tensor in tensors.items()
        if name not in without and (keep is None or name.startswith(keep))
    }
    save_file(stored, directory / "model.safetensors")
    return directory, tensors
