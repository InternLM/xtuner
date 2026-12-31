"""Qwen3-VL family-local HF RoPE/vision patch helper (migrated out of
``xtuner/_testing/patch_hf.py``)."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from pydantic import BaseModel

from xtuner.v1.model.qwen3_vl.rope import Qwen3VLTextRotaryEmbedding
from xtuner.v1.model.qwen3_vl.vision import Qwen3VLVisionModel
from xtuner.v1.module.rope.rope import RopeParametersConfig


def patch_hf_rope(module: nn.Module) -> None:
    """Replace HF Qwen3-VL RoPE and patch vision pos-embed interpolation for
    numerical parity tests."""

    class FakeXTunerConfig(BaseModel):
        rope_parameters_cfg: RopeParametersConfig
        max_position_embeddings: int
        hidden_size: int
        num_attention_heads: int
        head_dim: int

    replacements = []

    for name, submodule in module.named_modules():
        if "Qwen3VLTextRotaryEmbedding" in submodule.__class__.__name__ and isinstance(submodule, nn.Module):
            hf_config: Any = submodule.config
            rope_parameters_cfg = RopeParametersConfig.from_hf_config(hf_config)
            config = FakeXTunerConfig(
                rope_parameters_cfg=rope_parameters_cfg,
                max_position_embeddings=hf_config.max_position_embeddings,
                hidden_size=hf_config.hidden_size,
                head_dim=hf_config.head_dim,
                num_attention_heads=hf_config.num_attention_heads,
            )
            new_submodule = Qwen3VLTextRotaryEmbedding(config)
            parts = name.split(".")
            parent = module
            for part in parts[:-1]:
                parent = getattr(parent, part)
            replacements.append((parent, parts[-1], new_submodule))

        if "Qwen3VLVisionModel" in submodule.__class__.__name__ and isinstance(submodule, nn.Module):
            setattr(
                submodule.__class__,
                "fast_pos_embed_interpolate",
                Qwen3VLVisionModel.fast_pos_embed_interpolate,
            )

    for parent, attr_name, new_submodule in replacements:
        setattr(parent, attr_name, new_submodule)
