from typing import ClassVar

import numpy as np
from torch import nn

from xtuner.v1.model.intern_s1.vision import (
    InternS1VisionAttention,
    InternS1VisionEncoder,
    InternS1VisionLayer,
    InternS1VisionMLP,
    InternS1VisionModel,
)

from .config import InternVLVisionConfig


class InternVLVisionAttention(InternS1VisionAttention):
    pass


class InternVLVisionMLP(InternS1VisionMLP):
    pass


class InternVLVisionLayer(InternS1VisionLayer):
    """This corresponds to the Block class in the timm implementation."""

    def __init__(self, config: InternVLVisionConfig, drop_path_rate: float) -> None:
        super().__init__(config, drop_path_rate)  # type: ignore[arg-type]
        self.attention = InternVLVisionAttention(config)  # type: ignore[arg-type]
        self.mlp = InternVLVisionMLP(config)


class InternVLVisionEncoder(InternS1VisionEncoder):
    def __init__(self, config: InternVLVisionConfig) -> None:
        super().__init__(config)  # type: ignore[arg-type]
        dpr = np.linspace(0.0, float(config.drop_path_rate), int(config.num_hidden_layers))
        self.layer = nn.ModuleList([InternVLVisionLayer(config, dpr[idx]) for idx in range(config.num_hidden_layers)])


class InternVLVisionModel(InternS1VisionModel):
    config: InternVLVisionConfig  # type: ignore[assignment]
    _hf_prefix: ClassVar[str] = "vision_tower."

    def __init__(self, config: InternVLVisionConfig) -> None:
        super().__init__(config)  # type: ignore[arg-type]

        self.encoder = InternVLVisionEncoder(config)
        self._notify_weights_rematerialized()
