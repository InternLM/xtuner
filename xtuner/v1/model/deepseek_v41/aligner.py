# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 aligner, a port of the released ``inference/vision.py``.

The aligner merges the patches of the vision tower into tokens of the width of the text backbone:
each token reads a square of ``downsample_ratio x downsample_ratio`` patches. An image whose patch
rows or columns are not a multiple of the ratio is padded with zeros inside the image, so no token
reads patches of two images.

It also carries the learned embeddings of the three delimiters of an image span (its start, its end
and the end of a row), which are the width of the text backbone like the tokens the MLP produces.
"""

from typing import ClassVar, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from xtuner.v1.model.core import BaseModel
from xtuner.v1.model.hf import HFWeightAdapter, bind_hf_checkpoint_io
from xtuner.v1.utils.init_weight import default_init_weights

from .config import DeepseekV41AlignerConfig
from .vision_utils import check_image_grid


# The delimiters are the checkpoint's top-level `image_*`; the MLP is its `aligner.*`.
_DELIMITERS = ("image_start", "image_end", "image_newline")


class AlignerHFWeightAdapter(HFWeightAdapter):
    """Prefix aligner MLP weights with ``aligner.`` while keeping the 3 image
    delimiters unprefixed."""

    def to_hf_key_list(self, key: str) -> list[str]:
        return [key] if key in _DELIMITERS else [f"aligner.{key}"]

    def hf_tensor_to_canonical(self, name: str, loaded_tensor: torch.Tensor) -> torch.Tensor:
        return loaded_tensor

    def param_to_safetensor(self, safetensor: torch.Tensor, hf_param_name: str) -> torch.Tensor:
        return safetensor


class AlignedImages(NamedTuple):
    """What the aligner makes of the patches of a row: ``features`` of the image tokens,
    ``[tokens, out_hidden_size]``, and the embeddings of the start, the end and the newline of an
    image span, each ``[out_hidden_size]``. Every tensor is a plain one, whole on every rank: the
    vision-language model writes them into the embeddings of its row after the forward of the aligner.
    """

    features: torch.Tensor
    image_start: torch.Tensor
    image_end: torch.Tensor
    image_newline: torch.Tensor


class DeepseekV41Aligner(BaseModel):
    config: DeepseekV41AlignerConfig
    fsdp_root_reshard_after_forward: ClassVar[bool | None] = True

    def __init__(self, config: DeepseekV41AlignerConfig) -> None:
        super().__init__(config)
        bind_hf_checkpoint_io(self, adapter=AlignerHFWeightAdapter())
        self.downsample_ratio = config.downsample_ratio
        self.w1 = nn.Linear(config.vision_hidden_size * config.downsample_ratio**2, config.out_hidden_size)
        self.w2 = nn.Linear(config.out_hidden_size, config.out_hidden_size)
        self.image_start = nn.Parameter(torch.empty(config.out_hidden_size))
        self.image_end = nn.Parameter(torch.empty(config.out_hidden_size))
        self.image_newline = nn.Parameter(torch.empty(config.out_hidden_size))
        self._notify_weights_rematerialized()

    @torch.no_grad()
    def init_weights(self) -> None:
        # `default_init_weights` reaches the `weight` and the `bias` of modules; the delimiters are
        # bare parameters.
        initialized = default_init_weights(self)
        for delimiter in (self.image_start, self.image_end, self.image_newline):
            nn.init.normal_(delimiter, mean=0.0, std=0.02)
        initialized.update(_DELIMITERS)
        if missing := {self._clean_param_name(name) for name, _ in self.named_parameters()} - initialized:
            raise RuntimeError(f"{missing} is not initialized")
        self._notify_weights_rematerialized()

    def __call__(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> AlignedImages:  # type: ignore[override]
        # Narrow BaseModel's SequenceContext __call__ overloads to this aligner's signature.
        return nn.Module.__call__(self, hidden_states, grid_thw)

    def forward(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> AlignedImages:
        """Merge the patches of every image into tokens, and read the
        delimiters.

        Args:
            hidden_states (torch.Tensor): Output of the vision tower, ``[patches, vision_hidden_size]``.
            grid_thw (torch.Tensor): ``[images, 3]`` rows: frames, patch rows and patch columns.

        Returns:
            AlignedImages: The features of the image tokens, and the delimiters as this forward holds
            them. They are parameters: sharded by FSDP, a parameter is the shard of its rank outside
            of a forward, and the backbone needs them whole.
        """
        grids = check_image_grid(hidden_states.shape[0], grid_thw)
        images = hidden_states.split([height * width for height, width in grids])
        # The projections run once over the tokens of every image.
        tokens = []
        for features, (height, width) in zip(images, grids, strict=True):
            tokens.append(_merge_image(features, height, width, self.downsample_ratio))
        features = self.w2(F.gelu(self.w1(torch.cat(tokens))))

        # Copies, not the parameters: what FSDP gathers for a forward is taken back once the forward
        # is over, and the backbone reads the delimiters after it.
        delimiters = tuple(
            (parameter.to_local() if isinstance(parameter, DTensor) else parameter).clone()
            for parameter in (self.image_start, self.image_end, self.image_newline)
        )

        return AlignedImages(features, *delimiters)


def _merge_image(features: torch.Tensor, height: int, width: int, ratio: int) -> torch.Tensor:
    # `[height * width, channels]` -> `[tokens, channels * ratio ** 2]`: the patches of a token are
    # read channel by channel, in reading order inside the square.
    features = features.view(height, width, -1).permute(2, 0, 1)
    features = F.pad(features, (0, -width % ratio, 0, -height % ratio))
    return F.unfold(features.unsqueeze(0), ratio, stride=ratio).squeeze(0).transpose(0, 1)
