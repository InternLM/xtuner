# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 aligner, a port of the released ``inference/vision.py``.

The aligner merges the patches of the vision tower into tokens of the width of the text backbone:
each token reads a square of ``downsample_ratio x downsample_ratio`` patches. An image whose patch
rows or columns are not a multiple of the ratio is padded with zeros inside the image, so no token
reads patches of two images.

It also carries the learned embeddings of the three delimiters of an image span (its start, its end
and the end of a row), which are the width of the text backbone like the tokens the MLP produces.
"""

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor
from typing_extensions import override

from xtuner.v1.config import FSDPConfig
from xtuner.v1.model_core import BaseModel
from xtuner.v1.model_core.compose import init_world_mesh
from xtuner.v1.model_hf import bind_hf_checkpoint_io
from xtuner.v1.utils.init_weight import default_init_weights

from .config import DeepseekV41AlignerConfig
from .vision_utils import check_image_grid


# The delimiters are the checkpoint's top-level `image_*`; the MLP is its `aligner.*`.
_DELIMITERS = ("image_start", "image_end", "image_newline")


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

    def __init__(self, config: DeepseekV41AlignerConfig) -> None:
        super().__init__(config)
        bind_hf_checkpoint_io(self)
        self.downsample_ratio = config.downsample_ratio
        self.w1 = nn.Linear(config.vision_hidden_size * config.downsample_ratio**2, config.out_hidden_size)
        self.w2 = nn.Linear(config.out_hidden_size, config.out_hidden_size)
        self.image_start = nn.Parameter(torch.empty(config.out_hidden_size))
        self.image_end = nn.Parameter(torch.empty(config.out_hidden_size))
        self.image_newline = nn.Parameter(torch.empty(config.out_hidden_size))
        self._init_load_spec()

    def _model_hf_keys(self, key: str) -> list[str]:
        if key in _DELIMITERS:
            return [key]
        return ["aligner." + key]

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

    @override
    def fully_shard(
        self,
        fsdp_config: FSDPConfig,
        *,
        materialize_device: torch.device | str | None = None,
    ):
        self.fsdp_config = fsdp_config
        self.fsdp_mesh = init_world_mesh()
        self._fsdp.world_mesh = self.fsdp_mesh

        if fsdp_config.requires_grad:
            for module in self.modules():
                for p_name, param in module.named_parameters(recurse=False):
                    if param.requires_grad:
                        setattr(module, p_name, torch.nn.Parameter(param.to(dtype=torch.float32)))
        else:
            for param in self.parameters():
                param.requires_grad = False

        if self.config.fully_shard:
            mp_policy = MixedPrecisionPolicy(
                param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype
            )
            self.precision.set_default_mp_policy(mp_policy)
            self._fsdp.shard_module(
                mesh=self.fsdp_mesh,
                reshard_after_forward=True,
                offload_policy=CPUOffloadPolicy() if fsdp_config.cpu_offload else None,
            )
        self._init_load_spec()
        return self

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
