from typing import ClassVar

import torch
from torch import nn

from xtuner.v1.model_core import BaseModel
from xtuner.v1.model_hf import StandardHFWeightAdapter, bind_hf_checkpoint_io
from xtuner.v1.ops.act_fn import get_act_fn
from xtuner.v1.utils import get_device, get_torch_device_module

from .config import InternS1ProjectorConfig


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()


class InternS1MultiModalProjector(BaseModel):
    config: InternS1ProjectorConfig
    fsdp_root_reshard_after_forward: ClassVar[bool | None] = True
    _hf_prefix: ClassVar[str] = "model.multi_modal_projector."

    def __init__(self, config: InternS1ProjectorConfig):
        checkpoint_io = bind_hf_checkpoint_io(
            self,
            adapter=StandardHFWeightAdapter(prefix=self._hf_prefix, unprefixed_roots=()),
        )
        super().__init__(config, checkpoint_io=checkpoint_io)
        self.layer_norm = nn.LayerNorm(config.vision_hidden_size * int(1 / config.downsample_ratio) ** 2)
        self.linear_1 = nn.Linear(
            config.vision_hidden_size * int(1 / config.downsample_ratio) ** 2, config.text_hidden_size
        )
        self.act = get_act_fn(config.hidden_act)
        self.linear_2 = nn.Linear(config.text_hidden_size, config.text_hidden_size)
        self._notify_weights_rematerialized()

    def forward(self, image_features: torch.Tensor) -> torch.Tensor:
        hidden_states = self.layer_norm(image_features)
        hidden_states = self.linear_1(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states
