from typing import ClassVar

import torch
import torch.nn as nn
from packaging.version import Version
from typing_extensions import override

from xtuner.v1.model_core import BaseModel, ModuleCompiler, TorchCompileOption
from xtuner.v1.model_hf import StandardHFWeightAdapter, bind_hf_checkpoint_io
from xtuner.v1.ops import get_act_fn
from xtuner.v1.utils import default_init_weights, get_device, get_torch_device_module

from .config import Qwen3VLProjectorConfig


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()


class Qwen3VLVisionPatchMerger(nn.Module):
    config: Qwen3VLProjectorConfig

    def __init__(self, config: Qwen3VLProjectorConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.factor = config.spatial_merge_size**2
        self.hidden_size = config.vision_hidden_size * self.factor
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(
            self.hidden_size if self.use_postshuffle_norm else config.vision_hidden_size, eps=1e-6
        )
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = get_act_fn("gelu")
        self.linear_fc2 = nn.Linear(self.hidden_size, config.text_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x

    @torch.no_grad()
    def init_weights(self):
        initialized_params = default_init_weights(self)
        if missing := {name for name, _ in self.named_parameters()} - initialized_params:
            raise RuntimeError(f"{missing} is not initialized")


class Qwen3VLProjector(BaseModel):
    config: Qwen3VLProjectorConfig
    fsdp_root_reshard_after_forward: ClassVar[bool | None] = True
    _hf_prefix: ClassVar[str] = "model.visual."

    def __init__(self, config: Qwen3VLProjectorConfig) -> None:
        super().__init__(config)
        self.merger = Qwen3VLVisionPatchMerger(config, use_postshuffle_norm=False)
        self.deepstack_visual_indexes = config.deepstack_visual_indexes

        self.deepstack_merger_list: nn.ModuleList | list
        if len(config.deepstack_visual_indexes) == 0:
            self.deepstack_merger_list = []
        else:
            self.deepstack_merger_list = nn.ModuleList(
                [
                    Qwen3VLVisionPatchMerger(
                        config=config,
                        use_postshuffle_norm=True,
                    )
                    for _ in range(len(config.deepstack_visual_indexes))
                ]
            )
        bind_hf_checkpoint_io(
            self,
            adapter=StandardHFWeightAdapter(prefix=self._hf_prefix, unprefixed_roots=()),
        )
        self._notify_weights_rematerialized()

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        if Version(torch.__version__) < Version("2.9.1"):
            return {}
        return ModuleCompiler.normalize_compile_cfg({Qwen3VLProjector.forward: TorchCompileOption(fullgraph=True)})

    def forward(
        self, hidden_states: torch.Tensor, deepstack_feature_lists: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        hidden_states = self.merger(hidden_states)
        deepstack_projected_features = []
        for i, deepstack_feature in enumerate(deepstack_feature_lists):
            deepstack_projected_features.append(self.deepstack_merger_list[i](deepstack_feature))
        return hidden_states, deepstack_projected_features

    @torch.no_grad()
    def init_weights(self):
        self.merger.init_weights()
        for merger in self.deepstack_merger_list:
            merger.init_weights()
        self._notify_weights_rematerialized()
