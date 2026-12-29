from torch import nn

from xtuner.v1.model.intern_s1.projector import InternS1MultiModalProjector
from xtuner.v1.model_hf import bind_hf_checkpoint_io
from xtuner.v1.ops.act_fn import get_act_fn

from .config import InternVLProjectorConfig


class InternVLMultiModalProjector(InternS1MultiModalProjector):
    config: InternVLProjectorConfig  # type: ignore[assignment]

    def __init__(self, config: InternVLProjectorConfig):
        checkpoint_io = bind_hf_checkpoint_io(self)
        super(InternS1MultiModalProjector, self).__init__(config, checkpoint_io=checkpoint_io)
        self.layer_norm = nn.LayerNorm(config.vision_hidden_size * int(1 / config.downsample_ratio) ** 2)
        self.linear_1 = nn.Linear(
            config.vision_hidden_size * int(1 / config.downsample_ratio) ** 2, config.text_hidden_size
        )
        self.act = get_act_fn(config.hidden_act)
        self.linear_2 = nn.Linear(config.text_hidden_size, config.text_hidden_size)

        self._hf_prefix = "multi_modal_projector."
        self._init_load_spec()
