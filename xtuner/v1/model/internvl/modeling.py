from xtuner.v1.model.hf import bind_compose_checkpoint_io
from xtuner.v1.model.intern_s1.modeling import InternS1ForConditionalGeneration

from .config import InternVLBaseConfig


class InternVLForConditionalGeneration(InternS1ForConditionalGeneration):
    def __init__(self, config: InternVLBaseConfig):
        checkpoint_io = bind_compose_checkpoint_io(self)
        super(InternS1ForConditionalGeneration, self).__init__(config, checkpoint_io=checkpoint_io)

        self.img_context_token_id = config.image_token_id
        self.select_layer = config.vision_feature_layer
        self.downsample_ratio = config.downsample_ratio
        self.image_size = config.vision_config.image_size[0]
