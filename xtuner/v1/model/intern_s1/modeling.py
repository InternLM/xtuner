from typing import Any, cast

import torch
import torch.distributed as dist
import torch.distributed.nn.functional as distF
from typing_extensions import override

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss import CELossContext
from xtuner.v1.loss.utils import sp_split
from xtuner.v1.model.core import (
    DEFAULT_FLOAT8_CFG,
    ModuleCompiler,
    MoEModelOutputs,
    TorchCompileOption,
    TowerSpec,
)
from xtuner.v1.model.core.compose import BaseComposeModel
from xtuner.v1.model.hf import bind_compose_checkpoint_io
from xtuner.v1.utils import get_padding_length

from .config import InternS1BaseConfig
from .projector import InternS1MultiModalProjector
from .vision import InternS1VisionLayer


INTERNS1_COMPILE_CFG: dict[Any, TorchCompileOption] = {
    InternS1MultiModalProjector.forward: TorchCompileOption(fullgraph=True),
    InternS1VisionLayer.attention_pre_forward: TorchCompileOption(fullgraph=True),
    InternS1VisionLayer.attention_post_forward: TorchCompileOption(fullgraph=True),
    **DEFAULT_FLOAT8_CFG,
}


def pixel_shuffle(x, scale_factor=0.5):
    n, w, h, c = x.size()
    # N, W, H, C --> N, W, H * scale, C // scale
    x = x.view(n, w, int(h * scale_factor), int(c / scale_factor))
    # N, W, H * scale, C // scale --> N, H * scale, W, C // scale
    x = x.permute(0, 2, 1, 3).contiguous()
    # N, H * scale, W, C // scale --> N, H * scale, W * scale, C // (scale ** 2)
    x = x.view(n, int(h * scale_factor), int(w * scale_factor), int(c / (scale_factor * scale_factor)))
    x = x.permute(0, 2, 1, 3).contiguous()
    return x


class InternS1ForConditionalGeneration(BaseComposeModel):
    config: InternS1BaseConfig

    language_model: Any
    vision_tower: Any
    multi_modal_projector: Any

    def __init__(self, config: InternS1BaseConfig):
        checkpoint_io = bind_compose_checkpoint_io(self)
        super().__init__(config, checkpoint_io=checkpoint_io)

        self.select_layer = config.vision_feature_layer
        self.downsample_ratio = config.downsample_ratio

        self.img_context_token_id = config.image_token_id
        self.image_size = config.vision_config.image_size[0]

    def extract_feature(self, pixel_values):
        if self.select_layer == -1:
            vit_embeds = self.vision_tower(pixel_values=pixel_values, output_hidden_states=False).last_hidden_state
        else:
            vit_embeds = self.vision_tower(pixel_values=pixel_values, output_hidden_states=True).hidden_states[
                self.select_layer
            ]
        vit_embeds = vit_embeds[:, 1:, :]

        h = w = int(vit_embeds.shape[1] ** 0.5)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], h, w, -1)
        vit_embeds = pixel_shuffle(vit_embeds, scale_factor=self.downsample_ratio)
        vit_embeds = vit_embeds.reshape(vit_embeds.shape[0], -1, vit_embeds.shape[-1])
        vit_embeds = self.multi_modal_projector(vit_embeds)
        return vit_embeds

    def forward(self, seq_ctx: SequenceContext, loss_ctx: dict[str, CELossContext] | None = None) -> MoEModelOutputs:
        input_ids = seq_ctx.input_ids
        pixel_values = seq_ctx.pixel_values
        sequence_parallel_mesh = seq_ctx.sequence_parallel_mesh

        inputs_embeds = self.language_model.embed_tokens(input_ids)  # type: ignore

        if pixel_values is not None:
            # in-place op on custom-function outputs will spoil autograd
            inputs_embeds = inputs_embeds.clone()

            if sequence_parallel_mesh is not None and sequence_parallel_mesh.size() > 1:
                vit_batch_size = pixel_values.shape[0]
                divisors = [sequence_parallel_mesh.size()]
                pad_size = get_padding_length(vit_batch_size, divisors)
                if pad_size != 0:
                    pixel_values = torch.cat(
                        [
                            pixel_values,  # type: ignore
                            pixel_values[0:1].repeat(pad_size, *[1] * (pixel_values.dim() - 1)),
                        ],
                        dim=0,
                    )
                pixel_values = pixel_values.chunk(sequence_parallel_mesh.size(), dim=0)[  # type: ignore
                    sequence_parallel_mesh.get_local_rank()
                ]

            vit_embeds = self.extract_feature(pixel_values)

            if sequence_parallel_mesh is not None and sequence_parallel_mesh.size() > 1:
                vit_embeds_list = distF.all_gather(vit_embeds, group=sequence_parallel_mesh.get_group())
                vit_embeds = torch.cat(vit_embeds_list, dim=0)[:vit_batch_size]

            if sequence_parallel_mesh is not None and sequence_parallel_mesh.size() > 1:
                inputs_embeds_list = distF.all_gather(inputs_embeds, group=sequence_parallel_mesh.get_group())
                inputs_embeds = torch.cat(inputs_embeds_list, dim=1)

                assert input_ids is not None
                input_ids_list = [torch.empty_like(input_ids) for _ in range(sequence_parallel_mesh.size())]
                dist.all_gather(input_ids_list, input_ids, group=sequence_parallel_mesh.get_group())
                input_ids = torch.cat(input_ids_list, dim=1)  # type: ignore

            B, N, C = inputs_embeds.shape
            assert inputs_embeds is not None
            inputs_embeds = inputs_embeds.reshape(B * N, C)

            assert input_ids is not None
            input_ids = cast(torch.LongTensor, input_ids.reshape(B * N))

            selected = input_ids == self.img_context_token_id
            flat_vit_embeds = vit_embeds.reshape(-1, C)
            n_visual_tokens = int(selected.sum().item())
            # 脏样本已在 Collator (ACL 3) 过滤；特征写入前显式校验占位符计数，不匹配立即 fail-fast 抛 ValueError。
            if n_visual_tokens != flat_vit_embeds.shape[0]:
                raise ValueError(
                    f"Visual features and image placeholder tokens do not match: "
                    f"tokens={n_visual_tokens}, features={flat_vit_embeds.shape[0]}"
                )
            inputs_embeds[selected] = inputs_embeds[selected] * 0.0 + flat_vit_embeds

            inputs_embeds = inputs_embeds.reshape(B, N, C)

            if sequence_parallel_mesh is not None and sequence_parallel_mesh.size() > 1:
                inputs_embeds = sp_split(inputs_embeds, sequence_parallel_mesh, 1, 0)
        else:
            fake_pixel_values = torch.randn(
                1, 3, self.image_size, self.image_size, device=inputs_embeds.device, dtype=inputs_embeds.dtype
            )
            vit_embeds = self.extract_feature(fake_pixel_values)
            inputs_embeds = inputs_embeds + vit_embeds.sum() * 0

        # NOTE: 一定不要原地覆盖，否则第二次 forward 会缺少数据；copy 保留 input_ids/extras/mm_token_type_ids。
        lang_seq_ctx = seq_ctx.copy(inputs_embeds=inputs_embeds)

        outputs = self.language_model(lang_seq_ctx, loss_ctx)
        return outputs

    @override
    def named_towers(self) -> tuple[TowerSpec, ...]:
        return (
            TowerSpec(
                "language_model", self.language_model, "model-language", is_language=True, config_scope="text_config"
            ),
            TowerSpec("vision_tower", self.vision_tower, "model-vision", config_scope="vision_config"),
            TowerSpec("multi_modal_projector", self.multi_modal_projector, "model-projector", config_scope="root"),
        )

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        return ModuleCompiler.normalize_compile_cfg(INTERNS1_COMPILE_CFG)
