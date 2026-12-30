# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash vision-language model.

The model embeds the tokens of the row, encodes and merges the images with Layer 7's
``encode_aligned_images`` (backed by Layer 1's ``ImageFrameSharder`` over sequence parallelism),
writes features and learned delimiters over the image spans described by Layer 6's
``V41ImageMarkersExtra``, and runs the text backbone on ``inputs_embeds`` with ``input_ids`` kept
intact for Engram hashing and CSA² layout.
"""

import torch
from torch.distributed.device_mesh import DeviceMesh
from typing_extensions import override

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    V41ImageMarkersExtra,
)
from xtuner.v1.model.core import TorchCompileOption, TowerSpec
from xtuner.v1.model.core.backbone import MoELossContextDict, MoEModelOutputs
from xtuner.v1.model.core.compose import BaseComposeModel, splice_sharded_visual_features
from xtuner.v1.model.hf import ComposeCheckpointIO, bind_compose_checkpoint_io

from .aligner import AlignedImages, DeepseekV41Aligner
from .config import DeepseekV41BaseConfig
from .text import DeepseekV41
from .vision import DeepseekV41VisionModel
from .vision_utils import encode_aligned_images


def _linked(embedded: torch.Tensor, images: AlignedImages) -> torch.Tensor:
    """Add every vision-side tensor as ``* 0.0`` so all ranks' vision/aligner
    params stay in backward."""
    added = images.features.sum() + images.image_start.sum() + images.image_end.sum() + images.image_newline.sum()
    return embedded + added.to(embedded.dtype) * 0.0


class DeepseekV41ForConditionalGeneration(BaseComposeModel):
    """The vision tower, the aligner and the text backbone of DeepSeek-V4.1."""

    config: DeepseekV41BaseConfig
    vision_tower: DeepseekV41VisionModel
    multi_modal_projector: DeepseekV41Aligner
    language_model: DeepseekV41  # type: ignore[assignment]

    def __init__(
        self,
        config: DeepseekV41BaseConfig,
        *,
        checkpoint_io: ComposeCheckpointIO | None = None,
    ) -> None:
        if checkpoint_io is None:
            checkpoint_io = bind_compose_checkpoint_io(self)
        super().__init__(config, checkpoint_io=checkpoint_io)

    @override
    def named_towers(self) -> tuple[TowerSpec, ...]:
        return (
            TowerSpec(
                "language_model",
                self.language_model,  # type: ignore[arg-type]
                "model-language",
                is_language=True,
                config_scope="text_config",
            ),
            TowerSpec("vision_tower", self.vision_tower, "model-vision", config_scope="vision_config"),
            TowerSpec("multi_modal_projector", self.multi_modal_projector, "model-projector", config_scope="root"),
        )

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        return {}

    @override
    def to_device(self, device: torch.device | str):
        """Keep the language tower's frozen row-sharded Engram tables on their
        CUDA mesh across offload."""
        with self.language_model._stash_frozen_engram_tables():
            super().to_device(device)

    def _encode_images(self, seq_ctx: SequenceContext, sp_mesh: DeviceMesh | None) -> AlignedImages:
        if seq_ctx.pixel_values is None and seq_ctx.image_grid_thw is None:
            # 无图行用 0 张图网格走同一入口：encode_aligned_images 内部跑 dummy 前向并做零链接。
            weight = self.vision_tower.patch_embed.proj.weight
            patch_size = self.vision_tower.config.patch_size
            pixel_values = torch.empty(0, 3, patch_size, patch_size, device=weight.device, dtype=weight.dtype)
            grid_thw = torch.empty(0, 3, dtype=torch.long)
        elif seq_ctx.pixel_values is None or seq_ctx.image_grid_thw is None:
            raise ValueError("Images need both `pixel_values` and `image_grid_thw` on the row")
        else:
            pixel_values, grid_thw = seq_ctx.pixel_values, seq_ctx.image_grid_thw

        vision_sp_mesh = sp_mesh if self.config.vision_config.shard_images_over_sequence_parallel else None
        return encode_aligned_images(
            self.vision_tower,
            self.multi_modal_projector,
            pixel_values,
            grid_thw,
            sp_mesh=vision_sp_mesh,
        )

    def get_visual_features(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        """Encode and merge image patches into ``[tokens, hidden_size]``
        features in global order."""
        return encode_aligned_images(
            self.vision_tower,
            self.multi_modal_projector,
            pixel_values,
            image_grid_thw,
            sp_mesh=None,
        ).features

    def _merge_images(self, embedded: torch.Tensor, seq_ctx: SequenceContext, images: AlignedImages) -> torch.Tensor:
        """Splice global aligned image features and span delimiters into this
        rank's token embeddings.

        ``extra.markers`` holds this rank's local native ``-1..3`` span markers (``TEXT=-1``,
        ``IMAGE_START..IMAGE_END=0..3``); ``extra.unsharded_markers`` holds the whole padded row's
        markers and supplies the global feature indices without any SP collective.
        """
        extra = seq_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
        if extra is None:
            # 缺 v41_image_markers 时不再对 GPU mm_token_type_ids 触发 .any().item() 同步；
            # 只要带视觉特征或模态张量即要求显式携带 V41ImageMarkersExtra（纯文本行两者皆为 None）。
            if images.features.shape[0] > 0 or seq_ctx.mm_token_type_ids is not None:
                raise ValueError(
                    "Images and image spans in mm_token_type_ids need `v41_image_markers` in SequenceContext extras"
                )
            return _linked(embedded, images)
        markers = extra.markers.reshape(-1)
        unsharded = extra.unsharded_markers.reshape(-1)

        if markers.shape[0] != embedded.shape[1]:
            raise ValueError(f"`v41_image_markers` length {markers.shape[0]} != token length {embedded.shape[1]}")

        whole_image_count = extra.whole_image_count
        if whole_image_count > 0 and seq_ctx.mm_token_type_ids is None:
            raise ValueError("Images need mm_token_type_ids on the row")
        if images.features.shape[0] != whole_image_count:
            raise ValueError(
                f"The row marks {whole_image_count} image tokens in v41_image_markers / mm_token_type_ids, "
                f"the images of the row make {images.features.shape[0]}"
            )
        if whole_image_count == 0 and not extra.has_non_text:
            # 纯文本行直接跳过特征 scatter 与边界符覆盖，零主机同步。
            return _linked(embedded, images)

        local_types = markers.to(device=embedded.device)
        merged = embedded[0]
        if whole_image_count > 0:
            # 定长无分支 cumsum + torch.where 替代 torch.nonzero，彻底消除 CUDA 动态形状 D2H 同步。
            is_image = local_types == IMAGE
            global_is_image = (
                is_image if extra.raw_markers is None else (unsharded.to(device=embedded.device) == IMAGE)
            )
            merged = splice_sharded_visual_features(
                merged,
                is_image,
                global_is_image,
                images.features,
                shard_start=seq_ctx.shard_start,
                expected_count=whole_image_count,
            )

        for marker, delimiter in (
            (IMAGE_START, images.image_start),
            (IMAGE_NEW_LINE, images.image_newline),
            (IMAGE_END, images.image_end),
        ):
            merged = torch.where(
                (local_types == marker).unsqueeze(-1),
                delimiter.to(device=merged.device, dtype=merged.dtype),
                merged,
            )
        return _linked(merged.unsqueeze(0), images)

    def forward(
        self,
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: MoELossContextDict | None = None,
    ) -> MoEModelOutputs:
        """Encode images, write them into ``inputs_embeds``, and run the text
        backbone."""
        if isinstance(seq_ctx, list):
            lang_seq_ctx: SequenceContext | list[SequenceContext] = [
                single.copy(inputs_embeds=self._prepare_llm_inputs(single)) for single in seq_ctx
            ]
        else:
            lang_seq_ctx = seq_ctx.copy(inputs_embeds=self._prepare_llm_inputs(seq_ctx))
        return self.language_model(lang_seq_ctx, loss_ctx)

    def _prepare_llm_inputs(self, seq_ctx: SequenceContext) -> torch.Tensor:
        assert seq_ctx.input_ids is not None, "the row of DeepSeek-V4.1 needs its token IDs"
        embedded = self.language_model.embed_tokens(seq_ctx.input_ids)
        images = self._encode_images(seq_ctx, seq_ctx.sequence_parallel_mesh)
        return self._merge_images(embedded, seq_ctx, images)
