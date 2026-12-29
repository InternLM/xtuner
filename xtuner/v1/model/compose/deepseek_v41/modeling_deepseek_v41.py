# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash vision-language model.

The model embeds the tokens of the row, encodes and merges the images with Layer 7's
``encode_aligned_images`` (backed by Layer 1's ``ImageFrameSharder`` over sequence parallelism),
writes features and learned delimiters over the image spans described by Layer 6's
``V41ImageMarkersExtra``, and runs the text backbone on ``inputs_embeds`` with ``input_ids`` kept
intact for Engram hashing and CSA² layout.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from typing_extensions import override

from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    V41ImageMarkersExtra,
)
from xtuner.v1.model import TorchCompileOption
from xtuner.v1.model.moe.deepseek_v41 import DeepseekV41
from xtuner.v1.model.moe.moe import MoELossContextDict, MoEModelOutputs

from ..base import BaseComposeModel
from .deepseek_v41_config import DeepseekV41BaseConfig
from .modeling_aligner import AlignedImages, DeepseekV41Aligner
from .modeling_vision import DeepseekV41VisionModel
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
    language_model: DeepseekV41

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

    @override
    def _write_hf_index(self, hf_dir: Path, weight_map: Mapping[str, str]) -> None:
        # 复用文本主干的导出配置对齐（量化声明与 DSpark 阶段数跟随合并后的权重索引）。
        self.language_model._write_hf_index(hf_dir, weight_map)

    @override
    def save_hf(
        self, hf_dir: Path | str, save_dtype: torch.dtype = torch.bfloat16, safetensors_prefix: str = "model"
    ) -> None:
        super().save_hf(hf_dir, save_dtype, safetensors_prefix)
        # BaseComposeModel.save_hf 逐塔写文件并合并索引但不重算 config.json；此处统一对齐导出配置与索引。
        hf_dir = Path(hf_dir)
        if not dist.is_initialized() or dist.get_rank() == 0:
            weight_map = json.loads((hf_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))[
                "weight_map"
            ]
            if self._hf_path is not None or self.config.hf_config is not None:
                self._write_hf_index_and_config(hf_dir, weight_map)
            else:
                self._write_hf_index(hf_dir, weight_map)
        if dist.is_initialized():
            dist.barrier()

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
            if images.features.shape[0] > 0 or (
                seq_ctx.mm_token_type_ids is not None
                and bool((seq_ctx.mm_token_type_ids > ModalityId.TEXT).any().item())
            ):
                raise ValueError(
                    "Images and image spans in mm_token_type_ids need `v41_image_markers` in SequenceContext extras"
                )
            return _linked(embedded, images)
        markers = extra.markers.reshape(-1)
        unsharded = extra.unsharded_markers.reshape(-1)

        if markers.shape[0] != embedded.shape[1]:
            raise ValueError(f"`v41_image_markers` length {markers.shape[0]} != token length {embedded.shape[1]}")

        whole_image_count = int((unsharded == IMAGE).sum().item())
        if whole_image_count > 0 and seq_ctx.mm_token_type_ids is None:
            raise ValueError("Images need mm_token_type_ids on the row")
        if images.features.shape[0] != whole_image_count:
            raise ValueError(
                f"The row marks {whole_image_count} image tokens in v41_image_markers / mm_token_type_ids, "
                f"the images of the row make {images.features.shape[0]}"
            )

        local_types = markers.to(device=embedded.device)
        global_cum = (unsharded.to(device=embedded.device) == IMAGE).long().cumsum(dim=0)
        local_image = torch.nonzero(local_types == IMAGE, as_tuple=True)[0]
        positions = seq_ctx.shard_start + local_image
        feature_indices = global_cum[positions] - 1
        features = images.features[feature_indices].to(device=embedded.device, dtype=embedded.dtype)
        merged = embedded[0].index_copy(0, local_image, features)

        for marker, delimiter in (
            (IMAGE_START, images.image_start),
            (IMAGE_NEW_LINE, images.image_newline),
            (IMAGE_END, images.image_end),
        ):
            merged = torch.where((local_types == marker).unsqueeze(-1), delimiter.to(merged.dtype), merged)
        return _linked(merged.unsqueeze(0), images)

    def forward(
        self,
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: MoELossContextDict | None = None,
    ) -> MoEModelOutputs:
        """Encode images, write them into ``inputs_embeds``, and run the text
        backbone."""
        if isinstance(seq_ctx, list):
            raise NotImplementedError("DeepSeek-V4.1 does not support intra-layer micro-batches")
        assert seq_ctx.input_ids is not None, "the row of DeepSeek-V4.1 needs its token IDs"
        embedded = self.language_model.embed_tokens(seq_ctx.input_ids)
        images = self._encode_images(seq_ctx, seq_ctx.sequence_parallel_mesh)
        inputs_embeds = self._merge_images(embedded, seq_ctx, images)
        return self.language_model(seq_ctx.copy(inputs_embeds=inputs_embeds), loss_ctx)
