# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash vision-language model, see
docs/design/model/deepseek_v41_flash.md.

An image never reaches the text backbone as tokens. The vision tower and the aligner turn its
patches into features, and the backbone writes them over the embeddings of its image spans itself
(:meth:`xtuner.v1.model.moe.deepseek_v41.DeepseekV41.forward`): it needs the token IDs of the row
for Engram and for the layout of its attention, so this model cannot hand it ``inputs_embeds`` the
way the other vision-language models of XTuner do.
"""

import torch
from typing_extensions import override

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import IMAGE
from xtuner.v1.model import TorchCompileOption
from xtuner.v1.model.moe.deepseek_v41 import DeepseekV41, ImageEmbeddings
from xtuner.v1.model.moe.moe import MoELossContextDict, MoEModelOutputs

from ..base import BaseComposeModel
from .deepseek_v41_config import DeepseekV41BaseConfig
from .modeling_aligner import AlignedImages


class DeepseekV41ForConditionalGeneration(BaseComposeModel):
    """The vision tower, the aligner and the text backbone of DeepSeek-V4.1."""

    config: DeepseekV41BaseConfig
    language_model: DeepseekV41

    @property
    @override
    def default_compile_cfg(self) -> dict[str, TorchCompileOption]:
        # The text backbone runs eagerly; the vision tower compiles its blocks on its own.
        return {}

    def _align(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> AlignedImages:
        """Encode the patches of the images of a row and merge them into
        tokens.

        Args:
            pixel_values (torch.Tensor): Pixel patches of every image, ``[patches, 3 * patch_size ** 2]``.
            image_grid_thw (torch.Tensor): ``[images, 3]`` rows: frames, patch rows and patch columns.

        Returns:
            AlignedImages: The features of the image tokens, ``[tokens, hidden_size]``, image by image
            and in reading order inside every image, and the delimiters of the spans.
        """
        return self.multi_modal_projector(self.vision_tower(pixel_values, image_grid_thw), image_grid_thw)

    def get_visual_features(self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor) -> torch.Tensor:
        """Features of the image tokens of a row, ``[tokens, hidden_size]``, in
        the order of the image tokens of the row.

        Args:
            pixel_values (torch.Tensor): Pixel patches of every image, ``[patches, 3 * patch_size ** 2]``.
            image_grid_thw (torch.Tensor): ``[images, 3]`` rows: frames, patch rows and patch columns.

        Returns:
            torch.Tensor: The features of the image tokens, ``[tokens, hidden_size]``.
        """
        return self._align(pixel_values, image_grid_thw).features

    def _image_embeddings(self, seq_ctx: SequenceContext) -> ImageEmbeddings:
        """Encode the images of the row, or one empty patch when it has none.

        Args:
            seq_ctx (SequenceContext): The row. Under sequence parallelism every rank holds the
                images of the whole row and encodes all of them, so that the ranks run the same
                collectives in the same order; the backbone takes what the tokens of its own
                stretch read. The collator gives a row with image spans its images; nothing here
                tells a row apart that marks image spans and carries none.

        Returns:
            ImageEmbeddings: The features of the image tokens of the row and the embeddings of the
            delimiters of the image spans.
        """
        token_types = seq_ctx.raw_mm_token_type_ids
        if seq_ctx.pixel_values is None or seq_ctx.image_grid_thw is None:
            if seq_ctx.pixel_values is not None or seq_ctx.image_grid_thw is not None:
                raise ValueError("Images need both `pixel_values` and `image_grid_thw` on the row")
            # One empty patch: nothing reads it, and the vision side runs all the same, so that its
            # parameters are in the forward and the backward pass on every rank.
            patches, grid = self._empty_image()
        else:
            if token_types is None:
                raise ValueError("Images need `mm_token_type_ids` on the row")
            patches, grid = seq_ctx.pixel_values, seq_ctx.image_grid_thw
        aligned = self._align(patches, grid)
        if token_types is not None and seq_ctx.image_grid_thw is not None:
            # One wait of the host for the device a step, on rows with images: the count has to be
            # known before the backbone writes the features over the tokens they belong to.
            image_tokens = int((token_types == IMAGE).sum().item())
            if aligned.features.shape[0] != image_tokens:
                raise ValueError(
                    f"The images of the row make {aligned.features.shape[0]} tokens, `mm_token_type_ids` marks "
                    f"{image_tokens}"
                )
        # The delimiters are read in the forward of the aligner, which hands them out whole.
        return ImageEmbeddings(
            features=aligned.features,
            image_start=aligned.image_start,
            image_end=aligned.image_end,
            image_newline=aligned.image_newline,
        )

    def _empty_image(self) -> tuple[torch.Tensor, torch.Tensor]:
        """One patch of zeros: nothing reads it.

        The vision side runs on a row without images all the same, so that its parameters are in
        the forward and the backward pass on every rank.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: The patch, ``[1, 3 * patch_size ** 2]``, and its grid,
            ``[[1, 1, 1]]``.
        """
        patch_embed = self.vision_tower.patch_embed.proj
        size = patch_embed.weight.shape[1]
        return (
            torch.zeros(1, size, device=patch_embed.weight.device, dtype=patch_embed.weight.dtype),
            torch.ones(1, 3, dtype=torch.long, device=patch_embed.weight.device),
        )

    def forward(
        self,
        seq_ctx: SequenceContext | list[SequenceContext],
        loss_ctx: MoELossContextDict | None = None,
    ) -> MoEModelOutputs:
        """Run the vision side, then the text backbone.

        Args:
            seq_ctx (SequenceContext | list[SequenceContext]): The packed row.
            loss_ctx (MoELossContextDict | None): What the loss of the row reads.

        Returns:
            MoEModelOutputs: The outputs of the text backbone.
        """
        if isinstance(seq_ctx, list):
            raise NotImplementedError("DeepSeek-V4.1 does not support intra-layer micro-batches yet")
        assert isinstance(seq_ctx, SequenceContext)
        return self.language_model(seq_ctx, loss_ctx, images=self._image_embeddings(seq_ctx))
