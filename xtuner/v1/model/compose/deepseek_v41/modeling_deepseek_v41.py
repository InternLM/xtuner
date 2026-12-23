# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash vision-language model, see
docs/design/model/deepseek_v41_flash.md.

The model embeds the tokens of the row, the vision tower and the aligner turn the patches of its
images into features, the model writes them over the embeddings of the image spans, and the text
backbone runs on the result. The row keeps its token IDs next to the embeddings: the backbone
hashes them for Engram and lays its attention out from them, and it runs on ``inputs_embeds``
wherever a row carries them.

Under sequence parallelism the ranks of a group share the images of a row: each one encodes one run
of them, and they exchange what they made (:class:`_GatherImages`).
"""

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from typing_extensions import override

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import IMAGE, IMAGE_END, IMAGE_NEW_LINE, IMAGE_START
from xtuner.v1.model import TorchCompileOption
from xtuner.v1.model.moe.deepseek_v41 import DeepseekV41
from xtuner.v1.model.moe.moe import MoELossContextDict, MoEModelOutputs

from ..base import BaseComposeModel
from .deepseek_v41_config import DeepseekV41BaseConfig
from .modeling_aligner import AlignedImages
from .vision_utils import check_image_grid, image_shards, merged_tokens


class _GatherImages(torch.autograd.Function):
    """All-gather the ranks' features of their runs of the images of a row,
    padded to the same length.

    The backward is the transpose: the gradient of the features of every run is cut back into the
    parts of the ranks and reduce-scattered. The sum is made in float32 whatever the dtype of the
    features, as a safeguard that here changes no bit: the backbone writes every row of the
    features over the tokens of one rank, so one addend of each sum is not zero. A rank gets what
    the loss of every rank contributed to the tokens of its own run; with every rank encoding
    every image it got what its own loss contributed to the tokens of every image. Summed over
    the ranks, both are the gradient of the vision side, in another order.

    Not ``all_gather_stretch`` of the text backbone, which gathers the same way but pads to the
    capacity inside and reduce-scatters in the dtype of the gradient.
    """

    @staticmethod
    def forward(ctx, local: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
        stretches = [torch.empty_like(local) for _ in range(dist.get_world_size(group))]
        dist.all_gather(stretches, local.contiguous(), group=group)
        ctx.group = group
        return torch.cat(stretches, dim=0)

    @staticmethod
    def backward(ctx, gradient: torch.Tensor) -> tuple[torch.Tensor, None]:
        # The contributions of the ranks are summed in float32, whatever the dtype of the features.
        whole = gradient.float()
        size = whole.shape[0] // dist.get_world_size(ctx.group)
        reduced = torch.empty([size, *whole.shape[1:]], dtype=whole.dtype, device=whole.device)
        dist.reduce_scatter_tensor(reduced, whole.contiguous(), group=ctx.group)
        return reduced.to(gradient.dtype), None


def _linked(embedded: torch.Tensor, images: AlignedImages) -> torch.Tensor:
    """``embedded`` with every tensor of the vision side added as a zero.

    A row, or the stretch of one a rank holds under sequence parallelism, may read none of them. The zero keeps them in
    the graph all the same, so that the backward pass of the vision side runs wherever its parameters are, on every
    rank alike.
    """
    added = (
        images.features.sum()
        + images.image_start[:1].sum()
        + images.image_end[:1].sum()
        + images.image_newline[:1].sum()
    )
    return embedded + added * 0.0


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

    def _align_sharded(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor, sp_mesh: DeviceMesh
    ) -> AlignedImages:
        """Encode this rank's run of the images of the row, and gather the runs
        of every rank.

        The images are cut into one run of neighbouring images per rank of the sequence-parallel
        group, the run with the most patches as light as a cut can leave it. A rank runs the tower and
        the aligner on its run alone, a rank without an image on an empty patch, so that the ranks run
        the collectives of the vision side in the same order. The features of the runs are exchanged
        and put one after the other, which are the features of the whole row.

        Args:
            pixel_values (torch.Tensor): Pixel patches of every image of the row, whole on every rank,
                ``[patches, 3 * patch_size ** 2]``.
            image_grid_thw (torch.Tensor): ``[images, 3]`` rows: frames, patch rows and patch columns.
            sp_mesh (DeviceMesh): The mesh of the sequence-parallel group of the row.

        Returns:
            AlignedImages: The features of the image tokens of the whole row, in the order of the
            image tokens of the row, and the delimiters of the spans.
        """
        grids = check_image_grid(pixel_values.shape[0], image_grid_thw)
        shards = image_shards(grids, sp_mesh.size())
        first, last = shards[sp_mesh.get_local_rank()]
        if first < last:
            # The patches of the run only: the patches of the row may still lie on the CPU.
            start = sum(height * width for height, width in grids[:first])
            count = sum(height * width for height, width in grids[first:last])
            aligned = self._align(pixel_values[start : start + count], image_grid_thw[first:last])
        else:
            # No image in this run: the vision side runs on an empty patch all the same, and the
            # token it makes is dropped.
            aligned = self._align(*self._empty_image())
        tokens = merged_tokens(grids, self.multi_modal_projector.downsample_ratio)
        kept = [sum(tokens[start:stop]) for start, stop in shards]
        features = aligned.features[: sum(tokens[first:last])]
        # Every rank hands out the same number of tokens, so that the gather finds the run of a rank at
        # the same place on every rank; the padding is cut off again.
        capacity = max(kept)
        padding = features.new_zeros(capacity - features.shape[0], features.shape[1])
        gathered = _GatherImages.apply(torch.cat((features, padding)), sp_mesh.get_group())
        features = torch.cat([gathered[rank * capacity : rank * capacity + size] for rank, size in enumerate(kept)])
        return AlignedImages(features, aligned.image_start, aligned.image_end, aligned.image_newline)

    def _images(self, seq_ctx: SequenceContext) -> AlignedImages:
        """Encode the images of the row, or one empty patch when it has none.

        Args:
            seq_ctx (SequenceContext): The row. Every rank of a sequence-parallel group holds the
                images of the whole row: each one encodes a run of them and the ranks exchange what
                they made (:meth:`_align_sharded`), or every rank encodes all of them when the vision
                config turns the sharing off. A row without images runs an empty patch through the
                vision side on every rank. The collator gives a row with image spans its images; a
                row that marks image spans and carries none is refused by the merge, not filled with
                the features of the empty patch.

        Returns:
            AlignedImages: The features of the image tokens of the row, none for a row without
                images, and the embeddings of the delimiters of the image spans.
        """
        token_types = seq_ctx.raw_mm_token_type_ids
        if seq_ctx.pixel_values is None or seq_ctx.image_grid_thw is None:
            if seq_ctx.pixel_values is not None or seq_ctx.image_grid_thw is not None:
                raise ValueError("Images need both `pixel_values` and `image_grid_thw` on the row")
            # One empty patch: nothing reads it, and the vision side runs all the same, so that its
            # parameters are in the forward and the backward pass on every rank. Its features are
            # cut away, so that nothing can write them over the tokens of an image span.
            patches, grid = self._empty_image()
            aligned = self._align(patches, grid)
            aligned = AlignedImages(
                aligned.features[:0], aligned.image_start, aligned.image_end, aligned.image_newline
            )
        else:
            if token_types is None:
                raise ValueError("Images need `mm_token_type_ids` on the row")
            patches, grid = seq_ctx.pixel_values, seq_ctx.image_grid_thw
            sp_mesh = seq_ctx.sequence_parallel_mesh
            if (
                self.config.vision_config.shard_images_over_sequence_parallel
                and sp_mesh is not None
                and sp_mesh.size() > 1
            ):
                aligned = self._align_sharded(patches, grid, sp_mesh)
            else:
                aligned = self._align(patches, grid)
        return aligned

    def _merge_images(
        self, embedded: torch.Tensor, seq_ctx: SequenceContext, images: AlignedImages
    ) -> torch.Tensor:
        """Write what the vision side made of the images over the embeddings of
        the image spans.

        Args:
            embedded (torch.Tensor): Embeddings of the tokens of the caller's row, ``[1, sequence,
                hidden_size]``.
            seq_ctx (SequenceContext): Context of the caller's row. Under sequence parallelism it
                is the rank's shard: the tokens of its image spans are the same tokens as in the
                whole row, at the same positions.
            images (AlignedImages): Features of the image tokens of the whole row, and the
                embeddings of the span markers.

        Returns:
            torch.Tensor: The embeddings of the row with every image span filled in, the vision side
                added as a zero (see :func:`_linked`). A row without token types has no image span: its
                embeddings come back as they are, linked all the same.
        """
        types, raw_types = seq_ctx.mm_token_type_ids, seq_ctx.raw_mm_token_type_ids
        if types is None or raw_types is None:
            return _linked(embedded, images)
        types, raw_types = types[0], raw_types[0]
        # Where the tokens of this row (this shard) sit among the image tokens of the whole row.
        whole_image = torch.nonzero(raw_types == IMAGE).flatten()
        if images.features.shape[0] != whole_image.numel():
            raise ValueError(
                f"The row marks {whole_image.numel()} image tokens in `mm_token_type_ids`, the images "
                f"of the row make {images.features.shape[0]}"
            )
        image_index = torch.zeros(raw_types.shape, dtype=torch.long, device=raw_types.device)
        image_index[whole_image] = torch.arange(whole_image.numel(), device=raw_types.device)
        local_image = torch.nonzero(types == IMAGE).flatten()
        # The aligner may hand out its features in another dtype than the token embeddings, e.g.
        # float32 features under a bfloat16 embedding table.
        features = images.features[image_index[local_image + seq_ctx.shard_start]].to(embedded.dtype)
        merged = embedded[0].index_copy(0, local_image, features)
        delimiters = (
            (IMAGE_START, images.image_start),
            (IMAGE_NEW_LINE, images.image_newline),
            (IMAGE_END, images.image_end),
        )
        for marker, delimiter in delimiters:
            # Picked token by token: a boolean index would ask the device how many tokens carry the
            # marker, and the host would wait for the answer.
            merged = torch.where((types == marker).unsqueeze(-1), delimiter.to(merged.dtype), merged)
        return _linked(merged, images).unsqueeze(0)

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
        """Run the vision side, write what it made over the embeddings of the
        image spans, then run the text backbone.

        Args:
            seq_ctx (SequenceContext | list[SequenceContext]): The packed row, with its token IDs.
            loss_ctx (MoELossContextDict | None): What the loss of the row reads.

        Returns:
            MoEModelOutputs: The outputs of the text backbone.
        """
        if isinstance(seq_ctx, list):
            raise NotImplementedError("DeepSeek-V4.1 does not support intra-layer micro-batches yet")
        assert isinstance(seq_ctx, SequenceContext)
        # The row keeps its token IDs: the backbone hashes them for Engram and lays its attention
        # out from them. What it runs on is the embeddings of the row with the images written in.
        assert seq_ctx.input_ids is not None, "the row of DeepSeek-V4.1 needs its token IDs"
        embedded = self.language_model.embed_tokens(seq_ctx.input_ids)
        embedded = self._merge_images(embedded, seq_ctx, self._images(seq_ctx))
        return self.language_model(seq_ctx.copy(inputs_embeds=embedded), loss_ctx)
