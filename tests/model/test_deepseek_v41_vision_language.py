# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 vision-language model: what an image span becomes in the text
backbone, the router bias of the image tokens, the checkpoint names, the row
under sequence parallelism, and the whole model with images against the
AutoModel recipes.

The comparison with the AutoModel recipes needs a source checkout of AutoModel in
``XTUNER_TEST_AUTOMODEL_DIR`` and skips when that is not importable.
"""

import json
import math
import os
import subprocess
import sys
import unittest
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from xtuner._testing import DeterministicDDPTestCase
from xtuner._testing.deepseek_v41_automodel import automodel_deepseek_v41_available, load_automodel_deepseek_v41
from xtuner._testing.deepseek_v41_checkpoint import RELEASED_TEXT, tiny_tokenizer
from xtuner._testing.deepseek_v41_torch_moe import torch_moe_path
from xtuner._testing.deepseek_v41_vision_checkpoint import released_vision_raw
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    TEXT,
    image_span,
)
from xtuner.v1.model.compose.deepseek_v41 import (
    DeepseekV41AlignerConfig,
    DeepseekV41BaseConfig,
    modeling_aligner,
    modeling_deepseek_v41,
    modeling_vision,
)
from xtuner.v1.model.compose.deepseek_v41.modeling_aligner import AlignedImages
from xtuner.v1.model.compose.deepseek_v41.modeling_vision import DeepseekV41VisionBlock
from xtuner.v1.model.moe.deepseek_v41 import DeepseekV41, DeepseekV41Config
from xtuner.v1.module.decoder_layer.deepseek_v41.engram import EngramConfig, compressed_token_map
from xtuner.v1.utils.compile import is_compiled_function
from xtuner.v1.utils.test_utils import init_data_mesh

from .test_deepseek_v41_reference_parity import (
    ENGRAM_TEXT,
    GRADIENT_MAX_RELATIVE_L2,
    GRADIENT_NORM_FLOOR,
    build_xtuner,
    check_gradients,
    check_logits,
    load_released,
    real_token_loss,
    relative_l2,
    released_state,
    text_config,
    tiny_xtuner_config,
)
from .test_deepseek_v41_sequence_parallel import (
    GPU_GRADIENT_ABSOLUTE,
    GPU_GRADIENT_COSINE,
    GPU_GRADIENT_NORM_FLOOR,
    GPU_GRADIENT_RELATIVE,
    GPU_LOSS_RTOL,
    LOGITS_ATOL,
    LOGITS_RTOL,
    LOSS_ATOL,
    LOSS_RTOL,
    _compare,
)
from .test_deepseek_v41_vision import (
    FORWARD_TOLERANCE,
    GRIDS,
    VISION,
    grid_thw,
    load_on_cpu,
    patches,
    save_on_cpu,
    vision_config,
)


# The forward of a vision block as it was before any model was built in this process: this module
# is imported at the collection, before any test builds one. Building a model with a compile
# configuration replaces the forward of a compiled module on its class (`BaseModel._compile_overwrite`).
EAGER_BLOCK_FORWARD = DeepseekV41VisionBlock.forward
# The image token is the last ID of the vocabulary, which the text pieces never draw: 63 of the
# tiny vocabulary, 8 of the nine-token vocabulary of the Engram tests.
IMAGE_TOKENS = {False: 63, True: 8}
# What each delimiter is filled with in the tests of the merge.
DELIMITER_VALUES = {IMAGE_START: -1.0, IMAGE_NEW_LINE: -2.0, IMAGE_END: -3.0}
# A document with two images: the first has patch rows that are no multiple of the merge ratio.
WITH_TWO_IMAGES = [("text", 3), ("image", *GRIDS[0]), ("text", 2), ("image", *GRIDS[1]), ("text", 4)]
# Packed rows of three documents with two images. In the first every document starts on a compression
# boundary of the tiny schedule (lengths 10, 22 and 5); in the second the third one starts off it.
ALIGNED_DOCUMENTS = [
    [("text", 2), ("image", *GRIDS[1])],
    [("text", 3), ("image", *GRIDS[0]), ("text", 2)],
    [("text", 5)],
]
MISALIGNED_DOCUMENTS = [
    [("text", 2), ("image", *GRIDS[1])],
    [("text", 3), ("image", *GRIDS[0]), ("text", 1)],
    [("text", 7)],
]
VISION_PARTS = ("vision_tower", "multi_modal_projector")
VISION_PARAMETERS = ("model.vision.", "model.aligner.", "model.image_start", "model.image_end", "model.image_newline")


def vision_language_config(
    text: DeepseekV41Config | None = None, *, fully_shard: bool = False, **vision
) -> DeepseekV41BaseConfig:
    """The small vision tower and aligner of the vision tests on a tiny text
    backbone.

    Args:
        text (DeepseekV41Config | None): The text backbone; the tiny one without Engram if not given.
        fully_shard (bool): Shard the tower and the aligner in ``fully_shard``.
        **vision (Any): What the tower is built with beyond the vision tests' small dimensions.
    """
    text = tiny_xtuner_config() if text is None else text
    return DeepseekV41BaseConfig(
        vision_config=vision_config(fully_shard=fully_shard, **vision),
        projector_config=DeepseekV41AlignerConfig(
            vision_hidden_size=VISION["hidden_size"],
            downsample_ratio=VISION["downsample_ratio"],
            out_hidden_size=text.hidden_size,
            fully_shard=fully_shard,
        ),
        text_config=text,
    )


def build(config: DeepseekV41BaseConfig | None = None):
    return build_xtuner(vision_language_config() if config is None else config)


def engram_text_config(**overrides) -> DeepseekV41Config:
    """The tiny backbone with Engram, the one the parity tests build in
    ``pair``: the Engram of ``ENGRAM_TEXT``, on XTuner's fields."""
    tokenizer = tiny_tokenizer()
    return tiny_xtuner_config(
        vocab_size=ENGRAM_TEXT["vocab_size"],
        engram=EngramConfig(
            layer_ids=ENGRAM_TEXT["engram_layer_ids"],
            num_embeddings=ENGRAM_TEXT["engram_num_embeddings"],
            max_ngram_size=ENGRAM_TEXT["engram_max_ngram_size"],
            vocab_size=ENGRAM_TEXT["engram_vocab_size"],
            n_heads=ENGRAM_TEXT["engram_n_heads"],
            head_dim=ENGRAM_TEXT["engram_head_dim"],
            pad_token_id=ENGRAM_TEXT["engram_pad_token_id"],
            compressed_vocab_size=ENGRAM_TEXT["engram_compressed_vocab_size"],
            token_map=list(compressed_token_map(tokenizer)[0]),
        ),
        **overrides,
    )


def image_row(documents, *, with_engram=False, seed=0, padding=0):
    """One packed row out of documents of text tokens and images.

    Args:
        documents (list[list]): One list per document, of ``("text", tokens)`` and ``("image", rows,
            columns)``; rows and columns are the patch grid of the image in the vision tower. Every
            token of an image span carries the image token.
        with_engram (bool): The nine-token vocabulary of the Engram tests, whose image token is 8.
        seed (int): Seed of the text tokens.
        padding (int): Padding tokens added to the last document.

    Returns:
        SequenceContext: The row, with its token types, its pixel patches and their grids.
    """
    image_id = IMAGE_TOKENS[with_engram]
    generator = torch.Generator().manual_seed(seed)
    ids, types, grids, pixels, lengths = [], [], [], [], []
    for document in documents:
        start = len(ids)
        for piece in document:
            if piece[0] == "text":
                tokens = torch.randint(0, image_id, (piece[1],), generator=generator).tolist()
                ids.extend(tokens)
                types.extend([TEXT] * len(tokens))
                continue
            _, rows, columns = piece
            ratio = VISION["downsample_ratio"]
            span_ids, span_types = image_span(-(-rows // ratio), -(-columns // ratio), image_id)
            ids.extend(span_ids)
            types.extend(span_types)
            grids.append((rows, columns))
            pixels.append(patches(rows, columns, seed=len(pixels)))
        lengths.append(len(ids) - start)
    ids.extend([2] * padding)
    types.extend([TEXT] * padding)
    segments = [*lengths[:-1], lengths[-1] + padding]
    cu_seq_lens = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
    return SequenceContext(
        input_ids=torch.tensor([ids]),
        cu_seq_lens_q=cu_seq_lens,
        cu_seq_lens_k=cu_seq_lens,
        cu_seq_lens_q_cpu=cu_seq_lens,
        max_length_q=max(segments),
        max_length_k=max(segments),
        num_padding=padding,
        device="cpu",
        mm_token_type_ids=torch.tensor([types]),
        pixel_values=torch.cat(pixels) if pixels else None,
        image_grid_thw=grid_thw(*grids) if grids else None,
    )


def crafted_images(ctx, width):
    """What the vision side is said to have made of the images of a row: one row of consecutive
    numbers per image token, and one value per delimiter."""
    tokens = int((ctx.mm_token_type_ids == IMAGE).sum())
    delimiters = {name: torch.full((width,), value) for name, value in DELIMITER_VALUES.items()}
    return AlignedImages(
        features=torch.arange(tokens * width, dtype=torch.float32).view(tokens, width),
        image_start=delimiters[IMAGE_START],
        image_end=delimiters[IMAGE_END],
        image_newline=delimiters[IMAGE_NEW_LINE],
    )


def xtuner_logits(model, ctx):
    with torch_moe_path():
        return model(ctx, None).logits


def released_tensors(model):
    """The tensors of a vision-language model under their released names, stored the way the release
    stores them: bfloat16, except the two router biases, which stay float32."""
    released = {}
    for part_name in ("vision_tower", "multi_modal_projector", "language_model"):
        part = getattr(model, part_name)
        for name, tensor in part.state_dict().items():
            if name.startswith("engram_hash."):
                continue
            keys = part.to_hf_key_list(name)
            for key, piece in zip(keys, tensor.chunk(len(keys), dim=0), strict=True):
                stored = piece if "e_score_correction_bias" in name else piece.to(torch.bfloat16)
                released[key] = stored.detach().clone().contiguous()
    return released


def write_checkpoint(model, directory, without=()):
    """A checkpoint directory of the whole tiny model: the released ``config.json``, a tokenizer and
    the released tensors."""
    directory.mkdir(parents=True)
    text = RELEASED_TEXT | {"vocab_size": model.config.text_config.vocab_size}
    config = released_vision_raw(VISION, model.config.text_config.hidden_size) | {
        "pad_token_id": 2,
        "eos_token_id": 1,
        "text_config": text,
    }
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tiny_tokenizer().save_pretrained(directory)
    tensors = {key: value for key, value in released_tensors(model).items() if key not in without}
    save_file(tensors, directory / "model.safetensors")
    return directory


# --------------------------------------------------------------------------- the blocks stay eager


@pytest.fixture(scope="module", autouse=True)
def eager_vision_blocks():
    """Compare the eager blocks of the vision tower, whatever was built before.

    torch.compile is process-wide: a model built by another module of the test session may have
    replaced the eager forward with a compiled one on the class. A compiled block rounds differently
    from the eager one (1e-7 to 2e-7 relative on the features), which is nothing in a forward and
    can be more than the rule allows in a gradient that cancels. No model built in this module
    turns torch.compile on, and the forward is put back should another module have compiled it.
    """
    assert not is_compiled_function(EAGER_BLOCK_FORWARD), "a vision block was compiled before this module was imported"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(DeepseekV41VisionBlock, "forward", EAGER_BLOCK_FORWARD)
        yield


# --------------------------------------------------------------------------- what an image span becomes


class TestImageSpans:
    """The merge of :meth:`DeepseekV41ForConditionalGeneration._merge_images`,
    on the whole row and on a stretch of it."""

    def test_the_features_are_written_over_the_image_tokens_and_the_markers(self):
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        types = ctx.mm_token_type_ids[0]
        hidden = torch.randn(1, types.numel(), model.config.text_config.hidden_size)
        untouched = hidden.clone()
        merged = model._merge_images(hidden, ctx, crafted_images(ctx, hidden.shape[-1]))[0]
        tokens = int((types == IMAGE).sum())
        expected = torch.arange(tokens * hidden.shape[-1], dtype=torch.float32).view(tokens, hidden.shape[-1])
        # The image tokens take the features, image by image and in reading order.
        torch.testing.assert_close(merged[types == IMAGE], expected, rtol=0, atol=0)
        for marker, value in DELIMITER_VALUES.items():
            assert (merged[types == marker] == value).all(), marker
        torch.testing.assert_close(merged[types == TEXT], hidden[0, types == TEXT], rtol=0, atol=0)
        torch.testing.assert_close(hidden, untouched, rtol=0, atol=0)

    def test_the_features_take_the_dtype_of_the_token_embeddings(self):
        """A bfloat16 embedding table with float32 features: the mix the vision side hands out when
        the aligner keeps float32 parameters."""
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        types = ctx.mm_token_type_ids[0]
        hidden = torch.randn(1, types.numel(), model.config.text_config.hidden_size, dtype=torch.bfloat16)
        merged = model._merge_images(hidden, ctx, crafted_images(ctx, hidden.shape[-1]))[0]
        assert merged.dtype == torch.bfloat16
        tokens = int((types == IMAGE).sum())
        expected = torch.arange(tokens * hidden.shape[-1], dtype=torch.float32)
        torch.testing.assert_close(
            merged[types == IMAGE], expected.view(tokens, -1).to(torch.bfloat16), rtol=0, atol=0
        )

    def test_a_row_that_marks_an_image_span_but_carries_no_images_is_refused(self):
        model = build()
        ctx = image_row([WITH_TWO_IMAGES]).copy(pixel_values=None, image_grid_thw=None)
        with pytest.raises(ValueError, match="image tokens"):
            model(ctx, None)
        # A row without image spans needs nothing: the empty patch runs, nothing is written over it.
        with torch_moe_path():
            logits = model(image_row([[("text", 8)]]), None).logits
        assert torch.isfinite(logits).all()

    @pytest.mark.parametrize("start, length", [(0, 10), (10, 14), (24, 10), (30, 4)])
    def test_a_stretch_of_the_row_takes_the_features_of_its_own_tokens(self, start, length):
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        types = ctx.mm_token_type_ids
        hidden = torch.randn(1, types.shape[1], model.config.text_config.hidden_size)
        images = crafted_images(ctx, hidden.shape[-1])
        whole = model._merge_images(hidden, ctx, images)
        # The stretch of one sequence-parallel rank, padded with text tokens the way the split of a
        # row pads it; the last stretch holds no image token.
        padding = 3
        stretch = SequenceContext(
            input_ids=F.pad(ctx.input_ids[:, start : start + length], (0, padding), value=2),
            cu_seq_lens_q=ctx.cu_seq_lens_q,
            cu_seq_lens_k=ctx.cu_seq_lens_k,
            max_length_q=int(ctx.cu_seq_lens_q[-1]),
            max_length_k=int(ctx.cu_seq_lens_q[-1]),
            device="cpu",
            mm_token_type_ids=F.pad(types[:, start : start + length], (0, padding), value=0),
            raw_mm_token_type_ids=types,
            shard_start=start,
        )
        stretched = F.pad(hidden[:, start : start + length], (0, 0, 0, padding))
        merged = model._merge_images(stretched, stretch, images)
        torch.testing.assert_close(merged[:, :length], whole[:, start : start + length], rtol=0, atol=0)
        torch.testing.assert_close(merged[:, length:], stretched[:, length:], rtol=0, atol=0)

    def test_a_row_without_images_runs_the_text_unchanged_and_the_vision_side_all_the_same(self):
        model = build()
        text = build_xtuner(tiny_xtuner_config())
        missing, unexpected = text.load_state_dict(model.language_model.state_dict(), strict=False)
        assert not missing
        assert sorted(unexpected) == [f"layers.{layer}.gate.router.e_score_correction_bias_vl" for layer in range(6)]
        # A row without images reads the same text, bit for bit: the image span mask is empty and
        # the vision side adds exactly zero.
        for documents, padding in (([[("text", 12)]], 0), ([[("text", 4)], [("text", 5)]], 3)):
            ctx = image_row(documents, padding=padding)
            assert torch.equal(xtuner_logits(model, ctx), xtuner_logits(text, ctx))
            without_types = ctx.copy(mm_token_type_ids=None)
            assert torch.equal(xtuner_logits(model, without_types), xtuner_logits(text, without_types))
        model.train()
        ctx = image_row([[("text", 12)]])
        xtuner_logits(model, ctx).square().mean().backward()
        # The vision side is in the backward pass: every parameter has a gradient, and it is zero.
        for part in VISION_PARTS:
            for name, parameter in getattr(model, part).named_parameters():
                assert parameter.grad is not None, name
                assert not parameter.grad.any(), name

    def test_a_stretch_that_reads_no_image_keeps_the_vision_side_in_the_backward_pass(self):
        model = build()
        ctx = image_row([[("text", 4), ("image", *GRIDS[1]), ("text", 6)]])
        images = model._images(ctx)
        # The six tokens after the image span: no image token and no marker.
        stretch = SequenceContext(
            input_ids=ctx.input_ids[:, 12:],
            cu_seq_lens_q=ctx.cu_seq_lens_q,
            cu_seq_lens_k=ctx.cu_seq_lens_k,
            max_length_q=int(ctx.cu_seq_lens_q[-1]),
            max_length_k=int(ctx.cu_seq_lens_q[-1]),
            device="cpu",
            mm_token_type_ids=ctx.mm_token_type_ids[:, 12:],
            raw_mm_token_type_ids=ctx.mm_token_type_ids,
            shard_start=12,
        )
        hidden = torch.randn(1, 6, model.config.text_config.hidden_size, requires_grad=True)
        model._merge_images(hidden, stretch, images).sum().backward()
        # Every parameter of the vision side has a gradient, and each is zero.
        for part in VISION_PARTS:
            for name, parameter in getattr(model, part).named_parameters():
                assert parameter.grad is not None, name
                assert not parameter.grad.any(), name

    def test_the_loss_reaches_the_vision_side_through_the_image_tokens(self):
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        ctx.pixel_values.requires_grad_()
        xtuner_logits(model, ctx).square().mean().backward()
        assert ctx.pixel_values.grad is not None and ctx.pixel_values.grad.abs().sum() > 0
        for part in VISION_PARTS:
            gradients = [parameter.grad for parameter in getattr(model, part).parameters()]
            assert all(gradient is not None for gradient in gradients), part
            assert sum(float(gradient.abs().sum()) for gradient in gradients) > 0, part
        for name in ("image_start", "image_end", "image_newline"):
            assert getattr(model.multi_modal_projector, name).grad.abs().sum() > 0, name

    @pytest.mark.parametrize("larger_behind", [True, False])
    def test_a_span_that_does_not_match_its_images_is_refused(self, larger_behind):
        model = build()
        larger = image_row([[("text", 2), ("image", *GRIDS[0])]])
        smaller = image_row([[("text", 2), ("image", *GRIDS[1])]])
        # The patches and the grid of one image behind the span of the other.
        span, images = (smaller, larger) if larger_behind else (larger, smaller)
        ctx = span.copy(pixel_values=images.pixel_values, image_grid_thw=images.image_grid_thw)
        with pytest.raises(ValueError, match="mm_token_type_ids"):
            model(ctx, None)

    def test_images_without_token_types_are_refused(self):
        model = build()
        ctx = image_row([[("text", 2), ("image", *GRIDS[1])]]).copy(mm_token_type_ids=None)
        with pytest.raises(ValueError, match="mm_token_type_ids"):
            model(ctx, None)

    def test_image_spans_without_images_are_refused(self):
        """The backbone with images on, given a row with an image span and
        nothing to fill it with."""
        model = build()
        with pytest.raises(ValueError, match="images"):
            model.language_model(image_row([[("text", 2), ("image", *GRIDS[1])]]), None)
        # A row without image spans needs nothing.
        ctx = image_row([[("text", 8)]])
        with torch_moe_path():
            model.language_model(ctx, None)

    def test_the_backbone_runs_on_the_embeddings_of_a_row_that_also_carries_its_token_ids(self):
        """What the vision-language model hands over: the row with its token IDs and, next to them,
        the embeddings with the images written in. The embeddings are what the stack runs on."""
        model = build_xtuner(tiny_xtuner_config(vision_enabled=True))
        ctx = image_row([[("text", 8)]])
        embeddings = torch.randn(1, 8, model.config.hidden_size)
        with torch_moe_path():
            first = model(ctx.copy(inputs_embeds=embeddings), None).logits
            second = model(ctx.copy(inputs_embeds=torch.randn_like(embeddings)), None).logits
            from_ids = model(ctx, None).logits
        assert not torch.equal(first, second)
        assert not torch.equal(first, from_ids) and not torch.equal(second, from_ids)

    def test_the_backbone_gets_the_row_with_its_token_ids_next_to_its_embeddings(self, monkeypatch):
        """The model hands the backbone the row as it is, token IDs and the types of the whole row
        included, with the embeddings written in."""
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        seen = {}

        def spy(seq_ctx, loss_ctx, return_router_logits=False):
            seen["ids"], seen["embeddings"], seen["raw_types"] = (
                seq_ctx.input_ids,
                seq_ctx.inputs_embeds,
                seq_ctx.raw_mm_token_type_ids,
            )
            return DeepseekV41.forward(model.language_model, seq_ctx, loss_ctx, return_router_logits)

        monkeypatch.setattr(model.language_model, "forward", spy)
        with torch_moe_path():
            model(ctx, None)
        assert seen["ids"] is ctx.input_ids and seen["raw_types"] is ctx.mm_token_type_ids
        assert seen["embeddings"].shape == (*ctx.input_ids.shape, model.config.text_config.hidden_size)

    @pytest.mark.parametrize("packed", [False, True])
    def test_an_image_span_ends_every_n_gram(self, packed):
        """The text after an image hashes its n-grams as if the image were not there: nothing looks
        back through it, and its own tokens take no row."""
        model = build_xtuner(engram_text_config(vision_enabled=True))
        if packed:
            # The second document starts off a compression boundary.
            with_image = image_row(
                [[("text", 3), ("image", 4, 4), ("text", 4)], [("text", 2), ("image", 5, 7), ("text", 2)]],
                with_engram=True,
            )
            without = image_row([[("text", 3)], [("text", 4)], [("text", 2)], [("text", 2)]], with_engram=True)
        else:
            with_image = image_row([[("text", 3), ("image", 4, 4), ("text", 4)]], with_engram=True)
            without = image_row([[("text", 3)], [("text", 4)]], with_engram=True)
        state = model._row_state(with_image, None).engram_hash_ids[0]
        types = with_image.mm_token_type_ids[0]
        expected = model._row_state(without, None).engram_hash_ids[0, without.mm_token_type_ids[0] == TEXT]
        torch.testing.assert_close(state[types == TEXT], expected, rtol=0, atol=0)


# --------------------------------------------------------------------------- the grid of the row


class TestReadingTheGrid:
    """The patch grids of a row are read on the host, once, and the empty patch
    has the shape of a patch of the data."""

    def test_the_tower_and_the_aligner_read_a_copy_of_the_grid_on_the_host(self, monkeypatch):
        """The grid of a row may lie on the device, and reading it there makes the host wait. The
        model reads it once; the tower and the aligner read the copy it made on the host."""
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        modules = (modeling_deepseek_v41, modeling_vision, modeling_aligner)
        read = []
        for module in modules:
            original = module.check_image_grid

            def check(num_patches, grid_thw, _read=read, _original=original):
                _read.append(grid_thw)
                return _original(num_patches, grid_thw)

            monkeypatch.setattr(module, "check_image_grid", check)
        with torch_moe_path():
            model(ctx, None)
        # Once in the model, then in the tower and in the aligner.
        assert len(read) == 3 and read[0] is ctx.image_grid_thw
        assert all(grid is not ctx.image_grid_thw and grid.device.type == "cpu" for grid in read[1:])
        torch.testing.assert_close(read[1], ctx.image_grid_thw)

    def test_the_empty_image_is_one_patch_of_the_shape_the_data_makes(self):
        """A row without images runs one empty patch through the vision side: shaped like a patch
        of the data, with its grid on the host."""
        model = build()
        patches, grid = model._empty_image()
        patch_size = model.vision_tower.config.patch_size
        assert patches.shape == (1, 3, patch_size, patch_size) and not patches.any()
        assert grid.tolist() == [[1, 1, 1]] and grid.device.type == "cpu"


# --------------------------------------------------------------------------- the router bias of the image tokens


class TestRouterBias:
    def test_the_image_tokens_pick_their_experts_with_the_bias_of_their_own(self):
        model = build()
        router = model.language_model.layers["0"].gate.router
        assert router.e_score_correction_bias_vl.dtype == torch.float32
        experts = router.n_routed_experts
        with torch.no_grad():
            router.e_score_correction_bias.copy_(torch.arange(experts, dtype=torch.float32))
            router.e_score_correction_bias_vl.copy_(-torch.arange(experts, dtype=torch.float32))
        torch.manual_seed(0)
        logits = torch.randn(6, experts)
        image = torch.tensor([False, True, False, True, True, False])
        results = router(logits, image_mask=image)
        scores = F.softplus(logits).sqrt()
        bias = torch.where(image.unsqueeze(-1), router.e_score_correction_bias_vl, router.e_score_correction_bias)
        expected_ids = (scores + bias).topk(router.top_k, dim=-1).indices
        assert torch.equal(results["topk_ids"], expected_ids)
        # The bias picks the experts and does not scale them: the weights come from the scores.
        expected_weights = scores.gather(1, expected_ids)
        expected_weights = expected_weights / (expected_weights.sum(-1, keepdim=True) + 1e-20)
        torch.testing.assert_close(
            results["topk_weights"], expected_weights * router.router_scaling_factor, rtol=0, atol=0
        )
        # Without the mask every token reads the bias of the text.
        assert torch.equal(router(logits)["topk_ids"], (scores + router.e_score_correction_bias).topk(2, -1).indices)

    def test_the_names_are_the_released_ones(self):
        model = build()
        backbone, aligner = model.language_model, model.multi_modal_projector
        keys = {key for name in backbone.state_dict() for key in backbone.to_hf_key_list(name)}
        assert {"layers.0.ffn.gate.bias", "layers.0.ffn.gate.bias_vl", "layers.5.ffn.gate.bias_vl"} <= keys
        keys = {key for name in aligner.state_dict() for key in aligner.to_hf_key_list(name)}
        assert {"aligner.w1.weight", "aligner.w2.weight", "image_start", "image_end", "image_newline"} <= keys
        keys = {key for name in model.vision_tower.state_dict() for key in model.vision_tower.to_hf_key_list(name)}
        assert {"vision.patch_embed.proj.weight", "vision.norm.weight"} <= keys

    def test_the_image_bias_starts_at_zero_like_the_text_bias(self):
        model = build()
        for layer in model.language_model.layers.values():
            assert not layer.gate.router.e_score_correction_bias.any()
            assert not layer.gate.router.e_score_correction_bias_vl.any()

    def test_the_backbone_without_images_carries_no_image_bias(self):
        model = build_xtuner(tiny_xtuner_config())
        assert not hasattr(model.layers["0"].gate.router, "e_score_correction_bias_vl")

    def test_a_router_asked_for_the_image_bias_without_images_is_refused(self):
        config = tiny_xtuner_config()
        config = config.model_copy(update={"router": config.router.model_copy(update={"vision_bias": True})})
        with pytest.raises(ValueError, match="router.vision_bias follows vision_enabled"):
            config.build()


# --------------------------------------------------------------------------- the checkpoint


class TestLoading:
    """The checkpoint of the whole tiny model: its config, every tensor, and what the text-only
    backbone does with it."""

    def test_the_config_is_read_from_a_checkpoint(self, tmp_path):
        directory = write_checkpoint(build(), tmp_path / "model")
        config = DeepseekV41BaseConfig.from_hf(directory)
        assert config.text_config.vision_enabled
        assert config.text_config.vocab_size == 64
        assert config.text_config.num_hidden_layers == 6
        assert config.vision_config.num_hidden_layers == VISION["num_hidden_layers"]
        assert config.vision_config.hidden_size == VISION["hidden_size"]
        assert config.projector_config.downsample_ratio == VISION["downsample_ratio"]
        assert config.projector_config.out_hidden_size == config.text_config.hidden_size == 16
        assert config.image_token_id == 129264

    def test_every_tensor_of_a_checkpoint_loads_bitwise(self, tmp_path):
        model = build()
        directory = write_checkpoint(model, tmp_path / "model")
        loaded = build(DeepseekV41BaseConfig.from_hf(directory))
        load_on_cpu(loaded, directory, strict=True)
        expected = released_tensors(model)
        for part_name in ("vision_tower", "multi_modal_projector", "language_model"):
            part = getattr(loaded, part_name)
            for name, tensor in part.state_dict().items():
                if name.startswith("engram_hash."):
                    continue
                keys = part.to_hf_key_list(name)
                for key, piece in zip(keys, tensor.chunk(len(keys), dim=0), strict=True):
                    torch.testing.assert_close(piece.float(), expected[key].float(), rtol=0, atol=0)

    def test_a_checkpoint_without_the_image_bias_is_refused(self, tmp_path):
        directory = write_checkpoint(build(), tmp_path / "model", without=("layers.0.ffn.gate.bias_vl",))
        loaded = build(DeepseekV41BaseConfig.from_hf(directory))
        with pytest.raises(RuntimeError, match="bias_vl"):
            load_on_cpu(loaded, directory, strict=True)

    def test_what_is_saved_loads_back_with_the_image_bias_in_float32(self, tmp_path):
        """Through the save of the whole model, which saves the text backbone, the tower and the
        aligner under three prefixes and merges their indexes: once the model is cast to bfloat16
        by ``_to_device_dtype``, the cast that leaves the buffers declared in float32 alone, the
        image-token router bias of every layer comes back bit for bit, in float32, and a tensor the
        cast put in bfloat16 comes back as its rounding."""
        source = write_checkpoint(build(), tmp_path / "source")
        original_config = json.loads((source / "config.json").read_text())
        raw = {**original_config, "quantization_config": {"quant_method": "fp8"}}
        raw["text_config"] = {**raw["text_config"], "num_nextn_predict_layers": 3, "dspark_block_size": 5}
        (source / "config.json").write_text(json.dumps(raw))
        model = build(DeepseekV41BaseConfig.from_hf(source))
        load_on_cpu(model, source, strict=True)
        parts = ("language_model", "vision_tower", "multi_modal_projector")
        biases = {f"layers.{layer}.gate.router.e_score_correction_bias_vl" for layer in range(6)}
        # A little noise in every floating tensor, so that most of what it holds is not a value
        # bfloat16 has: a tensor saved in bfloat16 does not come back as it was.
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for part in parts:
                for name, tensor in getattr(model, part).state_dict().items():
                    if tensor.is_floating_point():
                        assert tensor.dtype == torch.float32, name
                        tensor.add_(0.01 * torch.randn(tensor.shape, generator=generator))
        original = {
            part: {name: tensor.clone() for name, tensor in getattr(model, part).state_dict().items()}
            for part in parts
        }
        # The image biases hold values a save in bfloat16 would not bring back.
        for name in biases:
            values = original["language_model"][name]
            assert not torch.equal(values, values.to(torch.bfloat16)), name
        # Declared in float32, the image biases are left alone by the cast; the parameters are not.
        model._to_device_dtype(dtype=torch.bfloat16)
        state = model.language_model.state_dict()
        assert biases <= {name for name, tensor in state.items() if tensor.dtype == torch.float32}
        assert any(tensor.dtype == torch.bfloat16 for tensor in state.values())  # the cast ran
        saved = tmp_path / "saved"
        # The save writes the merged index from rank 0 and barriers: a group of one process.
        dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1)
        try:
            save_on_cpu(model, saved)
        finally:
            dist.destroy_process_group()
        assert (saved / "model.safetensors.index.json").is_file()
        assert json.loads((source / "config.json").read_text()) == raw
        original_config["text_config"]["num_nextn_predict_layers"] = 0
        assert json.loads((saved / "config.json").read_text()) == original_config
        reloaded = build(DeepseekV41BaseConfig.from_hf(saved))
        load_on_cpu(reloaded, saved, strict=True)
        came_back = {"exact": 0, "rounded": 0}
        for part in parts:
            state, back = getattr(model, part).state_dict(), getattr(reloaded, part).state_dict()
            assert state.keys() == back.keys() == original[part].keys()
            for name, tensor in state.items():
                was = original[part][name]
                # What is in float32 after the cast comes back as it was; what is in bfloat16 as its rounding.
                rounded = tensor.is_floating_point() and tensor.dtype != torch.float32
                came_back["rounded" if rounded else "exact"] += 1
                expected = was.to(torch.bfloat16) if rounded else was
                torch.testing.assert_close(back[name].to(expected.dtype), expected, rtol=0, atol=0)
        # The image biases come back as they were, and something else is rounded: the comparison is
        # not an empty one.
        assert came_back["exact"] >= len(biases) and came_back["rounded"] > 0

    def test_the_text_backbone_alone_still_loads_a_vision_checkpoint(self, tmp_path):
        """The text-only backbone leaves the image bias, the vision tower and
        the aligner alone."""
        directory = write_checkpoint(build(), tmp_path / "model")
        loaded = build_xtuner(DeepseekV41Config.from_hf(directory))
        _, _, missing = load_on_cpu(loaded, directory, strict=True)
        assert not missing
        assert not hasattr(loaded.layers["0"].gate.router, "e_score_correction_bias_vl")


# --------------------------------------------------------------------------- the whole model against AutoModel


def is_text(name: str) -> bool:
    """Whether a parameter of the reference model belongs to its text
    backbone."""
    return not name.startswith(VISION_PARAMETERS)


class TextPart:
    """The text backbone of a reference model, as the gradient comparison of the parity tests reads
    a model: its state dict adapter and the parameters that are its own."""

    def __init__(self, theirs) -> None:
        self.state_dict_adapter = theirs.state_dict_adapter
        self._parameters = {name: parameter for name, parameter in theirs.named_parameters() if is_text(name)}

    def named_parameters(self):
        return self._parameters.items()


def check_vision_gradients(mine, theirs):
    """Every gradient of the vision side against the reference's, held to the rule of the parity
    tests: a tensor passes when its difference is at most GRADIENT_MAX_RELATIVE_L2 of the larger of
    its norm and GRADIENT_NORM_FLOOR."""
    theirs_gradients = theirs.state_dict_adapter.to_hf(
        {
            name: parameter.grad
            for name, parameter in theirs.named_parameters()
            if parameter.grad is not None and not is_text(name)
        }
    )
    mine_gradients = {}
    for part in VISION_PARTS:
        module = getattr(mine, part)
        for name, parameter in module.named_parameters():
            assert parameter.grad is not None, name
            (key,) = module.to_hf_key_list(name)
            mine_gradients[key] = parameter.grad
    assert mine_gradients.keys() == theirs_gradients.keys(), sorted(mine_gradients.keys() ^ theirs_gradients.keys())
    worst = sorted(
        (
            (
                relative_l2(mine_gradients[key], expected)
                if float(expected.norm()) >= GRADIENT_NORM_FLOOR
                # below the floor the rule is an absolute one
                else float((mine_gradients[key] - expected).norm()) / GRADIENT_NORM_FLOOR,
                key,
            )
            for key, expected in theirs_gradients.items()
        ),
        reverse=True,
    )
    print("vision side: worst gradient relative L2 " + "; ".join(f"{value:.3e} at {key}" for value, key in worst[:5]))
    # NaN compares false against everything, which sorted() would silently place anywhere: every
    # parameter is held to the rule on its own, not only the first of the sorted differences.
    for value, key in worst:
        assert math.isfinite(value) and value <= GRADIENT_MAX_RELATIVE_L2, f"{key} at {value:.3e}"


class _CheckedPart:
    """One part of a model, as :func:`check_vision_gradients` reads it."""

    def __init__(self, prefix, parameters):
        self.prefix, self._parameters = prefix, parameters

    def named_parameters(self):
        return self._parameters.items()

    def to_hf_key_list(self, name):
        return [f"{self.prefix}.{name}"]


class _CheckedModel:
    """A model, as :func:`check_vision_gradients` reads it."""

    def __init__(self, vision_tower, multi_modal_projector):
        self.vision_tower, self.multi_modal_projector = vision_tower, multi_modal_projector


class _CheckedReference:
    """The reference side of the check, with the identity state-dict adapter."""

    def __init__(self, parameters):
        self._parameters = parameters
        self.state_dict_adapter = self

    def named_parameters(self):
        return self._parameters.items()

    def to_hf(self, gradients):
        return gradients


class TestCheckVisionGradients:
    """:func:`check_vision_gradients` holds every parameter to the rule, not
    only the best one."""

    @staticmethod
    def _sides(deviation):
        """A model of two vision parameters against its reference, ``deviation`` away on the
        second one."""
        reference = {
            "model.vision.weight": torch.nn.Parameter(torch.ones(3)),
            "model.aligner.bias": torch.nn.Parameter(torch.ones(3)),
        }
        for parameter in reference.values():
            parameter.grad = torch.ones(3)
        mine = _CheckedModel(
            vision_tower=_CheckedPart("model.vision", {"weight": torch.nn.Parameter(torch.ones(3))}),
            multi_modal_projector=_CheckedPart("model.aligner", {"bias": torch.nn.Parameter(torch.ones(3))}),
        )
        for part in (mine.vision_tower, mine.multi_modal_projector):
            for parameter in part._parameters.values():
                parameter.grad = torch.ones(3)
        mine.multi_modal_projector._parameters["bias"].grad = torch.full((3,), 1.0 + deviation)
        return mine, _CheckedReference(reference)

    def test_matching_gradients_pass(self):
        check_vision_gradients(*self._sides(deviation=0.0))

    def test_one_deviation_of_half_fails(self):
        mine, theirs = self._sides(deviation=0.5)
        with pytest.raises(AssertionError, match="model.aligner.bias"):
            check_vision_gradients(mine, theirs)


def reference_vision_logits(reference_model, ctx, pixel_values=None):
    """Reference logits of one XTuner row with images.

    The reference has two packed modes. A row whose documents all start on a compression boundary
    runs with XTuner's document IDs; any other row runs with the lengths of its documents, which
    makes the reference align the row itself, as XTuner does. The reference numbers the token types
    from ``-1`` for text.
    """
    ids = ctx.input_ids
    images = dict(
        pixel_values=ctx.pixel_values if pixel_values is None else pixel_values,
        image_grid_hws=ctx.image_grid_thw[:, 1:],
        vision_token_types=(ctx.mm_token_type_ids - 1).long(),
    )
    lengths = (ctx.cu_seq_lens_q[1:] - ctx.cu_seq_lens_q[:-1]).tolist()
    lengths[-1] -= ctx.num_padding
    starts = torch.cumsum(torch.tensor(lengths[:-1], dtype=torch.long), 0).tolist()
    if any(start % 2 for start in starts):
        # Its tail padding is an empty last document.
        position_ids = torch.arange(ids.shape[1]).expand_as(ids)
        seq_lens = torch.tensor([*lengths, 0]).unsqueeze(0)
        output = reference_model(
            ids, position_ids=position_ids, attention_mask=ctx.mask.long(), seq_lens=seq_lens, **images
        )
        return output.logits
    boundaries = ctx.cu_seq_lens_q[1:-1].long()
    positions = torch.arange(ids.shape[1])
    packed_seq_ids = (torch.searchsorted(boundaries, positions, right=True) + 1).unsqueeze(0)
    packed_seq_ids = torch.where(ctx.mask, packed_seq_ids, torch.zeros_like(packed_seq_ids))
    backbone = reference_model.model(
        ids,
        position_ids=ctx.position_ids,
        attention_mask=ctx.mask.long(),
        packed_seq_ids=packed_seq_ids,
        **images,
    )
    return reference_model.lm_head(backbone.hidden_states)


def vision_language_pair(reference, backend, *, with_engram, seed):
    """A reference model and an XTuner model that carry the same weights,
    images on."""
    torch.manual_seed(seed)
    config = reference.config.DeepseekV41Config(
        vision_config=reference.config.DeepseekV41VisionConfig(**VISION),
        text_config=text_config(reference, **(ENGRAM_TEXT if with_engram else {})),
        image_token_id=IMAGE_TOKENS[with_engram],
        dtype="float32",
    )
    theirs = reference.model.DeepseekV41ForCausalLM(
        config, backend=backend, tokenizer=tiny_tokenizer() if with_engram else None
    )
    theirs.to_empty(device="cpu")
    theirs.initialize_weights(torch.device("cpu"), dtype=torch.float32)
    # The reference starts the bias of the image tokens at zero. Values of its own make the image
    # tokens pick other experts than the text tokens, which is what the comparison has to tell.
    generator = torch.Generator().manual_seed(seed)
    for layer in theirs.model.layers.values():
        layer.ffn.gate.bias_vl.copy_(torch.randn(layer.ffn.gate.bias_vl.shape, generator=generator))
    text = engram_text_config(vision_enabled=True) if with_engram else None
    mine = build(vision_language_config(text))
    released = released_state(theirs)
    for part_name in ("vision_tower", "multi_modal_projector", "language_model"):
        load_released(getattr(mine, part_name), released)
    return theirs, mine


def check_row(reference, backend, documents, *, with_engram, seed, padding=0):
    """One row with images against the reference, end to end: each vision side
    of its own, the logits, the loss, the gradients of the vision side and
    those of the text backbone, held to the limits of the parity tests.

    The two vision sides give the same features bit for bit here, on the CPU in float32 with the blocks eager
    (2026-12-12).
    """
    images = sum(piece[0] == "image" for document in documents for piece in document)
    label = f"{len(documents)} documents with {images} images, padding {padding}, engram={with_engram}"
    theirs, mine = vision_language_pair(reference, backend, with_engram=with_engram, seed=seed)
    ctx = image_row(documents, with_engram=with_engram, seed=seed, padding=padding)
    theirs_logits, mine_logits = reference_vision_logits(theirs, ctx), xtuner_logits(mine, ctx)
    check_logits(mine_logits, theirs_logits, label, valid=ctx.mask if padding else None)
    theirs_loss = real_token_loss(theirs_logits, ctx.input_ids, ctx.mask)
    mine_loss = real_token_loss(mine_logits, ctx.input_ids, ctx.mask)
    torch.testing.assert_close(mine_loss, theirs_loss, rtol=1e-5, atol=1e-6)
    theirs_loss.backward()
    mine_loss.backward()
    check_vision_gradients(mine, theirs)
    check_gradients(mine.language_model, TextPart(theirs), label)


@pytest.fixture(scope="module")
def reference():
    return load_automodel_deepseek_v41()


@pytest.fixture(scope="module")
def backend(reference):
    from nemo_automodel.components.models.common import BackendConfig

    return BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch_mm", dispatcher="torch")


needs_automodel = pytest.mark.skipif(
    not automodel_deepseek_v41_available(), reason="the AutoModel DeepSeek-V4.1 reference is not importable"
)


@needs_automodel
class TestAgainstTheAutoModelRecipes:
    """The whole model with images, in float32 on the CPU, against the reference training
    implementation: the vision side, the merge, and what the text backbone does with an image span."""

    @pytest.mark.parametrize("with_engram", [False, True])
    def test_one_document_with_two_images(self, reference, backend, with_engram):
        check_row(reference, backend, [WITH_TWO_IMAGES], with_engram=with_engram, seed=8)

    @pytest.mark.parametrize(
        "documents, with_engram, seed, padding",
        [
            (ALIGNED_DOCUMENTS, False, 11, 0),
            (ALIGNED_DOCUMENTS, True, 13, 2),
            (MISALIGNED_DOCUMENTS, False, 21, 0),
            (MISALIGNED_DOCUMENTS, False, 12, 3),
        ],
    )
    def test_packed_documents_with_images(self, reference, backend, documents, with_engram, seed, padding):
        check_row(reference, backend, documents, with_engram=with_engram, seed=seed, padding=padding)

    def test_the_patches_get_the_same_gradient(self, reference, backend):
        theirs, mine = vision_language_pair(reference, backend, with_engram=False, seed=14)
        ctx = image_row([WITH_TWO_IMAGES], seed=14)
        theirs_pixels = ctx.pixel_values.clone().requires_grad_()
        ctx.pixel_values.requires_grad_()
        real_token_loss(reference_vision_logits(theirs, ctx, theirs_pixels), ctx.input_ids, ctx.mask).backward()
        real_token_loss(xtuner_logits(mine, ctx), ctx.input_ids, ctx.mask).backward()
        assert theirs_pixels.grad is not None and theirs_pixels.grad.abs().sum() > 0
        assert ctx.pixel_values.grad.abs().sum() > 0
        difference = float((ctx.pixel_values.grad - theirs_pixels.grad).norm())
        assert difference <= GRADIENT_MAX_RELATIVE_L2 * max(float(theirs_pixels.grad.norm()), GRADIENT_NORM_FLOOR)

    def test_the_vision_sides_make_the_same_features(self, reference, backend):
        """Within the tolerance of the vision tests.

        Bit for bit here, on the CPU in float32 with the blocks eager (2026-12-12); the same blocks compiled give
        1.6e-7 relative.
        """
        theirs, mine = vision_language_pair(reference, backend, with_engram=False, seed=15)
        ctx = image_row([WITH_TWO_IMAGES], seed=15)
        with torch.no_grad():
            ours = mine.get_visual_features(ctx.pixel_values, ctx.image_grid_thw)
            model = theirs.model
            theirs_features = model.aligner(
                model.vision(
                    ctx.pixel_values.flatten(1),
                    grid_thw=torch.cat([torch.ones_like(ctx.image_grid_thw[:, :1]), ctx.image_grid_thw[:, 1:]], 1),
                    return_dict=True,
                ).pooler_output,
                image_grid_hws=ctx.image_grid_thw[:, 1:],
            )
        assert torch.isfinite(ours).all() and torch.isfinite(theirs_features).all()
        assert relative_l2(ours, theirs_features) < FORWARD_TOLERANCE


# --------------------------------------------------------------------------- sequence parallelism


def averaged_gradients(model, world_size):
    """The gradients of a model averaged over the ranks, as FSDP would leave
    them."""
    gradients = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            gradient = parameter.grad.detach().float().clone()
            dist.all_reduce(gradient)
            gradients[name] = gradient / world_size
    return gradients


# The rows of the comparison with sequence parallelism: their documents, and the padding of the row.
# The third has more images than any group of the comparison has ranks, the last one none.
SEQUENCE_PARALLEL_ROWS = (
    ([WITH_TWO_IMAGES], 0),
    (
        [
            [("text", 2), ("image", *GRIDS[1])],
            [("text", 3), ("image", *GRIDS[0]), ("text", 1)],
            [("text", 5), ("text", 2)],
        ],
        3,
    ),
    (
        [
            [("text", 2), ("image", *GRIDS[1]), ("text", 1), ("image", 1, 1), ("text", 2)],
            [("text", 3), ("image", *GRIDS[0])],
            [("text", 1), ("image", 2, 3), ("text", 1), ("image", 1, 2), ("image", 3, 3)],
        ],
        0,
    ),
    ([[("text", 6)], [("text", 4), ("text", 5)]], 2),
)


# The text backbones of the comparison: the tiny one without Engram, and the tiny one with Engram,
# where a stretch's image span has to end the n-grams as it does on the whole row. The one with
# Engram takes the rows with images.
SEQUENCE_PARALLEL_BACKBONES = {"without Engram": False, "with Engram": True}


def _run_on_cpu(rank, world_size, store, output, with_engram=False):
    """One process: the whole row with its images, then its stretch with sequence parallelism, the
    images shared over the ranks and every rank encoding all of them."""
    # A rank that fails leaves the others waiting in a collective: they give up after the timeout.
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=300)
    )
    try:
        sp_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("sp",))
        torch.manual_seed(23)
        text = engram_text_config(vision_enabled=True) if with_engram else None
        baseline_model, sp_model = build(vision_language_config(text)), build(vision_language_config(text))
        sp_model.load_state_dict(baseline_model.state_dict())
        # The vision config turns the sharing of the images off: every rank encodes all of them.
        whole_model = build(vision_language_config(text, shard_images_over_sequence_parallel=False))
        whole_model.load_state_dict(baseline_model.state_dict())
        baseline_model.train()
        sp_model.train()
        whole_model.train()
        rows = SEQUENCE_PARALLEL_ROWS if not with_engram else SEQUENCE_PARALLEL_ROWS[:-1]
        for documents, padding in rows:
            context = image_row(documents, with_engram=with_engram, seed=5, padding=padding)
            real = context.mask[0]
            labels = torch.where(real[1:] & real[:-1], context.input_ids[0, 1:], -100)
            labels = torch.cat((labels, torch.full((1,), -100, dtype=torch.long)))
            data = {"seq_ctx": context, "shifted_labels": labels.view(1, -1)}
            # Every rank holds the patches of the whole row; they are leaves on every side.
            patches_of = (
                [context.pixel_values.clone().requires_grad_() for _ in range(3)]
                if context.pixel_values is not None
                else [None] * 3
            )
            with torch_moe_path():
                data["seq_ctx"] = context.copy(pixel_values=patches_of[0])
                loss_ctx = baseline_model.build_loss_ctx_batch([data], sp_mesh=None)[0]
                baseline_output = baseline_model(seq_ctx=data["seq_ctx"], loss_ctx=loss_ctx)
                baseline_output["loss"].backward()
                outputs = []
                # The patches the tower of a model reads in its forward: what tells that the sharing
                # was taken, since both ways give the same numbers.
                read = {}
                for model, pixels in ((sp_model, patches_of[1]), (whole_model, patches_of[2])):
                    data["seq_ctx"] = context.copy(pixel_values=pixels)
                    loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=sp_mesh)[0]
                    align, read[id(model)] = model._align, []
                    seen = read[id(model)]

                    def counting(pixel_values, image_grid_thw, _align=align, _seen=seen):
                        # The patches the tower reads, and whether they are the one empty patch that a
                        # rank without an image runs it on.
                        _seen.append((pixel_values.shape[0], int(pixel_values.abs().sum()) == 0))
                        return _align(pixel_values, image_grid_thw)

                    model._align = counting
                    try:
                        stretched = model(seq_ctx=data["seq_ctx"].split(sp_mesh), loss_ctx=loss_ctx)
                    finally:
                        del model._align
                    stretched["loss"].backward()
                    outputs.append((model, stretched, pixels))
            if context.pixel_values is not None:
                # What tells the sharing apart from every rank encoding the whole row: not the numbers,
                # which are the same, but the patches the tower reads. Under the sharing the ranks read
                # each patch of the row once between them, and a rank reads fewer than the row holds.
                whole = context.pixel_values.shape[0]
                for name, model in (
                    ("the ranks share the images", sp_model),
                    ("every rank encodes every image", whole_model),
                ):
                    patches, empty = read[id(model)][0]
                    # A rank without an image runs the tower on one empty patch: it reads none. It is
                    # told by its content, not by its length: a rank may read one real patch.
                    counts = [torch.tensor(0) for _ in range(world_size)]
                    dist.all_gather(counts, torch.tensor(0 if empty else patches), group=sp_mesh.get_group())
                    counts = [int(count) for count in counts]
                    if name == "the ranks share the images":
                        assert sum(counts) == whole and max(counts) < whole, (counts, whole)
                    else:
                        assert counts == [whole] * world_size, (counts, whole)
            baseline_gradients = averaged_gradients(baseline_model, world_size)
            for name, (model, stretched, pixels) in zip(
                ("the ranks share the images", "every rank encodes every image"), outputs, strict=True
            ):
                # The loss is the mean over the tokens of the whole row on every side.
                torch.testing.assert_close(stretched["loss"], baseline_output["loss"], rtol=LOSS_RTOL, atol=LOSS_ATOL)
                # Every real token's logits, from the stretch of the rank that holds it.
                logits = [torch.empty_like(stretched["logits"]) for _ in range(world_size)]
                dist.all_gather(logits, stretched["logits"].contiguous(), group=sp_mesh.get_group())
                sp_logits = torch.cat(logits, dim=0)[: context.input_ids.shape[-1]]
                torch.testing.assert_close(
                    sp_logits[real], baseline_output["logits"][real], rtol=LOGITS_RTOL, atol=LOGITS_ATOL
                )
                gradients = averaged_gradients(model, world_size)
                assert gradients.keys() == baseline_gradients.keys()
                for parameter, expected in baseline_gradients.items():
                    _compare(f"{name}: {parameter}", gradients[parameter], expected)
                if pixels is not None:
                    # A rank whose run holds no image leaves the patches without a gradient.
                    gradient = (
                        torch.zeros_like(pixels) if pixels.grad is None else pixels.grad.detach().float().clone()
                    )
                    dist.all_reduce(gradient)
                    _compare(f"{name}: the patches", gradient / world_size, patches_of[0].grad)
                model.zero_grad(set_to_none=True)
            baseline_model.zero_grad(set_to_none=True)
        dist.barrier()
        if rank == 0:
            Path(output).write_text("ok")
    finally:
        dist.destroy_process_group()


def test_one_process_of_the_sequence_parallel_comparison():
    """One process of the test below, started by it with what it has to know in
    the environment."""
    rank = os.environ.get("XTUNER_TEST_ROW_RANK")
    if rank is None:
        pytest.skip("started by the test of the row under sequence parallelism")
    _run_on_cpu(
        int(rank),
        int(os.environ["XTUNER_TEST_ROW_WORLD_SIZE"]),
        os.environ["XTUNER_TEST_ROW_STORE"],
        os.environ["XTUNER_TEST_ROW_OUTPUT"],
        os.environ.get("XTUNER_TEST_ROW_ENGRAM") == "1",
    )


@pytest.mark.parametrize(
    "with_engram", list(SEQUENCE_PARALLEL_BACKBONES.values()), ids=list(SEQUENCE_PARALLEL_BACKBONES)
)
def test_a_row_with_images_under_sequence_parallelism_matches_the_whole_row(tmp_path, with_engram):
    """Stretches of a row with images give the loss, the logits and the
    gradients of the whole row, the vision side included.

    The limits are those of the text-only comparison. Every rank of a sequence-parallel group holds the images of the
    whole row and reads what the tokens of its own stretch take. Each rank encodes one run of the images and the ranks
    exchange what they made, or every rank encodes all of them when the vision config turns the sharing off; both ways
    run next to each other, on rows with fewer images than ranks and with more, and without any on the backbone without
    Engram. The gradients are averaged over the ranks. The backbone is the tiny one without Engram, then the tiny one
    with Engram, which takes the rows with images.
    """
    for world_size in (2, 4):
        store, output = tmp_path / f"store{world_size}", tmp_path / f"output{world_size}"
        environment = {
            **os.environ,
            # The processes build their models on the CPU whatever GPUs the test runner can see.
            "CUDA_VISIBLE_DEVICES": "",
            "XTUNER_TEST_ROW_WORLD_SIZE": str(world_size),
            "XTUNER_TEST_ROW_STORE": str(store),
            "XTUNER_TEST_ROW_OUTPUT": str(output),
            "XTUNER_TEST_ROW_ENGRAM": "1" if with_engram else "0",
        }
        # Each process is a fresh interpreter: a process forked after earlier tests already used
        # torch's threads can be left waiting on one of their locks.
        processes = [
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-x",
                    "-p",
                    "no:cacheprovider",
                    f"{Path(__file__).resolve()}::test_one_process_of_the_sequence_parallel_comparison",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=environment | {"XTUNER_TEST_ROW_RANK": str(rank)},
            )
            for rank in range(world_size)
        ]
        try:
            outcomes = [process.communicate(timeout=900) for process in processes]
        except subprocess.TimeoutExpired:
            for process in processes:
                process.kill()
            raise
        assert [process.returncode for process in processes] == [0] * world_size, outcomes
        assert output.read_text() == "ok"


# --------------------------------------------------------------------------- the GPUs


def gpu_model(world_size):
    """The small model on the GPUs, as the example trains the released one:
    sharded by FSDP, its experts split over the ranks, the flash attention in
    the tower, nothing compiled, every layer and every block recomputed.

    Args:
        world_size (int): The ranks in flight, also the size of the expert parallelism.

    Returns:
        DeepseekV41ForConditionalGeneration: The model, its weights initialized.
    """
    text = tiny_xtuner_config(n_routed_experts=world_size)
    text.ep_size = world_size
    config = vision_language_config(text, fully_shard=True, attn_impl="flash_attention", compile_cfg=False)
    with torch.device("meta"):
        model = config.build()
    model.fully_shard(fsdp_config=FSDPConfig(torch_compile=False, ep_size=world_size))
    model.init_weights()
    return model


def next_token_labels(context):
    """The token that follows every real token of a row, ``-100`` where there
    is none.

    Args:
        context (SequenceContext): The row.

    Returns:
        torch.Tensor: What the collator gives as ``shifted_labels``, ``[1, tokens]``.
    """
    real = context.mask[0]
    labels = torch.where(real[1:] & real[:-1], context.input_ids[0, 1:], -100)
    labels = torch.cat((labels, torch.full((1,), -100, dtype=torch.long, device=labels.device)))
    return labels.view(1, -1)


def local_shard(value):
    """The local tensor of a sharded tensor, or the tensor itself."""
    return value.to_local() if isinstance(value, DTensor) else value


@pytest.mark.gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= int(os.getenv("XTUNER_TEST_WORLD_SIZE", "8")),
    "needs the GPUs of XTUNER_TEST_WORLD_SIZE",
)
class TestTheModelOnGpus(DeterministicDDPTestCase):
    """The model with images on the GPUs, in bfloat16 under FSDP and expert
    parallelism."""

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "8"))

    def test_the_vision_side_gets_a_gradient_on_every_rank(self):
        """Every parameter of the tower and of the aligner gets a finite gradient on every rank, and
        gradients that are not all zero once summed over the ranks: the ranks whose row has no image
        run the vision side all the same."""
        self.create_pg("cuda")
        world_size = dist.get_world_size()
        torch.manual_seed(0)
        model = gpu_model(world_size)
        model.train()
        # Half the ranks read a row with two images, the other half a row of text only.
        documents = [WITH_TWO_IMAGES] if dist.get_rank() % 2 else [[("text", 5), ("text", 3)]]
        context = image_row(documents, seed=5).to("cuda")
        data = {"seq_ctx": context, "shifted_labels": next_token_labels(context)}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        loss = model(seq_ctx=context, loss_ctx=loss_ctx)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        # What the trainer does before it clips.
        model.scale_and_reduce_grad()
        for part in VISION_PARTS:
            for name, parameter in getattr(model, part).named_parameters():
                gradient = local_shard(parameter.grad)
                assert gradient is not None and torch.isfinite(gradient).all(), name
                # Summed over the ranks: a rank may hold padding only.
                size = gradient.detach().float().abs().sum().clone()
                dist.all_reduce(size)
                assert float(size) > 0, name
        gradient = local_shard(model.language_model.embed_tokens.weight.grad)
        assert gradient is not None and torch.isfinite(gradient).all() and float(gradient.abs().sum()) > 0

    @staticmethod
    def _difference(actual, expected):
        """The size of the difference of two tensors, the size of the expected
        one, and the cosine between them."""
        actual, expected = actual.flatten().float(), expected.flatten().float()
        norm = float(expected.norm())
        cosine = float(F.cosine_similarity(actual, expected, dim=0)) if norm > 0 else 1.0
        return float((actual - expected).norm()), norm, cosine

    def test_stretches_of_a_row_with_images_match_the_whole_row(self):
        """Under sequence parallelism every rank encodes one run of the images of a row and the ranks
        exchange what they made: the loss and the gradients of the vision side are those of the whole
        row, held to the limits of the text-only comparison on the GPUs."""
        self.create_pg("cuda")
        world_size = dist.get_world_size()
        sp_mesh = init_data_mesh("cuda", world_size)["sp"]
        torch.manual_seed(0)
        baseline_model, sp_model = gpu_model(world_size), gpu_model(world_size)
        sp_model.load_state_dict(baseline_model.state_dict())
        documents = [
            [("text", 2), ("image", *GRIDS[1]), ("text", 1), ("image", 1, 1)],
            [("text", 3), ("image", *GRIDS[0])],
        ]
        context = image_row(documents, seed=5).to("cuda")
        # The patches the vision side of this rank reads under sequence parallelism; the empty patch
        # counts as none.
        encoded = []
        align = sp_model._align

        def recording(patches, grid):
            encoded.append(0 if not patches.abs().sum() else patches.shape[0])
            return align(patches, grid)

        sp_model._align = recording
        data = {"seq_ctx": context, "shifted_labels": next_token_labels(context)}
        loss_ctx = baseline_model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        baseline = baseline_model(seq_ctx=context, loss_ctx=loss_ctx)
        baseline["loss"].backward()
        loss_ctx = sp_model.build_loss_ctx_batch([data], sp_mesh=sp_mesh)[0]
        stretched = sp_model(seq_ctx=context.split(sp_mesh), loss_ctx=loss_ctx)
        assert torch.isfinite(stretched["loss"])
        torch.testing.assert_close(stretched["loss"], baseline["loss"], rtol=GPU_LOSS_RTOL, atol=0)
        stretched["loss"].backward()
        # Every image is read once, by the rank whose run holds it: no rank reads them all.
        read = torch.tensor(encoded, dtype=torch.long, device="cuda")
        reads = [torch.zeros_like(read) for _ in range(world_size)]
        dist.all_gather(reads, read)
        patches = [GRIDS[1][0] * GRIDS[1][1], 1, GRIDS[0][0] * GRIDS[0][1]]
        assert len(encoded) == 1
        assert sum(number for piece in reads for number in piece.tolist()) == sum(patches)
        assert max(number for piece in reads for number in piece.tolist()) < sum(patches)
        # What the trainer does before it clips.
        baseline_model.scale_and_reduce_grad()
        sp_model.scale_and_reduce_grad()
        for part in VISION_PARTS:
            expected = dict(getattr(baseline_model, part).named_parameters())
            for name, parameter in getattr(sp_model, part).named_parameters():
                mine, theirs = local_shard(parameter.grad), local_shard(expected[name].grad)
                assert mine is not None and theirs is not None and torch.isfinite(mine).all(), name
                difference, norm, cosine = self._difference(mine, theirs)
                if norm >= GPU_GRADIENT_NORM_FLOOR:
                    assert difference <= GPU_GRADIENT_RELATIVE * norm, f"{name}: {difference:.3e} of {norm:.3e}"
                    assert cosine > GPU_GRADIENT_COSINE, f"{name}: cosine {cosine:.6f}"
                else:
                    assert difference <= GPU_GRADIENT_ABSOLUTE, f"{name}: differs by {difference:.3e}"


def test_the_vision_language_config_is_exported_by_the_model_package():
    from xtuner.v1 import model as model_package

    assert model_package.DeepseekV41BaseConfig is DeepseekV41BaseConfig
    assert "DeepseekV41BaseConfig" in model_package.__all__
