# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 vision-language compose model on Layer 1 BaseComposeModel,
Layer 6 markers and Layer 7 vision.

Covers image-span splicing via ``V41ImageMarkersExtra`` (native ``-1..3`` markers, ``TEXT=-1``) + ``ModalityId`` ``mm_token_type_ids``,
empty-rank dummy zero-linking, router ``vision_bias``, checkpoint load/save/async_save round-trips,
AutoModel parity and SP=2 (CPU Gloo and multi-GPU FSDP+EP) equivalence.
"""

import json
import math
import os
import subprocess
import sys
import unittest
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors.torch import save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from tests.model.deepseek_v41._helpers.deepseek_v41_automodel import (
    automodel_deepseek_v41_available,
    load_automodel_deepseek_v41,
)
from tests.model.deepseek_v41._helpers.deepseek_v41_checkpoint import RELEASED_TEXT, tiny_tokenizer
from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path
from tests.model.deepseek_v41._helpers.deepseek_v41_vision_checkpoint import released_vision_raw
from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    TEXT,
    V41ImageMarkersExtra,
    image_span,
)
from xtuner.v1.datasets.collator import deepseek_v41_vl_sft_collator
from xtuner.v1.model.deepseek_v41 import (
    DeepseekV41,
    DeepseekV41AlignerConfig,
    DeepseekV41BaseConfig,
    DeepseekV41Config,
    vision_utils,
)
from xtuner.v1.model.deepseek_v41 import vision as modeling_vision
from xtuner.v1.model.deepseek_v41.aligner import AlignedImages
from xtuner.v1.model.deepseek_v41.engram import EngramConfig, compressed_token_map
from xtuner.v1.model.deepseek_v41.vision import DeepseekV41VisionBlock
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


def _vision_router(text: DeepseekV41Config) -> DeepseekV41Config:
    updated = text.model_copy()
    updated.router = text.router.model_copy(update={"vision_bias": True})
    return updated


def vision_language_config(
    text: DeepseekV41Config | None = None,
    *,
    fully_shard: bool = False,
    compile_cfg: Any = None,
    **vision: Any,
) -> DeepseekV41BaseConfig:
    """The small vision tower and aligner of the vision tests on a tiny text
    backbone."""
    text = tiny_xtuner_config() if text is None else text
    return DeepseekV41BaseConfig(
        vision_config=vision_config(fully_shard=fully_shard, compile_cfg=compile_cfg, **vision),
        projector_config=DeepseekV41AlignerConfig(
            vision_hidden_size=VISION["hidden_size"],
            downsample_ratio=VISION["downsample_ratio"],
            out_hidden_size=text.hidden_size,
            fully_shard=fully_shard,
        ),
        text_config=text,
        compile_cfg=compile_cfg,
    )


def build(config: DeepseekV41BaseConfig | None = None) -> Any:
    return build_xtuner(vision_language_config() if config is None else config)


def engram_text_config(**overrides: Any) -> DeepseekV41Config:
    """The tiny backbone with Engram on and the image-token router bias on."""
    tokenizer = tiny_tokenizer()
    et: Any = ENGRAM_TEXT
    cfg = tiny_xtuner_config(
        vocab_size=et["vocab_size"],
        engram=EngramConfig(
            layer_ids=et["engram_layer_ids"],
            num_embeddings=et["engram_num_embeddings"],
            max_ngram_size=et["engram_max_ngram_size"],
            vocab_size=et["engram_vocab_size"],
            n_heads=et["engram_n_heads"],
            head_dim=et["engram_head_dim"],
            pad_token_id=et["engram_pad_token_id"],
            compressed_vocab_size=et["engram_compressed_vocab_size"],
            token_map=list(compressed_token_map(tokenizer)[0]),
        ),
        **overrides,
    )
    return _vision_router(cfg)


def _seq_context(
    ids: list[int],
    span_markers: list[int],
    segments: list[int],
    padding: int,
    *,
    pixel_values: torch.Tensor | None = None,
    image_grid_thw: torch.Tensor | None = None,
) -> SequenceContext:
    """Build a Layer 6 VL row: ModalityId ``mm_token_type_ids`` plus ``V41ImageMarkersExtra``."""
    cu_seq_lens = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
    markers = torch.tensor([span_markers], dtype=torch.long)
    mm_types = torch.zeros_like(markers)
    mm_types[markers != TEXT] = int(ModalityId.IMAGE)
    return SequenceContext(
        input_ids=cast("torch.LongTensor", torch.tensor([ids], dtype=torch.long)),
        cu_seq_lens_q=cast("torch.IntTensor", cu_seq_lens),
        cu_seq_lens_k=cast("torch.IntTensor", cu_seq_lens),
        cu_seq_lens_q_cpu=cast("torch.IntTensor", cu_seq_lens),
        max_length_q=max(segments),
        max_length_k=max(segments),
        num_padding=padding,
        device="cpu",
        mm_token_type_ids=mm_types,
        pixel_values=cast("torch.FloatTensor | None", pixel_values),
        image_grid_thw=image_grid_thw,
        extras={"v41_image_markers": V41ImageMarkersExtra(markers=markers)},
    )


def image_row(documents, *, with_engram=False, seed=0, padding=0) -> SequenceContext:
    """One packed row of ``("text", n)`` and ``("image", rows, cols)`` pieces
    with Layer 6 markers."""
    image_id = IMAGE_TOKENS[with_engram]
    generator = torch.Generator().manual_seed(seed)
    ids: list[int] = []
    span_markers: list[int] = []
    grids: list[tuple[int, int]] = []
    pixels: list[torch.Tensor] = []
    lengths: list[int] = []
    for document in documents:
        start = len(ids)
        for piece in document:
            if piece[0] == "text":
                tokens = torch.randint(0, image_id, (piece[1],), generator=generator).tolist()
                ids.extend(tokens)
                span_markers.extend([TEXT] * len(tokens))
                continue
            _, rows, columns = piece
            ratio = VISION["downsample_ratio"]
            span_ids, types = image_span(-(-rows // ratio), -(-columns // ratio), image_id)
            ids.extend(span_ids)
            span_markers.extend(types)
            grids.append((rows, columns))
            pixels.append(patches(rows, columns, seed=len(pixels)))
        lengths.append(len(ids) - start)
    ids.extend([2] * padding)
    span_markers.extend([TEXT] * padding)
    segments = [*lengths[:-1], lengths[-1] + padding]
    return _seq_context(
        ids,
        span_markers,
        segments,
        padding,
        pixel_values=torch.cat(pixels) if pixels else None,
        image_grid_thw=grid_thw(*grids) if grids else None,
    )


def _local_markers(ctx: SequenceContext) -> torch.Tensor:
    extra = ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
    assert extra is not None
    return extra.markers


def crafted_images(ctx: SequenceContext, width: int) -> AlignedImages:
    """Deterministic features and delimiter vectors for testing
    ``_merge_images`` alone."""
    markers = _local_markers(ctx)[0]
    tokens = int((markers == IMAGE).sum())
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
            keys = part.checkpoint_io.to_hf_key_list(name)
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

    torch.compile is process-wide: a model built by another module of the test session may have replaced the eager
    forward with a compiled one on the class. A compiled block rounds differently from the eager one (1e-7 to 2e-7
    relative on the features), which is nothing in a forward and can be more than the rule allows in a gradient that
    cancels. No model built in this module turns torch.compile on, and the forward is put back should another module
    have compiled it.
    """
    assert not is_compiled_function(EAGER_BLOCK_FORWARD), "a vision block was compiled before this module was imported"
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(DeepseekV41VisionBlock, "forward", EAGER_BLOCK_FORWARD)
        yield


# --------------------------------------------------------------------------- what an image span becomes


class TestImageSpans:
    """Merging aligned features and span delimiters into local token
    embeddings."""

    def test_the_features_are_written_over_the_image_tokens_and_the_markers(self):
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        types = _local_markers(ctx)[0]
        hidden = torch.randn(1, types.numel(), model.config.text_config.hidden_size)
        untouched = hidden.clone()
        merged = model._merge_images(hidden, ctx, crafted_images(ctx, hidden.shape[-1]))[0]
        tokens = int((types == IMAGE).sum())
        expected = torch.arange(tokens * hidden.shape[-1], dtype=torch.float32).view(tokens, hidden.shape[-1])
        torch.testing.assert_close(merged[types == IMAGE], expected, rtol=0, atol=0)
        for marker, value in DELIMITER_VALUES.items():
            assert (merged[types == marker] == value).all(), marker
        torch.testing.assert_close(merged[types == TEXT], hidden[0, types == TEXT], rtol=0, atol=0)
        torch.testing.assert_close(hidden, untouched, rtol=0, atol=0)

    def test_the_features_take_the_dtype_of_the_token_embeddings(self):
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        types = _local_markers(ctx)[0]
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
        with torch_moe_path():
            logits = model(image_row([[("text", 8)]]), None).logits
        assert torch.isfinite(logits).all()

    @pytest.mark.parametrize("start, length", [(0, 10), (10, 14), (24, 10), (30, 4)])
    def test_a_stretch_of_the_row_takes_the_features_of_its_own_tokens(self, start: int, length: int):
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        full_markers = _local_markers(ctx)
        hidden = torch.randn(1, full_markers.shape[1], model.config.text_config.hidden_size)
        images = crafted_images(ctx, hidden.shape[-1])
        whole = model._merge_images(hidden, ctx, images)
        padding = 3
        local_markers = F.pad(full_markers[:, start : start + length], (0, padding), value=TEXT)
        assert ctx.mm_token_type_ids is not None
        mm_types = F.pad(ctx.mm_token_type_ids[:, start : start + length], (0, padding), value=0)
        assert ctx.input_ids is not None
        stretch = SequenceContext(
            input_ids=cast("torch.LongTensor", F.pad(ctx.input_ids[:, start : start + length], (0, padding), value=2)),
            cu_seq_lens_q=ctx.cu_seq_lens_q,
            cu_seq_lens_k=ctx.cu_seq_lens_k,
            max_length_q=int(ctx.cu_seq_lens_q[-1]),
            max_length_k=int(ctx.cu_seq_lens_q[-1]),
            device="cpu",
            mm_token_type_ids=mm_types,
            extras={"v41_image_markers": V41ImageMarkersExtra(markers=local_markers, raw_markers=full_markers)},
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
        assert sorted(unexpected) == [
            f"layers.{layer}.mlp.gate.router.e_score_correction_bias_vl" for layer in range(6)
        ]
        for documents, padding in (([[("text", 12)]], 0), ([[("text", 4)], [("text", 5)]], 3)):
            ctx = image_row(documents, padding=padding)
            assert torch.equal(xtuner_logits(model, ctx), xtuner_logits(text, ctx))
            without_types = ctx.copy(mm_token_type_ids=None)
            assert torch.equal(xtuner_logits(model, without_types), xtuner_logits(text, without_types))
        model.train()
        ctx = image_row([[("text", 12)]])
        xtuner_logits(model, ctx).square().mean().backward()
        for part in VISION_PARTS:
            for name, parameter in getattr(model, part).named_parameters():
                assert parameter.grad is not None, name
                assert not parameter.grad.any(), name

    def test_a_stretch_that_reads_no_image_keeps_the_vision_side_in_the_backward_pass(self):
        model = build()
        ctx = image_row([[("text", 4), ("image", *GRIDS[1]), ("text", 6)]])
        images = model._encode_images(ctx, None)
        full_markers = _local_markers(ctx)
        stretch = SequenceContext(
            input_ids=ctx.input_ids[:, 12:],
            cu_seq_lens_q=ctx.cu_seq_lens_q,
            cu_seq_lens_k=ctx.cu_seq_lens_k,
            max_length_q=int(ctx.cu_seq_lens_q[-1]),
            max_length_k=int(ctx.cu_seq_lens_q[-1]),
            device="cpu",
            mm_token_type_ids=ctx.mm_token_type_ids[:, 12:],
            extras={"v41_image_markers": V41ImageMarkersExtra(markers=full_markers[:, 12:], raw_markers=full_markers)},
            shard_start=12,
        )
        hidden = torch.randn(1, 6, model.config.text_config.hidden_size, requires_grad=True)
        model._merge_images(hidden, stretch, images).sum().backward()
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
    def test_a_span_that_does_not_match_its_images_is_refused(self, larger_behind: bool):
        model = build()
        larger = image_row([[("text", 2), ("image", *GRIDS[0])]])
        smaller = image_row([[("text", 2), ("image", *GRIDS[1])]])
        span, images = (smaller, larger) if larger_behind else (larger, smaller)
        ctx = span.copy(pixel_values=images.pixel_values, image_grid_thw=images.image_grid_thw)
        with pytest.raises(ValueError, match="mm_token_type_ids"):
            model(ctx, None)

    def test_images_without_span_markers_extra_are_refused(self):
        model = build()
        ctx = image_row([[("text", 2), ("image", *GRIDS[1])]]).copy(extras={})
        with pytest.raises(ValueError, match="mm_token_type_ids"):
            model(ctx, None)

    def test_images_without_mm_token_types_are_refused(self):
        # v41_image_markers 标记了图像 token 但缺少 ModalityId mm_token_type_ids 时必须 fail-fast。
        model = build()
        ctx = image_row([[("text", 2), ("image", *GRIDS[1])]]).copy(mm_token_type_ids=None)
        with pytest.raises(ValueError, match="mm_token_type_ids"):
            model(ctx, None)

    def test_image_spans_without_images_are_refused(self):
        # 开启图像路由偏置的主干收到带图像 span 却无视觉 inputs_embeds 的行时拒绝前向，纯文本行正常前向；
        # 回归 F10.1：携带 V41ImageMarkersExtra 时 before_stack 读取主机缓存 has_non_text，不触发热路径 .any() 同步。
        model = build()
        with pytest.raises(ValueError, match="images"):
            model.language_model(image_row([[("text", 2), ("image", *GRIDS[1])]]), None)
        # 不含图像 span 的纯文本行不需要 inputs_embeds，且携带 V41ImageMarkersExtra 时无需访问 mm_token_type_ids.any()。
        ctx = image_row([[("text", 8)]])
        assert ctx.get_extra("v41_image_markers", V41ImageMarkersExtra) is not None
        with patch.object(torch.Tensor, "any", side_effect=AssertionError("before_stack must not call .any()")):
            model.language_model.stack_hooks.before_stack(torch.zeros(1, 8, model.config.text_config.hidden_size), ctx)
        with torch_moe_path():
            model.language_model(ctx, None)

    def test_the_backbone_runs_on_the_embeddings_of_a_row_that_also_carries_its_token_ids(self):
        model = build_xtuner(
            tiny_xtuner_config(router=tiny_xtuner_config().router.model_copy(update={"vision_bias": True}))
        )
        ctx = image_row([[("text", 8)]])
        embeddings = torch.randn(1, 8, model.config.hidden_size)
        with torch_moe_path():
            first = model(ctx.copy(inputs_embeds=embeddings), None).logits
            second = model(ctx.copy(inputs_embeds=torch.randn_like(embeddings)), None).logits
            from_ids = model(ctx, None).logits
        assert not torch.equal(first, second)
        assert not torch.equal(first, from_ids) and not torch.equal(second, from_ids)

    def test_the_backbone_gets_the_row_with_its_token_ids_next_to_its_embeddings(self, monkeypatch):
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        seen = {}

        def spy(seq_ctx, loss_ctx, return_router_logits=False):
            seen["ids"] = seq_ctx.input_ids
            seen["embeddings"] = seq_ctx.inputs_embeds
            seen["types"] = seq_ctx.mm_token_type_ids
            seen["markers"] = seq_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
            return DeepseekV41.forward(model.language_model, seq_ctx, loss_ctx, return_router_logits)

        monkeypatch.setattr(model.language_model, "forward", spy)
        with torch_moe_path():
            model(ctx, None)
        assert seen["ids"] is ctx.input_ids and seen["types"] is ctx.mm_token_type_ids
        assert seen["markers"] is ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert seen["embeddings"].shape == (*ctx.input_ids.shape, model.config.text_config.hidden_size)

    @pytest.mark.parametrize("packed", [False, True])
    def test_an_image_span_ends_every_n_gram(self, packed: bool):
        model = build_xtuner(engram_text_config())
        if packed:
            with_image = image_row(
                [[("text", 3), ("image", 4, 4), ("text", 4)], [("text", 2), ("image", 5, 7), ("text", 2)]],
                with_engram=True,
            )
            without = image_row([[("text", 3)], [("text", 4)], [("text", 2)], [("text", 2)]], with_engram=True)
        else:
            with_image = image_row([[("text", 3), ("image", 4, 4), ("text", 4)]], with_engram=True)
            without = image_row([[("text", 3)], [("text", 4)]], with_engram=True)
        hash_ids = cast(torch.Tensor, model.build_row_state(with_image, None).engram_hash_ids)
        state = hash_ids[0]
        assert with_image.mm_token_type_ids is not None and without.mm_token_type_ids is not None
        types = with_image.mm_token_type_ids[0]
        without_hash = cast(torch.Tensor, model.build_row_state(without, None).engram_hash_ids)
        expected = without_hash[0, without.mm_token_type_ids[0] == ModalityId.TEXT]
        torch.testing.assert_close(state[types == ModalityId.TEXT], expected, rtol=0, atol=0)


class TestReadingTheGrid:
    """Grids read on the host via Layer 7's shared vision encoder helper."""

    def test_the_tower_and_the_aligner_read_a_copy_of_the_grid_on_the_host(self, monkeypatch):
        model = build()
        ctx = image_row([WITH_TWO_IMAGES])
        from xtuner.v1.model.deepseek_v41 import aligner as modeling_aligner

        modules = (vision_utils, modeling_vision, modeling_aligner)
        read = []
        for module in modules:
            original = module.check_image_grid

            def check(num_patches, grid_thw, _read=read, _original=original):
                _read.append(grid_thw)
                return _original(num_patches, grid_thw)

            monkeypatch.setattr(module, "check_image_grid", check)
        with torch_moe_path():
            model(ctx, None)
        assert len(read) == 3 and read[0] is ctx.image_grid_thw
        assert all(grid is not ctx.image_grid_thw and grid.device.type == "cpu" for grid in read[1:])
        torch.testing.assert_close(read[1], ctx.image_grid_thw)

    def test_the_empty_image_is_one_patch_of_the_shape_the_data_makes(self):
        model = build()
        patches_t, grid = vision_utils.empty_image_patch(model.vision_tower)
        patch_size = model.vision_tower.config.patch_size
        assert patches_t.shape == (1, 3, patch_size, patch_size) and not patches_t.any()
        assert grid.tolist() == [[1, 1, 1]] and grid.device.type == "cpu"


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
        expected_weights = scores.gather(1, expected_ids)
        expected_weights = expected_weights / (expected_weights.sum(-1, keepdim=True) + 1e-20)
        torch.testing.assert_close(
            results["topk_weights"], expected_weights * router.router_scaling_factor, rtol=0, atol=0
        )
        assert torch.equal(router(logits)["topk_ids"], (scores + router.e_score_correction_bias).topk(2, -1).indices)

    def test_the_names_are_the_released_ones(self):
        model = build()
        backbone, aligner = model.language_model, model.multi_modal_projector
        keys = {key for name in backbone.state_dict() for key in backbone.checkpoint_io.to_hf_key_list(name)}
        assert {"layers.0.ffn.gate.bias", "layers.0.ffn.gate.bias_vl", "layers.5.ffn.gate.bias_vl"} <= keys
        keys = {key for name in aligner.state_dict() for key in aligner.checkpoint_io.to_hf_key_list(name)}
        assert {"aligner.w1.weight", "aligner.w2.weight", "image_start", "image_end", "image_newline"} <= keys
        keys = {
            key
            for name in model.vision_tower.state_dict()
            for key in model.vision_tower.checkpoint_io.to_hf_key_list(name)
        }
        assert {"vision.patch_embed.proj.weight", "vision.norm.weight"} <= keys

    def test_the_image_bias_starts_at_zero_like_the_text_bias(self):
        model = build()
        for layer in model.language_model.layers.values():
            assert not layer.gate.router.e_score_correction_bias.any()
            assert not layer.gate.router.e_score_correction_bias_vl.any()

    def test_the_backbone_without_images_carries_no_image_bias(self):
        model = build_xtuner(tiny_xtuner_config())
        assert not hasattr(model.layers["0"].gate.router, "e_score_correction_bias_vl")

    def test_vision_bias_config_builds_image_bias_router(self):
        from xtuner.v1.model.deepseek_v41.router import DeepseekV41NoAuxRouterConfig

        base = tiny_xtuner_config()
        cfg = base.model_copy()
        cfg.router = base.router.model_copy(update={"vision_bias": True})
        model = build_xtuner(cfg)
        router = model.layers["0"].gate.router
        r_cfg = cast(DeepseekV41NoAuxRouterConfig, cfg.router)
        assert isinstance(r_cfg, DeepseekV41NoAuxRouterConfig) and r_cfg.vision_bias
        assert router.vision_bias and router.e_score_correction_bias_vl.shape == router.e_score_correction_bias.shape


class TestLoading:
    """The checkpoint of the whole tiny model: config, tensors, save/async_save/from_hf round trips."""

    def test_the_config_is_read_from_a_checkpoint(self, tmp_path: Path):
        directory = write_checkpoint(build(), tmp_path / "model")
        config = DeepseekV41BaseConfig.from_hf(directory)
        assert getattr(config.text_config.router, "vision_bias") is True
        assert config.text_config.vocab_size == 64
        assert config.text_config.num_hidden_layers == 6
        assert config.vision_config.num_hidden_layers == VISION["num_hidden_layers"]
        assert config.vision_config.hidden_size == VISION["hidden_size"]
        assert config.projector_config.downsample_ratio == VISION["downsample_ratio"]
        assert config.projector_config.out_hidden_size == config.text_config.hidden_size == 16
        assert config.image_token_id == 129264

    def test_every_tensor_of_a_checkpoint_loads_bitwise(self, tmp_path: Path):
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
                keys = part.checkpoint_io.to_hf_key_list(name)
                for key, piece in zip(keys, tensor.chunk(len(keys), dim=0), strict=True):
                    torch.testing.assert_close(piece.float(), expected[key].float(), rtol=0, atol=0)

    def test_a_checkpoint_without_the_image_bias_is_refused(self, tmp_path: Path):
        directory = write_checkpoint(build(), tmp_path / "model", without=("layers.0.ffn.gate.bias_vl",))
        loaded = build(DeepseekV41BaseConfig.from_hf(directory))
        with pytest.raises(RuntimeError, match="bias_vl"):
            load_on_cpu(loaded, directory, strict=True)

    def test_what_is_saved_loads_back_with_the_image_bias_in_float32(self, tmp_path: Path):
        source = write_checkpoint(build(), tmp_path / "source")
        original_config = json.loads((source / "config.json").read_text())
        raw = {**original_config, "quantization_config": {"quant_method": "fp8"}}
        raw["text_config"] = {**raw["text_config"], "num_nextn_predict_layers": 3, "dspark_block_size": 5}
        (source / "config.json").write_text(json.dumps(raw))
        model = build(DeepseekV41BaseConfig.from_hf(source))
        load_on_cpu(model, source, strict=True)
        parts = ("language_model", "vision_tower", "multi_modal_projector")
        biases = {f"layers.{layer}.mlp.gate.router.e_score_correction_bias_vl" for layer in range(6)}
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
        for name in biases:
            values = original["language_model"][name]
            assert not torch.equal(values, values.to(torch.bfloat16)), name
        model._to_device_dtype(dtype=torch.bfloat16)
        state = model.language_model.state_dict()
        assert biases <= {name for name, tensor in state.items() if tensor.dtype == torch.float32}
        assert any(tensor.dtype == torch.bfloat16 for tensor in state.values())
        saved = tmp_path / "saved"
        async_saved = tmp_path / "async_saved"
        dist.init_process_group("gloo", store=dist.FileStore(str(tmp_path / "store"), 1), rank=0, world_size=1)
        try:
            save_on_cpu(model, saved)
            try:
                assert model.async_save_hf(async_saved).result(timeout=60) == async_saved
            finally:
                model.destroy_async_hf_resources()
        finally:
            dist.destroy_process_group()
        expected_saved_config = json.loads(json.dumps(original_config))
        expected_saved_config["text_config"]["num_nextn_predict_layers"] = 0
        for out_dir in (saved, async_saved):
            assert (out_dir / "model.safetensors.index.json").is_file()
            assert json.loads((source / "config.json").read_text()) == raw
            assert json.loads((out_dir / "config.json").read_text()) == expected_saved_config
            reloaded = build(DeepseekV41BaseConfig.from_hf(out_dir))
            load_on_cpu(reloaded, out_dir, strict=True)
            came_back = {"exact": 0, "rounded": 0}
            for part in parts:
                st, back = getattr(model, part).state_dict(), getattr(reloaded, part).state_dict()
                assert st.keys() == back.keys() == original[part].keys()
                for name, tensor in st.items():
                    was = original[part][name]
                    rounded = tensor.is_floating_point() and tensor.dtype != torch.float32
                    came_back["rounded" if rounded else "exact"] += 1
                    expected = was.to(torch.bfloat16) if rounded else was
                    torch.testing.assert_close(back[name].to(expected.dtype), expected, rtol=0, atol=0)
            assert came_back["exact"] >= len(biases) and came_back["rounded"] > 0

    def test_the_text_backbone_alone_still_loads_a_vision_checkpoint(self, tmp_path: Path):
        directory = write_checkpoint(build(), tmp_path / "model")
        loaded = build_xtuner(DeepseekV41Config.from_hf(directory))
        _, _, missing = load_on_cpu(loaded, directory, strict=True)
        assert not missing
        assert not hasattr(loaded.layers["0"].gate.router, "e_score_correction_bias_vl")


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
            (key,) = module.checkpoint_io.to_hf_key_list(name)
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
        self.checkpoint_io = self

    def named_parameters(self):
        return self._parameters.items()

    def to_hf_key_list(self, name):
        return [f"{self.prefix}.{name}"]


class _CheckedModel:
    """A model, as :func:`check_vision_gradients` reads it."""

    def __init__(self, vision_tower, multi_modal_projector):
        self.vision_tower, self.multi_modal_projector = vision_tower, multi_modal_projector


class _CheckedReference:
    """The reference side of the check, with the identity state-dict
    adapter."""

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
        """A model of two vision parameters against its reference,
        ``deviation`` away on the second one."""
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
    """Reference logits of one XTuner row with images on the local AutoModel
    checkout.

    Single unpadded documents run directly. Packed or padded rows are aligned with AutoModel's
    ``packed_layout`` on both ``input_ids`` and ``vision_token_types`` (inserted alignment slots get
    ``TEXT=-1`` and sequence id 0), then restored to caller coordinates before ``lm_head``.
    """
    from nemo_automodel.components.models.deepseek_v41.packing import packed_layout

    ids = ctx.input_ids
    vision_token_types = _local_markers(ctx).long()
    pv = ctx.pixel_values if pixel_values is None else pixel_values
    grid_hws = ctx.image_grid_thw[:, 1:].contiguous()
    if ctx.cu_seq_lens_q.numel() == 2 and not ctx.num_padding:
        return reference_model(
            ids,
            position_ids=ctx.position_ids,
            attention_mask=ctx.mask.long(),
            pixel_values=pv,
            image_grid_hws=grid_hws,
            vision_token_types=vision_token_types,
        ).logits

    lengths = (ctx.cu_seq_lens_q[1:] - ctx.cu_seq_lens_q[:-1]).tolist()
    lengths[-1] -= ctx.num_padding
    spans = [*lengths[:-1], lengths[-1] + ctx.num_padding] if ctx.num_padding else list(lengths)
    layout = packed_layout(
        torch.tensor([lengths], dtype=torch.long, device=ids.device),
        seq_lens_padded=torch.tensor([spans], dtype=torch.long, device=ids.device),
        input_shape=tuple(ids.shape),
        alignment=reference_model._packed_alignment,
        minimum_length=ids.shape[1],
    )
    backbone = reference_model.model(
        layout.pack(ids, fill=0),
        position_ids=layout.position_ids,
        attention_mask=(layout.sequence_ids > 0).long(),
        packed_seq_ids=layout.sequence_ids,
        pixel_values=pv,
        image_grid_hws=grid_hws,
        vision_token_types=layout.pack(vision_token_types, fill=-1),
    )
    hidden = backbone[0] if isinstance(backbone, tuple) else backbone.hidden_states
    return reference_model.lm_head(layout.restore(hidden).to(dtype=reference_model.lm_head.weight.dtype))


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
    text = engram_text_config() if with_engram else None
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
        vision_types = _local_markers(ctx).long()
        items = reference.processing.image_inputs_from_batch(
            ctx.pixel_values,
            ctx.image_grid_thw[:, 1:].contiguous(),
            vision_types,
            downsample_ratio=VISION["downsample_ratio"],
        )
        with torch.no_grad():
            ours = mine.get_visual_features(ctx.pixel_values, ctx.image_grid_thw)
            model = theirs.model
            their_parts = []
            for item in items:
                patches_i = item.patches.to(
                    device=ctx.pixel_values.device, dtype=model.vision.patch_embed.proj.weight.dtype
                )
                feats = model.aligner(model.vision(patches_i, item.n_vit_h, item.n_vit_w), item.n_vit_h, item.n_vit_w)
                their_parts.append(feats.to(ours.dtype))
            theirs_features = torch.cat(their_parts, dim=0)
        assert torch.isfinite(ours).all() and torch.isfinite(theirs_features).all()
        assert relative_l2(ours, theirs_features) < FORWARD_TOLERANCE


# --------------------------------------------------------------------------- sequence parallelism


def averaged_gradients(model, world_size):
    gradients = {}
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            gradient = parameter.grad.detach().float().clone()
            dist.all_reduce(gradient)
            gradients[name] = gradient / world_size
    return gradients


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

SEQUENCE_PARALLEL_BACKBONES = {"without Engram": False, "with Engram": True}


def _run_on_cpu(rank: int, world_size: int, store: str, output: str, with_engram: bool = False):
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=300)
    )
    try:
        sp_mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("sp",))
        torch.manual_seed(23)
        text = engram_text_config() if with_engram else None
        baseline_model, sp_model = build(vision_language_config(text)), build(vision_language_config(text))
        sp_model.load_state_dict(baseline_model.state_dict())
        whole_model = build(vision_language_config(text, shard_images_over_sequence_parallel=False))
        whole_model.load_state_dict(baseline_model.state_dict())
        baseline_model.train()
        sp_model.train()
        whole_model.train()
        rows = SEQUENCE_PARALLEL_ROWS if not with_engram else SEQUENCE_PARALLEL_ROWS[:-1]
        for documents, padding in rows:
            context = image_row(documents, with_engram=with_engram, seed=5, padding=padding)
            assert context.input_ids is not None
            real = context.mask[0]
            labels = torch.where(real[1:] & real[:-1], context.input_ids[0, 1:], -100)
            labels = torch.cat((labels, torch.full((1,), -100, dtype=torch.long)))
            data: dict[str, Any] = {"seq_ctx": context, "shifted_labels": labels.view(1, -1)}
            patches_of: list[Any] = (
                [context.pixel_values.clone().requires_grad_() for _ in range(3)]
                if context.pixel_values is not None
                else [None] * 3
            )
            read_counts: dict[int, list[tuple[int, int]]] = {}
            hooks = []
            for model, pixels in ((sp_model, patches_of[1]), (whole_model, patches_of[2])):
                seen: list[tuple[int, int]] = []
                read_counts[id(model)] = seen

                def record_patches(module, args, _seen=seen):
                    pv = args[0]
                    _seen.append((pv.shape[0], int(pv.abs().sum()) == 0))

                hooks.append(model.vision_tower.register_forward_pre_hook(record_patches))
            try:
                with torch_moe_path():
                    data["seq_ctx"] = context.copy(pixel_values=patches_of[0])
                    loss_ctx = baseline_model.build_loss_ctx_batch([data], sp_mesh=None)[0]
                    baseline_output = baseline_model(seq_ctx=data["seq_ctx"], loss_ctx=loss_ctx)
                    baseline_output["loss"].backward()
                    outputs = []
                    for model, pixels in ((sp_model, patches_of[1]), (whole_model, patches_of[2])):
                        data["seq_ctx"] = context.copy(pixel_values=pixels)
                        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=sp_mesh)[0]
                        stretched = model(seq_ctx=data["seq_ctx"].split(sp_mesh), loss_ctx=loss_ctx)
                        stretched["loss"].backward()
                        outputs.append((model, stretched, pixels))
            finally:
                for h in hooks:
                    h.remove()

            if context.pixel_values is not None:
                whole = context.pixel_values.shape[0]
                for name, model in (
                    ("the ranks share the images", sp_model),
                    ("every rank encodes every image", whole_model),
                ):
                    counts_gpu = [torch.tensor(0) for _ in range(world_size)]
                    seen = read_counts[id(model)]
                    # 每次前向塔只跑一次真实（或 1 个空补丁 dummy）批次。
                    assert len(seen) == 1, seen
                    n_patches, is_empty = seen[0]
                    dist.all_gather(counts_gpu, torch.tensor(0 if is_empty else n_patches), group=sp_mesh.get_group())
                    counts = [int(count) for count in counts_gpu]
                    if name == "the ranks share the images":
                        assert sum(counts) == whole and max(counts) < whole, (counts, whole)
                    else:
                        assert counts == [whole] * world_size, (counts, whole)
            baseline_gradients = averaged_gradients(baseline_model, world_size)
            seq_len = context.input_ids.shape[-1]
            for name, (model, stretched, pixels) in zip(
                ("the ranks share the images", "every rank encodes every image"), outputs, strict=True
            ):
                torch.testing.assert_close(stretched["loss"], baseline_output["loss"], rtol=LOSS_RTOL, atol=LOSS_ATOL)
                logits = [torch.empty_like(stretched["logits"]) for _ in range(world_size)]
                dist.all_gather(logits, stretched["logits"].contiguous(), group=sp_mesh.get_group())
                vocab = stretched["logits"].shape[-1]
                sp_logits = torch.cat(logits, dim=-2).reshape(-1, vocab)[:seq_len]
                base_logits = baseline_output["logits"].detach().reshape(-1, vocab)[:seq_len]
                torch.testing.assert_close(sp_logits[real], base_logits[real], rtol=LOGITS_RTOL, atol=LOGITS_ATOL)
                gradients = averaged_gradients(model, world_size)
                assert gradients.keys() == baseline_gradients.keys()
                for parameter, expected in baseline_gradients.items():
                    _compare(f"{name}: {parameter}", gradients[parameter], expected)
                if pixels is not None:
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
def test_a_row_with_images_under_sequence_parallelism_matches_the_whole_row(tmp_path: Path, with_engram: bool):
    """SP=2 Gloo parity of loss, gathered logits, averaged parameter grads and
    patch grads (shared vs replicated vision)."""
    world_size = 2
    store, output = tmp_path / "store", tmp_path / "output"
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "XTUNER_TEST_ROW_WORLD_SIZE": str(world_size),
        "XTUNER_TEST_ROW_STORE": str(store),
        "XTUNER_TEST_ROW_OUTPUT": str(output),
        "XTUNER_TEST_ROW_ENGRAM": "1" if with_engram else "0",
    }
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
        outcomes = [process.communicate(timeout=600) for process in processes]
    except subprocess.TimeoutExpired:
        for process in processes:
            process.kill()
        raise
    assert [process.returncode for process in processes] == [0] * world_size, outcomes
    assert output.read_text() == "ok"


def gpu_model(world_size: int):
    text = tiny_xtuner_config(n_routed_experts=world_size)
    text.ep_size = world_size
    config = vision_language_config(text, fully_shard=True, attn_impl="flash_attention", compile_cfg=False)
    with torch.device("meta"):
        model = config.build()
    model.fully_shard(fsdp_config=FSDPConfig(torch_compile=False, ep_size=world_size))
    model.init_weights()
    return model


def next_token_labels(context):
    real = context.mask[0]
    labels = torch.where(real[1:] & real[:-1], context.input_ids[0, 1:], -100)
    labels = torch.cat((labels, torch.full((1,), -100, dtype=torch.long, device=labels.device)))
    return labels.view(1, -1)


def local_shard(value):
    return value.to_local() if isinstance(value, DTensor) else value


@pytest.mark.gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= int(os.getenv("XTUNER_TEST_WORLD_SIZE", "8")),
    "needs the GPUs of XTUNER_TEST_WORLD_SIZE",
)
class TestTheModelOnGpus(DeterministicDDPTestCase):
    """The model with images on GPUs in bfloat16 under FSDP and expert
    parallelism."""

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "8"))

    def test_the_vision_side_gets_a_gradient_on_every_rank(self):
        self.create_pg("cuda")
        world_size = dist.get_world_size()
        torch.manual_seed(0)
        model = gpu_model(world_size)
        model.train()
        # 偶数 rank 纯文本（空图 dummy 分支），奇数 rank 带两图。
        documents = [WITH_TWO_IMAGES] if dist.get_rank() % 2 else [[("text", 5), ("text", 3)]]
        context = image_row(documents, seed=5).to("cuda")
        data = {"seq_ctx": context, "shifted_labels": next_token_labels(context)}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]
        loss = model(seq_ctx=context, loss_ctx=loss_ctx)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        model.scale_and_reduce_grad()
        for part in VISION_PARTS:
            for name, parameter in getattr(model, part).named_parameters():
                gradient = local_shard(parameter.grad) if parameter.grad is not None else None
                assert gradient is not None and torch.isfinite(gradient).all(), name
                size = gradient.detach().float().abs().sum().clone()
                dist.all_reduce(size)
                assert float(size) > 0, name
        gradient = local_shard(model.language_model.embed_tokens.weight.grad)
        assert gradient is not None and torch.isfinite(gradient).all() and float(gradient.abs().sum()) > 0

    @staticmethod
    def _difference(actual, expected):
        actual, expected = actual.flatten().float(), expected.flatten().float()
        norm = float(expected.norm())
        cosine = float(F.cosine_similarity(actual, expected, dim=0)) if norm > 0 else 1.0
        return float((actual - expected).norm()), norm, cosine

    def test_stretches_of_a_row_with_images_match_the_whole_row(self):
        # 验证 8 路 FSDP+EP 下按 SP 切分的含图行与整行参考的 loss 及全参数梯度一致（梯度按全参数对齐后比较）。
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
        encoded = []

        def record_patches(module, args):
            pv = args[0]
            encoded.append(0 if not pv.abs().sum() else pv.shape[0])

        hook = sp_model.vision_tower.register_forward_pre_hook(record_patches)
        data = {"seq_ctx": context, "shifted_labels": next_token_labels(context)}
        try:
            loss_ctx = baseline_model.build_loss_ctx_batch([data], sp_mesh=None)[0]
            baseline = baseline_model(seq_ctx=context, loss_ctx=loss_ctx)
            baseline["loss"].backward()
            loss_ctx = sp_model.build_loss_ctx_batch([data], sp_mesh=sp_mesh)[0]
            stretched = sp_model(seq_ctx=context.split(sp_mesh), loss_ctx=loss_ctx)
        finally:
            hook.remove()
        assert torch.isfinite(stretched["loss"])
        torch.testing.assert_close(stretched["loss"], baseline["loss"], rtol=GPU_LOSS_RTOL, atol=0)
        stretched["loss"].backward()
        read = torch.tensor(encoded, dtype=torch.long, device="cuda")
        reads = [torch.zeros_like(read) for _ in range(world_size)]
        dist.all_gather(reads, read)
        patches_total = (GRIDS[1][0] * GRIDS[1][1]) + 1 + (GRIDS[0][0] * GRIDS[0][1])
        assert sum(int(n) for r in reads for n in r.tolist()) == patches_total
        assert max(int(n) for r in reads for n in r.tolist()) < patches_total
        baseline_model.scale_and_reduce_grad()
        sp_model.scale_and_reduce_grad()
        for part in VISION_PARTS:
            expected = dict(getattr(baseline_model, part).named_parameters())
            for name, parameter in getattr(sp_model, part).named_parameters():
                assert parameter.grad is not None and expected[name].grad is not None, name
                assert torch.isfinite(local_shard(parameter.grad)).all(), f"{name}: non-finite local gradient shard"
                # 8 路 FSDP 下 2 行小分片（如 multi_modal_projector.w1.weight 的 [10:12] 低范数行）会放大良性 BF16 文本 SP
                # 噪声导致余弦边界抖动；按确定性 named_parameters 顺序 all-gather 全参数梯度再比对锁定阈值。
                mine = parameter.grad.full_tensor() if isinstance(parameter.grad, DTensor) else parameter.grad
                theirs = (
                    expected[name].grad.full_tensor()
                    if isinstance(expected[name].grad, DTensor)
                    else expected[name].grad
                )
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


class TestCollatorIntegration:
    """Layer 6 ``deepseek_v41_vl_sft_collator`` 产出的 pack 直接驱动 VL 组合模型前反向。"""

    @staticmethod
    def _item(grids: list[tuple[int, int]], seed: int) -> dict[str, Any]:
        generator = torch.Generator().manual_seed(seed)
        ids: list[int] = []
        span_markers: list[int] = []
        for rows, cols in grids:
            before = torch.randint(0, IMAGE_TOKENS[False], (3,), generator=generator).tolist()
            ids.extend(before)
            span_markers.extend([TEXT] * len(before))
            sid, st = image_span(
                -(-rows // VISION["downsample_ratio"]), -(-cols // VISION["downsample_ratio"]), IMAGE_TOKENS[False]
            )
            ids.extend(sid)
            span_markers.extend(st)
        tail = torch.randint(0, IMAGE_TOKENS[False], (2,), generator=generator).tolist()
        ids.extend(tail)
        span_markers.extend([TEXT] * len(tail))
        markers = torch.tensor([span_markers], dtype=torch.long)
        item: dict[str, Any] = {
            "input_ids": ids,
            "labels": list(ids),
            "num_tokens": len(ids),
            "num_imgs": [len(grids)] if grids else [0],
            "num_img_tokens": [rows * cols for rows, cols in grids] or [0],
            "token_types": markers,
        }
        if grids:
            ps = VISION["patch_size"]
            item["pixel_values"] = torch.randn(sum(r * c for r, c in grids), 3, ps, ps, generator=generator)
            item["image_grid_thw"] = torch.tensor([[1, r, c] for r, c in grids], dtype=torch.long)
        return item

    def test_collated_image_and_text_packs_forward_backward_and_marker_split(self):
        # 双图 pack 与纯文本 pack 经 collator 打包后前反向正常，markers 与 ModalityId 一致。
        image_item = self._item(list(GRIDS), seed=1)
        text_item = self._item([], seed=2)
        packs = deepseek_v41_vl_sft_collator(
            [[image_item], [text_item]],
            pack_max_length=64,
            padding_token_idx=2,
            image_token_id=IMAGE_TOKENS[False],
            downsample_ratio=VISION["downsample_ratio"],
        )
        assert len(packs) == 2
        model = build()
        model.train()
        # CPU 模型显式在 CPU 上构建 loss_ctx，避免 GPU 机器上 CELossConfig.build 默认落到 DEVICE="cuda"。
        lm_loss_cfg = model.language_model.config.lm_loss_cfg
        built_loss_ctxs = [lm_loss_cfg.build(data=pack, sp_mesh=None, device="cpu") for pack in packs]
        lm_loss_ctxs = [ctx for ctx in built_loss_ctxs if ctx is not None]
        assert len(lm_loss_ctxs) == len(packs)
        loss_ctxs = [{"lm": ctx} for ctx in lm_loss_cfg.loss_ctx_cls.build_batches(lm_loss_ctxs)]
        vision_loss_sums = []
        with torch_moe_path():
            for pack, loss_ctx in zip(packs, loss_ctxs, strict=True):
                seq_ctx = pack["seq_ctx"]
                extra = seq_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
                assert extra is not None
                assert set(seq_ctx.mm_token_type_ids.unique().tolist()) <= {0, int(ModalityId.IMAGE)}
                assert torch.equal(extra.markers != TEXT, seq_ctx.mm_token_type_ids == int(ModalityId.IMAGE))
                model.zero_grad(set_to_none=True)
                out = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)
                assert out.loss is not None and torch.isfinite(out.loss) and out.loss.requires_grad
                out.loss.backward()
                grads = [p.grad for p in model.vision_tower.parameters() if p.grad is not None]
                assert len(grads) == sum(1 for _ in model.vision_tower.parameters())
                vision_loss_sums.append(float(sum(g.abs().sum() for g in grads)))
        assert vision_loss_sums[0] > 0.0 and vision_loss_sums[1] == 0.0


class TestZeroHostSyncAndReplayCompat:
    """DeepSeek-V4.1 视觉拼接热路径零主机同步（无 .item()/.tolist()/nonzero）及
    vl_replay_stage2 构造路径兼容。"""

    def test_merge_images_zero_host_sync_and_sp_bitwise_equivalence(self, monkeypatch):
        # SP=1 多图/纯文本与 SP=2 分片热路径执行 _merge_images 时零 .item()/.tolist()/nonzero 同步，且 SP=2 与 SP=1 数值和梯度逐位一致
        # 示例:
        #   WITH_TWO_IMAGES (SP=1) vs split(SP=2) rank0/rank1 -> cat(merged_r0, merged_r1)[:, :L] == merged_sp1 (rtol=0, atol=0)
        #   纯文本行 whole_image_count=0, has_non_text=False -> 直接跳过 scatter，零同步
        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: group.get_local_rank())

        class _FakeSPMesh:
            def __init__(self, size: int, rank: int) -> None:
                self._size, self._rank = size, rank

            def size(self) -> int:
                return self._size

            def get_local_rank(self) -> int:
                return self._rank

            def get_group(self):
                return self

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices:
            model = build().to(dev)
            ctx = image_row([WITH_TWO_IMAGES]).to(dev)
            assert ctx.image_grid_thw is not None and ctx.image_grid_thw.device.type == "cpu"
            assert ctx.pixel_values is not None and ctx.pixel_values.device.type == "cpu"

            width = model.config.text_config.hidden_size
            seq_len = _local_markers(ctx).shape[1]
            torch.manual_seed(7)
            hidden_base = torch.randn(1, seq_len, width, device=dev)
            images_base = crafted_images(ctx, width)

            hidden_sp1 = hidden_base.clone().requires_grad_(True)
            images_sp1 = AlignedImages(
                features=images_base.features.to(dev).clone().requires_grad_(True),
                image_start=images_base.image_start.to(dev).clone().requires_grad_(True),
                image_end=images_base.image_end.to(dev).clone().requires_grad_(True),
                image_newline=images_base.image_newline.to(dev).clone().requires_grad_(True),
            )
            text_ctx = image_row([[("text", 8)]]).to(dev)
            text_hidden = torch.randn(1, 8, width, device=dev)
            empty_images = AlignedImages(
                features=torch.empty(0, width, device=dev),
                image_start=images_base.image_start.to(dev),
                image_end=images_base.image_end.to(dev),
                image_newline=images_base.image_newline.to(dev),
            )

            ctx_r0 = ctx.split(_FakeSPMesh(2, 0))  # type: ignore[arg-type]
            ctx_r1 = ctx.split(_FakeSPMesh(2, 1))  # type: ignore[arg-type]
            pad_len = (-seq_len) % 2
            padded_hidden = F.pad(hidden_base, (0, 0, 0, pad_len))
            shard_len = padded_hidden.shape[1] // 2
            h_r0 = padded_hidden[:, :shard_len].clone().requires_grad_(True)
            h_r1 = padded_hidden[:, shard_len:].clone().requires_grad_(True)
            images_sp2 = AlignedImages(
                features=images_base.features.to(dev).clone().requires_grad_(True),
                image_start=images_base.image_start.to(dev).clone().requires_grad_(True),
                image_end=images_base.image_end.to(dev).clone().requires_grad_(True),
                image_newline=images_base.image_newline.to(dev).clone().requires_grad_(True),
            )

            with (
                patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected .item() sync")),
                patch.object(torch.Tensor, "tolist", side_effect=AssertionError("unexpected .tolist() sync")),
                patch.object(torch, "nonzero", side_effect=AssertionError("unexpected torch.nonzero() sync")),
            ):
                merged_sp1 = model._merge_images(hidden_sp1, ctx, images_sp1)
                merged_text = model._merge_images(text_hidden, text_ctx, empty_images)
                merged_r0 = model._merge_images(h_r0, ctx_r0, images_sp2)
                merged_r1 = model._merge_images(h_r1, ctx_r1, images_sp2)

                # 缺失 v41_image_markers 但携带 mm_token_type_ids 时同样零 .item() 同步立即报错
                no_extra_ctx = text_ctx.copy(extras={})
                with pytest.raises(ValueError, match="v41_image_markers"):
                    model._merge_images(text_hidden, no_extra_ctx, empty_images)

            torch.testing.assert_close(merged_text, text_hidden, rtol=0, atol=0)
            merged_sp2 = torch.cat([merged_r0, merged_r1], dim=1)[:, :seq_len]
            torch.testing.assert_close(merged_sp2, merged_sp1, rtol=0, atol=0)

            grad_w = torch.randn_like(merged_sp1)
            (merged_sp1 * grad_w).sum().backward()
            grad_w_pad = F.pad(grad_w, (0, 0, 0, pad_len))
            ((merged_r0 * grad_w_pad[:, :shard_len]).sum() + (merged_r1 * grad_w_pad[:, shard_len:]).sum()).backward()
            assert hidden_sp1.grad is not None and h_r0.grad is not None and h_r1.grad is not None
            torch.testing.assert_close(
                torch.cat([h_r0.grad, h_r1.grad], dim=1)[:, :seq_len], hidden_sp1.grad, rtol=0, atol=0
            )
            torch.testing.assert_close(images_sp2.features.grad, images_sp1.features.grad, rtol=0, atol=0)
            # 边界符在多个位置被广播求和，SP=1 整行归约与 SP=2 分片再求和存在浮点加法结合律 1 ULP 舍入差。
            for field in ("image_start", "image_end", "image_newline"):
                torch.testing.assert_close(
                    getattr(images_sp2, field).grad, getattr(images_sp1, field).grad, rtol=1e-6, atol=1e-6
                )

    def test_vl_replay_stage2_construction_path_and_cuda_prepare_zero_sync(self):
        # 复现 vl_replay_stage2 构造路径（默认 V41ImageMarkersExtra(markers=...) + CPU image_grid_thw），
        # 验证 .to(device) 后 grid 留 CPU 且 _prepare_llm_inputs 在目标设备上零 GPU->CPU 同步。
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model = build().to(dev)
        model.train()

        # 按 vl_replay_stage2.py:86-119 方式构造：未显式传 whole_image_count/has_non_text，纯 CPU grid/pixels。
        row = image_row([WITH_TWO_IMAGES])
        assert row.input_ids is not None and row.pixel_values is not None and row.image_grid_thw is not None
        markers = _local_markers(row).clone()
        mm_token_type_ids = torch.full_like(markers, int(ModalityId.TEXT))
        mm_token_type_ids[markers != TEXT] = int(ModalityId.IMAGE)
        grids_before = row.image_grid_thw.tolist()
        replay_ctx = SequenceContext(
            input_ids=row.input_ids.clone(),
            cu_seq_lens_q=row.cu_seq_lens_q.clone(),
            cu_seq_lens_k=row.cu_seq_lens_k.clone(),
            max_length_q=int(row.max_length_q.item()),
            max_length_k=int(row.max_length_k.item()),
            num_padding=row.num_padding,
            image_grid_thw=row.image_grid_thw.clone(),
            pixel_values=row.pixel_values.clone(),
            num_img_tokens=[[rows * cols] for _, rows, cols in grids_before],
            mm_token_type_ids=mm_token_type_ids,
            extras={"v41_image_markers": V41ImageMarkersExtra(markers=markers)},
        )
        grid_ref = replay_ctx.image_grid_thw
        extra_cpu = replay_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert extra_cpu is not None and extra_cpu.whole_image_count > 0 and extra_cpu.has_non_text is True

        replay_ctx.to(dev)
        assert replay_ctx.image_grid_thw is grid_ref and replay_ctx.image_grid_thw.device.type == "cpu"
        assert replay_ctx.pixel_values is not None and replay_ctx.pixel_values.device.type == "cpu"
        assert replay_ctx.image_grid_thw.tolist() == grids_before

        real_item = torch.Tensor.item
        real_tolist = torch.Tensor.tolist
        real_cpu = torch.Tensor.cpu

        def _guard_cuda(op_name: str, orig):
            def _wrapped(self: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
                if self.device.type != "cpu":
                    raise AssertionError(f"unexpected {op_name} on non-CPU tensor ({self.device})")
                return orig(self, *args, **kwargs)

            return _wrapped

        with (
            patch.object(torch.Tensor, "item", _guard_cuda("Tensor.item", real_item)),
            patch.object(torch.Tensor, "tolist", _guard_cuda("Tensor.tolist", real_tolist)),
            patch.object(torch.Tensor, "cpu", _guard_cuda("Tensor.cpu", real_cpu)),
        ):
            embedded = model._prepare_llm_inputs(replay_ctx)

        assert embedded.device.type == dev and torch.isfinite(embedded).all()
        embedded.square().mean().backward()
        assert all(p.grad is not None for p in model.vision_tower.parameters())
        assert sum(float(p.grad.abs().sum()) for p in model.vision_tower.parameters() if p.grad is not None) > 0.0
