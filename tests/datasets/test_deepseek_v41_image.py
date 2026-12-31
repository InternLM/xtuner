# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 image preprocessing: sizing, padding, patches and the layout
of an image span.

The comparison with the processor of the AutoModel recipes needs a source checkout of AutoModel; it
runs when ``XTUNER_TEST_AUTOMODEL_DIR`` is set.
"""

import numpy as np
import pytest
import torch
from PIL import Image, ImageOps

from tests.model.deepseek_v41._helpers.deepseek_v41_automodel import (
    automodel_deepseek_v41_available,
    load_automodel_deepseek_v41,
)
from tests.model.deepseek_v41._helpers.deepseek_v41_vision import write_checkpoint_config
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    TEXT,
    image_span,
    llm_grid,
    num_image_tokens,
)
from xtuner.v1.datasets.mllm_tokenize_fn.deepseek_v41_image import (
    ImageSizing,
    load_image_sizing,
    plan_image_grid,
    preprocess_image,
)


# (width, height): padded width, padded height, patch columns, patch rows, token columns, token rows,
# tokens of the image span.
SIZING_TABLE = {
    (896, 672): (896, 672, 64, 48, 22, 16, 370),
    (378, 391): (546, 560, 39, 40, 13, 14, 198),
    (1920, 1080): (1708, 966, 122, 69, 41, 23, 968),
    (2240, 2240): (1302, 1302, 93, 93, 31, 31, 994),
    (3136, 448): (3136, 448, 224, 32, 75, 11, 838),
    (448, 3136): (448, 3136, 32, 224, 11, 75, 902),
}
# Small images land on the 546 x 546 canvas: those under the minimum of 295936 pixels are enlarged
# to it.
for _size in ((1, 1), (100, 100), (544, 544)):
    SIZING_TABLE[_size] = (546, 546, 39, 39, 13, 13, 184)


def _summary(grid):
    return (
        grid.width,
        grid.height,
        grid.n_vit_w,
        grid.n_vit_h,
        grid.n_llm_w,
        grid.n_llm_h,
        grid.num_tokens,
    )


def _random_image(width, height, generator):
    pixels = torch.randint(0, 256, (height, width, 3), dtype=torch.uint8, generator=generator)
    return Image.fromarray(pixels.numpy())


def _canvas(patches, grid):
    """The padded image, put back together from the patches."""
    patch = grid.width // grid.n_vit_w
    return (
        patches.float()
        .view(grid.n_vit_h, grid.n_vit_w, 3, patch, patch)
        .permute(2, 0, 3, 1, 4)
        .reshape(3, grid.height, grid.width)
    )


def _scaled_pixels(image):
    pixels = torch.from_numpy(np.asarray(image, dtype=np.float32).transpose(2, 0, 1).copy()) / 255
    return ((pixels - 0.5) / 0.5).to(torch.bfloat16)


class TestSizing:
    @pytest.mark.parametrize("size, expected", sorted(SIZING_TABLE.items()))
    def test_sizing_follows_the_released_rules(self, size, expected):
        assert _summary(plan_image_grid(*size)) == expected

    def test_every_image_fits_the_token_budget_and_keeps_its_aspect_ratio(self):
        generator = torch.Generator().manual_seed(0)
        sizing = ImageSizing()
        for low, high in ((1, 40), (40, 600), (600, 3000), (3000, 12000)):
            for _ in range(2000):
                width = int(torch.randint(low, high, (1,), generator=generator))
                height = int(torch.randint(low, high, (1,), generator=generator))
                grid = plan_image_grid(width, height, sizing)
                assert grid.width % sizing.patch_size == 0 and grid.height % sizing.patch_size == 0
                assert grid.num_tokens <= sizing.max_image_tokens
                assert grid.num_patches == grid.n_vit_h * grid.n_vit_w
                assert (grid.n_llm_h, grid.n_llm_w) == llm_grid(grid.n_vit_h, grid.n_vit_w, sizing.downsample_ratio)
                assert grid.num_tokens == num_image_tokens(grid.n_llm_h, grid.n_llm_w)
                if min(width, height) >= 28:
                    # Padding adds less than one patch to each edge, so the canvas stays close to the
                    # aspect ratio of the image.
                    assert 0.9 < (grid.width / grid.height) / (width / height) < 1.1

    def test_an_image_without_a_size_is_refused(self):
        with pytest.raises(ValueError, match="positive size"):
            plan_image_grid(0, 10)
        with pytest.raises(ValueError, match="positive size"):
            plan_image_grid(10, -1)


class TestPatches:
    def test_patches_are_the_padded_canvas(self, tmp_path):
        generator = torch.Generator().manual_seed(0)
        for width, height in ((100, 100), (896, 672), (378, 391)):
            path = tmp_path / f"{width}x{height}.png"
            _random_image(width, height, generator).save(path)
            with Image.open(path) as source:
                patches, grid = preprocess_image(source)
                # The same padding, straight from PIL.
                padded = ImageOps.pad(source.convert("RGB"), (grid.width, grid.height), color=(127, 127, 127))

            assert patches.dtype == torch.bfloat16
            assert patches.shape == (grid.num_patches, 3, 14, 14)
            assert torch.equal(_canvas(patches, grid), _scaled_pixels(padded).float())

    @pytest.mark.parametrize(
        "color, value",
        [((0, 0, 0), -1.0), ((255, 255, 255), 1.0), ((127, 127, 127), (127 / 255 - 0.5) / 0.5)],
    )
    def test_pixels_are_scaled_to_minus_one_to_one(self, color, value):
        patches, _ = preprocess_image(Image.new("RGB", (896, 672), color=color))
        assert torch.all(patches == torch.tensor(value, dtype=torch.bfloat16))

    def test_an_image_is_padded_with_gray_and_never_stretched(self):
        """The left half of the image is red and the right half blue: neither
        half is wider than half of the canvas, give or take the padding."""
        pixels = np.zeros((501, 1000, 3), dtype=np.uint8)
        pixels[:, :500] = (255, 0, 0)
        pixels[:, 500:] = (0, 0, 255)
        patches, grid = preprocess_image(Image.fromarray(pixels))
        red_channel = _canvas(patches, grid)[0, grid.height // 2]
        width = grid.width
        # The halves themselves, away from the padding on the edges and from the boundary.
        assert torch.all(red_channel[14 : width // 2 - 14] == 1.0)
        assert torch.all(red_channel[width // 2 + 14 : width - 14] == -1.0)
        # The padding is gray, at most one patch wide, on the edges.
        gray = ((red_channel > -0.01) & (red_channel < 0)).nonzero().flatten().tolist()
        assert all(column < 14 or column >= width - 14 for column in gray)


class TestImageSpanLayout:
    def test_image_span_layout(self):
        ids, types = image_span(2, 3, 7)
        assert ids == [7] * 10
        assert types == [IMAGE_START] + [IMAGE] * 3 + [IMAGE_NEW_LINE] + [IMAGE] * 3 + [IMAGE_NEW_LINE] + [IMAGE_END]
        assert num_image_tokens(2, 3) == len(types)
        # -1 is text, matching official DeepSeek-V4.1 `token_types`; the image span is 0 to 3.
        assert (TEXT, IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END) == (-1, 0, 1, 2, 3)

    def test_llm_grid_rounds_up(self):
        assert llm_grid(3, 6, 3) == (1, 2)
        assert llm_grid(4, 7, 3) == (2, 3)


class TestCheckpointSettings:
    def test_sizing_is_read_from_the_checkpoint(self, tmp_path):
        sizing, image_token_id = load_image_sizing(write_checkpoint_config(tmp_path))
        assert sizing == ImageSizing()
        assert image_token_id == 129264
        sizing, _ = load_image_sizing(write_checkpoint_config(tmp_path / "small", max_image_tokens=256))
        assert sizing.max_image_tokens == 256 and sizing.patch_size == 14

    def test_another_checkpoint_or_an_aspect_ratio_cap_is_refused(self, tmp_path):
        for name, change, error, match in (
            ("text", {"model_type": "deepseek_v41_text"}, ValueError, "Not a DeepSeek-V4.1 checkpoint"),
            ("ratio", {"max_wh_ratio": 4}, NotImplementedError, "max_wh_ratio"),
        ):
            with pytest.raises(error, match=match):
                load_image_sizing(write_checkpoint_config(tmp_path / name, **change))

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"patch_size": 0}, "patch_size"),
            ({"downsample_ratio": 0}, "downsample_ratio"),
            ({"min_pixels": -1}, "min_pixels"),
            ({"max_image_tokens": 3}, "max_image_tokens"),
        ],
    )
    def test_sizing_rules_are_checked(self, kwargs, match):
        with pytest.raises(ValueError, match=match):
            ImageSizing(**kwargs)


needs_reference = pytest.mark.skipif(not automodel_deepseek_v41_available(), reason="AutoModel is not importable")


class TestAgainstTheAutomodelRecipes:
    @needs_reference
    def test_sizing(self):
        load_automodel_deepseek_v41()
        from nemo_automodel.components.models.deepseek_v41.config import DeepseekV41VisionConfig
        from nemo_automodel.components.models.deepseek_v41.processing import _plan_image_grid

        generator = torch.Generator().manual_seed(0)
        vision = DeepseekV41VisionConfig()
        sizes = list(SIZING_TABLE)
        sizes += [
            (
                int(torch.randint(1, 8000, (1,), generator=generator)),
                int(torch.randint(1, 8000, (1,), generator=generator)),
            )
            for _ in range(2000)
        ]
        for width, height in sizes:
            grid = plan_image_grid(width, height)
            theirs = _plan_image_grid(width, height, vision)
            assert (grid.height, grid.width, grid.n_vit_h, grid.n_vit_w, grid.n_llm_h, grid.n_llm_w) == (
                theirs.height,
                theirs.width,
                theirs.vit_height,
                theirs.vit_width,
                theirs.llm_height,
                theirs.llm_width,
            )

    @needs_reference
    def test_patches(self, tmp_path):
        load_automodel_deepseek_v41()
        from nemo_automodel.components.models.deepseek_v41.config import DeepseekV41VisionConfig
        from nemo_automodel.components.models.deepseek_v41.processing import _preprocess_image

        generator = torch.Generator().manual_seed(0)
        vision = DeepseekV41VisionConfig()
        for size in ((100, 100), (896, 672), (378, 391), (1920, 1080), (16, 3000)):
            path = tmp_path / f"{size[0]}x{size[1]}.png"
            _random_image(*size, generator).save(path)
            with Image.open(str(path)) as source:
                ours, grid = preprocess_image(source)
            theirs, their_grid = _preprocess_image(str(path), vision)
            assert grid.num_tokens == their_grid.llm_height * (their_grid.llm_width + 1) + 2
            assert torch.equal(ours, theirs)
