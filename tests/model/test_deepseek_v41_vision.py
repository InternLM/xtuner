# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 vision tower and aligner: the 2D rotary embedding, the images
of a pack, the merge of the aligner, the checkpoint names and the loading.

The comparison with the official inference code and the loading of the released weights need
``XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`` (a checkpoint directory); the comparison with the vision tower
of the AutoModel recipes also needs a source checkout of AutoModel in ``XTUNER_TEST_AUTOMODEL_DIR``.
"""

import importlib.util
import json
import os
import unittest
from contextlib import nullcontext
from functools import cache, partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate, Shard

from xtuner._testing import DeterministicDDPTestCase
from xtuner._testing.deepseek_v41_automodel import automodel_deepseek_v41_available, load_automodel_deepseek_v41
from xtuner._testing.deepseek_v41_vision_checkpoint import DELIMITERS, write_vision_checkpoint
from xtuner.v1.config import FSDPConfig
from xtuner.v1.model import BaseModel
from xtuner.v1.model.base import XTunerBaseModelConfig
from xtuner.v1.model.compose.base import init_world_mesh
from xtuner.v1.model.compose.deepseek_v41 import DeepseekV41AlignerConfig, DeepseekV41VisionConfig
from xtuner.v1.model.compose.deepseek_v41.modeling_aligner import _merge_image
from xtuner.v1.model.compose.deepseek_v41.modeling_vision import (
    DeepseekV41VisionModel,
    DeepseekV41VisionRMSNorm,
    apply_vision_rotary,
    vision_cos_sin,
)
from xtuner.v1.model.compose.deepseek_v41.vision_utils import check_image_grid, image_shards, merged_tokens
from xtuner.v1.model.utils.checkpointing import apply_activation_checkpointing


RELEASED_WEIGHTS = "XTUNER_TEST_DEEPSEEK_V41_WEIGHTS"
CHECKPOINT = os.environ.get(RELEASED_WEIGHTS)

# The relative difference two float32 forwards of the same network may show when they do not run
# the same operations in the same order. Measured on the released weights, 32 blocks, against the
# official inference code: 4.2e-7 for the tower and 2.7e-7 for the aligner. Against the AutoModel
# recipes the small tower, the aligner and the gradient of the patches were bit for bit where it was
# measured (relative difference 0, one CPU, 2026-12-15); the tests keep the tolerance for machines
# whose libraries add in another order.
FORWARD_TOLERANCE = 1e-5

# A small tower. A head is 16 wide, so a rotary table of 8 entries per patch.
VISION = {
    "num_hidden_layers": 3,
    "hidden_size": 64,
    "num_attention_heads": 4,
    "intermediate_size": 96,
    "patch_size": 7,
    "rope_theta": 10000.0,
    "downsample_ratio": 2,
}
TEXT_HIDDEN = 80
# The patch rows of the first grid are not a multiple of the merge ratio, those of the second are.
GRIDS = ((5, 7), (4, 4))


def vision_config(**kwargs) -> DeepseekV41VisionConfig:
    tower = {name: value for name, value in VISION.items() if name != "downsample_ratio"}
    return DeepseekV41VisionConfig(**tower | {"attn_impl": "eager_attention", "fully_shard": False} | kwargs)


def aligner_config(**kwargs) -> DeepseekV41AlignerConfig:
    return DeepseekV41AlignerConfig(
        **{
            "vision_hidden_size": VISION["hidden_size"],
            "downsample_ratio": VISION["downsample_ratio"],
            "out_hidden_size": TEXT_HIDDEN,
            "fully_shard": False,
        }
        | kwargs
    )


def initialized(model):
    torch.manual_seed(0)
    model.init_weights()
    return model


def grid_thw(*grids: tuple[int, int]) -> torch.Tensor:
    return torch.tensor([[1, height, width] for height, width in grids], dtype=torch.long).reshape(-1, 3)


def patches(height: int, width: int, seed: int, patch_size: int = VISION["patch_size"]) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    patch = patch_size
    return torch.randn(height * width, 3, patch, patch, generator=generator)


def relative_difference(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).norm() / expected.norm()).item()


class _TowerUnderAShardingParent(BaseModel):
    """A model that shards itself over a tower, as a compose model does: the tower is
    sharded by its own ``fully_shard`` only if its configuration says so, and whatever it
    leaves unsharded belongs to the model's own FSDP unit."""

    def __init__(self, tower: DeepseekV41VisionModel) -> None:
        super().__init__(XTunerBaseModelConfig(compile_cfg=False))  # type: ignore[arg-type]
        self.vision_tower = tower

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        return self.vision_tower(pixel_values, grid_thw)

    def fully_shard(self, fsdp_config: FSDPConfig):  # type: ignore[override]
        self.fsdp_config = fsdp_config
        self.vision_tower.fully_shard(fsdp_config)
        self.fsdp_mesh = init_world_mesh()
        self._world_mesh = self.fsdp_mesh
        self.precision.set_default_mp_policy(
            MixedPrecisionPolicy(param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype)
        )
        self._fully_shard(
            mesh=self.fsdp_mesh, reshard_after_forward=fsdp_config.reshard_after_forward, offload_policy=None
        )
        return self


def load_on_cpu(model, source, strict: bool = False):
    """Load a checkpoint into a model that lives on the CPU. Nothing is
    patched: without an accelerator the base class takes its own CPU path,
    and with one its profiling and its wait for the accelerator run as they
    are."""
    return model.from_hf(source, strict=strict)


def save_on_cpu(model, target):
    """Save a model on the CPU, as :func:`load_on_cpu` loads one: the base
    class profiles accelerator memory while saving and empties the accelerator
    cache before the save; a CPU-only process has neither."""
    with (
        patch("xtuner.v1.model.base.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
        patch("xtuner.v1.model.base.DEVICE_MODULE", SimpleNamespace(empty_cache=lambda: None)),
    ):
        model.save_hf(target)


def official_arguments(**overrides) -> SimpleNamespace:
    """The arguments the official inference code configures its tower and
    aligner with, for the small tower."""
    values = {
        "vision_patch_size": VISION["patch_size"],
        "vision_dim": VISION["hidden_size"],
        "vision_n_heads": VISION["num_attention_heads"],
        "vision_n_layers": VISION["num_hidden_layers"],
        "vision_inter_dim": VISION["intermediate_size"],
        "vision_rope_theta": VISION["rope_theta"],
        "vision_downsample_ratio": VISION["downsample_ratio"],
        "dim": TEXT_HIDDEN,
    }
    return SimpleNamespace(**(values | overrides))


@pytest.fixture(scope="module")
def official():
    """The vision tower and the aligner of the release, read from the
    checkpoint directory by path."""
    spec = importlib.util.spec_from_file_location("official_vision", Path(CHECKPOINT) / "inference" / "vision.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def automodel_vision():
    """The vision tower and the aligner of the AutoModel recipes, in
    float32."""
    config = load_automodel_deepseek_v41().config.DeepseekV41Config(
        text_config={"hidden_size": TEXT_HIDDEN}, vision_config=VISION, dtype="float32"
    )
    from nemo_automodel.components.models.deepseek_v41.vision import (
        DeepseekV41VisionAligner,
        DeepseekV41VisionTransformer,
    )

    return SimpleNamespace(
        tower=DeepseekV41VisionTransformer(config).float(), aligner=DeepseekV41VisionAligner(config).float()
    )


class TestVisionConfig:
    def test_the_defaults_are_the_released_dimensions(self):
        config = DeepseekV41VisionConfig()
        assert (config.num_hidden_layers, config.hidden_size, config.num_attention_heads) == (32, 1024, 16)
        assert (config.intermediate_size, config.patch_size, config.rope_theta) == (2816, 14, 10000.0)
        assert config.rms_norm_eps == 1e-6
        assert config.head_dim == 64 and config.rope_dim == 32
        aligner = DeepseekV41AlignerConfig()
        assert (aligner.vision_hidden_size, aligner.downsample_ratio, aligner.out_hidden_size) == (1024, 3, 5120)

    def test_nothing_is_compiled_by_default(self):
        # 视觉块默认不编译：补丁的形状一张图一个样，带视觉侧的示例配置也把编译整个关掉。
        tiny = dict(hidden_size=64, intermediate_size=96, patch_size=7, num_attention_heads=4, num_hidden_layers=1)
        tower = DeepseekV41VisionConfig(**tiny).build()
        assert tower.default_compile_cfg == {}

    @pytest.mark.parametrize("hidden_size, num_attention_heads", [(60, 4), (64, 3), (66, 4), (64, 0)])
    def test_a_head_dimension_without_the_rotary_pairs_is_refused(self, hidden_size, num_attention_heads):
        with pytest.raises(ValueError):
            DeepseekV41VisionConfig(hidden_size=hidden_size, num_attention_heads=num_attention_heads)

    def test_a_rope_theta_that_is_not_positive_is_refused(self):
        # 旋转基不是正数时配置直接拒绝；发布版里这一项存的是整数 10000，照样接受。
        assert DeepseekV41VisionConfig(rope_theta=10000).rope_theta == 10000.0
        with pytest.raises(ValueError):
            DeepseekV41VisionConfig(rope_theta=0)

    def test_the_configs_are_read_from_a_checkpoint(self, tmp_path):
        directory, _ = write_vision_checkpoint(tmp_path / "checkpoint", VISION, TEXT_HIDDEN)
        vision = DeepseekV41VisionConfig.from_hf(directory)
        assert vision.num_hidden_layers == 3 and vision.hidden_size == 64 and vision.num_attention_heads == 4
        assert (vision.intermediate_size, vision.patch_size, vision.rope_theta) == (96, 7, 10000.0)
        # A checkpoint without the epsilon runs with the class's default.
        assert vision.rms_norm_eps == 1e-6
        aligner = DeepseekV41AlignerConfig.from_hf(directory)
        assert (aligner.vision_hidden_size, aligner.downsample_ratio, aligner.out_hidden_size) == (64, 2, 80)

    def test_the_norm_epsilon_of_the_checkpoint_is_read(self, tmp_path):
        directory, _ = write_vision_checkpoint(tmp_path / "checkpoint", {**VISION, "rms_norm_eps": 1e-5}, TEXT_HIDDEN)
        assert DeepseekV41VisionConfig.from_hf(directory).rms_norm_eps == 1e-5

    def test_another_checkpoint_is_refused(self, tmp_path):
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v3"}))
        with pytest.raises(ValueError, match="Not a DeepSeek-V4.1 checkpoint"):
            DeepseekV41VisionConfig.from_hf(tmp_path)
        with pytest.raises(ValueError, match="Not a DeepSeek-V4.1 checkpoint"):
            DeepseekV41AlignerConfig.from_hf(tmp_path)

    def test_the_images_are_shared_over_the_sequence_parallel_ranks_unless_turned_off(self, tmp_path):
        assert DeepseekV41VisionConfig().shard_images_over_sequence_parallel
        off = DeepseekV41VisionConfig(shard_images_over_sequence_parallel=False)
        assert off.shard_images_over_sequence_parallel is False
        # A checkpoint says nothing about it: its config keeps the default.
        directory, _ = write_vision_checkpoint(tmp_path / "checkpoint", VISION, TEXT_HIDDEN)
        assert DeepseekV41VisionConfig.from_hf(directory).shard_images_over_sequence_parallel


class TestVisionRotary:
    def test_the_table_grows_with_the_row_then_with_the_column(self):
        cos, sin = vision_cos_sin(2, 3, 8, 10000.0, "cpu")
        assert cos.shape == sin.shape == (6, 1, 8)
        assert cos.dtype == sin.dtype == torch.float32
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8))
        for row, column in ((0, 0), (0, 2), (1, 0), (1, 2)):
            angle = torch.cat([row * inv_freq, column * inv_freq])
            position = row * 3 + column
            torch.testing.assert_close(cos[position, 0], angle.cos(), rtol=0, atol=0)
            torch.testing.assert_close(sin[position, 0], angle.sin(), rtol=0, atol=0)

    def test_an_entry_turns_by_the_angle_of_its_axis(self):
        cos, sin = vision_cos_sin(1, 2, 8, 10000.0, "cpu")
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8))
        x = torch.zeros(2, 1, 16)
        # Entry 2 is a row entry, entry 6 a column entry; both use the third frequency.
        x[1, 0, 2] = x[1, 0, 6] = 1.0
        out = apply_vision_rotary(x, cos, sin)
        # The first patch, at the corner of the image, is not turned.
        torch.testing.assert_close(out[0, 0], x[0, 0], rtol=0, atol=0)
        # The second patch is one column to the right: its row entries stay, its column entries turn.
        assert out[1, 0, 2] == 1.0 and out[1, 0, 10] == 0.0
        assert out[1, 0, 6] == pytest.approx(cos[1, 0, 6].item()) and out[1, 0, 14] == pytest.approx(
            sin[1, 0, 6].item()
        )
        assert cos[1, 0, 6].item() == pytest.approx(torch.cos(inv_freq[2]).item())

    def test_the_rotation_keeps_the_length_of_every_head(self):
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(9, 4, 16, generator=generator)
        cos, sin = vision_cos_sin(3, 3, 8, 10000.0, "cpu")
        out = apply_vision_rotary(x, cos, sin)
        torch.testing.assert_close(out.norm(dim=-1), x.norm(dim=-1), rtol=1e-5, atol=1e-6)
        # Computed in float32, returned in the dtype of the input.
        out_bfloat16 = apply_vision_rotary(x.to(torch.bfloat16), cos, sin)
        assert out_bfloat16.dtype == torch.bfloat16


class TestVisionNorm:
    """The RMSNorm computes in float32 and refuses a weight that is not float32 in training."""

    def test_a_norm_that_lost_its_float32_weight_refuses_to_run_in_training(self):
        # 父模型接管没自己切分的视觉塔时，会把声明为 fp32 的权重转成 bf16：塔处于训练模式时报错而不是静默舍入；
        # eval 模式（包括冻结的塔）不报。
        norm = DeepseekV41VisionRMSNorm(8).to(torch.bfloat16)
        with pytest.raises(RuntimeError, match="not float32"):
            norm(torch.randn(2, 8, dtype=torch.bfloat16))
        norm.eval()
        norm(torch.randn(2, 8, dtype=torch.bfloat16))


class TestImageGrid:
    def test_the_grids_give_the_patch_rows_and_columns(self):
        assert check_image_grid(35 + 16, grid_thw(*GRIDS)) == [(5, 7), (4, 4)]

    def test_grids_that_do_not_account_for_the_patches_are_refused(self):
        with pytest.raises(ValueError, match="at least one image"):
            check_image_grid(4, grid_thw())
        with pytest.raises(ValueError, match="one frame"):
            check_image_grid(8, torch.tensor([[2, 2, 2]]))
        with pytest.raises(ValueError, match="positive patch rows"):
            check_image_grid(0, grid_thw((0, 3)))
        with pytest.raises(ValueError, match="account for every pixel patch"):
            check_image_grid(36, grid_thw((5, 7)))
        with pytest.raises(ValueError, match="images, 3"):
            check_image_grid(4, torch.tensor([[1, 2, 2, 1]]))


def patches_of(grids):
    return [height * width for height, width in grids]


# Fifteen images of very different sizes: cut into eight runs, the image of 72 patches sits alone.
UNEVEN_GRIDS = ((3, 7), (3, 6), (4, 9), (1, 6), (7, 7), (1, 4), (2, 6))
UNEVEN_GRIDS += ((3, 8), (9, 2), (9, 2), (8, 9), (6, 8), (1, 3), (9, 3), (8, 4))


def lightest_largest_run(patches, runs):
    """The fewest patches the largest of ``runs`` neighbouring runs can hold,
    found by trying every cut. A cut is remembered by where it starts: the
    tries then grow with the square of the images, not with their binomials."""
    ends = [0]
    for size in patches:
        ends.append(ends[-1] + size)

    @cache
    def lightest(start, left):
        if left == 1:
            return ends[-1] - ends[start]
        return min(
            max(ends[cut] - ends[start], lightest(cut, left - 1)) for cut in range(start + 1, len(patches) - left + 2)
        )

    return lightest(0, runs)


class TestImageShards:
    """How the images of a pack are cut into one run per rank of a sequence-
    parallel group."""

    @pytest.mark.parametrize(
        "grids, runs, expected",
        [
            (((5, 7), (4, 4)), 1, [(0, 2)]),
            (((5, 7), (4, 4)), 2, [(0, 1), (1, 2)]),
            # Fewer images than runs: the last runs stay empty.
            (((5, 7), (4, 4)), 4, [(0, 1), (1, 2), (2, 2), (2, 2)]),
            (((1, 1), (1, 1), (100, 1)), 4, [(0, 1), (1, 2), (2, 3), (3, 3)]),
            (((2, 3),) * 75, 8, [(0, 10), (10, 20), (20, 30), (30, 40), (40, 50), (50, 60), (60, 70), (70, 75)]),
            # An image with more patches than its share sits alone in its run.
            (UNEVEN_GRIDS, 8, [(0, 2), (2, 4), (4, 7), (7, 10), (10, 11), (11, 13), (13, 14), (14, 15)]),
        ],
    )
    def test_the_runs_are_neighbouring_images_whose_largest_is_as_light_as_it_can_be(self, grids, runs, expected):
        shards = image_shards(list(grids), runs)
        assert shards == expected
        assert shards[0][0] == 0 and shards[-1][1] == len(grids)
        assert all(before[1] == after[0] for before, after in zip(shards, shards[1:]))
        patches = patches_of(grids)
        largest = max(sum(patches[first:last]) for first, last in shards)
        assert largest == lightest_largest_run(patches, min(len(grids), runs))

    def test_a_pack_without_images_leaves_every_run_empty(self):
        assert image_shards([], 3) == [(0, 0)] * 3

    def test_no_run_is_refused(self):
        with pytest.raises(ValueError, match="at least one run"):
            image_shards([(1, 1)], 0)

    def test_every_run_takes_an_image_and_the_largest_stays_as_light_as_it_can_be(self):
        generator = torch.Generator().manual_seed(0)

        def draw(low, high):
            return int(torch.randint(low, high, (1,), generator=generator))

        for _ in range(300):
            grids = [(draw(1, 13), draw(1, 13)) for _ in range(draw(1, 11))]
            runs = draw(1, 5)
            shards = image_shards(grids, runs)
            assert len(shards) == runs and shards[0][0] == 0 and shards[-1][1] == len(grids)
            assert all(before[1] == after[0] for before, after in zip(shards, shards[1:]))
            sizes = [last - first for first, last in shards]
            # While the images last every run takes one; the runs beyond them stay empty.
            used = min(len(grids), runs)
            assert all(size >= 1 for size in sizes[:used]) and sum(sizes) == len(grids)
            patches = patches_of(grids)
            largest = max(sum(patches[first:last]) for first, last in shards)
            assert largest == lightest_largest_run(patches, used)

    @pytest.mark.parametrize("ratio", [1, 2, 3, 4])
    def test_the_merged_tokens_are_what_the_merge_makes(self, ratio):
        generator = torch.Generator().manual_seed(0)
        for _ in range(30):
            height, width = (int(number) for number in torch.randint(1, 13, (2,), generator=generator))
            features = torch.randn(height * width, 3, generator=generator)
            assert _merge_image(features, height, width, ratio).shape[0] == merged_tokens([(height, width)], ratio)[0]
        assert merged_tokens(GRIDS, 2) == [3 * 4, 2 * 2]


class TestVisionTower:
    @pytest.fixture()
    def tower(self):
        return initialized(vision_config().build())

    def test_the_tower_builds_on_the_meta_device(self):
        with torch.device("meta"):
            tower = vision_config().build()
        assert tower.patch_embed.proj.weight.is_meta
        assert len(tower.blocks) == 3

    def test_each_block_prefetches_the_next_one(self, tmp_path):
        # 32 个块各自分片、各自聚合参数：没有块间预取链，每个块的聚合都暴露在前后两个块的计算之间。
        from unittest.mock import patch

        import torch.distributed as dist
        from torch.distributed.fsdp import FSDPModule

        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
        try:
            tower = initialized(vision_config(fully_shard=True).build())
            asked = []

            def recording(module, targets):
                asked.append((module, list(targets)))

            with patch.object(FSDPModule, "set_modules_to_forward_prefetch", autospec=True, side_effect=recording):
                tower.fully_shard(FSDPConfig(param_dtype=torch.float32, reduce_dtype=torch.float32, torch_compile=False))
            # The chain is set once every block is sharded: `tower.blocks` holds the sharded modules.
            asked = [(module, targets[0]) for module, targets in asked]
            assert asked == [(tower.blocks[i], tower.blocks[i + 1]) for i in range(len(tower.blocks) - 1)]
        finally:
            dist.destroy_process_group()

    def test_the_weights_initialize_under_the_wrapper_of_the_recomputation(self):
        """``fully_shard`` wraps the blocks it recomputes, and their parameters are then named under
        the wrapper: the check of what was initialized reads through it."""
        tower = vision_config().build()
        tower.blocks[0] = apply_activation_checkpointing(tower.blocks[0])
        assert any("_checkpoint_wrapped_module." in name for name, _ in tower.named_parameters())
        initialized(tower)
        wrapped = tower.blocks[0]._checkpoint_wrapped_module
        assert torch.equal(wrapped.norm1.weight, torch.ones_like(wrapped.norm1.weight))
        assert wrapped.attn.wqkv.weight.abs().sum() > 0

    def test_an_image_is_encoded_the_same_alone_and_in_a_pack(self, tower):
        first, second = patches(*GRIDS[0], seed=1), patches(*GRIDS[1], seed=2)
        packed = tower(torch.cat([first, second]), grid_thw(*GRIDS))
        assert packed.shape == (35 + 16, VISION["hidden_size"])
        assert relative_difference(packed[:35], tower(first, grid_thw(GRIDS[0]))) < FORWARD_TOLERANCE
        assert relative_difference(packed[35:], tower(second, grid_thw(GRIDS[1]))) < FORWARD_TOLERANCE

    def test_the_images_of_a_pack_do_not_see_each_other(self, tower):
        first = patches(*GRIDS[0], seed=1)
        before = tower(torch.cat([first, patches(*GRIDS[1], seed=2)]), grid_thw(*GRIDS))
        after = tower(torch.cat([first, patches(*GRIDS[1], seed=3)]), grid_thw(*GRIDS))
        assert torch.equal(before[:35], after[:35])
        assert not torch.equal(before[35:], after[35:])

    def test_the_rotary_table_restarts_at_every_image(self, tower):
        image = patches(*GRIDS[1], seed=1)
        packed = tower(torch.cat([image, image]), grid_thw(GRIDS[1], GRIDS[1]))
        assert torch.equal(packed[:16], packed[16:])

    def test_the_attention_is_the_one_of_the_reference(self, tower):
        """Against the attention written out in loops, patch by patch: every
        patch attends to the patches of its own image, under the scores ``QKᵀ /
        sqrt(head_dim)``, after the rotation that pairs the two halves of a
        head dimension.

        A reference of the CPU tests that CI runs:
        the comparisons with AutoModel and with the released code need what CI does not have.
        """
        attention = tower.blocks[0].attn
        assert attention.attn_impl_func is not None
        generator = torch.Generator().manual_seed(3)
        hidden = torch.randn(35 + 16, VISION["hidden_size"], generator=generator)
        length = [height * width for height, width in GRIDS]
        tables = [vision_cos_sin(h, w, attention.head_dim // 2, 1.0, "cpu") for h, w in GRIDS]
        cos = torch.cat([table[0] for table in tables])
        sin = torch.cat([table[1] for table in tables])
        cu = torch.tensor([0, *torch.tensor(length).cumsum(0)], dtype=torch.int32)
        actual = attention(hidden, cos, sin, cu, torch.tensor(max(length)))

        qkv = hidden @ attention.wqkv.weight.T + attention.wqkv.bias
        query, key, value = (part.reshape(35 + 16, attention.n_heads, attention.head_dim) for part in qkv.chunk(3, -1))
        first, second = query.chunk(2, -1)
        rotated_query = torch.cat([first * cos - second * sin, second * cos + first * sin], -1)
        first, second = key.chunk(2, -1)
        rotated_key = torch.cat([first * cos - second * sin, second * cos + first * sin], -1)
        expected = torch.empty_like(value)
        start = 0
        for size in length:
            for patch in range(start, start + size):
                for head in range(attention.n_heads):
                    scores = torch.stack(
                        [
                            torch.dot(rotated_key[other, head], rotated_query[patch, head]) * attention.head_dim**-0.5
                            for other in range(start, start + size)
                        ]
                    )
                    weights = torch.softmax(scores, 0)
                    expected[patch, head] = sum(weights[i] * value[start + i, head] for i in range(size))
            start += size
        # The heads are put back side by side, and the output projection follows, as in the module.
        expected = expected.reshape(35 + 16, -1) @ attention.wo.weight.T + attention.wo.bias
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_a_grid_that_does_not_account_for_the_patches_is_refused(self, tower):
        with pytest.raises(ValueError, match="account for every pixel patch"):
            tower(patches(*GRIDS[0], seed=1), grid_thw(GRIDS[1]))

    def test_the_loss_reaches_every_parameter(self, tower):
        tower(patches(*GRIDS[0], seed=1), grid_thw(GRIDS[0])).square().mean().backward()
        for name, parameter in tower.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

    def test_the_names_are_the_released_ones(self, tower):
        assert tower.to_hf_key_list("patch_embed.proj.weight") == ["vision.patch_embed.proj.weight"]
        assert tower.to_hf_key_list("blocks.0.attn.wqkv.bias") == ["vision.blocks.0.attn.wqkv.bias"]
        assert tower.to_hf_key_list("blocks.2.mlp.w2.weight") == ["vision.blocks.2.mlp.w2.weight"]
        assert tower.to_hf_key_list("norm.weight") == ["vision.norm.weight"]
        # Three blocks of eight tensors, the patch embedding and the final norm.
        assert len(list(tower.named_parameters())) == 3 * 8 + 3

    def test_the_fused_projections_are_declared_for_muon(self, tower):
        block = tower.blocks[0]
        assert block.attn.get_muon_split_sizes() == {block.attn.wqkv.weight: (64, 64, 64)}
        assert block.mlp.get_muon_split_sizes() == {block.mlp.w1.weight: (96, 96)}

    def test_the_norm_weights_are_declared_fp32_parameters(self, tower):
        norms = {f"blocks.{i}.norm{j}.weight" for i in range(VISION["num_hidden_layers"]) for j in (1, 2)}
        assert tower.precision.param_names == frozenset(norms | {"norm.weight"})
        # A checkpoint written by XTuner holds the norm weights in float32, the rest as released.
        save_dtype = tower.precision.save_dtype
        assert save_dtype("blocks.0.norm1.weight", torch.float32, is_buffer=False) == torch.float32
        assert save_dtype("norm.weight", torch.float32, is_buffer=False) == torch.float32
        assert save_dtype("blocks.0.attn.wqkv.weight", torch.float32, is_buffer=False) == torch.bfloat16
        assert save_dtype("patch_embed.proj.bias", torch.float32, is_buffer=False) == torch.bfloat16

    def test_patches_in_another_dtype_are_taken_in_the_dtype_of_the_tower(self, tower):
        image = patches(*GRIDS[1], seed=1)
        out = tower(image.to(torch.bfloat16), grid_thw(GRIDS[1]))
        assert out.dtype == torch.float32
        assert relative_difference(out, tower(image, grid_thw(GRIDS[1]))) < 0.05


# The flash attention and the eager attention, both in bfloat16 on a GPU, round in different places.
# The features of the tower may differ by this relative amount, the tolerance the test of the
# GLM-5.3 tower holds its flash attention to.
GPU_ATTENTION_TOLERANCE = 2e-2
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the flash attention needs a GPU")


class TestTheTowerOnGpu:
    @pytest.mark.gpu
    @needs_gpu
    def test_the_flash_attention_matches_the_eager_attention(self):
        torch.manual_seed(0)
        # The whole tower in bfloat16, as inference casts it: a norm refuses that in training.
        eager = initialized(vision_config(compile_cfg=False).build()).to("cuda", torch.bfloat16).eval()
        flash = vision_config(attn_impl="flash_attention", compile_cfg=False).build().to("cuda", torch.bfloat16).eval()
        flash.load_state_dict(eager.state_dict())
        # Two images in one pack: neither attention lets one read the other.
        pack = torch.cat([patches(*GRIDS[0], seed=1), patches(*GRIDS[1], seed=2)]).to("cuda", torch.bfloat16)
        grids = grid_thw(*GRIDS).to("cuda")
        expected, actual = eager(pack, grids), flash(pack, grids)
        assert actual.shape == (35 + 16, VISION["hidden_size"])
        gap = relative_difference(actual.float(), expected.float())
        assert gap < GPU_ATTENTION_TOLERANCE, gap

    @pytest.mark.gpu
    @needs_gpu
    def test_the_largest_image_is_named_to_the_attention_from_the_host(self):
        """The flash attention reads the largest image with ``.item()`` in
        every block: the tensor is built on the host, where the grids are
        known, so that no block makes the host wait for the device.

        On the CPU the two places are the same, so the tower stands on a GPU here.
        """
        torch.manual_seed(0)
        tower = initialized(vision_config(compile_cfg=False).build()).to("cuda")
        seen = {}
        attention = tower.blocks[0].attn
        original = attention.forward

        def record(*args, **kwargs):
            seen["cu_seqlens"], seen["max_seqlen"] = args[-2], args[-1]
            return original(*args, **kwargs)

        attention.forward = record
        pack = torch.cat([patches(*GRIDS[0], seed=1), patches(*GRIDS[1], seed=2)]).to("cuda")
        tower(pack, grid_thw(*GRIDS).to("cuda"))
        assert seen["max_seqlen"].device.type == "cpu"
        assert seen["max_seqlen"].shape == () and int(seen["max_seqlen"]) == max(h * w for h, w in GRIDS)
        # The offsets of the images stay with the patches: the flash attention reads them on the device.
        assert seen["cu_seqlens"].device.type == "cuda"
        assert seen["cu_seqlens"].tolist() == [0, GRIDS[0][0] * GRIDS[0][1], 35 + 16]


@pytest.mark.gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2")),
    "needs the GPUs of XTUNER_TEST_WORLD_SIZE",
)
class TestTheNormsOnGpus(DeterministicDDPTestCase):
    """The norm weights under FSDP in bfloat16 mixed precision."""

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def sharded_tower(self, recompute_ratio: float):
        torch.cuda.set_device(self.rank)
        self.create_pg("cuda")
        tower = initialized(vision_config(fully_shard=True, compile_cfg=False).build()).to("cuda")
        tower.fully_shard(
            FSDPConfig(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.float32,
                vision_recompute_ratio=recompute_ratio,
                torch_compile=False,
            )
        )
        return initialized(tower)

    def test_a_norm_reads_its_float32_master(self):
        """The weight is 0.25 and a step of 1e-5, far below half the gap to the
        next bfloat16 number at 0.25: what the norm returns tells whether its
        forward read the master or the rounding."""
        tower = self.sharded_tower(recompute_ratio=0.0)
        norm = tower.blocks[0].norm1
        weight = norm.weight
        assert isinstance(weight, DTensor) and weight.dtype == torch.float32
        assert all(isinstance(placement, Replicate) for placement in weight.placements)
        with torch.no_grad():
            weight.to_local().fill_(0.25)
            weight.to_local().add_(1e-5)
        x = torch.randn(8, VISION["hidden_size"], device="cuda")
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.eps)
        out = norm(x)
        torch.testing.assert_close(out, normalized * 0.25001, rtol=1e-6, atol=0)
        assert not torch.allclose(out, normalized * 0.25, rtol=1e-6, atol=0)

    def test_the_loss_reaches_the_norm_weights_through_the_recomputed_blocks(self):
        tower = self.sharded_tower(recompute_ratio=1.0)
        # Every rank encodes its own image: the ranks hold the same gradient once it is reduced.
        out = tower(patches(*GRIDS[0], seed=self.rank + 1), grid_thw(GRIDS[0]))
        assert out.dtype == torch.bfloat16
        out.float().square().mean().backward()
        tower.scale_and_reduce_grad()
        reached = set()
        for name, parameter in tower.named_parameters():
            short = name.split(".")[-2:]
            if short not in (["norm1", "weight"], ["norm2", "weight"], ["norm", "weight"]):
                continue
            gradient = parameter.grad.to_local()
            assert torch.isfinite(gradient).all() and float(gradient.abs().sum()) > 0, name
            gathered = [torch.empty_like(gradient) for _ in range(dist.get_world_size())]
            dist.all_gather(gathered, gradient.contiguous())
            assert all(torch.equal(gradient, other) for other in gathered), name
            reached.add(name.replace("_checkpoint_wrapped_module.", ""))
        assert len(reached) == 2 * VISION["num_hidden_layers"] + 1

    def test_a_tower_that_a_sharding_parent_took_over_is_refused(self):
        """A parent that shards itself takes the parameters of a tower that is not sharded on
        its own into its own FSDP unit, and casts the fp32 norms like any other parameter: the
        forward is refused. Sharded on its own, the tower keeps its float32 weights under the
        same parent."""
        torch.cuda.set_device(self.rank)
        self.create_pg("cuda")
        fsdp = FSDPConfig(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, torch_compile=False)
        pack, grids = patches(*GRIDS[0], seed=self.rank + 1), grid_thw(GRIDS[0])

        taken_over = _TowerUnderAShardingParent(initialized(vision_config(compile_cfg=False).build()).to("cuda"))
        taken_over.fully_shard(fsdp)
        with pytest.raises(RuntimeError, match="not float32"):
            taken_over(pack, grids)

        on_its_own = _TowerUnderAShardingParent(
            initialized(vision_config(fully_shard=True, compile_cfg=False).build()).to("cuda")
        )
        on_its_own.fully_shard(fsdp)
        out = on_its_own(pack, grids)
        assert out.dtype == torch.bfloat16
        weight = on_its_own.vision_tower.blocks[0].norm1.weight
        assert isinstance(weight, DTensor) and weight.dtype == torch.float32

    def test_the_gradients_of_the_delimiters_reach_the_sharded_aligner(self):
        """The aligner hands the delimiters out as copies, and the backbone
        reads them after the forward.

        Read after the forward, on every rank, their gradient still reaches the parameters: the shard of each
        delimiter's gradient is two on every element of every rank, the mean over the ranks of what their copies gave.
        """
        torch.cuda.set_device(self.rank)
        self.create_pg("cuda")
        aligner = initialized(aligner_config(fully_shard=True).build()).to("cuda")
        aligner.fully_shard(FSDPConfig(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, torch_compile=False))
        aligner = initialized(aligner)
        # An image a rank of its own: the ranks start from different inputs, as in training. The
        # tower is not under test: the aligner reads what the tower made of the patches.
        tower = initialized(vision_config(compile_cfg=False).build()).to("cuda")
        image = patches(*GRIDS[self.rank % len(GRIDS)], seed=self.rank + 1).to("cuda")
        out = aligner(tower(image, grid_thw(GRIDS[self.rank % len(GRIDS)])), grid_thw(GRIDS[self.rank % len(GRIDS)]))
        delimiters = (out.image_start, out.image_end, out.image_newline)
        assert not any(isinstance(value, DTensor) for value in (out.features, *delimiters))
        # What the backbone does: reads the features and the three delimiters, after the forward.
        generator = torch.Generator().manual_seed(self.rank)
        upstream = torch.randn(out.features.shape, generator=generator).to("cuda", out.features.dtype)
        ((out.features * upstream).float().sum() + sum(delimiters).float().sum() * 2).backward()
        aligner.scale_and_reduce_grad()
        reached = set()
        for name, parameter in aligner.named_parameters():
            gradient = parameter.grad
            # The shard of the reduced gradient, on every rank.
            assert isinstance(gradient, DTensor) and any(isinstance(p, Shard) for p in gradient.placements), name
            local = gradient.to_local()
            assert torch.isfinite(local).all() and float(local.abs().sum()) > 0, name
            if name in DELIMITERS:
                # Every rank gave two for every element through its copies; a rank that gave none
                # would leave the mean short of it.
                torch.testing.assert_close(local, torch.full_like(local, 2.0), rtol=1e-6, atol=0)
            reached.add(name)
        # The two projections and the three delimiters.
        assert reached == {"w1.weight", "w1.bias", "w2.weight", "w2.bias", *DELIMITERS}


class TestAligner:
    def test_a_token_reads_its_own_square_of_patches(self):
        features = torch.arange(35 * 4, dtype=torch.float32).view(35, 4)

        def patch(row: int, column: int) -> torch.Tensor:
            return features[row * 7 + column]

        merged = _merge_image(features, 5, 7, 2)
        assert merged.shape == (3 * 4, 4 * 4)

        # The patches of a token's square, channel by channel and in reading order inside the square.
        def square(*vectors: torch.Tensor) -> torch.Tensor:
            return torch.stack(vectors, dim=1).flatten()

        same = partial(torch.testing.assert_close, rtol=0, atol=0)
        same(merged[0], square(patch(0, 0), patch(0, 1), patch(1, 0), patch(1, 1)))
        same(merged[1], square(patch(0, 2), patch(0, 3), patch(1, 2), patch(1, 3)))
        same(merged[4], square(patch(2, 0), patch(2, 1), patch(3, 0), patch(3, 1)))
        # The seventh patch column and the fifth patch row are padded inside the image.
        zeros = torch.zeros(4)
        same(merged[3], square(patch(0, 6), zeros, patch(1, 6), zeros))
        same(merged[11], square(patch(4, 6), zeros, zeros, zeros))

    def test_an_image_is_merged_the_same_alone_and_in_a_pack(self):
        aligner = initialized(aligner_config().build())
        generator = torch.Generator().manual_seed(0)
        features = torch.randn(35 + 16, VISION["hidden_size"], generator=generator)
        packed = aligner(features, grid_thw(*GRIDS)).features
        assert packed.shape == (3 * 4 + 2 * 2, TEXT_HIDDEN)
        alone = aligner(features[:35], grid_thw(GRIDS[0])).features
        assert relative_difference(packed[:12], alone) < FORWARD_TOLERANCE
        features = aligner(features[35:], grid_thw(GRIDS[1])).features
        assert relative_difference(packed[12:], features) < FORWARD_TOLERANCE

    def test_the_delimiters_are_the_width_of_the_text_backbone(self):
        aligner = initialized(aligner_config().build())
        for name in DELIMITERS:
            delimiter = getattr(aligner, name)
            assert delimiter.shape == (TEXT_HIDDEN,) and delimiter.isfinite().all()
            assert aligner.to_hf_key_list(name) == [name]
        assert aligner.to_hf_key_list("w1.weight") == ["aligner.w1.weight"]
        assert aligner.to_hf_key_list("w2.bias") == ["aligner.w2.bias"]
        # The two projections and the three delimiters.
        assert len(list(aligner.named_parameters())) == 7

    def test_the_forward_hands_out_the_delimiters(self):
        """The backbone writes the delimiters into its row after the forward of the aligner, so the
        forward gives them out: the parameters they are when nothing shards them."""
        aligner = initialized(aligner_config().build())
        aligned = aligner(torch.randn(16, VISION["hidden_size"]), grid_thw(GRIDS[1]))
        assert aligned.features.shape == (4, TEXT_HIDDEN)
        for name in DELIMITERS:
            assert torch.equal(getattr(aligned, name), getattr(aligner, name)), name

    def test_the_mlp_and_the_delimiters_get_gradients(self):
        aligner = initialized(aligner_config().build())
        generator = torch.Generator().manual_seed(0)
        features = torch.randn(16, VISION["hidden_size"], generator=generator, requires_grad=True)
        aligner(features, grid_thw(GRIDS[1])).features.square().mean().backward()
        assert features.grad is not None and features.grad.abs().sum() > 0
        for name, parameter in aligner.named_parameters():
            if name in DELIMITERS:
                assert parameter.grad is None
            else:
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name


class TestLoading:
    @pytest.fixture()
    def checkpoint(self, tmp_path):
        return write_vision_checkpoint(tmp_path / "checkpoint", VISION, TEXT_HIDDEN, dtype=torch.float32)

    @pytest.mark.parametrize("kind", ["vision", "aligner"])
    def test_the_vision_side_of_a_checkpoint_loads_bitwise(self, checkpoint, kind):
        directory, tensors = checkpoint
        model = (vision_config() if kind == "vision" else aligner_config()).build()
        loaded, _, missing = load_on_cpu(model, directory)
        assert not missing and loaded == {name for name, _ in model.named_parameters()}
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, tensors[model.to_hf_key_list(name)[0]], rtol=0, atol=0)

    @pytest.mark.parametrize("kind", ["vision", "aligner"])
    def test_a_checkpoint_with_exactly_the_module_loads_strictly(self, tmp_path, kind):
        keep = ("vision.",) if kind == "vision" else ("aligner.", *DELIMITERS)
        directory, _ = write_vision_checkpoint(tmp_path / kind, VISION, TEXT_HIDDEN, keep=keep)
        model = (vision_config() if kind == "vision" else aligner_config()).build()
        _, _, missing = load_on_cpu(model, directory, strict=True)
        assert not missing

    def test_a_tensor_left_out_of_the_checkpoint_is_reported(self, tmp_path):
        directory, _ = write_vision_checkpoint(
            tmp_path / "checkpoint", VISION, TEXT_HIDDEN, without=("vision.norm.weight", "image_newline")
        )
        # What is missing is reported under the names of the checkpoint.
        _, _, missing = load_on_cpu(vision_config().build(), directory)
        assert missing == {"vision.norm.weight"}
        _, _, missing = load_on_cpu(aligner_config().build(), directory)
        assert missing == {"image_newline"}

    @pytest.mark.parametrize("kind", ["vision", "aligner"])
    def test_what_is_saved_loads_back_bitwise(self, tmp_path, checkpoint, kind):
        directory, _ = checkpoint
        model = (vision_config() if kind == "vision" else aligner_config()).build()
        load_on_cpu(model, directory)
        saved = tmp_path / "saved"
        save_on_cpu(model, saved)
        reloaded = (vision_config() if kind == "vision" else aligner_config()).build()
        _, _, missing = load_on_cpu(reloaded, saved, strict=True)
        assert not missing
        # Saved in bfloat16, as a released checkpoint is; the norm weights of the tower are declared
        # fp32 parameters and are saved in float32.
        for (name, parameter), (other_name, other) in zip(model.named_parameters(), reloaded.named_parameters()):
            assert name == other_name
            saved_as = model.precision.save_dtype(name, parameter.dtype, is_buffer=False)
            expected = parameter.to(saved_as).to(torch.float32)
            torch.testing.assert_close(other, expected, rtol=0, atol=0)


needs_checkpoint = pytest.mark.skipif(
    not CHECKPOINT, reason=f"set {RELEASED_WEIGHTS} to a released checkpoint directory"
)
# The three comparisons below take a small tower built at random and the recipes of AutoModel; they
# read no released weights.
needs_automodel = pytest.mark.skipif(
    not automodel_deepseek_v41_available(),
    reason="set XTUNER_TEST_AUTOMODEL_DIR",
)


class TestAgainstTheOfficialInferenceCode:
    """The released ``inference/vision.py`` encodes one image per call; ours a
    whole pack."""

    @needs_checkpoint
    def test_the_tower_and_the_aligner_match_on_one_image(self, official):
        tower = initialized(vision_config().build())
        theirs = official.ViT(official_arguments())
        theirs.load_state_dict(tower.state_dict())
        image = patches(*GRIDS[0], seed=1)
        with torch.no_grad():
            expected = theirs(image, *GRIDS[0])
            actual = tower(image, grid_thw(GRIDS[0]))
        assert relative_difference(actual, expected) < FORWARD_TOLERANCE

        aligner = initialized(aligner_config().build())
        their_aligner = official.Aligner(official_arguments())
        their_aligner.load_state_dict(
            {name: parameter for name, parameter in aligner.state_dict().items() if name.startswith("w")}
        )
        with torch.no_grad():
            actual = aligner(actual, grid_thw(GRIDS[0])).features
            assert relative_difference(actual, their_aligner(expected, *GRIDS[0])) < (FORWARD_TOLERANCE)


class TestAgainstTheAutoModelRecipes:
    """The vision tower and the aligner the AutoModel recipes fine-tune with: the features of a pack
    of two images, and the gradient that reaches the patches."""

    @needs_automodel
    @pytest.mark.parametrize("attention", ["eager_attention", "sdpa"])
    def test_the_tower_matches_on_a_pack_of_images(self, automodel_vision, attention):
        # 不同大小的图像分别做注意力，合并后的输出仍与 AutoModel 一致。
        tower = initialized(vision_config(attn_impl=attention).build())
        automodel_vision.tower.load_state_dict(tower.state_dict())
        pack = torch.cat([patches(*GRIDS[0], seed=1), patches(*GRIDS[1], seed=2)])
        with torch.no_grad():
            expected = automodel_vision.tower(pack, grid_thw=grid_thw(*GRIDS))
            actual = tower(pack, grid_thw(*GRIDS))
        assert relative_difference(actual, expected) < FORWARD_TOLERANCE

    @needs_automodel
    def test_the_aligner_matches_on_a_pack_of_images(self, automodel_vision):
        aligner = initialized(aligner_config().build())
        automodel_vision.aligner.load_state_dict(
            {name: parameter for name, parameter in aligner.state_dict().items() if name.startswith("w")}
        )
        generator = torch.Generator().manual_seed(0)
        features = torch.randn(35 + 16, VISION["hidden_size"], generator=generator)
        grids = grid_thw(*GRIDS)[:, 1:]
        with torch.no_grad():
            expected = automodel_vision.aligner(features, image_grid_hws=grids)
            actual = aligner(features, grid_thw(*GRIDS)).features
        assert relative_difference(actual, expected) < FORWARD_TOLERANCE

    @needs_automodel
    def test_the_patches_get_the_same_gradient(self, automodel_vision):
        # With a random upstream gradient: at the initialization the gradient of `square().mean()`
        # cancels to 1e-7, where a rounding of the kernels is a thousandth of the result.
        tower = initialized(vision_config().build())
        automodel_vision.tower.load_state_dict(tower.state_dict())
        generator = torch.Generator().manual_seed(0)
        pack = torch.randn(35 + 16, 3, VISION["patch_size"], VISION["patch_size"], generator=generator)
        upstream = torch.randn(35 + 16, VISION["hidden_size"], generator=generator)
        ours = pack.clone().requires_grad_()
        theirs = pack.clone().requires_grad_()
        (tower(ours, grid_thw(*GRIDS)) * upstream).sum().backward()
        (automodel_vision.tower(theirs, grid_thw=grid_thw(*GRIDS)) * upstream).sum().backward()
        assert ours.grad.norm() > 1
        assert relative_difference(ours.grad, theirs.grad) < FORWARD_TOLERANCE


class TestReleasedWeights:
    """The vision side of a released checkpoint: every tensor, then a forward with the released
    weights."""

    @needs_checkpoint
    def test_every_vision_tensor_loads_bitwise(self):
        with open(Path(CHECKPOINT) / "model.safetensors.index.json", encoding="utf-8") as file:
            weight_map = json.load(file)["weight_map"]
        expected_counts = {"vision": 32 * 8 + 3, "aligner": 7}
        claimed = set()
        for kind, config in (("vision", DeepseekV41VisionConfig()), ("aligner", DeepseekV41AlignerConfig())):
            model = config.build()
            _, _, missing = load_on_cpu(model, CHECKPOINT)
            assert not missing, kind
            parameters = {model.to_hf_key_list(name)[0]: parameter for name, parameter in model.named_parameters()}
            assert len(parameters) == expected_counts[kind]
            assert claimed.isdisjoint(parameters)
            claimed.update(parameters)
            for shard in sorted({weight_map[key] for key in parameters}):
                with safe_open(Path(CHECKPOINT) / shard, framework="pt", device="cpu") as file:
                    for key in sorted(key for key in parameters if weight_map[key] == shard):
                        assert torch.equal(parameters[key].detach().to(torch.bfloat16), file.get_tensor(key)), key
        # And the other way round: the release holds no tensor of the vision side that the two
        # models do not claim. The load is not strict, so such a tensor would be left in the
        # checkpoint without a word. On the release of 2026-12-15, 266 keys against 266.
        prefixes = ("vision.", "aligner.", *DELIMITERS)
        released = {key for key in weight_map if key.startswith(prefixes)}
        assert released == claimed, sorted(released ^ claimed)[:8]

    @needs_checkpoint
    def test_the_released_weights_match_the_official_code(self, official):
        tower = DeepseekV41VisionConfig(attn_impl="eager_attention", fully_shard=False).build()
        aligner = DeepseekV41AlignerConfig(fully_shard=False).build()
        load_on_cpu(tower, CHECKPOINT)
        load_on_cpu(aligner, CHECKPOINT)
        theirs = official.ViT(
            official_arguments(
                vision_patch_size=tower.config.patch_size,
                vision_dim=tower.config.hidden_size,
                vision_n_heads=tower.config.num_attention_heads,
                vision_n_layers=tower.config.num_hidden_layers,
                vision_inter_dim=tower.config.intermediate_size,
                vision_rope_theta=tower.config.rope_theta,
                vision_downsample_ratio=aligner.config.downsample_ratio,
                dim=aligner.config.out_hidden_size,
            )
        )
        theirs.load_state_dict(tower.state_dict())
        their_aligner = official.Aligner(
            SimpleNamespace(
                vision_dim=tower.config.hidden_size,
                vision_downsample_ratio=aligner.config.downsample_ratio,
                dim=aligner.config.out_hidden_size,
            )
        )
        their_aligner.load_state_dict(
            {name: parameter for name, parameter in aligner.state_dict().items() if name.startswith("w")}
        )
        # The patch grid of a 100 x 100 image: enlarged to 546 x 546, 39 patches of 14 pixels to an
        # edge.
        image = patches(39, 39, seed=1, patch_size=14)
        with torch.no_grad():
            expected = theirs(image, 39, 39)
            actual = tower(image, grid_thw((39, 39)))
        assert relative_difference(actual, expected) < FORWARD_TOLERANCE
        with torch.no_grad():
            expected = their_aligner(expected, 39, 39)
            actual = aligner(actual, grid_thw((39, 39))).features
        assert actual.shape == (13 * 13, aligner.config.out_hidden_size)
        assert relative_difference(actual, expected) < FORWARD_TOLERANCE
