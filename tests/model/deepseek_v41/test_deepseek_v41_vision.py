# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 vision tower and aligner: the 2D rotary embedding, the images
of a pack, the merge of the aligner, the checkpoint names and the loading, FSDP
sharding through ``FSDPBlockGroup`` / ``FSDPSharder`` and sequence-parallel
image encoding through ``ImageFrameSharder``.

The comparison with the official inference code and the loading of the released weights need
``XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`` (a checkpoint directory); the comparison with the vision tower
of the AutoModel recipes also needs a source checkout of AutoModel in ``XTUNER_TEST_AUTOMODEL_DIR``.

Behavior coverage (two levels):

- TestVisionConfig
  - test_the_defaults_are_the_released_dimensions
  - test_nothing_is_compiled_by_default
  - test_a_head_dimension_without_the_rotary_pairs_is_refused
  - test_a_rope_theta_that_is_not_positive_is_refused
  - test_the_configs_are_read_from_a_checkpoint
  - test_the_norm_epsilon_of_the_checkpoint_is_read
  - test_another_checkpoint_is_refused
  - test_the_images_are_shared_over_the_sequence_parallel_ranks_unless_turned_off
  - test_vision_block_and_model_fsdp_cast_forward_inputs_false
- TestVisionRotary
  - test_the_table_grows_with_the_row_then_with_the_column
  - test_an_entry_turns_by_the_angle_of_its_axis
  - test_the_rotation_keeps_the_length_of_every_head
- TestVisionNorm
  - test_a_norm_that_lost_its_float32_weight_refuses_to_run_in_training
- TestImageGrid
  - test_the_grids_give_the_patch_rows_and_columns
  - test_grids_that_do_not_account_for_the_patches_are_refused
  - test_host_grid_is_one_frame_per_image_on_the_host
  - test_the_merged_tokens_are_what_the_merge_makes
- TestEncodeAlignedImages
  - test_single_rank_encoding_matches_tower_then_aligner
  - test_backward_from_features_alone_reaches_every_parameter
  - test_zero_images_return_empty_features_and_reach_every_parameter
  - test_mismatched_or_missing_grids_are_refused_before_collectives
  - test_empty_image_patch_runs_through_tower_and_aligner
- TestVisionTower
  - test_the_tower_builds_on_the_meta_device
  - test_iter_fsdp_blocks_returns_the_registered_block_module_list
  - test_each_block_prefetches_the_next_one
  - test_compose_prefetch_chain_wires_embedding_blocks_and_aligner
  - test_the_weights_initialize_under_the_wrapper_of_the_recomputation
  - test_an_image_is_encoded_the_same_alone_and_in_a_pack
  - test_the_images_of_a_pack_do_not_see_each_other
  - test_the_rotary_table_restarts_at_every_image
  - test_the_attention_is_the_one_of_the_reference
  - test_a_grid_that_does_not_account_for_the_patches_is_refused
  - test_the_loss_reaches_every_parameter
  - test_the_names_are_the_released_ones
  - test_the_fused_projections_are_declared_for_muon
  - test_the_norm_weights_are_declared_fp32_parameters
  - test_patches_in_another_dtype_are_taken_in_the_dtype_of_the_tower
- TestTheTowerOnGpu
  - test_the_flash_attention_matches_the_eager_attention
  - test_the_largest_image_is_named_to_the_attention_from_the_host
- TestTheNormsOnGpus
  - test_a_norm_reads_its_float32_master
  - test_the_loss_reaches_the_norm_weights_through_the_recomputed_blocks
  - test_a_tower_that_a_sharding_parent_took_over_is_refused
  - test_the_gradients_of_the_delimiters_reach_the_sharded_aligner
- TestAlignerOnGpus
  - test_fully_shard_refreshes_load_spec_for_hf_export
- TestShardVisionTowerOnGpus
  - test_iter_fsdp_blocks_are_sharded_and_match_unsharded_forward_backward
- TestVisionSequenceParallelOnGpus
  - test_sp_features_and_gradients_match_unsharded_reference
  - test_single_image_empty_sp_rank_runs_dummy_symmetrically
  - test_zero_images_across_sp_ranks_run_dummy_symmetrically
- TestAligner
  - test_a_token_reads_its_own_square_of_patches
  - test_an_image_is_merged_the_same_alone_and_in_a_pack
  - test_the_delimiters_are_the_width_of_the_text_backbone
  - test_the_forward_hands_out_the_delimiters
  - test_the_mlp_and_the_delimiters_get_gradients
- TestLoading
  - test_the_vision_side_of_a_checkpoint_loads_bitwise
  - test_a_checkpoint_with_exactly_the_module_loads_strictly
  - test_a_tensor_left_out_of_the_checkpoint_is_reported
  - test_what_is_saved_loads_back_bitwise
- TestAgainstTheOfficialInferenceCode
  - test_the_tower_and_the_aligner_match_on_one_image
- TestAgainstTheAutoModelRecipes
  - test_the_tower_matches_on_a_pack_of_images
  - test_the_aligner_matches_on_a_pack_of_images
  - test_the_patches_get_the_same_gradient
- TestReleasedWeights
  - test_every_vision_tensor_loads_bitwise
  - test_the_released_weights_match_the_official_code
"""

import importlib.util
import json
import os
import unittest
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from pydantic import ConfigDict
from safetensors import safe_open
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate, Shard

from tests.model.deepseek_v41._helpers.deepseek_v41_automodel import (
    automodel_deepseek_v41_available,
    load_automodel_deepseek_v41,
)
from tests.model.deepseek_v41._helpers.deepseek_v41_vision_checkpoint import DELIMITERS, write_vision_checkpoint
from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.config import FSDPConfig
from xtuner.v1.model import BaseModel
from xtuner.v1.model.core.compose import BaseComposeConfig, BaseComposeModel
from xtuner.v1.model.core.runtime_compile import apply_activation_checkpointing
from xtuner.v1.model.core.types import XTunerBaseModelConfig
from xtuner.v1.model.deepseek_v41 import (
    DeepseekV41AlignerConfig,
    DeepseekV41VisionConfig,
)
from xtuner.v1.model.deepseek_v41.aligner import DeepseekV41Aligner, _merge_image
from xtuner.v1.model.deepseek_v41.vision import (
    DeepseekV41VisionModel,
    DeepseekV41VisionRMSNorm,
    apply_vision_rotary,
    vision_cos_sin,
)
from xtuner.v1.model.deepseek_v41.vision_utils import (
    check_image_grid,
    empty_image_patch,
    encode_aligned_images,
    host_grid,
    merged_tokens,
)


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
VISION: dict[str, Any] = {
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


def pack_of(grids: list[tuple[int, int]] | tuple[tuple[int, int], ...]) -> torch.Tensor:
    return torch.cat([patches(height, width, seed=index + 1) for index, (height, width) in enumerate(grids)])


def local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def full_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def relative_difference(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).norm() / expected.norm()).item()


def _automodel_tower_pack(tower, pack: torch.Tensor, grids: tuple[tuple[int, int], ...]) -> torch.Tensor:
    # AutoModel's DeepseekV41VisionTransformer encodes one image per forward(patches, n_h, n_w) call.
    chunks = pack.split([height * width for height, width in grids], dim=0)
    return torch.cat([tower(part, h, w) for part, (h, w) in zip(chunks, grids, strict=True)], dim=0)


def _automodel_aligner_pack(aligner, features: torch.Tensor, grids: tuple[tuple[int, int], ...]) -> torch.Tensor:
    chunks = features.split([height * width for height, width in grids], dim=0)
    return torch.cat([aligner(part, h, w) for part, (h, w) in zip(chunks, grids, strict=True)], dim=0)


class _TowerUnderAShardingParent(BaseModel):
    """A model that shards itself over a tower, as a compose model does: the
    tower is sharded by its own ``fully_shard`` only if its configuration says
    so, and whatever it leaves unsharded belongs to the model's own FSDP
    unit."""

    def __init__(self, tower: DeepseekV41VisionModel) -> None:
        super().__init__(XTunerBaseModelConfig(compile_cfg=False))  # type: ignore[arg-type]
        self.vision_tower = tower

    def forward(self, pixel_values: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        return self.vision_tower(pixel_values, grid_thw)

    def fully_shard(self, fsdp_config: FSDPConfig):  # type: ignore[override]
        from xtuner.v1.model.core.fsdp import ParallelTopology

        self.fsdp_config = fsdp_config
        self.vision_tower.fully_shard(fsdp_config)
        topo = ParallelTopology.build(simple_1d=True)
        self._apply_topology(topo)
        self.precision.set_default_mp_policy(
            MixedPrecisionPolicy(param_dtype=fsdp_config.param_dtype, reduce_dtype=fsdp_config.reduce_dtype)
        )
        self.sync_precision()
        self._sharder.shard_module(
            self,
            self,
            mesh=topo.shard_mesh,
            world_mesh=topo.world_mesh,
            precision=self.precision,
            reshard_after_forward=fsdp_config.reshard_after_forward,
            offload_policy=None,
        )
        return self


class _TinyTextConfig(XTunerBaseModelConfig):
    model_config = ConfigDict(extra="forbid")

    width: int = 8

    def build(self) -> "_TinyTextModel":
        return _TinyTextModel(self)


class _TinyTextModel(BaseModel):
    def __init__(self, config: _TinyTextConfig) -> None:
        super().__init__(config)  # type: ignore[arg-type]
        self.embed_tokens = nn.Embedding(32, config.width)
        self.layers = nn.ModuleDict({"0": nn.Linear(config.width, config.width)})


class _VisionAlignerComposeConfig(BaseComposeConfig):
    model_config = ConfigDict(title="tiny vision-aligner compose config", extra="forbid")

    vision_config: DeepseekV41VisionConfig = DeepseekV41VisionConfig(
        num_hidden_layers=3,
        hidden_size=64,
        num_attention_heads=4,
        intermediate_size=96,
        patch_size=7,
        attn_impl="eager_attention",
        fully_shard=False,
        compile_cfg=False,
    )
    projector_config: DeepseekV41AlignerConfig = DeepseekV41AlignerConfig(
        vision_hidden_size=64, downsample_ratio=2, out_hidden_size=8, fully_shard=False
    )
    text_config: _TinyTextConfig = _TinyTextConfig(width=8, compile_cfg=False)


def load_on_cpu(model, source, strict: bool = False):
    """Load a checkpoint into a model that lives on the CPU.

    Nothing is
    patched: without an accelerator the base class takes its own CPU path,
    and with one its profiling and its wait for the accelerator run as they
    are.
    """
    return model.from_hf(source, strict=strict)


def save_on_cpu(model, target):
    """Save a model on the CPU, as :func:`load_on_cpu` loads one: the base
    class profiles accelerator memory while saving and empties the accelerator
    cache before the save; a CPU-only process has neither."""
    with (
        patch("xtuner.v1.model.hf.checkpoint_io.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
        patch("xtuner.v1.model.hf.checkpoint_io.DEVICE_MODULE", SimpleNamespace(empty_cache=lambda: None)),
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
    def test_vision_block_and_model_fsdp_cast_forward_inputs_false(self):
        # 验证 DeepSeek-V4.1 视觉块与视觉塔显式声明 fsdp_cast_forward_inputs=False 保护 FP32 RoPE 输入
        from xtuner.v1.model.deepseek_v41.vision import DeepseekV41VisionBlock

        assert DeepseekV41VisionBlock.fsdp_cast_forward_inputs is False
        assert DeepseekV41VisionModel.fsdp_cast_forward_inputs is False

    def test_the_defaults_are_the_released_dimensions(self):
        # 默认配置等于发布版的视觉塔与对齐器维度、头宽和 RoPE 宽度。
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
        # 头维度不能被 4 整除或不能整除 hidden_size 时配置拒绝。
        with pytest.raises(ValueError):
            DeepseekV41VisionConfig(hidden_size=hidden_size, num_attention_heads=num_attention_heads)

    def test_a_rope_theta_that_is_not_positive_is_refused(self):
        # 旋转基不是正数时配置直接拒绝；发布版里这一项存的是整数 10000，照样接受。
        assert DeepseekV41VisionConfig(rope_theta=10000).rope_theta == 10000.0
        with pytest.raises(ValueError):
            DeepseekV41VisionConfig(rope_theta=0)

    def test_the_configs_are_read_from_a_checkpoint(self, tmp_path):
        # from_hf 从 checkpoint config.json 读取视觉塔和 aligner 字段。
        directory, _ = write_vision_checkpoint(tmp_path / "checkpoint", VISION, TEXT_HIDDEN)
        vision = DeepseekV41VisionConfig.from_hf(directory)
        assert vision.num_hidden_layers == 3 and vision.hidden_size == 64 and vision.num_attention_heads == 4
        assert (vision.intermediate_size, vision.patch_size, vision.rope_theta) == (96, 7, 10000.0)
        # A checkpoint without the epsilon runs with the class's default.
        assert vision.rms_norm_eps == 1e-6
        aligner = DeepseekV41AlignerConfig.from_hf(directory)
        assert (aligner.vision_hidden_size, aligner.downsample_ratio, aligner.out_hidden_size) == (64, 2, 80)

    def test_the_norm_epsilon_of_the_checkpoint_is_read(self, tmp_path):
        # checkpoint 显式给出 rms_norm_eps 时优先使用。
        directory, _ = write_vision_checkpoint(tmp_path / "checkpoint", {**VISION, "rms_norm_eps": 1e-5}, TEXT_HIDDEN)
        assert DeepseekV41VisionConfig.from_hf(directory).rms_norm_eps == 1e-5

    def test_another_checkpoint_is_refused(self, tmp_path):
        # 非 deepseek_v41 model_type 的 checkpoint 被拒绝。
        (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v3"}))
        with pytest.raises(ValueError, match="Not a DeepSeek-V4.1 checkpoint"):
            DeepseekV41VisionConfig.from_hf(tmp_path)
        with pytest.raises(ValueError, match="Not a DeepSeek-V4.1 checkpoint"):
            DeepseekV41AlignerConfig.from_hf(tmp_path)

    def test_the_images_are_shared_over_the_sequence_parallel_ranks_unless_turned_off(self, tmp_path):
        # 视觉塔默认在 SP 组内分担图像编码，可显式关闭；checkpoint 未声明该字段时保持默认。
        assert DeepseekV41VisionConfig().shard_images_over_sequence_parallel
        off = DeepseekV41VisionConfig(shard_images_over_sequence_parallel=False)
        assert off.shard_images_over_sequence_parallel is False
        directory, _ = write_vision_checkpoint(tmp_path / "checkpoint", VISION, TEXT_HIDDEN)
        assert DeepseekV41VisionConfig.from_hf(directory).shard_images_over_sequence_parallel


class TestVisionRotary:
    def test_the_table_grows_with_the_row_then_with_the_column(self):
        # 2D RoPE 表前半频率随行增长、后半随列增长，形状与精度符合约定。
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
        # 每个位置只按自己的行/列角度旋转对应分量，左上角位置不旋转。
        cos, sin = vision_cos_sin(1, 2, 8, 10000.0, "cpu")
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, 8, 2, dtype=torch.float32) / 8))
        x = torch.zeros(2, 1, 16)
        # Entry 2 is a row entry, entry 6 a column entry; both use the third frequency.
        x[1, 0, 2] = x[1, 0, 6] = 1.0
        out = apply_vision_rotary(x, cos, sin)
        torch.testing.assert_close(out[0, 0], x[0, 0], rtol=0, atol=0)
        assert out[1, 0, 2] == 1.0 and out[1, 0, 10] == 0.0
        assert out[1, 0, 6] == pytest.approx(cos[1, 0, 6].item()) and out[1, 0, 14] == pytest.approx(
            sin[1, 0, 6].item()
        )
        assert cos[1, 0, 6].item() == pytest.approx(torch.cos(inv_freq[2]).item())

    def test_the_rotation_keeps_the_length_of_every_head(self):
        # 旋转保持每个头向量范数不变，且输出 dtype 与输入一致。
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(9, 4, 16, generator=generator)
        cos, sin = vision_cos_sin(3, 3, 8, 10000.0, "cpu")
        out = apply_vision_rotary(x, cos, sin)
        torch.testing.assert_close(out.norm(dim=-1), x.norm(dim=-1), rtol=1e-5, atol=1e-6)
        out_bfloat16 = apply_vision_rotary(x.to(torch.bfloat16), cos, sin)
        assert out_bfloat16.dtype == torch.bfloat16


class TestVisionNorm:
    """The RMSNorm computes in float32 and refuses a weight that is not float32
    in training."""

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
        # check_image_grid 返回每张图的 (height, width) 列表。
        assert check_image_grid(35 + 16, grid_thw(*GRIDS)) == [(5, 7), (4, 4)]

    def test_grids_that_do_not_account_for_the_patches_are_refused(self):
        # 空网格、多帧、非正边长、patch 数不符或列数不为 3 都被拒绝。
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

    def test_host_grid_is_one_frame_per_image_on_the_host(self):
        # host_grid 在 CPU 上生成 [images, 3] 单帧网格，空列表也保持 [0, 3] 形状。
        grid = host_grid(GRIDS)
        assert grid.device.type == "cpu" and grid.dtype == torch.long
        torch.testing.assert_close(grid, grid_thw(*GRIDS), rtol=0, atol=0)
        assert host_grid([]).shape == (0, 3)

    @pytest.mark.parametrize("ratio", [1, 2, 3, 4])
    def test_the_merged_tokens_are_what_the_merge_makes(self, ratio):
        # merged_tokens 给出的每图 token 数与 _merge_image 实际行数完全一致。
        generator = torch.Generator().manual_seed(0)
        for _ in range(30):
            height, width = (int(number) for number in torch.randint(1, 13, (2,), generator=generator))
            features = torch.randn(height * width, 3, generator=generator)
            assert _merge_image(features, height, width, ratio).shape[0] == merged_tokens([(height, width)], ratio)[0]
        assert merged_tokens(GRIDS, 2) == [3 * 4, 2 * 2]


class TestEncodeAlignedImages:
    """Single-rank behavior of ``encode_aligned_images`` delegating to
    ``ImageFrameSharder``."""

    def test_single_rank_encoding_matches_tower_then_aligner(self):
        # 单卡 encode_aligned_images 的 features 与 delimiters 等于 tower 后接 aligner。
        tower = initialized(vision_config().build())
        aligner = initialized(aligner_config().build())
        pv = pack_of(GRIDS)
        grid = grid_thw(*GRIDS)
        expected = aligner(tower(pv, grid), grid)
        actual = encode_aligned_images(tower, aligner, pv, grid)
        torch.testing.assert_close(actual.features, expected.features, rtol=0, atol=0)
        for name in DELIMITERS:
            torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)

    def test_backward_from_features_alone_reaches_every_parameter(self):
        # 只通过 features 反传也能让 tower 与 aligner（含三个 delimiter）所有参数拿到非 None 有限梯度。
        tower = initialized(vision_config().build())
        aligner = initialized(aligner_config().build())
        out = encode_aligned_images(tower, aligner, pack_of(GRIDS), grid_thw(*GRIDS))
        out.features.square().mean().backward()
        for module in (tower, aligner):
            for name, parameter in module.named_parameters():
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

    def test_zero_images_return_empty_features_and_reach_every_parameter(self):
        # 0 张图时走 dummy 前向，返回 [0, C] 特征，反传后所有 tower/aligner 参数仍有非 None 梯度。
        tower = initialized(vision_config().build())
        aligner = initialized(aligner_config().build())
        pv = torch.zeros(0, 3, VISION["patch_size"], VISION["patch_size"])
        out = encode_aligned_images(tower, aligner, pv, torch.empty((0, 3), dtype=torch.long))
        assert out.features.shape == (0, TEXT_HIDDEN)
        for name in DELIMITERS:
            assert getattr(out, name).shape == (TEXT_HIDDEN,)
        out.features.sum().backward()
        for module in (tower, aligner):
            for name, parameter in module.named_parameters():
                assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

    def test_mismatched_or_missing_grids_are_refused_before_collectives(self):
        # 网格形状非 [images, 3]、网格与 patch 数不一致、或有 patch 却 0 网格时在集合通信前报 ValueError。
        tower = initialized(vision_config().build())
        aligner = initialized(aligner_config().build())
        with pytest.raises(ValueError, match="account for every pixel patch"):
            encode_aligned_images(tower, aligner, pack_of(GRIDS), grid_thw(GRIDS[0]))
        with pytest.raises(ValueError, match="0 image grids"):
            encode_aligned_images(
                tower, aligner, torch.zeros(4, 3, VISION["patch_size"], VISION["patch_size"]), torch.empty((0, 3))
            )
        empty_pv = torch.zeros(0, 3, VISION["patch_size"], VISION["patch_size"])
        for bad_shape in ((0, 4), (0,), ()):
            with pytest.raises(ValueError, match=r"\[images, 3\]"):
                encode_aligned_images(tower, aligner, empty_pv, torch.empty(bad_shape))

    def test_empty_image_patch_runs_through_tower_and_aligner(self):
        # empty_image_patch 产出 1 个零 patch 与 CPU 网格，能正常跑过 tower 和 aligner。
        tower = initialized(vision_config().build())
        aligner = initialized(aligner_config().build())
        pv, grid = empty_image_patch(tower)
        assert pv.shape == (1, 3, VISION["patch_size"], VISION["patch_size"]) and torch.count_nonzero(pv) == 0
        assert grid.device.type == "cpu" and grid.tolist() == [[1, 1, 1]]
        aligned = aligner(tower(pv, grid), grid)
        assert aligned.features.shape == (1, TEXT_HIDDEN)


class TestVisionTower:
    @pytest.fixture()
    def tower(self):
        return initialized(vision_config().build())

    def test_the_tower_builds_on_the_meta_device(self):
        # 视觉塔可以在 meta 设备上构建，包含配置数量的 block。
        with torch.device("meta"):
            tower = vision_config().build()
        assert tower.patch_embed.proj.weight.is_meta
        assert len(tower.blocks) == 3

    def test_iter_fsdp_blocks_returns_the_registered_block_module_list(self):
        # fsdp_block_groups 直接声明已注册的 self.blocks ModuleList（供 FSDP 切分与预取链共用）。
        tower = vision_config().build()
        groups = tower.fsdp_block_groups(FSDPConfig())
        assert len(groups) == 1
        assert isinstance(groups[0].blocks, nn.ModuleList) and groups[0].blocks is tower.blocks
        assert groups[0].cast_forward_inputs is False

    def test_each_block_prefetches_the_next_one(self, tmp_path):
        # 32 个块各自分片、各自聚合参数：没有块间预取链，每个块的聚合都暴露在前后两个块的计算之间。
        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
        try:
            tower = initialized(vision_config(fully_shard=True).build())
            asked = []

            def recording(module, targets):
                asked.append((module, list(targets)))

            with patch.object(FSDPModule, "set_modules_to_forward_prefetch", autospec=True, side_effect=recording):
                tower.fully_shard(
                    FSDPConfig(param_dtype=torch.float32, reduce_dtype=torch.float32, torch_compile=False)
                )
            groups = tower.fsdp_block_groups(FSDPConfig())
            assert groups[0].blocks is tower.blocks
            assert all(isinstance(block, FSDPModule) for block in tower.blocks)
            # The chain is set once every block is sharded: `tower.blocks` holds the sharded modules.
            asked = [(module, targets[0]) for module, targets in asked]
            assert asked == [(tower.blocks[i], tower.blocks[i + 1]) for i in range(len(tower.blocks) - 1)]
        finally:
            dist.destroy_process_group()

    def test_compose_prefetch_chain_wires_embedding_blocks_and_aligner(self):
        # BaseComposeModel.prefetch_chain：视觉塔 fully_shard=True 接块级首尾边，fully_shard=False 回退整塔。
        base_cfg = _VisionAlignerComposeConfig()
        sharded_cfg = base_cfg.model_copy(
            update={"vision_config": base_cfg.vision_config.model_copy(update={"fully_shard": True})}
        )
        compose = BaseComposeModel(sharded_cfg)
        tower = compose.vision_tower
        aligner = compose.multi_modal_projector
        lm = compose.language_model
        assert isinstance(tower, DeepseekV41VisionModel) and isinstance(aligner, DeepseekV41Aligner)
        edges = compose.prefetch_chain()
        assert len(edges) == 4
        assert edges[0][0] is lm.embed_tokens and edges[0][1] == [tower.blocks[0]]
        assert edges[1][0] is tower.blocks[-1] and edges[1][1] == [aligner]
        assert edges[2][0] is aligner and edges[2][1] == [lm]
        assert edges[3][0] is lm and edges[3][1] == [lm.layers["0"]]

        # shard_each_block=False（fully_shard=False）时未分片子块不接入预取链，回退为整塔节点
        unsharded = BaseComposeModel(base_cfg)
        assert isinstance(unsharded.vision_tower, DeepseekV41VisionModel)
        unsharded_edges = unsharded.prefetch_chain()
        assert len(unsharded_edges) == 4
        assert unsharded_edges[0] == (unsharded.language_model.embed_tokens, [unsharded.vision_tower])
        assert unsharded_edges[1] == (unsharded.vision_tower, [unsharded.multi_modal_projector])

    def test_the_weights_initialize_under_the_wrapper_of_the_recomputation(self):
        # fully_shard 重算包装后参数名带 _checkpoint_wrapped_module.，init_weights 仍能透过包装初始化。
        tower = vision_config().build()
        tower.blocks[0] = apply_activation_checkpointing(tower.blocks[0])
        assert any("_checkpoint_wrapped_module." in name for name, _ in tower.named_parameters())
        initialized(tower)
        wrapped = tower.blocks[0]._checkpoint_wrapped_module
        assert torch.equal(wrapped.norm1.weight, torch.ones_like(wrapped.norm1.weight))
        assert wrapped.attn.wqkv.weight.abs().sum() > 0

    def test_an_image_is_encoded_the_same_alone_and_in_a_pack(self, tower):
        # 同一张图单独编码与放进 pack 一起编码结果一致。
        first, second = patches(*GRIDS[0], seed=1), patches(*GRIDS[1], seed=2)
        packed = tower(torch.cat([first, second]), grid_thw(*GRIDS))
        assert packed.shape == (35 + 16, VISION["hidden_size"])
        assert relative_difference(packed[:35], tower(first, grid_thw(GRIDS[0]))) < FORWARD_TOLERANCE
        assert relative_difference(packed[35:], tower(second, grid_thw(GRIDS[1]))) < FORWARD_TOLERANCE

    def test_the_images_of_a_pack_do_not_see_each_other(self, tower):
        # pack 内不同图像之间注意力互不泄漏。
        first = patches(*GRIDS[0], seed=1)
        before = tower(torch.cat([first, patches(*GRIDS[1], seed=2)]), grid_thw(*GRIDS))
        after = tower(torch.cat([first, patches(*GRIDS[1], seed=3)]), grid_thw(*GRIDS))
        assert torch.equal(before[:35], after[:35])
        assert not torch.equal(before[35:], after[35:])

    def test_the_rotary_table_restarts_at_every_image(self, tower):
        # RoPE 位置表在每张图开头重新开始，两张相同图拼 pack 输出完全相同。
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
        # 与逐 patch 循环写出的参考双向注意力数值一致。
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
        expected = expected.reshape(35 + 16, -1) @ attention.wo.weight.T + attention.wo.bias
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_a_grid_that_does_not_account_for_the_patches_is_refused(self, tower):
        # 网格无法解释所有输入 patch 时前向拒绝。
        with pytest.raises(ValueError, match="account for every pixel patch"):
            tower(patches(*GRIDS[0], seed=1), grid_thw(GRIDS[1]))

    def test_the_loss_reaches_every_parameter(self, tower):
        # 视觉塔输出求损失后所有参数都拿到有限梯度。
        tower(patches(*GRIDS[0], seed=1), grid_thw(GRIDS[0])).square().mean().backward()
        for name, parameter in tower.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name

    def test_the_names_are_the_released_ones(self, tower):
        # 参数映射到发布版 HF 权重名（vision.* 前缀）且参数总数正确。
        assert tower.checkpoint_io.to_hf_key_list("patch_embed.proj.weight") == ["vision.patch_embed.proj.weight"]
        assert tower.checkpoint_io.to_hf_key_list("blocks.0.attn.wqkv.bias") == ["vision.blocks.0.attn.wqkv.bias"]
        assert tower.checkpoint_io.to_hf_key_list("blocks.2.mlp.w2.weight") == ["vision.blocks.2.mlp.w2.weight"]
        assert tower.checkpoint_io.to_hf_key_list("norm.weight") == ["vision.norm.weight"]
        assert len(list(tower.named_parameters())) == 3 * 8 + 3

    def test_the_fused_projections_are_declared_for_muon(self, tower):
        # wqkv 和 w1 融合权重向 Muon 声明按投影拆分的行块大小。
        block = tower.blocks[0]
        assert block.attn.get_muon_split_sizes() == {block.attn.wqkv.weight: (64, 64, 64)}
        assert block.mlp.get_muon_split_sizes() == {block.mlp.w1.weight: (96, 96)}

    def test_the_norm_weights_are_declared_fp32_parameters(self, tower):
        # 所有 RMSNorm 权重声明为 fp32 参数，保存 HF 时 norm 存 fp32、其余存 bf16。
        norms = {f"blocks.{i}.norm{j}.weight" for i in range(VISION["num_hidden_layers"]) for j in (1, 2)}
        assert tower.precision.param_names == frozenset(norms | {"norm.weight"})
        save_dtype = tower.precision.save_dtype
        assert save_dtype("blocks.0.norm1.weight", torch.float32, is_buffer=False) == torch.float32
        assert save_dtype("norm.weight", torch.float32, is_buffer=False) == torch.float32
        assert save_dtype("blocks.0.attn.wqkv.weight", torch.float32, is_buffer=False) == torch.bfloat16
        assert save_dtype("patch_embed.proj.bias", torch.float32, is_buffer=False) == torch.bfloat16

    def test_patches_in_another_dtype_are_taken_in_the_dtype_of_the_tower(self, tower):
        # bf16 输入 patch 会被转成视觉塔权重的 dtype 计算。
        image = patches(*GRIDS[1], seed=1)
        out = tower(image.to(torch.bfloat16), grid_thw(GRIDS[1]))
        assert out.dtype == torch.float32
        assert relative_difference(out, tower(image, grid_thw(GRIDS[1]))) < 0.05


# The flash attention and the eager attention, both in bfloat16 on a GPU, round in different places.
GPU_ATTENTION_TOLERANCE = 2e-2
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the flash attention needs a GPU")


class TestTheTowerOnGpu:
    @pytest.mark.gpu
    @needs_gpu
    def test_the_flash_attention_matches_the_eager_attention(self):
        # GPU 上 flash_attention 与 eager_attention 在 bf16 下结果在容差内一致。
        torch.manual_seed(0)
        eager = initialized(vision_config(compile_cfg=False).build()).to("cuda", torch.bfloat16).eval()
        flash = vision_config(attn_impl="flash_attention", compile_cfg=False).build().to("cuda", torch.bfloat16).eval()
        flash.load_state_dict(eager.state_dict())
        pack = torch.cat([patches(*GRIDS[0], seed=1), patches(*GRIDS[1], seed=2)]).to("cuda", torch.bfloat16)
        grids = grid_thw(*GRIDS).to("cuda")
        expected, actual = eager(pack, grids), flash(pack, grids)
        assert actual.shape == (35 + 16, VISION["hidden_size"])
        gap = relative_difference(actual.float(), expected.float())
        assert gap < GPU_ATTENTION_TOLERANCE, gap

    @pytest.mark.gpu
    @needs_gpu
    def test_the_largest_image_is_named_to_the_attention_from_the_host(self):
        """Pass the largest image length as a plain Python int computed on the
        host so no block triggers a device->host `.item()` sync."""
        # max_seqlen 在主机侧作为纯 Python int 传入避免每层 .item() 同步，cu_seqlens 在 GPU 供 flash attention 读取。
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
        assert isinstance(seen["max_seqlen"], int) and not isinstance(seen["max_seqlen"], bool)
        assert seen["max_seqlen"] == max(h * w for h, w in GRIDS)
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
        # FSDP bf16 混合精度下 norm 前向读取 fp32 主权重（Replicate DTensor）而非 bf16 舍入值。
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
        # vision_recompute_ratio=1.0 重算下损失仍能传到所有 fp32 norm 权重，且各 rank 梯度一致。
        tower = self.sharded_tower(recompute_ratio=1.0)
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
        """A parent that shards itself takes the parameters of a tower that is
        not sharded on its own into its own FSDP unit, and casts the fp32 norms
        like any other parameter: the forward is refused.

        Sharded on its own, the tower keeps its float32 weights under the same parent.
        """
        # 未自切分的塔被父模型 FSDP 接管后 norm 变 bf16 报错；自切分后保持 fp32 norm 正常前向。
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
        reads them after the forward."""
        # aligner 前向返回 delimiter 副本，在 forward 之后读取再反传，梯度仍能精确归约回分片参数。
        torch.cuda.set_device(self.rank)
        self.create_pg("cuda")
        aligner = initialized(aligner_config(fully_shard=True).build()).to("cuda")
        aligner.fully_shard(FSDPConfig(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, torch_compile=False))
        aligner = initialized(aligner)
        tower = initialized(vision_config(compile_cfg=False).build()).to("cuda")
        image = patches(*GRIDS[self.rank % len(GRIDS)], seed=self.rank + 1).to("cuda")
        out = aligner(tower(image, grid_thw(GRIDS[self.rank % len(GRIDS)])), grid_thw(GRIDS[self.rank % len(GRIDS)]))
        delimiters = (out.image_start, out.image_end, out.image_newline)
        assert not any(isinstance(value, DTensor) for value in (out.features, *delimiters))
        generator = torch.Generator().manual_seed(self.rank)
        upstream = torch.randn(out.features.shape, generator=generator).to("cuda", out.features.dtype)
        ((out.features * upstream).float().sum() + sum(delimiters).float().sum() * 2).backward()
        aligner.scale_and_reduce_grad()
        reached = set()
        for name, parameter in aligner.named_parameters():
            gradient = parameter.grad
            assert isinstance(gradient, DTensor) and any(isinstance(p, Shard) for p in gradient.placements), name
            local = gradient.to_local()
            assert torch.isfinite(local).all() and float(local.abs().sum()) > 0, name
            if name in DELIMITERS:
                torch.testing.assert_close(local, torch.full_like(local, 2.0), rtol=1e-6, atol=0)
            reached.add(name)
        assert reached == {"w1.weight", "w1.bias", "w2.weight", "w2.bias", *DELIMITERS}


@pytest.mark.gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2")),
    "needs the GPUs of XTUNER_TEST_WORLD_SIZE",
)
class TestAlignerOnGpus(DeterministicDDPTestCase):
    """``DeepseekV41Aligner.fully_shard`` load spec and HF weight
    reconstruction."""

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def test_fully_shard_refreshes_load_spec_for_hf_export(self):
        # fully_shard 后不经过 from_hf，load_spec_mapping 立即标记分片，_get_hf_param 能拼回完整 HF 权重（含 image_start）。
        torch.cuda.set_device(self.rank)
        self.create_pg("cuda")
        ref_state = initialized(aligner_config().build()).state_dict()
        aligner = initialized(aligner_config(fully_shard=True).build()).to("cuda")
        aligner.fully_shard(FSDPConfig(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, torch_compile=False))

        assert aligner.world_mesh is aligner.fsdp_mesh
        cio = aligner.checkpoint_io
        assert cio is not None
        assert set(cio.load_spec_mapping) == set(ref_state)
        for name, spec in cio.load_spec_mapping.items():
            assert spec.is_sharded, name

        reconstructed = {}
        for names, tensors in cio.get_hf_param(cio._load_spec_params(), dtype=torch.bfloat16, device="cpu"):
            reconstructed.update(zip(names, tensors, strict=True))

        expected_hf = {hf_key: ref_state[name] for name in ref_state for hf_key in cio.to_hf_key_list(name)}
        assert set(reconstructed) == set(expected_hf) and "image_start" in reconstructed
        for hf_key, expected in expected_hf.items():
            actual = reconstructed[hf_key]
            assert not isinstance(actual, DTensor) and actual.shape == expected.shape, hf_key
            torch.testing.assert_close(actual, expected.to(actual.dtype), rtol=0, atol=0)


@pytest.mark.gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2")),
    "needs the GPUs of XTUNER_TEST_WORLD_SIZE",
)
class TestShardVisionTowerOnGpus(DeterministicDDPTestCase):
    """``DeepseekV41VisionModel.fully_shard`` via declarative
    ``FSDPBlockGroup`` and ``FSDPSharder``."""

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def test_iter_fsdp_blocks_are_sharded_and_match_unsharded_forward_backward(self):
        # 不同 vision_recompute_ratio 下 FSDPBlockGroup/FSDPSharder 产出 FSDP 块、fp32 主权重，前后向数值对齐未分片参考。
        torch.cuda.set_device(self.rank)
        self.create_pg("cuda")
        ref_cpu = initialized(vision_config(attn_impl="eager_attention").build())
        ref_state = ref_cpu.state_dict()
        ref_tower = ref_cpu.to("cuda")
        ref_tower.eval()
        pv_cpu = pack_of(GRIDS)  # SequenceContext leaves pixel_values on CPU before vision SP.
        grid = grid_thw(*GRIDS)
        with torch.no_grad():
            expected = ref_tower(pv_cpu, grid).float()
        generator = torch.Generator().manual_seed(11)
        upstream = torch.randn(expected.shape, generator=generator).to("cuda")

        for ratio in (0.0, 0.5, 1.0):
            tower = vision_config(fully_shard=True, compile_cfg=False).build()
            tower.load_state_dict(ref_state)
            tower = tower.to("cuda")
            tower.fully_shard(
                FSDPConfig(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.float32,
                    vision_recompute_ratio=ratio,
                    torch_compile=False,
                )
            )
            groups = tower.fsdp_block_groups(FSDPConfig())
            assert groups[0].blocks is tower.blocks
            assert all(isinstance(block, FSDPModule) for block in tower.blocks)
            norm_weight = tower.blocks[0].norm1.weight
            assert isinstance(norm_weight, DTensor) and norm_weight.dtype == torch.float32

            out = tower(pv_cpu, grid)
            torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)
            (out.float() * upstream).sum().backward()
            tower.scale_and_reduce_grad()
            for name, parameter in tower.named_parameters():
                assert parameter.grad is not None, name
                assert torch.isfinite(local_tensor(parameter.grad)).all(), name
            tower.zero_grad(set_to_none=True)
            del tower
            dist.barrier()


@pytest.mark.gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2")),
    "needs the GPUs of XTUNER_TEST_WORLD_SIZE",
)
class TestVisionSequenceParallelOnGpus(DeterministicDDPTestCase):
    """2-GPU ``encode_aligned_images`` over ``ImageFrameSharder`` with FSDP-
    sharded tower and aligner."""

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def _fsdp_pair(self, ratio: float = 0.5):
        ref_tower = initialized(vision_config(attn_impl="eager_attention").build())
        ref_aligner = initialized(aligner_config().build())
        tower = vision_config(fully_shard=True, compile_cfg=False).build()
        tower.load_state_dict(ref_tower.state_dict())
        aligner = aligner_config(fully_shard=True).build()
        aligner.load_state_dict(ref_aligner.state_dict())
        ref_tower, ref_aligner = ref_tower.to("cuda"), ref_aligner.to("cuda")
        tower, aligner = tower.to("cuda"), aligner.to("cuda")
        tower.fully_shard(
            FSDPConfig(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
                vision_recompute_ratio=ratio,
                torch_compile=False,
            )
        )
        aligner.fully_shard(FSDPConfig(param_dtype=torch.float32, reduce_dtype=torch.float32, torch_compile=False))
        return ref_tower, ref_aligner, tower, aligner

    def test_sp_features_and_gradients_match_unsharded_reference(self):
        # LPT 把图像非连续交错分给两个 SP rank（rank 0 拿图 0 和 3），gather 还原后前向特征和反传参数梯度与单卡参考一致。
        if self.world_size != 2:
            self.skipTest("test expects XTUNER_TEST_WORLD_SIZE=2")
        torch.cuda.set_device(self.rank)
        self.create_pg("cuda")
        sp_mesh: DeviceMesh = init_device_mesh("cuda", (self.world_size,))
        # Patch counts [20, 18, 18, 17, 16]: LPT assigns {0, 3} to rank 0 and {1, 2, 4} to rank 1.
        grids = [(4, 5), (3, 6), (2, 9), (17, 1), (4, 4)]
        pv = pack_of(grids)  # CPU pixel_values, sliced locally before H2D by ImageFrameSharder.
        grid = grid_thw(*grids)
        ref_tower, ref_aligner, tower, aligner = self._fsdp_pair(ratio=0.5)

        # Hopper SM90 上参考 M>=64 与 SP 分片 M<64 命中不同 GEMM tiling，FP32 累加顺序差异约 3e-5（CPU 为 0），
        # 因此关闭 TF32 并将 GPU 前向特征与梯度容差放宽到 rtol=1e-3, atol=1e-4。
        allow_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.no_grad():
                expected_features = ref_aligner(ref_tower(pv, grid), grid).features
                out = encode_aligned_images(tower, aligner, pv, grid.to("cuda"), sp_mesh=sp_mesh)
                assert out.features.shape == expected_features.shape
                torch.testing.assert_close(out.features, expected_features, rtol=1e-3, atol=1e-4)

            generator = torch.Generator().manual_seed(7)
            upstream = torch.randn(expected_features.shape, generator=generator).to("cuda")
            ref_features = ref_aligner(ref_tower(pv, grid), grid).features
            (ref_features * upstream).sum().backward()

            tower.zero_grad(set_to_none=True)
            aligner.zero_grad(set_to_none=True)
            out = encode_aligned_images(tower, aligner, pv, grid, sp_mesh=sp_mesh)
            (out.features * upstream).sum().backward()
            tower.scale_and_reduce_grad()
            aligner.scale_and_reduce_grad()

            ref_tower_grads = {name: p.grad for name, p in ref_tower.named_parameters()}
            for name, parameter in tower.named_parameters():
                clean = name.replace("_checkpoint_wrapped_module.", "")
                assert parameter.grad is not None, name
                torch.testing.assert_close(full_tensor(parameter.grad), ref_tower_grads[clean], rtol=1e-3, atol=1e-4)
            ref_aligner_grads = {name: p.grad for name, p in ref_aligner.named_parameters() if name.startswith("w")}
            for name, parameter in aligner.named_parameters():
                assert parameter.grad is not None and torch.isfinite(local_tensor(parameter.grad)).all(), name
                if name in ref_aligner_grads:
                    torch.testing.assert_close(
                        full_tensor(parameter.grad), ref_aligner_grads[name], rtol=1e-3, atol=1e-4
                    )
            dist.barrier()
        finally:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32

    def test_single_image_empty_sp_rank_runs_dummy_symmetrically(self):
        # 只有 1 张图时 rank 0 编码真实图、rank 1 走 dummy_fn，两 rank FSDP 前反向对称完成且全参数有非 None 有限梯度。
        if self.world_size != 2:
            self.skipTest("test expects XTUNER_TEST_WORLD_SIZE=2")
        torch.cuda.set_device(self.rank)
        self.create_pg("cuda")
        sp_mesh: DeviceMesh = init_device_mesh("cuda", (self.world_size,))
        ref_tower, ref_aligner, tower, aligner = self._fsdp_pair(ratio=1.0)
        pv = pack_of([GRIDS[1]])
        grid = grid_thw(GRIDS[1])

        with torch.no_grad():
            ref_features = ref_aligner(ref_tower(pv, grid), grid).features
        out = encode_aligned_images(tower, aligner, pv, grid, sp_mesh=sp_mesh)
        assert out.features.shape == ref_features.shape
        torch.testing.assert_close(out.features, ref_features, rtol=1e-4, atol=1e-5)
        for name in DELIMITERS:
            torch.testing.assert_close(getattr(out, name), getattr(ref_aligner, name).to("cuda"), rtol=0, atol=0)

        out.features.square().mean().backward()
        tower.scale_and_reduce_grad()
        aligner.scale_and_reduce_grad()
        for module in (tower, aligner):
            for name, parameter in module.named_parameters():
                assert parameter.grad is not None, name
                assert torch.isfinite(local_tensor(parameter.grad)).all(), name
        dist.barrier()

    def test_zero_images_across_sp_ranks_run_dummy_symmetrically(self):
        # 全局 0 张图时所有 SP rank 一致走 dummy_fn，返回 [0, C] 特征且反传对称完成、所有参数有梯度。
        torch.cuda.set_device(self.rank)
        self.create_pg("cuda")
        sp_mesh: DeviceMesh = init_device_mesh("cuda", (self.world_size,))
        _, _, tower, aligner = self._fsdp_pair(ratio=0.0)
        pv = torch.zeros(0, 3, VISION["patch_size"], VISION["patch_size"])
        out = encode_aligned_images(tower, aligner, pv, torch.empty((0, 3), dtype=torch.long), sp_mesh=sp_mesh)
        assert out.features.shape == (0, TEXT_HIDDEN)
        for name in DELIMITERS:
            assert getattr(out, name).shape == (TEXT_HIDDEN,)

        out.features.sum().backward()
        tower.scale_and_reduce_grad()
        aligner.scale_and_reduce_grad()
        for module in (tower, aligner):
            for name, parameter in module.named_parameters():
                assert parameter.grad is not None, name
                assert torch.isfinite(local_tensor(parameter.grad)).all(), name
        dist.barrier()


class TestAligner:
    def test_a_token_reads_its_own_square_of_patches(self):
        # 每个 token 只读自己 ratio x ratio 的 patch 方阵（行优先、通道拼接），边缘不足补零。
        features = torch.arange(35 * 4, dtype=torch.float32).view(35, 4)

        def patch(row: int, column: int) -> torch.Tensor:
            return features[row * 7 + column]

        merged = _merge_image(features, 5, 7, 2)
        assert merged.shape == (3 * 4, 4 * 4)

        def square(*vectors: torch.Tensor) -> torch.Tensor:
            return torch.stack(vectors, dim=1).flatten()

        same = partial(torch.testing.assert_close, rtol=0, atol=0)
        same(merged[0], square(patch(0, 0), patch(0, 1), patch(1, 0), patch(1, 1)))
        same(merged[1], square(patch(0, 2), patch(0, 3), patch(1, 2), patch(1, 3)))
        same(merged[4], square(patch(2, 0), patch(2, 1), patch(3, 0), patch(3, 1)))
        zeros = torch.zeros(4)
        same(merged[3], square(patch(0, 6), zeros, patch(1, 6), zeros))
        same(merged[11], square(patch(4, 6), zeros, zeros, zeros))

    def test_an_image_is_merged_the_same_alone_and_in_a_pack(self):
        # 单图 merge 与 pack 内逐图 merge 结果一致。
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
        # 三个 delimiter 形状为文本宽度，映射到顶层 HF 权重名，总参数数为 7。
        aligner = initialized(aligner_config().build())
        for name in DELIMITERS:
            delimiter = getattr(aligner, name)
            assert delimiter.shape == (TEXT_HIDDEN,) and delimiter.isfinite().all()
            assert aligner.checkpoint_io.to_hf_key_list(name) == [name]
        assert aligner.checkpoint_io.to_hf_key_list("w1.weight") == ["aligner.w1.weight"]
        assert aligner.checkpoint_io.to_hf_key_list("w2.bias") == ["aligner.w2.bias"]
        assert len(list(aligner.named_parameters())) == 7

    def test_the_forward_hands_out_the_delimiters(self):
        """The backbone writes the delimiters into its row after the forward of the aligner, so the
        forward gives them out: the parameters they are when nothing shards them."""
        # 未分片时 forward 返回的 delimiter 与参数值相等。
        aligner = initialized(aligner_config().build())
        aligned = aligner(torch.randn(16, VISION["hidden_size"]), grid_thw(GRIDS[1]))
        assert aligned.features.shape == (4, TEXT_HIDDEN)
        for name in DELIMITERS:
            assert torch.equal(getattr(aligned, name), getattr(aligner, name)), name

    def test_the_mlp_and_the_delimiters_get_gradients(self):
        # 只通过 features 反传时 MLP 与输入特征拿到梯度，而 delimiter 参数不被使用（grad 为 None）。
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
        # 从 checkpoint 加载视觉塔或 aligner 权重逐位一致。
        directory, tensors = checkpoint
        model = (vision_config() if kind == "vision" else aligner_config()).build()
        loaded, _, missing = load_on_cpu(model, directory)
        assert not missing and loaded == {name for name, _ in model.named_parameters()}
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter, tensors[model.checkpoint_io.to_hf_key_list(name)[0]], rtol=0, atol=0)

    @pytest.mark.parametrize("kind", ["vision", "aligner"])
    def test_a_checkpoint_with_exactly_the_module_loads_strictly(self, tmp_path, kind):
        # 只含对应模块权重前缀的 checkpoint 可以 strict=True 严格加载。
        keep = ("vision.",) if kind == "vision" else ("aligner.", *DELIMITERS)
        directory, _ = write_vision_checkpoint(tmp_path / kind, VISION, TEXT_HIDDEN, keep=keep)
        model = (vision_config() if kind == "vision" else aligner_config()).build()
        _, _, missing = load_on_cpu(model, directory, strict=True)
        assert not missing

    def test_a_tensor_left_out_of_the_checkpoint_is_reported(self, tmp_path):
        # checkpoint 缺失的张量按 HF 名报告到 missing。
        directory, _ = write_vision_checkpoint(
            tmp_path / "checkpoint", VISION, TEXT_HIDDEN, without=("vision.norm.weight", "image_newline")
        )
        _, _, missing = load_on_cpu(vision_config().build(), directory)
        assert missing == {"vision.norm.weight"}
        _, _, missing = load_on_cpu(aligner_config().build(), directory)
        assert missing == {"image_newline"}

    @pytest.mark.parametrize("kind", ["vision", "aligner"])
    def test_what_is_saved_loads_back_bitwise(self, tmp_path, checkpoint, kind):
        # save_hf 保存后再 from_hf 严格加载回来，数值与精度策略保存 dtype 完全一致。
        directory, _ = checkpoint
        model = (vision_config() if kind == "vision" else aligner_config()).build()
        load_on_cpu(model, directory)
        saved = tmp_path / "saved"
        save_on_cpu(model, saved)
        reloaded = (vision_config() if kind == "vision" else aligner_config()).build()
        _, _, missing = load_on_cpu(reloaded, saved, strict=True)
        assert not missing
        for (name, parameter), (other_name, other) in zip(model.named_parameters(), reloaded.named_parameters()):
            assert name == other_name
            saved_as = model.precision.save_dtype(name, parameter.dtype, is_buffer=False)
            expected = parameter.to(saved_as).to(torch.float32)
            torch.testing.assert_close(other, expected, rtol=0, atol=0)


needs_checkpoint = pytest.mark.skipif(
    not CHECKPOINT, reason=f"set {RELEASED_WEIGHTS} to a released checkpoint directory"
)
needs_automodel = pytest.mark.skipif(
    not automodel_deepseek_v41_available(),
    reason="set XTUNER_TEST_AUTOMODEL_DIR",
)


class TestAgainstTheOfficialInferenceCode:
    """The released ``inference/vision.py`` encodes one image per call; ours a
    whole pack."""

    @needs_checkpoint
    def test_the_tower_and_the_aligner_match_on_one_image(self, official):
        # 小塔与官方 inference/vision.py 的 ViT 和 Aligner 单图前向一致。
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
        # 不同大小的图像分别做注意力（eager 或 sdpa），合并后的输出仍与 AutoModel 逐图编码一致。
        tower = initialized(vision_config(attn_impl=attention).build())
        automodel_vision.tower.load_state_dict(tower.state_dict())
        pack = torch.cat([patches(*GRIDS[0], seed=1), patches(*GRIDS[1], seed=2)])
        with torch.no_grad():
            expected = _automodel_tower_pack(automodel_vision.tower, pack, GRIDS)
            actual = tower(pack, grid_thw(*GRIDS))
        assert relative_difference(actual, expected) < FORWARD_TOLERANCE

    @needs_automodel
    def test_the_aligner_matches_on_a_pack_of_images(self, automodel_vision):
        # aligner 在 pack 上的输出与 AutoModel aligner 逐图合并拼接的结果一致。
        aligner = initialized(aligner_config().build())
        automodel_vision.aligner.load_state_dict(
            {name: parameter for name, parameter in aligner.state_dict().items() if name.startswith("w")}
        )
        generator = torch.Generator().manual_seed(0)
        features = torch.randn(35 + 16, VISION["hidden_size"], generator=generator)
        with torch.no_grad():
            expected = _automodel_aligner_pack(automodel_vision.aligner, features, GRIDS)
            actual = aligner(features, grid_thw(*GRIDS)).features
        assert relative_difference(actual, expected) < FORWARD_TOLERANCE

    @needs_automodel
    def test_the_patches_get_the_same_gradient(self, automodel_vision):
        # 随机上游梯度下输入 patch 的梯度与 AutoModel 逐图编码拼接一致。
        tower = initialized(vision_config().build())
        automodel_vision.tower.load_state_dict(tower.state_dict())
        generator = torch.Generator().manual_seed(0)
        pack = torch.randn(35 + 16, 3, VISION["patch_size"], VISION["patch_size"], generator=generator)
        upstream = torch.randn(35 + 16, VISION["hidden_size"], generator=generator)
        ours = pack.clone().requires_grad_()
        theirs = pack.clone().requires_grad_()
        (tower(ours, grid_thw(*GRIDS)) * upstream).sum().backward()
        (_automodel_tower_pack(automodel_vision.tower, theirs, GRIDS) * upstream).sum().backward()
        assert ours.grad.norm() > 1
        assert relative_difference(ours.grad, theirs.grad) < FORWARD_TOLERANCE


class TestReleasedWeights:
    """The vision side of a released checkpoint: every tensor, then a forward with the released
    weights."""

    @needs_checkpoint
    def test_every_vision_tensor_loads_bitwise(self):
        # 发布版权重所有 vision/aligner/delimiter 张量逐位加载且键集合互不重叠、完全覆盖。
        with open(Path(CHECKPOINT) / "model.safetensors.index.json", encoding="utf-8") as file:
            weight_map = json.load(file)["weight_map"]
        expected_counts = {"vision": 32 * 8 + 3, "aligner": 7}
        claimed = set()
        for kind, config in (("vision", DeepseekV41VisionConfig()), ("aligner", DeepseekV41AlignerConfig())):
            model = config.build()
            _, _, missing = load_on_cpu(model, CHECKPOINT)
            assert not missing, kind
            parameters = {
                model.checkpoint_io.to_hf_key_list(name)[0]: parameter for name, parameter in model.named_parameters()
            }
            assert len(parameters) == expected_counts[kind]
            assert claimed.isdisjoint(parameters)
            claimed.update(parameters)
            for shard in sorted({weight_map[key] for key in parameters}):
                with safe_open(Path(CHECKPOINT) / shard, framework="pt", device="cpu") as file:
                    for key in sorted(key for key in parameters if weight_map[key] == shard):
                        assert torch.equal(parameters[key].detach().to(torch.bfloat16), file.get_tensor(key)), key
        prefixes = ("vision.", "aligner.", *DELIMITERS)
        released = {key for key in weight_map if key.startswith(prefixes)}
        assert released == claimed, sorted(released ^ claimed)[:8]

    @needs_checkpoint
    def test_the_released_weights_match_the_official_code(self, official):
        # 发布版真实权重下 tower + aligner 前向与官方代码数值一致。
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
