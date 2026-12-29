"""Qwen3-VL 前向占位符计数不匹配 fail-fast 行为测试。

- TestQwen3VLFailFast
  - test_matching_image_and_video_placeholders_forward_cleanly
  - test_placeholder_mismatch_raises_value_error_instead_of_swallowing
  - test_placeholder_mismatch_in_list_microbatch_raises_value_error
"""

from __future__ import annotations

from typing import cast

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.qwen3_vl.config import (
    Qwen3VLBaseConfig,
    Qwen3VLProjectorConfig,
    Qwen3VLVisionConfig,
)
from xtuner.v1.model.qwen3_vl.text_dense import Qwen3VLTextDenseConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module_core.rms_norm import RMSNormConfig


IMAGE_TOKEN_ID = 99
VIDEO_TOKEN_ID = 100
PATCH_DIM = 3 * 2 * 4 * 4  # in_channels * temporal_patch_size * patch_size^2 = 96


def _build_tiny_qwen3_vl():
    vision_cfg = Qwen3VLVisionConfig(
        in_channels=3,
        depth=1,
        hidden_size=32,
        num_attention_heads=4,
        intermediate_size=64,
        patch_size=4,
        spatial_merge_size=2,
        temporal_patch_size=2,
        num_position_embeddings=16,
        deepstack_visual_indexes=[0],
        attn_impl="eager_attention",
        fully_shard=False,
    )
    projector_cfg = Qwen3VLProjectorConfig(
        vision_hidden_size=32,
        text_hidden_size=32,
        spatial_merge_size=2,
        deepstack_visual_indexes=[0],
        fully_shard=False,
    )
    text_cfg = Qwen3VLTextDenseConfig(
        vocab_size=128,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        norm_cfg=RMSNormConfig(eps=1e-6, op_backend="torch"),
        hidden_act="silu",
        attention=MHAConfig(
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=8,
            qk_norm=True,
            attn_impl="eager_attention",
        ),
        rope_parameters_cfg=RopeParametersConfig(
            rope_theta=10000.0,
            rope_type="mrope_interleaved",
            mrope_section=[2, 1, 1],
        ),
        compile_cfg=False,
    )
    cfg = Qwen3VLBaseConfig(
        vision_config=vision_cfg,
        projector_config=projector_cfg,
        text_config=text_cfg,
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        compile_cfg=False,
    )
    torch.manual_seed(0)
    return cfg.build().eval()


def _make_seq_ctx(token_ids: list[int], *, raw_patches: int = 8) -> SequenceContext:
    seq_len = len(token_ids)
    input_ids = torch.tensor([token_ids], dtype=torch.long)
    ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, input_ids),), device="cpu")
    ctx.pixel_values = cast(torch.FloatTensor, torch.randn(raw_patches, PATCH_DIM, dtype=torch.float32))
    ctx.image_grid_thw = torch.tensor([[1, 2, raw_patches // 2]], dtype=torch.long)
    ctx.position_ids = cast(
        torch.LongTensor, torch.arange(seq_len, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1).clone()
    )
    return ctx


class TestQwen3VLFailFast:
    """Qwen3VLForConditionalGeneration 占位符与视觉特征计数校验的 fail-fast 行为。"""

    def test_matching_image_and_video_placeholders_forward_cleanly(self) -> None:
        # 合法正控：grid=[1, 2, 4] 产出 2 个视觉特征，input_ids 含 1 图像 + 1 视频占位符时前向正常产出有限 logits
        model = _build_tiny_qwen3_vl()
        ctx = _make_seq_ctx([10, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, 11, 12], raw_patches=8)
        with torch.no_grad():
            out = model(seq_ctx=ctx, loss_ctx=None)
        assert out["logits"].shape == (1, 5, 128)
        assert torch.isfinite(out["logits"]).all()

    @pytest.mark.parametrize(
        "token_ids",
        [
            [10, IMAGE_TOKEN_ID, 11, 12, 13],  # 缺 1 个占位符 (1 vs 2)
            [10, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, 11],  # 多 1 个占位符 (3 vs 2)
            [10, 11, 12, 13, 14],  # 0 个占位符 (0 vs 2)
        ],
    )
    def test_placeholder_mismatch_raises_value_error_instead_of_swallowing(self, token_ids: list[int]) -> None:
        # 占位符计数与视觉特征数不匹配时直接抛 ValueError，不再走 except Exception 乘零吞错继续前向
        # 示例:
        #   grid=[1, 2, 4] -> visual_features=2, input_ids 仅含 1 个 <|image|>
        #   改前: except Exception 打日志并将 visual_embeds*0 后继续返回无意义 logits
        #   改后: 立即抛 ValueError("Visual features and image|video tokens do not match...")
        model = _build_tiny_qwen3_vl()
        ctx = _make_seq_ctx(token_ids, raw_patches=8)
        with torch.no_grad(), pytest.raises(ValueError, match="do not match"):
            model(seq_ctx=ctx, loss_ctx=None)

    def test_placeholder_mismatch_in_list_microbatch_raises_value_error(self) -> None:
        # list[SequenceContext] 微批输入中含占位符不匹配样本时同样立即 fail-fast 抛 ValueError
        model = _build_tiny_qwen3_vl()
        good = _make_seq_ctx([10, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 11], raw_patches=8)
        bad = _make_seq_ctx([10, IMAGE_TOKEN_ID, 11, 12], raw_patches=8)
        with torch.no_grad(), pytest.raises(ValueError, match="do not match"):
            model(seq_ctx=[good, bad], loss_ctx=[None, None])  # type: ignore[arg-type]
