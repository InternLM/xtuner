"""Qwen3-VL / Qwen3.5 视觉塔 PatchEmbed 单元测试。

TestQwen3VLVisionPatchEmbed
    test_cpu_patch_embed_preserves_conv3d_contract  CPU 上保持原 Conv3d 路径与权重形状
    test_cuda_patch_embed_matches_conv3d            CUDA 上 F.linear 路径与 Conv3d 数值一致且梯度正常
"""

import pytest
import torch

from xtuner.v1.model.compose.qwen3_vl.modeling_vision import Qwen3VLVisionPatchEmbed
from xtuner.v1.model.compose.qwen3_vl.qwen3_vl_config import Qwen3VLVisionConfig


IN_CHANNELS = 3
TEMPORAL_PATCH_SIZE = 2
PATCH_SIZE = 4
HIDDEN = 64


def _tiny_vision_cfg() -> Qwen3VLVisionConfig:
    return Qwen3VLVisionConfig(
        in_channels=IN_CHANNELS,
        depth=2,
        hidden_size=HIDDEN,
        num_attention_heads=4,
        intermediate_size=128,
        patch_size=PATCH_SIZE,
        spatial_merge_size=2,
        temporal_patch_size=TEMPORAL_PATCH_SIZE,
        num_position_embeddings=16,
        deepstack_visual_indexes=[],
        attn_impl="eager_attention",
        fully_shard=False,
    )


class TestQwen3VLVisionPatchEmbed:
    """Qwen3-VL / Qwen3.5 共用的 3D PatchEmbed 在 CPU 与 CUDA 路径下的行为契约。"""

    def test_cpu_patch_embed_preserves_conv3d_contract(self):
        # CPU 路径保持原 Conv3d 语义与 checkpoint 权重形状，且梯度可正常反传。
        torch.manual_seed(0)
        patch_embed = Qwen3VLVisionPatchEmbed(_tiny_vision_cfg())
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        x = torch.randn(16, patch_dim, requires_grad=True)

        out = patch_embed(x)
        with torch.no_grad():
            ref = patch_embed.proj(
                x.detach().view(-1, IN_CHANNELS, TEMPORAL_PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)
            ).view(-1, HIDDEN)
        assert patch_embed.proj.weight.shape == (HIDDEN, IN_CHANNELS, TEMPORAL_PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)
        assert torch.equal(out, ref)

        out.sum().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0
        assert patch_embed.proj.weight.grad is not None and patch_embed.proj.weight.grad.abs().sum() > 0

    @pytest.mark.gpu
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_cuda_patch_embed_matches_conv3d(self, dtype):
        # CUDA 上 patch_embed 走单次 F.linear，结果必须与原 Conv3d 路径一致且梯度可反传。
        if not torch.cuda.is_available():
            pytest.skip("needs a GPU")
        torch.manual_seed(0)
        vision = _tiny_vision_cfg().build()
        patch_embed = vision.patch_embed.to("cuda", dtype)
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        x = torch.randn(32, patch_dim, device="cuda", dtype=dtype, requires_grad=True)

        out = patch_embed(x)
        with torch.no_grad():
            ref = patch_embed.proj(
                x.detach().view(-1, IN_CHANNELS, TEMPORAL_PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)
            ).view(-1, HIDDEN)
        tol = 1e-2 if dtype is torch.bfloat16 else 1e-5
        torch.testing.assert_close(out, ref, rtol=tol, atol=tol)

        out.sum().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0
        assert patch_embed.proj.weight.grad is not None and patch_embed.proj.weight.grad.abs().sum() > 0
