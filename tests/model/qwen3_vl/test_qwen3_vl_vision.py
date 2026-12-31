"""Qwen3-VL / Qwen3.5 视觉塔位置嵌入与 PatchEmbed 单元测试。

TestQwen3VLVisionPatchEmbed
    test_cpu_patch_embed_preserves_conv3d_contract  CPU 上保持原 Conv3d 路径与权重形状
    test_cuda_patch_embed_matches_conv3d            CUDA 上 F.linear 路径与 Conv3d 数值一致且梯度正常
TestQwen3VLVisionPosEmbed
    test_fast_pos_embed_interpolate_matches_bilinear  CPU 上 fast_pos_embed_interpolate 与显式四角双线性插值一致
TestQwen3VLVisionInitAndOffload
    test_vision_init_is_safe_on_cpu_and_meta_without_cuda_stream  CPU/meta 构造不创建 CUDA Stream 且前向循环不调用 os.getenv
    test_vision_layer_and_model_fsdp_cast_forward_inputs_false  视觉层与视觉塔声明 fsdp_cast_forward_inputs=False
"""

import os
from typing import Any
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.model.qwen3_vl.config import Qwen3VLVisionConfig
from xtuner.v1.model.qwen3_vl.vision import Qwen3VLVisionPatchEmbed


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
            ref = patch_embed.proj(x.detach().view(-1, IN_CHANNELS, TEMPORAL_PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)).view(
                -1, HIDDEN
            )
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

        # Conv3d 默认 cuDNN TF32（~7e-4 误差）而 F.linear 默认纯 FP32；flags 上下文关闭 TF32 以纯 FP32 严格比对。
        with torch.backends.cudnn.flags(allow_tf32=False):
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


def _four_corner_bilinear_ref(
    pos_weight: torch.Tensor, grid_thw: torch.Tensor, n_side: int, m_size: int
) -> torch.Tensor:
    table = pos_weight.detach().float().view(n_side, n_side, -1)
    outputs = []
    for t, h, w in grid_thw.tolist():
        ys = torch.linspace(0, n_side - 1, h, dtype=torch.float32)
        xs = torch.linspace(0, n_side - 1, w, dtype=torch.float32)
        y0, x0 = ys.floor().long(), xs.floor().long()
        y1, x1 = (y0 + 1).clamp(max=n_side - 1), (x0 + 1).clamp(max=n_side - 1)
        dy, dx = (ys - y0.float())[:, None], (xs - x0.float())[None, :]
        c00 = table[y0[:, None], x0[None, :]]
        c01 = table[y0[:, None], x1[None, :]]
        c10 = table[y1[:, None], x0[None, :]]
        c11 = table[y1[:, None], x1[None, :]]
        out = (
            c00 * ((1 - dy) * (1 - dx))[..., None]
            + c01 * ((1 - dy) * dx)[..., None]
            + c10 * (dy * (1 - dx))[..., None]
            + c11 * (dy * dx)[..., None]
        )
        merged = out.reshape(h // m_size, m_size, w // m_size, m_size, -1).permute(0, 2, 1, 3, 4)
        merged = merged.reshape(1, -1, table.size(-1))
        outputs.append(merged.expand(t, -1, -1).reshape(-1, table.size(-1)))
    return torch.cat(outputs, dim=0)


class TestQwen3VLVisionPosEmbed:
    """Qwen3-VL / Qwen3.5 视觉位置嵌入双线性插值的行为契约。"""

    def test_fast_pos_embed_interpolate_matches_bilinear(self):
        # 验证 fast_pos_embed_interpolate 的非整数网格四角权重配对与显式双线性插值逐元素一致（不错配对角）。
        torch.manual_seed(0)
        with patch("torch.cuda.Stream", return_value=None):
            vision = _tiny_vision_cfg().build()
        with torch.no_grad():
            vision.pos_embed.weight.normal_()

        grid_thw = torch.tensor([[1, 6, 6], [2, 4, 8], [1, 10, 4]], dtype=torch.long)
        out = vision.fast_pos_embed_interpolate(grid_thw)
        ref = _four_corner_bilinear_ref(
            vision.pos_embed.weight,
            grid_thw,
            vision.num_grid_per_side,
            vision.spatial_merge_size,
        )

        assert out.shape == ref.shape
        torch.testing.assert_close(out, ref, rtol=0, atol=1e-6)


class TestQwen3VLVisionInitAndOffload:
    """Qwen3VLVisionModel 无卡 CPU/meta 构造与激活卸载环境变量一次解析契约。"""

    def test_vision_layer_and_model_fsdp_cast_forward_inputs_false(self):
        # 验证 Qwen3-VL 视觉层与视觉塔显式声明 fsdp_cast_forward_inputs=False 保护 FP32 RoPE 输入
        from xtuner.v1.model.qwen3_vl.vision import Qwen3VLVisionLayer, Qwen3VLVisionModel

        assert Qwen3VLVisionLayer.fsdp_cast_forward_inputs is False
        assert Qwen3VLVisionModel.fsdp_cast_forward_inputs is False

    def test_vision_init_is_safe_on_cpu_and_meta_without_cuda_stream(self, monkeypatch: pytest.MonkeyPatch):
        # 回归 F8.5 & F10.2：__init__ 不无条件创建 torch.cuda.Stream()（CPU/meta 安全），
        # 且前向层循环不再逐层调用 os.getenv("VL_XTUNER_ACTIVATION_OFFLOAD")。
        monkeypatch.delenv("VL_XTUNER_ACTIVATION_OFFLOAD", raising=False)
        with patch("torch.cuda.Stream", side_effect=AssertionError("must not eagerly create CUDA Stream")):
            cpu_vision: Any = _tiny_vision_cfg().build().eval()
            with torch.device("meta"):
                meta_vision = _tiny_vision_cfg().build()
        assert cpu_vision.offload_stream is None
        assert meta_vision.offload_stream is None

        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        x = torch.randn(4, patch_dim)
        grid_thw = torch.tensor([[1, 2, 2]], dtype=torch.long)
        orig_getenv = os.getenv

        def _forbid_offload_getenv(key: str, default=None):
            if key == "VL_XTUNER_ACTIVATION_OFFLOAD":
                raise AssertionError("hot-path forward must not call os.getenv for VL_XTUNER_ACTIVATION_OFFLOAD")
            return orig_getenv(key, default)

        with (
            patch("torch.cuda.Stream", side_effect=AssertionError("CPU forward must not create CUDA Stream")),
            patch("xtuner.v1.model.qwen3_vl.vision.os.getenv", side_effect=_forbid_offload_getenv),
            torch.no_grad(),
        ):
            hidden, deepstack = cpu_vision(x, grid_thw)
        assert hidden.shape == (4, HIDDEN) and deepstack == []
        assert cpu_vision.offload_stream is None
