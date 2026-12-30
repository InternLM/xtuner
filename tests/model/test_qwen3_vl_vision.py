"""Qwen3-VL / Qwen3.5 视觉塔 PatchEmbed 和 RoPE 单元测试。

TestQwen3VLVisionPatchEmbed
    test_cpu_patch_embed_preserves_conv3d_contract  CPU 上保持原 Conv3d 路径与权重形状
    test_cuda_patch_embed_matches_conv3d            CUDA 上 F.linear 路径与 Conv3d 数值一致且梯度正常
TestQwen3VLVisionRoPE
    test_vision_rope_selection  融合开关与设备和 HF 模式的组合
    test_local_qkv_rotated_before_sequence_parallel_exchange  序列并行通信前旋转本地 Q、K
    test_fused_vision_rope_forward_backward  比较视觉塔输出、输入与参数梯度
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.model.compose.qwen3_vl import modeling_vision as vision_ops
from xtuner.v1.model.compose.qwen3_vl.modeling_vision import Qwen3VLVisionPatchEmbed
from xtuner.v1.model.compose.qwen3_vl.qwen3_vl_config import Qwen3VLVisionConfig


IN_CHANNELS = 3
TEMPORAL_PATCH_SIZE = 2
PATCH_SIZE = 4
HIDDEN = 64


def _tiny_vision_cfg(cfg_cls: type[Qwen3VLVisionConfig] = Qwen3VLVisionConfig) -> Qwen3VLVisionConfig:
    return cfg_cls(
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

        out = patch_embed(x)
        with torch.no_grad():
            ref = patch_embed.proj(x.detach().view(-1, IN_CHANNELS, TEMPORAL_PATCH_SIZE, PATCH_SIZE, PATCH_SIZE)).view(
                -1, HIDDEN
            )
        tol = 1e-2 if dtype is torch.bfloat16 else 1e-5
        torch.testing.assert_close(out, ref, rtol=tol, atol=tol)

        out.sum().backward()
        assert x.grad is not None and x.grad.abs().sum() > 0
        assert patch_embed.proj.weight.grad is not None and patch_embed.proj.weight.grad.abs().sum() > 0


class TestQwen3VLVisionRoPE:
    """视觉塔融合旋转的选择、并行顺序和梯度。"""

    @pytest.mark.parametrize(
        "device, enabled, hf",
        [("cpu", "1", ""), ("cuda", None, ""), ("cuda", "0", ""), ("cuda", "1", "true"), ("cuda", "1", "1")],
    )
    def test_vision_rope_selection(
        self, monkeypatch: pytest.MonkeyPatch, device: str, enabled: str | None, hf: str
    ) -> None:
        # 非 CUDA、未开启融合或 HF 模式下，原始全宽位置表不依赖 FlashAttention。
        monkeypatch.setattr(vision_ops, "DEVICE", device)
        if enabled is None:
            monkeypatch.delenv("XTUNER_USE_FUSED_VISION_ROPE", raising=False)
        else:
            monkeypatch.setenv("XTUNER_USE_FUSED_VISION_ROPE", enabled)
        monkeypatch.setenv("XTUNER_HF_IMPL", hf)
        monkeypatch.setitem(sys.modules, "flash_attn.layers.rotary", None)
        monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
        monkeypatch.delenv("VL_XTUNER_ACTIVATION_OFFLOAD", raising=False)
        model = _tiny_vision_cfg().build()
        monkeypatch.setattr(vision_ops, "DEVICE", "cpu")
        inputs = torch.randn(4, IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE**2)
        out, _ = model(inputs, torch.tensor([[1, 2, 2]]))
        assert out.shape == (4, HIDDEN)

    def test_local_qkv_rotated_before_sequence_parallel_exchange(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 交换前仅旋转 Q 和 K，保持 V 不变。
        monkeypatch.setattr(vision_ops, "DEVICE", "cuda")
        monkeypatch.setenv("XTUNER_USE_FUSED_VISION_ROPE", "1")
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        attention = vision_ops.Qwen3VLVisionAttention(_tiny_vision_cfg())
        inputs = torch.randn(4, HIDDEN)
        angles = torch.randn(4, attention.head_dim // 2)
        sent = []

        def rotate(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, interleaved: bool) -> torch.Tensor:
            assert not sent and not interleaved
            assert qkv.shape == (1, 4, 3, 4, 16)
            assert torch.equal(cos, angles.cos()) and torch.equal(sin, angles.sin())
            qkv[:, :, 0] = 1
            qkv[:, :, 1] = 2
            return qkv

        def exchange(x: torch.Tensor, **kwargs: object) -> torch.Tensor:
            sent.append(x)
            return x

        monkeypatch.setitem(sys.modules, "flash_attn.layers.rotary", SimpleNamespace(apply_rotary_emb_qkv_=rotate))
        monkeypatch.setattr("xtuner.v1.ops.comm.all_to_all._all_to_all_single_autograd", exchange)
        mesh = SimpleNamespace(size=lambda: 2, get_group=lambda: None)
        attention(inputs, torch.tensor([0, 8], dtype=torch.int32), 8, (angles.cos(), angles.sin()), mesh)
        assert (sent[0] == 1).all() and (sent[1] == 2).all()
        expected_v = attention.qkv(inputs).reshape(4, 3, 4, 16)[:, 2]
        torch.testing.assert_close(sent[2], expected_v.transpose(0, 1).unsqueeze(1))

    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_fused_vision_rope_forward_backward(
        self, monkeypatch: pytest.MonkeyPatch, device: str, dtype: torch.dtype
    ) -> None:
        # 同一组权重与图片网格下，融合路径应保持输出和梯度一致。
        from xtuner.v1.model.compose.qwen3_5.qwen3_5_config import Qwen3_5_VisionConfig

        if device == "cuda":
            if not torch.cuda.is_available() or (dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported()):
                pytest.skip("requires CUDA with the requested dtype")
            rotary = pytest.importorskip("flash_attn.layers.rotary").apply_rotary_emb_qkv_
        else:
            monkeypatch.setattr(torch.cuda, "Stream", lambda: None)

            def rotary(qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, interleaved: bool) -> torch.Tensor:
                # CPU 上用半宽表直接模拟非交错旋转，不调用待对比的参考实现。
                left, right = qkv[:, :, :2].float().chunk(2, dim=-1)
                cos, sin = cos[:, None, None, :], sin[:, None, None, :]
                qk = torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1)
                return torch.cat((qk.to(qkv.dtype), qkv[:, :, 2:]), dim=2)

        torch.manual_seed(0)
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        monkeypatch.delenv("VL_XTUNER_ACTIVATION_OFFLOAD", raising=False)
        monkeypatch.delenv("XTUNER_USE_FUSED_VISION_ROPE", raising=False)
        cfg = _tiny_vision_cfg(Qwen3_5_VisionConfig)
        cfg.hidden_size, cfg.num_attention_heads = 144, 2
        monkeypatch.setattr(vision_ops, "DEVICE", device)
        eager = cfg.build().to(device, dtype)
        monkeypatch.setattr(vision_ops, "DEVICE", "cuda")
        monkeypatch.setenv("XTUNER_USE_FUSED_VISION_ROPE", "1")
        fused = cfg.build().to(device, dtype)
        monkeypatch.setattr(vision_ops, "DEVICE", device)
        fused.load_state_dict(eager.state_dict())
        tables = []

        def checked_rotary(
            qkv: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, *, interleaved: bool
        ) -> torch.Tensor:
            assert not interleaved and qkv.shape == (1, 48, 3, 2, 72) and qkv.is_contiguous()
            for table in (cos, sin):
                assert table.shape == (48, 36) and table.dtype == torch.float32 and table.is_contiguous()
            tables.append((cos, sin))
            return rotary(qkv, cos, sin, interleaved=interleaved)

        monkeypatch.setitem(
            sys.modules, "flash_attn.layers.rotary", SimpleNamespace(apply_rotary_emb_qkv_=checked_rotary)
        )
        grid = torch.tensor([[1, 4, 4], [2, 4, 4]], device=device)
        x = torch.randn(
            48, IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE**2, device=device, dtype=dtype, requires_grad=True
        )
        other = x.detach().clone().requires_grad_()
        expected, _ = eager(x, grid)
        assert not tables
        actual, _ = fused(other, grid)
        assert len(tables) == cfg.depth
        assert all(cos is tables[0][0] and sin is tables[0][1] for cos, sin in tables)
        upstream = torch.randn_like(expected)
        expected.backward(upstream)
        actual.backward(upstream.clone())
        tol = 2e-2 if dtype == torch.bfloat16 else 1e-4
        torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
        assert x.grad is not None
        torch.testing.assert_close(other.grad, x.grad, atol=tol, rtol=tol)
        for ref, result in zip(eager.parameters(), fused.parameters(), strict=True):
            assert ref.grad is not None
            torch.testing.assert_close(result.grad, ref.grad, atol=tol, rtol=tol)
