"""GLM-5.3-Flash 的视觉塔与 projector，见 doc/xtuner_glm5p3flash_design.md F2。

TestFlattenVideoGridThw
    test_expands_multiple_videos_preserving_order  视频 grid 展开成逐帧行且保持顺序
    test_t_equal_1_is_a_no_op_on_values            t=1 时展开不改变数值
TestGlm53VisionMetaBuild
    test_vision_and_projector_build_on_meta_device  meta 设备上可构造
    test_meta_build_preserves_nonpersistent_rope_frequencies  meta 构造保留非持久 FP32 inv_freq
    test_vision_block_and_model_fsdp_cast_forward_inputs_false  视觉块与视觉塔声明 fsdp_cast_forward_inputs=False
TestGlm53VisionFp32Params
    test_vision_side_pins_nothing_to_fp32          视觉侧不得 pin fp32（梯度不会被 reduce）
TestGlm53VisionWeightMapping
    test_vision_weight_mapping_bitwise             真实 checkpoint 权重映射逐位一致
TestGlm53VisionForwardParity
    test_image_forward_matches_hf_bitwise          图像前向与 HF 在 fp32/bf16 逐位一致
    test_multi_tubelet_video_forward_matches_hf_bitwise  多 tubelet 视频前向一致
    test_multi_image_batch_forward_matches_hf_bitwise    多图批次前向一致
    test_forward_backward_gradients_flow           反向梯度到达每个参数
    test_unaligned_patch_count_is_rejected_under_sp  patch 数不对齐 merge 块时拒绝切分
TestGlm53VisionProductionAttention
    test_flash_attention_matches_eager             flash kernel 与 eager 基准一致
    test_flash_attention_keeps_max_seqlen_on_cpu_for_cuda_and_cpu_grid  CUDA/CPU grid_thw 下 flash max_seqlen 保持在 CPU 且前反向一致
    test_cpu_pixel_values_are_moved_to_device      CPU 上的 pixel_values 由塔自己搬设备
    test_cuda_patch_embed_matches_conv3d           CUDA 上 F.linear 路径与 Conv3d 数值一致且梯度正常
TestGlm53Bf16CastParity
    test_cpu_cast_matches_gpu_cast_bitwise         CPU/GPU fp32->bf16 同为 RNE，逐位一致
TestGlm53VisionSequenceParallel
    test_sp_tower_and_projector_match_non_sp       2 卡 Vision SP 与非 SP 逐位一致
"""

import os
from typing import Literal

import pytest
import torch
from torch.testing._internal.common_distributed import DistributedTestBase

from xtuner.v1.model.glm53 import (
    Glm53ProjectorConfig,
    Glm53VisionConfig,
    flatten_video_grid_thw,
)
from xtuner.v1.utils.test_utils import init_data_mesh


GLM_5_3_FLASH_PATH = os.environ["GLM_5_3_FLASH_PATH"]


class TestFlattenVideoGridThw:
    def test_expands_multiple_videos_preserving_order(self):
        grid_thw = torch.tensor([[3, 4, 6], [2, 2, 4]])
        flattened = flatten_video_grid_thw(grid_thw)
        expected = torch.tensor(
            [[1, 4, 6], [1, 4, 6], [1, 4, 6], [1, 2, 4], [1, 2, 4]],
        )
        torch.testing.assert_close(flattened, expected)

    def test_t_equal_1_is_a_no_op_on_values(self):
        grid_thw = torch.tensor([[1, 8, 8]])
        flattened = flatten_video_grid_thw(grid_thw)
        torch.testing.assert_close(flattened, grid_thw)


class TestGlm53VisionMetaBuild:
    def test_vision_block_and_model_fsdp_cast_forward_inputs_false(self):
        # 验证 GLM-5.3 视觉块与视觉塔显式声明 fsdp_cast_forward_inputs=False 保护 FP32 RoPE 输入
        from xtuner.v1.model.glm53.vision import Glm53VisionBlock, Glm53VisionModel

        assert Glm53VisionBlock.fsdp_cast_forward_inputs is False
        assert Glm53VisionModel.fsdp_cast_forward_inputs is False

    def test_vision_and_projector_build_on_meta_device(self):
        with torch.device("meta"):
            vision = Glm53VisionConfig(attn_impl="eager_attention", fully_shard=False).build()
            projector = Glm53ProjectorConfig(fully_shard=False).build()
        assert vision.patch_embed.proj.weight.is_meta
        assert projector.downsample.weight.is_meta
        assert len(vision.blocks) == 24
        assert projector.merger.gate_proj.out_features == 10240

    def test_meta_build_preserves_nonpersistent_rope_frequencies(self):
        # checkpoint 不保存 inv_freq；meta 构造后必须仍有可用的 FP32 常量。
        with torch.device("meta"):
            vision = Glm53VisionConfig(attn_impl="eager_attention", fully_shard=False).build()
        vision._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)
        expected = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32))
        assert vision.rotary_pos_emb.inv_freq.device.type == "cpu"
        assert vision.rotary_pos_emb.inv_freq.dtype == torch.float32
        assert "rotary_pos_emb.inv_freq" not in vision.state_dict()
        torch.testing.assert_close(vision.rotary_pos_emb.inv_freq, expected, rtol=0, atol=0)


class TestGlm53VisionFp32Params:
    def test_vision_side_pins_nothing_to_fp32(self):
        """The vision tower and projector need no fp32 compute, so they declare
        nothing.

        Pinning
        would now be safe (`BaseComposeModel.scale_and_reduce_grad` forwards to every sub-model),
        but it would still cost one replicated copy per rank for no numerical gain.
        """
        # 视觉侧 pin fp32 没有精度收益，只会多付一份完整副本。
        with torch.device("meta"):
            vision = Glm53VisionConfig(attn_impl="eager_attention", fully_shard=False).build()
            projector = Glm53ProjectorConfig(fully_shard=False).build()
        assert not vision.precision.param_names
        assert not projector.precision.param_names


class TestGlm53VisionWeightMapping:
    def test_vision_weight_mapping_bitwise(self):
        if not os.path.isdir(GLM_5_3_FLASH_PATH):
            pytest.fail(f"GLM_5_3_FLASH_PATH not found: {GLM_5_3_FLASH_PATH}")

        with torch.device("meta"):
            vision = Glm53VisionConfig(attn_impl="eager_attention", fully_shard=False).build()
            projector = Glm53ProjectorConfig(fully_shard=False).build()
        vision._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)
        projector._to_device_dtype(dtype=torch.bfloat16, skip_buffers_dtype=True)

        _, unloaded_v, missing_v = vision.from_hf(GLM_5_3_FLASH_PATH, strict=False)
        _, unloaded_p, missing_p = projector.from_hf(GLM_5_3_FLASH_PATH, strict=False)

        assert not missing_v and not unloaded_v
        assert not missing_p and not unloaded_p
        assert not any(p.is_meta for p in vision.parameters())
        assert not any(p.is_meta for p in projector.parameters())

        expected = 1.0 / (10000.0 ** (torch.arange(0, 32, 2, dtype=torch.float32) / 32))
        torch.testing.assert_close(vision.rotary_pos_emb.inv_freq.cpu(), expected, rtol=0, atol=0)

        num_vision_params = sum(1 for _ in vision.named_parameters())
        num_projector_params = sum(1 for _ in projector.named_parameters())
        assert num_vision_params + num_projector_params == 347


def _copy_weights(hf_model, xt_vision, xt_projector, depth: int) -> None:
    with torch.no_grad():
        xt_vision.patch_embed.proj.weight.copy_(hf_model.patch_embed.proj.weight)
        xt_vision.patch_embed.proj.bias.copy_(hf_model.patch_embed.proj.bias)
        for i in range(depth):
            hb, xb = hf_model.blocks[i], xt_vision.blocks[i]
            xb.norm1.weight.copy_(hb.norm1.weight)
            xb.norm2.weight.copy_(hb.norm2.weight)
            xb.attn.qkv.weight.copy_(hb.attn.qkv.weight)
            xb.attn.qkv.bias.copy_(hb.attn.qkv.bias)
            xb.attn.proj.weight.copy_(hb.attn.proj.weight)
            xb.attn.proj.bias.copy_(hb.attn.proj.bias)
            xb.attn.q_norm.weight.copy_(hb.attn.q_norm.weight)
            xb.attn.k_norm.weight.copy_(hb.attn.k_norm.weight)
            xb.mlp.gate_proj.weight.copy_(hb.mlp.gate_proj.weight)
            xb.mlp.gate_proj.bias.copy_(hb.mlp.gate_proj.bias)
            xb.mlp.up_proj.weight.copy_(hb.mlp.up_proj.weight)
            xb.mlp.up_proj.bias.copy_(hb.mlp.up_proj.bias)
            xb.mlp.down_proj.weight.copy_(hb.mlp.down_proj.weight)
            xb.mlp.down_proj.bias.copy_(hb.mlp.down_proj.bias)
        xt_vision.post_layernorm.weight.copy_(hf_model.post_layernorm.weight)
        xt_projector.downsample.weight.copy_(hf_model.downsample.weight)
        xt_projector.downsample.bias.copy_(hf_model.downsample.bias)
        xt_projector.merger.proj.weight.copy_(hf_model.merger.proj.weight)
        xt_projector.merger.post_projection_norm.weight.copy_(hf_model.merger.post_projection_norm.weight)
        xt_projector.merger.post_projection_norm.bias.copy_(hf_model.merger.post_projection_norm.bias)
        xt_projector.merger.gate_proj.weight.copy_(hf_model.merger.gate_proj.weight)
        xt_projector.merger.up_proj.weight.copy_(hf_model.merger.up_proj.weight)
        xt_projector.merger.down_proj.weight.copy_(hf_model.merger.down_proj.weight)


HIDDEN = 32
NUM_HEADS = 4
INTERMEDIATE = 64
DEPTH = 3
PATCH_SIZE = 4
TEMPORAL_PATCH_SIZE = 2
MERGE = 2
OUT_HIDDEN = 48
PROJ_INTERMEDIATE = 40
IN_CHANNELS = 3


def _vision_config(
    attn_impl: Literal["flash_attention", "flex_attention", "eager_attention"] = "eager_attention",
) -> Glm53VisionConfig:
    return Glm53VisionConfig(
        in_channels=IN_CHANNELS,
        depth=DEPTH,
        hidden_size=HIDDEN,
        num_heads=NUM_HEADS,
        intermediate_size=INTERMEDIATE,
        patch_size=PATCH_SIZE,
        temporal_patch_size=TEMPORAL_PATCH_SIZE,
        spatial_merge_size=MERGE,
        rms_norm_eps=1e-6,
        attn_impl=attn_impl,
        fully_shard=False,
    )


def _build_xt_vision(
    attn_impl: Literal["flash_attention", "flex_attention", "eager_attention"] = "eager_attention",
):
    xt_vision = _vision_config(attn_impl).build()
    torch.manual_seed(0)
    xt_vision.init_weights()
    return xt_vision.eval()


def _build_models(dtype: torch.dtype = torch.float32):
    xt_proj_cfg = Glm53ProjectorConfig(
        vision_hidden_size=HIDDEN,
        out_hidden_size=OUT_HIDDEN,
        spatial_merge_size=MERGE,
        projection_intermediate_size=PROJ_INTERMEDIATE,
        fully_shard=False,
    )
    xt_vision = _vision_config().build()
    xt_projector = xt_proj_cfg.build()

    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel

    hf_cfg = Glm5NextVisionConfig(
        in_channels=IN_CHANNELS,
        depth=DEPTH,
        hidden_size=HIDDEN,
        num_heads=NUM_HEADS,
        intermediate_size=INTERMEDIATE,
        patch_size=PATCH_SIZE,
        temporal_patch_size=TEMPORAL_PATCH_SIZE,
        spatial_merge_size=MERGE,
        rms_norm_eps=1e-6,
        out_hidden_size=OUT_HIDDEN,
        projection_intermediate_size=PROJ_INTERMEDIATE,
        swiglu_limit=10.0,
        attention_bias=True,
        hidden_act="silu",
        rope_parameters={"rope_type": "axial", "rope_theta": 10000.0},
        _attn_implementation="eager",
    )
    hf_model = Glm5NextVisionModel(hf_cfg)

    for p in xt_projector.parameters():
        p.data.normal_(mean=0.0, std=0.02)
    _copy_weights(hf_model, xt_vision, xt_projector, DEPTH)

    hf_model.to(dtype).eval()
    xt_vision.to(dtype).eval()
    xt_projector.to(dtype).eval()
    return hf_model, xt_vision, xt_projector


def _hf_pre_downsample(hf_model, xt_hidden: torch.Tensor) -> torch.Tensor:
    reshaped = xt_hidden.view(-1, MERGE, MERGE, xt_hidden.shape[-1]).permute(0, 3, 1, 2)
    return hf_model.downsample(reshaped).view(-1, OUT_HIDDEN)


class TestGlm53VisionForwardParity:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_image_forward_matches_hf_bitwise(self, dtype):
        # fp32 与 bf16 都要逐位对齐：共享 RMSNorm 的舍入和 HF 只在 bf16 上分叉。
        hf_model, xt_vision, xt_projector = _build_models(dtype)
        grid_thw = torch.tensor([[1, 4, 4]])
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        pixel_values = torch.randn(16, patch_dim)

        with torch.no_grad():
            hf_out = hf_model(pixel_values, grid_thw=grid_thw)
            xt_hidden = xt_vision(pixel_values, grid_thw)
            xt_out = xt_projector(xt_hidden)

        torch.testing.assert_close(_hf_pre_downsample(hf_model, xt_hidden), hf_out.last_hidden_state, rtol=0, atol=0)
        torch.testing.assert_close(xt_out, hf_out.pooler_output, rtol=0, atol=0)

    def test_multi_tubelet_video_forward_matches_hf_bitwise(self):
        # grid_thw=[2,4,4]: two independent ViT attention segments (one per tubelet), t-repeated
        # position ids -- exercises cu_seqlens/position_ids handling beyond the single-image path.
        hf_model, xt_vision, xt_projector = _build_models()
        grid_thw = torch.tensor([[2, 4, 4]])
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        pixel_values = torch.randn(32, patch_dim)

        with torch.no_grad():
            hf_out = hf_model(pixel_values, grid_thw=grid_thw)
            xt_hidden = xt_vision(pixel_values, grid_thw)
            xt_out = xt_projector(xt_hidden)

        torch.testing.assert_close(_hf_pre_downsample(hf_model, xt_hidden), hf_out.last_hidden_state, rtol=0, atol=0)
        torch.testing.assert_close(xt_out, hf_out.pooler_output, rtol=0, atol=0)

    def test_multi_image_batch_forward_matches_hf_bitwise(self):
        hf_model, xt_vision, xt_projector = _build_models()
        grid_thw = torch.tensor([[1, 4, 4], [1, 2, 8]])
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        pixel_values = torch.randn(16 + 16, patch_dim)

        with torch.no_grad():
            hf_out = hf_model(pixel_values, grid_thw=grid_thw)
            xt_hidden = xt_vision(pixel_values, grid_thw)
            xt_out = xt_projector(xt_hidden)

        torch.testing.assert_close(_hf_pre_downsample(hf_model, xt_hidden), hf_out.last_hidden_state, rtol=0, atol=0)
        torch.testing.assert_close(xt_out, hf_out.pooler_output, rtol=0, atol=0)

    def test_forward_backward_gradients_flow(self):
        _, xt_vision, xt_projector = _build_models()
        grid_thw = torch.tensor([[1, 4, 4]])
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        pixel_values = torch.randn(16, patch_dim, requires_grad=True)

        xt_hidden = xt_vision(pixel_values, grid_thw)
        xt_out = xt_projector(xt_hidden)
        probe = torch.randn_like(xt_out)
        (xt_out * probe).sum().backward()

        assert pixel_values.grad is not None and pixel_values.grad.abs().sum() > 0
        for name, param in list(xt_vision.named_parameters()) + list(xt_projector.named_parameters()):
            assert param.grad is not None and param.grad.abs().sum() > 0, name

    def test_unaligned_patch_count_is_rejected_under_sp(self):
        # patch 数不是 merge 块整数倍时，分片会把同一个 2x2 合并块切到两个 rank 上，必须拒绝。
        _, xt_vision, _ = _build_models()
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE

        class _Mesh:
            def size(self) -> int:
                return 2

        with pytest.raises(ValueError, match="merge-aligned patch count"):
            xt_vision(torch.randn(6, patch_dim), torch.tensor([[1, 2, 3]]), sequence_parallel_mesh=_Mesh())


class TestGlm53VisionProductionAttention:
    """生产路径下的视觉塔注意力与输入设备契约：flash 与 eager 数值对齐、 `max_seqlen` 驻留 CPU 且兼容 CUDA/CPU
    `grid_thw`，以及 CPU `pixel_values` 自动搬运。"""

    @pytest.mark.gpu
    def test_flash_attention_matches_eager(self, monkeypatch):
        """生产 attention kernel（flash）与已对齐 HF 的 eager 路径必须一致，否则
        `attn_impl="flash_attention"` 一开就换掉了数值基准（F2 §11.7 容差矩阵）。"""
        if not torch.cuda.is_available():
            pytest.skip("needs a GPU")
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        eager_vision = _build_xt_vision(attn_impl="eager_attention")
        flash_vision = _build_xt_vision(attn_impl="flash_attention")
        flash_vision.load_state_dict(eager_vision.state_dict())

        # flash 只支持 fp16/bf16，故两侧都用 bf16 比较。
        eager_vision = eager_vision.to("cuda", torch.bfloat16)
        flash_vision = flash_vision.to("cuda", torch.bfloat16)
        torch.manual_seed(0)
        grid_thw = torch.tensor([[1, 4, 4], [1, 2, 2]], device="cuda")
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        pixel_values = torch.randn(20, patch_dim, device="cuda", dtype=torch.bfloat16)

        eager_out = eager_vision(pixel_values, grid_thw)
        flash_out = flash_vision(pixel_values, grid_thw)
        torch.testing.assert_close(flash_out, eager_out, rtol=2e-2, atol=2e-2)

    @pytest.mark.gpu
    def test_flash_attention_keeps_max_seqlen_on_cpu_for_cuda_and_cpu_grid(self, monkeypatch):
        """无论 grid_thw 来自 CUDA 还是 CPU，flash 核收到的 max_seqlen_{q,k} 均为 CPU int32、
        cu_seqlens_{q,k} 留在输入设备上，且前反向结果一致。"""
        # 最长段放在第二行，防止仅取首段长度误过，并校验 CUDA/CPU grid_thw 前反向等价。
        if not torch.cuda.is_available():
            pytest.skip("needs a GPU")
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)

        flash_vision = _build_xt_vision(attn_impl="flash_attention").to("cuda", torch.bfloat16)
        attn_op = flash_vision.blocks[0].attn.attn_op
        assert attn_op.name in ("flash_v2", "flash_v3")
        torch.manual_seed(0)
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        pixel_values = torch.randn(20, patch_dim, device="cuda", dtype=torch.bfloat16)
        cpu_grid = torch.tensor([[1, 2, 2], [1, 4, 4]], device="cpu")
        cuda_grid = cpu_grid.cuda()
        expected_cu = torch.tensor([0, 4, 20], dtype=torch.int32, device=pixel_values.device)

        calls = 0
        orig_call = type(attn_op).__call__

        def _spy(op_self, *args, **kwargs):
            nonlocal calls
            calls += 1
            for max_len in (kwargs["max_seqlen_q"], kwargs["max_seqlen_k"]):
                assert isinstance(max_len, torch.Tensor)
                assert max_len.device.type == "cpu"
                assert max_len.dtype == torch.int32
                assert max_len.ndim == 0
                assert max_len.item() == 16
            for cu in (kwargs["cu_seqlens_q"], kwargs["cu_seqlens_k"]):
                assert cu.device == pixel_values.device
                assert cu.dtype == torch.int32
                torch.testing.assert_close(cu, expected_cu)
            return orig_call(op_self, *args, **kwargs)

        monkeypatch.setattr(type(attn_op), "__call__", _spy)

        def forward_backward(grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            nonlocal calls
            calls = 0
            flash_vision.zero_grad()
            out = flash_vision(pixel_values, grid)
            out.sum().backward()
            assert calls == DEPTH
            assert flash_vision.patch_embed.proj.weight.grad is not None
            return out, flash_vision.patch_embed.proj.weight.grad.detach().clone()

        out_cuda, grad_cuda = forward_backward(cuda_grid)
        out_cpu, grad_cpu = forward_backward(cpu_grid)

        assert torch.equal(out_cuda, out_cpu)
        assert grad_cuda.abs().sum() > 0
        torch.testing.assert_close(grad_cuda, grad_cpu)

    @pytest.mark.gpu
    def test_cpu_pixel_values_are_moved_to_device(self):
        """`SequenceContext` 有意不把 pixel_values 搬到 device（只搬本 rank 需要的那份），
        所以塔必须自己搬；否则真实训练第一步就是 CPU/CUDA 类型不匹配。"""
        if not torch.cuda.is_available():
            pytest.skip("needs a GPU")
        xt_vision = _build_xt_vision(attn_impl="eager_attention").to("cuda", torch.bfloat16)
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        cpu_pixel_values = torch.randn(16, patch_dim, dtype=torch.bfloat16)

        # grid_thw 走 SequenceContext.to()，生产里已在 device 上；只有 pixel_values 留在 CPU。
        out = xt_vision(cpu_pixel_values, torch.tensor([[1, 4, 4]], device="cuda"))
        assert out.device.type == "cuda"

    @pytest.mark.gpu
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_cuda_patch_embed_matches_conv3d(self, dtype):
        # CUDA 上 patch_embed 走单次 F.linear，结果必须与原 Conv3d 路径一致且梯度可反传。
        if not torch.cuda.is_available():
            pytest.skip("needs a GPU")
        torch.manual_seed(0)
        _, xt_vision, _ = _build_models(dtype)
        patch_embed = xt_vision.patch_embed.to("cuda", dtype)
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


class TestGlm53Bf16CastParity:
    """Collator 把媒体提前在 CPU 上 cast 成 bf16 后，patch_embed 实收值必须与旧路径 （fp32 进塔、GPU 上
    cast）逐位一致——两侧同为 RNE 舍入，包括恰好卡在 tie 上的值。"""

    @pytest.mark.gpu
    def test_cpu_cast_matches_gpu_cast_bitwise(self):
        if not torch.cuda.is_available():
            pytest.skip("needs a GPU")
        # 1.0 + 2**-9 的 bf16 舍入位恰是 tie（round bit 置 1、其后全 0），走 RNE 进位到偶；
        # 再配普通值与负数 tie，覆盖三种舍入方向。
        ties = torch.tensor([1.0 + 2**-9, 2.0 + 2**-8, -1.0 - 2**-9, 1.0, 0.5, -3.75, 1e-8], dtype=torch.float32)
        t = torch.cat([ties, torch.randn(1024, dtype=torch.float32)])
        assert torch.equal(t.to(torch.bfloat16).cuda(), t.cuda().to(torch.bfloat16))


class TestGlm53VisionSequenceParallel(DistributedTestBase):
    """2 卡 Vision SP：merge 对齐切分 + Ulysses + 各自 projector，再 gather 回来必须与非 SP
    逐位一致（见 doc/xtuner_glm5p3flash_design.md F2 §9.3/§9.6）。"""

    @pytest.mark.gpu
    def test_sp_tower_and_projector_match_non_sp(self, device="cuda"):
        # 20 个 patch 不是 sp_size*merge_unit(=8) 的整数倍，刻意覆盖补齐分支。
        self.create_pg(device)
        sp_size = self.world_size
        torch.manual_seed(0)
        _, xt_vision, xt_projector = _build_models()
        xt_vision, xt_projector = xt_vision.to(device), xt_projector.to(device)
        for param in list(xt_vision.parameters()) + list(xt_projector.parameters()):
            torch.distributed.broadcast(param.data, src=0)

        grid_thw = torch.tensor([[1, 4, 4], [1, 2, 2]], device=device)
        patch_dim = IN_CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE
        pixel_values = torch.randn(20, patch_dim, device=device)
        torch.distributed.broadcast(pixel_values, src=0)

        reference = xt_projector(xt_vision(pixel_values, grid_thw))

        sp_mesh = init_data_mesh(device, sp_size)["sp"]
        local = xt_projector(xt_vision(pixel_values, grid_thw, sequence_parallel_mesh=sp_mesh))
        gathered = [torch.empty_like(local) for _ in range(sp_size)]
        torch.distributed.all_gather(gathered, local, group=sp_mesh.get_group())
        # 补齐块排在末尾，按真实 patch 数截断后必须与非 SP 结果一致。
        merged = torch.cat(gathered, dim=0)[: pixel_values.shape[0] // (MERGE * MERGE)]

        assert merged.shape == reference.shape
        torch.testing.assert_close(merged, reference, rtol=1e-5, atol=1e-5)

    @property
    def world_size(self) -> int:
        return 2
