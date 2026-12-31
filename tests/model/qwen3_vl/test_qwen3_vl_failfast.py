"""Qwen3-VL 前向占位符计数不匹配 fail-fast 行为测试。

- TestQwen3VLFailFast
  - test_matching_image_and_video_placeholders_forward_cleanly
  - test_placeholder_mismatch_raises_value_error_instead_of_swallowing
  - test_placeholder_mismatch_in_list_microbatch_raises_value_error
  - test_sp1_single_feature_mismatch_and_zero_item_sync_hot_path
  - test_sp_gt1_zero_sync_splice_and_deepstack_matches_sp1
  - test_only_llm_forward_runtime_freeze_and_config_reuse
"""

from __future__ import annotations

from typing import cast
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.data_proto import DeepStackExtra, SequenceContext
from xtuner.v1.model.qwen3_vl.config import (
    Qwen3VLBaseConfig,
    Qwen3VLProjectorConfig,
    Qwen3VLVisionConfig,
)
from xtuner.v1.model.qwen3_vl.text_dense import Qwen3VLDeepStackHooks, Qwen3VLTextDenseConfig
from xtuner.v1.module.attention import MHAConfig
from xtuner.v1.module.decoder_layer import LayerForwardOutput
from xtuner.v1.module.rms_norm import RMSNormConfig
from xtuner.v1.module.rope import RopeParametersConfig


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

    def test_sp1_single_feature_mismatch_and_zero_item_sync_hot_path(self) -> None:
        # 回归 F10.1：SP=1 下 count>=2 正常热路径零 .item() 同步；count==1 占位符数为 0 或 2 时直接抛 ValueError 防广播。
        model = _build_tiny_qwen3_vl()
        for bad_ids in ([10, 11, 12, 13], [10, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, 11]):
            bad_ctx = _make_seq_ctx(bad_ids, raw_patches=4)  # 4 raw patches -> 1 merged visual feature
            with torch.no_grad(), pytest.raises(ValueError, match="do not match"):
                model(seq_ctx=bad_ctx, loss_ctx=None)

        embeds = torch.randn(1, 5, 32, requires_grad=True)
        input_ids = torch.tensor([[10, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, 11, 12]], dtype=torch.long)
        vis = torch.randn(2, 32, requires_grad=True)
        ds = [torch.randn(2, 32, requires_grad=True)]
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("SP=1 hot-path .item() sync")):
            spliced, ds_out, mask = model._splice_visual_embeddings(
                embeds, input_ids, vis, ds, origin_pixel_len=8, sequence_parallel_mesh=None
            )
        assert mask.tolist() == [[False, True, True, False, False]]
        assert len(ds_out) == 1 and ds_out[0] is ds[0]
        torch.testing.assert_close(spliced[mask], vis, rtol=0, atol=0)
        torch.testing.assert_close(spliced[~mask], embeds.detach()[~mask], rtol=0, atol=0)

    def test_sp_gt1_zero_sync_splice_and_deepstack_matches_sp1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 回归 F10.1：SP=2 经 splice_sharded_visual_features 零 .item()/nonzero 同步完成主干与 DeepStack 拼接，
        # 含某 rank 0 视觉占位符边界，前向输出与非零梯度均与 SP=1 逐位一致。
        model = _build_tiny_qwen3_vl()
        torch.manual_seed(7)
        full_embeds = torch.randn(1, 8, 32)
        # rank 0 持有全部 3 个视觉 token，rank 1 持有 0 个视觉 token（覆盖空视觉分片边界）
        full_ids = torch.tensor(
            [[10, IMAGE_TOKEN_ID, VIDEO_TOKEN_ID, IMAGE_TOKEN_ID, 11, 12, 13, 14]], dtype=torch.long
        )
        full_vis = torch.randn(3, 32)
        full_ds = torch.randn(3, 32)
        base_hidden = torch.randn(1, 8, 32)

        hooks = Qwen3VLDeepStackHooks()
        ref_embeds = full_embeds.clone().requires_grad_(True)
        ref_vis = full_vis.clone().requires_grad_(True)
        ref_ds = full_ds.clone().requires_grad_(True)
        ref_spliced, ref_ds_list, ref_mask = model._splice_visual_embeddings(
            ref_embeds, full_ids, ref_vis, [ref_ds], origin_pixel_len=12, sequence_parallel_mesh=None
        )
        ref_hidden_in = base_hidden.clone() + ref_spliced
        ref_out, _ = hooks.on_layer_end(
            0,
            ref_hidden_in,
            LayerForwardOutput(hidden_states=ref_hidden_in, router_results=None),
            DeepStackExtra(visual_embeds=ref_ds_list, visual_pos_masks=ref_mask),
            None,
            None,
        )

        class _FakeSPMesh:
            def __init__(self, rank: int) -> None:
                self._rank = rank

            def size(self) -> int:
                return 2

            def get_local_rank(self) -> int:
                return self._rank

            def get_group(self):
                return self

        id_shards = [full_ids[:, :4], full_ids[:, 4:]]

        def _fake_all_gather(out_list, tensor, group=None):
            for dst, src in zip(out_list, id_shards, strict=True):
                dst.copy_(src)

        sp_vis = full_vis.clone().requires_grad_(True)
        sp_ds = full_ds.clone().requires_grad_(True)
        vis_padded = torch.cat([sp_vis, torch.zeros(1, 32)], dim=0)
        ds_padded = torch.cat([sp_ds, torch.zeros(1, 32)], dim=0)
        vis_shards = [vis_padded[:2], vis_padded[2:]]
        ds_shards = [ds_padded[:2], ds_padded[2:]]

        def _fake_distf_all_gather(tensor, group=None):
            if tensor.data_ptr() in (vis_shards[0].data_ptr(), vis_shards[1].data_ptr()):
                return list(vis_shards)
            return list(ds_shards)

        monkeypatch.setattr("xtuner.v1.model.qwen3_vl.modeling.dist.all_gather", _fake_all_gather)
        monkeypatch.setattr("xtuner.v1.model.core.compose.distF.all_gather", _fake_distf_all_gather)

        e_r0 = full_embeds[:, :4].clone().requires_grad_(True)
        e_r1 = full_embeds[:, 4:].clone().requires_grad_(True)
        with (
            patch.object(torch.Tensor, "item", side_effect=AssertionError("SP>1 hot-path .item() sync")),
            patch.object(torch, "nonzero", side_effect=AssertionError("SP>1 hot-path nonzero() sync")),
        ):
            s0, ds0, m0 = model._splice_visual_embeddings(
                e_r0,
                id_shards[0],
                vis_shards[0],
                [ds_shards[0]],
                origin_pixel_len=12,
                sequence_parallel_mesh=_FakeSPMesh(0),  # type: ignore[arg-type]
            )
            s1, ds1, m1 = model._splice_visual_embeddings(
                e_r1,
                id_shards[1],
                vis_shards[1],
                [ds_shards[1]],
                origin_pixel_len=12,
                sequence_parallel_mesh=_FakeSPMesh(1),  # type: ignore[arg-type]
            )
            out0, _ = hooks.on_layer_end(
                0,
                base_hidden[:, :4] + s0,
                LayerForwardOutput(hidden_states=base_hidden[:, :4] + s0, router_results=None),
                DeepStackExtra(visual_embeds=ds0, visual_pos_masks=m0),
                None,
                None,
            )
            out1, _ = hooks.on_layer_end(
                0,
                base_hidden[:, 4:] + s1,
                LayerForwardOutput(hidden_states=base_hidden[:, 4:] + s1, router_results=None),
                DeepStackExtra(visual_embeds=ds1, visual_pos_masks=m1),
                None,
                None,
            )

        sp_out = torch.cat([out0, out1], dim=1)
        torch.testing.assert_close(sp_out, ref_out, rtol=0, atol=0)

        grad_w = torch.randn_like(ref_out)
        (ref_out * grad_w).sum().backward()
        ((out0 * grad_w[:, :4]).sum() + (out1 * grad_w[:, 4:]).sum()).backward()
        assert ref_embeds.grad is not None and ref_vis.grad is not None and ref_ds.grad is not None
        assert ref_embeds.grad.norm().item() > 0 and ref_vis.grad.norm().item() > 0 and ref_ds.grad.norm().item() > 0
        assert e_r0.grad is not None and e_r1.grad is not None and sp_vis.grad is not None and sp_ds.grad is not None
        torch.testing.assert_close(torch.cat([e_r0.grad, e_r1.grad], dim=1), ref_embeds.grad, rtol=0, atol=0)
        torch.testing.assert_close(sp_vis.grad, ref_vis.grad, rtol=0, atol=0)
        torch.testing.assert_close(sp_ds.grad, ref_ds.grad, rtol=0, atol=0)

    def test_only_llm_forward_runtime_freeze_and_config_reuse(self) -> None:
        # 回归 I6：only_llm_forward 只在运行期实例上冻结视觉塔/投影器，绝不改写 Config.freeze_vision/freeze_projector；
        # 同一 Config 切回 only_llm_forward=False 二次 build() 后视觉与投影参数恢复可训练。
        base_cfg = _build_tiny_qwen3_vl().config
        cfg = Qwen3VLBaseConfig(
            vision_config=base_cfg.vision_config,
            projector_config=base_cfg.projector_config,
            text_config=base_cfg.text_config,
            only_llm_forward=True,
            freeze_vision=False,
            freeze_projector=False,
            compile_cfg=False,
        )
        before = cfg.model_dump()
        with torch.device("meta"):
            llm_only = cfg.build()
        assert cfg.model_dump() == before
        assert cfg.freeze_vision is False and cfg.freeze_projector is False
        assert llm_only.only_llm_forward is True
        llm_vision = llm_only.vision_tower
        llm_proj = llm_only.multi_modal_projector
        assert llm_vision is not None and llm_proj is not None
        assert not any(p.requires_grad for p in llm_vision.parameters())
        assert not any(p.requires_grad for p in llm_proj.parameters())

        cfg.only_llm_forward = False
        before_second = cfg.model_dump()
        with torch.device("meta"):
            multimodal = cfg.build()
        assert cfg.model_dump() == before_second
        mm_vision = multimodal.vision_tower
        mm_proj = multimodal.multi_modal_projector
        assert mm_vision is not None and mm_proj is not None
        assert mm_vision.training and mm_proj.training
        assert all(p.requires_grad for p in mm_vision.parameters())
        assert all(p.requires_grad for p in mm_proj.parameters())
