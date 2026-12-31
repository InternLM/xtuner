"""GLM-5.3-Flash compose model tests, see doc/xtuner_glm5p3flash_design.md F6.

Tiny synthetic config (mirrors test_glm53_text_moe.py / test_glm53_vision.py fixtures). GPU
required: KDA's Triton kernel has no CPU backend.
"""

from unittest.mock import patch

import pytest
import torch
from torch.testing._internal.common_distributed import DistributedTestBase

from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.glm53 import Glm53BaseConfig, Glm53ProjectorConfig, Glm53VisionConfig
from xtuner.v1.model.glm53.nope_dsa_mla import NoPEDSAMLAConfig
from xtuner.v1.model.glm53.text import Glm53TextMoEConfig
from xtuner.v1.module.attention.kda import KDAConfig
from xtuner.v1.module.residual.mhc import MHCConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.utils.test_utils import init_data_mesh


HIDDEN = 32
MERGE = 2
SEQ_LEN = 128


def _build_model(fully_shard=False):
    text_cfg = Glm53TextMoEConfig(
        compile_cfg=False,
        vocab_size=200,
        pad_token_id=0,
        eos_token_id=1,
        hf_eos_token_id=[1],
        num_hidden_layers=3,
        first_k_dense_replace=1,
        hidden_size=HIDDEN,
        intermediate_size=64,
        moe_intermediate_size=48,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        attention=NoPEDSAMLAConfig(
            num_attention_heads=4,
            head_dim=16,
            kv_lora_rank=24,
            q_lora_rank=16,
            qk_rope_head_dim=0,
            qk_nope_head_dim=8,
            v_head_dim=8,
            index_topk=4,
            index_head_dim=8,
            index_n_heads=2,
            index_kpool=2,
            sparse_mla_backend="torch",
            indexer_backend="torch",
            freeze_dsa_indexer=True,
        ),
        linear_attention=KDAConfig(num_heads=2, head_dim=16, gate_lower_bound=-5.0),
        glm53_layer_types=["linear_attention", "deepseek_sparse_attention", "linear_attention"],
        mhc=MHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=4),
        router=NoAuxRouterConfig(
            n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0
        ),
        mtp_config=None,
        dispatcher="all2all",
        ep_size=1,
    )
    vision_cfg = Glm53VisionConfig(
        depth=2,
        hidden_size=HIDDEN,
        num_heads=4,
        intermediate_size=64,
        patch_size=4,
        temporal_patch_size=2,
        spatial_merge_size=MERGE,
        rms_norm_eps=1e-6,
        attn_impl="eager_attention",
        fully_shard=fully_shard,
    )
    proj_cfg = Glm53ProjectorConfig(
        vision_hidden_size=HIDDEN,
        out_hidden_size=HIDDEN,
        spatial_merge_size=MERGE,
        projection_intermediate_size=48,
        fully_shard=fully_shard,
    )
    compose_cfg = Glm53BaseConfig(
        compile_cfg=False, vision_config=vision_cfg, projector_config=proj_cfg, text_config=text_cfg
    )
    model = compose_cfg.build().cuda().to(torch.bfloat16)
    torch.manual_seed(0)
    for p in model.parameters():
        if p.is_floating_point():
            p.data.normal_(mean=0.0, std=0.02)
    return model


def _patch_dim(model) -> int:
    pe = model.vision_tower.patch_embed
    return pe.in_channels * pe.temporal_patch_size * pe.patch_size**2


class TestGlm53ComposeSequenceParallel(DistributedTestBase):
    """2 卡 VL 序列并行：视觉塔按 merge 块分片，特征 gather 回来后每个 rank 只写自己分片里的
    placeholder，logits 必须与非 SP 的对应片段一致。"""

    @pytest.mark.gpu
    def test_image_splice_under_sp_matches_non_sp(self, device="cuda"):
        self.create_pg(device)
        sp_size = self.world_size
        torch.manual_seed(0)
        model = _build_model()
        for param in model.parameters():
            torch.distributed.broadcast(param.data, src=0)

        num_placeholders = 4  # merge_unit = MERGE**2 = 4
        raw_patches = num_placeholders * MERGE * MERGE
        grid_side = int(raw_patches**0.5)
        pixel_values = torch.randn(raw_patches, _patch_dim(model), device=device, dtype=torch.bfloat16)
        torch.distributed.broadcast(pixel_values, src=0)
        image_grid_thw = torch.tensor([[1, grid_side, grid_side]], device=device)

        input_ids = torch.randint(2, 200, (1, SEQ_LEN), device=device)
        torch.distributed.broadcast(input_ids, src=0)
        mm_type = torch.zeros(1, SEQ_LEN, dtype=torch.long, device=device)
        # 两段 placeholder 分别落在 rank0 / rank1 的分片里，强制走跨 rank 的特征切片逻辑。
        mm_type[0, 10:12] = 1
        mm_type[0, SEQ_LEN // 2 + 10 : SEQ_LEN // 2 + 12] = 1

        def _seq_ctx(sp_mesh):
            ctx = SequenceContext.from_input_ids((input_ids,), device=device)
            ctx.mm_token_type_ids = mm_type
            if sp_mesh is not None:
                ctx = ctx.split(sequence_parallel_mesh=sp_mesh)
            # 媒体张量保持全局，直到 splice 完成（与 qwen3_vl 的 VLM CP 约定一致）。
            ctx.pixel_values = pixel_values
            ctx.image_grid_thw = image_grid_thw
            return ctx

        reference = model(seq_ctx=_seq_ctx(None), loss_ctx=None).logits
        sp_mesh = init_data_mesh(device, sp_size)["sp"]
        sp_logits = model(seq_ctx=_seq_ctx(sp_mesh), loss_ctx=None).logits

        rank = sp_mesh.get_local_rank()
        local_len = SEQ_LEN // sp_size
        expected = reference[:, rank * local_len : (rank + 1) * local_len]
        torch.testing.assert_close(sp_logits, expected, rtol=2e-2, atol=2e-2)

    @property
    def world_size(self) -> int:
        return 2


class TestGlm53ComposeFSDPBackward(DistributedTestBase):
    @pytest.mark.gpu
    def test_text_and_mixed_media_ranks_backward(self, device="cuda"):
        # A text-only rank must join the same vision/projector FSDP collectives as a rank
        # whose pack contains both image and video samples, including in backward.
        self.create_pg(device)
        torch.manual_seed(0)
        model = _build_model(fully_shard=True)
        model.fully_shard(FSDPConfig(ep_size=1, vision_recompute_ratio=0.0))
        model.train()

        rank = torch.distributed.get_rank()
        input_ids = torch.randint(2, 200, (1, SEQ_LEN), device=device)
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device=device)
        mm_type = torch.zeros(1, SEQ_LEN, dtype=torch.long, device=device)
        if rank == 1:
            mm_type[0, 10] = 1
            mm_type[0, 60] = 2
            grid = torch.tensor([[1, 2, 2]], device=device)
            seq_ctx.pixel_values = torch.randn(4, _patch_dim(model), device=device, dtype=torch.bfloat16)
            seq_ctx.image_grid_thw = grid
            seq_ctx.pixel_values_videos = torch.randn(4, _patch_dim(model), device=device, dtype=torch.bfloat16)
            seq_ctx.video_grid_thw = grid
        seq_ctx.mm_token_type_ids = mm_type
        data = {"seq_ctx": seq_ctx, "shifted_labels": input_ids.roll(-1, dims=1)}
        loss_ctx = model.build_loss_ctx_batch([data], sp_mesh=None)[0]

        loss = model(seq_ctx=seq_ctx, loss_ctx=loss_ctx)["loss"]
        assert torch.isfinite(loss)
        loss.backward()
        model.scale_and_reduce_grad()
        for param in (
            model.vision_tower.patch_embed.proj.weight,
            model.multi_modal_projector.downsample.weight,
            model.language_model.embed_tokens.weight,
        ):
            assert param.grad is not None
            local_grad = param.grad.to_local() if hasattr(param.grad, "to_local") else param.grad
            assert torch.isfinite(local_grad).all()
            assert local_grad.abs().sum() > 0

    @property
    def world_size(self) -> int:
        return 2


@pytest.mark.gpu
class TestGlm53ComposeForward:
    def test_pure_text_forward(self):
        model = _build_model()
        input_ids = torch.randint(2, 200, (1, SEQ_LEN)).cuda()
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
        seq_ctx.mm_token_type_ids = torch.zeros(1, SEQ_LEN, dtype=torch.long, device="cuda")
        out = model(seq_ctx=seq_ctx, loss_ctx=None)
        assert out.logits.shape == (1, SEQ_LEN, 200)
        assert torch.isfinite(out.logits).all()

    def test_image_splice_matches_placeholder_count(self):
        model = _build_model()
        num_placeholders = 4  # merge_unit = MERGE**2 = 4
        raw_patches = num_placeholders * MERGE * MERGE
        grid_side = int(raw_patches**0.5)
        pixel_values = torch.randn(raw_patches, _patch_dim(model), device="cuda", dtype=torch.bfloat16)
        image_grid_thw = torch.tensor([[1, grid_side, grid_side]], device="cuda")

        input_ids = torch.randint(2, 200, (1, SEQ_LEN)).cuda()
        mm_type = torch.zeros(1, SEQ_LEN, dtype=torch.long, device="cuda")
        mm_type[0, 10 : 10 + num_placeholders] = 1
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
        seq_ctx.mm_token_type_ids = mm_type
        seq_ctx.pixel_values = pixel_values
        seq_ctx.image_grid_thw = image_grid_thw

        out = model(seq_ctx=seq_ctx, loss_ctx=None)
        assert torch.isfinite(out.logits).all()

    def test_video_splice_uses_type_2_and_flattens_grid(self):
        model = _build_model()
        num_placeholders = 4
        raw_patches_per_tubelet = num_placeholders * MERGE * MERGE
        grid_side = int(raw_patches_per_tubelet**0.5)
        grid_t = 2
        pixel_values_videos = torch.randn(
            raw_patches_per_tubelet * grid_t, _patch_dim(model), device="cuda", dtype=torch.bfloat16
        )
        video_grid_thw = torch.tensor([[grid_t, grid_side, grid_side]], device="cuda")

        input_ids = torch.randint(2, 200, (1, SEQ_LEN)).cuda()
        mm_type = torch.zeros(1, SEQ_LEN, dtype=torch.long, device="cuda")
        mm_type[0, 10 : 10 + num_placeholders * grid_t] = 2
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
        seq_ctx.mm_token_type_ids = mm_type
        seq_ctx.pixel_values_videos = pixel_values_videos
        seq_ctx.video_grid_thw = video_grid_thw

        out = model(seq_ctx=seq_ctx, loss_ctx=None)
        assert torch.isfinite(out.logits).all()

    def test_placeholder_mismatch_raises_instead_of_silently_continuing(self):
        # design doc §16.2: unlike Qwen3-VL's compose path, a mismatch must never be caught and
        # skipped -- it must raise so a corrupted sample never silently enters training.
        model = _build_model()
        num_placeholders = 4
        raw_patches = num_placeholders * MERGE * MERGE
        grid_side = int(raw_patches**0.5)
        pixel_values = torch.randn(raw_patches, _patch_dim(model), device="cuda", dtype=torch.bfloat16)
        image_grid_thw = torch.tensor([[1, grid_side, grid_side]], device="cuda")

        input_ids = torch.randint(2, 200, (1, SEQ_LEN)).cuda()
        mm_type = torch.zeros(1, SEQ_LEN, dtype=torch.long, device="cuda")
        mm_type[0, 10 : 10 + num_placeholders - 1] = 1  # one short
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
        seq_ctx.mm_token_type_ids = mm_type
        seq_ctx.pixel_values = pixel_values
        seq_ctx.image_grid_thw = image_grid_thw

        with pytest.raises(ValueError, match="placeholder count"):
            model(seq_ctx=seq_ctx, loss_ctx=None)

    @pytest.mark.parametrize("media", ["text", "image", "image_and_video"])
    def test_every_pack_calls_the_vision_tower_exactly_once(self, media):
        # FSDP 每次视觉塔调用都会在全体 rank 上 all-gather 参数，而 pack 含哪些模态是各 rank
        # 自己的数据。按模态各调一次时，图+视频的 rank 调两次、其余调一次，
        # all-gather 序号错位，下一步卡死直到 NCCL watchdog。不论内容都只调一次。
        model = _build_model()
        calls = []
        handle = model.vision_tower.register_forward_hook(lambda *_: calls.append(1))
        input_ids = torch.randint(2, 200, (1, SEQ_LEN)).cuda()
        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
        mm_type = torch.zeros(1, SEQ_LEN, dtype=torch.long, device="cuda")
        grid = torch.tensor([[1, 2, 2]], device="cuda")
        if media != "text":
            mm_type[0, 10] = 1
            seq_ctx.pixel_values = torch.randn(4, _patch_dim(model), device="cuda", dtype=torch.bfloat16)
            seq_ctx.image_grid_thw = grid
        if media == "image_and_video":
            mm_type[0, 60] = 2
            seq_ctx.pixel_values_videos = torch.randn(4, _patch_dim(model), device="cuda", dtype=torch.bfloat16)
            seq_ctx.video_grid_thw = grid
        seq_ctx.mm_token_type_ids = mm_type
        try:
            model(seq_ctx=seq_ctx, loss_ctx=None)
        finally:
            handle.remove()
        assert len(calls) == 1

    def test_pack_with_an_image_sample_and_a_video_sample(self):
        # 单个样本不能混图视频（由 TokenizeFn 拦截），但一个 pack 里放一个图像样本和一个视频样本
        # 是常态。之前 compose 模型在 pack 级别拒绝，数据修好、视频真正参与训练后第 2 步就崩。
        # 这里要求两种模态各自落到自己的 placeholder 上：与"逐模态手工 splice 后喂语言模型"逐位一致。
        model = _build_model()
        input_ids = torch.randint(2, 200, (1, SEQ_LEN)).cuda()
        mm_type = torch.zeros(1, SEQ_LEN, dtype=torch.long, device="cuda")
        mm_type[0, 10] = 1  # 一个图像 token：[1, 2, 2] 的 4 个 patch 合并成 1 个
        mm_type[0, 60] = 2  # 一个视频 token
        pixel_values = torch.randn(4, _patch_dim(model), device="cuda", dtype=torch.bfloat16)
        pixel_values_videos = torch.randn(4, _patch_dim(model), device="cuda", dtype=torch.bfloat16)
        grid = torch.tensor([[1, 2, 2]], device="cuda")

        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
        seq_ctx.mm_token_type_ids = mm_type
        seq_ctx.pixel_values, seq_ctx.image_grid_thw = pixel_values, grid
        seq_ctx.pixel_values_videos, seq_ctx.video_grid_thw = pixel_values_videos, grid
        logits = model(seq_ctx=seq_ctx, loss_ctx=None).logits

        embeds = model.language_model.embed_tokens(input_ids)
        embeds[mm_type == 1] = model.get_visual_features(pixel_values, grid).to(embeds.dtype)
        embeds[mm_type == 2] = model.get_visual_features(pixel_values_videos, grid).to(embeds.dtype)
        ref_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda").copy(
            input_ids=None, inputs_embeds=embeds
        )
        reference = model.language_model(ref_ctx, None).logits

        torch.testing.assert_close(logits, reference, rtol=0, atol=0)

    def test_prepare_llm_inputs_and_splice_zero_hot_path_item_sync(self):
        # 网格经 .to("cuda") 保留在 CPU，图+视频 _prepare_llm_inputs 与 _splice 热路径零 .item() 同步且零 CUDA .tolist()/.cpu() 同步
        model = _build_model()
        input_ids = torch.randint(2, 200, (1, SEQ_LEN))
        mm_type = torch.zeros(1, SEQ_LEN, dtype=torch.long)
        mm_type[0, 10:14] = 1
        mm_type[0, 60:62] = 2
        img_grid = torch.tensor([[1, 4, 4]], dtype=torch.long)
        vid_grid = torch.tensor([[2, 2, 2]], dtype=torch.long)

        seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cpu")
        seq_ctx.mm_token_type_ids = mm_type
        seq_ctx.pixel_values = torch.randn(16, _patch_dim(model), dtype=torch.bfloat16)
        seq_ctx.image_grid_thw = img_grid
        seq_ctx.pixel_values_videos = torch.randn(8, _patch_dim(model), dtype=torch.bfloat16)
        seq_ctx.video_grid_thw = vid_grid

        seq_ctx.to("cuda")
        assert seq_ctx.image_grid_thw is img_grid and seq_ctx.image_grid_thw.device.type == "cpu"
        assert seq_ctx.video_grid_thw is vid_grid and seq_ctx.video_grid_thw.device.type == "cpu"

        real_tolist = torch.Tensor.tolist
        real_cpu = torch.Tensor.cpu

        def _guard_cuda(op_name: str, orig):
            def _wrapped(self: torch.Tensor, *args, **kwargs):
                if self.device.type != "cpu":
                    raise AssertionError(f"unexpected {op_name} on non-CPU tensor ({self.device})")
                return orig(self, *args, **kwargs)

            return _wrapped

        with (
            patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected .item() sync")),
            patch.object(torch.Tensor, "tolist", _guard_cuda("Tensor.tolist", real_tolist)),
            patch.object(torch.Tensor, "cpu", _guard_cuda("Tensor.cpu", real_cpu)),
        ):
            embeds = model._prepare_llm_inputs(seq_ctx)

        assert embeds.shape == (1, SEQ_LEN, HIDDEN) and embeds.device.type == "cuda"
        assert torch.isfinite(embeds).all()


@pytest.mark.gpu
class TestGlm53ComposeSingleModalityNoCopy:
    """单模态 pack 进视觉塔前不再做全量 cat 拷贝（复用唯一张量）；图+视频 pack 仍统一
    cat 后一次塔调用（保持各 rank 的 FSDP all-gather 序列一致，见上面的测试）。"""

    def test_image_only_pack_feeds_tower_without_copy(self):
        model = _build_model()
        captured = []
        handle = model.vision_tower.register_forward_pre_hook(lambda module, args: captured.append(args))
        try:
            num_placeholders = 4  # merge_unit = MERGE**2 = 4
            raw_patches = num_placeholders * MERGE * MERGE
            grid_side = int(raw_patches**0.5)
            pixel_values = torch.randn(raw_patches, _patch_dim(model), device="cuda", dtype=torch.bfloat16)
            image_grid_thw = torch.tensor([[1, grid_side, grid_side]], device="cuda")
            input_ids = torch.randint(2, 200, (1, SEQ_LEN), device="cuda")
            mm_type = torch.zeros(1, SEQ_LEN, dtype=torch.long, device="cuda")
            mm_type[0, 10 : 10 + num_placeholders] = 1
            seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
            seq_ctx.mm_token_type_ids = mm_type
            seq_ctx.pixel_values = pixel_values
            seq_ctx.image_grid_thw = image_grid_thw
            pixel_values_before = pixel_values.clone()
            model(seq_ctx=seq_ctx, loss_ctx=None)
        finally:
            handle.remove()

        # 塔收到的就是 pack 里的张量本体（引用相等 = 零拷贝）。
        assert len(captured) == 1
        assert captured[0][0] is pixel_values
        assert captured[0][1] is image_grid_thw
        # 复用意味着与数据集共享 storage：forward 全程（含塔内）必须只读，逐位不变钉死该前提。
        assert torch.equal(pixel_values, pixel_values_before)

    def test_mixed_pack_still_concatenates_for_the_tower(self):
        model = _build_model()
        captured = []
        handle = model.vision_tower.register_forward_pre_hook(lambda module, args: captured.append(args))
        try:
            input_ids = torch.randint(2, 200, (1, SEQ_LEN), device="cuda")
            mm_type = torch.zeros(1, SEQ_LEN, dtype=torch.long, device="cuda")
            mm_type[0, 10] = 1  # 一个图像 token：[1, 2, 2] 的 4 个 patch 合并成 1 个
            mm_type[0, 60] = 2  # 一个视频 token
            pixel_values = torch.randn(4, _patch_dim(model), device="cuda", dtype=torch.bfloat16)
            pixel_values_videos = torch.randn(4, _patch_dim(model), device="cuda", dtype=torch.bfloat16)
            grid = torch.tensor([[1, 2, 2]], device="cuda")
            seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cuda")
            seq_ctx.mm_token_type_ids = mm_type
            seq_ctx.pixel_values, seq_ctx.image_grid_thw = pixel_values, grid
            seq_ctx.pixel_values_videos, seq_ctx.video_grid_thw = pixel_values_videos, grid
            model(seq_ctx=seq_ctx, loss_ctx=None)
        finally:
            handle.remove()

        # 图+视频 pack 仍收到 cat 之后的新缓冲（值一致、地址独立于两个源）。
        assert len(captured) == 1
        tower_patches = captured[0][0]
        assert torch.equal(tower_patches, torch.cat([pixel_values, pixel_values_videos], dim=0))
        assert tower_patches.data_ptr() != pixel_values.data_ptr()
        assert tower_patches.data_ptr() != pixel_values_videos.data_ptr()
