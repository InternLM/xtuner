"""CPU checks for the modality/token contract and zero-sync splice behavior at
the GLM53 splice boundary.

- TestGlm53SpliceValidation
  - test_misaligned_modality_ids_raise_before_collectives
  - test_aligned_splice_preserves_text_and_places_visual_features
  - test_sp1_hot_path_zero_item_sync_and_mismatch_raises_value_error
  - test_sp1_single_feature_count_mismatch_raises_instead_of_broadcasting
  - test_sp_gt1_hot_path_zero_item_sync_and_matches_sp1
- TestGlm53ConfigAndVisionEnvContracts
  - test_only_llm_forward_runtime_freeze_and_config_reuse
  - test_vision_model_caches_embed_before_sp_env_at_init
"""

import os
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock, patch

import pytest
import torch

from xtuner.v1.model.glm53.config import Glm53BaseConfig, Glm53ProjectorConfig, Glm53VisionConfig
from xtuner.v1.model.glm53.modeling import Glm53ForConditionalGeneration
from xtuner.v1.model.glm53.nope_dsa_mla import NoPEDSAMLAConfig
from xtuner.v1.model.glm53.text import Glm53TextMoEConfig
from xtuner.v1.module.attention.kda import KDAConfig
from xtuner.v1.module.residual.mhc import MHCConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig


class TestGlm53SpliceValidation:
    """GLM-5.3-Flash _splice 的形状校验、零热路径同步与 SP=1/SP>1 数值等价测试。"""

    @pytest.mark.parametrize("shape", [(1, 3), (2, 4)])
    @pytest.mark.parametrize("use_sp", [False, True])
    def test_misaligned_modality_ids_raise_before_collectives(
        self, shape: tuple[int, int], use_sp: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 模态标记与嵌入形状不匹配时，在触发 SP 集合通信前即抛出 ValueError
        gather = Mock(side_effect=AssertionError("Shape validation must precede SP collectives"))
        monkeypatch.setattr("xtuner.v1.model.glm53.modeling.dist.all_gather", gather)
        mesh = Mock() if use_sp else None
        if mesh is not None:
            mesh.size.return_value = 2

        with pytest.raises(ValueError, match="pack lost modality alignment"):
            Glm53ForConditionalGeneration._splice(
                None,  # type: ignore[arg-type]
                torch.zeros(1, 4, 2),
                torch.zeros(shape, dtype=torch.long),
                torch.zeros(1, 2),
                {1: 1},
                mesh,  # type: ignore[arg-type]
            )
        gather.assert_not_called()

    def test_aligned_splice_preserves_text_and_places_visual_features(self) -> None:
        # 对齐的多模态 splice 保留文本嵌入、覆盖图像/视频位置并正确反传梯度
        embeds = torch.arange(8, dtype=torch.float32).view(1, 4, 2)
        original = embeds.clone()
        features = torch.tensor([[10.0, 11.0], [20.0, 21.0]], requires_grad=True)
        ids = torch.tensor([[0, 1, 0, 2]])

        result = Glm53ForConditionalGeneration._splice(None, embeds, ids, features, {1: 1, 2: 1})  # type: ignore[arg-type]

        torch.testing.assert_close(result[ids == 0], original[ids == 0])
        torch.testing.assert_close(result[ids == 1], features[:1])
        torch.testing.assert_close(result[ids == 2], features[1:])
        result.sum().backward()
        torch.testing.assert_close(features.grad, torch.ones_like(features))

    def test_sp1_hot_path_zero_item_sync_and_mismatch_raises_value_error(self) -> None:
        # SP=1 正常热路径经 splice_visual_features 零 .item() 同步；占位符计数不匹配时转抛 ValueError("placeholder count")
        # 示例:
        #   ids=[[0,1,1,0,2,2]], features=[4,3], num_features={1:2, 2:2} -> 0 次 .item()，文本保留、图文覆盖
        #   ids=[[0,1,1,0,0,0]], features=[3,3], num_features={1:3}      -> 抛 ValueError("placeholder count 2 != ... 3")
        embeds = torch.arange(18, dtype=torch.float32).view(1, 6, 3).requires_grad_(True)
        features = torch.arange(100, 112, dtype=torch.float32).view(4, 3).requires_grad_(True)
        ids = torch.tensor([[0, 1, 1, 0, 2, 2]])

        with patch.object(torch.Tensor, "item", side_effect=AssertionError("hot-path .item() sync")):
            out = Glm53ForConditionalGeneration._splice(None, embeds, ids, features, {1: 2, 2: 2})  # type: ignore[arg-type]

        torch.testing.assert_close(out[ids == 0], embeds.detach()[ids == 0], rtol=0, atol=0)
        torch.testing.assert_close(out[ids == 1], features[:2], rtol=0, atol=0)
        torch.testing.assert_close(out[ids == 2], features[2:], rtol=0, atol=0)
        out.sum().backward()
        assert features.grad is not None and torch.equal(features.grad, torch.ones_like(features))

        # 异常路径：占位符数（2）与特征数（3）不符，以及 0 特征但存在占位符均须抛 ValueError(match="placeholder count")
        with pytest.raises(ValueError, match="placeholder count"):
            Glm53ForConditionalGeneration._splice(
                None,  # type: ignore[arg-type]
                torch.zeros(1, 6, 3),
                torch.tensor([[0, 1, 1, 0, 0, 0]]),
                torch.ones(3, 3),
                {1: 3},
            )
        with pytest.raises(ValueError, match="placeholder count"):
            Glm53ForConditionalGeneration._splice(
                None,  # type: ignore[arg-type]
                torch.zeros(1, 4, 3),
                torch.tensor([[0, 1, 0, 0]]),
                torch.empty(0, 3),
                {1: 0},
            )

    def test_sp1_single_feature_count_mismatch_raises_instead_of_broadcasting(self) -> None:
        # 回归测试：SP=1 单特征（count==1）遇占位符数为 0 或 >=2（含混合模态）必须抛 ValueError，防止 (1, H) 静默广播
        # 示例:
        #   ids=[[0,0,0,0]],     features=[1,3], num_features={1:1}      -> 抛 ValueError("placeholder count 0 != ... 1") (改前静默丢弃)
        #   ids=[[0,1,1,0]],     features=[1,3], num_features={1:1}      -> 抛 ValueError("placeholder count 2 != ... 1") (改前静默广播 2 份)
        #   ids=[[0,1,1,2,2,0]], features=[3,3], num_features={1:1, 2:2} -> 抛 ValueError("placeholder count 2 != ... 1")
        for bad_ids in (torch.tensor([[0, 0, 0, 0]]), torch.tensor([[0, 1, 1, 0]])):
            with pytest.raises(ValueError, match="placeholder count"):
                Glm53ForConditionalGeneration._splice(
                    None,  # type: ignore[arg-type]
                    torch.zeros(1, 4, 3),
                    bad_ids,
                    torch.ones(1, 3),
                    {1: 1},
                )

        # 混合模态 {1: 1, 2: 2}：视频对齐但图像占位符为 0 或 2 时均须立即报错
        for mixed_bad_ids in (torch.tensor([[0, 0, 0, 2, 2, 0]]), torch.tensor([[0, 1, 1, 2, 2, 0]])):
            with pytest.raises(ValueError, match="placeholder count"):
                Glm53ForConditionalGeneration._splice(
                    None,  # type: ignore[arg-type]
                    torch.zeros(1, 6, 3),
                    mixed_bad_ids,
                    torch.ones(3, 3),
                    {1: 1, 2: 2},
                )

    def test_sp_gt1_hot_path_zero_item_sync_and_matches_sp1(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # SP=2 热路径经 cumsum + torch.where 零 .item()/nonzero 同步，双模态跨 rank 拼接结果与梯度均与 SP=1 逐位一致
        # 示例:
        #   rank0 ids=[[0,1,0,1]], rank1 ids=[[1,2,2,0]], num_features={1:3, 2:2}
        #   rank0 含 2 个图/0 个视频、rank1 含 1 个图/2 个视频 -> 0 次 .item()，拼回后与 SP=1 逐位一致
        torch.manual_seed(0)
        full_embeds = torch.randn(1, 8, 4)
        full_ids = torch.tensor([[0, 1, 0, 1, 1, 2, 2, 0]])
        full_features = torch.randn(5, 4)
        num_features = {1: 3, 2: 2}

        ref_embeds = full_embeds.clone().requires_grad_(True)
        ref_feats = full_features.clone().requires_grad_(True)
        ref_out = Glm53ForConditionalGeneration._splice(None, ref_embeds, full_ids, ref_feats, num_features)  # type: ignore[arg-type]

        class _FakeSPMesh:
            def __init__(self, rank: int) -> None:
                self._rank = rank

            def size(self) -> int:
                return 2

            def get_local_rank(self) -> int:
                return self._rank

            def get_group(self):
                return self

        shards_ids = [full_ids[:, :4], full_ids[:, 4:]]

        def _fake_all_gather(out_list, tensor, group=None):
            for dst, src in zip(out_list, shards_ids, strict=True):
                dst.copy_(src)

        sp_feats = full_features.clone().requires_grad_(True)
        padded_feats = torch.cat([sp_feats, torch.zeros(1, 4)], dim=0)  # 6 行供 SP=2 均分（尾部 1 行 pad）
        feat_shards = [padded_feats[:3], padded_feats[3:]]

        def _fake_distf_all_gather(tensor, group=None):
            return list(feat_shards)

        monkeypatch.setattr("xtuner.v1.model.glm53.modeling.dist.all_gather", _fake_all_gather)
        monkeypatch.setattr("xtuner.v1.model.glm53.modeling.distF.all_gather", _fake_distf_all_gather)

        dummy_self = SimpleNamespace()
        dummy_self._gather_visual_features = Glm53ForConditionalGeneration._gather_visual_features.__get__(dummy_self)

        e_r0 = full_embeds[:, :4].clone().requires_grad_(True)
        e_r1 = full_embeds[:, 4:].clone().requires_grad_(True)
        with (
            patch.object(torch.Tensor, "item", side_effect=AssertionError("SP>1 hot-path .item() sync")),
            patch.object(torch, "nonzero", side_effect=AssertionError("SP>1 hot-path nonzero() sync")),
        ):
            out_r0 = Glm53ForConditionalGeneration._splice(
                dummy_self,  # type: ignore[arg-type]
                e_r0,
                shards_ids[0],
                feat_shards[0],
                num_features,
                _FakeSPMesh(0),  # type: ignore[arg-type]
            )
            out_r1 = Glm53ForConditionalGeneration._splice(
                dummy_self,  # type: ignore[arg-type]
                e_r1,
                shards_ids[1],
                feat_shards[1],
                num_features,
                _FakeSPMesh(1),  # type: ignore[arg-type]
            )

        sp_out = torch.cat([out_r0, out_r1], dim=1)
        torch.testing.assert_close(sp_out, ref_out, rtol=0, atol=0)

        grad_w = torch.randn_like(ref_out)
        (ref_out * grad_w).sum().backward()
        ((out_r0 * grad_w[:, :4]).sum() + (out_r1 * grad_w[:, 4:]).sum()).backward()
        assert ref_embeds.grad is not None and e_r0.grad is not None and e_r1.grad is not None
        assert ref_feats.grad is not None and sp_feats.grad is not None
        torch.testing.assert_close(torch.cat([e_r0.grad, e_r1.grad], dim=1), ref_embeds.grad, rtol=0, atol=0)
        torch.testing.assert_close(sp_feats.grad, ref_feats.grad, rtol=0, atol=0)


class TestGlm53ConfigAndVisionEnvContracts:
    """GLM-5.3-Flash 配置非原地篡改与视觉塔环境变量一次解析契约。"""

    @staticmethod
    def _tiny_compose_cfg(*, only_llm_forward: bool = False) -> Glm53BaseConfig:
        text_cfg = Glm53TextMoEConfig(
            compile_cfg=False,
            vocab_size=64,
            pad_token_id=0,
            eos_token_id=1,
            hf_eos_token_id=[1],
            num_hidden_layers=2,
            first_k_dense_replace=1,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=16,
            n_routed_experts=2,
            n_shared_experts=1,
            num_experts_per_tok=1,
            attention=NoPEDSAMLAConfig(
                num_attention_heads=2,
                head_dim=8,
                kv_lora_rank=8,
                q_lora_rank=8,
                qk_rope_head_dim=0,
                qk_nope_head_dim=4,
                v_head_dim=4,
                index_topk=4,
                index_head_dim=8,
                index_n_heads=2,
                index_kpool=2,
                sparse_mla_backend="torch",
                indexer_backend="torch",
                freeze_dsa_indexer=True,
            ),
            linear_attention=KDAConfig(num_heads=2, head_dim=8, gate_lower_bound=-5.0),
            glm53_layer_types=["linear_attention", "deepseek_sparse_attention"],
            mhc=MHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=2),
            router=NoAuxRouterConfig(
                n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0
            ),
            mtp_config=None,
            dispatcher="all2all",
            ep_size=1,
        )
        vision_cfg = Glm53VisionConfig(
            compile_cfg=False,
            depth=1,
            hidden_size=16,
            num_heads=2,
            intermediate_size=32,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            rms_norm_eps=1e-6,
            attn_impl="eager_attention",
            fully_shard=False,
        )
        proj_cfg = Glm53ProjectorConfig(
            compile_cfg=False,
            vision_hidden_size=16,
            out_hidden_size=16,
            spatial_merge_size=2,
            projection_intermediate_size=24,
            fully_shard=False,
        )
        return Glm53BaseConfig(
            compile_cfg=False,
            vision_config=vision_cfg,
            projector_config=proj_cfg,
            text_config=text_cfg,
            only_llm_forward=only_llm_forward,
        )

    def test_only_llm_forward_runtime_freeze_and_config_reuse(self) -> None:
        # 回归 I6：only_llm_forward=True 仅在运行期冻结视觉/投影参数，不改写 Config 字段；切回 False 重建后可训练参数恢复。
        cfg = self._tiny_compose_cfg(only_llm_forward=True)
        before = cfg.model_dump()
        with torch.device("meta"):
            llm_only = cfg.build()
        assert cfg.model_dump() == before
        assert cfg.freeze_vision is False and cfg.freeze_projector is False
        assert llm_only.only_llm_forward is True
        assert not any(p.requires_grad for p in llm_only.vision_tower.parameters())
        assert not any(p.requires_grad for p in llm_only.multi_modal_projector.parameters())

        cfg.only_llm_forward = False
        with torch.device("meta"):
            multimodal = cfg.build()
        assert cfg.freeze_vision is False and cfg.freeze_projector is False
        assert all(p.requires_grad for p in multimodal.vision_tower.parameters())
        assert all(p.requires_grad for p in multimodal.multi_modal_projector.parameters())

    def test_vision_model_caches_embed_before_sp_env_at_init(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 回归 F10.2：Glm53VisionModel 在 __init__ 一次解析 XTUNER_GLM53_VISION_EMBED_BEFORE_SP，forward 不再读 env。
        monkeypatch.setenv("XTUNER_GLM53_VISION_EMBED_BEFORE_SP", "0")
        vision_cfg = Glm53VisionConfig(
            depth=1,
            hidden_size=16,
            num_heads=2,
            intermediate_size=32,
            patch_size=4,
            temporal_patch_size=2,
            spatial_merge_size=2,
            rms_norm_eps=1e-6,
            attn_impl="eager_attention",
            fully_shard=False,
        )
        vision: Any = vision_cfg.build().eval()
        orig_getenv = os.getenv

        def _forbid_env(key: str, default=None):
            if key == "XTUNER_GLM53_VISION_EMBED_BEFORE_SP":
                raise AssertionError("Glm53VisionModel.forward must not read XTUNER_GLM53_VISION_EMBED_BEFORE_SP")
            return orig_getenv(key, default)

        patch_dim = 3 * 2 * 4 * 4
        with (
            patch("xtuner.v1.model.glm53.vision.os.getenv", side_effect=_forbid_env),
            torch.no_grad(),
        ):
            out = vision(torch.randn(4, patch_dim), torch.tensor([[1, 2, 2]], dtype=torch.long))
        assert out.shape == (4, 16) and torch.isfinite(out).all()
