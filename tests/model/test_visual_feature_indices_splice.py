"""ViT unique-image dedup (``visual_feature_indices``) splice parity and guards."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.model.compose.glm53.modeling_glm53 import Glm53ForConditionalGeneration
from xtuner.v1.model.compose.intern_s1.modeling_intern_s1 import InternS1ForConditionalGeneration
from xtuner.v1.model.compose.qwen3_vl.modeling_qwen3_vl import Qwen3VLForConditionalGeneration


def _cosine(left: torch.Tensor, right: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(left.reshape(1, -1), right.reshape(1, -1)).item())


class TestGlm53VisualFeatureIndicesSplice:
    @pytest.mark.parametrize("num_dup", [2, 3])
    def test_unique_index_select_matches_duplicated_vit_forward_backward(self, num_dup: int) -> None:
        torch.manual_seed(1)
        hidden = 6
        feat_len = 4
        mm_ids = torch.tensor([[0] + [1] * (feat_len * num_dup) + [0]])
        base_embeds = torch.randn(1, mm_ids.shape[1], hidden)
        loss_weights = torch.randn(1, mm_ids.shape[1], hidden)

        proj = torch.nn.Linear(hidden, hidden)
        pixels_base = torch.randn(feat_len, hidden)

        def _run_duplicated() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            pixels = pixels_base.clone().requires_grad_(True)
            proj.zero_grad(set_to_none=True)
            features = proj(torch.cat([pixels] * num_dup, dim=0))
            out = Glm53ForConditionalGeneration._splice(
                None, base_embeds.clone(), mm_ids, features, {1: feat_len * num_dup}
            )
            (out * loss_weights).sum().backward()
            assert pixels.grad is not None and proj.weight.grad is not None
            return out.detach(), pixels.grad.detach().clone(), proj.weight.grad.detach().clone()

        out_dup, pixels_grad_dup, weight_grad_dup = _run_duplicated()

        pixels_uniq = pixels_base.clone().requires_grad_(True)
        proj.zero_grad(set_to_none=True)
        unique_features = proj(pixels_uniq)
        indices = torch.arange(feat_len).repeat(num_dup)
        out_uniq = Glm53ForConditionalGeneration._splice(
            None,
            base_embeds.clone(),
            mm_ids,
            unique_features,
            {1: feat_len},
            visual_feature_indices=indices,
        )
        (out_uniq * loss_weights).sum().backward()
        assert pixels_uniq.grad is not None and proj.weight.grad is not None

        torch.testing.assert_close(out_uniq, out_dup, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pixels_uniq.grad, pixels_grad_dup, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(proj.weight.grad, weight_grad_dup, atol=1e-5, rtol=1e-5)
        assert _cosine(out_uniq.reshape(-1), out_dup.reshape(-1)) > 0.999999
        assert _cosine(pixels_uniq.grad.reshape(-1), pixels_grad_dup.reshape(-1)) > 0.999999

    def test_video_and_prepare_guards(self) -> None:
        embeds = torch.zeros(1, 6, 2)
        ids = torch.tensor([[0, 1, 1, 1, 1, 0]])
        features = torch.zeros(4, 2)
        with pytest.raises(ValueError, match="image-only"):
            Glm53ForConditionalGeneration._splice(
                None, embeds, ids, features, {2: 4}, visual_feature_indices=torch.arange(4)
            )

        ctx = SequenceContext.from_input_ids((torch.zeros(1, 6, dtype=torch.long),), device="cpu")
        ctx.pixel_values_videos = torch.zeros(4, 3)
        ctx.visual_feature_indices = torch.arange(4)
        with pytest.raises(ValueError, match="image-only"):
            Glm53ForConditionalGeneration._prepare_llm_inputs(SimpleNamespace(), ctx)


class TestQwen3VLVisualFeatureIndicesPlaceholder:
    @pytest.mark.parametrize("num_dup", [2, 3])
    def test_unique_index_select_matches_duplicated_vit_forward_backward(self, num_dup: int) -> None:
        torch.manual_seed(2)
        hidden = 6
        feat_len = 4
        image_token_id, video_token_id = 55, 56
        fake_self = SimpleNamespace(config=SimpleNamespace(image_token_id=image_token_id, video_token_id=video_token_id))
        input_ids = torch.tensor([[0] + [image_token_id] * (feat_len * num_dup) + [0]])
        base_embeds = torch.randn(1, input_ids.shape[1], hidden)
        loss_weights = torch.randn(1, input_ids.shape[1], hidden)
        deepstack_weights = [torch.randn(feat_len * num_dup, hidden) for _ in range(2)]

        proj = torch.nn.Linear(hidden, hidden)
        deep_proj = [torch.nn.Linear(hidden, hidden) for _ in range(2)]
        pixels_base = torch.randn(feat_len, hidden)

        def _run_duplicated() -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor, torch.Tensor]:
            pixels = pixels_base.clone().requires_grad_(True)
            proj.zero_grad(set_to_none=True)
            for layer in deep_proj:
                layer.zero_grad(set_to_none=True)
            dup_pixels = torch.cat([pixels] * num_dup, dim=0)
            visual = proj(dup_pixels)
            deepstack = [layer(dup_pixels) for layer in deep_proj]
            mask, feats, deep_out = Qwen3VLForConditionalGeneration.get_placeholder_mask(
                fake_self,
                input_ids,
                visual_features=visual,
                deepstack_visual_embeds=deepstack,
                origin_pixel_len=feat_len * num_dup * 4,
                sequence_parallel_mesh=None,
            )
            assert deep_out is not None
            embeds = base_embeds.clone()
            embeds[mask] = embeds[mask] * 0.0 + feats
            loss = (embeds * loss_weights).sum()
            for out, weight in zip(deep_out, deepstack_weights):
                loss = loss + (out * weight).sum()
            loss.backward()
            assert pixels.grad is not None and proj.weight.grad is not None
            return (
                embeds.detach(),
                [d.detach().clone() for d in deep_out],
                pixels.grad.detach().clone(),
                torch.cat([proj.weight.grad.reshape(-1), *(l.weight.grad.reshape(-1) for l in deep_proj)]),
            )

        embeds_dup, deep_dup, pixels_grad_dup, weight_grad_dup = _run_duplicated()

        pixels_uniq = pixels_base.clone().requires_grad_(True)
        proj.zero_grad(set_to_none=True)
        for layer in deep_proj:
            layer.zero_grad(set_to_none=True)
        visual = proj(pixels_uniq)
        deepstack = [layer(pixels_uniq) for layer in deep_proj]
        indices = torch.arange(feat_len).repeat(num_dup)
        mask_u, feats_u, deep_u = Qwen3VLForConditionalGeneration.get_placeholder_mask(
            fake_self,
            input_ids,
            visual_features=visual,
            deepstack_visual_embeds=deepstack,
            origin_pixel_len=feat_len * 4,
            sequence_parallel_mesh=None,
            visual_feature_indices=indices,
        )
        assert deep_u is not None
        embeds_u = base_embeds.clone()
        embeds_u[mask_u] = embeds_u[mask_u] * 0.0 + feats_u
        loss_u = (embeds_u * loss_weights).sum()
        for out, weight in zip(deep_u, deepstack_weights):
            loss_u = loss_u + (out * weight).sum()
        loss_u.backward()
        assert pixels_uniq.grad is not None and proj.weight.grad is not None

        torch.testing.assert_close(embeds_u, embeds_dup, atol=1e-5, rtol=1e-5)
        for left, right in zip(deep_u, deep_dup):
            torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pixels_uniq.grad, pixels_grad_dup, atol=1e-5, rtol=1e-5)
        uniq_weight_grad = torch.cat(
            [proj.weight.grad.reshape(-1), *(l.weight.grad.reshape(-1) for l in deep_proj)]
        )
        torch.testing.assert_close(uniq_weight_grad, weight_grad_dup, atol=1e-5, rtol=1e-6)
        assert _cosine(pixels_uniq.grad.reshape(-1), pixels_grad_dup.reshape(-1)) > 0.999999

    def test_video_guard_in_prepare_llm_inputs(self) -> None:
        ctx = SequenceContext.from_input_ids((torch.zeros(1, 6, dtype=torch.long),), device="cpu")
        ctx.pixel_values_videos = torch.zeros(4, 3)
        ctx.visual_feature_indices = torch.arange(4)
        with pytest.raises(ValueError, match="image-only"):
            Qwen3VLForConditionalGeneration._prepare_llm_inputs(SimpleNamespace(), ctx)


def test_intern_s1_rejects_visual_feature_indices() -> None:
    ctx = SequenceContext.from_input_ids((torch.zeros(1, 4, dtype=torch.long),), device="cpu")
    ctx.visual_feature_indices = torch.arange(2)
    with pytest.raises(NotImplementedError, match="visual_feature_indices"):
        InternS1ForConditionalGeneration.forward(SimpleNamespace(), ctx)
