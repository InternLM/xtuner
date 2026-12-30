"""Qwen3-VL vision-feature fusion tests.

The compose model, its fusion code and the language model are real XTuner code. Only the vision tower and the
projector are replaced by small CPU modules, because the real vision tower allocates CUDA streams at construction.
The small tower keeps the real tower's SP contract: pad pixels to ``sp_size * 4`` rows, keep this rank's slice and
merge every 4 patches into one feature.

TestVisionFeatureFusion
    test_fused_features_replace_placeholders_and_receive_gradients
    test_mismatched_feature_count_raises
    test_broadcastable_feature_shape_raises
    test_mismatched_deepstack_shape_raises
    test_text_only_runs_dummy_vision_for_zero_gradients
TestSequenceParallelFusion
    test_sp_gathers_gradients_for_rank_without_image_tokens
"""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch import nn
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from xtuner.v1.data_proto.utils import split_for_sequence_parallel
from xtuner.v1.model.base import HeadConfig
from xtuner.v1.model.compose.qwen3_5.qwen3_5_config import (
    Qwen3_5_BaseConfig,
    Qwen3_5_ProjectorConfig,
    Qwen3_5_VisionConfig,
)
from xtuner.v1.model.compose.qwen3_vl import Qwen3VLForConditionalGeneration
from xtuner.v1.model.dense.qwen3_5_text import Qwen3_5_VLTextDenseConfig
from xtuner.v1.model.moe.moe import SequenceContext
from xtuner.v1.module.attention import MHAConfig


# The dummy text-only path feeds 1536-dim pixels, so the small tower must accept that width.
PIXEL_DIM = 1536
VISION_DIM = 8
TEXT_DIM = 16
VOCAB_SIZE = 32
IMAGE_TOKEN_ID = 29
VIDEO_TOKEN_ID = 28


class _TinyVisionTower(nn.Module):
    def __init__(self, deepstack_shape: tuple[int, int] | None = None) -> None:
        super().__init__()
        self.patch = nn.Linear(PIXEL_DIM, VISION_DIM)
        self.deepstack_shape = deepstack_shape

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        sequence_parallel_mesh: DeviceMesh | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if sequence_parallel_mesh is not None and sequence_parallel_mesh.size() > 1:
            div_num = sequence_parallel_mesh.size() * 4
            pixel_values = F.pad(pixel_values, (0, 0, 0, (-pixel_values.shape[0]) % div_num))
            pixel_values = split_for_sequence_parallel(pixel_values, dim=0, sp_mesh=sequence_parallel_mesh)
        hidden_states = self.patch(pixel_values)
        if self.deepstack_shape is None:
            # Qwen3.5 has no deepstack layers.
            return hidden_states, []
        # 小投影层原样透传 deepstack，由这里直接构造待检查的形状。
        return hidden_states, [pixel_values.new_zeros(self.deepstack_shape)]


class _TinyProjector(nn.Module):
    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.merge = nn.Linear(4 * VISION_DIM, out_dim)

    def forward(
        self, hidden_states: torch.Tensor, deepstack: list[torch.Tensor]
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        return self.merge(hidden_states.reshape(-1, 4 * VISION_DIM)), deepstack


class _TinyVisionConfig(Qwen3_5_VisionConfig):
    deepstack_shape: tuple[int, int] | None = None

    def build(self) -> _TinyVisionTower:
        return _TinyVisionTower(self.deepstack_shape)


class _TinyProjectorConfig(Qwen3_5_ProjectorConfig):
    def build(self) -> _TinyProjector:
        return _TinyProjector(self.text_hidden_size)


def _build_model(
    *,
    deepstack_shape: tuple[int, int] | None = None,
    projector_text_dim: int = TEXT_DIM,
) -> Qwen3VLForConditionalGeneration:
    torch.manual_seed(0)
    config = Qwen3_5_BaseConfig(
        vision_config=_TinyVisionConfig(attn_impl="eager_attention", deepstack_shape=deepstack_shape),
        projector_config=_TinyProjectorConfig(vision_hidden_size=VISION_DIM, text_hidden_size=projector_text_dim),
        text_config=Qwen3_5_VLTextDenseConfig(
            vocab_size=VOCAB_SIZE,
            max_position_embeddings=128,
            eos_token_id=VOCAB_SIZE - 1,
            hidden_size=TEXT_DIM,
            intermediate_size=64,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            attention=MHAConfig(num_attention_heads=4, num_key_value_heads=4, head_dim=4, attn_impl="eager_attention"),
            num_hidden_layers=0,
            head_config=HeadConfig(type="lm_head"),
        ),
        image_token_id=IMAGE_TOKEN_ID,
        video_token_id=VIDEO_TOKEN_ID,
        compile_cfg=False,
    )
    model = config.build()
    assert isinstance(model, Qwen3VLForConditionalGeneration)
    return model


def _seq_ctx(
    input_ids: list[int],
    num_pixels: int | None,
    sp_mesh: DeviceMesh | None = None,
) -> SequenceContext:
    seq_ctx = SequenceContext.from_input_ids((torch.tensor([input_ids]),), device="cpu")
    if num_pixels is not None:
        generator = torch.Generator().manual_seed(1)
        seq_ctx.pixel_values = torch.randn(num_pixels, PIXEL_DIM, generator=generator)  # type: ignore[assignment]
        seq_ctx.image_grid_thw = torch.tensor([[1, 2, num_pixels // 2]])
    if sp_mesh is not None:
        seq_ctx = seq_ctx.split(sp_mesh)
    return seq_ctx


def _reference_logits(model: Qwen3VLForConditionalGeneration, seq_ctx: SequenceContext) -> torch.Tensor:
    # 参考实现：按占位符顺序把投影后的视觉特征直接写入文本嵌入，再走同一个语言模型。
    assert seq_ctx.input_ids is not None and seq_ctx.pixel_values is not None
    features, _ = model.multi_modal_projector(*model.vision_tower(seq_ctx.pixel_values, seq_ctx.image_grid_thw))
    embeds = model.language_model.embed_tokens(seq_ctx.input_ids).clone()
    mask = (seq_ctx.input_ids == IMAGE_TOKEN_ID) | (seq_ctx.input_ids == VIDEO_TOKEN_ID)
    embeds[mask] = features
    return model.language_model(seq_ctx.copy(input_ids=None, inputs_embeds=embeds), None)["logits"]


def _vision_grads(model: Qwen3VLForConditionalGeneration) -> dict[str, torch.Tensor]:
    params = [*model.vision_tower.named_parameters(), *model.multi_modal_projector.named_parameters()]
    return {name: param.grad.detach().clone() for name, param in params if param.grad is not None}


def _loss_weights(length: int) -> torch.Tensor:
    return torch.linspace(-1.0, 1.0, length * VOCAB_SIZE).reshape(1, length, VOCAB_SIZE)


# Image tokens: one image, 2 merged features (8 patches).
IMAGE_IDS = [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 3, 4, 5, 6, 7]


class TestVisionFeatureFusion:
    """Single-rank fusion through the public compose forward."""

    def test_fused_features_replace_placeholders_and_receive_gradients(self) -> None:
        # 验证视觉特征按顺序替换占位符嵌入，且损失梯度回到视觉塔和投影层。
        model = _build_model()
        weights = _loss_weights(len(IMAGE_IDS))

        logits = model(_seq_ctx(IMAGE_IDS, num_pixels=8), None)["logits"]
        (logits * weights).sum().backward()
        grads = _vision_grads(model)
        model.zero_grad(set_to_none=True)

        reference = _reference_logits(model, _seq_ctx(IMAGE_IDS, num_pixels=8))
        (reference * weights).sum().backward()
        reference_grads = _vision_grads(model)

        torch.testing.assert_close(logits, reference, rtol=0, atol=0)
        assert grads.keys() == reference_grads.keys() and len(grads) == 4
        for name, grad in grads.items():
            assert grad.abs().sum() > 0, name
            torch.testing.assert_close(grad, reference_grads[name])

    @pytest.mark.parametrize(
        "input_ids, num_pixels",
        [
            # 3 个占位符、2 份特征。
            pytest.param([1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 4, 5, 6, 7], 8, id="fewer-features"),
            # 2 个占位符、1 份特征：单行特征可以广播，必须报错而不是静默写入。
            pytest.param(IMAGE_IDS, 4, id="broadcastable-single-feature"),
        ],
    )
    def test_mismatched_feature_count_raises(self, input_ids: list[int], num_pixels: int) -> None:
        # 验证全局占位符数与视觉特征数不符时直接报错，不吞异常继续训练。
        model = _build_model()
        with pytest.raises(ValueError, match="do not match"):
            model(_seq_ctx(input_ids, num_pixels=num_pixels), None)

    def test_broadcastable_feature_shape_raises(self) -> None:
        # 验证特征隐藏维与文本嵌入不等时按严格形状拒绝，不靠广播写进占位符。
        model = _build_model(projector_text_dim=1)
        with pytest.raises(ValueError, match="does not match"):
            model(_seq_ctx(IMAGE_IDS, num_pixels=8), None)

    @pytest.mark.parametrize(
        "deepstack_shape",
        [
            pytest.param((1, TEXT_DIM), id="feature-count"),
            pytest.param((2, VISION_DIM), id="hidden-dim"),
        ],
    )
    def test_mismatched_deepstack_shape_raises(self, deepstack_shape: tuple[int, int]) -> None:
        # 验证 DeepStack 特征的行数和隐藏维都必须与视觉特征一致。
        model = _build_model(deepstack_shape=deepstack_shape)
        with pytest.raises(ValueError, match="Deepstack visual features"):
            model(_seq_ctx(IMAGE_IDS, num_pixels=8), None)

    def test_text_only_runs_dummy_vision_for_zero_gradients(self) -> None:
        # 验证纯文本样本仍跑一次假图像，使视觉参数得到全零梯度而不是没有梯度，文本输出不变。
        model = _build_model()
        input_ids = [1, 2, 3, 4]
        seq_ctx = _seq_ctx(input_ids, num_pixels=None)

        logits = model(seq_ctx, None)["logits"]
        logits.sum().backward()

        expected = model.language_model(_seq_ctx(input_ids, num_pixels=None), None)["logits"]
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        grads = _vision_grads(model)
        assert len(grads) == 4
        assert all(torch.count_nonzero(grad) == 0 for grad in grads.values())


def _sp_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        mesh = init_device_mesh("cpu", (2,))
        model = _build_model()
        weights = _loss_weights(len(IMAGE_IDS))

        reference = _reference_logits(model, _seq_ctx(IMAGE_IDS, num_pixels=8))
        (reference * weights).sum().backward()
        reference_grads = _vision_grads(model)
        model.zero_grad(set_to_none=True)

        # 两个图像占位符都在 rank 0 的半段；rank 1 本地没有占位符，但它算出的第二份特征被 rank 0 使用。
        sp_ctx = _seq_ctx(IMAGE_IDS, num_pixels=8, sp_mesh=mesh)
        local = slice(rank * 4, rank * 4 + 4)
        assert (sp_ctx.input_ids == IMAGE_TOKEN_ID).sum() == (2 if rank == 0 else 0)
        logits = model(sp_ctx, None)["logits"]
        torch.testing.assert_close(logits, reference[:, local])
        (logits * weights[:, local]).sum().backward()

        grads = _vision_grads(model)
        assert grads.keys() == reference_grads.keys() and len(grads) == 4
        for name, grad in grads.items():
            dist.all_reduce(grad)
            torch.testing.assert_close(grad, reference_grads[name])

        # 计数和 DeepStack 形状不符时两个 rank 都在全收集后得出同一结论并报错，不会一边报错一边卡在通信里。
        mismatch_ids = [1, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, IMAGE_TOKEN_ID, 4, 5, 6, 7]
        with pytest.raises(ValueError, match="do not match"):
            model(_seq_ctx(mismatch_ids, num_pixels=8, sp_mesh=mesh), None)
        with pytest.raises(ValueError, match="do not match"):
            model(_seq_ctx(IMAGE_IDS, num_pixels=4, sp_mesh=mesh), None)
        deepstack_model = _build_model(deepstack_shape=(1, VISION_DIM))
        with pytest.raises(ValueError, match="Deepstack visual features"):
            deepstack_model(_seq_ctx(IMAGE_IDS, num_pixels=8, sp_mesh=mesh), None)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestSequenceParallelFusion:
    """Two-rank gloo SP fusion through the public compose forward."""

    def test_sp_gathers_gradients_for_rank_without_image_tokens(self, tmp_path: Path) -> None:
        # 验证 SP 下特征全收集后按占位符切分，梯度经全收集回到产出特征的 rank，无占位符的 rank 也参与反传。
        mp.spawn(_sp_worker, args=(str(tmp_path / "sp-fusion"),), nprocs=2, join=True)
