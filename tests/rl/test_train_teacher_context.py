"""Teacher packs preserve the composed model's visual contract.

Covered behavior:
- TestTrainTeacherContext
    - test_composed_teacher_keeps_visuals_and_mrope_positions: 组合 Teacher 保留像素、模态标记与 3D MRoPE 位置
    - test_plain_text_teacher_drops_visuals_and_rebuilds_2d_positions: 纯文本 / only_llm_forward Teacher 丢弃视觉并重建 2D 位置
    - test_teachers_never_inherit_rollout_routing: Teacher pack 永不继承 rollout routed experts
    - test_plain_text_teacher_accepts_multimodal_student_batch: 纯文本 Teacher 消费 VLM Student batch 时不解析像素
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.model import Qwen3Dense4BConfig
from xtuner.v1.model.compose.qwen3_vl import Qwen3VLDense4BConfig
from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch


PROMPT = [10, 11]
RESPONSE = [20, 21, 22]


def _state(mm_info: dict | None = None, *, use_3d: bool = False) -> RolloutState:
    state = RolloutState(
        rollout_id=1,
        group_id=1,
        message=[],
        prompt_ids=list(PROMPT),
        response_ids=list(RESPONSE),
        status=Status.COMPLETED,
        mm_info=mm_info,
    )
    state.set_training_fields(
        input_ids=PROMPT + RESPONSE,
        labels=[-100] * len(PROMPT) + RESPONSE,
        logprobs=None,
    )
    if use_3d:
        prompt_positions = np.arange(len(PROMPT), dtype=np.int64).reshape(1, 1, -1)
        state.position_ids = np.broadcast_to(prompt_positions, (3, 1, len(PROMPT))).copy()
    return state


def _batch(states: list[RolloutState], *, use_3d: bool = False) -> TrainBatch:
    return TrainBatch(
        states,
        RankPlan(global_indices=tuple(range(len(states))), steps=((tuple(range(len(states))),),)),
        {
            "rollout_idx": 0,
            "use_3d_position_ids": use_3d,
            "pack_loss_keys": [],
            "has_routed_experts": False,
        },
        DistillationTrainerAdapter(None),
        pack_max_length=len(PROMPT) + len(RESPONSE) - 1,
        model_cfg=SimpleNamespace(n_routed_experts=0),  # type: ignore[arg-type]
        teacher_loss_keys=[],
        distillation_config=None,
    )


def _mm_info() -> dict:
    return {
        "pixel_values": torch.full((4, 3), 10.0),
        "image_grid_thw": np.array([[1, 2, 2]]),
        "pixel_values_videos": torch.full((8, 3), 20.0),
        "video_grid_thw": np.array([[2, 2, 2]]),
        "mm_token_type_ids": np.array([[0, 1, 0, 0]]),
        "num_img_tokens": [1],
    }


class TestTrainTeacherContext:
    """Teacher PackSpec 从 Teacher model_cfg 推导视觉与位置布局的公开行为。"""

    def test_composed_teacher_keeps_visuals_and_mrope_positions(self) -> None:
        # 行为:组合 Teacher 的 pack 保留像素/网格/模态标记,并沿用 Student 的 3D MRoPE 位置布局。
        batch = _batch([_state(_mm_info(), use_3d=True)], use_3d=True)
        spec = PackSpec.from_model_cfg(Qwen3VLDense4BConfig(), position_layout="mrope_3d", device="cpu")

        (pack,) = list(batch.iter_chunks([(0,)], spec))

        seq_ctx = pack.seq_ctx
        torch.testing.assert_close(seq_ctx.pixel_values, torch.full((4, 3), 10.0))
        torch.testing.assert_close(seq_ctx.pixel_values_videos, torch.full((8, 3), 20.0))
        assert seq_ctx.mm_token_type_ids.tolist() == [[0, 1, 0, 0]]
        assert seq_ctx.position_ids.shape == (3, 1, len(PROMPT) + len(RESPONSE) - 1)

    @pytest.mark.parametrize("teacher_cfg", [Qwen3Dense4BConfig(), Qwen3VLDense4BConfig(only_llm_forward=True)])
    def test_plain_text_teacher_drops_visuals_and_rebuilds_2d_positions(self, teacher_cfg) -> None:
        # 行为:纯文本(含 only_llm_forward) Teacher 收到 3D 多模态 Student batch 时
        # 不携带任何视觉载荷,并重建标准 2D packed position ids。
        batch = _batch([_state(_mm_info(), use_3d=True)], use_3d=True)
        spec = PackSpec.from_model_cfg(teacher_cfg, position_layout="mrope_3d", device="cpu")
        assert not spec.need_visual
        assert spec.position_layout == "2d"

        (pack,) = list(batch.iter_chunks([(0,)], spec))

        seq_ctx = pack.seq_ctx
        assert seq_ctx.pixel_values is None
        assert seq_ctx.pixel_values_videos is None
        assert seq_ctx.image_grid_thw is None
        assert seq_ctx.video_grid_thw is None
        assert seq_ctx.mm_token_type_ids is None
        assert seq_ctx.num_img_tokens is None
        assert seq_ctx.position_ids.shape == (1, len(PROMPT) + len(RESPONSE) - 1)
        torch.testing.assert_close(seq_ctx.position_ids, torch.arange(len(PROMPT) + len(RESPONSE) - 1).view(1, -1))

    def test_teachers_never_inherit_rollout_routing(self) -> None:
        # 行为:Teacher pack 丢弃 rollout routed experts(教师模型自行路由)。
        state = _state()
        state.routed_experts = torch.zeros(5, 2, 2, dtype=torch.long)
        batch = _batch([state])

        (pack,) = list(
            batch.iter_chunks(
                [(0,)],
                PackSpec(need_visual=False, need_routed_experts=False, device="cpu"),
            )
        )

        assert pack.seq_ctx.rollout_routed_experts is None

    def test_plain_text_teacher_accepts_multimodal_student_batch(self) -> None:
        # 行为:纯文本 Teacher 消费含像素 Ray Ref 的 Student batch 时不触发任何解析。
        from unittest.mock import patch

        import ray

        ref = ray.ObjectRef.from_random()
        state = _state({"pixel_values": [ref]})
        state.set_training_fields(
            input_ids=PROMPT + RESPONSE,
            labels=[-100] * len(PROMPT) + RESPONSE,
            logprobs=None,
        )
        batch = _batch([state])
        spec = PackSpec.from_model_cfg(Qwen3Dense4BConfig(), device="cpu")

        with patch("xtuner.v1.rl.trainer.train_batch.ray.get") as mock_ray_get:
            (pack,) = list(batch.iter_chunks([(0,)], spec))

        mock_ray_get.assert_not_called()
        assert pack.seq_ctx.pixel_values is None
