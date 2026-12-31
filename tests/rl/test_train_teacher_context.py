"""Teacher packs preserve the composed model's visual contract.

Covered behavior:
- TestTrainTeacherContext
    - test_composed_teacher_keeps_visuals_and_mrope_positions: 组合 Teacher 保留像素、模态标记与 3D MRoPE 位置
    - test_plain_text_teacher_rebuilds_2d_positions_for_text_samples: 纯文本样本清理冗余元数据并重建 2D 位置
    - test_teachers_never_inherit_rollout_routing: Teacher pack 永不继承 rollout routed experts
    - test_plain_text_teacher_rejects_multimodal_student_batch_without_ray_get: 非视觉 Teacher 在解析前拒绝像素
    - test_pack_spec_strips_deepstack_and_visual_extras_by_need_visual: Pack 按 need_visual 剥离 DeepStack 与视觉 extra
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import ClassVar, cast

import numpy as np
import pytest
import torch
from torch.distributed.device_mesh import DeviceMesh
from typing_extensions import Self

from xtuner.v1.data_proto import DeepStackExtra, SequenceContext
from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.model.qwen3 import Qwen3Dense4BConfig
from xtuner.v1.model.qwen3_vl import Qwen3VLDense4BConfig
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


class _RawVisualExtra:
    """最小原始视觉 ContextExtra，用于验证 ``is_visual`` 剥离契约。"""

    is_visual: ClassVar[bool] = True
    __slots__ = ("marker",)

    def __init__(self, marker: torch.Tensor) -> None:
        self.marker = marker

    def to(self, device: torch.device | str) -> Self:
        return type(self)(self.marker.to(device))

    def split_sp(self, sp_mesh: DeviceMesh, *, pad_len: int) -> Self:
        return self

    def to_broadcast_payload(self) -> dict[str, object]:
        return {"marker": self.marker}

    @classmethod
    def from_broadcast_payload(cls, payload: Mapping[str, object]) -> Self:
        return cls(cast(torch.Tensor, payload["marker"]))

    @classmethod
    def cat(cls, extras: Sequence[Self], seq_ctxs: Sequence[SequenceContext]) -> Self:
        return cls(torch.cat([e.marker for e in extras], dim=0))


class _MarkerExtra(_RawVisualExtra):
    is_visual: ClassVar[bool] = False


class TestTrainTeacherContext:
    """Teacher PackSpec 从 Teacher model_cfg 推导视觉与位置布局的公开行为。"""

    def test_composed_teacher_keeps_visuals_and_mrope_positions(self) -> None:
        # 行为:组合 Teacher 的 pack 保留像素/网格/模态标记,并沿用 Student 的 3D MRoPE 位置布局。
        batch = _batch([_state(_mm_info(), use_3d=True)], use_3d=True)
        spec = PackSpec.from_model_cfg(Qwen3VLDense4BConfig(), position_layout="mrope_3d", device="cpu")

        (pack,) = list(batch.iter_packs([(0,)], spec))

        seq_ctx = pack.seq_ctx
        torch.testing.assert_close(seq_ctx.pixel_values, torch.full((4, 3), 10.0))
        torch.testing.assert_close(seq_ctx.pixel_values_videos, torch.full((8, 3), 20.0))
        assert seq_ctx.mm_token_type_ids.tolist() == [[0, 1, 0, 0]]
        assert seq_ctx.position_ids.shape == (3, 1, len(PROMPT) + len(RESPONSE) - 1)

    @pytest.mark.parametrize("teacher_cfg", [Qwen3Dense4BConfig(), Qwen3VLDense4BConfig(only_llm_forward=True)])
    def test_plain_text_teacher_rebuilds_2d_positions_for_text_samples(self, teacher_cfg) -> None:
        # 混合 VLM Student batch 的纯文本样本没有像素；非视觉 Teacher 仅清理冗余元数据并重建 2D 位置。
        batch = _batch([_state(use_3d=True)], use_3d=True)
        spec = PackSpec.from_model_cfg(teacher_cfg, position_layout="mrope_3d", device="cpu")
        assert not spec.need_visual
        assert spec.position_layout == "2d"

        (pack,) = list(batch.iter_packs([(0,)], spec))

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
            batch.iter_packs(
                [(0,)],
                PackSpec(need_visual=False, need_routed_experts=False, device="cpu"),
            )
        )

        assert pack.seq_ctx.rollout_routed_experts is None

    def test_plain_text_teacher_rejects_multimodal_student_batch_without_ray_get(self) -> None:
        # 非视觉 Teacher 收到真实像素是配置错误；必须在任何 ray.get 之前 fail-fast。
        from unittest.mock import patch

        import ray

        ref = ray.ObjectRef.from_random()
        state = _state({"pixel_values": [ref]})
        batch = _batch([state])
        spec = PackSpec.from_model_cfg(Qwen3Dense4BConfig(), device="cpu")

        with (
            patch("xtuner.v1.rl.trainer.train_batch.ray.get") as mock_ray_get,
            pytest.raises(ValueError, match="plain-text or only_llm_forward"),
        ):
            list(batch.iter_packs([(0,)], spec))

        mock_ray_get.assert_not_called()

    def test_pack_spec_strips_deepstack_and_visual_extras_by_need_visual(self) -> None:
        # 行为:视觉与非视觉 pack 都剥离 DeepStack，仅非视觉 consumer 额外剥离 is_visual extra，且不改写源 sample。
        def _with_extras(state: RolloutState) -> tuple[TrainBatch, SequenceContext]:
            batch = _batch([state])
            sample_ctx = batch._samples[0].seq_ctx
            seq_len = sample_ctx.input_ids.size(-1)
            sample_ctx.extras["deepstack"] = DeepStackExtra(
                [torch.ones(1, 4)], torch.ones(1, seq_len, dtype=torch.bool)
            )
            sample_ctx.extras["raw_visual_marker"] = _RawVisualExtra(torch.ones(1, 2))
            sample_ctx.extras["text_marker"] = _MarkerExtra(torch.ones(1, 1))
            return batch, sample_ctx

        vlm_batch, vlm_sample = _with_extras(_state(_mm_info(), use_3d=True))
        vlm_pack = vlm_batch.pack(
            (0,),
            PackSpec(need_visual=True, need_routed_experts=False, position_layout="mrope_3d", device="cpu"),
        )
        assert set(vlm_pack.seq_ctx.extras) == {"raw_visual_marker", "text_marker"}
        assert set(vlm_sample.extras) == {"deepstack", "raw_visual_marker", "text_marker"}

        text_batch, text_sample = _with_extras(_state(use_3d=True))
        text_pack = text_batch.pack(
            (0,),
            PackSpec(need_visual=False, need_routed_experts=False, device="cpu"),
        )
        assert set(text_pack.seq_ctx.extras) == {"text_marker"}
        assert set(text_sample.extras) == {"deepstack", "raw_visual_marker", "text_marker"}
