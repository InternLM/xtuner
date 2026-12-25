# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 native token_types in rollout metadata, packed training inputs and teacher contexts.

TestRolloutTokenTypesToTrainBatch:
    test_token_types_survive_materialize_and_cat_with_text_and_padding  prompt-only / 含工具图整行 token_types 经 TrainBatch.pack 与 SequenceContext.cat 补 -1 到 v41_image_markers 并派生 ModalityId mm_token_type_ids
    test_reject_misaligned_token_types  非 (1, prompt_len) / (1, full_len) 的 token_types 在 get_train_seq_ctx 与 TrainBatch 构建时均被拒收
    test_existing_mm_token_type_ids_not_overwritten  已显式提供 mm_token_type_ids 时不被 token_types 覆盖，且不修改源 numpy 数组
TestV41MarkersTeacherContext:
    test_teacher_keeps_or_strips_v41_image_markers  VLM 教师保留 markers 与 mm_token_type_ids，纯文本教师剥离 v41_image_markers 且不修改 student
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    TEXT,
    V41ImageMarkersExtra,
)
from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch, get_train_seq_ctx


def _make_train_batch(states: list[RolloutState], pack_max_length: int) -> TrainBatch:
    batch = TrainBatch(
        states,
        RankPlan(global_indices=tuple(range(len(states))), steps=(tuple(range(len(states))),)),
        {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": False},
        DistillationTrainerAdapter(None),
        pack_max_length=pack_max_length,
        model_cfg=cast(Any, SimpleNamespace()),
        teacher_loss_keys=[],
        distillation_config=None,
    )
    batch.set_advantages([1.0] * len(states))
    return batch


def _rollout_state(prompt: list[int], response: list[int], token_types: np.ndarray | None) -> RolloutState:
    state = RolloutState(
        message=[],
        prompt_ids=prompt,
        response_ids=response,
        extra_fields={"train_prompt_ids": prompt},
        mm_info={"token_types": token_types} if token_types is not None else None,
    )
    state.set_training_fields(input_ids=prompt + response, labels=[-100] * len(prompt) + response, logprobs=None)
    return state


def _packed_markers(seq_ctx: SequenceContext) -> torch.Tensor:
    extra = seq_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
    assert extra is not None
    return extra.markers


class TestRolloutTokenTypesToTrainBatch:
    """验证 rollout ``MultimodalInfo['token_types']`` 到打包训练 ``SequenceContext`` 的完整通路。"""

    @pytest.mark.parametrize("full_sequence", [False, True])
    def test_token_types_survive_materialize_and_cat_with_text_and_padding(self, full_sequence: bool) -> None:
        # prompt-only 元数据以 TEXT(-1) 补齐响应区；含工具图的整行元数据保留响应区图像角色；混入纯文本样本与 pack padding 段都补 -1。
        prompt = [10, 99, 99, 99, 99, 11]
        roles = [TEXT, IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END, TEXT]
        if full_sequence:
            # 工具结果在响应段再带一张图：角色为 [-1, 0, 1, 2, 3, -1] 接 [-1, 0, 1, 2, 3, -1]
            response = [20, 98, 99, 100, 97, 21, 22]
            roles = roles + [TEXT, IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END, TEXT]
        else:
            response = [20, 21, 22]
        array = np.asarray([roles], dtype=np.int64)
        vision_state = _rollout_state(prompt, response, array)
        text_state = _rollout_state([30, 31, 32], [40, 41], None)

        pack_max_length = 32
        batch = _make_train_batch([vision_state, text_state], pack_max_length=pack_max_length)
        ctx = batch.pack((0, 1), PackSpec(need_visual=True, need_routed_experts=False, device="cpu")).seq_ctx

        length = (len(prompt) + len(response)) - 1  # TrainBatch 已丢弃最后一个输入 token
        expected_first = roles + [TEXT] * (length - len(roles)) if not full_sequence else roles
        assert len(expected_first) == length

        text_input_len = len([30, 31, 32, 40, 41]) - 1
        expected_markers = expected_first + [TEXT] * text_input_len
        expected_markers = expected_markers + [TEXT] * (pack_max_length - len(expected_markers))

        markers = _packed_markers(ctx)
        assert ctx.input_ids is not None and markers.shape == ctx.input_ids.shape == (1, pack_max_length)
        assert markers.tolist() == [expected_markers]
        extra = ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert extra is not None and extra.raw_markers is None

        assert ctx.mm_token_type_ids is not None and ctx.mm_token_type_ids.shape == (1, pack_max_length)
        assert ctx.mm_token_type_ids.tolist() == [[int(v != TEXT) for v in expected_markers]]
        assert set(ctx.mm_token_type_ids.unique().tolist()) <= {int(ModalityId.TEXT), int(ModalityId.IMAGE)}
        if full_sequence:
            # 响应区的第二张图（索引 >= prompt 长度）确实带图像角色而非全 TEXT
            assert any(v != TEXT for v in markers[0, len(prompt) :].tolist())
        np.testing.assert_array_equal(array, [roles])

    @pytest.mark.parametrize("shape", [(6,), (1, 5), (1, 9), (2, 6)])
    def test_reject_misaligned_token_types(self, shape: tuple[int, ...]) -> None:
        # 训练输入长 8（prompt_length=6）时，token_types 只接受 (1, 6) 或 (1, 8)，其余形状直接 ValueError。
        bad = np.zeros(shape, dtype=np.int64)
        with pytest.raises(ValueError, match="token_types shape"):
            get_train_seq_ctx(
                cast(torch.LongTensor, torch.arange(8).view(1, -1)),
                multimodal_train_info={"token_types": bad},
                prompt_length=6,
            )

        state = _rollout_state([10, 11, 12, 13, 14, 15], [20, 21], bad)
        with pytest.raises(ValueError, match="token_types shape"):
            _make_train_batch([state], pack_max_length=16)

    def test_existing_mm_token_type_ids_not_overwritten(self) -> None:
        # 显式给了 mm_token_type_ids 时保持原值（兼容 GLM 0/1/2），token_types 仍进入 v41_image_markers，且源 numpy 不被改写。
        raw = np.asarray([[-1, 0, 1, 2, 3, -1]], dtype=np.int64)
        mm = torch.tensor([[0, 1, 2, 2, 0, 0]], dtype=torch.long)
        seq_ctx = get_train_seq_ctx(
            cast(torch.LongTensor, torch.arange(8).view(1, -1)),
            multimodal_train_info={"token_types": raw, "mm_token_type_ids": mm.numpy()},
            prompt_length=6,
        )
        assert torch.equal(_packed_markers(seq_ctx), torch.tensor([[-1, 0, 1, 2, 3, -1, -1, -1]]))
        assert seq_ctx.mm_token_type_ids is not None
        assert torch.equal(seq_ctx.mm_token_type_ids, torch.cat([mm, torch.zeros(1, 2, dtype=torch.long)], dim=1))
        np.testing.assert_array_equal(raw, [[-1, 0, 1, 2, 3, -1]])


class TestV41MarkersTeacherContext:
    """验证 ``TrainBatch.pack`` 对 ``v41_image_markers`` 的视觉/纯文本教师分流。"""

    def test_teacher_keeps_or_strips_v41_image_markers(self) -> None:
        # VLM 教师完整保留 markers 与 mm_token_type_ids；纯文本教师剥离 v41_image_markers 与 mm_token_type_ids 且不改动 student。
        token_types = np.asarray([[TEXT, IMAGE_START, IMAGE]], dtype=np.int64)
        state = _rollout_state([10, 11, 12], [20, 21, 22], token_types)
        batch = _make_train_batch([state], pack_max_length=8)
        student = batch._samples[0].seq_ctx
        student_extra = student.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert student_extra is not None
        student_mm = student.mm_token_type_ids
        assert student_mm is not None and student.input_ids is not None
        assert student_extra.markers.shape == student.input_ids.shape == (1, 5)

        vl = batch.pack((0,), PackSpec(need_visual=True, need_routed_experts=False, device="cpu")).seq_ctx
        vl_extra = vl.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert vl_extra is not None
        expected_markers = torch.nn.functional.pad(student_extra.markers, (0, 3), value=TEXT)
        assert vl_extra.markers.tolist() == expected_markers.tolist()
        assert vl.mm_token_type_ids is not None
        assert vl.mm_token_type_ids.tolist() == (expected_markers != TEXT).long().tolist()

        plain = batch.pack((0,), PackSpec(need_visual=False, need_routed_experts=False, device="cpu")).seq_ctx
        assert "v41_image_markers" not in plain.extras
        assert plain.mm_token_type_ids is None and plain.pixel_values is None

        assert batch._samples[0].seq_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra) is student_extra
        assert batch._samples[0].seq_ctx.mm_token_type_ids is student_mm
