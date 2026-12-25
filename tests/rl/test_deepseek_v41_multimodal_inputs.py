# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek image roles in rollout metadata, packed training inputs and teacher contexts."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.distillation.train_teacher_manager import TrainTeacherManager
from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch, get_train_seq_ctx


@pytest.mark.parametrize("full_sequence", [False, True])
def test_vision_roles_survive_rollout_and_packing(full_sequence: bool) -> None:
    # The training input omits the last response token. A tool result may add another image.
    prompt = [10, 99, 99, 99, 99, 11]
    response = [20, 99, 99, 99, 99, 21, 22] if full_sequence else [20, 21, 22]
    roles = [-1, 0, 1, 2, 3, -1] + ([-1, 0, 1, 2, 3, -1] if full_sequence else [])
    array = np.asarray([roles], dtype=np.int64)
    state = RolloutState(
        message=[],
        prompt_ids=[10, 99, 11],
        response_ids=response,
        extra_fields={"train_prompt_ids": prompt},
        mm_info={"token_types": array},
    )
    state.set_training_fields(input_ids=prompt + response, labels=[-100] * len(prompt) + response, logprobs=None)
    batch = TrainBatch(
        [state],
        RankPlan(global_indices=(0,), steps=(((0,),),)),
        {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": False},
        DistillationTrainerAdapter(None),
        pack_max_length=16,
        model_cfg=SimpleNamespace(),
        teacher_loss_keys=[],
        distillation_config=None,
    )
    batch.set_advantages([1.0])
    ctx = batch.materialize((0,)).full_data["seq_ctx"]
    assert ctx.mm_token_type_ids is None
    assert ctx.token_types.tolist() == [roles + [-1] * (16 - len(roles))]
    np.testing.assert_array_equal(array, [roles])


@pytest.mark.parametrize("shape", [(6,), (1, 5), (1, 9), (2, 6)])
def test_reject_misaligned_token_types(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="token_types shape"):
        get_train_seq_ctx(
            torch.arange(8).view(1, -1), multimodal_train_info={"token_types": np.zeros(shape)}, prompt_length=6
        )


def test_teacher_keeps_or_drops_both_views_of_deepseek_types() -> None:
    types = torch.tensor([[-1, 0, 1, 2, 3, -1]])
    ctx = SequenceContext.from_input_ids((torch.arange(3).view(1, -1),), device="cpu")
    student = ctx.copy(token_types=types[:, 3:], raw_token_types=types, shard_start=3, shard_size=3)
    vl = TrainTeacherManager.construct_teacher_seq_ctx(student, is_composed=True)
    plain = TrainTeacherManager.construct_teacher_seq_ctx(student, is_composed=False)
    assert vl.token_types is student.token_types and vl.raw_token_types is types
    assert plain.token_types is None and plain.raw_token_types is None
    assert student.raw_token_types is types
