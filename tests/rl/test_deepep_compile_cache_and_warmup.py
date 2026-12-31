"""CPU coverage for critic first-step warmup and barrier synchronization."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from xtuner.v1.model.compose.qwen3_vl import Qwen3VLDense4BConfig
from xtuner.v1.model.dense.qwen3 import Qwen3Dense0P6BConfig
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.critic_worker import CriticWorker
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch


@pytest.mark.parametrize("use_3d_position_ids", [False, True])
def test_first_value_collection_warms_up_before_real_packs(monkeypatch, use_3d_position_ids):
    critic = CriticWorker.__new__(CriticWorker)
    critic.sp_mesh = SimpleNamespace(size=lambda: 1)
    critic.device = torch.device("cpu")
    critic.config = SimpleNamespace(
        model_cfg=Qwen3VLDense4BConfig() if use_3d_position_ids else Qwen3Dense0P6BConfig()
    )
    calls = []

    def model(*, seq_ctx, loss_ctx):
        calls.append((seq_ctx.input_ids.shape, seq_ctx.position_ids.shape))
        return SimpleNamespace(logits=torch.zeros(1, seq_ctx.input_ids.shape[1], 1))

    critic.engine = SimpleNamespace(model=model, _maybe_precompute_float8_dynamic_scale_for_fsdp=Mock())
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "barrier", lambda: calls.append("barrier"))
    batch = TrainBatch(
        [],
        RankPlan(global_indices=(), steps=(((),),)),
        {
            "rollout_idx": 0,
            "use_3d_position_ids": use_3d_position_ids,
            "pack_loss_keys": [],
            "has_routed_experts": False,
        },
        DistillationTrainerAdapter(None),
        pack_max_length=16,
        model_cfg=Qwen3VLDense4BConfig() if use_3d_position_ids else Qwen3Dense0P6BConfig(),
        teacher_loss_keys=[],
        distillation_config=None,
    )

    critic.collect_values(batch, return_values=False)
    critic.collect_values(batch, return_values=False)

    positions = (3, 1, 16) if use_3d_position_ids else (1, 16)
    assert calls == [((1, 16), positions), "barrier", ((1, 16), positions), ((1, 16), positions)]

    failure = RuntimeError("critic forward failed")
    critic.engine.model = Mock(side_effect=failure)
    with pytest.raises(RuntimeError) as caught:
        critic.collect_values(batch, return_values=False)
    assert caught.value is failure
