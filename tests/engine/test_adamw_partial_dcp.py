"""Sharded AdamW resume.

TestAdamWPartialDCP
    test_sharded_resume_matches_continuous_updates: 保存不推进 AdamW，恢复后首次更新与连续训练一致。
"""

from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.tensor import DeviceMesh, DTensor, Shard, distribute_tensor

from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.optim import AdamW


def _build_engine(mesh: DeviceMesh) -> TrainEngine:
    engine = TrainEngine.__new__(TrainEngine)
    model = nn.Linear(4, 4)
    for name, param in model.named_parameters():
        weight = torch.arange(param.numel(), dtype=torch.float32).reshape(param.shape)
        setattr(model, name, nn.Parameter(distribute_tensor(weight, mesh, [Shard(0)])))
    engine.model = model  # type: ignore[assignment]
    engine.model_cfg = SimpleNamespace(dcp_ignore_frozen_params=True)  # type: ignore[assignment]
    engine.has_freeze_params = False
    engine.optimizer = AdamW(model.parameters(), lr=0.1)
    return engine


def _sharded_resume(rank: int, root: Path) -> None:
    dist.init_process_group(
        "gloo", init_method=(root / "rdzv").as_uri(), rank=rank, world_size=2, timeout=timedelta(seconds=60)
    )
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        for partial in (True, False):
            original, restored = _build_engine(mesh), _build_engine(mesh)
            weight, bias = original.model.parameters()
            if partial:
                weight.grad = torch.ones_like(weight)
                original.optimizer.step()
                original.optimizer.zero_grad(set_to_none=True)
            checkpoint = root / ("partial" if partial else "empty")
            with patch("xtuner.v1.engine.train_engine.profile_time_and_memory", lambda _: nullcontext()):
                original.save_dcp(checkpoint)
                assert bias not in original.optimizer.state
                assert (weight in original.optimizer.state) == partial
                restored.load_dcp(checkpoint)

            for engine in (original, restored):
                for p in engine.model.parameters():
                    p.grad = torch.full_like(p, rank + 1.0)
                engine.optimizer.step()
            for p, q in zip(original.model.parameters(), restored.model.parameters(), strict=True):
                assert torch.equal(p.to_local(), q.to_local())
                expected, actual = original.optimizer.state[p], restored.optimizer.state[q]
                assert actual["step"] == expected["step"] == (2 if partial and p is weight else 1)
                for key in ("exp_avg", "exp_avg_sq"):
                    assert isinstance(actual[key], DTensor) and actual[key].placements == (Shard(0),)
                    assert torch.equal(actual[key].to_local(), expected[key].to_local())
    finally:
        dist.destroy_process_group()


class TestAdamWPartialDCP:
    """Sharded AdamW checkpoints before all parameters have received gradients."""

    def test_sharded_resume_matches_continuous_updates(self, tmp_path: Path) -> None:
        # 分别在只有权重更新过和完全未更新时保存，恢复后再同时更新权重与偏置。
        torch.multiprocessing.spawn(_sharded_resume, args=(tmp_path,), nprocs=2)
