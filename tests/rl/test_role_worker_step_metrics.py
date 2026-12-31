"""Role step metrics are sampled before the optimizer step clears the gradients.

TestStepMetrics
    test_role_metrics_see_the_step_s_gradients: 角色指标读到的是本步的梯度，不是清空后的
"""

from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from xtuner.v1.engine.train_engine import TrainEngine
from xtuner.v1.optim import AdamW
from xtuner.v1.rl.trainer import role_worker as role_worker_mod
from xtuner.v1.rl.trainer.role_worker import RoleWorker


class _Model(nn.Module):
    """A step reaches ``reached`` only; ``unreached`` keeps ``grad is None``, like a parameter the loss never saw."""

    def __init__(self) -> None:
        super().__init__()
        self.reached = nn.Linear(2, 1)
        self.unreached = nn.Linear(2, 1)

    def trainable_parameters(self) -> list[tuple[str, nn.Parameter]]:
        return [(name, p) for name, p in self.named_parameters() if p.requires_grad]

    def scale_and_reduce_grad(self) -> None:
        pass

    def cal_grad_norm(self, grads: list[torch.Tensor], dtype: torch.dtype = torch.float32) -> Any:
        return torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])), {"cpu": grads}


class _Role(RoleWorker):
    role_name = "actor"

    def fit(self, batch: Any) -> Any:
        raise NotImplementedError

    def _extra_step_metrics(self) -> dict[str, float]:
        tracked = [p for _, p in self.engine.model.trainable_parameters()]
        return {"coverage": sum(p.grad is not None for p in tracked) / len(tracked)}


def _role() -> tuple[_Role, _Model]:
    model = _Model()
    engine = TrainEngine.__new__(TrainEngine)
    engine.model = model  # type: ignore[assignment]
    engine.has_freeze_params = False
    engine.model_cfg = SimpleNamespace(dcp_ignore_frozen_params=True)  # type: ignore[assignment]
    engine.optimizer = AdamW(model.parameters(), lr=0.1)
    engine.optim_cfg = SimpleNamespace(max_grad_norm=1.0, skip_grad_norm_threshold=None)  # type: ignore[assignment]

    def train_step(data_batches: list) -> dict:
        model.reached(torch.ones(1, 2)).sum().backward()
        return {"logs_info": {}, "extra_info": SimpleNamespace(get=lambda: {})}

    engine.train_step = train_step  # type: ignore[method-assign]

    role = _Role.__new__(_Role)
    role.engine = engine
    role.device = torch.device("cpu")
    role.rank = 0
    role.logger = Mock()
    role.loss_cfg = None
    role._global_train_step = 0
    role.lr_scheduler = None
    return role, model


@pytest.fixture(autouse=True)
def _cpu_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(role_worker_mod, "DEVICE_MODULE", Mock())
    monkeypatch.setattr(role_worker_mod, "get_device_memory_stats", lambda **_: {})


class TestStepMetrics:
    """Role metrics that read gradients are sampled before the optimizer clears them."""

    def test_role_metrics_see_the_step_s_gradients(self) -> None:
        role, model = _role()
        log = role._train_update([])
        # The optimizer cleared the gradients after its step; the metric still reports the step's.
        assert all(p.grad is None for p in model.parameters())
        assert log["coverage"] == 0.5
