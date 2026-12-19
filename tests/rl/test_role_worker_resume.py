"""A role resumes a checkpoint saved by fewer ranks: a rank without saved state keeps its seeded one."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from xtuner.v1.rl.trainer.role_worker import RoleWorker
from xtuner.v1.rl.trainer.train_batch import TrainBatch
from xtuner.v1.rl.trainer.worker import WorkerLogItem
from xtuner.v1.train.trainer import LoadCheckpointConfig


class _Role(RoleWorker):
    def fit(self, batch: TrainBatch) -> WorkerLogItem:
        raise NotImplementedError


def _save_dcp(weights_dir: Path, **_: object) -> None:
    # The engine writes the DCP tree, which the resume finds through its metadata file.
    weights_dir.mkdir(parents=True, exist_ok=True)
    (weights_dir / ".metadata").touch()


def _role(rank: int) -> _Role:
    role = _Role.__new__(_Role)
    role.rank = rank
    role._global_train_step = 97
    role.lr_scheduler = None
    role.logger = Mock()
    role.engine = Mock()
    role.engine.save_dcp.side_effect = _save_dcp
    return role


def _saved_by(ranks: int, path: Path) -> list[torch.Tensor]:
    states = []
    for rank in range(ranks):
        torch.manual_seed(100 + rank)
        states.append(torch.get_rng_state())
        _role(rank).save(path)
    return states


class TestRoleWorkerResume:
    def test_rank_saved_in_the_checkpoint_restores_its_rng_state(self, tmp_path: Path) -> None:
        path = tmp_path / "actor"
        states = _saved_by(2, path)
        torch.manual_seed(7)
        role = _role(rank=1)
        role.resume(path, LoadCheckpointConfig())
        assert torch.equal(torch.get_rng_state(), states[1])
        assert role._global_train_step == 97
        role.engine.load_dcp.assert_called_once()

    def test_rank_beyond_the_saved_ones_keeps_its_seeded_rng_state(self, tmp_path: Path) -> None:
        path = tmp_path / "actor"
        _saved_by(2, path)
        torch.manual_seed(7)
        seeded = torch.get_rng_state()
        role = _role(rank=3)
        role.resume(path, LoadCheckpointConfig())
        assert torch.equal(torch.get_rng_state(), seeded)
        assert role._global_train_step == 97
        role.engine.load_dcp.assert_called_once()

    def test_role_without_a_checkpoint_still_fails(self, tmp_path: Path) -> None:
        role = _role(rank=0)
        with pytest.raises(FileNotFoundError, match="no DCP metadata"):
            role.resume(tmp_path / "actor", LoadCheckpointConfig())
        role.engine.load_dcp.assert_not_called()
