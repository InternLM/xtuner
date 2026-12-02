from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.rl.advantage.base import AdvantageEstimator
from xtuner.v1.rl.advantage.grpo import DrGRPOEstimator, GRPOEstimator


class TestGRPOAdvantage:
    @pytest.mark.parametrize("estimator", [GRPOEstimator(), DrGRPOEstimator(max_length=8)], ids=["grpo", "drgrpo"])
    def test_single_reward_has_zero_advantage(self, estimator: AdvantageEstimator) -> None:
        """A prompt group with one completion has no relative reward signal."""
        rewards = torch.tensor([1.0], device="cpu")
        group = [SimpleNamespace(response_ids=[1, 2])]

        torch.testing.assert_close(estimator.compute(rewards, group), torch.zeros_like(rewards))

    @pytest.mark.parametrize("estimator", [GRPOEstimator(), DrGRPOEstimator(max_length=8)], ids=["grpo", "drgrpo"])
    def test_empty_group_returns_empty_advantages(self, estimator: AdvantageEstimator) -> None:
        """An empty reward group returns an empty tensor without NaNs."""
        rewards = torch.tensor([], dtype=torch.float32, device="cpu")

        result = estimator.compute(rewards, [])
        assert result.shape == rewards.shape
        assert not torch.isnan(result).any()
