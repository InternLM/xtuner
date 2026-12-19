from typing import Any

import torch

from xtuner.v1.rl.advantage.base import AdvantageEstimator


class GRPOEstimator(AdvantageEstimator):
    """Group Relative Policy Optimization (GRPO) advantage estimator. https://arxiv.org/abs/2402.03300

    Centers rewards within each prompt group. By default, the advantage for
    completion i is::

        adv_i = (reward_i - mean(rewards)) / (std(rewards) + eps)

    Args:
        eps (float): Small constant for numerical stability. Default 1e-8.
        normalize_by_std (bool): Set to False to only subtract the group mean.
    """

    def __init__(self, eps: float = 1e-8, normalize_by_std: bool = True) -> None:
        self.eps = eps
        self.normalize_by_std = normalize_by_std

    def compute(self, rewards: torch.Tensor, group: list[Any]) -> torch.Tensor:
        if rewards.numel() <= 1:
            return torch.zeros_like(rewards)
        centered = rewards - rewards.mean()
        if self.normalize_by_std:
            return centered / (rewards.std() + self.eps)
        return centered

    def __repr__(self) -> str:
        return f"GRPOEstimator(eps={self.eps}, normalize_by_std={self.normalize_by_std})"


class DrGRPOEstimator(AdvantageEstimator):
    """DrGRPO advantage estimator. https://arxiv.org/abs/2503.20783

    Similar to GRPO but scales advantages by the response length relative to a
    max length. Longer responses contribute more
    to the gradient.

    For a group of K completions::

        adv_i = (reward_i - mean(rewards)) / std * len_i / max_length

    Args:
        max_length (float): Reference response length for scaling. Default 32768.
        eps (float): Small constant for numerical stability. Default 1e-8.
    """

    def __init__(self, max_length: float, eps: float = 1e-8) -> None:
        self.max_length = max_length
        self.eps = eps

    def compute(self, rewards: torch.Tensor, group: list[Any]) -> torch.Tensor:
        if rewards.numel() <= 1:
            return torch.zeros_like(rewards)
        mean = rewards.mean()
        std = rewards.std() + self.eps
        z = (rewards - mean) / std

        lengths = torch.tensor(
            [_response_len(data) for data in group],
            dtype=torch.float32,
            device=rewards.device,
        )
        return z * lengths / self.max_length

    def __repr__(self) -> str:
        return f"DrGRPOEstimator(max_length={self.max_length}, eps={self.eps})"


def _response_len(data: Any) -> int:
    if hasattr(data, "response_ids"):
        return len(data.response_ids or [])
    return len(data.env.rollout.response_ids or [])
