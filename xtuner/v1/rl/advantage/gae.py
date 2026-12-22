"""Generalized advantage estimation for PPO.

A trajectory reward is placed on its last controllable action. ``cu_seq_lens``
resets the recursion at trajectory boundaries, and observation tokens are skipped.
"""

from __future__ import annotations

from typing import Any, Literal, Sequence, cast

import numpy as np
import torch

from xtuner.v1.data_proto.rl_data import RolloutState

from .base import TokenAdvantageEstimator


def terminal_rewards(
    reward_scores: torch.Tensor,
    action_mask: torch.Tensor,
    cu_seq_lens: torch.Tensor,
) -> torch.Tensor:
    """Place each trajectory reward on its last controllable action."""
    if action_mask.ndim != 1:
        raise ValueError(f"action_mask must have shape [T], got {action_mask.shape}")
    flat_mask = action_mask.bool()
    boundaries = [int(value) for value in cu_seq_lens.detach().cpu().tolist()]
    flat_scores = reward_scores.reshape(-1).to(device=flat_mask.device, dtype=torch.float32)
    if flat_scores.numel() != len(boundaries) - 1:
        raise ValueError(
            f"reward_scores must contain one value per trajectory, got {flat_scores.numel()} for "
            f"{len(boundaries) - 1} trajectories"
        )

    flat_rewards = torch.zeros(flat_mask.shape, dtype=torch.float32, device=flat_mask.device)

    for sample_idx, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        action_indices = torch.nonzero(flat_mask[start:end], as_tuple=False).flatten()
        if action_indices.numel() == 0:
            if flat_scores[sample_idx].item() == 0.0:
                continue
            raise ValueError(f"Trajectory {sample_idx} has no controllable action token but has a non-zero reward.")
        terminal_idx = start + int(action_indices[-1].item())
        flat_rewards[terminal_idx] = flat_scores[sample_idx]
    return flat_rewards


def action_gae(
    old_values: torch.Tensor,
    token_rewards: torch.Tensor,
    action_mask: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
    length_adaptive_alpha: float | None = None,
) -> torch.Tensor:
    """Compute GAE on controllable actions, resetting at ``cu_seq_lens``.

    When ``length_adaptive_alpha`` is set, the per-trajectory lambda becomes
    ``clamp(1 - 1 / (alpha * action_length), 0, 1)`` instead of ``gae_lambda``.
    """
    if old_values.ndim != 1 or old_values.shape != token_rewards.shape or old_values.shape != action_mask.shape:
        raise ValueError(
            "old_values, token_rewards, and action_mask must have shape [T] and match, got "
            f"{old_values.shape}, {token_rewards.shape}, and {action_mask.shape}"
        )

    # NumPy float32 scalars preserve the original rounding while avoiding per-token Tensor dispatch.
    flat_values = old_values.detach().float().cpu().numpy()
    flat_rewards = token_rewards.detach().to(dtype=torch.float32).cpu().numpy()
    flat_mask = action_mask.detach().cpu().numpy().astype(bool)
    boundaries = [int(value) for value in cu_seq_lens.detach().cpu().tolist()]
    flat_advantages = np.zeros_like(flat_values, dtype=np.float32)

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        action_indices = np.flatnonzero(flat_mask[start:end]) + start
        if action_indices.size == 0:
            continue
        next_value = np.float32(0.0)
        next_advantage = np.float32(0.0)
        trajectory_lambda = gae_lambda
        if length_adaptive_alpha is not None:
            action_length = int(action_indices.size)
            trajectory_lambda = max(0.0, min(1.0, 1.0 - 1.0 / (length_adaptive_alpha * action_length)))
        for action_idx in action_indices[::-1]:
            delta = flat_rewards[action_idx] + gamma * next_value - flat_values[action_idx]
            advantage = delta + gamma * trajectory_lambda * next_advantage
            flat_advantages[action_idx] = advantage
            next_value = flat_values[action_idx]
            next_advantage = advantage

    return torch.from_numpy(flat_advantages).to(old_values.device)


def normalize_with_moments(
    advantages: Sequence[torch.Tensor],
    masks: Sequence[torch.Tensor],
    moments: torch.Tensor,
) -> list[torch.Tensor]:
    """Standardize actor advantages with pre-aggregated global moments.

    The worker accumulates per-replica moments and all-reduces them, then hands the
    aggregated ``moments`` here so the normalization math lives with the estimator.
    Critic returns are left unchanged. Masked positions become zero.

    Args:
        advantages (Sequence[torch.Tensor]): Per-sample actor advantage tensors.
        masks (Sequence[torch.Tensor]): Per-sample supervised-token masks with
            shapes matching ``advantages``.
        moments (torch.Tensor): Aggregated tensor of ``[sum, square_sum, count]``
            over kept tokens.

    Returns:
        list[torch.Tensor]: Normalized advantage tensors; masked positions are zero.
    """
    count = moments[2]
    if float(count.item()) <= 0:
        # No supervised token anywhere in the batch: skip normalization and leave the
        # advantages as produced by the GAE pass (matches the previous worker behavior).
        return list(advantages)
    mean = moments[0] / count
    variance = torch.clamp(moments[1] / count - mean.square(), min=0.0)
    scale = (variance.sqrt() + 1e-8).float()
    mean_value = mean.float()
    return [
        torch.where(
            mask,
            (advantage.float() - mean_value) / scale,
            torch.zeros_like(advantage.float()),
        )
        for advantage, mask in zip(advantages, masks)
    ]


class GAEEstimator(TokenAdvantageEstimator):
    """Token GAE with one discount for actor advantage and critic return."""

    def __init__(
        self,
        gae_gamma: float = 1.0,
        gae_lambda: float = 0.95,
        reward_scope: Literal["segment", "session"] = "segment",
        normalize_actor_advantage: bool = True,
    ) -> None:
        self.gae_gamma = gae_gamma
        self.gae_lambda = gae_lambda
        self.reward_scope = self.validate_reward_scope(reward_scope)
        self.normalize_actor_advantage = normalize_actor_advantage

    def compute_segment_gae(
        self,
        values: torch.Tensor,
        scores: torch.Tensor,
        mask: torch.Tensor,
        cu_seq_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return actor advantages and critic returns for one packed batch.

        Args:
            values (torch.Tensor): Flattened critic values of shape ``[T]``.
            scores (torch.Tensor): One reward score per packed trajectory.
            mask (torch.Tensor): Flattened action mask of shape ``[T]``.
            cu_seq_lens (torch.Tensor): Cumulative sequence lengths marking
                trajectory boundaries.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Actor advantages and critic
                returns, both of shape ``[T]``.
        """
        frozen_values = values.detach().float()
        rewards = terminal_rewards(scores, mask, cu_seq_lens).to(frozen_values.device)
        advantages = action_gae(
            frozen_values,
            rewards,
            mask,
            cu_seq_lens,
            gamma=self.gae_gamma,
            gae_lambda=self.gae_lambda,
        )
        critic_returns = torch.where(
            mask.to(frozen_values.device).bool(),
            advantages + frozen_values,
            0.0,
        )
        return advantages.detach(), critic_returns.detach()


class DecoupledGAEEstimator(TokenAdvantageEstimator):
    """Token GAE with independent actor and critic discount parameters.

    Decoupled GAE as proposed in `VAPO: Efficient and Reliable Reinforcement Learning
    for Advanced Reasoning Tasks <https://arxiv.org/abs/2504.05118>`_.

    The actor advantage recursion uses ``(actor_gamma, actor_lambda)`` and the critic
    TD(lambda) return recursion uses ``(critic_gamma, critic_lambda)``; defaults follow
    the paper (actor lambda 0.95, critic lambda 1.0). ``actor_length_adaptive_alpha``
    implements the paper's Length-Adaptive GAE, replacing the actor lambda with a
    per-trajectory ``clamp(1 - 1 / (alpha * action_length), 0, 1)``.
    ``actor_positive_scale``/``actor_negative_scale`` rescale positive and non-positive
    actor advantages before normalization.
    """

    def __init__(
        self,
        normalize_actor_advantage: bool = True,
        actor_gamma: float = 1.0,
        actor_lambda: float = 0.95,
        critic_gamma: float = 1.0,
        critic_lambda: float = 1.0,
        actor_length_adaptive_alpha: float | None = None,
        actor_positive_scale: float = 1.0,
        actor_negative_scale: float = 1.0,
        reward_scope: Literal["segment", "session"] = "segment",
    ) -> None:
        self.reward_scope = self.validate_reward_scope(reward_scope)
        self.normalize_actor_advantage = normalize_actor_advantage
        self.actor_gamma = actor_gamma
        self.actor_lambda = actor_lambda
        self.critic_gamma = critic_gamma
        self.critic_lambda = critic_lambda
        self.actor_length_adaptive_alpha = actor_length_adaptive_alpha
        self.actor_positive_scale = actor_positive_scale
        self.actor_negative_scale = actor_negative_scale

    def compute_segment_gae(
        self,
        values: torch.Tensor,
        scores: torch.Tensor,
        mask: torch.Tensor,
        cu_seq_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return decoupled actor advantages and critic returns for one packed
        batch.

        Args:
            values (torch.Tensor): Flattened critic values of shape ``[T]``.
            scores (torch.Tensor): One reward score per packed trajectory.
            mask (torch.Tensor): Flattened action mask of shape ``[T]``.
            cu_seq_lens (torch.Tensor): Cumulative sequence lengths marking
                trajectory boundaries.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Actor advantages and critic
                returns, both of shape ``[T]``.
        """
        frozen_values = values.detach().float()
        rewards = terminal_rewards(scores, mask, cu_seq_lens).to(frozen_values.device)
        actor_advantages = action_gae(
            frozen_values,
            rewards,
            mask,
            cu_seq_lens,
            gamma=self.actor_gamma,
            gae_lambda=self.actor_lambda,
            length_adaptive_alpha=self.actor_length_adaptive_alpha,
        )
        actor_advantages = torch.where(
            actor_advantages > 0,
            actor_advantages * self.actor_positive_scale,
            actor_advantages * self.actor_negative_scale,
        )
        critic_advantages = action_gae(
            frozen_values,
            rewards,
            mask,
            cu_seq_lens,
            gamma=self.critic_gamma,
            gae_lambda=self.critic_lambda,
        )
        critic_returns = torch.where(
            mask.to(frozen_values.device).bool(),
            critic_advantages + frozen_values,
            0.0,
        )
        return actor_advantages.detach(), critic_returns.detach()


def session_token_targets(
    estimator: TokenAdvantageEstimator,
    states: Sequence[RolloutState],
    full_values: Sequence[torch.Tensor],
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Compute session-grouped PPO targets from full per-sample values.

    Segments sharing a session are concatenated in ``segment_index`` order and the
    session reward is placed on its last controllable action. Upstream callers
    must provide chronologically indexed, non-branching linear trajectories per
    ``session_id`` (multi-segment sessions require unique non-negative
    ``segment_index`` values and disjoint ``request_ids``). Results are split back
    into the original sample order, and actor advantages are normalized once over
    the whole batch when ``estimator.normalize_actor_advantage`` is enabled.
    Critic returns stay unnormalized.

    Args:
        estimator (TokenAdvantageEstimator): Token-level advantage estimator
            (e.g. ``GAEEstimator`` or ``DecoupledGAEEstimator``) with session
            scope.
        states (Sequence[RolloutState]): Flat rollout states in training order.
        full_values (Sequence[torch.Tensor]): One full value row per state.

    Returns:
        tuple[list[torch.Tensor], list[torch.Tensor]]: Per-sample advantage and
        return rows, both 1D CPU tensors.
    """
    if len(states) != len(full_values):
        raise ValueError(f"states and values must have the same length, got {len(states)} and {len(full_values)}")
    if not states:
        return [], []
    masks = [
        torch.as_tensor(state.labels[1:], dtype=torch.int64).ne(-100)
        if state.labels is not None
        else torch.empty(0, dtype=torch.bool)
        for state in states
    ]
    for state, values, mask in zip(states, full_values, masks):
        if values.numel() != mask.numel():
            raise ValueError(
                f"shifted label length {mask.numel()} does not match value length {values.numel()}: "
                f"rollout_id={state.rollout_id}"
            )

    groups: dict[Any, list[int]] = {}
    for index, state in enumerate(states):
        if state.session_id is not None:
            key: tuple[str, Any] = ("session", state.session_id)
        elif state.rollout_id is not None:
            key = ("rollout", state.rollout_id)
        else:
            key = ("index", index)
        groups.setdefault(key, []).append(index)

    advantages: list[torch.Tensor | None] = [None] * len(states)
    returns: list[torch.Tensor | None] = [None] * len(states)
    for members in groups.values():
        ordered = _order_linear_session_members(states, members)
        widths = [full_values[index].numel() for index in ordered]
        values = torch.cat([full_values[index].flatten().float().cpu() for index in ordered])
        mask = torch.cat([masks[index] for index in ordered])
        reward = 0.0
        for index in reversed(ordered):
            sample_reward = states[index].reward
            if sample_reward is not None and "score" in sample_reward:
                reward = float(sample_reward["score"])
                break
        sample_advantages, sample_returns = estimator.compute_segment_gae(
            values,
            torch.tensor([reward], dtype=torch.float32),
            mask,
            torch.tensor([0, values.numel()], dtype=torch.int32),
        )
        for index, advantage, ret in zip(
            ordered,
            sample_advantages.split(widths),
            sample_returns.split(widths),
        ):
            advantages[index] = advantage
            returns[index] = ret

    resolved_advantages = [cast(torch.Tensor, value) for value in advantages]
    resolved_returns = [cast(torch.Tensor, value) for value in returns]
    if estimator.normalize_actor_advantage:
        valid = torch.cat([advantage[mask] for advantage, mask in zip(resolved_advantages, masks)]).double()
        moments = torch.stack((valid.sum(), valid.square().sum(), valid.new_tensor(float(valid.numel()))))
        resolved_advantages = normalize_with_moments(resolved_advantages, masks, moments)
    return (
        [advantage.masked_fill(~mask, 0.0) for advantage, mask in zip(resolved_advantages, masks)],
        resolved_returns,
    )


def _segment_request_ids(state: RolloutState) -> set[str]:
    raw_request_ids = state.extra_fields.get("request_ids")
    if raw_request_ids is None:
        return set()
    if not isinstance(raw_request_ids, (list, tuple)) or any(
        not isinstance(rid, str) or not rid for rid in raw_request_ids
    ):
        raise ValueError(
            "extra_fields['request_ids'] must be a list or tuple of non-empty strings when provided, "
            f"got {raw_request_ids!r}"
        )
    return set(raw_request_ids)


def _order_linear_session_members(states: Sequence[RolloutState], members: list[int]) -> list[int]:
    if len(members) == 1:
        state = states[members[0]]
        _segment_index(state)
        _segment_request_ids(state)
        return list(members)

    seen_request_ids: set[str] = set()
    for index in members:
        segment_request_ids = _segment_request_ids(states[index])
        if seen_request_ids & segment_request_ids:
            raise ValueError(
                "Branching multi-leaf sessions with shared request_ids are unsupported; "
                "reward_scope='session' requires a single linear trajectory per session_id."
            )
        seen_request_ids.update(segment_request_ids)

    indexed_members = [(index, _segment_index(states[index])) for index in members]
    if any(seg_idx is None for _, seg_idx in indexed_members):
        raise ValueError(
            "Multi-segment sessions require an explicit segment_index on every segment; "
            "reward_scope='session' requires consistent segment ordering per session_id."
        )
    explicit_indices = [cast(int, seg_idx) for _, seg_idx in indexed_members]
    if len(explicit_indices) != len(set(explicit_indices)):
        raise ValueError(
            "Duplicate segment_index within one session is unsupported; "
            "reward_scope='session' requires a single linear trajectory per session_id."
        )
    return [index for _, index in sorted((cast(int, seg_idx), index) for index, seg_idx in indexed_members)]


def _segment_index(state: RolloutState) -> int | None:
    meta = state.train_meta
    if meta is not None and meta.segment_index is not None:
        raw: Any = meta.segment_index
    else:
        raw = state.extra_fields.get("agent_trace_segment_index")
        if raw is None:
            return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"segment_index must be a non-negative int, got {raw!r}")
    return raw
