"""Learning-rate and repeated-update scheduling helpers."""

from __future__ import annotations

import math

import torch

from xtuner.v1.config.optim import LRConfig


def warmup_steps(lr_cfg: LRConfig, total_steps: int) -> int:
    """Return the number of warmup updates for a schedule.

    Args:
        lr_cfg (LRConfig): Learning-rate configuration.
        total_steps (int): Total scheduler steps of the horizon.

    Returns:
        int: Warmup updates applied before the schedule body starts.
    """
    steps = int(lr_cfg.warmup_ratio * total_steps) if lr_cfg.warmup_ratio < 1 else int(lr_cfg.warmup_ratio)
    return min(steps, total_steps)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    lr_cfg: LRConfig,
    total_steps: int,
) -> torch.optim.lr_scheduler.LRScheduler:
    """Build a LambdaLR scheduler for a training engine.

    ``warmup_ratio < 1`` is a fraction of ``total_steps``. A value of 1 or
    greater is an absolute warmup update count.
    """
    if total_steps <= 0:
        raise ValueError(f"scheduler total_steps must be positive, got {total_steps}")
    warmup = warmup_steps(lr_cfg, total_steps)
    base_lr = float(optimizer.defaults["lr"])
    min_factor = float(lr_cfg.lr_min) / base_lr if base_lr > 0 else 1.0

    def lr_factor(step: int) -> float:
        if warmup > 0 and step < warmup:
            return max(step, 1) / warmup
        if lr_cfg.lr_type == "constant":
            return 1.0
        progress = min(max((step - warmup) / max(total_steps - warmup, 1), 0.0), 1.0)
        if lr_cfg.lr_type == "linear":
            return 1.0 - progress * (1.0 - min_factor)
        if lr_cfg.lr_type == "cosine":
            return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * progress))
        raise ValueError(f"Unsupported lr type: {lr_cfg.lr_type}")

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)


def rates_at(scheduler: torch.optim.lr_scheduler.LambdaLR, step: int) -> list[float]:
    """Return the learning rate each parameter group prescribes at ``step``.

    Args:
        scheduler (torch.optim.lr_scheduler.LambdaLR): Scheduler built by :func:`build_lr_scheduler`.
        step (int): Scheduler step, the number of updates already made.

    Returns:
        list[float]: Learning rate per parameter group at that step.
    """
    return [
        float(base_lr) * float(lr_lambda(step)) for base_lr, lr_lambda in zip(scheduler.base_lrs, scheduler.lr_lambdas)
    ]


def partition_indices(indices: list[int], max_updates: int) -> list[list[int]]:
    """Split ``indices`` into at most ``max_updates`` contiguous chunks."""
    if not indices:
        return []
    if max_updates <= 0:
        raise ValueError(f"max_updates must be positive, got {max_updates}")
    num_updates = min(len(indices), max_updates)
    quotient, remainder = divmod(len(indices), num_updates)
    chunks = []
    offset = 0
    for chunk_index in range(num_updates):
        chunk_size = quotient + int(chunk_index < remainder)
        chunks.append(indices[offset : offset + chunk_size])
        offset += chunk_size
    return chunks


def pass_order(num_batches: int, rollout_idx: int, pass_index: int, seed: int) -> list[int]:
    """Keep the first pass in pack order and shuffle later passes."""
    if num_batches <= 0:
        return []
    if pass_index == 0:
        return list(range(num_batches))
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed) + rollout_idx * 1_000_003 + pass_index)
    return torch.randperm(num_batches, generator=generator).tolist()
