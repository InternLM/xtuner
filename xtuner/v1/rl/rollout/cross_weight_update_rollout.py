"""Data contracts for rollout requests spanning model weight updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CrossWeightUpdateRolloutConfig:
    """Keep live Agent rollouts running across model weight updates.

    Admitted LLM requests settle before switching weights; later requests may use
    the new version. Live Agent/tool state is not serialized in checkpoints.

    Args:
        wait_timeout (float): Maximum time an LLM request may wait for admission to reopen.
        freeze_timeout (float): Budget for each freeze stage and the shared install/resume/reopen slot.
        drain_timeout (float): Budget for admitted requests, plus freeze_timeout for their control RPCs.
    """

    wait_timeout: float = 7200
    freeze_timeout: float = 30
    drain_timeout: float = 3900

    def __post_init__(self) -> None:
        for name in ("wait_timeout", "freeze_timeout", "drain_timeout"):
            if getattr(self, name) <= 0:
                raise ValueError(f"CrossWeightUpdateRolloutConfig.{name} must be positive")


@dataclass(frozen=True)
class RequestBarrier:
    """Fixed entrypoint snapshot that a pause sealed.

    Args:
        epoch (int): Monotonic admission epoch.
        topology: Active worker actor, backend URL and session URL tuples captured under the freeze.
        servers: SessionServer actor handles for the frozen entrypoints.
    """

    epoch: int
    topology: tuple[tuple[Any, str, str | None], ...]
    servers: tuple[Any, ...]
