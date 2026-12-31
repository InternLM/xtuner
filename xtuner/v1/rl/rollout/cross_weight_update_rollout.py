"""Data contracts for rollout requests spanning model weight updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal


if TYPE_CHECKING:
    from .worker_registry import WorkerSnapshot

RequestBarrierPhase = Literal["sealing", "paused", "offloading", "offloaded", "weights_loaded", "ready"]


@dataclass(frozen=True)
class CrossWeightUpdateRolloutConfig:
    """Keep live Agent rollouts running across model weight updates.

    In ``drain`` mode, admitted LLM requests settle before switching weights; in
    ``suspend`` mode, in-flight requests stay open across an engine sleep and
    resume under the new weights. Live Agent/tool state is not serialized in
    checkpoints.

    Args:
        wait_timeout (float): Maximum time an LLM request may wait for admission to reopen.
        freeze_timeout (float): Budget for freezing topology and for the install/resume/reopen control batch.
        drain_timeout (float): Maximum time to wait for already admitted requests to settle.
        partial_rollout_mode (str): How live generations cross a weight update. ``drain`` settles complete turns;
            ``suspend`` keeps request frames alive across an engine sleep. ``suspend`` currently requires colocated
            deployment with the LMDeploy PyTorch backend (without ``weight_version`` KV cache retention / Mooncake
            Store reuse across weight updates), ``sync_weights_interval == 1``, and all tasks routed through
            ``SessionServer`` via ``TrialAgentLoopConfig`` in train mode (``SingleTurnAgentLoop``, legacy
            non-settling loops, and mixed tasks are not supported).
    """

    wait_timeout: float = 7200
    freeze_timeout: float = 30
    drain_timeout: float = 3900
    partial_rollout_mode: Literal["drain", "suspend"] = "drain"

    # TODO(timeout-reconciliation): wait_timeout bounds only per-request admission (a timeout fails that Agent
    # request, not training). freeze_timeout currently bounds both individual pause stages and the shared
    # install/resume/reopen batch, and a drain timeout becomes a permanent barrier failure. Future work should split
    # these budgets and keep waiting/observing inside the same sealed barrier instead of terminating training on a
    # wait timeout. (PR #2297 review.)

    def __post_init__(self) -> None:
        for name in ("wait_timeout", "freeze_timeout", "drain_timeout"):
            if getattr(self, name) <= 0:
                raise ValueError(f"CrossWeightUpdateRolloutConfig.{name} must be positive")
        if self.partial_rollout_mode not in ("drain", "suspend"):
            raise ValueError(
                "CrossWeightUpdateRolloutConfig.partial_rollout_mode must be drain or suspend; "
                f"got {self.partial_rollout_mode!r}"
            )


@dataclass
class RequestBarrier:
    """Frozen worker cohort and the lifecycle of one sealed rollout epoch."""

    epoch: int
    workers: tuple[WorkerSnapshot, ...]
    servers: tuple[Any, ...]
    phase: RequestBarrierPhase = "sealing"
    pending_backend: bool = False
    allow_suspended: bool = False
    loaded_policy_version: int | None = None
