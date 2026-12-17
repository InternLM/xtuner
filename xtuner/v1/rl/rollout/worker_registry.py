from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import TYPE_CHECKING, Any

from xtuner.v1.utils import get_logger


if TYPE_CHECKING:
    from xtuner.v1.rl.weight_update.data import RolloutWeightUpdateTarget

    from .rollout_topology import RolloutTopology
    from .worker import RolloutWorker, RolloutWorkerInitResult

__all__ = [
    "RolloutWorkerRegistry",
    "WorkerGroup",
    "WorkerLifecycleState",
    "WorkerSnapshot",
]

logger = get_logger()


class WorkerLifecycleState(str, Enum):
    # Can serve rollout generation and control requests.
    ACTIVE = "active"
    # Not serving rollout requests; the rollout server may still hold resources.
    INACTIVE = "inactive"
    # Server is healthy after recovery, but waiting for trainer-side weights..
    PENDING_WEIGHTS = "pending_weights"


@dataclass(frozen=True)
class WorkerSnapshot:
    """Read-only snapshot for one rollout server process."""

    # Worker rank that owns the runtime snapshot.
    rank: int
    # Ray actor handle for the rollout worker.
    actor: RolloutWorker
    # Base URL of the rollout server process.
    url: str
    # Session server URL used only by proxy/session routing.
    session_url: str | None = None
    # Whether this worker can receive rollout generation requests.
    is_request_entrypoint: bool = True
    # Current lifecycle state observed by registry and health manager.
    lifecycle_state: WorkerLifecycleState = WorkerLifecycleState.ACTIVE
    # Live SessionServer actor handle, refreshed on worker startup and restart.
    session_server: Any | None = None

    def is_active(self) -> bool:
        return self.lifecycle_state is WorkerLifecycleState.ACTIVE


@dataclass(frozen=True)
class WorkerGroup:
    # Worker ranks that share one lifecycle action.
    ranks: tuple[int, ...]
    # Runtime snapshots for registered workers in this lifecycle group.
    workers: tuple[WorkerSnapshot, ...]


class RolloutWorkerRegistry:
    """Own runtime rollout worker state and expose consistent query
    snapshots."""

    def __init__(
        self,
        *,
        rollout_topology: RolloutTopology,
    ):
        """Initialize an empty registry with the rollout topology."""
        self._rollout_topology = rollout_topology
        self._workers: dict[int, WorkerSnapshot] = {}
        self._lock = threading.RLock()

    def register_started_servers(
        self,
        *,
        init_results: Iterable[RolloutWorkerInitResult],
        workers_by_rank: Sequence[RolloutWorker],
        lifecycle_state: WorkerLifecycleState = WorkerLifecycleState.ACTIVE,
    ) -> None:
        """Register worker actors after their rollout server processes have
        started.

        workers_by_rank must be indexed by rollout worker rank; each init_result.rank is used to select the
        corresponding actor.
        """
        with self._lock:
            for init_result in init_results:
                rank = init_result.rank
                self._workers[rank] = WorkerSnapshot(
                    rank=rank,
                    actor=workers_by_rank[rank],
                    url=init_result.server_url,
                    session_url=init_result.session_url,
                    is_request_entrypoint=self._rollout_topology.is_request_entrypoint_rank(rank),
                    lifecycle_state=lifecycle_state,
                    session_server=init_result.session_server,
                )

    def refresh_session_servers(self, init_results: Iterable[RolloutWorkerInitResult]) -> None:
        """Refresh SessionServer handles after a worker restart.

        Lifecycle state is owned by the health manager, so a restart only replaces the actor handle.

        Args:
            init_results (Iterable[RolloutWorkerInitResult]): Results returned by each restarted worker.
        """
        with self._lock:
            for init_result in init_results:
                worker = self._workers.get(init_result.rank)
                if worker is not None:
                    session_url = (
                        init_result.session_url if init_result.session_url is not None else worker.session_url
                    )
                    self._workers[init_result.rank] = replace(
                        worker, session_server=init_result.session_server, session_url=session_url
                    )

    def entrypoint_session_servers(self, *, active_only: bool = False) -> tuple[Any | None, ...]:
        """Return request entrypoints' SessionServer handles in rank order.

        Control and settlement paths use these direct handles so they never queue behind the worker's default
        concurrency group.

        Args:
            active_only (bool): Restrict the snapshot to active request entrypoints.

        Returns:
            tuple[Any | None, ...]: SessionServer handles, or None for an entrypoint without one.
        """
        with self._lock:
            return tuple(
                self._workers[rank].session_server
                for rank in sorted(self._workers)
                if self._workers[rank].is_request_entrypoint and (not active_only or self._workers[rank].is_active())
            )

    def all_workers(self) -> tuple[WorkerSnapshot, ...]:
        """Return a stable rank-ordered snapshot of all registered server-
        process workers."""
        with self._lock:
            return tuple(self._workers[rank] for rank in sorted(self._workers))

    def inactive_workers(self) -> tuple[WorkerSnapshot, ...]:
        """Return registered workers that cannot currently serve rollout
        traffic."""
        with self._lock:
            return tuple(worker for worker in self.all_workers() if not worker.is_active())

    def active_workers(self) -> tuple[WorkerSnapshot, ...]:
        """Return workers whose lifecycle state is active."""
        return self.get_target_state_workers(WorkerLifecycleState.ACTIVE)

    def get_target_state_workers(self, target_state: WorkerLifecycleState) -> tuple[WorkerSnapshot, ...]:
        """Return workers matching the requested lifecycle state."""
        with self._lock:
            return tuple(worker for worker in self._workers.values() if worker.lifecycle_state is target_state)

    def get_target_state_worker_groups(self, target_state: WorkerLifecycleState) -> tuple[WorkerGroup, ...]:
        """Return lifecycle groups containing workers in the requested
        state."""
        with self._lock:
            worker_groups = self._build_worker_groups()
            matched_groups = [
                group
                for group in worker_groups.values()
                if any(worker.lifecycle_state is target_state for worker in group.workers)
            ]
            return tuple(sorted(matched_groups, key=lambda group: group.ranks))

    def active_entrypoints(self) -> tuple[WorkerSnapshot, ...]:
        """Return active workers that can receive rollout generation
        requests."""
        with self._lock:
            return tuple(
                worker for worker in self._workers.values() if worker.is_active() and worker.is_request_entrypoint
            )

    def active_entrypoint_by_rank(self, rank: int) -> WorkerSnapshot | None:
        """Return the active request entrypoint for a rank, if that rank is
        usable."""
        with self._lock:
            worker = self._workers.get(rank)
            if worker is None or not worker.is_active() or not worker.is_request_entrypoint:
                return None
            return worker

    def lifecycle_groups(self) -> tuple[tuple[int, ...], ...]:
        """Return registered lifecycle groups in rank order."""
        with self._lock:
            return tuple(sorted(self._rollout_topology.lifecycle_groups()))

    def _build_worker_groups(self) -> dict[tuple[int, ...], WorkerGroup]:
        grouped_ranks = {
            self._rollout_topology.lifecycle_group_for_server_rank(worker.rank) for worker in self._workers.values()
        }
        return {
            group_ranks: WorkerGroup(
                ranks=group_ranks,
                workers=tuple(self._workers[rank] for rank in group_ranks if rank in self._workers),
            )
            for group_ranks in grouped_ranks
        }

    def inactive_worker_groups(self) -> tuple[WorkerGroup, ...]:
        """Return lifecycle groups containing inactive workers without changing
        state."""
        with self._lock:
            worker_groups = self._build_worker_groups()
            inactive_groups = [
                group
                for group in worker_groups.values()
                if any(worker.lifecycle_state is WorkerLifecycleState.INACTIVE for worker in group.workers)
            ]
            return tuple(sorted(inactive_groups, key=lambda group: group.ranks))

    def get_inactive_groups_for_recovery(self) -> tuple[WorkerGroup, ...]:
        """Return inactive worker groups selected for recovery."""
        with self._lock:
            worker_groups = self._build_worker_groups()
            inactive_groups = [
                group
                for group in worker_groups.values()
                if any(worker.lifecycle_state is WorkerLifecycleState.INACTIVE for worker in group.workers)
            ]
            sorted_groups = tuple(sorted(inactive_groups, key=lambda group: group.ranks))
            for group in sorted_groups:
                inactive_ranks = sorted(
                    worker.rank for worker in group.workers if worker.lifecycle_state is WorkerLifecycleState.INACTIVE
                )
                logger.warning(
                    f"Selected inactive rollout worker ranks={inactive_ranks} "
                    f"in worker_group_ranks={group.ranks} for recovery."
                )
            return sorted_groups

    def mark_unhealthy_ranks(self, ranks: set[int]) -> tuple[WorkerGroup, ...]:
        """Mark every lifecycle group containing a failed rank as inactive."""
        with self._lock:
            failed_group_ranks = {
                self._rollout_topology.lifecycle_group_for_server_rank(rank) for rank in ranks if rank in self._workers
            }
            for group_ranks in failed_group_ranks:
                for rank in group_ranks:
                    worker = self._workers.get(rank)
                    if worker is not None:
                        self._workers[rank] = replace(worker, lifecycle_state=WorkerLifecycleState.INACTIVE)
            worker_groups = self._build_worker_groups()
            return tuple(
                worker_groups[group_ranks]
                for group_ranks in sorted(failed_group_ranks)
                if group_ranks in worker_groups
            )

    def set_group_recovery_result(
        self,
        group: WorkerGroup,
        *,
        recovered: bool,
    ) -> WorkerGroup:
        """Apply the final lifecycle state for a completed group recovery
        attempt and return the updated group snapshot."""
        with self._lock:
            lifecycle_state = WorkerLifecycleState.ACTIVE if recovered else WorkerLifecycleState.INACTIVE
            for rank in group.ranks:
                worker = self._workers.get(rank)
                if worker is not None:
                    self._workers[rank] = replace(worker, lifecycle_state=lifecycle_state)
            worker_groups = self._build_worker_groups()
            recorded_group = worker_groups.get(group.ranks)
            if recorded_group is None:
                raise RuntimeError(
                    f"Failed to finalize rollout worker group recovery because group_ranks={group.ranks} "
                    "is not registered."
                )
            return recorded_group

    def set_groups_state(
        self,
        groups: Iterable[WorkerGroup],
        target_state: WorkerLifecycleState,
        *,
        source_state: WorkerLifecycleState | None = None,
    ) -> tuple[WorkerGroup, ...]:
        """Move worker groups from source_state to target_state.

        If source_state is provided, only workers currently in that state are updated.
        """
        with self._lock:
            groups = tuple(groups)
            for group in groups:
                for rank in group.ranks:
                    worker = self._workers.get(rank)
                    if worker is not None and (source_state is None or worker.lifecycle_state is source_state):
                        self._workers[rank] = replace(worker, lifecycle_state=target_state)
            worker_groups = self._build_worker_groups()
            recorded_groups = []
            for group in groups:
                recorded_group = worker_groups.get(group.ranks)
                if recorded_group is None:
                    continue
                recorded_groups.append(recorded_group)
            return tuple(recorded_groups)

    def weight_update_targets(
        self,
    ) -> tuple[
        tuple[RolloutWeightUpdateTarget, ...],
        tuple[tuple[int, ...], ...],
    ]:
        """Return weight-update targets resolved with current runtime state and
        their lifecycle group ranks."""
        from xtuner.v1.rl.weight_update.data import RolloutWeightUpdateTarget

        with self._lock:
            targets: list[RolloutWeightUpdateTarget] = []
            for server in self._rollout_topology.weight_update_endpoint_processes():
                worker = self._workers.get(server.worker_rank)
                if worker is None:
                    raise RuntimeError(
                        f"Rollout weight update endpoint rank={server.worker_rank} has not been registered."
                    )
                targets.append(
                    RolloutWeightUpdateTarget(
                        endpoint_rank=server.worker_rank,
                        update_ranks=server.weight_update_ranks,
                        inference_engine_ranks=server.inference_engine_ranks,
                        server_url=worker.url,
                        lifecycle_state=worker.lifecycle_state.value,
                    )
                )
            sorted_targets = tuple(
                sorted(
                    targets,
                    key=lambda target: target.endpoint_rank,
                )
            )
            group_ranks = tuple(
                dict.fromkeys(
                    self._rollout_topology.lifecycle_group_for_server_rank(target.endpoint_rank)
                    for target in sorted_targets
                )
            )

            return sorted_targets, group_ranks
