"""Complete-turn admission barrier for cross-weight-update rollout.

Healthy requests remain active until their response and trace finish. A known forwarding timeout can release its local
lease while its backend and session remain pending until ordinary offload. Unknown failures still block the barrier.

Admission accounting follows matrix72c/sandbox_rl before fd76fba, src/sandbox_rl/agents/request_gate.py.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator
from uuid import uuid4


FORWARD_TIMEOUT = "forward_timeout"


class ModelSettlementError(RuntimeError):
    """Base error for an unsettled model session that blocks grading and
    training."""


class PendingBackendError(ModelSettlementError):
    """The session's previous request still needs backend stop confirmation."""


class SessionSettlementTimeoutError(ModelSettlementError):
    """Model session settlement did not drain within its budget."""


class SessionRetiredError(RuntimeError):
    """A late or queued request belongs to an already retired Attempt."""


@dataclass(frozen=True)
class SettlementReceipt:
    """Evidence of local completion and the observed backend outcome.

    A forwarding timeout completes the local HTTP attempt while backend execution may still be in progress.

    Args:
        backend_ended (bool): The backend finished execution (or provably never started it).
        outcome (str): Human-readable terminal outcome used by logs and errors.
    """

    backend_ended: bool
    outcome: str


@dataclass
class RequestLease:
    """Identity and publication version of one admitted generation request.

    Args:
        request_id (str): Server-issued response id, also written to the trace and the HTTP response.
        session_id (str): Agent session that owns this request.
        epoch (int): Admission epoch the request was admitted under.
        model_step (int): Rollout model version serving this request.
        settlement (SettlementReceipt | None): Terminal evidence, set after the response is fully handled.
    """

    request_id: str
    session_id: str
    epoch: int
    model_step: int
    settlement: SettlementReceipt | None = None
    headers_sent: bool = False


class RequestGate:
    """One SessionServer's admission state machine.

    Args:
        wait_timeout (float): Maximum time an admitted request may wait for the gate to reopen.
        initially_open (bool): Whether the gate accepts requests before the first publication.
    """

    def __init__(self, *, wait_timeout: float, initially_open: bool = True):
        if wait_timeout <= 0:
            raise ValueError("wait_timeout must be positive")
        self.wait_timeout = wait_timeout
        self._condition = asyncio.Condition()
        self._open = initially_open
        self._closed = False
        self._suspended = False
        self._epoch = 0
        self._installed_epoch = 0
        self._model_step = 0
        self._active: dict[str, RequestLease] = {}
        self._active_tasks: dict[str, asyncio.Task] = {}
        self._failures: dict[str, str] = {}
        self._pending_backend: dict[str, str] = {}  # Session ID -> original request ID.
        self._retired_sessions: set[str] = set()

    @property
    def is_closed(self) -> bool:
        """Whether admission is permanently retired for this server."""
        return self._closed

    def snapshot(self) -> dict[str, Any]:
        return dict(
            open=self._open,
            closed=self._closed,
            epoch=self._epoch,
            model_step=self._model_step,
            active=list(self._active),
            failures=dict(self._failures),
            pending_backend=dict(self._pending_backend),
        )

    async def close(self) -> None:
        """Permanently close admission and release parked waiters without
        draining."""
        async with self._condition:
            self._open = False
            self._closed = True
            self._suspended = False
            tasks = [task for task in self._active_tasks.values() if task is not None and not task.done()]
            self._condition.notify_all()
        current = asyncio.current_task()
        for task in tasks:
            if task is not current:
                task.cancel()

    @asynccontextmanager
    async def request(self, session_id: str) -> AsyncIterator[RequestLease]:
        async with self._condition:
            try:
                await asyncio.wait_for(
                    self._condition.wait_for(
                        lambda: self._open
                        or self._closed
                        or bool(self._failures)
                        or session_id in self._pending_backend
                        or session_id in self._retired_sessions
                    ),
                    timeout=self.wait_timeout,
                )
            except asyncio.TimeoutError:
                raise TimeoutError(f"Request admission timed out after {self.wait_timeout}s") from None
            if self._closed or session_id in self._retired_sessions:
                raise SessionRetiredError(f"Agent session is retired: {session_id}")
            if self._failures:
                raise RuntimeError(f"Request barrier failed: {self._failures}")
            if session_id in self._pending_backend:
                raise PendingBackendError(f"Session {session_id} has a request awaiting backend offload")
            if any(lease.session_id == session_id for lease in self._active.values()):
                raise RuntimeError("Concurrent generation in the same session is unsupported")
            lease = RequestLease("chatcmpl-" + uuid4().hex, session_id, self._epoch, self._model_step)
            self._active[lease.request_id] = lease
            task = asyncio.current_task()
            if task is not None:
                self._active_tasks[lease.request_id] = task
        try:
            yield lease
        finally:
            async with self._condition:
                self._active_tasks.pop(lease.request_id, None)
                receipt = lease.settlement
                if self._closed:
                    # Training is shutting down: release the aborted lease without poisoning failures,
                    # but retain pending_backend when backend stop is unconfirmed so late grading stays blocked.
                    if receipt is None or not receipt.backend_ended:
                        self._pending_backend[lease.session_id] = lease.request_id
                    self._active.pop(lease.request_id, None)
                elif receipt is None or not (receipt.backend_ended or receipt.outcome == FORWARD_TIMEOUT):
                    # 没有本地终态回执或后端停止证据时，保留 lease 并阻止 drain。
                    self._open = False
                    self._failures[lease.request_id] = "backend_or_trace_unsettled"
                else:
                    if not receipt.backend_ended:
                        # 已知转发超时结束了本地 I/O，原请求由普通 offload 确认。
                        self._pending_backend[lease.session_id] = lease.request_id
                    self._active.pop(lease.request_id)
                self._condition.notify_all()

    async def confirm_offload(self, epoch: int) -> None:
        """Acknowledge successful worker offload for this sealed, drained
        epoch."""
        async with self._condition:
            if self._open or epoch != self._epoch or self._active or self._failures:
                raise RuntimeError("Offload confirmation requires the drained current barrier")
            self._pending_backend.clear()
            self._condition.notify_all()

    def _failed_request_for(self, session_id: str) -> tuple[str, str] | None:
        for lease in self._active.values():
            if lease.session_id == session_id and (reason := self._failures.get(lease.request_id)) is not None:
                return lease.request_id, reason
        return None

    async def finish_agent_session(self, session_id: str, timeout: float) -> None:
        """Retire admission and certify that the session has no unsettled
        request."""
        try:
            async with asyncio.timeout(timeout) as scope:
                async with self._condition:
                    self._retired_sessions.add(session_id)
                    self._condition.notify_all()
                    if self._suspended:
                        current = asyncio.current_task()
                        for lease in self._active.values():
                            task = self._active_tasks.get(lease.request_id)
                            if (
                                lease.session_id == session_id
                                and task is not None
                                and task is not current
                                and not task.done()
                            ):
                                task.cancel()
                    await self._condition.wait_for(
                        lambda: self._closed
                        or session_id in self._pending_backend
                        or self._failed_request_for(session_id) is not None
                        or not any(lease.session_id == session_id for lease in self._active.values())
                    )
                    if self._closed:
                        if session_id in self._pending_backend or any(
                            lease.session_id == session_id for lease in self._active.values()
                        ):
                            # 关门中止不等待在途或待确认请求结清，必须阻止放行快照与私有验分。
                            raise ModelSettlementError(
                                f"MODEL_UNSETTLED: session {session_id} gate closed before settlement"
                            )
                        return
                    if failed := self._failed_request_for(session_id):
                        request_id, reason = failed
                        # 未知后端或 trace 故障已投毒门控，不可降级为单条结算超时。
                        raise RuntimeError(
                            f"MODEL_UNSETTLED: session {session_id}, request {request_id} failed: {reason}"
                        )
                    if pending_request_id := self._pending_backend.get(session_id):
                        # 本地转发已结束，后端尚未获证。共卡 offload 需要本批先返回，因此立即阻止判分。
                        raise PendingBackendError(
                            f"MODEL_UNSETTLED: session {session_id}, request {pending_request_id} awaits ordinary offload"
                        )
        except TimeoutError:
            if not scope.expired():
                raise
            raise SessionSettlementTimeoutError(f"MODEL_UNSETTLED: session {session_id} did not drain") from None

    def is_session_retired(self, session_id: str) -> bool:
        return session_id in self._retired_sessions

    async def seal(self, epoch: int, *, allow_suspended: bool = False) -> dict[str, Any]:
        async with self._condition:
            if self._closed:
                raise RuntimeError("Cannot seal a closed request gate")
            if epoch < self._epoch:
                raise ValueError("Stale barrier epoch")
            if epoch == self._epoch and self._open:
                raise ValueError("A reopened epoch cannot be sealed again")
            self._open = False
            self._epoch = epoch
            self._suspended = allow_suspended
            if allow_suspended:
                current = asyncio.current_task()
                for lease in self._active.values():
                    task = self._active_tasks.get(lease.request_id)
                    if (
                        lease.session_id in self._retired_sessions
                        and task is not None
                        and task is not current
                        and not task.done()
                    ):
                        task.cancel()
            return self.snapshot()

    async def drain(self, timeout: float) -> dict[str, Any]:
        async with self._condition:
            if self._open:
                raise RuntimeError("Seal admission before draining")
            try:
                await asyncio.wait_for(
                    self._condition.wait_for(lambda: not self._active or self._closed or bool(self._failures)),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                # TODO(timeout-reconciliation): A drain wait timeout is not proof of an unsafe request. Today it
                # writes a permanent "barrier" failure, so install/reopen and the whole run fail even if the admitted
                # requests settle later. Keep the gate sealed and the topology frozen, keep waiting in the same
                # barrier, and only fail on confirmed unsettled requests or backend failures. Never replay POST or
                # clear a real failure. (See the PR #2297 review discussion on drain semantics.)
                self._failures["barrier"] = "drain_timeout"
                self._condition.notify_all()
                raise TimeoutError(f"Request drain timed out after {timeout}s") from None
            if self._closed:
                raise RuntimeError("Request gate closed before drain completed")
            if self._failures:
                raise RuntimeError(f"Unsettled requests prevent weight update: {self._failures}")
            return self.snapshot()

    async def install_version(self, epoch: int, model_step: int) -> None:
        async with self._condition:
            if self._open:
                raise RuntimeError("Version publication requires the gate to be sealed")
            if epoch != self._epoch:
                raise RuntimeError("Barrier epoch mismatch")
            if (
                (self._active and not self._suspended)
                or self._failures
                or (self._pending_backend and not self._suspended)
            ):
                raise RuntimeError("Barrier has unsettled or failed requests")
            if model_step < self._model_step:
                raise ValueError("Model versions cannot move backwards")
            if self._installed_epoch == epoch and model_step != self._model_step:
                raise ValueError("Conflicting version for installed epoch")
            self._model_step = model_step
            self._installed_epoch = epoch

    async def reopen(self, epoch: int) -> None:
        async with self._condition:
            if self._closed:
                raise RuntimeError("Cannot reopen a closed request gate")
            if epoch != self._epoch:
                raise RuntimeError("Barrier epoch mismatch")
            if self._installed_epoch != epoch:
                raise RuntimeError("Cannot reopen an uninstalled barrier")
            if (
                (self._active and not self._suspended)
                or self._failures
                or (self._pending_backend and not self._suspended)
            ):
                raise RuntimeError("Cannot reopen a barrier with unsettled or failed requests")
            self._open = True
            self._suspended = False
            self._condition.notify_all()
