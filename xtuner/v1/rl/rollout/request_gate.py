"""Complete-turn admission barrier for cross-weight-update rollout.

Healthy requests remain active until their response and trace finish. A known forwarding timeout can release its local
lease while its backend and session remain pending until ordinary offload. Unknown failures still block the barrier.

Settlement of an expected-unsettled session is a value receipt, not an exception: only an unrecoverable fault (a
poisoned gate, a dead actor or caller cancellation) travels as an exception. Admission accounting follows
matrix72c/sandbox_rl before fd76fba, src/sandbox_rl/agents/request_gate.py.
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Literal, Sequence
from uuid import uuid4


FORWARD_TIMEOUT = "forward_timeout"

SettlementState = Literal["settled", "pending_offload", "gate_closed", "drain_timeout"]

# 多入口汇总优先级；第 3 层硬故障直接抛异常，不进入该表。
_SETTLEMENT_SEVERITY: dict[SettlementState, int] = {
    "settled": 0,
    "pending_offload": 1,
    "gate_closed": 2,
    "drain_timeout": 3,
}


class RequestGatePoisonedError(RuntimeError):
    """An unknown backend or trace failure permanently poisoned the gate."""


class PendingBackendError(RuntimeError):
    """The session's previous request still needs backend stop confirmation."""


class SessionRetiredError(RuntimeError):
    """A late or queued request belongs to an already retired Attempt."""


@dataclass(frozen=True)
class SettlementStatus:
    """One session's settlement receipt, carried back as a value.

    Args:
        state (SettlementState): Observed settlement outcome.
        detail (str): Human-readable explanation used by logs and the caller's Failure.
    """

    state: SettlementState
    detail: str = ""

    @property
    def is_settled(self) -> bool:
        return self.state == "settled"


def merge_settlement_statuses(statuses: Sequence[SettlementStatus]) -> SettlementStatus:
    """Merge receipts from every SessionServer entrypoint, keeping the most
    severe one."""
    return max(statuses, key=lambda status: _SETTLEMENT_SEVERITY[status.state], default=SettlementStatus("settled"))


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
        self._epoch = 0
        self._installed_epoch = 0
        self._model_step = 0
        self._active: dict[str, RequestLease] = {}
        self._failures: dict[str, str] = {}
        # 语义分离：只记“已知转发超时、等待常规 offload 确认”的会话。
        self._pending_backend: dict[str, str] = {}
        # 语义分离：只记“关门中止时后端停止尚未获证”的会话，绝不放行私有验分。
        self._aborted_on_close: dict[str, str] = {}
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
            aborted_on_close=dict(self._aborted_on_close),
        )

    def is_retired(self, session_id: str) -> bool:
        """Whether settlement already retired this session."""
        return session_id in self._retired_sessions

    async def close(self) -> None:
        """Permanently close admission and release parked waiters without
        draining."""
        async with self._condition:
            self._open = False
            self._closed = True
            self._condition.notify_all()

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
                raise RequestGatePoisonedError(f"Request barrier failed: {self._failures}")
            if session_id in self._pending_backend:
                raise PendingBackendError(f"Session {session_id} has a request awaiting backend offload")
            if self._has_active(session_id):
                raise RuntimeError("Concurrent generation in the same session is unsupported")
            lease = RequestLease("chatcmpl-" + uuid4().hex, session_id, self._epoch, self._model_step)
            self._active[lease.request_id] = lease
        try:
            yield lease
        finally:
            async with self._condition:
                receipt = lease.settlement
                if self._closed:
                    # Training is shutting down: release the aborted lease without poisoning failures,
                    # but retain aborted_on_close when backend stop is unconfirmed so late grading stays blocked.
                    if receipt is None or not receipt.backend_ended:
                        self._aborted_on_close[lease.session_id] = lease.request_id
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
            self._aborted_on_close.clear()
            self._condition.notify_all()

    def _failed_request_for(self, session_id: str) -> tuple[str, str] | None:
        for lease in self._active.values():
            if lease.session_id == session_id and (reason := self._failures.get(lease.request_id)) is not None:
                return lease.request_id, reason
        return None

    def _has_active(self, session_id: str) -> bool:
        return any(lease.session_id == session_id for lease in self._active.values())

    async def finish_agent_session(self, session_id: str, timeout: float) -> SettlementStatus:
        """Retire admission and report the session's settlement receipt.

        Expected unsettled outcomes return a value so an individual Attempt degrades without a cross-process exception
        chain; only a poisoned gate raises. The verdict order is fixed: poisoned > closed > pending offload > settled.

        Args:
            session_id (str): Agent session to retire.
            timeout (float): Maximum time to wait for the original lease to drain.

        Returns:
            SettlementStatus: Observed settlement outcome for this session.
        """
        try:
            async with asyncio.timeout(timeout) as scope:
                async with self._condition:
                    self._retired_sessions.add(session_id)
                    self._condition.notify_all()
                    await self._condition.wait_for(
                        lambda: self._failed_request_for(session_id) is not None
                        or self._closed
                        or session_id in self._pending_backend
                        or session_id in self._aborted_on_close
                        or not self._has_active(session_id)
                    )
                    # 裁决序 1（第 3 层硬故障）：已投毒优先于关门态，绝不降级为单条未决。
                    if failed := self._failed_request_for(session_id):
                        request_id, reason = failed
                        raise RequestGatePoisonedError(
                            f"MODEL_UNSETTLED: session {session_id}, request {request_id} failed: {reason}"
                        )
                    # 裁决序 2（第 1 层预期未决）：关门中止且仍有在途或未获证请求，阻止放行私有验分。
                    if self._closed and (
                        session_id in self._aborted_on_close
                        or session_id in self._pending_backend
                        or self._has_active(session_id)
                    ):
                        return SettlementStatus(
                            "gate_closed", f"MODEL_UNSETTLED: session {session_id} gate closed before settlement"
                        )
                    # 裁决序 3（第 1 层预期未决）：本地转发已超时，后端停止等待常规 offload 确认。
                    if pending_request_id := self._pending_backend.get(session_id):
                        return SettlementStatus(
                            "pending_offload",
                            f"MODEL_UNSETTLED: session {session_id}, request {pending_request_id} awaits offload",
                        )
                    # 裁决序 4：无任何在途或未获证请求，确认结清。
                    return SettlementStatus("settled")
        except TimeoutError:
            if not scope.expired():
                raise
            # 路由与门控确已退休，仅本会话原有请求在预算内未排空 → 第 2 层候选回执。
            return SettlementStatus("drain_timeout", f"MODEL_UNSETTLED: session {session_id} did not drain")

    async def seal(self, epoch: int) -> None:
        async with self._condition:
            if self._closed:
                raise RuntimeError("Cannot seal a closed request gate")
            if epoch < self._epoch:
                raise ValueError("Stale barrier epoch")
            if epoch == self._epoch and self._open:
                raise ValueError("A reopened epoch cannot be sealed again")
            self._open = False
            self._epoch = epoch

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
            if self._active or self._failures or self._pending_backend:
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
            if self._active or self._failures or self._pending_backend:
                raise RuntimeError("Cannot reopen a barrier with unsettled or failed requests")
            self._open = True
            self._condition.notify_all()
