import asyncio
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Optional
from uuid import uuid4

import numpy as np
import ray
from ray import ObjectRef as RayObjectRef

from xtuner.v1.data_proto.payload_ref import PayloadRef
from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.utils import free_object_refs
from xtuner.v1.utils import get_logger

from .storage import (
    PayloadStore,
    async_release_payload_lease,
    async_retain_payload_lease,
)


if TYPE_CHECKING:
    from .worker_registry import RolloutWorkerRegistry

logger = get_logger()

__all__ = [
    "format_response_body_preview",
    "routed_expert_row_count",
    "merge_incremental_routed_experts",
    "PartialRolloutHandler",
    "SessionRouter",
]


def format_response_body_preview(response: Any, limit: int = 512) -> str:
    try:
        body = response.text
    except Exception as e:  # pragma: no cover - response.text access normally does not fail
        return f"<unavailable: {e}>"
    if len(body) <= limit:
        return repr(body)
    return f"{body[:limit]!r}...(truncated, total_len={len(body)})"


def routed_expert_row_count(token_count: int) -> int:
    """Count routing rows for a token sequence whose last token has not run.

    Args:
        token_count (int): Number of expanded prompt and generated tokens.

    Returns:
        int: Number of tokens that have participated in model forward.
    """
    return max(token_count - 1, 0)


class SessionRouter:
    def __init__(
        self,
        registry: "RolloutWorkerRegistry",
        max_sessions: int = 10000,
        max_idle_seconds: Optional[float] = 3600.0,
    ):
        self._registry = registry
        self._max_sessions = max_sessions
        self._max_idle = max_idle_seconds

        # OrderedDict: key=session_id -> value=(worker_rank, last_used_ts)
        self._map: OrderedDict[int, tuple[int, float]] = OrderedDict()

        self._round_robin_cursor = 0
        self._lock = asyncio.Lock()
        self.logger = get_logger()

    def _now(self) -> float:
        return time.time()

    def _evict_expired(self):
        if self._max_idle is None:
            return
        now = self._now()

        to_delete = []
        for sid, (_, last_used) in self._map.items():
            if now - last_used > self._max_idle:
                to_delete.append(sid)
            else:
                break
        for sid in to_delete:
            self._map.pop(sid, None)

    def _evict_lru_to_capacity(self):
        while len(self._map) > self._max_sessions:
            self._map.popitem(last=False)

    def _choose_next_active_worker(self) -> tuple[int, Any]:
        candidates = self._registry.active_entrypoints()
        if not candidates:
            return -1, None
        worker = candidates[self._round_robin_cursor % len(candidates)]
        self._round_robin_cursor += 1
        return worker.rank, worker.actor

    async def get_worker(self, session_id: int) -> Optional[Any]:
        async with self._lock:
            self._evict_expired()

            if session_id in self._map:
                worker_rank, _ = self._map.pop(session_id)
                info = self._registry.active_entrypoint_by_rank(worker_rank)
                if info is not None:
                    self._map[session_id] = (worker_rank, self._now())
                    return info.actor

            rank, worker = self._choose_next_active_worker()
            if rank == -1:
                return None
            self._map[session_id] = (rank, self._now())
            self._evict_lru_to_capacity()
            return worker


async def _release_routed_experts_ref(
    ref: Any,
    *,
    payload_store: PayloadStore | None = None,
    lease_owner: str | None = None,
) -> None:
    if isinstance(ref, RayObjectRef):
        free_object_refs([ref])
        return
    if isinstance(ref, PayloadRef):
        if ref.backend == "ray":
            free_object_refs([ref.to_ray_object_ref()])
            return
        if lease_owner:
            await async_release_payload_lease([ref], owner_id=lease_owner, store=payload_store)
        elif payload_store is not None:
            payload_store.release(ref)


async def _resolve_routed_experts(
    routed_experts: np.ndarray | RayObjectRef | PayloadRef,
    *,
    payload_store: PayloadStore | None = None,
    lease_owner: str | None = None,
    release: bool = True,
) -> np.ndarray:
    if isinstance(routed_experts, RayObjectRef):
        routed_experts_value = await routed_experts
        if release:
            free_object_refs([routed_experts])
    elif isinstance(routed_experts, PayloadRef):
        if routed_experts.backend == "ray":
            ray_ref = routed_experts.to_ray_object_ref()
            routed_experts_value = await ray_ref
            if release:
                free_object_refs([ray_ref])
        else:
            if payload_store is None:
                raise RuntimeError("Mooncake PayloadRef requires an initialized payload_store")
            routed_experts_value = await asyncio.to_thread(payload_store.get, routed_experts)
            if release:
                await _release_routed_experts_ref(
                    routed_experts,
                    payload_store=payload_store,
                    lease_owner=lease_owner,
                )
    else:
        routed_experts_value = routed_experts
    assert routed_experts_value is not None, "routed_experts should not be empty after resolution"
    return np.asarray(routed_experts_value)


async def _store_routed_experts(
    array: np.ndarray,
    *,
    payload_store: PayloadStore | None = None,
    key: str = "",
) -> Any:
    if payload_store is None:
        return ray.put(array)
    if getattr(payload_store, "backend", "ray") == "mooncake":
        return await asyncio.to_thread(payload_store.put, array, key=key)
    return payload_store.put(array, key=key)


async def merge_incremental_routed_experts(
    history: np.ndarray | RayObjectRef | PayloadRef | None,
    current: np.ndarray | RayObjectRef | PayloadRef | None,
    *,
    start_len: int,
    total_len: int,
    payload_store: PayloadStore | None = None,
    lease_owner: str | None = None,
    key: str = "",
) -> np.ndarray | RayObjectRef | PayloadRef | None:
    """Restore full routes while keeping per-turn responses unchanged.

    Args:
        history (np.ndarray | RayObjectRef | PayloadRef | None): Previously retained rows.
        current (np.ndarray | RayObjectRef | PayloadRef | None): Full response for offset zero,
            otherwise the suffix returned by the engine.
        start_len (int): Requested number of leading rows to skip.
        total_len (int): Expected number of rows after concatenation.
        payload_store (PayloadStore | None): Store used for reading and storing external refs.
        lease_owner (str | None): Owner ID retaining external refs during incremental merges.
        key (str): Optional metadata key for newly stored merged array.

    Returns:
        np.ndarray | RayObjectRef | PayloadRef | None: Unchanged current payload for offset zero,
        or a new ref containing retained history and the returned suffix.
        Resolved input refs are released, including on length-validation failure.
    """
    if start_len == 0:
        await _release_routed_experts_ref(
            history,
            payload_store=payload_store,
            lease_owner=lease_owner,
        )
        return current
    if history is None or current is None:
        await _release_routed_experts_ref(
            current,
            payload_store=payload_store,
            lease_owner=lease_owner,
        )
        raise ValueError("Incremental R3 requires both retained history and a returned suffix")
    current_array = await _resolve_routed_experts(
        current,
        payload_store=payload_store,
        lease_owner=lease_owner,
        release=False,
    )
    history_array = await _resolve_routed_experts(
        history,
        payload_store=payload_store,
        lease_owner=lease_owner,
        release=False,
    )
    if len(history_array) != start_len or len(current_array) != total_len - start_len:
        await _release_routed_experts_ref(
            current,
            payload_store=payload_store,
            lease_owner=lease_owner,
        )
        raise ValueError("Incremental R3 length mismatch; retained history or server offset is invalid")
    concat = np.concatenate([history_array, current_array], axis=0)
    merged_ref = await _store_routed_experts(
        concat,
        payload_store=payload_store,
        key=key,
    )
    if isinstance(merged_ref, PayloadRef) and lease_owner:
        try:
            await async_retain_payload_lease([merged_ref], owner_id=lease_owner)
        except Exception:
            await _release_routed_experts_ref(merged_ref, payload_store=payload_store, lease_owner=None)
            raise
    await _release_routed_experts_ref(
        current,
        payload_store=payload_store,
        lease_owner=lease_owner,
    )
    await _release_routed_experts_ref(
        history,
        payload_store=payload_store,
        lease_owner=lease_owner,
    )
    return merged_ref


class PartialRolloutHandler:
    """Handle worker-level partial rollout continuation for one inference
    request.

    This handler only knows how to continue a single interrupted generation by reusing the previous response as the
    next engine input. Agent-loop level multi-turn rollout, including tool messages, must be handled by the agent loop
    itself.
    """

    def __init__(self, *, payload_store: PayloadStore | None = None) -> None:
        self.logger = get_logger(self.__class__.__name__)
        self.payload_store = payload_store

    def preprocess(self, rollout_state: RolloutState, max_tokens: int) -> RolloutState:
        # Set up token and length variable
        response_ids = list(rollout_state.response_ids or [])
        prompt_ids = list(rollout_state.prompt_ids or [])
        response_len = len(response_ids)
        prompt_len = len(prompt_ids)

        rollout_state.tokens = prompt_ids + response_ids  # concatenate for partial rollout continuation
        remaining_tokens = max_tokens - response_len  # compute remaining max_tokens budget
        rollout_state.sample_params = rollout_state.sample_params.copy(update={"max_tokens": remaining_tokens})

        self.logger.debug(
            f"[PartialRolloutHandler] Sample {rollout_state.rollout_id} continue rollout | Remaining tokens allowed: {remaining_tokens} | Status: {rollout_state.status} | Prompt len: {prompt_len} | Response len: {response_len} | Staleness: {rollout_state.seq_staleness} | Total tokens: {len(rollout_state.tokens)}"
        )
        return rollout_state

    async def postprocess(
        self,
        rollout_state: RolloutState,
        *,
        response: str,
        response_ids: list[int],
        logprobs: list[float],
        routed_experts: np.ndarray | RayObjectRef | PayloadRef | None,
        finish_reason: str,
        status: Status,
        prompt_tokens: int,
        completion_tokens: int,
        routed_experts_start_len: int = 0,
    ) -> RolloutState:
        """Postprocess a partial rollout using the default semantics."""
        store = getattr(self, "payload_store", None)
        lease_owner = rollout_state.routed_experts_lease_owner
        if routed_experts_start_len:
            if rollout_state.routed_experts is None:
                await _release_routed_experts_ref(
                    routed_experts,
                    payload_store=store,
                    lease_owner=lease_owner,
                )
                raise ValueError("Incremental R3 requires retained history, but routed_experts is None")
            if routed_experts_start_len != routed_expert_row_count(prompt_tokens):
                await _release_routed_experts_ref(
                    routed_experts,
                    payload_store=store,
                    lease_owner=lease_owner,
                )
                raise ValueError(
                    "Incremental R3 offset does not match the engine prompt length: "
                    f"start_len={routed_experts_start_len}, prompt_tokens={prompt_tokens}"
                )
        rollout_state.finish_reason = finish_reason
        rollout_state.status = status
        history_response = rollout_state.response or ""
        history_response_ids = list(rollout_state.response_ids or [])
        current_response_ids = list(response_ids or [])
        history_logprobs = list(rollout_state.logprobs or [])
        current_logprobs = list(logprobs or [])

        rollout_state.response = history_response + response
        rollout_state.response_ids = history_response_ids + current_response_ids
        rollout_state.logprobs = history_logprobs + current_logprobs

        history_routed_experts = rollout_state.routed_experts
        if history_routed_experts is not None and routed_experts is not None:
            routed_experts_expect_len = routed_expert_row_count(prompt_tokens + completion_tokens)
            history_routed_experts_expect_len = routed_expert_row_count(prompt_tokens)

            # case 1: 上一次 rolloutstate 有 response, 本次推理也有 response，需要对 routed experts 进行拼接
            start_time = time.perf_counter()
            history_ref = history_routed_experts
            current_ref = routed_experts
            cur_routed_experts = await _resolve_routed_experts(
                current_ref,  # type: ignore[arg-type]
                payload_store=store,
                lease_owner=lease_owner,
                release=False,
            )
            current_expect_len = routed_experts_expect_len - routed_experts_start_len
            if len(cur_routed_experts) != current_expect_len:
                await _release_routed_experts_ref(
                    current_ref,
                    payload_store=store,
                    lease_owner=lease_owner,
                )
                raise ValueError(
                    "Current routed_experts length mismatch; check server routed_experts_start_len support: "
                    f"got={len(cur_routed_experts)}, expected={current_expect_len}"
                )
            history_array = await _resolve_routed_experts(
                history_ref,  # type: ignore[arg-type]
                payload_store=store,
                lease_owner=lease_owner,
                release=False,
            )
            history_routed_experts_len = len(history_array)
            assert history_routed_experts_len == history_routed_experts_expect_len, (
                f"History routed_experts len mismatch before partial rollout concatenation: "
                f"history_routed_experts_len={history_routed_experts_len}, "
                f"expected_len={history_routed_experts_expect_len}, "
                f"prompt_tokens={prompt_tokens}, completion_tokens={completion_tokens}, "
                f"history_response_ids_len={len(history_response_ids)}, "
                f"current_response_ids_len={len(response_ids)}"
            )
            cur_routed_experts = cur_routed_experts[history_routed_experts_len - routed_experts_start_len :]
            concat_routed_experts = np.concatenate([history_array, cur_routed_experts], axis=0)
            assert len(concat_routed_experts) == routed_experts_expect_len, (
                f"Concatenated routed_experts len mismatch after partial rollout concatenation: "
                f"concat_routed_experts_len={len(concat_routed_experts)}, "
                f"expected_len={routed_experts_expect_len}, "
                f"history_routed_experts_len={history_routed_experts_len}, "
                f"current_routed_experts_len={len(cur_routed_experts)}, "
                f"prompt_tokens={prompt_tokens}, completion_tokens={completion_tokens}"
            )
            merged_ref = await _store_routed_experts(
                concat_routed_experts,
                payload_store=store,
                key=f"rollout/{rollout_state.rollout_id or 'na'}/partial",
            )
            old_lease_owner = lease_owner
            if isinstance(merged_ref, PayloadRef):
                if not lease_owner:
                    lease_owner = f"state:{uuid4().hex}"
                try:
                    await async_retain_payload_lease([merged_ref], owner_id=lease_owner)
                except Exception:
                    await _release_routed_experts_ref(merged_ref, payload_store=store, lease_owner=None)
                    raise
                rollout_state.routed_experts_lease_owner = lease_owner
            rollout_state.routed_experts = merged_ref
            await _release_routed_experts_ref(
                current_ref,
                payload_store=store,
                lease_owner=old_lease_owner,
            )
            await _release_routed_experts_ref(
                history_ref,
                payload_store=store,
                lease_owner=old_lease_owner,
            )
            end_time = time.perf_counter()
            self.logger.debug(
                f"[PartialRolloutHandler] Postprocess routed_experts concatenation time: {end_time - start_time:.4f} seconds"
            )
        elif history_routed_experts is None and routed_experts is not None:
            # case 2: 上一次 rolloutstate 没有 response, 需要历史的 routed_experts， response_ids, logprobs 为空，直接赋值本次的 routed_experts 即可
            assert not history_response_ids and not history_logprobs, (
                "Got None historical routed_experts, but historical response_ids or logprobs exist: "
                f"history_response_ids_len={len(history_response_ids)}, "
                f"history_logprobs_len={len(history_logprobs)}, "
            )
            rollout_state.routed_experts = routed_experts
        elif history_routed_experts is not None and routed_experts is None:
            # case3: 本次推理为超发的任务, token 还未生成时就被 abort了，所以本次 routed_experts 为空，并且response_ids, logprobs 需要也为空
            assert not current_response_ids and not current_logprobs, (
                "Got None current routed_experts, but new response_ids or logprobs exist: "
                f"current_response_ids_len={len(current_response_ids)}, "
                f"current_logprobs_len={len(current_logprobs)}, "
            )
            rollout_state.routed_experts = history_routed_experts
        return rollout_state
