import asyncio
import time
from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Optional
from uuid import uuid4

import numpy as np
import ray
from ray import ObjectRef as RayObjectRef

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.utils import free_object_refs
from xtuner.v1.utils import get_logger

from .session_routing import backend_host


if TYPE_CHECKING:
    from .worker_registry import RolloutWorkerRegistry, WorkerSnapshot

logger = get_logger()

__all__ = [
    "discard_lmdeploy_routes",
    "fetch_lmdeploy_routes",
    "format_response_body_preview",
    "routed_expert_row_count",
    "merge_incremental_routed_experts",
    "routing_key_for",
    "PartialRolloutHandler",
    "SessionRouter",
]


async def _discard_routed_expert_keys(store: Any, keys: Sequence[str]) -> None:
    discard = getattr(store, "discard", None)
    if discard is None or not keys:
        return

    async def discard_one(key: str) -> None:
        try:
            result = discard.remote(key)
            if hasattr(result, "__await__"):
                await result
        except Exception:
            logger.warning("routed_experts discard failed for key=%s", key, exc_info=True)

    tasks = [asyncio.ensure_future(discard_one(key)) for key in keys]
    try:
        await asyncio.shield(asyncio.gather(*tasks, return_exceptions=True))
    except BaseException:
        logger.warning("routed_experts discard interrupted", exc_info=True)


async def discard_lmdeploy_routes(client: Any, raw_routes: Any) -> None:
    """Idempotently discard routed-expert keys never claimed by the caller."""
    if isinstance(raw_routes, str):
        keys = [raw_routes]
    elif isinstance(raw_routes, (list, tuple)) and raw_routes and all(isinstance(key, str) for key in raw_routes):
        keys = [str(key) for key in raw_routes]
    else:
        return
    try:
        store = getattr(client, "_lmdeploy_actor", None)
        if store is None:
            store = ray.get_actor("shared_store", namespace="lmdeploy")
            client._lmdeploy_actor = store
    except Exception:
        logger.warning("routed_experts discard failed to locate shared_store", exc_info=True)
        return
    await _discard_routed_expert_keys(store, keys)


async def fetch_lmdeploy_routes(client: Any, keys: str | Sequence[str]) -> np.ndarray:
    """Claim ordered routed-expert keys with zero leak on errors.

    A single string key returns a zero-copy view and keeps its ref alive; multiple keys are concatenated into a new
    array before refs are released. Claimed refs are freed and unclaimed keys discarded idempotently on failure.
    """
    single = isinstance(keys, str)
    key_list: list[str] = [str(keys)] if single else [str(key) for key in keys]
    if not key_list:
        raise ValueError("routed_experts key list must not be empty")
    store = getattr(client, "_lmdeploy_actor", None)
    if store is None:
        store = ray.get_actor("shared_store", namespace="lmdeploy")
        client._lmdeploy_actor = store
    use_take_ref = hasattr(store, "take_ref")
    claimed: list[tuple[Any, int | None]] = []
    parts: list[np.ndarray] = []
    keep_view = False
    try:
        for key in key_list:
            try:
                if use_take_ref:
                    ref, rows = await store.take_ref.remote(key)
                else:
                    ref, rows = await store.get.remote(key), None
            except ray.exceptions.ActorDiedError:
                # A late directory failure must not invalidate a newer handle.
                if getattr(client, "_lmdeploy_actor", None) is store:
                    client._lmdeploy_actor = None
                raise
            claimed.append((ref, rows))
            routes = np.asarray(await ref if hasattr(ref, "__await__") else ref)
            if rows is not None and not 0 <= rows <= len(routes):
                raise ValueError(
                    f"Invalid routed expert row count: rows={rows}, available_rows={len(routes)}, routes_ref={ref!r}"
                )
            parts.append(routes if rows is None else routes[:rows])
        if single:
            keep_view = True
            return parts[0]
        return np.concatenate(parts, axis=0)
    finally:
        refs = [] if keep_view else [ref for ref, _ in claimed]
        if refs:
            try:
                free_object_refs(refs)
            except BaseException:
                logger.warning("routed_experts ref release failed", exc_info=True)
        remaining = key_list[len(claimed) :]
        if remaining:
            await _discard_routed_expert_keys(store, remaining)


def format_response_body_preview(response: Any, limit: int = 512) -> str:
    try:
        body = response.text
    except Exception as e:  # pragma: no cover - response.text access normally does not fail
        return f"<unavailable: {e}>"
    if len(body) <= limit:
        return repr(body)
    return f"{body[:limit]!r}...(truncated, total_len={len(body)})"


def routing_key_for(rollout_state: RolloutState) -> int:
    """Return the SessionRouter key of one generate request.

    Stateless single-turn samples opt into group affinity: the
    ``prompt_repeat_k`` copies of one prompt then share one engine, so only the
    first copy pays for the prefix prefill while distinct groups still spread
    round-robin. Group keys are negative and can never collide with the
    non-negative uuid4 session ids of multi-turn sessions.

    Args:
        rollout_state (RolloutState): The request awaiting worker assignment.

    Returns:
        int: Stable routing key for the assigned session or group.
    """
    if rollout_state.group_affinity:
        group_id = rollout_state.group_id
        if group_id is None or group_id < 0:
            raise ValueError(f"group-affinity routing requires a non-negative group_id, got {group_id!r}")
        return -group_id - 1
    if rollout_state.session_id is not None:
        return rollout_state.session_id
    return uuid4().int


def routed_expert_row_count(token_count: int) -> int:
    """Count routing rows for a token sequence whose last token has not run.

    Args:
        token_count (int): Number of expanded prompt and generated tokens.

    Returns:
        int: Number of tokens that have participated in model forward.
    """
    return max(token_count - 1, 0)


def _interleave_by_host(candidates: Sequence["WorkerSnapshot"]) -> list["WorkerSnapshot"]:
    if not candidates:
        return []
    by_host: OrderedDict[str, list["WorkerSnapshot"]] = OrderedDict()
    for worker in candidates:
        host = backend_host(worker.session_url or worker.url)
        by_host.setdefault(host, []).append(worker)
    spread: list["WorkerSnapshot"] = []
    max_per_host = max(len(workers) for workers in by_host.values())
    for idx in range(max_per_host):
        for workers in by_host.values():
            if idx < len(workers):
                spread.append(workers[idx])
    return spread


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

        self._served_this_round: set[int] = set()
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
        spread = _interleave_by_host(candidates)
        worker = next((w for w in spread if w.rank not in self._served_this_round), None)
        if worker is None:
            self._served_this_round.clear()
            worker = spread[0]
        self._served_this_round.add(worker.rank)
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


async def _resolve_routed_experts(routed_experts: np.ndarray | RayObjectRef) -> np.ndarray:
    if isinstance(routed_experts, RayObjectRef):
        try:
            routed_experts_value = await routed_experts
        finally:
            free_object_refs([routed_experts])
    else:
        routed_experts_value = routed_experts
    assert routed_experts_value is not None, "routed_experts should not be empty after resolution"
    return np.asarray(routed_experts_value)


async def merge_incremental_routed_experts(
    history: np.ndarray | RayObjectRef | None,
    current: np.ndarray | RayObjectRef | None,
    *,
    start_len: int,
    total_len: int,
) -> np.ndarray | RayObjectRef | None:
    """Restore full routes while keeping per-turn responses unchanged.

    Args:
        history (np.ndarray | RayObjectRef | None): Previously retained rows.
        current (np.ndarray | RayObjectRef | None): Full response for offset zero,
            otherwise the suffix returned by the engine.
        start_len (int): Requested number of leading rows to skip.
        total_len (int): Expected number of rows after concatenation.

    Returns:
        np.ndarray | RayObjectRef | None: Unchanged current payload for offset zero,
        or a new object ref containing retained history and the returned suffix.
        The current ref is consumed on merge. History stays with the caller until the merge succeeds.
    """
    if start_len == 0:
        if isinstance(history, RayObjectRef):
            free_object_refs([history])
        return current
    if history is None or current is None:
        if isinstance(current, RayObjectRef):
            free_object_refs([current])
        raise ValueError("Incremental R3 requires both retained history and a returned suffix")
    current_array = await _resolve_routed_experts(current)
    history_array = np.asarray(await history) if isinstance(history, RayObjectRef) else history
    if len(history_array) != start_len or len(current_array) != total_len - start_len:
        raise ValueError("Incremental R3 length mismatch; retained history or server offset is invalid")
    merged = ray.put(np.concatenate([history_array, current_array], axis=0))
    if isinstance(history, RayObjectRef):
        free_object_refs([history])
    return merged


class PartialRolloutHandler:
    """Handle worker-level partial rollout continuation for one inference
    request.

    This handler only knows how to continue a single interrupted generation by reusing the previous response as the
    next engine input. Agent-loop level multi-turn rollout, including tool messages, must be handled by the agent loop
    itself.
    """

    def __init__(self) -> None:
        self.logger = get_logger(self.__class__.__name__)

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
        routed_experts: np.ndarray | RayObjectRef | None,
        finish_reason: str,
        status: Status,
        prompt_tokens: int,
        completion_tokens: int,
        routed_experts_start_len: int = 0,
    ) -> RolloutState:
        """Postprocess a partial rollout using the default semantics."""
        if routed_experts_start_len:
            if rollout_state.routed_experts is None:
                if isinstance(routed_experts, RayObjectRef):
                    free_object_refs([routed_experts])
                raise ValueError("Incremental R3 requires retained history, but routed_experts is None")
            if routed_experts_start_len != routed_expert_row_count(prompt_tokens):
                if isinstance(routed_experts, RayObjectRef):
                    free_object_refs([routed_experts])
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
            cur_routed_experts = await _resolve_routed_experts(routed_experts)  # type: ignore[assignment]
            current_expect_len = routed_experts_expect_len - routed_experts_start_len
            if len(cur_routed_experts) != current_expect_len:
                raise ValueError(
                    "Current routed_experts length mismatch; check server routed_experts_start_len support: "
                    f"got={len(cur_routed_experts)}, expected={current_expect_len}"
                )
            history_ref = history_routed_experts
            # reset_response still owns history if validation or publication fails.
            if isinstance(history_routed_experts, RayObjectRef):
                history_routed_experts = await history_routed_experts
            history_routed_experts_len = len(history_routed_experts)
            assert history_routed_experts_len == history_routed_experts_expect_len, (
                f"History routed_experts len mismatch before partial rollout concatenation: "
                f"history_routed_experts_len={history_routed_experts_len}, "
                f"expected_len={history_routed_experts_expect_len}, "
                f"prompt_tokens={prompt_tokens}, completion_tokens={completion_tokens}, "
                f"history_response_ids_len={len(history_response_ids)}, "
                f"current_response_ids_len={len(response_ids)}"
            )
            cur_routed_experts = cur_routed_experts[history_routed_experts_len - routed_experts_start_len :]
            concat_routed_experts = np.concatenate([history_routed_experts, cur_routed_experts], axis=0)
            assert len(concat_routed_experts) == routed_experts_expect_len, (
                f"Concatenated routed_experts len mismatch after partial rollout concatenation: "
                f"concat_routed_experts_len={len(concat_routed_experts)}, "
                f"expected_len={routed_experts_expect_len}, "
                f"history_routed_experts_len={history_routed_experts_len}, "
                f"current_routed_experts_len={len(cur_routed_experts)}, "
                f"prompt_tokens={prompt_tokens}, completion_tokens={completion_tokens}"
            )
            rollout_state.routed_experts = ray.put(concat_routed_experts)
            if isinstance(history_ref, RayObjectRef):
                free_object_refs([history_ref])
            end_time = time.perf_counter()
            self.logger.debug(
                f"[PartialRolloutHandler] Postprocess routed_experts concatenation time: {end_time - start_time:.4f} seconds"
            )
        elif history_routed_experts is None and routed_experts is not None:
            # case 2: 上一次 rolloutstate 没有 response, 需要历史的 routed_experts， response_ids, logprobs 为空，直接赋值本次的 routed_experts 即可
            if history_response_ids or history_logprobs:
                if isinstance(routed_experts, RayObjectRef):
                    free_object_refs([routed_experts])
                raise ValueError(
                    "Got None historical routed_experts, but historical response_ids or logprobs exist: "
                    f"history_response_ids_len={len(history_response_ids)}, "
                    f"history_logprobs_len={len(history_logprobs)}"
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
