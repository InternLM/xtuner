import asyncio
import hashlib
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
    "format_response_body_preview",
    "routed_expert_row_count",
    "merge_incremental_routed_experts",
    "compute_route_block_hashes",
    "extend_route_block_hashes",
    "routing_key_for",
    "PartialRolloutHandler",
    "SessionRouter",
]

_ROUTE_BLOCK_SIZE = 64
_UINT16_CAPACITY = 1 << 16


def _as_numpy_routes(routes: Any) -> np.ndarray:
    if isinstance(routes, np.ndarray):
        return routes
    if hasattr(routes, "detach") and hasattr(routes, "cpu") and hasattr(routes, "numpy"):
        return routes.detach().cpu().contiguous().numpy()
    return np.asarray(routes)


def _canonical_route_array(routes: Any) -> np.ndarray:
    """Return route ids in one canonical integer dtype independent of source.

    ``uint8``/``uint16`` routes (LMDeploy) and small signed ``int32``/``int64``
    arrays (tests, SGLang) hash identically as little-endian ``uint16`` bytes.
    """
    arr = _as_numpy_routes(routes)
    if arr.ndim == 0:
        raise ValueError("routed_experts must have at least one dimension")
    if arr.dtype in (np.uint8, np.uint16):
        return np.ascontiguousarray(arr, dtype=np.uint16)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"Unsupported routed_experts dtype: {arr.dtype}")
    if arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.uint16)
    min_id = int(arr.min())
    max_id = int(arr.max())
    if min_id >= 0 and max_id < _UINT16_CAPACITY:
        return np.ascontiguousarray(arr, dtype=np.uint16)
    return np.ascontiguousarray(arr, dtype=np.int64)


def _hash_block_bytes(data: bytes | memoryview) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def compute_route_block_hashes(
    routes: np.ndarray,
    *,
    global_row_offset: int = 0,
    block_size: int = _ROUTE_BLOCK_SIZE,
) -> tuple[tuple[int, int], ...]:
    """Hash aligned routed-experts rows in global ``block_size``-aligned
    blocks.

    Args:
        routes (np.ndarray): Aligned ``(num_edges, layers, topk)`` route ids.
        global_row_offset (int): Global edge index of ``routes[0]``; a non-aligned
            offset starts with a partial stub ending at the next global multiple.
        block_size (int): Global block alignment in rows. Defaults to 64.

    Returns:
        tuple[tuple[int, int], ...]: ``(block_len, blake2b_64_digest)`` per block;
        lengths sum to ``len(routes)``.
    """
    if type(block_size) is not int or block_size <= 0:
        raise ValueError(f"block_size must be a positive int, got {block_size!r}")
    if type(global_row_offset) is not int or global_row_offset < 0:
        raise ValueError(f"global_row_offset must be a non-negative int, got {global_row_offset!r}")
    canonical = _canonical_route_array(routes)
    num_rows = int(canonical.shape[0])
    row_elems = int(np.prod(canonical.shape[1:])) if canonical.ndim > 1 else 1
    rows = canonical.reshape(num_rows, row_elems)
    hashes: list[tuple[int, int]] = []

    def emit(lo: int, hi: int) -> None:
        hashes.append((hi - lo, _hash_block_bytes(memoryview(rows[lo:hi].data))))

    pos = 0
    offset_rem = global_row_offset % block_size
    if offset_rem:
        first = min(num_rows, block_size - offset_rem)
        if first:
            emit(0, first)
            pos = first
    while num_rows - pos >= block_size:
        emit(pos, pos + block_size)
        pos += block_size
    if pos < num_rows:
        emit(pos, num_rows)
    return tuple(hashes)


def extend_route_block_hashes(
    pending_bytes: bytes,
    pending_rows: int,
    routes: Any,
    *,
    block_size: int = _ROUTE_BLOCK_SIZE,
) -> tuple[tuple[tuple[int, int], ...], bytes, int, int | None] | None:
    """Stream one chunk of aligned rows onto a global-block-hash accumulator.

    Returns ``None`` when the chunk's canonical dtype is not ``uint16`` (expert
    ids above 65535), leaving the controller on the linear-capacity fallback.

    Args:
        pending_bytes (bytes): Canonical ``uint16`` bytes of the incomplete
            trailing block carried from earlier turns.
        pending_rows (int): Number of rows in ``pending_bytes`` (``< block_size``).
        routes (Any): This turn's aligned route rows.
        block_size (int): Global block alignment in rows. Defaults to 64.

    Returns:
        tuple | None: ``(emitted_blocks, new_pending_bytes, new_pending_rows,
        new_pending_hash)``; ``new_pending_hash`` is ``None`` when no rows remain.
    """
    if type(block_size) is not int or block_size <= 0:
        raise ValueError(f"block_size must be a positive int, got {block_size!r}")
    if type(pending_rows) is not int or not 0 <= pending_rows < block_size:
        raise ValueError(f"pending_rows must be in [0, {block_size}), got {pending_rows!r}")
    canonical = _canonical_route_array(routes)
    if canonical.dtype != np.uint16:
        return None
    num_rows = int(canonical.shape[0])
    row_elems = int(np.prod(canonical.shape[1:])) if canonical.ndim > 1 else 1
    row_bytes = row_elems * 2
    if len(pending_bytes) != pending_rows * row_bytes:
        return None
    rows = canonical.reshape(num_rows, row_elems)
    emitted: list[tuple[int, int]] = []
    pos = 0
    if pending_rows:
        need = block_size - pending_rows
        if num_rows >= need:
            hasher = hashlib.blake2b(digest_size=8)
            hasher.update(pending_bytes)
            hasher.update(memoryview(rows[:need].data))
            emitted.append((block_size, int.from_bytes(hasher.digest(), "little")))
            pos = need
        else:
            new_pending = pending_bytes + memoryview(rows[:num_rows].data).tobytes()
            new_rows = pending_rows + num_rows
            return (
                tuple(emitted),
                new_pending,
                new_rows,
                _hash_block_bytes(new_pending),
            )
    while pos + block_size <= num_rows:
        emitted.append((block_size, _hash_block_bytes(memoryview(rows[pos : pos + block_size].data))))
        pos += block_size
    if pos < num_rows:
        trailing = memoryview(rows[pos:].data).tobytes()
        new_rows = num_rows - pos
        return tuple(emitted), trailing, new_rows, _hash_block_bytes(trailing)
    return tuple(emitted), b"", 0, None


def _valid_history_route_block_hashes(
    history_hashes: tuple[tuple[int, int], ...] | None,
    num_history: int,
    block_size: int,
) -> bool:
    if not history_hashes:
        return False
    try:
        lengths = [entry[0] for entry in history_hashes]
    except (TypeError, IndexError):
        return False
    if any(type(length) is not int or length <= 0 for length in lengths):
        return False
    if any(length != block_size for length in lengths[:-1]):
        return False
    if lengths[-1] > block_size:
        return False
    return sum(lengths) == num_history


def _extend_history_route_block_hashes(
    history_array: Any,
    appended_array: Any,
    history_hashes: tuple[tuple[int, int], ...] | None,
    *,
    merged_array: np.ndarray | None = None,
    block_size: int = _ROUTE_BLOCK_SIZE,
) -> tuple[tuple[int, int], ...]:
    """Extend retained route digests without re-hashing the full prefix.

    Reuses every complete block digest from ``history_hashes`` and only
    re-hashes the trailing partial ``< block_size`` block plus ``appended_array``.
    Falls back to a full digest when history metadata is missing or non-``uint16``.
    """
    canonical_history = _canonical_route_array(history_array)
    num_history = int(canonical_history.shape[0])
    if canonical_history.dtype != np.uint16 or not _valid_history_route_block_hashes(
        history_hashes, num_history, block_size
    ):
        merged = merged_array if merged_array is not None else np.concatenate([history_array, appended_array], axis=0)
        return compute_route_block_hashes(merged, block_size=block_size)
    assert history_hashes is not None
    pending_rows = int(history_hashes[-1][0])
    if pending_rows == block_size:
        pending_rows = 0
    if pending_rows:
        rows = canonical_history.reshape(num_history, -1)
        pending_bytes = memoryview(rows[num_history - pending_rows :].data).tobytes()
    else:
        pending_bytes = b""
    extended = extend_route_block_hashes(pending_bytes, pending_rows, appended_array, block_size=block_size)
    if extended is None:
        merged = merged_array if merged_array is not None else np.concatenate([history_array, appended_array], axis=0)
        return compute_route_block_hashes(merged, block_size=block_size)
    emitted, _pending_bytes, new_pending_rows, new_pending_hash = extended
    hashes = list(history_hashes[:-1] if pending_rows else history_hashes)
    hashes.extend(emitted)
    if new_pending_rows:
        if new_pending_hash is None:
            raise RuntimeError("Streaming route digest returned pending rows without a hash")
        hashes.append((new_pending_rows, new_pending_hash))
    return tuple(hashes)


async def fetch_lmdeploy_routes(client: Any, key: str) -> np.ndarray:
    """Claim once.

    Only a subsequent request may look up a replacement directory.
    """
    store = client._lmdeploy_actor
    if store is None:
        store = ray.get_actor("shared_store", namespace="lmdeploy")
        client._lmdeploy_actor = store

    try:
        # Select the protocol before claiming: both operations consume the key.
        if not hasattr(store, "take_ref"):
            return np.asarray(await store.get.remote(key))
        ref, rows = await store.take_ref.remote(key)
    except ray.exceptions.ActorDiedError:
        # A late failure must not invalidate a newer handle.
        if client._lmdeploy_actor is store:
            client._lmdeploy_actor = None
        raise

    # The claim succeeded. Owner failures must not invalidate the directory.
    routes = np.asarray(await ref)
    if not 0 <= rows <= len(routes):
        free_object_refs([ref])
        raise ValueError(
            f"Invalid routed expert row count: rows={rows}, available_rows={len(routes)}, routes_ref={ref!r}"
        )
    return routes[:rows]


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
    history_hashes: tuple[tuple[int, int], ...] | None = None,
) -> np.ndarray | RayObjectRef | None:
    """Restore full routes while keeping per-turn responses unchanged.

    Args:
        history (np.ndarray | RayObjectRef | None): Previously retained rows.
        current (np.ndarray | RayObjectRef | None): Full response for offset zero,
            otherwise the suffix returned by the engine.
        start_len (int): Requested number of leading rows to skip.
        total_len (int): Expected number of rows after concatenation.
        history_hashes (tuple[tuple[int, int], ...] | None): Block digests of
            ``history`` used to extend the merged digest incrementally.

    Returns:
        np.ndarray | RayObjectRef | None: Unchanged current payload for offset zero,
        or a new object ref containing retained history and the returned suffix.
        The current ref is consumed on merge. History stays with the caller until the merge succeeds.
    """
    merged, _ = await _merge_incremental_routed_experts_with_hashes(
        history,
        current,
        start_len=start_len,
        total_len=total_len,
        history_hashes=history_hashes,
    )
    return merged


async def _merge_incremental_routed_experts_with_hashes(
    history: np.ndarray | RayObjectRef | None,
    current: np.ndarray | RayObjectRef | None,
    *,
    start_len: int,
    total_len: int,
    current_hashes: tuple[tuple[int, int], ...] | None = None,
    history_hashes: tuple[tuple[int, int], ...] | None = None,
) -> tuple[np.ndarray | RayObjectRef | None, tuple[tuple[int, int], ...] | None]:
    if start_len == 0:
        if isinstance(history, RayObjectRef):
            free_object_refs([history])
        if current_hashes is None and isinstance(current, np.ndarray):
            current_hashes = await asyncio.to_thread(compute_route_block_hashes, current)
        return current, current_hashes
    if history is None or current is None:
        if isinstance(current, RayObjectRef):
            free_object_refs([current])
        raise ValueError("Incremental R3 requires both retained history and a returned suffix")
    current_array = await _resolve_routed_experts(current)
    history_array = np.asarray(await history) if isinstance(history, RayObjectRef) else history
    if len(history_array) != start_len or len(current_array) != total_len - start_len:
        raise ValueError("Incremental R3 length mismatch; retained history or server offset is invalid")
    merged_array = np.concatenate([history_array, current_array], axis=0)
    merged = ray.put(merged_array)
    if isinstance(history, RayObjectRef):
        free_object_refs([history])
    merged_hashes = await asyncio.to_thread(
        _extend_history_route_block_hashes,
        history_array,
        current_array,
        history_hashes,
        merged_array=merged_array,
    )
    return merged, merged_hashes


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
        route_block_hashes: tuple[tuple[int, int], ...] | None = None,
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
        history_route_block_hashes = rollout_state.route_block_hashes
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
            rollout_state.route_block_hashes = await asyncio.to_thread(
                _extend_history_route_block_hashes,
                history_routed_experts,
                cur_routed_experts,
                history_route_block_hashes,
                merged_array=concat_routed_experts,
            )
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
            if route_block_hashes is None and isinstance(routed_experts, np.ndarray):
                route_block_hashes = await asyncio.to_thread(compute_route_block_hashes, routed_experts)
            rollout_state.route_block_hashes = route_block_hashes
        elif history_routed_experts is not None and routed_experts is None:
            # case3: 本次推理为超发的任务, token 还未生成时就被 abort了，所以本次 routed_experts 为空，并且response_ids, logprobs 需要也为空
            assert not current_response_ids and not current_logprobs, (
                "Got None current routed_experts, but new response_ids or logprobs exist: "
                f"current_response_ids_len={len(current_response_ids)}, "
                f"current_logprobs_len={len(current_logprobs)}, "
            )
            rollout_state.routed_experts = history_routed_experts
        else:
            rollout_state.route_block_hashes = None
        return rollout_state
