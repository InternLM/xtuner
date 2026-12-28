import os
import zlib
from collections import OrderedDict
from dataclasses import replace
from typing import Any, Dict, List, Literal, Sequence

import ray

from xtuner.v1.data_proto.rl_data import RolloutState, discard_rollout_state
from xtuner.v1.rl.tool_protocol import ToolTurn  # noqa: F401
from xtuner.v1.utils import get_logger

from .export_pipeline import ExportPipeline, LeafPicker, TraceExportStats  # noqa: F401
from .message_matcher import MessageMatcher, matcher_name, resolve_matcher
from .session_forest import PrefixMatch, SessionForest, SessionPhase, TurnNode


_STORE_NAME = "rollout_trace_store"
_STORE_NAMESPACE = "xtuner_rollout"
_handle_cache: Any = None
# 缓存 (id(handle), matcher_name)，避免对同一单例重复查询 get_matcher_name RPC。
_matcher_cache: tuple[int, str] | None = None


@ray.remote(num_cpus=0)
class RolloutTraceStore:
    """Actor for managing session forests."""

    def __init__(
        self,
        *,
        matcher: MessageMatcher | Literal["strict", "claude_code"] | None = None,
        max_nodes_per_session: int = 4096,
        max_discarded_tombstones: int = 100_000,
        shard_count: int = 1,
    ):
        """Initialize the rollout trace store actor."""
        self.matcher: MessageMatcher = resolve_matcher(matcher)
        self.matcher_name: str = matcher_name(self.matcher)
        self.max_nodes_per_session = max_nodes_per_session
        self.max_discarded_tombstones = max_discarded_tombstones
        self._shard_count = int(shard_count)
        self.forests: Dict[str, SessionForest] = {}
        self._discarded_sessions: OrderedDict[str, None] = OrderedDict()

    def get_matcher_name(self) -> str:
        """Return the resolved matcher name bound to this singleton store."""
        return self.matcher_name

    def shard_count(self) -> int:
        """Return the declared shard count of this store deployment."""
        return self._shard_count

    def _is_discarded(self, session_id: str) -> bool:
        if session_id in self._discarded_sessions:
            self._discarded_sessions.move_to_end(session_id)
            return True
        return False

    def _mark_discarded(self, session_id: str) -> None:
        self._discarded_sessions[session_id] = None
        self._discarded_sessions.move_to_end(session_id)
        while len(self._discarded_sessions) > self.max_discarded_tombstones:
            self._discarded_sessions.popitem(last=False)

    # ---- 热路径 2-RPC 接口（全部首参固定 session_id，跨进程仅返回 int32 打包 PrefixMatch） ----

    def prepare_turn(
        self,
        session_id: str,
        *,
        messages: list[dict[str, Any]],
        tools: Any,
        template_args: dict[str, Any],
        media_keys: tuple[str, ...] = (),
        require_multimodal_eligible: bool = False,
    ) -> PrefixMatch:
        """RPC #1：只读语义前缀匹配（不建空壳，读写双路径拦截退役/废弃会话）。"""
        if self._is_discarded(session_id):
            return PrefixMatch.empty(rejected_phase=SessionPhase.ABORTED)
        forest = self.forests.get(session_id)
        if forest is None:
            return replace(PrefixMatch.empty(), mismatch_reason="new_root")
        if forest.phase is not SessionPhase.ACTIVE:
            return PrefixMatch.empty(rejected_phase=forest.phase)
        return forest.match_prefix(
            messages=messages,
            tools=tools,
            template_args=template_args,
            media_keys=tuple(media_keys),
            matcher=self.matcher,
            require_multimodal_eligible=require_multimodal_eligible,
        )

    def commit_turn(self, session_id: str, node_payload: TurnNode) -> int | None:
        """RPC #2：原子追加一个 TurnNode；已退役/废弃会话静默丢弃（不调 ray.internal.free）。"""
        if self._is_discarded(session_id):
            return None
        forest = self.forests.get(session_id)
        if forest is not None:
            if forest.phase is not SessionPhase.ACTIVE:
                return None
            return forest.append_node(node_payload)
        # 新森林仅在节点成功追加后入表，拒写失败不留空壳。
        forest = SessionForest(session_id=session_id, max_nodes=self.max_nodes_per_session)
        seq = forest.append_node(node_payload)
        self.forests[session_id] = forest
        return seq

    def finalize_session(self, session_id: str) -> None:
        """结算封口：ACTIVE -> FINALIZED，阻断迟到写入（含 0 节点空会话防复活）但仍可导出。"""
        if self._is_discarded(session_id):
            return
        forest = self.forests.get(session_id)
        if forest is None:
            # 首轮被拒收等 0 节点会话也落 FINALIZED 空壳，防止迟到请求新建 ACTIVE 孤儿森林。
            forest = SessionForest(session_id=session_id, max_nodes=self.max_nodes_per_session)
            forest.phase = SessionPhase.FINALIZED
            self.forests[session_id] = forest
            return
        if forest.phase is SessionPhase.ACTIVE:
            forest.phase = SessionPhase.FINALIZED

    def export_session(
        self,
        session_id: str,
        observed_request_ids: Sequence[str] | None = None,
        *,
        enable_last_assistant_rollback: bool = False,
        mask_truncated_turns: bool = True,
        require_routed_experts: bool = False,
        return_stats: bool = False,
        include_tool_turns: bool = False,
        picker: LeafPicker | None = None,
        clean_leaf_first_tie_break: bool = False,
    ):
        """Return exported traces, Failure when incomplete, or (traces, stats)
        when requested."""
        pipeline = ExportPipeline.from_legacy_flags(
            matcher=self.matcher,
            enable_last_assistant_rollback=enable_last_assistant_rollback,
            mask_truncated_turns=mask_truncated_turns,
            require_routed_experts=require_routed_experts,
            include_tool_turns=include_tool_turns,
            picker=picker,
            clean_leaf_first_tie_break=clean_leaf_first_tie_break,
        )
        result = pipeline.run(
            self.forests.get(session_id), session_id=session_id, observed_request_ids=observed_request_ids
        )
        if not isinstance(result, tuple):
            return result
        traces, stats = result
        return (traces, stats) if return_stats else traces

    def list_sessions(self) -> List[str]:
        """List all session ids currently stored in the actor."""
        return list(self.forests)

    def get_turn_tokens(self, session_id: str, request_id: str) -> dict[str, Any]:
        """Return one leased turn's sampled IDs and at most three preceding
        context IDs."""
        forest = self.forests.get(session_id)
        if forest is None:
            raise ValueError("Expected one committed leased turn")
        return forest.get_turn_tokens(request_id)

    def release_sessions(self, session_ids: list[str], *, discard: bool = False) -> list[str]:
        """Release existing trace sessions in one actor call.

        Forest refs are shared borrowed refs: only drop this actor's local refs (never ray.internal.free).
        """
        released_session_ids = []
        for session_id in dict.fromkeys(session_ids):
            if discard:
                self._mark_discarded(session_id)
            forest = self.forests.pop(session_id, None)
            if forest is not None:
                forest.phase = SessionPhase.ABORTED if discard else SessionPhase.FINALIZED
                forest.detach_all_refs()
                released_session_ids.append(session_id)
        return released_session_ids

    def release_all(self):
        """Release all sessions and free associated resources."""
        self.release_sessions(list(self.forests))
        self._discarded_sessions.clear()

    def export_partial_training_trace(
        self,
        session_id: str,
        *,
        include_tool_turns: bool = False,
        mask_truncated_turns: bool = False,
    ) -> dict:
        """Export the whole session trace without requiring a prompt text.

        Args:
            session_id (str): The session identifier.
            include_tool_turns (bool): Include tool turns from the finished chain, empty if none.
            mask_truncated_turns (bool): Mask labels on turns with ``finish_reason == "length"`` to ``-100``
                and exclude those turns from ``tool_turns``.
        """
        return ExportPipeline.export_latest_chain(
            self.forests.get(session_id),
            session_id=session_id,
            include_tool_turns=include_tool_turns,
            mask_truncated_turns=mask_truncated_turns,
        )

    def export_training_trace(
        self,
        session_id: str,
        messages: list[dict[str, Any]] | None = None,
        *,
        tools: Any = None,
        template_args: dict[str, Any] | None = None,
        expected_request_ids: list[str] | None = None,
        require_routed_experts: bool = False,
        include_tool_turns: bool = False,
        mask_truncated_turns: bool = False,
    ) -> dict[str, Any]:
        """方案 C 统一导出入口：按结构化 messages/tools 匹配终态路径。"""
        if not isinstance(messages, list):
            raise ValueError("export_training_trace requires structured messages (list[dict])")
        return ExportPipeline.export_by_messages(
            self.forests.get(session_id),
            session_id=session_id,
            messages=messages,
            tools=tools,
            matcher=self.matcher,
            template_args=template_args,
            expected_request_ids=expected_request_ids,
            require_routed_experts=require_routed_experts,
            include_tool_turns=include_tool_turns,
            mask_truncated_turns=mask_truncated_turns,
        )


def _verify_store_matcher(handle: Any, expected_name: str) -> None:
    """校验已存在单例的 matcher 与配置一致，不一致立即 fail-fast。"""
    global _matcher_cache
    handle_id = id(handle)
    if _matcher_cache is not None and _matcher_cache[0] == handle_id:
        actual = _matcher_cache[1]
    else:
        actual = ray.get(handle.get_matcher_name.remote())
    if actual != expected_name:
        raise ValueError(
            f"RolloutTraceStore singleton already initialized with matcher={actual!r}, "
            f"cannot rebind to {expected_name!r}"
        )
    _matcher_cache = (handle_id, actual)


_SESSION_SHARD_METHODS = frozenset(
    {
        "prepare_turn",
        "commit_turn",
        "finalize_session",
        "export_session",
        "export_training_trace",
        "export_partial_training_trace",
        "get_turn_tokens",
    }
)
_SHARD0_METHODS = frozenset({"get_matcher_name", "shard_count"})
_FANOUT_SHARD_METHODS = frozenset({"release_sessions", "list_sessions", "release_all"})
_ALL_SHARD_METHODS = _SESSION_SHARD_METHODS | _SHARD0_METHODS | _FANOUT_SHARD_METHODS


def _configured_shard_count() -> int | None:
    raw = os.environ.get("XTUNER_TRACE_STORE_SHARDS")
    if raw is None:
        return None
    try:
        count = int(raw)
    except ValueError as exc:
        raise ValueError(f"XTUNER_TRACE_STORE_SHARDS must be a positive int, got {raw!r}") from exc
    if count < 1:
        raise ValueError(f"XTUNER_TRACE_STORE_SHARDS must be a positive int, got {raw!r}")
    return count


def _shard_actor_name(index: int) -> str:
    return _STORE_NAME if index == 0 else f"{_STORE_NAME}_shard_{index}"


def _session_shard_index(session_id: Any, num_shards: int) -> int:
    return zlib.crc32(str(session_id).encode("utf-8")) % num_shards


@ray.remote(num_cpus=0)
def _reduce_shard_results(*chunks: Any, ordered_ids: list[Any] | None = None) -> Any:
    """Combine parallel shard RPC results while preserving contract types."""
    if ordered_ids is not None:
        released: set[Any] = set()
        for chunk in chunks:
            released.update(chunk)
        return [sid for sid in ordered_ids if sid in released]
    if all(chunk is None for chunk in chunks):
        return None
    merged: list[Any] = []
    for chunk in chunks:
        merged.extend(chunk)
    return merged


class _ShardedMethod:
    def __init__(self, handle: "ShardedTraceStoreHandle", name: str):
        self._handle = handle
        self._name = name

    def remote(self, *args: Any, **kwargs: Any) -> Any:
        return self._handle._remote(self._name, args, kwargs)


class ShardedTraceStoreHandle:
    """Thin cross-node sharded handle matching ``RolloutTraceStore``'s RPC
    surface."""

    def __init__(self, shards: Sequence[Any]):
        self._shards = tuple(shards)
        if not self._shards or all(shard is None for shard in self._shards):
            raise ValueError("ShardedTraceStoreHandle requires at least one shard")

    def _shard_for(self, session_id: Any) -> Any:
        index = _session_shard_index(session_id, len(self._shards))
        shard = self._shards[index]
        if shard is None:
            raise RuntimeError(f"RolloutTraceStore shard {index} is not available")
        return shard

    def _primary_shard(self) -> Any:
        for shard in self._shards:
            if shard is not None:
                return shard
        raise ValueError("ShardedTraceStoreHandle requires at least one shard")

    def _existing_shards(self) -> list[Any]:
        return [shard for shard in self._shards if shard is not None]

    def _remote(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        if name in _SESSION_SHARD_METHODS:
            session_id = args[0] if args else kwargs["session_id"]
            return getattr(self._shard_for(session_id), name).remote(*args, **kwargs)
        if name in _SHARD0_METHODS:
            return getattr(self._primary_shard(), name).remote(*args, **kwargs)
        if name == "release_sessions":
            session_ids = list(args[0] if args else kwargs["session_ids"])
            discard = kwargs.get("discard", False)
            ordered = list(dict.fromkeys(session_ids))
            if not ordered:
                return ray.put([])
            buckets: list[list[Any]] = [[] for _ in self._shards]
            for sid in ordered:
                # Only the routing index stringifies the ID; buckets keep original types.
                buckets[_session_shard_index(sid, len(self._shards))].append(sid)
            refs = [
                shard.release_sessions.remote(bucket, discard=discard)
                for shard, bucket in zip(self._shards, buckets)
                if shard is not None and bucket
            ]
            if not refs:
                return ray.put([])
            if len(refs) == 1:
                return refs[0]
            return _reduce_shard_results.remote(*refs, ordered_ids=ordered)
        if name == "list_sessions":
            refs = [shard.list_sessions.remote() for shard in self._existing_shards()]
            return _reduce_shard_results.remote(*refs)
        if name == "release_all":
            refs = [shard.release_all.remote() for shard in self._existing_shards()]
            return _reduce_shard_results.remote(*refs)
        raise AttributeError(name)

    def __getattr__(self, name: str):
        if name in _ALL_SHARD_METHODS:
            return _ShardedMethod(self, name)
        raise AttributeError(name)


def _alive_cpu_node_ids() -> list[str]:
    nodes = [node for node in ray.nodes() if node.get("Alive")]
    cpu_nodes = [node["NodeID"] for node in nodes if node.get("Resources", {}).get("CPU", 0) > 0]
    return sorted(cpu_nodes) or sorted(node["NodeID"] for node in nodes)


def _validate_declared_shard_count(handle: Any, expected: int | None) -> int:
    declared = int(ray.get(handle.shard_count.remote()))
    if declared < 1:
        raise ValueError(f"RolloutTraceStore reported invalid shard_count={declared}")
    if expected is not None and declared != expected:
        raise ValueError(f"RolloutTraceStore shard count mismatch: configured {expected}, cluster declared {declared}")
    return declared


def _get_or_create_shard(
    index: int,
    *,
    shard_count: int,
    node_ids: list[str],
    matcher: MessageMatcher | Literal["strict", "claude_code"] | None = None,
) -> Any:
    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    options: dict[str, Any] = {
        "name": _shard_actor_name(index),
        "namespace": _STORE_NAMESPACE,
        "get_if_exists": True,
    }
    if node_ids:
        options["scheduling_strategy"] = NodeAffinitySchedulingStrategy(
            node_id=node_ids[index % len(node_ids)], soft=True
        )
    actor_class: Any = RolloutTraceStore
    return actor_class.options(**options).remote(
        matcher=matcher,
        shard_count=shard_count,
    )


def _connect_or_spawn_shards(
    shard0: Any,
    declared: int,
    *,
    node_ids: list[str] | None = None,
    matcher: MessageMatcher | Literal["strict", "claude_code"] | None = None,
) -> tuple[Any, ...]:
    if node_ids is None:
        node_ids = _alive_cpu_node_ids()
    shards = [shard0]
    for index in range(1, declared):
        shards.append(_get_or_create_shard(index, shard_count=declared, node_ids=node_ids, matcher=matcher))
    return tuple(shards)


def _lookup_existing_shard(index: int) -> Any | None:
    try:
        return ray.get_actor(_shard_actor_name(index), namespace=_STORE_NAMESPACE)
    except ValueError:
        return None


def _discover_existing_shards(shard0: Any, declared: int) -> list[Any]:
    """Attach to whichever shards already exist without creating any."""
    shards: list[Any] = [shard0]
    for index in range(1, declared):
        shards.append(_lookup_existing_shard(index))
    return shards


def get_store(matcher: MessageMatcher | Literal["strict", "claude_code"] | None = None):
    """Process-local cached handle to the store actor(s).

    Shard 0 always uses the reserved ``(namespace, name)`` pair; additional
    shards are named ``<store>_shard_<i>``. ``get_if_exists=True`` attaches to
    an existing deployment atomically, while an explicit
    ``XTUNER_TRACE_STORE_SHARDS`` must match its declared shard count. A
    single-shard deployment returns the raw ``ActorHandle`` with no wrapper.

    When an explicit ``matcher`` is given it is validated eagerly and verified
    against an existing singleton so conflicting configs fail fast. ``None``
    keeps default callers zero-overhead (no matcher RPC).

    Returns:
        ActorHandle: Handle to the ``RolloutTraceStore`` actor (or sharded handle).
    """
    global _handle_cache, _matcher_cache
    expected_name = matcher_name(resolve_matcher(matcher)) if matcher is not None else None
    if _handle_cache is not None:
        if expected_name is not None:
            _verify_store_matcher(_handle_cache, expected_name)
        return _handle_cache
    _matcher_cache = None

    configured = _configured_shard_count()
    node_ids = _alive_cpu_node_ids()
    shard0 = _get_or_create_shard(0, shard_count=configured or 1, node_ids=node_ids, matcher=matcher)
    declared = _validate_declared_shard_count(shard0, expected=configured)
    shard0_matcher: str | None = None
    if expected_name is not None:
        _verify_store_matcher(shard0, expected_name)
        shard0_matcher = expected_name
    if declared == 1:
        handle: Any = shard0
    else:
        if shard0_matcher is None:
            shard0_matcher = ray.get(shard0.get_matcher_name.remote())
        effective_matcher: MessageMatcher | Literal["strict", "claude_code"] | None
        if matcher is not None:
            effective_matcher = matcher
        elif shard0_matcher == "strict":
            effective_matcher = "strict"
        elif shard0_matcher == "claude_code":
            effective_matcher = "claude_code"
        else:
            raise ValueError(
                f"RolloutTraceStore shard 0 uses matcher={shard0_matcher!r}; "
                "pass the same matcher explicitly to spawn missing shards"
            )
        shards = _connect_or_spawn_shards(shard0, declared, node_ids=node_ids, matcher=effective_matcher)
        secondary_matchers = ray.get([shard.get_matcher_name.remote() for shard in shards[1:]])
        for index, actual in enumerate(secondary_matchers, start=1):
            if actual != shard0_matcher:
                _matcher_cache = None
                raise ValueError(
                    f"RolloutTraceStore shard matcher mismatch: shard 0 has {shard0_matcher!r}, "
                    f"shard {index} has {actual!r}"
                )
        handle = ShardedTraceStoreHandle(shards)
    _handle_cache = handle
    if shard0_matcher is not None:
        _matcher_cache = (id(handle), shard0_matcher)
    get_logger().info(
        f"Initialized RolloutTraceStore deployment with shard_count={declared} "
        f"and matcher={shard0_matcher or 'strict'}"
    )
    return _handle_cache


# reasoning rl may be not initialized
def get_existing_store():
    """Return the existing store handle without creating actors.

    A single-shard deployment returns the raw actor handle. Multi-shard
    deployments resolve only already-registered shards: when none exist the
    function returns ``None``; when every declared shard exists the sharded
    handle is cached; when the deployment is only partially present a
    non-cached handle over the existing shards is returned so callers can
    still release or inspect those shards without spawning the missing ones.
    """
    global _handle_cache, _matcher_cache
    if not ray.is_initialized():
        _handle_cache = None
        _matcher_cache = None
        return None
    if _handle_cache is not None:
        return _handle_cache

    _matcher_cache = None
    configured = _configured_shard_count()
    if configured == 1:
        shard0 = _lookup_existing_shard(0)
        if shard0 is None:
            return None
        _validate_declared_shard_count(shard0, expected=1)
        _handle_cache = shard0
        return _handle_cache
    if configured is not None:
        slots = [_lookup_existing_shard(index) for index in range(configured)]
        if all(shard is None for shard in slots):
            return None
        anchor = next(shard for shard in slots if shard is not None)
        declared = _validate_declared_shard_count(anchor, expected=configured)
        shards = slots
    else:
        shard0 = _lookup_existing_shard(0)
        if shard0 is None:
            return None
        declared = _validate_declared_shard_count(shard0, expected=None)
        if declared == 1:
            _handle_cache = shard0
            return _handle_cache
        shards = _discover_existing_shards(shard0, declared)
    if declared == 1:
        _handle_cache = shards[0]
        return _handle_cache
    handle = ShardedTraceStoreHandle(shards)
    if all(shard is not None for shard in shards):
        _handle_cache = handle
    return handle


async def release_existing_sessions(session_ids: list[str]) -> set[str]:
    """Release trace sessions that exist without creating the singleton store.

    Args:
        session_ids (list[str]): Candidate trace session identifiers.

    Returns:
        set[str]: Session identifiers that existed and were released.
    """
    session_ids = list(dict.fromkeys(str(session_id) for session_id in session_ids))
    if not session_ids:
        return set()

    store = get_existing_store()
    if store is None:
        return set()

    return set(await store.release_sessions.remote(session_ids))


async def release_and_discard_rollout_groups(groups: list[list[RolloutState]]) -> None:
    """Release trace-owned resources before discarding terminal rollouts.

    Sessions released by the trace store have already detached their routed-expert references. Detach those references
    before the generic rollout-state cleanup so it does not explicitly free them a second time. Rollouts whose sessions
    are absent from the store retain their references for the generic cleanup path.
    """
    released_session_ids = await release_existing_sessions(
        [str(item.session_id) for group in groups for item in group if item.session_id is not None]
    )
    for group in groups:
        for item in group:
            if item.session_id is not None and str(item.session_id) in released_session_ids:
                item.routed_experts = None
            discard_rollout_state(item)
