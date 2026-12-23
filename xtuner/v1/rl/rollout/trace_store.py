from collections import OrderedDict
from dataclasses import replace
from typing import Any, Dict, List, Literal, Sequence, TypedDict

import ray

from xtuner.v1.data_proto.rl_data import RolloutState, discard_rollout_state
from xtuner.v1.rl.tool_protocol import ToolTurn  # noqa: F401
from xtuner.v1.utils import get_logger

from .export_pipeline import ExportPipeline, LeafPicker
from .message_matcher import MessageMatcher, matcher_name, resolve_matcher
from .session_forest import PrefixMatch, SessionForest, SessionPhase, TurnNode


_STORE_NAME = "rollout_trace_store"
_STORE_NAMESPACE = "xtuner_rollout"
_handle_cache: Any = None
# 缓存 (id(handle), matcher_name)，避免对同一单例重复查询 get_matcher_name RPC。
_matcher_cache: tuple[int, str] | None = None


def slice_delta_after_prefix(prompt_text: str, matched_prefix: str, shared_stop_text: str = "") -> str:
    delta = prompt_text[len(matched_prefix) :]
    if shared_stop_text and delta:
        stripped = delta.lstrip("\n")
        if stripped.startswith(shared_stop_text):
            return stripped[len(shared_stop_text) :]
    return delta


def _free_ray_refs(obj: Any):
    """Recursively free ray.ObjectRef instances trapped inside an object.

    Args:
        obj (Any): The object that may contain ray.ObjectRef references (e.g., dict, list, tuple).
    """
    if isinstance(obj, ray.ObjectRef):
        try:
            ray.internal.free([obj], local_only=False)
        except Exception as e:
            get_logger().error(f"Failed to free Ray ObjectRef {obj}: {e}")
    elif isinstance(obj, dict):
        for v in obj.values():
            _free_ray_refs(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _free_ray_refs(v)
    elif hasattr(obj, "model_dump"):  # Pydantic v2
        for v in obj.model_dump().values() if hasattr(obj.model_dump, "__call__") else {}.values():
            _free_ray_refs(v)
    elif hasattr(obj, "dict") and callable(getattr(obj, "dict")):  # Pydantic v1
        for v in obj.dict().values():
            _free_ray_refs(v)
    elif hasattr(obj, "__dict__"):
        for v in vars(obj).values():
            _free_ray_refs(v)


class TraceExportStats(TypedDict):
    observed_generated_tokens: int
    supervised_tokens: int
    dropped_generated_tokens: int
    rollback_dropped_tokens: int
    unpromoted_ancestor_tokens: int
    truncated_masked_tokens: int
    rollback_dropped_request_ids: list[str]
    unpromoted_ancestor_request_ids: list[str]


@ray.remote(num_cpus=0)
class RolloutTraceStore:
    """Actor for managing session forests."""

    def __init__(
        self,
        *,
        matcher: MessageMatcher | Literal["strict", "claude_code"] | None = None,
        max_nodes_per_session: int = 4096,
        max_discarded_tombstones: int = 100_000,
    ):
        """Initialize the rollout trace store actor."""
        self.matcher: MessageMatcher = resolve_matcher(matcher)
        self.matcher_name: str = matcher_name(self.matcher)
        self.max_nodes_per_session = max_nodes_per_session
        self.max_discarded_tombstones = max_discarded_tombstones
        self.forests: Dict[str, SessionForest] = {}
        self.objects: Dict[str, ray.ObjectRef] = {}
        self.updated_at: Dict[str, float] = {}
        self._discarded_sessions: OrderedDict[str, None] = OrderedDict()

    def get_matcher_name(self) -> str:
        """Return the resolved matcher name bound to this singleton store."""
        return self.matcher_name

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
        match = forest.match_prefix(
            messages=messages,
            tools=tools,
            template_args=template_args,
            media_keys=tuple(media_keys),
            matcher=self.matcher,
            require_multimodal_eligible=require_multimodal_eligible,
        )
        if require_multimodal_eligible and match.parent_seq is not None and match.routed:
            # 已匹配前缀本身或后代存在模板未渲染的多模态节点时禁用增量 R3 偏移。
            stack = [match.parent_seq]
            while stack:
                seq = stack.pop()
                node = forest.nodes.get(seq)
                if node is None:
                    continue
                if not node.template_rendered:
                    match = replace(match, routed=False)
                    break
                stack.extend(forest.children.get(seq, ()))
        return match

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
        """结算封口：ACTIVE -> FINALIZED，阻断迟到写入但仍可导出。"""
        forest = self.forests.get(session_id)
        if forest is not None and forest.phase is SessionPhase.ACTIVE:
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
        self.objects.clear()
        self.updated_at.clear()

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

    def get_objects(self, keys: list[str]) -> list[ray.ObjectRef]:
        """Fetch ray.ObjectRef elements by their keys.

        Args:
            keys (list[str]): The list of object keys to retrieve.

        Returns:
            list[ray.ObjectRef]: The mapped ray.ObjectRefs.
        """
        return [self.objects[key] for key in keys if key in self.objects]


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


def get_store(matcher: MessageMatcher | Literal["strict", "claude_code"] | None = None):
    """Process-local cached handle to the singleton store actor.

    Fast path: ``ray.get_actor`` from the fixed XTuner rollout namespace if
    another caller has already created it. Slow path: create the actor under
    the reserved ``(namespace, name)`` pair; race with concurrent creators is
    handled by catching the "name already taken" ValueError and re-looking-up.

    When an explicit ``matcher`` is given it is validated eagerly and verified
    against an existing singleton so conflicting configs fail fast. ``None``
    keeps default callers zero-overhead (no matcher RPC).

    Returns:
        ActorHandle: Handle to the ``RolloutTraceStore`` actor.
    """
    global _handle_cache, _matcher_cache
    expected_name = matcher_name(resolve_matcher(matcher)) if matcher is not None else None
    if _handle_cache is not None:
        if expected_name is not None:
            _verify_store_matcher(_handle_cache, expected_name)
        return _handle_cache
    _matcher_cache = None

    try:
        handle = ray.get_actor(_STORE_NAME, namespace=_STORE_NAMESPACE)
    except ValueError:
        handle = None
    if handle is not None:
        _handle_cache = handle
        if expected_name is not None:
            _verify_store_matcher(_handle_cache, expected_name)
        return _handle_cache

    import time as _time

    for attempt in range(10):
        try:
            _handle_cache = RolloutTraceStore.options(  # type: ignore[attr-defined]
                name=_STORE_NAME,
                namespace=_STORE_NAMESPACE,
            ).remote(matcher=matcher)
            get_logger().info(f"Initialized RolloutTraceStore singleton with matcher={expected_name or 'strict'}")
            return _handle_cache
        except ValueError as exc:
            try:
                handle = ray.get_actor(_STORE_NAME, namespace=_STORE_NAMESPACE)
            except ValueError:
                get_logger().debug(f"RolloutTraceStore bootstrap retry {attempt}: {exc}")
                _time.sleep(0.2 * (attempt + 1))
                continue
            _handle_cache = handle
            if expected_name is not None:
                _verify_store_matcher(_handle_cache, expected_name)
            return _handle_cache

    raise RuntimeError(
        f"RolloutTraceStore: failed to acquire named actor "
        f"{_STORE_NAME!r} in namespace {_STORE_NAMESPACE!r} after retries"
    )


# reasoning rl may be not initialized
def get_existing_store():
    """Return the existing singleton store actor without creating one."""
    global _handle_cache, _matcher_cache
    if not ray.is_initialized():
        _handle_cache = None
        _matcher_cache = None
        return None
    if _handle_cache is not None:
        return _handle_cache

    _matcher_cache = None
    try:
        _handle_cache = ray.get_actor(_STORE_NAME, namespace=_STORE_NAMESPACE)
    except ValueError:
        return None
    return _handle_cache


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
