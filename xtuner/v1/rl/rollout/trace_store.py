import os
import time
import zlib
from array import array
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, TypedDict

import ray
from pydantic import BaseModel, ConfigDict, Field

from xtuner.v1.data_proto.rl_data import RolloutState, discard_rollout_state
from xtuner.v1.rl.tool_protocol import ToolTurn
from xtuner.v1.utils import get_logger

from .trace_selection import _select_train_trace_segments, _trace_message_key


_STORE_NAME = "rollout_trace_store"
_STORE_NAMESPACE = "xtuner_rollout"
_handle_cache: Any = None
_MULTIMODAL_PREFIX = "native-mm-prefix:"


def slice_delta_after_prefix(prompt_text: str, matched_prefix: str | int, shared_stop_text: str = "") -> str:
    matched_len = matched_prefix if isinstance(matched_prefix, int) else len(matched_prefix)
    delta = prompt_text[matched_len:]
    if shared_stop_text and delta:
        stripped = delta.lstrip("\n")
        if stripped.startswith(shared_stop_text):
            return stripped[len(shared_stop_text) :]
    return delta


def _matches_multimodal_prefix_contract(
    seg: "TokenizedSegment | TextPrefix", message_keys: list[str] | None, tools: Any = None
) -> bool:
    if message_keys is None:
        return True
    if seg.tools != tools or not seg.messages or len(seg.messages) > len(message_keys):
        return False
    seg_keys = [_trace_message_key(m, ignore_reasoning=(m.get("role") == "assistant")) for m in seg.messages]
    return message_keys[: len(seg_keys)] == seg_keys


def _has_unrendered_committed_descendant(node: "TreeNode") -> bool:
    """Return True if any committed multimodal descendant lacks a
    rendered_prompt."""
    stack = list(node.children.values())
    while stack:
        cur = stack.pop()
        seg = cur.value
        if (
            isinstance(seg, TokenizedSegment)
            and seg.finish_reason is not None
            and seg.image_keys is not None
            and seg.rendered_prompt is None
        ):
            return True
        stack.extend(cur.children.values())
    return False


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


def _common_prefix_len(left: str, right: str) -> int:
    for idx, (left_ch, right_ch) in enumerate(zip(left, right)):
        if left_ch != right_ch:
            return idx
    return min(len(left), len(right))


def _compact_text(text: str, limit: int = 256) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]} ... {text[-half:]}"


def _pack_token_ids(segments: Sequence[Any]) -> bytes:
    """Pack segment token ids into one int32 buffer (no TreeNode metadata)."""
    buf = array("i")
    for segment in segments:
        buf.extend(segment.token_ids)
    return buf.tobytes()


def unpack_token_ids(raw: bytes) -> list[int]:
    """Decode an int32 buffer produced by ``_pack_token_ids``."""
    if not raw:
        return []
    buf = array("i")
    buf.frombytes(raw)
    return buf.tolist()


def _mismatch_window(left: str, right: str, *, radius: int = 160) -> dict[str, Any]:
    prefix_len = _common_prefix_len(left, right)
    start = max(prefix_len - radius, 0)
    end = prefix_len + radius
    return {
        "common_prefix_len": prefix_len,
        "prompt_window": left[start:end],
        "key_window": right[start:end],
    }


def _resolve_routed_experts(expert_keys: List[Any], session_id: str) -> List[Any] | None:
    """Collapse per-node ``expert_key`` values into the exported
    ``routed_experts``.

    The SessionServer's single-phase write guarantees that, within one session,
    either every trace node carries routed experts (MoE) or none of them do
    (dense). This helper enforces that invariant at export time.

    Args:
        expert_keys (List[Any]): One ``expert_key`` per trace node, in path order.
        session_id (str): The session identifier, used only for error messages.

    Returns:
        List[Any] | None: The per-node expert refs for a MoE trace, or ``None``
        when the trace carries no routed experts at all (dense model), so the
        trainer skips routed-expert consumption entirely.
    """
    present = [expert_key is not None for expert_key in expert_keys]
    if not any(present):
        return None
    if all(present):
        return expert_keys
    raise ValueError(
        f"Inconsistent routed_experts in session {session_id!r}: {sum(present)}/{len(present)} trace nodes carry "
        "routed experts; the trace mixes MoE turns with missing-expert turns and cannot be exported."
    )


def _tool_turn_for_segment(seg: "TokenizedSegment", offset: int, size: int) -> ToolTurn | None:
    if (
        seg.labels is not None
        and len(seg.labels) == size
        and seg.finish_reason is not None
        and isinstance(seg.tools, list)
        and seg.tools
        and any(label != -100 for label in seg.labels)
    ):
        return ToolTurn.from_tools(
            offset, offset + size, seg.request_id or "", seg.tools, seg.finish_reason == "length"
        )
    return None


def _collect_tool_turns(nodes: Sequence["TreeNode"]) -> list[ToolTurn]:
    """Collect supervised tool turns in full, unshifted trace coordinates."""
    turns = []
    offset = 0
    for node in nodes:
        seg = node.value
        assert seg is not None
        size = len(seg.token_ids)
        turn = _tool_turn_for_segment(seg, offset, size)
        if turn is not None:
            turns.append(turn)
        offset += size
    return turns


def _assemble_trace(nodes: List["TreeNode"], session_id: str, *, include_tool_turns: bool = False) -> dict:
    """Assemble an exportable trace dict from trie nodes in path order.

    Args:
        nodes (List["TreeNode"]): Trace nodes whose values are
            ``TokenizedSegment`` instances, in chronological order.
        session_id (str): The session identifier, used for error messages.
        include_tool_turns (bool): Include supervised tool spans and per-turn declarations.

    Returns:
        dict: The trace dictionary containing `input_ids`, `labels`,
        `logprobs`, `routed_experts`, `tool_call_count`, `prompt_ids`, and
        `response_ids`. ``tool_call_count`` is the summed per-turn tool-call
        count of the assistant turns on the chain, or ``None`` when any
        assistant turn predates the ``tool_call_count`` field (legacy node).
        ``prompt_ids`` is the session's initial prompt segment and
        ``response_ids`` the contiguous suffix after it (tool-result tokens
        included), so ``input_ids == prompt_ids + response_ids`` holds. Both
        are derived from the trace itself rather than dataset-side prompt ids.
    """
    trace: dict[str, Any] = {"input_ids": [], "labels": [], "logprobs": []}
    expert_keys: List[Any] = []
    tool_call_counts: List[int | None] = []
    for node in nodes:
        node_val = node.value
        if not isinstance(node_val, TokenizedSegment):
            raise TypeError(f"Unexpected trace node value type: {type(node_val)!r}")
        assert node_val.labels is not None
        assert node_val.logprobs is not None
        trace["input_ids"].extend(node_val.token_ids)
        trace["labels"].extend(node_val.labels)
        trace["logprobs"].extend(node_val.logprobs)
        if node_val.image_data:
            trace.setdefault("image_data", []).extend(node_val.image_data)
            if node is not nodes[0]:
                trace["image_data_in_response"] = True
        expert_keys.append(node_val.expert_key)
        if node_val.tool_call_count is not None:
            tool_call_counts.append(node_val.tool_call_count)
        elif any(label != -100 for label in node_val.labels):
            # Assistant turn written before the field existed: count unknown.
            tool_call_counts.append(None)
    trace["routed_experts"] = _resolve_routed_experts(expert_keys, session_id)
    # Ownership marker travels with partial/legacy exports too, so timeout states detach instead of freeing.
    trace["routed_experts_shared"] = bool(getattr(nodes[0].value, "routed_experts_shared", False)) if nodes else False
    trace["tool_call_count"] = None if None in tool_call_counts else sum(tool_call_counts)
    # The first node holds the session's initial prompt segment (the only segment written
    # before any assistant turn), so everything after it is the contiguous response suffix
    # the training stack relies on (env/tool tokens included). A non-prompt head means the
    # chain does not start at the session prompt and offsets would silently drift.
    if nodes:
        head = nodes[0].value
        if not isinstance(head, TokenizedSegment):
            raise TypeError(f"Unexpected trace head value type: {type(head)!r}")
        assert head.labels is not None
        if any(label != -100 for label in head.labels):
            raise ValueError(
                f"Trace head of session {session_id!r} is not a prompt segment: cannot derive response_ids."
            )
        prompt_token_count = len(head.token_ids)
        trace["prompt_ids"] = list(head.token_ids)
    else:
        prompt_token_count = 0
        trace["prompt_ids"] = []
    trace["response_ids"] = list(trace["input_ids"][prompt_token_count:])
    if include_tool_turns:
        trace["tool_turns"] = _collect_tool_turns(nodes)
    return trace


def _latest_chain(trie: "Trie") -> List["TreeNode"]:
    """Return the committed chain ending at the most recently written node.

    ``written_at`` is refreshed on every write (including overwrites), so the
    anchor must be the node with the latest *own* write rather than the deepest
    node of a chain: a replayed attempt may overwrite a shared prefix node and
    stop earlier than the old branch below it. Ties fall back to the longer
    chain (more tokens on the path).

    Args:
        trie (Trie): The session trie to search.

    Returns:
        List[TreeNode]: Valued nodes from the root to the anchor, in path order.
    """
    best_node: Any = None
    best_key: tuple[float, int] = (float("-inf"), -1)
    stack: list[tuple[Any, int]] = [(trie.root, 0)]
    while stack:
        node, token_count = stack.pop()
        if node.value is not None:
            key = (node.written_at, token_count)
            if key > best_key:
                best_key = key
                best_node = node
            token_count += len(node.value.token_ids)
        for child in node.children.values():
            stack.append((child, token_count))

    chain: List["TreeNode"] = []
    while best_node is not None:
        if best_node.value is not None:
            chain.append(best_node)
        best_node = best_node.parent
    return chain[::-1]


class TokenizedSegment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str | None = None
    model_step: int | None = None
    text: str
    token_ids: List[int]
    labels: List[int] | None = Field(default=None, repr=False)
    logprobs: List[float] | None = Field(default=None, repr=False)
    expert_key: Any = Field(default=None, repr=False)
    expert_layout: tuple[int, int, str] | None = Field(default=None, repr=False)
    image_data: list[str] | None = Field(default=None, repr=False)
    image_keys: list[str] | None = Field(default=None, repr=False)
    multimodal_prefix_eligible: bool = False
    rendered_prompt: str | None = Field(default=None, repr=False)
    # Assistant turns only: number of tool calls in that turn (0 = plain reply).
    # ``None`` on prompt-delta segments and on assistant turns written before
    # the field existed; export reports ``None`` when any assistant turn is
    # unknown instead of silently undercounting.
    tool_call_count: int | None = Field(default=None, repr=False)
    # Shared refs survive this store's release through Ray reference counting; legacy refs are freed explicitly.
    routed_experts_shared: bool = False
    length: int | None = None
    # Only a committed response stores transcript metadata. Tokens, versions
    # and routing remain owned by the original Trie nodes on its parent path.
    messages: list[dict[str, Any]] | None = Field(default=None, repr=False)
    tools: Any = Field(default=None, repr=False)
    finish_reason: Literal["stop", "length"] | None = None
    # Trailing special stop token text only when turn finished with "stop" and
    # the template key does not already end with it; "" otherwise.
    shared_stop_text: str = ""

    def model_post_init(self, _):
        if self.labels is None:
            self.labels = [-100] * len(self.token_ids)
        if self.logprobs is None:
            self.logprobs = [0.0] * len(self.token_ids)
        if self.length is None:
            self.length = len(self.token_ids)
        assert len(self.token_ids) == len(self.labels) == len(self.logprobs)


TextLookup = Literal["prepare", "prepare_mm", "trace", "trace_mm"]


@dataclass
class TextPrefix:
    """Compact per-path lookup result (PR #2484 semantics, int32-packed ids).

    Only the data needed by the matched path crosses the RPC boundary, so Ray
    never serializes trie parent/child links. ``matched_chars`` slices the
    rendered prompt text; ``token_count`` splits routed experts; ``routed``
    marks a complete-experts prefix eligible for ``routed_experts_start_len``.
    ``shared_stop_text`` carries the matched leaf's unrendered trailing stop
    token text so callers strip it consistently at the turn boundary.
    """

    matched_chars: int
    segment_count: int
    token_count: int
    routed: bool
    shared_stop_text: str = ""
    token_ids_bytes: bytes = b""
    multimodal_eligible: bool = True
    expert_layout: tuple[int, int, str] | None = None
    has_terminal: bool = False
    messages: list[dict[str, Any]] | None = None
    tools: Any = None


@dataclass
class TreeNode:
    """A node in the prefix tree (Trie).

    Attributes:
        value (Optional[Any]): The value stored in the node.
        parent (Optional["TreeNode"]): The parent node.
        children (dict[str, "TreeNode"]): The child nodes, mapping string tokens to TreeNodes.
        written_at (float): Last-write timestamp; refreshed on create and on overwrite.
    """

    value: Optional[Any]
    parent: Optional["TreeNode"]
    children: dict[str, "TreeNode"] = field(default_factory=dict)
    written_at: float = field(default_factory=time.time)


class Trie:
    def __init__(self):
        """Initialize the prefix tree (Trie)."""
        self.root = TreeNode(value=None, parent=None)

    def _walk(self, text: str, start: TreeNode | None = None) -> tuple[int, TreeNode, list[TreeNode]]:
        """Walk ``text`` with an integer cursor; returns (matched_len,
        last_node, matched_nodes)."""
        node = self.root if start is None else start
        pos = 0
        text_len = len(text)
        matched_nodes: list[TreeNode] = []
        while pos < text_len:
            best_prefix = ""
            for token in node.children:
                if text.startswith(token, pos) and len(token) > len(best_prefix):
                    best_prefix = token
            if not best_prefix:
                break
            node = node.children[best_prefix]
            matched_nodes.append(node)
            pos += len(best_prefix)
        return pos, node, matched_nodes

    @staticmethod
    def _check_conflict(old_value: Any, new_value: Any) -> None:
        if old_value is not None and (
            getattr(old_value, "request_id", None) is not None or getattr(new_value, "request_id", None) is not None
        ):
            # A committed request owns its path prefix; another request must never overwrite or erase it.
            raise ValueError(
                f"Conflicting trace write: old_request_id={getattr(old_value, 'request_id', None)} "
                f"new_request_id={getattr(new_value, 'request_id', None)}"
            )

    def _ensure_from(self, start: TreeNode, suffix: str) -> TreeNode:
        """Walk ``suffix`` from ``start``, creating one node for the
        remainder."""
        pos, node, _ = self._walk(suffix, start)
        if pos < len(suffix):
            child = TreeNode(value=None, parent=node)
            node.children[suffix[pos:]] = child
            node = child
        return node

    def _summarize_path(self, text: str) -> tuple[TextPrefix, TreeNode, list[Any]]:
        """Walk ``text`` once and summarize its valued path segments."""
        pos, node, matched_nodes = self._walk(text)
        segments: list[Any] = [matched.value for matched in matched_nodes if matched.value is not None]
        summary = TextPrefix(
            matched_chars=pos,
            segment_count=len(segments),
            token_count=sum(len(seg.token_ids) for seg in segments),
            routed=bool(segments) and all(seg.expert_key is not None for seg in segments),
            shared_stop_text=segments[-1].shared_stop_text if segments else "",
        )
        return summary, node, segments

    def keys(self) -> List[str]:
        """Get all keys (i.e., strings) stored in the Trie."""
        result = []
        stack = [(self.root, "")]
        while stack:
            node, key = stack.pop()
            if node.value is not None:
                result.append(key)
            stack.extend((child, key + token) for token, child in reversed(list(node.children.items())))
        return result

    def insert(self, key: str, value: Any) -> None:
        """Insert a (key, value) pair into the Trie.

        Args:
            key (str): The key string to insert.
            value (Any): The value to store at the destination node.
        """
        node = self._ensure_from(self.root, key)
        # Conflict check precedes any write so failed writes cannot pollute written_at.
        self._check_conflict(node.value, value)
        node.written_at = time.time()
        node.value = value

    def search(self, text: str, filter_none: bool = False) -> Tuple[str, List["TreeNode"]]:
        """Search for the longest prefix matching the input text.

        Args:
            text (str): The input string to search for.
            filter_none (bool): If True, only returns nodes whose value is not None
                (i.e., nodes where a value was explicitly inserted).

        Returns:
            Tuple[str, List["TreeNode"]]: A tuple containing the matched longest prefix string
            and a list of nodes along the matched path (excluding the root).
        """
        pos, _, matched_nodes = self._walk(text)
        if filter_none:
            matched_nodes = [n for n in matched_nodes if n.value is not None]
        return text[:pos], matched_nodes

    def search_text(self, text: str, mode: TextLookup) -> TextPrefix:
        """Longest-prefix lookup whose result never exposes trie node links.

        ``mode`` selects what crosses the process boundary: ``prepare`` /
        ``prepare_mm`` also pack the matched path's token ids (int32 buffer),
        ``trace`` keeps only the scalars, and the ``*_mm`` variants summarize
        whether the path may act as a multimodal TITO prefix (layout, last
        committed terminal's transcript and tools). Released nodes can still
        match text but contribute neither tokens nor routing.
        """
        result, _, segments = self._summarize_path(text)
        if mode != "trace":
            result.token_ids_bytes = _pack_token_ids(segments)
        if mode in ("prepare_mm", "trace_mm") and segments:
            # A plain-text turn may become a later multimodal request's prefix;
            # only the last committed terminal's transcript and tools are needed.
            result.expert_layout = segments[0].expert_layout
            result.multimodal_eligible = all(
                seg.multimodal_prefix_eligible and seg.image_keys is None and seg.expert_layout == result.expert_layout
                for seg in segments
            )
            if result.multimodal_eligible:
                for seg in reversed(segments):
                    if seg.finish_reason is not None:
                        result.has_terminal = True
                        result.messages, result.tools = seg.messages, seg.tools
                        break
        return result

    def release(self, key: str | None = None):
        """Drop trace ownership; exported and sibling route references remain
        valid.

        If the key is None, the entire Trie is released. Prunes empty branches bottom-up. Request-aware nodes
        detach their routed-expert refs only: sibling segments and trainers borrow the same refs, so Ray
        reference counting decides when they die. Legacy nodes keep the explicit free contract.

        Args:
            key (Optional[str]): The key string whose associated nodes should be released.
                If None, releases the entire tree.
        """
        if key is None:
            # Drop only this store's ownership. Borrowers retain live refs.
            stack = [self.root]
            while stack:
                node = stack.pop()
                stack.extend(node.children.values())
                if node.value is not None and not getattr(node.value, "routed_experts_shared", False):
                    _free_ray_refs(node.value)
                node.value = None
                node.children.clear()
                node.parent = None
            return

        node, pos = self.root, 0
        path = []
        while pos < len(key):
            best_prefix = ""
            for token in node.children:
                if key.startswith(token, pos) and len(token) > len(best_prefix):
                    best_prefix = token

            if best_prefix:
                path.append((node, best_prefix))
                node = node.children[best_prefix]
                pos += len(best_prefix)
            else:
                return

        if node.value is not None:
            if not getattr(node.value, "routed_experts_shared", False):
                _free_ray_refs(node.value)
            node.value = None

        for parent, token in reversed(path):
            child_node = parent.children[token]
            if child_node.value is None and not child_node.children:
                del parent.children[token]
            else:
                break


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
    """Actor for managing trace stores (Tries) across different rollout
    sessions."""

    def __init__(self, shard_count: int = 1):
        """Initialize the rollout trace store actor."""
        self.sessions: Dict[str, Trie] = {}
        self.objects: Dict[str, ray.ObjectRef] = {}
        self.updated_at: Dict[str, float] = {}
        self._discarded_sessions: set[str] = set()
        self._shard_count = int(shard_count)

    def shard_count(self) -> int:
        """Return the declared shard count of this store deployment."""
        return self._shard_count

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
    ):
        """Return the exported traces, or (traces, stats) when requested.

        Request terminals are enumerated only for this export. No second node store, cached ancestry or reconstructed
        training tokens are retained. An incomplete session returns the original Failure in either mode. If labels are
        malformed, stats is None and the trace stays with its existing consumer so normal validation and cleanup retain
        ownership.

        By default, ``mask_truncated_turns=True`` masks labels on turns with ``finish_reason == "length"`` to ``-100``
        while preserving terminal ``finish_reason`` and earlier normal turns; callers that rely on supervising
        truncated leaves (such as ``OverlongRLOO``) may pass ``mask_truncated_turns=False``.
        """
        from mini_agent import Failure

        trie = self.sessions.get(session_id)
        if trie is None:
            return Failure("TRACE_INCOMPLETE", "trace", f"empty committed session {session_id}")
        terminals = []
        stack = [(trie.root, "")]
        while stack:
            node, text = stack.pop()
            stack.extend((child, text + tail) for tail, child in node.children.items())
            value = node.value
            if not isinstance(value, TokenizedSegment) or (value.messages is None and value.finish_reason is None):
                continue
            # 无租约文本轮也记录 finish_reason 供工具审计，但不属于按请求导出的采样终点。
            if value.request_id is None and value.model_step is None and value.messages is None:
                continue
            if not value.request_id or value.messages is None or value.finish_reason is None:
                raise RuntimeError("committed trace terminal is missing sampling provenance or metadata")
            terminals.append((text, node))
        terminals.sort(key=lambda entry: entry[1].written_at)
        records = {node.value.request_id: (text, node) for text, node in terminals}
        if len(records) != len(terminals):
            raise RuntimeError("committed trace contains duplicate request terminals")
        if observed_request_ids is not None:
            if len(set(observed_request_ids)) != len(observed_request_ids):
                return Failure("TRACE_INCOMPLETE", "trace", "repeated observed request ID")
            if not set(observed_request_ids) <= records.keys():
                return Failure("TRACE_INCOMPLETE", "trace", "missing observed request records")
            selected = {rid: records[rid] for rid in observed_request_ids}
        else:
            selected = records
        if not selected:
            return Failure("TRACE_INCOMPLETE", "trace", "empty observed session")

        # An explicit observation set must cover every real path owner. Node
        # IDs never fill missing client observations. Corruption still raises.
        parents, depths = set(), {}
        observed_nodes: dict[int, TokenizedSegment] = {}
        for rid, (_, terminal) in selected.items():
            node, depth = terminal, 0
            while node is not trie.root:
                segment = node.value
                if not isinstance(segment, TokenizedSegment) or not segment.request_id or segment.model_step is None:
                    raise RuntimeError("committed trace segment is missing sampling provenance")
                if segment.request_id not in records:
                    raise RuntimeError("committed trace contains an unrelated request")
                if segment.request_id not in selected:
                    return Failure("TRACE_INCOMPLETE", "trace", "trace contains an unobserved ancestor")
                if return_stats:
                    observed_nodes[id(node)] = segment
                if node is not terminal and segment.finish_reason is not None:
                    parents.add(segment.request_id)
                depth += 1
                node = node.parent
            depths[rid] = depth

        ordered = list(selected)
        _, selection = _select_train_trace_segments(
            [
                {
                    "messages": selected[rid][1].value.messages,
                    "tools": selected[rid][1].value.tools,
                    "request_ids": [rid],
                }
                for rid in ordered
            ],
            enabled=enable_last_assistant_rollback,
        )
        retained = {ordered[index] for index in selection["retained_segment_indices"]}
        # Determine leaves before rollback: deleting a child cannot promote an
        # ancestor into a fresh training sample.
        leaves = [rid for rid in ordered if rid not in parents and rid in retained]
        leaves.sort(key=lambda rid: depths[rid], reverse=True)
        claimed: set[int] = set()
        truncated_masked_node_ids: set[int] = set()
        exported = []
        for rid in leaves:
            text, terminal = selected[rid]
            expected_ids = [request_id for request_id in ordered if request_id != rid] + [rid]
            trace = self.export_training_trace(session_id, text, expected_request_ids=expected_ids)
            if require_routed_experts and trace["routed_experts"] is None:
                return Failure("TRACE_INCOMPLETE", "trace", "trace is missing routed experts")
            path, node = [], terminal
            while node is not trie.root:
                path.append(node)
                node = node.parent
            offset = 0
            turns = []
            if all(n.value.labels is not None and len(n.value.labels) == len(n.value.token_ids) for n in path):
                for node in reversed(path):
                    size = len(node.value.token_ids)
                    if id(node) in claimed:
                        trace["labels"][offset : offset + size] = [-100] * size
                    elif mask_truncated_turns and node.value.finish_reason == "length":
                        trace["labels"][offset : offset + size] = [-100] * size
                        truncated_masked_node_ids.add(id(node))
                    elif include_tool_turns:
                        turn = _tool_turn_for_segment(node.value, offset, size)
                        if turn is not None:
                            turns.append(turn)
                    offset += size
            if include_tool_turns:
                trace["tool_turns"] = turns
            # Claim actual shared nodes, not request IDs: another branch may
            # reuse only a request's prompt while keeping its response unique.
            claimed.update(id(node) for node in path)
            exported.append({**trace, "finish_reason": terminal.value.finish_reason})
        if not return_stats:
            return exported

        # 按原始节点的标签确认生成量。零 token 回复可在全掩码的 prompt 上结束。
        uncovered = {rid: 0 for rid in ordered if id(selected[rid][1]) not in claimed}
        observed = 0
        truncated_masked = 0
        for node_id, segment in observed_nodes.items():
            labels = segment.labels
            if labels is None or len(labels) != len(segment.token_ids):
                # 标签不完整时无法出具统计，仍由原训练转换负责验证和清理。
                return exported, None
            generated = len(labels) - labels.count(-100)
            observed += generated
            if generated and node_id not in claimed:
                owner = segment.request_id
                assert owner is not None  # Validated while walking the observed paths.
                uncovered[owner] = uncovered.get(owner, 0) + generated
            elif generated and node_id in truncated_masked_node_ids:
                truncated_masked += generated

        # 回滚撤回以消息选择回执为准。共享路径已经监督的标签不再计入丢失。
        rollback_ids = [rid for rid in ordered if rid not in retained]
        ancestor_ids = [rid for rid in ordered if rid in uncovered and rid in retained]
        supervised = sum(len(trace["labels"]) - trace["labels"].count(-100) for trace in exported)
        rollback = sum(uncovered.get(rid, 0) for rid in rollback_ids)
        unpromoted = sum(uncovered[rid] for rid in ancestor_ids)
        assert observed == supervised + rollback + unpromoted + truncated_masked, (
            "Observed response tokens must be fully accounted for"
        )
        stats: TraceExportStats = {
            "observed_generated_tokens": observed,
            "supervised_tokens": supervised,
            "dropped_generated_tokens": observed - supervised,
            "rollback_dropped_tokens": rollback,
            "unpromoted_ancestor_tokens": unpromoted,
            "truncated_masked_tokens": truncated_masked,
            "rollback_dropped_request_ids": rollback_ids,
            "unpromoted_ancestor_request_ids": ancestor_ids,
        }
        return exported, stats

    def get_or_create(self, session_id: str) -> Trie:
        """Get the Trie for a session, or create one if it doesn't exist.

        Args:
            session_id (str): The session identifier.

        Returns:
            Trie: The Trie instance associated with the session.
        """
        if session_id in self._discarded_sessions:
            # 已废弃会话不再入表，避免晚到 search()/keys() 重建永不释放的空 Trie。
            return Trie()
        if session_id not in self.sessions:
            self.sessions[session_id] = Trie()
        return self.sessions[session_id]

    def list_sessions(self) -> List[str]:
        """List all session ids currently stored in the actor."""
        return list(self.sessions.keys())

    def keys(self, session_id: str) -> List[str]:
        """Get all keys (i.e., strings) stored in a session's Trie.

        Args:
            session_id (str): The session identifier.

        Returns:
            List[str]: A list of all keys in the session's Trie.
        """
        trie = self.get_or_create(session_id)
        return trie.keys()

    def insert(self, session_id: str, key: str, value: Any):
        """Insert a (key, value) pair into a session's Trie.

        Args:
            session_id (str): The session identifier.
            key (str): The key string.
            value (Any): The trace segment/value to store.
        """
        if session_id in self._discarded_sessions:
            # 该会话已因未结算废弃，忽略晚到写回，避免重建无人释放的 Trie 并钉住 R3 ObjectRef。
            return None
        trie = self.get_or_create(session_id)
        return trie.insert(key, value)

    def get_turn_tokens(self, session_id: str, request_id: str) -> dict[str, Any]:
        """Return one leased turn's sampled IDs and at most three preceding
        context IDs."""
        trie = self.sessions.get(session_id)
        terminal = None
        stack = [trie.root] if trie is not None and request_id else []
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            segment = node.value
            if (
                not isinstance(segment, TokenizedSegment)
                or segment.request_id != request_id
                or not segment.finish_reason
            ):
                continue
            if (
                terminal is not None
                or segment.model_step is None
                or segment.messages is None
                or not segment.routed_experts_shared
            ):
                raise ValueError("Expected one committed leased turn")
            terminal = node
        if terminal is None:
            raise ValueError("Expected one committed leased turn")

        # 仅按已提交标签取真实输出。空回复的终点可能就是全掩码的 prompt 增量。
        turn = terminal.value
        labels = turn.labels
        if labels is None or len(labels) != len(turn.token_ids):
            raise ValueError("Invalid committed turn labels")
        start = next((i for i, label in enumerate(labels) if label != -100), len(labels))
        output_ids = [token for token, label in zip(turn.token_ids, labels) if label != -100]
        tail = turn.token_ids[max(0, start - 3) : start]
        parent = terminal.parent
        while len(tail) < 3 and parent is not None and parent.parent is not None:
            tail = parent.value.token_ids[len(tail) - 3 :] + tail
            parent = parent.parent
        return {"prompt_tail": tail, "output_ids": output_ids, "finish_reason": turn.finish_reason}

    def find_multimodal_prefix(
        self,
        session_id: str,
        prompt_ids: list[int],
        image_spans: list[tuple[int, int]],
        image_keys: list[str],
        expert_layout: tuple[int, int, str] | None,
        message_keys: list[str] | None = None,
        tools: Any = None,
    ) -> tuple[str, int, int]:
        """Find the longest reusable prefix ending at an unambiguous committed
        response.

        Walks the entire session Trie (including zero-image pure-text ancestors)
        so a pure-text Turn 1 transitions seamlessly into a multimodal Turn 2.
        When the matched parent is a pure-text segment (``image_keys is None``),
        the returned insertion base includes ``_MULTIMODAL_PREFIX`` to isolate
        multimodal child edges from plain-text ``Trie.search``.
        """
        trie = self.sessions.get(session_id)
        if trie is None:
            return "", 0, 0
        image_ends = [end for _, end in image_spans]
        matches: dict[int, tuple[str, int] | None] = {}
        stack = [(k, n, 0, 0) for k, n in trie.root.children.items()]
        while stack:
            key, node, offset, img_off = stack.pop()
            seg = node.value
            if (
                not isinstance(seg, TokenizedSegment)
                or not seg.multimodal_prefix_eligible
                or seg.expert_layout != expert_layout
            ):
                continue
            end = offset + len(seg.token_ids)
            if prompt_ids[offset:end] != seg.token_ids:
                continue
            seg_image_keys = seg.image_keys or []
            img_end = bisect_right(image_ends, end, lo=img_off)
            if (img_end < len(image_spans) and image_spans[img_end][0] < end) or (
                image_keys[img_off:img_end] != seg_image_keys
            ):
                continue
            if (
                seg.finish_reason is not None
                and (seg.token_ids or end < len(prompt_ids))
                and _matches_multimodal_prefix_contract(seg, message_keys, tools)
            ):
                # 同长度有多个匹配兄弟回复时，不能猜测该前缀来自哪次采样。
                insert_base = key if seg.image_keys is not None else key + _MULTIMODAL_PREFIX
                matches[end] = (insert_base, img_end) if end not in matches else None
            stack.extend((key + edge, child, end, img_end) for edge, child in node.children.items())
        best = max(((e, v) for e, v in matches.items() if v is not None), default=None)
        return (best[1][0], best[0], best[1][1]) if best is not None else ("", 0, 0)

    def find_multimodal_text_prefix(
        self,
        session_id: str,
        prompt_text: str,
        image_keys: list[str],
        message_keys: list[str],
        tools: Any = None,
    ) -> tuple[str, list[int], int, bool, str]:
        """Find the longest committed prefix by rendered prompt text, image
        keys, and message keys for multimodal TITO.

        Returns ``(rendered_prefix, token_ids, image_count, prefix_expert_ready,
        shared_stop_text)``, where ``shared_stop_text`` is the leaf segment's
        unrendered trailing stop token text (or ``""`` when none applies).
        """
        trie = self.sessions.get(session_id)
        if trie is None or not prompt_text:
            return "", [], 0, False, ""
        matches: dict[int, tuple[str, TreeNode, int] | None] = {}
        stack = [(k, n, 0) for k, n in trie.root.children.items()]
        while stack:
            key, node, img_off = stack.pop()
            seg = node.value
            if not isinstance(seg, TokenizedSegment) or not seg.multimodal_prefix_eligible:
                continue
            seg_image_keys = seg.image_keys or []
            img_end = img_off + len(seg_image_keys)
            if img_end > len(image_keys) or image_keys[img_off:img_end] != seg_image_keys:
                continue
            node_rendered = seg.rendered_prompt if seg.image_keys is not None else key
            if (
                seg.finish_reason is not None
                and node_rendered
                and prompt_text.startswith(node_rendered)
                and _matches_multimodal_prefix_contract(seg, message_keys, tools)
            ):
                plen = len(node_rendered)
                if seg.token_ids or plen < len(prompt_text):
                    matches[plen] = (node_rendered, node, img_end) if plen not in matches else None
            stack.extend((key + edge, child, img_end) for edge, child in node.children.items())
        best = max(((plen, val) for plen, val in matches.items() if val is not None), default=None)
        if best is None:
            return "", [], 0, False, ""
        rendered, leaf, img_count = best[1]
        segs: list[TokenizedSegment] = []
        cur: TreeNode | None = leaf
        while cur is not None and cur is not trie.root:
            assert isinstance(cur.value, TokenizedSegment)
            segs.append(cur.value)
            cur = cur.parent
        segs.reverse()
        prefix_expert_ready = all(s.expert_key is not None for s in segs) and not _has_unrendered_committed_descendant(
            leaf
        )
        return (
            rendered,
            [tok for s in segs for tok in s.token_ids],
            img_count,
            prefix_expert_ready,
            segs[-1].shared_stop_text,
        )

    def search(self, session_id: str, text: str, filter_none: bool = False):
        """Search the longest prefix in a session's Trie.

        Args:
            session_id (str): The session identifier.
            text (str): The input text to search.
            filter_none (bool): Whether to filter out nodes with no value.

        Returns:
            Tuple[str, List["TreeNode"]]: The matched prefix and matched nodes.
        """
        trie = self.get_or_create(session_id)
        return trie.search(text, filter_none)

    def search_text(self, session_id: str, text: str, mode: TextLookup) -> TextPrefix:
        """Compact text-prefix lookup for one session's Trie.

        Args:
            session_id (str): The session identifier.
            text (str): The rendered prompt text to look up.
            mode (TextLookup): The caller boundary (``prepare``/``prepare_mm``
                from ``on_request``, ``trace``/``trace_mm`` from
                ``on_response``).

        Returns:
            TextPrefix: The matched path's compact summary; never a Trie graph.
        """
        return self.get_or_create(session_id).search_text(text, mode)

    def commit_turn(
        self,
        session_id: str,
        old_prompt: str,
        delta_segment: Any | None,
        response_suffix: str,
        response_segment: Any | None,
        *,
        expected_matched_len: int | None = None,
        expected_prefix_len: int | None = None,
        require_complete_experts: bool = False,
    ) -> None:
        """Verify guards, pre-check both target keys, then atomically write one
        turn."""
        if session_id in self._discarded_sessions:
            return None
        trie = self.get_or_create(session_id)
        prefix, base_node, _ = trie._summarize_path(old_prompt)
        pos = prefix.matched_chars
        actual_prefix_len = prefix.token_count

        # 1. Fail-closed prefix / incremental R3 guards against the latest Trie.
        if expected_matched_len is not None or expected_prefix_len is not None or require_complete_experts:
            if require_complete_experts and (actual_prefix_len != expected_prefix_len or not prefix.routed):
                raise ValueError("Incremental R3 requires an unchanged, complete trace prefix")
            if expected_matched_len is not None and pos != expected_matched_len:
                raise ValueError(
                    f"Trace prefix changed before commit: expected matched_len={expected_matched_len}, got {pos}"
                )
            if expected_prefix_len is not None and actual_prefix_len != expected_prefix_len:
                raise ValueError(
                    f"Trace prefix changed before commit: expected prefix_len={expected_prefix_len}, "
                    f"got {actual_prefix_len}"
                )

        # 2. Pre-check both target keys from the root before mutating the Trie so
        #    overlapping prefixes (e.g., an existing longer edge on an ancestor)
        #    cannot bypass conflict checks or leave a half-written delta node.
        old_prompt_exists = pos == len(old_prompt)
        if delta_segment is not None and old_prompt_exists:
            trie._check_conflict(base_node.value, delta_segment)

        full_response_key = old_prompt + response_suffix
        response_match: tuple[int, TreeNode] | None = None
        if response_segment is not None:
            if not response_suffix:
                # Both segments land on old_prompt.
                existing_val = (
                    delta_segment if delta_segment is not None else (base_node.value if old_prompt_exists else None)
                )
                trie._check_conflict(existing_val, response_segment)
            else:
                rpos, candidate, _ = trie._walk(full_response_key)
                if rpos == len(full_response_key):
                    trie._check_conflict(candidate.value, response_segment)
                response_match = (rpos, candidate)

        # 3. Single-phase mutation: separate timestamps preserve legacy
        #    _latest_chain ordering (response strictly newer than delta).
        if delta_segment is None and response_segment is None:
            return
        delta_node: TreeNode | None = None
        if delta_segment is not None:
            delta_node = base_node if old_prompt_exists else trie._ensure_from(base_node, old_prompt[pos:])
            delta_node.written_at = time.time()
            delta_node.value = delta_segment
        if response_segment is not None:
            if not response_suffix and delta_node is not None:
                resp_node = delta_node
            elif response_match is not None:
                # Reuse the pre-check cursor instead of walking from the root again.
                rpos, candidate = response_match
                resp_node = (
                    candidate
                    if rpos == len(full_response_key)
                    else trie._ensure_from(candidate, full_response_key[rpos:])
                )
            else:
                resp_node = trie._ensure_from(trie.root, full_response_key)
            resp_node.written_at = time.time()
            resp_node.value = response_segment

    def release(self, session_id: str, key: str | None = None):
        """Release Trie nodes and free associated resources for a session.

        Args:
            session_id (str): The session identifier.
            key (str | None): If None, release the whole session Trie and drop the session. Otherwise release only
                the node at ``key`` (used by the SessionServer to drop an orphaned placeholder), keeping the session.
        """
        assert session_id in self.sessions, f"Session ID '{session_id}' not found for release."
        trie = self.sessions.pop(session_id) if key is None else self.sessions[session_id]
        trie.release(key)

    def release_sessions(self, session_ids: list[str], *, discard: bool = False) -> list[str]:
        """Release existing trace sessions in one actor call.

        Args:
            session_ids (list[str]): Session identifiers that no longer own live rollout state.
            discard (bool): Whether to record the sessions as discarded so late trace writes do not
                recreate orphaned Tries.

        Returns:
            list[str]: Session identifiers that existed and were released.
        """
        released_session_ids = []
        for session_id in dict.fromkeys(session_ids):
            if discard:
                self._discarded_sessions.add(session_id)
            if session_id not in self.sessions:
                continue
            self.release(session_id)
            released_session_ids.append(session_id)
        return released_session_ids

    def release_all(self):
        """Release all sessions and free associated resources."""
        self.release_sessions(list(self.sessions))
        self._discarded_sessions.clear()
        self.objects.clear()
        self.updated_at.clear()

    def export_partial_training_trace(self, session_id: str, *, include_tool_turns: bool = False) -> dict:
        """Export the whole session trace without requiring a prompt text.

        Only fully finished turns are stored, so the export ends exactly at
        the last finished turn; an in-progress turn is never included. Use for
        trajectories that cannot render a full prompt text (e.g. timed-out
        rollouts). Returns empty lists when nothing was stored.

        A session with divergent branches (e.g. an expired rollout reusing the
        same session id) exports the most recently written committed chain
        (ties broken by the longer chain) instead of being rejected, so the
        export always matches the latest attempt — the same semantics the
        prompt-matching ``export_training_trace`` gives the normal path —
        while a single-attempt trajectory is still trainable.

        Args:
            session_id (str): The session identifier.
            include_tool_turns (bool): Include tool turns from the finished chain, empty if none.

        Returns:
            dict: The trace dictionary with the same contract as
            ``export_training_trace``.
        """
        trie = self.sessions.get(session_id)
        nodes = _latest_chain(trie) if trie is not None else []
        return _assemble_trace(nodes, session_id, include_tool_turns=include_tool_turns)

    def export_training_trace(
        self,
        session_id: str,
        prompt_text: str,
        *,
        expected_request_ids: list[str] | None = None,
        require_routed_experts: bool = False,
        include_tool_turns: bool = False,
    ) -> dict:
        """Export the stored training trace given a complete prompt text.

        Args:
            session_id (str): The session identifier.
            prompt_text (str): The complete assembled prompt string to look up.
            expected_request_ids (list[str] | None): Request ids carried by the Agent transcript. When given,
                the export validates cross-request provenance and returns the strict suffix fields.
            require_routed_experts (bool): Require routed experts on every node (MoE training).
            include_tool_turns (bool): Include supervised tool turns without masking truncated turns.

        Returns:
            dict: The trace dictionary containing `input_ids`, `labels`, `logprobs`, `routed_experts`,
                `routed_experts_shared` and `tool_call_count`. The strict provenance path additionally returns
                `prompt_ids`, `response_ids`, `response_model_steps` and `request_ids`.

        Raises:
            ValueError: If the prompt_text does not completely match the trace keys in the session, or the
                requested provenance contract does not hold.
        """
        nodes = self._match_nodes(session_id, prompt_text)
        trace = _assemble_trace(nodes, session_id, include_tool_turns=include_tool_turns)
        input_ids: list[int] = trace["input_ids"]
        versions: list[int | None] = []
        path_ids: list[str] = []
        for node in nodes:
            node_val = node.value
            if not isinstance(node_val, TokenizedSegment):
                raise TypeError(f"Unexpected trace node value type: {type(node_val)!r}")
            versions.extend([node_val.model_step] * len(node_val.token_ids))
            if node_val.request_id is not None and node_val.request_id not in path_ids:
                path_ids.append(node_val.request_id)
        shared = getattr(nodes[0].value, "routed_experts_shared", False) if nodes else False

        if expected_request_ids is None:
            # Legacy export keeps its original behavior; the strict suffix fields stay out.
            return trace

        if require_routed_experts and not trace["routed_experts"]:
            raise ValueError("MoE training requires routed experts on every trace node")
        if not nodes:
            raise ValueError("A provenance export requires a non-empty committed trace path")
        # The real prompt comes from the first prompt-only node, not from the dataset template that started the Agent.
        first = nodes[0].value
        assert isinstance(first, TokenizedSegment)
        if any(label != -100 for label in first.labels or []):
            raise ValueError("The first trace node must be prompt-only")
        prompt_ids = list(first.token_ids)
        response_ids = input_ids[len(prompt_ids) :]
        response_steps = versions[len(prompt_ids) :]
        if (
            not expected_request_ids
            or not path_ids
            or expected_request_ids[-1] != path_ids[-1]
            or not set(path_ids).issubset(expected_request_ids)
        ):
            raise ValueError("Transcript request IDs do not match this trace path")
        # Every transcript request must exist somewhere in this session; branches may diverge, so only subset holds.
        missing = set(expected_request_ids)
        stack = [self.get_or_create(session_id).root]
        while stack and missing:
            node = stack.pop()
            if node.value is not None:
                node_request_id = getattr(node.value, "request_id", None)
                if node_request_id is not None:
                    missing.discard(node_request_id)
            stack.extend(node.children.values())
        if missing or any(step is None for step in response_steps):
            raise ValueError("Transcript references uncommitted requests or missing token versions")
        return {
            "input_ids": input_ids,
            "labels": trace["labels"],
            "logprobs": trace["logprobs"],
            "tool_call_count": trace["tool_call_count"],
            "prompt_ids": prompt_ids,
            "response_ids": response_ids,
            "response_model_steps": response_steps,
            "request_ids": path_ids,
            "routed_experts": trace["routed_experts"],
            "routed_experts_shared": shared,
            **({"tool_turns": trace["tool_turns"]} if include_tool_turns else {}),
            **({"image_data": trace["image_data"]} if "image_data" in trace else {}),
            **({"image_data_in_response": True} if trace.get("image_data_in_response") else {}),
        }

    def _match_nodes(self, session_id: str, prompt_text: str) -> List["TreeNode"]:
        trie = self.get_or_create(session_id)
        key, nodes = trie.search(prompt_text, filter_none=True)
        if prompt_text == key:
            return nodes
        session_keys = trie.keys()
        key_summaries = [
            {
                "idx": idx,
                "len": len(session_key),
                "text": _compact_text(session_key),
                "mismatch": _mismatch_window(prompt_text, session_key),
            }
            for idx, session_key in enumerate(session_keys[:8])
        ]
        debug_message = (
            "[TraceStore] prompt mismatch "
            f"session={session_id!r} prompt_len={len(prompt_text)} "
            f"matched_len={len(key)} key_count={len(session_keys)} "
            f"prompt={_compact_text(prompt_text)!r} key_summaries={key_summaries!r}"
        )
        get_logger().error(debug_message)
        raise ValueError(
            f"Prompt text does not match any trace key in session {session_id!r}: "
            f"prompt_len={len(prompt_text)} matched_len={len(key)} key_count={len(session_keys)}. "
            "See the logged '[TraceStore] prompt mismatch' report for the full diff."
        )

    def get_objects(self, keys: list[str]) -> list[ray.ObjectRef]:
        """Fetch ray.ObjectRef elements by their keys.

        Args:
            keys (list[str]): The list of object keys to retrieve.

        Returns:
            list[ray.ObjectRef]: The mapped ray.ObjectRefs.
        """
        return [self.objects[key] for key in keys if key in self.objects]


_SESSION_SHARD_METHODS = frozenset(
    {
        "search",
        "search_text",
        "insert",
        "commit_turn",
        "export_session",
        "export_training_trace",
        "export_partial_training_trace",
        "keys",
        "release",
        "get_or_create",
        "get_turn_tokens",
        "find_multimodal_prefix",
        "find_multimodal_text_prefix",
        "_match_nodes",
    }
)
_FANOUT_SHARD_METHODS = frozenset({"release_sessions", "list_sessions", "release_all", "get_objects"})
_ALL_SHARD_METHODS = _SESSION_SHARD_METHODS | _FANOUT_SHARD_METHODS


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

    def remote(self, *args, **kwargs):
        return self._handle._remote(self._name, args, kwargs)


class ShardedTraceStoreHandle:
    """Thin cross-node sharded handle matching ``RolloutTraceStore``'s RPC
    surface."""

    def __init__(self, shards: Sequence[Any]):
        self._shards = tuple(shards)
        if not self._shards:
            raise ValueError("ShardedTraceStoreHandle requires at least one shard")

    def _shard_for(self, session_id: Any):
        return self._shards[_session_shard_index(session_id, len(self._shards))]

    def _remote(self, name: str, args: tuple, kwargs: dict):
        if name in _SESSION_SHARD_METHODS:
            session_id = args[0] if args else kwargs["session_id"]
            return getattr(self._shard_for(session_id), name).remote(*args, **kwargs)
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
                if bucket
            ]
            if len(refs) == 1:
                return refs[0]
            return _reduce_shard_results.remote(*refs, ordered_ids=ordered)
        if name == "list_sessions":
            refs = [shard.list_sessions.remote() for shard in self._shards]
            return _reduce_shard_results.remote(*refs)
        if name == "release_all":
            refs = [shard.release_all.remote() for shard in self._shards]
            return _reduce_shard_results.remote(*refs)
        if name == "get_objects":
            keys = list(args[0] if args else kwargs["keys"])
            refs = [shard.get_objects.remote(keys) for shard in self._shards]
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


def _validate_declared_shard_count(shard0: Any, expected: int | None) -> int:
    declared = int(ray.get(shard0.shard_count.remote()))
    if declared < 1:
        raise ValueError(f"RolloutTraceStore shard 0 reported invalid shard_count={declared}")
    if expected is not None and declared != expected:
        raise ValueError(f"RolloutTraceStore shard count mismatch: configured {expected}, cluster declared {declared}")
    return declared


def _get_or_create_shard(index: int, *, shard_count: int, node_ids: list[str]) -> Any:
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
    return actor_class.options(**options).remote(shard_count=shard_count)


def _connect_or_spawn_shards(shard0: Any, declared: int) -> tuple[Any, ...]:
    node_ids = _alive_cpu_node_ids()
    shards = [shard0]
    for index in range(1, declared):
        shards.append(_get_or_create_shard(index, shard_count=declared, node_ids=node_ids))
    return tuple(shards)


def _discover_existing_shards(shard0: Any, declared: int) -> list[Any]:
    """Attach only when shard 0's declared shard set is completely present."""
    shards = [shard0]
    for index in range(1, declared):
        try:
            shards.append(ray.get_actor(_shard_actor_name(index), namespace=_STORE_NAMESPACE))
        except ValueError:
            return []
    return shards


def get_store():
    """Process-local cached handle to the store actor(s).

    Shard 0 always uses the reserved ``(namespace, name)`` pair; additional
    shards are named ``<store>_shard_<i>``. ``get_if_exists=True`` attaches to
    an existing deployment atomically, while an explicit
    ``XTUNER_TRACE_STORE_SHARDS`` must match its declared shard count. A
    single-shard deployment returns the raw ``ActorHandle`` with no wrapper.

    Returns:
        ActorHandle: Handle to the ``RolloutTraceStore`` actor (or sharded handle).
    """
    global _handle_cache
    if _handle_cache is not None:
        return _handle_cache

    configured = _configured_shard_count()
    node_ids = _alive_cpu_node_ids()
    shard0 = _get_or_create_shard(0, shard_count=configured or 1, node_ids=node_ids)
    declared = _validate_declared_shard_count(shard0, expected=configured)
    if declared == 1:
        _handle_cache = shard0
        return _handle_cache
    _handle_cache = ShardedTraceStoreHandle(_connect_or_spawn_shards(shard0, declared))
    return _handle_cache


# reasoning rl may be not initialized
def get_existing_store():
    """Return the existing store handle without creating actors."""
    global _handle_cache
    if not ray.is_initialized():
        _handle_cache = None
        return None
    if _handle_cache is not None:
        return _handle_cache

    configured = _configured_shard_count()
    try:
        shard0 = ray.get_actor(_STORE_NAME, namespace=_STORE_NAMESPACE)
    except ValueError:
        return None
    declared = _validate_declared_shard_count(shard0, expected=configured)
    if declared == 1:
        _handle_cache = shard0
        return _handle_cache
    shards = _discover_existing_shards(shard0, declared)
    if not shards:
        return None
    _handle_cache = ShardedTraceStoreHandle(shards)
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

    Sessions released by the trace store have already freed their routed-expert references. Detach those references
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


if __name__ == "__main__":
    print("=== 评估使用 Trie 加速 tokenize.py 避免多轮对话重复 tokenization ===")

    # 1. 初始化
    trie = Trie()

    # 2. 模拟增量 Tokenize 输出
    def mock_segment_tokenize(segment_text: str, is_assistant_response: bool):
        tok_len = max(1, len(segment_text) // 4)
        if is_assistant_response:
            return {
                "segment_text": segment_text,
                "token_ids": [1000] * tok_len,
                "labels": [1000] * tok_len,  # 模型真实生成内容，参与 Loss 计算
                "logprobs": [-0.1] * tok_len,  # 拥有真实的概率分布
            }
        else:
            return {
                "segment_text": segment_text,
                "token_ids": [1000] * tok_len,
                "labels": [-100] * tok_len,  # 模板/用户文本被掩蔽 (Mask)
                "logprobs": [0.0] * tok_len,
            }

    # 3. 定义两轮对话的四个增量片段，明确分离“非模型生成段”与“模型生成段”
    non_asst_str1 = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nHello!<|im_end|>\n<|im_start|>assistant\n"
    asst_str1 = "Hi there!<|im_end|>"
    non_asst_str2 = "\n<|im_start|>user\nIntroduce yourself.<|im_end|>\n<|im_start|>assistant\n"
    asst_str2 = "I am an AI assistant created to help you.<|im_end|>"

    # 4. 模拟运行流：我们在每收到一个新的增量片段时，将“至今为止的整个 Prefix String”作为 key，
    #    且把“最新计算好的增量 Token 状态”作为 value 存入 Trie。

    print("\n[Step 1] 处理第一轮 non_assistant 提示...")
    current_prefix = non_asst_str1
    val1 = mock_segment_tokenize(non_asst_str1, is_assistant_response=False)
    trie.insert(current_prefix, val1)

    print("[Step 2] 模型生成了第一轮回复，将其追加...")
    current_prefix += asst_str1
    val2 = mock_segment_tokenize(asst_str1, is_assistant_response=True)
    trie.insert(current_prefix, val2)

    print("[Step 3] 追加第二轮 non_assistant 提示...")
    current_prefix += non_asst_str2
    val3 = mock_segment_tokenize(non_asst_str2, is_assistant_response=False)
    trie.insert(current_prefix, val3)

    # 5. 模拟一次线上推理 / 强化学习推演的过程
    # 假设我们现在需要对一段更长的请求（第二轮模型开始生成前）的完整 prompt 进行处理：
    turn2_prompt = non_asst_str1 + asst_str1 + non_asst_str2

    print(f"\n[Search] 收到需要 tokenizer 计算的长 Prompt (总长 {len(turn2_prompt)} 字符)")
    prefix, nodes = trie.search(turn2_prompt)

    # 6. 从前缀树中收集沿路径出现的所有 value
    cached_length = 0
    reconstructed_labels = []
    reconstructed_string_parts = []

    for node in nodes:
        if node.value is not None:
            val = node.value
            cached_length += len(val["segment_text"])
            reconstructed_labels.extend(val["labels"])
            reconstructed_string_parts.append(val["segment_text"])
            print(
                f"   -> 命中缓存片段: {repr(val['segment_text'][:30])}..., 长度: {len(val['segment_text'])}, 掩蔽标记({val['labels'][0]}): {len(val['labels'])} tokens"
            )

    reconstructed_string = "".join(reconstructed_string_parts)
    print(f"\n   -> 测试字符串重建: {reconstructed_string == turn2_prompt[:cached_length]}")

    print("\n[Result] 统计验证：")
    print(f"  -> Cache 命中的总字符长度: {cached_length} / {len(turn2_prompt)}")

    if cached_length == len(turn2_prompt):
        print("  -> 🥳 完美！整个 Prompt 都命中了 Trie 缓存内容，完全不需要调用 tokenizer.encode 进行重复处理！")
    else:
        unmatched_text = turn2_prompt[cached_length:]
        print(f"  -> 剩下实际需要交给 tokenizer 的未命中部分: {unmatched_text!r}")
    trie.release()
