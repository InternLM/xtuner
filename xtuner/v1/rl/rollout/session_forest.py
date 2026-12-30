"""只追加事实森林（I1-I7）。

纯内存数据结构，零 Ray / aiohttp / 模板依赖：
- 1 TurnNode = 1 次已提交生成，边为 parent_seq -> seq；
- 逻辑序 seq 取代墙钟排序；
- 跨进程边界只输出 int32 打包的紧凑 PrefixMatch。
"""

from __future__ import annotations

import math
from array import array
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Literal, Sequence

from .message_matcher import MessageMatcher


class SessionPhase(str, Enum):
    ACTIVE = "active"
    FINALIZED = "finalized"
    ABORTED = "aborted"


def pack_token_ids(chunks: Sequence[Sequence[int]]) -> bytes:
    """将命中路径上多段 token_ids 打包为单个 int32 字节缓冲。"""
    buf = array("i")
    try:
        for chunk in chunks:
            buf.extend(chunk)
    except OverflowError as exc:
        raise OverflowError(f"token ids must fit in signed int32: {exc}") from exc
    return buf.tobytes()


def unpack_token_ids(raw: bytes) -> list[int]:
    if not raw:
        return []
    buf = array("i")
    buf.frombytes(raw)
    return buf.tolist()


@dataclass(frozen=True, slots=True)
class TurnNode:
    """不可变事实节点：构造期强制 completion_logprobs 与生成 token 等长且有限。"""

    seq: int
    request_id: str | None
    parent_seq: int | None
    model_step: int | None

    prompt_delta_ids: tuple[int, ...]
    completion_ids: tuple[int, ...]
    completion_logprobs: tuple[float, ...]
    expert_ref: Any | None
    expert_layout: tuple[int, int, str] | None
    routed_experts_shared: bool

    delta_messages: tuple[dict[str, Any], ...]
    tools: Any
    template_args: dict[str, Any]
    media_keys: tuple[str, ...]
    media_data: tuple[Any, ...]
    finish_reason: Literal["stop", "length"] | None
    tool_call_count: int | None
    shared_stop_text: str
    committed_at: float

    multimodal_prefix_eligible: bool = False
    # 多模态模板渲染失败时为 False；用于禁用增量 R3 偏移（替代旧 Trie 的渲染前缀键）。
    template_rendered: bool = True
    # 本节点已完成的全局 64-row R3 块摘要及其未完成尾块（相对整条会话对齐）。
    route_block_hashes: tuple[tuple[int, int], ...] | None = None
    route_pending_bytes: bytes = b""
    route_pending_rows: int = 0
    route_pending_hash: int | None = None

    def __post_init__(self) -> None:
        if len(self.completion_ids) != len(self.completion_logprobs):
            raise ValueError("completion_ids and completion_logprobs length mismatch")
        if any(not math.isfinite(lp) for lp in self.completion_logprobs):
            raise ValueError("completion_logprobs must contain only finite floats")

    @classmethod
    def build_unsequenced(cls, **kwargs: Any) -> TurnNode:
        return cls(seq=-1, **kwargs)

    @property
    def total_tokens(self) -> int:
        return len(self.prompt_delta_ids) + len(self.completion_ids)


@dataclass(frozen=True, slots=True)
class PrefixMatch:
    """跨越 Ray Actor 边界的紧凑匹配摘要（绝不携带节点引用或旁支）。"""

    parent_seq: int | None
    matched_message_count: int
    matched_media_count: int
    token_count: int
    routed: bool
    expert_layout: tuple[int, int, str] | None
    multimodal_prefix_eligible: bool
    shared_stop_text: str
    token_ids_bytes: bytes
    parent_messages: tuple[dict[str, Any], ...]
    parent_finish_reason: Literal["stop", "length"] | None
    rejected_phase: SessionPhase | None = None
    # 诊断位（不参与相等比较）：当前会话是否已有已提交节点，用于区分首次请求与历史失配。
    has_committed_nodes: bool = field(default=False, compare=False)
    # 轻量分叉诊断摘要（不参与相等比较）：仅在非叶续写/失配时由分类器生成。
    mismatch_reason: str | None = field(default=None, compare=False)
    # 路径末节点的全局块摘要未完成尾块（用于后继 turn 续算 64-row 对齐摘要）。
    route_pending_bytes: bytes = field(default=b"", compare=False)
    route_pending_rows: int = field(default=0, compare=False)
    route_digest_valid: bool = field(default=True, compare=False)

    @classmethod
    def empty(cls, *, rejected_phase: SessionPhase | None = None) -> PrefixMatch:
        return cls(
            parent_seq=None,
            matched_message_count=0,
            matched_media_count=0,
            token_count=0,
            routed=False,
            expert_layout=None,
            multimodal_prefix_eligible=False,
            shared_stop_text="",
            token_ids_bytes=b"",
            parent_messages=(),
            parent_finish_reason=None,
            rejected_phase=rejected_phase,
        )


def _classify_message_mismatch(stored: dict[str, Any], incoming: dict[str, Any], matcher: MessageMatcher) -> str:
    """仅在分叉诊断路径调用：返回单条消息首个失配维度摘要。"""
    if (
        stored.get("role") != incoming.get("role")
        or stored.get("name") != incoming.get("name")
        or stored.get("tool_call_id") != incoming.get("tool_call_id")
    ):
        return "role_diff"
    if not matcher.matches(
        {k: v for k, v in stored.items() if k != "tool_calls"},
        {k: v for k, v in incoming.items() if k != "tool_calls"},
    ):
        return "content_diff"
    if stored.get("tool_calls") != incoming.get("tool_calls"):
        return "tool_args_diff"
    return "message_diff"


def _classify_mismatch_reason(
    candidates: Sequence[TurnNode],
    *,
    messages: list[dict[str, Any]],
    tools: Any,
    template_args: dict[str, Any],
    media_keys: tuple[str, ...],
    matcher: MessageMatcher,
    require_multimodal_eligible: bool,
) -> str:
    """仅在分叉诊断路径调用：按请求头逐维比较候选子节点并返回首个失配原因。"""
    for node in candidates:
        if node.template_args != template_args:
            return "template_args_diff"
        if not matcher.tools_equal(node.tools, tools):
            return "tools_diff"
        if node.media_keys != media_keys[: len(node.media_keys)]:
            return "media_diff"
        if require_multimodal_eligible and not node.multimodal_prefix_eligible:
            return "multimodal_ineligible"
        if len(messages) < len(node.delta_messages):
            return "message_count_shorter"
        for stored, incoming in zip(node.delta_messages, messages):
            if not matcher.matches(stored, incoming):
                return _classify_message_mismatch(stored, incoming, matcher)
    return "message_diff"


class SessionForest:
    """单会话只追加事实森林（1 会话 = 1 实例）。"""

    def __init__(self, session_id: str, *, max_nodes: int = 4096) -> None:
        self.session_id = session_id
        self.max_nodes = max_nodes
        self.phase = SessionPhase.ACTIVE
        self._next_seq = 0
        self.nodes: dict[int, TurnNode] = {}
        self.children: dict[int | None, list[int]] = {None: []}
        self.by_request_id: dict[str, int] = {}

    def append_node(self, payload: TurnNode) -> int:
        if self.phase is not SessionPhase.ACTIVE:
            raise RuntimeError(f"Session {self.session_id} is {self.phase.value}")
        if len(self.nodes) >= self.max_nodes:
            raise RuntimeError(f"Session {self.session_id} exceeded max_nodes={self.max_nodes}")
        if payload.parent_seq is not None and payload.parent_seq not in self.nodes:
            raise ValueError(f"Unknown parent_seq={payload.parent_seq}")
        if payload.request_id is not None and payload.request_id in self.by_request_id:
            raise ValueError(f"Duplicate request_id={payload.request_id}")

        seq = self._next_seq
        self._next_seq += 1
        tools = payload.tools
        if payload.parent_seq is not None:
            parent_tools = self.nodes[payload.parent_seq].tools
            # 链上 tools 不变时复用父节点引用，配合 match_prefix 按对象身份缓存避免百轮重复深比。
            if tools is not parent_tools and tools == parent_tools:
                tools = parent_tools
        node = replace(payload, seq=seq, tools=tools)
        self.nodes[seq] = node
        self.children.setdefault(node.parent_seq, []).append(seq)
        self.children[seq] = []
        if node.request_id is not None:
            self.by_request_id[node.request_id] = seq
        return seq

    def path_to(self, seq: int) -> list[TurnNode]:
        chain: list[TurnNode] = []
        cur: int | None = seq
        while cur is not None:
            node = self.nodes[cur]
            chain.append(node)
            cur = node.parent_seq
        chain.reverse()
        return chain

    def match_prefix(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: Any,
        template_args: dict[str, Any],
        media_keys: tuple[str, ...],
        matcher: MessageMatcher,
        require_multimodal_eligible: bool = False,
    ) -> PrefixMatch:
        """自顶向下按 MessageMatcher + tools + template_args + media_keys
        找最深匹配节点。"""
        if self.phase is not SessionPhase.ACTIVE:
            return PrefixMatch.empty(rejected_phase=self.phase)

        media_keys = tuple(media_keys)
        # score=(matched_messages, matched_media) -> unique path or None when ambiguous
        matches: dict[tuple[int, int], list[TurnNode] | None] = {}
        tools_cache: dict[int, bool] = {}

        stack: list[tuple[TurnNode, list[TurnNode], int, int]] = [
            (self.nodes[seq], [], 0, 0) for seq in reversed(self.children.get(None, ()))
        ]
        while stack:
            node, path, msg_off, med_off = stack.pop()
            n_msg, n_med = len(node.delta_messages), len(node.media_keys)
            if msg_off + n_msg > len(messages) or med_off + n_med > len(media_keys):
                continue
            if require_multimodal_eligible and not node.multimodal_prefix_eligible:
                continue
            if node.template_args != template_args:
                continue
            tools_id = id(node.tools)
            tools_ok = tools_cache.get(tools_id)
            if tools_ok is None:
                tools_ok = matcher.tools_equal(node.tools, tools)
                tools_cache[tools_id] = tools_ok
            if not tools_ok:
                continue
            if node.media_keys != media_keys[med_off : med_off + n_med]:
                continue
            if not all(matcher.matches(stored, messages[msg_off + i]) for i, stored in enumerate(node.delta_messages)):
                continue
            next_path = [*path, node]
            next_msg = msg_off + n_msg
            next_med = med_off + n_med
            score = (next_msg, next_med)
            matches[score] = None if score in matches else next_path
            for seq in reversed(self.children.get(node.seq, ())):
                stack.append((self.nodes[seq], next_path, next_msg, next_med))

        best_key = max((key for key, path in matches.items() if path is not None), default=None)
        mismatch_reason: str | None = None
        if best_key is None:
            if not self.nodes:
                mismatch_reason = "new_root"
            elif any(path is None for path in matches.values()):
                mismatch_reason = "ambiguous_sibling"
            else:
                mismatch_reason = _classify_mismatch_reason(
                    [self.nodes[seq] for seq in self.children.get(None, ())],
                    messages=messages,
                    tools=tools,
                    template_args=template_args,
                    media_keys=media_keys,
                    matcher=matcher,
                    require_multimodal_eligible=require_multimodal_eligible,
                )
            return replace(
                PrefixMatch.empty(),
                has_committed_nodes=bool(self.nodes),
                mismatch_reason=mismatch_reason,
            )
        msg_cnt, med_cnt = best_key
        best_path = matches[best_key]
        assert best_path is not None
        if self.children.get(best_path[-1].seq):
            if any(p is None and score > best_key for score, p in matches.items()):
                mismatch_reason = "ambiguous_sibling"
            else:
                mismatch_reason = _classify_mismatch_reason(
                    [self.nodes[seq] for seq in self.children[best_path[-1].seq]],
                    messages=messages[msg_cnt:],
                    tools=tools,
                    template_args=template_args,
                    media_keys=media_keys[med_cnt:],
                    matcher=matcher,
                    require_multimodal_eligible=require_multimodal_eligible,
                )
        chunks = [c for n in best_path for c in (n.prompt_delta_ids, n.completion_ids) if c]
        full_msgs = tuple(m for n in best_path for m in n.delta_messages)
        routed = all(n.expert_ref is not None for n in best_path)
        if require_multimodal_eligible and routed and not all(n.template_rendered for n in best_path):
            # 祖先链存在模板未渲染的多模态节点时禁用增量 R3 偏移，不受无关旁支/失败子节点干扰。
            routed = False
        route_digest_valid = all(n.route_block_hashes is not None for n in best_path)
        route_pending_bytes = best_path[-1].route_pending_bytes if route_digest_valid else b""
        route_pending_rows = best_path[-1].route_pending_rows if route_digest_valid else 0
        return PrefixMatch(
            parent_seq=best_path[-1].seq,
            matched_message_count=msg_cnt,
            matched_media_count=med_cnt,
            token_count=sum(n.total_tokens for n in best_path),
            routed=routed,
            expert_layout=best_path[-1].expert_layout,
            multimodal_prefix_eligible=all(n.multimodal_prefix_eligible for n in best_path),
            shared_stop_text=best_path[-1].shared_stop_text,
            token_ids_bytes=pack_token_ids(chunks),
            parent_messages=full_msgs,
            parent_finish_reason=best_path[-1].finish_reason,
            has_committed_nodes=bool(self.nodes),
            mismatch_reason=mismatch_reason,
            route_pending_bytes=route_pending_bytes,
            route_pending_rows=route_pending_rows,
            route_digest_valid=route_digest_valid,
        )

    def match_exact_messages(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: Any,
        matcher: MessageMatcher,
        template_args: dict[str, Any] | None = None,
        media_keys: tuple[str, ...] | None = None,
    ) -> list[TurnNode] | None:
        """方案 C：按结构化 messages + tools 精确匹配终态路径（同内容兄弟取最小 seq）。"""
        if not messages:
            return None
        media_total = tuple(media_keys) if media_keys is not None else None
        tools_cache: dict[int, bool] = {}

        stack: list[tuple[TurnNode, list[TurnNode], int, int]] = [
            (self.nodes[seq], [], 0, 0) for seq in reversed(self.children.get(None, ()))
        ]
        while stack:
            node, path, msg_off, med_off = stack.pop()
            n_msg, n_med = len(node.delta_messages), len(node.media_keys)
            if msg_off + n_msg > len(messages):
                continue
            if template_args is not None and node.template_args != template_args:
                continue
            if media_total is not None:
                if med_off + n_med > len(media_total) or node.media_keys != media_total[med_off : med_off + n_med]:
                    continue
            tools_id = id(node.tools)
            tools_ok = tools_cache.get(tools_id)
            if tools_ok is None:
                tools_ok = matcher.tools_equal(node.tools, tools)
                tools_cache[tools_id] = tools_ok
            if not tools_ok:
                continue
            if not all(matcher.matches(stored, messages[msg_off + i]) for i, stored in enumerate(node.delta_messages)):
                continue
            next_path = [*path, node]
            next_msg = msg_off + n_msg
            next_med = med_off + n_med
            if next_msg == len(messages) and (media_total is None or next_med == len(media_total)):
                return next_path
            for seq in reversed(self.children.get(node.seq, ())):
                stack.append((self.nodes[seq], next_path, next_msg, next_med))
        return None

    def path_matches_messages(
        self,
        path: list[TurnNode],
        *,
        messages: list[dict[str, Any]],
        tools: Any,
        matcher: MessageMatcher,
        template_args: dict[str, Any] | None = None,
        media_keys: tuple[str, ...] | None = None,
    ) -> bool:
        """校验一条已知路径与目标 messages/tools/media_keys 是否一致。"""
        if not path:
            return False
        full_msgs = [m for n in path for m in n.delta_messages]
        if len(full_msgs) != len(messages):
            return False
        if not matcher.tools_equal(path[-1].tools, tools):
            return False
        if template_args is not None and path[-1].template_args != template_args:
            return False
        if media_keys is not None:
            path_media = tuple(k for n in path for k in n.media_keys)
            if path_media != tuple(media_keys):
                return False
        return all(matcher.matches(stored, incoming) for stored, incoming in zip(full_msgs, messages))

    def get_turn_tokens(self, request_id: str) -> dict[str, Any]:
        """对齐 5b3ea5b1 trace_store.get_turn_tokens：返回 output_ids 与至多 3 个前置上下文
        token。"""
        seq = self.by_request_id.get(request_id) if request_id else None
        if seq is None:
            raise ValueError("Expected one committed leased turn")
        node = self.nodes[seq]
        if node.model_step is None or node.finish_reason is None or not node.routed_experts_shared:
            raise ValueError("Expected one committed leased turn")

        # 回溯收集紧贴本轮 completion_ids 之前的至多 3 个上下文 token
        tail = list(node.prompt_delta_ids[-3:])
        cur = node.parent_seq
        while len(tail) < 3 and cur is not None:
            parent = self.nodes[cur]
            parent_tokens = parent.prompt_delta_ids + parent.completion_ids
            need = 3 - len(tail)
            tail = list(parent_tokens[-need:]) + tail
            cur = parent.parent_seq
        return {
            "prompt_tail": tail,
            "output_ids": list(node.completion_ids),
            "finish_reason": node.finish_reason,
        }

    def detach_all_refs(self) -> None:
        self.nodes.clear()
        self.children.clear()
        self.by_request_id.clear()
