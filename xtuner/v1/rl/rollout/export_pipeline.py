"""四阶段导出管线 + 方案 C 新旧统一内核。

严格执行 Assemble -> Pick -> Postprocess (Claim -> Mask -> ToolTurn) -> Account：
- export_session 缺失观测/重复观测/缺失观测/未观测祖先/缺失 R3 返回 Failure("TRACE_INCOMPLETE", "trace", ...)；
- 路径节点缺失 request_id / model_step / finish_reason 抛 RuntimeError（阻断无租约节点混入）；
- 唯一 _materialize_chain 与 _tool_turn_for_node 同时服务新旧三条导出；
- export_session 默认 mask_truncated_turns=True；legacy 导出默认 False，可由调用方显式开启。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, NotRequired, Sequence, TypedDict

from xtuner.v1.data_proto.messages.glm53_chat import sort_tool_messages

from ..tool_protocol import ToolTurn, paint_proto_token_classes
from .message_matcher import MessageMatcher
from .multimodal import image_block_key
from .session_forest import SessionForest, TurnNode
from .trace_selection import trace_tool_signatures


IGN = -100


@dataclass(frozen=True, slots=True)
class SessionProtocolSummary:
    """会话全量已观测节点（含被回滚叶、去重共享祖先）的权威协议审计汇总。"""

    audited_turns: int = 0
    malformed_turns: int = 0
    violations: dict[str, int] = field(default_factory=dict)
    think_proto_tag_turns: int = 0
    empty_param_turns: int = 0
    truncated_heredoc_turns: int = 0


class TraceExportStats(TypedDict):
    """对齐 5b3ea5b1 trace_store.TraceExportStats 全部 8 个基础字段，并在启用协议审计时附带会话级汇总。"""

    observed_generated_tokens: int
    supervised_tokens: int
    dropped_generated_tokens: int
    rollback_dropped_tokens: int
    unpromoted_ancestor_tokens: int
    truncated_masked_tokens: int
    rollback_dropped_request_ids: list[str]
    unpromoted_ancestor_request_ids: list[str]
    session_audited_turns: NotRequired[int]
    session_malformed_turns: NotRequired[int]
    session_protocol_violations: NotRequired[dict[str, int]]
    session_think_proto_tag_turns: NotRequired[int]
    session_empty_param_turns: NotRequired[int]
    session_truncated_heredoc_turns: NotRequired[int]


@dataclass(frozen=True, slots=True)
class LeafTrace:
    """Assemble 产出的只读原始叶视图（含整条路径与每节点坐标）。"""

    leaf_seq: int
    path: tuple[TurnNode, ...]

    @property
    def request_ids(self) -> list[str]:
        return [n.request_id for n in self.path if n.request_id is not None]


LeafPicker = Callable[[list[LeafTrace], SessionForest], list[LeafTrace]]


def _identity_picker(leaves: list[LeafTrace], _: SessionForest) -> list[LeafTrace]:
    return list(leaves)


def _make_trace_incomplete(message: str) -> Any:
    """对齐 5b3ea5b1 trace_store.export_session：缺失观测/不完整会话返回 Failure 对象。"""
    from mini_agent import Failure

    return Failure("TRACE_INCOMPLETE", "trace", message)


def _resolve_routed_experts(path: Sequence[TurnNode], session_id: str) -> list[Any] | None:
    """全有或全无不变量：防 MoE/Dense 混拼。"""
    expert_refs = [n.expert_ref for n in path]
    present = [ref is not None for ref in expert_refs]
    if not any(present):
        return None
    if all(present):
        return expert_refs
    raise ValueError(
        f"Inconsistent routed_experts in session {session_id!r}: {sum(present)}/{len(present)} trace nodes carry "
        "routed experts; the trace mixes MoE turns with missing-expert turns and cannot be exported."
    )


def _tool_turn_for_node(node: TurnNode, start: int, size: int) -> ToolTurn | None:
    """唯一 ToolTurn 采集规则（对齐 5b3ea5b1 _tool_turn_for_segment），同时服务新旧导出。"""
    if size <= 0 or node.finish_reason is None or not isinstance(node.tools, list) or not node.tools:
        return None
    return ToolTurn.from_tools(
        start,
        start + size,
        node.request_id or "",
        node.tools,
        node.finish_reason == "length",
    )


def _protocol_chain_summary(path: Sequence[TurnNode]) -> tuple[int, int, dict[str, int], int, int, int]:
    """统计单条导出链上的协议审计轮次、畸形轮次、违规码与早警诊断计数。"""
    audited = 0
    malformed = 0
    violations: dict[str, int] = {}
    think_proto_tag_turns = 0
    empty_param_turns = 0
    truncated_heredoc_turns = 0
    for node in path:
        audit = node.protocol_audit
        if audit is None:
            continue
        audited += 1
        if audit.is_malformed:
            malformed += 1
        if audit.think_proto_tag_count > 0:
            think_proto_tag_turns += 1
        if audit.empty_param_count > 0:
            empty_param_turns += 1
        if audit.truncated_heredoc_count > 0:
            truncated_heredoc_turns += 1
        for code in audit.violations:
            violations[code] = violations.get(code, 0) + 1
    return audited, malformed, violations, think_proto_tag_turns, empty_param_turns, truncated_heredoc_turns


def _protocol_token_classes(
    path: Sequence[TurnNode],
    node_spans: Sequence[tuple[int, int]],
    labels: Sequence[int],
) -> list[int]:
    """按 VALID_PROTO -> VALID_PROTO_BOUNDARY -> MALFORMED_PROTO 涂色，并对 IGN 位强制清
    0。"""
    audited_spans = [
        (node.protocol_audit, completion_start, completion_len)
        for node, (completion_start, completion_len) in zip(path, node_spans)
        if node.protocol_audit is not None
    ]
    return paint_proto_token_classes(len(labels), audited_spans, labels=labels, ignore_index=IGN)


def _materialize_chain(
    path: Sequence[TurnNode],
    *,
    session_id: str,
    claimed: set[int] | None,
    truncated_masked_seqs: set[int] | None,
    mask_truncated_turns: bool,
    mask_truncated_turns_skip_malformed: bool = False,
    include_tool_turns: bool,
    include_provenance: bool,
    include_finish_reason: bool,
    include_protocol_audit: bool = False,
    session_summary: SessionProtocolSummary | None = None,
) -> dict[str, Any]:
    """共享单链物化核心：同时服务 export_session、export_training_trace 与
    export_partial_training_trace。"""
    include_protocol = include_protocol_audit or any(node.protocol_audit is not None for node in path)
    if not path:
        empty: dict[str, Any] = {
            "input_ids": [],
            "labels": [],
            "logprobs": [],
            "prompt_ids": [],
            "response_ids": [],
            "routed_experts": None,
            "routed_experts_shared": False,
            "tool_call_count": 0,
        }
        if include_tool_turns:
            empty["tool_turns"] = []
        if include_finish_reason:
            empty["any_turn_truncated"] = False
            empty["truncated_turn_count"] = 0
        if include_protocol:
            summary = session_summary or SessionProtocolSummary()
            empty.update(
                protocol_malformed_turns=0,
                protocol_path_malformed_turns=0,
                protocol_audited_turns=0,
                protocol_violations={},
                protocol_think_proto_tag_turns=0,
                protocol_empty_param_turns=0,
                protocol_truncated_heredoc_turns=0,
                session_audited_turns=summary.audited_turns,
                session_malformed_turns=summary.malformed_turns,
                session_protocol_violations=dict(summary.violations),
                session_think_proto_tag_turns=summary.think_proto_tag_turns,
                session_empty_param_turns=summary.empty_param_turns,
                session_truncated_heredoc_turns=summary.truncated_heredoc_turns,
                proto_token_class=[],
            )
        return empty

    # 记录本段认领前的已有节点，供多段导出时对共享祖先做协议轮次去重。
    prior_claimed = frozenset(claimed) if claimed is not None else frozenset()
    input_ids: list[int] = []
    labels: list[int] = []
    logprobs: list[float] = []
    versions: list[int | None] = []
    tool_turns: list[ToolTurn] = []
    image_data: list[Any] = []
    image_data_in_response = False
    completion_spans: list[tuple[int, int]] = []

    for idx, node in enumerate(path):
        # Prompt 增量恒为 IGN(-100)；非首轮增量沿用本轮 model_step 占位以对齐 response_model_steps
        p_len = len(node.prompt_delta_ids)
        input_ids.extend(node.prompt_delta_ids)
        labels.extend([IGN] * p_len)
        logprobs.extend([0.0] * p_len)
        versions.extend([node.model_step] * p_len)

        if node.media_data:
            image_data.extend(node.media_data)
            if idx > 0:
                image_data_in_response = True

        # 生成区：先多分支 Claim 去重 -> 再按策略做截断轮掩码 -> 最后对仍有监督的轮采集 ToolTurn
        c_start = len(input_ids)
        c_len = len(node.completion_ids)
        input_ids.extend(node.completion_ids)
        logprobs.extend(node.completion_logprobs)
        versions.extend([node.model_step] * c_len)
        completion_spans.append((c_start, c_len))

        if claimed is not None and node.seq in claimed:
            labels.extend([IGN] * c_len)
        else:
            if claimed is not None:
                claimed.add(node.seq)
            mask_truncated = mask_truncated_turns and node.finish_reason == "length"
            if mask_truncated and mask_truncated_turns_skip_malformed and node.is_protocol_malformed:
                # 已拿到畸形协议审计回执且配置保留畸形截断轮，因此跳过截断掩码留在 sup 桶。
                mask_truncated = False
            if mask_truncated:
                labels.extend([IGN] * c_len)
                if c_len > 0 and truncated_masked_seqs is not None:
                    truncated_masked_seqs.add(node.seq)
            else:
                labels.extend(node.completion_ids)
                if include_tool_turns:
                    turn = _tool_turn_for_node(node, c_start, c_len)
                    if turn is not None:
                        tool_turns.append(turn)

    prompt_ids = list(path[0].prompt_delta_ids)
    response_ids = input_ids[len(prompt_ids) :]
    routed_experts = _resolve_routed_experts(path, session_id)
    # 有生成内容的节点若缺少 tool_call_count（历史/未知），整体报 None 而非静默漏计。
    unknown_tool_calls = any(n.tool_call_count is None and len(n.completion_ids) > 0 for n in path)
    tool_call_count = None if unknown_tool_calls else sum(n.tool_call_count or 0 for n in path)
    out: dict[str, Any] = {
        "input_ids": input_ids,
        "labels": labels,
        "logprobs": logprobs,
        "prompt_ids": prompt_ids,
        "response_ids": response_ids,
        "routed_experts": routed_experts,
        "routed_experts_shared": path[0].routed_experts_shared,
        "tool_call_count": tool_call_count,
    }
    if include_provenance:
        out["response_model_steps"] = versions[len(prompt_ids) :]
        out["request_ids"] = [n.request_id for n in path if n.request_id is not None]
    if include_finish_reason:
        out["finish_reason"] = path[-1].finish_reason
        truncated_turn_count = sum(1 for n in path if n.finish_reason == "length")
        out["any_turn_truncated"] = truncated_turn_count > 0
        out["truncated_turn_count"] = truncated_turn_count
    if include_tool_turns:
        out["tool_turns"] = tool_turns
    if image_data:
        out["image_data"] = image_data
        if image_data_in_response:
            out["image_data_in_response"] = True
    if include_protocol:
        # 多段导出时仅对本段新增认领节点计入段级轮次与违规，避免共享祖先重复累加；
        # 完整 path 的畸形数仍独立记录为 protocol_path_malformed_turns 供逐段 proto_is_clean_traj 使用。
        newly_claimed_nodes = [node for node in path if node.seq not in prior_claimed]
        (
            audited,
            malformed,
            violations,
            think_proto_tag_turns,
            empty_param_turns,
            truncated_heredoc_turns,
        ) = _protocol_chain_summary(newly_claimed_nodes)
        path_malformed = sum(
            1 for node in path if node.protocol_audit is not None and node.protocol_audit.is_malformed
        )
        out.update(
            protocol_malformed_turns=malformed,
            protocol_path_malformed_turns=path_malformed,
            protocol_audited_turns=audited,
            protocol_violations=violations,
            protocol_think_proto_tag_turns=think_proto_tag_turns,
            protocol_empty_param_turns=empty_param_turns,
            protocol_truncated_heredoc_turns=truncated_heredoc_turns,
            session_audited_turns=audited if session_summary is None else session_summary.audited_turns,
            session_malformed_turns=malformed if session_summary is None else session_summary.malformed_turns,
            session_protocol_violations=dict(violations if session_summary is None else session_summary.violations),
            session_think_proto_tag_turns=(
                think_proto_tag_turns if session_summary is None else session_summary.think_proto_tag_turns
            ),
            session_empty_param_turns=(
                empty_param_turns if session_summary is None else session_summary.empty_param_turns
            ),
            session_truncated_heredoc_turns=(
                truncated_heredoc_turns if session_summary is None else session_summary.truncated_heredoc_turns
            ),
            proto_token_class=_protocol_token_classes(path, completion_spans, labels),
        )
    return out


def _drop_rolled_back_leaves(
    leaves: list[LeafTrace], forest: SessionForest, matcher: MessageMatcher
) -> list[LeafTrace]:
    """保守末轮助手回滚（J-06）：仅在精确消息前缀唯一替换且动作不再回显时撤回 old。"""
    ordered_leaves = sorted(leaves, key=lambda leaf: leaf.leaf_seq)
    # 单叶会话不可能有更晚分支替换自身，O(1) 早退避免长链 O(N^3) 比较阻塞单例 Actor。
    if len(ordered_leaves) <= 1:
        return ordered_leaves

    leaf_seqs = {leaf.leaf_seq for leaf in ordered_leaves}
    # 收集所有已观测路径上的去重节点（含非叶祖先），保持与 #2327 一致的歧义兄弟保守判定。
    observed_paths: dict[int, tuple[TurnNode, ...]] = {}
    for leaf in ordered_leaves:
        for idx, node in enumerate(leaf.path):
            observed_paths.setdefault(node.seq, leaf.path[: idx + 1])
    ordered_seqs = sorted(observed_paths)
    messages_list = [[m for n in observed_paths[seq] for m in n.delta_messages] for seq in ordered_seqs]
    tools_list = [observed_paths[seq][-1].tools for seq in ordered_seqs]

    terminals: list[dict[str, Any] | None] = []
    terminal_positions: dict[int, list[int]] = {}
    active_leaves_by_pos: dict[int, set[int]] = {}
    for index, messages in enumerate(messages_list):
        terminal = messages[-1] if messages and messages[-1].get("role") == "assistant" else None
        terminals.append(terminal)
        if terminal is not None:
            pos = len(messages) - 1
            terminal_positions.setdefault(pos, []).append(index)
            seq = ordered_seqs[index]
            if seq in leaf_seqs:
                active_leaves_by_pos.setdefault(pos, set()).add(seq)

    sorted_leaf_positions = sorted(active_leaves_by_pos)
    tools_cache: dict[tuple[int, int], bool] = {}

    def _tools_eq(i: int, j: int) -> bool:
        a, b = tools_list[i], tools_list[j]
        if a is b:
            return True
        key = (id(a), id(b))
        cached = tools_cache.get(key)
        if cached is None:
            cached = tools_cache[key] = matcher.tools_equal(a, b)
        return cached

    removed_seqs: set[int] = set()
    for new_index, new_messages in enumerate(messages_list):
        if len(new_messages) <= 2:
            continue
        last_action_pos: dict[tuple[str, str], int] | None = None
        for position in sorted_leaf_positions:
            if position >= len(new_messages) - 1:
                break
            if position < 1 or not active_leaves_by_pos[position]:
                continue
            candidates = [
                old_index
                for old_index in terminal_positions.get(position, ())
                if _tools_eq(old_index, new_index)
                and all(
                    matcher.matches(stored, incoming)
                    for stored, incoming in zip(messages_list[old_index][:position], new_messages[:position])
                )
            ]
            if len(candidates) != 1:
                continue
            old_index = candidates[0]
            old_seq = ordered_seqs[old_index]
            if old_index >= new_index or old_seq not in leaf_seqs or old_seq in removed_seqs:
                continue
            old_terminal = terminals[old_index]
            assert old_terminal is not None
            if matcher.matches(old_terminal, new_messages[position]):
                continue
            old_actions = trace_tool_signatures(old_terminal)
            if old_actions:
                if last_action_pos is None:
                    last_action_pos = {}
                    for pos, msg in enumerate(new_messages[:-1]):
                        if msg.get("role") == "assistant":
                            for sig in trace_tool_signatures(msg):
                                last_action_pos[sig] = pos
                if any(last_action_pos.get(act, -1) >= position for act in old_actions):
                    continue
            removed_seqs.add(old_seq)
            active_leaves_by_pos[position].discard(old_seq)
    return [leaf for leaf in ordered_leaves if leaf.leaf_seq not in removed_seqs]


def _sanitize_export_messages(messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], tuple[str, ...]]:
    """对称入库侧的图像脱敏归一化：将原始 image_url 哈希为 sha256:<key>，保留已脱敏占位避免二次哈希。"""
    transcript: list[dict[str, Any]] = []
    image_keys: list[str] = []
    for message in messages:
        if not isinstance(message, dict):
            transcript.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, list):
            transcript.append(message)
            continue
        blocks: list[Any] = []
        changed = False
        for block in content:
            if isinstance(block, dict) and block.get("type") == "image_url":
                image = block.get("image_url")
                if isinstance(image, dict):
                    url = image.get("url")
                    if isinstance(url, str) and url.startswith("sha256:") and len(url) > len("sha256:"):
                        image_keys.append(url[len("sha256:") :])
                        blocks.append(block)
                        continue
                    key = image_block_key(block, image)
                    image_keys.append(key)
                    blocks.append({**block, "image_url": {**image, "url": f"sha256:{key}"}})
                    changed = True
                    continue
            blocks.append(block)
        transcript.append({**message, "content": blocks} if changed else message)
    return transcript, tuple(image_keys)


def _match_export_candidate(
    forest: SessionForest,
    *,
    messages: list[dict[str, Any]],
    media_keys: tuple[str, ...],
    tools: Any,
    matcher: MessageMatcher,
    template_args: dict[str, Any] | None,
    expected_request_ids: list[str] | None,
) -> list[TurnNode] | None:
    if expected_request_ids:
        term_seq = forest.by_request_id.get(expected_request_ids[-1])
        if term_seq is not None:
            candidate = forest.path_to(term_seq)
            if forest.path_matches_messages(
                candidate,
                messages=messages,
                tools=tools,
                matcher=matcher,
                template_args=template_args,
                media_keys=media_keys,
            ):
                return candidate
    return forest.match_exact_messages(
        messages=messages,
        tools=tools,
        matcher=matcher,
        template_args=template_args,
        media_keys=media_keys,
    )


class ExportPipeline:
    """可组合离线导出管线，同时覆盖新导出 export_session 与 legacy 两条导出。"""

    def __init__(
        self,
        *,
        picker: LeafPicker,
        mask_truncated_turns: bool = True,
        require_routed_experts: bool = False,
        include_tool_turns: bool = False,
        clean_leaf_first_tie_break: bool = False,
        mask_truncated_turns_skip_malformed: bool = False,
    ) -> None:
        self.picker = picker
        self.mask_truncated_turns = mask_truncated_turns
        self.require_routed_experts = require_routed_experts
        self.include_tool_turns = include_tool_turns
        self.clean_leaf_first_tie_break = clean_leaf_first_tie_break
        self.mask_truncated_turns_skip_malformed = mask_truncated_turns_skip_malformed

    @classmethod
    def from_legacy_flags(
        cls,
        *,
        matcher: MessageMatcher,
        enable_last_assistant_rollback: bool,
        mask_truncated_turns: bool,
        require_routed_experts: bool,
        include_tool_turns: bool,
        picker: LeafPicker | None = None,
        clean_leaf_first_tie_break: bool = False,
        mask_truncated_turns_skip_malformed: bool = False,
    ) -> ExportPipeline:
        if picker is not None:
            resolved_picker = picker
        elif enable_last_assistant_rollback:

            def rollback_picker(leaves: list[LeafTrace], forest: SessionForest) -> list[LeafTrace]:
                return _drop_rolled_back_leaves(leaves, forest, matcher)

            resolved_picker = rollback_picker
        else:
            resolved_picker = _identity_picker

        return cls(
            picker=resolved_picker,
            mask_truncated_turns=mask_truncated_turns,
            require_routed_experts=require_routed_experts,
            include_tool_turns=include_tool_turns,
            clean_leaf_first_tie_break=clean_leaf_first_tie_break,
            mask_truncated_turns_skip_malformed=mask_truncated_turns_skip_malformed,
        )

    @staticmethod
    def _session_protocol_summary(forest: SessionForest, observed_seqs: set[int]) -> SessionProtocolSummary:
        """扫描会话全部已观测节点（含被回滚丢弃叶、去重共享祖先）汇总权威协议指标，防回滚洗白。"""
        audited = 0
        malformed = 0
        violations: dict[str, int] = {}
        think_proto_tag_turns = 0
        empty_param_turns = 0
        truncated_heredoc_turns = 0
        for seq in sorted(observed_seqs):
            audit = forest.nodes[seq].protocol_audit
            if audit is None:
                continue
            audited += 1
            if audit.is_malformed:
                malformed += 1
            if audit.think_proto_tag_count > 0:
                think_proto_tag_turns += 1
            if audit.empty_param_count > 0:
                empty_param_turns += 1
            if audit.truncated_heredoc_count > 0:
                truncated_heredoc_turns += 1
            for code in audit.violations:
                violations[code] = violations.get(code, 0) + 1
        return SessionProtocolSummary(
            audited_turns=audited,
            malformed_turns=malformed,
            violations=violations,
            think_proto_tag_turns=think_proto_tag_turns,
            empty_param_turns=empty_param_turns,
            truncated_heredoc_turns=truncated_heredoc_turns,
        )

    def run(
        self,
        forest: SessionForest | None,
        *,
        session_id: str,
        observed_request_ids: Sequence[str] | None,
        mask_truncated_turns_skip_malformed: bool | None = None,
    ) -> tuple[list[dict[str, Any]], TraceExportStats] | Any:
        """执行 export_session 完整四阶段；缺失观测/不完整时直接返回 Failure。"""
        if forest is None or not forest.nodes:
            return _make_trace_incomplete(f"empty committed session {session_id}")

        # 1. Assemble：校验观测完备性与租约溯源 -> 在回滚前确定原始叶集合
        assembled = self._assemble(forest, observed_request_ids)
        if not isinstance(assembled, tuple):
            return assembled
        observed_seqs, original_leaves = assembled

        # 2. Pick：纯子集选择，运行期强制校验无重复且是 original_leaves 的子集（I6）
        picked_leaves = self.picker(original_leaves, forest)
        self._validate_picked_subset(original_leaves, picked_leaves)
        picked_seqs = {leaf.leaf_seq for leaf in picked_leaves}

        # 3. Postprocess：严格在 Pick 之后执行 Claim -> Mask -> ToolTurn（共享 _materialize_chain）
        ordered = self._order_for_claim(picked_leaves)
        claimed: set[int] = set()
        truncated_masked_seqs: set[int] = set()
        skip_malformed = (
            self.mask_truncated_turns_skip_malformed
            if mask_truncated_turns_skip_malformed is None
            else mask_truncated_turns_skip_malformed
        )
        has_session_audit = any(forest.nodes[seq].protocol_audit is not None for seq in observed_seqs)
        session_summary = self._session_protocol_summary(forest, observed_seqs) if has_session_audit else None
        exported: list[dict[str, Any]] = []
        for leaf in ordered:
            trace = _materialize_chain(
                leaf.path,
                session_id=session_id,
                claimed=claimed,
                truncated_masked_seqs=truncated_masked_seqs,
                mask_truncated_turns=self.mask_truncated_turns,
                mask_truncated_turns_skip_malformed=skip_malformed,
                include_tool_turns=self.include_tool_turns,
                include_provenance=True,
                include_finish_reason=True,
                include_protocol_audit=has_session_audit,
                session_summary=session_summary,
            )
            if self.require_routed_experts and trace["routed_experts"] is None:
                return _make_trace_incomplete("trace is missing routed experts")
            exported.append(trace)

        # 4. Account：对全部 observed_seqs 逐节点归入 4 个互斥桶并断言守恒（I7，工具掩码前）
        stats = self._account(
            forest,
            observed_seqs,
            picked_seqs,
            claimed,
            truncated_masked_seqs,
            session_summary=session_summary,
        )
        return exported, stats

    def export_session(
        self,
        forest: SessionForest | None,
        *,
        session_id: str,
        observed_request_ids: Sequence[str] | None = None,
        mask_truncated_turns_skip_malformed: bool | None = None,
    ) -> tuple[list[dict[str, Any]], TraceExportStats] | Any:
        """兼容公开命名的 export_session 入口，复用同一四阶段管线。"""
        return self.run(
            forest,
            session_id=session_id,
            observed_request_ids=observed_request_ids,
            mask_truncated_turns_skip_malformed=mask_truncated_turns_skip_malformed,
        )

    def _assemble(
        self, forest: SessionForest, observed_request_ids: Sequence[str] | None
    ) -> tuple[set[int], list[LeafTrace]] | Any:
        if observed_request_ids is not None:
            if len(set(observed_request_ids)) != len(observed_request_ids):
                return _make_trace_incomplete("repeated observed request ID")
            if not set(observed_request_ids) <= forest.by_request_id.keys():
                return _make_trace_incomplete("missing observed request records")
            observed_seqs = {forest.by_request_id[rid] for rid in observed_request_ids}
        else:
            observed_seqs = set(forest.nodes.keys())

        if not observed_seqs:
            return _make_trace_incomplete("empty observed session")

        # 强校验：export_session 仅接受带完整租约溯源的节点（阻断无租约节点混入跨权会话）
        for seq in sorted(observed_seqs):
            for anc in forest.path_to(seq):
                if anc.request_id is None or anc.model_step is None or anc.finish_reason is None:
                    raise RuntimeError("committed trace segment is missing sampling provenance")
                if anc.seq not in observed_seqs:
                    return _make_trace_incomplete("trace contains an unobserved ancestor")

        parent_seqs = {forest.nodes[s].parent_seq for s in observed_seqs if forest.nodes[s].parent_seq is not None}
        # 原始叶 = observed 中非其他 observed 节点的父节点（按 seq 升序确定性排列，I5）
        leaf_seqs = sorted(s for s in observed_seqs if s not in parent_seqs)
        leaves = [LeafTrace(leaf_seq=s, path=tuple(forest.path_to(s))) for s in leaf_seqs]
        return observed_seqs, leaves

    def _validate_picked_subset(self, original: list[LeafTrace], picked: list[LeafTrace]) -> None:
        orig_ids = {leaf.leaf_seq for leaf in original}
        seen: set[int] = set()
        for leaf in picked:
            seq = getattr(leaf, "leaf_seq", None)
            if not isinstance(leaf, LeafTrace) or seq not in orig_ids or seq in seen:
                raise ValueError(f"Invalid Pick result: leaf_seq={seq}")
            seen.add(seq)

    def _order_for_claim(self, leaves: list[LeafTrace]) -> list[LeafTrace]:
        """默认按更深优先 + 更小 seq（I5）；开启策略位时同深度 stop 叶优先于 length 叶。"""
        if self.clean_leaf_first_tie_break:
            return sorted(
                leaves,
                key=lambda leaf: (-len(leaf.path), leaf.path[-1].finish_reason == "length", leaf.leaf_seq),
            )
        return sorted(leaves, key=lambda leaf: (-len(leaf.path), leaf.leaf_seq))

    def _account(
        self,
        forest: SessionForest,
        observed_seqs: set[int],
        picked_seqs: set[int],
        claimed: set[int],
        truncated_masked_seqs: set[int],
        *,
        session_summary: SessionProtocolSummary | None = None,
    ) -> TraceExportStats:
        obs = sup = tm = rb = ua = 0
        rb_rids: list[str] = []
        ua_rids: list[str] = []
        parent_seqs = {forest.nodes[s].parent_seq for s in observed_seqs if forest.nodes[s].parent_seq is not None}
        for seq in sorted(observed_seqs):
            node = forest.nodes[seq]
            gen = len(node.completion_ids)
            obs += gen
            if seq in claimed:
                if seq in truncated_masked_seqs:
                    tm += gen
                else:
                    sup += gen
            elif seq not in parent_seqs and seq not in picked_seqs:
                rb += gen
                if node.request_id is not None:
                    rb_rids.append(node.request_id)
            else:
                ua += gen
                if node.request_id is not None:
                    ua_rids.append(node.request_id)
        assert obs == sup + tm + rb + ua, f"Ledger mismatch: {obs} != {sup}+{tm}+{rb}+{ua}"
        stats: TraceExportStats = {
            "observed_generated_tokens": obs,
            "supervised_tokens": sup,
            "dropped_generated_tokens": obs - sup,
            "rollback_dropped_tokens": rb,
            "unpromoted_ancestor_tokens": ua,
            "truncated_masked_tokens": tm,
            "rollback_dropped_request_ids": rb_rids,
            "unpromoted_ancestor_request_ids": ua_rids,
        }
        if session_summary is not None:
            stats["session_audited_turns"] = session_summary.audited_turns
            stats["session_malformed_turns"] = session_summary.malformed_turns
            stats["session_protocol_violations"] = dict(session_summary.violations)
            stats["session_think_proto_tag_turns"] = session_summary.think_proto_tag_turns
            stats["session_empty_param_turns"] = session_summary.empty_param_turns
            stats["session_truncated_heredoc_turns"] = session_summary.truncated_heredoc_turns
        return stats

    @staticmethod
    def export_by_path(
        forest: SessionForest | None,
        *,
        session_id: str,
        path: Sequence[TurnNode] | None,
        expected_request_ids: list[str] | None = None,
        require_routed_experts: bool = False,
        include_tool_turns: bool = False,
        mask_truncated_turns: bool = False,
    ) -> dict[str, Any]:
        """按已知路径与可选 provenance 契约导出（legacy export_training_trace，默认不屏蔽截断轮）。"""
        if path is None:
            raise ValueError(f"Trace path does not exist in session {session_id!r}")
        materialized_path = tuple(path)
        if expected_request_ids is not None and not materialized_path:
            raise ValueError("A provenance export requires a non-empty committed trace path")
        trace = _materialize_chain(
            materialized_path,
            session_id=session_id,
            claimed=None,
            truncated_masked_seqs=None,
            mask_truncated_turns=mask_truncated_turns,
            mask_truncated_turns_skip_malformed=False,
            include_tool_turns=include_tool_turns,
            include_provenance=expected_request_ids is not None,
            include_finish_reason=False,
        )
        if expected_request_ids is None:
            return trace
        if require_routed_experts and not trace["routed_experts"]:
            raise ValueError("MoE training requires routed experts on every trace node")
        path_ids: list[str] = trace["request_ids"]
        if (
            not expected_request_ids
            or not path_ids
            or expected_request_ids[-1] != path_ids[-1]
            or not set(path_ids).issubset(expected_request_ids)
        ):
            raise ValueError("Transcript request IDs do not match this trace path")
        missing = [rid for rid in expected_request_ids if forest is None or rid not in forest.by_request_id]
        if missing or any(step is None for step in trace["response_model_steps"]):
            raise ValueError("Transcript references uncommitted requests or missing token versions")
        return trace

    @staticmethod
    def export_by_messages(
        forest: SessionForest | None,
        *,
        session_id: str,
        messages: list[dict[str, Any]],
        tools: Any,
        matcher: MessageMatcher,
        template_args: dict[str, Any] | None = None,
        expected_request_ids: list[str] | None = None,
        require_routed_experts: bool = False,
        include_tool_turns: bool = False,
        mask_truncated_turns: bool = False,
    ) -> dict[str, Any]:
        """方案 C：按结构化 messages/tools 匹配终态路径并导出（默认不屏蔽截断轮）。"""
        if forest is None or not forest.nodes or not all(isinstance(m, dict) for m in messages):
            raise ValueError(f"Messages do not match any trace key in session {session_id!r}")

        sanitized, media_keys = _sanitize_export_messages(messages)
        path = _match_export_candidate(
            forest,
            messages=sanitized,
            media_keys=media_keys,
            tools=tools,
            matcher=matcher,
            template_args=template_args,
            expected_request_ids=expected_request_ids,
        )
        if path is None:
            # 与 SessionServer._parse_trace_request 对称：重排并行工具结果模板（如 GLM）入库前先
            # sort_tool_messages 再脱敏图像，此处在原序未命中时按相同顺序兜底匹配。
            sorted_raw = sort_tool_messages(messages)
            if sorted_raw != messages:
                sorted_sanitized, sorted_media_keys = _sanitize_export_messages(sorted_raw)
                path = _match_export_candidate(
                    forest,
                    messages=sorted_sanitized,
                    media_keys=sorted_media_keys,
                    tools=tools,
                    matcher=matcher,
                    template_args=template_args,
                    expected_request_ids=expected_request_ids,
                )
        if not path:
            raise ValueError(f"Messages do not match any trace key in session {session_id!r}")

        return ExportPipeline.export_by_path(
            forest,
            session_id=session_id,
            path=path,
            expected_request_ids=expected_request_ids,
            require_routed_experts=require_routed_experts,
            include_tool_turns=include_tool_turns,
            mask_truncated_turns=mask_truncated_turns,
        )

    @staticmethod
    def export_latest_chain(
        forest: SessionForest | None,
        *,
        session_id: str,
        include_tool_turns: bool = False,
        mask_truncated_turns: bool = False,
    ) -> dict[str, Any]:
        """兼容 export_partial_training_trace：取最大逻辑序 seq 回溯链并复用
        _materialize_chain。"""
        if forest is None or not forest.nodes:
            return _materialize_chain(
                (),
                session_id=session_id,
                claimed=None,
                truncated_masked_seqs=None,
                mask_truncated_turns=mask_truncated_turns,
                mask_truncated_turns_skip_malformed=False,
                include_tool_turns=include_tool_turns,
                include_provenance=False,
                include_finish_reason=False,
            )
        latest_seq = max(forest.nodes)
        return _materialize_chain(
            tuple(forest.path_to(latest_seq)),
            session_id=session_id,
            claimed=None,
            truncated_masked_seqs=None,
            mask_truncated_turns=mask_truncated_turns,
            mask_truncated_turns_skip_malformed=False,
            include_tool_turns=include_tool_turns,
            include_provenance=False,
            include_finish_reason=False,
        )
