"""Stateless tool-protocol segment summarization and format gating for Trial
traces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Sequence

from xtuner.v1.rl.agent_loop.agent_loop import ToolProtocolRewardGate, apply_trajectory_format_gate
from xtuner.v1.rl.tool_protocol import (
    ProtocolTokenClass,
    ToolProtocolDetector,
    ToolTurn,
    TurnProtocolAudit,
    build_tool_protocol_detector,
    paint_proto_token_classes,
    tools_from_tool_turn,
)


_PROTOCOL_TRACE_KEYS: tuple[str, ...] = (
    "protocol_malformed_turns",
    "protocol_path_malformed_turns",
    "protocol_audited_turns",
    "protocol_violations",
    "session_audited_turns",
    "session_malformed_turns",
    "session_protocol_violations",
    "proto_token_class",
)


@dataclass(frozen=True, slots=True)
class SegmentProtocolInfo:
    """Single exported segment's extracted protocol audit facts."""

    claimed_malformed: int
    path_malformed: int
    audited_turns: int
    violations: dict[str, int]
    think_proto_tag_turns: int
    empty_param_turns: int
    truncated_heredoc_turns: int
    has_session_summary: bool
    session_audited: int | None
    session_malformed: int
    session_violations: dict[str, int] | None
    session_think_proto_tag_turns: int | None
    session_empty_param_turns: int | None
    session_truncated_heredoc_turns: int | None
    proto_token_class: list[int] | None
    family: str


@dataclass(frozen=True, slots=True)
class SegmentProtocolPlan:
    """Resolved per-segment protocol outputs ready to attach onto a
    RolloutState."""

    k_mal: int
    gated_reward: float
    proto_token_class: list[int] | None
    proto_is_clean_traj: bool
    tool_protocol_payload: dict[str, Any] | None


def offline_qwen_protocol_info(item: Mapping[str, Any], detector: ToolProtocolDetector) -> SegmentProtocolInfo:
    """离线单测或未开启在线审计时，用同一 Qwen35 检测器复核导出的 tool_turns。"""
    input_ids = list(item["input_ids"])
    labels = list(item["labels"])
    audited_turns = 0
    malformed_turns = 0
    think_proto_tag_turns = 0
    empty_param_turns = 0
    truncated_heredoc_turns = 0
    violations: dict[str, int] = {}
    audited_spans: list[tuple[TurnProtocolAudit, int, int]] = []
    for turn in item.get("tool_turns") or ():
        if not isinstance(turn, ToolTurn):
            continue
        slice_ids = input_ids[turn.start : turn.end]
        starts_in_thinking = bool(detector.prompt_starts_in_thinking(input_ids[: turn.start]))
        audit = detector.inspect_turn(
            output_ids=slice_ids,
            tools=tools_from_tool_turn(turn),
            finish_reason="length" if turn.truncated else "stop",
            starts_in_thinking=starts_in_thinking,
        )
        audited_turns += 1
        if audit.is_malformed:
            malformed_turns += 1
        if audit.think_proto_tag_count > 0:
            think_proto_tag_turns += 1
        if audit.empty_param_count > 0:
            empty_param_turns += 1
        if audit.truncated_heredoc_count > 0:
            truncated_heredoc_turns += 1
        for code in audit.violations:
            violations[code] = violations.get(code, 0) + 1
        audited_spans.append((audit, turn.start, len(slice_ids)))
    classes = paint_proto_token_classes(len(input_ids), audited_spans, labels=labels)
    return SegmentProtocolInfo(
        claimed_malformed=malformed_turns,
        path_malformed=malformed_turns,
        audited_turns=audited_turns,
        violations=violations,
        think_proto_tag_turns=think_proto_tag_turns,
        empty_param_turns=empty_param_turns,
        truncated_heredoc_turns=truncated_heredoc_turns,
        has_session_summary=False,
        session_audited=None,
        session_malformed=malformed_turns,
        session_violations=None,
        session_think_proto_tag_turns=None,
        session_empty_param_turns=None,
        session_truncated_heredoc_turns=None,
        proto_token_class=classes,
        family="qwen3_5",
    )


def _opt_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _first_present_int(values: Sequence[int | None]) -> int | None:
    for value in values:
        if value is not None:
            return value
    return None


def extract_segment_protocol_info(
    item: Mapping[str, Any],
    family: str,
    detector: ToolProtocolDetector | None,
) -> SegmentProtocolInfo:
    """优先复用 ExportPipeline 在线协议摘要，缺失时按需回退离线 Qwen35 复核。"""
    resolved_family = family if family != "none" else "qwen3_5"
    if any(key in item for key in _PROTOCOL_TRACE_KEYS):
        raw_malformed = item.get("protocol_malformed_turns")
        claimed_malformed = (
            int(raw_malformed) if raw_malformed is not None else (1 if item.get("protocol_violations") else 0)
        )
        raw_path_malformed = item.get("protocol_path_malformed_turns")
        path_malformed = int(raw_path_malformed) if raw_path_malformed is not None else claimed_malformed
        tool_turns = item.get("tool_turns")
        default_audited = (
            max(len(tool_turns), claimed_malformed) if isinstance(tool_turns, list) else claimed_malformed
        )
        proto = item.get("proto_token_class")
        if isinstance(proto, list):
            proto = list(proto)
            labels = item.get("labels")
            if isinstance(labels, list) and len(labels) == len(proto):
                for position, label in enumerate(labels):
                    if label == -100:
                        proto[position] = int(ProtocolTokenClass.CONTENT)
        else:
            proto = None
        has_session_summary = (
            "session_malformed_turns" in item
            or "session_protocol_violations" in item
            or "session_audited_turns" in item
        )
        raw_session_violations = item.get("session_protocol_violations")
        return SegmentProtocolInfo(
            claimed_malformed=claimed_malformed,
            path_malformed=path_malformed,
            audited_turns=int(item.get("protocol_audited_turns", default_audited)),
            violations=dict(item.get("protocol_violations") or {}),
            think_proto_tag_turns=int(item.get("protocol_think_proto_tag_turns", 0)),
            empty_param_turns=int(item.get("protocol_empty_param_turns", 0)),
            truncated_heredoc_turns=int(item.get("protocol_truncated_heredoc_turns", 0)),
            has_session_summary=has_session_summary,
            session_audited=_opt_int(item.get("session_audited_turns")),
            session_malformed=int(item.get("session_malformed_turns", claimed_malformed)),
            session_violations=dict(raw_session_violations) if isinstance(raw_session_violations, dict) else None,
            session_think_proto_tag_turns=_opt_int(item.get("session_think_proto_tag_turns")),
            session_empty_param_turns=_opt_int(item.get("session_empty_param_turns")),
            session_truncated_heredoc_turns=_opt_int(item.get("session_truncated_heredoc_turns")),
            proto_token_class=proto,
            family=resolved_family,
        )
    if family == "qwen3_5" and detector is not None and item.get("tool_turns"):
        return offline_qwen_protocol_info(item, detector)
    return SegmentProtocolInfo(
        claimed_malformed=0,
        path_malformed=0,
        audited_turns=0,
        violations={},
        think_proto_tag_turns=0,
        empty_param_turns=0,
        truncated_heredoc_turns=0,
        has_session_summary=False,
        session_audited=None,
        session_malformed=0,
        session_violations=None,
        session_think_proto_tag_turns=None,
        session_empty_param_turns=None,
        session_truncated_heredoc_turns=None,
        proto_token_class=None,
        family=family,
    )


def plan_session_protocol_segments(
    exported: Sequence[Mapping[str, Any]],
    *,
    score: float,
    tool_protocol_family: Literal["none", "glm", "qwen3_5"] = "none",
    tool_protocol_reward_gate: ToolProtocolRewardGate = "off",
    tool_protocol_malformed_reward: float = 0.0,
    tool_protocol_gate_include_rolled_back: bool = True,
    tool_protocol_detector: ToolProtocolDetector | None = None,
    tokenizer: Any = None,
    session_audited_turns: int | None = None,
    session_think_proto_tag_turns: int | None = None,
    session_empty_param_turns: int | None = None,
    session_truncated_heredoc_turns: int | None = None,
) -> list[SegmentProtocolPlan]:
    """Build authoritative per-segment protocol plans and 14-key tool_protocol
    payloads."""
    resolved_detector = tool_protocol_detector
    need_offline_audit = any(
        not any(key in item for key in _PROTOCOL_TRACE_KEYS) and item.get("tool_turns") for item in exported
    )
    if (
        resolved_detector is None
        and tool_protocol_family == "qwen3_5"
        and need_offline_audit
        and tokenizer is not None
    ):
        resolved_detector = build_tool_protocol_detector("qwen3_5", tokenizer)
    resolved_family: str = tool_protocol_family
    if resolved_detector is not None and resolved_family == "none":
        resolved_family = getattr(resolved_detector, "family", "qwen3_5") or "qwen3_5"

    infos = [extract_segment_protocol_info(item, resolved_family, resolved_detector) for item in exported]

    sum_seg_audited = sum(info.audited_turns for info in infos)
    sum_seg_malformed = sum(info.claimed_malformed for info in infos)
    sum_seg_think = sum(info.think_proto_tag_turns for info in infos)
    sum_seg_empty = sum(info.empty_param_turns for info in infos)
    sum_seg_heredoc = sum(info.truncated_heredoc_turns for info in infos)
    merged_seg_violations: dict[str, int] = {}
    for info in infos:
        for code, count in info.violations.items():
            merged_seg_violations[code] = merged_seg_violations.get(code, 0) + int(count)

    has_session_summary = any(info.has_session_summary for info in infos) or session_audited_turns is not None
    session_malformed_turns = (
        max((info.session_malformed for info in infos), default=0) if has_session_summary else sum_seg_malformed
    )
    session_violations: dict[str, int] | None = next(
        (info.session_violations for info in infos if info.session_violations),
        next((info.session_violations for info in infos if info.session_violations is not None), None),
    )

    if tool_protocol_gate_include_rolled_back and has_session_summary:
        # 已拿到全会话协议汇总且包含回滚叶，所有分段统一写入权威全会话轮次与违规计数。
        raw_session_audited = (
            session_audited_turns
            if session_audited_turns is not None
            else _first_present_int([info.session_audited for info in infos])
        )
        raw_session_think = (
            session_think_proto_tag_turns
            if session_think_proto_tag_turns is not None
            else _first_present_int([info.session_think_proto_tag_turns for info in infos])
        )
        raw_session_empty = (
            session_empty_param_turns
            if session_empty_param_turns is not None
            else _first_present_int([info.session_empty_param_turns for info in infos])
        )
        raw_session_heredoc = (
            session_truncated_heredoc_turns
            if session_truncated_heredoc_turns is not None
            else _first_present_int([info.session_truncated_heredoc_turns for info in infos])
        )
        ledger_malformed = session_malformed_turns
        ledger_violations = dict(session_violations or {})
        ledger_audited = (
            int(raw_session_audited)
            if raw_session_audited is not None
            else max(sum_seg_audited, sum_seg_audited + max(0, session_malformed_turns - sum_seg_malformed))
        )
        ledger_think = int(raw_session_think) if raw_session_think is not None else sum_seg_think
        ledger_empty = int(raw_session_empty) if raw_session_empty is not None else sum_seg_empty
        ledger_heredoc = int(raw_session_heredoc) if raw_session_heredoc is not None else sum_seg_heredoc
    else:
        # 仅统计幸存导出链（或离线复核路径）：各段已按新增认领去重，累计和即权威会话计数。
        ledger_malformed = sum_seg_malformed
        ledger_violations = dict(merged_seg_violations)
        ledger_audited = sum_seg_audited
        ledger_think = sum_seg_think
        ledger_empty = sum_seg_empty
        ledger_heredoc = sum_seg_heredoc

    protocol_active = (
        ledger_audited > 0
        or session_malformed_turns > 0
        or tool_protocol_family != "none"
        or tool_protocol_reward_gate != "off"
    )

    plans: list[SegmentProtocolPlan] = []
    for item, info in zip(exported, infos):
        k_mal = (
            max(info.path_malformed, session_malformed_turns)
            if tool_protocol_gate_include_rolled_back
            else info.path_malformed
        )
        gated_reward = apply_trajectory_format_gate(
            score,
            k_mal=k_mal,
            mode=tool_protocol_reward_gate,
            malformed_reward=tool_protocol_malformed_reward,
        )
        payload: dict[str, Any] | None = None
        if protocol_active:
            payload = {
                "family": info.family,
                "audited_turns": int(ledger_audited),
                "malformed_turns": int(ledger_malformed),
                "session_malformed_turns": int(session_malformed_turns),
                "is_malformed_traj": bool(k_mal > 0),
                "violations": dict(ledger_violations),
                "raw_task_reward": float(score),
                "gated_reward": float(gated_reward),
                "gate_triggered": bool(tool_protocol_reward_gate != "off" and k_mal > 0),
                "any_turn_truncated": bool(item.get("any_turn_truncated", item.get("finish_reason") == "length")),
                "truncated_turn_count": int(
                    item.get("truncated_turn_count", 1 if item.get("finish_reason") == "length" else 0)
                ),
                "empty_param_turns": int(ledger_empty),
                "truncated_heredoc_turns": int(ledger_heredoc),
                "think_proto_tag_turns": int(ledger_think),
            }
        plans.append(
            SegmentProtocolPlan(
                k_mal=k_mal,
                gated_reward=gated_reward,
                proto_token_class=list(info.proto_token_class) if info.proto_token_class is not None else None,
                proto_is_clean_traj=k_mal == 0,
                tool_protocol_payload=payload,
            )
        )
    return plans


__all__ = [
    "SegmentProtocolInfo",
    "SegmentProtocolPlan",
    "apply_trajectory_format_gate",
    "extract_segment_protocol_info",
    "offline_qwen_protocol_info",
    "plan_session_protocol_segments",
]
