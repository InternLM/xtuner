"""在线工具调用协议审计与执行器（零 Ray / aiohttp 依赖）。

将 SessionServer 与具体协议检测器解耦：
- off：O(1) 零开销，不构造检测器；
- audit：放行流式与非流式，记录每轮 TurnProtocolAudit，不改写响应；
- enforce：要求非流式（流式返 400 BadRequestError），正常 commit_turn 并在响应出口剥离畸形工具调用、注入
  X-XTuner-Protocol-Violation 响应头（保持 HTTP 200 可结算）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence, TypeAlias

from ..tool_protocol import ToolProtocolDetector, TurnProtocolAudit, build_tool_protocol_detector
from .protocol_adapter import BadRequestError, sanitize_malformed_response


ProtocolEnforcementMode: TypeAlias = Literal["off", "audit", "enforce"]
ToolProtocolFamily: TypeAlias = Literal["none", "glm", "qwen3_5"]

_VALID_MODES = ("off", "audit", "enforce")
_VALID_FAMILIES = ("none", "glm", "qwen3_5")


@dataclass(frozen=True, slots=True)
class ProtocolEnforcementResult:
    """非流式出口执行协议清洗后的最小不可变结果。"""

    modified: bool = False
    violation: str | None = None
    extra_headers: tuple[tuple[str, str], ...] = ()


class ToolProtocolEnforcer:
    """SessionServer 在线协议审计与响应剥离执行器。"""

    def __init__(
        self,
        *,
        mode: ProtocolEnforcementMode = "off",
        family: ToolProtocolFamily = "none",
        tokenizer: Any = None,
    ) -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"Unknown tool_protocol_enforcement: {mode!r}")
        if family not in _VALID_FAMILIES:
            raise ValueError(f"Unknown tool protocol family: {family!r}")
        self.mode: ProtocolEnforcementMode = mode
        self.family: ToolProtocolFamily = family
        # off 模式零开销，不构造底层协议检测器。
        self.detector: ToolProtocolDetector | None = (
            build_tool_protocol_detector(family, tokenizer) if (mode != "off" and tokenizer is not None) else None
        )

    def validate_request(self, *, is_stream: bool) -> None:
        """Enforce 模式要求非流式生成，audit / off 原生放行流式与非流式。"""
        if self.mode == "enforce" and is_stream:
            raise BadRequestError("tool_protocol_enforcement='enforce' requires non-stream generation")

    def audit_turn(
        self,
        *,
        output_ids: Sequence[int],
        prompt_ids: Sequence[int] | None,
        tools: Any,
        finish_reason: Literal["stop", "length"] | None,
    ) -> TurnProtocolAudit | None:
        """在 commit_turn 前审计单轮生成；关闭、无检测器或无工具声明时 O(1) 返回 None。"""
        if self.mode == "off" or self.detector is None or not tools:
            return None
        starts_in_thinking = self.detector.prompt_starts_in_thinking(prompt_ids)
        return self.detector.inspect_turn(
            output_ids=output_ids,
            tools=tools,
            finish_reason=finish_reason,
            starts_in_thinking=starts_in_thinking,
        )

    def enforce_response(
        self,
        parsed_response: dict[str, Any],
        *,
        fmt: str,
        audit: TurnProtocolAudit | None,
    ) -> ProtocolEnforcementResult:
        """仅在 enforce 模式且本轮畸形时剥离工具调用并附带 X-XTuner-Protocol-Violation 响应头。"""
        if self.mode != "enforce" or audit is None or not audit.is_malformed:
            return ProtocolEnforcementResult()
        sanitize_malformed_response(parsed_response, fmt=fmt)
        violation = (
            audit.violations[0]
            if audit.violations
            else ("truncated_in_tool_call" if audit.truncated_in_tool_call else "protocol_violation")
        )
        return ProtocolEnforcementResult(
            modified=True,
            violation=violation,
            extra_headers=(("X-XTuner-Protocol-Violation", violation),),
        )


__all__ = [
    "ProtocolEnforcementMode",
    "ProtocolEnforcementResult",
    "ToolProtocolEnforcer",
    "ToolProtocolFamily",
]
