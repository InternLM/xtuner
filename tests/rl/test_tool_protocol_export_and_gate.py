"""ExportPipeline 协议审计、截断掩码跳过畸形轮与 TrialAgentLoop 硬零门控行为回归测试。

- TestExportPipelineProtocolAndTruncation
  - test_mask_truncated_turns_skip_malformed_preserves_malformed_supervision_and_i7_ledger
  - test_rolled_back_malformed_leaf_captured_in_session_protocol_summary
  - test_default_no_audit_zero_pollution_and_legacy_2510_exports_unchanged
- TestTrialTrajectoryFormatGateAndCoexistence
  - test_hard_zero_reward_gate_and_rejects_pruned_smooth_mult
  - test_offline_qwen_fallback_matches_online_audit_and_coexists_with_glm_detector
  - test_rollback_and_multi_segment_session_protocol_metrics_consistency
"""

from __future__ import annotations

import copy
import pickle
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast

import pytest
from mini_agent import SequenceLimits
from pydantic import ValidationError

from xtuner.v1.data_proto.rl_data import RolloutState, discard_rollout_state
from xtuner.v1.rl.agent_loop.agent_loop import apply_trajectory_format_gate as apply_gate_from_agent_loop
from xtuner.v1.rl.agent_loop.trial_agent_loop import (
    TrialAgentLoop,
    TrialAgentLoopConfig,
    apply_trajectory_format_gate,
)
from xtuner.v1.rl.agent_loop.trial_agent_loop.protocol_segments import plan_session_protocol_segments
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial.base import Trial, TrialConfig, TrialContext, TrialResult
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import (
    TraceData,
    _TraceSession,
    materialize_training_segments,
)
from xtuner.v1.rl.rollout.export_pipeline import ExportPipeline
from xtuner.v1.rl.rollout.message_matcher import resolve_matcher
from xtuner.v1.rl.rollout.session_forest import SessionForest, TurnNode
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore
from xtuner.v1.rl.tool_protocol import (
    GLMToolDetector,
    ProtocolTokenClass,
    Qwen35XmlToolDetector,
    TurnProtocolAudit,
)
from xtuner.v1.rl.trainer.controller import TrainingController


TOK_THINK = 1
TOK_END_THINK = 2
TOK_OPEN = 3
TOK_CLOSE = 4
TOK_IM_END = 5
TOK_ARG_KEY = 6
TOK_END_ARG_KEY = 7
TOK_ARG_VAL = 8
TOK_END_ARG_VAL = 9

PROTOCOL_EXPORT_KEYS = frozenset(
    {
        "protocol_malformed_turns",
        "protocol_audited_turns",
        "protocol_violations",
        "protocol_think_proto_tag_turns",
        "protocol_empty_param_turns",
        "protocol_truncated_heredoc_turns",
        "session_malformed_turns",
        "session_protocol_violations",
        "proto_token_class",
    }
)

TOOL_PROTOCOL_EXTRA_KEYS = frozenset(
    {
        "family",
        "audited_turns",
        "malformed_turns",
        "session_malformed_turns",
        "is_malformed_traj",
        "violations",
        "raw_task_reward",
        "gated_reward",
        "gate_triggered",
        "any_turn_truncated",
        "truncated_turn_count",
        "empty_param_turns",
        "truncated_heredoc_turns",
        "think_proto_tag_turns",
    }
)

BASH_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"},
                },
                "required": ["command"],
            },
        },
    }
]


class _DualProtocolTokenizer:
    """轻量字符级分词器：同时提供 Qwen3.5 与 GLM 专用控制 token ID，便于零 mock 测试。"""

    unk_token_id = 0
    _SPECIAL = {
        "<think>": TOK_THINK,
        "</think>": TOK_END_THINK,
        "<tool_call>": TOK_OPEN,
        "</tool_call>": TOK_CLOSE,
        "<|im_end|>": TOK_IM_END,
        "<arg_key>": TOK_ARG_KEY,
        "</arg_key>": TOK_END_ARG_KEY,
        "<arg_value>": TOK_ARG_VAL,
        "</arg_value>": TOK_END_ARG_VAL,
    }

    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:
        if isinstance(tokens, str):
            return self._SPECIAL.get(tokens, self.unk_token_id)
        return [self._SPECIAL.get(token, self.unk_token_id) for token in tokens]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        idx = 0
        ordered_specials = sorted(self._SPECIAL.items(), key=lambda pair: -len(pair[0]))
        while idx < len(text):
            matched = False
            for token, token_id in ordered_specials:
                if text.startswith(token, idx):
                    out.append(token_id)
                    idx += len(token)
                    matched = True
                    break
            if not matched:
                out.append(100 + ord(text[idx]))
                idx += 1
        return out

    def decode(self, ids: list[int] | tuple[int, ...], skip_special_tokens: bool = False) -> str:
        inverse = {value: key for key, value in self._SPECIAL.items()}
        pieces: list[str] = []
        for token in ids:
            if token in inverse:
                if not skip_special_tokens:
                    pieces.append(inverse[token])
            elif token >= 100:
                pieces.append(chr(token - 100))
        return "".join(pieces)


class _DummyTrialConfig(TrialConfig):
    """用于校验 TrialAgentLoopConfig 公开声明与校验规则的最小 TrialConfig。"""

    def build(self, ctx: TrialContext) -> Trial:
        raise NotImplementedError


def _make_turn(
    *,
    parent_seq: int | None = None,
    request_id: str | None = "r0",
    model_step: int | None = 0,
    prompt_delta_ids: tuple[int, ...] = (200, 201),
    completion_ids: tuple[int, ...] = (300, 301),
    delta_messages: tuple[dict[str, Any], ...] = (),
    tools: Any = None,
    finish_reason: Literal["stop", "length"] | None = "stop",
    tool_call_count: int | None = 0,
    protocol_audit: TurnProtocolAudit | None = None,
) -> TurnNode:
    return TurnNode.build_unsequenced(
        request_id=request_id,
        parent_seq=parent_seq,
        model_step=model_step,
        prompt_delta_ids=prompt_delta_ids,
        completion_ids=completion_ids,
        completion_logprobs=tuple(-0.1 for _ in completion_ids),
        expert_ref=None,
        expert_layout=None,
        routed_experts_shared=True,
        delta_messages=delta_messages,
        tools=tools,
        template_args={},
        media_keys=(),
        media_data=(),
        finish_reason=finish_reason,
        tool_call_count=tool_call_count,
        shared_stop_text="",
        committed_at=0.0,
        protocol_audit=protocol_audit,
    )


def _local_store() -> Any:
    return cast(Any, RolloutTraceStore).__ray_metadata__.modified_class()


class TestExportPipelineProtocolAndTruncation:
    """ExportPipeline 协议审计、截断掩码跳过畸形轮、防回滚洗白与零污染导出行为测试。"""

    def test_mask_truncated_turns_skip_malformed_preserves_malformed_supervision_and_i7_ledger(self):
        # 良性 length 轮进 tm 桶置 -100，畸形 length 轮在 skip_malformed=True 时留 sup 桶保留标签与 proto_token_class，I7 四桶守恒恒成立
        # 示例:
        #   r0(stop, 合法调用) -> r1(length, 良性截断) -> r2(length, 畸形未闭合 tool_call)
        #   skip_malformed=False: tm = len(r1) + len(r2), r2 标签全 -100 且 proto_token_class 全 0
        #   skip_malformed=True:  tm = len(r1), sup = len(r0) + len(r2), r2 保留标签与 MALFORMED_PROTO(2)
        tok = _DualProtocolTokenizer()
        detector = Qwen35XmlToolDetector(tok)

        valid_ids = tuple(
            tok.encode("<tool_call><function=bash><parameter=command>ls</parameter></function></tool_call>")
        )
        benign_trunc_ids = tuple(tok.encode("still reasoning without tool call"))
        malformed_trunc_ids = tuple(tok.encode("<tool_call><function=bash><parameter=command>echo hi"))

        audit_r0 = detector.inspect_turn(valid_ids, tools=BASH_TOOLS, finish_reason="stop")
        audit_r1 = detector.inspect_turn(benign_trunc_ids, tools=BASH_TOOLS, finish_reason="length")
        audit_r2 = detector.inspect_turn(malformed_trunc_ids, tools=BASH_TOOLS, finish_reason="length")
        assert not audit_r0.is_malformed
        assert not audit_r1.is_malformed
        assert audit_r2.is_malformed
        assert audit_r2.truncated_in_tool_call

        store = _local_store()
        s0 = store.commit_turn(
            "sid-trunc",
            _make_turn(
                request_id="r0",
                prompt_delta_ids=(200, 201),
                completion_ids=valid_ids,
                delta_messages=({"role": "user", "content": "q"}, {"role": "assistant", "content": "c0"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                tool_call_count=1,
                protocol_audit=audit_r0,
            ),
        )
        s1 = store.commit_turn(
            "sid-trunc",
            _make_turn(
                parent_seq=s0,
                request_id="r1",
                prompt_delta_ids=(202,),
                completion_ids=benign_trunc_ids,
                delta_messages=({"role": "tool", "content": "ok"}, {"role": "assistant", "content": "c1"}),
                tools=BASH_TOOLS,
                finish_reason="length",
                tool_call_count=0,
                protocol_audit=audit_r1,
            ),
        )
        store.commit_turn(
            "sid-trunc",
            _make_turn(
                parent_seq=s1,
                request_id="r2",
                prompt_delta_ids=(203,),
                completion_ids=malformed_trunc_ids,
                delta_messages=({"role": "user", "content": "cont"}, {"role": "assistant", "content": "c2"}),
                tools=BASH_TOOLS,
                finish_reason="length",
                tool_call_count=0,
                protocol_audit=audit_r2,
            ),
        )

        # 默认 mask_truncated_turns=True, mask_truncated_turns_skip_malformed=False：r1 与 r2 均掩为 -100
        default_traces, default_stats = store.export_session(
            "sid-trunc",
            ["r0", "r1", "r2"],
            mask_truncated_turns=True,
            include_tool_turns=True,
            return_stats=True,
        )
        assert len(default_traces) == 1
        default_trace = default_traces[0]
        r0_start = 2
        r0_end = r0_start + len(valid_ids)
        r1_start = r0_end + 1
        r1_end = r1_start + len(benign_trunc_ids)
        r2_start = r1_end + 1
        r2_end = r2_start + len(malformed_trunc_ids)

        assert default_trace["labels"][r0_start:r0_end] == list(valid_ids)
        assert default_trace["labels"][r1_start:r1_end] == [-100] * len(benign_trunc_ids)
        assert default_trace["labels"][r2_start:r2_end] == [-100] * len(malformed_trunc_ids)
        assert default_trace["proto_token_class"][r1_start:r1_end] == [int(ProtocolTokenClass.CONTENT)] * len(
            benign_trunc_ids
        )
        assert default_trace["proto_token_class"][r2_start:r2_end] == [int(ProtocolTokenClass.CONTENT)] * len(
            malformed_trunc_ids
        )
        assert [turn.request_id for turn in default_trace["tool_turns"]] == ["r0"]
        assert default_stats["observed_generated_tokens"] == (
            len(valid_ids) + len(benign_trunc_ids) + len(malformed_trunc_ids)
        )
        assert default_stats["supervised_tokens"] == len(valid_ids)
        assert default_stats["truncated_masked_tokens"] == len(benign_trunc_ids) + len(malformed_trunc_ids)
        assert default_stats["observed_generated_tokens"] == (
            default_stats["supervised_tokens"]
            + default_stats["truncated_masked_tokens"]
            + default_stats["rollback_dropped_tokens"]
            + default_stats["unpromoted_ancestor_tokens"]
        )

        # 开启 mask_truncated_turns_skip_malformed=True：仅 r2（畸形 length）跳过掩码回到 sup 桶，r1 仍留 tm 桶
        kept_traces, kept_stats = store.export_session(
            "sid-trunc",
            ["r0", "r1", "r2"],
            mask_truncated_turns=True,
            mask_truncated_turns_skip_malformed=True,
            include_tool_turns=True,
            return_stats=True,
        )
        assert len(kept_traces) == 1
        kept_trace = kept_traces[0]
        assert kept_trace["labels"][r0_start:r0_end] == list(valid_ids)
        assert kept_trace["labels"][r1_start:r1_end] == [-100] * len(benign_trunc_ids)
        assert kept_trace["labels"][r2_start:r2_end] == list(malformed_trunc_ids)
        assert kept_trace["any_turn_truncated"] is True
        assert kept_trace["truncated_turn_count"] == 2
        assert kept_trace["protocol_audited_turns"] == 3
        assert kept_trace["protocol_malformed_turns"] == 1
        assert kept_trace["session_malformed_turns"] == 1
        assert [turn.request_id for turn in kept_trace["tool_turns"]] == ["r0", "r2"]

        proto_cls = kept_trace["proto_token_class"]
        assert len(proto_cls) == len(kept_trace["labels"])
        # Prompt 与被屏蔽的 r1 位强制清 0
        assert proto_cls[:r0_start] == [int(ProtocolTokenClass.CONTENT)] * r0_start
        assert proto_cls[r1_start:r1_end] == [int(ProtocolTokenClass.CONTENT)] * len(benign_trunc_ids)
        # r0 包含合法骨架 VALID_PROTO(1) 与边界 VALID_PROTO_BOUNDARY(3)
        assert int(ProtocolTokenClass.VALID_PROTO) in proto_cls[r0_start:r0_end]
        assert int(ProtocolTokenClass.VALID_PROTO_BOUNDARY) in proto_cls[r0_start:r0_end]
        # r2 跳过截断掩码后保留 MALFORMED_PROTO(2)
        assert int(ProtocolTokenClass.MALFORMED_PROTO) in proto_cls[r2_start:r2_end]

        assert kept_stats["supervised_tokens"] == len(valid_ids) + len(malformed_trunc_ids)
        assert kept_stats["truncated_masked_tokens"] == len(benign_trunc_ids)
        assert kept_stats["observed_generated_tokens"] == (
            kept_stats["supervised_tokens"]
            + kept_stats["truncated_masked_tokens"]
            + kept_stats["rollback_dropped_tokens"]
            + kept_stats["unpromoted_ancestor_tokens"]
        )

        # 同时验证 ExportPipeline.export_session 别名与 run 覆盖参数等价
        pipeline = ExportPipeline.from_legacy_flags(
            matcher=resolve_matcher("strict"),
            enable_last_assistant_rollback=False,
            mask_truncated_turns=True,
            require_routed_experts=False,
            include_tool_turns=True,
        )
        alias_traces, alias_stats = pipeline.export_session(
            store.forests["sid-trunc"],
            session_id="sid-trunc",
            observed_request_ids=["r0", "r1", "r2"],
            mask_truncated_turns_skip_malformed=True,
        )
        assert alias_traces == kept_traces
        assert alias_stats == kept_stats

    def test_rolled_back_malformed_leaf_captured_in_session_protocol_summary(self):
        # 被回滚丢弃的畸形叶仍必须计入会话级 session_malformed_turns 与 session_protocol_violations（防回滚洗白）
        # 示例:
        #   r0(clean) -> r1(畸形叶, 随后被 r2 回滚替换) 与 r0 -> r2(干净叶, 无畸形)
        #   export_session(enable_last_assistant_rollback=True): 仅导出 r2，但 session_malformed_turns == 1
        tok = _DualProtocolTokenizer()
        detector = Qwen35XmlToolDetector(tok)

        r0_ids = tuple(tok.encode("plan step"))
        bad_ids = tuple(tok.encode("<tool_call><function=unknown_tool></function></tool_call>"))
        clean_ids = tuple(tok.encode("final clean answer"))

        audit_bad = detector.inspect_turn(bad_ids, tools=BASH_TOOLS, finish_reason="stop")
        assert audit_bad.is_malformed
        assert "unknown_tool_or_missing_required" in audit_bad.violations

        store = _local_store()
        s0 = store.commit_turn(
            "sid-rb",
            _make_turn(
                request_id="r0",
                prompt_delta_ids=(200,),
                completion_ids=r0_ids,
                delta_messages=({"role": "user", "content": "solve"}, {"role": "assistant", "content": "plan"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=None,
            ),
        )
        # 畸形分支 r1：替换位为 index=3 的 assistant
        store.commit_turn(
            "sid-rb",
            _make_turn(
                parent_seq=s0,
                request_id="r1",
                prompt_delta_ids=(201,),
                completion_ids=bad_ids,
                delta_messages=(
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": "bad_call_text"},
                ),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit_bad,
            ),
        )
        # 干净重试分支 r2：在同一前缀处替换 r1 的末轮 assistant 且延续至下一轮（触发保守回滚撤回 r1）；
        # 且故意让 r2 链上所有节点 protocol_audit=None，验证仅被回滚叶含审计时仍能防洗白输出。
        store.commit_turn(
            "sid-rb",
            _make_turn(
                parent_seq=s0,
                request_id="r2",
                prompt_delta_ids=(201, 202),
                completion_ids=clean_ids,
                delta_messages=(
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": "repaired_reply"},
                    {"role": "user", "content": "confirm"},
                    {"role": "assistant", "content": "done"},
                ),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=None,
            ),
        )

        traces, stats = store.export_session(
            "sid-rb",
            ["r0", "r1", "r2"],
            enable_last_assistant_rollback=True,
            return_stats=True,
        )
        assert len(traces) == 1
        assert traces[0]["request_ids"] == ["r0", "r2"]
        assert stats["rollback_dropped_request_ids"] == ["r1"]
        assert stats["rollback_dropped_tokens"] == len(bad_ids)
        assert stats["observed_generated_tokens"] == (
            stats["supervised_tokens"]
            + stats["truncated_masked_tokens"]
            + stats["rollback_dropped_tokens"]
            + stats["unpromoted_ancestor_tokens"]
        )

        # 幸存链自身无畸形，但会话级摘要完整捕获被回滚叶 r1 的畸形与违规码
        trace = traces[0]
        assert PROTOCOL_EXPORT_KEYS <= set(trace.keys())
        assert trace["protocol_audited_turns"] == 0
        assert trace["protocol_malformed_turns"] == 0
        assert trace["protocol_violations"] == {}
        assert trace["session_malformed_turns"] == 1
        assert trace["session_protocol_violations"] == {"unknown_tool_or_missing_required": 1}
        assert len(trace["proto_token_class"]) == len(trace["labels"])

    def test_default_no_audit_zero_pollution_and_legacy_2510_exports_unchanged(self):
        # 无协议审计会话不输出 9 个协议字段；legacy 三出口继续透传调用方 mask_truncated_turns（#2510 零回归）
        # 示例:
        #   无审计 2 轮链 (r0 stop -> r1 length):
        #   export_session: 不含任何 protocol_* / proto_token_class 键，但含 any_turn_truncated=True
        #   export_by_path / export_by_messages / export_latest_chain: mask_truncated_turns=False 保留 r1，True 屏蔽 r1
        store = _local_store()
        s0 = store.commit_turn(
            "sid-plain",
            _make_turn(
                request_id="r0",
                prompt_delta_ids=(10, 11),
                completion_ids=(20, 21),
                delta_messages=({"role": "user", "content": "u0"}, {"role": "assistant", "content": "a0"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=None,
            ),
        )
        store.commit_turn(
            "sid-plain",
            _make_turn(
                parent_seq=s0,
                request_id="r1",
                prompt_delta_ids=(12,),
                completion_ids=(30, 31, 32),
                delta_messages=({"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}),
                tools=BASH_TOOLS,
                finish_reason="length",
                protocol_audit=None,
            ),
        )

        # 1. export_session 对无审计会话零协议键污染
        exported = store.export_session("sid-plain", ["r0", "r1"])
        assert len(exported) == 1
        assert PROTOCOL_EXPORT_KEYS.isdisjoint(exported[0].keys())
        assert exported[0]["finish_reason"] == "length"
        assert exported[0]["any_turn_truncated"] is True
        assert exported[0]["truncated_turn_count"] == 1

        # 2. legacy 导出（export_by_path / export_by_messages / export_latest_chain）继续透传 mask_truncated_turns
        forest = store.forests["sid-plain"]
        path = forest.path_to(max(forest.nodes))
        full_messages = [
            {"role": "user", "content": "u0"},
            {"role": "assistant", "content": "a0"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
        ]

        unmasked_path = ExportPipeline.export_by_path(
            forest, session_id="sid-plain", path=path, include_tool_turns=True, mask_truncated_turns=False
        )
        masked_path = ExportPipeline.export_by_path(
            forest, session_id="sid-plain", path=path, include_tool_turns=True, mask_truncated_turns=True
        )
        assert unmasked_path["labels"] == [-100, -100, 20, 21, -100, 30, 31, 32]
        assert masked_path["labels"] == [-100, -100, 20, 21, -100, -100, -100, -100]
        assert [t.request_id for t in unmasked_path["tool_turns"]] == ["r0", "r1"]
        assert [t.request_id for t in masked_path["tool_turns"]] == ["r0"]
        assert PROTOCOL_EXPORT_KEYS.isdisjoint(unmasked_path.keys())
        assert "any_turn_truncated" not in unmasked_path

        unmasked_msg = store.export_training_trace(
            "sid-plain", full_messages, tools=BASH_TOOLS, include_tool_turns=True, mask_truncated_turns=False
        )
        masked_msg = store.export_training_trace(
            "sid-plain", full_messages, tools=BASH_TOOLS, include_tool_turns=True, mask_truncated_turns=True
        )
        assert unmasked_msg["labels"] == unmasked_path["labels"]
        assert masked_msg["labels"] == masked_path["labels"]

        unmasked_latest = store.export_partial_training_trace(
            "sid-plain", include_tool_turns=True, mask_truncated_turns=False
        )
        masked_latest = store.export_partial_training_trace(
            "sid-plain", include_tool_turns=True, mask_truncated_turns=True
        )
        assert unmasked_latest["labels"] == unmasked_path["labels"]
        assert masked_latest["labels"] == masked_path["labels"]

        # 3. 即使节点带畸形审计，legacy 导出固定 mask_truncated_turns_skip_malformed=False，mask_truncated_turns=True 仍屏蔽
        malformed_forest = SessionForest("sid-legacy-mal")
        malformed_audit = TurnProtocolAudit(
            family="qwen3_5",
            is_malformed=True,
            violations=("truncated_in_tool_call",),
            valid_proto_spans=(),
            malformed_spans=((0, 2),),
            truncated_in_tool_call=True,
        )
        malformed_forest.append_node(
            _make_turn(
                request_id="r0",
                prompt_delta_ids=(10,),
                completion_ids=(40, 41),
                delta_messages=({"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}),
                tools=BASH_TOOLS,
                finish_reason="length",
                protocol_audit=malformed_audit,
            )
        )
        legacy_masked = ExportPipeline.export_latest_chain(
            malformed_forest, session_id="sid-legacy-mal", include_tool_turns=True, mask_truncated_turns=True
        )
        assert legacy_masked["labels"] == [-100, -100, -100]
        assert legacy_masked["tool_turns"] == []


class TestTrialTrajectoryFormatGateAndCoexistence:
    """TrialAgentLoop 硬零奖励门控、离线 Qwen3.5 复核兜底、RolloutState 生命周期及与 GLM 共存测试。"""

    def test_hard_zero_reward_gate_and_rejects_pruned_smooth_mult(self, tmp_path: Path):
        # 验证 off/hard_zero 奖励门控、拒绝已裁撤 smooth_mult 与字段、include_rolled_back 切换、14 键 schema 与 RolloutState 生命周期
        # 示例:
        #   apply_trajectory_format_gate(1.0, k_mal=1, mode="hard_zero") -> 0.0
        #   apply_trajectory_format_gate(1.0, k_mal=1, mode="smooth_mult") -> ValueError
        #   幸存链无畸形但 session_malformed_turns=1: include_rolled_back=True -> reward=0.0; False -> reward=1.0
        assert apply_trajectory_format_gate is apply_gate_from_agent_loop
        assert apply_trajectory_format_gate(1.0, k_mal=2, mode="off") == 1.0
        assert apply_trajectory_format_gate(1.0, k_mal=0, mode="hard_zero") == 1.0
        assert apply_trajectory_format_gate(1.0, k_mal=1, mode="hard_zero") == 0.0
        assert apply_trajectory_format_gate(1.0, k_mal=2, mode="hard_zero", malformed_reward=-0.25) == -0.25
        with pytest.raises(ValueError, match="Unknown tool protocol reward gate mode"):
            apply_trajectory_format_gate(1.0, k_mal=1, mode=cast(Any, "smooth_mult"))

        # TrialAgentLoopConfig 5 个默认关闭字段 + 拒绝 smooth_mult 与已裁撤字段
        base_cfg_kwargs: dict[str, Any] = {
            "hf_checkpoint": "dummy-ckpt",
            "trial_cfg": _DummyTrialConfig(),
            "model_name": "m",
            "model_url": "http://127.0.0.1:8000",
            "work_dir": tmp_path,
            "limits": SequenceLimits(context=256, pack=256, max_output=64),
        }
        cfg = TrialAgentLoopConfig(**base_cfg_kwargs)
        assert cfg.mask_truncated_turns_skip_malformed is False
        assert cfg.tool_protocol_family == "none"
        assert cfg.tool_protocol_reward_gate == "off"
        assert cfg.tool_protocol_malformed_reward == 0.0
        assert cfg.tool_protocol_gate_include_rolled_back is True
        with pytest.raises(ValidationError):
            TrialAgentLoopConfig(**base_cfg_kwargs, tool_protocol_reward_gate=cast(Any, "smooth_mult"))
        for pruned_field in (
            "tool_protocol_gate_cap",
            "tool_protocol_gate_decay",
            "compact_filter_benign_truncated",
        ):
            pruned_kwargs: dict[str, Any] = {**base_cfg_kwargs, pruned_field: 0.2}
            with pytest.raises(ValidationError):
                TrialAgentLoopConfig(**pruned_kwargs)

        # 构造幸存链无畸形但回滚叶含畸形的导出轨迹
        audited_trace = cast(
            TraceData,
            {
                "input_ids": [10, 11, 20, 21, 22],
                "labels": [-100, -100, 20, 21, 22],
                "logprobs": [0.0, 0.0, -0.1, -0.1, -0.1],
                "prompt_ids": [10, 11],
                "response_ids": [20, 21, 22],
                "response_model_steps": [0, 0, 0],
                "request_ids": ["r0", "r2"],
                "routed_experts": None,
                "finish_reason": "stop",
                "any_turn_truncated": False,
                "truncated_turn_count": 0,
                "protocol_malformed_turns": 0,
                "protocol_audited_turns": 1,
                "protocol_violations": {},
                "protocol_think_proto_tag_turns": 0,
                "protocol_empty_param_turns": 1,
                "protocol_truncated_heredoc_turns": 0,
                "session_malformed_turns": 1,
                "session_protocol_violations": {"unclosed_tool_call": 1},
                "proto_token_class": [0, 0, 3, 1, 0],
            },
        )

        # include_rolled_back=True：触发硬零门控，14 键 schema 精确匹配，无 benign_truncated / pg_loss_scale
        gated_parts = materialize_training_segments(
            RolloutState(message=[], session_id=101, rollout_id=1),
            [audited_trace],
            score=1.0,
            terminal="Complete",
            pack=64,
            tool_protocol_family="qwen3_5",
            tool_protocol_reward_gate="hard_zero",
            tool_protocol_malformed_reward=0.0,
            tool_protocol_gate_include_rolled_back=True,
        )
        assert isinstance(gated_parts, list) and len(gated_parts) == 1
        gated = gated_parts[0]
        assert gated.reward == {"score": 0.0}
        assert gated.proto_is_clean_traj is False
        assert gated.proto_token_class == [0, 0, 3, 1, 0]
        assert gated.proto_boundary_adv_scale == 1.0
        assert not hasattr(gated, "pg_loss_scale")
        gated.validate_training()
        tp = gated.extra_fields["tool_protocol"]
        assert set(tp.keys()) == TOOL_PROTOCOL_EXTRA_KEYS
        assert tp == {
            "family": "qwen3_5",
            "audited_turns": 2,
            "malformed_turns": 1,
            "session_malformed_turns": 1,
            "is_malformed_traj": True,
            "violations": {"unclosed_tool_call": 1},
            "raw_task_reward": 1.0,
            "gated_reward": 0.0,
            "gate_triggered": True,
            "any_turn_truncated": False,
            "truncated_turn_count": 0,
            "empty_param_turns": 1,
            "truncated_heredoc_turns": 0,
            "think_proto_tag_turns": 0,
        }

        # include_rolled_back=False：仅按幸存链畸形数（0）判定，不触发门控
        nongated_parts = materialize_training_segments(
            RolloutState(message=[], session_id=102, rollout_id=2),
            [audited_trace],
            score=1.0,
            terminal="Complete",
            pack=64,
            tool_protocol_family="qwen3_5",
            tool_protocol_reward_gate="hard_zero",
            tool_protocol_gate_include_rolled_back=False,
        )
        assert isinstance(nongated_parts, list) and len(nongated_parts) == 1
        nongated = nongated_parts[0]
        assert nongated.reward == {"score": 1.0}
        assert nongated.proto_is_clean_traj is True
        assert nongated.extra_fields["tool_protocol"]["gate_triggered"] is False
        assert nongated.extra_fields["tool_protocol"]["violations"] == {}

        # 默认全关 + 无在线审计轨迹：零污染 extra_fields
        plain_trace = cast(
            TraceData,
            {
                "input_ids": [10, 11, 20, 21],
                "labels": [-100, -100, 20, 21],
                "logprobs": [0.0, 0.0, -0.1, -0.1],
                "prompt_ids": [10, 11],
                "response_ids": [20, 21],
                "response_model_steps": [0, 0],
                "request_ids": ["r0"],
                "routed_experts": None,
                "finish_reason": "stop",
            },
        )
        plain_parts = materialize_training_segments(
            RolloutState(message=[], session_id=103, rollout_id=3),
            [plain_trace],
            score=1.0,
            terminal="Complete",
            pack=64,
        )
        assert isinstance(plain_parts, list) and len(plain_parts) == 1
        plain = plain_parts[0]
        assert "tool_protocol" not in plain.extra_fields
        assert plain.proto_token_class is None
        assert plain.proto_is_clean_traj is True
        assert plain.proto_boundary_adv_scale == 1.0

        # RolloutState 生命周期：旧 pickle __setstate__ 兼容、clone_for_attempt / reset_response / discard 重置与长度校验
        state = gated.model_copy(deep=True)
        state.proto_boundary_adv_scale = 0.5
        raw_state = copy.deepcopy(state.__getstate__())
        for missing_key in ("proto_token_class", "proto_boundary_adv_scale", "proto_is_clean_traj"):
            raw_state["__dict__"].pop(missing_key, None)
        restored = RolloutState.__new__(RolloutState)
        restored.__setstate__(raw_state)
        assert restored.proto_token_class is None
        assert restored.proto_boundary_adv_scale == 1.0
        assert restored.proto_is_clean_traj is True

        # 真实 pickle 往返保留协议字段
        roundtripped = pickle.loads(pickle.dumps(state))
        assert roundtripped.proto_token_class == [0, 0, 3, 1, 0]
        assert roundtripped.proto_boundary_adv_scale == 0.5
        assert roundtripped.proto_is_clean_traj is False

        # clone_for_attempt 重置 3 个协议字段
        prompt_template = RolloutState(
            message=[{"role": "user", "content": "hi"}],
            proto_token_class=[0, 1],
            proto_boundary_adv_scale=0.25,
            proto_is_clean_traj=False,
        )
        cloned = prompt_template.clone_for_attempt(group_id=1, rollout_id=2, session_id=3)
        assert cloned.proto_token_class is None
        assert cloned.proto_boundary_adv_scale == 1.0
        assert cloned.proto_is_clean_traj is True

        # validate_training 拦截 proto_token_class 长度失配
        bad_len_state = gated.model_copy(deep=True)
        bad_len_state.proto_token_class = [0, 1]
        with pytest.raises(ValueError, match="proto_token_class length"):
            bad_len_state.validate_training()

        # reset_response 与 discard_rollout_state 清理协议字段
        state.reset_response()
        assert state.proto_token_class is None
        assert state.proto_boundary_adv_scale == 1.0
        assert state.proto_is_clean_traj is True

        discard_rollout_state(roundtripped)
        assert roundtripped.proto_token_class is None
        assert roundtripped.proto_boundary_adv_scale == 1.0
        assert roundtripped.proto_is_clean_traj is True

    def test_offline_qwen_fallback_matches_online_audit_and_coexists_with_glm_detector(self):
        # 未开在线审计时离线复核 tool_turns 产出与在线审计一致的 proto_token_class/tool_protocol，且与 GLM 检测器正交共存
        # 示例:
        #   2 轮会话 (r0 合法 Qwen3.5 调用 -> r1 畸形 Qwen3.5 调用且含空参诊断):
        #   在线审计出口 vs 离线 tool_turns 复核出口: proto_token_class / reward / extra_fields["tool_protocol"] 逐字段一致
        #   同时传入 GLMToolDetector(mask=True) + Qwen35XmlToolDetector: 两套 extra_fields 与标签掩码互不覆盖
        tok = _DualProtocolTokenizer()
        qwen_detector = Qwen35XmlToolDetector(tok)
        glm_detector = GLMToolDetector(tok)

        turn0_text = "<tool_call><function=bash><parameter=command></parameter></function></tool_call>"
        turn1_text = (
            "<think></parameter></parameter></think>"
            "<tool_call><function=bash><parameter=command>ls</parameter><parameter=command>pwd</parameter></function></tool_call>"
        )
        turn0_ids = tuple(tok.encode(turn0_text))
        turn1_ids = tuple(tok.encode(turn1_text))

        audit0 = qwen_detector.inspect_turn(turn0_ids, tools=BASH_TOOLS, finish_reason="stop")
        audit1 = qwen_detector.inspect_turn(turn1_ids, tools=BASH_TOOLS, finish_reason="stop")
        assert not audit0.is_malformed
        assert audit0.empty_param_count > 0
        assert audit1.is_malformed
        assert "duplicate_param_key" in audit1.violations
        assert audit1.think_proto_tag_count > 0

        # 路径 A：在线审计（TurnNode 带 protocol_audit）
        online_store = _local_store()
        s0 = online_store.commit_turn(
            "sid-online",
            _make_turn(
                request_id="r0",
                prompt_delta_ids=(200, 201),
                completion_ids=turn0_ids,
                delta_messages=({"role": "user", "content": "u0"}, {"role": "assistant", "content": "a0"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit0,
            ),
        )
        online_store.commit_turn(
            "sid-online",
            _make_turn(
                parent_seq=s0,
                request_id="r1",
                prompt_delta_ids=(202,),
                completion_ids=turn1_ids,
                delta_messages=({"role": "tool", "content": "out"}, {"role": "assistant", "content": "a1"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit1,
            ),
        )
        online_exported = online_store.export_session("sid-online", ["r0", "r1"], include_tool_turns=True)
        [part_online] = cast(
            list[RolloutState],
            materialize_training_segments(
                RolloutState(message=[], session_id=201, rollout_id=1),
                online_exported,
                score=1.0,
                terminal="Complete",
                pack=1024,
                tool_protocol_family="qwen3_5",
                tool_protocol_reward_gate="hard_zero",
            ),
        )

        # 路径 B：关闭在线审计（protocol_audit=None），仅依赖导出 tool_turns 走离线 Qwen35 复核兜底
        offline_store = _local_store()
        o0 = offline_store.commit_turn(
            "sid-offline",
            _make_turn(
                request_id="r0",
                prompt_delta_ids=(200, 201),
                completion_ids=turn0_ids,
                delta_messages=({"role": "user", "content": "u0"}, {"role": "assistant", "content": "a0"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=None,
            ),
        )
        offline_store.commit_turn(
            "sid-offline",
            _make_turn(
                parent_seq=o0,
                request_id="r1",
                prompt_delta_ids=(202,),
                completion_ids=turn1_ids,
                delta_messages=({"role": "tool", "content": "out"}, {"role": "assistant", "content": "a1"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=None,
            ),
        )
        offline_exported = offline_store.export_session("sid-offline", ["r0", "r1"], include_tool_turns=True)
        assert PROTOCOL_EXPORT_KEYS.isdisjoint(offline_exported[0].keys())
        [part_offline] = cast(
            list[RolloutState],
            materialize_training_segments(
                RolloutState(message=[], session_id=202, rollout_id=2),
                offline_exported,
                score=1.0,
                terminal="Complete",
                pack=1024,
                tool_protocol_family="qwen3_5",
                tool_protocol_reward_gate="hard_zero",
                tokenizer=tok,
            ),
        )

        assert part_offline.proto_token_class == part_online.proto_token_class
        assert part_offline.proto_is_clean_traj is False
        assert part_offline.proto_is_clean_traj == part_online.proto_is_clean_traj
        assert part_offline.reward == {"score": 0.0}
        assert part_offline.reward == part_online.reward
        assert part_offline.extra_fields["tool_protocol"] == part_online.extra_fields["tool_protocol"]
        assert part_offline.extra_fields["tool_protocol"]["empty_param_turns"] == 1
        assert part_offline.extra_fields["tool_protocol"]["think_proto_tag_turns"] == 1

        # GLM 与 Qwen3.5 正交共存：同时启用 GLMToolDetector(mask=True) 与 Qwen35XmlToolDetector(hard_zero)
        coexist_text = (
            "<tool_call>bash</tool_call>"
            "<tool_call><function=bash><parameter=command>echo ok</parameter></function></tool_call>"
        )
        coexist_ids = tuple(tok.encode(coexist_text))
        coexist_store = _local_store()
        coexist_store.commit_turn(
            "sid-coexist",
            _make_turn(
                request_id="r0",
                prompt_delta_ids=(200, 201),
                completion_ids=coexist_ids,
                delta_messages=({"role": "user", "content": "u0"}, {"role": "assistant", "content": "a0"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=None,
            ),
        )
        coexist_exported = coexist_store.export_session("sid-coexist", ["r0"], include_tool_turns=True)
        [part_coexist] = cast(
            list[RolloutState],
            materialize_training_segments(
                RolloutState(message=[], session_id=203, rollout_id=3),
                coexist_exported,
                score=1.0,
                terminal="Complete",
                pack=1024,
                tool_detector=glm_detector,
                mask_glm_tool_errors=True,
                tool_protocol_family="qwen3_5",
                tool_protocol_reward_gate="hard_zero",
                tool_protocol_detector=qwen_detector,
            ),
        )
        # GLM 审计并掩码第一个缺参 <tool_call>bash</tool_call>，Qwen3.5 同时产出协议类别并硬零门控
        assert "glm_tool_audit" in part_coexist.extra_fields
        assert "glm_tool_protocol_stats" in part_coexist.extra_fields
        assert part_coexist.extra_fields["glm_tool_protocol_stats"]["masked_error_tokens"] > 0
        assert "tool_protocol" in part_coexist.extra_fields
        assert set(part_coexist.extra_fields["tool_protocol"].keys()) == TOOL_PROTOCOL_EXTRA_KEYS
        assert part_coexist.proto_token_class is not None
        assert len(part_coexist.proto_token_class) == len(cast(list[int], part_coexist.labels))
        assert part_coexist.reward == {"score": 0.0}
        assert part_coexist.proto_is_clean_traj is False
        part_coexist.validate_training()

        # 评测模式不施加训练侧协议奖励门控，保留原始执行分数
        eval_loop = TrialAgentLoop.__new__(TrialAgentLoop)
        eval_loop.config = cast(Any, SimpleNamespace(mode="eval"))
        eval_state = RolloutState(message=[], session_id=204, rollout_id=4)
        eval_parts = eval_loop._build_rollout_states(
            eval_state,
            TrialResult(1.0, observed_request_ids=["r0"]),
            cast(Any, SimpleNamespace(session_id="204")),
            None,
            _TraceSession(),
        )
        assert isinstance(eval_parts, list) and len(eval_parts) == 1
        assert eval_parts[0].reward == {"score": 1.0}
        assert "tool_protocol" not in eval_parts[0].extra_fields

    def test_rollback_and_multi_segment_session_protocol_metrics_consistency(self):
        # F1 回归：单段回滚下 malformed_turn_rate > 0 不再归零，多段会话违规码与轨迹率按会话唯一去重且不重计共享祖先。
        # 示例:
        #   1) 单段回滚 (r1 畸形被 r2 干净替换, 共 2 审计轮): malformed_traj_rate=1.0, malformed_turn_rate=0.5 (改前为 0.0)
        #   2) 多段会话 s1=[r0->r1 清洁, r0->r2 畸形] + 清洁单段 s2: violations==1.0, malformed_traj_rate=0.5 (改前 2.0 / 2/3)
        tok = _DualProtocolTokenizer()
        detector = Qwen35XmlToolDetector(tok)
        clean_ids = tuple(
            tok.encode("<tool_call><function=bash><parameter=command>ls</parameter></function></tool_call>")
        )
        bad_ids = tuple(tok.encode("<tool_call><function=unknown_tool></function></tool_call>"))
        audit_clean = detector.inspect_turn(clean_ids, tools=BASH_TOOLS, finish_reason="stop")
        audit_bad = detector.inspect_turn(bad_ids, tools=BASH_TOOLS, finish_reason="stop")
        assert not audit_clean.is_malformed
        assert audit_bad.is_malformed
        assert audit_bad.violations == ("unknown_tool_or_missing_required",)

        # 1) 单段回滚场景：r1 畸形叶被 r2 干净叶替换，include_rolled_back=True 时率值自洽。
        rb_store = _local_store()
        rb_s0 = rb_store.commit_turn(
            "sid-rb-rate",
            _make_turn(
                request_id="r0",
                prompt_delta_ids=(200,),
                completion_ids=tuple(tok.encode("plan")),
                delta_messages=({"role": "user", "content": "q"}, {"role": "assistant", "content": "plan"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=None,
            ),
        )
        rb_store.commit_turn(
            "sid-rb-rate",
            _make_turn(
                parent_seq=rb_s0,
                request_id="r1",
                prompt_delta_ids=(201,),
                completion_ids=bad_ids,
                delta_messages=({"role": "user", "content": "go"}, {"role": "assistant", "content": "bad"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit_bad,
            ),
        )
        rb_store.commit_turn(
            "sid-rb-rate",
            _make_turn(
                parent_seq=rb_s0,
                request_id="r2",
                prompt_delta_ids=(201, 202),
                completion_ids=clean_ids,
                delta_messages=(
                    {"role": "user", "content": "go"},
                    {"role": "assistant", "content": "repaired"},
                    {"role": "user", "content": "confirm"},
                    {"role": "assistant", "content": "done"},
                ),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit_clean,
            ),
        )
        rb_exported, rb_stats = rb_store.export_session(
            "sid-rb-rate", ["r0", "r1", "r2"], enable_last_assistant_rollback=True, return_stats=True
        )
        assert len(rb_exported) == 1
        assert rb_stats["session_audited_turns"] == 2
        assert rb_stats["session_malformed_turns"] == 1
        assert rb_stats["session_protocol_violations"] == {"unknown_tool_or_missing_required": 1}
        rb_parts = cast(
            list[RolloutState],
            materialize_training_segments(
                RolloutState(message=[], group_id=1, session_id=301, rollout_id=1),
                rb_exported,
                score=1.0,
                terminal="Complete",
                pack=1024,
                tool_protocol_family="qwen3_5",
                tool_protocol_reward_gate="hard_zero",
                tool_protocol_gate_include_rolled_back=True,
                session_audited_turns=rb_stats["session_audited_turns"],
            ),
        )
        rb_scalars = TrainingController._rollout_tool_protocol_scalars(rb_parts)
        assert rb_scalars["tool_protocol/malformed_traj_rate"] == pytest.approx(1.0)
        assert rb_scalars["tool_protocol/malformed_turn_rate"] == pytest.approx(0.5)
        assert rb_scalars["tool_protocol/violations/unknown_tool_or_missing_required"] == pytest.approx(1.0)

        # 2) 多段会话 s1（共享干净祖先 r0，分支 r1 干净、r2 畸形）+ 清洁单段 s2：按会话去重且不重计共享祖先。
        multi_store = _local_store()
        m_s0 = multi_store.commit_turn(
            "sid-multi-1",
            _make_turn(
                request_id="r0",
                prompt_delta_ids=(200,),
                completion_ids=clean_ids,
                delta_messages=({"role": "user", "content": "q"}, {"role": "assistant", "content": "a0"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit_clean,
            ),
        )
        multi_store.commit_turn(
            "sid-multi-1",
            _make_turn(
                parent_seq=m_s0,
                request_id="r1",
                prompt_delta_ids=(201,),
                completion_ids=clean_ids,
                delta_messages=({"role": "tool", "content": "ok1"}, {"role": "assistant", "content": "a1"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit_clean,
            ),
        )
        multi_store.commit_turn(
            "sid-multi-1",
            _make_turn(
                parent_seq=m_s0,
                request_id="r2",
                prompt_delta_ids=(202,),
                completion_ids=bad_ids,
                delta_messages=({"role": "tool", "content": "ok2"}, {"role": "assistant", "content": "a2"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit_bad,
            ),
        )
        s1_exported, s1_stats = multi_store.export_session(
            "sid-multi-1", ["r0", "r1", "r2"], enable_last_assistant_rollback=False, return_stats=True
        )
        assert len(s1_exported) == 2
        # 首段认领 r0+r1 (2 轮)，次段仅新增认领 r2 (1 轮)，共享祖先 r0 绝不重复计数。
        assert s1_exported[0]["protocol_audited_turns"] == 2
        assert s1_exported[1]["protocol_audited_turns"] == 1
        assert s1_stats["session_audited_turns"] == 3
        assert s1_stats["session_malformed_turns"] == 1

        multi_store.commit_turn(
            "sid-multi-2",
            _make_turn(
                request_id="s2_r0",
                prompt_delta_ids=(200,),
                completion_ids=clean_ids,
                delta_messages=({"role": "user", "content": "q2"}, {"role": "assistant", "content": "ok"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit_clean,
            ),
        )
        s2_exported = multi_store.export_session("sid-multi-2", ["s2_r0"])

        s1_parts = cast(
            list[RolloutState],
            materialize_training_segments(
                RolloutState(message=[], group_id=7, session_id=401, rollout_id=1),
                s1_exported,
                score=1.0,
                terminal="Complete",
                pack=1024,
                tool_protocol_family="qwen3_5",
                tool_protocol_reward_gate="hard_zero",
            ),
        )
        s2_parts = cast(
            list[RolloutState],
            materialize_training_segments(
                RolloutState(message=[], group_id=7, session_id=402, rollout_id=2),
                s2_exported,
                score=1.0,
                terminal="Complete",
                pack=1024,
                tool_protocol_family="qwen3_5",
                tool_protocol_reward_gate="hard_zero",
            ),
        )
        assert len(s1_parts) == 2 and len(s2_parts) == 1
        multi_scalars = TrainingController._rollout_tool_protocol_scalars([*s1_parts, *s2_parts])
        assert multi_scalars["tool_protocol/violations/unknown_tool_or_missing_required"] == pytest.approx(1.0)
        assert multi_scalars["tool_protocol/malformed_traj_rate"] == pytest.approx(0.5)
        assert multi_scalars["tool_protocol/malformed_turn_rate"] == pytest.approx(1.0 / 4.0)

        # 3) 共享畸形祖先 r0 + 两个干净叶 r1/r2 在 include_rolled_back=False 下：
        #    两段轨迹均经过畸形祖先 -> proto_is_clean_traj 均为 False；但会话级轮次/违规仅计 1 次 r0。
        shared_bad_store = _local_store()
        sb_s0 = shared_bad_store.commit_turn(
            "sid-shared-bad",
            _make_turn(
                request_id="b0",
                prompt_delta_ids=(200,),
                completion_ids=bad_ids,
                delta_messages=({"role": "user", "content": "q"}, {"role": "assistant", "content": "bad0"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit_bad,
            ),
        )
        shared_bad_store.commit_turn(
            "sid-shared-bad",
            _make_turn(
                parent_seq=sb_s0,
                request_id="b1",
                prompt_delta_ids=(201,),
                completion_ids=clean_ids,
                delta_messages=({"role": "tool", "content": "t1"}, {"role": "assistant", "content": "ok1"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit_clean,
            ),
        )
        shared_bad_store.commit_turn(
            "sid-shared-bad",
            _make_turn(
                parent_seq=sb_s0,
                request_id="b2",
                prompt_delta_ids=(202,),
                completion_ids=clean_ids,
                delta_messages=({"role": "tool", "content": "t2"}, {"role": "assistant", "content": "ok2"}),
                tools=BASH_TOOLS,
                finish_reason="stop",
                protocol_audit=audit_clean,
            ),
        )
        sb_exported = shared_bad_store.export_session(
            "sid-shared-bad", ["b0", "b1", "b2"], enable_last_assistant_rollback=False
        )
        # 脱离 TrialAgentLoop 独立调用 plan_session_protocol_segments 验证 D1 单向模块独立可测性。
        sb_plans = plan_session_protocol_segments(
            sb_exported,
            score=1.0,
            tool_protocol_family="qwen3_5",
            tool_protocol_reward_gate="hard_zero",
            tool_protocol_gate_include_rolled_back=False,
        )
        assert len(sb_plans) == 2
        assert all(plan.proto_is_clean_traj is False for plan in sb_plans)
        assert all(plan.gated_reward == 0.0 for plan in sb_plans)
        assert sb_plans[0].tool_protocol_payload is not None
        assert sb_plans[0].tool_protocol_payload["audited_turns"] == 3
        assert sb_plans[0].tool_protocol_payload["malformed_turns"] == 1
        assert sb_plans[0].tool_protocol_payload["violations"] == {"unknown_tool_or_missing_required": 1}
