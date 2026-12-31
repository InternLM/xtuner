"""GLM 工具调用协议、公共层屏蔽与蒸馏审计回归。

TestToolEvidence
    test_prefix_and_observation
    test_shared_turns
    test_training_trace_tool_turns
    test_unleased_response_tool_turn
    test_mask_truncated_turns_interaction
    test_partial_arguments
    test_thinking_defaults_and_uncertainty
    test_mixed_text_and_calls
    test_incomplete_name
    test_missing_name
    test_uncertain_schema
    test_local_error_spans
    test_duplicate_and_edit
    test_duplicate_conflicting_required_argument
    test_uncertain_duplicate_argument
TestCommonLayerToolMasking
    test_mask_requires_detector
    test_reject_zero_start
    test_error_outside_response_suffix
    test_audit_only_and_controller_stats
    test_existing_label_holes
    test_mask_conflicting_required_argument
    test_materialize_mask_alignment_staleness_and_controller_metrics
    test_all_masked_segment_recovery_and_retention
TestLegacyLoopToolMasking
    test_protocol_modes
    test_teacher_scoring_boundary
    test_failed_and_masked_attempts
    test_min_valid_attempts_after_masking
    test_timeout_finished_turn
    test_mask_truncated_turns_default_and_enabled
    test_mask_truncated_turns_filters_zero_supervised_and_skips_teacher
    test_sandbox_branch_handoff_and_timeout_mask_truncated_turns
TestGRPOToolMasking
    test_grpo_token_and_sample_mean_mask
    test_sample_mean_across_masked_segments
TestDistillationToolProtocol
    test_opd_common_mask_unified_denominator_and_audit
    test_opd_audit_only_preserves_loss_and_grad
    test_opd_config_validation
    test_rollout_teacher_targets_alignment_with_masked_first_response_token
"""

import asyncio
import importlib.util
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
from mini_agent import Failure

from xtuner.v1.data_proto.rl_data import RolloutState, Status, TeacherTargets
from xtuner.v1.model.qwen3 import Qwen3Dense4BConfig
from xtuner.v1.rl.agent_loop.agent_loop import apply_glm_tool_protocol
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import (
    TrialAgentLoop,
    TrialAgentLoopConfig,
    _Recovery,
    materialize_training_segments,
)
from xtuner.v1.rl.distillation import (
    DistillationConfig,
    DistillationTrainerAdapter,
    RolloutTeacherClient,
    RolloutTeacherConfig,
    RolloutTeacherScorerConfig,
    TeacherTargetConfig,
    TrainTeacherConfig,
)
from xtuner.v1.rl.loss import DistillationLossConfig, DistillationLossContext, GRPOLossConfig, GRPOLossContext
from xtuner.v1.rl.rollout.protocol_adapter import FMT_OPENAI
from xtuner.v1.rl.rollout.session_forest import TurnNode
from xtuner.v1.rl.rollout.session_server import SessionServer
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore
from xtuner.v1.rl.tool_protocol import GLMToolDetector, ToolTurn
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import PackPlan, RankPlan
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch


def _pack(batch, indices):
    return batch.pack(
        indices,
        PackSpec(need_visual=False, need_routed_experts=False, loss_keys=None, device="cpu"),
    )


OPEN, CLOSE, KEY, END_KEY, VALUE, END_VALUE, THINK, END_THINK = range(8)
AGENT, PROMPT, TEXT, WRITE, CONTENT, FREE = range(8, 14)
EDIT, OLD, NEW = range(14, 17)
SHELL, COMMAND, LS, PWD, API, BODY, A, B = range(17, 25)
SHELL_TOOLS = [{"name": "shell", "parameters": {"required": ["command"]}}]
TOOLS = [
    {"function": {"name": "Agent", "parameters": {"required": ["prompt"]}}},
    {"function": {"name": "Write", "parameters": {"required": ["content"]}}},
    {"name": "Free", "input_schema": {"required": ["flag"], "properties": {"flag": {"default": True}}}},
]


def _turn(
    *,
    parent_seq=None,
    prompt_ids=(),
    completion_ids=(),
    logprobs=None,
    messages=(),
    request_id=None,
    model_step=0,
    tools=None,
    finish_reason="stop",
):
    completion_logprobs = (0.0,) * len(completion_ids) if logprobs is None else tuple(logprobs)
    return TurnNode.build_unsequenced(
        request_id=request_id,
        parent_seq=parent_seq,
        model_step=model_step,
        prompt_delta_ids=tuple(prompt_ids),
        completion_ids=tuple(completion_ids),
        completion_logprobs=completion_logprobs,
        expert_ref=None,
        expert_layout=None,
        routed_experts_shared=True,
        delta_messages=tuple(messages),
        tools=tools,
        template_args={},
        media_keys=(),
        media_data=(),
        finish_reason=finish_reason,
        tool_call_count=0,
        shared_stop_text="",
        committed_at=0.0,
    )


class Tokenizer:
    unk_token_id = 999
    vocab = [
        "<tool_call>",
        "</tool_call>",
        "<arg_key>",
        "</arg_key>",
        "<arg_value>",
        "</arg_value>",
        "<think>",
        "</think>",
        "Agent",
        "prompt",
        "x",
        "Write",
        "content",
        "Free",
        "Edit",
        "old_string",
        "new_string",
        "shell",
        "command",
        "ls",
        "pwd",
        "api_fetch",
        "body",
        "A",
        "B",
    ]

    def apply_chat_template(self, messages, **kwargs):
        return "P" if kwargs.get("add_generation_prompt") else "P" + messages[-1]["content"]

    def encode(self, text, **kwargs):
        return [TEXT, TEXT]

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab.index(token) for token in tokens]

    def decode(self, ids, **kwargs):
        return "".join(self.vocab[token] for token in ids)


def inspect(tokens, truncated=False, tools=TOOLS):
    turn = ToolTurn.from_tools(1, len(tokens) + 1, "request", tools, truncated)
    return GLMToolDetector(Tokenizer()).inspect([TEXT, *tokens], [turn])


def make_trace(response_tokens, *, prompt_tokens=None, tools=TOOLS, truncated=False, request_id="request"):
    prompt = [TEXT] if prompt_tokens is None else list(prompt_tokens)
    ids = [*prompt, *response_tokens]
    return dict(
        input_ids=ids,
        labels=[-100] * len(prompt) + list(response_tokens),
        logprobs=[0.0] * len(ids),
        prompt_ids=prompt,
        response_ids=list(response_tokens),
        response_model_steps=[0] * len(response_tokens),
        request_ids=[request_id],
        routed_experts=None,
        finish_reason="length" if truncated else "stop",
        tool_turns=[ToolTurn.from_tools(len(prompt), len(ids), request_id, tools, truncated)],
    )


def trainer_log_info(parts):
    controller = TrainingController(workers=[])
    pack_plan = PackPlan(ranks=(), metrics={})
    prepared = {
        "rollout_items": parts,
        "reward_groups": [],
        "batch_attr": {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": [],
            "has_routed_experts": False,
        },
        "cluster_rewards": [1.0],
        "distillation_reward_observations": [],
    }
    return controller._build_trainer_log_info(prepared, pack_plan, [], [1.0])


def dist_loss_config(mode="off", chunk=False):
    return DistillationLossConfig(
        policy_loss_cfg={"loss_type": "vanilla"},
        loss_mode="reverse",
        use_policy_gradient=False,
        skip_unused_old_logprobs=True,
        top_k=2,
        tool_protocol_mode=mode,
        mode="chunk" if chunk else "eager",
        chunk_size=2 if chunk else None,
    )


def run_distillation_loss(mode, chunk=False):
    config = dist_loss_config(mode, chunk)
    context = config.build(
        data={
            "shifted_labels": torch.tensor([[CLOSE, KEY, KEY, -100, CLOSE, KEY]]),
            "advantages": torch.zeros(1, 6),
            "tool_protocol": torch.tensor([[[1, CLOSE], [0, CLOSE], [0, -1], [1, CLOSE], [1, CLOSE], [0, CLOSE]]]),
            "teacher_logprobs": torch.tensor(
                [[[0.1, 0.7], [0.1, 0.7], [0.1, 0.7], [0.7, 0.1], [0.7, 0.1], [0.4, 0.4]]]
            ).log(),
            "target_token_ids": torch.tensor(
                [[[CLOSE, KEY], [KEY, CLOSE], [KEY, CLOSE], [CLOSE, KEY], [CLOSE, KEY], [CLOSE, KEY]]]
            ),
        },
        device="cpu",
    )
    assert context is not None
    DistillationLossContext.build_batches([context])
    hidden = torch.zeros((1, 6, 4), requires_grad=True)
    loss, (_, info) = context.forward(hidden, torch.eye(4, requires_grad=True))
    loss.backward()
    return loss.detach(), hidden.grad[0], config.finalize_metrics(info.get(), "cpu")


class TestToolEvidence:
    """区分采样前已知的禁止动作与采样后观察到的错误。"""

    def test_prefix_and_observation(self):
        # 同一前缀的正确与错误续写有相同的禁止闭合位置。
        bad = inspect([OPEN, AGENT, CLOSE])
        good = inspect([OPEN, AGENT, KEY, PROMPT, END_KEY, VALUE, TEXT, END_VALUE, CLOSE])
        assert bad.errors == [(1, 4, "missing_required", "request")]
        assert not good.errors
        assert bad.forbidden == [(3, 4)]
        assert good.forbidden == [(3, 9)]

    def test_shared_turns(self):
        # 同一真实前缀被两个叶子复用时，只处理有监督权的那一份。
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        ids = (OPEN, AGENT, CLOSE)
        root = store.commit_turn(
            "sid", _turn(prompt_ids=(TEXT,), completion_ids=ids, request_id="r0", model_step=0, tools=TOOLS)
        )
        for request in ("r1", "r2"):
            store.commit_turn(
                "sid",
                _turn(parent_seq=root, completion_ids=ids, request_id=request, model_step=0, tools=TOOLS),
            )
        assert all("tool_turns" not in trace for trace in store.export_session("sid"))
        traces = store.export_session("sid", include_tool_turns=True)
        detector = GLMToolDetector(Tokenizer())
        errors = [
            error for trace in traces for error in detector.inspect(trace["input_ids"], trace["tool_turns"]).errors
        ]
        assert sorted(errors) == [
            (1, 4, "missing_required", "r0"),
            (4, 7, "missing_required", "r1"),
            (4, 7, "missing_required", "r2"),
        ]

    def test_training_trace_tool_turns(self):
        # P 和 O 只占坐标，B 没有工具。默认不掩码时，普通与校验请求来源导出均保留 C 的监督位与 ToolTurn；
        # 开启 mask_truncated_turns=True 后 C 置 -100 且跳过其 ToolTurn。TurnNode 标签直接取自 completion_ids，长度恒一致。
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        assert "tool_turns" not in store.export_partial_training_trace("sid")
        assert store.export_partial_training_trace("sid", include_tool_turns=True)["tool_turns"] == []
        messages = [
            {"role": "user", "content": "task"},
            {"role": "assistant", "content": "a"},
            {"role": "user", "content": "next-1"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "next-2"},
            {"role": "assistant", "content": "c"},
        ]
        root = store.commit_turn(
            "sid",
            _turn(
                prompt_ids=(TEXT, TEXT),
                completion_ids=(OPEN, AGENT, CLOSE),
                messages=(messages[0], messages[1]),
                request_id="a",
                model_step=0,
                tools=TOOLS,
                finish_reason="stop",
            ),
        )
        child_b = store.commit_turn(
            "sid",
            _turn(
                parent_seq=root,
                prompt_ids=(TEXT,),
                completion_ids=(TEXT,),
                messages=(messages[2], messages[3]),
                request_id="b",
                model_step=0,
                tools=[],
                finish_reason="stop",
            ),
        )
        store.commit_turn(
            "sid",
            _turn(
                parent_seq=child_b,
                prompt_ids=(),
                completion_ids=(OPEN, SHELL),
                messages=(messages[4], messages[5]),
                request_id="c",
                model_step=0,
                tools=SHELL_TOOLS,
                finish_reason="length",
            ),
        )
        turns = [
            ToolTurn.from_tools(2, 5, "a", TOOLS, False),
            ToolTurn.from_tools(7, 9, "c", SHELL_TOOLS, True),
        ]
        plain = store.export_training_trace("sid", messages, tools=SHELL_TOOLS, expected_request_ids=["a", "b", "c"])
        assert "tool_turns" not in plain
        assert plain["labels"][-2:] == [OPEN, SHELL]
        assert store.export_training_trace(
            "sid", messages, tools=SHELL_TOOLS, expected_request_ids=["a", "b", "c"], include_tool_turns=True
        ) == {**plain, "tool_turns": turns}
        masked = store.export_training_trace(
            "sid",
            messages,
            tools=SHELL_TOOLS,
            expected_request_ids=["a", "b", "c"],
            include_tool_turns=True,
            mask_truncated_turns=True,
        )
        assert masked["labels"] == [*plain["labels"][:-2], -100, -100]
        assert masked["tool_turns"] == [turns[0]]
        partial = store.export_partial_training_trace("sid")
        assert "tool_turns" not in partial
        assert store.export_partial_training_trace("sid", include_tool_turns=True) == {**partial, "tool_turns": turns}
        masked_partial = store.export_partial_training_trace("sid", include_tool_turns=True, mask_truncated_turns=True)
        assert masked_partial["labels"] == [*partial["labels"][:-2], -100, -100]
        assert masked_partial["tool_turns"] == [turns[0]]

    @pytest.mark.parametrize("response", [[OPEN, SHELL, CLOSE, TEXT], []])
    def test_unleased_response_tool_turn(self, response):
        # 同步请求保留工具声明和终态，空轮不产生审计区间，非空轮按真实回复坐标屏蔽缺参调用。
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        server = SessionServer.__new__(SessionServer)
        server.tokenizer = Tokenizer()
        server.stop_word = None
        server.enable_return_routed_experts = False
        server.store = SimpleNamespace(
            prepare_turn=SimpleNamespace(remote=AsyncMock(side_effect=store.prepare_turn)),
            commit_turn=SimpleNamespace(remote=AsyncMock(side_effect=store.commit_turn)),
        )
        request = {"session_id": "sid", "messages": [{"role": "user", "content": "P"}], "tools": SHELL_TOOLS}
        content = server.tokenizer.decode(response)
        choice = {
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
            "output_ids": response,
            "output_token_logprobs": [[-0.1, token] for token in response],
        }
        asyncio.run(server.on_response({"choices": [choice]}, FMT_OPENAI, request, lease=None))
        node = store.forests["sid"].nodes[0]
        assert node.tools == SHELL_TOOLS and node.finish_reason == "stop"
        assert node.request_id is None and node.model_step is None
        assert node.delta_messages[-1]["role"] == "assistant"
        trace = store.export_training_trace(
            "sid",
            [{"role": "user", "content": "P"}, {"role": "assistant", "content": content}],
            tools=SHELL_TOOLS,
            include_tool_turns=True,
        )
        if not response:
            assert trace["tool_turns"] == []
            return
        assert trace["tool_turns"] == [ToolTurn.from_tools(2, 6, "", SHELL_TOOLS, False)]
        part = RolloutState(message=[], prompt_ids=trace["prompt_ids"], response_ids=trace["response_ids"])
        part.set_training_fields(input_ids=trace["input_ids"], labels=trace["labels"], logprobs=trace["logprobs"])
        apply_glm_tool_protocol(
            part, tool_turns=trace["tool_turns"], tool_detector=GLMToolDetector(server.tokenizer), mask_errors=True
        )
        assert part.extra_fields["glm_tool_audit"]["errors"] == [(2, 5, "missing_required", "")]
        assert part.extra_fields["glm_tool_protocol_stats"]["audited_tokens"] == 4
        assert part.extra_fields["glm_tool_protocol_stats"]["masked_error_tokens"] == 3
        assert part.labels == [-100] * 5 + [TEXT]

    def test_mask_truncated_turns_interaction(self):
        # 默认 mask_truncated_turns=True 屏蔽 length 轮且不导出其 ToolTurn；显式 False 时保留监督并导出 truncated=True 的 ToolTurn。
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        stop_ids = [OPEN, AGENT, CLOSE]
        trunc_ids = [OPEN, WRITE, KEY, CONTENT, END_KEY, VALUE, TEXT]
        root = store.commit_turn(
            "sid",
            _turn(
                prompt_ids=(TEXT,),
                completion_ids=tuple(stop_ids),
                request_id="r0",
                model_step=0,
                tools=TOOLS,
                messages=(
                    {"role": "user", "content": "task"},
                    {"role": "assistant", "content": "a"},
                ),
                finish_reason="stop",
            ),
        )
        store.commit_turn(
            "sid",
            _turn(
                parent_seq=root,
                prompt_ids=(TEXT,),
                completion_ids=tuple(trunc_ids),
                request_id="r1",
                model_step=1,
                tools=TOOLS,
                messages=(
                    {"role": "user", "content": "next"},
                    {"role": "assistant", "content": "b"},
                ),
                finish_reason="length",
            ),
        )
        detector = GLMToolDetector(Tokenizer())

        masked_traces, masked_stats = store.export_session(
            "sid", ["r0", "r1"], mask_truncated_turns=True, include_tool_turns=True, return_stats=True
        )
        assert len(masked_traces) == 1
        assert masked_traces[0]["labels"] == [-100, *stop_ids, -100, *([-100] * len(trunc_ids))]
        assert [(t.request_id, t.start, t.end, t.truncated) for t in masked_traces[0]["tool_turns"]] == [
            ("r0", 1, 4, False),
        ]
        assert masked_stats["truncated_masked_tokens"] == len(trunc_ids)
        assert detector.inspect(masked_traces[0]["input_ids"], masked_traces[0]["tool_turns"]).errors == [
            (1, 4, "missing_required", "r0"),
        ]

        unmasked_traces, unmasked_stats = store.export_session(
            "sid", ["r0", "r1"], mask_truncated_turns=False, include_tool_turns=True, return_stats=True
        )
        assert unmasked_traces[0]["labels"] == [-100, *stop_ids, -100, *trunc_ids]
        assert [(t.request_id, t.start, t.end, t.truncated) for t in unmasked_traces[0]["tool_turns"]] == [
            ("r0", 1, 4, False),
            ("r1", 5, 12, True),
        ]
        assert unmasked_stats["truncated_masked_tokens"] == 0
        assert detector.inspect(unmasked_traces[0]["input_ids"], unmasked_traces[0]["tool_turns"]).errors == [
            (1, 4, "missing_required", "r0"),
            (11, 12, "truncated_argument", "r1"),
        ]

    def test_partial_arguments(self):
        # 已填写一项参数时，剩下的必填项仍禁止提前闭合。
        tools = [{"name": "Agent", "input_schema": {"required": ["prompt", "content"]}}]
        audit = inspect([OPEN, AGENT, KEY, PROMPT, END_KEY, VALUE, TEXT, END_VALUE, CLOSE], tools=tools)
        assert audit.errors == [(1, 10, "missing_required", "request")]
        assert audit.forbidden == [(3, 10)]

    def test_thinking_defaults_and_uncertainty(self):
        # 跳过思考示例、带默认值的参数和无法确认的工具定义。
        assert not inspect([THINK, OPEN, AGENT, CLOSE, END_THINK]).forbidden
        assert not inspect([OPEN, AGENT, CLOSE], tools=TOOLS + [TOOLS[0]]).forbidden
        assert not inspect([OPEN, FREE, CLOSE]).errors
        assert not inspect([OPEN, AGENT, CLOSE], tools=[]).forbidden
        assert not inspect([OPEN, AGENT, CLOSE], tools=TOOLS + [TOOLS[0]]).errors
        assert not inspect([OPEN, AGENT], truncated=True).errors

    def test_mixed_text_and_calls(self):
        # 跳过思考内的示例，正文和调用间的文本不打断后续检测。
        call = [OPEN, AGENT, CLOSE]
        single = inspect([TEXT, *call])
        assert single.errors == [(2, 5, "missing_required", "request")]
        assert single.forbidden == [(4, 5)]
        mixed = inspect([THINK, *call, END_THINK, TEXT, *call, *call, TEXT, *call])
        assert mixed.errors == [(start, start + 3, "missing_required", "request") for start in (7, 10, 14)]
        assert mixed.forbidden == [(9, 10), (12, 13), (16, 17)]

    def test_incomplete_name(self):
        # 轮末按完整名称判断学生错误，教师闭合判断仍只看当前位置之前的前缀。
        assert inspect([OPEN, AGENT]).errors == [(1, 3, "malformed_tool_call", "request")]
        unknown = inspect([OPEN, AGENT, TEXT])
        assert not unknown.errors
        assert unknown.forbidden == [(3, 4)]
        assert not inspect([OPEN, *([TEXT] * 65), CLOSE]).errors

    def test_missing_name(self):
        # 空工具名带参数仍属结构错误，遇到下一块时恢复扫描。
        pair = [KEY, CONTENT, END_KEY, VALUE, TEXT, END_VALUE]
        audit = inspect([OPEN, *pair, CLOSE, OPEN, OPEN, AGENT, CLOSE])
        assert audit.errors == [
            (1, 9, "malformed_tool_call", "request"),
            (9, 10, "malformed_tool_call", "request"),
            (10, 13, "missing_required", "request"),
        ]
        assert audit.forbidden == [(12, 13)]
        assert inspect([OPEN, *pair]).errors == [(1, 8, "malformed_tool_call", "request")]
        assert not inspect([OPEN, *pair], truncated=True).errors

    @pytest.mark.parametrize("tools", [[TOOLS[1], TOOLS[1]], [{"name": "Write", "input_schema": {"oneOf": [{}, {}]}}]])
    def test_uncertain_schema(self, tools):
        # 声明不唯一或约束有条件时跳过必填与禁止闭合判断，保留独立的结构和字段检查。
        pair = [KEY, CONTENT, END_KEY, VALUE, TEXT, END_VALUE]
        audit = inspect(
            [OPEN, WRITE, *pair, *pair, CLOSE, OPEN, WRITE, CLOSE, OPEN, WRITE, END_KEY, CLOSE], tools=tools
        )
        assert audit.errors == [
            (9, 15, "duplicate_identical_value", "request"),
            (19, 23, "malformed_tool_call", "request"),
        ]
        assert not audit.forbidden
        assert not inspect([OPEN, AGENT, *pair, *pair, CLOSE], tools=tools).errors
        truncated = inspect([OPEN, WRITE, *pair[:-1]], truncated=True, tools=tools)
        assert truncated.errors == [(7, 8, "truncated_argument", "request")]

    def test_local_error_spans(self):
        # 相同重复只标记后续参数，截断只标记未闭合值，保留后续调用。
        pair = [KEY, CONTENT, END_KEY, VALUE, TEXT, END_VALUE]
        audit = inspect([OPEN, WRITE, *pair, *pair, CLOSE, OPEN, FREE, CLOSE])
        assert audit.errors == [(9, 15, "duplicate_identical_value", "request")]
        truncated = inspect([OPEN, WRITE, *pair[:-1]], truncated=True)
        assert truncated.errors == [(7, 8, "truncated_argument", "request")]
        malformed = inspect([OPEN, WRITE, END_KEY, CLOSE, OPEN, FREE, CLOSE])
        assert malformed.errors == [(1, 5, "malformed_tool_call", "request")]

    def test_duplicate_and_edit(self):
        # 必填键冲突优先于尾空覆盖，声明有歧义时保留尾空与无变化编辑检查。
        first = [KEY, CONTENT, END_KEY, VALUE, A, END_VALUE]
        second = [KEY, CONTENT, END_KEY, VALUE, END_VALUE]
        tokens = [OPEN, WRITE, *first, *second, CLOSE]
        assert inspect(tokens).errors == [
            (3, 9, "duplicate_conflicting_value", "request"),
            (9, 14, "duplicate_conflicting_value", "request"),
        ]
        assert inspect(tokens, tools=[TOOLS[1]] * 2).errors == [(9, 14, "duplicate_empty_value", "request")]
        tools = [{"name": "Edit", "input_schema": {"required": ["old_string", "new_string"]}}]
        old = [KEY, OLD, END_KEY, VALUE, TEXT, END_VALUE]
        new = [KEY, NEW, END_KEY, VALUE, TEXT, END_VALUE]
        assert inspect([OPEN, EDIT, *old, *new, CLOSE], tools=tools).errors == [(1, 16, "noop_edit", "request")]
        new[4] = CONTENT
        assert not inspect([OPEN, EDIT, *old, *new, CLOSE], tools=tools).errors
        new[4] = TEXT
        conditional = [{"name": "Edit", "input_schema": {"$ref": "#/$defs/Edit"}}]
        audit = inspect([OPEN, EDIT, *old, *new, CLOSE], tools=conditional)
        assert audit.errors == [(1, 16, "noop_edit", "request")]
        assert not audit.forbidden

    def test_duplicate_conflicting_required_argument(self):
        # 单次调用内必填键有异值就标记全部参数对，缺其他必填键时优先标记整块。
        tools = [{"name": "shell", "parameters": {"required": ["command"]}}]
        empty = [KEY, COMMAND, END_KEY, VALUE, END_VALUE]
        ls = [KEY, COMMAND, END_KEY, VALUE, LS, END_VALUE]
        pwd = [KEY, COMMAND, END_KEY, VALUE, PWD, END_VALUE]
        for first, second in ((empty, ls), (ls, empty), (ls, pwd)):
            tokens = [OPEN, SHELL, *first, *second, CLOSE]
            assert inspect(tokens, tools=tools).errors == [
                (3, 3 + len(first), "duplicate_conflicting_value", "request"),
                (3 + len(first), len(tokens), "duplicate_conflicting_value", "request"),
            ]
            assert not inspect([OPEN, SHELL, *first, CLOSE, OPEN, SHELL, *second, CLOSE], tools=tools).errors

        body_a = [KEY, BODY, END_KEY, VALUE, A, END_VALUE]
        body_b = [KEY, BODY, END_KEY, VALUE, B, END_VALUE]
        tokens = [OPEN, API, *body_a, *body_b, *body_a, CLOSE]
        tools = [{"name": "api_fetch", "input_schema": {"required": ["body"]}}]
        assert inspect(tokens, tools=tools).errors == [
            (3, 9, "duplicate_conflicting_value", "request"),
            (9, 15, "duplicate_conflicting_value", "request"),
            (15, 21, "duplicate_conflicting_value", "request"),
        ]
        tools[0]["input_schema"]["required"].append("url")
        assert inspect(tokens, tools=tools).errors == [(1, 22, "missing_required", "request")]

    def test_uncertain_duplicate_argument(self):
        # 可选、带默认值或声明有歧义时，异值不扩大屏蔽，同值仍只标记后续对。
        first = [KEY, COMMAND, END_KEY, VALUE, LS, END_VALUE]
        second = [KEY, COMMAND, END_KEY, VALUE, PWD, END_VALUE]
        required = {"required": ["command"]}
        for tools in (
            [{"name": "shell", "parameters": {}}],
            [{"name": "shell", "parameters": {**required, "properties": {"command": {"default": ""}}}}],
            [{"name": "shell", "parameters": {**required, "oneOf": []}}],
            [{"name": "shell", "parameters": required}] * 2,
        ):
            assert not inspect([OPEN, SHELL, *first, *second, *first, CLOSE], tools=tools).errors
            assert inspect([OPEN, SHELL, *first, *first, CLOSE], tools=tools).errors == [
                (9, 15, "duplicate_identical_value", "request")
            ]


class TestCommonLayerToolMasking:
    """验证 RL 公共层屏蔽坐标对齐、二次 staleness 掩码叠加、指标汇总与全坏片段边界。"""

    def test_mask_requires_detector(self):
        # 即使没有分段，缺少检测器也应先报配置错误，不能退化为普通轨迹失败。
        with pytest.raises(ValueError, match="mask_glm_tool_errors=True requires tool_detector"):
            materialize_training_segments(
                RolloutState(message=[], session_id=1),
                [],
                score=1.0,
                terminal="Complete",
                pack=16,
                tool_detector=None,
                mask_glm_tool_errors=True,
            )

    def test_reject_zero_start(self):
        # 空 prompt 使工具轮从 0 开始，首个目标没有对应的预测行，审计时也必须拒绝。
        with pytest.raises(ValueError, match="Invalid GLM tool turn span"):
            materialize_training_segments(
                RolloutState(message=[], session_id=1),
                [make_trace([OPEN, AGENT, CLOSE], prompt_tokens=[])],
                score=1.0,
                terminal="Complete",
                pack=16,
                tool_detector=GLMToolDetector(Tokenizer()),
            )

    def test_error_outside_response_suffix(self):
        # 缩短回复后缀使调用起点落在后缀外，不能静默漏掉该监督位。
        trace = make_trace([OPEN, AGENT, CLOSE])
        trace["response_ids"] = [AGENT, CLOSE]
        trace["response_model_steps"] = [0, 0]
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1), [trace], score=1.0, terminal="Complete", pack=16
        )
        assert isinstance(parts, list)
        part = parts[0]
        with pytest.raises(ValueError, match="GLM tool error position 1 falls outside response suffix"):
            apply_glm_tool_protocol(
                part, tool_turns=trace["tool_turns"], tool_detector=GLMToolDetector(Tokenizer()), mask_errors=True
            )
        assert part.labels == [-100, OPEN, AGENT, CLOSE]
        assert "glm_tool_audit" not in part.extra_fields
        assert "glm_tool_protocol_stats" not in part.extra_fields

    def test_audit_only_and_controller_stats(self):
        # 文本 + 缺参 Agent + 合法 Free 共 7 个监督位。
        # 仅审计时记录 Agent 的 3 个错误位，控制器报告实际屏蔽数和比例均为 0。
        response = [TEXT, OPEN, AGENT, CLOSE, OPEN, FREE, CLOSE]
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1),
            [make_trace(response, prompt_tokens=[TEXT, TEXT])],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=False,
        )
        assert isinstance(parts, list)
        part = parts[0]
        assert part.labels == [-100, -100, *response]
        assert part.train_meta.supervised_tokens == 7
        assert part.extra_fields["glm_tool_protocol_stats"] == {
            "audited_tokens": 7,
            "student_error_tokens": 3,
            "masked_error_tokens": 0,
            "error_tokens_by_reason": {"missing_required": 3},
        }
        log_info = trainer_log_info(parts)
        assert log_info["tool_protocol/student_error_tokens"] == 3.0
        assert log_info["tool_protocol/masked_error_tokens"] == 0.0
        assert log_info["tool_protocol/masked_error_ratio"] == 0.0

        part.extra_fields["glm_tool_protocol_stats"] = []
        with pytest.raises(TypeError, match="Expected dict for glm_tool_protocol_stats, got list"):
            trainer_log_info(parts)
        part.extra_fields["glm_tool_protocol_stats"] = {}
        with pytest.raises(KeyError, match="audited_tokens"):
            trainer_log_info(parts)

    def test_existing_label_holes(self):
        # Agent 和 Free 的名称已是 -100。6 个回复位只审计 4 个，
        # 其中缺参 Agent 的两个控制符需要新屏蔽，Free 的两个控制符保留。
        trace = make_trace([OPEN, AGENT, CLOSE, OPEN, FREE, CLOSE])
        trace["labels"][2] = trace["labels"][5] = -100
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1),
            [trace],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=True,
        )
        assert isinstance(parts, list)
        assert parts[0].labels == [-100, -100, -100, -100, OPEN, -100, CLOSE]
        assert parts[0].extra_fields["glm_tool_protocol_stats"] == {
            "audited_tokens": 4,
            "student_error_tokens": 2,
            "masked_error_tokens": 2,
            "error_tokens_by_reason": {"missing_required": 2},
        }

    def test_mask_conflicting_required_argument(self):
        # shell(command="", command="ls") 的两个参数对分别占 5 和 6 个 token。
        # 必填键异值冲突时屏蔽全部 11 个位置，仅保留调用边界和工具名。
        tools = [{"name": "shell", "parameters": {"required": ["command"]}}]
        empty = [KEY, COMMAND, END_KEY, VALUE, END_VALUE]
        ls = [KEY, COMMAND, END_KEY, VALUE, LS, END_VALUE]
        response = [OPEN, SHELL, *empty, *ls, CLOSE]
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1),
            [make_trace(response, prompt_tokens=[TEXT], tools=tools)],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=True,
        )
        assert isinstance(parts, list)
        part = parts[0]
        assert part.labels == [-100, OPEN, SHELL, *([-100] * 11), CLOSE]
        assert part.train_meta.supervised_tokens == 3
        assert part.extra_fields["glm_tool_protocol_stats"]["error_tokens_by_reason"] == {
            "duplicate_conflicting_value": 11
        }

    def test_materialize_mask_alignment_staleness_and_controller_metrics(self):
        # 先屏蔽缺参 Agent 的 3 个位置，再按过期策略去掉 Free 的起始符。
        # 剩余监督量从 7 降至 4 再到 3，工具统计保留首次屏蔽的快照。
        response = [TEXT, OPEN, AGENT, CLOSE, OPEN, FREE, CLOSE]
        trace = make_trace(response, prompt_tokens=[TEXT, TEXT])
        source = RolloutState(message=[], session_id=1)
        segments = materialize_training_segments(
            source,
            [trace],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=True,
        )
        assert isinstance(segments, list) and len(segments) == 1
        part = segments[0]
        assert part.train_meta is not None
        assert part.train_meta.prompt_length == 2
        assert part.train_meta.supervised_tokens == 4
        assert part.labels == [-100, -100, TEXT, -100, -100, -100, OPEN, FREE, CLOSE]
        assert part.extra_fields["glm_tool_protocol_stats"] == {
            "audited_tokens": 7,
            "student_error_tokens": 3,
            "masked_error_tokens": 3,
            "error_tokens_by_reason": {"missing_required": 3},
        }
        part.validate_training()

        # 经 TrainBatch.pack 验证 shifted_labels 坐标对齐：[3, 6) 映射为 shifted [2, 5)。
        model = Qwen3Dense4BConfig()
        batch = TrainBatch(
            [part],
            RankPlan((0,), ()),
            {"use_3d_position_ids": False, "has_routed_experts": False, "pack_loss_keys": []},
            DistillationTrainerAdapter(None),
            pack_max_length=10,
            model_cfg=model,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([1.0])
        materialized = _pack(batch, (0,)).loss_fields
        assert materialized["shifted_labels"].tolist() == [
            [-100, TEXT, -100, -100, -100, OPEN, FREE, CLOSE, -100, -100]
        ]

        # 叠加二次 apply_response_mask（模拟 token_stale_threshold）保留原有工具错误空洞且不改变 prompt_length。
        stale_keep = [True, True, True, True, False, True, True]
        part.apply_response_mask(stale_keep)
        assert part.labels == [-100, -100, TEXT, -100, -100, -100, -100, FREE, CLOSE]
        assert part.train_meta.prompt_length == 2
        assert part.train_meta.supervised_tokens == 3
        part.validate_training()

        # 控制器仅在存在统计时输出 tool_protocol/*，未开启时不输出新 key。
        log_info = trainer_log_info([part])
        assert log_info["tool_protocol/audited_tokens"] == 7.0
        assert log_info["tool_protocol/student_error_tokens"] == 3.0
        assert log_info["tool_protocol/student_error_ratio"] == pytest.approx(3.0 / 7.0)
        assert log_info["tool_protocol/masked_error_tokens"] == 3.0
        assert log_info["tool_protocol/masked_error_ratio"] == pytest.approx(3.0 / 7.0)
        assert log_info["tool_protocol/error_tokens/missing_required"] == 3.0

        plain = materialize_training_segments(
            RolloutState(message=[], session_id=2), [trace], score=1.0, terminal="Complete", pack=16
        )
        assert isinstance(plain, list)
        assert "glm_tool_protocol_stats" not in plain[0].extra_fields
        plain_log = trainer_log_info(plain)
        assert not any(key.startswith("tool_protocol/") for key in plain_log)

    def test_all_masked_segment_recovery_and_retention(self):
        # 全坏片段在 recovery 恢复路径不误报 TRACE_INCOMPLETE，由 _retain_trainable_trials 按无监督位剔除。
        detector = GLMToolDetector(Tokenizer())
        bad_trace = make_trace([OPEN, AGENT, CLOSE])
        good_trace = make_trace([OPEN, FREE, CLOSE])
        recovery = _Recovery(
            failure=Failure("AGENT_TIMEOUT", "harness", "timed out"),
            terminal="AgentTimeout",
            score=0.0,
            stage="timeout",
            reason="agent_timeout_recovered",
        )
        bad_parts = materialize_training_segments(
            RolloutState(message=[], session_id=10, rollout_id=10),
            [bad_trace],
            score=0.0,
            terminal="AgentTimeout",
            pack=16,
            recovery=recovery,
            tool_detector=detector,
            mask_glm_tool_errors=True,
        )
        assert isinstance(bad_parts, list) and len(bad_parts) == 1
        assert bad_parts[0].train_meta is not None
        assert bad_parts[0].train_meta.supervised_tokens == 0
        assert bad_parts[0].extra_fields["glm_tool_protocol_stats"]["masked_error_tokens"] == 3

        good_parts = materialize_training_segments(
            RolloutState(message=[], session_id=11, rollout_id=11),
            [good_trace],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=detector,
            mask_glm_tool_errors=True,
        )
        assert isinstance(good_parts, list) and len(good_parts) == 1

        loop = TrialAgentLoop.__new__(TrialAgentLoop)
        retained = asyncio.run(loop._retain_trainable_trials([bad_parts[0], good_parts[0]]))
        assert [item.session_id for item in retained] == [11]

        only_bad = materialize_training_segments(
            RolloutState(message=[], session_id=12, rollout_id=12),
            [bad_trace],
            score=0.0,
            terminal="AgentTimeout",
            pack=16,
            recovery=recovery,
            tool_detector=detector,
            mask_glm_tool_errors=True,
        )
        assert isinstance(only_bad, list)
        filtered = asyncio.run(loop._retain_trainable_trials(only_bad))
        assert len(filtered) == 1 and filtered[0].status == Status.FILTERED


@pytest.fixture(scope="class")
def legacy_loops():
    # 仅替代可选的 lagent 依赖，沙箱本地执行器在运行期间也会导入它。
    context = nullcontext()
    if importlib.util.find_spec("lagent") is None:
        context = patch.dict(
            sys.modules, {key: MagicMock() for key in ("lagent", "lagent.utils", "lagent.utils.rate_limiter")}
        )
    with context:
        from xtuner.v1.rl.agent_loop.localhost_agent_loop import AgentInLocalhostLoopConfig
        from xtuner.v1.rl.agent_loop.sandbox_agent_loop import AgentInSandboxLoopConfig

        yield {"localhost": AgentInLocalhostLoopConfig, "sandbox": AgentInSandboxLoopConfig}


@pytest.fixture
def legacy_store(monkeypatch):
    store = RolloutTraceStore.__ray_metadata__.modified_class()
    handle = SimpleNamespace(
        export_training_trace=SimpleNamespace(remote=AsyncMock(side_effect=store.export_training_trace)),
        export_partial_training_trace=SimpleNamespace(
            remote=AsyncMock(side_effect=store.export_partial_training_trace)
        ),
        release_sessions=SimpleNamespace(remote=AsyncMock(side_effect=store.release_sessions)),
    )
    monkeypatch.setattr("ray.is_initialized", lambda: True)
    monkeypatch.setattr("xtuner.v1.rl.rollout.trace_store._handle_cache", handle)
    monkeypatch.setattr("xtuner.v1.rl.agent_loop.agent_loop.load_tokenizer", lambda *a, **kw: Tokenizer())
    monkeypatch.setattr("xtuner.v1.rl.agent_loop.agent_loop.load_processor", lambda *a, **kw: None)
    return store


def legacy_state(store, response, *branches, sid=1, timeout=False, finish_reason="stop"):
    from xtuner.v1.rl.agent_loop.sandbox_agent_loop.schemas import AgentRolloutItem, RolloutError, RolloutStatus

    tok = Tokenizer()
    segments = []
    req_idx = 0
    content = ""
    last_finish = finish_reason
    for branch in (response, *branches):
        turns = branch if branch and isinstance(branch[0], tuple) else [(branch, finish_reason)]
        branch_messages: list[dict] = []
        rids = []
        parent_seq = None
        texts = []
        for turn_idx, (tokens, turn_finish) in enumerate(turns):
            rid = f"r{req_idx}"
            req_idx += 1
            turn_text = tok.decode(tokens)
            texts.append(turn_text)
            # 首轮 prompt_delta 为 [TEXT, TEXT]，后续轮以 [FREE] 作为观测增量（标签恒 -100），
            # 每轮 delta_messages 同步追加观测与助手消息，保持结构化 messages 与路径严格匹配。
            delta_msgs = (
                {"role": "user", "content": "P" if turn_idx == 0 else "O"},
                {"role": "assistant", "content": turn_text},
            )
            parent_seq = store.commit_turn(
                str(sid),
                _turn(
                    parent_seq=parent_seq,
                    prompt_ids=(TEXT, TEXT) if turn_idx == 0 else (FREE,),
                    completion_ids=tuple(tokens),
                    messages=delta_msgs,
                    request_id=rid,
                    model_step=1,
                    tools=SHELL_TOOLS,
                    finish_reason=turn_finish,
                ),
            )
            branch_messages.extend(delta_msgs)
            rids.append(rid)
            last_finish = turn_finish
        content = "".join(texts)
        segments.append({"messages": branch_messages, "tools": SHELL_TOOLS, "request_ids": rids})

    async def run(item):
        if timeout:
            item.status = RolloutStatus.FAILED
            item.error = RolloutError(category="timeout", message="entry timed out")
        else:
            item.status = RolloutStatus.COMPLETED
            item.reward = 1.0
            item.artifacts = {
                "messages": segments,
                "response_message": {"content": content, "finish_reason": last_finish},
            }
        return item

    item = AgentRolloutItem(
        id=f"item-{sid}", instruction="task", data_source="test", pipeline=SimpleNamespace(run=run)
    )
    return RolloutState(message=[], session_id=sid, extra_fields={"rollout_item": item, "origin_data_source": "test"})


class TestLegacyLoopToolMasking:
    """Localhost 和 Sandbox 从真实轨迹导出到教师打分、训练指标的行为。"""

    @pytest.mark.parametrize("loop_name", ["localhost", "sandbox"])
    @pytest.mark.parametrize("mode", ["off", "audit", "mask", "eval"])
    def test_protocol_modes(self, legacy_loops, legacy_store, loop_name, mode):
        # shell(command="", command="ls") 的冲突参数占 11 位，mask 保留两个边界和工具名。
        # audit 只上报，off 与评测都不启动检测。沙箱额外走请求来源校验。
        empty = [KEY, COMMAND, END_KEY, VALUE, END_VALUE]
        ls = [KEY, COMMAND, END_KEY, VALUE, LS, END_VALUE]
        response = [OPEN, SHELL, *empty, *ls, CLOSE]
        state = legacy_state(legacy_store, response)
        config = legacy_loops[loop_name](
            hf_checkpoint="unused",
            mode="eval" if mode == "eval" else "train",
            glm_tool_protocol_mode="mask" if mode == "eval" else mode,
            require_turn_provenance=loop_name == "sandbox",
        )
        loop = config.build_local()
        (part,) = asyncio.run(loop.generate_group([state]))
        assert part.status == Status.COMPLETED, part.error_msg
        if mode in ("off", "eval"):
            assert loop.tool_detector is None
            assert part.labels == (None if mode == "eval" else [-100, -100, *response])
            assert "glm_tool_audit" not in part.extra_fields
            assert "glm_tool_protocol_stats" not in part.extra_fields
            return
        masked = 11 if mode == "mask" else 0
        assert part.labels == ([-100, -100, OPEN, SHELL, *([-100] * 11), CLOSE] if masked else [-100, -100, *response])
        assert part.extra_fields["glm_tool_audit"]["turns"] == [(2, 16)]
        assert part.extra_fields["glm_tool_protocol_stats"] == {
            "audited_tokens": 14,
            "student_error_tokens": 11,
            "masked_error_tokens": masked,
            "error_tokens_by_reason": {"duplicate_conflicting_value": 11},
        }
        meta = part.train_meta
        assert meta.prompt_length == 2 and meta.supervised_tokens == 14 - masked
        loop.canonicalize_train_fields([part])
        assert part.train_meta == meta
        if loop_name == "sandbox":
            assert part.response_model_steps == [1] * len(response)
        metrics = trainer_log_info([part])
        assert metrics["tool_protocol/student_error_tokens"] == 11
        assert metrics["tool_protocol/masked_error_tokens"] == masked
        assert metrics["tool_protocol/error_tokens/duplicate_conflicting_value"] == 11

    @pytest.mark.parametrize("loop_name", ["localhost", "sandbox"])
    @pytest.mark.parametrize("teacher", ["immediate", "deferred", "disabled"])
    @pytest.mark.parametrize("mixed", [True, False])
    def test_teacher_scoring_boundary(self, legacy_loops, legacy_store, monkeypatch, loop_name, teacher, mixed):
        # 零监督轨迹不发请求，教师只对剩余正文打分，全坏组按过滤处理。
        bad = [OPEN, SHELL, CLOSE]
        timeout = loop_name == "sandbox" and teacher == "disabled"
        states = [legacy_state(legacy_store, bad, timeout=timeout)]
        if mixed:
            states.append(legacy_state(legacy_store, [*bad, TEXT, FREE], sid=2))
        config = legacy_loops[loop_name](
            hf_checkpoint="unused", glm_tool_protocol_mode="mask", **({"train_on_timeout": True} if timeout else {})
        )
        monkeypatch.setenv("XTUNER_USE_LMDEPLOY", "1")
        monkeypatch.setenv("XTUNER_USE_SGLANG", "0")
        monkeypatch.setenv("XTUNER_USE_VLLM", "0")
        scorer = RolloutTeacherScorerConfig(
            teachers=[RolloutTeacherConfig(name="teacher", endpoints=["http://unused"], enable_prefix_caching=True)],
            data_source_teacher_map={"test": "teacher"},
            target_config=TeacherTargetConfig(mode="topk", top_k=2),
        )
        with patch("httpx.AsyncClient") as http:
            post = http.return_value.post = AsyncMock()
            post.return_value = MagicMock()
            post.return_value.json.return_value = {
                "meta_info": {
                    "prompt_tokens": 7,
                    "input_top_logprobs": [[[-0.2, TEXT], [-2.0, A]], [[-0.3, FREE], [-1.5, B]]],
                }
            }

            def validate(group):
                post.assert_not_called()
                assert [part.session_id for part in group] == [2]
                return True

            loop = config.build(
                rollout_controller=None,
                rollout_teacher_scorer_config=None if teacher == "disabled" else scorer,
                is_valid_sample_fn=validate if teacher == "deferred" else None,
            )
            (part,) = asyncio.run(loop.generate_group(states))
            if not mixed:
                assert part.status == Status.FILTERED, part.error_msg
                assert part.extra_fields["filter_reason"] == "no_supervised_tokens"
                assert "teacher_score_time_s" not in part.extra_fields
                post.assert_not_called()
                return
            assert part.status == Status.COMPLETED, part.error_msg
            assert legacy_store.list_sessions() == ["2"]
            assert part.labels == [-100] * 5 + [TEXT, FREE]
            assert part.train_meta.prompt_length == 2 and part.train_meta.supervised_tokens == 2
            metrics = trainer_log_info([part])
            assert metrics["tool_protocol/audited_tokens"] == 5
            assert metrics["tool_protocol/masked_error_tokens"] == 3
            if teacher == "disabled":
                post.assert_not_called()
                assert part.teacher_targets is None
            else:
                post.assert_awaited_once()
                payload = post.await_args.kwargs["json"]
                assert payload["input_ids"] == [TEXT, TEXT, *bad, TEXT, FREE]
                assert payload["logprob_start_len"] == 4
                assert part.teacher_targets.tokens == [[TEXT, A], [FREE, B]]

    @pytest.mark.parametrize("loop_name", ["localhost", "sandbox"])
    @pytest.mark.parametrize("masked", [True, False])
    def test_failed_and_masked_attempts(self, legacy_loops, legacy_store, loop_name, masked):
        # 纯执行失败保持 FAILED，混入完成但零监督的样本时整组按无监督过滤。
        states = [legacy_state(legacy_store, [TEXT], timeout=True)]
        if masked:
            states.append(legacy_state(legacy_store, [OPEN, SHELL, CLOSE], sid=2))
        loop = legacy_loops[loop_name](hf_checkpoint="unused", glm_tool_protocol_mode="mask").build_local()
        group = asyncio.run(loop.generate_group(states))
        assert len(group) == len(states)
        if masked:
            assert all(part.status == Status.FILTERED for part in group)
            assert all(part.extra_fields["filter_reason"] == "no_supervised_tokens" for part in group)
        else:
            assert group[0].status == Status.FAILED

    @pytest.mark.parametrize("minimum", [1, 2])
    def test_min_valid_attempts_after_masking(self, legacy_loops, legacy_store, minimum):
        # 沙箱按独立会话计数，丢弃零监督分段时保留同一会话中仍有监督的兄弟分段。
        bad = [OPEN, SHELL, CLOSE]
        states = [legacy_state(legacy_store, bad), legacy_state(legacy_store, bad, [TEXT], [FREE], sid=2)]
        loop = legacy_loops["sandbox"](
            hf_checkpoint="unused", glm_tool_protocol_mode="mask", min_valid_attempts=minimum
        ).build_local()
        group = asyncio.run(loop.generate_group(states))
        if minimum == 1:
            assert [part.response_ids for part in group] == [[TEXT], [FREE]]
            assert "agent_artifacts" in group[0].extra_fields
            assert "agent_trace_selection" in group[0].extra_fields
            assert legacy_store.list_sessions() == ["2"]
            return
        assert len(group) == 4
        assert all(part.status == Status.FILTERED for part in group)
        assert all(part.extra_fields["filter_reason"].startswith("valid_independent_attempts<2") for part in group)

    @pytest.mark.parametrize("suffix", [[TEXT], []])
    def test_timeout_finished_turn(self, legacy_loops, legacy_store, suffix):
        # 沙箱超时前已提交 shell()。即使屏蔽后没有正文，也应按原始监督量恢复。
        state = legacy_state(legacy_store, [OPEN, SHELL, CLOSE, *suffix], timeout=True)
        loop = legacy_loops["sandbox"](
            hf_checkpoint="unused", glm_tool_protocol_mode="mask", train_on_timeout=True
        ).build_local()
        (part,) = asyncio.run(loop.generate_sample(state))
        assert part.status == Status.COMPLETED, part.error_msg
        assert part.finish_reason == "timeout"
        assert part.labels == [-100] * 5 + suffix
        assert part.train_meta.supervised_tokens == len(suffix)
        assert part.extra_fields["glm_tool_protocol_stats"]["masked_error_tokens"] == 3

    @pytest.mark.parametrize("loop_name", ["localhost", "sandbox"])
    @pytest.mark.parametrize("mask_truncated_turns", [False, True])
    @pytest.mark.parametrize("trailing_stop", [False, True])
    def test_mask_truncated_turns_default_and_enabled(
        self, legacy_loops, legacy_store, loop_name, mask_truncated_turns, trailing_stop
    ):
        # Localhost/Sandbox 默认 mask_truncated_turns=False 保留 length 轮监督与审计；
        # 显式开启 True 时仅掩码 length 轮（含中间轮 length 后接 stop）并跳过该轮 ToolTurn。
        if not mask_truncated_turns and not trailing_stop:
            assert legacy_loops[loop_name].model_fields["mask_truncated_turns"].default is False
        turns = [([TEXT], "stop"), ([OPEN, SHELL], "length")]
        if trailing_stop:
            turns.append(([FREE], "stop"))
        state = legacy_state(legacy_store, turns)
        loop = legacy_loops[loop_name](
            hf_checkpoint="unused",
            glm_tool_protocol_mode="audit",
            mask_truncated_turns=mask_truncated_turns,
            require_turn_provenance=loop_name == "sandbox",
        ).build_local()
        (part,) = asyncio.run(loop.generate_group([state]))
        assert part.status == Status.COMPLETED, part.error_msg
        assert part.finish_reason == ("stop" if trailing_stop else "length")
        mid = [-100, -100] if mask_truncated_turns else [OPEN, SHELL]
        tail = [-100, FREE] if trailing_stop else []
        assert part.labels == [-100, -100, TEXT, -100, *mid, *tail]
        assert part.train_meta.supervised_tokens == (1 if mask_truncated_turns else 3) + (1 if trailing_stop else 0)
        expected_turns = [(2, 3)] + ([] if mask_truncated_turns else [(4, 6)]) + ([(7, 8)] if trailing_stop else [])
        assert part.extra_fields["glm_tool_audit"]["turns"] == expected_turns

    @pytest.mark.parametrize("loop_name", ["localhost", "sandbox"])
    def test_mask_truncated_turns_filters_zero_supervised_and_skips_teacher(
        self, legacy_loops, legacy_store, monkeypatch, loop_name
    ):
        # 单轮 length 样本在 mask_truncated_turns=True 下监督归零：全截断组返回 FILTERED 且不请求教师，
        # 混合组剔除截断样本、释放其会话，并仅对存活样本通过真实 RolloutTeacherScorer 打分。
        monkeypatch.setenv("XTUNER_USE_LMDEPLOY", "1")
        monkeypatch.setenv("XTUNER_USE_SGLANG", "0")
        monkeypatch.setenv("XTUNER_USE_VLLM", "0")
        scorer = RolloutTeacherScorerConfig(
            teachers=[RolloutTeacherConfig(name="teacher", endpoints=["http://unused"], enable_prefix_caching=True)],
            data_source_teacher_map={"test": "teacher"},
            target_config=TeacherTargetConfig(mode="topk", top_k=2),
        )
        config = legacy_loops[loop_name](hf_checkpoint="unused", mask_truncated_turns=True)
        with patch("httpx.AsyncClient") as http:
            post = http.return_value.post = AsyncMock()
            post.return_value = MagicMock()
            post.return_value.json.return_value = {
                "meta_info": {
                    "prompt_tokens": 3,
                    "input_top_logprobs": [[[-0.2, TEXT], [-1.0, A]]],
                }
            }
            loop = config.build(rollout_controller=None, rollout_teacher_scorer_config=scorer)

            (filtered,) = asyncio.run(
                loop.generate_group([legacy_state(legacy_store, [TEXT, FREE], sid=1, finish_reason="length")])
            )
            assert filtered.status == Status.FILTERED
            assert filtered.extra_fields["filter_reason"] == "no_supervised_tokens"
            post.assert_not_called()

            (kept,) = asyncio.run(
                loop.generate_group(
                    [
                        legacy_state(legacy_store, [TEXT, FREE], sid=2, finish_reason="length"),
                        legacy_state(legacy_store, [TEXT], sid=3, finish_reason="stop"),
                    ]
                )
            )
            assert kept.session_id == 3 and kept.status == Status.COMPLETED
            assert kept.train_meta.supervised_tokens == 1
            post.assert_awaited_once()
            assert kept.teacher_targets.tokens == [[TEXT, A]]
            assert "2" not in legacy_store.list_sessions() and "3" in legacy_store.list_sessions()

    @pytest.mark.parametrize("protocol_mode", ["off", "audit", "mask"])
    def test_sandbox_branch_handoff_and_timeout_mask_truncated_turns(self, legacy_loops, legacy_store, protocol_mode):
        # 沙箱多段分支丢弃零监督截断段时保留存活段并移交产物与 SID；
        # 超时恢复透传 mask_truncated_turns 且与 glm_tool_protocol_mode 协同生效，仅含 length 轮时回退 FAILED。
        if protocol_mode == "off":
            branch_state = legacy_state(legacy_store, [([OPEN, SHELL], "length")], [([TEXT], "stop")], sid=10)
            branch_loop = legacy_loops["sandbox"](hf_checkpoint="unused", mask_truncated_turns=True).build_local()
            (kept,) = asyncio.run(branch_loop.generate_group([branch_state]))
            assert kept.status == Status.COMPLETED and kept.response_ids == [TEXT]
            assert "agent_artifacts" in kept.extra_fields and "agent_trace_selection" in kept.extra_fields
            assert legacy_store.list_sessions() == ["10"]

            only_trunc = legacy_state(legacy_store, [OPEN, SHELL], sid=11, timeout=True, finish_reason="length")
            timeout_loop = legacy_loops["sandbox"](
                hf_checkpoint="unused", train_on_timeout=True, mask_truncated_turns=True
            ).build_local()
            (failed,) = asyncio.run(timeout_loop.generate_sample(only_trunc))
            assert failed.status == Status.FAILED

        state = legacy_state(
            legacy_store,
            [([OPEN, SHELL, CLOSE, TEXT], "stop"), ([OPEN, SHELL], "length")],
            sid=12,
            timeout=True,
        )
        loop = legacy_loops["sandbox"](
            hf_checkpoint="unused",
            train_on_timeout=True,
            mask_truncated_turns=True,
            glm_tool_protocol_mode=protocol_mode,
        ).build_local()
        (part,) = asyncio.run(loop.generate_sample(state))
        assert part.status == Status.COMPLETED, part.error_msg
        assert part.finish_reason == "timeout"
        first_labels = [-100, -100, -100, TEXT] if protocol_mode == "mask" else [OPEN, SHELL, CLOSE, TEXT]
        assert part.labels == [-100, -100, *first_labels, -100, -100, -100]
        assert part.train_meta.supervised_tokens == (1 if protocol_mode == "mask" else 4)
        if protocol_mode == "off":
            assert "glm_tool_audit" not in part.extra_fields
        else:
            assert part.extra_fields["glm_tool_audit"]["turns"] == [(2, 6)]
            stats = part.extra_fields["glm_tool_protocol_stats"]
            assert stats["student_error_tokens"] == 3
            assert stats["masked_error_tokens"] == (3 if protocol_mode == "mask" else 0)


class TestGRPOToolMasking:
    """验证 GRPO 通过真实 TrainingController 与 TrainBatch 消费公共层 labels=-100。"""

    @pytest.mark.parametrize("mode", ["eager", "chunk"])
    def test_grpo_token_and_sample_mean_mask(self, mode):
        # [TEXT, Agent 调用, FREE] 中间 3 个错误位不贡献梯度。
        # token 归约与仅保留首尾的输入对照，sample 归约的两个有效位各占 1/2。
        trace = make_trace([TEXT, OPEN, AGENT, CLOSE, FREE])
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1),
            [trace],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=True,
        )
        assert isinstance(parts, list)
        part = parts[0]
        rank_plan = RankPlan((0,), (((0,),),))
        pack_plan = PackPlan(ranks=(rank_plan,), metrics={})
        trial_tokens = TrainingController._trial_supervised_tokens([[part]], pack_plan)
        assert trial_tokens == [2]

        model = Qwen3Dense4BConfig()
        batch = TrainBatch(
            [part],
            rank_plan,
            {
                "use_3d_position_ids": False,
                "has_routed_experts": False,
                "pack_loss_keys": [],
                "trial_supervised_tokens": trial_tokens,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=5,
            model_cfg=model,
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([1.0])
        data = _pack(batch, (0,)).loss_fields
        assert data["shifted_labels"].tolist() == [[TEXT, -100, -100, -100, FREE]]
        assert data["trial_grad_tokens"].tolist() == [[2, 0, 0, 0, 2]]

        vocab = 17
        hidden_init = torch.arange(5 * vocab, dtype=torch.float32).reshape(1, 5, vocab) * 0.01
        head = torch.eye(vocab)
        common_data = {**data, "old_logprobs": torch.full((1, 5), -2.5), "ref_logprobs": torch.full((1, 5), -2.7)}

        token_cfg = GRPOLossConfig(
            policy_loss_cfg={"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2},
            loss_reduction="token",
            use_kl_loss=True,
            kl_loss_coef=0.1,
            kl_loss_type="k2",
            mode=mode,
            chunk_size=2 if mode == "chunk" else None,
        )
        ctx = token_cfg.build(common_data, device="cpu")
        assert ctx is not None
        GRPOLossContext.build_batches([ctx])
        hidden = hidden_init.clone().requires_grad_(True)
        loss, _ = ctx.forward(hidden, head)
        loss.backward()
        assert hidden.grad is not None
        assert hidden.grad[0, [1, 2, 3]].eq(0).all()

        clean_ctx = token_cfg.build(
            {k: common_data[k][:, [0, 4]] for k in ("shifted_labels", "advantages", "old_logprobs", "ref_logprobs")},
            device="cpu",
        )
        assert clean_ctx is not None
        GRPOLossContext.build_batches([clean_ctx])
        clean_hidden = hidden_init[:, [0, 4]].clone().requires_grad_(True)
        clean_loss, _ = clean_ctx.forward(clean_hidden, head)
        clean_loss.backward()
        assert clean_hidden.grad is not None
        torch.testing.assert_close(loss, clean_loss)
        torch.testing.assert_close(hidden.grad[:, [0, 4]], clean_hidden.grad)

        if mode == "eager":
            sample_cfg = GRPOLossConfig(
                policy_loss_cfg={"loss_type": "vanilla", "cliprange_low": 0.2, "cliprange_high": 0.2},
                loss_reduction="sample",
            )
            sample_ctx = sample_cfg.build(common_data, device="cpu")
            assert sample_ctx is not None
            GRPOLossContext.build_batches([sample_ctx])
            assert sample_ctx.loss_kwargs.policy_loss_weight is not None
            torch.testing.assert_close(
                sample_ctx.loss_kwargs.policy_loss_weight, torch.tensor([[0.5, 0.0, 0.0, 0.0, 0.5]])
            )
            sample_hidden = hidden_init.clone().requires_grad_(True)
            sample_loss, _ = sample_ctx.forward(sample_hidden, head)
            sample_loss.backward()
            assert sample_hidden.grad is not None
            assert sample_hidden.grad[0, [1, 2, 3]].eq(0).all()
            assert sample_hidden.grad[0, [0, 4]].abs().sum(dim=-1).gt(0).all()

    def test_sample_mean_across_masked_segments(self):
        # 同一 Trial 的两段各屏蔽一次缺参调用，分别剩 1 和 2 个监督位。
        # sample 归约按整条 Trial 计算，三个有效位各占 1/3。
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1),
            [
                make_trace([TEXT, OPEN, AGENT, CLOSE], request_id="r0"),
                make_trace([TEXT, OPEN, AGENT, CLOSE, FREE], request_id="r1"),
            ],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=True,
        )
        assert isinstance(parts, list)
        assert [part.train_meta.supervised_tokens for part in parts] == [1, 2]
        rank = RankPlan((0, 1), (((0, 1),),))
        totals = TrainingController._trial_supervised_tokens([parts], PackPlan(ranks=(rank,), metrics={}))
        assert totals == [3, 3]
        batch = TrainBatch(
            parts,
            rank,
            {
                "use_3d_position_ids": False,
                "has_routed_experts": False,
                "pack_loss_keys": [],
                "trial_supervised_tokens": totals,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=9,
            model_cfg=Qwen3Dense4BConfig(),
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([1.0, 1.0])
        data = _pack(batch, (0, 1)).loss_fields
        data["old_logprobs"] = torch.zeros(1, 9)
        cfg = GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}, loss_reduction="sample")
        ctx = cfg.build(data, device="cpu")
        assert ctx is not None
        GRPOLossContext.build_batches([ctx])
        torch.testing.assert_close(
            ctx.loss_kwargs.policy_loss_weight, torch.tensor([[1 / 3, 0, 0, 0, 1 / 3, 0, 0, 0, 1 / 3]])
        )


class TestDistillationToolProtocol:
    """验证 OPD 统一分母、混排与空 pack 哨兵、教师 Top-K 审计及 rollout teacher 对齐。"""

    @pytest.mark.parametrize("chunk", [False, True])
    def test_opd_common_mask_unified_denominator_and_audit(self, chunk):
        # 首次 Agent 缺参，后一次合法。屏蔽前 3 位后，KL、损失和梯度应与只输入后 9 位一致。
        # 联用 OPD 审计时，学生错误已被屏蔽，教师仍在 6 个禁止闭合位偏好 CLOSE。
        response = [OPEN, AGENT, CLOSE, OPEN, AGENT, KEY, PROMPT, END_KEY, VALUE, TEXT, END_VALUE, CLOSE]
        trace = make_trace(response)
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1, extra_fields={"origin_data_source": "tb"}),
            [trace],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=True,
        )
        assert isinstance(parts, list) and len(parts) == 1
        part = parts[0]
        seq_len = len(response)
        assert part.labels == [-100, -100, -100, -100, *response[3:]]

        model = Qwen3Dense4BConfig()
        vocab = 17
        teacher_lp = torch.tensor([[0.7, 0.1]] * 3 + [[0.6, 0.2]] * 9).log().unsqueeze(0)
        target_ids = torch.tensor([[CLOSE, KEY]] * 12, dtype=torch.long).unsqueeze(0)
        hidden_init = torch.arange(12 * vocab, dtype=torch.float32).reshape(1, 12, vocab) * 0.01

        def _run(mode, start=0):
            cfg = DistillationConfig(
                loss_config=dist_loss_config(mode, chunk),
                teachers=[TrainTeacherConfig(name="teacher", model_path="/unused", model_cfg=model)],
                data_source_teacher_map={"tb": "teacher"},
            )
            keys = ["teacher_indices", "tool_protocol"] if mode == "audit" else ["teacher_indices"]
            batch = TrainBatch(
                [part],
                RankPlan((0,), ()),
                {"use_3d_position_ids": False, "has_routed_experts": False, "pack_loss_keys": []},
                DistillationTrainerAdapter(cfg),
                pack_max_length=seq_len,
                model_cfg=model,
                teacher_loss_keys=keys,
                distillation_config=cfg,
            )
            batch.set_advantages([0.0])
            data = _pack(batch, (0,)).loss_fields
            if start:
                data = {key: data[key][:, start:] for key in ("shifted_labels", "advantages", *keys)}
            data["teacher_logprobs"] = teacher_lp[:, start:]
            data["target_token_ids"] = target_ids[:, start:]
            ctx = cfg.loss_config.build(data, device="cpu")
            assert ctx is not None
            DistillationLossContext.build_batches([ctx])
            hidden = hidden_init[:, start:].clone().requires_grad_(True)
            loss, (_, info) = ctx.forward(hidden, torch.eye(vocab))
            loss.backward()
            assert hidden.grad is not None
            return loss.detach(), hidden.grad, cfg.loss_config.finalize_metrics(info.get(), "cpu")

        loss_off, grad_off, metrics_off = _run("off")
        loss_audit, grad_audit, metrics_audit = _run("audit")

        clean_loss, clean_grad, clean_metrics = _run("off", start=3)
        assert loss_off.item() == pytest.approx(clean_loss.item())
        assert grad_off[:, :3].eq(0).all()
        assert grad_off[:, 3:].abs().sum(dim=-1).gt(0).all()
        assert torch.allclose(grad_off[:, 3:], clean_grad)
        assert metrics_off["reduced_topk_opd_kl"] == pytest.approx(clean_metrics["reduced_topk_opd_kl"])
        assert metrics_off["reduced_topk_opd_loss"] == pytest.approx(metrics_off["reduced_topk_opd_kl"])
        assert metrics_off["reduced_topk_opd_loss"] == pytest.approx(loss_off.item())

        assert torch.equal(loss_audit, loss_off) and torch.equal(grad_audit, grad_off)
        assert metrics_audit["reduced_tool_student_error_tokens"] == 0
        assert metrics_audit["reduced_tool_audited_tokens"] == 9
        assert metrics_audit["reduced_tool_forbidden_close_positions"] == 6
        assert metrics_audit["reduced_tool_teacher_error_tokens"] == 6

        if not chunk:
            other = part.model_copy(update={"extra_fields": {"origin_data_source": "other"}})
            mixed_cfg = DistillationConfig(
                loss_config=dist_loss_config("audit"),
                teachers=[TrainTeacherConfig(name="teacher", model_path="/unused", model_cfg=model)],
                data_source_teacher_map={"tb": "teacher", "other": "teacher"},
            )
            mixed_batch = TrainBatch(
                [part, other],
                RankPlan((0, 1), ()),
                {"use_3d_position_ids": False, "has_routed_experts": False, "pack_loss_keys": []},
                DistillationTrainerAdapter(mixed_cfg),
                pack_max_length=seq_len * 2 + 2,
                model_cfg=model,
                teacher_loss_keys=["teacher_indices", "tool_protocol"],
                distillation_config=mixed_cfg,
            )
            mixed_batch.set_advantages([0.0, 0.0])
            mixed_data = _pack(mixed_batch, (1, 0)).loss_fields
            assert mixed_data["tool_protocol"][:, :seq_len].eq(-1).all()
            assert mixed_data["tool_protocol"][:, seq_len : seq_len + 3, 0].eq(1).all()
            assert mixed_data["tool_protocol"][:, seq_len * 2 :].eq(-1).all()
            assert _pack(mixed_batch, ()).loss_fields["tool_protocol"].eq(-1).all()

    @pytest.mark.parametrize("chunk", [False, True])
    def test_opd_audit_only_preserves_loss_and_grad(self, chunk):
        # 仅审计时损失和梯度与关闭一致，忽略位与并列最高概率不误报，adapter 累加工具计数。
        baseline, original, _ = run_distillation_loss("off", chunk)
        loss, grad, metrics = run_distillation_loss("audit", chunk)
        assert torch.equal(loss, baseline) and torch.equal(grad, original)
        assert metrics["reduced_tool_student_error_tokens"] == 2
        assert metrics["reduced_tool_teacher_error_tokens"] == 2
        assert metrics["reduced_tool_forbidden_close_positions"] == 4
        assert metrics["reduced_tool_audited_tokens"] == 5

        model = Qwen3Dense4BConfig()
        cfg = DistillationConfig(
            loss_config=dist_loss_config("audit"),
            teachers=[TrainTeacherConfig(name="teacher", model_path="/unused", model_cfg=model)],
            data_source_teacher_map={"tb": "teacher"},
        )
        summary = DistillationTrainerAdapter(cfg).metric_scalars([metrics, metrics])
        assert summary["distillation/reduced_tool_audited_tokens"] == 10
        assert summary["distillation/reduced_tool_teacher_error_tokens"] == 4
        assert summary["distillation/reduced_topk_opd_loss"] == metrics["reduced_topk_opd_loss"]

    def test_opd_config_validation(self, legacy_loops):
        # tool_protocol_mode 仅接受 off/audit，非直接蒸馏被拒绝，至少一个训练任务须启用 audit 或 mask。
        with pytest.raises(ValueError):
            DistillationLossConfig(
                policy_loss_cfg={"loss_type": "vanilla"},
                loss_mode="reverse",
                use_policy_gradient=False,
                top_k=2,
                tool_protocol_mode="student_mask",  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="pure direct"):
            DistillationLossConfig(policy_loss_cfg={}, tool_protocol_mode="audit")

        model = Qwen3Dense4BConfig()
        cfg = DistillationConfig(
            loss_config=dist_loss_config("audit"),
            teachers=[TrainTeacherConfig(name="teacher", model_path="/unused", model_cfg=model)],
            data_source_teacher_map={"tb": "teacher"},
        )
        assert TrialAgentLoopConfig.model_fields["glm_tool_protocol_mode"].default == "off"
        task = SimpleNamespace()
        trainer = SimpleNamespace(
            train_worker_cfg=SimpleNamespace(loss_cfg=cfg.loss_config, model_cfg=model),
            agent_loop_manager_cfg=SimpleNamespace(tasks=[task]),
        )
        for config in legacy_loops.values():
            task.agent_loop_config = config(hf_checkpoint="unused")
            assert task.agent_loop_config.glm_tool_protocol_mode == "off"
            with pytest.raises(ValueError, match="glm_tool_protocol_mode"):
                cfg.validate_trainer(trainer)
            for mode in ("audit", "mask"):
                task.agent_loop_config = config(hf_checkpoint="unused", glm_tool_protocol_mode=mode)
                cfg.validate_trainer(trainer)
                task.agent_loop_config.mode = "eval"
                with pytest.raises(ValueError, match="glm_tool_protocol_mode"):
                    cfg.validate_trainer(trainer)

    def test_rollout_teacher_targets_alignment_with_masked_first_response_token(self):
        # 联动 RolloutTeacherClient._prepare_scoring_input：首回复 token 被置 -100 后与 rollout_teacher_targets 精确对齐，错长目标被严格拒绝。
        response = [OPEN, AGENT, CLOSE, TEXT, FREE]
        trace = make_trace(response, prompt_tokens=[TEXT, TEXT])
        parts = materialize_training_segments(
            RolloutState(message=[], session_id=1, extra_fields={"origin_data_source": "tb"}),
            [trace],
            score=1.0,
            terminal="Complete",
            pack=16,
            tool_detector=GLMToolDetector(Tokenizer()),
            mask_glm_tool_errors=True,
        )
        assert isinstance(parts, list)
        part = parts[0]
        assert part.labels is not None
        shifted_labels = part.labels[1:]
        assert shifted_labels == [-100, -100, -100, -100, TEXT, FREE]

        client = RolloutTeacherClient.__new__(RolloutTeacherClient)
        client.name = "teacher"
        scoring_input = client._prepare_scoring_input(part)
        assert scoring_input == ([TEXT, TEXT, OPEN, AGENT, CLOSE], [TEXT, FREE])
        _, scored_ids = scoring_input

        cfg = DistillationConfig(
            loss_config=dist_loss_config("audit"),
            teachers=[RolloutTeacherConfig(name="teacher", endpoints=["http://unused"])],
            data_source_teacher_map={"tb": "teacher"},
        )
        adapter = DistillationTrainerAdapter(cfg)

        part.teacher_targets = TeacherTargets(
            kind="topk",
            tokens=[[CLOSE, KEY] for _ in scored_ids],
            logprobs=[[-0.4, -1.0], [-0.5, -1.0]],
        )
        fields = adapter.rollout_teacher_targets(part, shifted_labels=shifted_labels)
        assert fields["teacher_logprobs"].shape == (1, 6, 2)
        torch.testing.assert_close(fields["teacher_logprobs"][0, :4], torch.zeros(4, 2))
        torch.testing.assert_close(fields["teacher_logprobs"][0, 4], torch.tensor([-0.4, -1.0]))
        torch.testing.assert_close(fields["teacher_logprobs"][0, 5], torch.tensor([-0.5, -1.0]))

        for bad_len in (len(scored_ids) - 1, len(scored_ids) + 1):
            part.teacher_targets = TeacherTargets(
                kind="topk",
                tokens=[[CLOSE, KEY]] * bad_len,
                logprobs=[[-0.4, -1.0]] * bad_len,
            )
            with pytest.raises(ValueError, match="align with the target suffix"):
                adapter.rollout_teacher_targets(part, shifted_labels=shifted_labels)
        with pytest.raises(ValueError, match="training sequence"):
            adapter.rollout_teacher_targets(part, shifted_labels=[OPEN, AGENT])
