"""GLM 工具调用与蒸馏回归。

TestToolEvidence
    test_prefix_and_observation
    test_thinking_defaults_and_uncertainty
    test_mixed_text_and_calls
    test_incomplete_name
    test_missing_name
    test_uncertain_schema
    test_local_error_spans
    test_shared_turns
    test_partial_arguments
    test_duplicate_and_edit
    test_duplicate_required_argument
    test_mixed_duplicate_keys
    test_uncertain_duplicate_argument
TestToolDistillation
    test_training_alignment
    test_audit_only
    test_student_mask
    test_reject_misalignment
"""

from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.model import Qwen3Dense4BConfig
from xtuner.v1.rl.agent_loop.trial_agent_loop.trial_agent_loop import materialize_training_segments
from xtuner.v1.rl.distillation import DistillationConfig, DistillationTrainerAdapter, TrainTeacherConfig
from xtuner.v1.rl.loss import DistillationLossConfig, DistillationLossContext
from xtuner.v1.rl.rollout.trace_store import RolloutTraceStore, TokenizedSegment
from xtuner.v1.rl.tool_protocol import GLMToolDetector, ToolTurn
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch


OPEN, CLOSE, KEY, END_KEY, VALUE, END_VALUE, THINK, END_THINK = range(8)
AGENT, PROMPT, TEXT, WRITE, CONTENT, FREE = range(8, 14)
EDIT, OLD, NEW = range(14, 17)
SHELL, COMMAND, API, BODY = range(17, 21)
TOOLS = [
    {"function": {"name": "Agent", "parameters": {"required": ["prompt"]}}},
    {"function": {"name": "Write", "parameters": {"required": ["content"]}}},
    {"name": "Free", "input_schema": {"required": ["flag"], "properties": {"flag": {"default": True}}}},
]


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
        "api_fetch",
        "body",
    ]

    def convert_tokens_to_ids(self, tokens):
        return [self.vocab.index(token) for token in tokens]

    def decode(self, ids, **kwargs):
        return "".join(self.vocab[token] for token in ids)


def inspect(tokens, truncated=False, tools=TOOLS):
    turn = ToolTurn.from_tools(1, len(tokens) + 1, "request", tools, truncated)
    return GLMToolDetector(Tokenizer()).inspect([TEXT, *tokens], [turn])


class TestToolEvidence:
    """区分采样前已知的禁止动作与采样后观察到的错误。"""

    def test_prefix_and_observation(self):
        """同一前缀的正确与错误续写有相同的禁止闭合位置。"""
        bad = inspect([OPEN, AGENT, CLOSE])
        good = inspect([OPEN, AGENT, KEY, PROMPT, END_KEY, VALUE, TEXT, END_VALUE, CLOSE])
        assert bad.errors == [(1, 4, "missing_required", "request")]
        assert not good.errors
        assert bad.forbidden == [(3, 4)]
        assert good.forbidden == [(3, 9)]

    def test_shared_turns(self):
        """同一真实前缀被两个叶子复用时，只处理有监督权的那一份。"""
        store = RolloutTraceStore.__ray_metadata__.modified_class()
        store.insert("sid", "P", TokenizedSegment(text="P", token_ids=[TEXT], request_id="r0", model_step=0))
        for path, request in [("PA", "r0"), ("PAB", "r1"), ("PAC", "r2")]:
            ids = [OPEN, AGENT, CLOSE]
            store.insert(
                "sid",
                path,
                TokenizedSegment(
                    text=path[-1],
                    token_ids=ids,
                    labels=ids,
                    request_id=request,
                    model_step=0,
                    tools=TOOLS,
                    messages=[],
                    finish_reason="stop",
                ),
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

    def test_partial_arguments(self):
        """已填写一项参数时，剩下的必填项仍禁止提前闭合。"""
        tools = [{"name": "Agent", "input_schema": {"required": ["prompt", "content"]}}]
        audit = inspect([OPEN, AGENT, KEY, PROMPT, END_KEY, VALUE, TEXT, END_VALUE, CLOSE], tools=tools)
        assert audit.errors == [(1, 10, "missing_required", "request")]
        assert audit.forbidden == [(3, 10)]

    def test_thinking_defaults_and_uncertainty(self):
        """跳过思考示例、带默认值的参数和无法确认的工具定义。"""
        assert not inspect([THINK, OPEN, AGENT, CLOSE, END_THINK]).forbidden
        assert not inspect([OPEN, AGENT, CLOSE], tools=TOOLS + [TOOLS[0]]).forbidden
        assert not inspect([OPEN, FREE, CLOSE]).errors
        assert not inspect([OPEN, AGENT, CLOSE], tools=[]).forbidden
        assert not inspect([OPEN, AGENT, CLOSE], tools=TOOLS + [TOOLS[0]]).errors
        assert not inspect([OPEN, AGENT], truncated=True).errors

    def test_mixed_text_and_calls(self):
        """跳过思考内的示例，正文和调用间的文本不打断后续检测。"""
        call = [OPEN, AGENT, CLOSE]
        single = inspect([TEXT, *call])
        assert single.errors == [(2, 5, "missing_required", "request")]
        assert single.forbidden == [(4, 5)]
        mixed = inspect([THINK, *call, END_THINK, TEXT, *call, *call, TEXT, *call])
        assert mixed.errors == [(start, start + 3, "missing_required", "request") for start in (7, 10, 14)]
        assert mixed.forbidden == [(9, 10), (12, 13), (16, 17)]

    def test_incomplete_name(self):
        """轮末按完整名称判断学生错误，教师闭合判断仍只看当前位置之前的前缀。"""
        assert inspect([OPEN, AGENT]).errors == [(1, 3, "malformed_tool_call", "request")]
        unknown = inspect([OPEN, AGENT, TEXT])
        assert not unknown.errors
        assert unknown.forbidden == [(3, 4)]
        assert not inspect([OPEN, *([TEXT] * 65), CLOSE]).errors

    def test_missing_name(self):
        """空工具名带参数仍属结构错误，遇到下一块时恢复扫描。"""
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
        """声明不唯一或约束有条件时跳过必填与禁止闭合判断，保留独立的结构和字段检查。"""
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
        """相同重复只标记后续参数，截断只标记未闭合值，保留后续调用。"""
        pair = [KEY, CONTENT, END_KEY, VALUE, TEXT, END_VALUE]
        audit = inspect([OPEN, WRITE, *pair, *pair, CLOSE, OPEN, FREE, CLOSE])
        assert audit.errors == [(9, 15, "duplicate_identical_value", "request")]
        truncated = inspect([OPEN, WRITE, *pair[:-1]], truncated=True)
        assert truncated.errors == [(7, 8, "truncated_argument", "request")]
        malformed = inspect([OPEN, WRITE, END_KEY, CLOSE, OPEN, FREE, CLOSE])
        assert malformed.errors == [(1, 5, "malformed_tool_call", "request")]

    def test_duplicate_and_edit(self):
        """只标记特定空覆盖，区分相同和不同的编辑内容。"""
        first = [KEY, CONTENT, END_KEY, VALUE, TEXT, END_VALUE]
        second = [KEY, CONTENT, END_KEY, VALUE, END_VALUE]
        assert inspect([OPEN, WRITE, *first, *second, CLOSE]).errors == [(9, 14, "duplicate_empty_value", "request")]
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

    @pytest.mark.parametrize("value", [[CONTENT], []])
    def test_duplicate_required_argument(self, value):
        """同一调用内的异值或空值覆盖只标记第二对键值，独立调用互不影响。"""
        tools = [{"function": {"name": "shell", "parameters": {"required": ["command"]}}}]
        first = [KEY, COMMAND, END_KEY, VALUE, TEXT, END_VALUE]
        second = [KEY, COMMAND, END_KEY, VALUE, *value, END_VALUE]
        tokens = [OPEN, SHELL, *first, *second, CLOSE]
        assert inspect(tokens, tools=tools).errors == [(9, len(tokens), "duplicate_conflicting_value", "request")]
        assert not inspect([OPEN, SHELL, *first, CLOSE, OPEN, SHELL, *second, CLOSE], tools=tools).errors

    def test_mixed_duplicate_keys(self):
        """必填键每次覆盖都与首值比较，缺少其他必填键时优先标记整块。"""
        first = [KEY, BODY, END_KEY, VALUE, TEXT, END_VALUE]
        second = [KEY, BODY, END_KEY, VALUE, CONTENT, END_VALUE]
        tokens = [OPEN, API, *first, *second, *first, CLOSE]
        tools = [{"name": "api_fetch", "input_schema": {"required": ["body"]}}]
        assert inspect(tokens, tools=tools).errors == [
            (9, 15, "duplicate_conflicting_value", "request"),
            (15, 21, "duplicate_identical_value", "request"),
        ]
        tools[0]["input_schema"]["required"].append("url")
        assert inspect(tokens, tools=tools).errors == [(1, 22, "missing_required", "request")]

    def test_uncertain_duplicate_argument(self):
        """可选、带默认值或声明有歧义的参数不扩大屏蔽范围。"""
        first = [KEY, COMMAND, END_KEY, VALUE, TEXT, END_VALUE]
        second = [KEY, COMMAND, END_KEY, VALUE, CONTENT, END_VALUE]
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


def loss_config(mode, chunk=False):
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


def run_loss(mode, chunk=False):
    config = loss_config(mode, chunk)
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


class TestToolDistillation:
    """覆盖转换、混合任务打包、填充、梯度及关闭开关。"""

    def test_training_alignment(self):
        """经过真实分段、移位及重排，未开启检测的样本与 padding 保持空标记。"""
        ids = [TEXT, OPEN, AGENT, CLOSE]
        trace = dict(
            input_ids=ids,
            labels=[-100, *ids[1:]],
            logprobs=[0.0] * 4,
            prompt_ids=ids[:1],
            response_ids=ids[1:],
            response_model_steps=[0] * 3,
            request_ids=["request"],
            routed_experts=None,
            finish_reason="stop",
            tool_turns=[ToolTurn.from_tools(1, 4, "request", TOOLS, False)],
        )
        source = RolloutState(message=[], session_id=1, extra_fields={"origin_data_source": "tb"})
        segments = materialize_training_segments(
            source, [trace], score=1.0, terminal="Complete", pack=8, tool_detector=GLMToolDetector(Tokenizer())
        )
        assert isinstance(segments, list)
        other = segments[0].model_copy(update={"extra_fields": {"origin_data_source": "other"}})
        model = Qwen3Dense4BConfig()
        config = DistillationConfig(
            loss_config=loss_config("audit"),
            teachers=[TrainTeacherConfig(name="teacher", model_path="/unused", model_cfg=model)],
            data_source_teacher_map={"tb": "teacher", "other": "teacher"},
        )
        batch = TrainBatch(
            [segments[0], other],
            RankPlan((0, 1), ()),
            {"use_3d_position_ids": False, "has_routed_experts": False, "pack_loss_keys": []},
            DistillationTrainerAdapter(config),
            pack_max_length=8,
            model_cfg=model,
            teacher_loss_keys=["teacher_indices", "tool_protocol"],
            distillation_config=config,
        )
        batch.set_advantages([0.0, 0.0])
        data = batch.materialize((1, 0)).full_data
        assert data["shifted_labels"].tolist() == [[OPEN, AGENT, CLOSE] * 2 + [-100, -100]]
        assert data["tool_protocol"].tolist() == [[[-1, -1]] * 3 + [[1, -1], [1, -1], [1, CLOSE]] + [[-1, -1]] * 2]
        assert batch.materialize(()).full_data["tool_protocol"].eq(-1).all()
        task = SimpleNamespace(agent_loop_config=SimpleNamespace(mode="train", audit_glm_tools=False))
        trainer = SimpleNamespace(
            train_worker_cfg=SimpleNamespace(loss_cfg=config.loss_config, model_cfg=model),
            agent_loop_manager_cfg=SimpleNamespace(tasks=[task]),
        )
        with pytest.raises(ValueError, match="audit_glm_tools"):
            config.validate_trainer(trainer)
        task.agent_loop_config.audit_glm_tools = True
        config.validate_trainer(trainer)
        adapter = DistillationTrainerAdapter(config)
        _, _, metrics = run_loss("audit")
        summary = adapter.metric_scalars([metrics, metrics])
        assert summary["distillation/reduced_tool_audited_tokens"] == 10
        assert summary["distillation/reduced_tool_teacher_error_tokens"] == 4
        assert summary["distillation/reduced_topk_opd_loss"] == metrics["reduced_topk_opd_loss"]
        with pytest.raises(ValueError, match="training sequence"):
            adapter.rollout_teacher_targets(segments[0], shifted_labels=[OPEN, AGENT])

    @pytest.mark.parametrize("chunk", [False, True])
    def test_audit_only(self, chunk):
        """仅审计时损失和梯度保持一致，忽略位与并列最高概率不会误报。"""
        baseline, original, _ = run_loss("off", chunk)
        loss, grad, metrics = run_loss("audit", chunk)
        assert torch.equal(loss, baseline) and torch.equal(grad, original)
        assert metrics["reduced_tool_student_error_tokens"] == 2
        assert metrics["reduced_tool_teacher_error_tokens"] == 2
        assert metrics["reduced_tool_forbidden_close_positions"] == 4
        assert metrics["reduced_tool_audited_tokens"] == 5

    @pytest.mark.parametrize("chunk", [False, True])
    def test_student_mask(self, chunk):
        """学生出错的区间清零，保留教师单独偏好非法动作的位置及原规约分母。"""
        baseline, original, _ = run_loss("off", chunk)
        loss, grad, metrics = run_loss("student_mask", chunk)
        assert original[[0, 4]].abs().sum(dim=-1).gt(0).all()
        assert grad[[0, 3, 4]].eq(0).all()
        assert torch.equal(grad[[1, 2, 5]], original[[1, 2, 5]])
        assert 0 < loss < baseline
        assert metrics["reduced_topk_opd_loss"] == pytest.approx(loss.item())
        assert metrics["reduced_tool_student_error_tokens"] == 2

    def test_reject_misalignment(self):
        """非直接蒸馏配方不能误开规则。"""
        with pytest.raises(ValueError, match="pure direct"):
            DistillationLossConfig(policy_loss_cfg={}, tool_protocol_mode="audit")
