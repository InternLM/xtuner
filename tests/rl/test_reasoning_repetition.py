"""推理复读检测与 Teacher 只读审计。

TestReasoningRepetition
    test_mask_and_reset
    test_boundaries
    test_audit_multiple_runs
    test_unaligned_response
    test_mask_uses_remaining_labels
    test_word_policy
    test_disabled_words
    test_explicit_words
    test_word_boundaries
    test_incomplete_neighbor
    test_word_config
TestRepetitionAudit
    test_packed_audit
    test_rollout_teacher_alignment
    test_configuration
"""

from types import SimpleNamespace

import pytest
import torch

from xtuner.v1.data_proto.rl_data import RolloutState, Status, TeacherTargets
from xtuner.v1.model import Qwen3Dense4BConfig
from xtuner.v1.rl.agent_loop import SingleTurnAgentLoopConfig
from xtuner.v1.rl.distillation import (
    DistillationConfig,
    DistillationTrainerAdapter,
    RolloutTeacherConfig,
    TrainTeacherConfig,
)
from xtuner.v1.rl.loss import DistillationLossConfig, DistillationLossContext
from xtuner.v1.rl.repetition import ReasoningRepetitionConfig
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch


THINK, END, TOOL, WORD, SPACED, DOT, EXIT, TEXT = range(8)
WAIT, SPACE_WAIT, WAIT_START, WAIT_END, OKAY, HAN, DIGIT, JOINED, UNDER, HMM_START, HMM_END = range(8, 19)


class Tokenizer:
    pieces = ["<think>", "</think>", "<tool_call>", "Hmm", " hmm", "。", " exit", "text"]
    pieces += ["Wait", " WAIT", " wa", "it", " Okay", "嗯", " 1", " Wait.", "_", "H", "MM"]

    def get_vocab(self):
        return {piece: index for index, piece in enumerate(self.pieces)}

    def decode(self, ids, **kwargs):
        return "".join(self.pieces[index] for index in ids)


def sample(response, prompt=(TEXT, THINK), ignored=()):
    ids = [*prompt, *response]
    state = RolloutState(
        message=[],
        prompt_ids=list(prompt),
        response_ids=response,
        response_model_steps=[0] * len(response),
        status=Status.COMPLETED,
        extra_fields={"origin_data_source": "test"},
    )
    labels = [-100] * len(prompt) + [token if index not in ignored else -100 for index, token in enumerate(response)]
    state.set_training_fields(input_ids=ids, labels=labels, logprobs=[-0.5] * len(ids))
    return state


def loss_config(margin=None, chunk=False):
    return DistillationLossConfig(
        policy_loss_cfg={"loss_type": "vanilla"},
        loss_mode="reverse",
        use_policy_gradient=False,
        skip_unused_old_logprobs=True,
        top_k=2,
        mode="chunk" if chunk else "eager",
        chunk_size=3 if chunk else None,
        repetition_audit_margin=margin,
    )


class TestReasoningRepetition:
    """只在同一有效推理区间内屏蔽首词之后的重复部分。"""

    def test_word_policy(self):
        """词表只匹配指定词，通用模式识别多段，按完整词保留首词并审计后续词首。"""
        response = [WAIT_START, WAIT_END, DOT, WAIT, SPACE_WAIT, WAIT_START, WAIT_END, DOT] + [OKAY] * 4 + [END]
        state = sample(response)
        ReasoningRepetitionConfig(mode="mask", min_count=4, words=["wAit"]).build(Tokenizer()).apply(state)
        assert state.labels == [-100, -100, WAIT_START, WAIT_END] + [-100] * 5 + response[7:]
        assert state.train_meta.supervised_tokens == len(response) - 5
        audit = sample(response)
        ReasoningRepetitionConfig(min_count=4, words="all").build(Tokenizer()).apply(audit)
        stats = audit.extra_fields["reasoning_repetition"]
        assert stats["word_positions"] == [5, 6, 7, 11, 12, 13]
        assert stats["runs"] == 2 and stats["candidate_tokens"] == 8
        assert audit.labels[2:] == response

    @pytest.mark.parametrize("mode", ["audit", "mask"])
    def test_disabled_words(self, mode):
        """未设置或显式禁用词表时无需分词器，不修改监督也不生成审计。"""
        for config in (ReasoningRepetitionConfig(mode=mode), ReasoningRepetitionConfig(mode=mode, words=None)):
            response = [WORD] + [SPACED] * 7 + [END]
            state = sample(response)
            config.build(None).apply(state)
            assert state.labels[2:] == response and state.train_meta.supervised_tokens == len(response)
            assert "reasoning_repetition" not in state.extra_fields

    def test_explicit_words(self):
        """两个指定词分别计数，达到八次后回溯至首词末尾，保留退出和其他词。"""
        tokenizer = Tokenizer()
        maybe = len(tokenizer.pieces)
        tokenizer.pieces = [*tokenizer.pieces, " Maybe", " MAYBE"]
        tail = [DOT, EXIT] + [SPACED, maybe] * 8 + [OKAY] * 8 + [END]
        state = sample([maybe] + [DOT, maybe + 1] * 7 + tail)
        config = ReasoningRepetitionConfig(mode="mask", words=("hmm", "maybe"))
        config.build(tokenizer).apply(state)
        assert state.labels[2:] == [maybe] + [-100] * 14 + tail
        assert state.extra_fields["reasoning_repetition"]["runs"] == 1

    @pytest.mark.parametrize(
        "response, ignored, masked",
        [
            ([HAN, DOT, HAN, DOT, HAN, DOT, END], [], 4),
            ([HMM_START, HMM_END, DOT, WORD, SPACED, END], [], 3),
            ([WAIT, SPACE_WAIT, SPACE_WAIT, END] + [OKAY] * 5, [], 2),
            ([WAIT, SPACE_WAIT, SPACE_WAIT, TOOL] + [OKAY] * 5, [], 2),
            ([SPACE_WAIT, OKAY] * 8, [], 0),
            ([SPACE_WAIT] * 5 + [END], [2], 0),
            ([SPACE_WAIT, SPACE_WAIT, SPACE_WAIT, WAIT_END, DOT], [], 0),
            ([SPACE_WAIT, UNDER, DIGIT] * 4, [], 0),
            ([DIGIT] * 8 + [DOT] * 8, [], 0),
            ([JOINED] * 4, [], 0),
        ],
    )
    def test_word_boundaries(self, response, ignored, masked):
        """不拼接不同词、代码标识符、数字或跨界片段，词与退出标点共享 Token 时跳过。"""
        state = sample(response, ignored=ignored)
        ReasoningRepetitionConfig(mode="mask", words="all", min_count=3).build(Tokenizer()).apply(state)
        assert state.extra_fields["reasoning_repetition"]["masked_tokens"] == masked

    def test_incomplete_neighbor(self):
        """前导空格可独立证明词界，紧邻不完整字节且没有空格时仍跳过。"""
        tokenizer = Tokenizer()
        tokenizer.pieces = [*tokenizer.pieces, "\ufffd"]
        partial = len(tokenizer.pieces) - 1
        detector = ReasoningRepetitionConfig(mode="mask", words="all").build(tokenizer)
        for first, masked in [(SPACED, 7), (WORD, 0)]:
            state = sample([partial, first] + [SPACED] * 7 + [END])
            detector.apply(state)
            assert state.extra_fields["reasoning_repetition"]["masked_tokens"] == masked

    @pytest.mark.parametrize("words", [(), ("",), ("two words",), ("a1",), "hmm"])
    def test_word_config(self, words):
        """拒绝空词表、短语、非字母词及误传的单个字符串。"""
        with pytest.raises(ValueError):
            ReasoningRepetitionConfig(words=words)

    def test_mask_and_reset(self):
        """保留首词、退出、正文、工具和原有忽略位，重采前清除审计。"""
        response = [WORD] + [DOT, SPACED] * 7 + [DOT, EXIT, END] + [SPACED] * 8 + [TOOL] + [SPACED] * 8
        state = sample(response, ignored=[16])
        detector = ReasoningRepetitionConfig(mode="mask", words=("hmm",)).build(Tokenizer())
        detector.apply(state)
        detector.apply(state)
        state.validate_training()
        assert state.labels == [-100, -100, WORD] + [-100] * 14 + [DOT, -100] + response[17:]
        assert state.train_meta.supervised_tokens == len(response) - 15
        assert state.train_meta.prompt_length == 2
        assert state.extra_fields["reasoning_repetition"]["masked_tokens"] == 14
        assert state.response_ids == response and state.logprobs == [-0.5] * (len(response) + 2)
        state.reset_response()
        assert "reasoning_repetition" not in state.extra_fields

    @pytest.mark.parametrize(
        "response, ignored",
        [
            ([THINK] + [SPACED] * 7 + [END], []),
            ([SPACED] * 8, []),
            ([THINK] + [WORD] * 8 + [END], []),
            ([THINK] + [SPACED] * 9 + [END], [5]),
            ([THINK] + [SPACED] * 8 + [END], list(range(10))),
            ([THINK] + [SPACED] * 4 + [END] + [SPACED] * 8, []),
            ([TOOL, THINK] + [SPACED] * 8 + [END], []),
        ],
    )
    def test_boundaries(self, response, ignored):
        """不跨忽略位、调用、正文或阈值边界，不处理没有推理证据的片段。"""
        state = sample(response, prompt=[TEXT], ignored=ignored)
        before = state.labels.copy()
        ReasoningRepetitionConfig(mode="mask", words=("hmm",)).build(Tokenizer()).apply(state)
        assert state.labels == before
        assert state.extra_fields["reasoning_repetition"]["runs"] == 0

    def test_audit_multiple_runs(self):
        """前缀里已有推理开头、生成中显式开头及有结束符的多轮推理均可审计。"""
        response = [SPACED] * 8 + [END, TEXT, THINK] + [SPACED] * 8 + [EXIT] + [SPACED] * 8
        state = sample(response, prompt=[TEXT], ignored=[9])
        before = state.labels.copy()
        ReasoningRepetitionConfig(words=("hmm",)).build(Tokenizer()).apply(state)
        assert state.labels == before
        stats = state.extra_fields["reasoning_repetition"]
        assert stats["runs"] == 3 and stats["masked_tokens"] == 0 and stats["candidate_tokens"] == 21
        assert stats["word_positions"] == [*range(2, 9), *range(13, 20), *range(22, 29)]

    def test_unaligned_response(self):
        """无法从完整序列定位回复时只记跳过，不屏蔽任何标签。"""
        state = sample([SPACED] * 8)
        state.response_ids[0] = TEXT
        before = state.labels.copy()
        ReasoningRepetitionConfig(mode="mask", words=("hmm",)).build(Tokenizer()).apply(state)
        assert state.labels == before
        assert state.extra_fields["reasoning_repetition"]["skipped_segments"] == 1

    def test_mask_uses_remaining_labels(self):
        """复用原有归一化，首词和退出仍有梯度，已有忽略位及重复尾部没有直接梯度。"""
        state = sample([WORD] + [DOT, SPACED] * 7 + [EXIT, END])
        ReasoningRepetitionConfig(mode="mask", words=("hmm",)).build(Tokenizer()).apply(state)
        length = len(state.labels) - 1
        context = loss_config().build(
            {
                "shifted_labels": torch.tensor([state.labels[1:]]),
                "advantages": torch.zeros(1, length),
                "target_token_ids": torch.tensor([[[SPACED, EXIT]] * length]),
                "teacher_logprobs": torch.tensor([[[0.7, 0.1]] * length]).log(),
            },
            device="cpu",
        )
        DistillationLossContext.build_batches([context])
        hidden = torch.zeros((1, length, 8), requires_grad=True)
        loss, _ = context.forward(hidden, torch.eye(8, requires_grad=True))
        loss.backward()
        assert context.loss_kwargs.global_grad_tokens.item() == state.train_meta.supervised_tokens == 3
        assert hidden.grad[0].abs().sum(-1).nonzero().flatten().tolist() == [1, length - 2, length - 1]


class TestRepetitionAudit:
    """比较同前缀的 Teacher 和 Student 概率，审计不参与梯度。"""

    @pytest.mark.parametrize("chunk", [False, True])
    def test_packed_audit(self, chunk):
        """混合任务、补齐和分块不改变位置，Top-K 缺失和并列首选单独处理。"""
        state = sample([WORD] + [SPACED] * 7 + [EXIT, END])
        ReasoningRepetitionConfig(words=("hmm",)).build(Tokenizer()).apply(state)
        model = Qwen3Dense4BConfig()

        def run(margin):
            config = DistillationConfig(
                loss_config=loss_config(margin, chunk),
                teachers=[TrainTeacherConfig(name="teacher", model_path="/unused", model_cfg=model)],
                data_source_teacher_map={"test": "teacher"},
            )
            keys = ["teacher_indices"] + (["repetition_words"] if margin is not None else [])
            batch = TrainBatch(
                [state, sample([SPACED] * 8, prompt=[TEXT])],
                RankPlan((0, 1), ()),
                {"use_3d_position_ids": False, "has_routed_experts": False, "pack_loss_keys": []},
                DistillationTrainerAdapter(config),
                pack_max_length=21,
                model_cfg=model,
                teacher_loss_keys=keys,
                distillation_config=config,
            )
            batch.set_advantages([0.0, 0.0])
            data = batch.materialize((1, 0)).full_data
            if margin is not None:
                assert not batch.materialize(()).full_data["repetition_words"].any()
                assert data["repetition_words"][0].nonzero().flatten().tolist() == list(range(10, 17))
            targets = torch.tensor([[[EXIT, SPACED]] * 21])
            probs = torch.tensor([[[0.1, 0.7]] * 21])
            targets[0, 10, 1] = TEXT
            probs[0, 11] = torch.tensor([0.4, 0.4])
            probs[0, 12] = torch.tensor([0.7, 0.05])
            data.update(teacher_logprobs=probs.log(), target_token_ids=targets)
            context = config.loss_config.build(data, device="cpu")
            DistillationLossContext.build_batches([context])
            hidden = torch.zeros((1, 21, 8), requires_grad=True)
            loss, (_, info) = context.forward(hidden, torch.eye(8, requires_grad=True))
            loss.backward()
            return loss.detach(), hidden.grad, config.loss_config.finalize_metrics(info.get(), "cpu")

        baseline, baseline_grad, original = run(None)
        loss, grad, audit = run(0.01)
        assert torch.equal(loss, baseline) and torch.equal(grad, baseline_grad)
        assert all(audit[key] == value for key, value in original.items())
        assert audit["reduced_repetition_words"] == 7
        assert audit["reduced_repetition_in_topk"] == 6
        assert audit["reduced_repetition_top1"] == audit["reduced_repetition_top1_higher"] == 4
        assert audit["reduced_repetition_lower"] == 1

    def test_rollout_teacher_alignment(self):
        """打分后的局部屏蔽保持首监督位置、Teacher 后缀长度和原始坐标。"""
        state = sample([WORD] + [SPACED] * 7 + [EXIT])
        state.teacher_targets = TeacherTargets(kind="topk", tokens=[[SPACED, EXIT]] * 9, logprobs=[[-0.4, -1.5]] * 9)
        ReasoningRepetitionConfig(mode="mask", words=("hmm",)).build(Tokenizer()).apply(state)
        adapter = DistillationTrainerAdapter(
            DistillationConfig(
                loss_config=loss_config(),
                teachers=[RolloutTeacherConfig(name="teacher", endpoints=["http://unused"])],
                data_source_teacher_map={"test": "teacher"},
            )
        )
        fields = adapter.rollout_teacher_targets(state, shifted_labels=state.labels[1:])
        assert fields["teacher_logprobs"].shape == (1, 10, 2)
        assert state.labels == [-100, -100, WORD] + [-100] * 7 + [EXIT]

    def test_configuration(self):
        """默认关闭，不能在仅有 mask 任务或无 Top-K 时声称已启用教师审计。"""
        loop = SingleTurnAgentLoopConfig(hf_checkpoint="unused")
        assert loop.reasoning_repetition is None and loss_config().repetition_audit_margin is None
        with pytest.raises(ValueError, match="top_k"):
            DistillationLossConfig(policy_loss_cfg={}, repetition_audit_margin=0.01)
        config = DistillationConfig(
            loss_config=loss_config(0.01),
            teachers=[RolloutTeacherConfig(name="teacher", endpoints=["http://unused"])],
            data_source_teacher_map={"test": "teacher"},
        )
        trainer = SimpleNamespace(
            train_worker_cfg=SimpleNamespace(loss_cfg=config.loss_config, model_cfg=None),
            agent_loop_manager_cfg=SimpleNamespace(tasks=[SimpleNamespace(agent_loop_config=loop)]),
        )
        loop.reasoning_repetition = ReasoningRepetitionConfig(mode="mask", words=("hmm",))
        with pytest.raises(ValueError, match="reasoning_repetition"):
            config.validate_trainer(trainer)
        loop.reasoning_repetition = ReasoningRepetitionConfig(mode="audit", words=None)
        with pytest.raises(ValueError, match="words"):
            config.validate_trainer(trainer)
        loop.reasoning_repetition = ReasoningRepetitionConfig(words=("hmm",))
        config.validate_trainer(trainer)
