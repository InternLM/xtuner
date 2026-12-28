"""推理复读检测和局部屏蔽。

TestReasoningRepetition
    test_configuration
    test_invalid_configuration
    test_truncated_reasoning
    test_stale_prefix
    test_ignored_suffix
    test_word_policy
    test_explicit_words
    test_word_boundaries
    test_incomplete_neighbor
    test_mask
    test_audit_multiple_runs
    test_unaligned_response
    test_mask_uses_remaining_labels
    test_rollout_teacher_alignment
"""

import pytest
import torch

from xtuner.v1.data_proto.messages.qwen35_chat import qwen35_tokenize_fn_fastspeed
from xtuner.v1.data_proto.rl_data import RolloutState, Status, TeacherTargets, calculate_group_effective_response_masks
from xtuner.v1.rl.agent_loop import SingleTurnAgentLoopConfig
from xtuner.v1.rl.distillation import DistillationConfig, DistillationTrainerAdapter, RolloutTeacherConfig
from xtuner.v1.rl.loss import DistillationLossConfig, DistillationLossContext
from xtuner.v1.rl.repetition import ReasoningRepetitionConfig


THINK, END, TOOL, WORD, SPACED, DOT, EXIT, TEXT = range(8)
WAIT, SPACE_WAIT, WAIT_START, WAIT_END, OKAY, HAN, DIGIT, JOINED, UNDER, HMM_START, HMM_END = range(8, 19)
NEWLINE, BLANK, PREFIX, STAND, SPACED_STAND, ING = range(19, 25)


class Tokenizer:
    pieces = ["<think>", "</think>", "<tool_call>", "Hmm", " hmm", "。", " exit", "text"]
    pieces += ["Wait", " WAIT", " wa", "it", " Okay", "嗯", " 1", " Wait.", "_", "H", "MM"]
    pieces += ["\n", " \t", "under", "stand", " stand", "ing"]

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


def loss_config():
    return DistillationLossConfig(
        policy_loss_cfg={"loss_type": "vanilla"},
        loss_mode="reverse",
        use_policy_gradient=False,
        skip_unused_old_logprobs=True,
        top_k=2,
    )


class TestReasoningRepetition:
    """只在同一有效推理区间内屏蔽首词之后的重复部分。"""

    def test_configuration(self):
        """任务默认关闭，显式设置词表后默认只统计，忽略大小写并去重。"""
        assert SingleTurnAgentLoopConfig(hf_checkpoint="unused").reasoning_repetition is None
        config = ReasoningRepetitionConfig(words=["Hmm", "hMM", "Maybe"])
        assert config.words == ("hmm", "maybe") and config.mode == "audit" and config.min_count == 8

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"words": "all", "min_count": 1}]
        + [{"words": value} for value in (None, (), ("",), ("two words",), ("a1",), "hmm")],
    )
    def test_invalid_configuration(self, kwargs):
        """拒绝缺失或非法词表以及过小的重复阈值。"""
        with pytest.raises(ValueError):
            ReasoningRepetitionConfig(**kwargs)

    @pytest.mark.parametrize(
        "prompt, masked",
        [
            ([TEXT, THINK], 7),
            ([TEXT, THINK, NEWLINE], 7),
            ([THINK, BLANK, NEWLINE], 7),
            ([END, NEWLINE], 0),
            ([THINK, TEXT, NEWLINE], 0),
            ([THINK, TOOL, NEWLINE], 0),
            ([BLANK, NEWLINE], 0),
        ],
    )
    def test_truncated_reasoning(self, prompt, masked):
        """未生成闭合符时，允许 Qwen3.5 模板在推理起始符后插入纯空白。"""
        rendered, _ = qwen35_tokenize_fn_fastspeed(
            [{"role": "user", "content": "test"}],
            add_generation_prompt=True,
            enable_thinking=True,
            return_labels=False,
        )
        assert rendered.endswith(Tokenizer().decode([THINK, NEWLINE]))
        state = sample([WORD] + [SPACED] * 7, prompt=prompt)
        stats = ReasoningRepetitionConfig(mode="mask", words=("hmm",)).build(Tokenizer()).apply(state)
        assert stats["masked_tokens"] == masked
        assert state.labels[len(prompt) :].tolist() == [WORD] + ([-100] if masked else [SPACED]) * 7

    @pytest.mark.parametrize("count", [7, 8])
    def test_stale_prefix(self, count):
        """过期掩码切开 understand 后，残留的 stand 不计入右侧完整单词。"""
        response = [PREFIX, STAND] + [SPACED_STAND] * count + [END]
        state = sample(response)
        state.response_model_steps = [0] + [1] * (len(response) - 1)
        mask = calculate_group_effective_response_masks([state], current_train_step=2, token_stale_threshold=1)[0]
        assert mask is not None
        state.apply_response_mask(mask)
        stats = ReasoningRepetitionConfig(mode="mask", words=("stand",)).build(Tokenizer()).apply(state)
        assert stats["masked_tokens"] == (7 if count == 8 else 0)
        tail = ([-100] if count == 8 else [SPACED_STAND]) * (count - 1)
        assert state.labels[2:].tolist() == [-100, STAND, SPACED_STAND] + tail + [END]

    @pytest.mark.parametrize("count", [7, 8])
    def test_ignored_suffix(self, count):
        """忽略 standing 的结尾时，残缺词不计数且不影响左侧完整重复。"""
        state = sample([STAND] + [SPACED_STAND] * count + [ING, END], ignored=[count + 1])
        stats = ReasoningRepetitionConfig(mode="mask", words=("stand",)).build(Tokenizer()).apply(state)
        assert stats["masked_tokens"] == (7 if count == 8 else 0)
        tail = ([-100] if count == 8 else [SPACED_STAND]) * (count - 1)
        assert state.labels[2:].tolist() == [STAND] + tail + [SPACED_STAND, -100, END]

    def test_word_policy(self):
        """按完整多 Token 单词保留首词，通用审计匹配额外词且不修改样本。"""
        response = [WAIT_START, WAIT_END, DOT, WAIT, SPACE_WAIT, WAIT_START, WAIT_END, DOT] + [OKAY] * 4 + [END]
        state = sample(response)
        ReasoningRepetitionConfig(mode="mask", min_count=4, words=["wAit"]).build(Tokenizer()).apply(state)
        assert state.labels.tolist() == [-100, -100, WAIT_START, WAIT_END] + [-100] * 5 + response[7:]
        assert state.train_meta.supervised_tokens == len(response) - 5
        audit = sample(response)
        stats = ReasoningRepetitionConfig(min_count=4, words="all").build(Tokenizer()).apply(audit)
        assert stats["runs"] == 2 and stats["candidate_tokens"] == 8
        assert audit.labels[2:].tolist() == response and audit.extra_fields == {"origin_data_source": "test"}

    def test_explicit_words(self):
        """两个指定词分别计数，达到八次后回溯至首词末尾，保留退出和其他词。"""
        tokenizer = Tokenizer()
        maybe = len(tokenizer.pieces)
        tokenizer.pieces = [*tokenizer.pieces, " Maybe", " MAYBE"]
        tail = [DOT, EXIT] + [SPACED, maybe] * 8 + [OKAY] * 8 + [END]
        state = sample([maybe] + [DOT, maybe + 1] * 7 + tail)
        stats = ReasoningRepetitionConfig(mode="mask", words=("hmm", "maybe")).build(tokenizer).apply(state)
        assert state.labels[2:].tolist() == [maybe] + [-100] * 14 + tail
        assert stats["runs"] == 1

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
            ([THINK] + [SPACED] * 3 + [END], list(range(5)), 0),
            ([TOOL, THINK] + [SPACED] * 3 + [END], [], 0),
        ],
    )
    def test_word_boundaries(self, response, ignored, masked):
        """不拼接不同词、代码标识符、数字或跨界片段，词与退出标点共享 Token 时跳过。"""
        state = sample(response, ignored=ignored)
        stats = ReasoningRepetitionConfig(mode="mask", words="all", min_count=3).build(Tokenizer()).apply(state)
        assert stats["masked_tokens"] == masked

    def test_incomplete_neighbor(self):
        """前导空格可独立证明词界，紧邻不完整字节且没有空格时仍跳过。"""
        tokenizer = Tokenizer()
        tokenizer.pieces = [*tokenizer.pieces, "\ufffd"]
        partial = len(tokenizer.pieces) - 1
        detector = ReasoningRepetitionConfig(mode="mask", words="all").build(tokenizer)
        for first, masked in [(SPACED, 7), (WORD, 0)]:
            state = sample([partial, first] + [SPACED] * 7 + [END])
            assert detector.apply(state)["masked_tokens"] == masked

    def test_mask(self):
        """保留首词、退出、正文、工具和原有忽略位，重复执行不会再次计入。"""
        response = [WORD] + [DOT, SPACED] * 7 + [DOT, EXIT, END] + [SPACED] * 8 + [TOOL] + [SPACED] * 8
        state = sample(response, ignored=[16])
        detector = ReasoningRepetitionConfig(mode="mask", words=("hmm",)).build(Tokenizer())
        stats = detector.apply(state)
        assert detector.apply(state)["masked_tokens"] == 0
        state.validate_training()
        assert state.labels.tolist() == [-100, -100, WORD] + [-100] * 14 + [DOT, -100] + response[17:]
        assert state.train_meta.supervised_tokens == len(response) - 15
        assert state.train_meta.prompt_length == 2
        assert stats == {"segments": 1, "skipped_segments": 0, "runs": 1, "candidate_tokens": 14, "masked_tokens": 14}
        assert state.response_ids.tolist() == response and state.logprobs.tolist() == [-0.5] * (len(response) + 2)
        assert state.extra_fields == {"origin_data_source": "test"}

    def test_audit_multiple_runs(self):
        """生成中显式开头及有结束符的多轮推理均可审计。"""
        response = [SPACED] * 8 + [END, TEXT, THINK] + [SPACED] * 8 + [EXIT] + [SPACED] * 8
        state = sample(response, prompt=[TEXT], ignored=[9])
        before = state.labels.tolist()
        stats = ReasoningRepetitionConfig(words=("hmm",)).build(Tokenizer()).apply(state)
        assert state.labels.tolist() == before
        assert stats["runs"] == 3 and stats["masked_tokens"] == 0 and stats["candidate_tokens"] == 21

    def test_unaligned_response(self):
        """无法从完整序列定位回复时只记跳过，不屏蔽任何标签。"""
        state = sample([SPACED] * 8)
        state.response_ids[0] = TEXT
        before = state.labels.tolist()
        stats = ReasoningRepetitionConfig(mode="mask", words=("hmm",)).build(Tokenizer()).apply(state)
        assert state.labels.tolist() == before
        assert stats["skipped_segments"] == 1

    def test_mask_uses_remaining_labels(self):
        """复用原有归一化，首词和退出仍有梯度，已有忽略位及重复尾部没有直接梯度。"""
        state = sample([WORD] + [DOT, SPACED] * 7 + [EXIT, END])
        ReasoningRepetitionConfig(mode="mask", words=("hmm",)).build(Tokenizer()).apply(state)
        length = len(state.labels) - 1
        context = loss_config().build(
            {
                "shifted_labels": torch.tensor([state.labels[1:].tolist()]),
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
        assert state.labels.tolist() == [-100, -100, WORD] + [-100] * 7 + [EXIT]
