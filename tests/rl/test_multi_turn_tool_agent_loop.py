"""Behavior tests for MultiTurnToolAgentLoop.

TestToolCallParsing
    - test_parse_glm_tool_call
    - test_parse_glm_tool_call_returns_none_without_call
    - test_parse_qwen_tool_call
    - test_parse_qwen_tool_call_returns_none_for_invalid_json
TestMultiTurnExecution
    - test_multi_turn_text_tool_assembles_training_fields_and_closes_executor
    - test_default_config_runs_per_sample_judger_when_batch_judge_disabled
    - test_stop_token_only_generation_fails_cleanly
    - test_text_only_checkpoint_without_vision_processor_runs_text_tools
    - test_turn_state_sample_params_follow_public_entry_contract
TestMultimodalToolImages
    - test_image_tool_expands_train_tokens_and_aligns_with_train_batch
    - test_image_tool_merges_ray_object_ref_pixel_values
TestTurnAndTokenGuards
    - test_strict_think_ignores_unclosed_think_and_truncates_after_tool_end
    - test_max_total_tokens_clips_turn_budget_and_rejects_overflow
    - test_exhausting_max_turns_with_tool_call_marks_sample_failed
    - test_force_tool_calls_injects_when_model_emits_no_call
"""

from __future__ import annotations

import asyncio
import base64
import io
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from PIL import Image

from xtuner.v1.data_proto.rl_data import RolloutState, SampleParams, Status
from xtuner.v1.rl.agent_loop.multi_turn_tool_agent_loop import (
    MultiTurnToolAgentLoopConfig,
    ToolExecutorFactory,
    ToolResult,
    parse_qwen_tool_call,
    parse_tool_call,
)
from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import TrainBatch


def _make_png_data_uri(color: tuple[int, int, int] = (255, 0, 0)) -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=color).save(buf, format="PNG")
    payload = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{payload}"


class _FakeTokenizer:
    """Minimal byte-level + special-token tokenizer matching GLM/Qwen control
    tokens."""

    _SPECIALS = (
        "<|observation|>",
        "<|im_end|>",
        "<|im_start|>",
        "<|assistant|>",
        "<|begin_of_image|>",
        "<|end_of_image|>",
        "<|image|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<tool_response>",
        "</tool_response>",
        "<tool_call>",
        "</tool_call>",
        "<think>",
        "</think>",
    )

    def __init__(self) -> None:
        self._tok2id = {tok: 1000 + i for i, tok in enumerate(self._SPECIALS)}
        self._id2tok = {v: k for k, v in self._tok2id.items()}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._tok2id[token]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for tok in self._SPECIALS:
                if text.startswith(tok, i):
                    ids.append(self._tok2id[tok])
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(ord(text[i]))
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        parts: list[str] = []
        for idx in ids:
            if idx in self._id2tok:
                if not skip_special_tokens:
                    parts.append(self._id2tok[idx])
            else:
                parts.append(chr(idx))
        return "".join(parts)


class _FakeImageProcessor:
    merge_size = 2
    size = {"shortest_edge": 4096, "longest_edge": 65536}

    def __call__(self, images, return_tensors: str = "pt", **kwargs) -> dict[str, torch.Tensor]:
        self.kwargs = kwargs
        # grid (1, 2, 4) -> prod=8, merge_unit=4 -> 2 expanded image tokens
        return {
            "pixel_values": torch.ones((1, 8, 3), dtype=torch.float32),
            "image_grid_thw": torch.tensor([[1, 2, 4]], dtype=torch.long),
        }


class _FakeProcessor:
    def __init__(self, image_token_id: int) -> None:
        self.image_token_id = image_token_id
        self.image_processor = _FakeImageProcessor()


class _FakeGenerateHandle:
    def __init__(self, turns: list[tuple[list[int], list[float], str]]) -> None:
        self._turns = list(turns)
        self.seen_states: list[RolloutState] = []

    async def remote(self, state: RolloutState) -> RolloutState:
        self.seen_states.append(state)
        resp_ids, logprobs, finish_reason = self._turns.pop(0)
        out = state.model_copy(deep=False)
        out.response_ids = list(resp_ids)
        out.logprobs = None if logprobs is None else list(logprobs)
        out.status = Status.COMPLETED
        out.finish_reason = finish_reason
        return out


class _FakeRolloutCtl:
    def __init__(self, turns: list[tuple[list[int], list[float], str]]) -> None:
        self.generate = _FakeGenerateHandle(turns)


class _FakeJudger:
    def __init__(self) -> None:
        self.called_rollout_ids: list[int | None] = []

    async def judge(self, state: RolloutState) -> RolloutState:
        self.called_rollout_ids.append(state.rollout_id)
        state.reward = {"score": 1.0}
        return state

    async def batch_judge(self, states: list[RolloutState]) -> list[RolloutState]:
        for state in states:
            self.called_rollout_ids.append(state.rollout_id)
            state.reward = {"score": 1.0}
        return states


class _RecordingToolExecutor:
    def __init__(self, results: dict[str, ToolResult]) -> None:
        self._results = results
        self.calls: list[tuple[str, dict[str, str]]] = []
        self.closed = False

    def call(self, name: str, arguments: dict[str, str]) -> ToolResult:
        self.calls.append((name, dict(arguments)))
        return self._results[name]

    def close(self) -> None:
        self.closed = True


class _TestLoopConfig(MultiTurnToolAgentLoopConfig):
    executor_factory: ToolExecutorFactory

    def build_tool_executor_factory(self) -> ToolExecutorFactory:
        return self.executor_factory


def _build_loop(
    tokenizer: _FakeTokenizer,
    processor: _FakeProcessor | None,
    rollout_ctl: _FakeRolloutCtl,
    executor: _RecordingToolExecutor,
    *,
    judger: _FakeJudger | None = None,
    **cfg_kwargs,
):
    cfg = _TestLoopConfig(
        hf_checkpoint="fake-ckpt",
        sample_params=SampleParams(max_tokens=256),
        executor_factory=lambda _state: executor,
        **cfg_kwargs,
    )
    with (
        patch("xtuner.v1.rl.agent_loop.agent_loop.load_tokenizer", return_value=tokenizer),
        patch("xtuner.v1.rl.agent_loop.agent_loop.load_processor", return_value=processor),
    ):
        return cfg.build_local(rollout_controller=rollout_ctl, judger=judger)


class TestToolCallParsing:
    """GLM 与 Qwen 工具调用公开解析函数的行为测试。"""

    def test_parse_glm_tool_call(self) -> None:
        # 验证 GLM XML 格式工具调用能正确解析函数名与参数字典
        text = "<tool_call>get_page_text<arg_key>page</arg_key><arg_value>3</arg_value></tool_call>"
        assert parse_tool_call(text) == ("get_page_text", {"page": "3"})

    def test_parse_glm_tool_call_returns_none_without_call(self) -> None:
        # 验证无工具调用标记的普通回答返回 None
        assert parse_tool_call("plain answer") is None

    def test_parse_qwen_tool_call(self) -> None:
        # 验证 Qwen JSON 格式工具调用能正确解析函数名与参数
        text = '<tool_call>{"name": "get_doc_meta", "arguments": {"id": 2}}</tool_call>'
        assert parse_qwen_tool_call(text) == ("get_doc_meta", {"id": "2"})

    def test_parse_qwen_tool_call_returns_none_for_invalid_json(self) -> None:
        # 验证非法 JSON 工具调用不会抛异常而是返回 None
        assert parse_qwen_tool_call("<tool_call>{not-json}</tool_call>") is None


class TestMultiTurnExecution:
    """多轮文本工具调用、训练字段组装、打分触发与边界处理的行为测试。"""

    def test_multi_turn_text_tool_assembles_training_fields_and_closes_executor(self) -> None:
        # 验证多轮文本工具调用后 prompt/工具包装位 label 为 -100、生成位受监督且 executor 正常关闭
        tok = _FakeTokenizer()
        proc = _FakeProcessor(image_token_id=tok.convert_tokens_to_ids("<|image|>"))
        turn1_ids = tok.encode(
            "<tool_call>lookup<arg_key>k</arg_key><arg_value>v</arg_value></tool_call><|observation|>"
        )
        turn2_ids = tok.encode("final answer")
        ctl = _FakeRolloutCtl(
            [
                (turn1_ids, [-0.1] * len(turn1_ids), "stop"),
                (turn2_ids, [-0.2] * len(turn2_ids), "stop"),
            ]
        )
        executor = _RecordingToolExecutor({"lookup": ToolResult(text="tool-out")})
        loop = _build_loop(tok, proc, ctl, executor, max_turns=4)

        prompt_ids = tok.encode("hi")
        state = RolloutState(
            message=[],
            prompt_ids=prompt_ids,
            extra_fields={"train_prompt_ids": list(prompt_ids)},
        )
        out = asyncio.run(loop.generate_sample(state))

        assert out.status == Status.COMPLETED
        assert out.response == "final answer"
        assert executor.calls == [("lookup", {"k": "v"})]
        assert executor.closed is True
        assert out.extra_fields["agent_turns"] == 2
        assert out.extra_fields["agent_tool_calls"] == 1
        assert out.input_ids is not None and out.labels is not None and out.logprobs is not None
        assert len(out.input_ids) == len(out.labels) == len(out.logprobs)
        # prompt 段与工具包装段均不计算 loss，模型两轮生成段保留原始 token id
        wrapper_ids = tok.encode("<|observation|><tool_response>tool-out</tool_response><|assistant|><think>")
        turn1_stripped = turn1_ids[:-1]
        assert out.labels == [-100] * len(prompt_ids) + turn1_stripped + [-100] * len(wrapper_ids) + turn2_ids
        assert out.logprobs[
            len(prompt_ids) + len(turn1_stripped) : len(prompt_ids) + len(turn1_stripped) + len(wrapper_ids)
        ] == [0.0] * len(wrapper_ids)

    def test_default_config_runs_per_sample_judger_when_batch_judge_disabled(self) -> None:
        # 验证默认 enable_batch_judge=False 且配置 judger 时，generate_sample 会逐条调用打分
        tok = _FakeTokenizer()
        proc = _FakeProcessor(image_token_id=tok.convert_tokens_to_ids("<|image|>"))
        ans_ids = tok.encode("42")
        ctl = _FakeRolloutCtl([(ans_ids, [-0.1] * len(ans_ids), "stop")])
        executor = _RecordingToolExecutor({})
        judger = _FakeJudger()
        loop = _build_loop(tok, proc, ctl, executor, judger=judger)

        state = RolloutState(message=[], rollout_id=7, prompt_ids=tok.encode("q"))
        out = asyncio.run(loop.generate_sample(state))

        assert out.status == Status.COMPLETED
        assert judger.called_rollout_ids == [7]
        assert out.reward == {"score": 1.0}

    @pytest.mark.parametrize("probabilities", [None, [], [-0.1], [-0.1] * 3, [float("nan")] * 2, [float("inf")] * 2])
    def test_invalid_generation_probabilities_fail(self, probabilities) -> None:
        tok = _FakeTokenizer()
        ctl = _FakeRolloutCtl([(tok.encode("ok"), probabilities, "stop")])
        executor = _RecordingToolExecutor({})
        loop = _build_loop(tok, None, ctl, executor)
        out = asyncio.run(loop.generate_sample(RolloutState(message=[], prompt_ids=tok.encode("q"))))
        assert out.status == Status.FAILED
        assert "logprobs" in out.error_msg
        assert executor.closed

    @pytest.mark.parametrize("reason", ["abort", " ABORTED ", "cancelled", "canceled", "timeout", "error"])
    def test_failed_engine_finish_reason_is_not_a_success(self, reason) -> None:
        tok = _FakeTokenizer()
        ctl = _FakeRolloutCtl([(tok.encode("ok"), [-0.1] * 2, reason)])
        executor = _RecordingToolExecutor({})
        loop = _build_loop(tok, None, ctl, executor)
        out = asyncio.run(loop.generate_sample(RolloutState(message=[], prompt_ids=tok.encode("q"))))
        assert out.status == Status.FAILED
        assert "engine stopped" in out.error_msg
        assert executor.closed

    def test_stop_token_only_generation_fails_cleanly(self) -> None:
        # 验证模型仅输出单个停止符时，剥离后判定为空生成并标记 FAILED
        tok = _FakeTokenizer()
        proc = _FakeProcessor(image_token_id=tok.convert_tokens_to_ids("<|image|>"))
        stop_only = [tok.convert_tokens_to_ids("<|observation|>")]
        ctl = _FakeRolloutCtl([(stop_only, [-0.1], "stop")])
        executor = _RecordingToolExecutor({})
        loop = _build_loop(tok, proc, ctl, executor)

        state = RolloutState(message=[], prompt_ids=tok.encode("q"))
        out = asyncio.run(loop.generate_sample(state))

        assert out.status == Status.FAILED
        assert out.error_msg is not None and "empty generation" in out.error_msg
        assert executor.closed is True

    def test_text_only_checkpoint_without_vision_processor_runs_text_tools(self) -> None:
        # 验证纯文本模型（processor 为 None）可正常初始化并执行纯文本多轮工具调用
        tok = _FakeTokenizer()
        ans_ids = tok.encode("done")
        ctl = _FakeRolloutCtl([(ans_ids, [-0.1] * len(ans_ids), "stop")])
        executor = _RecordingToolExecutor({})
        loop = _build_loop(tok, None, ctl, executor)

        state = RolloutState(message=[], prompt_ids=tok.encode("q"))
        out = asyncio.run(loop.generate_sample(state))

        assert out.status == Status.COMPLETED
        assert out.response == "done"

    @pytest.mark.parametrize("entry", ["generate_sample", "generate_group"])
    @pytest.mark.parametrize(
        "explicit_params",
        [pytest.param(None, id="unset"), pytest.param(SampleParams(max_tokens=32), id="explicit")],
    )
    def test_turn_state_sample_params_follow_public_entry_contract(
        self, entry: str, explicit_params: SampleParams | None
    ) -> None:
        # 验证直接入口继承或覆盖采样配置，group 沿用基类配置，且不改写 loop 参数
        tok = _FakeTokenizer()
        ans_ids = tok.encode("done")
        ctl = _FakeRolloutCtl([(ans_ids, [-0.1] * len(ans_ids), "stop")])
        executor = _RecordingToolExecutor({})
        loop = _build_loop(tok, None, ctl, executor)

        if explicit_params is None:
            state = RolloutState(message=[], prompt_ids=tok.encode("q"))
        else:
            state = RolloutState(message=[], prompt_ids=tok.encode("q"), sample_params=explicit_params)
        if entry == "generate_sample":
            out = asyncio.run(loop.generate_sample(state))
        else:
            out = asyncio.run(loop.generate_group([state]))[0]

        assert out.status == Status.COMPLETED
        assert loop.sample_params.max_tokens == 256
        expected = 256 if entry == "generate_group" or explicit_params is None else 32
        assert ctl.generate.seen_states[0].sample_params.max_tokens == expected
        assert out.sample_params.max_tokens == expected
        assert executor.closed is True


class TestMultimodalToolImages:
    """工具返回图片时的双空间展开、mm_info 扩展及与 TrainBatch 联调的行为测试。"""

    @pytest.mark.parametrize("model_family", ["glm53", "qwen35_vl"])
    @pytest.mark.parametrize("argument", ["idx", "page"])
    @pytest.mark.parametrize("image_result", ["single", "list_one", "list_three"])
    def test_image_tool_expands_train_tokens_and_aligns_with_train_batch(
        self, model_family: str, argument: str, image_result: str
    ) -> None:
        # 验证图片工具返回在 train 空间展开 N 个 token、rollout 保持单占位符，且 mm_info 与 TrainBatch 对齐
        tok = _FakeTokenizer()
        if model_family == "glm53":
            # GLM：XML 工具调用，image markup 为 begin_of_image/image/end_of_image
            img_id = tok.convert_tokens_to_ids("<|image|>")
            turn1_ids = tok.encode(
                f"<tool_call>render<arg_key>{argument}</arg_key><arg_value>1</arg_value></tool_call>"
            )
            image_rollout = "<|begin_of_image|><|image|><|end_of_image|>"
            image_train = "<|begin_of_image|><|image|><|image|><|end_of_image|>"
        else:
            # Qwen：JSON 工具调用（idx 为字符串 "1"），image markup 为 vision_start/image_pad/vision_end
            img_id = tok.convert_tokens_to_ids("<|image_pad|>")
            turn1_ids = tok.encode(f'<tool_call>{{"name": "render", "arguments": {{"{argument}": "1"}}}}</tool_call>')
            image_rollout = "<|vision_start|><|image_pad|><|vision_end|>"
            image_train = "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>"
        proc = _FakeProcessor(image_token_id=img_id)
        turn2_ids = tok.encode("answer")
        ctl = _FakeRolloutCtl(
            [
                (turn1_ids, [-0.1] * len(turn1_ids), "stop"),
                (turn2_ids, [-0.2] * len(turn2_ids), "stop"),
            ]
        )
        uris = [_make_png_data_uri((255, 0, 0))]
        if image_result == "list_three":
            uris += [_make_png_data_uri((0, 0, 255)), _make_png_data_uri((255, 255, 0))]
        image_data = uris[0] if image_result == "single" else uris
        executor = _RecordingToolExecutor({"render": ToolResult(text="img:", image_data=image_data)})
        loop = _build_loop(tok, proc, ctl, executor, max_turns=4, model_family=model_family)

        prompt_rollout = tok.encode(image_rollout + "q")
        prompt_train = tok.encode(image_train + "q")
        state = RolloutState(
            message=[],
            prompt_ids=prompt_rollout,
            extra_fields={"train_prompt_ids": prompt_train, "image_data": [_make_png_data_uri((0, 255, 0))]},
            mm_info={
                "pixel_values": np.zeros((8, 3), dtype=np.float32),
                "image_grid_thw": np.array([[1, 2, 4]], dtype=np.int64),
                "num_img_tokens": [8],
            },
        )
        if model_family == "glm53":
            # 仅 GLM 数据集记录 prompt 段的 mm_token_type_ids：begin/image/image/end/q
            assert state.mm_info is not None
            state.mm_info["mm_token_type_ids"] = np.array([[0, 1, 1, 0, 0]], dtype=np.int64)
            state.extra_fields["image_processor_kwargs"] = {"min_image_tokens": 4, "max_image_tokens": 16}
        else:
            state.extra_fields["image_processor_kwargs"] = {"min_pixels": 4096, "max_pixels": 16384}
            from types import MethodType

            Qwen3_5MoeModel = pytest.importorskip(
                "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe"
            ).Qwen3_5MoeModel

            stub = SimpleNamespace(config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2)))
            stub.get_vision_position_ids = MethodType(Qwen3_5MoeModel.get_vision_position_ids, stub)
            prompt_tensor = torch.tensor([prompt_train])
            prompt_positions, _ = Qwen3_5MoeModel.get_rope_index(
                stub,
                input_ids=prompt_tensor,
                mm_token_type_ids=(prompt_tensor == img_id).long(),
                image_grid_thw=torch.as_tensor(state.mm_info["image_grid_thw"]),
            )
            state.position_ids = prompt_positions.numpy()
        out = asyncio.run(loop.generate_group([state]))[0]

        assert out.status == Status.COMPLETED
        if model_family == "glm53":
            assert proc.image_processor.kwargs == {"min_image_tokens": 4, "max_image_tokens": 16}
        else:
            assert proc.image_processor.kwargs == {"size": {"shortest_edge": 4096, "longest_edge": 16384}}
        image_count = 1 + len(uris)
        assert ctl.generate.seen_states[1].extra_fields["image_data"] == state.extra_fields["image_data"] + uris
        wrapper_start = len(prompt_train) + len(turn1_ids)
        wrapper_end = len(out.input_ids) - len(turn2_ids)
        assert out.labels[wrapper_start:wrapper_end] == [-100] * (wrapper_end - wrapper_start)
        wrapper_text = tok.decode(ctl.generate.seen_states[1].tokens)
        assert wrapper_text.count("<tool_response>") == 1
        assert wrapper_text.count("</tool_response>") == 1
        # 每张图在 rollout 空间占一个 token，训练空间展开为两个 token。
        assert ctl.generate.seen_states[1].tokens.count(img_id) == image_count
        assert len(ctl.generate.seen_states[1].extra_fields["image_data"]) == image_count

        assert out.input_ids is not None and out.input_ids.count(img_id) == 2 * image_count
        assert out.mm_info is not None
        assert out.mm_info["pixel_values"].shape == (8 * image_count, 3)
        assert out.mm_info["image_grid_thw"].shape == (image_count, 3)
        # num_img_tokens 记录合并前 patch 数（grid.prod）。
        assert out.mm_info["num_img_tokens"] == [8] * image_count
        expected_images = [{"tool": "render", "arguments": {argument: "1"}, "image_data": uri} for uri in uris]
        if argument == "page":
            for image in expected_images:
                image["page"] = "1"
        assert out.extra_fields["agent_tool_images"] == expected_images
        # 端到端通过 TrainBatch.materialize，验证 PR #2346 全序列契约逐位透传
        batch = TrainBatch(
            [out],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {"rollout_idx": 0, "use_3d_position_ids": False, "pack_loss_keys": [], "has_routed_experts": False},
            DistillationTrainerAdapter(None),
            pack_max_length=len(out.input_ids) - 1,
            model_cfg=SimpleNamespace(),
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([1.0])
        packed = batch.materialize((0,)).full_data
        assert packed["seq_ctx"].num_img_tokens == [[8] * image_count]
        if model_family == "glm53":
            # GLM 全序列模态标记与 TrainBatch 逐位一致。
            assert out.mm_info["mm_token_type_ids"].shape == (1, len(out.input_ids) - 1)
            assert int((out.mm_info["mm_token_type_ids"] == 1).sum()) == 2 * image_count
            assert packed["seq_ctx"].mm_token_type_ids.tolist() == out.mm_info["mm_token_type_ids"].tolist()
        else:
            # Qwen 不产出 mm_token_type_ids，materialize 后该字段仍为空
            assert "mm_token_type_ids" not in out.mm_info
            assert packed["seq_ctx"].mm_token_type_ids is None
            ids = torch.tensor([out.input_ids[:-1]])
            expected, _ = Qwen3_5MoeModel.get_rope_index(
                stub,
                input_ids=ids,
                mm_token_type_ids=(ids == img_id).long(),
                image_grid_thw=torch.as_tensor(out.mm_info["image_grid_thw"]),
            )
            torch.testing.assert_close(packed["seq_ctx"].position_ids, expected)

    @pytest.mark.parametrize("images", [None, [], 7, [None]])
    def test_empty_or_invalid_image_results(self, images) -> None:
        tok = _FakeTokenizer()
        call = tok.encode("<tool_call>render</tool_call>")
        answer = tok.encode("answer")
        ctl = _FakeRolloutCtl([(call, [-0.1] * len(call), "stop"), (answer, [-0.1] * len(answer), "stop")])
        executor = _RecordingToolExecutor({"render": ToolResult(text="text", image_data=images)})
        loop = _build_loop(tok, None, ctl, executor)
        out = asyncio.run(loop.generate_sample(RolloutState(message=[], prompt_ids=tok.encode("q"))))
        if images is None or images == []:
            assert out.status == Status.COMPLETED
            assert "agent_tool_images" not in out.extra_fields
            assert "image_data" not in ctl.generate.seen_states[1].extra_fields
        else:
            assert out.status == Status.FAILED
            assert "image_data must be" in out.error_msg
        assert executor.closed

    def test_multiple_images_share_the_total_token_budget(self) -> None:
        from xtuner.v1.rl.agent_loop.multi_turn_tool_agent_loop import _MIN_TURN_TOKENS

        tok = _FakeTokenizer()
        proc = _FakeProcessor(image_token_id=tok.convert_tokens_to_ids("<|image|>"))
        call = tok.encode("<tool_call>render</tool_call>")
        answer = tok.encode("answer")
        uri = _make_png_data_uri()
        budget = None
        for count in (1, 3):
            ctl = _FakeRolloutCtl([(call, [-0.1] * len(call), "stop"), (answer, [-0.1] * len(answer), "stop")])
            executor = _RecordingToolExecutor({"render": ToolResult(text="img:", image_data=[uri] * count)})
            loop = _build_loop(tok, proc, ctl, executor, max_total_tokens=budget)
            out = asyncio.run(loop.generate_sample(RolloutState(message=[], prompt_ids=tok.encode("q"))))
            if count == 1:
                assert out.status == Status.COMPLETED
                budget = len(out.input_ids) - len(answer) + _MIN_TURN_TOKENS
            else:
                assert out.status == Status.FAILED
                assert "tool wrapper" in out.error_msg and "exceeds max_total_tokens" in out.error_msg
                assert len(ctl.generate.seen_states) == 1
            assert executor.closed

    def test_image_tool_merges_ray_object_ref_pixel_values(self) -> None:
        # 验证 base pixel_values 为 RayObjectRef 时，能先 ray.get 合并再通过 put_to_ray 回存
        from xtuner.v1.rl.agent_loop.multi_turn_tool_agent_loop import extend_multimodal_info

        class _FakeRef:
            pass

        fake_ref = _FakeRef()
        base_pixels = np.zeros((4, 3), dtype=np.float32)
        new_pixels = np.ones((4, 3), dtype=np.float32)
        state = RolloutState(
            message=[],
            prompt_ids=[1, 2, 3],
            input_ids=[1, 2, 3, 4, 5],
            mm_info={
                "pixel_values": fake_ref,
                "image_grid_thw": np.array([[1, 2, 2]], dtype=np.int64),
                "num_img_tokens": [4],
                "mm_token_type_ids": np.array([[0, 1, 0]], dtype=np.int64),
            },
        )
        put_calls: list[np.ndarray] = []

        def _fake_put_to_ray(s: RolloutState) -> RolloutState:
            assert s.mm_info is not None
            put_calls.append(np.asarray(s.mm_info["pixel_values"]))
            s.mm_info["pixel_values"] = _FakeRef()
            return s

        with (
            patch("xtuner.v1.rl.agent_loop.multi_turn_tool_agent_loop.ray.ObjectRef", _FakeRef),
            patch("xtuner.v1.rl.agent_loop.multi_turn_tool_agent_loop.ray.get", return_value=base_pixels) as mock_get,
            patch("xtuner.v1.rl.agent_loop.multi_turn_tool_agent_loop.ray.is_initialized", return_value=True),
            patch("xtuner.v1.rl.agent_loop.multi_turn_tool_agent_loop.put_to_ray", side_effect=_fake_put_to_ray),
        ):
            extend_multimodal_info(
                state,
                has_mm_flags=True,
                tail_flags=[1, 0],
                tail_pixels=[new_pixels],
                tail_grids=[np.array([1, 2, 2], dtype=np.int64)],
                tail_num_tokens=[4],
            )

        mock_get.assert_called_once_with(fake_ref)
        assert len(put_calls) == 1
        assert put_calls[0].shape == (8, 3)
        assert state.mm_info is not None
        assert isinstance(state.mm_info["pixel_values"], _FakeRef)
        assert state.mm_info["mm_token_type_ids"].tolist() == [[0, 1, 0, 1]]


class TestTurnAndTokenGuards:
    """strict_think 解析、max_total_tokens 预算裁剪与 max_turns 耗尽守卫的行为测试。"""

    def test_strict_think_ignores_unclosed_think_and_truncates_after_tool_end(self) -> None:
        # 验证 strict_think_tool_parse 会忽略未闭合 <think> 内的调用，并在闭合 </tool_call> 后截断多余续写
        tok = _FakeTokenizer()
        proc = _FakeProcessor(image_token_id=tok.convert_tokens_to_ids("<|image|>"))
        # 场景 1：闭合 think 后输出工具调用并附带多余续写，续写应被截断
        turn1_ids = tok.encode(
            "<think>plan</think><tool_call>act<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>TRAILING"
        )
        turn2_ids = tok.encode("<think>unclosed <tool_call>act</tool_call>")
        ctl = _FakeRolloutCtl(
            [
                (turn1_ids, [-0.1] * len(turn1_ids), "stop"),
                (turn2_ids, [-0.2] * len(turn2_ids), "length"),
            ]
        )
        executor = _RecordingToolExecutor({"act": ToolResult(text="ok")})
        loop = _build_loop(tok, proc, ctl, executor, strict_think_tool_parse=True, max_turns=4)

        state = RolloutState(message=[], prompt_ids=tok.encode("q"))
        out = asyncio.run(loop.generate_sample(state))

        assert out.status == Status.COMPLETED
        assert executor.calls == [("act", {"x": "1"})]
        assert out.extra_fields["agent_turns"] == 2
        assert out.extra_fields["agent_truncated_turns"] == 1
        assert out.input_ids is not None
        assert "TRAILING" not in tok.decode(out.input_ids)

    def test_max_total_tokens_clips_turn_budget_and_rejects_overflow(self) -> None:
        # 验证 max_total_tokens 会动态裁剪单轮 max_tokens，并在剩余预算不足时标记 FAILED
        tok = _FakeTokenizer()
        proc = _FakeProcessor(image_token_id=tok.convert_tokens_to_ids("<|image|>"))
        ans_ids = tok.encode("ok")
        ctl = _FakeRolloutCtl([(ans_ids, [-0.1] * len(ans_ids), "stop")])
        executor = _RecordingToolExecutor({})
        loop = _build_loop(tok, proc, ctl, executor, max_total_tokens=100)

        # prompt 长 20，剩余 80 < 默认 max_tokens=256，应裁剪为 80
        state_ok = RolloutState(message=[], prompt_ids=tok.encode("a" * 20))
        out_ok = asyncio.run(loop.generate_sample(state_ok))
        assert out_ok.status == Status.COMPLETED
        assert ctl.generate.seen_states[0].sample_params.max_tokens == 80

        # prompt 长 50，剩余 50 < _MIN_TURN_TOKENS(64)，应直接失败
        state_fail = RolloutState(message=[], prompt_ids=tok.encode("a" * 50))
        out_fail = asyncio.run(loop.generate_sample(state_fail))
        assert out_fail.status == Status.FAILED
        assert out_fail.error_msg is not None and "exhausted max_total_tokens" in out_fail.error_msg

    def test_exhausting_max_turns_with_tool_call_marks_sample_failed(self) -> None:
        # 验证末轮仍输出工具调用且无最终回答时，不额外执行工具并标记 FAILED
        tok = _FakeTokenizer()
        proc = _FakeProcessor(image_token_id=tok.convert_tokens_to_ids("<|image|>"))
        call_ids = tok.encode("<tool_call>act<arg_key>x</arg_key><arg_value>1</arg_value></tool_call>")
        ctl = _FakeRolloutCtl([(call_ids, [-0.1] * len(call_ids), "stop")])
        executor = _RecordingToolExecutor({"act": ToolResult(text="ok")})
        loop = _build_loop(tok, proc, ctl, executor, max_turns=1)

        state = RolloutState(message=[], prompt_ids=tok.encode("q"))
        out = asyncio.run(loop.generate_sample(state))

        assert out.status == Status.FAILED
        assert executor.calls == []
        assert out.error_msg is not None and "no final answer" in out.error_msg

    def test_force_tool_calls_injects_when_model_emits_no_call(self) -> None:
        # 验证配置 force_tool_calls 时，模型首轮未产出工具调用会按序强制注入并记录 agent_forced_tool_calls
        tok = _FakeTokenizer()
        proc = _FakeProcessor(image_token_id=tok.convert_tokens_to_ids("<|image|>"))
        turn1_ids = tok.encode("no call here")
        turn2_ids = tok.encode("final answer")
        ctl = _FakeRolloutCtl(
            [
                (turn1_ids, [-0.1] * len(turn1_ids), "stop"),
                (turn2_ids, [-0.2] * len(turn2_ids), "stop"),
            ]
        )
        executor = _RecordingToolExecutor({"ping": ToolResult(text="pong")})
        loop = _build_loop(tok, proc, ctl, executor, force_tool_calls=["ping(id=1)"], max_turns=3)

        state = RolloutState(message=[], prompt_ids=tok.encode("q"))
        out = asyncio.run(loop.generate_sample(state))

        assert out.status == Status.COMPLETED
        assert executor.calls == [("ping", {"id": "1"})]
        assert out.extra_fields["agent_forced_tool_calls"] == 1
        assert out.extra_fields["agent_tool_calls"] == 1


class TestAsyncToolExecution:
    @pytest.mark.parametrize("failure", [False, True])
    def test_async_execution_and_cleanup(self, failure) -> None:
        tok = _FakeTokenizer()
        call, answer = tok.encode("<tool_call>lookup</tool_call>"), tok.encode("answer")
        ctl = _FakeRolloutCtl([(call, [-0.1] * len(call), "stop"), (answer, [-0.2] * len(answer), "stop")])

        class Tools:
            closed = False
            calls = []

            async def acall(self, name, args):
                self.calls.append(name)
                await asyncio.sleep(0)
                if failure:
                    raise OSError("tool transport failed")
                return ToolResult("found")

            async def aclose(self):
                await asyncio.sleep(0)
                self.closed = True

        tools = Tools()
        loop = _build_loop(tok, None, ctl, tools)
        out = asyncio.run(loop.generate_sample(RolloutState(message=[], prompt_ids=tok.encode("q"))))
        assert out.status == (Status.FAILED if failure else Status.COMPLETED)
        assert tools.calls == ["lookup"] and tools.closed

    @pytest.mark.parametrize("cancel_during_close", [False, True])
    def test_cancellation_waits_for_cleanup(self, cancel_during_close) -> None:
        async def run():
            tok = _FakeTokenizer()
            call = tok.encode("<tool_call>lookup</tool_call>")
            ctl = _FakeRolloutCtl([(call, [-0.1] * len(call), "stop")])
            entered, closing, release = asyncio.Event(), asyncio.Event(), asyncio.Event()

            class Tools:
                closed = False

                async def acall(self, name, args):
                    entered.set()
                    await asyncio.Event().wait()

                async def aclose(self):
                    closing.set()
                    await release.wait()
                    self.closed = True

            tools = Tools()
            loop = _build_loop(tok, None, ctl, tools)
            task = asyncio.create_task(loop.generate_sample(RolloutState(message=[], prompt_ids=tok.encode("q"))))
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            await asyncio.wait_for(closing.wait(), 5)
            if cancel_during_close:
                task.cancel()
                await asyncio.sleep(0)
                assert not tools.closed
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, 5)
            assert tools.closed

        asyncio.run(run())


class TestMultipleToolCalls:
    @pytest.mark.parametrize("family", ["glm53", "qwen35_vl"])
    def test_calls_execute_in_order_with_one_observation_round(self, family):
        tok = _FakeTokenizer()
        img_id = tok.convert_tokens_to_ids("<|image|>" if family == "glm53" else "<|image_pad|>")

        def call(name):
            return (
                f"<tool_call>{name}</tool_call>"
                if family == "glm53"
                else f'<tool_call>{{"name":"{name}"}}</tool_call>'
            )

        first = tok.encode("<think>" + call("pretend") + "</think>" + call("set") + call("get") + "trailing")
        answer = tok.encode("answer")
        ctl = _FakeRolloutCtl([(first, [-0.1] * len(first), "stop"), (answer, [-0.2] * len(answer), "stop")])
        uri = _make_png_data_uri()

        class Tools:
            calls = []
            closed = False

            def call(self, name, args):
                self.calls.append(name)
                if name == "set":
                    self.value = 4
                    return ToolResult("4", image_data=[uri, uri])
                assert name == "get" and self.value == 4
                return ToolResult("5", image_data=uri)

            def close(self):
                self.closed = True

        tools = Tools()
        loop = _build_loop(tok, _FakeProcessor(img_id), ctl, tools, model_family=family, strict_think_tool_parse=True)
        out = asyncio.run(loop.generate_sample(RolloutState(message=[], prompt_ids=tok.encode("q"))))
        assert out.status == Status.COMPLETED, out.error_msg
        assert tools.calls == ["set", "get"] and tools.closed
        assert out.extra_fields["agent_tool_calls"] == 2
        request = tok.decode(ctl.generate.seen_states[1].tokens)
        assert "trailing" not in request
        assert request.count("<tool_response>") == request.count("</tool_response>") == 2
        assert request.count("<|assistant|>" if family == "glm53" else "<|im_start|>assistant") == 1
        assert request.count("<|observation|>" if family == "glm53" else "<|im_start|>user") == 1
        assert ctl.generate.seen_states[1].extra_fields["image_data"] == [uri] * 3
        assert len(out.extra_fields["agent_tool_images"]) == 3
        assert out.mm_info["image_grid_thw"].shape == (3, 3)
        generated = tok.encode("<think>" + call("pretend") + "</think>" + call("set") + call("get"))
        assert [x for x in out.labels if x != -100] == generated + answer
