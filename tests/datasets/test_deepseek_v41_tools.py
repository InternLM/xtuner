# Copyright (c) OpenMMLab. All rights reserved.
"""Thinking, DSML tool calls, and assistant-only training labels.

TestThinkingAndTools:
    test_generation_header_and_budget  生成前缀编码推理预算且不参与监督
    test_reject_invalid_budget  拒绝类型错误或越界的推理预算
    test_thinking_history_and_mode  区分历史推理、当前推理和普通对话
    test_sft_supervises_reasoning_calls_answer_and_eos  只监督助手的推理、工具调用、回答和结束符
    test_text_tokenizer_checks_the_message_list  统一入口拒绝空消息列表、非对象行与旧 dialogs 字段
    test_parallel_calls_result_order_and_typed_parameters  按并行调用顺序还原工具结果并保留参数类型
    test_parallel_image_replies_follow_the_assistant_call_order  并行工具返回的图片按调用顺序编码
    test_rejects_ambiguous_or_unsafe_content  拒绝含歧义的工具参数和保留标记
    test_image_cache_and_supervision  图片样本的长度缓存与监督位置一致
TestStructuredSFT:
    test_cut_inside_tool_image_rolls_back_tokens_and_media  截断工具图片时同步回退文本与像素
    test_keeps_only_whole_supervised_replies  长度上限内只保留完整的监督回复
    test_cut_inside_reasoning_drops_row_even_after_literal_eos  推理文本中的结束标记不能伪造完整回复
    test_cut_does_not_unmask_old_responses  截断不能恢复被屏蔽的历史监督
    test_length_budget_is_part_of_the_cache_key  不同长度上限使用不同缓存
    test_invalid_calls_and_results  拒绝无效的调用与结果配对
    test_orphan_result_block  拒绝没有调用的工具结果块
    test_only_a_terminal_call_can_omit_its_results  仅允许样本最后的工具调用没有返回值
    test_conflicting_ids_are_rejected  同一消息的两种工具编号不能冲突
    test_missing_last_id_is_inferred_after_matching_named_results  其余结果配对后可推断唯一缺失的编号
    test_single_unnamed_call_accepts_generated_reply_id  单个无编号调用可以匹配自动生成的返回编号
    test_ids_are_scoped_to_one_turn  不同轮次可以复用工具编号
TestReleasedEncoding:
    test_supervised_tokens_parse_as_a_tool_completion  监督序列能被发布版解析为工具调用
    test_default_effort  纯文与图文思考默认使用 max 预算
    test_tool_image_matches_release  工具结果图片与发布版编码一致
    test_release_golden  逐条对照发布版参考输出
    test_compare_reference  推理模式与工具定义组合对齐参考编码器
"""

import copy
import importlib.util
import json
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from PIL import Image

from tests.model.deepseek_v41._helpers.deepseek_v41_vision import tiny_tokenizer, write_checkpoint_config
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    ASSISTANT_TOKEN,
    BOS,
    EOS,
    IMAGE,
    IMAGE_PLACEHOLDER,
    SYSTEM,
    USER,
    DeepseekV41ChatMessages,
)
from xtuner.v1.data_proto.templates import CHAT_TEMPLATE_MAP
from xtuner.v1.datasets.mllm_tokenize_fn import DeepseekV41VLTokenizeFnConfig
from xtuner.v1.utils import IGNORE_INDEX


TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
CALL = {"id": "a", "type": "function", "function": {"name": "lookup", "arguments": '{"q":"北京","n":2}'}}
DSML = (
    '\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n'
    '<｜DSML｜ parameter name="q" string="true">北京</｜DSML｜ parameter>\n'
    '<｜DSML｜ parameter name="n" string="false">2</｜DSML｜ parameter>\n'
    "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
)


def _conversation() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "reasoning_content": "world", "content": "Sure", "tool_calls": [copy.deepcopy(CALL)]},
        {"role": "tool", "tool_call_id": "a", "content": "result"},
        {"role": "assistant", "reasoning_content": "thanks", "content": "好的"},
    ]


def _kept(item: dict) -> list[int]:
    return [label for label in item["labels"] if label != IGNORE_INDEX]


class TestThinkingAndTools:
    """Reasoning, tool schemas, DSML calls and ordered tool replies."""

    @pytest.mark.parametrize(
        "effort,budget", [(None, 100), ("low", 50), ("high", 75), ("max", 100), (1, 1), (100, 100)]
    )
    def test_generation_header_and_budget(self, effort: str | int | None, budget: int) -> None:
        # 生成前缀编码推理预算且不参与监督。
        chat = DeepseekV41ChatMessages(
            messages=[{"role": "user", "content": "Hello"}], thinking_mode="thinking", reasoning_effort=effort
        )
        prompt = chat.get_prompt(add_generation_prompt=True)
        assert prompt.startswith(f"{BOS}{SYSTEM}Reasoning Effort: {budget} ")
        assert prompt.endswith(f"{USER}Hello{ASSISTANT_TOKEN}<think>")
        assert _kept(chat.tokenize(tiny_tokenizer(), add_generation_prompt=True)) == []

    @pytest.mark.parametrize("effort", [True, False, 0, 101, 1.5, "medium", "75"])
    def test_reject_invalid_budget(self, effort: Any) -> None:
        # 拒绝类型错误或越界的推理预算。
        with pytest.raises(ValueError, match="reasoning_effort"):
            DeepseekV41ChatMessages(messages=_conversation(), reasoning_effort=effort).get_prompt()

    def test_thinking_history_and_mode(self) -> None:
        # 区分历史推理、当前推理和普通对话。
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "reasoning_content": "old", "content": "world"},
            {"role": "system", "content": "system"},
            {"role": "assistant", "reasoning_content": "new", "content": "Sure"},
        ]
        chat = DeepseekV41ChatMessages(messages=messages)
        assert chat.get_prompt().count("Reasoning Effort:") == 1
        assert chat.get_prompt().endswith(
            f"{ASSISTANT_TOKEN}</think>world{EOS}{SYSTEM}system{ASSISTANT_TOKEN}<think>new</think>Sure{EOS}"
        )
        assert "<think>old</think>" in chat.model_copy(update={"drop_thinking": False}).get_prompt()
        plain = chat.model_copy(update={"thinking_mode": "chat"}).get_prompt()
        assert "Reasoning Effort" not in plain and "<think>" not in plain and "new" not in plain
        with pytest.raises(ValueError, match="thinking.*reasoning_content"):
            DeepseekV41ChatMessages(messages=[{**messages[1], "thinking": "old"}]).get_prompt()

    def test_sft_supervises_reasoning_calls_answer_and_eos(self, tmp_path: Path) -> None:
        # 只监督助手的推理、工具调用、回答和结束符。
        tokenizer = tiny_tokenizer()
        model_path = write_checkpoint_config(
            tmp_path / "checkpoint", tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        )
        sample = {"messages": _conversation(), "tools": TOOLS, "reasoning_effort": 32}
        original = copy.deepcopy(sample)
        chat = DeepseekV41ChatMessages(**sample)
        prompt = chat.get_prompt()
        assert "Reasoning Effort: 32 " in prompt
        assert f"world</think>Sure{DSML}{EOS}{USER}<tool_result>result</tool_result>" in prompt
        fn = DeepseekV41VLTokenizeFnConfig(model_path=str(model_path)).build(tokenizer, anno_name="a.jsonl")
        tokenized = fn(sample)
        assert tokenized["input_ids"] == tokenizer.encode(prompt, add_special_tokens=False)
        expected = f"world</think>Sure{DSML}{EOS}thanks</think>好的{EOS}"
        assert _kept(tokenized) == tokenizer.encode(expected, add_special_tokens=False)
        assert tokenized["labels"][0] == IGNORE_INDEX
        assert tokenized["num_tokens"] == len(tokenized["labels"])
        template = CHAT_TEMPLATE_MAP["deepseek-v4.1"].model_copy(update={"only_last_assistant_loss": True})
        last = chat.tokenize(tokenizer, template)
        assert _kept(last) == tokenizer.encode(f"thanks</think>好的{EOS}", add_special_tokens=False)
        assert last["input_ids"] == tokenized["input_ids"]
        assert sample == original
        messages = _conversation()
        messages[2]["loss"] = False
        assert fn({**sample, "messages": messages})["labels"] == last["labels"]

    def test_text_tokenizer_checks_the_message_list(self, tmp_path: Path) -> None:
        # 统一入口要求非空 {"messages": [...]} 对象列表，空列表、非列表、dialogs 与裸数组均在缓存过滤、运行时报错。
        tokenizer = tiny_tokenizer()
        model_path = write_checkpoint_config(
            tmp_path / "checkpoint", tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        )
        fn = DeepseekV41VLTokenizeFnConfig(model_path=str(model_path)).build(tokenizer, anno_name="a.jsonl")
        messages = _conversation()
        for bad in (
            {"messages": []},
            {"messages": {"role": "user", "content": "Hello"}},
            {"dialogs": messages},
            messages,
        ):
            fn.set_state("cache")
            assert fn(bad)["num_tokens"] == 0
            fn.set_state("runtime")
            with pytest.raises(RuntimeError, match="TypeError|KeyError"):
                fn(bad)

    @pytest.mark.parametrize("include_first_id", [True, False])
    def test_parallel_calls_result_order_and_typed_parameters(self, include_first_id: bool) -> None:
        # 按并行调用顺序还原工具结果并保留参数类型。
        messages = _conversation()
        if not include_first_id:
            del messages[3]["tool_call_id"]
        messages[2]["tool_calls"].append(
            {
                "id": "b",
                "namespace": "demo",
                "function": {"name": "demo::lookup", "arguments": json.dumps(json.dumps({"args": [True, None]}))},
            }
        )
        messages.insert(3, {"role": "tool", "tool_call_id": "b", "content": [{"type": "text", "text": "second"}]})
        sample = {"messages": messages[1:], "tools": TOOLS, "thinking_mode": "chat"}
        before = copy.deepcopy(sample)
        prompt = DeepseekV41ChatMessages(**sample).get_prompt()
        assert prompt.startswith(f"{BOS}{SYSTEM}\n\n## Tools")
        assert '<｜DSML｜ invoke name="demo::lookup">' in prompt
        assert '<｜DSML｜ parameter name="args" string="false">[true, null]</｜DSML｜ parameter>' in prompt
        assert f"{USER}<tool_result>result</tool_result>\n\n<tool_result>second</tool_result>" in prompt
        assert sample == before

    @pytest.mark.parametrize("use_blocks", [False, True])
    def test_parallel_image_replies_follow_the_assistant_call_order(self, tmp_path: Path, use_blocks: bool) -> None:
        # 并行工具返回的图片按调用顺序编码。
        tokenizer = tiny_tokenizer()
        image_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        config = write_checkpoint_config(tmp_path, image_token_id=image_id)
        fn = DeepseekV41VLTokenizeFnConfig(model_path=str(config)).build(tokenizer, anno_name="vl.jsonl")
        messages = _conversation()
        messages[2]["tool_calls"].append({**CALL, "id": "b"})
        replies = []
        images = []
        for name, size, color in [("a", (100, 100), "red"), ("b", (896, 672), "green")]:
            Image.new("RGB", size, color).save(tmp_path / f"{name}.png")
            image = {"type": "image_url", "image_url": {"url": f"{name}.png", "image_wh": list(size)}}
            images.append(image)
            reply = [{"type": "text", "text": name}, image]
            replies.append({"role": "tool", "tool_call_id": name, "content": reply})
        if use_blocks:
            messages[3] = {
                "role": "user",
                "content_blocks": [
                    {"type": "tool_result", "tool_use_id": reply["tool_call_id"], "content": reply["content"]}
                    for reply in reversed(replies)
                ],
            }
        else:
            messages[3:4] = reversed(replies)
        sample = {"messages": messages, "tools": TOOLS}
        before = copy.deepcopy(sample)
        chat = DeepseekV41ChatMessages(**sample)
        assert (
            f"{USER}<tool_result>a\n\n{IMAGE_PLACEHOLDER}</tool_result>\n\n"
            f"<tool_result>b\n\n{IMAGE_PLACEHOLDER}</tool_result>"
        ) in chat.get_prompt()
        with pytest.raises(NotImplementedError, match="takes no images"):
            chat.tokenize(tokenizer)
        actual = fn(sample, media_root=str(tmp_path))
        expected = fn({"messages": [{"role": "user", "content": images}]}, media_root=str(tmp_path))
        assert actual["num_imgs"] == [2]
        assert torch.equal(actual["image_grid_thw"], expected["image_grid_thw"])
        assert torch.equal(actual["pixel_values"], expected["pixel_values"])
        assert all(
            label == IGNORE_INDEX for token, label in zip(actual["input_ids"], actual["labels"]) if token == image_id
        )
        text_replies = [{**reply, "content": ""} for reply in replies]
        text_chat = DeepseekV41ChatMessages(messages=[*messages[:3], *text_replies, messages[-1]], tools=TOOLS)
        assert _kept(actual) == _kept(text_chat.tokenize(tokenizer))
        fn.set_state("cache")
        cached = fn(sample)
        assert cached["num_tokens"] == actual["num_tokens"]
        assert cached["num_img_tokens"] == actual["num_img_tokens"]
        assert sample == before

    def test_rejects_ambiguous_or_unsafe_content(self) -> None:
        # 拒绝含歧义的工具参数和保留标记。
        messages = _conversation()
        messages[2]["tool_calls"][0]["function"]["name"] = "a::lookup"
        messages[2]["tool_calls"][0]["namespace"] = "b"
        with pytest.raises(ValueError, match="namespace"):
            DeepseekV41ChatMessages(messages=messages).get_prompt()
        for index, field in ((2, "reasoning_content"), (3, "content")):
            messages = _conversation()
            messages[index][field] = IMAGE_PLACEHOLDER
            with pytest.raises(ValueError, match="placeholder"):
                DeepseekV41ChatMessages(messages=messages).get_prompt()

    def test_image_cache_and_supervision(self, tmp_path: Path) -> None:
        # 图片样本的长度缓存与监督位置一致。
        tokenizer = tiny_tokenizer()
        image_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        config = write_checkpoint_config(tmp_path, image_token_id=image_id)
        Image.new("RGB", (80, 60)).save(tmp_path / "test.png")
        fn = DeepseekV41VLTokenizeFnConfig(model_path=str(config)).build(tokenizer, anno_name="vl.jsonl")
        messages = _conversation()
        messages[1]["content"] = [{"type": "image_url", "image_url": {"url": "test.png", "image_wh": [80, 60]}}]
        sample = {"messages": messages, "tools": TOOLS, "thinking_mode": "thinking", "reasoning_effort": "max"}
        item = fn(sample, media_root=str(tmp_path))
        assert item["num_imgs"] == [1]
        assert _kept(item) == tokenizer.encode(
            f"world</think>Sure{DSML}{EOS}thanks</think>好的{EOS}", add_special_tokens=False
        )
        assert all(
            label == IGNORE_INDEX for token, label in zip(item["input_ids"], item["labels"]) if token == image_id
        )
        fn.set_state("cache")
        assert fn(sample)["num_tokens"] == item["num_tokens"]


class TestStructuredSFT:
    """Complete supervised turns and matching call IDs across truncation."""

    def test_cut_inside_tool_image_rolls_back_tokens_and_media(self, tmp_path: Path) -> None:
        # 截断工具图片时同步回退文本与像素。
        tokenizer = tiny_tokenizer()
        image_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        config = write_checkpoint_config(tmp_path, image_token_id=image_id)
        Image.new("RGB", (80, 60)).save(tmp_path / "test.png")
        image = {"type": "image_url", "image_url": {"url": "test.png", "image_wh": [80, 60]}}
        messages = _conversation()
        messages[1]["content"] = [image]
        messages[3]["content"] = [image]
        row = {"messages": messages, "tools": TOOLS}
        fn = DeepseekV41VLTokenizeFnConfig(model_path=str(config)).build(tokenizer, anno_name="vl.jsonl")
        prefix = fn({**row, "messages": messages[:3]}, media_root=str(tmp_path))
        full = fn(row, media_root=str(tmp_path))
        limit = max(i for i, token in enumerate(full["input_ids"]) if token == image_id)
        fn = DeepseekV41VLTokenizeFnConfig(model_path=str(config), max_length=limit).build(
            tokenizer, anno_name="vl.jsonl"
        )
        result = fn(row, media_root=str(tmp_path))
        for k in ("input_ids", "labels", "num_tokens", "num_img_tokens", "num_imgs"):
            assert result[k] == prefix[k]
        for k in ("pixel_values", "image_grid_thw", "token_types"):
            assert torch.equal(result[k], prefix[k])
        fn.set_state("cache")
        assert fn(row)["num_tokens"] == result["num_tokens"]
        assert fn(row)["num_img_tokens"] == result["num_img_tokens"]

    @pytest.mark.parametrize("wo_eos", [False, True])
    def test_keeps_only_whole_supervised_replies(self, wo_eos: bool, tmp_path: Path) -> None:
        # 长度上限内只保留完整的监督回复。
        tokenizer = tiny_tokenizer()
        model_path = write_checkpoint_config(
            tmp_path / "checkpoint", tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        )
        config = DeepseekV41VLTokenizeFnConfig(model_path=str(model_path))
        messages = _conversation()
        messages[2]["wo_eos"] = wo_eos
        messages[2]["reasoning_content"] = f"hello {EOS} world"
        row = {"messages": messages, "tools": TOOLS}
        full = config.build(tokenizer, anno_name="a.jsonl")
        first = full({**row, "messages": messages[:3]})
        cut = first["num_tokens"]
        length = full(row)["num_tokens"]
        for limit, expected in ((1, 0), (cut - 1, 0), (cut, cut), (cut + 1, cut), (length - 1, cut), (length, length)):
            fn = config.model_copy(update={"max_length": limit}).build(tokenizer, anno_name="a.jsonl")
            result = fn(row)
            assert result["num_tokens"] == expected
            for key in ("input_ids", "labels"):
                assert result[key] == full(row)[key][:expected]
            fn.set_state("cache")
            assert fn(row)["num_tokens"] == expected

    def test_cut_inside_reasoning_drops_row_even_after_literal_eos(self, tmp_path: Path) -> None:
        # 推理文本中的结束标记不能伪造完整回复。
        tokenizer = tiny_tokenizer()
        row = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "reasoning_content": f"world{EOS}thanks", "content": "Sure"},
            ]
        }
        path = write_checkpoint_config(tmp_path, tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER))
        config = DeepseekV41VLTokenizeFnConfig(model_path=str(path), literal_special_tokens=False)
        full = config.build(tokenizer)(row)
        limit = full["labels"].index(tokenizer.convert_tokens_to_ids(EOS)) + 1
        limited = config.model_copy(update={"max_length": limit}).build(tokenizer)
        assert limited(row)["num_tokens"] == 0

    @pytest.mark.parametrize("only_last", [True, False])
    def test_cut_does_not_unmask_old_responses(
        self, only_last: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 截断不能恢复被屏蔽的历史监督。
        row = {"messages": _conversation(), "tools": TOOLS}
        tokenizer = tiny_tokenizer()
        model_path = write_checkpoint_config(
            tmp_path / "checkpoint", tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        )
        config = DeepseekV41VLTokenizeFnConfig(model_path=str(model_path))
        size = config.build(tokenizer, anno_name="a.jsonl")(row)["num_tokens"]
        if only_last:
            monkeypatch.setitem(
                CHAT_TEMPLATE_MAP,
                "deepseek-v4.1",
                CHAT_TEMPLATE_MAP["deepseek-v4.1"].model_copy(update={"only_last_assistant_loss": True}),
            )
        else:
            row["messages"][2]["loss"] = False
        fn = config.model_copy(update={"max_length": size - 1}).build(tokenizer, anno_name="a.jsonl")
        assert fn(row)["num_tokens"] == 0

    def test_length_budget_is_part_of_the_cache_key(self, tmp_path: Path) -> None:
        # 不同长度上限使用不同缓存。
        tokenizer = tiny_tokenizer()
        model_path = write_checkpoint_config(
            tmp_path / "checkpoint", tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        )
        keys = [
            DeepseekV41VLTokenizeFnConfig(model_path=str(model_path), max_length=n)
            .build(tokenizer, anno_name="a.jsonl", tokenizer_hash="toy")
            .hash()
            for n in (None, 10, 20)
        ]
        assert len(set(keys)) == len(keys)

    @pytest.mark.parametrize(
        ("call_ids", "result_ids", "error"),
        [
            (["a", "a"], [], "Duplicate tool call ID"),
            (["a", None], ["a", None], "ID for each call"),
            (["a", "b"], ["b", "b"], "Duplicate tool result"),
            (["a", "b"], ["b", "c"], "Unknown tool_call_id"),
            (["a", "b"], [None, None], "Ambiguous"),
            (["a", "b"], [None], "unique"),
            (["a", "b"], ["b"], "Missing tool results"),
            (["a", "b"], ["a", "b", None], "unique"),
            (["a"], [" "], "nonempty"),
            (["a"], [1], "nonempty"),
            ([], ["a"], "without a preceding"),
        ],
    )
    def test_invalid_calls_and_results(self, call_ids: list, result_ids: list, error: str) -> None:
        # 拒绝无效的调用与结果配对。
        calls = [{**CALL, "id": key} for key in call_ids]
        messages = [{"role": "assistant", "content": "", "tool_calls": calls}]
        messages.extend({"role": "tool", "tool_call_id": key, "content": "result"} for key in result_ids)
        with pytest.raises(ValueError, match=error):
            DeepseekV41ChatMessages(messages=messages).get_prompt()

    @pytest.mark.parametrize("field", ["content", "content_blocks"])
    def test_orphan_result_block(self, field: str) -> None:
        # 拒绝没有调用的工具结果块。
        message = {"role": "user", field: [{"type": "tool_result", "content": "orphan"}]}
        with pytest.raises(ValueError, match="without a preceding"):
            DeepseekV41ChatMessages(messages=[message]).get_prompt()

    @pytest.mark.parametrize("followup", ["user", "assistant"])
    def test_only_a_terminal_call_can_omit_its_results(self, followup: str) -> None:
        # 仅允许样本最后的工具调用没有返回值。
        messages = _conversation()[:3]
        assert DeepseekV41ChatMessages(messages=messages).get_prompt()
        messages.append({"role": followup, "content": "next"})
        with pytest.raises(ValueError, match="Missing tool results"):
            DeepseekV41ChatMessages(messages=messages).get_prompt()

    @pytest.mark.parametrize("conflict", ["call", "result"])
    def test_conflicting_ids_are_rejected(self, conflict: str) -> None:
        # 同一消息的两种工具编号不能冲突。
        messages = _conversation()
        if conflict == "call":
            messages[2]["tool_calls"][0]["function"]["id"] = "b"
        else:
            messages[3]["tool_use_id"] = "b"
        with pytest.raises(ValueError, match="Conflicting tool call IDs"):
            DeepseekV41ChatMessages(messages=messages).get_prompt()

    def test_missing_last_id_is_inferred_after_matching_named_results(self) -> None:
        # 其余结果配对后可推断唯一缺失的编号。
        messages = _conversation()
        messages[2]["tool_calls"].append({**CALL, "id": "b"})
        messages[3] = {
            "role": "user",
            "content_blocks": [
                {"type": "tool_result", "content": "second"},
                {"type": "text", "text": "middle"},
                {"type": "tool_result", "tool_use_id": "a", "content": "first"},
            ],
        }
        before = copy.deepcopy(messages)
        prompt = DeepseekV41ChatMessages(messages=messages).get_prompt()
        assert prompt.index(">first<") < prompt.index("middle") < prompt.index(">second<")
        assert messages == before

    def test_single_unnamed_call_accepts_generated_reply_id(self) -> None:
        # 单个无编号调用可以匹配自动生成的返回编号。
        messages = _conversation()
        del messages[2]["tool_calls"][0]["id"]
        assert "<tool_result>result</tool_result>" in DeepseekV41ChatMessages(messages=messages).get_prompt()

    def test_ids_are_scoped_to_one_turn(self) -> None:
        # 不同轮次可以复用工具编号。
        messages = _conversation()
        messages.extend(_conversation()[2:])
        chat = DeepseekV41ChatMessages(messages=messages)
        assert chat.get_prompt().count("<tool_result>result") == 2
        messages.append({"role": "tool", "tool_call_id": "a", "content": "late"})
        with pytest.raises(ValueError, match="without a preceding"):
            DeepseekV41ChatMessages(messages=messages).get_prompt()


@pytest.fixture(scope="module")
def reference() -> tuple[Path, ModuleType, PreTrainedTokenizerFast]:
    location = os.environ.get("XTUNER_TEST_DEEPSEEK_V41_WEIGHTS")
    if not location or not (Path(location) / "encoding" / "encoding.py").is_file():
        pytest.skip("Set XTUNER_TEST_DEEPSEEK_V41_WEIGHTS to a release with encoding/encoding.py")
    path = Path(location)
    spec = importlib.util.spec_from_file_location("dsv41_reference_encoding", path / "encoding" / "encoding.py")
    assert spec and spec.loader
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    return path / "encoding" / "tests", encoder, AutoTokenizer.from_pretrained(path, trust_remote_code=False)


class TestReleasedEncoding:
    """Compare token sequences and parsed completions with the release."""

    @pytest.mark.parametrize("mode", ["chat", "thinking"])
    def test_supervised_tokens_parse_as_a_tool_completion(
        self, reference: tuple[Path, ModuleType, PreTrainedTokenizerFast], mode: str
    ) -> None:
        # 监督序列能被发布版解析为工具调用。
        _, encoder, tokenizer = reference
        messages = _conversation()[:3]
        messages[0]["tools"] = TOOLS
        item = DeepseekV41ChatMessages(messages=messages, thinking_mode=mode).tokenize(tokenizer)
        completion = tokenizer.decode(_kept(item), skip_special_tokens=False)
        parsed = encoder.parse_message_from_completion_text(completion, mode)
        assert parsed["reasoning_content"] == ("world" if mode == "thinking" else "")
        assert parsed["content"] == "Sure"
        (call,) = parsed["tool_calls"]
        assert call["function"]["name"] == "lookup"
        assert json.loads(call["function"]["arguments"]) == {"q": "北京", "n": 2}

    @pytest.mark.parametrize("with_image", [False, True])
    @pytest.mark.parametrize("explicit_mode", [False, True])
    def test_default_effort(
        self,
        reference: tuple[Path, ModuleType, PreTrainedTokenizerFast],
        tmp_path: Path,
        with_image: bool,
        explicit_mode: bool,
    ) -> None:
        # 显式开启思考和缺省思考模式都应使用 max。额外核对缓存长度与监督边界。
        directory, encoder, tokenizer = reference
        user: dict[str, Any] = {"role": "user", "content": "Hello"}
        if with_image:
            Image.new("RGB", (42, 42)).save(tmp_path / "a.png")
            user["content"] = [{"type": "image_url", "image_url": {"url": "a.png", "image_wh": [42, 42]}}]
        messages = [user, {"role": "assistant", "reasoning_content": "Sure", "content": "world"}]
        sample: dict[str, Any] = {"messages": messages}
        if explicit_mode:
            sample["thinking_mode"] = "thinking"
        expected = encoder.encode_messages(messages, thinking_mode="thinking", reasoning_effort="max")
        assert DeepseekV41ChatMessages(**sample).get_prompt() == expected
        fn = DeepseekV41VLTokenizeFnConfig(model_path=str(directory.parents[1]), min_pixels=1).build(
            tokenizer, anno_name="vl.jsonl"
        )
        fn.set_state("cache")
        cached = fn(sample)
        fn.set_state("runtime")
        actual = fn(sample, media_root=str(tmp_path))
        maximum = fn({**sample, "reasoning_effort": "max"}, media_root=str(tmp_path))
        high = fn({**sample, "reasoning_effort": "high"}, media_root=str(tmp_path))
        assert cached["num_tokens"] == actual["num_tokens"] > 0
        if not with_image:
            assert actual["input_ids"] == tokenizer.encode(expected, add_special_tokens=False)
        assert actual["input_ids"] == maximum["input_ids"] != high["input_ids"]
        assert actual["labels"] == maximum["labels"]
        assert _kept(actual) == _kept(high)

    def test_tool_image_matches_release(self, reference: tuple[Path, ModuleType, PreTrainedTokenizerFast]) -> None:
        # 工具结果图片与发布版编码一致。
        _, encoder, tokenizer = reference
        messages = _conversation()
        messages[0]["tools"] = TOOLS
        messages[3]["content"] = [
            {"type": "text", "text": "ok"},
            {"type": "image_url", "image_url": {"url": "result.png"}},
        ]
        expected, media = encoder.encode_messages(
            messages, thinking_mode="thinking", reasoning_effort="max", return_multi_modal_data=True
        )
        chat = DeepseekV41ChatMessages(messages=messages)
        assert chat.get_prompt() == expected
        assert media["images"][0]["url"] == "result.png"
        image_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        item = chat.tokenize_with_images(tokenizer, image_spans=[([image_id], [IMAGE])])
        assert item["input_ids"] == tokenizer.encode(expected, add_special_tokens=False)
        assert item["labels"][item["input_ids"].index(image_id)] == IGNORE_INDEX

    @pytest.mark.parametrize("number", [1, 2, 3, 5])
    def test_release_golden(self, reference: tuple[Path, ModuleType, PreTrainedTokenizerFast], number: int) -> None:
        # 逐条对照发布版参考输出。
        directory, _, tokenizer = reference
        data = json.loads((directory / f"test_input_{number}.json").read_text())
        sample = {"messages": data, "thinking_mode": "chat"} if isinstance(data, list) else data
        # 发布版样例 1 省略预算时使用 high，保留其原始黄金输出作为显式 high 的对照。
        if number == 1:
            sample["reasoning_effort"] = "high"
        chat = DeepseekV41ChatMessages(**sample)
        expected = (directory / f"test_output_{number}.txt").read_text()
        assert chat.get_prompt(add_generation_prompt=number == 5) == expected
        if number != 5:
            assert chat.tokenize(tokenizer)["input_ids"] == tokenizer.encode(expected, add_special_tokens=False)

    @pytest.mark.parametrize("mode", ["chat", "thinking"])
    @pytest.mark.parametrize("drop", [False, True])
    @pytest.mark.parametrize("schemas", [False, True])
    def test_compare_reference(
        self, reference: tuple[Path, ModuleType, PreTrainedTokenizerFast], mode: str, drop: bool, schemas: bool
    ) -> None:
        # 推理模式与工具定义组合对齐参考编码器。
        _, encoder, tokenizer = reference
        messages = _conversation()
        if schemas:
            messages[0]["tools"] = [{**TOOLS[0], "namespace": {"name": "demo", "description": "Example"}}]
            messages[2]["tool_calls"][0]["namespace"] = "demo"
        messages[2]["content"] = "好！\n"
        options = {"thinking_mode": mode, "drop_thinking": drop, "reasoning_effort": 17}
        expected = encoder.encode_messages(messages, **options)
        chat = DeepseekV41ChatMessages(messages=messages, **options)
        assert chat.get_prompt() == expected
        tokenized = chat.tokenize(tokenizer)
        assert tokenized["input_ids"] == tokenizer.encode(expected, add_special_tokens=False)
        parts = expected.split(ASSISTANT_TOKEN)[1:]
        generated = [part.removeprefix("<think>").removeprefix("</think>").split(EOS)[0] + EOS for part in parts]
        assert _kept(tokenized) == tokenizer.encode("".join(generated), add_special_tokens=False)
