# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 图文 SFT 的数据选项。

TestImageBudget:
    test_pixel_and_token_limits  缓存与训练按同一预算处理图像
    test_invalid_limits  不可用的预算在构建时失败
    test_cache_keys  改变图像预算后重新计算样本长度
TestReasoningEffort:
    test_none_is_chat  数据显式关闭思考时在图文与纯文两条路径均按普通对话处理
    test_none_rejects_thinking  拒绝互相冲突的思考标记和内容
TestToolImages:
    test_grouped_outputs  聚合工具结果与逐条返回的文本、监督及图片顺序一致
    test_bad_outputs  拒绝歧义、不完整或错误编号的工具回复
TestLiteralControls:
    test_literal_image_and_thinking  图片、思考与结束符的字面值不会冒充真实标记
    test_literal_tool_fields  工具字段的字面值不改变模板标记及监督边界
TestOfficial1214Parity:
    test_grounding_tokens_preserved_only_in_assistant  八类视觉定位符仅在 assistant 侧保留单 token ID
    test_drop_thinking_without_tools_and_dropped_turn_masking  纯 tool_result 不开新轮且历史去思考轮不计 loss
    test_terminal_idless_parallel_calls_and_consecutive_users  支持末尾无 id 并行调用与无工具连续 user 合并
    test_protocol_fields_mask_response_format_and_tasks  支持 mask=0、response_format、task 令牌与空思考串
    test_official_image_block_formats  兼容官方字符串 image_url、扁平 image、Anthropic source 与 raw base64
    test_collator_handles_trailing_vs_non_trailing_image_end  collator 仅丢弃末位 IMAGE_END 样本并保留非末位图
    test_literal_isolation_padding_truncation_reused_prompt_and_missing_control  忽略后端 padding/truncation、引用旧 prompt 与缺失控制符报错
"""

from copy import deepcopy

import pytest
import torch
from PIL import Image

from xtuner._testing.deepseek_v41_vision import tiny_tokenizer, write_checkpoint_config
from xtuner.v1.data_proto.messages.deepseek_v41_chat import EOS, IMAGE_PLACEHOLDER, TEXT, THINK_END, THINK_START
from xtuner.v1.datasets.mllm_tokenize_fn.deepseek_v41_vl_tokenize_fn import DeepseekV41VLTokenizeFnConfig
from xtuner.v1.datasets.sft_tokenize_fn.openai import OpenaiTokenizeFunctionConfig
from xtuner.v1.utils import IGNORE_INDEX


@pytest.fixture
def build(tmp_path):
    tokenizer = tiny_tokenizer()
    image_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
    model_path = write_checkpoint_config(tmp_path / "checkpoint", image_id)

    def make(**options):
        return DeepseekV41VLTokenizeFnConfig(model_path=str(model_path), **options).build(tokenizer)

    return make


def _image(name, width, height):
    return {"type": "image_url", "image_url": {"url": name, "image_wh": [width, height]}}


class TestImageBudget:
    """同一张图片在预处理、缓存和训练时使用相同的尺寸与 token 预算。"""

    @pytest.mark.parametrize(
        "options, grid, span_length",
        [
            ({"min_pixels": 84**2}, 6, 8),
            ({"max_pixels": 210**2}, 15, 32),
            ({"max_image_tokens": 14}, 9, 14),
            ({"max_pixels": 210**2, "max_image_tokens": 8}, 6, 8),
        ],
    )
    def test_pixel_and_token_limits(self, build, tmp_path, options, grid, span_length):
        # 先算长度再生成图片，确认缓存无需读图，且视觉区段包含换行及首尾标记。
        fn = build(**options)
        item = {
            "messages": [
                {"role": "user", "content": [_image("a.png", 28, 28)]},
                {"role": "assistant", "content": "Hello"},
            ]
        }
        fn.set_state("cache")
        cached = fn(item)
        Image.new("RGB", (28, 28)).save(tmp_path / "a.png")
        fn.set_state("runtime")
        actual = fn(item, media_root=str(tmp_path))
        assert cached["num_tokens"] == len(actual["input_ids"]) == span_length + 6
        assert actual["image_grid_thw"].tolist() == [[1, grid, grid]]
        assert cached["num_img_tokens"] == actual["num_img_tokens"] == [grid**2]
        assert actual["pixel_values"].shape == (grid**2, 3, 14, 14)
        assert (actual["token_types"] != TEXT).sum().item() == span_length
        assert all(label == IGNORE_INDEX for label in actual["labels"][:-2])

    @pytest.mark.parametrize(
        "options",
        [
            {"min_pixels": 0},
            {"max_pixels": 195},
            {"max_image_tokens": 3},
            {"min_pixels": 400, "max_pixels": 399},
        ],
    )
    def test_invalid_limits(self, build, options):
        # 参数错误应在读取训练数据前暴露。
        with pytest.raises(ValueError, match="pixels|tokens"):
            build(**options)

    def test_cache_keys(self, build):
        # 覆盖任一尺寸限制都需要新的缓存，不能污染同一检查点的后续实例。
        baseline = build().hash()
        assert (
            len(
                {
                    baseline,
                    build(min_pixels=42**2).hash(),
                    build(max_pixels=840**2).hash(),
                    build(max_image_tokens=32).hash(),
                }
            )
            == 4
        )
        assert build().hash() == baseline


class TestReasoningEffort:
    """验证 JSONL 数据中的非思考对话。"""

    @pytest.mark.parametrize("with_image", [False, True])
    def test_none_is_chat(self, build, tmp_path, with_image):
        # 数据用 none 表示关闭思考，普通文本和图片的监督范围都应与 chat 模式一致。
        user = [_image("a.png", 42, 42)] if with_image else "Hello"
        item = {
            "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": "world"}],
            "reasoning_effort": "none",
        }
        original = deepcopy(item)
        expected = {"messages": original["messages"], "thinking_mode": "chat"}
        fn = build(min_pixels=1)
        fn.set_state("cache")
        cached = fn(item)
        if with_image:
            Image.new("RGB", (42, 42)).save(tmp_path / "a.png")
        fn.set_state("runtime")
        actual = fn(item, media_root=str(tmp_path))
        chat = fn(expected, media_root=str(tmp_path))
        assert item == original
        assert cached["num_tokens"] == actual["num_tokens"] > 0
        assert cached["num_img_tokens"] == actual["num_img_tokens"] == chat["num_img_tokens"]
        assert actual["input_ids"] == chat["input_ids"]
        assert actual["labels"] == chat["labels"]
        assert sum(x != IGNORE_INDEX for x in actual["labels"]) == 2
        if not with_image:
            text = OpenaiTokenizeFunctionConfig(chat_template="deepseek-v4.1").build(tiny_tokenizer())(item)
            assert text["input_ids"] == actual["input_ids"] and text["labels"] == actual["labels"]

    @pytest.mark.parametrize("conflict", ["thinking_mode", "reasoning_content", "thinking"])
    def test_none_rejects_thinking(self, build, conflict):
        # 关闭思考却带有思考内容的样本应报错，不能悄悄丢掉标注。
        item = {"reasoning_effort": "none", "messages": [{"role": "assistant", "content": "Hello"}]}
        if conflict == "thinking_mode":
            item[conflict] = "thinking"
        else:
            item["messages"][0][conflict] = "world"
        fn = build()
        fn.set_state("cache")
        assert fn(item)["num_tokens"] == 0
        fn.set_state("runtime")
        with pytest.raises(ValueError, match="reasoning_effort"):
            fn(item)


def _with_replies(outputs):
    return {
        "messages": [
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": key, "function": {"name": "lookup", "arguments": {"key": key}}} for key in ("a", "b")
                ],
            },
            {"role": "tool", "content": outputs},
            {"role": "assistant", "content": "thanks"},
        ]
    }


class TestToolImages:
    """结构化工具回复按发起调用时的顺序配对。"""

    def test_grouped_outputs(self, build, tmp_path):
        # 两张图片按 b、a 返回，文本与红蓝像素必须一起恢复为 a、b。
        a = [{"type": "text", "text": "Hello"}, _image("a.png", 84, 42)]
        b = [_image("b.png", 42, 84), {"type": "text", "text": "world"}]
        item = _with_replies([{"id": "b", "output": b}, {"id": "a", "output": a}])
        original = deepcopy(item)
        separate = deepcopy(item)
        separate["messages"][2:3] = [
            {"role": "tool", "tool_call_id": "a", "content": a},
            {"role": "tool", "tool_call_id": "b", "content": b},
        ]
        fn = build(min_pixels=1)
        fn.set_state("cache")
        cached = fn(item)
        Image.new("RGB", (84, 42), "red").save(tmp_path / "a.png")
        Image.new("RGB", (42, 84), "blue").save(tmp_path / "b.png")
        fn.set_state("runtime")
        actual = fn(item, media_root=str(tmp_path))
        expected = fn(separate, media_root=str(tmp_path))
        assert item == original
        assert cached["num_tokens"] == actual["num_tokens"]
        assert cached["num_img_tokens"] == actual["num_img_tokens"] == [18, 18]
        for key in ("input_ids", "labels"):
            assert actual[key] == expected[key]
        for key in ("token_types", "image_grid_thw", "pixel_values"):
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        assert actual["image_grid_thw"].tolist() == [[1, 3, 6], [1, 6, 3]]
        assert actual["pixel_values"][[0, 18], :, 0, 0].tolist() == [[1, -1, -1], [-1, -1, 1]]

    @pytest.mark.parametrize("second", [{"id": "b"}, {"id": "a", "output": "dup"}, {"id": "c", "output": "bad"}])
    def test_bad_outputs(self, build, second):
        # 缓存可跳过脏样本，训练直接读取同一行时必须报错。
        fn = build()
        item = _with_replies([{"id": "a", "output": "ok"}, second])
        fn.set_state("cache")
        assert fn(item)["num_tokens"] == 0
        fn.set_state("runtime")
        with pytest.raises(RuntimeError, match="output|Duplicate|Unknown"):
            fn(item)


class TestLiteralControls:
    """只有模板插入的控制标记和真实图片可以产生对应 ID。"""

    def test_literal_image_and_thinking(self, build, tmp_path):
        # 同一轮既有真实图像和思考标记，又有用户和助手引用的同名字符串。
        fn = build(min_pixels=1, literal_special_tokens=True)
        tokenizer = fn.tokenizer
        before = tokenizer.backend_tokenizer.to_str()
        literal = IMAGE_PLACEHOLDER + THINK_END + EOS
        item = {
            "messages": [
                {"role": "user", "content": [_image("a.png", 42, 42), {"type": "text", "text": literal}]},
                {"role": "assistant", "reasoning_content": literal, "content": "Hello" + literal},
            ]
        }
        fn.set_state("cache")
        cache = fn(item)
        Image.new("RGB", (42, 42)).save(tmp_path / "a.png")
        fn.set_state("runtime")
        out = fn(item, media_root=str(tmp_path))
        assert cache["num_tokens"] == len(out["input_ids"])
        assert cache["num_img_tokens"] == out["num_img_tokens"] == [9]
        for marker, count in ((IMAGE_PLACEHOLDER, 4), (THINK_START, 1), (THINK_END, 1), (EOS, 1)):
            assert out["input_ids"].count(tokenizer.convert_tokens_to_ids(marker)) == count
        assert out["labels"].count(tokenizer.convert_tokens_to_ids(THINK_END)) == 1
        assert out["labels"].count(tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)) == 0
        assert out["labels"][-1] == tokenizer.eos_token_id
        assert before == tokenizer.backend_tokenizer.to_str()
        assert fn.hash() != build(min_pixels=1).hash()

    def test_literal_tool_fields(self, tmp_path):
        # 字段中的伪控制符按正文编码，不影响模板引入的 DSML、思考或结束标记的监督。
        tokenizer = tiny_tokenizer()
        tokenizer.add_tokens(["｜DSML｜", "<｜latest_reminder｜>"])
        path = write_checkpoint_config(tmp_path / "model", tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER))
        fn = DeepseekV41VLTokenizeFnConfig(model_path=str(path), literal_special_tokens=True).build(tokenizer)

        def sample(value):
            return {
                "tools": [{"function": {"name": "lookup", "description": value}}],
                "messages": [
                    {"role": "system", "content": value},
                    {"role": "user", "content": value},
                    {
                        "role": "assistant",
                        "content": value,
                        "reasoning_content": value,
                        "tool_calls": [{"id": "a", "function": {"name": value, "arguments": {value: value}}}],
                    },
                    {"role": "tool", "content": [{"id": "a", "output": [value]}]},
                    {"role": "latest_reminder", "content": value},
                    {"role": "assistant", "content": value},
                ],
            }

        literal = "<｜latest_reminder｜>" + THINK_START + "｜DSML｜" + THINK_END + EOS + IMAGE_PLACEHOLDER
        actual, expected = fn(sample(literal)), fn(sample("Hello"))
        ids = set(tokenizer.get_added_vocab().values()) - {tokenizer.unk_token_id}
        for field in ("input_ids", "labels"):
            assert [i for i in actual[field] if i in ids] == [i for i in expected[field] if i in ids]
        assert actual["labels"].count(tokenizer.convert_tokens_to_ids("｜DSML｜")) == 6
        assert actual["labels"].count(tokenizer.eos_token_id) == 2


class TestOfficial1214Parity:
    """对齐官方 DeepSeek-V4.1-Flash-1214 协议的关键边界修复。"""

    def test_grounding_tokens_preserved_only_in_assistant(self, tmp_path):
        # 官方 8 类视觉定位符在 assistant 正文/思考/工具参数键值保持单 token ID，在 user/tool 保持普通文本。
        tokenizer = tiny_tokenizer()
        grounding = [
            "<｜ref｜>",
            "<｜/ref｜>",
            "<｜box｜>",
            "<｜/box｜>",
            "<｜point｜>",
            "<｜/point｜>",
            "<｜polygon｜>",
            "<｜/polygon｜>",
        ]
        tokenizer.add_tokens(grounding)
        path = write_checkpoint_config(tmp_path / "model", tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER))
        vl_fn = DeepseekV41VLTokenizeFnConfig(model_path=str(path), literal_special_tokens=True).build(tokenizer)
        text_fn = OpenaiTokenizeFunction(tokenizer, "deepseek-v4.1", literal_special_tokens=True)

        text = "<｜ref｜>item<｜/ref｜> " + THINK_START
        item = {
            "thinking_mode": "thinking",
            "messages": [
                {"role": "user", "content": text},
                {
                    "role": "assistant",
                    "reasoning_content": "<｜point｜>1,2<｜/point｜><｜polygon｜>0,0<｜/polygon｜>",
                    "content": "<｜box｜>3,4<｜/box｜>",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "mark<｜ref｜>", "arguments": {"<｜ref｜>k<｜/ref｜>": text}},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c1", "content": text},
                {"role": "assistant", "reasoning_content": "done", "content": "ok"},
            ],
        }
        vl_out, text_out = vl_fn(item), text_fn(item)
        assert vl_out["input_ids"] == text_out["input_ids"]
        assert vl_out["labels"] == text_out["labels"]
        assert vl_out["input_ids"].count(tokenizer.convert_tokens_to_ids("<｜ref｜>")) == 2
        assert vl_out["input_ids"].count(tokenizer.convert_tokens_to_ids("<｜box｜>")) == 1
        assert vl_out["input_ids"].count(tokenizer.convert_tokens_to_ids("<｜point｜>")) == 1
        assert vl_out["input_ids"].count(tokenizer.convert_tokens_to_ids("<｜polygon｜>")) == 1
        assert vl_out["input_ids"].count(tokenizer.convert_tokens_to_ids(THINK_START)) == 2

    def test_drop_thinking_without_tools_and_dropped_turn_masking(self):
        # 纯 tool_result 合并消息不开启新轮次；被剥离思考的历史轮不参与 loss，避免训推前缀冲突。
        from xtuner.v1.data_proto.messages.deepseek_v41_chat import DeepseekV41ChatMessages

        tokenizer = tiny_tokenizer()
        item = {
            "thinking_mode": "thinking",
            "drop_thinking": True,
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "reasoning_content": "asking", "content": "world"},
                {"role": "user", "content": "thanks"},
                {
                    "role": "assistant",
                    "reasoning_content": "好的",
                    "content": "",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "lookup", "arguments": {}}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": "ok"},
                {"role": "assistant", "reasoning_content": "for", "content": "Sure"},
            ],
        }
        prompt = DeepseekV41ChatMessages.from_sample(item["messages"], item).get_prompt()
        assert "asking" not in prompt and "<think>好的</think>" in prompt and "<think>for</think>" in prompt
        out = OpenaiTokenizeFunction(tokenizer, "deepseek-v4.1")(item)
        supervised = tokenizer.decode([t for t in out["labels"] if t != IGNORE_INDEX], skip_special_tokens=False)
        assert "world" not in supervised and "好的" in supervised and "Sure" in supervised

    def test_terminal_idless_parallel_calls_and_consecutive_users(self):
        # 支持末尾无 id 的并行 DSML 调用与无工具场景下连续 user 合并。
        from xtuner.v1.data_proto.messages.deepseek_v41_chat import DeepseekV41ChatMessages

        parallel = {
            "thinking_mode": "chat",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "user", "content": "world"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "a", "arguments": {}}},
                        {"type": "function", "function": {"name": "b", "arguments": {}}},
                    ],
                },
            ],
        }
        prompt = DeepseekV41ChatMessages.from_sample(parallel["messages"], parallel).get_prompt()
        assert prompt.count("<｜User｜>") == 1 and "Hello\n\nworld" in prompt

    def test_protocol_fields_mask_response_format_and_tasks(self):
        # 支持 mask=0、response_format、action/query 等 task 令牌、空 reasoning_content=""，并拒绝非 user 的 task。
        from xtuner.v1.data_proto.messages.deepseek_v41_chat import DeepseekV41ChatMessages

        tokenizer = tiny_tokenizer()
        tokenizer.add_tokens(["<｜action｜>", "<｜query｜>"])
        fn = OpenaiTokenizeFunction(tokenizer, "deepseek-v4.1")

        proto = {
            "messages": [
                {"role": "system", "content": "sys", "response_format": {"type": "object"}},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "reasoning_content": "", "content": "thanks", "mask": 0},
                {"role": "user", "content": "world", "task": "action"},
                {"role": "assistant", "content": "Sure"},
            ],
        }
        prompt = DeepseekV41ChatMessages.from_sample(proto["messages"], proto).get_prompt()
        assert "## Response Format:" in prompt and "<｜action｜>" in prompt and "Reasoning Effort:" in prompt
        out = fn(proto)
        supervised = tokenizer.decode([t for t in out["labels"] if t != IGNORE_INDEX], skip_special_tokens=False)
        assert "thanks" not in supervised and "Sure" in supervised

        q_msgs = [{"role": "user", "content": "Hello", "task": "query"}, {"role": "assistant", "content": "Sure"}]
        q_prompt = DeepseekV41ChatMessages(messages=q_msgs, thinking_mode="chat").get_prompt()
        assert q_prompt.endswith("Hello<｜query｜>Sure<｜end▁of▁sentence｜>")
        assert "<｜Assistant｜>" not in q_prompt

        with pytest.raises(ValueError, match="task"):
            DeepseekV41ChatMessages(messages=[{"role": "system", "content": "s", "task": "query"}]).get_prompt()

    def test_official_image_block_formats(self, build, tmp_path):
        # 兼容官方字符串 image_url、扁平 image、Anthropic source 与 raw base64（带 image_wh 时 cache/runtime 一致）。
        import base64
        import io

        buf = io.BytesIO()
        Image.new("RGB", (28, 28), "red").save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        Image.new("RGB", (28, 28), "red").save(tmp_path / "a.png")

        fn = build(min_pixels=1)
        fn.set_state("runtime")
        ref = fn(
            {
                "messages": [
                    {"role": "user", "content": [_image("a.png", 28, 28)]},
                    {"role": "assistant", "content": "ok"},
                ]
            },
            media_root=str(tmp_path),
        )
        for block in (
            {"type": "image_url", "image_url": "a.png", "image_wh": [28, 28]},
            {"type": "image", "url": "a.png", "image_wh": [28, 28]},
            {"type": "image", "data": b64, "image_wh": [28, 28]},
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/png", "data": b64},
                "image_wh": [28, 28],
            },
        ):
            sample = {"messages": [{"role": "user", "content": [block]}, {"role": "assistant", "content": "ok"}]}
            fn.set_state("cache")
            assert fn(sample)["num_tokens"] == len(ref["input_ids"])
            fn.set_state("runtime")
            out = fn(sample, media_root=str(tmp_path))
            assert out["input_ids"] == ref["input_ids"]
            assert torch.equal(out["pixel_values"], ref["pixel_values"])

    def test_collator_handles_trailing_vs_non_trailing_image_end(self, build, tmp_path):
        # 仅当以 IMAGE_END 结尾的样本位于 pack 末尾时丢弃；非末位样本后接其他文本时完整保留其视觉 span。
        from xtuner.v1.datasets.collator import deepseek_v41_vl_sft_collator

        Image.new("RGB", (28, 28), "red").save(tmp_path / "a.png")
        fn = build(min_pixels=1, max_length=6)
        fn.set_state("runtime")
        # BOS(1) + USER(1) + 1x1 image span(4) = 6 tokens, ending on IMAGE_END.
        img_end_item = fn(
            {
                "messages": [
                    {"role": "user", "content": [_image("a.png", 28, 28)]},
                    {"role": "assistant", "content": "ok"},
                ]
            },
            media_root=str(tmp_path),
        )
        text_item = build(min_pixels=1)(
            {"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "world"}]}
        )

        # Case 1: trailing item ending on IMAGE_END is discarded before causal shift.
        (pack_trailing,) = deepseek_v41_vl_sft_collator(
            [[img_end_item]],
            pack_max_length=16,
            padding_token_idx=0,
            image_token_id=fn.image_token_id,
            downsample_ratio=fn.sizing.downsample_ratio,
            pack_to_max_length=False,
            pad_chunk_size=4,
        )
        mm_trailing = pack_trailing["seq_ctx"].mm_token_type_ids[0].tolist()
        assert mm_trailing.count(1) == mm_trailing.count(4) == 0

        # Case 2: non-trailing item ending on IMAGE_END followed by a text item keeps its image span intact.
        (pack_middle,) = deepseek_v41_vl_sft_collator(
            [[img_end_item, text_item]],
            pack_max_length=32,
            padding_token_idx=0,
            image_token_id=fn.image_token_id,
            downsample_ratio=fn.sizing.downsample_ratio,
            pack_to_max_length=False,
            pad_chunk_size=4,
        )
        mm_middle = pack_middle["seq_ctx"].mm_token_type_ids[0].tolist()
        assert mm_middle.count(1) == mm_middle.count(4) == 1

    def test_literal_isolation_padding_truncation_reused_prompt_and_missing_control(self):
        # 对齐官方 test_encoding.py：忽略后端 padding/truncation 且不改调用方配置、旧 prompt 作字面输入、缺失控制符显式报错。
        from xtuner.v1.data_proto.messages.deepseek_v41_chat import BOS, USER, DeepseekV41ChatMessages

        base_tok = tiny_tokenizer()
        configured = tiny_tokenizer()
        configured.backend_tokenizer.enable_padding(length=16, pad_id=2)
        configured.backend_tokenizer.enable_truncation(max_length=2)

        sample = {
            "thinking_mode": "thinking",
            "messages": [
                {"role": "user", "content": "Hello world thanks for asking " + THINK_START},
                {"role": "assistant", "reasoning_content": "好的", "content": "Sure"},
            ],
        }
        expected = OpenaiTokenizeFunction(base_tok, "deepseek-v4.1", literal_special_tokens=True)(sample)
        actual = OpenaiTokenizeFunction(configured, "deepseek-v4.1", literal_special_tokens=True)(sample)
        assert actual["input_ids"] == expected["input_ids"]
        assert actual["labels"] == expected["labels"]
        assert configured.backend_tokenizer.padding is not None
        assert configured.backend_tokenizer.truncation is not None

        # Passing a previously rendered prompt back as user/tool text must not inject extra role controls.
        previous = DeepseekV41ChatMessages(
            messages=[{"role": "user", "content": "Hello"}], thinking_mode="chat"
        ).get_prompt()
        reused = {
            "thinking_mode": "chat",
            "messages": [
                {"role": "user", "content": previous},
                {
                    "role": "assistant",
                    "content": "Sure",
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "echo", "arguments": {}}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": previous},
                {"role": "assistant", "content": "world"},
            ],
        }
        reused_out = OpenaiTokenizeFunction(base_tok, "deepseek-v4.1", literal_special_tokens=True)(reused)
        assert reused_out["input_ids"].count(base_tok.convert_tokens_to_ids(BOS)) == 1
        assert reused_out["input_ids"].count(base_tok.convert_tokens_to_ids(USER)) == 2

        # Missing control token in tokenizer raises ValueError instead of silently writing None.
        with pytest.raises(ValueError, match="control token"):
            OpenaiTokenizeFunction(base_tok, "deepseek-v4.1")(
                {
                    "messages": [
                        {"role": "user", "content": "Hello", "task": "action"},
                        {"role": "assistant", "content": "Sure"},
                    ]
                }
            )
