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
"""

from copy import deepcopy

import pytest
import torch
from PIL import Image
from tokenizers.normalizers import Lowercase

from xtuner._testing.deepseek_v41_vision import tiny_tokenizer, write_checkpoint_config
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    BOS,
    EOS,
    IMAGE_PLACEHOLDER,
    TEXT,
    THINK_END,
    THINK_START,
    USER,
    DeepseekV41ChatMessages,
)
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
            "thinking_mode": "chat",
            "messages": [
                {"role": "user", "content": [_image("a.png", 28, 28)]},
                {"role": "assistant", "content": "Hello"},
            ],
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

    @pytest.mark.parametrize("conflict", ["thinking_mode", "reasoning_content"])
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

    @pytest.mark.parametrize(
        "key, value",
        [
            ("thinking", True),
            ("thinking", False),
            ("enable_thinking", True),
            ("enable_thinking", False),
            ("reasoning_effort", "minimal"),
            ("reasoning_effort", "medium"),
            ("reasoning_effort", "xhigh"),
        ],
    )
    def test_reject_jinja_aliases(self, build, key, value):
        # 顶层别名不得静默生效或被忽略，缓存跳过该样本，直接读取时提示标准字段。
        messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "world"}]
        item = {key: value, "messages": messages}
        field = "reasoning_effort" if key == "reasoning_effort" else "thinking_mode"
        with pytest.raises(ValueError, match=field):
            DeepseekV41ChatMessages.from_sample(messages, item)

    @pytest.mark.parametrize("value", ["thanks", "", False])
    def test_reject_message_thinking(self, build, value):
        # 消息中的 thinking 即使是空串或 False 也应报错。
        messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "world", "thinking": value}]
        item = {"messages": messages}
        with pytest.raises(ValueError, match="thinking.*reasoning_content"):
            DeepseekV41ChatMessages.from_sample(messages, item)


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
        fn = build(min_pixels=1)
        tokenizer = fn.tokenizer
        before = tokenizer.backend_tokenizer.to_str()
        literal = THINK_END + EOS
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

    @pytest.mark.parametrize("literal", [True, False])
    @pytest.mark.parametrize(
        "index, field", [(0, "content"), (1, "content"), (2, "content"), (2, "reasoning_content"), (3, "content")]
    )
    def test_reject_text_placeholder(self, literal, index, field):
        # 即使历史推理会被丢弃，正文里的图片占位符也必须拒绝。
        messages = [
            {"role": "system", "content": "system"},
            {"role": "user", "content": "query"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "a", "function": {"name": "lookup", "arguments": {}}}],
            },
            {"role": "tool", "tool_call_id": "a", "content": "result"},
            {"role": "user", "content": "next"},
        ]
        messages[index][field] = "before" + IMAGE_PLACEHOLDER + "after"
        with pytest.raises(ValueError, match="image placeholder"):
            DeepseekV41ChatMessages(messages=messages).tokenize(tiny_tokenizer(), literal_special_tokens=literal)

    def test_literal_hash(self, build):
        # 缓存键使用实际生效的字面编码开关。
        assert (
            build().hash() == build(literal_special_tokens=True).hash() != build(literal_special_tokens=False).hash()
        )

    def test_added_tokens_refresh_literal_encoding(self, build):
        # 先填充缓存，再用大小写归一化区分扩词前后的后端快照。
        fn = build()
        tokenizer = fn.tokenizer
        fn({"messages": [{"role": "user", "content": THINK_START}]})
        tokenizer.backend_tokenizer.normalizer = Lowercase()
        tokenizer.add_tokens(["<new>"])
        ids = fn({"messages": [{"role": "user", "content": "WORLD <new>"}]})["input_ids"]
        assert tokenizer.convert_tokens_to_ids("world") in ids
        assert tokenizer.convert_tokens_to_ids("<new>") not in ids

    def test_grounding_tokens_preserved_only_in_assistant(self, build):
        # 四对开闭标签在助手正文、思考与参数键值各保留一次，在用户、工具名和结果中按字面拆分。
        vl_fn = build()
        tokenizer = vl_fn.tokenizer
        grounding = [f"<｜{prefix}{name}｜>" for name in ("ref", "box", "point", "polygon") for prefix in ("", "/")]
        tokenizer.add_tokens(grounding)
        text = "".join(grounding) + THINK_START
        item = {
            "thinking_mode": "thinking",
            "drop_thinking": False,
            "messages": [
                {"role": "user", "content": text},
                {
                    "role": "assistant",
                    "reasoning_content": text,
                    "content": text,
                    "tool_calls": [{"id": "c1", "function": {"name": text, "arguments": {text: text}}}],
                },
                {"role": "tool", "tool_call_id": "c1", "content": text},
                {"role": "assistant", "content": "ok"},
            ],
        }
        vl_out = vl_fn(item)
        text_out = DeepseekV41ChatMessages.from_sample(item["messages"], item).tokenize(tokenizer)
        ids = tokenizer.convert_tokens_to_ids(grounding)
        for field in ("input_ids", "labels"):
            assert vl_out[field] == text_out[field]
            assert [i for i in vl_out[field] if i in ids] == ids * 4
        assert vl_out["input_ids"].count(tokenizer.convert_tokens_to_ids(THINK_START)) == 2

    def test_literal_isolation_padding_truncation_and_reused_prompt(self):
        # 忽略后端 padding/truncation 且不改调用方配置；旧 prompt 作字面输入不注入额外角色控制符。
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
        chat = DeepseekV41ChatMessages.from_sample(sample["messages"], sample)
        expected = chat.tokenize(base_tok)
        actual = chat.tokenize(configured)
        assert actual["input_ids"] == expected["input_ids"]
        assert actual["labels"] == expected["labels"]
        assert configured.backend_tokenizer.padding is not None
        assert configured.backend_tokenizer.truncation is not None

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
        reused_out = DeepseekV41ChatMessages.from_sample(reused["messages"], reused).tokenize(base_tok)
        assert reused_out["input_ids"].count(base_tok.convert_tokens_to_ids(BOS)) == 1
        assert reused_out["input_ids"].count(base_tok.convert_tokens_to_ids(USER)) == 2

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

        literal = "<｜latest_reminder｜>" + THINK_START + "｜DSML｜" + THINK_END + EOS
        actual, expected = fn(sample(literal)), fn(sample("Hello"))
        ids = set(tokenizer.get_added_vocab().values()) - {tokenizer.unk_token_id}
        for field in ("input_ids", "labels"):
            assert [i for i in actual[field] if i in ids] == [i for i in expected[field] if i in ids]
        assert actual["labels"].count(tokenizer.convert_tokens_to_ids("｜DSML｜")) == 6
        assert actual["labels"].count(tokenizer.eos_token_id) == 2
