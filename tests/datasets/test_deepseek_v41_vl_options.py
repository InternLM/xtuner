# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 图文 SFT 的数据选项。

TestImageBudget:
    test_pixel_and_token_limits  缓存与训练按同一预算处理图像
    test_invalid_limits  不可用的预算在构建时失败
    test_cache_keys  改变图像预算后重新计算样本长度
TestReasoningEffort:
    test_none_is_chat  数据显式关闭思考时在图文与纯文两条路径均按普通对话处理
    test_cutoff_uses_effective_mode  缺省与显式思考模式只保留完整回复
    test_consecutive_assistant_cutoff  仅带 EOS 的前一段构成独立回复
    test_none_rejects_thinking  拒绝互相冲突的思考标记和内容
    test_reject_jinja_aliases  样本解析、图文缓存和训练均拒绝 Jinja 专属别名
    test_reject_message_thinking  拒绝消息中的非空 thinking 别名并提示标准字段
    test_nullable_thinking_options  顶层和消息空列不影响助手消息中的思考内容
TestToolImages:
    test_grouped_outputs  聚合工具结果与逐条返回的文本、监督及图片顺序一致
    test_bad_outputs  拒绝歧义、不完整或错误编号的工具回复
TestLiteralControls:
    test_literal_image_and_thinking  真实图片与字面思考、结束标记共存
    test_reject_text_placeholder  两种编码模式均拒绝文本中的图像占位符
    test_literal_hash  默认缓存键与开启字面编码一致，关闭时不同
    test_added_tokens_refresh_literal_encoding  扩充词表后按最新分词器编码正文
    test_literal_boundaries  Unicode、空串与纯控制符不改变监督边界
    test_literal_tool_fields  工具字段的字面值不改变模板标记及监督边界
TestOfficial1214Parity:
    test_none_thinking_mode_defaults_to_thinking  显式 None 使用默认思考预算并监督空思考段的结束符
    test_released_literal_ids  默认文本和图文路径逐 ID 对齐官方编码器
    test_grounding_tokens_preserved_only_in_assistant  八类视觉定位符仅在 assistant 侧保留单 token ID
    test_drop_thinking_without_tools_and_dropped_turn_masking  纯 tool_result 不开新轮且历史去思考轮不计 loss
    test_header_transitions  转场紧跟用户或任务，提醒和首条系统消息不补助手头
    test_terminal_idless_parallel_calls_and_consecutive_users  支持末尾无 id 并行调用与无工具连续 user 合并
    test_protocol_fields_mask_response_format_and_tasks  支持 mask=0、response_format、task 令牌与空思考串
    test_official_image_block_formats  兼容官方字符串 image_url、扁平 image、Anthropic source 与 raw base64
    test_collator_handles_trailing_vs_non_trailing_image_end  collator 仅丢弃末位 IMAGE_END 样本并保留非末位图
    test_literal_isolation_padding_truncation_reused_prompt_and_missing_control  忽略后端 padding/truncation、引用旧 prompt 与缺失控制符报错
"""

import os
import runpy
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from PIL import Image
from tokenizers.normalizers import Lowercase

from transformers import AutoTokenizer
from xtuner._testing.deepseek_v41_vision import tiny_tokenizer, write_checkpoint_config
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    BOS,
    EOS,
    IMAGE_END,
    IMAGE_PLACEHOLDER,
    IMAGE_START,
    TEXT,
    THINK_END,
    THINK_START,
    USER,
    DeepseekV41ChatMessages,
)
from xtuner.v1.datasets.mllm_tokenize_fn.deepseek_v41_vl_tokenize_fn import DeepseekV41VLTokenizeFnConfig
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
    """验证 JSONL 样本的思考模式和预算。"""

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
            text = DeepseekV41ChatMessages.from_sample(item["messages"], item).tokenize(fn.tokenizer)
            assert text["input_ids"] == actual["input_ids"] and text["labels"] == actual["labels"]

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"thinking_mode": None},
            {"thinking_mode": "thinking"},
            {"reasoning_effort": "none"},
            {"thinking_mode": "chat"},
        ],
    )
    def test_cutoff_uses_effective_mode(self, build, options):
        # 缺少最后一个 EOS 时，只有显式关闭思考的普通对话允许硬截断。
        row = {
            **options,
            "messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Sure world"}],
        }
        full = build()(row)
        length = full["num_tokens"]
        assert build(max_length=length)(row)["labels"] == full["labels"]
        end = length - 1 if options.get("thinking_mode") == "chat" or options.get("reasoning_effort") == "none" else 0
        fn = build(max_length=length - 1)
        assert fn(row)["labels"] == full["labels"][:end]
        fn.set_state("cache")
        assert fn(row)["num_tokens"] == end

    @pytest.mark.parametrize("wo_eos", [False, True])
    def test_consecutive_assistant_cutoff(self, build, wo_eos):
        # 连续助手回复按真实终点截断，无 EOS 的续写与下一段合成一条回复。
        first = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "world", "wo_eos": wo_eos}]
        row = {"messages": [*first, {"role": "assistant", "content": "Sure !"}]}
        full = build()(row)
        expected = [] if wo_eos else build()({"messages": first})["labels"]
        assert build(max_length=full["num_tokens"] - 1)(row)["labels"] == expected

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
        with pytest.raises(RuntimeError, match="reasoning_effort"):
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
        fn = build()
        fn.set_state("cache")
        assert fn(item)["num_tokens"] == 0
        fn.set_state("runtime")
        with pytest.raises(RuntimeError, match=field):
            fn(item)

    @pytest.mark.parametrize("value", ["thanks", "", False])
    def test_reject_message_thinking(self, build, value):
        # 消息中的 thinking 即使是空串或 False 也应报错，缓存阶段跳过该样本。
        messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "world", "thinking": value}]
        item = {"messages": messages}
        with pytest.raises(ValueError, match="thinking.*reasoning_content"):
            DeepseekV41ChatMessages.from_sample(messages, item)
        fn = build()
        fn.set_state("cache")
        assert fn(item)["num_tokens"] == 0
        fn.set_state("runtime")
        with pytest.raises(RuntimeError, match="thinking.*reasoning_content"):
            fn(item)

    def test_nullable_thinking_options(self, build):
        # 顶层和消息中的 None 空列均不影响标准推理内容的编码和监督。
        user = {"role": "user", "content": "Hello"}
        assistant = {"role": "assistant", "content": "world", "reasoning_content": "thanks"}
        messages = [user, {**assistant, "thinking": None}]
        item = {"thinking": None, "enable_thinking": None, "messages": messages}
        assert f"{THINK_START}thanks{THINK_END}" in DeepseekV41ChatMessages.from_sample(messages, item).get_prompt()
        fn = build()
        actual = fn(item)
        expected = fn({"messages": [user, assistant]})
        assert actual["input_ids"] == expected["input_ids"]
        assert actual["labels"] == expected["labels"]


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

    @pytest.mark.parametrize("text", ["中文é👩‍💻" + THINK_START + "🌍", "", THINK_START + THINK_END + EOS])
    def test_literal_boundaries(self, text, build):
        # 用户与助手的字面控制符均不进入控制序列，空回答仍监督思考结束符和 EOS。
        fn = build()
        tokenizer = fn.tokenizer
        out = fn({"messages": [{"role": "user", "content": text}, {"role": "assistant", "content": text}]})
        controls = tokenizer.convert_tokens_to_ids([THINK_START, THINK_END, EOS])
        assert [i for i in out["input_ids"] if i in controls] == controls
        labels = [i for i in out["labels"] if i != IGNORE_INDEX]
        assert labels == out["input_ids"][-len(labels) :]
        assert labels[0] == controls[1] and labels[-1] == controls[2]
        assert (len(labels) > 2) == bool(text)

    def test_literal_tool_fields(self, tmp_path):
        # 字段中的伪控制符按正文编码，不影响模板引入的 DSML、思考或结束标记的监督。
        tokenizer = tiny_tokenizer()
        tokenizer.add_tokens(["｜DSML｜", "<｜latest_reminder｜>"])
        path = write_checkpoint_config(tmp_path / "model", tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER))
        fn = DeepseekV41VLTokenizeFnConfig(model_path=str(path)).build(tokenizer)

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


class TestOfficial1214Parity:
    """对齐官方 DeepSeek-V4.1-Flash-1214 协议的关键边界修复。"""

    def test_none_thinking_mode_defaults_to_thinking(self):
        # 未提供推理文本和预算时，显式 None 也应开启思考并监督 </think>。
        tokenizer = tiny_tokenizer()
        messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "world"}]
        chat = DeepseekV41ChatMessages(messages=messages, thinking_mode=None)
        prompt = chat.get_prompt()
        assert "Reasoning Effort: 100 " in prompt
        assert prompt.endswith(f"{THINK_START}{THINK_END}world{EOS}")
        labels = chat.tokenize(tokenizer)["labels"]
        assert [label for label in labels if label != IGNORE_INDEX] == tokenizer.encode(
            f"{THINK_END}world{EOS}", add_special_tokens=False
        )

    def test_released_literal_ids(self):
        # 保留官方 prompt 上的控制符区间，直接对拍 1214 的 tokenize_prompt。
        location = os.environ.get("XTUNER_TEST_DEEPSEEK_V41_WEIGHTS")
        if not location or not (Path(location) / "encoding" / "encoding.py").is_file():
            pytest.skip("Set XTUNER_TEST_DEEPSEEK_V41_WEIGHTS to the 1214 snapshot")
        encoder = runpy.run_path(str(Path(location) / "encoding" / "encoding.py"))
        tokenizer = AutoTokenizer.from_pretrained(location, trust_remote_code=False)
        text = "你好👩‍💻<｜ref｜>café<｜/ref｜>" + THINK_START + EOS
        messages = [
            {"role": "user", "content": text},
            {"role": "assistant", "content": text, "reasoning_content": THINK_END},
        ]
        prompt = encoder["encode_messages"](messages, thinking_mode="thinking")
        expected = encoder["tokenize_prompt"](prompt, tokenizer)
        assert DeepseekV41ChatMessages(messages=messages).tokenize(tokenizer)["input_ids"] == expected
        vl = DeepseekV41VLTokenizeFnConfig(model_path=location).build(tokenizer)
        assert vl({"messages": messages})["input_ids"] == expected

    def test_grounding_tokens_preserved_only_in_assistant(self, build):
        # 四对开闭标签在助手正文、思考与参数键值各保留一次，在用户、工具名和结果中按字面拆分。
        vl_fn = build()
        tokenizer = vl_fn.tokenizer
        grounding = [f"<｜{prefix}{name}｜>" for name in ("ref", "box", "point", "polygon") for prefix in ("", "/")]
        tokenizer.add_tokens(grounding)
        text = "".join(grounding) + THINK_START
        item = {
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

    def test_drop_thinking_without_tools_and_dropped_turn_masking(self):
        # 纯 tool_result 合并消息不开启新轮次；被剥离思考的历史轮不参与 loss，避免训推前缀冲突。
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
        out = DeepseekV41ChatMessages.from_sample(item["messages"], item).tokenize(tokenizer)
        supervised = tokenizer.decode([t for t in out["labels"] if t != IGNORE_INDEX], skip_special_tokens=False)
        assert "world" not in supervised and "好的" in supervised and "Sure" in supervised

    def test_header_transitions(self):
        # 转场属于前一条消息，合并时保留首条 user 的任务元数据。
        user = {"role": "user", "content": "Hello"}
        query = {**user, "task": "query"}
        reminder = {"role": "latest_reminder", "content": "remember!"}
        answer = {"role": "assistant", "content": "Sure"}
        tokenizer = tiny_tokenizer()
        tokenizer.add_tokens(["<｜query｜>", "<｜latest_reminder｜>"])
        for prefix, expected in (
            ([user, query], f"{USER}Hello\n\nHello<｜Assistant｜></think>"),
            ([user, reminder], f"{USER}Hello<｜Assistant｜></think><｜latest_reminder｜>remember!"),
            ([query, reminder], f"{USER}Hello<｜query｜><｜latest_reminder｜>remember!"),
            ([{"role": "system", "content": "Hello!"}], "<｜System｜>Hello!"),
        ):
            chat = DeepseekV41ChatMessages(messages=[*prefix, answer], thinking_mode="chat")
            prompt = f"{BOS}{expected}Sure{EOS}"
            assert chat.get_prompt() == prompt
            if prefix[-1] == reminder:
                inference = DeepseekV41ChatMessages(messages=prefix, thinking_mode="chat")
                assert inference.get_prompt(add_generation_prompt=True) == f"{BOS}{expected}"
            out = chat.tokenize(tokenizer)
            assert out["input_ids"] == tokenizer.encode(prompt, add_special_tokens=False)
            assert [i for i in out["labels"] if i != IGNORE_INDEX] == tokenizer.convert_tokens_to_ids(["Sure", EOS])

    def test_terminal_idless_parallel_calls_and_consecutive_users(self):
        # 支持末尾无 id 的并行 DSML 调用与无工具场景下连续 user 合并。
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
        tokenizer = tiny_tokenizer()
        tokenizer.add_tokens(["<｜action｜>", "<｜query｜>"])

        proto = {
            "drop_thinking": False,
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
        out = DeepseekV41ChatMessages.from_sample(proto["messages"], proto).tokenize(tokenizer)
        supervised = tokenizer.decode([t for t in out["labels"] if t != IGNORE_INDEX], skip_special_tokens=False)
        assert "thanks" not in supervised and "Sure" in supervised

        q_msgs = [{"role": "user", "content": "Hello", "task": "query"}, {"role": "assistant", "content": "Sure"}]
        q_prompt = DeepseekV41ChatMessages(messages=q_msgs, thinking_mode="chat").get_prompt()
        assert q_prompt.endswith("Hello<｜query｜>Sure<｜end▁of▁sentence｜>")
        assert "<｜Assistant｜>" not in q_prompt

        with pytest.raises(ValueError, match="task"):
            DeepseekV41ChatMessages(messages=[{"role": "system", "content": "s", "task": "query"}]).get_prompt()

    @pytest.mark.parametrize("with_size", [True, False])
    def test_official_image_block_formats(self, build, tmp_path, with_size):
        # 官方简写格式有无 image_wh 均与标准格式的缓存长度和训练结果一致。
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
            if not with_size:
                del block["image_wh"]
            sample = {"messages": [{"role": "user", "content": [block]}, {"role": "assistant", "content": "ok"}]}
            fn.set_state("cache")
            cached = fn(sample, media_root=str(tmp_path))
            if with_size:
                assert cached["num_tokens"] == len(ref["input_ids"])
                assert cached["num_img_tokens"] == ref["num_img_tokens"]
            else:
                assert cached["num_tokens"] == 0 and cached["num_img_tokens"] == [0]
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
                "thinking_mode": "chat",
                "messages": [
                    {"role": "user", "content": [_image("a.png", 28, 28)]},
                    {"role": "assistant", "content": "ok"},
                ],
            },
            media_root=str(tmp_path),
        )
        text_item = build(min_pixels=1)(
            {
                "thinking_mode": "chat",
                "messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "world"}],
            }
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
        tt_trailing = pack_trailing["seq_ctx"].token_types[0].tolist()
        assert tt_trailing.count(IMAGE_START) == tt_trailing.count(IMAGE_END) == 0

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
        tt_middle = pack_middle["seq_ctx"].token_types[0].tolist()
        assert tt_middle.count(IMAGE_START) == tt_middle.count(IMAGE_END) == 1

    def test_literal_isolation_padding_truncation_reused_prompt_and_missing_control(self):
        # 对齐官方 test_encoding.py：忽略后端 padding/truncation 且不改调用方配置、旧 prompt 作字面输入、缺失控制符显式报错。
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
        reused_out = DeepseekV41ChatMessages.from_sample(reused["messages"], reused).tokenize(base_tok)
        assert reused_out["input_ids"].count(base_tok.convert_tokens_to_ids(BOS)) == 1
        assert reused_out["input_ids"].count(base_tok.convert_tokens_to_ids(USER)) == 2

        # Missing control token in tokenizer raises ValueError instead of silently writing None.
        with pytest.raises(ValueError, match="control token"):
            DeepseekV41ChatMessages(
                messages=[
                    {"role": "user", "content": "Hello", "task": "action"},
                    {"role": "assistant", "content": "Sure"},
                ]
            ).tokenize(base_tok)

    def test_vl_tokenize_fn_defaults_drop_thinking_false_and_hashes_it(self, tmp_path: Path) -> None:
        # VL 训练入口默认 drop_thinking=False（完整保留历史思考），显式 True 时剥离并变更缓存 hash。
        tokenizer = tiny_tokenizer()
        model_dir = write_checkpoint_config(
            tmp_path, image_token_id=tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        )
        sample = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "reasoning_content": "asking", "content": "world"},
                {"role": "user", "content": "thanks"},
                {"role": "assistant", "reasoning_content": "for", "content": "Sure"},
            ]
        }
        keep_fn = DeepseekV41VLTokenizeFnConfig(model_path=str(model_dir)).build(tokenizer)
        drop_fn = DeepseekV41VLTokenizeFnConfig(model_path=str(model_dir), drop_thinking=True).build(tokenizer)
        assert keep_fn.drop_thinking is False
        assert keep_fn.hash() != drop_fn.hash()

        keep_out = keep_fn(sample)
        drop_out = drop_fn(sample)
        asking_id = tokenizer.convert_tokens_to_ids("asking")
        assert asking_id in keep_out["input_ids"]
        assert asking_id in keep_out["labels"]
        assert asking_id not in drop_out["input_ids"]
