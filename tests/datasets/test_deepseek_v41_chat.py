# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash chat template: rendering, supervised span and
tokenization, with text blocks and with image blocks.

The comparisons with the released tokenizer and with the processor of the AutoModel recipes need
``XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`` (a checkpoint directory) and, for AutoModel,
``XTUNER_TEST_AUTOMODEL_DIR``.

TestImageBlocks:
    test_system_and_assistant_images  系统和助手图片不参与监督，助手正文和 EOS 遵循 loss
    test_latest_reminder_is_text_only  提醒消息仅接受文本
"""

import hashlib
import inspect
import os
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace

from transformers import AutoTokenizer, PreTrainedTokenizerFast
from xtuner._testing.deepseek_v41_vision import WORDS, tiny_tokenizer
from xtuner.v1.data_proto.messages import DeepseekV41ChatMessages
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    ASSISTANT,
    ASSISTANT_TOKEN,
    BOS,
    EOS,
    IMAGE,
    IMAGE_NEW_LINE,
    IMAGE_PLACEHOLDER,
    SPECIAL_TOKENS,
    SYSTEM,
    TEXT,
    THINK_END,
    THINK_START,
    USER,
    check_special_tokens,
    image_span,
    render_deepseek_v41_chat,
    tokenize_deepseek_v41_chat,
)
from xtuner.v1.data_proto.templates import CHAT_TEMPLATE_MAP
from xtuner.v1.datasets.sft_tokenize_fn.openai import (
    DeepseekV41TokenizeFunction,
    OpenaiTokenizeFunction,
    OpenaiTokenizeFunctionConfig,
)
from xtuner.v1.utils import IGNORE_INDEX


CHECKPOINT = os.environ.get("XTUNER_TEST_DEEPSEEK_V41_WEIGHTS")
REFERENCE = os.environ.get("XTUNER_TEST_AUTOMODEL_DIR")
REFERENCE_TEMPLATE = "examples/llm_finetune/deepseek_v41/tulu3_chat_template.jinja"
DEFAULT_PREFIX = (
    f"{BOS}{SYSTEM}Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
)


CONVERSATIONS = {
    "system_and_one_turn": [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hello world"},
        {"role": "assistant", "content": "Sure !"},
    ],
    "no_system_two_turns": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "world"},
        {"role": "user", "content": "thanks for asking"},
        {"role": "assistant", "content": "好的 。"},
    ],
    "system_in_the_middle_and_empty_answer": [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": ""},
        {"role": "system", "content": "New policy"},
        {"role": "assistant", "content": "world"},
    ],
    "prompt_only": [{"role": "user", "content": "Hello world"}],
}


def word_level(vocabulary):
    """A word-level tokenizer backend that splits on whitespace."""
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return backend


def placeholder_id(tokenizer):
    return tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)


def supervised(labels):
    return [label != IGNORE_INDEX for label in labels]


def words(count, generator):
    return " ".join(WORDS[index] for index in torch.randint(0, len(WORDS), (count,), generator=generator).tolist())


def test_renders_every_message_in_place():
    # 默认开启思考，历史轮丢弃思考内容，当前轮即使没有推理文本也保留空思考段。
    assistant = f"{ASSISTANT_TOKEN}{THINK_START}{THINK_END}"
    messages = CONVERSATIONS["no_system_two_turns"]
    prompt = DeepseekV41ChatMessages(messages=messages).get_prompt()
    assert prompt == f"{DEFAULT_PREFIX}{USER}Hello{ASSISTANT}world{EOS}{USER}thanks for asking{assistant}好的 。{EOS}"
    with_system = CONVERSATIONS["system_and_one_turn"]
    assert DeepseekV41ChatMessages(messages=with_system).get_prompt() == (
        f"{DEFAULT_PREFIX}You are helpful.{USER}Hello world{assistant}Sure !{EOS}"
    )
    middle = CONVERSATIONS["system_in_the_middle_and_empty_answer"]
    assert DeepseekV41ChatMessages(messages=middle).get_prompt() == (
        f"{DEFAULT_PREFIX}{USER}Hello{ASSISTANT}{EOS}{SYSTEM}New policy{assistant}world{EOS}"
    )


def test_generation_prompt_is_the_assistant_prompt():
    messages = CONVERSATIONS["prompt_only"]
    assert DeepseekV41ChatMessages(messages=messages).get_prompt(add_generation_prompt=True) == (
        f"{DEFAULT_PREFIX}{USER}Hello world{ASSISTANT_TOKEN}{THINK_START}"
    )


def piece_tokens(tokenizer, piece):
    """The tokens of one rendered piece."""
    if piece.special:
        return [tokenizer.convert_tokens_to_ids(piece.text)]
    return tokenizer.encode(piece.text, add_special_tokens=False)


def test_only_the_answer_and_its_end_are_supervised():
    tokenizer = tiny_tokenizer()
    for messages in CONVERSATIONS.values():
        input_ids, labels = tokenize_deepseek_v41_chat(tokenizer, messages)
        pieces = render_deepseek_v41_chat(messages)
        assert input_ids == [token for piece in pieces for token in piece_tokens(tokenizer, piece)]
        kept = [token for token, label in zip(input_ids, labels) if label != IGNORE_INDEX]
        assert kept == [token for piece in pieces if piece.supervised for token in piece_tokens(tokenizer, piece)]
        assert len(input_ids) == len(labels) and input_ids[0] == tokenizer.bos_token_id


def test_an_answer_can_be_left_out_of_the_loss():
    tokenizer = tiny_tokenizer()
    messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "world", "loss": False}]
    _, labels = tokenize_deepseek_v41_chat(tokenizer, messages)
    assert not any(supervised(labels))


def test_an_answer_whose_loss_is_null_is_supervised():
    # 序列化过的消息把没写的 loss 写成 null：这条回答照常参与损失，和没写这个键一样。
    tokenizer = tiny_tokenizer()
    messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "world", "loss": None}]
    _, labels = tokenize_deepseek_v41_chat(tokenizer, messages)
    assert any(supervised(labels))


def test_only_the_last_answer_is_supervised_when_the_template_says_so():
    tokenizer = tiny_tokenizer()
    messages = CONVERSATIONS["no_system_two_turns"]
    template = CHAT_TEMPLATE_MAP["deepseek-v4.1"].model_copy(update={"only_last_assistant_loss": True})
    tokenized = DeepseekV41ChatMessages(messages=messages, thinking_mode="chat").tokenize(tokenizer, template)
    kept = [token for token, label in zip(tokenized["input_ids"], tokenized["labels"]) if label != IGNORE_INDEX]
    assert kept == tokenizer.encode(f"好的 。{EOS}", add_special_tokens=False)
    # The caller's messages are not modified.
    assert "loss" not in messages[1]


def test_text_blocks_are_joined_by_blank_lines():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": "world"}]},
        {"role": "assistant", "content": "Sure"},
    ]
    prompt = DeepseekV41ChatMessages(messages=messages, thinking_mode="chat").get_prompt()
    assert prompt == f"{BOS}{USER}Hello\n\nworld{ASSISTANT}Sure{EOS}"


@pytest.mark.parametrize(
    "message",
    [
        {"role": "unknown", "content": "42"},
        {"role": "user", "content": [{"type": "video_url", "video_url": {"url": "a.mp4"}}]},
        {"role": "tool", "content": [{"type": "video_url", "video_url": {"url": "result.mp4"}}]},
    ],
)
def test_what_the_template_does_not_render_is_rejected(message):
    messages = [message]
    if message["role"] == "tool":
        messages.insert(0, {"role": "assistant", "tool_calls": [{"function": {"name": "lookup", "arguments": {}}}]})
    with pytest.raises(NotImplementedError):
        DeepseekV41ChatMessages(messages=messages).get_prompt()


def _image(url="a.png"):
    return {"type": "image_url", "image_url": {"url": url}}


def _text(text):
    return {"type": "text", "text": text}


def _tokens(tokenizer, text, supervised=False):
    """Token IDs, labels and token types of a text between the tokens the
    template adds."""
    ids = tokenizer.encode(text, add_special_tokens=False) if text else []
    return ids, ids if supervised else [IGNORE_INDEX] * len(ids), [TEXT] * len(ids)


def _special(tokenizer, token, supervised=False):
    ids = [tokenizer.convert_tokens_to_ids(token)]
    return ids, ids if supervised else [IGNORE_INDEX], [TEXT]


def _span(n_llm_h, n_llm_w, image_token_id):
    ids, types = image_span(n_llm_h, n_llm_w, image_token_id)
    return ids, [IGNORE_INDEX] * len(ids), types


def test_a_tokenizer_without_the_special_tokens_is_rejected():
    vocabulary = {word: index for index, word in enumerate(WORDS)}
    vocabulary["[UNK]"] = len(vocabulary)
    plain = PreTrainedTokenizerFast(tokenizer_object=word_level(vocabulary), unk_token="[UNK]")
    with pytest.raises(ValueError, match="single added token"):
        tokenize_deepseek_v41_chat(plain, [])


def test_pieces_tokenize_like_the_whole_conversation():
    """The special tokens split the conversation, so encoding piece by piece
    changes nothing."""
    generator = torch.Generator().manual_seed(0)
    tokenizer = tiny_tokenizer()
    for _ in range(50):
        messages = []
        if torch.rand((), generator=generator).item() < 0.5:
            messages.append({"role": "system", "content": words(3, generator)})
        for _ in range(int(torch.randint(1, 6, (1,), generator=generator))):
            messages.append({"role": "user", "content": words(4, generator)})
            messages.append({"role": "assistant", "content": words(3, generator)})
        prompt = DeepseekV41ChatMessages(messages=messages).get_prompt()
        whole = tokenizer.encode(prompt, add_special_tokens=False)
        assert tokenize_deepseek_v41_chat(tokenizer, messages)[0] == whole


def test_sft_tokenize_function_uses_the_template():
    tokenizer = tiny_tokenizer()
    function = OpenaiTokenizeFunctionConfig(chat_template="deepseek-v4.1").build(tokenizer, tokenizer_hash="test")
    assert isinstance(function, DeepseekV41TokenizeFunction)
    item = {"messages": CONVERSATIONS["system_and_one_turn"]}
    tokenized = function(item)
    expected_ids, expected_labels = tokenize_deepseek_v41_chat(tokenizer, item["messages"])
    assert tokenized["input_ids"] == expected_ids and tokenized["labels"] == expected_labels
    assert tokenized["num_tokens"] == len(expected_ids)
    item["thinking_mode"] = "chat"
    expected_ids, expected_labels = tokenize_deepseek_v41_chat(tokenizer, item["messages"], thinking_mode="chat")
    truncated = OpenaiTokenizeFunctionConfig(chat_template="deepseek-v4.1", max_length=5).build(tokenizer)(item)
    assert truncated["input_ids"] == expected_ids[:5] and truncated["labels"] == expected_labels[:5]


def test_the_entry_point_of_the_other_templates_keeps_its_hash():
    # OpenaiTokenizeFunction.hash 把 __call__ 和 __init__ 的源码算进去：模板要是加在这两个方法里，别的
    # 模型的数据集缓存就全废了。这两串是上游这两个方法的源码哈希。
    source_hash = "".join(
        hashlib.sha256(inspect.getsource(method).encode()).hexdigest()[:16]
        for method in (OpenaiTokenizeFunction.__call__, OpenaiTokenizeFunction.__init__)
    )
    assert source_hash == "03f39bf4364d3db106466b9f0237573b"
    tokenizer = tiny_tokenizer()
    others = OpenaiTokenizeFunction(tokenizer, "qwen3", tokenizer_hash="test").hash()
    deepseek = OpenaiTokenizeFunctionConfig(chat_template="deepseek-v4.1").build(tokenizer, tokenizer_hash="test")
    assert deepseek.hash() != others and deepseek.hash().endswith("_deepseek_v41_chat_v7_None")


def test_ordered_messages_not_stale_and_none_content_blocks_fall_back():
    chat = DeepseekV41ChatMessages(
        messages=[
            {"role": "user", "content": "first", "content_blocks": None},
            {"role": "assistant", "content": "reply", "content_blocks": None},
        ],
        thinking_mode="chat",
    )
    first_prompt = chat.get_prompt()
    assert "first" in first_prompt and "reply" in first_prompt
    copied = chat.model_copy(update={"messages": [{"role": "user", "content": "second"}]})
    assert "second" in copied.get_prompt() and "first" not in copied.get_prompt()
    tool_chat = DeepseekV41ChatMessages(
        messages=[
            {"role": "user", "content": "q"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "tool_out", "content_blocks": None},
            {"role": "assistant", "content": "done"},
        ],
        thinking_mode="chat",
    )
    assert "tool_out" in tool_chat.get_prompt()


needs_reference = pytest.mark.skipif(
    not (CHECKPOINT and REFERENCE), reason="set XTUNER_TEST_DEEPSEEK_V41_WEIGHTS and XTUNER_TEST_AUTOMODEL_DIR"
)


@needs_reference
@pytest.mark.parametrize("name", sorted(CONVERSATIONS))
@pytest.mark.parametrize("add_generation_prompt", [False, True])
def test_matches_the_reference_training_template(name, add_generation_prompt):
    """Token for token, and supervised token for supervised token, like the
    AutoModel Tulu3 recipe."""
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, trust_remote_code=False)
    template = (Path(REFERENCE) / REFERENCE_TEMPLATE).read_text(encoding="utf-8")
    messages = CONVERSATIONS[name]
    theirs = tokenizer.apply_chat_template(
        messages,
        chat_template=template,
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
        add_generation_prompt=add_generation_prompt,
    )
    input_ids, labels = tokenize_deepseek_v41_chat(
        tokenizer, messages, thinking_mode="chat", add_generation_prompt=add_generation_prompt
    )
    assert input_ids == theirs["input_ids"]
    assert supervised(labels) == [bool(mask) for mask in theirs["assistant_masks"]]
    # Piece by piece is the whole conversation.
    chat = DeepseekV41ChatMessages(messages=messages, thinking_mode="chat")
    prompt = chat.get_prompt(add_generation_prompt=add_generation_prompt)
    assert tokenizer.decode(input_ids) == prompt
    print(
        f"{name}, generation prompt={add_generation_prompt}: {len(input_ids)} tokens, "
        f"{sum(supervised(labels))} supervised"
    )


@needs_reference
def test_special_tokens_are_single_tokens_of_the_released_tokenizer():
    """Every special token of the layout is one added token of the released
    tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, trust_remote_code=False)
    check_special_tokens(tokenizer)
    print("special token IDs:", {token: tokenizer.convert_tokens_to_ids(token) for token in SPECIAL_TOKENS})


needs_checkpoint = pytest.mark.skipif(not CHECKPOINT, reason="set XTUNER_TEST_DEEPSEEK_V41_WEIGHTS")


class TestImageBlocks:
    """图片占位符、展开顺序与监督范围。"""

    def test_image_blocks_render_as_placeholders(self):
        """An image block is the placeholder, and the text blocks around it are
        joined by blank lines: the rendering of the official encoder."""
        answer = {"role": "assistant", "content": "Sure"}
        cases = [
            ([_image(), _text("What is this?")], f"{USER}{IMAGE_PLACEHOLDER}\n\nWhat is this?"),
            ([_text("Look"), _image(), _text("What is this?")], f"{USER}Look\n\n{IMAGE_PLACEHOLDER}\n\nWhat is this?"),
            ([_text("Look"), _image()], f"{USER}Look\n\n{IMAGE_PLACEHOLDER}"),
            ([_image(), _text(""), _image()], f"{USER}{IMAGE_PLACEHOLDER}\n\n\n\n{IMAGE_PLACEHOLDER}"),
            ([_image()], f"{USER}{IMAGE_PLACEHOLDER}"),
            ([_text("Hello"), _text("world")], f"{USER}Hello\n\nworld"),
        ]
        for blocks, rendered in cases:
            messages = [{"role": "user", "content": blocks}, answer]
            prompt = DeepseekV41ChatMessages(messages=messages, thinking_mode="chat").get_prompt()
            assert prompt == f"{BOS}{rendered}{ASSISTANT}Sure{EOS}"

    def test_the_text_template_takes_no_images(self):
        tokenizer = tiny_tokenizer()
        messages = [{"role": "user", "content": [_image(), _text("What is this?")]}]
        with pytest.raises(NotImplementedError, match="takes no images"):
            tokenize_deepseek_v41_chat(tokenizer, messages)
        with pytest.raises(NotImplementedError, match="takes no images"):
            DeepseekV41ChatMessages(messages=messages).tokenize(tokenizer)
        # The configuration picks the tokenizer function of the template.
        with pytest.raises(NotImplementedError, match="takes no images"):
            OpenaiTokenizeFunctionConfig(chat_template="deepseek-v4.1").build(tokenizer)({"messages": messages})

    @pytest.mark.parametrize("loss", [True, False])
    def test_system_and_assistant_images(self, loss):
        # 图片前后的助手正文和 EOS 遵循 loss，系统消息和所有图片始终不参与监督。
        tokenizer = tiny_tokenizer()
        messages = [
            {"role": "system", "content": [_image(), _text("Hello")]},
            {"role": "user", "content": "Look"},
            {"role": "assistant", "content": [_text("Sure"), _image(), _text("world")], "loss": loss},
        ]
        chat = DeepseekV41ChatMessages(messages=messages, thinking_mode="chat")
        assert chat.get_prompt() == (
            f"{BOS}{SYSTEM}{IMAGE_PLACEHOLDER}\n\nHello{USER}Look{ASSISTANT}Sure\n\n{IMAGE_PLACEHOLDER}\n\nworld{EOS}"
        )
        spans = [image_span(1, 2, 99), image_span(2, 1, 99)]
        item = chat.tokenize_with_images(tokenizer, image_spans=spans)
        labels = item["labels"]
        image_labels = [label for label, kind in zip(labels, item["token_types"], strict=True) if kind != TEXT]
        assert image_labels == [IGNORE_INDEX] * sum(len(ids) for ids, _ in spans)
        expected = tokenizer.encode(f"Sure world{EOS}", add_special_tokens=False) if loss else []
        assert [label for label in labels if label != IGNORE_INDEX] == expected

    def test_latest_reminder_is_text_only(self):
        # latest_reminder 仍只接收文本。
        with pytest.raises(NotImplementedError, match="latest_reminder"):
            DeepseekV41ChatMessages(messages=[{"role": "latest_reminder", "content": [_image()]}]).get_prompt()

    def test_a_text_that_spells_the_placeholder_is_refused(self):
        for content in (f"Look {IMAGE_PLACEHOLDER}", [_text(f"Look {IMAGE_PLACEHOLDER}")]):
            for messages in (
                [{"role": "user", "content": content}],
                [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": content}],
            ):
                with pytest.raises(ValueError, match="image placeholder"):
                    DeepseekV41ChatMessages(messages=messages).get_prompt()

    def test_images_are_expanded_into_their_spans(self):
        """Two images, of 1 x 2 and 2 x 1 tokens, between text blocks."""
        tokenizer = tiny_tokenizer()
        messages = [
            {"role": "user", "content": [_text("Look"), _image("a.png"), _image("b.png"), _text("What is this?")]},
            {"role": "assistant", "content": "Sure"},
            {"role": "user", "content": "thanks"},
            {"role": "assistant", "content": "world"},
        ]
        chat = DeepseekV41ChatMessages(messages=messages, thinking_mode="chat")
        tokenized = chat.tokenize_with_images(tokenizer, image_spans=[image_span(1, 2, 99), image_span(2, 1, 99)])
        expected = [
            _special(tokenizer, BOS),
            _special(tokenizer, USER),
            _tokens(tokenizer, "Look\n\n"),
            _span(1, 2, 99),
            _tokens(tokenizer, "\n\n"),
            _span(2, 1, 99),
            _tokens(tokenizer, "\n\nWhat is this?"),
            _special(tokenizer, ASSISTANT_TOKEN),
            _special(tokenizer, THINK_END),
            _tokens(tokenizer, "Sure", supervised=True),
            _special(tokenizer, EOS, supervised=True),
            _special(tokenizer, USER),
            _tokens(tokenizer, "thanks"),
            _special(tokenizer, ASSISTANT_TOKEN),
            _special(tokenizer, THINK_END),
            _tokens(tokenizer, "world", supervised=True),
            _special(tokenizer, EOS, supervised=True),
        ]
        for column, name in enumerate(("input_ids", "labels", "token_types")):
            assert tokenized[name] == [token for entry in expected for token in entry[column]]
        assert tokenized["token_types"].count(IMAGE) == 4

        # The loss can be kept on the last answer only; the caller's messages are not modified.
        template = CHAT_TEMPLATE_MAP["deepseek-v4.1"].model_copy(update={"only_last_assistant_loss": True})
        tokenized = chat.tokenize_with_images(
            tokenizer, template, image_spans=[image_span(1, 2, 99), image_span(2, 1, 99)]
        )
        kept = [token for token, label in zip(tokenized["input_ids"], tokenized["labels"]) if label != IGNORE_INDEX]
        assert kept == tokenizer.encode(f"world{EOS}", add_special_tokens=False)
        assert "loss" not in messages[1]

    def test_a_span_count_that_differs_from_the_placeholders_is_refused(self):
        tokenizer = tiny_tokenizer()
        one, two = [{"role": "user", "content": [_image()]}], [{"role": "user", "content": [_image(), _image()]}]
        span = [image_span(1, 1, 99)]
        with pytest.raises(RuntimeError, match="2 image placeholders, got 1 image spans"):
            DeepseekV41ChatMessages(messages=two).tokenize_with_images(tokenizer, image_spans=span)
        with pytest.raises(RuntimeError, match="1 image placeholders, got 2 image spans"):
            DeepseekV41ChatMessages(messages=one).tokenize_with_images(tokenizer, image_spans=span * 2)

    def test_image_pieces_tokenize_like_the_whole_conversation(self):
        """The placeholders split the conversation, so encoding piece by piece
        changes nothing."""
        tokenizer = tiny_tokenizer()
        placeholder = placeholder_id(tokenizer)
        spans = [image_span(1, 1, placeholder), image_span(2, 2, placeholder)]
        generator = torch.Generator().manual_seed(0)
        for _ in range(50):
            blocks = [_image(), _text(words(3, generator)), _image("b.png")]
            if torch.rand((), generator=generator).item() < 0.5:
                blocks.insert(0, _text(words(2, generator)))
            if torch.rand((), generator=generator).item() < 0.5:
                blocks.append(_text(""))
            messages = [{"role": "user", "content": blocks}]
            for _ in range(int(torch.randint(1, 4, (1,), generator=generator))):
                messages.append({"role": "assistant", "content": words(3, generator)})
                if torch.rand((), generator=generator).item() < 0.5:
                    messages.append({"role": "system", "content": words(2, generator)})
                messages.append({"role": "user", "content": words(4, generator)})

            prompt = DeepseekV41ChatMessages(messages=messages).get_prompt()
            expanded = []
            images = iter(spans)
            for token in tokenizer.encode(prompt, add_special_tokens=False):
                expanded.extend(next(images)[0] if token == placeholder else [token])
            tokenized = DeepseekV41ChatMessages(messages=messages).tokenize_with_images(tokenizer, image_spans=spans)
            assert tokenized["input_ids"] == expanded
            assert len(tokenized["labels"]) == len(tokenized["token_types"]) == len(expanded)

    @needs_checkpoint
    def test_image_pieces_tokenize_like_the_whole_prompt_with_the_released_tokenizer(self):
        """The blank lines around a placeholder come out the same whether the
        conversation is encoded whole or piece by piece."""
        tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, trust_remote_code=False)
        placeholder = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        messages = [
            {"role": "system", "content": "You are helpful."},
            {
                "role": "user",
                "content": [_text("Look at these:"), _image(), _text(""), _image("b.png"), _text("What is this?")],
            },
            {"role": "assistant", "content": "Sure !"},
            {"role": "user", "content": "And now?"},
        ]
        spans = [image_span(16, 22, placeholder), image_span(13, 13, placeholder)]
        chat = DeepseekV41ChatMessages(messages=messages)
        expanded = []
        images = iter(spans)
        for token in tokenizer.encode(chat.get_prompt(), add_special_tokens=False):
            expanded.extend(next(images)[0] if token == placeholder else [token])
        tokenized = chat.tokenize_with_images(tokenizer, image_spans=spans)
        assert tokenized["input_ids"] == expanded
        assert tokenized["token_types"].count(IMAGE_NEW_LINE) == 16 + 13
