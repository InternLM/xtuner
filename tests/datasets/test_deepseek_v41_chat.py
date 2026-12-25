# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash chat template: rendering, supervised span and
tokenization.

The comparison with the training template of the AutoModel recipes needs the released tokenizer and
the reference checkout; it runs when ``XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`` (a checkpoint directory) and
``XTUNER_TEST_AUTOMODEL_DIR`` are set.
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
from xtuner.v1.data_proto.messages import DeepseekV41ChatMessages
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    ASSISTANT,
    BOS,
    EOS,
    SPECIAL_TOKENS,
    SYSTEM,
    USER,
    check_special_tokens,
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

WORDS = ["Hello", "world", "thanks", "for", "asking", "好的", "，", "。", "Sure", "!"]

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


def tiny_tokenizer():
    """A word-level tokenizer that carries the special tokens as added
    tokens."""
    vocabulary = {word: index for index, word in enumerate(WORDS)}
    vocabulary["[UNK]"] = len(vocabulary)
    backend = word_level(vocabulary)
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.add_special_tokens({"bos_token": BOS, "eos_token": EOS, "pad_token": EOS})
    tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
    return tokenizer


def supervised(labels):
    return [label != IGNORE_INDEX for label in labels]


def test_renders_every_message_in_place():
    messages = CONVERSATIONS["no_system_two_turns"]
    prompt = DeepseekV41ChatMessages(messages=messages).get_prompt()
    assert prompt == f"{BOS}{USER}Hello{ASSISTANT}world{EOS}{USER}thanks for asking{ASSISTANT}好的 。{EOS}"
    with_system = CONVERSATIONS["system_and_one_turn"]
    assert DeepseekV41ChatMessages(messages=with_system).get_prompt() == (
        f"{BOS}{SYSTEM}You are helpful.{USER}Hello world{ASSISTANT}Sure !{EOS}"
    )
    middle = CONVERSATIONS["system_in_the_middle_and_empty_answer"]
    assert DeepseekV41ChatMessages(messages=middle).get_prompt() == (
        f"{BOS}{USER}Hello{ASSISTANT}{EOS}{SYSTEM}New policy{ASSISTANT}world{EOS}"
    )


def test_generation_prompt_is_the_assistant_prompt():
    messages = CONVERSATIONS["prompt_only"]
    assert DeepseekV41ChatMessages(messages=messages).get_prompt(add_generation_prompt=True) == (
        f"{BOS}{USER}Hello world{ASSISTANT}"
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


def test_only_the_last_answer_is_supervised_when_the_template_says_so():
    tokenizer = tiny_tokenizer()
    messages = CONVERSATIONS["no_system_two_turns"]
    template = CHAT_TEMPLATE_MAP["deepseek-v4.1"].model_copy(update={"only_last_assistant_loss": True})
    tokenized = DeepseekV41ChatMessages(messages=messages).tokenize(tokenizer, template)
    kept = [token for token, label in zip(tokenized["input_ids"], tokenized["labels"]) if label != IGNORE_INDEX]
    assert kept == tokenizer.encode(f"好的 。{EOS}", add_special_tokens=False)
    # The caller's messages are not modified.
    assert "loss" not in messages[1]


def test_text_blocks_are_joined_by_blank_lines():
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": "world"}]},
        {"role": "assistant", "content": "Sure"},
    ]
    assert DeepseekV41ChatMessages(messages=messages).get_prompt() == f"{BOS}{USER}Hello\n\nworld{ASSISTANT}Sure{EOS}"


@pytest.mark.parametrize(
    "message, tools",
    [
        ({"role": "tool", "content": "42"}, None),
        ({"role": "assistant", "content": "x", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]}, None),
        ({"role": "assistant", "content": "x", "thinking": "let me think"}, None),
        ({"role": "user", "content": [{"type": "image_url", "image_url": {"url": "a.png"}}]}, None),
        ({"role": "user", "content": "Hello"}, [{"type": "function", "function": {"name": "f"}}]),
    ],
)
def test_what_the_template_does_not_render_is_rejected(message, tools):
    with pytest.raises(NotImplementedError):
        DeepseekV41ChatMessages(messages=[message], tools=tools).get_prompt()


def test_a_tokenizer_without_the_special_tokens_is_rejected():
    vocabulary = {word: index for index, word in enumerate(WORDS)}
    vocabulary["[UNK]"] = len(vocabulary)
    plain = PreTrainedTokenizerFast(tokenizer_object=word_level(vocabulary), unk_token="[UNK]")
    with pytest.raises(ValueError, match="single added token"):
        tokenize_deepseek_v41_chat(plain, [])


def words(count, generator):
    return " ".join(WORDS[index] for index in torch.randint(0, len(WORDS), (count,), generator=generator).tolist())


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
    assert deepseek.hash() != others and deepseek.hash().endswith("_deepseek_v41_chat_v1")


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
    input_ids, labels = tokenize_deepseek_v41_chat(tokenizer, messages, add_generation_prompt=add_generation_prompt)
    assert input_ids == theirs["input_ids"]
    assert supervised(labels) == [bool(mask) for mask in theirs["assistant_masks"]]
    # Piece by piece is the whole conversation.
    prompt = DeepseekV41ChatMessages(messages=messages).get_prompt(add_generation_prompt=add_generation_prompt)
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
