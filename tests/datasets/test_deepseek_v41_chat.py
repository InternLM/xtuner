# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash chat template: rendering, supervised span and
tokenization.

The comparison with the training template of the AutoModel recipes needs the released tokenizer and
the reference checkout; it runs when ``XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`` (a checkpoint directory) and
``XTUNER_TEST_AUTOMODEL_DIR`` are set.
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
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace

from transformers import AutoTokenizer, PreTrainedTokenizerFast
from xtuner.v1.data_proto.messages import DeepseekV41ChatMessages
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    ASSISTANT,
    ASSISTANT_TOKEN,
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
from xtuner.v1.datasets.sft_tokenize_fn.openai import OpenaiTokenizeFunction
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
    "message",
    [
        {"role": "developer", "content": "unknown role"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "a.png"}}]},
        {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": "result.png"}}]},
    ],
)
def test_what_the_template_does_not_render_is_rejected(message):
    messages = [message]
    if message["role"] == "tool":
        messages.insert(0, {"role": "assistant", "tool_calls": [CALL]})
    with pytest.raises(NotImplementedError):
        DeepseekV41ChatMessages(messages=messages).get_prompt()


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
    function = OpenaiTokenizeFunction(tokenizer, chat_template="deepseek-v4.1")
    item = {"messages": CONVERSATIONS["system_and_one_turn"]}
    tokenized = function(item)
    expected_ids, expected_labels = tokenize_deepseek_v41_chat(tokenizer, item["messages"])
    assert tokenized["input_ids"] == expected_ids and tokenized["labels"] == expected_labels
    assert tokenized["num_tokens"] == len(expected_ids)
    truncated = OpenaiTokenizeFunction(tokenizer, chat_template="deepseek-v4.1", max_length=5)(item)
    assert truncated["input_ids"] == expected_ids[:5] and truncated["labels"] == expected_labels[:5]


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
    @pytest.mark.parametrize(
        "effort,budget", [(None, 75), ("low", 50), ("high", 75), ("max", 100), (1, 1), (100, 100)]
    )
    def test_generation_header_and_budget(self, effort: str | int | None, budget: int) -> None:
        chat = DeepseekV41ChatMessages(
            messages=[{"role": "user", "content": "Hello"}], thinking_mode="thinking", reasoning_effort=effort
        )
        prompt = chat.get_prompt(add_generation_prompt=True)
        assert prompt.startswith(f"{BOS}{SYSTEM}Reasoning Effort: {budget} ")
        assert prompt.endswith(f"{USER}Hello{ASSISTANT_TOKEN}<think>")
        assert _kept(chat.tokenize(tiny_tokenizer(), add_generation_prompt=True)) == []

    @pytest.mark.parametrize("effort", [True, False, 0, 101, 1.5, "medium", "75"])
    def test_reject_invalid_budget(self, effort: Any) -> None:
        with pytest.raises(ValueError, match="reasoning_effort"):
            DeepseekV41ChatMessages(messages=_conversation(), reasoning_effort=effort).get_prompt()

    def test_thinking_history_and_mode(self) -> None:
        messages = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "thinking": "old", "content": "world"},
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
        with pytest.raises(ValueError, match="Conflicting"):
            DeepseekV41ChatMessages(messages=[{**messages[1], "reasoning_content": "other"}]).get_prompt()

    def test_sft_supervises_reasoning_calls_answer_and_eos(self) -> None:
        tokenizer = tiny_tokenizer()
        sample = {"messages": _conversation(), "tools": TOOLS, "reasoning_effort": 32}
        original = copy.deepcopy(sample)
        chat = DeepseekV41ChatMessages(**sample)
        prompt = chat.get_prompt()
        assert "Reasoning Effort: 32 " in prompt
        assert f"world</think>Sure{DSML}{EOS}{USER}<tool_result>result</tool_result>" in prompt
        fn = OpenaiTokenizeFunction(tokenizer, chat_template="deepseek-v4.1")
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

    def test_text_tokenizer_checks_the_message_list(self) -> None:
        fn = OpenaiTokenizeFunction(tiny_tokenizer(), chat_template="deepseek-v4.1")
        messages = _conversation()
        assert fn(messages)["labels"] == fn({"dialogs": messages})["labels"]
        assert fn({"messages": []})["num_tokens"] == 0
        with pytest.raises(ValueError, match="a list of messages"):
            fn({"messages": {"role": "user", "content": "Hello"}})

    @pytest.mark.parametrize("include_first_id", [True, False])
    def test_parallel_calls_result_order_and_typed_parameters(self, include_first_id: bool) -> None:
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

    def test_rejects_ambiguous_or_unsafe_content(self) -> None:
        messages = _conversation()
        messages[2]["tool_calls"][0]["function"]["name"] = "a::lookup"
        messages[2]["tool_calls"][0]["namespace"] = "b"
        with pytest.raises(ValueError, match="namespace"):
            DeepseekV41ChatMessages(messages=messages).get_prompt()
        for index, field in ((2, "reasoning_content"), (3, "content")):
            messages = _conversation()
            messages[index][field] = "<｜deepseek_image｜>"
            with pytest.raises(ValueError, match="placeholder"):
                DeepseekV41ChatMessages(messages=messages).get_prompt()


class TestStructuredSFT:
    @pytest.mark.parametrize("wo_eos", [False, True])
    def test_keeps_only_whole_supervised_replies(self, wo_eos: bool) -> None:
        tokenizer = tiny_tokenizer()
        messages = _conversation()
        messages[2]["wo_eos"] = wo_eos
        messages[2]["reasoning_content"] = f"hello {EOS} world"
        row = {"messages": messages, "tools": TOOLS}
        full = OpenaiTokenizeFunction(tokenizer, "deepseek-v4.1")
        first = full({**row, "messages": messages[:3]})
        cut = first["num_tokens"]
        length = full(row)["num_tokens"]
        for limit, expected in ((1, 0), (cut - 1, 0), (cut, cut), (cut + 1, cut), (length - 1, cut), (length, length)):
            fn = OpenaiTokenizeFunction(tokenizer, "deepseek-v4.1", max_length=limit)
            result = fn(row)
            assert result["num_tokens"] == expected
            for key in ("input_ids", "labels"):
                assert result[key] == full(row)[key][:expected]
            fn.set_state("cache")
            assert fn(row)["num_tokens"] == expected

    def test_cut_inside_reasoning_drops_row_even_after_literal_eos(self) -> None:
        tokenizer = tiny_tokenizer()
        row = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "thinking": f"world{EOS}thanks", "content": "Sure"},
            ]
        }
        full = OpenaiTokenizeFunction(tokenizer, "deepseek-v4.1")(row)
        limit = full["labels"].index(tokenizer.convert_tokens_to_ids(EOS)) + 1
        limited = OpenaiTokenizeFunction(tokenizer, "deepseek-v4.1", max_length=limit)
        assert limited(row)["num_tokens"] == 0

    @pytest.mark.parametrize("only_last", [True, False])
    def test_cut_does_not_unmask_old_responses(self, only_last: bool) -> None:
        row = {"messages": _conversation(), "tools": TOOLS}
        tokenizer = tiny_tokenizer()
        size = OpenaiTokenizeFunction(tokenizer, "deepseek-v4.1")(row)["num_tokens"]
        fn = OpenaiTokenizeFunction(tokenizer, "deepseek-v4.1", max_length=size - 1)
        if only_last:
            fn.chat_template = fn.chat_template.model_copy(update={"only_last_assistant_loss": True})
        else:
            row["messages"][2]["loss"] = False
        assert fn(row)["num_tokens"] == 0

    def test_length_budget_is_part_of_the_cache_key(self) -> None:
        tokenizer = tiny_tokenizer()
        keys = [
            OpenaiTokenizeFunction(tokenizer, "deepseek-v4.1", tokenizer_hash="toy", max_length=n).hash()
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
        calls = [{**CALL, "id": key} for key in call_ids]
        messages = [{"role": "assistant", "content": "", "tool_calls": calls}]
        messages.extend({"role": "tool", "tool_call_id": key, "content": "result"} for key in result_ids)
        with pytest.raises(ValueError, match=error):
            DeepseekV41ChatMessages(messages=messages).get_prompt()

    @pytest.mark.parametrize("field", ["content", "content_blocks"])
    def test_orphan_result_block(self, field: str) -> None:
        message = {"role": "user", field: [{"type": "tool_result", "content": "orphan"}]}
        with pytest.raises(ValueError, match="without a preceding"):
            DeepseekV41ChatMessages(messages=[message]).get_prompt()

    @pytest.mark.parametrize("followup", ["user", "assistant"])
    def test_only_a_terminal_call_can_omit_its_results(self, followup: str) -> None:
        messages = _conversation()[:3]
        assert DeepseekV41ChatMessages(messages=messages).get_prompt()
        messages.append({"role": followup, "content": "next"})
        with pytest.raises(ValueError, match="Missing tool results"):
            DeepseekV41ChatMessages(messages=messages).get_prompt()

    @pytest.mark.parametrize("conflict", ["call", "result"])
    def test_conflicting_ids_are_rejected(self, conflict: str) -> None:
        messages = _conversation()
        if conflict == "call":
            messages[2]["tool_calls"][0]["function"]["id"] = "b"
        else:
            messages[3]["tool_use_id"] = "b"
        with pytest.raises(ValueError, match="Conflicting tool call IDs"):
            DeepseekV41ChatMessages(messages=messages).get_prompt()

    def test_missing_last_id_is_inferred_after_matching_named_results(self) -> None:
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
        messages = _conversation()
        del messages[2]["tool_calls"][0]["id"]
        assert "<tool_result>result</tool_result>" in DeepseekV41ChatMessages(messages=messages).get_prompt()

    def test_ids_are_scoped_to_one_turn(self) -> None:
        messages = _conversation()
        messages.extend(_conversation()[2:])
        chat = DeepseekV41ChatMessages(messages=messages)
        assert chat.get_prompt().count("<tool_result>result") == 2
        messages.append({"role": "tool", "tool_call_id": "a", "content": "late"})
        with pytest.raises(ValueError, match="without a preceding"):
            DeepseekV41ChatMessages(messages=messages).get_prompt()


@pytest.fixture(scope="module")
def reference() -> tuple[Path, ModuleType, PreTrainedTokenizerFast]:
    location = CHECKPOINT
    if not location or not (Path(location) / "encoding" / "encoding.py").is_file():
        pytest.skip("Set XTUNER_TEST_DEEPSEEK_V41_WEIGHTS to a release with encoding/encoding.py")
    path = Path(location)
    spec = importlib.util.spec_from_file_location("dsv41_reference_encoding", path / "encoding" / "encoding.py")
    assert spec and spec.loader
    encoder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(encoder)
    return path / "encoding" / "tests", encoder, AutoTokenizer.from_pretrained(path, trust_remote_code=False)


class TestReleasedEncoding:
    @pytest.mark.parametrize("mode", ["chat", "thinking"])
    def test_supervised_tokens_parse_as_a_tool_completion(
        self, reference: tuple[Path, ModuleType, PreTrainedTokenizerFast], mode: str
    ) -> None:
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

    @pytest.mark.parametrize("number", [1, 2, 3])
    def test_release_golden(self, reference: tuple[Path, ModuleType, PreTrainedTokenizerFast], number: int) -> None:
        directory, _, tokenizer = reference
        data = json.loads((directory / f"test_input_{number}.json").read_text())
        sample = {"messages": data, "thinking_mode": "chat"} if isinstance(data, list) else data
        chat = DeepseekV41ChatMessages(**sample)
        expected = (directory / f"test_output_{number}.txt").read_text()
        assert chat.get_prompt() == expected
        assert chat.tokenize(tokenizer)["input_ids"] == tokenizer.encode(expected, add_special_tokens=False)

    def test_reject_release_image_input(self, reference: tuple[Path, ModuleType, PreTrainedTokenizerFast]) -> None:
        directory, _, tokenizer = reference
        messages = json.loads((directory / "test_input_5.json").read_text())
        if isinstance(messages, dict):
            messages = messages["messages"]
        with pytest.raises(NotImplementedError, match="image_url"):
            DeepseekV41ChatMessages(messages=messages).tokenize(tokenizer)

    @pytest.mark.parametrize("mode", ["chat", "thinking"])
    @pytest.mark.parametrize("drop", [False, True])
    @pytest.mark.parametrize("schemas", [False, True])
    def test_compare_reference(
        self, reference: tuple[Path, ModuleType, PreTrainedTokenizerFast], mode: str, drop: bool, schemas: bool
    ) -> None:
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
