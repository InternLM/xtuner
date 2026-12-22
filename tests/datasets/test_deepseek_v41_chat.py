# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1-Flash chat template: rendering, supervised span and
tokenization, with text blocks and with image blocks.

The comparisons with the released tokenizer and with the processor of the AutoModel recipes need
``XTUNER_TEST_DEEPSEEK_V41_WEIGHTS`` (a checkpoint directory) and, for AutoModel,
``XTUNER_TEST_AUTOMODEL_DIR``.
"""

import os
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace

from transformers import AutoTokenizer, PreTrainedTokenizerFast
from xtuner._testing.deepseek_v41_vision import tiny_tokenizer
from xtuner.v1.data_proto.messages import DeepseekV41ChatMessages
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    ASSISTANT,
    ASSISTANT_TOKEN,
    BOS,
    DSML_TOKEN,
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


def placeholder_id(tokenizer):
    return tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)


def supervised(labels):
    return [label != IGNORE_INDEX for label in labels]


def words(count, generator):
    return " ".join(WORDS[index] for index in torch.randint(0, len(WORDS), (count,), generator=generator).tolist())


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
        ({"role": "assistant", "content": "x", "thinking": "let me think"}, None),
        ({"role": "user", "content": [{"type": "video_url", "video_url": {"url": "a.mp4"}}]}, None),
    ],
)
def test_what_the_template_does_not_render_is_rejected(message, tools):
    with pytest.raises(NotImplementedError):
        DeepseekV41ChatMessages(messages=[message], tools=tools).get_prompt()


def test_tools_without_a_system_message_are_dropped_as_the_official_encoder_does():
    messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Sure"}]
    prompt = DeepseekV41ChatMessages(messages=messages, tools=TOOLS).get_prompt(
        enable_thinking=True, reasoning_effort="max"
    )
    assert prompt.startswith(f"{BOS}{SYSTEM}Reasoning Effort: 100 ")
    assert "## Tools" not in prompt
    assert prompt.endswith(f"{USER}Hello{ASSISTANT_TOKEN}{THINK_START}{THINK_END}Sure{EOS}")


def test_the_schemas_render_after_a_synthesized_system_message():
    """``synthesize_system_for_tools`` gives what an empty system message in the sample gives."""
    chat_messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Sure"}]
    messages = [
        {"role": "user", "content": "Hello"},
        {"role": "assistant", "content": "Sure", "reasoning_content": "hm"},
    ]
    with_empty = [chat_messages, messages]

    def pair(conversation):
        explicit = DeepseekV41ChatMessages(messages=[{"role": "system", "content": ""}, *conversation], tools=TOOLS)
        synthesized = DeepseekV41ChatMessages(messages=conversation, tools=TOOLS, synthesize_system_for_tools=True)
        return explicit, synthesized

    # The system token, then the schemas: an empty content leaves no separator of its own.
    explicit, synthesized = pair(chat_messages)
    assert synthesized.get_prompt() == explicit.get_prompt()
    assert synthesized.get_prompt().startswith(f"{BOS}{SYSTEM}\n\n## Tools\n\nYou have access to a set of tools")
    assert synthesized.get_prompt().endswith(f"{USER}Hello{ASSISTANT}Sure{EOS}")
    # In thinking mode the effort line keeps its place, after the system token and before the schemas.
    thinking = {"enable_thinking": True, "reasoning_effort": "max"}
    effort_line = "Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)"
    for conversation in with_empty:
        explicit, synthesized = pair(conversation)
        assert synthesized.get_prompt(**thinking) == explicit.get_prompt(**thinking)
        assert synthesized.get_prompt(**thinking).startswith(f"{BOS}{SYSTEM}{effort_line}\n\n\n\n## Tools\n\n")
    # The sample is not modified.
    assert messages[0]["role"] == "user"
    tokenizer = tiny_tokenizer()
    for conversation in with_empty:
        ids, labels = tokenize_deepseek_v41_chat(
            tokenizer, conversation, tools=TOOLS, enable_thinking=True, synthesize_system_for_tools=True
        )
        expected_ids, expected_labels = tokenize_deepseek_v41_chat(
            tokenizer, [{"role": "system", "content": ""}, *conversation], tools=TOOLS, enable_thinking=True
        )
        assert (ids, labels) == (expected_ids, expected_labels)
        # Nothing of the synthesized header is supervised.
        first_user = ids.index(tokenizer.convert_tokens_to_ids(USER))
        assert all(label == IGNORE_INDEX for label in labels[:first_user])


def test_the_option_leaves_a_conversation_without_tools_alone():
    messages = [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Sure"}]
    with_system = [{"role": "system", "content": "S"}, *messages]
    for enable_thinking in (False, True):
        for conversation, tools in ((messages, None), (with_system, TOOLS)):
            plain = DeepseekV41ChatMessages(messages=conversation, tools=tools)
            flagged = DeepseekV41ChatMessages(messages=conversation, tools=tools, synthesize_system_for_tools=True)
            assert flagged.get_prompt(enable_thinking=enable_thinking) == plain.get_prompt(
                enable_thinking=enable_thinking
            )


def test_the_schemas_do_not_move_to_a_system_message_of_the_middle():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "system", "content": "Budget is low"},
        {"role": "assistant", "content": "a"},
    ]
    # The official encoder hangs the schemas on the first message, whatever the later ones are.
    assert "## Tools" not in DeepseekV41ChatMessages(messages=messages, tools=TOOLS).get_prompt()
    synthesized = DeepseekV41ChatMessages(messages=messages, tools=TOOLS, synthesize_system_for_tools=True)
    assert (
        synthesized.get_prompt()
        == DeepseekV41ChatMessages(messages=[{"role": "system", "content": ""}, *messages], tools=TOOLS).get_prompt()
    )
    assert synthesized.get_prompt().count("## Tools") == 1
    assert synthesized.get_prompt().index("## Tools") < synthesized.get_prompt().index(f"{USER}q")


def test_the_tokenize_function_takes_the_option_and_keys_its_cache_on_it():
    tokenizer = tiny_tokenizer()
    item = {"messages": [{"role": "user", "content": "Hello"}], "tools": TOOLS}
    dropped = OpenaiTokenizeFunction(tokenizer, chat_template="deepseek-v4.1")(item)
    kept = OpenaiTokenizeFunction(tokenizer, chat_template="deepseek-v4.1", synthesize_system_for_tools=True)(item)
    expected_ids, expected_labels = tokenize_deepseek_v41_chat(
        tokenizer, [{"role": "system", "content": ""}, *item["messages"]], tools=TOOLS
    )
    assert kept["input_ids"] == expected_ids and kept["labels"] == expected_labels
    assert len(kept["input_ids"]) > len(dropped["input_ids"])
    hashes = [
        OpenaiTokenizeFunction(tokenizer, chat_template="deepseek-v4.1", synthesize_system_for_tools=flag).hash()
        for flag in (False, True)
    ]
    assert hashes[0] != hashes[1]
    with pytest.raises(ValueError, match="deepseek-v4.1"):
        OpenaiTokenizeFunction(tokenizer, chat_template="glm5.3", synthesize_system_for_tools=True)


TOOLS = [{"type": "function", "function": {"name": "f", "description": "F", "parameters": {"type": "object"}}}]
TOOL_CALLS = [{"id": "c1", "function": {"name": "f", "arguments": {"x": 1, "why": "ok"}}}]
TOOL_EPISODE = [
    {"role": "system", "content": "S"},
    {"role": "user", "content": "q"},
    {"role": "assistant", "content": "", "reasoning_content": "hm", "tool_calls": TOOL_CALLS},
    {"role": "tool", "tool_call_id": "c1", "content": "42"},
    {"role": "assistant", "content": "done", "reasoning_content": "final"},
]

DSML_BLOCK = (
    f"\n\n<{DSML_TOKEN} calls>\n"
    f'<{DSML_TOKEN} invoke name="f">\n'
    f'<{DSML_TOKEN} parameter name="x" string="false">1</{DSML_TOKEN} parameter>\n'
    f'<{DSML_TOKEN} parameter name="why" string="true">ok</{DSML_TOKEN} parameter>\n'
    f"</{DSML_TOKEN} invoke>\n</{DSML_TOKEN} calls>"
)


def test_the_thinking_episode_with_tools_renders_officially():
    prompt = DeepseekV41ChatMessages(messages=TOOL_EPISODE, tools=TOOLS).get_prompt(
        enable_thinking=True, reasoning_effort="max"
    )
    assert prompt.startswith(
        f"{BOS}{SYSTEM}Reasoning Effort: 100 (range 1-100, the higher the value, the more thorough the reasoning)\n\nS\n\n## Tools\n\nYou have access to a set of tools"
    )
    assert f"{USER}q{ASSISTANT_TOKEN}{THINK_START}hm{THINK_END}{DSML_BLOCK}{EOS}" in prompt
    # The tool result folds into the user turn that follows the calling assistant.
    assert f"{EOS}{USER}<tool_result>42</tool_result>{ASSISTANT_TOKEN}{THINK_START}final{THINK_END}done{EOS}" in prompt


def test_tool_calls_render_in_chat_mode_without_thinking():
    episode = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": TOOL_CALLS},
        {"role": "tool", "tool_call_id": "c1", "content": "42"},
        {"role": "assistant", "content": "done"},
    ]
    prompt = DeepseekV41ChatMessages(messages=episode, tools=TOOLS).get_prompt()
    assert f"{USER}q{ASSISTANT}{DSML_BLOCK}{EOS}{USER}<tool_result>42</tool_result>{ASSISTANT}done{EOS}" in prompt


def test_chat_mode_rejects_reasoning_content_instead_of_dropping_it():
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "hm"}]
    with pytest.raises(NotImplementedError, match="enable_thinking=True"):
        DeepseekV41ChatMessages(messages=messages).get_prompt()


@pytest.mark.parametrize("effort, budget", [("low", 50), ("high", 75), ("max", 100), (64, 64), (None, 75)])
def test_the_reasoning_effort_budget(effort, budget):
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
    ]
    prompt = DeepseekV41ChatMessages(messages=messages).get_prompt(enable_thinking=True, reasoning_effort=effort)
    assert f"{SYSTEM}Reasoning Effort: {budget} " in prompt
    # Chat mode renders no budget line at all.
    assert DeepseekV41ChatMessages(messages=messages).get_prompt().startswith(f"{BOS}{SYSTEM}S")


def test_an_invalid_reasoning_effort_is_rejected():
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "q"}]
    with pytest.raises(AssertionError, match="reasoning effort"):
        DeepseekV41ChatMessages(messages=messages).get_prompt(enable_thinking=True, reasoning_effort="extreme")


def test_thinking_episode_supervision():
    tokenizer = tiny_tokenizer()
    episode = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "Hello world"},
        {"role": "assistant", "content": "Sure", "reasoning_content": "thanks for asking"},
        {"role": "tool", "tool_call_id": "c1", "content": "42"},
        {"role": "assistant", "content": "Sure !", "reasoning_content": "thanks"},
    ]
    result = DeepseekV41ChatMessages(messages=episode, tools=TOOLS).tokenize(
        tokenizer, enable_thinking=True, reasoning_effort="max"
    )
    supervised = tokenizer.decode(
        [t for t, label in zip(result["input_ids"], result["labels"]) if label != IGNORE_INDEX]
    )
    # The reasoning, the content and the EOS carry the loss; the prompts and the tools
    # section do not. The words outside WORDS decode to [UNK], so assert on the known ones.
    assert "thanks" in supervised and "Sure" in supervised
    assert "Reasoning" not in supervised and "Tools" not in supervised and "Hello" not in supervised


def test_special_token_spellings_in_text_stay_plain_text():
    tokenizer = tiny_tokenizer()
    literal = "output says </think> inside"
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": f"q {literal}"},
        {"role": "assistant", "content": "a"},
    ]
    think_id = tokenizer.convert_tokens_to_ids(THINK_END)
    escaped = DeepseekV41ChatMessages(messages=messages).tokenize(tokenizer)
    # The one </think> left is the assistant header's own special token; the literal
    # in the text stays plain words.
    assert escaped["input_ids"].count(think_id) == 1
    matched = DeepseekV41ChatMessages(messages=messages).tokenize(tokenizer, literal_special_tokens=False)
    assert matched["input_ids"].count(think_id) == 2


def test_the_templates_own_markup_stays_whole_under_the_literal_escape():
    """The escape applies to the text of the sample; the template's markup keeps its tokens."""
    tokenizer = tiny_tokenizer()
    tokenizer.add_tokens([DSML_TOKEN])
    dsml_id = tokenizer.convert_tokens_to_ids(DSML_TOKEN)
    think_id = tokenizer.convert_tokens_to_ids(THINK_START)
    tool_calls = [{"id": "c1", "function": {"name": "f", "arguments": {"x": 1, "note": "see <think> here"}}}]
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "reasoning_content": "hm", "tool_calls": tool_calls},
        {"role": "tool", "tool_call_id": "c1", "content": "42"},
        {"role": "assistant", "content": "done", "reasoning_content": "final"},
    ]
    chat = DeepseekV41ChatMessages(messages=messages, tools=TOOLS)
    kwargs = {"enable_thinking": True, "reasoning_effort": "max"}
    matching = chat.tokenize(tokenizer, literal_special_tokens=False, **kwargs)["input_ids"]
    escaped = chat.tokenize(tokenizer, **kwargs)["input_ids"]
    # Every ｜DSML｜ of the tools section and of the tool-call block is the template's own.
    assert escaped.count(dsml_id) == matching.count(dsml_id) > 0
    # The spelling of the argument value stays plain words; the template's own stay whole.
    assert escaped.count(think_id) + 1 == matching.count(think_id)
    # Matching mode still equals the encoding of the whole rendered conversation.
    assert matching == tokenizer.encode(chat.get_prompt(**kwargs), add_special_tokens=False)


def test_falsy_fields_the_template_already_renders_are_accepted():
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Sure", "wo_eos": False},
        {"role": "user", "content": "again", "content_blocks": []},
        {"role": "assistant", "content": "done"},
    ]
    prompt = DeepseekV41ChatMessages(messages=messages).get_prompt()
    assert f"{ASSISTANT}Sure{EOS}" in prompt
    assert prompt.endswith(f"again{ASSISTANT}done{EOS}")


def test_a_reasoning_that_spells_the_placeholder_is_refused():
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a", "reasoning_content": f"look {IMAGE_PLACEHOLDER}"},
    ]
    with pytest.raises(ValueError, match="image placeholder"):
        DeepseekV41ChatMessages(messages=messages).get_prompt(enable_thinking=True)


def test_an_image_inside_a_tool_result_renders_as_the_placeholder():
    episode = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "", "tool_calls": TOOL_CALLS},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "shot"}, {"type": "image"}]},
        {"role": "assistant", "content": "done"},
    ]
    prompt = DeepseekV41ChatMessages(messages=episode, tools=TOOLS).get_prompt()
    assert f"{USER}<tool_result>shot\n\n{IMAGE_PLACEHOLDER}</tool_result>{ASSISTANT_TOKEN}" in prompt
    # The text path takes no images: the placeholder needs its image span.
    with pytest.raises(NotImplementedError, match="takes no images"):
        DeepseekV41ChatMessages(messages=episode, tools=TOOLS).tokenize(tiny_tokenizer())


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


needs_checkpoint = pytest.mark.skipif(not CHECKPOINT, reason="set XTUNER_TEST_DEEPSEEK_V41_WEIGHTS")


class TestImageBlocks:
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
            assert DeepseekV41ChatMessages(messages=messages).get_prompt() == f"{BOS}{rendered}{ASSISTANT}Sure{EOS}"

    def test_the_text_template_takes_no_images(self):
        tokenizer = tiny_tokenizer()
        messages = [{"role": "user", "content": [_image(), _text("What is this?")]}]
        with pytest.raises(NotImplementedError, match="takes no images"):
            tokenize_deepseek_v41_chat(tokenizer, messages)
        with pytest.raises(NotImplementedError, match="takes no images"):
            DeepseekV41ChatMessages(messages=messages).tokenize(tokenizer)
        with pytest.raises(NotImplementedError, match="takes no images"):
            OpenaiTokenizeFunction(tokenizer, chat_template="deepseek-v4.1")({"messages": messages})

    @pytest.mark.parametrize("role", ["system", "assistant"])
    def test_images_in_other_messages_than_user_are_rejected(self, role):
        with pytest.raises(NotImplementedError, match="user messages only"):
            DeepseekV41ChatMessages(messages=[{"role": role, "content": [_image()]}]).get_prompt()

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
        chat = DeepseekV41ChatMessages(messages=messages)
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
        for column, name in enumerate(("input_ids", "labels", "mm_token_type_ids")):
            assert tokenized[name] == [token for entry in expected for token in entry[column]]
        assert tokenized["mm_token_type_ids"].count(IMAGE) == 4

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
            assert len(tokenized["labels"]) == len(tokenized["mm_token_type_ids"]) == len(expanded)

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
        assert tokenized["mm_token_type_ids"].count(IMAGE_NEW_LINE) == 16 + 13
        print("image placeholder ID:", placeholder, "tokens:", len(expanded))
