"""Qwen3.8 chat template: rendering parity with the official tokenizer and the
loss-mask contract.

Set ``QWEN3_8_27B_PATH`` to an official Qwen3.8 checkpoint directory. Only the tokenizer files are
read, no model weights.
"""

import copy
import functools
import os
import unittest
from unittest import mock

import parametrize

from transformers import AutoTokenizer
from xtuner.v1.data_proto.messages import Qwen38ChatMessages
from xtuner.v1.data_proto.messages.qwen38_chat import (
    qwen38_tokenize_fn_fastspeed,
    render_qwen38_chat,
    resolve_reasoning_effort,
)
from xtuner.v1.data_proto.templates import CHAT_TEMPLATE_MAP
from xtuner.v1.datasets.sft_tokenize_fn import openai as openai_tokenize
from xtuner.v1.datasets.sft_tokenize_fn.openai import OpenaiTokenizeFunctionConfig


QWEN3_8_27B_PATH = os.environ.get("QWEN3_8_27B_PATH")
IGNORE_INDEX = -100

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the weather <&'> for a city. 城市天气。",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            },
        },
    }
]


@functools.lru_cache(maxsize=1)
def _tokenizer():
    return AutoTokenizer.from_pretrained(QWEN3_8_27B_PATH)


def _official(tokenizer, messages, tools=None, **kwargs):
    """Text and token ids produced by the official template for the same
    conversation."""
    kwargs.setdefault("enable_thinking", any("reasoning_content" in message for message in messages))
    text = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, **kwargs)
    return text, tokenizer(text, add_special_tokens=False)["input_ids"]


def _agent_conversation():
    return [
        {"role": "system", "content": "You are a tool-using agent."},
        {"role": "user", "content": "Weather in Beijing?"},
        {
            "role": "assistant",
            "reasoning_content": "Call the tool.",
            "content": "",
            "tool_calls": [
                {
                    "type": "function",
                    "id": "call_1",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Beijing", "days": 3, "celsius": True, "note": None},
                    },
                }
            ],
        },
        {"role": "tool", "content": '{"temp": 12}', "name": "get_weather", "tool_call_id": "call_1"},
        {"role": "assistant", "reasoning_content": "  Answer now.  ", "content": "It is 12 degrees."},
    ]


def _multi_turn():
    return [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "reasoning_content": "R1", "content": "A1"},
        {"role": "user", "content": "Q2"},
        {"role": "assistant", "reasoning_content": "R2", "content": "A2"},
    ]


def _loss_oracle(tokenizer, input_ids, assistant_losses, thinking):
    """Labels built from the token ids alone: for each assistant turn, everything the model emits
    (after the ``<think>`` scaffolding, up to and including ``<|im_end|>``) carries loss iff the
    message has ``loss=True``; every other token is masked."""
    im_start = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    think_open = tokenizer.convert_tokens_to_ids("<think>")
    labels = [IGNORE_INDEX] * len(input_ids)
    position, turn = 0, 0
    while position < len(input_ids):
        if input_ids[position] != im_start:
            position += 1
            continue
        if tokenizer.decode([input_ids[position + 1]]) != "assistant":
            position = input_ids.index(im_end, position) + 1  # system / user / tool turns stay masked
            continue
        assert tokenizer.decode([input_ids[position + 2]]) == "\n"
        end = input_ids.index(im_end, position)
        start = position + 3
        if input_ids[start] == think_open:
            start += 1
            if not thinking:
                start += 3  # "<think>\n\n</think>\n\n" is entirely prompt
            else:
                # The generation prompt ends with "<think>\n"; with empty reasoning that newline
                # merges with the empty one into a single "\n\n" token, which stays prompt as well.
                assert tokenizer.decode([input_ids[start]]) in ("\n", "\n\n")
                start += 1
        if assistant_losses[turn]:
            for index in range(start, end + 1):
                labels[index] = input_ids[index]
        turn += 1
        position = end + 1
    assert turn == len(assistant_losses)
    return labels


def _check_labels(test, tokenizer, input_ids, labels, assistant_losses, thinking=True):
    test.assertEqual(len(input_ids), len(labels))
    test.assertTrue(all(label in (IGNORE_INDEX, token) for token, label in zip(input_ids, labels)))
    test.assertEqual(labels, _loss_oracle(tokenizer, input_ids, assistant_losses, thinking))


@unittest.skipUnless(QWEN3_8_27B_PATH, "QWEN3_8_27B_PATH is not set")
class TestQwen38ChatTemplate(unittest.TestCase):
    def setUp(self):
        self.tok = _tokenizer()

    def _assert_parity(self, messages, tools=None, compare_ids=True, **xtuner_kwargs):
        """XTuner text (and, unless ``compare_ids`` is off, token ids) equals
        the official render; return (ids, labels)."""
        official_kwargs = {}
        if "reasoning_effort" in xtuner_kwargs and xtuner_kwargs["reasoning_effort"] is not None:
            official_kwargs["reasoning_effort"] = resolve_reasoning_effort(xtuner_kwargs["reasoning_effort"])
        if "preserve_thinking" in xtuner_kwargs:
            official_kwargs["preserve_thinking"] = xtuner_kwargs["preserve_thinking"]
        if "enable_thinking" in xtuner_kwargs and xtuner_kwargs["enable_thinking"] is not None:
            official_kwargs["enable_thinking"] = xtuner_kwargs["enable_thinking"]
        official_text, official_ids = _official(self.tok, messages, tools=tools, **official_kwargs)
        input_ids, labels = qwen38_tokenize_fn_fastspeed(
            self.tok, copy.deepcopy(messages), tools=tools, **xtuner_kwargs
        )
        self.assertEqual(self.tok.decode(input_ids, skip_special_tokens=False), official_text)
        if compare_ids:
            self.assertEqual(input_ids, official_ids)
        return input_ids, labels

    # ── reasoning effort ───────────────────────────────────────────────────
    def test_resolve_reasoning_effort(self):
        self.assertEqual(resolve_reasoning_effort(None), "xhigh")
        for effort, resolved in {
            "max": "xhigh",
            "xhigh": "xhigh",
            "high": "medium",
            "medium": "medium",
            "low": "low",
        }.items():
            self.assertEqual(resolve_reasoning_effort(effort), resolved)
        with self.assertRaises(ValueError):
            resolve_reasoning_effort("ultra")

    @parametrize.parametrize("effort", [None, "max", "xhigh", "high", "medium", "low"])
    def test_effort_parity_on_agent_tool_call(self, effort):
        input_ids, labels = self._assert_parity(_agent_conversation(), TOOLS, reasoning_effort=effort)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True, True])
        text = self.tok.decode(input_ids, skip_special_tokens=False)
        if effort in (None, "max", "xhigh"):
            self.assertIn("Reasoning effort is set to xhigh.", text)
        elif effort == "low":
            self.assertIn("Reasoning effort is set to low.", text)
        else:
            self.assertNotIn("Reasoning effort is set to", text)

    def test_effort_instruction_without_tools_or_system(self):
        messages = [{"role": "user", "content": "U"}, {"role": "assistant", "reasoning_content": "R", "content": "A"}]
        for effort, expected in (
            ("max", "Reasoning effort is set to xhigh."),
            ("low", "Reasoning effort is set to low."),
            ("high", None),
        ):
            input_ids, labels = self._assert_parity(messages, reasoning_effort=effort)
            _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True])
            text = self.tok.decode(input_ids, skip_special_tokens=False)
            if expected is None:
                self.assertNotIn("Reasoning effort is set to", text)
            else:
                self.assertIn("<|im_start|>system\n" + expected, text)

    def test_effort_ignored_when_thinking_disabled(self):
        messages = [{"role": "user", "content": "U"}, {"role": "assistant", "content": "A"}]
        for effort in (None, "max", "low"):
            input_ids, labels = self._assert_parity(messages, reasoning_effort=effort, enable_thinking=False)
            _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True], thinking=False)
            self.assertNotIn("Reasoning effort is set to", self.tok.decode(input_ids, skip_special_tokens=False))

    # ── thinking ───────────────────────────────────────────────────────────
    @parametrize.parametrize("preserve_thinking", [True, False])
    def test_multi_turn_history_thinking(self, preserve_thinking):
        input_ids, labels = self._assert_parity(_multi_turn(), preserve_thinking=preserve_thinking)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True, True])
        text = self.tok.decode(input_ids, skip_special_tokens=False)
        self.assertEqual("<think>\nR1\n</think>" in text, preserve_thinking)

    def test_inline_think_tags_stay_in_content(self):
        messages = [
            {"role": "user", "content": "U"},
            {"role": "assistant", "content": "<think>inline</think>visible"},
        ]
        # The default keeps the inline spellings as plain text, so only the text equals the official
        # render; the ids match once the stock tokenization is selected.
        input_ids, labels = self._assert_parity(messages, compare_ids=False)
        self._assert_parity(messages, literal_special_tokens=False)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True], thinking=False)
        self.assertIn(
            "<think>\n\n</think>\n\n<think>inline</think>visible<|im_end|>",
            self.tok.decode(input_ids, skip_special_tokens=False),
        )

    def test_empty_reasoning_with_thinking(self):
        messages = [
            {"role": "user", "content": "U"},
            {"role": "assistant", "reasoning_content": "R", "content": "A1"},
            {"role": "user", "content": "U2"},
            {"role": "assistant", "content": "A2"},
        ]
        input_ids, labels = self._assert_parity(messages)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True, True])
        self.assertIn("<think>\n\n</think>\n\nA2<|im_end|>", self.tok.decode(input_ids, skip_special_tokens=False))

    def test_explicit_enable_thinking_false_keeps_reasoning(self):
        messages = _multi_turn()
        input_ids, labels = self._assert_parity(messages, enable_thinking=False)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True, True])

    # ── loss flag, generation prompt ───────────────────────────────────────
    def test_loss_false_in_middle_and_at_end(self):
        messages = _multi_turn()
        messages[1]["loss"] = False
        messages[3]["loss"] = False
        input_ids, labels = self._assert_parity(messages)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[False, False])
        self.assertEqual(labels.count(IGNORE_INDEX), len(labels))

    @parametrize.parametrize("thinking", [True, False])
    def test_generation_prompt_is_masked(self, thinking):
        messages = [{"role": "user", "content": "U"}]
        if thinking:
            messages.append({"role": "assistant", "reasoning_content": "R", "content": "A"})
        else:
            messages.append({"role": "assistant", "content": "A"})
        official_kwargs = {"add_generation_prompt": True}
        if not thinking:
            official_kwargs["enable_thinking"] = False
        official_text, official_ids = _official(self.tok, messages, **official_kwargs)
        input_ids, labels = qwen38_tokenize_fn_fastspeed(
            self.tok, messages, add_generation_prompt=True, enable_thinking=True if thinking else None
        )
        self.assertEqual(self.tok.decode(input_ids, skip_special_tokens=False), official_text)
        self.assertEqual(input_ids, official_ids)
        prompt = "<|im_start|>assistant\n<think>\n"
        if not thinking:
            prompt = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        prompt_ids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        self.assertEqual(input_ids[-len(prompt_ids) :], prompt_ids)
        self.assertEqual(labels[-len(prompt_ids) :], [IGNORE_INDEX] * len(prompt_ids))

    # ── tool calls ─────────────────────────────────────────────────────────
    def test_tool_call_argument_edge_cases(self):
        messages = [
            {"role": "user", "content": "U"},
            {
                "role": "assistant",
                "content": "Let me look.",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "c1",
                        "function": {
                            "name": "f",
                            "arguments": {"html": "<b>&'</b>", "list": [1, "x"], "ratio": 0.5, "text": "line1\nline2"},
                        },
                    },
                    {"type": "function", "id": "c2", "function": {"name": "g", "arguments": ""}},
                    {"type": "function", "id": "c3", "function": {"name": "h", "arguments": {}}},
                ],
            },
            {"role": "tool", "content": "T1", "tool_call_id": "c1"},
            {"role": "tool", "content": "T2", "tool_call_id": "c2"},
            {"role": "tool", "content": "T3", "tool_call_id": "c3"},
            {"role": "assistant", "content": "done"},
        ]
        input_ids, labels = self._assert_parity(messages, TOOLS)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True, True], thinking=False)
        text = self.tok.decode(input_ids, skip_special_tokens=False)
        self.assertIn("<parameter=html>\n<b>&'</b>\n</parameter>", text)
        self.assertIn('<parameter=list>\n[1, "x"]\n</parameter>', text)
        self.assertIn("<parameter=ratio>\n0.5\n</parameter>", text)
        self.assertIn("<function=g>\n</function>", text)
        self.assertIn("<function=h>\n</function>", text)
        self.assertIn("<tool_response>\nT1\n</tool_response>\n<tool_response>\nT2\n</tool_response>", text)

    def test_user_role_tool_response_does_not_count_as_query(self):
        # A user-embedded <tool_response> wrapper is caller text: literal mode keeps it as plain
        # text, so the stock tokenization is selected for the token-id parity.
        messages = [
            {"role": "user", "content": "U1"},
            {"role": "assistant", "reasoning_content": "R1", "content": "A1"},
            {"role": "user", "content": "<tool_response>\nT\n</tool_response>"},
            {"role": "assistant", "reasoning_content": "R2", "content": "A2"},
            {"role": "user", "content": "U2"},
            {"role": "assistant", "reasoning_content": "R3", "content": "A3"},
        ]
        input_ids, labels = self._assert_parity(messages, preserve_thinking=False, literal_special_tokens=False)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True, True, True])

    # ── invalid input ──────────────────────────────────────────────────────
    def test_invalid_inputs(self):
        user = {"role": "user", "content": "U"}
        cases = {
            "no user query": [{"role": "assistant", "content": "A"}],
            "system not first": [user, {"role": "system", "content": "S"}, {"role": "assistant", "content": "A"}],
            "unexpected role": [user, {"role": "alien", "content": "X"}],
            "image in system": [
                {"role": "system", "content": [{"type": "image", "image": "x"}]},
                user,
                {"role": "assistant", "content": "A"},
            ],
            "arguments not a dict": [
                user,
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "f", "arguments": '{"a": 1}'}}],
                },
            ],
            "unsupported effort": [user, {"role": "assistant", "reasoning_content": "R", "content": "A"}],
        }
        for name, messages in cases.items():
            kwargs = {
                "unsupported effort": {"reasoning_effort": "ultra"},
                "system not first": {"keep_mid_system_messages": False},
            }.get(name, {})
            with self.assertRaises(ValueError, msg=name):
                render_qwen38_chat(messages, **kwargs)

    # ── literal control tokens ─────────────────────────────────────────────
    def test_literal_special_tokens_switch(self):
        literal = "before <|endoftext|> and <tool_call> after"
        messages = [
            {"role": "user", "content": "U"},
            {"role": "assistant", "reasoning_content": "think <|im_end|> done", "content": literal},
            {"role": "tool", "content": "<|endoftext|>"},
        ]
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")

        # Opt-out: the stock tokenizer turns every spelled control token into its id.
        ids_stock, _ = self._assert_parity(messages, reasoning_effort="max", literal_special_tokens=False)
        self.assertGreaterEqual(ids_stock.count(self.tok.convert_tokens_to_ids("<|endoftext|>")), 2)

        # Default: the spellings are plain text; the rendered text is unchanged.
        ids_literal, labels_literal = qwen38_tokenize_fn_fastspeed(self.tok, messages, reasoning_effort="max")
        self.assertEqual(
            self.tok.decode(ids_literal, skip_special_tokens=False),
            self.tok.decode(ids_stock, skip_special_tokens=False),
        )
        self.assertNotIn(self.tok.convert_tokens_to_ids("<|endoftext|>"), ids_literal)
        self.assertNotIn(self.tok.convert_tokens_to_ids("<tool_call>"), ids_literal)
        self.assertIn(im_end, ids_literal)  # renderer-emitted controls keep their ids
        _check_labels(self, self.tok, ids_literal, labels_literal, assistant_losses=[True])

    # ── public tokenize API ────────────────────────────────────────────────
    @parametrize.parametrize("effort,official", [("max", "xhigh"), ("high", "medium")])
    def test_openai_tokenize_function(self, effort, official):
        tokenize_fn = OpenaiTokenizeFunctionConfig(chat_template="qwen3.8-vl", reasoning_effort=effort).build(self.tok)
        messages = _agent_conversation()
        item = tokenize_fn({"messages": messages, "tools": TOOLS})
        official_text, official_ids = _official(self.tok, messages, tools=TOOLS, reasoning_effort=official)
        self.assertEqual(self.tok.decode(item["input_ids"], skip_special_tokens=False), official_text)
        self.assertEqual(item["input_ids"], official_ids)
        _check_labels(self, self.tok, item["input_ids"], item["labels"], assistant_losses=[True, True])

    def test_chat_messages_class(self):
        messages = Qwen38ChatMessages(messages=_multi_turn(), tools=None)
        tokenized = messages.tokenize(self.tok, CHAT_TEMPLATE_MAP["qwen3.8-vl"], reasoning_effort="max")
        official_text, official_ids = _official(self.tok, _multi_turn(), reasoning_effort="xhigh")
        self.assertEqual(tokenized["input_ids"], official_ids)
        self.assertEqual(self.tok.decode(tokenized["input_ids"], skip_special_tokens=False), official_text)

    def test_hash_depends_on_rendering_options(self):
        hashes = {
            OpenaiTokenizeFunctionConfig(chat_template="qwen3.8-vl", **options).build(self.tok).hash()
            for options in (
                {},
                {"reasoning_effort": "high"},
                {"preserve_thinking": False},
                {"literal_special_tokens": False},
                {"keep_mid_system_messages": False},
            )
        }
        self.assertEqual(len(hashes), 5)

    def test_options_rejected_for_other_templates(self):
        for options in (
            {"reasoning_effort": "max"},
            {"preserve_thinking": False},
            {"literal_special_tokens": False},
            {"keep_mid_system_messages": False},
        ):
            with self.assertRaises(ValueError):
                OpenaiTokenizeFunctionConfig(chat_template="qwen3.5-vl", **options).build(self.tok)
        with self.assertRaises(ValueError):
            OpenaiTokenizeFunctionConfig(chat_template="qwen3.8-vl", reasoning_effort="ultra").build(self.tok)

    # ── system messages after the first turn ──────────────────────────────
    def _mid_system_conversation(self):
        return [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "U"},
            {"role": "system", "content": "<total_tokens>149 tokens left</total_tokens>"},
            {"role": "assistant", "reasoning_content": "R", "content": "A"},
        ]

    def test_system_message_after_first_turn_is_rejected_on_opt_out(self):
        with self.assertRaises(ValueError):
            render_qwen38_chat(self._mid_system_conversation(), keep_mid_system_messages=False)

    def test_system_message_after_first_turn_rendered_in_place_by_default(self):
        input_ids, labels = qwen38_tokenize_fn_fastspeed(self.tok, self._mid_system_conversation())
        text = self.tok.decode(input_ids, skip_special_tokens=False)
        self.assertIn(
            "<|im_start|>system\n<total_tokens>149 tokens left</total_tokens><|im_end|>\n<|im_start|>assistant", text
        )
        # system, user, the in-place system message and the assistant turn
        self.assertEqual(input_ids.count(self.tok.convert_tokens_to_ids("<|im_end|>")), 4)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True])

    def test_text_tokenize_function_discards_rejected_samples_in_cache_state(self):
        # The strict (official) contract is the opt-out; its rejected samples take the discard channel.
        tokenize_fn = OpenaiTokenizeFunctionConfig(chat_template="qwen3.8-vl", keep_mid_system_messages=False).build(
            self.tok
        )
        rejected = {"messages": self._mid_system_conversation()}
        tokenize_fn.set_state("cache")
        discarded = tokenize_fn(copy.deepcopy(rejected))  # logs a warning and returns num_tokens == 0
        self.assertEqual(discarded["num_tokens"], 0)  # JsonlDataset filters num_tokens == 0
        accepted = tokenize_fn({"messages": [{"role": "user", "content": "U"}, {"role": "assistant", "content": "A"}]})
        self.assertGreater(accepted["num_tokens"], 0)
        tokenize_fn.set_state("runtime")
        with self.assertRaises(RuntimeError):
            tokenize_fn(copy.deepcopy(rejected))

    # ── literal mode keeps every template-emitted control ──────────────────
    def test_literal_mode_keeps_template_controls(self):
        """``literal_special_tokens=True`` re-encodes caller-supplied text
        only: system content, tool descriptions, function names and parameter
        keys are literal, while every control token the template writes
        (``<|im_start|>``, ``<|im_end|>``, ``<tool_call>`` ...) keeps its
        id."""
        tools = TOOLS[:1] + [
            {
                "type": "function",
                "function": {
                    "name": "run",
                    "description": "Wrap calls in <tool_call></tool_call> XML tags.",
                    "parameters": {"type": "object", "properties": {"<tool_call>": {"type": "string"}}},
                },
            }
        ]
        messages = [
            {"role": "system", "content": "Log line: <|endoftext|>"},
            {"role": "user", "content": "go"},
            {
                "role": "assistant",
                "reasoning_content": "use <tool_call>",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "c1",
                        "function": {"name": "run", "arguments": {"<tool_call>": "x<|im_end|>"}},
                    }
                ],
            },
            {"role": "assistant", "content": "done"},
        ]
        input_ids, labels = qwen38_tokenize_fn_fastspeed(self.tok, messages, tools=tools, literal_special_tokens=True)
        official_text = self.tok.apply_chat_template(messages, tools=tools, tokenize=False, reasoning_effort="xhigh")
        self.assertEqual(self.tok.decode(input_ids, skip_special_tokens=False), official_text)
        im_start, im_end = (self.tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>"))
        tool_call = self.tok.convert_tokens_to_ids("<tool_call>")
        self.assertEqual(input_ids.count(im_start), 4)
        self.assertEqual(input_ids.count(im_end), 4)
        # twice in the tool instructions (the example and the reminder) + the real call; the
        # description, the reasoning and the parameter key are literal and do not count
        self.assertEqual(input_ids.count(tool_call), 3)
        self.assertNotIn(self.tok.convert_tokens_to_ids("<|endoftext|>"), input_ids)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True, True])

    # ── literal mode keeps media placeholders ───────────────────────────────
    @parametrize.parametrize("add_vision_id", [False, True])
    def test_literal_mode_keeps_media_placeholders(self, add_vision_id):
        """Media placeholders are written by the template: they keep their control ids so the VL
        pipeline can expand them, while the text around them stays literal."""
        image_pad = self.tok.convert_tokens_to_ids("<|image_pad|>")
        vision_start = self.tok.convert_tokens_to_ids("<|vision_start|>")
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "  what is shown, and what is <|endoftext|> "},
                    {"type": "image", "image": {"url": "x"}},
                    {"type": "text", "text": " tail "},
                ],
            },
            {"role": "assistant", "reasoning_content": "look", "content": "a picture"},
        ]
        input_ids, labels = qwen38_tokenize_fn_fastspeed(self.tok, messages, add_vision_id=add_vision_id)
        official = self.tok.apply_chat_template(messages, tokenize=False, add_vision_id=add_vision_id)
        self.assertEqual(self.tok.decode(input_ids, skip_special_tokens=False), official)
        self.assertEqual(input_ids.count(image_pad), 1)
        self.assertEqual(input_ids.count(vision_start), 1)
        self.assertNotIn(self.tok.convert_tokens_to_ids("<|endoftext|>"), input_ids)
        _check_labels(self, self.tok, input_ids, labels, assistant_losses=[True])

    # ── explicit cache hash (the GLM templates warn the same way) ───────────
    def test_explicit_hash_warns_and_is_kept(self):
        with mock.patch.object(openai_tokenize.logger, "warning") as warn:
            tokenize_fn = OpenaiTokenizeFunctionConfig(chat_template="qwen3.8-vl", hash="fixed").build(self.tok)
        warn.assert_called_once()
        self.assertIn("explicit hash", warn.call_args.args[0])
        self.assertEqual(tokenize_fn.hash(), "fixed")
