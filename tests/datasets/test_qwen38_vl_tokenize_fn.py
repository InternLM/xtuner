"""Qwen3.5 / Qwen3.8 VL tokenize function: media of every role, base64 data
URIs and the Qwen3.8 template.

Set ``QWEN3_8_27B_PATH`` to an official Qwen3.8 checkpoint directory. Only the tokenizer and the
processor are loaded, no model weights.
"""

import base64
import copy
import io
import os
import unittest

import parametrize
from PIL import Image

from transformers import AutoTokenizer
from xtuner.v1.datasets import Qwen3VLTokenizeFnConfig
from xtuner.v1.datasets.rl_tokenize_fn import RLQwen3VLTokenizeFnConfig


QWEN3_8_27B_PATH = os.environ.get("QWEN3_8_27B_PATH")
IGNORE_INDEX = -100


def _image_item(color=(200, 30, 30), width=96, height=64):
    """An image item in the agent-data layout: ``{"type": "image", "image": {"url": <data URI>, "image_wh": ...}}``."""
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image", "image": {"url": url, "image_wh": [width, height]}}


def _agent_sample():
    """One user image plus three screenshots returned by tools, as in the GUI-
    agent data."""
    return {
        "id": "agent-sample",
        "messages": [
            {"role": "system", "content": "You are a GUI agent."},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<image>What is on the screen?"},
                    _image_item(color=(30, 120, 220)),
                ],
            },
            {
                "role": "assistant",
                "reasoning_content": "Take a screenshot.",
                "content": "",
                "tool_calls": [{"type": "function", "id": "c1", "function": {"name": "screenshot", "arguments": {}}}],
            },
            {
                "role": "tool",
                "content": [{"type": "text", "text": "[image_id=r1]"}, _image_item()],
                "name": "screenshot",
                "tool_call_id": "c1",
            },
            {
                "role": "assistant",
                "reasoning_content": "Click, then look again.",
                "content": "",
                "tool_calls": [
                    {"type": "function", "id": "c2", "function": {"name": "click", "arguments": {"x": 1, "y": 2}}},
                    {"type": "function", "id": "c3", "function": {"name": "screenshot", "arguments": {}}},
                ],
            },
            {"role": "tool", "content": "ok", "name": "click", "tool_call_id": "c2"},
            {
                "role": "tool",
                "content": [_image_item(color=(20, 160, 90))],
                "name": "screenshot",
                "tool_call_id": "c3",
            },
            {
                "role": "tool",
                "content": [_image_item(color=(240, 220, 40))],
                "name": "screenshot",
                "tool_call_id": "c3",
            },
            {"role": "assistant", "reasoning_content": "Done.", "content": "The screen shows a form."},
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "screenshot",
                    "description": "Capture the screen.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "click",
                    "description": "Click.",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                    },
                },
            },
        ],
    }


@unittest.skipUnless(QWEN3_8_27B_PATH, "QWEN3_8_27B_PATH is not set")
class TestQwen38VLTokenizeFn(unittest.TestCase):
    def setUp(self):
        self.tok = AutoTokenizer.from_pretrained(QWEN3_8_27B_PATH)

    def _build(self, **kwargs):
        config = Qwen3VLTokenizeFnConfig(processor_path=QWEN3_8_27B_PATH, add_vision_id=True, **kwargs)
        return config.build(self.tok)

    @parametrize.parametrize("chat_template", ["qwen3.5-vl", "qwen3.8-vl"])
    def test_tool_message_images(self, chat_template):
        options = {"reasoning_effort": "max"} if chat_template == "qwen3.8-vl" else {}
        tokenize_fn = self._build(chat_template=chat_template, **options)
        self.assertTrue(tokenize_fn.allow_all_roles)
        image_token = tokenize_fn.img_context_token_id
        sample = _agent_sample()

        tokenize_fn.set_state("cache")
        cache = tokenize_fn(copy.deepcopy(sample))
        tokenize_fn.set_state("runtime")
        item = tokenize_fn(copy.deepcopy(sample))

        # The cache estimate (from ``image_wh``) and the runtime item agree.
        self.assertGreater(cache["num_tokens"], 0)
        self.assertEqual(cache["num_tokens"], item["num_tokens"])
        self.assertEqual(len(cache["num_img_tokens"]), 4)
        # Every placeholder of every role got its per-patch expansion and its pixels.
        num_image_tokens = sum(1 for token in item["input_ids"] if token == image_token)
        self.assertEqual(num_image_tokens, sum(cache["num_img_tokens"]) // tokenize_fn.merge_length)
        self.assertEqual(tuple(item["pixel_values"].shape), (num_image_tokens * tokenize_fn.merge_length, 1536))
        self.assertEqual(tuple(item["image_grid_thw"].shape), (4, 3))
        self.assertEqual(item["num_imgs"], [4])
        self.assertEqual(len(item["labels"]), item["num_tokens"])
        self.assertEqual(tuple(item["position_ids"].shape), (3, 1, item["num_tokens"]))

        # Collapsing the expanded image spans gives exactly the official render.
        collapsed = [
            t
            for i, t in enumerate(item["input_ids"])
            if not (t == image_token and i and item["input_ids"][i - 1] == image_token)
        ]
        text = self.tok.decode(collapsed, skip_special_tokens=False)
        if chat_template == "qwen3.8-vl":
            # This checkpoint's tokenizer carries the Qwen3.8 template, so text parity is only defined
            # for the Qwen3.8 renderer (the Qwen3.5 renderer has no reasoning-effort instruction).
            official_text = self.tok.apply_chat_template(
                sample["messages"], tools=sample["tools"], tokenize=False, add_vision_id=True, reasoning_effort="xhigh"
            )
            self.assertEqual(text, official_text)
        self.assertEqual(text.count("<|vision_start|>"), 4)
        self.assertIn("<tool_response>\n[image_id=r1]Picture 2: <|vision_start|>", text)

        # Images, tool results and scaffolding are masked; the assistant turns are supervised.
        labels, ids = item["labels"], item["input_ids"]
        self.assertTrue(all(label == IGNORE_INDEX for token, label in zip(ids, labels) if token == image_token))
        # Turns end with ``<|im_end|>`` in this order: system, user, assistant, tool results, assistant,
        # tool results, assistant. Only the three assistant stops are supervised.
        im_end = self.tok.convert_tokens_to_ids("<|im_end|>")
        self.assertEqual(
            [label for token, label in zip(ids, labels) if token == im_end],
            [IGNORE_INDEX, IGNORE_INDEX, im_end, IGNORE_INDEX, im_end, IGNORE_INDEX, im_end],
        )
        self.assertTrue(all(label in (IGNORE_INDEX, token) for token, label in zip(ids, labels)))

    def test_qwen3_vl_template_keeps_user_only_media(self):
        self.assertFalse(self._build(chat_template="qwen3-vl").allow_all_roles)

    def test_pure_text_record_uses_the_template_options(self):
        tokenize_fn = self._build(chat_template="qwen3.8-vl", reasoning_effort="high", preserve_thinking=False)
        sample = {
            "messages": [
                {"role": "user", "content": "U"},
                {"role": "assistant", "reasoning_content": "R", "content": "A"},
            ]
        }
        tokenize_fn.set_state("cache")
        cache = tokenize_fn(copy.deepcopy(sample))
        tokenize_fn.set_state("runtime")
        item = tokenize_fn(copy.deepcopy(sample))
        official_text = self.tok.apply_chat_template(sample["messages"], tokenize=False, reasoning_effort="medium")
        self.assertEqual(cache["num_tokens"], len(item["input_ids"]))
        self.assertEqual(self.tok.decode(item["input_ids"], skip_special_tokens=False), official_text)

    def test_hash_separates_templates_and_rendering_options(self):
        tokenize_functions = [
            self._build(chat_template="qwen3.5-vl"),
            self._build(chat_template="qwen3.8-vl"),
            self._build(chat_template="qwen3.8-vl", reasoning_effort="high"),
            self._build(chat_template="qwen3.8-vl", preserve_thinking=False),
            self._build(chat_template="qwen3.8-vl", literal_special_tokens=False),
            self._build(chat_template="qwen3.8-vl", keep_mid_system_messages=False),
        ]
        self.assertEqual(len({fn.hash() for fn in tokenize_functions}), len(tokenize_functions))

    def test_rendering_options_rejected_for_other_templates(self):
        for options in (
            {"reasoning_effort": "max"},
            {"preserve_thinking": False},
            {"literal_special_tokens": False},
            {"keep_mid_system_messages": False},
        ):
            with self.assertRaises(ValueError):
                self._build(chat_template="qwen3.5-vl", **options)

    def test_rl_config_forwards_the_rendering_options(self):
        # ``RLQwen3VLTokenizeFnConfig.build`` lists its arguments one by one; the options it inherits
        # have to be in that list, or a setting would be accepted and silently ignored.
        tokenize_fn = RLQwen3VLTokenizeFnConfig(
            processor_path=QWEN3_8_27B_PATH,
            add_vision_id=True,
            chat_template="qwen3.8-vl",
            reasoning_effort="high",
            preserve_thinking=False,
            literal_special_tokens=False,
            keep_mid_system_messages=False,
        ).build(self.tok)
        self.assertEqual(
            (
                tokenize_fn.reasoning_effort,
                tokenize_fn.preserve_thinking,
                tokenize_fn.literal_special_tokens,
                tokenize_fn.keep_mid_system_messages,
            ),
            ("high", False, False, False),
        )
