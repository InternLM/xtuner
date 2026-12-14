import copy
import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import AutoTokenizer, PreTrainedTokenizerFast
from xtuner.v1.rl.rollout.chat_template import (
    canonicalize_messages_for_chat_template,
    prepare_hf_model_with_chat_template,
)


def test_chat_template_is_shared_and_survives_tokenizer_export(tmp_path):
    source = tmp_path / "base"
    source.mkdir()
    old_template = "{{ messages[0].content }}"
    new_template = "preserve {{ messages[0].content }}"
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0, "</s>": 1}, unk_token="[UNK]")),
        unk_token="[UNK]",
        eos_token="</s>",
        chat_template=old_template,
    )
    tokenizer.save_pretrained(source)
    (source / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    weights = source / "model.safetensors"
    weights.write_bytes(b"original weights")

    target = tmp_path / "work" / "model"
    staged = prepare_hf_model_with_chat_template(source, target, new_template)
    assert staged == target
    assert (staged / weights.name).resolve() == weights
    assert AutoTokenizer.from_pretrained(source).chat_template == old_template
    assert prepare_hf_model_with_chat_template(source, target, new_template) == staged
    assert prepare_hf_model_with_chat_template(staged, tmp_path / "unused", new_template) == staged
    assert not (tmp_path / "unused").exists()
    with pytest.raises(ValueError, match="different configuration"):
        prepare_hf_model_with_chat_template(source, target, "another template")

    loaded = AutoTokenizer.from_pretrained(staged)
    assert loaded.apply_chat_template([{"role": "user", "content": "history"}], tokenize=False) == "preserve history"
    loaded.save_pretrained(tmp_path / "actor")
    assert AutoTokenizer.from_pretrained(tmp_path / "actor").chat_template == new_template


@pytest.mark.parametrize("role", ["system", "user", "assistant", "tool"])
def test_canonicalize_messages_normalizes_null_and_missing_content_across_roles(role):
    messages = [
        {"role": role, "content": None},
        {"role": role},
        {"role": role, "content": ""},
    ]
    original = copy.deepcopy(messages)

    result = canonicalize_messages_for_chat_template(messages)

    assert [m["content"] for m in result] == ["", "", ""]
    assert result[0] is not messages[0]
    assert result[1] is not messages[1]
    assert result[2] is messages[2]
    assert messages == original


def test_canonicalize_messages_combines_null_content_and_tool_calls_without_mutation():
    messages = [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "Bash", "arguments": '{"cmd": "ls"}'}},
            ],
        }
    ]
    original = copy.deepcopy(messages)

    result = canonicalize_messages_for_chat_template(messages)

    assert result[0]["content"] == ""
    assert result[0]["tool_calls"][0]["function"]["arguments"] == {"cmd": "ls"}
    assert result[0] is not messages[0]
    assert result[0]["tool_calls"] is not messages[0]["tool_calls"]
    assert result[0]["tool_calls"][0] is not messages[0]["tool_calls"][0]
    assert result[0]["tool_calls"][0]["function"] is not messages[0]["tool_calls"][0]["function"]
    assert messages == original


def test_canonicalize_messages_preserves_multimodal_list_and_empty_tool_calls_by_reference():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
                {"type": "text", "text": "describe"},
            ],
        },
        {
            "role": "assistant",
            "content": "done",
            "tool_calls": [],
        },
    ]
    original = copy.deepcopy(messages)

    result = canonicalize_messages_for_chat_template(messages)

    assert result[0] is messages[0]
    assert result[1] is messages[1]
    assert messages == original


def test_canonicalize_messages_skips_non_dict_entries():
    messages = ["raw-text", None, 42, {"role": "user", "content": None}]

    result = canonicalize_messages_for_chat_template(messages)  # type: ignore[arg-type]

    assert result[:3] == ["raw-text", None, 42]
    assert result[3] == {"role": "user", "content": ""}
