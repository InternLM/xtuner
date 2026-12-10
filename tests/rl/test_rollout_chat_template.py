import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from transformers import AutoTokenizer, PreTrainedTokenizerFast
from xtuner.v1.rl.rollout.chat_template import prepare_hf_model_with_chat_template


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
