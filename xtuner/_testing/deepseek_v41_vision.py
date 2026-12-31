# Copyright (c) OpenMMLab. All rights reserved.
"""Stand-ins for the DeepSeek-V4.1 vision data tests, for runs without the
checkpoint.

:func:`tiny_tokenizer` is a word-level tokenizer that carries the tokens of the chat layout and the
image placeholder as added tokens. :func:`write_checkpoint_config` writes the ``config.json`` of the
released image settings into a directory, so that the image settings can be read the way the release
is read, without the weights.
"""

import copy
import json
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, models
from tokenizers.pre_tokenizers import Whitespace

from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto.messages.deepseek_v41_chat import BOS, EOS, IMAGE_PLACEHOLDER, SPECIAL_TOKENS


WORDS = ["Hello", "world", "thanks", "for", "asking", "好的", "，", "。", "Sure", "!"]

RELEASED_IMAGE_CONFIG = {
    "model_type": "deepseek_v41",
    "image_token_id": 129264,
    "vision_config": {
        "patch_size": 14,
        "downsample_ratio": 3,
        "max_image_tokens": 1024,
        "min_pixels": 295936,
        "max_wh_ratio": None,
    },
}


def tiny_tokenizer(with_image_placeholder: bool = True) -> PreTrainedTokenizerFast:
    """A word-level tokenizer that carries the special tokens of the chat
    layout as added tokens.

    Args:
        with_image_placeholder (bool): Also carry the image placeholder as an added token.

    Returns:
        PreTrainedTokenizerFast: The tokenizer. The ID of the image placeholder is whatever
        ``add_tokens`` gave it; :func:`write_checkpoint_config` has to be told the same one.
    """
    vocabulary = {word: index for index, word in enumerate(WORDS)}
    vocabulary["[UNK]"] = len(vocabulary)
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]")
    tokenizer.add_special_tokens({"bos_token": BOS, "eos_token": EOS, "pad_token": EOS})
    tokenizer.add_special_tokens({"additional_special_tokens": list(SPECIAL_TOKENS)})
    if with_image_placeholder:
        tokenizer.add_tokens([IMAGE_PLACEHOLDER])
    return tokenizer


def write_checkpoint_config(
    directory: Path, image_token_id: int = 129264, model_type: str = "deepseek_v41", **vision
) -> Path:
    """Write the ``config.json`` of the released image settings.

    Args:
        directory (Path): Directory to write into; the checkpoint directory for the tests.
        image_token_id (int): ID of the image token the checkpoint is said to carry.
        model_type (str): ``model_type`` of the checkpoint.
        **vision: Entries of ``vision_config`` that replace the released ones.

    Returns:
        Path: The directory.
    """
    config: dict[str, Any] = copy.deepcopy(RELEASED_IMAGE_CONFIG)
    config["image_token_id"] = image_token_id
    config["model_type"] = model_type
    config["vision_config"].update(vision)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return directory
