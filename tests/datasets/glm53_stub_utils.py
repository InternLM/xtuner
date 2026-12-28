from types import SimpleNamespace

import torch
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models as hf_models
from tokenizers import pre_tokenizers as hf_pre_tokenizers

from transformers import AddedToken
from xtuner.v1.datasets.mllm_tokenize_fn import glm53_vl_codec as glm53_vl_codec_module


_CONTENT_VOCAB = ["<unk>", "user", "hello", "literal", "keep", "tail", "between", "padpad"]
_SPECIAL_TOKENS = [" thinking", "</think>", "<|user|>", "<|image|>"]
_IMAGE_CTRL = 1000 + _SPECIAL_TOKENS.index("<|image|>")
_THINK_CTRL = 1000 + _SPECIAL_TOKENS.index(" thinking")
_USER_CTRL = 1000 + _SPECIAL_TOKENS.index("<|user|>")


class _FakeFastTokenizer:
    """Encode special-token spellings as control IDs and other words with a word-level backend."""

    def __init__(self) -> None:
        backend = HFTokenizer(
            hf_models.WordLevel(vocab={word: index for index, word in enumerate(_CONTENT_VOCAB)}, unk_token="<unk>")
        )
        backend.pre_tokenizer = hf_pre_tokenizers.Whitespace()
        self._backend = backend
        self._specials = {text: 1000 + index for index, text in enumerate(_SPECIAL_TOKENS)}
        self.added_tokens_decoder = {
            token_id: AddedToken(text, special=True) for text, token_id in self._specials.items()
        }

    @property
    def backend_tokenizer(self):
        return self._backend

    def get_added_vocab(self):
        return dict(self._specials)

    def __call__(self, text, return_offsets_mapping=True, add_special_tokens=False):
        del return_offsets_mapping, add_special_tokens
        ids, offsets, cursor = [], [], 0
        spellings = sorted(self._specials, key=len, reverse=True)
        while cursor < len(text):
            hit = next((piece for piece in spellings if text.startswith(piece, cursor)), None)
            if hit is not None:
                ids.append(self._specials[hit])
                offsets.append((cursor, cursor + len(hit)))
                cursor += len(hit)
                continue
            upcoming = [text.find(piece, cursor + 1) for piece in spellings]
            stop = min((pos for pos in upcoming if pos != -1), default=len(text))
            encoded = self._backend.encode(text[cursor:stop], add_special_tokens=False)
            ids.extend(encoded.ids)
            offsets.extend((cursor + start, cursor + end) for start, end in encoded.offsets)
            cursor = stop
        return {"input_ids": ids, "offset_mapping": offsets}


class _StubImageProcessor:
    merge_size = 2

    def __call__(self, images, return_tensors="pt"):
        del images, return_tensors
        return {"pixel_values": torch.zeros(4, 6), "image_grid_thw": torch.tensor([[1, 2, 2]])}


class _StubGlm53Processor:
    """Minimal processor exposing only the merge and placeholder-expansion contract."""

    image_token_id = _IMAGE_CTRL
    video_token_id = 1002
    vision_start_token_id = None

    def __init__(self) -> None:
        self.image_processor = _StubImageProcessor()
        self.video_processor = SimpleNamespace(merge_size=2)

    def create_mm_token_type_ids(self, ids):
        return [[0] * len(ids[0])]

    def replace_image_token(self, inputs, index):
        del inputs, index
        return f"{glm53_vl_codec_module._IMAGE_MARKER} padpad padpad"
