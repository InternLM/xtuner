# Copyright (c) OpenMMLab. All rights reserved.
import hashlib
import inspect
from typing import Annotated

from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.messages import ChatMessages, Glm52ChatMessages, Glm53ChatMessages, Qwen35ChatMessages
from xtuner.v1.data_proto.messages.deepseek_v41_chat import DeepseekV41ChatMessages
from xtuner.v1.data_proto.templates import CHAT_TEMPLATE_MAP
from xtuner.v1.datasets.data_item import CacheItem, DataItem
from xtuner.v1.utils import get_logger

from ..utils import CachableTokenizeFunction, tokenizer_xxhash, with_proxy_attention_flops


logger = get_logger()


class OpenaiTokenizeFunction(CachableTokenizeFunction[DataItem]):
    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        chat_template: str,
        tokenizer_hash: str | None = None,
        max_length: int | None = None,
        hash: str | None = None,
        literal_special_tokens: bool | None = None,
    ):
        assert chat_template in CHAT_TEMPLATE_MAP, (
            f"chat_template {chat_template} not found in {CHAT_TEMPLATE_MAP.keys()}"
        )
        self.chat_template_name = chat_template
        self.chat_template = CHAT_TEMPLATE_MAP[chat_template]
        self._hash = hash
        self._tokenizer_hash = tokenizer_hash
        self.max_length = max_length
        self.literal_special_tokens = (
            chat_template == "deepseek-v4.1" if literal_special_tokens is None else literal_special_tokens
        )
        if chat_template in {"glm5.2", "glm5.3"} and hash is not None:
            logger.warning(
                "GLM text SFT uses an explicit hash: change it and rebuild preprocessing/packing caches "
                "to apply the literal-token and structured-reasoning fixes."
            )
        super().__init__(tokenizer)

    @with_proxy_attention_flops
    def __call__(self, item: dict | list, **kwargs) -> DataItem | CacheItem:
        tools = None
        if isinstance(item, dict) and "tools" in item:
            tools = item["tools"]
        if isinstance(item, dict) and "messages" in item:
            item = item["messages"]
        if isinstance(item, dict) and "dialogs" in item:
            item = item["dialogs"]

        # JsonlDataset removes damaged samples whose cached token count is zero.
        if not item:
            return CacheItem(num_tokens=0)

        if self.chat_template_name == "qwen3.5-vl":
            messages = Qwen35ChatMessages(messages=item, tools=tools)
        elif self.chat_template_name == "glm5.2":
            messages = Glm52ChatMessages(messages=item, tools=tools)
        elif self.chat_template_name == "glm5.3":
            messages = Glm53ChatMessages(messages=item, tools=tools)
        else:
            messages = ChatMessages(messages=item, tools=tools)
        extra = (
            {"literal_special_tokens": self.literal_special_tokens}
            if self.chat_template_name == "deepseek-v4.1"
            else {}
        )
        tokenized = messages.tokenize(self.tokenizer, self.chat_template, **extra)

        input_ids = tokenized["input_ids"]
        labels = tokenized["labels"]
        if self.max_length is not None and len(input_ids) > self.max_length:
            logger.info(
                f"WARNING: input_ids length {len(input_ids)} exceeds model_max_length {self.max_length}. truncated!"
            )
            input_ids = input_ids[: self.max_length]
            labels = labels[: self.max_length]

        return DataItem(
            input_ids=input_ids,
            labels=labels,
            num_tokens=len(input_ids),
        )

    def hash(self) -> str:
        if self._hash is None:
            # truncate to 16 characters prevent too long cache directory
            if self._tokenizer_hash is None:
                _tokenizer_hash = tokenizer_xxhash(self.tokenizer)[:16]
            else:
                _tokenizer_hash = self._tokenizer_hash
            _template_hash = hashlib.sha256(repr(self.chat_template).encode()).hexdigest()[:16]
            _source_hash = (
                # hashlib.sha256(inspect.getsource(ftdp_tokenize).encode()).hexdigest()[:16]
                hashlib.sha256(inspect.getsource(self.__class__.__call__).encode()).hexdigest()[:16]
                + hashlib.sha256(inspect.getsource(self.__class__.__init__).encode()).hexdigest()[:16]
            )

            if self.chat_template_name in {"glm5.2", "glm5.3"}:
                # Renderer changes are not included in the entry-point source hash.
                _source_hash += "_literal_added_tokens_v2"
            if self.chat_template_name == "deepseek-v4.1":
                _source_hash += f"_deepseek_v41_chat_v5_{self.max_length}_{self.literal_special_tokens}"
            self._hash = f"{_tokenizer_hash}_{_template_hash}_{_source_hash}"
        else:
            assert isinstance(self._hash, str), (
                "hash is not a valid string, it means `FtdpTokenizeFunction._hash` is modified by user."
            )

        return self._hash


class DeepseekV41TokenizeFunction(OpenaiTokenizeFunction):
    """The text SFT entry point of DeepSeek-V4.1.

    ``OpenaiTokenizeFunction.hash`` covers the source of ``__call__`` and ``__init__``: a template
    added to them changes the hash every other model keeps its caches under. A template whose
    renderer is a class of its own is a subclass instead; ``OpenaiTokenizeFunctionConfig.build``
    hands it out by template.
    """

    @with_proxy_attention_flops
    def __call__(self, item: dict | list, **kwargs) -> DataItem | CacheItem:
        sample = item if isinstance(item, dict) else {}
        if isinstance(item, dict) and "messages" in item:
            item = item["messages"]
        if isinstance(item, dict) and "dialogs" in item:
            item = item["dialogs"]

        # JsonlDataset removes damaged samples whose cached token count is zero.
        if not item:
            return CacheItem(num_tokens=0)

        if not isinstance(item, list):
            raise ValueError("DeepSeek V4.1 SFT expects a list of messages in 'messages' or 'dialogs'")
        messages = DeepseekV41ChatMessages.from_sample(item, sample)
        tokenized = messages.tokenize(self.tokenizer, self.chat_template)
        input_ids, labels = tokenized["input_ids"], tokenized["labels"]
        if self.max_length is not None and len(input_ids) > self.max_length:
            end = messages.sft_cutoff(labels, self.max_length)
            logger.info(f"Truncating {len(input_ids)} tokens to {end} (max_length={self.max_length})")
            input_ids, labels = input_ids[:end], labels[:end]
        return DataItem(input_ids=input_ids, labels=labels, num_tokens=len(input_ids))

    def hash(self) -> str:
        # Renderer changes are not included in the entry-point source hash.
        return f"{super().hash()}_deepseek_v41_chat_v5_{self.max_length}"


# A template whose entry point is a subclass of the OpenAI one.
_TOKENIZE_FUNCTION_OF_TEMPLATE = {"deepseek-v4.1": DeepseekV41TokenizeFunction}


# TODO: Maybe rename
class OpenaiTokenizeFunctionConfig(BaseModel):
    model_config = ConfigDict(title="Base dataset config for xtuner", extra="forbid")
    chat_template: Annotated[str, Parameter(group="tokenize_fn")]
    max_length: int | None = None
    hash: Annotated[str | None, Parameter(group="tokenize_fn")] = None
    literal_special_tokens: bool | None = None

    def build(
        self, tokenizer, tokenizer_hash: str | None = None, anno_name: str | None = None, **kwargs
    ) -> OpenaiTokenizeFunction:
        return _TOKENIZE_FUNCTION_OF_TEMPLATE.get(self.chat_template, OpenaiTokenizeFunction)(
            tokenizer,
            chat_template=self.chat_template,
            hash=self.hash,
            tokenizer_hash=tokenizer_hash,
            max_length=self.max_length,
            literal_special_tokens=self.literal_special_tokens,
        )
