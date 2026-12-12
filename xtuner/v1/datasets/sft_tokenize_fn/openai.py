# Copyright (c) OpenMMLab. All rights reserved.
import hashlib
import inspect
from typing import Annotated

from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.messages import (
    ChatMessages,
    Glm52ChatMessages,
    Glm53ChatMessages,
    Qwen35ChatMessages,
    Qwen38ChatMessages,
    ReasoningEffort,
    qwen38_chat,
)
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
        reasoning_effort: ReasoningEffort | None = None,
        preserve_thinking: bool = True,
        literal_special_tokens: bool = True,
        keep_mid_system_messages: bool = True,
    ):
        assert chat_template in CHAT_TEMPLATE_MAP, (
            f"chat_template {chat_template} not found in {CHAT_TEMPLATE_MAP.keys()}"
        )
        self.chat_template_name = chat_template
        self.chat_template = CHAT_TEMPLATE_MAP[chat_template]
        self._hash = hash
        self._tokenizer_hash = tokenizer_hash
        self.max_length = max_length
        self.reasoning_effort = reasoning_effort
        self.preserve_thinking = preserve_thinking
        self.literal_special_tokens = literal_special_tokens
        self.keep_mid_system_messages = keep_mid_system_messages
        if chat_template in {"glm5.2", "glm5.3"} and hash is not None:
            logger.warning(
                "GLM text SFT uses an explicit hash: change it and rebuild preprocessing/packing caches "
                "to apply the literal-token and structured-reasoning fixes."
            )
        if chat_template == "qwen3.8-vl" and hash is not None:
            logger.warning(
                "chat_template='qwen3.8-vl' uses an explicit hash: the rendering options (reasoning_effort, "
                "preserve_thinking, literal_special_tokens, keep_mid_system_messages) are not part of it. "
                "Change the hash and rebuild preprocessing/packing caches after changing them."
            )
        if chat_template != "qwen3.8-vl" and (
            reasoning_effort,
            preserve_thinking,
            literal_special_tokens,
            keep_mid_system_messages,
        ) != (None, True, True, True):
            raise ValueError(
                f"The Qwen3.8 rendering options need chat_template='qwen3.8-vl', got chat_template={chat_template!r}."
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

        if self.chat_template_name == "qwen3.8-vl":
            messages = Qwen38ChatMessages(
                messages=item,
                tools=tools,
                reasoning_effort=self.reasoning_effort,
                preserve_thinking=self.preserve_thinking,
                literal_special_tokens=self.literal_special_tokens,
                keep_mid_system_messages=self.keep_mid_system_messages,
            )
        elif self.chat_template_name == "qwen3.5-vl":
            messages = Qwen35ChatMessages(messages=item, tools=tools)
        elif self.chat_template_name == "glm5.2":
            messages = Glm52ChatMessages(messages=item, tools=tools)
        elif self.chat_template_name == "glm5.3":
            messages = Glm53ChatMessages(messages=item, tools=tools)
        else:
            messages = ChatMessages(messages=item, tools=tools)
        tokenized = messages.tokenize(self.tokenizer, self.chat_template)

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
            if self.chat_template_name == "qwen3.8-vl":
                # The renderer and its rendering options are not part of the entry-point source.
                _source_hash += hashlib.sha256(inspect.getsource(qwen38_chat).encode()).hexdigest()[:16]
                _source_hash += (
                    f"_{self.reasoning_effort}_{self.preserve_thinking}_{self.literal_special_tokens}"
                    f"_{self.keep_mid_system_messages}"
                )
            self._hash = f"{_tokenizer_hash}_{_template_hash}_{_source_hash}"
        else:
            assert isinstance(self._hash, str), (
                "hash is not a valid string, it means `FtdpTokenizeFunction._hash` is modified by user."
            )

        return self._hash


# TODO: Maybe rename
class OpenaiTokenizeFunctionConfig(BaseModel):
    model_config = ConfigDict(title="Base dataset config for xtuner", extra="forbid")
    chat_template: Annotated[str, Parameter(group="tokenize_fn")]
    max_length: int | None = None
    hash: Annotated[str | None, Parameter(group="tokenize_fn")] = None
    # Qwen3.8 only (`chat_template="qwen3.8-vl"`). `reasoning_effort` accepts the official levels
    # (xhigh / medium / low) and the in-house labels max / high (mapped to xhigh / medium).
    reasoning_effort: Annotated[ReasoningEffort | None, Parameter(group="tokenize_fn")] = None
    preserve_thinking: Annotated[bool, Parameter(group="tokenize_fn")] = True
    # Spellings of control tokens inside caller-supplied text are plain text (``False``: the stock
    # tokenizer behaviour). System messages after the first turn are rendered in place (``False``:
    # the official template rejects them).
    literal_special_tokens: Annotated[bool, Parameter(group="tokenize_fn")] = True
    keep_mid_system_messages: Annotated[bool, Parameter(group="tokenize_fn")] = True

    def build(
        self, tokenizer, tokenizer_hash: str | None = None, anno_name: str | None = None, **kwargs
    ) -> OpenaiTokenizeFunction:
        return OpenaiTokenizeFunction(
            tokenizer,
            chat_template=self.chat_template,
            hash=self.hash,
            tokenizer_hash=tokenizer_hash,
            max_length=self.max_length,
            reasoning_effort=self.reasoning_effort,
            preserve_thinking=self.preserve_thinking,
            literal_special_tokens=self.literal_special_tokens,
            keep_mid_system_messages=self.keep_mid_system_messages,
        )
