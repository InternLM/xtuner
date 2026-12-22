# Copyright (c) OpenMMLab. All rights reserved.
import hashlib
import inspect
from typing import Annotated

from cyclopts import Parameter
from pydantic import BaseModel, ConfigDict

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.messages import (
    ChatMessages,
    DeepseekV41ChatMessages,
    Glm52ChatMessages,
    Glm53ChatMessages,
    Qwen35ChatMessages,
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
        synthesize_system_for_tools: bool = False,
    ):
        assert chat_template in CHAT_TEMPLATE_MAP, (
            f"chat_template {chat_template} not found in {CHAT_TEMPLATE_MAP.keys()}"
        )
        if synthesize_system_for_tools and chat_template != "deepseek-v4.1":
            raise ValueError(
                "synthesize_system_for_tools is an option of the deepseek-v4.1 chat template; "
                f"{chat_template} does not read it."
            )
        self.chat_template_name = chat_template
        self.chat_template = CHAT_TEMPLATE_MAP[chat_template]
        self._hash = hash
        self._tokenizer_hash = tokenizer_hash
        self.max_length = max_length
        self.synthesize_system_for_tools = synthesize_system_for_tools
        if chat_template in {"glm5.2", "glm5.3"} and hash is not None:
            logger.warning(
                "GLM text SFT uses an explicit hash: change it and rebuild preprocessing/packing caches "
                "to apply the literal-token and structured-reasoning fixes."
            )
        super().__init__(tokenizer)

    @with_proxy_attention_flops
    def __call__(self, item: dict | list, **kwargs) -> DataItem | CacheItem:
        tools = None
        v41_effort = None
        if isinstance(item, dict):
            tools = item.get("tools")
            # The DeepSeek-V4.1 corpus carries the numeric reasoning budget per row.
            v41_effort = (item.get("metadata") or {}).get("reasoning_effort")
        if isinstance(item, dict) and "messages" in item:
            item = item["messages"]
        if isinstance(item, dict) and "dialogs" in item:
            item = item["dialogs"]

        # JsonlDataset removes damaged samples whose cached token count is zero.
        if not item:
            return CacheItem(num_tokens=0)

        v41_kwargs = {}
        if self.chat_template_name == "qwen3.5-vl":
            messages = Qwen35ChatMessages(messages=item, tools=tools)
        elif self.chat_template_name == "glm5.2":
            messages = Glm52ChatMessages(messages=item, tools=tools)
        elif self.chat_template_name == "glm5.3":
            messages = Glm53ChatMessages(messages=item, tools=tools)
        elif self.chat_template_name == "deepseek-v4.1":
            messages = DeepseekV41ChatMessages(
                messages=item, tools=tools, synthesize_system_for_tools=self.synthesize_system_for_tools
            )
            # Thinking mode whenever an assistant reasoned; the effort line renders in it only.
            v41_kwargs = {
                "enable_thinking": any(m.get("reasoning_content") for m in item),
                "reasoning_effort": v41_effort,
            }
        else:
            messages = ChatMessages(messages=item, tools=tools)
        tokenized = messages.tokenize(self.tokenizer, self.chat_template, **v41_kwargs)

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
                # The renderer and its rendering option are not in the entry-point source.
                _source_hash += f"_deepseek_v41_chat_v3_s{int(self.synthesize_system_for_tools)}"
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
    synthesize_system_for_tools: Annotated[bool, Parameter(group="tokenize_fn")] = False

    def build(
        self, tokenizer, tokenizer_hash: str | None = None, anno_name: str | None = None, **kwargs
    ) -> OpenaiTokenizeFunction:
        return OpenaiTokenizeFunction(
            tokenizer,
            chat_template=self.chat_template,
            hash=self.hash,
            tokenizer_hash=tokenizer_hash,
            max_length=self.max_length,
            synthesize_system_for_tools=self.synthesize_system_for_tools,
        )
