# Copyright (c) OpenMMLab. All rights reserved.
import copy
import hashlib
import inspect

from pydantic import BaseModel, ConfigDict

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.utils import get_logger

from ..data_item import CacheItem
from ..utils import CachableTokenizeFunction, tokenizer_xxhash
from .prefix_injection import TeacherPrefixConfig, build_teacher_prefix_injector


logger = get_logger()


class RLTextTokenizeFn(CachableTokenizeFunction[RolloutState]):
    supports_fake_data_fallback = False

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_length: int | None = None,
        tools_schema: list | None = None,
        data_judger_mapping: dict | None = None,
        system_prompt: str | None = None,
        teacher_prefix: TeacherPrefixConfig | None = None,
    ):
        super().__init__(tokenizer)
        self.max_length = max_length
        self.tools_schema = tools_schema if tools_schema is not None else []
        self.data_judger_mapping = data_judger_mapping
        self.system_prompt = system_prompt
        self._teacher_prefix = build_teacher_prefix_injector(teacher_prefix, tokenizer)
        self._hash: str | None = None

    def __call__(self, item: dict, **kwargs) -> RolloutState | CacheItem:
        """example:
        item = {
                "data_source": data_source,
                "prompt": [
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
                "ability": "math",
                "reward_model": {"style": "rule", "ground_truth": solution},
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "answer": answer_raw,
                    "question": question_raw,
                },
            }
        """

        message = item["prompt"]

        if self.system_prompt:
            if message[0]["role"] == "system":
                message = message[1:]
            message = [{"role": "system", "content": self.system_prompt}] + message
        raw_prompt = self.tokenizer.apply_chat_template(
            message, tools=self.tools_schema, add_generation_prompt=True, tokenize=False
        )
        data = self.tokenizer(raw_prompt, add_special_tokens=False)
        prompt_token_ids = data["input_ids"]
        num_tokens = len(data["input_ids"])

        if self.state == "cache":
            if self.max_length is not None and num_tokens > self.max_length:
                num_tokens = 0  # will be filtered out by the dataset filter
            # If return RolloutState, the cache speed will be slow because of serialization problem
            return CacheItem(
                num_tokens=num_tokens,
                proxy_attn_flops=float(num_tokens),
            )

        if self.max_length is not None:
            assert num_tokens <= self.max_length, f"num_tokens {num_tokens} > max_length {self.max_length}"

        raw_extra = item.get("extra_info")
        extra_info = copy.deepcopy(raw_extra) if raw_extra is not None else {}
        if not isinstance(extra_info, dict):
            raise TypeError(f"RLTextTokenizeFn expects dict extra_info, got {type(raw_extra).__name__}")
        if (
            injected := self._teacher_prefix.apply_extra(
                raw_prompt,
                extra_info,
                current_num_tokens=num_tokens,
                max_length=self.max_length,
            )
        ) is not None:
            raw_prompt += injected.text
            prompt_token_ids = list(prompt_token_ids) + injected.token_ids
            num_tokens = len(prompt_token_ids)
        extra_info["raw_prompt"] = raw_prompt

        data_source = item.get("data_source")
        assert data_source is not None, "data_source is required in item"
        extra_info["origin_data_source"] = data_source
        if self.data_judger_mapping is not None:
            if data_source not in self.data_judger_mapping:
                raise KeyError(f"data_source {data_source!r} is not in data_judger_mapping")
            mapped_judger_name_and_weight = self.data_judger_mapping[data_source]
        else:
            mapped_judger_name_and_weight = {data_source: 1.0}

        return RolloutState(
            prompt_ids=prompt_token_ids,
            message=message,
            reward_model=item.get("reward_model", {}),
            num_tokens=num_tokens,
            proxy_attn_flops=float(num_tokens),
            data_source=mapped_judger_name_and_weight,
            extra_fields=extra_info,
        )

    def hash(self) -> str:
        """Cache key that tracks tokenizer identity and tokenize source.

        The RL dataset cache stores only token counts (``num_tokens`` /
        ``proxy_attn_flops``), not token ids — runtime tokenization always
        runs fresh. With the previous constant key, swapping in a different
        tokenizer (e.g. a custom Glm5Tokenizer that encodes control-token
        literals differently) silently loaded stale counts, causing wrong
        max-length filtering and packing decisions that surface as a runtime
        assertion when the real count diverges. Both the tokenizer
        fingerprint and the ``__call__`` source hash are part of the key.
        """
        if self._hash is None:
            tokenizer_hash = tokenizer_xxhash(self.tokenizer)[:16]
            source_hash = hashlib.sha256(inspect.getsource(self.__class__.__call__).encode()).hexdigest()[:16]
            self._hash = f"RLTextTokenizeFn_{tokenizer_hash}_{source_hash}"
        return self._hash


class RLTextTokenizeFnConfig(BaseModel):
    model_config = ConfigDict(title="Text RL dataset config for xtuner", extra="forbid")
    max_length: int | None = None
    tools_schema: list | None = None
    system_prompt: str | None = None
    data_judger_mapping: dict | None = None
    teacher_prefix: TeacherPrefixConfig | None = None

    def build(self, tokenizer: PreTrainedTokenizer, **kwargs) -> RLTextTokenizeFn:
        return RLTextTokenizeFn(
            tokenizer=tokenizer,
            max_length=self.max_length,
            tools_schema=self.tools_schema,
            system_prompt=self.system_prompt,
            data_judger_mapping=self.data_judger_mapping,
            teacher_prefix=self.teacher_prefix,
        )
