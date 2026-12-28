# Copyright (c) OpenMMLab. All rights reserved.
"""Agent RL 轻量任务元数据 tokenize_fn。

Scope:
    直接服务读取 ``extra_fields["task"]`` JSON 字典的 ``TrialAgentLoop`` 数据集装载。这些任务的
    真实分词发生在 ``rl/rollout/session_server.py`` + ``chat_template.py`` + LMDeploy，导出训练段时
    ``trial_agent_loop/multimodal.py`` 会重算并覆写 ``prompt_ids`` / ``mm_info``。
    ``AgentInSandboxLoop`` / ``AgentInLocalhostLoop`` 读取上游反序列化的
    ``extra_fields["rollout_item"]`` Pydantic 对象；本 tokenizer 只原样透传 ``extra_info``，
    不负责构造该对象。

Invariants:
    - cache 与 runtime 两阶段都零图像解码、零模型分词；
    - cache 只返回可通过数据集 ``num_tokens > 0`` 过滤的占位长度；
    - runtime 只透传 ``extra_info``（含 ``task``）与数据源映射，不构造任何 prompt token。

Forbidden:
    - 严禁用于 Reasoning RL（``SingleTurnAgentLoop`` 需要真实 ``prompt_ids`` / ``mm_info``），
      那里应使用 ``RLGlm53VLTokenizeFnConfig`` 等离线预分词配置。
"""

import copy
from typing import Any

from pydantic import BaseModel, ConfigDict

from transformers import PreTrainedTokenizerBase
from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.datasets.data_item import CacheItem
from xtuner.v1.datasets.utils import CachableTokenizeFunction


class TaskMetadataTokenizeFn(CachableTokenizeFunction[RolloutState]):
    """把 Agent RL 任务元数据原样装进 ``RolloutState``，不做任何模态处理。

    Args:
        tokenizer (PreTrainedTokenizerBase): 仅保存引用以兼容数据集构建协议，从不调用。
        data_judger_mapping (dict | None): 数据源到评分器分支权重的映射，透传给
            ``RolloutState.data_source``；未配置时保留原数据源字符串。
    """

    supports_fake_data_fallback = False

    def __init__(self, tokenizer: PreTrainedTokenizerBase, data_judger_mapping: dict | None = None) -> None:
        super().__init__(tokenizer)
        self.data_judger_mapping = data_judger_mapping
        self._hash = "TaskMetadataTokenizeFn_v1"

    def hash(self) -> str:
        """Return the cache key of this length-only tokenizer.

        Returns:
            str: 固定版本号；所有样本的输出都是常量，与 tokenizer 和数据内容无关。
        """
        return self._hash

    def __call__(self, item: dict, media_root: str = "", **kwargs: Any) -> RolloutState | CacheItem:
        """Return a placeholder length (cache) or passthrough task metadata
        (runtime).

        Args:
            item (dict): Agent RL 数据行，含 ``prompt`` / ``data_source`` / ``extra_info``。
            media_root (str): 相对媒体路径前缀；本函数不读取媒体。
            **kwargs (Any): 数据集透传参数，当前未使用。

        Returns:
            RolloutState | CacheItem: cache 阶段的占位长度，或 runtime 阶段的轻量 rollout 输入。
        """
        if self.state == "cache":
            # 在线分词长度只有 SessionServer 知道；占位 1 足以通过数据集过滤，且不触发任何解码。
            return CacheItem(num_tokens=1, proxy_attn_flops=1.0)
        data_source = item["data_source"]
        raw_extra = item.get("extra_info")
        extra = copy.deepcopy(raw_extra) if raw_extra is not None else {}
        if not isinstance(extra, dict):
            raise TypeError(f"TaskMetadataTokenizeFn expects dict extra_info, got {type(raw_extra).__name__}")
        extra["origin_data_source"] = data_source
        if self.data_judger_mapping is not None:
            if data_source not in self.data_judger_mapping:
                raise KeyError(f"data_source {data_source!r} is not in data_judger_mapping")
            mapped_source: Any = self.data_judger_mapping[data_source]
        else:
            mapped_source = data_source

        # prompt 兼容 XTuner 标准字典形态；messages/tools 全部深拷贝，避免别名回写调用方数据行。
        prompt = item.get("prompt")
        if isinstance(prompt, dict):
            messages = copy.deepcopy(prompt.get("messages") or [])
            tools = copy.deepcopy(prompt.get("tools"))
        else:
            messages = copy.deepcopy(prompt if prompt is not None else (item.get("messages") or []))
            tools = copy.deepcopy(item.get("tools"))
        return RolloutState(
            message=messages,
            tools=tools,
            data_source=mapped_source,
            reward_model=copy.deepcopy(item.get("reward_model") or {}),
            extra_fields=extra,
        )


class TaskMetadataTokenizeFnConfig(BaseModel):
    model_config = ConfigDict(title="Agent RL task metadata tokenize config for xtuner", extra="forbid")
    data_judger_mapping: dict | None = None

    def build(
        self, tokenizer: PreTrainedTokenizerBase, tokenizer_hash: str | None = None, anno_name: str = "", **kwargs: Any
    ) -> TaskMetadataTokenizeFn:
        return TaskMetadataTokenizeFn(tokenizer, data_judger_mapping=self.data_judger_mapping)
