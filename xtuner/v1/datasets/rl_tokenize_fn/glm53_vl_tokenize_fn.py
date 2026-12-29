# Copyright (c) OpenMMLab. All rights reserved.
"""GLM53 Reasoning RL 适配层：平级组合无状态 ``Glm53VLCodec``。

Scope:
    仅服务 Reasoning RL（``SingleTurnAgentLoop`` / token 直连多轮）的数据集离线预分词。
    Agent RL（``TrialAgentLoop`` / Sandbox / Localhost）的在线分词归
    ``rl/rollout/session_server.py``，其数据集应使用轻量 ``TaskMetadataTokenizeFn``。

Invariants:
    - 不继承 SFT ``Glm53VLTokenizeFunction``，不覆写截断钩子，不使用模块级 ``ContextVar``；
    - 完整保留 ``CachableTokenizeFunction`` 协议与既有 ``hash()``（``rl_glm53_vl_v1_`` 前缀 +
      SFT 等价 hash），避免线上数据集缓存失效；
    - 完整捕获 ``(FileNotFoundError, UnidentifiedImageError, ValueError)`` 并交由
      ``failed_image_rollout`` 按本样本路径判定后丢弃或重抛。
"""

import copy
import os
from typing import Any, Literal, cast

import torch
from PIL import UnidentifiedImageError

from transformers import PreTrainedTokenizerBase
from xtuner.v1.data_proto.rl_data import MultimodalInfo, RolloutState
from xtuner.v1.datasets.data_item import CacheItem
from xtuner.v1.datasets.mllm_tokenize_fn.base_mllm_tokenize_fn import (
    _DIRTY_DATA_ERRORS,
    OSSLoaderConfig,
    get_image_path,
)
from xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_codec import Glm53VLCodec, Glm53VLMedia, Glm53VLRenderedSample
from xtuner.v1.datasets.mllm_tokenize_fn.glm53_vl_tokenize_fn import Glm53VLTokenizeFnConfig
from xtuner.v1.datasets.mllm_tokenize_fn.image_data_uri import is_data_uri
from xtuner.v1.datasets.utils import CachableTokenizeFunction
from xtuner.v1.utils import get_logger, trim_memory

from .failed_image import failed_image_rollout
from .prefix_injection import TeacherPrefixConfig


logger = get_logger()


class RLGlm53VLTokenizeFunction(CachableTokenizeFunction[RolloutState]):
    """Produce GLM53 image/text rollout state and multimodal training metadata.

    Video outputs are for training replay; built-in online rollout transports reject them explicitly.
    """

    supports_fake_data_fallback = False
    allow_all_roles = True

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        processor_path: str,
        anno_name: str,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        fps: float | None = None,
        max_frames: int | None = None,
        system_message: str | None = None,
        max_length: int | None = None,
        llm_pack_weight: float = 1.0,
        visual_pack_weight: float = 1.0,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
        reasoning_effort: Literal["low", "high", "max"] = "max",
        clear_thinking: bool = False,
        tokenizer_hash: str | None = None,
        hash: str | None = None,
        debug: bool = False,
        oss_time_log_thr: int = 10,
        trim_memory_interval: int = 1,
        oss_loader_cfg: OSSLoaderConfig | None = None,
        ignore_multimodal_info: bool = False,
        data_judger_mapping: dict | None = None,
        teacher_prefix: TeacherPrefixConfig | None = None,
    ) -> None:
        super().__init__(tokenizer, llm_pack_weight=llm_pack_weight, visual_pack_weight=visual_pack_weight)
        self.max_length = max_length
        self.data_name = os.path.basename(anno_name)
        # 与 Qwen3VL RL tokenizer 保持相同的两项专属选项：媒体元信息开关、数据源到评分器权重的映射。
        self.ignore_multimodal_info = ignore_multimodal_info
        self.data_judger_mapping = data_judger_mapping
        self._teacher_prefix = teacher_prefix.build(tokenizer) if teacher_prefix is not None else None
        self._tokenizer_hash = tokenizer_hash
        self._hash_override = hash
        self._hash: str | None = None
        self._trim_memory_interval = trim_memory_interval
        self._trim_memory_counter = 0

        self.codec = Glm53VLCodec(
            tokenizer,
            processor_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            fps=fps,
            max_frames=max_frames,
            system_message=system_message,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            clear_thinking=clear_thinking,
            debug=debug,
            oss_time_log_thr=oss_time_log_thr,
            oss_loader_cfg=oss_loader_cfg,
            data_name=self.data_name,
        )
        # 显式 hash 在构造期解析，保持配置错误的可见时机；其余参数首次 hash() 时再计算。
        if hash is not None:
            self._hash = self.codec.resolve_cache_hash(
                max_length=max_length,
                llm_pack_weight=llm_pack_weight,
                visual_pack_weight=visual_pack_weight,
                tokenizer_hash=tokenizer_hash,
                explicit_hash=hash,
            )

    # processor 配置只有一份真源（codec）；以下只读属性保留既有调用方的读取入口。
    @property
    def processor(self) -> Any:
        return self.codec.processor

    @property
    def image_processor(self) -> Any:
        return self.codec.image_processor

    @property
    def video_processor(self) -> Any:
        return self.codec.video_processor

    @property
    def merge_unit(self) -> int:
        return self.codec.merge_unit

    def hash(self) -> str:
        """Return the RL cache key covering the composed codec settings.

        Returns:
            str: ``rl_glm53_vl_v1_`` 前缀加与抽取 Codec 之前逐字节一致的 hash。
        """
        # 与 Qwen3VL 的 RL 缓存标识目的相同：隔离 RL/SFT 产物。Qwen 使用固定类名，这里用
        # RL 前缀加 SFT 等价 hash，保留原有的缓存区分维度；v1 表示此 RL 命名空间的版本。
        if self._hash is None:
            self._hash = self.codec.resolve_cache_hash(
                max_length=self.max_length,
                llm_pack_weight=self.llm_pack_weight,
                visual_pack_weight=self.visual_pack_weight,
                tokenizer_hash=self._tokenizer_hash,
                explicit_hash=self._hash_override,
            )
        return "rl_glm53_vl_v1_" + self._hash

    def __call__(self, item: dict, media_root: str = "", **kwargs: Any) -> RolloutState | CacheItem:
        """Produce rollout state (runtime) or cached length metadata (cache).

        Args:
            item (dict): RL 数据行，含 ``prompt`` / ``data_source`` / 可选 ``extra_info``。
            media_root (str): 相对媒体路径的前缀。
            **kwargs (Any): 数据集透传参数，当前未使用。

        Returns:
            RolloutState | CacheItem: runtime 阶段的 rollout 输入，或 cache 阶段的长度元信息。
        """
        # 1. 兼容 messages 列表和带 tools 的 prompt 字典；深拷贝后补 system，避免改动原始样本。
        prompt = copy.deepcopy(item["prompt"])
        messages = prompt["messages"] if isinstance(prompt, dict) else prompt
        tools = prompt.get("tools") if isinstance(prompt, dict) else item.get("tools")
        messages = self.codec.with_system_message(messages)
        # 2. 媒体收集阶段的异常边界与 SFT 基类一致：cache 丢弃，runtime 包装脏数据/原样上抛。
        try:
            media = self.codec.collect_media(messages)
        except (NotImplementedError, *_DIRTY_DATA_ERRORS) as error:
            if self.state == "cache":
                return self._discard_damaged_sample(f"{type(error).__name__}: {error} of {self.data_name}")
            if isinstance(error, NotImplementedError):
                raise
            raise RuntimeError(f"!!!! {type(error).__name__}: {error} of {self.data_name}") from error
        # 3. 图文+视频混排是未支持边界：cache 丢弃、runtime 显式拒绝，均发生在任何媒体解码前。
        if media.image_paths and media.video_paths:
            reason = (
                "Mixed image and video samples in one record are not supported by "
                f"{type(self).__name__}; please split them into separate records. "
                f"data_name: {self.data_name}, data_id: {item.get('id', '')}."
            )
            if self.state == "cache":
                return self._discard_damaged_sample(reason)
            raise NotImplementedError(reason)
        # 4. 异因分流：cache 只处理脏样本丢弃，runtime 只把 codec.render 的受损图像转为 FAILED。
        if self.state == "cache":
            return self._encode_cache(item, messages, tools, media)
        return self._encode_runtime(item, messages, tools, media, media_root)

    def _encode_cache(
        self, item: dict, messages: list[dict], tools: list[dict] | None, media: Glm53VLMedia
    ) -> CacheItem:
        # cache 与 Qwen3VL 一样只返回长度等元信息；GLM 额外以 num_tokens=0 标记超长样本供上层过滤。
        # 只捕获脏数据边界：NotImplementedError 是 RuntimeError 子类，但属于代码缺陷，必须逃逸暴露。
        try:
            meta = self.codec.inspect(messages, media, tools=tools, max_length=None, data_id=item.get("id", ""))
        except NotImplementedError:
            raise
        except _DIRTY_DATA_ERRORS as error:
            return self._discard_damaged_sample(f"{type(error).__name__}: {error} of {self.data_name}")
        too_long = self.max_length is not None and meta.num_tokens > self.max_length
        return CacheItem(
            num_tokens=0 if too_long else meta.num_tokens,
            proxy_attn_flops=self.proxy_attention_flops(meta.num_tokens, meta.num_img_tokens),
        )

    def _encode_runtime(
        self,
        item: dict,
        messages: list[dict],
        tools: list[dict] | None,
        media: Glm53VLMedia,
        media_root: str,
    ) -> RolloutState:
        # 只有 render 阶段的图像读取/解码/data URI 解析失败才进入 failed_image_rollout。
        try:
            sample = self.codec.render(
                messages,
                media,
                media_root,
                tools=tools,
                max_length=None,
                data_id=item.get("id", ""),
                include_raw_prompt_ids=True,
            )
        except (FileNotFoundError, UnidentifiedImageError, ValueError) as error:
            return failed_image_rollout(
                error,
                item=item,
                messages=messages,
                image_paths=media.image_paths,
                media_root=media_root,
                data_judger_mapping=self.data_judger_mapping,
            )
        # RL 不截断训练 prompt；超长与 RolloutState 构造都在兜底之外，暴露上层过滤遗漏。
        num_tokens = len(sample.input_ids)
        if self.max_length is not None and num_tokens > self.max_length:
            raise ValueError(f"GLM53 RL prompt length {num_tokens} exceeds max_length={self.max_length}")
        state = self._rollout_state(item, messages, tools, media, media_root, sample)
        if media.image_paths or media.video_paths:
            if self._trim_memory_counter % self._trim_memory_interval == 0:
                trim_memory()
            self._trim_memory_counter += 1
        return state

    def _rollout_state(
        self,
        item: dict,
        messages: list[dict],
        tools: list[dict] | None,
        media: Glm53VLMedia,
        media_root: str,
        sample: Glm53VLRenderedSample,
    ) -> RolloutState:
        # 4. rollout 使用未展开的媒体占位符，训练使用 HF 展开后的 token，两套 prompt 不能互换。
        # prompt_ids 由 codec 在展开前快照 literal spans 后无状态产出，字面特殊 token 不会被误编码。
        raw_prompt = sample.raw_prompt
        prompt_ids = cast(list[int], sample.raw_prompt_ids)
        # 与 TaskMetadataTokenizeFn / RLTextTokenizeFn 对齐：null extra_info 允许，非 dict 是配置错误。
        raw_extra = item.get("extra_info")
        extra = copy.deepcopy(raw_extra) if raw_extra is not None else {}
        if not isinstance(extra, dict):
            raise TypeError(f"RLGlm53VLTokenizeFunction expects dict extra_info, got {type(raw_extra).__name__}")
        train_prompt_ids = sample.input_ids
        mm_token_type_ids = sample.mm_token_type_ids
        if self._teacher_prefix is not None:
            prefix_text, prefix_ids, prefix_ratio = self._teacher_prefix.inject(
                raw_prompt,
                extra,
                current_num_tokens=len(train_prompt_ids),
                max_length=self.max_length,
            )
            if prefix_ids:
                raw_prompt = raw_prompt + prefix_text
                prompt_ids = list(prompt_ids) + prefix_ids
                train_prompt_ids = list(train_prompt_ids) + prefix_ids
                mm_token_type_ids = list(mm_token_type_ids) + [0] * len(prefix_ids)
                extra["teacher_prefix_ratio"] = prefix_ratio
                extra["teacher_prefix_tokens"] = len(prefix_ids)
        extra.update(raw_prompt=raw_prompt, train_prompt_ids=train_prompt_ids)
        # 5. 补齐相对路径供 rollout 加载，图片 data URI 保持原样。
        if media.image_paths:
            # 导出实际生效的 HF 图片预算（含默认值）；GLM 的旧配置名 pixels 实际以视觉 token 为单位。
            # 只携带 processor 语义，请求层再转换为推理后端的字段结构。
            extra["image_processor_kwargs"] = {
                "min_image_tokens": self.image_processor.min_image_tokens,
                "max_image_tokens": self.image_processor.max_image_tokens,
            }
            extra["image_data"] = [
                path if is_data_uri(path) else get_image_path(path, media_root) for path in media.image_paths
            ]
        if media.video_paths:
            # video_data 供在线入口识别并拒绝视频；训练回放使用 mm_info 中的像素、grid 和模态标记。
            extra["video_data"] = [get_image_path(path, media_root) for path in media.video_paths]
        # 6. 保留原数据源供追踪；未配置评分器映射时，使用原数据源且权重为 1。
        # 配置了映射却漏配该数据源是配置错误：立即 KeyError，不静默产出 None 让下游拿不到评分器。
        data_source = item["data_source"]
        extra["origin_data_source"] = data_source
        if self.data_judger_mapping is not None:
            if data_source not in self.data_judger_mapping:
                raise KeyError(f"data_source {data_source!r} is not in data_judger_mapping")
            mapped_source: Any = self.data_judger_mapping[data_source]
        else:
            mapped_source = {data_source: 1.0}
        return RolloutState(
            message=messages,
            tools=tools,
            prompt_ids=prompt_ids,
            num_tokens=len(train_prompt_ids),
            proxy_attn_flops=float(len(train_prompt_ids)),
            data_source=mapped_source,
            reward_model=copy.deepcopy(item.get("reward_model") or {}),
            mm_info=None if self.ignore_multimodal_info else self._multimodal_info(sample, mm_token_type_ids),
            extra_fields=extra,
        )

    def _discard_damaged_sample(self, reason: str) -> CacheItem:
        # cache worker 里任何逃逸异常都会杀死 worker 并挂住主进程：单条脏数据只警告并报 num_tokens=0。
        logger.warning(f"{reason} Discard this data.")
        return CacheItem(num_tokens=0, proxy_attn_flops=0.0)

    @staticmethod
    def _multimodal_info(sample: Glm53VLRenderedSample, mm_token_type_ids: list[int] | None = None) -> MultimodalInfo:
        # 与 Qwen3VL 在 __call__ 内逐字段组装 mm_info 的目的相同：向训练链路传递 CPU numpy 媒体数据。
        # 这里集中到静态方法统一转换，并额外传递视频像素、视频 grid 和 GLM 依赖的逐 token 模态标记。
        info: dict[str, Any] = {"num_img_tokens": sample.num_img_tokens}
        for name, value in (
            ("pixel_values", sample.pixel_values),
            ("image_grid_thw", sample.image_grid_thw),
            ("pixel_values_videos", sample.pixel_values_videos),
            ("video_grid_thw", sample.video_grid_thw),
        ):
            if value is not None:
                info[name] = value.detach().cpu().numpy()
        # 若注入了 teacher prefix，则通过参数覆盖为补 0 后的模态标记，避免原地修改 sample 并保持与 train_prompt_ids 等长。
        effective_mm_token_type_ids = sample.mm_token_type_ids if mm_token_type_ids is None else mm_token_type_ids
        info["mm_token_type_ids"] = torch.tensor(effective_mm_token_type_ids, dtype=torch.long).unsqueeze(0).numpy()
        return cast(MultimodalInfo, info)


class RLGlm53VLTokenizeFnConfig(Glm53VLTokenizeFnConfig):
    # 继承 SFT 的 processor 配置；RL 默认追加生成前缀，并增加媒体输出和评分器映射选项。
    add_generation_prompt: bool = True
    ignore_multimodal_info: bool = False
    data_judger_mapping: dict | None = None
    teacher_prefix: TeacherPrefixConfig | None = None

    # RL 与 SFT 是平级的 codec 组合者，返回值不是 SFT 类的子类：这是刻意为之的覆盖。
    def build(  # type: ignore[override]
        self, tokenizer: PreTrainedTokenizerBase, tokenizer_hash: str | None = None, anno_name: str = "", **kwargs: Any
    ) -> RLGlm53VLTokenizeFunction:
        # 与 Qwen3VL 手工列参同为把 config 传给 tokenizer；这里从 model_fields 收集继承和新增字段，
        # 避免补配置时漏传；仅显式排除 GLM renderer 不使用的三个继承选项。
        options = {
            name: getattr(self, name)
            for name in type(self).model_fields
            if name not in {"chat_template", "add_bos_token", "add_eos_token"}
        }
        return RLGlm53VLTokenizeFunction(tokenizer, anno_name=anno_name, tokenizer_hash=tokenizer_hash, **options)
