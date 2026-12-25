# Copyright (c) OpenMMLab. All rights reserved.
"""GLM-5.3-Flash VL TokenizeFn: cache/runtime dual path, see
doc/xtuner_glm5p3flash_design.md F1.

All rendering and media handling live in the stateless :class:`Glm53VLCodec`. This class only
implements the ``CachableTokenizeFunction`` protocol: the cache path returns geometry-predicted
lengths, the runtime path returns ``Glm53VLDataItem`` with real pixel tensors. The Reasoning RL
adapter composes the same codec in parallel instead of inheriting this class.
"""

import os
from typing import Any, Literal

import torch
from pydantic import ConfigDict, Field

from xtuner.v1.utils import get_logger

from ..data_item import CacheItem, Glm53VLDataItem
from .base_mllm_tokenize_fn import (
    BaseMLLMTokenizeFnConfig,
    BaseMLLMTokenizeFunction,
    OSSLoaderConfig,
)
from .glm53_vl_codec import EXPLICIT_HASH_WARNING, Glm53VLCodec, Glm53VLMedia, Glm53VLRenderedSample


logger = get_logger()


class Glm53VLTokenizeFunction(BaseMLLMTokenizeFunction):
    allow_all_roles = True

    def __init__(
        self,
        tokenizer,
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
    ):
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
            data_name=os.path.basename(anno_name),
        )
        _hash_str = self.codec.cache_hash_str(
            max_length=max_length,
            llm_pack_weight=llm_pack_weight,
            visual_pack_weight=visual_pack_weight,
        )
        if hash is not None:
            logger.warning(EXPLICIT_HASH_WARNING)

        super().__init__(
            tokenizer,
            None,  # type: ignore[arg-type]  # GLM-5.3-Flash doesn't use CHAT_TEMPLATE_MAP; see module docstring.
            max_length,
            tokenizer_hash,
            hash,
            hash_str=_hash_str,
            data_name=self.codec.data_name,
            llm_pack_weight=llm_pack_weight,
            visual_pack_weight=visual_pack_weight,
            trim_memory_interval=trim_memory_interval,
        )

    # processor 配置只有一份真源（codec）；以下只读属性保留既有调用方与测试的读取入口。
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

    def _collect_media(self, item: dict):
        # 渲染器为结构化 tool 输出（{"id": ..., "output": [...]} 条目）里嵌套的媒体同样发射
        # placeholder marker，而基类收集器只看每条消息 content 的直接列表项，嵌套媒体会出现
        # "渲染出 marker、却没有对应 payload" 的错配。glm53_media_messages 按渲染 marker 顺序
        # 把所有媒体 part（含嵌套 output 内的）拉平成合成 user 消息，保证位置式配对不错位。
        media = self.codec.collect_media(item["messages"])
        return (
            media.image_paths,
            media.video_paths,
            {"image_wh": media.image_wh, "video_wh": media.video_wh, "video_extra_info": media.video_extra_info},
        )

    def _media(self) -> Glm53VLMedia:
        return Glm53VLMedia(
            image_paths=self._image_path,
            video_paths=self._video_path,
            image_wh=self._image_wh_list,
            video_wh=self._video_wh_list,
            video_extra_info=self._video_extra_info_list,
        )

    # ---- cache path: geometry prediction only ----

    def calc_num_tokens_multi_modal_get_item(self, data_item: dict) -> CacheItem:
        return self._inspect(data_item)

    def calc_num_tokens_video_get_item(self, data_item: dict) -> CacheItem:
        return self._inspect(data_item)

    def calc_num_tokens_pure_text_get_item(self, data_item: dict) -> CacheItem:
        return self._inspect(data_item)

    # ---- runtime path ----

    def multi_modal_get_item(self, data_item: dict, media_root: str = "") -> Glm53VLDataItem:
        return self._get_item(data_item, media_root)

    def video_get_item(self, data_item: dict, media_root: str = "") -> Glm53VLDataItem:
        return self._get_item(data_item, media_root)

    def pure_text_get_item(self, data_item: dict) -> Glm53VLDataItem:
        return self._get_item(data_item, "")

    def _inspect(self, data_item: dict) -> CacheItem:
        meta = self.codec.inspect(
            data_item["messages"],
            self._media(),
            tools=data_item.get("tools"),
            max_length=self.max_length,
            data_id=data_item.get("id", ""),
        )
        return {"num_tokens": meta.num_tokens, "num_img_tokens": meta.num_img_tokens}

    def _get_item(self, data_item: dict, media_root: str) -> Glm53VLDataItem:
        sample = self.codec.render(
            data_item["messages"],
            self._media(),
            media_root,
            tools=data_item.get("tools"),
            max_length=self.max_length,
            data_id=data_item.get("id", ""),
        )
        return self._data_item(sample)

    @staticmethod
    def _data_item(sample: Glm53VLRenderedSample) -> Glm53VLDataItem:
        data = Glm53VLDataItem(
            input_ids=sample.input_ids,
            labels=sample.labels,
            num_tokens=len(sample.input_ids),
            num_imgs=sample.num_imgs,
            num_img_tokens=sample.num_img_tokens,
            mm_token_type_ids=torch.tensor(sample.mm_token_type_ids, dtype=torch.long).unsqueeze(0),
        )
        if sample.pixel_values is not None:
            data["pixel_values"] = sample.pixel_values
        if sample.image_grid_thw is not None:
            data["image_grid_thw"] = sample.image_grid_thw
        if sample.pixel_values_videos is not None:
            data["pixel_values_videos"] = sample.pixel_values_videos
        if sample.video_grid_thw is not None:
            data["video_grid_thw"] = sample.video_grid_thw
        return data


class Glm53VLTokenizeFnConfig(BaseMLLMTokenizeFnConfig):
    model_config = ConfigDict(title="GLM-5.3-Flash VL dataset config for xtuner", extra="forbid")
    # GLM-5.3-Flash renders through `render_glm53_chat`, not a `CHAT_TEMPLATE_MAP` entry, so
    # `build()` never reads this field and `BaseMLLMTokenizeFunction` is constructed with None.
    # The base class declares it required, which made the documented "no chat_template needed"
    # construction raise at validation time; defaulted here to the name the renderer implements.
    chat_template: str = "glm5.3"
    processor_path: str
    # 非正的像素上限曾在构造期放行、到每张图的 HF smart_resize 才抛 ValueError——落在
    # _DIRTY_DATA_ERRORS 里被 cache 当成单条脏样本静默丢弃，所有图片样本无声消失。配置错误
    # 必须在构造期暴露，靠这里拦住，不靠每样本的丢弃通道。
    min_pixels: int | None = Field(default=None, gt=0)
    max_pixels: int | None = Field(default=None, gt=0)
    oss_loader_cfg: OSSLoaderConfig | None = None
    fps: float | None = None
    max_frames: int | None = None
    add_generation_prompt: bool = False
    enable_thinking: bool = True
    reasoning_effort: Literal["low", "high", "max"] = "max"
    clear_thinking: bool = False
    visual_pack_weight: float = 1.0

    def build(
        self, tokenizer, tokenizer_hash: str | None = None, anno_name: str = "", **kwargs
    ) -> Glm53VLTokenizeFunction:
        return Glm53VLTokenizeFunction(
            tokenizer,
            self.processor_path,
            anno_name,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            oss_loader_cfg=self.oss_loader_cfg,
            fps=self.fps,
            max_frames=self.max_frames,
            system_message=self.system_message,
            max_length=self.max_length,
            llm_pack_weight=self.llm_pack_weight,
            visual_pack_weight=self.visual_pack_weight,
            add_generation_prompt=self.add_generation_prompt,
            enable_thinking=self.enable_thinking,
            reasoning_effort=self.reasoning_effort,
            clear_thinking=self.clear_thinking,
            tokenizer_hash=tokenizer_hash,
            hash=self.hash,
            debug=self.debug,
            oss_time_log_thr=self.oss_time_log_thr,
            trim_memory_interval=self.trim_memory_interval,
        )
