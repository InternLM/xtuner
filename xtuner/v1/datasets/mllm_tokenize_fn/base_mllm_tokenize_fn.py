# Copyright (c) OpenMMLab. All rights reserved.
import os
from collections.abc import Mapping
from typing import Any, Literal, TypeVar

import torch
import xxhash
from PIL import Image
from pydantic import BaseModel, ConfigDict

from xtuner.v1.data_proto.messages import ChatMessages
from xtuner.v1.data_proto.templates import ChatTemplate, HybridChatTemplate
from xtuner.v1.utils import get_logger, trim_memory

from ..data_item import BaseMLLMDataItem, CacheItem
from ..utils import CachableTokenizeFunction, tokenizer_xxhash, with_proxy_attention_flops


logger = get_logger()

IMAGE_TOKEN_ALIAS = "XTUNER-ALIAS-ALIAS-XTUNER-2025"

# TODO: 错误契约的目标形态：导致训练失败的 error 只应是一个显式自定义的 DataFatalError，
# 除此之外的任何 error 都视为可丢弃的脏数据，不允许中断训练。当前先以 RuntimeError 约定
# 脏数据边界（见下），后续引入 DataFatalError 后可据此收敛异常类型。
# 单条脏数据在采集/几何预测阶段可能抛出的异常类型：一律按损坏样本走 _discard_damaged_sample
# 通道（cache 警告丢弃、runtime 由上游换无 loss 占位样本）。AssertionError 刻意不在其中——
# 配置/代码错误（如 enable_thinking=False）每条样本都会触发，必须逃逸暴露而非被静默吞掉。
_DIRTY_DATA_ERRORS = (RuntimeError, KeyError, ValueError, IndexError, TypeError, ZeroDivisionError)


def collect_image_video_paths_and_extra(
    messages: list[dict], allow_all_roles: bool = False, *, allow_missing_image_wh: bool = False
):
    # 单条样本的脏数据（缺 wh、wh 形状/数量不对等）一律抛 RuntimeError：cache 阶段由
    # BaseMLLMTokenizeFunction.__call__ 捕获并按损坏样本丢弃（num_tokens=0），runtime 由上游
    # 数据集换成无 loss 占位样本——不能抛 AssertionError，否则 cache 构建的 worker 进程直接死亡。
    image_paths = []
    image_wh_list = []
    video_wh_list = []
    video_extra_info_list = []
    video_paths = []
    for msg in messages:
        if allow_all_roles or msg["role"] == "user" or msg["role"] == "pretrain":
            content = msg["content"]
            if isinstance(content, list):
                for c in content:
                    if not isinstance(c, Mapping):
                        # 纯字符串是文本块（chat template 按原文渲染），不是媒体引用。
                        continue
                    ctype = c.get("type")
                    if ctype in ("image_url", "image"):
                        key = "image_url" if "image_url" in c else "image"
                        image_paths.append(c[key]["url"])
                        if allow_missing_image_wh and c[key].get("image_wh") is None:
                            # 支持从图片头补尺寸的模型需保留空位，避免后续尺寸错配到前一张图。
                            image_wh_list.append([])
                        elif "image_wh" in c[key]:
                            image_wh = c[key]["image_wh"]
                            if isinstance(image_wh[0], (list, tuple)):
                                if len(image_wh) != 1:
                                    raise RuntimeError(
                                        f"Only one image size is supported for each image. but got {image_wh}"
                                    )
                                image_wh = image_wh[0]
                            image_wh_list.append(image_wh)
                            if len(image_wh) != 2:
                                raise RuntimeError(f"image_wh should be [width, height], but got {image_wh}")
                    if ctype in ("video_url", "video"):
                        key = "video_url" if "video_url" in c else "video"
                        video_paths.append(c[key]["url"])
                        video_wh = c[key].get("image_wh")
                        if video_wh is not None:
                            if isinstance(video_wh[0], (list, tuple)):
                                if len(video_wh) != 1:
                                    raise RuntimeError(
                                        f"Only one video size is supported for each video. but got {video_wh}"
                                    )
                                video_wh = video_wh[0]
                            video_wh_list.append(video_wh)
                            if len(video_wh) != 2:
                                raise RuntimeError(f"video_wh should be [width, height], but got {video_wh}")

                        video_extra_dict = {}

                        if "origin_video_length" in c[key]:
                            video_extra_dict["origin_video_length"] = c[key]["origin_video_length"]
                        if "origin_fps" in c[key]:
                            video_extra_dict["origin_fps"] = c[key]["origin_fps"]
                        if "processed_video_length" in c[key]:
                            video_extra_dict["processed_video_length"] = c[key]["processed_video_length"]
                        if "processed_fps" in c[key]:
                            video_extra_dict["processed_fps"] = c[key]["processed_fps"]
                        if "frames_timestamp" in c[key]:
                            video_extra_dict["frames_timestamp"] = c[key]["frames_timestamp"]
                        if len(video_extra_dict) > 0:
                            video_extra_info_list.append(video_extra_dict)

    if len(image_wh_list) > 0 and len(image_wh_list) != len(image_paths):
        raise RuntimeError("If image_wh is provided, it should match the number of images.")
    if len(video_wh_list) > 0 and len(video_wh_list) != len(video_paths):
        raise RuntimeError("If video_wh is provided, it should match the number of videos.")
    if len(video_extra_info_list) > 0 and len(video_extra_info_list) != len(video_paths):
        raise RuntimeError("If video_extra_info is provided, it should match the number of videos.")
    return (
        image_paths,
        video_paths,
        {"image_wh": image_wh_list, "video_wh": video_wh_list, "video_extra_info": video_extra_info_list},
    )


def replace_image_token(
    messages: ChatMessages,
    chat_template: HybridChatTemplate,
    num_image_token_list: list[int],
    add_vision_id: bool = False,
):
    current_image_idx = 0
    total_img_cnt = 0
    for msg in messages.messages:
        if msg.role == "pretrain":
            assert len(messages.messages) == 1, "pretrain message should only have one message"
        if msg.role == "user" or msg.role == "pretrain":
            content = msg.content
            if isinstance(content, list):
                for c in content:
                    if c.type == "text":
                        text = c.text
                        text = text.replace("<IMG_CONTEXT>", IMAGE_TOKEN_ALIAS)
                        image_cnt = text.count(IMAGE_TOKEN_ALIAS)
                        for i in range(image_cnt):
                            image_tokens = f"{chat_template.image_start_token}{chat_template.image_context_token * num_image_token_list[current_image_idx]}{chat_template.image_end_token}"  # type: ignore
                            if add_vision_id:
                                image_tokens = f"Picture {total_img_cnt + 1}: " + image_tokens
                                total_img_cnt += 1
                            text = text.replace(IMAGE_TOKEN_ALIAS, image_tokens, 1)
                            current_image_idx += 1
                        c.text = text
    # if current_image_idx < num_image, it means <image> placeholder is less than num_image
    assert current_image_idx == len(num_image_token_list), (
        f"ERROR: current_image_idx: {current_image_idx} != num_image: {len(num_image_token_list)}"
    )


def load_image(image_path: str):
    with Image.open(image_path) as img:
        return img.convert("RGB")


def get_image_path(image_path: str, media_root: str):
    # Absolute URLs already carry their storage location, e.g. "https://..." or
    # a Petrel "<cluster>:s3://bucket/key" where the cluster name is defined by
    # the deployment config (it is not a fixed prefix). Joining them with
    # media_root would corrupt the path. Plain "s3://" keeps the historical
    # media_root prefix for compatibility.
    if "://" in image_path and not image_path.startswith("s3://"):
        return image_path
    if image_path.startswith("s3://"):  # for ceph
        image_path = media_root + image_path
    else:  # for local image
        image_path = os.path.join(media_root, image_path)
    return image_path


T = TypeVar("T", bound=BaseMLLMDataItem)


class BaseMLLMTokenizeFunction(CachableTokenizeFunction[T]):
    allow_all_roles = False

    def __init__(
        self,
        tokenizer,
        chat_template: ChatTemplate,
        max_length: int | None = None,
        tokenizer_hash: str | None = None,
        hash: str | None = None,
        hash_str: str = "",
        data_name: str | None = None,
        llm_pack_weight: float = 1.0,
        visual_pack_weight: float = 0.0,
        trim_memory_interval: int = 1,
    ):
        self.max_length = max_length
        self._tokenizer_hash = tokenizer_hash
        self._hash = hash
        self._hash_str = hash_str
        self.chat_template = chat_template
        self.data_name = data_name

        self._media_root = ""
        self._image_path: list[str] = []
        self._video_path: list[str] = []
        self._image_wh_list: list[list] = []
        self._video_wh_list: list[list] = []
        self._video_extra_info_list: list[dict] = []

        self._trim_memory_interval = trim_memory_interval
        self._trim_memory_counter = 0

        self._hash_str += f"llm_pack_weight:{llm_pack_weight}_visual_pack_weight:{visual_pack_weight}"
        super().__init__(tokenizer, llm_pack_weight=llm_pack_weight, visual_pack_weight=visual_pack_weight)

    def calc_num_tokens_multi_modal_get_item(self, data_item: dict) -> CacheItem:
        raise NotImplementedError

    def multi_modal_get_item(self, data_item: dict, media_root: str = "") -> BaseMLLMDataItem:
        raise NotImplementedError

    def calc_num_tokens_video_get_item(self, data_item: dict) -> CacheItem:
        raise NotImplementedError

    def video_get_item(self, data_item: dict, media_root: str = "") -> BaseMLLMDataItem:
        raise NotImplementedError

    def calc_num_tokens_pure_text_get_item(self, data_item) -> CacheItem:
        messages = ChatMessages(messages=data_item["messages"], tools=data_item.get("tools"))
        tokenized = messages.tokenize(self.tokenizer, self.chat_template)
        input_ids = tokenized["input_ids"]
        labels = tokenized["labels"]
        input_ids, _ = self._truncated_input_and_labels(input_ids, labels)
        return {"num_tokens": len(input_ids), "num_img_tokens": [0]}

    def pure_text_get_item(self, data_item: Any) -> BaseMLLMDataItem:
        raise NotImplementedError

    def _truncated_input_and_labels(self, input_ids, labels: torch.Tensor | None = None):
        if self.max_length is not None and len(input_ids) > self.max_length:
            logger.info(
                f"WARNING: input_ids length {len(input_ids)} exceeds model_max_length {self.max_length}. truncated!"
            )
            input_ids = input_ids[: self.max_length]
            if labels is not None:
                labels = labels[: self.max_length]
        return input_ids, labels

    def _discard_damaged_sample(self, reason: str) -> CacheItem:
        """单条脏数据/未支持媒体边界的统一出口。

        cache 阶段：log warning 并按损坏样本丢弃（num_tokens=0，打包前被 ``_filter_sampled_indices``
        过滤）；runtime 阶段：抛出，由上游数据集（如 VLMJsonlDataset）换成无 loss 的占位样本。
        两种状态都不因单条脏数据中断训练——cache 构建跑在 worker 子进程里，任何逃逸的异常都会
        杀死 worker 并让主进程永远阻塞在结果队列上。
        """
        if self.state == "cache":
            logger.warning(f"{reason} Discard this data.")
            return CacheItem(num_tokens=0, num_img_tokens=[0])
        raise NotImplementedError(reason)

    @with_proxy_attention_flops
    def __call__(self, item: dict, media_root: str = "", **kwargs) -> T | CacheItem:  # type: ignore[override]
        # 公开接口按“采集媒体 → 拒绝不支持的组合 → cache 或 runtime → 返回”线性展开：状态判断
        # 只出现一次，cache 的异常出口（try 包住三种计算）与 runtime 的内存整理各自只出现一次。
        try:
            self._media_root = media_root
            self._image_path, self._video_path, extra_info = self._collect_media(item)
            self._image_wh_list = extra_info["image_wh"]
            self._video_wh_list = extra_info["video_wh"]
            self._video_extra_info_list = extra_info["video_extra_info"]
        except (NotImplementedError, *_DIRTY_DATA_ERRORS) as e:
            # 模型家族显式不支持的数据边界与单条脏数据统一走丢弃通道；runtime 侧不能吞——
            # NotImplementedError 原样上抛（上游按不支持边界处理），其余包 RuntimeError 暴露。
            if self.state != "cache":
                if isinstance(e, NotImplementedError):
                    raise
                raise RuntimeError(f"!!!! {type(e).__name__}: {e} of {self.data_name}") from e
            return self._discard_damaged_sample(f"{type(e).__name__}: {e} of {self.data_name}")
        if len(self._image_path) > 0 and len(self._video_path) > 0:
            return self._discard_damaged_sample(
                "Mixed image and video samples in one record are not supported by "
                f"{type(self).__name__}; please split them into separate records. "
                f"data_name: {self.data_name}, data_id: {item.get('id', '')}."
            )
        if self.state == "cache":
            try:
                if len(self._image_path) > 0:
                    return self.calc_num_tokens_multi_modal_get_item(item)
                if len(self._video_path) > 0:
                    return self.calc_num_tokens_video_get_item(item)
                return self.calc_num_tokens_pure_text_get_item(item)
            except _DIRTY_DATA_ERRORS as e:
                return self._discard_damaged_sample(f"{type(e).__name__}: {e} of {self.data_name}")
        if len(self._image_path) > 0:
            ret = self.multi_modal_get_item(item, media_root)
        elif len(self._video_path) > 0:
            ret = self.video_get_item(item, media_root)
        else:
            ret = self.pure_text_get_item(item)
        if len(self._image_path) > 0 or len(self._video_path) > 0:
            if self._trim_memory_counter % self._trim_memory_interval == 0:
                trim_memory()
            self._trim_memory_counter += 1
        return ret

    def _collect_media(self, item: dict):
        return collect_image_video_paths_and_extra(item["messages"], allow_all_roles=self.allow_all_roles)

    def hash(self) -> str:
        if self._hash is None:
            # truncate to 16 characters prevent too long cache directory
            if self._tokenizer_hash is None:
                _tokenizer_hash = tokenizer_xxhash(self.tokenizer)[:16]
            else:
                _tokenizer_hash = self._tokenizer_hash
            _init_hash = xxhash.xxh64(self._hash_str.encode()).hexdigest()[:16]
            self._hash = f"{_tokenizer_hash}_{_init_hash}"
        else:
            assert isinstance(self._hash, str), (
                "hash is not a valid string, it means `InternS1TokenizeFunction._hash` is modified by user."
            )

        return self._hash


class BaseMLLMTokenizeFnConfig(BaseModel):
    model_config = ConfigDict(
        title="Base dataset config for xtuner",
        extra="forbid",
        protected_namespaces=(),
    )
    chat_template: str
    system_message: str | None = None
    max_length: int | None = None
    hash: str | None = None
    debug: bool = False
    oss_time_log_thr: int = 10  # 10s
    add_eos_token: bool = True  # for mllm pretrain
    add_bos_token: bool = False  # for mllm pretrain
    llm_pack_weight: float = 1.0
    visual_pack_weight: float = 0.0
    trim_memory_interval: int = 1

    def build(
        self, tokenizer, tokenizer_hash: str | None = None, anno_name: str = "", **kwargs
    ) -> BaseMLLMTokenizeFunction:
        raise NotImplementedError("The 'build' method must be implemented.")


class OSSLoaderConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    backend: Literal["petrel"] = "petrel"
    backend_kwargs: dict = {}
