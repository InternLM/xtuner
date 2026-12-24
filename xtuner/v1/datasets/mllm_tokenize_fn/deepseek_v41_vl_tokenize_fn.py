# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 chats with images, for the cache and the runtime.

Each image block is rendered as a placeholder and expanded into its unsupervised
image span. The cache uses ``image_wh`` when present and reads only the header of a local or embedded
image otherwise. Remote images require ``image_wh``. The runtime produces the patches and checks
any supplied sizes. Both paths tokenize the conversation the same way.

Videos are not supported: DeepSeek-V4.1 takes images only.
"""

from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path
from typing import Tuple

import torch
from PIL import Image
from pydantic import ConfigDict, Field, model_validator

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE_END,
    IMAGE_PLACEHOLDER,
    IMAGE_START,
    DeepseekV41ChatMessages,
    check_special_tokens,
    image_span,
)
from xtuner.v1.data_proto.messages.deepseek_v41_tools import iter_content_parts
from xtuner.v1.data_proto.templates import CHAT_TEMPLATE_MAP
from xtuner.v1.utils import get_logger

from ..data_item import CacheItem, DeepseekV41VLDataItem
from .base_mllm_tokenize_fn import (
    BaseMLLMTokenizeFnConfig,
    BaseMLLMTokenizeFunction,
    OSSLoaderConfig,
    get_image_path,
    load_image,
)
from .deepseek_v41_image import ImageGrid, load_image_sizing, plan_image_grid, preprocess_image
from .image_data_uri import decode_image_data_uri, is_data_uri, load_image_data_uri
from .qwen3_vl_utils import Qwen3VLOSSLoader


logger = get_logger()

_IMAGE_TYPES = ("image", "image_url")
_VIDEO_TYPES = ("video", "video_url")


def _image_size(value) -> list[int] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)) and len(value) == 1:
        value = value[0]
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(type(n) is int and n > 0 for n in value):
        raise ValueError("image_wh must be [width, height] in positive whole pixels")
    return list(value)


def _image_source(block: Mapping) -> tuple[str, list[int] | None]:
    """Extract the source and optional size without losing outer metadata."""
    if block["type"] == "image_url":
        source = block.get("image_url")
    else:
        source = block.get("image") or (block if "url" in block or "data" in block else block.get("source"))
    outer = _image_size(block.get("image_wh"))
    if isinstance(source, Mapping):
        inner = _image_size(source.get("image_wh")) if source is not block else None
        if inner and outer and inner != outer:
            raise ValueError("Conflicting image_wh values")
        outer = inner or outer
        url = source.get("url")
        if "url" not in source and isinstance(data := source.get("data"), str) and data.strip():
            url = f"data:{source.get('media_type') or 'image/png'};base64,{data}"
    else:
        url = source
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Image block does not contain a valid URL or data")
    return url, outer


class DeepseekV41VLTokenizeFunction(BaseMLLMTokenizeFunction):
    """Tokenize DeepSeek-V4.1 chats with images.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
        model_path (str): Directory of the checkpoint. Its ``config.json`` carries the image
            settings and the image token ID.
        anno_name (str): Name of the annotation file, for the logs.
        system_message (str | None): System message put in front of a conversation that has none.
        max_length (int | None): Tokens kept of a sample. A cut may not fall inside an image span.
        llm_pack_weight (float): Weight of the text tokens in the packing proxy.
        visual_pack_weight (float): Weight of the image patches in the packing proxy.
        tokenizer_hash (str | None): Hash of the tokenizer, computed when not given.
        hash (str | None): Hash of the function, computed when not given.
        debug (bool): Log slow reads from OSS.
        oss_time_log_thr (int): Seconds after which a read from OSS is logged.
        trim_memory_interval (int): Trim the allocator memory every so many samples with images.
        min_pixels (int | None): Target area for upscaling small images, subject to both ceilings.
        max_pixels (int | None): Maximum padded area in pixels per image.
        max_image_tokens (int | None): Per-image token limit including row separators and delimiters.
        literal_special_tokens (bool): Treat added-token spellings in data as ordinary text. Requires
            a fast tokenizer. Defaults to True.
        oss_loader_cfg (OSSLoaderConfig | None): Backend that reads images from OSS.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        model_path: str,
        anno_name: str,
        system_message: str | None = None,
        max_length: int | None = None,
        llm_pack_weight: float = 1.0,
        visual_pack_weight: float = 0.0,
        tokenizer_hash: str | None = None,
        hash: str | None = None,
        debug: bool = False,
        oss_time_log_thr: int = 10,
        trim_memory_interval: int = 1,
        oss_loader_cfg: OSSLoaderConfig | None = None,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        max_image_tokens: int | None = None,
        literal_special_tokens: bool = True,
        drop_thinking: bool = False,
    ) -> None:
        if max_length is not None and max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        self.sizing, self.image_token_id = load_image_sizing(
            model_path, min_pixels=min_pixels, max_pixels=max_pixels, max_image_tokens=max_image_tokens
        )
        # The placeholder is spelled differently across tokenizer revisions, so its ID comes from the
        # checkpoint; a tokenizer that knows the spelling has to agree with it.
        known_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        if known_id is not None and known_id != tokenizer.unk_token_id and known_id != self.image_token_id:
            raise ValueError(
                f"The tokenizer spells the image placeholder {IMAGE_PLACEHOLDER} as token {known_id}, "
                f"the checkpoint as {self.image_token_id}"
            )
        # Before the first sample: a tokenizer without the chat's special tokens would be refused
        # sample by sample, as damaged data.
        check_special_tokens(tokenizer)
        if literal_special_tokens and not hasattr(tokenizer, "backend_tokenizer"):
            raise ValueError("literal_special_tokens requires a fast tokenizer")
        self.literal_special_tokens = literal_special_tokens
        self.drop_thinking = drop_thinking
        self.system_message = system_message
        self.debug = debug
        self.oss_time_log_thr = oss_time_log_thr
        self.oss_loader = None
        if oss_loader_cfg is not None:
            self.oss_loader = Qwen3VLOSSLoader(
                backend=oss_loader_cfg.backend,
                debug=self.debug,
                oss_time_log_thr=self.oss_time_log_thr,
                **oss_loader_cfg.backend_kwargs,
            )
        self.data_name = Path(anno_name).name
        self._warned_missing_image_wh = False
        sizing = self.sizing
        # Every parameter that changes the number of tokens of a sample goes into the hash: it is the
        # only thing that invalidates the on-disk length cache. The directory of the checkpoint is
        # not one: the settings read from it are, and a path changes with a symlink.
        template = CHAT_TEMPLATE_MAP["deepseek-v4.1"]
        _hash_str = (
            f"{sizing.patch_size}_{sizing.downsample_ratio}_{sizing.min_pixels}_{sizing.max_pixels}_"
            f"max_image_tokens:{sizing.max_image_tokens}_literal_special_tokens:{literal_special_tokens}_"
            f"drop_thinking:{drop_thinking}_"
            f"image_token_id:{self.image_token_id}_max_length:{max_length}_"
            f"system_message:{system_message}_only_last:{getattr(template, 'only_last_assistant_loss', False)}_"
            f"deepseek_v41_chat_v10"
        )
        super().__init__(
            tokenizer,
            # Read for `only_last_assistant_loss`; the layout itself is `DeepseekV41ChatMessages`'.
            template,
            max_length,
            tokenizer_hash,
            hash,
            hash_str=_hash_str,
            data_name=self.data_name,
            llm_pack_weight=llm_pack_weight,
            visual_pack_weight=visual_pack_weight,
            trim_memory_interval=trim_memory_interval,
        )

    def __call__(self, item: dict, media_root: str = "", **kwargs) -> DeepseekV41VLDataItem | CacheItem:
        # 解析后的消息和媒体根目录仅在本次采集与编码之间共享。
        return super().__call__({**item, "_media_root": media_root}, media_root=media_root, **kwargs)

    # ---- images ----

    def calc_num_tokens_multi_modal_get_item(self, data_item: dict) -> CacheItem:
        grids = []
        for image_file, size in zip(self._image_path, self._image_wh_list, strict=True):
            width, height = size or self._read_image_size(image_file, data_item["_media_root"])
            grids.append(plan_image_grid(width, height, self.sizing))
        input_ids, _, _, kept = self._tokenize(data_item, grids)
        # A cut that drops every image leaves an item that counts zero image tokens, as a text item does.
        return {"num_tokens": len(input_ids), "num_img_tokens": [grid.num_patches for grid in grids[:kept]] or [0]}

    def _read_image_size(self, image_file: str, media_root: str) -> tuple[int, int]:
        embedded = is_data_uri(image_file)
        path = "data URI" if embedded else get_image_path(image_file, media_root)
        if "://" in path:
            raise RuntimeError("Remote images require image_wh")
        try:
            source = BytesIO(decode_image_data_uri(image_file)) if embedded else path
            with Image.open(source) as image:
                # 与运行时一致，直接使用 Pillow 的宽高，不额外按 EXIF 旋转。
                size = image.size
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            raise RuntimeError("Missing image_wh and cannot read image header") from None
        if not self._warned_missing_image_wh:
            logger.warning(
                f"{self.data_name}: reading image headers for missing image_wh. Supply [width, height] to avoid cache I/O."
            )
            self._warned_missing_image_wh = True
        return size

    def multi_modal_get_item(self, data_item: dict, media_root: str = "") -> DeepseekV41VLDataItem:
        patches_list: list[torch.Tensor] = []
        grids: list[ImageGrid] = []
        for index, (image_file, size) in enumerate(zip(self._image_path, self._image_wh_list, strict=True)):
            # One image at a time: the decoded image is dropped before the next one is read.
            try:
                image = self._load_image(image_file, media_root)
            except Exception as exc:
                if (
                    not is_data_uri(image_file)
                    and "://" not in image_file
                    and "://" not in media_root
                    and "?" not in image_file
                ):
                    raise
                # 加载器异常可能带签名 URL 或内嵌载荷，只记录样本和图片序号。
                raise RuntimeError(
                    f"Cannot load image {index} of {self.data_name}, data_id: {data_item.get('id', '')} ({type(exc).__name__})"
                ) from None
            if size and [image.width, image.height] != list(size):
                raise RuntimeError(
                    f"image_wh {size} does not match the {image.width} x {image.height} "
                    f"image {index}; data_name: {self.data_name}, data_id: {data_item.get('id', '')}"
                )
            patches, grid = preprocess_image(image, self.sizing)
            del image
            patches_list.append(patches)
            grids.append(grid)

        input_ids, labels, token_types, kept = self._tokenize(data_item, grids)
        grids = grids[:kept]
        item: DeepseekV41VLDataItem = {
            "input_ids": input_ids,
            "labels": labels,
            "num_tokens": len(input_ids),
            "num_imgs": [kept],
            "num_img_tokens": [grid.num_patches for grid in grids] or [0],  # a cut that drops every image
            "token_types": torch.tensor([token_types], dtype=torch.long),
        }
        if kept:
            item["pixel_values"] = patches_list[0] if kept == 1 else torch.cat(patches_list[:kept], dim=0)
            item["image_grid_thw"] = torch.tensor([[1, grid.n_vit_h, grid.n_vit_w] for grid in grids])
        return item

    # ---- pure text ----

    def calc_num_tokens_pure_text_get_item(self, data_item: dict) -> CacheItem:
        input_ids, _, _, _ = self._tokenize(data_item, [])
        return {"num_tokens": len(input_ids), "num_img_tokens": [0]}

    def pure_text_get_item(self, data_item: dict) -> DeepseekV41VLDataItem:
        input_ids, labels, token_types, _ = self._tokenize(data_item, [])
        return {
            "input_ids": input_ids,
            "labels": labels,
            "num_tokens": len(input_ids),
            "num_imgs": [0],
            "num_img_tokens": [0],
            "token_types": torch.tensor([token_types], dtype=torch.long),
        }

    # ---- shared by the cache and the runtime paths ----

    def _collect_media(self, item: dict) -> tuple[list[str], list[str], dict]:
        messages = item["messages"]
        if not all(isinstance(message, Mapping) for message in messages):
            raise TypeError("Expected a list of messages")
        if self.system_message is not None and (not messages or messages[0].get("role") != "system"):
            messages = [{"role": "system", "content": self.system_message}, *messages]
        chat = DeepseekV41ChatMessages.from_sample(messages, item, default_drop_thinking=self.drop_thinking)
        item["_chat"] = chat
        paths, sizes = [], []
        for message in chat.ordered_messages:
            for block in iter_content_parts(message):
                if not isinstance(block, Mapping):
                    continue
                kind = block.get("type")
                if kind in _VIDEO_TYPES:
                    raise RuntimeError(
                        f"DeepSeek-V4.1 takes images, not videos; data_name: {self.data_name}, "
                        f"data_id: {item.get('id', '')}"
                    )
                if kind in _IMAGE_TYPES:
                    url, size = _image_source(block)
                    paths.append(url)
                    sizes.append(size)
        return paths, [], {"image_wh": sizes, "video_wh": [], "video_extra_info": []}

    def _load_image(self, image_file: str, media_root: str) -> Image.Image:
        if is_data_uri(image_file):
            return load_image_data_uri(image_file)
        path = get_image_path(image_file, media_root)
        if "s3://" not in path:
            return load_image(path)
        assert self.oss_loader is not None, "Please use oss_loader_cfg to load images from s3."
        # Through the loader's own call, not its client: the call is what logs slow reads.
        return self.oss_loader(path, image_type="image")

    def _tokenize(self, data_item: dict, grids: Sequence[ImageGrid]) -> Tuple[list[int], list[int], list[int], int]:
        spans = [image_span(grid.n_llm_h, grid.n_llm_w, self.image_token_id) for grid in grids]
        chat: DeepseekV41ChatMessages = data_item["_chat"]
        tokenized = chat.tokenize_with_images(
            self.tokenizer, self.chat_template, image_spans=spans, literal_special_tokens=self.literal_special_tokens
        )
        input_ids, labels, token_types = (
            tokenized["input_ids"],
            tokenized["labels"],
            tokenized["token_types"],
        )
        # Only real image blocks may contribute image IDs, regardless of the tokenizer's spelling.
        if input_ids.count(self.image_token_id) != sum(len(ids) for ids, _ in spans):
            raise RuntimeError(
                f"Text spells the image placeholder; data_name: {self.data_name}, data_id: {data_item.get('id', '')}"
            )
        kept = len(grids)
        max_length = self.max_length
        if max_length is not None and len(input_ids) > max_length:
            max_length = chat.sft_cutoff(labels, max_length)
            logger.info(f"Truncating {len(input_ids)} tokens to {max_length} (max_length={self.max_length})")
            # A span that began before the cut and did not end before it is cut in half. The images
            # behind the cut are dropped, with their patches.
            starts = token_types[:max_length].count(IMAGE_START)
            kept = token_types[:max_length].count(IMAGE_END)
            if starts != kept:
                raise RuntimeError(
                    f"max_length={max_length} cuts an image span in half; data_name: {self.data_name}, "
                    f"data_id: {data_item.get('id', '')}"
                )
            input_ids, labels, token_types = input_ids[:max_length], labels[:max_length], token_types[:max_length]
        return input_ids, labels, token_types, kept


class DeepseekV41VLTokenizeFnConfig(BaseMLLMTokenizeFnConfig):
    """Dataset configuration of DeepSeek-V4.1 chats with images.

    Args:
        chat_template (str): Only the default is accepted: ``DeepseekV41ChatMessages`` renders the
            layout, so another value would be silently ignored (the base class declares the field).
        model_path (str): Directory of the checkpoint. Its ``config.json`` carries the image settings
            and the image token ID.
        min_pixels (int | None): Target area for upscaling small images, subject to both ceilings.
        max_pixels (int | None): Maximum padded area in pixels per image.
        max_image_tokens (int | None): Per-image token limit including row separators and delimiters.
        literal_special_tokens (bool): Treat added-token spellings in data as ordinary text. Requires
            a fast tokenizer. Defaults to True.
        oss_loader_cfg (OSSLoaderConfig | None): Backend that reads images from OSS.
    """

    model_config = ConfigDict(title="DeepSeek-V4.1 VL dataset config for xtuner", extra="forbid")
    chat_template: str = "deepseek-v4.1"
    model_path: str
    min_pixels: int | None = Field(default=None, gt=0)
    max_pixels: int | None = Field(default=None, gt=0)
    max_image_tokens: int | None = Field(default=None, ge=4)
    literal_special_tokens: bool = True
    drop_thinking: bool = False
    oss_loader_cfg: OSSLoaderConfig | None = None

    @model_validator(mode="after")
    def _refuse_ignored_knobs(self):
        # The base class declares chat_template, add_bos_token and add_eos_token for the other
        # tokenizers; here the chat's own renderer lays the sample out and writes the special
        # tokens, so a non-default value would be silently ignored instead of taking effect.
        if self.chat_template != "deepseek-v4.1":
            raise ValueError(
                f"chat_template={self.chat_template!r} has no effect here: DeepseekV41ChatMessages "
                "renders the layout. Drop the field."
            )
        if self.add_bos_token or not self.add_eos_token:
            raise ValueError(
                f"add_bos_token={self.add_bos_token}, add_eos_token={self.add_eos_token} have no "
                "effect here: the chat renderer writes the special tokens. Drop the fields."
            )
        return self

    def build(
        self, tokenizer, tokenizer_hash: str | None = None, anno_name: str = "", **kwargs
    ) -> DeepseekV41VLTokenizeFunction:
        return DeepseekV41VLTokenizeFunction(
            tokenizer,
            self.model_path,
            anno_name,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            max_image_tokens=self.max_image_tokens,
            literal_special_tokens=self.literal_special_tokens,
            drop_thinking=self.drop_thinking,
            system_message=self.system_message,
            max_length=self.max_length,
            llm_pack_weight=self.llm_pack_weight,
            visual_pack_weight=self.visual_pack_weight,
            tokenizer_hash=tokenizer_hash,
            hash=self.hash,
            debug=self.debug,
            oss_time_log_thr=self.oss_time_log_thr,
            trim_memory_interval=self.trim_memory_interval,
            oss_loader_cfg=self.oss_loader_cfg,
        )
