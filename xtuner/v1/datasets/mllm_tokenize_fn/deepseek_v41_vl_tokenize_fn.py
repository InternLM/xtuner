# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 chats with images, for the cache and the runtime.

An image block of a user message is rendered as the image placeholder and expanded into its image
span. The length of the span follows from the pixel size of the image alone, so the cache path counts
the tokens of a sample from the ``image_wh`` of its image blocks, without reading the images, and the
runtime path reads the images and produces their patches. Both paths tokenize the conversation the
same way.

Videos are not supported: DeepSeek-V4.1 takes images only.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Tuple

import torch
from PIL import Image
from pydantic import ConfigDict

from transformers import PreTrainedTokenizer
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE_END,
    IMAGE_PLACEHOLDER,
    IMAGE_START,
    DeepseekV41ChatMessages,
    image_span,
)
from xtuner.v1.data_proto.templates import CHAT_TEMPLATE_MAP
from xtuner.v1.utils import get_logger

from ..data_item import CacheItem, DeepseekV41VLDataItem
from .base_mllm_tokenize_fn import (
    BaseMLLMTokenizeFnConfig,
    BaseMLLMTokenizeFunction,
    OSSLoaderConfig,
    collect_image_video_paths_and_extra,
    get_image_path,
    load_image,
)
from .deepseek_v41_image import ImageGrid, load_image_sizing, plan_image_grid, preprocess_image
from .image_data_uri import is_data_uri, load_image_data_uri
from .qwen3_vl_utils import Qwen3VLOSSLoader, pil_loader


logger = get_logger()

_IMAGE_TYPES = ("image", "image_url")
_VIDEO_TYPES = ("video", "video_url")


class DeepseekV41VLTokenizeFunction(BaseMLLMTokenizeFunction):
    """Tokenize DeepSeek-V4.1 chats with images.

    Args:
        tokenizer (PreTrainedTokenizer): Tokenizer of a DeepSeek-V4.1 checkpoint.
        model_path (str): Directory of the checkpoint. Its ``config.json`` carries the image
            settings and the image token ID.
        anno_name (str): Name of the annotation file, for the logs.
        system_message (str | None): System message put in front of a conversation that has none.
        synthesize_system_for_tools (bool): Put an empty system message in front of a conversation
            that carries tools but does not start with a system message, so that the schemas render
            instead of being dropped as the official encoder drops them. It does nothing where
            ``system_message`` is set.
        max_length (int | None): Tokens kept of a sample. A cut may not fall inside an image span.
        llm_pack_weight (float): Weight of the text tokens in the packing proxy.
        visual_pack_weight (float): Weight of the image patches in the packing proxy.
        tokenizer_hash (str | None): Hash of the tokenizer, computed when not given.
        hash (str | None): Hash of the function, computed when not given.
        debug (bool): Log slow reads from OSS.
        oss_time_log_thr (int): Seconds after which a read from OSS is logged.
        trim_memory_interval (int): Trim the allocator memory every so many samples with images.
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
        synthesize_system_for_tools: bool = False,
        debug: bool = False,
        oss_time_log_thr: int = 10,
        trim_memory_interval: int = 1,
        oss_loader_cfg: OSSLoaderConfig | None = None,
    ) -> None:
        if max_length is not None and max_length <= 0:
            raise ValueError(f"max_length must be positive, got {max_length}")
        self.sizing, self.image_token_id = load_image_sizing(model_path)
        # The placeholder is spelled differently across tokenizer revisions, so its ID comes from the
        # checkpoint; a tokenizer that knows the spelling has to agree with it.
        known_id = tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
        if known_id is not None and known_id != tokenizer.unk_token_id and known_id != self.image_token_id:
            raise ValueError(
                f"The tokenizer spells the image placeholder {IMAGE_PLACEHOLDER} as token {known_id}, "
                f"the checkpoint as {self.image_token_id}"
            )
        self.system_message = system_message
        self.synthesize_system_for_tools = synthesize_system_for_tools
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
        sizing = self.sizing
        # Every parameter that changes the number of tokens of a sample goes into the hash: it is the
        # only thing that invalidates the on-disk length cache.
        _hash_str = (
            f"{sizing.patch_size}_{sizing.downsample_ratio}_{sizing.min_pixels}_{sizing.max_image_tokens}_"
            f"image_token_id:{self.image_token_id}_model_path:{model_path}_max_length:{max_length}_"
            f"system_message:{system_message}_deepseek_v41_chat_v3_"
            f"s{int(synthesize_system_for_tools)}"
        )
        super().__init__(
            tokenizer,
            # Read for `only_last_assistant_loss`; the layout itself is `DeepseekV41ChatMessages`'.
            CHAT_TEMPLATE_MAP["deepseek-v4.1"],
            max_length,
            tokenizer_hash,
            hash,
            hash_str=_hash_str,
            data_name=self.data_name,
            llm_pack_weight=llm_pack_weight,
            visual_pack_weight=visual_pack_weight,
            trim_memory_interval=trim_memory_interval,
        )

    # ---- images ----

    def calc_num_tokens_multi_modal_get_item(self, data_item: dict) -> CacheItem:
        if len(self._image_wh_list) != len(self._image_path):
            raise RuntimeError(
                f"Every image block needs its image_wh ([width, height]): the tokens of a sample are counted "
                f"before the images are read; data_name: {self.data_name}, data_id: {data_item.get('id', '')}"
            )
        grids = [plan_image_grid(width, height, self.sizing) for width, height in self._image_wh_list]
        input_ids, _, _, kept = self._tokenize(data_item, grids)
        return {"num_tokens": len(input_ids), "num_img_tokens": [grid.num_patches for grid in grids[:kept]]}

    def multi_modal_get_item(self, data_item: dict, media_root: str = "") -> DeepseekV41VLDataItem:
        patches_list: list[torch.Tensor] = []
        grids: list[ImageGrid] = []
        for index, image_file in enumerate(self._image_path):
            # One image at a time: the decoded image is dropped before the next one is read.
            image = self._load_image(image_file, media_root)
            if self._image_wh_list and [image.width, image.height] != list(self._image_wh_list[index]):
                raise RuntimeError(
                    f"image_wh {self._image_wh_list[index]} does not match the {image.width} x {image.height} "
                    f"image {image_file}; data_name: {self.data_name}, data_id: {data_item.get('id', '')}"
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
            "num_img_tokens": [grid.num_patches for grid in grids],
            "mm_token_type_ids": torch.tensor([token_types], dtype=torch.long),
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
            "mm_token_type_ids": torch.tensor([token_types], dtype=torch.long),
        }

    # ---- shared by the cache and the runtime paths ----

    def _collect_media(self, item: dict) -> tuple[list[str], list[str], dict]:
        # Refused before the base class dispatches on the media: neither path may reach a boundary
        # it would report with an error the cache workers do not survive.
        for message in item["messages"]:
            if not isinstance(message, Mapping):
                # The shared collector refuses it with an error the cache workers survive.
                continue
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, Mapping):
                    continue
                kind = block.get("type")
                if kind in _VIDEO_TYPES:
                    raise RuntimeError(
                        f"DeepSeek-V4.1 takes images, not videos; data_name: {self.data_name}, "
                        f"data_id: {item.get('id', '')}"
                    )
                if kind in _IMAGE_TYPES and message.get("role") not in ("user", "tool"):
                    raise RuntimeError(
                        f"DeepSeek-V4.1 renders image blocks in user messages and in tool results, "
                        f"got a {message.get('role')!r} message; data_name: {self.data_name}, "
                        f"data_id: {item.get('id', '')}"
                    )
        # The tool results fold into the user turn that follows them, so their placeholders come
        # in the document order of the messages; every role's blocks are collected for that order.
        return collect_image_video_paths_and_extra(item["messages"], allow_all_roles=True)

    def _load_image(self, image_file: str, media_root: str) -> Image.Image:
        if is_data_uri(image_file):
            return load_image_data_uri(image_file)
        path = get_image_path(image_file, media_root)
        if "s3://" not in path:
            return load_image(path)
        assert self.oss_loader is not None, "Please use oss_loader_cfg to load images from s3."
        return pil_loader(self.oss_loader.client.get(path))

    def _tokenize(self, data_item: dict, grids: Sequence[ImageGrid]) -> Tuple[list[int], list[int], list[int], int]:
        spans = [image_span(grid.n_llm_h, grid.n_llm_w, self.image_token_id) for grid in grids]
        messages = list(data_item["messages"])
        if self.system_message is not None and (not messages or messages[0].get("role") != "system"):
            messages = [{"role": "system", "content": self.system_message}, *messages]
        chat = DeepseekV41ChatMessages(
            messages=messages,
            tools=data_item.get("tools"),
            synthesize_system_for_tools=self.synthesize_system_for_tools,
        )
        # Thinking mode whenever an assistant reasoned; the effort line renders in it only.
        enable_thinking = any(message.get("reasoning_content") for message in messages)
        reasoning_effort = (data_item.get("metadata") or {}).get("reasoning_effort")
        tokenized = chat.tokenize_with_images(
            self.tokenizer,
            self.chat_template,
            image_spans=spans,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        input_ids, labels, token_types = (
            tokenized["input_ids"],
            tokenized["labels"],
            tokenized["mm_token_type_ids"],
        )
        # The check by name covers the spelling of the release; the IDs cover every spelling a
        # tokenizer revision may give the image token. The literal escape keeps a spelled
        # placeholder as plain words in input_ids, so the count runs on the matched encoding of
        # the rendered prompt with the real placeholders scrubbed out, where a tokenizer that
        # does not know the release spelling contributes nothing.
        scrubbed = chat.get_prompt(
            chat_template=self.chat_template, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort
        ).replace(IMAGE_PLACEHOLDER, " ")
        if self.tokenizer.encode(scrubbed, add_special_tokens=False).count(self.image_token_id):
            raise RuntimeError(
                f"Text spells the image placeholder; data_name: {self.data_name}, data_id: {data_item.get('id', '')}"
            )
        kept = len(grids)
        max_length = self.max_length
        if max_length is not None and len(input_ids) > max_length:
            logger.info(
                f"WARNING: input_ids length {len(input_ids)} exceeds model_max_length {max_length}. truncated!"
            )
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
        chat_template (str): Unused beyond its default: ``DeepseekV41ChatMessages`` renders the
            layout. The base class declares the field.
        model_path (str): Directory of the checkpoint. Its ``config.json`` carries the image settings
            and the image token ID.
        oss_loader_cfg (OSSLoaderConfig | None): Backend that reads images from OSS.
        synthesize_system_for_tools (bool): Put an empty system message in front of a conversation
            that carries tools but does not start with a system message, so that the schemas
            render instead of being dropped as the official encoder drops them. It does nothing
            where ``system_message`` is set.
    """

    model_config = ConfigDict(title="DeepSeek-V4.1 VL dataset config for xtuner", extra="forbid")
    chat_template: str = "deepseek-v4.1"
    model_path: str
    oss_loader_cfg: OSSLoaderConfig | None = None
    synthesize_system_for_tools: bool = False

    def build(
        self, tokenizer, tokenizer_hash: str | None = None, anno_name: str = "", **kwargs
    ) -> DeepseekV41VLTokenizeFunction:
        return DeepseekV41VLTokenizeFunction(
            tokenizer,
            self.model_path,
            anno_name,
            system_message=self.system_message,
            max_length=self.max_length,
            llm_pack_weight=self.llm_pack_weight,
            visual_pack_weight=self.visual_pack_weight,
            tokenizer_hash=tokenizer_hash,
            hash=self.hash,
            synthesize_system_for_tools=self.synthesize_system_for_tools,
            debug=self.debug,
            oss_time_log_thr=self.oss_time_log_thr,
            trim_memory_interval=self.trim_memory_interval,
            oss_loader_cfg=self.oss_loader_cfg,
        )
