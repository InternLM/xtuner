# Copyright (c) OpenMMLab. All rights reserved.
"""无状态 GLM-5.3-Flash VL 编解码器，供 SFT 与 Reasoning RL 薄壳平级组合。

Scope:
    仅服务 SFT 与 Reasoning RL 的数据集离线预分词（``mllm_tokenize_fn`` /
    ``rl_tokenize_fn``）。Agent RL（``TrialAgentLoop`` / Sandbox / Localhost）的在线分词归
    ``SessionServer`` + ``chat_template.py``，与本模块正交。

Invariants:
    - 所有公开方法只依赖入参与构造期只读配置，返回不可变 dataclass；不在 ``self`` 上暂存
      ``_image_path`` / ``_video_path``，也不使用模块级 ``ContextVar`` 传值；
    - 单条样本只渲染一次 chat template，``render`` 同时给出 rollout 用的 ``raw_prompt`` 与训练
      用的 ``input_ids`` / ``labels`` / ``mm_token_type_ids``；
    - cache 路径只按 ``image_wh`` / 视频元数据做几何预测，不读取任何像素。

Forbidden:
    - 严禁 RL 适配层继承 SFT 类或覆写截断钩子；
    - 严禁把本模块用于 ``TrialAgentLoop`` 在线分词。

Placeholder expansion and ``mm_token_type_ids`` are produced by calling the real HF
``Glm5NextProcessor``'s own public ``replace_image_token``/``replace_video_token``/
``create_mm_token_type_ids`` methods in BOTH the cache and runtime paths (design doc §8.2:
"cache 与 runtime 共用同一份构造代码"). Cache and runtime literally call the same HF code,
differing only in whether ``image_grid_thw`` / ``video_metadata`` come from geometry-only
prediction (cache, no media decode) or the real processor output (runtime).

``transformers`` 5.17.0 does not expose ``Glm5NextVideoProcessor.get_number_of_video_patches``
(only the image side has a convenience wrapper). Cache-path video grid prediction therefore
composes the two public building blocks that ARE exposed -- ``Glm5NextVideoProcessor.sample_frames``
(frame selection from metadata only) and the module-level ``smart_resize`` function (spatial resize
target) -- the same two calls the real preprocessing path makes internally. Verified bitwise-equal
to the real processor's ``video_grid_thw`` output for a synthetic 4-frame video.
"""

import copy
import os
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import xxhash
from PIL import Image

from transformers import AutoProcessor
from transformers.models.glm5_next.image_processing_glm5_next import smart_resize as image_smart_resize
from transformers.models.glm5_next.video_processing_glm5_next import smart_resize as video_smart_resize
from transformers.video_utils import VideoMetadata
from xtuner.v1.data_proto.messages.glm53_chat import (
    _tokenize_with_loss_mask,
    glm53_media_messages,
    render_glm53_chat,
)
from xtuner.v1.utils import get_logger

from ..utils import apply_exif_orientation, tokenizer_xxhash
from .base_mllm_tokenize_fn import (
    OSSLoaderConfig,
    collect_image_video_paths_and_extra,
    get_image_path,
    load_image,
)
from .image_data_uri import is_data_uri, load_image_data_uri
from .qwen3_vl_utils import Qwen3VLOSSLoader, pil_loader, sort_frames


logger = get_logger()

# Shared across datasets that use the same processor_path, mirroring qwen3_vl_tokenize_fn.py.
_PROCESSOR_CACHE: dict[str, Any] = {}

# `replace_image_token`/`replace_video_token` (HF) only replace the single INNER placeholder
# token; the `<|begin_of_image|>`/`<|end_of_image|>` (or `..._video...`) wrapper that
# render_glm53_chat/the jinja template emits around it stays untouched in the final sequence.
# Verified against a real processor(text=..., images=...) call: expanding the whole 3-token
# wrapper drops the begin/end tokens and undercounts num_tokens by 2 per media item.
_IMAGE_MARKER = "<|image|>"
_VIDEO_MARKER = "<|video|>"

# 用户显式覆盖 hash 时，缓存目录不会再随参数变化，必须人工重建预处理/打包产物。
EXPLICIT_HASH_WARNING = (
    "GLM-5.3 VL literal-token encoding uses an explicit hash: change it and rebuild "
    "preprocessing/packing caches to apply the fix."
)


@dataclass(frozen=True)
class Glm53VLMedia:
    """单条样本收集到的媒体引用（未解码）。

    Args:
        image_paths (list[str]): 图片 URL / data URI / 相对路径，按渲染 marker 顺序排列。
        video_paths (list[str]): 视频路径，按渲染 marker 顺序排列。
        image_wh (list[list[int]]): 与 ``image_paths`` 对应的 ``[width, height]``。
        video_wh (list[list[int]]): 与 ``video_paths`` 对应的 ``[width, height]``。
        video_extra_info (list[dict]): 与 ``video_paths`` 对应的视频元数据。
    """

    image_paths: list[str] = field(default_factory=list)
    video_paths: list[str] = field(default_factory=list)
    image_wh: list[list[int]] = field(default_factory=list)
    video_wh: list[list[int]] = field(default_factory=list)
    video_extra_info: list[dict] = field(default_factory=list)


@dataclass(frozen=True)
class Glm53VLMediaMeta:
    """Cache 路径的单样本长度元信息。

    Args:
        num_tokens (int): 截断后的 LLM token 数；截断切进视觉跨度时为 0。
        num_img_tokens (list[int]): 每个 ViT 序列的视觉 token 数。
    """

    num_tokens: int
    num_img_tokens: list[int]


@dataclass(frozen=True)
class Glm53VLRenderedSample:
    """Runtime 路径的单样本完整编码结果。

    Args:
        raw_prompt (str): 未展开媒体占位符的渲染文本，供 rollout / 推理侧使用。
        raw_prompt_ids (list[int] | None): 原始未展开文本的 token；仅 ``include_raw_prompt_ids=True`` 时填充。
        input_ids (list[int]): 展开后的训练 token。
        labels (list[int]): 与 ``input_ids`` 对齐的监督标签。
        mm_token_type_ids (list[int]): 与 ``input_ids`` 对齐的模态标记（0=text, 1=image, 2=video）。
        num_img_tokens (list[int]): 每个 ViT 序列的视觉 token 数。
        num_imgs (list[int]): 图片样本为图片数，视频/纯文本样本为 0。
        media (Glm53VLMedia): 本样本收集到的媒体引用。
        pixel_values (torch.Tensor | None): 图片 patch 张量。
        image_grid_thw (torch.Tensor | None): 图片 grid。
        pixel_values_videos (torch.Tensor | None): 视频 patch 张量。
        video_grid_thw (torch.Tensor | None): 视频 grid。
    """

    raw_prompt: str
    input_ids: list[int]
    labels: list[int]
    mm_token_type_ids: list[int]
    num_img_tokens: list[int]
    num_imgs: list[int]
    media: Glm53VLMedia
    raw_prompt_ids: list[int] | None = None
    pixel_values: torch.Tensor | None = None
    image_grid_thw: torch.Tensor | None = None
    pixel_values_videos: torch.Tensor | None = None
    video_grid_thw: torch.Tensor | None = None


def _video_frame_source(video_file: str, extra: dict) -> tuple[int, float]:
    """(frame count, fps) of the frames this video is actually read from.

    A frame folder -- marked by a trailing ``/``, the VLM data convention qwen3_vl's reader also
    keys on -- holds the video *after* resampling: ``processed_video_length`` frames at
    ``processed_fps``. Sampling has to index into that sequence; indexing it with the original
    video's frame count runs off the end of the folder (qwen3_vl's ``calc_frame_info`` rule 3). A
    video file is decoded from the original stream, so it keeps ``origin_video_length`` /
    ``origin_fps``.

    Decided from the path string rather than the filesystem on purpose: the cache path never
    touches the media, and the two paths must reach the same answer. When they disagreed, the
    cache predicted the original-length video (truncated to ``max_length``) while the runtime read
    overflowed the folder, and the dataset silently substituted a fake sample -- so the packer
    budgeted ~4096 tokens for a sample that trained as 33.
    """
    if video_file.endswith("/") and "processed_video_length" in extra:
        return extra["processed_video_length"], extra["processed_fps"]
    return extra["origin_video_length"], extra["origin_fps"]


def _read_video_frames(video_path: str, frame_indices: list[int]) -> list[Image.Image]:
    """Read specific frames from a video directory (numbered image files) or a
    real video file.

    Real video decoding uses ``decord`` directly rather than the qwen3_vl helpers: those assume qwen's merge-paired
    timestamp convention (``len(frames_indices) == len(timestamps) * 2``), which doesn't match GLM-5.3-Flash's own
    timestamp derivation (``VideoMetadata.timestamps``, computed from ``fps`` + ``frames_indices`` alone).
    """
    if os.path.isdir(video_path):
        files = sort_frames(os.listdir(video_path))
        return [Image.open(os.path.join(video_path, files[i])).convert("RGB") for i in frame_indices]

    from decord import VideoReader

    reader = VideoReader(video_path)
    frames = reader.get_batch(frame_indices).asnumpy()
    return [Image.fromarray(frame) for frame in frames]


def _expand_marker(
    text: str,
    loss_mask: list[bool],
    marker: str,
    expansions: list[str],
    literal_spans: list[tuple[int, int]] | None = None,
    *,
    data_name: str | None = None,
    data_id: Any = None,
) -> tuple[str, list[bool]]:
    """Expand template markers without loss, skipping literals and updating
    their character spans in place."""
    text_parts: list[str] = []
    mask_parts: list[list[bool]] = []
    replacements: list[tuple[int, int]] = []
    spans = literal_spans if literal_spans is not None else []
    cursor = span_index = 0
    for expansion_index, expansion in enumerate(expansions, start=1):
        idx = text.find(marker, cursor)
        while idx >= 0:
            while span_index < len(spans) and spans[span_index][1] <= idx:
                span_index += 1
            if span_index == len(spans) or spans[span_index][0] >= idx + len(marker):
                break
            idx = text.find(marker, idx + len(marker))
        if idx < 0:
            raise RuntimeError(
                f"Media marker/payload mismatch: no non-literal {marker!r} remains for "
                f"expansion {expansion_index}/{len(expansions)}, data_name: {data_name!r}, data_id: {data_id!r}."
            )
        text_parts.append(text[cursor:idx])
        mask_parts.append(loss_mask[cursor:idx])
        text_parts.append(expansion)
        mask_parts.append([False] * len(expansion))
        cursor = idx + len(marker)
        replacements.append((cursor, len(expansion) - len(marker)))
    text_parts.append(text[cursor:])
    mask_parts.append(loss_mask[cursor:])
    if literal_spans is not None:
        shifted_spans: list[tuple[int, int]] = []
        shift = replacement_index = 0
        for start, end in spans:
            while replacement_index < len(replacements) and replacements[replacement_index][0] <= start:
                shift += replacements[replacement_index][1]
                replacement_index += 1
            shifted_spans.append((start + shift, end + shift))
        literal_spans[:] = shifted_spans
    return "".join(text_parts), [flag for chunk in mask_parts for flag in chunk]


class Glm53VLCodec:
    """GLM-5.3-Flash VL 的无状态渲染与媒体编码器。

    构造期只保存只读配置；每条样本的媒体路径与像素都经入参和返回值传递。SFT 与 Reasoning RL
    适配层各自持有自己的 cache/runtime 协议与 hash，共享本类的编码结果。

    Args:
        tokenizer (Any): 与 processor 配套的 tokenizer，仅用于 token 编码。
        processor_path (str): HF processor 路径，按路径缓存后深拷贝实例。
        min_pixels (int | None): 覆盖 ``image_processor.min_image_tokens``。
        max_pixels (int | None): 覆盖 ``image_processor.max_image_tokens``。
        fps (float | None): 覆盖 ``video_processor.fps``。
        max_frames (int | None): 覆盖 ``video_processor.max_frames``。
        system_message (str | None): 样本缺少 system 消息时补在对话开头。
        add_generation_prompt (bool): 是否渲染生成前缀。
        enable_thinking (bool): GLM-5.3 官方模板忽略该参数，False 会被渲染器显式拒绝。
        reasoning_effort (Literal["low", "high", "max"]): 渲染的 Reasoning Effort。
        clear_thinking (bool): 当前 VL 训练链路只支持 False。
        debug (bool): OSS loader 调试开关。
        oss_time_log_thr (int): OSS 读取慢日志阈值（秒）。
        oss_loader_cfg (OSSLoaderConfig | None): range 读取 ``s3://`` 图片的后端配置。
        data_name (str | None): 数据集文件名，仅用于错误信息。
    """

    def __init__(
        self,
        tokenizer: Any,
        processor_path: str,
        *,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        fps: float | None = None,
        max_frames: int | None = None,
        system_message: str | None = None,
        add_generation_prompt: bool = False,
        enable_thinking: bool = True,
        reasoning_effort: Literal["low", "high", "max"] = "max",
        clear_thinking: bool = False,
        debug: bool = False,
        oss_time_log_thr: int = 10,
        oss_loader_cfg: OSSLoaderConfig | None = None,
        data_name: str | None = None,
    ) -> None:
        if processor_path not in _PROCESSOR_CACHE:
            _PROCESSOR_CACHE[processor_path] = AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)
        self.processor = copy.deepcopy(_PROCESSOR_CACHE[processor_path])
        self.image_processor = self.processor.image_processor
        self.video_processor = self.processor.video_processor

        if min_pixels is not None:
            self.image_processor.min_image_tokens = min_pixels
        if max_pixels is not None:
            self.image_processor.max_image_tokens = max_pixels
        if fps is not None:
            self.video_processor.fps = fps
        if max_frames is not None:
            self.video_processor.max_frames = max_frames

        assert self.image_processor.merge_size == self.video_processor.merge_size, (
            "image/video merge_size must match: GLM-5.3-Flash placeholders share image_token_id "
            "and num_img_tokens semantics assume one merge_unit for both."
        )
        self.merge_unit = self.image_processor.merge_size**2

        self.tokenizer = tokenizer
        self.processor_path = processor_path
        self.system_message = system_message
        self.add_generation_prompt = add_generation_prompt
        self.enable_thinking = enable_thinking
        self.reasoning_effort = reasoning_effort
        # 训练入口（本 codec 与 text 侧的 Glm53ChatMessages.tokenize）暂不开放 clear_thinking=True：
        # 需要该语义的数据应由用户侧拆成多条样本（每条只有结尾轮算 loss）。config → codec → render
        # 的接线和 hash 覆盖保留，开放时无需再动 hash，当前先以断言守住取值。
        assert clear_thinking is False, (
            "Glm53VLCodec only supports clear_thinking=False; prepare clear-thinking data by "
            "splitting turns into separate samples instead."
        )
        self.clear_thinking = clear_thinking
        self.data_name = data_name

        self.oss_loader = None
        if oss_loader_cfg is not None:
            self.oss_loader = Qwen3VLOSSLoader(
                backend=oss_loader_cfg.backend,
                debug=debug,
                oss_time_log_thr=oss_time_log_thr,
                **oss_loader_cfg.backend_kwargs,
            )

    def cache_hash_str(self, *, max_length: int | None, llm_pack_weight: float, visual_pack_weight: float) -> str:
        """返回影响 cache 路径 ``num_tokens`` 的参数串。

        适配层在构造期把它交给 ``BaseMLLMTokenizeFunction``；格式与抽取 Codec 之前逐字节一致，
        避免线上数据集缓存整体失效。

        Args:
            max_length (int | None): 样本长度上限。
            llm_pack_weight (float): 打包权重。
            visual_pack_weight (float): 视觉打包权重。

        Returns:
            str: 未包含 tokenizer 指纹的 cache hash 前缀。
        """
        return (
            f"{self.image_processor.min_image_tokens}_{self.image_processor.max_image_tokens}_"
            f"{self.video_processor.fps}_{self.video_processor.max_frames}_{self.merge_unit}_"
            f"processor_path:{self.processor_path}_llm_pack_weight:{llm_pack_weight}_"
            f"visual_pack_weight:{visual_pack_weight}_max_length:{max_length}_"
            f"system_message:{self.system_message}_add_generation_prompt:{self.add_generation_prompt}_"
            f"enable_thinking:{self.enable_thinking}_reasoning_effort:{self.reasoning_effort}_"
            f"clear_thinking:{self.clear_thinking}_literal_added_tokens_v2"
        )

    def resolve_cache_hash(
        self,
        *,
        max_length: int | None,
        llm_pack_weight: float,
        visual_pack_weight: float,
        tokenizer_hash: str | None = None,
        explicit_hash: str | None = None,
    ) -> str:
        """组合出与 SFT ``BaseMLLMTokenizeFunction.hash()`` 逐字节一致的最终 cache key。

        SFT 由基类在 ``cache_hash_str`` 前缀后追加打包权重后缀并计算 tokenizer 指纹；本方法把
        这段历史拼接与哈希算法收口到 codec，供不继承基类的 RL 适配层复用，避免手工复刻私有后缀。

        Args:
            max_length (int | None): 样本长度上限。
            llm_pack_weight (float): 打包权重。
            visual_pack_weight (float): 视觉打包权重。
            tokenizer_hash (str | None): 显式 tokenizer 指纹；None 时从 ``self.tokenizer`` 计算。
            explicit_hash (str | None): 用户显式 hash 覆盖；非 None 时直接返回并告警。

        Returns:
            str: 不含 RL 命名空间前缀的最终 cache key。
        """
        if explicit_hash is not None:
            logger.warning(EXPLICIT_HASH_WARNING)
            return explicit_hash
        cache_hash_str = self.cache_hash_str(
            max_length=max_length,
            llm_pack_weight=llm_pack_weight,
            visual_pack_weight=visual_pack_weight,
        )
        # BaseMLLMTokenizeFunction 在 codec 前缀后无分隔符地追加打包权重后缀，此处复刻同一历史拼接。
        full_hash_str = f"{cache_hash_str}llm_pack_weight:{llm_pack_weight}_visual_pack_weight:{visual_pack_weight}"
        tokenizer_fingerprint = tokenizer_hash if tokenizer_hash is not None else tokenizer_xxhash(self.tokenizer)[:16]
        return f"{tokenizer_fingerprint}_{xxhash.xxh64(full_hash_str.encode()).hexdigest()[:16]}"

    def with_system_message(self, messages: list[dict]) -> list[dict]:
        """返回补好 system 消息的对话副本（已有 system 或未配置时不复制）。

        Args:
            messages (list[dict]): 原始对话消息。

        Returns:
            list[dict]: 可安全渲染的消息列表。
        """
        if self.system_message is not None and (not messages or messages[0].get("role") != "system"):
            return [{"role": "system", "content": self.system_message}, *messages]
        return messages

    def collect_media(self, messages: list[dict]) -> Glm53VLMedia:
        """按渲染 marker 顺序收集媒体引用，不解码任何像素。

        Args:
            messages (list[dict]): 原始对话消息。

        Returns:
            Glm53VLMedia: 本样本的媒体引用。
        """
        image_paths, video_paths, extra = collect_image_video_paths_and_extra(
            glm53_media_messages(messages), allow_all_roles=True
        )
        return Glm53VLMedia(
            image_paths=image_paths,
            video_paths=video_paths,
            image_wh=extra["image_wh"],
            video_wh=extra["video_wh"],
            video_extra_info=extra["video_extra_info"],
        )

    def inspect(
        self,
        messages: list[dict],
        media: Glm53VLMedia,
        *,
        tools: list[dict] | None = None,
        max_length: int | None = None,
        data_id: Any = "",
    ) -> Glm53VLMediaMeta:
        """Cache 路径：只做几何预测与 token 计数，不读取像素。

        Args:
            messages (list[dict]): 原始对话消息。
            media (Glm53VLMedia): ``collect_media`` 的产物。
            tools (list[dict] | None): 工具定义。
            max_length (int | None): 长度上限；None 表示不截断（由适配层按整条 prompt 过滤）。
            data_id (Any): 样本 id，仅用于错误信息。

        Returns:
            Glm53VLMediaMeta: 截断后的 token 数与逐序列视觉 token 数。
        """
        marker, expansions, num_img_tokens = self._predict_media(media)
        # _render_and_tokenize 返回 (raw_text, input_ids, labels, raw_prompt_ids)；cache 只消费 input_ids。
        _, input_ids, _, _ = self._render_and_tokenize(messages, tools, marker, expansions, max_length, data_id)
        if not marker:
            self._check_no_literal_visual_tokens(input_ids)
            return Glm53VLMediaMeta(num_tokens=len(input_ids), num_img_tokens=[0])
        return self._cache_meta(input_ids, num_img_tokens, max_length, data_id)

    def render(
        self,
        messages: list[dict],
        media: Glm53VLMedia,
        media_root: str = "",
        *,
        tools: list[dict] | None = None,
        max_length: int | None = None,
        data_id: Any = "",
        include_raw_prompt_ids: bool = False,
    ) -> Glm53VLRenderedSample:
        """Runtime 路径：解码媒体并产出完整训练输入与 rollout 原始 prompt。

        Args:
            messages (list[dict]): 原始对话消息。
            media (Glm53VLMedia): ``collect_media`` 的产物。
            media_root (str): 相对媒体路径的前缀。
            tools (list[dict] | None): 工具定义。
            max_length (int | None): 长度上限；None 表示不截断（由适配层按整条 prompt 拒绝）。
            data_id (Any): 样本 id，仅用于错误信息。
            include_raw_prompt_ids (bool): 额外产出未展开文本的 token（rollout prompt），
                SFT 路径保持 False 以免重复分词。

        Returns:
            Glm53VLRenderedSample: 渲染文本、训练 token、模态标记与媒体张量。
        """
        # 截断只作用于训练 token：纯文本分支会复用截断后的 input_ids 而多模态分支重分词未截断的
        # raw_text，两者语义分裂，因此显式拒绝该组合而不是产出不一致的 rollout prompt。
        if include_raw_prompt_ids and max_length is not None:
            raise ValueError("include_raw_prompt_ids=True cannot be combined with max_length truncation")
        pixel_values = image_grid_thw = pixel_values_videos = video_grid_thw = None
        num_imgs = [0]
        if media.image_paths:
            pixel_values, image_grid_thw, num_img_tokens = self._encode_images(media, media_root)
            marker = _IMAGE_MARKER
            expansions = [
                self.processor.replace_image_token({"image_grid_thw": image_grid_thw}, i)
                for i in range(image_grid_thw.shape[0])
            ]
            num_imgs = [len(media.image_paths)]
        elif media.video_paths:
            pixel_values_videos, video_grid_thw, metadata_list, num_img_tokens = self._encode_videos(media, media_root)
            marker = _VIDEO_MARKER
            expansions = [
                self.processor.replace_video_token(
                    {"video_grid_thw": video_grid_thw, "video_metadata": metadata_list}, i
                )
                for i in range(video_grid_thw.shape[0])
            ]
        else:
            marker, expansions, num_img_tokens = "", [], [0]

        text, input_ids, labels, raw_prompt_ids = self._render_and_tokenize(
            messages, tools, marker, expansions, max_length, data_id, include_raw_prompt_ids
        )
        mm_token_type_ids = self.processor.create_mm_token_type_ids([input_ids])[0]
        if marker:
            placeholder_count = input_ids.count(self.processor.image_token_id)
            modality = "image" if marker == _IMAGE_MARKER else "video"
            assert placeholder_count == sum(num_img_tokens) // self.merge_unit, (
                f"GLM-5.3-Flash {modality} placeholder count {placeholder_count} != expected "
                f"{sum(num_img_tokens) // self.merge_unit}, data_name: {self.data_name}, "
                f"data_id: {data_id}. Discard this data."
            )
        else:
            self._check_no_literal_visual_tokens(input_ids)
        return Glm53VLRenderedSample(
            raw_prompt=text,
            input_ids=input_ids,
            labels=labels,
            raw_prompt_ids=raw_prompt_ids,
            mm_token_type_ids=mm_token_type_ids,
            num_img_tokens=num_img_tokens,
            num_imgs=num_imgs,
            media=media,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
        )

    # ---- shared render/tokenize, called by both cache and runtime paths ----

    def _render_text(
        self, messages: list[dict], tools: list[dict] | None, literal_spans: list[tuple[int, int]] | None = None
    ) -> tuple[str, list[bool]]:
        return render_glm53_chat(
            self.with_system_message(list(messages)),
            tools=tools,
            add_generation_prompt=self.add_generation_prompt,
            enable_thinking=self.enable_thinking,
            reasoning_effort=self.reasoning_effort,
            clear_thinking=self.clear_thinking,
            _literal_spans=literal_spans,
        )

    def _render_and_tokenize(
        self,
        messages: list[dict],
        tools: list[dict] | None,
        marker: str,
        expansions: list[str],
        max_length: int | None,
        data_id: Any,
        include_raw_prompt_ids: bool = False,
    ) -> tuple[str, list[int], list[int], list[int] | None]:
        # 共享入口同样守住该组合，供 inspect() 之外的未来调用方复用而不重现契约分裂。
        if include_raw_prompt_ids and max_length is not None:
            raise ValueError("include_raw_prompt_ids=True cannot be combined with max_length truncation")
        literal_spans: list[tuple[int, int]] = []
        # rollout 需要未展开的原始占位符文本；训练 token 使用展开后的文本。
        raw_text, loss_mask = self._render_text(messages, tools, literal_spans)
        # 关键：_expand_marker 会原地改写 literal_spans[:]（字符坐标整体右移），
        # 必须在展开之前快照未展开版本的 mask 与 spans，rollout prompt 才能保真。
        raw_loss_mask = list(loss_mask) if (include_raw_prompt_ids and marker) else None
        raw_literal_spans = list(literal_spans) if (include_raw_prompt_ids and marker) else None
        text = raw_text
        if marker:
            text, loss_mask = _expand_marker(
                text,
                loss_mask,
                marker,
                expansions,
                literal_spans,
                data_name=self.data_name,
                data_id=data_id,
            )
        input_ids, labels = _tokenize_with_loss_mask(self.tokenizer, text, loss_mask, literal_spans)
        if max_length is not None and len(input_ids) > max_length:
            logger.info(
                f"WARNING: input_ids length {len(input_ids)} exceeds model_max_length {max_length}. truncated!"
            )
            input_ids = input_ids[:max_length]
            labels = labels[:max_length]
        raw_prompt_ids: list[int] | None = None
        if include_raw_prompt_ids:
            if not marker:
                # 纯文本未展开任何媒体占位符，且 RL max_length=None 不截断，直接复用 input_ids。
                raw_prompt_ids = list(input_ids)
            else:
                assert raw_loss_mask is not None and raw_literal_spans is not None
                raw_prompt_ids, _ = _tokenize_with_loss_mask(
                    self.tokenizer, raw_text, raw_loss_mask, raw_literal_spans
                )
        return raw_text, input_ids, labels, raw_prompt_ids

    def _cache_meta(
        self, input_ids: list[int], num_img_tokens: list[int], max_length: int | None, data_id: Any
    ) -> Glm53VLMediaMeta:
        # Truncating text is harmless, but truncating *through* a visual span leaves fewer
        # placeholders than patches, which the runtime path then rejects and the dataset silently
        # replaces with a fake sample. Report such a sample as damaged (`num_tokens=0`) here, so
        # it is filtered out before packing instead of being packed at its truncated length and
        # training as a 33-token fake -- qwen3_vl's cache path makes the same check.
        placeholder_count = input_ids.count(self.processor.image_token_id)
        if placeholder_count != sum(num_img_tokens) // self.merge_unit:
            logger.warning(
                f"GLM-5.3-Flash sample exceeds max_length={max_length} inside its visual span "
                f"({placeholder_count} of {sum(num_img_tokens) // self.merge_unit} placeholders kept), "
                f"data_name: {self.data_name}, data_id: {data_id}. Discard this data."
            )
            return Glm53VLMediaMeta(num_tokens=0, num_img_tokens=[0])
        return Glm53VLMediaMeta(num_tokens=len(input_ids), num_img_tokens=num_img_tokens)

    def _check_no_literal_visual_tokens(self, input_ids: list[int]) -> None:
        # Literal spellings are now ordinary BPE. A pure-text sample must still never
        # carry an actual visual placeholder ID into a mixed pack.
        n_literal = input_ids.count(self.processor.image_token_id)
        if n_literal > 0:
            raise RuntimeError(
                f"GLM-5.3-Flash pure-text sample contains {n_literal} literal visual placeholder "
                f"token(s) (e.g. '<|image|>' in text), data_name: {self.data_name}."
            )

    # ---- image: geometry prediction (cache) ----

    def _predict_image_grid(self, width: int, height: int) -> tuple[int, int, int]:
        resized_h, resized_w = image_smart_resize(
            num_frames=self.image_processor.temporal_patch_size,
            height=height,
            width=width,
            factor=self.image_processor.patch_size * self.image_processor.merge_size,
            temporal_factor=self.image_processor.temporal_patch_size,
            min_pixels=self.image_processor.min_image_tokens,
            max_pixels=self.image_processor.max_image_tokens,
        )
        grid_h = resized_h // self.image_processor.patch_size
        grid_w = resized_w // self.image_processor.patch_size
        return 1, grid_h, grid_w

    # ---- video: geometry prediction (cache) ----

    def _predict_video_grid(
        self, num_frames: int, fps: float, height: int, width: int
    ) -> tuple[list[int], tuple[int, int, int]]:
        metadata = VideoMetadata(total_num_frames=num_frames, fps=fps, duration=num_frames / fps)
        sampled = self.video_processor.sample_frames(metadata, fps=self.video_processor.fps)
        resized_h, resized_w = video_smart_resize(
            num_frames=len(sampled),
            height=height,
            width=width,
            factor=self.video_processor.patch_size * self.video_processor.merge_size,
            temporal_factor=self.video_processor.temporal_patch_size,
            min_pixels=self.video_processor.min_image_tokens,
            max_pixels=self.video_processor.max_image_tokens,
        )
        grid_h = resized_h // self.video_processor.patch_size
        grid_w = resized_w // self.video_processor.patch_size
        padded_n = len(sampled) + (-len(sampled) % self.video_processor.temporal_patch_size)
        grid_t = padded_n // self.video_processor.temporal_patch_size
        return sampled.tolist(), (grid_t, grid_h, grid_w)

    def _predict_media(self, media: Glm53VLMedia) -> tuple[str, list[str], list[int]]:
        if media.image_paths:
            image_grids = [self._predict_image_grid(width, height) for width, height in media.image_wh]
            image_inputs = {"image_grid_thw": torch.tensor(image_grids)}
            expansions = [self.processor.replace_image_token(image_inputs, i) for i in range(len(image_grids))]
            return _IMAGE_MARKER, expansions, [grid_h * grid_w for _, grid_h, grid_w in image_grids]
        if media.video_paths:
            if len(media.video_extra_info) != len(media.video_paths):
                # 单条样本缺视频元数据属脏数据；RuntimeError 由适配层转成警告+丢弃（cache），
                # 不能用 assert——cache worker 进程里 AssertionError 逃逸会杀死 worker 并挂住主进程。
                raise RuntimeError(
                    "GLM-5.3-Flash video cache prediction requires origin_video_length/origin_fps "
                    f"metadata for every video, data_name: {self.data_name}."
                )
            video_grids: list[list[int]] = []
            metadata_list = []
            for video_file, (width, height), extra in zip(media.video_paths, media.video_wh, media.video_extra_info):
                num_frames, fps = _video_frame_source(video_file, extra)
                sampled, grid = self._predict_video_grid(num_frames, fps, height, width)
                metadata_list.append(VideoMetadata(total_num_frames=num_frames, fps=fps, frames_indices=sampled))
                video_grids.append(list(grid))
            video_inputs = {"video_grid_thw": torch.tensor(video_grids), "video_metadata": metadata_list}
            expansions = [self.processor.replace_video_token(video_inputs, i) for i in range(len(video_grids))]
            num_img_tokens: list[int] = []
            for grid_t, grid_h, grid_w in video_grids:
                num_img_tokens.extend([grid_h * grid_w] * grid_t)
            return _VIDEO_MARKER, expansions, num_img_tokens
        return "", [], [0]

    # ---- media decoding (runtime) ----

    def _encode_images(self, media: Glm53VLMedia, media_root: str) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        # Process each image before loading the next one so full-resolution PIL images
        # do not accumulate alongside the processed tensors. Preserve the media order
        # when concatenating the per-image processor outputs.
        pixel_values_list = []
        image_grid_list = []
        for image_file in media.image_paths:
            # 按 Data Format Types（V0.5 Agent）§7.1-7.2：嵌入图片使用
            # data:image/<subtype>;base64,<payload>（整体称为 data URI）。
            # base64 图片直接内存解码，绕过 media_root / OSS；裸 base64 仍走引用路径，
            # 仅严格以小写 data: 开头时进入此分支；该分支内格式错误不回退到引用路径。
            if is_data_uri(image_file):
                image = load_image_data_uri(image_file)
            else:
                image_path = get_image_path(image_file, media_root)
                if self.oss_loader is not None and "s3://" in image_path:
                    img_str = self.oss_loader.client.get(image_path)
                    image = pil_loader(img_str)
                else:
                    assert "s3://" not in image_path, "Please use oss_loader_cfg to load image from s3."
                    image = load_image(image_path)
            image = apply_exif_orientation(image)
            processed_i = self.image_processor(images=[image], return_tensors="pt")
            pixel_values_list.append(processed_i["pixel_values"])
            image_grid_list.append(processed_i["image_grid_thw"])
            del image, processed_i

        # A single-image sample already holds the processor's final tensor; reuse it
        # instead of paying a full torch.cat copy of every patch.
        if len(pixel_values_list) == 1:
            pixel_values = pixel_values_list[0]
            image_grid_thw = image_grid_list[0]
        else:
            pixel_values = torch.cat(pixel_values_list, dim=0)
            image_grid_thw = torch.cat(image_grid_list, dim=0)
        num_img_tokens = (image_grid_thw[:, 1] * image_grid_thw[:, 2]).tolist()
        return pixel_values, image_grid_thw, num_img_tokens

    def _encode_videos(
        self, media: Glm53VLMedia, media_root: str
    ) -> tuple[torch.Tensor, torch.Tensor, list[VideoMetadata], list[int]]:
        assert len(media.video_extra_info) == len(media.video_paths), (
            "GLM-5.3-Flash video runtime requires origin_video_length/origin_fps metadata for "
            f"every video, data_name: {self.data_name}."
        )
        pixel_values_list = []
        grid_list = []
        metadata_list = []
        for video_file, (width, height), extra in zip(media.video_paths, media.video_wh, media.video_extra_info):
            video_path = os.path.join(media_root, video_file)
            num_frames, fps = _video_frame_source(video_file, extra)
            sampled, _ = self._predict_video_grid(num_frames, fps, height, width)

            frames = _read_video_frames(video_path, sampled)
            frame_tensor = torch.stack(
                [torch.from_numpy(np.array(frame)).permute(2, 0, 1) for frame in frames]
            )  # [T, C, H, W]
            metadata = VideoMetadata(total_num_frames=num_frames, fps=fps, frames_indices=sampled)
            out = self.video_processor(
                videos=[frame_tensor], video_metadata=[metadata], do_sample_frames=False, return_tensors="pt"
            )
            pixel_values_list.append(out["pixel_values_videos"])
            grid_list.append(out["video_grid_thw"][0])
            metadata_list.append(metadata)

        # A single-video sample already holds the processor's final tensor; reuse it
        # instead of paying a full torch.cat copy of every patch.
        if len(pixel_values_list) == 1:
            pixel_values_videos = pixel_values_list[0]
        else:
            pixel_values_videos = torch.cat(pixel_values_list, dim=0)
        video_grid_thw = torch.stack(grid_list)

        num_img_tokens: list[int] = []
        for grid_t, grid_h, grid_w in video_grid_thw.tolist():
            num_img_tokens.extend([grid_h * grid_w] * grid_t)
        return pixel_values_videos, video_grid_thw, metadata_list, num_img_tokens
