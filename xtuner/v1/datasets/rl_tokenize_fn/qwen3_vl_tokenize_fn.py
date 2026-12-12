import copy
from typing import Any, cast

import torch
from PIL import UnidentifiedImageError

from xtuner.v1.data_proto.rl_data import RolloutState

from ...data_proto.rl_data import MultimodalInfo
from ..data_item import CacheItem
from ..mllm_tokenize_fn.base_mllm_tokenize_fn import get_image_path
from ..mllm_tokenize_fn.image_data_uri import is_data_uri
from ..mllm_tokenize_fn.qwen3_vl_tokenize_fn import Qwen3VLTokenizeFnConfig, Qwen3VLTokenizeFunction, QwenVL3DataItem
from .failed_image import failed_image_rollout


def _tensor_to_numpy(value):
    if value is None:
        return None
    return value.detach().cpu().numpy()


def remove_consecutive_img_context_tokens(tokens: list[int], img_context_id: int) -> list[int]:
    if not tokens:
        return tokens

    new_tokens = [tokens[0]]
    for i in range(1, len(tokens)):
        if tokens[i] == img_context_id and tokens[i - 1] == img_context_id:
            continue  # 跳过连续的 img_context_id
        else:
            new_tokens.append(tokens[i])
    return new_tokens


def replace_image_context_and_collect_media_data(
    prompt: str | list[dict[str, Any]], media_root: str, replace_image_ctx: bool
) -> tuple:
    """Collect image data from the prompt and extra_info.

    Args:
        prompt (str): The input prompt containing image placeholders.
        media_root (str): The root directory of the media files.
        replace_image_ctx (bool): Whether to replace the image context in the prompt.

    Returns:
        List[dict]: A list of image data dictionaries.
    """
    if not isinstance(prompt, list):
        return [], []

    image_paths = []
    video_paths = []
    for msg in prompt:
        if msg["role"] == "user":
            content = msg["content"]
            if isinstance(content, list):
                for c in content:
                    if c["type"] in ("image_url", "image"):
                        key = "image_url" if "image_url" in c else "image"
                        url = c[key]["url"]
                        image_paths.append(url if is_data_uri(url) else get_image_path(url, media_root))
                    elif c["type"] in ("video_url", "video"):
                        key = "video_url" if "video_url" in c else "video"
                        url = c[key]["url"]
                        video_paths.append(url if is_data_uri(url) else get_image_path(url, media_root))

    return image_paths, video_paths


class RLQwen3VLTokenizeFunction(Qwen3VLTokenizeFunction):
    supports_fake_data_fallback = False

    def __init__(self, *args, ignore_multimodal_info: bool = False, data_judger_mapping: dict | None = None, **kwargs):
        self.ignore_multimodal_info = ignore_multimodal_info
        self.data_judger_mapping = data_judger_mapping
        self.system_message: str | None = kwargs.get("system_message")
        super().__init__(*args, **kwargs)

    def __call__(self, item: dict, media_root: str = "", **kwargs) -> RolloutState | CacheItem:
        extra_info = copy.deepcopy(item.get("extra_info", {}))
        prompt = copy.deepcopy(item["prompt"])
        if isinstance(prompt, dict):
            assert "messages" in prompt, "When prompt is a dict, it must contain 'messages' key"
            assert "tools" in prompt, "When prompt is a dict, it must contain 'tools' key"
            messages = prompt["messages"]
            tools = prompt["tools"]
        else:
            messages = prompt
            tools = item.get("tools")
        if self.system_message:
            if messages and messages[0]["role"] == "system":
                messages = messages[1:]
            messages = [{"role": "system", "content": self.system_message}] + messages

        try:
            data = super().__call__({"messages": messages, "tools": tools}, media_root=media_root)
        except (FileNotFoundError, UnidentifiedImageError, ValueError) as error:
            if self.state != "runtime":
                raise
            return failed_image_rollout(
                error,
                item=item,
                messages=messages,
                image_paths=self._image_path,
                media_root=media_root,
                data_judger_mapping=self.data_judger_mapping,
            )

        num_tokens = data["num_tokens"]
        too_long = self.max_length is not None and num_tokens > self.max_length
        if self.state == "cache":
            # If return RolloutState, the cache speed will be slow because of serialization problem
            # 与 GLM53 RL 一致：超长样本只报长度等元信息，并以 num_tokens=0 标记供上层过滤。
            return CacheItem(
                num_tokens=0 if too_long else num_tokens,
                proxy_attn_flops=data.get("proxy_attn_flops", float(num_tokens)),
            )
        else:
            if too_long:
                # 已拿到整条 prompt 的 token 数：截断会切进图片跨度丢图丢题，且 rollout 侧仍用完整消息，
                # 与 GLM53 RL 同口径直接拒绝，暴露上层过滤遗漏。
                raise ValueError(f"Qwen3VL RL prompt length {num_tokens} exceeds max_length={self.max_length}")
            data = cast(QwenVL3DataItem, data)
            image_data, _ = replace_image_context_and_collect_media_data(messages, media_root, True)
            if image_data:
                extra_info["image_data"] = image_data
                # Qwen 训练实际从 size 读取像素预算，不能照搬 GLM 的视觉 token 单位。
                extra_info["image_processor_kwargs"] = {
                    "min_pixels": self.image_processor.size["shortest_edge"],
                    "max_pixels": self.image_processor.size["longest_edge"],
                }

            # 因为 sft tokenizer fn 可能并没有完全和 apply_chat_template 中的 jinja 模块对齐，特别是 system prompt
            # 为了确保一致，必须要通过 tokenizer_fn 得到 prompt_token_ids
            # raw_prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            # prompt_token_ids = self.tokenizer(raw_prompt, add_special_tokens=False)["input_ids"]
            prompt_token_ids = remove_consecutive_img_context_tokens(data["input_ids"], self.img_context_token_id)
            raw_prompt = self.tokenizer.decode(prompt_token_ids)  # Just for logging
            extra_info["raw_prompt"] = raw_prompt
            # 训练时的 prompt token ids，包含连续的 img_context_token_id
            extra_info["train_prompt_ids"] = data["input_ids"]

            mm_info = None
            if not self.ignore_multimodal_info:
                mm_info = MultimodalInfo()
                if "pixel_values" in data:
                    mm_info["pixel_values"] = _tensor_to_numpy(data["pixel_values"])  # for ray put into shared memory
                if "image_grid_thw" in data:
                    mm_info["image_grid_thw"] = _tensor_to_numpy(data["image_grid_thw"])
                if "num_img_tokens" in data:
                    mm_info["num_img_tokens"] = data["num_img_tokens"]

            data_source = item.get("data_source")
            assert data_source is not None, "data_source is required in item"
            extra_info["origin_data_source"] = data_source
            data_judger_mapping = getattr(self, "data_judger_mapping", None)
            if data_judger_mapping is not None:
                mapped_judger_name_and_weight = data_judger_mapping.get(data_source)
            else:
                mapped_judger_name_and_weight = {data_source: 1.0}

            return RolloutState(
                message=messages,
                tools=tools,
                num_tokens=data["num_tokens"],
                proxy_attn_flops=data.get("proxy_attn_flops", float(data["num_tokens"])),
                prompt_ids=prompt_token_ids,
                position_ids=_tensor_to_numpy(data["position_ids"]),
                data_source=mapped_judger_name_and_weight,
                reward_model=item.get("reward_model", {}),
                mm_info=mm_info,
                extra_fields=extra_info,
            )

    def _truncated_input_and_labels(
        self, input_ids: list[int], labels: list[int] | torch.Tensor | None = None
    ) -> tuple[list[int], list[int] | torch.Tensor | None]:
        # 纯文本 cache 路径（calc_num_tokens_pure_text_get_item）调用本方法，须与 _truncated_data_item
        # 一并原样返回，避免超长纯文本在 cache 阶段被静默截断而绕过过滤。
        return input_ids, labels

    def _truncated_data_item(
        self,
        input_ids: list[int],
        labels: list[int] | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[list[int], list[int] | None, torch.Tensor | None]:
        # 与 GLM53 RL 同目标：RL 不能只截训练 prompt 而 rollout 仍使用完整消息和媒体；
        # 覆盖父类截断为原样返回，超长由 __call__ 按整条 prompt 过滤或拒绝，保持两侧条件一致。
        return input_ids, labels, position_ids

    def hash(self) -> str:
        """Return an RL-specific cache key covering processor and template
        settings."""
        return (
            f"rl_qwen3_vl_v1_{self.chat_template_name}_{self.add_generation_prompt}_"
            f"{self.enable_thinking}_{super().hash()}"
        )


class RLQwen3VLTokenizeFnConfig(Qwen3VLTokenizeFnConfig):
    ignore_multimodal_info: bool = False  # eval is True
    data_judger_mapping: dict | None = None  # {origin_data_source: mapped_judger_name_and_weight}

    def build(
        self, tokenizer, tokenizer_hash: str | None = None, anno_name: str = "", **kwargs
    ) -> RLQwen3VLTokenizeFunction:
        return RLQwen3VLTokenizeFunction(
            tokenizer,
            self.processor_path,
            anno_name,
            chat_template=self.chat_template,
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
            oss_loader_cfg=self.oss_loader_cfg,
            video_min_total_pixels=self.video_min_total_pixels,
            video_max_total_pixels=self.video_max_total_pixels,
            video_min_frames=self.video_min_frames,
            video_max_frames=self.video_max_frames,
            rand_video_max_frames=self.rand_video_max_frames,
            fps=self.fps,
            enable_3d_rope=self.enable_3d_rope,
            add_vision_id=self.add_vision_id,
            max_length=self.max_length,
            system_message=self.system_message,
            llm_pack_weight=self.llm_pack_weight,
            visual_pack_weight=self.visual_pack_weight,
            tokenizer_hash=tokenizer_hash,
            hash=self.hash,
            debug=self.debug,
            oss_time_log_thr=self.oss_time_log_thr,
            trim_memory_interval=self.trim_memory_interval,
            ignore_multimodal_info=self.ignore_multimodal_info,
            add_generation_prompt=self.add_generation_prompt,
            enable_thinking=self.enable_thinking,
            data_judger_mapping=self.data_judger_mapping,
        )
