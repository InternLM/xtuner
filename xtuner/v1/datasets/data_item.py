import torch
from typing_extensions import NotRequired, TypedDict


class CacheItem(TypedDict):
    num_tokens: int
    original_num_tokens: NotRequired[int]
    num_img_tokens: NotRequired[list[int]]
    proxy_attn_flops: NotRequired[float]


class DataItem(CacheItem):
    input_ids: list[int]
    labels: list[int]


class BaseMLLMDataItem(DataItem):
    num_imgs: list[int]


class InternS1DataItem(BaseMLLMDataItem, total=False):
    pixel_values: torch.Tensor


class QwenVL3DataItem(BaseMLLMDataItem, total=False):
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    position_ids: torch.Tensor


class OmniDataItem(BaseMLLMDataItem, total=False):
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    position_ids: torch.Tensor


class Glm53VLDataItem(BaseMLLMDataItem, total=False):
    pixel_values: torch.Tensor
    image_grid_thw: torch.Tensor
    pixel_values_videos: torch.Tensor
    video_grid_thw: torch.Tensor
    mm_token_type_ids: torch.Tensor  # 0=text, 1=image, 2=video


class DeepseekV41VLDataItem(BaseMLLMDataItem, total=False):
    pixel_values: torch.Tensor  # [patches, 3, patch_size, patch_size], bfloat16
    image_grid_thw: torch.Tensor  # [images, 3]: 1, then the patch rows and columns of each image
    # Native DeepSeek-V4.1 token types: the VL collator carries them in V41ImageMarkersExtra
    # (extras["v41_image_markers"]) and derives ModalityId mm_token_type_ids (0=text, 1=image).
    token_types: torch.Tensor  # TEXT (-1), or IMAGE_START..IMAGE_END (0..3)


class LongTextDataItem(DataItem):
    char_start: int
    char_end: int
    token_start_offset: int
