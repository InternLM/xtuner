from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from xtuner.v1.data_proto.messages.deepseek_v41_chat import TEXT as DS_TEXT
from xtuner.v1.data_proto.messages.deepseek_v41_chat import V41ImageMarkersExtra
from xtuner.v1.data_proto.sequence_context import SequenceContext

from .compact_teacher_targets import CompactTeacherTargets


@dataclass
class TrainSample:
    """CPU training tensors and the single compact Teacher slot of one rollout
    sample.

    ``sampler_topk`` holds the shifted ``[1, T - 1, k]`` int32 ids and float32
    logprobs, loaded only when the active loss requires them.
    """

    seq_ctx: SequenceContext
    shifted_labels: torch.Tensor
    rollout_logprobs: torch.Tensor | None
    teacher_index: int | None
    teacher_targets: CompactTeacherTargets | None = None
    tool_protocol: torch.Tensor | None = None
    sampler_topk: tuple[torch.Tensor, torch.Tensor] | None = None
    reward_score: float | None = None
    values: torch.Tensor | None = None
    returns: torch.Tensor | None = None
    advantages: torch.Tensor | None = None


def get_train_seq_ctx(
    input_ids: torch.LongTensor,
    position_ids: np.ndarray | None = None,
    multimodal_train_info: dict | None = None,
    *,
    prompt_length: int | None = None,
) -> SequenceContext:
    """Build a CPU ``SequenceContext`` for one training sample.

    Args:
        input_ids (torch.LongTensor): Model input tokens with shape ``(1, seq_len)``.
        position_ids (np.ndarray | None): Optional 2D or 3D position ids. A prompt-only
            3D segment is extended through the response from its global maximum.
        multimodal_train_info (dict | None): Optional image/video pixels, grids and modality IDs.
        prompt_length (int | None): Expanded prompt length before response tokens.

    Returns:
        SequenceContext: The CPU sequence context of the sample.
    """
    if prompt_length is not None and not 0 <= prompt_length <= input_ids.size(-1):
        raise ValueError(f"prompt_length {prompt_length} is outside training sequence length {input_ids.size(-1)}")
    seq_ctx = SequenceContext.from_input_ids((input_ids,), device="cpu")
    position_ids_t = _to_cpu_tensor(position_ids, dtype=torch.long)
    if position_ids_t is not None and len(position_ids_t.shape) == 3:
        # 回复文本从三轴全局最大值继续编号，与多模态位置计算保持一致。
        num_extend = input_ids.size(-1) - position_ids_t.size(-1)
        if num_extend > 0:
            max_value = position_ids_t.amax()
            response_position_ids = (
                torch.arange(1, num_extend + 1, device=position_ids_t.device, dtype=position_ids_t.dtype)
                .view(1, 1, -1)
                .expand(3, 1, -1)
                + max_value
            )
            position_ids_t = torch.cat([position_ids_t, response_position_ids], dim=-1)
        seq_ctx.position_ids = position_ids_t  # type: ignore[assignment]
        assert position_ids_t.size(-1) == input_ids.size(-1)

    if multimodal_train_info:
        seq_ctx.pixel_values = multimodal_train_info.get("pixel_values")
        seq_ctx.image_grid_thw = _to_cpu_tensor(multimodal_train_info.get("image_grid_thw"), dtype=torch.long)
        seq_ctx.pixel_values_videos = multimodal_train_info.get("pixel_values_videos")
        seq_ctx.video_grid_thw = _to_cpu_tensor(multimodal_train_info.get("video_grid_thw"), dtype=torch.long)
        mm_token_type_ids = _to_cpu_tensor(multimodal_train_info.get("mm_token_type_ids"), dtype=torch.long)
        if mm_token_type_ids is not None:
            expected_prompt_length = input_ids.size(-1) if prompt_length is None else prompt_length
            if mm_token_type_ids.shape == (1, expected_prompt_length):
                seq_ctx.mm_token_type_ids = torch.nn.functional.pad(
                    mm_token_type_ids, (0, input_ids.size(-1) - expected_prompt_length), value=0
                )
            elif mm_token_type_ids.shape == (1, input_ids.size(-1)):
                seq_ctx.mm_token_type_ids = mm_token_type_ids
            else:
                raise ValueError(
                    f"mm_token_type_ids shape {tuple(mm_token_type_ids.shape)} does not match "
                    f"training prompt shape (1, {expected_prompt_length}) or full sequence "
                    f"shape (1, {input_ids.size(-1)})"
                )
        raw_types = multimodal_train_info.get("token_types")
        if raw_types is not None:
            types = torch.as_tensor(raw_types, dtype=torch.long, device="cpu")
            length = input_ids.size(-1)
            expected_prompt_length = length if prompt_length is None else prompt_length
            # Full rows already mark tool-result images; prompt-only rows extend text (-1) over response inputs.
            if types.shape == (1, expected_prompt_length):
                types = torch.nn.functional.pad(types, (0, length - expected_prompt_length), value=DS_TEXT)
            elif types.shape != (1, length):
                raise ValueError(
                    f"token_types shape {tuple(types.shape)} does not match "
                    f"training prompt shape (1, {expected_prompt_length}) or full sequence shape (1, {length})"
                )
            seq_ctx.extras["v41_image_markers"] = V41ImageMarkersExtra(markers=types)
            if seq_ctx.mm_token_type_ids is None:
                seq_ctx.mm_token_type_ids = (types != DS_TEXT).to(torch.long)
        num_img_tokens = multimodal_train_info.get("num_img_tokens")
        if num_img_tokens is not None:
            seq_ctx.num_img_tokens = [num_img_tokens]
    return seq_ctx


def _to_cpu_tensor(value: np.ndarray | None, *, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    if value is None:
        return None
    assert isinstance(value, np.ndarray), f"Expected np.ndarray, got {type(value)}"
    return torch.as_tensor(value, dtype=dtype, device="cpu")
