from typing import Any, Callable, Mapping, Sequence, TypeVar, cast

import torch
from typing_extensions import TypedDict

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import IMAGE_END, llm_grid, num_image_tokens
from xtuner.v1.data_proto.messages.deepseek_v41_chat import TEXT as DS_TEXT
from xtuner.v1.utils import IGNORE_INDEX, get_logger
from xtuner.v1.utils.pad import pad_to_max_length

from .data_item import (
    DataItem,
    DeepseekV41VLDataItem,
    Glm53VLDataItem,
    InternS1DataItem,
    QwenVL3DataItem,
)


logger = get_logger()


class ColateItem(TypedDict):
    seq_ctx: SequenceContext
    shifted_labels: torch.Tensor


def split_to_chunks(n: int, chunk_size: int) -> list[int]:
    full, remainder = divmod(n, chunk_size)
    result = [chunk_size] * full
    if remainder > 0:
        result.append(remainder)
    return result


def fake_collator(instances: list[DataItem], **kwargs):
    return instances


def build_text_ctx_labels(
    instance: Sequence[DataItem] | DataItem,
    pack_max_length: int,
    padding_token_idx: int,
    pack_to_max_length: bool,
    pad_chunk_size: int,
) -> tuple[SequenceContext, torch.Tensor, Sequence[DataItem]]:
    if isinstance(instance, dict):
        instance = [instance]

    instance = _fit_to_budget(instance, pack_max_length)
    return _shift_and_pad(instance, pack_max_length, padding_token_idx, pack_to_max_length, pad_chunk_size)


def _fit_to_budget(instance: Sequence[DataItem], pack_max_length: int) -> Sequence[DataItem]:
    if (total_num_tokens := sum(i["num_tokens"] for i in instance)) > pack_max_length:
        logger.warning(
            f"Found packed sample with {total_num_tokens} tokens, which is larger than the `pack_max_length`"
            f"{pack_max_length}, which is unexpected for packed dataset. dropping samples from the end."
        )

        for drop_from in range(len(instance) - 1, -1, -1):
            if total_num_tokens - instance[drop_from]["num_tokens"] <= pack_max_length:
                if drop_from != 0:
                    instance = instance[:drop_from]
                else:
                    data_item = instance[0].copy()
                    data_item["input_ids"] = data_item["input_ids"][:pack_max_length]
                    data_item["labels"] = data_item["labels"][:pack_max_length]
                    data_item["num_tokens"] = len(data_item["input_ids"])
                    instance = [data_item]
                break
            else:
                total_num_tokens -= instance[drop_from]["num_tokens"]

    return instance


def _shift_and_pad(
    instance: Sequence[DataItem],
    pack_max_length: int,
    padding_token_idx: int,
    pack_to_max_length: bool,
    pad_chunk_size: int,
) -> tuple[SequenceContext, torch.Tensor, Sequence[DataItem]]:
    input_ids = torch.cat([torch.tensor(i["input_ids"]).view(1, -1) for i in instance], dim=-1)
    labels = torch.cat([torch.tensor(i["labels"]).view(1, -1) for i in instance], dim=-1)
    input_ids = input_ids[:, :-1]
    shifted_labels = labels[:, 1:]
    num_tokens = [i["num_tokens"] for i in instance]
    if num_tokens[-1] == 1:
        num_tokens = num_tokens[:-1]  # remove the last sample if it is a single token
    else:
        num_tokens[-1] -= 1  # remove the last token if it is not a single token

    assert input_ids.shape == shifted_labels.shape, (
        f"input_ids shape {input_ids.shape} != shifted_labels shape {shifted_labels.shape}"
    )
    if pack_to_max_length:
        pad_len = pack_max_length - input_ids.shape[-1]
    else:
        pad_len = 0

    if pad_len > 0:
        input_ids = pad_to_max_length(input_ids, padding_token_idx, max_length=pack_max_length, dim=-1)
        shifted_labels = pad_to_max_length(shifted_labels, IGNORE_INDEX, max_length=pack_max_length, dim=-1)
        pad_chunk_tokens = split_to_chunks(pad_len, pad_chunk_size)
        num_tokens = [0] + num_tokens + pad_chunk_tokens

    elif pad_len < 0:
        raise ValueError(
            f"Internal Error! Packed sample length {input_ids.shape[-1]} is larger than"
            f"packed_max_lenghth {pack_max_length}. Please report the bug to xtuner"
        )
    else:
        num_tokens = [0] + num_tokens

    cu_seq_lens = torch.cumsum(torch.IntTensor(num_tokens), dim=0).int()

    seq_ctx = SequenceContext(
        input_ids=input_ids,  # type: ignore
        cu_seq_lens_q=cu_seq_lens,  # type: ignore
        cu_seq_lens_k=cu_seq_lens,  # type: ignore
        max_length_q=max(num_tokens),
        max_length_k=max(num_tokens),
        num_padding=pad_len,
    )
    return seq_ctx, shifted_labels, instance


def sft_llm_collator(
    instances: list[list[DataItem]],
    pack_max_length: int,
    padding_token_idx: int,
    pack_to_max_length: bool = True,
    pad_chunk_size: int = 256,
) -> list[ColateItem]:
    ret: list[ColateItem] = []
    for instance in instances:
        # If the token number of the packed sample is larger than the packed_max_length
        seq_ctx, shifted_labels, _ = build_text_ctx_labels(
            instance,
            pack_max_length,
            padding_token_idx,
            pack_to_max_length,
            pad_chunk_size,
        )
        ret.append(
            {
                "seq_ctx": seq_ctx,
                "shifted_labels": shifted_labels,
            }
        )

    return ret


def intern_s1_vl_sft_collator(
    instances: list[list[InternS1DataItem]],
    pack_max_length: int,
    padding_token_idx: int,
    pack_to_max_length: bool = True,
    pad_chunk_size: int = 256,
) -> list[ColateItem]:
    ret: list[ColateItem] = []
    for instance in instances:
        # If the token number of the packed sample is larger than the packed_max_length
        if (total_num_tokens := sum(i["num_tokens"] for i in instance)) > pack_max_length:
            logger.warning(
                f"Found packed sample with {total_num_tokens} tokens, which is larger than the `pack_max_length`"
                f"{pack_max_length}, which is unexpected for packed dataset. dropping samples from the end."
            )

            for drop_from in range(len(instance) - 1, -1, -1):
                if total_num_tokens - instance[drop_from]["num_tokens"] <= pack_max_length:
                    instance = instance[:drop_from]
                    break
                else:
                    total_num_tokens -= instance[drop_from]["num_tokens"]

        input_ids = torch.cat([torch.tensor(i["input_ids"]).view(1, -1) for i in instance], dim=-1)
        labels = torch.cat([torch.tensor(i["labels"]).view(1, -1) for i in instance], dim=-1)

        input_ids = input_ids[:, :-1]
        shifted_labels = labels[:, 1:]
        num_tokens = [i["num_tokens"] for i in instance]
        if num_tokens[-1] == 1:
            num_tokens = num_tokens[:-1]  # remove the last sample if it is a single token
        else:
            num_tokens[-1] -= 1  # remove the last token if it is not a single token

        assert input_ids.shape == shifted_labels.shape, (
            f"input_ids shape {input_ids.shape} != shifted_labels shape {shifted_labels.shape}"
        )

        if pack_to_max_length:
            pad_len = pack_max_length - input_ids.shape[-1]
        else:
            pad_len = 0

        if pad_len > 0:
            input_ids = pad_to_max_length(input_ids, padding_token_idx, max_length=pack_max_length, dim=-1)
            shifted_labels = pad_to_max_length(shifted_labels, IGNORE_INDEX, max_length=pack_max_length, dim=-1)
            pad_chunk_tokens = split_to_chunks(pad_len, pad_chunk_size)
            num_tokens = [0] + num_tokens + pad_chunk_tokens

        elif pad_len < 0:
            raise ValueError(
                f"Internal Error! Packed sample length {input_ids.shape[-1]} is larger than"
                f"packed_max_lenghth {pack_max_length}. Please report the bug to xtuner"
            )
        else:
            num_tokens = [0] + num_tokens

        cu_seq_lens = torch.cumsum(torch.IntTensor(num_tokens), dim=0).int()

        num_img_tokens: list[list] = []
        for data in instance:
            num_img_tokens.append(data.get("num_img_tokens", [0]))

        pixel_values: list | torch.Tensor | None
        pixel_values = [i["pixel_values"] for i in instance if "pixel_values" in i]
        if pixel_values:
            pixel_values = torch.cat(pixel_values, dim=0)
        else:
            pixel_values = None

        seq_ctx = SequenceContext(
            input_ids=input_ids,  # type: ignore
            cu_seq_lens_q=cu_seq_lens,  # type: ignore
            cu_seq_lens_k=cu_seq_lens,  # type: ignore
            max_length_q=max(num_tokens),
            max_length_k=max(num_tokens),
            num_padding=pad_len,
            pixel_values=pixel_values,  # type: ignore
            num_img_tokens=num_img_tokens,
        )
        ret.append(
            {
                "seq_ctx": seq_ctx,
                "shifted_labels": shifted_labels,
            }
        )

    return ret


def qwen3_vl_sft_collator(
    instances: list[list[QwenVL3DataItem]],
    pack_max_length: int,
    padding_token_idx: int,
    pack_to_max_length: bool = True,
    pad_chunk_size: int = 256,
) -> list[ColateItem]:
    ret: list[ColateItem] = []
    for instance in instances:
        # If the token number of the packed sample is larger than the packed_max_length
        seq_ctx, shifted_labels, instance = build_text_ctx_labels(  # type: ignore
            instance,
            pack_max_length,
            padding_token_idx,
            pack_to_max_length,
            pad_chunk_size,
        )

        all_position_ids_none = all(
            "position_ids" not in _instance or _instance["position_ids"] is None for _instance in instance
        )

        position_ids_list = []
        if not all_position_ids_none:
            for _instance in instance:
                if "position_ids" in _instance and _instance["position_ids"] is not None:
                    position_ids_ = _instance["position_ids"][..., :pack_max_length]
                    position_ids_list.append(position_ids_)
                else:
                    position_ids_ = (
                        torch.arange(len(_instance["input_ids"]))
                        .view(1, 1, -1)
                        .expand(3, len(_instance["input_ids"]), -1)
                    )
                    position_ids_list.append(position_ids_)

        assert len(position_ids_list) == len(instance) or len(position_ids_list) == 0, (
            f"position_ids_list length {len(position_ids_list)} != instance length {len(instance)} or "
            f"position_ids_list is not empty"
        )

        position_ids: torch.Tensor | None = None
        if len(position_ids_list) > 0:
            position_ids = torch.cat(position_ids_list, dim=-1)
            position_ids = position_ids[:, :, :-1]
            if pack_to_max_length and pack_max_length - position_ids.shape[-1] > 0:
                position_ids = pad_to_max_length(position_ids, 0, max_length=pack_max_length, dim=-1)

        num_img_tokens: list[list[int]] = []
        for data in instance:
            num_img_tokens.append(data.get("num_img_tokens", [0]))

        pixel_values: list | torch.Tensor | None
        pixel_values = [i["pixel_values"] for i in instance if "pixel_values" in i]
        if pixel_values:
            pixel_values = torch.cat(pixel_values, dim=0)
        else:
            pixel_values = None

        image_grid_thw: list | torch.Tensor | None
        image_grid_thw = [i["image_grid_thw"] for i in instance if "image_grid_thw" in i]
        if image_grid_thw:
            image_grid_thw = torch.cat(image_grid_thw, dim=0)
        else:
            image_grid_thw = None

        if position_ids is not None:
            seq_ctx.position_ids = position_ids  # type: ignore

        seq_ctx.pixel_values = pixel_values  # type: ignore
        seq_ctx.image_grid_thw = image_grid_thw
        seq_ctx.num_img_tokens = num_img_tokens

        if position_ids is not None:
            assert seq_ctx.input_ids is not None, "input_ids should not be None"
            assert position_ids.shape[-1] == seq_ctx.input_ids.shape[-1], (
                f"position_ids length {position_ids.shape[-1]} != input_ids length {seq_ctx.input_ids.shape[-1]}"
            )
        ret.append(
            {
                "seq_ctx": seq_ctx,
                "shifted_labels": shifted_labels,
            }
        )

    return ret


def _reuse_single_or_cat(tensors: list[torch.Tensor]) -> torch.Tensor | None:
    # A single-media pack (the common case) already holds the final tensor; reuse it instead of
    # paying a full torch.cat copy of every patch. Multi-item packs still cat; empty stays None.
    if len(tensors) == 1:
        return tensors[0]
    return torch.cat(tensors, dim=0) if tensors else None


D = TypeVar("D", bound=Mapping[str, Any])


def _mm_type_vl_sft_collator(
    instance: list[D] | D,
    *,
    pack_max_length: int,
    padding_token_idx: int,
    image_token_id: int,
    pack_to_max_length: bool,
    pad_chunk_size: int,
    expected_span_tokens: Callable[[D], int],
    get_types: Callable[[D], torch.Tensor | None],
    text_type_value: int,
    model: str,
    refuse_absent_placeholder: bool,
    drop_trailing_token_type: int | None = None,
) -> tuple[SequenceContext, torch.Tensor, list[D], torch.Tensor]:
    """Collate one pack of vision-language items and align its per-token type
    tensor.

    Shared packing spine of ``glm53_vl_sft_collator`` (``mm_token_type_ids``, padded with ``0``) and
    ``deepseek_v41_vl_sft_collator`` (``token_types``, padded with ``-1``): wrap a lone item as a pack of one
    (``pack_level="none"``), drop items whose placeholder count does not match their media, pack the rest, and return
    the aligned per-token type tensor for the caller to attach to its own ``SequenceContext`` field.
    If ``drop_trailing_token_type`` is set, discard trailing items whose final token carries that type after budget
    fitting so causal shift never drops a closing visual delimiter, and verify visual tokens on the shifted sequence.
    """
    items = cast(list[D], [instance] if isinstance(instance, dict) else instance)
    # 占位符计数与媒体特征不符的样本（纯文本含字面 <|image|>、cache/runtime 计数漂移等）
    # 会在模型 splice 时计数错位崩溃；打包前丢弃并告警，不让单条异常样本中断训练——
    # 线上 256 卡 Step 8 挂掉的直接原因就是此处原来的逐样本 assert。pack 末尾用 padding
    # 补齐，丢样本不改变序列长度，DP 各 rank 的 collective 序列保持同步。
    kept_instance: list[D] = []
    for data in items:
        placeholders = data["input_ids"].count(image_token_id)
        expected = expected_span_tokens(data)
        item_types = get_types(data)
        if item_types is None and expected > 0:
            raise ValueError(f"{model} visual item requires its per-token type field (expected {expected} tokens)")
        if placeholders == 0 and expected > 0 and refuse_absent_placeholder:
            raise ValueError(
                f"The collator's image_token_id={image_token_id} matches no token of an item "
                f"with {expected} image tokens; check collator_kwargs"
            )
        if placeholders != expected:
            logger.warning(
                f"{model} image placeholder count {placeholders} != expected {expected}; "
                f"discard sample (num_tokens={data.get('num_tokens')}) from this pack instead "
                "of halting training."
            )
            continue
        if item_types is not None and tuple(item_types.shape) != (1, len(data["input_ids"])):
            raise ValueError(
                f"{model} per-token type shape {tuple(item_types.shape)} != (1, {len(data['input_ids'])})"
            )
        kept_instance.append(data)
    # 裁剪或丢尾项后才能确定移位会删掉哪一个位置。
    packed = cast(list[D], list(_fit_to_budget(kept_instance, pack_max_length)))  # type: ignore[arg-type]
    if drop_trailing_token_type is not None:
        while packed and packed[-1]["num_tokens"]:
            tail = packed[-1]
            tail_types = get_types(tail)
            if tail_types is None or tail_types[0, tail["num_tokens"] - 1] != drop_trailing_token_type:
                break
            logger.warning(f"{model} trailing sample ends on IMAGE_END; discard before causal shift.")
            packed = packed[:-1]
    used_placeholder = not packed
    if used_placeholder:
        # 单样本 pack 是正常情况（长样本独占一个 pack、长度分组尾部等），整包被滤只说明
        # 这个 pack 恰好没有好样本，推不出系统性故障；此时 raise 会让单条脏样本中断训练
        # （E02 回归）。退回无 loss 占位项，照常走 _shift_and_pad：pack_to_max_length
        # 补 padding 保持序列长度，labels 全 IGNORE 对 loss 贡献为 0，与 runtime 通道
        # _discard_damaged_sample 的占位语义一致。系统性数据/代码问题由数据集级统计与
        # 配置校验暴露，不在此处报错。
        packed = [
            cast(
                D,
                {
                    "input_ids": [padding_token_idx] * 2,
                    "labels": [IGNORE_INDEX] * 2,
                    "num_tokens": 2,
                    "num_imgs": [0],
                    "num_img_tokens": [0],
                },
            )
        ]
    seq_ctx, shifted_labels, packed_raw = _shift_and_pad(
        packed,  # type: ignore[arg-type]
        pack_max_length,
        padding_token_idx,
        pack_to_max_length,
        pad_chunk_size,
    )
    # The pack-level truncation returns the items it kept, as this rank's own type again.
    packed = cast(list[D], packed_raw)

    # The token types go through the same drop of the last token and the same padding as
    # `input_ids`, and each item is cut to its own token length first: the single-oversized-item
    # truncation in `build_text_ctx_labels` knows nothing about them.
    types: list[torch.Tensor] = []
    for item in packed:
        item_types = None if used_placeholder else get_types(item)
        if item_types is None:
            # Only text-only items (and the no-loss placeholder) reach here without a type tensor.
            item_types = torch.full((1, len(item["input_ids"])), text_type_value, dtype=torch.long)
        types.append(item_types[:, : len(item["input_ids"])])
    type_tensor = torch.cat(types, dim=-1)
    type_tensor = type_tensor[:, :-1]
    if seq_ctx.num_padding > 0:
        type_tensor = pad_to_max_length(type_tensor, text_type_value, max_length=pack_max_length, dim=-1)

    assert seq_ctx.input_ids is not None, "input_ids should not be None"
    assert type_tensor.shape[-1] == seq_ctx.input_ids.shape[-1], (
        f"{model} type tensor length {type_tensor.shape[-1]} != input_ids length {seq_ctx.input_ids.shape[-1]}"
    )

    if drop_trailing_token_type is not None:
        # 必须核对模型实际收到的移位后序列，原样本仍可能包含已被裁掉的图像位置。
        expected = sum(expected_span_tokens(data) for data in packed)
        visual = seq_ctx.input_ids == image_token_id
        assert visual.sum().item() == expected and torch.equal(visual, type_tensor != text_type_value), (
            f"{model} image IDs or token types disagree with {expected} visual tokens after pack truncation"
        )
    else:
        # The items that were corrupt on arrival are gone, so a mismatch here means the pack-level
        # truncation of `_fit_to_budget` cut through an image span: a packing bug, which must
        # stay loud instead of silently training on half a span (design doc §8.4).
        for data in packed:
            placeholders = data["input_ids"].count(image_token_id)
            expected = expected_span_tokens(data)
            assert placeholders == expected, (
                f"{model} image placeholder count {placeholders} != expected {expected} after pack "
                "truncation; pack_max_length is too small to hold this sample's image span."
            )

    seq_ctx.num_img_tokens = [data.get("num_img_tokens", [0]) for data in packed]  # type: ignore
    return seq_ctx, shifted_labels, packed, type_tensor


def glm53_vl_sft_collator(
    instances: list[list[Glm53VLDataItem] | Glm53VLDataItem],
    pack_max_length: int,
    padding_token_idx: int,
    image_token_id: int,
    merge_unit: int,
    pack_to_max_length: bool = True,
    pad_chunk_size: int = 256,
    media_dtype: torch.dtype = torch.bfloat16,
) -> list[ColateItem]:
    """Collate GLM-5.3 packs into text contexts and concatenated media.

    Args:
        instances (list[list[Glm53VLDataItem]] | Glm53VLDataItem): Tokenized items, one inner
            list per pack; a lone item is a pack of one.
        pack_max_length (int): Maximum packed token length.
        padding_token_idx (int): Padding token id for ``input_ids``.
        image_token_id (int): Image placeholder token id, re-checked against the patch
            count after pack-level truncation.
        merge_unit (int): Vision tower spatial-merge unit (``spatial_merge_size ** 2``).
        pack_to_max_length (bool): Pad every pack up to ``pack_max_length``.
        pad_chunk_size (int): Size of the pieces the padding of a pack is cut into, when
            ``pack_to_max_length`` is on.
        media_dtype (torch.dtype): Transport dtype applied element-wise to image/video
            patches before the pack-level concat (worker side, pre-IPC). Keep it equal to
            the vision tower's parameter dtype (bf16 by default); a lower-precision value
            under an fp32 tower rounds the patches at pack time.

    Returns:
        list[ColateItem]: One ``{"seq_ctx", "shifted_labels"}`` dict per pack.
    """
    ret: list[ColateItem] = []
    for instance in instances:
        seq_ctx, shifted_labels, instance, mm_token_type_ids = _mm_type_vl_sft_collator(
            instance,
            pack_max_length=pack_max_length,
            padding_token_idx=padding_token_idx,
            image_token_id=image_token_id,
            pack_to_max_length=pack_to_max_length,
            pad_chunk_size=pad_chunk_size,
            expected_span_tokens=lambda data: sum(data.get("num_img_tokens", [])) // merge_unit,
            get_types=lambda data: data["mm_token_type_ids"],
            text_type_value=SequenceContext.TEXT_MODALITY_ID,
            model="GLM-5.3-Flash",
            refuse_absent_placeholder=False,
        )
        seq_ctx.mm_token_type_ids = mm_token_type_ids

        # Cast image/video patches to the transport dtype (default bf16) on the worker side,
        # before cat and the cross-process IPC: the vision tower's patch_embed casts patches to
        # its parameter dtype anyway, so fp32 media would only double the bytes crossing shm,
        # main-process residency, and H2D. No-op when the dtypes already match.
        pixel_values = _reuse_single_or_cat(
            [i["pixel_values"].to(media_dtype) for i in instance if "pixel_values" in i]
        )
        image_grid_thw = _reuse_single_or_cat([i["image_grid_thw"] for i in instance if "image_grid_thw" in i])
        pixel_values_videos = _reuse_single_or_cat(
            [i["pixel_values_videos"].to(media_dtype) for i in instance if "pixel_values_videos" in i]
        )
        video_grid_thw = _reuse_single_or_cat([i["video_grid_thw"] for i in instance if "video_grid_thw" in i])

        seq_ctx.pixel_values = pixel_values  # type: ignore
        seq_ctx.image_grid_thw = image_grid_thw
        seq_ctx.pixel_values_videos = pixel_values_videos  # type: ignore
        seq_ctx.video_grid_thw = video_grid_thw

        ret.append(
            {
                "seq_ctx": seq_ctx,
                "shifted_labels": shifted_labels,
            }
        )

    return ret


def _deepseek_v41_span_tokens(data: DeepseekV41VLDataItem, downsample_ratio: int) -> int:
    """Tokens the images of one DeepSeek-V4.1 item take in the text."""
    if "image_grid_thw" not in data:
        return 0
    return sum(
        num_image_tokens(*llm_grid(rows, cols, downsample_ratio)) for _, rows, cols in data["image_grid_thw"].tolist()
    )


def deepseek_v41_vl_sft_collator(
    instances: list[list[DeepseekV41VLDataItem] | DeepseekV41VLDataItem],
    pack_max_length: int,
    padding_token_idx: int,
    image_token_id: int,
    downsample_ratio: int,
    pack_to_max_length: bool = True,
    pad_chunk_size: int = 256,
    media_dtype: torch.dtype = torch.bfloat16,
) -> list[ColateItem]:
    """Collate DeepSeek-V4.1 packs into text contexts and concatenated image
    patches.

    Args:
        instances (list[list[DeepseekV41VLDataItem] | DeepseekV41VLDataItem]): Tokenized items, one
            inner list per pack; a lone item is a pack of one, as ``pack_level="none"`` hands out.
        pack_max_length (int): Maximum packed token length.
        padding_token_idx (int): Padding token id for ``input_ids``.
        image_token_id (int): Image token id, re-checked against the patch grids after pack-level
            truncation.
        downsample_ratio (int): Patch square edge the aligner merges into one token; it turns the
            patch grids into the lengths of the image spans.
        pack_to_max_length (bool): Pad every pack up to ``pack_max_length``.
        pad_chunk_size (int): Size of the pieces the padding of a pack is cut into, when
            ``pack_to_max_length`` is on.
        media_dtype (torch.dtype): Transport dtype of the image patches, applied before the pack-level
            concat (worker side, pre-IPC). Keep it equal to the vision tower's parameter dtype
            (bf16 by default).

    Returns:
        list[ColateItem]: One ``{"seq_ctx", "shifted_labels"}`` dict per pack.
    """
    ret: list[ColateItem] = []
    for instance in instances:
        seq_ctx, shifted_labels, instance, token_types = _mm_type_vl_sft_collator(
            instance,
            pack_max_length=pack_max_length,
            padding_token_idx=padding_token_idx,
            image_token_id=image_token_id,
            pack_to_max_length=pack_to_max_length,
            pad_chunk_size=pad_chunk_size,
            expected_span_tokens=lambda data: _deepseek_v41_span_tokens(data, downsample_ratio),
            get_types=lambda data: data.get("token_types"),
            text_type_value=DS_TEXT,
            model="DeepSeek-V4.1",
            refuse_absent_placeholder=True,
            drop_trailing_token_type=IMAGE_END,
        )
        seq_ctx.token_types = token_types

        pixel_values = _reuse_single_or_cat(
            [i["pixel_values"].to(media_dtype) for i in instance if "pixel_values" in i]
        )
        image_grid_thw = _reuse_single_or_cat([i["image_grid_thw"] for i in instance if "image_grid_thw" in i])

        seq_ctx.pixel_values = pixel_values  # type: ignore
        seq_ctx.image_grid_thw = image_grid_thw

        ret.append(
            {
                "seq_ctx": seq_ctx,
                "shifted_labels": shifted_labels,
            }
        )

    return ret
