from typing import Any, Callable, Mapping, Protocol, Sequence, cast

import torch
from typing_extensions import NotRequired, TypedDict

from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    TEXT,
    V41ImageMarkersExtra,
    llm_grid,
    num_image_tokens,
)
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
    global_row_index: NotRequired[int]  # Set by the SFT trainer when building loss contexts.


class MediaPackAdapter(Protocol):
    """Model-specific adapter plugged into ``pack_vl_instances`` (ADR-0004).

    Implementations own placeholder counting, the no-loss placeholder (which must carry
    ``pixel_values=None`` so models run their FSDP-symmetric dummy visual forward) and media attach.

    Sequence-length invariants:
      - ``build_text_ctx_labels`` packs ``input_ids`` and slices ``[:, :-1]`` globally, so the last packed
        item contributes ``len(seq) - 1`` tokens (``effective_len``) to ``seq_ctx.input_ids`` while other
        items contribute ``len(seq)``. ``is_valid_item`` is called before packing on full items and again
        on post-shift candidates covering exactly these ``effective_len`` tokens.
      - Optional hook ``truncate_item(item: Mapping[str, Any], effective_len: int) -> dict[str, Any]``
        (not required by this Protocol; detected via ``getattr``): implement it when the item carries
        auxiliary per-token tensors beyond ``input_ids``/``labels`` (e.g. ``token_types``, ``mm_token_type_ids``)
        or when ``attach_media`` concatenates per-item sequence fields. It must return a dict with all
        per-token fields and ``num_tokens`` truncated to ``effective_len``. Without it, ``pack_vl_instances``
        slices only ``input_ids`` and ``labels`` to ``effective_len``.
      - ``attach_media`` receives the surviving post-shift candidates whose ``input_ids`` lengths sum to
        the unpadded length of ``seq_ctx.input_ids`` (``seq_ctx.input_ids.shape[-1] - seq_ctx.num_padding``).
        Pad auxiliary sequence fields (e.g. with 0 up to ``seq_ctx.input_ids.shape[-1]``) on attach.
    """

    def is_valid_item(self, item: dict[str, Any]) -> bool:
        """Return True iff the item's placeholder count matches its expected
        visual token count."""
        ...

    def no_loss_placeholder(self) -> dict[str, Any]:
        """Return a short no-loss item (all ``IGNORE_INDEX`` labels,
        ``pixel_values=None``)."""
        ...

    def attach_media(self, seq_ctx: SequenceContext, items: list[dict[str, Any]]) -> SequenceContext:
        """Concat kept items' media (cast to transport dtype on worker side)
        onto ``seq_ctx``."""
        ...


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
                    # 截断只改当前 pack 的浅拷贝，避免篡改调用方缓存 item 的 input_ids/labels/num_tokens；
                    # pixel_values 等媒体张量仍共享引用保持零拷贝。
                    data_item = instance[0].copy()
                    data_item["input_ids"] = data_item["input_ids"][:pack_max_length]
                    data_item["labels"] = data_item["labels"][:pack_max_length]
                    data_item["num_tokens"] = len(data_item["input_ids"])
                    instance = [data_item]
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


def pack_vl_instances(
    instances: list[list[dict[str, Any]]],
    *,
    adapter: MediaPackAdapter,
    pack_max_length: int,
    padding_token_idx: int = 0,
    pack_to_max_length: bool = True,
    pad_chunk_size: int = 256,
) -> list[ColateItem]:
    """Unified VL SFT collator skeleton with non-crashing dirty/truncation
    fallback (ADR-0004, F5).

    Invariants:
      1. Pre-pack single-pass validation drops and warns on dirty items; an all-dirty pack falls back
         to ``adapter.no_loss_placeholder()`` instead of raising to kill distributed training.
      2. Validates each item's exact post-shift token slice (including the final token dropped by global
         ``[:, :-1]`` and ``pack_max_length`` overflow truncation), slicing via optional ``truncate_item``
         when present, dropping dirty/split items and rebuilding or falling back to placeholder as needed.
      3. Never mutates caller item dicts (works on shallow copies).

    Args:
        instances (list[list[dict[str, Any]]]): Tokenized items grouped per pack.
        adapter (MediaPackAdapter): Model-specific validation, placeholder and media hook.
        pack_max_length (int): Maximum packed sequence length (before the ``[:, :-1]`` shift).
        padding_token_idx (int): Padding token id for ``input_ids``.
        pack_to_max_length (bool): Whether to pad every pack to ``pack_max_length``.
        pad_chunk_size (int): Padding chunk granularity for ``cu_seq_lens``.

    Returns:
        list[ColateItem]: One ``{"seq_ctx", "shifted_labels"}`` dict per pack.
    """
    ret: list[ColateItem] = []
    for instance in instances:
        kept: list[dict[str, Any]] = []
        for item in instance:
            # 打包前单趟校验：占位符数与视觉 token 数不符的脏样本告警丢弃，不让单条异常样本中断多卡训练
            if adapter.is_valid_item(item):
                kept.append(dict(item))
            else:
                logger.warning(
                    f"VL pack dropping dirty item (num_tokens={item.get('num_tokens')}); "
                    "placeholder count != expected visual tokens."
                )
        used_placeholder = False
        if not kept:
            logger.warning(
                "VL pack has no valid items after pre-pack validation; falling back to no-loss placeholder."
            )
            kept = [dict(adapter.no_loss_placeholder())]
            used_placeholder = True

        total_before = sum(int(item["num_tokens"]) for item in kept)
        did_truncate = total_before > pack_max_length
        work_items: list[dict[str, Any]] = [dict(item) for item in kept]
        truncate_fn: Callable[[Mapping[str, Any], int], dict[str, Any]] | None = getattr(
            adapter, "truncate_item", None
        )

        while True:
            seq_ctx, shifted_labels, packed = build_text_ctx_labels(
                work_items,  # type: ignore[arg-type]
                pack_max_length,
                padding_token_idx,
                pack_to_max_length,
                pad_chunk_size,
            )
            packed_items = cast(list[dict[str, Any]], list(packed))

            # build_text_ctx_labels 对拼接后的 input_ids 全局 [:, :-1]：非末样本全保留，末样本末尾 1 token 被丢弃。
            # 必须按 seq_ctx.input_ids 实际包含的 effective_len 切片复查（含视觉占位符恰落在被丢弃末尾的情形）。
            candidates: list[dict[str, Any]] = []
            survivor_sources: list[dict[str, Any]] = []
            for idx, item in enumerate(packed_items):
                seq = item["input_ids"]
                eff_len = len(seq) if idx < len(packed_items) - 1 else max(0, len(seq) - 1)
                if eff_len <= 0:
                    continue
                if truncate_fn is not None:
                    cand = truncate_fn(item, eff_len)
                else:
                    cand = dict(item)
                    cand["input_ids"] = seq[:eff_len]
                    if "labels" in item:
                        cand["labels"] = item["labels"][:eff_len]
                    cand["num_tokens"] = eff_len
                if adapter.is_valid_item(cand):
                    candidates.append(cand)
                    survivor_sources.append(item)

            # 不动点收敛：未丢任何样本（candidates 与 packed_items 一一对应），此时 candidates 的逐样本 token
            # 长度之和恰好等于 seq_ctx.input_ids 未补齐长度，seq_ctx 与 attach_media 输入严格对齐，直接退出。
            if candidates and len(survivor_sources) == len(packed_items):
                unpadded_len = (
                    seq_ctx.input_ids.shape[-1] - seq_ctx.num_padding if seq_ctx.input_ids is not None else 0
                )
                actual_cand_tokens = sum(len(c["input_ids"]) for c in candidates)
                assert actual_cand_tokens == unpadded_len, (
                    f"Post-shift candidate token sum {actual_cand_tokens} != seq_ctx valid length {unpadded_len}; "
                    "check adapter.truncate_item alignment with effective_len"
                )
                break

            # 占位项自身未通过复查时不允许再次回退占位，否则错误 adapter 会无限循环
            if used_placeholder and not survivor_sources:
                raise RuntimeError("MediaPackAdapter.no_loss_placeholder() failed post-shift is_valid_item check")

            # 有末样本因 [:, :-1] 丢 token 被判脏或样本被剔除：用未截断长度的幸存源重建（样本数严格递减，有限步收敛）
            logger.warning(
                f"VL pack validation dropped {len(packed_items) - len(survivor_sources)} broken item(s) "
                f"(did_truncate={did_truncate}, post-shift check); rebuilding pack without them."
            )
            work_items = survivor_sources or [dict(adapter.no_loss_placeholder())]
            used_placeholder = not survivor_sources

        seq_ctx = adapter.attach_media(seq_ctx, candidates)
        ret.append({"seq_ctx": seq_ctx, "shifted_labels": shifted_labels})
    return ret


def _normalize_packs(instances: Sequence[Any]) -> list[list[dict[str, Any]]]:
    return [[instance] if isinstance(instance, dict) else list(instance) for instance in instances]


def _reuse_single_or_cat(tensors: list[torch.Tensor]) -> torch.Tensor | None:
    # A single-media pack (the common case) already holds the final tensor; reuse it instead of
    # paying a full torch.cat copy of every patch. Multi-item packs still cat; empty stays None.
    if len(tensors) == 1:
        return tensors[0]
    return torch.cat(tensors, dim=0) if tensors else None


def _cat_media(items: list[dict[str, Any]], key: str, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    tensors = [i[key].to(dtype) if dtype is not None else i[key] for i in items if i.get(key) is not None]
    return _reuse_single_or_cat(tensors)


def _slice_item(item: Mapping[str, Any], effective_len: int, *tensor_keys: str) -> dict[str, Any]:
    out = dict(item)
    out["input_ids"] = item["input_ids"][:effective_len]
    if "labels" in item:
        out["labels"] = item["labels"][:effective_len]
    out["num_tokens"] = effective_len
    for key in tensor_keys:
        val = out.get(key)
        if val is not None:
            out[key] = val[..., :effective_len]
    return out


def _base_no_loss_placeholder(padding_token_idx: int, **extra: Any) -> dict[str, Any]:
    return {
        "input_ids": [padding_token_idx] * 2,
        "labels": [IGNORE_INDEX] * 2,
        "num_tokens": 2,
        "num_imgs": [0],
        "num_img_tokens": [0],
        "pixel_values": None,
        **extra,
    }


class InternS1VLPackAdapter:
    """``MediaPackAdapter`` for Intern-S1 / InternVL on top of
    ``pack_vl_instances``."""

    def __init__(
        self,
        padding_token_idx: int = 0,
        image_token_id: int | None = None,
        num_image_token: int | None = None,
    ) -> None:
        if num_image_token is not None and num_image_token <= 0:
            raise ValueError(f"num_image_token must be positive, got {num_image_token}")
        self.padding_token_idx = padding_token_idx
        self.image_token_id = image_token_id
        self.num_image_token = num_image_token

    def is_valid_item(self, item: dict[str, Any]) -> bool:
        pixel_values = item.get("pixel_values")
        has_declared = "num_img_tokens" in item and item["num_img_tokens"] is not None
        declared_tokens = sum(item["num_img_tokens"]) if has_declared else 0

        if pixel_values is None:
            if declared_tokens != 0:
                return False
            expected_count = 0
        else:
            if not isinstance(pixel_values, torch.Tensor) or pixel_values.ndim < 1 or pixel_values.shape[0] <= 0:
                return False
            if self.num_image_token is not None:
                expected_count = int(pixel_values.shape[0]) * self.num_image_token
                if has_declared and declared_tokens != expected_count:
                    return False
            else:
                if has_declared and declared_tokens <= 0:
                    return False
                expected_count = declared_tokens

        # 显式传入 image_token_id 时同步校验占位符计数；未传入时仅执行媒体结构一致性校验（D4 兼容）。
        if self.image_token_id is not None and item["input_ids"].count(self.image_token_id) != expected_count:
            return False
        return True

    def no_loss_placeholder(self) -> dict[str, Any]:
        return _base_no_loss_placeholder(self.padding_token_idx)

    def attach_media(self, seq_ctx: SequenceContext, items: list[dict[str, Any]]) -> SequenceContext:
        return seq_ctx.copy(
            pixel_values=cast(torch.FloatTensor | None, _cat_media(items, "pixel_values")),
            num_img_tokens=[i.get("num_img_tokens", [0]) for i in items],
        )


def intern_s1_vl_sft_collator(
    instances: Sequence[Sequence[InternS1DataItem] | InternS1DataItem],
    pack_max_length: int,
    padding_token_idx: int,
    pack_to_max_length: bool = True,
    pad_chunk_size: int = 256,
    *,
    image_token_id: int | None = None,
    num_image_token: int | None = None,
) -> list[ColateItem]:
    adapter = InternS1VLPackAdapter(
        padding_token_idx=padding_token_idx,
        image_token_id=image_token_id,
        num_image_token=num_image_token,
    )
    return pack_vl_instances(
        _normalize_packs(instances),
        adapter=adapter,
        pack_max_length=pack_max_length,
        padding_token_idx=padding_token_idx,
        pack_to_max_length=pack_to_max_length,
        pad_chunk_size=pad_chunk_size,
    )


class Qwen3VLPackAdapter:
    """``MediaPackAdapter`` for Qwen3-VL / Qwen3.5-VL on top of
    ``pack_vl_instances``."""

    def __init__(
        self,
        padding_token_idx: int = 0,
        image_token_id: int | None = None,
        video_token_id: int | None = None,
        merge_unit: int = 4,
    ) -> None:
        if merge_unit <= 0:
            raise ValueError(f"merge_unit must be positive, got {merge_unit}")
        self.padding_token_idx = padding_token_idx
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.merge_unit = merge_unit

    def is_valid_item(self, item: dict[str, Any]) -> bool:
        pixel_values = item.get("pixel_values")
        image_grid_thw = item.get("image_grid_thw")
        has_declared = "num_img_tokens" in item and item["num_img_tokens"] is not None
        declared_patches = sum(item["num_img_tokens"]) if has_declared else 0

        if (pixel_values is None) != (image_grid_thw is None):
            return False
        if pixel_values is None:
            if declared_patches != 0:
                return False
            expected_count = 0
        else:
            if (
                not isinstance(pixel_values, torch.Tensor)
                or not isinstance(image_grid_thw, torch.Tensor)
                or image_grid_thw.ndim != 2
                or image_grid_thw.shape[-1] != 3
                or image_grid_thw.shape[0] == 0
                or bool((image_grid_thw <= 0).any().item())
            ):
                return False
            raw_patches = int(image_grid_thw.prod(dim=1).sum().item())
            if pixel_values.shape[0] != raw_patches or raw_patches % self.merge_unit != 0:
                return False
            if has_declared and declared_patches != raw_patches:
                return False
            expected_count = raw_patches // self.merge_unit

        ids = item["input_ids"]
        # 显式传入 image/video_token_id 时执行前后置占位符计数双检；未传入时保持 D4 媒体结构校验。
        if self.image_token_id is not None or self.video_token_id is not None:
            placeholder_count = ids.count(self.image_token_id) if self.image_token_id is not None else 0
            if self.video_token_id is not None and self.video_token_id != self.image_token_id:
                placeholder_count += ids.count(self.video_token_id)
            if placeholder_count != expected_count:
                return False

        pos = item.get("position_ids")
        if pos is not None and tuple(pos.shape) != (3, 1, len(ids)):
            raise ValueError(f"Qwen3-VL position_ids shape {tuple(pos.shape)} != (3, 1, {len(ids)})")
        return True

    def truncate_item(self, item: Mapping[str, Any], effective_len: int) -> dict[str, Any]:
        return _slice_item(item, effective_len, "position_ids")

    def no_loss_placeholder(self) -> dict[str, Any]:
        return _base_no_loss_placeholder(self.padding_token_idx, image_grid_thw=None, position_ids=None)

    def attach_media(self, seq_ctx: SequenceContext, items: list[dict[str, Any]]) -> SequenceContext:
        assert seq_ctx.input_ids is not None, "input_ids should not be None"
        target_len = seq_ctx.input_ids.shape[-1]
        unpadded_len = target_len - seq_ctx.num_padding

        position_ids: torch.Tensor | None = None
        if any(item.get("position_ids") is not None for item in items):
            position_ids_list: list[torch.Tensor] = []
            for item in items:
                pos = item.get("position_ids")
                if pos is not None:
                    if tuple(pos.shape) != (3, 1, len(item["input_ids"])):
                        raise ValueError(
                            f"Qwen3-VL position_ids shape {tuple(pos.shape)} != (3, 1, {len(item['input_ids'])})"
                        )
                    position_ids_list.append(pos)
                else:
                    # 纯文本项混入含 3D mRoPE 的图文包时补齐 (3, 1, L)（修复原 expand(3, L, -1) 形状错误）。
                    position_ids_list.append(torch.arange(len(item["input_ids"])).view(1, 1, -1).expand(3, 1, -1))
            position_ids = torch.cat(position_ids_list, dim=-1)
            if position_ids.shape[-1] != unpadded_len:
                raise ValueError(
                    f"Qwen3-VL packed position_ids length {position_ids.shape[-1]} != "
                    f"unpadded input_ids length {unpadded_len}"
                )
            if seq_ctx.num_padding > 0:
                position_ids = pad_to_max_length(position_ids, 0, max_length=target_len, dim=-1)

        overrides: dict[str, Any] = {
            "pixel_values": cast(torch.FloatTensor | None, _cat_media(items, "pixel_values")),
            "image_grid_thw": _cat_media(items, "image_grid_thw"),
            "num_img_tokens": [i.get("num_img_tokens", [0]) for i in items],
        }
        if position_ids is not None:
            overrides["position_ids"] = cast(torch.LongTensor, position_ids)
        return seq_ctx.copy(**overrides)


def qwen3_vl_sft_collator(
    instances: Sequence[Sequence[QwenVL3DataItem] | QwenVL3DataItem],
    pack_max_length: int,
    padding_token_idx: int,
    pack_to_max_length: bool = True,
    pad_chunk_size: int = 256,
    *,
    image_token_id: int | None = None,
    video_token_id: int | None = None,
    merge_unit: int = 4,
) -> list[ColateItem]:
    adapter = Qwen3VLPackAdapter(
        padding_token_idx=padding_token_idx,
        image_token_id=image_token_id,
        video_token_id=video_token_id,
        merge_unit=merge_unit,
    )
    return pack_vl_instances(
        _normalize_packs(instances),
        adapter=adapter,
        pack_max_length=pack_max_length,
        padding_token_idx=padding_token_idx,
        pack_to_max_length=pack_to_max_length,
        pad_chunk_size=pad_chunk_size,
    )


def _glm53_item_types(item: Mapping[str, Any]) -> torch.Tensor:
    """Per-item ``mm_token_type_ids`` (0=text, 1=image, 2=video) as ``(1, L)``;
    missing means all text."""
    types = item.get("mm_token_type_ids")
    if types is None:
        return torch.zeros((1, len(item["input_ids"])), dtype=torch.long)
    if tuple(types.shape) != (1, len(item["input_ids"])):
        raise ValueError(f"GLM-5.3 per-token type shape {tuple(types.shape)} != (1, {len(item['input_ids'])})")
    return types


class Glm53VLPackAdapter:
    """``MediaPackAdapter`` for GLM-5.3-Flash on top of
    ``pack_vl_instances``."""

    def __init__(
        self,
        image_token_id: int,
        merge_unit: int,
        padding_token_idx: int = 0,
        media_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if merge_unit <= 0:
            raise ValueError(f"merge_unit must be positive, got {merge_unit}")
        self.image_token_id = image_token_id
        self.merge_unit = merge_unit
        self.padding_token_idx = padding_token_idx
        self.media_dtype = media_dtype

    def is_valid_item(self, item: dict[str, Any]) -> bool:
        ids = item["input_ids"]
        placeholder_count = ids.count(self.image_token_id)
        expected_count = sum(item.get("num_img_tokens", ())) // self.merge_unit
        # 先按占位符计数过滤脏行，再校验幸存项的 mm_token_type_ids 存在性与 (1, L) 形状。
        if placeholder_count != expected_count:
            return False
        item_types = item.get("mm_token_type_ids")
        if item_types is None and expected_count > 0:
            raise ValueError(
                f"GLM-5.3 visual item requires its per-token type field (expected {expected_count} tokens)"
            )
        if item_types is not None and tuple(item_types.shape) != (1, len(ids)):
            raise ValueError(f"GLM-5.3 per-token type shape {tuple(item_types.shape)} != (1, {len(ids)})")
        return True

    def truncate_item(self, item: Mapping[str, Any], effective_len: int) -> dict[str, Any]:
        return _slice_item(item, effective_len, "mm_token_type_ids")

    def no_loss_placeholder(self) -> dict[str, Any]:
        return _base_no_loss_placeholder(
            self.padding_token_idx, mm_token_type_ids=torch.zeros((1, 2), dtype=torch.long)
        )

    def attach_media(self, seq_ctx: SequenceContext, items: list[dict[str, Any]]) -> SequenceContext:
        assert seq_ctx.input_ids is not None, "input_ids should not be None"
        target_len = seq_ctx.input_ids.shape[-1]
        unpadded_len = target_len - seq_ctx.num_padding

        mm_token_type_ids = (
            torch.cat([_glm53_item_types(i) for i in items], dim=-1)
            if items
            else torch.zeros((1, 0), dtype=torch.long)
        )
        if mm_token_type_ids.shape[-1] != unpadded_len:
            raise ValueError(
                f"GLM-5.3 packed mm_token_type_ids length {mm_token_type_ids.shape[-1]} != "
                f"unpadded input_ids length {unpadded_len}"
            )
        if seq_ctx.num_padding > 0:
            mm_token_type_ids = pad_to_max_length(mm_token_type_ids, 0, max_length=target_len, dim=-1)

        # Worker 侧在 cat 与跨进程 IPC 前转为 media_dtype（默认 bf16），同 dtype 时 .to() 零拷贝复用。
        return seq_ctx.copy(
            pixel_values=cast(torch.FloatTensor | None, _cat_media(items, "pixel_values", self.media_dtype)),
            image_grid_thw=_cat_media(items, "image_grid_thw"),
            pixel_values_videos=cast(
                torch.FloatTensor | None, _cat_media(items, "pixel_values_videos", self.media_dtype)
            ),
            video_grid_thw=_cat_media(items, "video_grid_thw"),
            mm_token_type_ids=mm_token_type_ids,
            num_img_tokens=[i.get("num_img_tokens", [0]) for i in items],
        )


def glm53_vl_sft_collator(
    instances: Sequence[Sequence[Glm53VLDataItem] | Glm53VLDataItem],
    pack_max_length: int,
    padding_token_idx: int,
    image_token_id: int,
    merge_unit: int,
    pack_to_max_length: bool = True,
    pad_chunk_size: int = 256,
    media_dtype: torch.dtype = torch.bfloat16,
) -> list[ColateItem]:
    """Collate GLM-5.3 packs via ``pack_vl_instances`` into text contexts and
    concatenated media."""
    adapter = Glm53VLPackAdapter(
        image_token_id=image_token_id,
        merge_unit=merge_unit,
        padding_token_idx=padding_token_idx,
        media_dtype=media_dtype,
    )
    return pack_vl_instances(
        _normalize_packs(instances),
        adapter=adapter,
        pack_max_length=pack_max_length,
        padding_token_idx=padding_token_idx,
        pack_to_max_length=pack_to_max_length,
        pad_chunk_size=pad_chunk_size,
    )


def _deepseek_v41_span_tokens(data: Mapping[str, Any], downsample_ratio: int) -> int:
    """Tokens the images of one DeepSeek-V4.1 item take in the text."""
    if "image_grid_thw" not in data or data["image_grid_thw"] is None:
        return 0
    return sum(
        num_image_tokens(*llm_grid(rows, cols, downsample_ratio)) for _, rows, cols in data["image_grid_thw"].tolist()
    )


def _v41_item_markers(item: Mapping[str, Any]) -> torch.Tensor:
    """Per-item native ``token_types`` (-1..3) as a ``(1, L)`` tensor; missing
    types mean all text."""
    types = item.get("token_types")
    if types is None:
        return torch.full((1, len(item["input_ids"])), TEXT, dtype=torch.long)
    if tuple(types.shape) != (1, len(item["input_ids"])):
        raise ValueError(f"DeepSeek-V4.1 token_types shape {tuple(types.shape)} != (1, {len(item['input_ids'])})")
    return types


class DeepseekV41VLPackAdapter:
    """``MediaPackAdapter`` for DeepSeek-V4.1 on top of ``pack_vl_instances``.

    Per-item ``token_types`` carry the native -1..3 types of ``deepseek_v41_chat``. On ``seq_ctx`` this
    adapter keeps them in ``V41ImageMarkersExtra`` under ``extras["v41_image_markers"]`` and derives
    shared ``ModalityId`` ``mm_token_type_ids`` (0=text, 1=image).
    """

    def __init__(
        self,
        image_token_id: int,
        downsample_ratio: int,
        padding_token_idx: int = 0,
        media_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.image_token_id = image_token_id
        self.downsample_ratio = downsample_ratio
        self.padding_token_idx = padding_token_idx
        self.media_dtype = media_dtype

    def is_valid_item(self, item: dict[str, Any]) -> bool:
        ids = item["input_ids"]
        placeholders = ids.count(self.image_token_id)
        expected = _deepseek_v41_span_tokens(item, self.downsample_ratio)
        # 打包前（未经 truncate_item）一个占位符都数不到却有图像 span，说明 image_token_id 配错，必须当场报错；
        # post-shift 截断副本可能恰好把首图整体切到 pack_max_length-1 之外，此时交回 placeholders != expected 丢弃回退。
        if placeholders == 0 and expected > 0 and not item.get("_post_shift_truncated"):
            raise ValueError(
                f"The collator's image_token_id={self.image_token_id} matches no token of an item "
                f"with {expected} image tokens; check collator_kwargs"
            )
        # 先按占位符计数过滤脏行，再查幸存行的 token_types：缺 token_types 的脏行应被过滤而非报错。
        if placeholders != expected:
            logger.warning(
                f"DeepSeek-V4.1 image placeholder count {placeholders} != expected {expected}; "
                f"discard sample (num_tokens={item.get('num_tokens')}) from this pack instead "
                "of halting training."
            )
            return False
        item_types = item.get("token_types")
        if item_types is None and expected > 0:
            raise ValueError(
                f"DeepSeek-V4.1 visual item requires its per-token type field (expected {expected} tokens)"
            )
        if item_types is not None and tuple(item_types.shape) != (1, len(ids)):
            raise ValueError(f"DeepSeek-V4.1 per-token type shape {tuple(item_types.shape)} != (1, {len(ids)})")
        return True

    def truncate_item(self, item: Mapping[str, Any], effective_len: int) -> dict[str, Any]:
        # 辅助逐 token 字段同步截到 effective_len，image_grid_thw 保持原值以便复查切半图像段。
        out = _slice_item(item, effective_len, "token_types")
        out["_post_shift_truncated"] = True
        return out

    def no_loss_placeholder(self) -> dict[str, Any]:
        return _base_no_loss_placeholder(
            self.padding_token_idx, token_types=torch.full((1, 2), TEXT, dtype=torch.long)
        )

    def attach_media(self, seq_ctx: SequenceContext, items: list[dict[str, Any]]) -> SequenceContext:
        # pack_vl_instances 传入的 items 已截到 post-shift 的 effective_len，长度之和必须等于未补齐长度，再按 num_padding 补 TEXT(-1)。
        assert seq_ctx.input_ids is not None
        target_len = seq_ctx.input_ids.shape[-1]
        markers = (
            torch.cat([_v41_item_markers(i) for i in items], dim=-1)
            if items
            else torch.full((1, 0), TEXT, dtype=torch.long)
        )
        unpadded_len = target_len - seq_ctx.num_padding
        if markers.shape[-1] != unpadded_len:
            raise ValueError(
                f"DeepSeek-V4.1 packed markers length {markers.shape[-1]} != unpadded input_ids length {unpadded_len}"
            )
        if seq_ctx.num_padding > 0:
            markers = torch.nn.functional.pad(markers, (0, seq_ctx.num_padding), value=TEXT)

        mm_token_type_ids = torch.full_like(markers, int(ModalityId.TEXT))
        mm_token_type_ids[markers != TEXT] = int(ModalityId.IMAGE)

        return seq_ctx.copy(
            pixel_values=cast(torch.FloatTensor | None, _cat_media(items, "pixel_values", self.media_dtype)),
            image_grid_thw=_cat_media(items, "image_grid_thw"),
            num_img_tokens=[data.get("num_img_tokens", [0]) for data in items],
            mm_token_type_ids=mm_token_type_ids,
            extras={**seq_ctx.extras, "v41_image_markers": V41ImageMarkersExtra(markers=markers)},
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
    """Collate DeepSeek-V4.1 packs via ``pack_vl_instances`` and attach image
    patches and markers.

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
    adapter = DeepseekV41VLPackAdapter(
        image_token_id=image_token_id,
        downsample_ratio=downsample_ratio,
        padding_token_idx=padding_token_idx,
        media_dtype=media_dtype,
    )
    return pack_vl_instances(
        _normalize_packs(instances),
        adapter=adapter,
        pack_max_length=pack_max_length,
        padding_token_idx=padding_token_idx,
        pack_to_max_length=pack_to_max_length,
        pad_chunk_size=pad_chunk_size,
    )
