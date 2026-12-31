# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 VL collator on Layer 1 ``pack_vl_instances`` and ``V41ImageMarkersExtra``.

TestDeepseekV41VlSftCollator
    test_a_pack_with_an_image_carries_patches_modality_ids_and_markers  图像 pack 的补丁、ModalityId 与原生 -1..3 markers
    test_the_items_of_a_pack_are_concatenated_in_order  多 item 按顺序拼接且补丁/markers/num_img_tokens 对齐
    test_a_pack_without_images_has_no_media  纯文本 pack 无媒体、mm_token_type_ids 为 0 且 markers 全 TEXT(-1)
    test_an_item_whose_placeholders_do_not_match_its_grids_is_dropped  占位符与网格不符的脏样本被丢弃、好样本保留
    test_a_wrong_image_token_id_is_loud  collator 的 image_token_id 配置错误时立即抛 ValueError
    test_a_pack_without_any_kept_item_carries_no_loss  整包脏样本回退到 pixel_values=None 的全 IGNORE 占位项
    test_the_patches_are_cast_to_the_transport_dtype  补丁按 media_dtype 转换
    test_post_shift_drop_of_span_end_drops_split_item_to_placeholder  [:, :-1] 丢掉 IMAGE_END 时切半样本被剔除并回退占位
    test_pack_overflow_cutting_an_image_span_drops_item_keeps_survivor  超长截断切半图像段时只丢该样本、保留完整幸存者
    test_first_image_past_pack_max_length_falls_back_to_placeholder  首图落在 pack_max_length-1 之后的超长样本截断后回退占位而非误抛 ValueError
    test_mismatched_per_item_marker_length_raises  条目 token_types 与 input_ids 长度/形状不符时抛 ValueError
    test_the_collator_is_reachable_by_name  通过 DataloaderConfig 按名字构建 collator
TestDeepseekV41VLPackAdapterHooks
    test_truncate_item_slices_all_token_aligned_fields  truncate_item 同步截断 input_ids/labels/token_types 且不改原 dict
    test_no_loss_placeholder_is_all_text_without_media  no_loss_placeholder 无媒体、全 IGNORE、TEXT(-1) 且自身合法
    test_attach_media_rejects_unpadded_length_mismatch  attach_media 拒绝拼接 markers 长度不等于未补齐 token 数
    test_attach_media_rejects_bad_token_types_shape  _v41_item_markers 拒绝 1D/错长 token_types 且不兜底 mm_token_type_ids
TestV41ImageMarkersExtraLifecycle
    test_protocol_slots_and_to  满足 ContextExtra 协议、is_visual=True、非 dataclass、__slots__、to 不原地改源
    test_cached_host_scalars_survive_lifecycle_without_item_sync  whole_image_count/has_non_text 在 to/split_sp/cat/fill_missing/broadcast 全程无同步保真
    test_cat_concatenates_and_validates_shapes  cat 沿 -1 拼接并对空列表/形状不符快速报错
    test_cat_validates_seq_ctx_lengths_and_rejects_0d  cat 校验 seq_ctxs 数量与 token 长度并拒绝 0D markers
    test_split_sp_pad_len_guard_and_raw_markers  split_sp 拒绝负 pad_len、以 TEXT(-1) 补齐并把完整补齐行存入 raw_markers
    test_sequence_context_split_and_to_keep_unsharded_markers  SequenceContext.split 后 unsharded_markers 为含 SP 补齐的整行且随 to 搬运
    test_sequence_context_cat_and_sp_split_keep_markers_aligned  SequenceContext.cat 与 split 后 markers 与 input_ids 对齐
    test_split_sp_pads_1d_markers_with_text  1D markers 在 pad_len>0 时以 TEXT(-1) 补齐后切分
    test_broadcast_batch_roundtrips_v41_image_markers  2 进程 Gloo broadcast_batch 零拷贝还原 markers 与 raw_markers 并去重
TestUnpackedAndTextOnlyItems
    test_a_lone_item_is_a_pack_of_one  pack_level="none" 的单个 item 与装成一包结果一致
    test_an_item_without_token_types_is_text  缺少 token_types 的纯文本样本按全 TEXT(-1) 处理且不读 mm_token_type_ids 兜底
    test_a_visual_item_without_token_types_is_rejected  带图样本缺少 token_types 时抛 ValueError
    test_corrupt_item_filtered_before_token_types_lookup  占位符计数不符的脏样本在查 token_types 前先被过滤（无论是否保留好样本）
    test_cat_with_text_only_ctx_fills_negative_one  SequenceContext.cat 混入纯文本/padding 段时补 TEXT(-1)，带图缺 extra 则报错
    test_mismatched_token_types_shape_is_rejected  token_types 为 1D (L,) 或形状错配时预截断拒收
    test_oversized_item_tail_text_truncation_preserves_image_types  超长样本仅裁尾部文本时图像 token_types 完整保留
    test_collating_the_same_oversized_item_twice  同一超长缓存 item 连续打包两次不篡改原 dict 且结果一致
"""

from __future__ import annotations

import dataclasses
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from xtuner.v1.data_proto import ContextExtra, ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    TEXT,
    V41ImageMarkersExtra,
    image_span,
)
from xtuner.v1.datasets.collator import (
    DeepseekV41VLPackAdapter,
    deepseek_v41_vl_sft_collator,
)
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.train import sp_batch_broadcast as transport
from xtuner.v1.utils import IGNORE_INDEX


IMAGE_TOKEN_ID = 129264
DOWNSAMPLE_RATIO = 3


def _item(grids=(), *, text=2, tail=1) -> dict:
    """``text`` tokens, one span per (patch rows, patch columns) in ``grids``, ``tail`` tokens."""
    input_ids = list(range(1000, 1000 + text))
    token_types = [TEXT] * text
    for n_vit_h, n_vit_w in grids:
        span_ids, span_types = image_span(-(-n_vit_h // 3), -(-n_vit_w // 3), IMAGE_TOKEN_ID)
        input_ids += span_ids + list(range(2000, 2000 + tail))
        token_types += span_types + [TEXT] * tail
    item = {
        "input_ids": input_ids,
        "labels": list(input_ids),
        "num_tokens": len(input_ids),
        "num_imgs": [len(grids)],
        "num_img_tokens": [rows * columns for rows, columns in grids] or [0],
        "token_types": torch.tensor([token_types], dtype=torch.long),
    }
    if grids:
        item["pixel_values"] = torch.rand(sum(rows * columns for rows, columns in grids), 3, 14, 14)
        item["image_grid_thw"] = torch.tensor([[1, rows, columns] for rows, columns in grids])
    return item


def _collate(instances, pack_max_length=32, **kwargs):
    return deepseek_v41_vl_sft_collator(instances, pack_max_length, 0, IMAGE_TOKEN_ID, DOWNSAMPLE_RATIO, **kwargs)[0]


def _markers(seq_ctx: SequenceContext) -> torch.Tensor:
    extra = seq_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
    assert extra is not None
    return extra.markers


class _FakeMesh:
    def __init__(self, size: int, rank: int) -> None:
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._rank

    def get_group(self):
        return self


def _contains_tensor(obj: Any, seen: dict[int, Any] | None = None) -> bool:
    if isinstance(obj, torch.Tensor):
        return True
    if seen is None:
        seen = {}
    if id(obj) in seen:
        return False
    seen[id(obj)] = obj
    if isinstance(obj, dict):
        return any(_contains_tensor(k, seen) or _contains_tensor(v, seen) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return any(_contains_tensor(v, seen) for v in obj)
    return False


def _broadcast_worker(rank: int, store_path: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    captured_control: list[Any] = []
    real_object_list = dist.broadcast_object_list
    real_broadcast = dist.broadcast
    broadcast_count = 0

    def spy_object_list(values: list[Any], *args: Any, **kwargs: Any) -> Any:
        out = real_object_list(values, *args, **kwargs)
        captured_control.append(values[0])
        return out

    def spy_broadcast(tensor: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
        nonlocal broadcast_count
        broadcast_count += 1
        return real_broadcast(tensor, *args, **kwargs)

    dist.broadcast_object_list = spy_object_list  # type: ignore[assignment]
    dist.broadcast = spy_broadcast  # type: ignore[assignment]
    try:
        expected = torch.tensor([[-1, -1, 0, 1, 1, 2, 3, -1]], dtype=torch.long)
        raw = torch.tensor([[-1, 0, 1, 2, 3, -1, -1, 0, 1, 2, 3]], dtype=torch.long)
        shard = raw[:, :5].contiguous()
        batch = None
        if rank == 0:
            ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, torch.arange(8).view(1, -1)),), device="cpu")
            ctx = ctx.with_extra("v41_image_markers", V41ImageMarkersExtra(expected.clone()))
            sharded_ctx = SequenceContext.from_input_ids(
                (cast(torch.LongTensor, torch.arange(5).view(1, -1)),), device="cpu"
            ).with_extra("v41_image_markers", V41ImageMarkersExtra(shard, raw_markers=raw))
            shared_ctx = SequenceContext.from_input_ids(
                (cast(torch.LongTensor, torch.arange(5).view(1, -1)),), device="cpu"
            ).with_extra("v41_image_markers", V41ImageMarkersExtra(shard.clone(), raw_markers=raw))
            batch = [{"seq_ctx": ctx}, {"seq_ctx": sharded_ctx}, {"seq_ctx": shared_ctx}]
        got, epoch, _ = transport.broadcast_batch(batch, dist.group.WORLD, epoch=3)
        assert epoch == 3

        # 未切分 extra：raw_markers 保持 None，unsharded_markers 回退到 markers，缓存标量精确还原
        extra = got[0]["seq_ctx"].get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert extra is not None and isinstance(extra, V41ImageMarkersExtra)
        torch.testing.assert_close(extra.markers, expected)
        assert extra.raw_markers is None and torch.equal(extra.unsharded_markers, expected)
        assert extra.whole_image_count == 2 and extra.has_non_text is True

        # 切分后 extra：markers 与 raw_markers 都经张量直传还原，共享 raw_markers 身份去重且控制报文零张量
        sharded_extra = got[1]["seq_ctx"].get_extra("v41_image_markers", V41ImageMarkersExtra)
        shared_extra = got[2]["seq_ctx"].get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert sharded_extra is not None and shared_extra is not None
        torch.testing.assert_close(sharded_extra.markers, shard)
        assert sharded_extra.raw_markers is not None
        torch.testing.assert_close(sharded_extra.raw_markers, raw)
        torch.testing.assert_close(sharded_extra.unsharded_markers, raw)
        assert sharded_extra.whole_image_count == 2 and sharded_extra.has_non_text is True
        assert shared_extra.whole_image_count == 2 and shared_extra.has_non_text is True
        assert sharded_extra.raw_markers is shared_extra.raw_markers
        assert captured_control and not _contains_tensor(captured_control[0])
        assert broadcast_count == len(captured_control[0][1])
        dist.barrier()
    finally:
        dist.broadcast_object_list = real_object_list  # type: ignore[assignment]
        dist.broadcast = real_broadcast  # type: ignore[assignment]
        dist.destroy_process_group()


class TestDeepseekV41VlSftCollator:
    """``deepseek_v41_vl_sft_collator`` 公开行为：媒体拼接、ModalityId 与原生 -1..3 markers 分离。"""

    def test_a_pack_with_an_image_carries_patches_modality_ids_and_markers(self):
        # 6x9 patch 网格 -> 2x3 token 网格 -> 10 token 图像段；mm_token_type_ids 用 ModalityId(0/1)，-1..3 在 extras
        item = _item([(6, 9)])
        result = _collate([[item]], pack_max_length=32)
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.input_ids is not None and seq_ctx.mm_token_type_ids is not None
        assert seq_ctx.input_ids.shape == seq_ctx.mm_token_type_ids.shape == (1, 32)
        assert result["shifted_labels"].shape == (1, 32)

        span_markers = [IMAGE_START] + [IMAGE] * 3 + [IMAGE_NEW_LINE] + [IMAGE] * 3 + [IMAGE_NEW_LINE] + [IMAGE_END]
        assert seq_ctx.mm_token_type_ids[0].tolist() == [0, 0] + [1] * 10 + [0] * 20
        assert set(seq_ctx.mm_token_type_ids.unique().tolist()) <= {int(ModalityId.TEXT), int(ModalityId.IMAGE)}
        markers = _markers(seq_ctx)
        assert isinstance(seq_ctx.extras["v41_image_markers"], V41ImageMarkersExtra)
        assert markers.shape == (1, 32)
        assert markers[0].tolist() == [TEXT, TEXT] + span_markers + [TEXT] * 20

        assert seq_ctx.input_ids[0, :6].tolist() == [
            1000,
            1001,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
        ]
        assert seq_ctx.num_padding == 32 - 12
        assert torch.equal(seq_ctx.pixel_values, item["pixel_values"].to(torch.bfloat16))
        assert seq_ctx.image_grid_thw.tolist() == [[1, 6, 9]]
        assert seq_ctx.num_img_tokens == [[54]]
        assert result["shifted_labels"][0, :6].tolist() == [
            1001,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
        ]
        assert (result["shifted_labels"][0, 12:] == IGNORE_INDEX).all()

    def test_the_items_of_a_pack_are_concatenated_in_order(self):
        # 三个 item 按序拼接：媒体张量、grid、num_img_tokens 和逐 token markers 一一对应，padding 填 TEXT(-1)
        first, second, text = _item([(6, 9)]), _item([(39, 39)], text=4), _item(text=5)
        result = _collate([[first, second, text]], pack_max_length=256)
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.image_grid_thw.tolist() == [[1, 6, 9], [1, 39, 39]]
        assert seq_ctx.pixel_values.shape == (54 + 39 * 39, 3, 14, 14)
        assert torch.equal(seq_ctx.pixel_values[:54], first["pixel_values"].to(torch.bfloat16))
        assert seq_ctx.num_img_tokens == [[54], [1521], [0]]
        span_types = torch.cat([item["token_types"] for item in (first, second, text)], dim=1)
        assert torch.equal(_markers(seq_ctx)[:, :206], span_types[:, :206])
        assert (_markers(seq_ctx)[:, 206:] == TEXT).all()
        assert (seq_ctx.mm_token_type_ids == (_markers(seq_ctx) != TEXT).long()).all()
        assert seq_ctx.mm_token_type_ids.shape == seq_ctx.input_ids.shape == (1, 256)

    def test_a_pack_without_images_has_no_media(self):
        # 纯文本 pack 不带补丁/grid，mm_token_type_ids 全 0 且 markers 全 TEXT(-1)
        result = _collate([[_item(text=5)]], pack_max_length=16)
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.pixel_values is None and seq_ctx.image_grid_thw is None
        assert (seq_ctx.mm_token_type_ids == int(ModalityId.TEXT)).all()
        assert (_markers(seq_ctx) == TEXT).all()
        assert seq_ctx.mm_token_type_ids.shape == seq_ctx.input_ids.shape

    def test_an_item_whose_placeholders_do_not_match_its_grids_is_dropped(self, monkeypatch):
        # 多塞一个图像占位符的脏样本在打包前被丢弃并告警，不影响同包合法样本
        logger = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.collator.logger", logger)
        bad = _item([(3, 3)])
        bad["input_ids"] = bad["input_ids"][:3] + [IMAGE_TOKEN_ID] + bad["input_ids"][3:]
        bad["labels"] = list(bad["input_ids"])
        bad["num_tokens"] = len(bad["input_ids"])
        bad["token_types"] = torch.cat(
            [bad["token_types"][:, :3], torch.full((1, 1), IMAGE), bad["token_types"][:, 3:]], dim=1
        )
        good = _item([(6, 9)])
        result = _collate([[bad, good]], pack_max_length=32)
        assert logger.warning.called
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.image_grid_thw.tolist() == [[1, 6, 9]]
        assert seq_ctx.num_img_tokens == [[54]]
        assert seq_ctx.input_ids.shape[-1] == 32

    def test_a_wrong_image_token_id_is_loud(self):
        # 条目带图像 span 却数不到配置的 image_token_id：配置错误直接抛 ValueError 而非静默丢图
        with pytest.raises(ValueError, match="collator_kwargs"):
            deepseek_v41_vl_sft_collator([[_item([(6, 9)])]], 32, 0, IMAGE_TOKEN_ID + 1, DOWNSAMPLE_RATIO)

    def test_a_pack_without_any_kept_item_carries_no_loss(self, monkeypatch):
        # 整包脏样本回退无 loss 占位：pixel_values=None、全 IGNORE、mm_token_type_ids 全 0 且 markers 全 TEXT(-1)
        logger = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.collator.logger", logger)
        bad = _item(text=5)
        bad["input_ids"][1] = IMAGE_TOKEN_ID
        result = _collate([[bad]], pack_max_length=16)
        assert logger.warning.called
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.input_ids.shape[-1] == 16
        assert (result["shifted_labels"] == IGNORE_INDEX).all()
        assert seq_ctx.pixel_values is None and seq_ctx.image_grid_thw is None
        assert seq_ctx.num_img_tokens == [[0]]
        assert (seq_ctx.mm_token_type_ids == int(ModalityId.TEXT)).all()
        assert (_markers(seq_ctx) == TEXT).all()

    def test_the_patches_are_cast_to_the_transport_dtype(self):
        # 补丁默认转 bf16 运输，可通过 media_dtype 指定 fp32
        item = _item([(3, 3)])
        item["pixel_values"] = item["pixel_values"].float()
        assert _collate([[item]])["seq_ctx"].pixel_values.dtype == torch.bfloat16
        kept = _collate([[item]], media_dtype=torch.float32)["seq_ctx"].pixel_values
        assert kept.dtype == torch.float32 and torch.equal(kept, item["pixel_values"])

    def test_post_shift_drop_of_span_end_drops_split_item_to_placeholder(self):
        # 图像段最后一个 token（IMAGE_END）恰好落在 pack_max_length-1 被全局 [:, :-1] 丢弃：切半样本被剔除并回退占位
        item = _item([(3, 3)], text=2, tail=0)
        result = deepseek_v41_vl_sft_collator(
            [[item]],
            pack_max_length=6,
            padding_token_idx=0,
            image_token_id=IMAGE_TOKEN_ID,
            downsample_ratio=DOWNSAMPLE_RATIO,
            pack_to_max_length=False,
        )[0]
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.pixel_values is None and seq_ctx.image_grid_thw is None
        assert (result["shifted_labels"] == IGNORE_INDEX).all()
        assert seq_ctx.mm_token_type_ids.shape == seq_ctx.input_ids.shape
        assert (_markers(seq_ctx) == TEXT).all()
        # 原 item 未被原地修改
        assert item["num_tokens"] == 6 and len(item["input_ids"]) == 6

    def test_pack_overflow_cutting_an_image_span_drops_item_keeps_survivor(self):
        # pack 超限时从尾部整样本丢弃：保留完整的前一个带图样本，其媒体与 markers 原样保留
        first, big = _item([(6, 9)], text=2, tail=2), _item([(39, 39)], text=10, tail=10)
        result = _collate([[first, big]], pack_max_length=16)
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.image_grid_thw.tolist() == [[1, 6, 9]]
        assert seq_ctx.pixel_values.shape == (54, 3, 14, 14)
        assert seq_ctx.num_img_tokens == [[54]]
        assert int((_markers(seq_ctx) == IMAGE_START).sum()) == 1
        assert int((_markers(seq_ctx) == IMAGE_END).sum()) == 1
        assert (seq_ctx.mm_token_type_ids == (_markers(seq_ctx) != TEXT).long()).all()

    @pytest.mark.parametrize("pack_to_max_length", [True, False])
    def test_first_image_past_pack_max_length_falls_back_to_placeholder(self, pack_to_max_length):
        # text=12 + (3,3) 图像配 pack_max_length=10：打包后有效 token 全是文本，判脏丢弃并回退全 IGNORE 占位项。
        item = _item([(3, 3)], text=12, tail=0)
        result = deepseek_v41_vl_sft_collator(
            [[item]],
            pack_max_length=10,
            padding_token_idx=0,
            image_token_id=IMAGE_TOKEN_ID,
            downsample_ratio=DOWNSAMPLE_RATIO,
            pack_to_max_length=pack_to_max_length,
        )[0]
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.pixel_values is None and seq_ctx.image_grid_thw is None
        assert (result["shifted_labels"] == IGNORE_INDEX).all()
        assert seq_ctx.input_ids is not None and seq_ctx.mm_token_type_ids is not None
        assert seq_ctx.input_ids.shape == seq_ctx.mm_token_type_ids.shape == _markers(seq_ctx).shape
        assert (seq_ctx.mm_token_type_ids == int(ModalityId.TEXT)).all() and (_markers(seq_ctx) == TEXT).all()
        assert "_post_shift_truncated" not in item and len(item["input_ids"]) == 16

    @pytest.mark.parametrize("bad_shape", [(1, 4), (1, 1, 6), (2, 6), (6,)])
    def test_mismatched_per_item_marker_length_raises(self, bad_shape):
        # len=6 的 item 携带错误形状 token_types（含 1D (6,)），后接正常带图 item：预截断抛 ValueError 而非静默 reshape。
        bad = _item(text=6)
        bad["token_types"] = torch.full(bad_shape, TEXT, dtype=torch.long)
        good = _item([(3, 3)], text=2, tail=2)
        with pytest.raises(ValueError, match="shape"):
            _collate([[bad, good]], pack_max_length=32)

    def test_the_collator_is_reachable_by_name(self):
        # DataloaderConfig 按名字构建 collator，额外参数经 collator_kwargs 绑定
        config = DataloaderConfig(
            collator="deepseek_v41_vl_sft_collator",
            collator_kwargs={"image_token_id": IMAGE_TOKEN_ID, "downsample_ratio": DOWNSAMPLE_RATIO},
        )
        collator = config.build_collator()
        result = collator([[_item([(6, 9)])]], pack_max_length=32, padding_token_idx=0)
        assert result[0]["seq_ctx"].pixel_values.shape == (54, 3, 14, 14)


class TestDeepseekV41VLPackAdapterHooks:
    """``DeepseekV41VLPackAdapter`` 直接公开方法行为。"""

    def test_truncate_item_slices_all_token_aligned_fields(self):
        # truncate_item 将 input_ids、labels、token_types 同步截到 effective_len，不改原 item 与网格
        adapter = DeepseekV41VLPackAdapter(IMAGE_TOKEN_ID, DOWNSAMPLE_RATIO)
        item = _item([(3, 3)])
        cut = adapter.truncate_item(item, 5)
        assert cut["input_ids"] == item["input_ids"][:5]
        assert cut["labels"] == item["labels"][:5]
        assert cut["num_tokens"] == 5
        assert cut["token_types"].shape == (1, 5)
        assert cut["image_grid_thw"] is item["image_grid_thw"]
        assert len(item["input_ids"]) == item["num_tokens"] and item["token_types"].shape[-1] == len(item["input_ids"])
        # 截断切掉了 IMAGE_END：is_valid_item 判脏返回 False
        assert adapter.is_valid_item(cut) is False

    def test_no_loss_placeholder_is_all_text_without_media(self):
        # no_loss_placeholder 不带像素、labels 全 IGNORE、token_types 全 TEXT(-1)、自身通过 is_valid_item 校验
        adapter = DeepseekV41VLPackAdapter(IMAGE_TOKEN_ID, DOWNSAMPLE_RATIO, padding_token_idx=7)
        ph = adapter.no_loss_placeholder()
        assert ph["pixel_values"] is None
        assert ph["input_ids"] == [7] * ph["num_tokens"]
        assert all(label == IGNORE_INDEX for label in ph["labels"])
        assert (ph["token_types"] == TEXT).all() and tuple(ph["token_types"].shape) == (1, 2)
        assert adapter.is_valid_item(ph) is True

    def test_attach_media_rejects_unpadded_length_mismatch(self):
        # seq_ctx target_len=10、num_padding=2（未补齐长度 8），候选 item 拼接 markers 长 7 或 9 都应抛 ValueError，不静默补/切。
        adapter = DeepseekV41VLPackAdapter(IMAGE_TOKEN_ID, DOWNSAMPLE_RATIO)
        ctx = SequenceContext.from_input_ids((torch.arange(10).view(1, -1),), device="cpu").copy(num_padding=2)
        for item_len in (7, 9):
            item = {
                "input_ids": [1000] * item_len,
                "token_types": torch.full((1, item_len), TEXT, dtype=torch.long),
            }
            with pytest.raises(ValueError, match="markers"):
                adapter.attach_media(ctx, [item])

    def test_attach_media_rejects_bad_token_types_shape(self):
        # attach_media 内 _v41_item_markers 严格要 (1, L)：1D 或 (2, L) 直接拒收；缺 token_types 时不读 mm_token_type_ids。
        adapter = DeepseekV41VLPackAdapter(IMAGE_TOKEN_ID, DOWNSAMPLE_RATIO)
        ctx = SequenceContext.from_input_ids((torch.arange(4).view(1, -1),), device="cpu")
        for shape in ((4,), (2, 4), (1, 3)):
            item = {"input_ids": [1000] * 4, "token_types": torch.full(shape, TEXT, dtype=torch.long)}
            with pytest.raises(ValueError, match="token_types shape"):
                adapter.attach_media(ctx, [item])

        text_item = {
            "input_ids": [1000] * 4,
            "labels": [1000] * 4,
            "mm_token_type_ids": torch.tensor([[0, 1, 2, 1]], dtype=torch.long),
        }
        attached = adapter.attach_media(ctx, [text_item])
        assert torch.equal(_markers(attached), torch.full((1, 4), TEXT, dtype=torch.long))


class TestV41ImageMarkersExtraLifecycle:
    """``V41ImageMarkersExtra`` 作为 ``ContextExtra`` 的生命周期与序列化行为。"""

    def test_protocol_slots_and_to(self):
        # 非 dataclass、纯 __slots__、is_visual=True 类属性（不进 __slots__）、满足 ContextExtra；to 返回新实例不改源对象
        extra = V41ImageMarkersExtra(torch.tensor([[-1, 0, 1]]))
        assert isinstance(extra, ContextExtra)
        assert V41ImageMarkersExtra.is_visual is True and "is_visual" not in V41ImageMarkersExtra.__slots__
        assert not dataclasses.is_dataclass(extra) and not dataclasses.is_dataclass(V41ImageMarkersExtra)
        assert not hasattr(extra, "__dict__")
        moved = extra.to("cpu")
        assert moved is not extra and torch.equal(moved.markers, extra.markers)
        payload = extra.to_broadcast_payload()
        restored = V41ImageMarkersExtra.from_broadcast_payload(payload)
        assert torch.equal(restored.markers, extra.markers)

    def test_cached_host_scalars_survive_lifecycle_without_item_sync(self, monkeypatch):
        # 构造期在 CPU 缓存 whole_image_count/has_non_text，经 to/split_sp/fill_missing/cat/broadcast 全程 0 次 .item() 同步且数值保真
        # 示例:
        #   img_extra=[-1,0,1,1,2,3,-1] -> whole_image_count=2, has_non_text=True
        #   delim_only=[-1,0,3]         -> whole_image_count=0, has_non_text=True
        #   text_only=[-1,-1,-1]        -> whole_image_count=0, has_non_text=False
        #   禁止 Tensor.item() 后执行 to("meta")/split_sp/fill_missing/cat/broadcast_payload 均无异常且标量保真
        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: group.get_local_rank())
        assert V41ImageMarkersExtra.__slots__ == ("markers", "raw_markers", "whole_image_count", "has_non_text")
        assert V41ImageMarkersExtra.is_visual is True and "is_visual" not in V41ImageMarkersExtra.__slots__

        img_extra = V41ImageMarkersExtra(
            torch.tensor([[TEXT, IMAGE_START, IMAGE, IMAGE, IMAGE_NEW_LINE, IMAGE_END, TEXT]], dtype=torch.long)
        )
        delim_only = V41ImageMarkersExtra(torch.tensor([[TEXT, IMAGE_START, IMAGE_END]], dtype=torch.long))
        text_only = V41ImageMarkersExtra(torch.tensor([[TEXT, TEXT, TEXT]], dtype=torch.long))

        assert img_extra.whole_image_count == 2 and img_extra.has_non_text is True
        assert delim_only.whole_image_count == 0 and delim_only.has_non_text is True
        assert text_only.whole_image_count == 0 and text_only.has_non_text is False
        assert not hasattr(img_extra, "__dict__") and not dataclasses.is_dataclass(img_extra)

        text_ctx = SequenceContext.from_input_ids((cast(torch.LongTensor, torch.arange(4).view(1, -1)),), device="cpu")
        with patch.object(torch.Tensor, "item", side_effect=AssertionError("unexpected .item() host sync")):
            moved_meta = img_extra.to("meta")
            assert moved_meta.markers.device.type == "meta"
            assert moved_meta.whole_image_count == 2 and moved_meta.has_non_text is True

            if torch.cuda.is_available():
                moved_cuda = img_extra.to("cuda")
                assert moved_cuda.markers.device.type == "cuda"
                assert moved_cuda.whole_image_count == 2 and moved_cuda.has_non_text is True

            sharded = img_extra.split_sp(_FakeMesh(size=2, rank=1), pad_len=1)  # type: ignore[arg-type]
            assert sharded.whole_image_count == 2 and sharded.has_non_text is True
            sharded_meta = sharded.to("meta")
            assert sharded_meta.whole_image_count == 2 and sharded_meta.has_non_text is True

            filled = V41ImageMarkersExtra.fill_missing(text_ctx, img_extra)
            assert filled.whole_image_count == 0 and filled.has_non_text is False

            merged_mixed = V41ImageMarkersExtra.cat([text_only, img_extra, delim_only], [])
            assert merged_mixed.whole_image_count == 2 and merged_mixed.has_non_text is True
            merged_delim = V41ImageMarkersExtra.cat([text_only, delim_only], [])
            assert merged_delim.whole_image_count == 0 and merged_delim.has_non_text is True
            merged_text = V41ImageMarkersExtra.cat([text_only, filled], [])
            assert merged_text.whole_image_count == 0 and merged_text.has_non_text is False

            payload = sharded_meta.to_broadcast_payload()
            restored = V41ImageMarkersExtra.from_broadcast_payload(payload)
            assert restored.whole_image_count == 2 and restored.has_non_text is True
            assert restored.markers.device.type == "meta" and restored.raw_markers is not None

            # 已 SP 切分的 extra（raw_markers 非空）禁止直接送入 cat，防止局部 markers 与全局计数脱节
            with pytest.raises(ValueError, match="unsharded extras"):
                V41ImageMarkersExtra.cat([sharded], [])

    def test_cat_concatenates_and_validates_shapes(self):
        # 1D 与 2D markers 均沿 dim=-1 拼接；空列表与非序列维不一致抛 ValueError
        a = V41ImageMarkersExtra(torch.tensor([-1, 0]))
        b = V41ImageMarkersExtra(torch.tensor([2, -1, -1]))
        assert V41ImageMarkersExtra.cat([a, b], []).markers.tolist() == [-1, 0, 2, -1, -1]
        a2 = V41ImageMarkersExtra(torch.tensor([[-1, 0]]))
        b2 = V41ImageMarkersExtra(torch.tensor([[2, -1, -1]]))
        assert V41ImageMarkersExtra.cat([a2, b2], []).markers.tolist() == [[-1, 0, 2, -1, -1]]
        with pytest.raises(ValueError):
            V41ImageMarkersExtra.cat([], [])
        with pytest.raises(ValueError):
            V41ImageMarkersExtra.cat([a2, V41ImageMarkersExtra(torch.zeros((2, 3), dtype=torch.long))], [])

    def test_cat_validates_seq_ctx_lengths_and_rejects_0d(self):
        # cat 在 seq_ctxs 非空时校验数量与每个 ctx 的 token 长度（含 inputs_embeds 分支），拒绝 0D markers，seq_ctxs=() 仍允许。
        ctx5 = SequenceContext.from_input_ids((torch.arange(5).view(1, -1),), device="cpu")
        good5 = V41ImageMarkersExtra(torch.tensor([[0, 1, 2, 3, 0]]))
        bad3 = V41ImageMarkersExtra(torch.tensor([[0, 1, 2]]))
        assert V41ImageMarkersExtra.cat([good5, bad3], ()).markers.shape == (1, 8)
        assert V41ImageMarkersExtra.cat([good5], [ctx5]).raw_markers is None

        with pytest.raises(ValueError):
            V41ImageMarkersExtra.cat([good5], [ctx5, ctx5])
        with pytest.raises(ValueError):
            V41ImageMarkersExtra.cat([bad3, good5], [ctx5, ctx5])
        ctx_bad = ctx5.with_extra("v41_image_markers", bad3)
        ctx_good = ctx5.with_extra("v41_image_markers", good5)
        with pytest.raises(ValueError):
            SequenceContext.cat([ctx_bad, ctx_good])

        # inputs_embeds-only 上下文按 inputs_embeds.shape[-2] 校验 token 长度
        cu = torch.tensor([0, 6], dtype=torch.int32)
        ctx_embeds = SequenceContext(
            input_ids=None,
            inputs_embeds=torch.zeros(1, 6, 4),
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=6,
            max_length_k=6,
        )
        with pytest.raises(ValueError):
            V41ImageMarkersExtra.cat([good5], [ctx_embeds])
        assert V41ImageMarkersExtra.cat(
            [V41ImageMarkersExtra(torch.zeros(6, dtype=torch.long))], [ctx_embeds]
        ).markers.shape == (6,)

        with pytest.raises(ValueError):
            V41ImageMarkersExtra.cat([V41ImageMarkersExtra(torch.tensor(1))], ())

    def test_split_sp_pad_len_guard_and_raw_markers(self, monkeypatch):
        # split_sp 拒绝负 pad_len；pad_len=0 不补齐；pad_len=1 以 TEXT(-1) 补齐后切分，raw_markers 存完整补齐行且不污染源对象。
        raw = torch.tensor([[-1, 0, 1, 2, 3, 0, 1, 2, 3, -1, 0, 1, 2]])
        extra = V41ImageMarkersExtra(raw)
        assert extra.raw_markers is None and extra.unsharded_markers is extra.markers
        with pytest.raises(ValueError):
            extra.split_sp(_FakeMesh(size=2, rank=0), pad_len=-1)  # type: ignore[arg-type]

        no_pad = extra.split_sp(_FakeMesh(size=1, rank=0), pad_len=0)  # type: ignore[arg-type]
        assert torch.equal(no_pad.markers, raw) and torch.equal(no_pad.raw_markers, raw)

        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: 1)
        shard = extra.split_sp(_FakeMesh(size=2, rank=1), pad_len=1)  # type: ignore[arg-type]
        padded = torch.nn.functional.pad(raw, (0, 1), value=TEXT)
        assert torch.equal(shard.markers, torch.tensor([[2, 3, -1, 0, 1, 2, -1]]))
        assert shard.raw_markers is not None and torch.equal(shard.raw_markers, padded)
        assert shard.raw_markers.shape[-1] == shard.markers.shape[-1] * 2 == 14
        assert torch.equal(shard.unsharded_markers, padded)
        assert extra.raw_markers is None and extra.markers.shape[-1] == 13

    @pytest.mark.parametrize("rank", [0, 1])
    def test_sequence_context_split_and_to_keep_unsharded_markers(self, monkeypatch, rank):
        # 经 SequenceContext.split 切分后，extra.raw_markers/unsharded_markers 与 raw_input_ids 同为含 SP 补齐的整行，to 同步搬运两者。
        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: rank)
        markers = torch.tensor([[TEXT, TEXT, IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END, TEXT]])
        ctx = SequenceContext.from_input_ids((torch.arange(7).view(1, -1),), device="cpu").with_extra(
            "v41_image_markers", V41ImageMarkersExtra(markers)
        )
        shard_ctx = ctx.split(_FakeMesh(size=2, rank=rank))  # type: ignore[arg-type]
        shard_extra = shard_ctx.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert shard_extra is not None and shard_extra.raw_markers is not None
        padded = torch.nn.functional.pad(markers, (0, 1), value=TEXT)
        assert torch.equal(shard_extra.raw_markers, padded)
        assert torch.equal(shard_extra.unsharded_markers, padded)
        assert torch.equal(shard_ctx.raw_input_ids, torch.nn.functional.pad(torch.arange(7).view(1, -1), (0, 1)))
        assert shard_extra.raw_markers.shape == shard_ctx.raw_input_ids.shape
        assert shard_extra.markers.shape == shard_ctx.input_ids.shape == (1, 4)
        assert torch.equal(shard_extra.markers, padded[:, rank * 4 : (rank + 1) * 4])

        moved_meta = shard_extra.to("meta")
        assert moved_meta.markers.device.type == "meta"
        assert moved_meta.raw_markers is not None and moved_meta.raw_markers.device.type == "meta"
        moved_cpu = shard_ctx.to("cpu").get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert moved_cpu is not None and torch.equal(moved_cpu.unsharded_markers, padded)

    @pytest.mark.parametrize("rank", [0, 1])
    def test_sequence_context_cat_and_sp_split_keep_markers_aligned(self, monkeypatch, rank):
        # 两个 pack 先 cat（其中一包含纯文本），再 split 到 2 卡：markers 尾部补 TEXT(-1)，与本 rank input_ids/mm_token_type_ids 对齐
        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: rank)
        pack1 = _collate([[_item([(3, 3)])]], pack_max_length=8)["seq_ctx"]
        pack2 = _collate([[_item(text=6)]], pack_max_length=6, pack_to_max_length=False)["seq_ctx"]
        packed = SequenceContext.cat([pack1, pack2])
        expected_markers = torch.tensor(
            [[TEXT, TEXT, IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END, TEXT, TEXT] + [TEXT] * 5]
        )
        assert packed.input_ids.shape[-1] == 13
        assert torch.equal(_markers(packed), expected_markers)
        assert torch.equal(packed.mm_token_type_ids, (expected_markers != TEXT).long())

        shard = packed.split(_FakeMesh(size=2, rank=rank))  # type: ignore[arg-type]
        padded_markers = torch.nn.functional.pad(expected_markers, (0, 1), value=TEXT)
        assert shard.input_ids.shape == shard.mm_token_type_ids.shape == _markers(shard).shape
        assert shard.input_ids.shape == (1, 7)
        assert torch.equal(_markers(shard), padded_markers[:, rank * 7 : (rank + 1) * 7])
        shard_extra = shard.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert shard_extra is not None and torch.equal(shard_extra.raw_markers, padded_markers)
        assert torch.equal(shard.mm_token_type_ids, (_markers(shard) != TEXT).long())
        assert packed.input_ids.shape[-1] == 13

    def test_split_sp_pads_1d_markers_with_text(self, monkeypatch):
        # 1D markers 在 pad_len>0 时以 TEXT(-1) 补齐后按 SP rank 切分，raw_markers 保存补齐后整行
        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: 1)
        extra = V41ImageMarkersExtra(torch.tensor([TEXT, IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END]))
        shard = extra.split_sp(_FakeMesh(size=2, rank=1), pad_len=1)  # type: ignore[arg-type]
        assert shard.markers.tolist() == [IMAGE_NEW_LINE, IMAGE_END, TEXT]
        assert shard.raw_markers is not None and shard.raw_markers.tolist() == [
            TEXT,
            IMAGE_START,
            IMAGE,
            IMAGE_NEW_LINE,
            IMAGE_END,
            TEXT,
        ]

    def test_broadcast_batch_roundtrips_v41_image_markers(self, tmp_path: Path):
        # 经真实 2 进程 Gloo broadcast_batch 验证 V41ImageMarkersExtra 的 markers/raw_markers 张量直传、去重并完整还原
        mp.spawn(_broadcast_worker, args=(str(tmp_path / "store"),), nprocs=2, join=True)


class TestUnpackedAndTextOnlyItems:
    """非 pack 输入、纯文本输入与超长缓存复用的边界行为。"""

    def test_a_lone_item_is_a_pack_of_one(self):
        # pack_level="none" 时一批直接是单个样本 dict，结果与装成一包一致
        item = _item([(6, 9)])
        lone = _collate([item], pack_max_length=32)
        packed = _collate([[item]], pack_max_length=32)
        assert torch.equal(lone["seq_ctx"].input_ids, packed["seq_ctx"].input_ids)
        assert torch.equal(lone["seq_ctx"].mm_token_type_ids, packed["seq_ctx"].mm_token_type_ids)
        assert torch.equal(_markers(lone["seq_ctx"]), _markers(packed["seq_ctx"]))

    def test_an_item_without_token_types_is_text(self):
        # 没有 token_types 的纯文本 item 按全 TEXT(-1) 处理，即使带了 GLM 风格 mm_token_type_ids 也不误读兜底
        item = _item()
        del item["token_types"]
        item["mm_token_type_ids"] = torch.tensor([[0, 1, 0]], dtype=torch.long)
        result = _collate([[item]], pack_max_length=32)
        assert result["seq_ctx"].input_ids.shape == (1, 32)
        assert (result["seq_ctx"].mm_token_type_ids == 0).all()
        assert (_markers(result["seq_ctx"]) == TEXT).all()

    def test_a_visual_item_without_token_types_is_rejected(self):
        # 带图样本缺少 token_types 不是合法纯文本回退，必须直接报错。
        item = _item([(6, 9)])
        del item["token_types"]
        with pytest.raises(ValueError, match="visual item requires its per-token type field"):
            _collate([[item]], pack_max_length=32)

    @pytest.mark.parametrize("keep_one", [True, False])
    def test_corrupt_item_filtered_before_token_types_lookup(self, keep_one, monkeypatch):
        # 占位符计数不符的脏行即使缺少 token_types（或形状错误）也在查询 token_types 前被过滤；幸存行正常保留或回退占位。
        monkeypatch.setattr("xtuner.v1.datasets.collator.logger", Mock())
        broken = _item([(3, 3)])
        broken["input_ids"] = broken["input_ids"][:2] + [IMAGE_TOKEN_ID] + broken["input_ids"][2:]
        broken["labels"] = list(broken["input_ids"])
        broken["num_tokens"] = len(broken["input_ids"])
        del broken["token_types"]
        pack = [broken]
        if keep_one:
            pack.append(_item([(6, 9)]))
        result = _collate([pack], pack_max_length=32)
        seq_ctx = result["seq_ctx"]
        assert "token_types" not in broken
        if keep_one:
            assert seq_ctx.num_img_tokens == [[54]]
            assert seq_ctx.image_grid_thw.tolist() == [[1, 6, 9]]
            assert (result["shifted_labels"] != IGNORE_INDEX).any().item()
        else:
            assert seq_ctx.num_img_tokens == [[0]]
            assert seq_ctx.pixel_values is None
            assert (result["shifted_labels"] == IGNORE_INDEX).all()
            assert (_markers(seq_ctx) == TEXT).all()

    def test_cat_with_text_only_ctx_fills_negative_one(self):
        # SequenceContext.cat 混入无 extra 的纯文本/padding 段时经 fill_missing 补 TEXT(-1)；带图段缺 extra 则抛 ValueError。
        with_image = _collate([[_item([(3, 3)])]], pack_max_length=8)["seq_ctx"]
        text_only = SequenceContext.from_input_ids([torch.tensor([[10, 11, 12]])], device="cpu")
        assert "v41_image_markers" not in text_only.extras
        pad_ctx = SequenceContext.from_input_ids([torch.zeros(1, 4, dtype=torch.long)], device="cpu").copy(
            num_padding=4
        )

        packed = SequenceContext.cat([text_only, with_image, pad_ctx])
        packed_extra = packed.get_extra("v41_image_markers", V41ImageMarkersExtra)
        assert packed_extra is not None and packed_extra.raw_markers is None
        expected = torch.cat(
            [
                torch.full((1, 3), TEXT, dtype=torch.long),
                _markers(with_image),
                torch.full((1, 4), TEXT, dtype=torch.long),
            ],
            dim=-1,
        )
        assert torch.equal(packed_extra.markers, expected)
        assert packed.input_ids.shape[-1] == expected.shape[-1] == 15
        assert torch.equal(packed.mm_token_type_ids, (expected != TEXT).long())

        # inputs_embeds-only 纯文本段同样按 inputs_embeds.shape[:-1] 补齐 -1
        embeds_missing = SequenceContext(
            input_ids=None,
            inputs_embeds=torch.zeros(1, 2, 8),
            cu_seq_lens_q=torch.tensor([0, 2], dtype=torch.int32),
            cu_seq_lens_k=torch.tensor([0, 2], dtype=torch.int32),
            max_length_q=2,
            max_length_k=2,
        )
        ref = V41ImageMarkersExtra(torch.full((1, 5), TEXT, dtype=torch.long))
        filled = V41ImageMarkersExtra.fill_missing(embeds_missing, ref)
        assert torch.equal(filled.markers, torch.full((1, 2), TEXT, dtype=torch.long)) and filled.raw_markers is None

        # 带图（pixel_values 或 image_grid_thw 非空）但缺 extra 的分段拒绝静默补齐
        visual_no_extra = SequenceContext.from_input_ids(
            [torch.full((1, 4), IMAGE_TOKEN_ID, dtype=torch.long)], device="cpu"
        )
        visual_no_extra.pixel_values = torch.zeros(4, 3, 14, 14)
        visual_no_extra.mm_token_type_ids = torch.ones(1, 4, dtype=torch.long)
        with pytest.raises(ValueError, match="Cannot pack a visual sequence without v41_image_markers"):
            SequenceContext.cat([with_image, visual_no_extra])

        # input_ids 与 inputs_embeds 皆为 None 时也拒绝推导形状
        empty_ctx = text_only.copy(input_ids=None)
        ref = V41ImageMarkersExtra(torch.full((1, 3), TEXT, dtype=torch.long))
        with pytest.raises(ValueError, match="input_ids or inputs_embeds"):
            V41ImageMarkersExtra.fill_missing(empty_ctx, ref)

    @pytest.mark.parametrize("bad_shape", [(5,), (2, 5), (1, 4), (1, 6)])
    def test_mismatched_token_types_shape_is_rejected(self, bad_shape):
        # 未截断样本的 token_types 必须与 input_ids 严格等长且形状为 (1, L)：1D (5,)、(2, 5)、过短、过长均拒收。
        item = _item(text=5)
        item["token_types"] = torch.full(bad_shape, TEXT, dtype=torch.long)
        with pytest.raises(ValueError, match="per-token type shape"):
            _collate([[item]], pack_max_length=16)

    def test_oversized_item_tail_text_truncation_preserves_image_types(self):
        # 单条超长但仅裁掉尾部纯文本（未切到图像 span）时，token_types 同步裁到 pack_max_length 并保持完整图像类型与 -1 补齐。
        item = _item([(3, 3)], text=2, tail=8)  # 2 + 4 + 8 = 14 tokens
        result = _collate([[item]], pack_max_length=10)
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.input_ids.shape == _markers(seq_ctx).shape == (1, 10)
        assert seq_ctx.mm_token_type_ids is not None and seq_ctx.mm_token_type_ids.shape == (1, 10)
        span = [IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END]
        assert _markers(seq_ctx)[0].tolist() == [TEXT, TEXT] + span + [TEXT] * 4
        assert seq_ctx.mm_token_type_ids[0].tolist() == [0, 0, 1, 1, 1, 1, 0, 0, 0, 0]
        assert seq_ctx.image_grid_thw.tolist() == [[1, 3, 3]]

    def test_collating_the_same_oversized_item_twice(self):
        # 同一超长 item 重复打包不会原地截断调用方 input_ids/labels/token_types/num_tokens，两次结果完全一致。
        item = _item([(3, 3)], text=2, tail=8)
        first = _collate([[item]], pack_max_length=10)
        second = _collate([[item]], pack_max_length=10)
        assert len(item["input_ids"]) == len(item["labels"]) == item["num_tokens"] == item["token_types"].size(1) == 14
        assert "_post_shift_truncated" not in item
        assert torch.equal(_markers(first["seq_ctx"]), _markers(second["seq_ctx"]))
        assert torch.equal(first["seq_ctx"].mm_token_type_ids, second["seq_ctx"].mm_token_type_ids)
        assert torch.equal(first["shifted_labels"], second["shifted_labels"])
