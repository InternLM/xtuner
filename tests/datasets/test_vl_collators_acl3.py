"""Qwen3-VL 与 Intern-S1 VL Collator 接入 pack_vl_instances (ACL 3) 的公开行为测试。

- TestQwen3VLSftCollatorACL3
  - test_mixed_pack_3d_position_ids_shape_regression
  - test_drops_dirty_items_and_preserves_valid_image_and_video
  - test_all_dirty_pack_falls_back_to_no_loss_placeholder
  - test_truncation_and_post_shift_splitting_visual_span_recovers_cleanly
  - test_lone_item_and_dataloader_config_kwargs
- TestInternVLSftCollatorACL3
  - test_drops_dirty_items_and_keeps_valid_survivor
  - test_all_dirty_pack_falls_back_to_no_loss_placeholder
  - test_truncation_and_post_shift_splitting_visual_span_recovers_cleanly
  - test_lone_item_and_dataloader_config_kwargs
"""

from __future__ import annotations

import pytest
import torch

from xtuner.v1.datasets.collator import (
    intern_s1_vl_sft_collator,
    qwen3_vl_sft_collator,
)
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.datasets.data_item import InternS1DataItem, QwenVL3DataItem
from xtuner.v1.utils import IGNORE_INDEX


QWEN_IMAGE_TOKEN_ID = 151655
QWEN_VIDEO_TOKEN_ID = 151656
QWEN_MERGE_UNIT = 4

INTERN_IMAGE_TOKEN_ID = 152957
INTERN_NUM_IMAGE_TOKEN = 4


def _qwen_item(
    text_len: int,
    *,
    num_visual_tokens: int = 0,
    placeholder_id: int = QWEN_IMAGE_TOKEN_ID,
    placeholder_start: int = 0,
    merge_unit: int = QWEN_MERGE_UNIT,
    with_position_ids: bool = True,
    fill_value: float = 1.0,
) -> QwenVL3DataItem:
    input_ids = [100 + i for i in range(text_len)]
    for pos in range(placeholder_start, placeholder_start + num_visual_tokens):
        input_ids[pos] = placeholder_id
    labels = list(input_ids)
    labels[0] = IGNORE_INDEX
    item: QwenVL3DataItem = {
        "input_ids": input_ids,
        "labels": labels,
        "num_tokens": text_len,
        "num_imgs": [1] if num_visual_tokens > 0 else [0],
        "num_img_tokens": [num_visual_tokens * merge_unit] if num_visual_tokens > 0 else [0],
    }
    if with_position_ids:
        base = torch.arange(text_len, dtype=torch.long).view(1, 1, -1)
        item["position_ids"] = torch.cat([base, base + 10, base + 20], dim=0)
    if num_visual_tokens > 0:
        raw_patches = num_visual_tokens * merge_unit
        item["pixel_values"] = torch.full((raw_patches, 8), fill_value, dtype=torch.float32)
        item["image_grid_thw"] = torch.tensor([[1, 2, raw_patches // 2]], dtype=torch.long)
    return item


def _intern_item(
    text_len: int,
    *,
    num_tiles: int = 0,
    num_image_token: int = INTERN_NUM_IMAGE_TOKEN,
    placeholder_start: int = 0,
    fill_value: float = 1.0,
) -> InternS1DataItem:
    num_placeholders = num_tiles * num_image_token
    input_ids = [100 + i for i in range(text_len)]
    for pos in range(placeholder_start, placeholder_start + num_placeholders):
        input_ids[pos] = INTERN_IMAGE_TOKEN_ID
    labels = list(input_ids)
    labels[0] = IGNORE_INDEX
    item: InternS1DataItem = {
        "input_ids": input_ids,
        "labels": labels,
        "num_tokens": text_len,
        "num_imgs": [1] if num_tiles > 0 else [0],
        "num_img_tokens": [num_placeholders] if num_tiles > 0 else [0],
    }
    if num_tiles > 0:
        item["pixel_values"] = torch.full((num_tiles, 3, 4, 4), fill_value, dtype=torch.float32)
    return item


class TestQwen3VLSftCollatorACL3:
    """qwen3_vl_sft_collator 接入 pack_vl_instances 的脏样本过滤、截断回退与 3D position_ids 行为。"""

    @pytest.mark.parametrize("text_first", [False, True])
    @pytest.mark.parametrize("pack_to_max_length", [True, False])
    def test_mixed_pack_3d_position_ids_shape_regression(self, text_first: bool, pack_to_max_length: bool) -> None:
        # 图文混包时纯文本项无 position_ids，补齐的 3D mRoPE 位置编码必须保持 (3, 1, L) 而非 (3, L, L)
        # 示例:
        #   visual(len=8, position_ids=(3,1,8)) + text(len=6, position_ids=None), pack_max_length=16
        #   改前: text 补出 (3, 6, 6)，torch.cat 直接抛 RuntimeError 崩溃
        #   改后: 拼接并 shift/pad 后 position_ids 形状为 (3, 1, 16)（不 pad 时为 (3, 1, 13)）
        visual = _qwen_item(8, num_visual_tokens=2, with_position_ids=True, fill_value=2.0)
        text = _qwen_item(6, num_visual_tokens=0, with_position_ids=False)
        pack = [text, visual] if text_first else [visual, text]

        (batch,) = qwen3_vl_sft_collator(
            [pack],
            pack_max_length=16,
            padding_token_idx=0,
            pack_to_max_length=pack_to_max_length,
            image_token_id=QWEN_IMAGE_TOKEN_ID,
            video_token_id=QWEN_VIDEO_TOKEN_ID,
            merge_unit=QWEN_MERGE_UNIT,
        )
        seq_ctx = batch["seq_ctx"]
        expected_len = 16 if pack_to_max_length else 13
        assert seq_ctx.input_ids is not None and seq_ctx.input_ids.shape == (1, expected_len)
        assert seq_ctx.position_ids is not None and seq_ctx.position_ids.shape == (3, 1, expected_len)

        if text_first:
            # 前 6 位为纯文本 [0..5]，随后 7 位（visual 的 8 - 1）保留 visual 3D 坐标
            expected_text = torch.arange(6).view(1, 1, -1).expand(3, 1, -1)
            assert torch.equal(seq_ctx.position_ids[..., :6], expected_text)
            assert torch.equal(seq_ctx.position_ids[..., 6:13], visual["position_ids"][..., :7])
        else:
            # 前 8 位保留 visual 3D 坐标，随后 5 位（text 的 6 - 1）为 [0..4]
            expected_text = torch.arange(5).view(1, 1, -1).expand(3, 1, -1)
            assert torch.equal(seq_ctx.position_ids[..., :8], visual["position_ids"])
            assert torch.equal(seq_ctx.position_ids[..., 8:13], expected_text)
        if pack_to_max_length:
            assert (seq_ctx.position_ids[..., 13:] == 0).all()

    def test_drops_dirty_items_and_preserves_valid_image_and_video(self) -> None:
        # 带 image/video_token_id 时过滤占位符计数不符项并保留图文/视频合法项；未传 token_id 时仍拦截媒体结构不自洽项
        # 示例:
        #   [dirty_placeholder, valid_image(2), valid_video(1)] -> 丢弃 dirty，合并输出 (2+1)*4=12 patches
        dirty = _qwen_item(6, num_visual_tokens=0)
        dirty["input_ids"][1] = QWEN_IMAGE_TOKEN_ID
        image_item = _qwen_item(8, num_visual_tokens=2, placeholder_id=QWEN_IMAGE_TOKEN_ID, fill_value=3.0)
        video_item = _qwen_item(6, num_visual_tokens=1, placeholder_id=QWEN_VIDEO_TOKEN_ID, fill_value=5.0)

        (batch,) = qwen3_vl_sft_collator(
            [[dirty, image_item, video_item]],
            pack_max_length=32,
            padding_token_idx=0,
            image_token_id=QWEN_IMAGE_TOKEN_ID,
            video_token_id=QWEN_VIDEO_TOKEN_ID,
            merge_unit=QWEN_MERGE_UNIT,
        )
        seq_ctx = batch["seq_ctx"]
        assert seq_ctx.pixel_values is not None and seq_ctx.pixel_values.shape == (12, 8)
        assert torch.all(seq_ctx.pixel_values[:8] == 3.0) and torch.all(seq_ctx.pixel_values[8:] == 5.0)
        assert seq_ctx.image_grid_thw is not None and seq_ctx.image_grid_thw.shape == (2, 3)
        assert seq_ctx.num_img_tokens == [[8], [4]]

        # D4 兼容默认签名（不传 image_token_id）：缺少 image_grid_thw 的结构脏样本仍会被过滤
        broken_media = _qwen_item(6, num_visual_tokens=1)
        del broken_media["image_grid_thw"]
        (default_batch,) = qwen3_vl_sft_collator([[broken_media, image_item]], pack_max_length=32, padding_token_idx=0)
        assert default_batch["seq_ctx"].pixel_values is image_item["pixel_values"]
        assert default_batch["seq_ctx"].num_img_tokens == [[8]]

    def test_all_dirty_pack_falls_back_to_no_loss_placeholder(self) -> None:
        # 整包全脏时不崩溃，回退 pixel_values=None、labels 全 IGNORE 的无 loss 占位项并保持 pack_max_length
        dirty_a = _qwen_item(6, num_visual_tokens=2)
        dirty_a["input_ids"][0] = 500
        dirty_b = _qwen_item(6, num_visual_tokens=0)
        dirty_b["input_ids"][2] = QWEN_VIDEO_TOKEN_ID

        (batch,) = qwen3_vl_sft_collator(
            [[dirty_a, dirty_b]],
            pack_max_length=16,
            padding_token_idx=0,
            image_token_id=QWEN_IMAGE_TOKEN_ID,
            video_token_id=QWEN_VIDEO_TOKEN_ID,
            merge_unit=QWEN_MERGE_UNIT,
        )
        seq_ctx = batch["seq_ctx"]
        assert seq_ctx.pixel_values is None
        assert seq_ctx.image_grid_thw is None
        assert seq_ctx.num_img_tokens == [[0]]
        assert seq_ctx.input_ids is not None and seq_ctx.input_ids.shape == (1, 16)
        assert (batch["shifted_labels"] == IGNORE_INDEX).all()

    def test_truncation_and_post_shift_splitting_visual_span_recovers_cleanly(self) -> None:
        # 超长截断或 [:, :-1] 切到视觉段时回退占位或保留完整前项；仅裁尾部文本时保留媒体并同步截断 position_ids
        # 1) 单样本视觉段被 pack_max_length 切半 -> 回退无 loss 占位，原 item 不变
        split_item = _qwen_item(14, num_visual_tokens=3, placeholder_start=6, fill_value=7.0)
        (split_batch,) = qwen3_vl_sft_collator(
            [[split_item]],
            pack_max_length=8,
            padding_token_idx=0,
            image_token_id=QWEN_IMAGE_TOKEN_ID,
            merge_unit=QWEN_MERGE_UNIT,
        )
        assert split_batch["seq_ctx"].pixel_values is None
        assert (split_batch["shifted_labels"] == IGNORE_INDEX).all()
        assert len(split_item["input_ids"]) == split_item["num_tokens"] == 14
        assert split_item["position_ids"].shape == (3, 1, 14)

        # 2) 末样本视觉占位符恰落在 len-1 被 [:, :-1] 丢弃 -> 剔除受损末项，保留前序合法项
        good = _qwen_item(6, num_visual_tokens=1, placeholder_start=0, fill_value=4.0)
        tail_edge = _qwen_item(6, num_visual_tokens=2, placeholder_start=4, fill_value=9.0)
        (edge_batch,) = qwen3_vl_sft_collator(
            [[good, tail_edge]],
            pack_max_length=16,
            padding_token_idx=0,
            image_token_id=QWEN_IMAGE_TOKEN_ID,
            merge_unit=QWEN_MERGE_UNIT,
        )
        edge_ctx = edge_batch["seq_ctx"]
        assert edge_ctx.pixel_values is good["pixel_values"]
        assert edge_ctx.input_ids is not None
        assert int((edge_ctx.input_ids == QWEN_IMAGE_TOKEN_ID).sum().item()) == 1

        # 3) 单样本超长但只裁掉尾部文本（图像段完整）-> 保留媒体且 position_ids 截断对齐到 (3, 1, 10)
        oversized_ok = _qwen_item(14, num_visual_tokens=2, placeholder_start=1, fill_value=6.0)
        (ok_batch,) = qwen3_vl_sft_collator(
            [[oversized_ok]],
            pack_max_length=10,
            padding_token_idx=0,
            image_token_id=QWEN_IMAGE_TOKEN_ID,
            merge_unit=QWEN_MERGE_UNIT,
        )
        ok_ctx = ok_batch["seq_ctx"]
        assert ok_ctx.pixel_values is oversized_ok["pixel_values"]
        assert ok_ctx.position_ids is not None and ok_ctx.position_ids.shape == (3, 1, 10)
        assert torch.equal(ok_ctx.position_ids[..., :9], oversized_ok["position_ids"][..., :9])
        assert (ok_ctx.position_ids[..., 9:] == 0).all()
        assert len(oversized_ok["input_ids"]) == 14 and oversized_ok["position_ids"].shape == (3, 1, 14)

    def test_lone_item_and_dataloader_config_kwargs(self) -> None:
        # 支持 pack_level="none" 单 dict 输入，且可通过 DataloaderConfig.collator_kwargs 绑定 token id 参数
        item = _qwen_item(8, num_visual_tokens=2)
        cfg = DataloaderConfig(
            collator="qwen3_vl_sft_collator",
            collator_kwargs={
                "image_token_id": QWEN_IMAGE_TOKEN_ID,
                "video_token_id": QWEN_VIDEO_TOKEN_ID,
                "merge_unit": QWEN_MERGE_UNIT,
            },
        )
        collator = cfg.build_collator()
        lone = collator([item], pack_max_length=16, padding_token_idx=0)
        packed = collator([[item]], pack_max_length=16, padding_token_idx=0)
        assert torch.equal(lone[0]["seq_ctx"].input_ids, packed[0]["seq_ctx"].input_ids)
        assert torch.equal(lone[0]["seq_ctx"].position_ids, packed[0]["seq_ctx"].position_ids)
        assert lone[0]["seq_ctx"].pixel_values is item["pixel_values"]


class TestInternVLSftCollatorACL3:
    """intern_s1_vl_sft_collator 接入 pack_vl_instances 的脏样本过滤、超长截断与无 loss 占位行为。"""

    def test_drops_dirty_items_and_keeps_valid_survivor(self) -> None:
        # 过滤占位符不符或 tile*num_image_token 与 num_img_tokens 不一致的脏项，保留同包合法样本
        # 示例:
        #   [dirty_placeholder, dirty_tile_count, valid(2 tiles=8 tokens)] -> 只保留 valid 的 (2, 3, 4, 4)
        dirty_placeholder = _intern_item(10, num_tiles=1, fill_value=9.0)
        dirty_placeholder["input_ids"][0] = 500
        dirty_tile = _intern_item(12, num_tiles=2, fill_value=8.0)
        dirty_tile["pixel_values"] = torch.full((1, 3, 4, 4), 8.0)
        valid = _intern_item(12, num_tiles=2, fill_value=3.0)

        (batch,) = intern_s1_vl_sft_collator(
            [[dirty_placeholder, dirty_tile, valid]],
            pack_max_length=32,
            padding_token_idx=0,
            image_token_id=INTERN_IMAGE_TOKEN_ID,
            num_image_token=INTERN_NUM_IMAGE_TOKEN,
        )
        seq_ctx = batch["seq_ctx"]
        assert seq_ctx.pixel_values is valid["pixel_values"]
        assert seq_ctx.num_img_tokens == [[8]]

        # D4 默认签名（不传 image_token_id）：声明 num_img_tokens>0 却缺失 pixel_values 的脏项仍被丢弃
        missing_pv = _intern_item(10, num_tiles=1)
        del missing_pv["pixel_values"]
        (default_batch,) = intern_s1_vl_sft_collator([[missing_pv, valid]], pack_max_length=32, padding_token_idx=0)
        assert default_batch["seq_ctx"].pixel_values is valid["pixel_values"]

    def test_all_dirty_pack_falls_back_to_no_loss_placeholder(self) -> None:
        # 整包全脏时回退 pixel_values=None、labels 全 IGNORE 的无 loss 占位项且序列长度保持 pack_max_length
        dirty = _intern_item(8, num_tiles=0)
        dirty["input_ids"][1] = INTERN_IMAGE_TOKEN_ID
        (batch,) = intern_s1_vl_sft_collator(
            [[dirty]],
            pack_max_length=16,
            padding_token_idx=0,
            image_token_id=INTERN_IMAGE_TOKEN_ID,
            num_image_token=INTERN_NUM_IMAGE_TOKEN,
        )
        seq_ctx = batch["seq_ctx"]
        assert seq_ctx.pixel_values is None
        assert seq_ctx.num_img_tokens == [[0]]
        assert seq_ctx.input_ids is not None and seq_ctx.input_ids.shape == (1, 16)
        assert (batch["shifted_labels"] == IGNORE_INDEX).all()

    def test_truncation_and_post_shift_splitting_visual_span_recovers_cleanly(self) -> None:
        # 超长单样本不再像旧实现触发 torch.cat([]) 崩溃：仅裁尾部文本时保图，切半视觉段或 [:, :-1] 掉占位符时干净回退
        # 1) 仅裁尾部文本（4 个视觉占位符在 1..4，总长 14，pack_max_length=10）-> 保图且原 item 不变
        oversized_ok = _intern_item(14, num_tiles=1, placeholder_start=1, fill_value=2.0)
        (ok_batch,) = intern_s1_vl_sft_collator(
            [[oversized_ok]],
            pack_max_length=10,
            padding_token_idx=0,
            image_token_id=INTERN_IMAGE_TOKEN_ID,
            num_image_token=INTERN_NUM_IMAGE_TOKEN,
        )
        assert ok_batch["seq_ctx"].pixel_values is oversized_ok["pixel_values"]
        assert ok_batch["seq_ctx"].input_ids is not None and ok_batch["seq_ctx"].input_ids.shape == (1, 10)
        assert len(oversized_ok["input_ids"]) == oversized_ok["num_tokens"] == 14

        # 2) pack_max_length 切半视觉段（4 个占位符在 6..9，pack_max_length=8）-> 回退无 loss 占位
        split_item = _intern_item(14, num_tiles=1, placeholder_start=6, fill_value=5.0)
        (split_batch,) = intern_s1_vl_sft_collator(
            [[split_item]],
            pack_max_length=8,
            padding_token_idx=0,
            image_token_id=INTERN_IMAGE_TOKEN_ID,
            num_image_token=INTERN_NUM_IMAGE_TOKEN,
        )
        assert split_batch["seq_ctx"].pixel_values is None
        assert (split_batch["shifted_labels"] == IGNORE_INDEX).all()

        # 3) 末样本最后一个视觉占位符在 len-1 被 [:, :-1] 切掉 -> 丢弃受损末项，保留前序合法项
        good = _intern_item(8, num_tiles=1, placeholder_start=0, fill_value=7.0)
        tail_edge = _intern_item(6, num_tiles=1, placeholder_start=2, fill_value=9.0)
        (edge_batch,) = intern_s1_vl_sft_collator(
            [[good, tail_edge]],
            pack_max_length=16,
            padding_token_idx=0,
            image_token_id=INTERN_IMAGE_TOKEN_ID,
            num_image_token=INTERN_NUM_IMAGE_TOKEN,
        )
        assert edge_batch["seq_ctx"].pixel_values is good["pixel_values"]
        assert edge_batch["seq_ctx"].num_img_tokens == [[INTERN_NUM_IMAGE_TOKEN]]

    def test_lone_item_and_dataloader_config_kwargs(self) -> None:
        # 支持 pack_level="none" 单 dict 输入，且可通过 DataloaderConfig.collator_kwargs 绑定校验参数
        item = _intern_item(10, num_tiles=1)
        cfg = DataloaderConfig(
            collator="intern_s1_vl_sft_collator",
            collator_kwargs={
                "image_token_id": INTERN_IMAGE_TOKEN_ID,
                "num_image_token": INTERN_NUM_IMAGE_TOKEN,
            },
        )
        collator = cfg.build_collator()
        lone = collator([item], pack_max_length=16, padding_token_idx=0)
        packed = collator([[item]], pack_max_length=16, padding_token_idx=0)
        assert torch.equal(lone[0]["seq_ctx"].input_ids, packed[0]["seq_ctx"].input_ids)
        assert lone[0]["seq_ctx"].pixel_values is item["pixel_values"]
