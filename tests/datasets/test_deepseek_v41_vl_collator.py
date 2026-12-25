# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 VL collator: image patches and token types through packing,
padding and the split for sequence parallelism.

TestDeepseekV41VlSftCollator:
    test_image_end_exposed_by_budget  裁剪或丢弃尾项后避免切掉图像结束符
    test_visual_types_match_ids  移位后的图像位置须与类型一致
"""

from functools import partial
from unittest.mock import Mock

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    TEXT,
    image_span,
)
from xtuner.v1.datasets.collator import deepseek_v41_vl_sft_collator
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.utils import IGNORE_INDEX


IMAGE_TOKEN_ID = 129264
DOWNSAMPLE_RATIO = 3


def _item(grids=(), *, text=2, tail=1):
    """An item: ``text`` tokens, one image span per (patch rows, patch columns)
    of ``grids``, each followed by ``tail`` tokens.

    The labels are the token IDs, so that every token can be seen in the labels.
    """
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
        # As the tokenize function reports them: one patch count per image, `[0]` without images.
        "num_img_tokens": [rows * columns for rows, columns in grids] or [0],
        "token_types": torch.tensor([token_types], dtype=torch.long),
    }
    if grids:
        item["pixel_values"] = torch.rand(sum(rows * columns for rows, columns in grids), 3, 14, 14)
        item["image_grid_thw"] = torch.tensor([[1, rows, columns] for rows, columns in grids])
    return item


def _collate(instances, pack_max_length=32, **kwargs):
    return deepseek_v41_vl_sft_collator(instances, pack_max_length, 0, IMAGE_TOKEN_ID, DOWNSAMPLE_RATIO, **kwargs)[0]


class TestDeepseekV41VlSftCollator:
    """图文混排、预算裁剪与移位后的视觉位置对齐。"""

    def test_a_pack_with_an_image_carries_its_patches_and_types(self):
        # A 6 x 9 patch grid is a 2 x 3 token grid: a span of 2 * (3 + 1) + 2 = 10 tokens.
        item = _item([(6, 9)])
        result = _collate([[item]], pack_max_length=32)
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.input_ids.shape == seq_ctx.token_types.shape == (1, 32)
        assert seq_ctx.mm_token_type_ids is None
        assert result["shifted_labels"].shape == (1, 32)
        # The last token of the pack is dropped and the pack is padded: the types of both are text.
        span = [IMAGE_START] + [IMAGE] * 3 + [IMAGE_NEW_LINE] + [IMAGE] * 3 + [IMAGE_NEW_LINE] + [IMAGE_END]
        assert seq_ctx.token_types[0].tolist() == [TEXT, TEXT] + span + [TEXT] * 20
        assert seq_ctx.input_ids[0, :6].tolist() == [
            1000,
            1001,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
            IMAGE_TOKEN_ID,
        ]
        assert seq_ctx.num_padding == 32 - 12
        # The patches travel as bfloat16.
        assert torch.equal(seq_ctx.pixel_values, item["pixel_values"].to(torch.bfloat16))
        assert seq_ctx.image_grid_thw.tolist() == [[1, 6, 9]]
        assert seq_ctx.num_img_tokens == [[54]]
        # The labels move by one token against the inputs, and padding has none.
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
        first, second, text = _item([(6, 9)]), _item([(39, 39)], text=4), _item(text=5)
        result = _collate([[first, second, text]], pack_max_length=256)
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.image_grid_thw.tolist() == [[1, 6, 9], [1, 39, 39]]
        assert seq_ctx.pixel_values.shape == (54 + 39 * 39, 3, 14, 14)
        assert torch.equal(seq_ctx.pixel_values[:54], first["pixel_values"].to(torch.bfloat16))
        assert seq_ctx.num_img_tokens == [[54], [1521], [0]]
        # 13 + 189 + 5 tokens, the last one dropped, the rest of the pack padded.
        types = torch.cat([item["token_types"] for item in (first, second, text)], dim=1)
        assert torch.equal(seq_ctx.token_types[:, :206], types[:, :206])
        assert (seq_ctx.token_types[:, 206:] == TEXT).all()
        assert seq_ctx.token_types.shape == seq_ctx.input_ids.shape == (1, 256)

    def test_a_pack_without_images_has_no_media(self):
        result = _collate([[_item(text=5)]], pack_max_length=16)
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.pixel_values is None and seq_ctx.image_grid_thw is None
        assert (seq_ctx.token_types == TEXT).all()
        assert seq_ctx.token_types.shape == seq_ctx.input_ids.shape

    def test_an_item_whose_placeholders_do_not_match_its_grids_is_dropped(self, monkeypatch):
        """An image token in the text, or a span of another length than the
        grids say: dropped before packing, so that one item does not halt
        training."""
        logger = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.collator.logger", logger)
        # A 3 x 3 patch grid is a span of 4 tokens; this item carries 5 image tokens.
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

    def test_an_item_with_absent_placeholder_is_discarded(self, monkeypatch):
        # 与 GLM-5.3 保持一致：带图但缺占位符的单条脏样本打告警并丢弃，不中断 SFT 训练。
        logger = Mock()
        monkeypatch.setattr("xtuner.v1.datasets.collator.logger", logger)
        (result,) = deepseek_v41_vl_sft_collator([[_item([(6, 9)])]], 32, 0, IMAGE_TOKEN_ID + 1, DOWNSAMPLE_RATIO)
        assert logger.warning.called
        assert (result["shifted_labels"] == IGNORE_INDEX).all()
        assert result["seq_ctx"].pixel_values is None and result["seq_ctx"].image_grid_thw is None

    def test_a_pack_without_any_kept_item_carries_no_loss(self, monkeypatch):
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
        assert (seq_ctx.token_types == TEXT).all()

    def test_the_patches_are_cast_to_the_transport_dtype(self):
        item = _item([(3, 3)])
        item["pixel_values"] = item["pixel_values"].float()
        assert _collate([[item]])["seq_ctx"].pixel_values.dtype == torch.bfloat16
        kept = _collate([[item]], media_dtype=torch.float32)["seq_ctx"].pixel_values
        assert kept.dtype == torch.float32 and torch.equal(kept, item["pixel_values"])

    def test_a_cut_through_an_image_span_by_the_pack_stays_loud(self):
        """The items were checked on arrival, so the pack cutting through an
        image span is a packing bug: it is not trained on."""
        item = _item([(6, 9)])
        with pytest.raises(AssertionError, match="after pack truncation"):
            _collate([[item]], pack_max_length=8)

    @pytest.mark.parametrize("drop_last", [False, True])
    def test_image_end_exposed_by_budget(self, drop_last):
        # 单条截到第 12 位或丢弃末尾文本后，移位不能留下缺少结束符的图像。
        pack = [_item([(6, 9)], tail=0), _item()] if drop_last else [_item([(6, 9)])]
        result = _collate([pack], pack_max_length=12)
        ctx = result["seq_ctx"]
        assert ctx.image_grid_thw is None and ctx.pixel_values is None
        assert not (ctx.input_ids == IMAGE_TOKEN_ID).any() and (ctx.token_types == TEXT).all()
        assert (result["shifted_labels"] == IGNORE_INDEX).all()
        intact = _collate([pack], pack_max_length=13 if not drop_last else 14)["seq_ctx"]
        assert (intact.input_ids == IMAGE_TOKEN_ID).sum() == (intact.token_types != TEXT).sum() == 10

    def test_visual_types_match_ids(self):
        # 图像 ID 数量正确但类型缺位时必须暴露不一致。
        item = _item([(6, 9)])
        item["token_types"][0, 3] = TEXT
        with pytest.raises(AssertionError, match="after pack truncation"):
            _collate([[item]])

    def test_the_collator_is_reachable_by_name(self):
        config = DataloaderConfig(
            collator="deepseek_v41_vl_sft_collator",
            collator_kwargs={"image_token_id": IMAGE_TOKEN_ID, "downsample_ratio": DOWNSAMPLE_RATIO},
        )
        collator = config.build_collator()
        assert isinstance(collator, partial)
        # Only what the dataloader passes itself: the rest is bound.
        result = collator([[_item([(6, 9)])]], pack_max_length=32, padding_token_idx=0)
        assert result[0]["seq_ctx"].pixel_values.shape == (54, 3, 14, 14)


class TestDeepseekV41TokenTypesThroughCatAndSplit:
    def _pack(self, pack_max_length, instances, **kwargs):
        return _collate(instances, pack_max_length=pack_max_length, **kwargs)["seq_ctx"]

    @pytest.mark.parametrize("rank", [0, 1])
    def test_padding_is_text_after_the_split(self, monkeypatch, rank):
        """Packs are concatenated, then split over two ranks; the padding both
        add is text, the value ``token_types`` is padded with."""
        monkeypatch.setattr("xtuner.v1.data_proto.utils.dist.get_rank", lambda group: rank)
        mesh = Mock()
        mesh.size.return_value = 2
        mesh.get_local_rank.return_value = rank
        # 7 tokens, the last dropped and the rest padded to 8; and 6 tokens that stay 5: 13 positions,
        # one more is padded on by the split.
        with_image = self._pack(8, [[_item([(3, 3)])]])
        without = self._pack(6, [[_item(text=6)]], pack_to_max_length=False)
        packed = SequenceContext.cat([with_image, without])
        shard = packed.split(mesh)

        expected = torch.tensor([[TEXT, TEXT, IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END, TEXT, TEXT] + [TEXT] * 5])
        assert packed.token_types.shape == (1, 13)
        assert torch.equal(packed.token_types, expected)
        # The position the split pads is text too.
        expected = torch.nn.functional.pad(expected, (0, 1), value=TEXT)
        assert shard.token_types.shape == shard.input_ids.shape == (1, 7)
        assert torch.equal(shard.token_types, expected[:, rank * 7 : (rank + 1) * 7])


class TestUnpackedAndTextOnlyItems:
    def test_a_lone_item_is_a_pack_of_one(self):
        # pack_level="none" 时一批是一个个样本，不是一包：单个样本照常处理，结果和装成一包一样。
        item = _item([(6, 9)])
        lone = _collate([item], pack_max_length=32)
        packed = _collate([[item]], pack_max_length=32)
        assert torch.equal(lone["seq_ctx"].input_ids, packed["seq_ctx"].input_ids)
        assert torch.equal(lone["seq_ctx"].token_types, packed["seq_ctx"].token_types)

    def test_an_item_without_token_types_is_text(self):
        # 只走文本 tokenize 的样本没有 token_types：当全是文本处理。
        item = _item()
        del item["token_types"]
        result = _collate([[item]], pack_max_length=32)
        assert result["seq_ctx"].input_ids.shape == (1, 32)
        assert (result["seq_ctx"].token_types == TEXT).all()

    def test_a_visual_item_without_token_types_is_rejected(self):
        # 带图样本缺少 token_types 不是合法纯文本回退，必须直接报错。
        item = _item([(6, 9)])
        del item["token_types"]
        with pytest.raises(ValueError, match="visual item requires its per-token type field"):
            _collate([[item]], pack_max_length=32)

    def test_token_types_survive_copy_to_data_and_cat_with_text_only_ctx(self):
        # SequenceContext 的 copy/to/data 以及 cat 混入无 token_types 的纯文本段时保持 -1 填充。
        with_image = _collate([[_item([(3, 3)])]], pack_max_length=8)["seq_ctx"]
        text_only = SequenceContext.from_input_ids([torch.tensor([[10, 11, 12]])], device="cpu")
        assert text_only.token_types is None

        packed = SequenceContext.cat([text_only, with_image])
        assert packed.mm_token_type_ids is None
        assert packed.token_types is not None
        assert (packed.token_types[:, :3] == TEXT).all()
        assert torch.equal(packed.token_types[:, 3:], with_image.token_types)

        copied = packed.copy()
        assert copied.token_types is packed.token_types
        assert copied.data["token_types"] is packed.token_types
        moved = copied.to("meta")
        assert moved.token_types is not None and moved.token_types.device.type == "meta"

    @pytest.mark.parametrize("bad_shape", [(5,), (2, 5), (1, 4), (1, 6)])
    def test_mismatched_token_types_shape_is_rejected(self, bad_shape):
        # 未截断样本的 token_types 必须与 input_ids 严格等长且形状为 (1, L)，过长/过短/维度错误均拒收。
        item = _item(text=5)
        item["token_types"] = torch.full(bad_shape, TEXT, dtype=torch.long)
        with pytest.raises(ValueError, match="per-token type shape"):
            _collate([[item]], pack_max_length=16)

    def test_oversized_item_tail_text_truncation_preserves_image_types(self):
        # 单条超长但仅裁掉尾部纯文本（未切到图像 span）时，token_types 同步裁到 pack_max_length 并保持完整图像类型。
        item = _item([(3, 3)], text=2, tail=8)  # 2 + 4 + 8 = 14 tokens
        result = _collate([[item]], pack_max_length=10)
        seq_ctx = result["seq_ctx"]
        assert seq_ctx.input_ids.shape == seq_ctx.token_types.shape == (1, 10)
        span = [IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END]
        assert seq_ctx.token_types[0].tolist() == [TEXT, TEXT] + span + [TEXT] * 4
