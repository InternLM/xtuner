"""统一 VL 打包骨架 pack_vl_instances 与 MediaPackAdapter 的行为测试。

TestPackVLInstancesValidation
    test_pre_pack_dirty_dropped_and_single_pass  打包前脏样本告警丢弃，合法样本保留且校验单趟只跑一次
    test_all_dirty_pack_falls_back_to_no_loss_placeholder  整包脏样本回退 pixel_values=None 的全 IGNORE 占位项
TestPackVLInstancesTruncation
    test_post_truncation_split_image_falls_back_to_placeholder  截断切半视觉段时截断后复查并回退无损占位且不污染原 item
    test_tail_drop_truncation_keeps_valid_survivors  截断只丢尾部完整样本时保留幸存视觉项而不无谓回退
TestPackVLInstancesPostShiftReview
    test_image_span_at_max_length_minus_one_dropped_by_shift  视觉占位落在 pack_max_length-1 被 [:, :-1] 丢弃时回退无损占位
    test_truncate_item_slices_aux_markers_for_post_shift_check  truncate_item 将 markers 截到 effective_len 后被复查判脏或保留对齐
    test_broken_placeholder_raises_instead_of_looping  占位项自身未通过 is_valid_item 时立即抛 RuntimeError 而不无限循环
TestPackVLInstancesMediaAttach
    test_adapter_attaches_media_dtype_and_multiple_packs  attach_media 输出 bf16 媒体且多 pack 相互独立、kwargs 透传正确
"""

from __future__ import annotations

from typing import Any, Mapping, cast

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.datasets.collator import pack_vl_instances
from xtuner.v1.utils import IGNORE_INDEX


IMAGE_TOKEN_ID = 999


def _make_item(
    tag: str,
    text_len: int,
    num_img_tokens: int,
    num_placeholders: int,
    *,
    placeholder_start: int = 0,
    fill_value: float = 1.0,
) -> dict[str, Any]:
    input_ids = [10] * text_len
    for pos in range(placeholder_start, placeholder_start + num_placeholders):
        if pos < text_len:
            input_ids[pos] = IMAGE_TOKEN_ID
    pixel_values = torch.full((max(1, num_img_tokens), 6), fill_value) if num_img_tokens > 0 else None
    return {
        "input_ids": input_ids,
        "labels": list(input_ids),
        "num_tokens": text_len,
        "num_img_tokens": [num_img_tokens],
        "pixel_values": pixel_values,
        "tag": tag,
    }


class _SimpleMediaAdapter:
    """Test MediaPackAdapter implementation counting validation calls per item tag."""

    def __init__(self, media_dtype: torch.dtype = torch.bfloat16) -> None:
        self.media_dtype = media_dtype
        self.calls_by_tag: dict[str, int] = {}

    def is_valid_item(self, item: dict[str, Any]) -> bool:
        tag = str(item.get("tag", "?"))
        self.calls_by_tag[tag] = self.calls_by_tag.get(tag, 0) + 1
        ids = item["input_ids"]
        if isinstance(ids, torch.Tensor):
            ids_list = ids.reshape(-1).tolist()
        else:
            ids_list = list(ids)
        placeholder_count = ids_list.count(IMAGE_TOKEN_ID)
        expected_count = sum(item.get("num_img_tokens", []))
        return placeholder_count == expected_count

    def no_loss_placeholder(self) -> dict[str, Any]:
        return {
            "input_ids": [0, 0, 0, 0],
            "labels": [IGNORE_INDEX] * 4,
            "num_tokens": 4,
            "num_img_tokens": [0],
            "pixel_values": None,
            "tag": "no_loss_placeholder",
        }

    def attach_media(self, seq_ctx: SequenceContext, items: list[dict[str, Any]]) -> SequenceContext:
        pvs = [it["pixel_values"].to(self.media_dtype) for it in items if it.get("pixel_values") is not None]
        seq_ctx.pixel_values = cast(torch.FloatTensor, torch.cat(pvs, dim=0)) if pvs else None
        seq_ctx.num_img_tokens = [it.get("num_img_tokens", [0]) for it in items]
        return seq_ctx


class TestPackVLInstancesValidation:
    """打包前脏样本校验与无损占位回退。"""

    def test_pre_pack_dirty_dropped_and_single_pass(self) -> None:
        # 1 好 1 脏混合 pack：脏样本打包前单趟丢弃（只校验 1 次、不再参与复查），好样本经末样本 post-shift 复查 1 次
        adapter = _SimpleMediaAdapter()
        good = _make_item("good", text_len=8, num_img_tokens=4, num_placeholders=4, fill_value=7.0)
        dirty = _make_item("dirty", text_len=8, num_img_tokens=4, num_placeholders=2, fill_value=99.0)

        out = pack_vl_instances([[good, dirty]], adapter=adapter, pack_max_length=32, padding_token_idx=0)
        assert len(out) == 1
        seq_ctx = out[0]["seq_ctx"]
        assert seq_ctx.pixel_values is not None
        assert seq_ctx.pixel_values.shape == (4, 6)
        assert torch.all(seq_ctx.pixel_values == 7.0)
        assert seq_ctx.pixel_values.dtype == torch.bfloat16
        assert seq_ctx.input_ids is not None and seq_ctx.input_ids.shape == (1, 32)
        assert adapter.calls_by_tag == {"good": 2, "dirty": 1}

    def test_all_dirty_pack_falls_back_to_no_loss_placeholder(self) -> None:
        # 整包全脏时不抛错，回退 pixel_values=None 且 shifted_labels 全为 IGNORE_INDEX（0 loss 占位）
        adapter = _SimpleMediaAdapter()
        dirty_a = _make_item("bad_a", text_len=6, num_img_tokens=4, num_placeholders=1)
        dirty_b = _make_item("bad_b", text_len=6, num_img_tokens=2, num_placeholders=5)

        out = pack_vl_instances([[dirty_a, dirty_b]], adapter=adapter, pack_max_length=16, padding_token_idx=0)
        seq_ctx = out[0]["seq_ctx"]
        labels = out[0]["shifted_labels"]
        assert seq_ctx.pixel_values is None
        assert torch.all(labels == IGNORE_INDEX)
        assert seq_ctx.num_img_tokens == [[0]]
        assert seq_ctx.input_ids is not None and seq_ctx.input_ids.shape == (1, 16)


class TestPackVLInstancesTruncation:
    """截断后（did_truncate）视觉段切半检测与回退。"""

    def test_post_truncation_split_image_falls_back_to_placeholder(self) -> None:
        # 单样本 6 个图像占位符位于 5..10，pack_max_length=8 截断后只剩 3 个 -> 复查判脏并回退无损占位
        adapter = _SimpleMediaAdapter()
        big = _make_item("big", text_len=20, num_img_tokens=6, num_placeholders=6, placeholder_start=5, fill_value=3.0)
        orig_ids_len = len(big["input_ids"])
        orig_tokens = big["num_tokens"]

        out = pack_vl_instances([[big]], adapter=adapter, pack_max_length=8, padding_token_idx=0)
        seq_ctx = out[0]["seq_ctx"]
        assert seq_ctx.pixel_values is None
        assert torch.all(out[0]["shifted_labels"] == IGNORE_INDEX)
        assert seq_ctx.num_img_tokens == [[0]]
        # 仅截断发生时触发第 2 次校验；原调用方 dict 未被原地截断污染
        assert adapter.calls_by_tag["big"] == 2
        assert len(big["input_ids"]) == orig_ids_len and big["num_tokens"] == orig_tokens

        # pack_to_max_length=False 透传：不补齐到 pack_max_length
        out_unpadded = pack_vl_instances(
            [[big]],
            adapter=_SimpleMediaAdapter(),
            pack_max_length=8,
            padding_token_idx=0,
            pack_to_max_length=False,
        )
        assert out_unpadded[0]["seq_ctx"].pixel_values is None
        assert out_unpadded[0]["seq_ctx"].input_ids is not None
        assert out_unpadded[0]["seq_ctx"].input_ids.shape[-1] == 3  # 4 token 占位项去掉 shift 的最后 1 个

    def test_tail_drop_truncation_keeps_valid_survivors(self) -> None:
        # 前小后大 pack 超限时只从尾部丢完整样本，幸存视觉段未被切半 -> 复查保留幸存者媒体且不触发占位回退
        adapter = _SimpleMediaAdapter()
        small = _make_item("small", text_len=6, num_img_tokens=4, num_placeholders=4, fill_value=5.0)
        tail = _make_item("tail", text_len=12, num_img_tokens=4, num_placeholders=4, fill_value=88.0)

        out = pack_vl_instances([[small, tail]], adapter=adapter, pack_max_length=12, padding_token_idx=0)
        seq_ctx = out[0]["seq_ctx"]
        assert seq_ctx.pixel_values is not None
        assert seq_ctx.pixel_values.shape == (4, 6)
        assert torch.all(seq_ctx.pixel_values == 5.0)  # 只有 small 的媒体，无 tail 与占位回退
        assert torch.any(out[0]["shifted_labels"] != IGNORE_INDEX)  # small 的监督标签保留
        assert adapter.calls_by_tag["small"] == 2  # 截断后复查了幸存者
        assert adapter.calls_by_tag["tail"] == 1  # 尾部已丢的样本不再重复校验


MARKER_IMG = 7


class _MarkerMediaAdapter(_SimpleMediaAdapter):
    """Adapter validating via auxiliary `markers` tensor rather than input_ids, with truncate_item hook."""

    def __init__(self) -> None:
        super().__init__(media_dtype=torch.bfloat16)
        self.truncate_eff_lens: list[int] = []

    def truncate_item(self, item: Mapping[str, Any], effective_len: int) -> dict[str, Any]:
        self.truncate_eff_lens.append(effective_len)
        return {
            **item,
            "input_ids": item["input_ids"][:effective_len],
            "labels": item["labels"][:effective_len],
            "markers": item["markers"][:effective_len],
            "num_tokens": effective_len,
        }

    def is_valid_item(self, item: dict[str, Any]) -> bool:
        markers = item["markers"]
        marker_count = sum(1 for m in markers if m == MARKER_IMG)
        expected = sum(item.get("num_img_tokens", []))
        return len(markers) == len(item["input_ids"]) and marker_count == expected

    def no_loss_placeholder(self) -> dict[str, Any]:
        return {
            **super().no_loss_placeholder(),
            "markers": [0, 0, 0, 0],
        }

    def attach_media(self, seq_ctx: SequenceContext, items: list[dict[str, Any]]) -> SequenceContext:
        seq_ctx = super().attach_media(seq_ctx, items)
        markers = torch.cat([torch.tensor(it["markers"], dtype=torch.long).view(1, -1) for it in items], dim=-1)
        assert seq_ctx.input_ids is not None
        pad_len = seq_ctx.input_ids.shape[-1] - markers.shape[-1]
        assert pad_len == seq_ctx.num_padding, (markers.shape, pad_len, seq_ctx.num_padding)
        if pad_len > 0:
            markers = torch.nn.functional.pad(markers, (0, pad_len), value=0)
        seq_ctx.markers = markers  # type: ignore[attr-defined]
        return seq_ctx


class TestPackVLInstancesPostShiftReview:
    """review Fix 6 专项：post-shift [:, :-1] 末 token 丢弃与 truncate_item 序列字段截断。"""

    def test_image_span_at_max_length_minus_one_dropped_by_shift(self) -> None:
        # pack_max_length=8，item 长 9（截断到 8）或长 8（不溢出截断）：4 个视觉占位符在 4..7，索引 7 被 [:, :-1] 丢弃
        for text_len in (9, 8):
            adapter = _SimpleMediaAdapter()
            item = _make_item(
                f"edge_{text_len}",
                text_len=text_len,
                num_img_tokens=4,
                num_placeholders=4,
                placeholder_start=4,
                fill_value=6.0,
            )
            out = pack_vl_instances([[item]], adapter=adapter, pack_max_length=8, padding_token_idx=0)
            seq_ctx = out[0]["seq_ctx"]
            # 修复前：packed item input_ids[:8] 仍有 4 个占位符通过校验，但 seq_ctx 只含前 7 token（3 个占位符）且挂了 4 行媒体
            assert seq_ctx.pixel_values is None, f"text_len={text_len}: shifted-away visual token not caught"
            assert torch.all(out[0]["shifted_labels"] == IGNORE_INDEX)
            assert seq_ctx.num_img_tokens == [[0]]
            assert seq_ctx.input_ids is not None and seq_ctx.input_ids.shape[-1] == 8

    def test_truncate_item_slices_aux_markers_for_post_shift_check(self) -> None:
        # markers 视觉标记位于 3,4,5：eff_len = pack_max_length-1 = 5，truncate_item 切到 [:5] 后只剩 2 个 -> 判脏回退
        adapter = _MarkerMediaAdapter()
        item = {
            "input_ids": [10] * 7,
            "labels": [10] * 7,
            "markers": [0, 0, 0, MARKER_IMG, MARKER_IMG, MARKER_IMG, 0],
            "num_tokens": 7,
            "num_img_tokens": [3],
            "pixel_values": torch.full((3, 6), 4.0),
        }
        out = pack_vl_instances([[item]], adapter=adapter, pack_max_length=6, padding_token_idx=0)
        seq_ctx = out[0]["seq_ctx"]
        assert 5 in adapter.truncate_eff_lens  # effective_len = len(seq)-1 = 6-1 = 5 传给 truncate_item
        assert seq_ctx.pixel_values is None  # 因 markers 截断后只剩 2 个标记 != 3 被识别并回退
        assert torch.all(out[0]["shifted_labels"] == IGNORE_INDEX)
        markers = getattr(seq_ctx, "markers")
        assert seq_ctx.input_ids is not None
        assert markers.shape == seq_ctx.input_ids.shape
        assert int((markers == MARKER_IMG).sum().item()) == 0

        # 正控：若索引 5 是普通标记而视觉标记只在 3,4（num_img_tokens=2），截到 effective_len=5 后仍匹配 -> 保留并对齐
        ok_adapter = _MarkerMediaAdapter()
        ok_item = {
            **item,
            "markers": [0, 0, 0, MARKER_IMG, MARKER_IMG, 0, 0],
            "num_img_tokens": [2],
            "pixel_values": torch.full((2, 6), 4.0),
        }
        ok_out = pack_vl_instances([[ok_item]], adapter=ok_adapter, pack_max_length=6, padding_token_idx=0)
        ok_ctx = ok_out[0]["seq_ctx"]
        assert ok_ctx.pixel_values is not None and ok_ctx.pixel_values.shape == (2, 6)
        ok_markers = getattr(ok_ctx, "markers")
        assert ok_ctx.input_ids is not None
        assert ok_markers.shape == ok_ctx.input_ids.shape
        assert int((ok_markers == MARKER_IMG).sum().item()) == 2
        # 两个标记确实落在 seq_ctx 前 5 个有效 token 的索引 3 和 4 上
        assert int(ok_markers[0, 3].item()) == MARKER_IMG and int(ok_markers[0, 4].item()) == MARKER_IMG

    def test_broken_placeholder_raises_instead_of_looping(self) -> None:
        # 坏 adapter 的 no_loss_placeholder 自身不满足 is_valid_item：无论预检全脏还是 post-shift 丢光都立即抛 RuntimeError
        # 示例:
        #   placeholder 含 1 个图像 token 但 num_img_tokens=[0] -> is_valid_item=False
        #   改前: while True 反复回退占位死循环；改后: 第 1 次占位复查失败即抛 RuntimeError，且只生成 1 次占位
        class _BrokenPlaceholderAdapter(_SimpleMediaAdapter):
            def __init__(self) -> None:
                super().__init__()
                self.placeholder_calls = 0

            def no_loss_placeholder(self) -> dict[str, Any]:
                self.placeholder_calls += 1
                bad = super().no_loss_placeholder()
                bad["input_ids"] = [IMAGE_TOKEN_ID, 0, 0, 0]
                bad["num_img_tokens"] = [0]
                return bad

        # 路径 1：预检整包全脏直接回退占位，占位复查失败立即抛错
        adapter1 = _BrokenPlaceholderAdapter()
        dirty = _make_item("dirty", text_len=6, num_img_tokens=4, num_placeholders=1)
        with pytest.raises(RuntimeError, match="no_loss_placeholder"):
            pack_vl_instances([[dirty]], adapter=adapter1, pack_max_length=16, padding_token_idx=0)
        assert adapter1.placeholder_calls == 1

        # 路径 2：样本预检合法但 post-shift 丢末 token 后判脏，回退占位再失败也立即抛错
        adapter2 = _BrokenPlaceholderAdapter()
        edge = _make_item("edge", text_len=8, num_img_tokens=4, num_placeholders=4, placeholder_start=4)
        with pytest.raises(RuntimeError, match="no_loss_placeholder"):
            pack_vl_instances([[edge]], adapter=adapter2, pack_max_length=8, padding_token_idx=0)
        assert adapter2.placeholder_calls == 1


class TestPackVLInstancesMediaAttach:
    """媒体聚合与多 pack 独立性。"""

    def test_adapter_attaches_media_dtype_and_multiple_packs(self) -> None:
        # 两个 pack 各自独立聚合与 cast media_dtype，互不串扰
        adapter = _SimpleMediaAdapter(media_dtype=torch.float16)
        pack0 = [_make_item("p0a", 6, 2, 2, fill_value=1.0), _make_item("p0b", 6, 3, 3, fill_value=2.0)]
        pack1 = [_make_item("p1a", 6, 4, 4, fill_value=9.0)]

        out = pack_vl_instances([pack0, pack1], adapter=adapter, pack_max_length=32, padding_token_idx=0)
        assert len(out) == 2
        pv0 = out[0]["seq_ctx"].pixel_values
        pv1 = out[1]["seq_ctx"].pixel_values
        assert pv0 is not None and pv1 is not None
        assert pv0.dtype == torch.float16 and pv1.dtype == torch.float16
        assert pv0.shape == (5, 6) and torch.all(pv0[:2] == 1.0) and torch.all(pv0[2:] == 2.0)
        assert pv1.shape == (4, 6) and torch.all(pv1 == 9.0)
