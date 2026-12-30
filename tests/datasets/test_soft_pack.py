"""软打包的样本边界与计算代价。

TestSoftPacking
    test_backfill_then_reset: 回填受剩余容量约束，新包从触发换包的样本开始。
    test_exact_and_oversized: 恰好装满及连续超长样本保持独立边界。
    test_backfill_selects_multiple_samples: 多个可回填样本不能超出剩余容量。
"""

import numpy as np

from xtuner.v1.datasets.packing import get_pack_infos_by_expand_soft_split


class TestSoftPacking:
    """验证软打包的顺序、边界和每包代价。"""

    def test_backfill_then_reset(self) -> None:
        """长度 6 的包只剩 4 个位置，能补 2，不能再补 3。"""
        packs = get_pack_infos_by_expand_soft_split(
            [0, 1, 2, 3],
            dataset_id=1,
            num_tokens=np.array([3, 2, 9, 6]),
            proxy_attn_flops=np.array([10.0, 20.0, 30.0, 40.0]),
            pack_max_length=10,
            pack_workers=1,
            pack_extra_buffer_size=2,
        )
        assert packs == [
            {"dataset_id": 1, "indices": [3, 1], "longest": 60},
            {"dataset_id": 1, "indices": [2], "longest": 30},
            {"dataset_id": 1, "indices": [0], "longest": 10},
        ]

    def test_exact_and_oversized(self) -> None:
        """首两个样本各自超长，后两个恰好装满，最后一个单独成包。"""
        lengths = np.array([2, 4, 6, 11, 12], dtype=np.int32)
        packs = get_pack_infos_by_expand_soft_split(
            list(range(5)),
            dataset_id=0,
            num_tokens=lengths,
            proxy_attn_flops=lengths.astype(np.float64),
            pack_max_length=10,
            pack_workers=1,
            pack_extra_buffer_size=0,
        )
        assert [pack["indices"] for pack in packs] == [[4], [3], [2, 1], [0]]

    def test_backfill_selects_multiple_samples(self) -> None:
        """容量剩 2，三个长度为 1 的候选只能选两个，第三个留给下一包。"""
        lengths = np.array([1, 1, 1, 8, 2, 6])
        packs = get_pack_infos_by_expand_soft_split(
            list(range(6)),
            dataset_id=0,
            num_tokens=lengths,
            proxy_attn_flops=lengths.astype(np.float64),
            pack_max_length=10,
            pack_workers=1,
            pack_extra_buffer_size=3,
        )
        assert [pack["longest"] for pack in packs] == [10, 9]
        assert packs[0]["indices"][:2] == [5, 4]
        assert packs[1]["indices"][0] == 3
        assert sorted(packs[0]["indices"][2:] + packs[1]["indices"][1:]) == [0, 1, 2]
