"""RLDataPacker 索引装箱计划、跨 DP 均衡与蒸馏集成的公开行为测试。"""

import math
import random
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np

from xtuner.v1.data_proto.rl_data import RolloutState, count_mm_patches
from xtuner.v1.model import Qwen3Dense4BConfig
from xtuner.v1.rl.distillation import (
    DistillationConfig,
    DistillationTrainerAdapter,
    RolloutTeacherConfig,
    TrainTeacherConfig,
)
from xtuner.v1.rl.loss import DistillationLossConfig, GRPOLossConfig
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RLDataPacker, get_lpt_pack_infos, pack_capacity


def _greedy_reference_plan(
    lengths: list[int],
    pack_max_length: int,
    dp_size: int,
    optimizer_steps: int,
) -> list[list[list[list[int]]]]:
    """重构前行为的参考实现：controller greedy pack + DP-multiple 空 pack 填充 +
    interleaved ``[dp::dp]`` 分配 + worker 顺序 ``iters_per_step`` 重分组。"""
    packs: list[list[int]] = []
    current: list[int] = []
    current_len = 0
    for index, length in enumerate(lengths):
        if current_len + length <= pack_max_length:
            current.append(index)
            current_len += length
        else:
            if current:
                packs.append(current)
            current = [index]
            current_len = length
    if current:
        packs.append(current)

    pad_num = math.ceil(len(packs) / dp_size) * dp_size - len(packs)
    packs.extend([[] for _ in range(pad_num)])

    packs_per_dp = len(packs) // dp_size
    iters_per_step = max(1, math.ceil(packs_per_dp / optimizer_steps))
    actual_steps = math.ceil(packs_per_dp / iters_per_step)
    return [
        [packs[dp_rank::dp_size][step * iters_per_step : (step + 1) * iters_per_step] for step in range(actual_steps)]
        for dp_rank in range(dp_size)
    ]


@contextmanager
def _fixed_random_seed(seed: int = 0):
    rng_state = random.getstate()
    try:
        random.seed(seed)
        yield
    finally:
        random.setstate(rng_state)


def _assert_plan_invariants(
    test_case: unittest.TestCase,
    plan: list[list[list[list[int]]]],
    lengths: list[int],
    pack_max_length: int,
    optimizer_steps: int,
    *,
    padding: int | None = None,
    check_non_empty_steps: bool = False,
) -> None:
    """校验装箱计划的通用不变量：全覆盖无重复、不超容量、跨 DP 步数及每步 pack 数严格一致。"""
    all_packs = [pack for rank in plan for step in rank for pack in step]
    test_case.assertEqual(sorted(index for pack in all_packs for index in pack), list(range(len(lengths))))
    if padding is not None:
        test_case.assertEqual(padding, len(all_packs) * pack_max_length - sum(lengths))

    for rank in plan:
        test_case.assertGreaterEqual(len(rank), 1)
        test_case.assertLessEqual(len(rank), optimizer_steps)
        for packs in rank:
            for pack in packs:
                test_case.assertLessEqual(sum(lengths[index] for index in pack), pack_max_length)

    shapes = {tuple(map(len, rank)) for rank in plan}
    test_case.assertEqual(len(shapes), 1)
    num_steps = len(next(iter(shapes)))
    if check_non_empty_steps:
        test_case.assertTrue(all(any(pack for rank in plan for pack in rank[step]) for step in range(num_steps)))


def _teacher_repack_stats(
    plan: list[list[list[list[int]]]],
    lengths: list[int],
    teacher_ids: list[int],
    pack_max_length: int,
) -> tuple[int, int]:
    """用 TrainTeacherManager 同款 ``get_lpt_pack_infos`` 统计各 Teacher 逻辑包轮数与 dummy 数。"""
    total_rounds = 0
    total_dummies = 0
    for teacher_id in sorted(set(teacher_ids)):
        dp_counts = [
            sum(bool(b) for b in get_lpt_pack_infos(idxs, [lengths[i] for i in idxs], pack_max_length, 1, dp_size=1))
            if (idxs := [i for step in dp_plan for pack in step for i in pack if teacher_ids[i] == teacher_id])
            else 0
            for dp_plan in plan
        ]
        max_rounds = max(dp_counts)
        total_rounds += max_rounds
        total_dummies += sum(max_rounds - c for c in dp_counts)
    return total_rounds, total_dummies


class TestRLDataPacker(unittest.TestCase):
    """RLDataPacker 基础策略（legacy / greedy / balance / native / lpt）的通用契约测试。"""

    PACK_MAX_LENGTH = 32

    def _make_packer(
        self,
        world_size: int = 4,
        data_replicate_size: int = 1,
        optimizer_steps: int = 2,
        pack_strategy: str = "legacy",
        pack_seed: int | None = None,
    ) -> RLDataPacker:
        return RLDataPacker(
            pack_max_length=self.PACK_MAX_LENGTH,
            world_size=world_size,
            data_replicate_size=data_replicate_size,
            optimizer_steps=optimizer_steps,
            pack_strategy=pack_strategy,  # type: ignore[arg-type]
            pack_seed=pack_seed,
        )

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_legacy_matches_previous_schedule(self):
        # legacy 策略在多 pack 非整除场景下与重构前参考排布精确一致。
        lengths = [10, 8, 6, 30, 12, 4, 7, 20, 2, 9]
        packer = self._make_packer(world_size=4, optimizer_steps=2)

        plan, padding = packer.pack(lengths)

        self.assertEqual(plan, _greedy_reference_plan(lengths, self.PACK_MAX_LENGTH, dp_size=4, optimizer_steps=2))
        _assert_plan_invariants(self, plan, lengths, self.PACK_MAX_LENGTH, optimizer_steps=2, padding=padding)

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_legacy_regroups_when_packs_fewer_than_optimizer_steps(self):
        # packs_per_dp 小于 optimizer_steps 时按实际 pack 数收口训练步数。
        lengths = [32, 32, 32, 32]
        packer = self._make_packer(world_size=2, optimizer_steps=4)

        plan, padding = packer.pack(lengths)

        self.assertEqual(plan, _greedy_reference_plan(lengths, self.PACK_MAX_LENGTH, dp_size=2, optimizer_steps=4))
        self.assertEqual(len(plan[0]), 2)
        self.assertEqual(padding, 4 * self.PACK_MAX_LENGTH - sum(lengths))

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_single_pack_interleaves_across_dp(self):
        # 全部样本装入单个 pack 时，rank0 持有该包，其余 DP rank 补空 pack。
        lengths = [8, 4]
        packer = self._make_packer(world_size=4, optimizer_steps=1)

        plan, padding = packer.pack(lengths)

        self.assertEqual(plan, _greedy_reference_plan(lengths, self.PACK_MAX_LENGTH, dp_size=4, optimizer_steps=1))
        self.assertEqual(plan[0][0], [[0, 1]])
        self.assertEqual(plan[1][0], [[]])
        self.assertEqual(padding, 4 * self.PACK_MAX_LENGTH - sum(lengths))

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_data_replicate_size_divides_world(self):
        # world_size 按 data_replicate_size 整除得到 dp_size，各 replica 组共享计划。
        lengths = [10, 10, 10, 10, 10, 10]
        packer = self._make_packer(world_size=8, data_replicate_size=2, optimizer_steps=1)

        plan, _ = packer.pack(lengths)

        self.assertEqual(len(plan), 4)
        self.assertEqual(plan, _greedy_reference_plan(lengths, self.PACK_MAX_LENGTH, dp_size=4, optimizer_steps=1))

    def test_oversize_sample_raises(self):
        # 单样本超过 pack_max_length 时立即抛出 ValueError。
        packer = self._make_packer()

        with self.assertRaisesRegex(ValueError, "exceeds pack_max_length"):
            packer.pack([self.PACK_MAX_LENGTH + 1])

    def test_empty_lengths(self):
        # 空样本列表返回空计划与 0 padding。
        packer = self._make_packer()

        plan, padding = packer.pack([])

        self.assertEqual(plan, [])
        self.assertEqual(padding, 0)

    def test_shuffled_indices_use_matching_lengths(self):
        # legacy/greedy 非确定性打乱样本访问顺序时，不篡改原 lengths 且满足全部不变量。
        lengths = [2, 8, 8]
        for strategy in ("legacy", "greedy"):
            with self.subTest(strategy=strategy):
                packer = RLDataPacker(10, 2, 1, 2, pack_strategy=strategy)
                with (
                    patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", False),
                    patch(
                        "xtuner.v1.rl.trainer.pack.random.shuffle",
                        side_effect=lambda indices: indices.__setitem__(slice(None), [1, 2, 0]),
                    ),
                ):
                    plan, padding = packer.pack(lengths)
                packs = [pack for rank in plan for step in rank for pack in step]
                self.assertEqual(sorted(index for pack in packs for index in pack), [0, 1, 2])
                self.assertTrue(all(sum(lengths[i] for i in pack) <= 10 for pack in packs))
                self.assertEqual(padding, len(packs) * 10 - sum(lengths))
                self.assertEqual(lengths, [2, 8, 8])
                self.assertEqual(len({len(rank) for rank in plan}), 1)
                for step in range(len(plan[0])):
                    self.assertEqual(len({len(rank[step]) for rank in plan}), 1)

    def test_greedy_fills_gaps_from_sft_candidate_buffer(self):
        # greedy 通过候选缓冲把短样本填入剩余空隙，比 legacy 减少包数与 padding。
        lengths = [6, 7, 4]
        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
            legacy, old_padding = RLDataPacker(10, 1, 1, 1, pack_strategy="legacy").pack(lengths)
            greedy, new_padding = RLDataPacker(10, 1, 1, 1, pack_strategy="greedy").pack(lengths)
        self.assertEqual(legacy, [[[[0], [1], [2]]]])
        self.assertEqual(greedy, [[[[0, 2], [1]]]])
        self.assertEqual((old_padding, new_padding), (13, 3))

    def test_zero_buffer_keeps_sequential_pack_order(self):
        # pack_extra_buffer_size=0 时 greedy 关闭填隙，行为与 legacy 一致。
        lengths = [6, 7, 4]
        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
            legacy = RLDataPacker(10, 1, 1, 1, pack_strategy="legacy").pack(lengths)
            greedy = RLDataPacker(10, 1, 1, 1, pack_strategy="greedy", pack_extra_buffer_size=0).pack(lengths)
        self.assertEqual(legacy, greedy)

    def test_unknown_strategy_raises(self):
        # 未知 pack_strategy 构造即抛 ValueError。
        with self.assertRaisesRegex(ValueError, "Unknown packing strategy"):
            self._make_packer(pack_strategy="unknown")

    def test_legacy_matches_main_across_replica_and_step_layouts(self):
        # 遍历多组 DP/replica/step/样本数，确认 legacy 与重构前排布全量等价。
        for dp_size in (1, 2, 4):
            for replicas in (1, 2):
                for steps in (1, 2, 4):
                    for count in (1, 7, 17, 33):
                        lengths = [32] * count
                        with self.subTest(dp_size=dp_size, replicas=replicas, steps=steps, count=count):
                            packer = self._make_packer(
                                world_size=dp_size * replicas,
                                data_replicate_size=replicas,
                                optimizer_steps=steps,
                            )
                            with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
                                plan, _ = packer.pack(lengths)
                            self.assertEqual(plan, _greedy_reference_plan(lengths, 32, dp_size, steps))

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_greedy_interleaves_instead_of_contiguous_dp_blocks(self):
        # greedy 按跨 DP 交错分配 pack 而非连续切块。
        lengths = [32] * 12
        packer = self._make_packer(pack_strategy="greedy")

        plan, padding = packer.pack(lengths)

        self.assertEqual(plan, [[[[rank], [rank + 4]], [[rank + 8]]] for rank in range(4)])
        _assert_plan_invariants(self, plan, lengths, self.PACK_MAX_LENGTH, optimizer_steps=2, padding=padding)

    def test_balance_strategy_is_deterministic_and_invariants(self):
        # balance 策略在同一 pack_seed 下结果确定且满足全部不变量。
        lengths = [10, 8, 6, 30, 12, 4, 7, 20, 2, 9, 15, 3]
        first = self._make_packer(optimizer_steps=2, pack_strategy="balance", pack_seed=7)
        second = self._make_packer(optimizer_steps=2, pack_strategy="balance", pack_seed=7)

        plan, padding = first.pack(lengths)
        plan_again, _ = second.pack(lengths)

        self.assertEqual(plan, plan_again)
        _assert_plan_invariants(self, plan, lengths, self.PACK_MAX_LENGTH, optimizer_steps=2, padding=padding)

    def test_lpt_strategy_invariants(self):
        # 基础 LPT（无分组/副负载）满足不变量且总包数为 dp_size 整数倍。
        lengths = [10, 8, 6, 30, 12, 4, 7, 20, 2, 9, 15, 3]
        packer = self._make_packer(world_size=2, optimizer_steps=2, pack_strategy="lpt")

        plan, padding = packer.pack(lengths)

        _assert_plan_invariants(self, plan, lengths, self.PACK_MAX_LENGTH, optimizer_steps=2, padding=padding)
        self.assertEqual(sum(len(packs) for rank in plan for packs in rank) % 2, 0)

    def test_native_strategy_invariants(self):
        # native 策略满足基础装箱不变量与 padding 统计。
        lengths = [10, 8, 6, 30, 12, 4, 7]
        packer = self._make_packer(world_size=4, optimizer_steps=1, pack_strategy="native")

        plan, padding = packer.pack(lengths)

        _assert_plan_invariants(self, plan, lengths, self.PACK_MAX_LENGTH, optimizer_steps=1, padding=padding)

    def test_native_negative_slots_become_empty_packs(self):
        # native 样本数不能被 dp_size 整除时，负数占位槽位移除后转为空 pack。
        lengths = [8, 8, 8, 8, 8, 8, 8]
        packer = self._make_packer(world_size=4, optimizer_steps=1, pack_strategy="native")

        plan, padding = packer.pack(lengths)

        seen = [index for rank in plan for step in rank for pack in step for index in pack]
        self.assertEqual(sorted(seen), list(range(7)))
        self.assertGreaterEqual(padding, 4 * self.PACK_MAX_LENGTH - sum(lengths))


class TestBalancedLPTPacker(unittest.TestCase):
    """LPT 多分组（Teacher）与副负载（多模态视觉 patch）跨 DP 均衡与回归测试。"""

    def _assert_balanced(
        self,
        cap: int,
        dp: int,
        steps: int,
        lengths: list[int],
        *,
        teacher_indices: list[int] | None = None,
        mm_patch_counts: list[int] | None = None,
        deterministic: bool = True,
        check_non_empty_steps: bool = True,
    ) -> tuple[list[list[list[list[int]]]], list[list[list[list[int]]]], int, int]:
        packer = RLDataPacker(cap, dp, 1, steps, pack_strategy="lpt")
        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", deterministic):
            base_plan, base_pad = packer.pack(lengths)
            plan, pad = packer.pack(lengths, teacher_indices=teacher_indices, mm_patch_counts=mm_patch_counts)
        _assert_plan_invariants(
            self, plan, lengths, cap, steps, padding=pad, check_non_empty_steps=check_non_empty_steps
        )
        is_multi_teacher = dp > 1 and teacher_indices is not None and len(set(teacher_indices)) > 1
        if not is_multi_teacher:
            self.assertLessEqual(pad, base_pad)
        return plan, base_plan, pad, base_pad

    def test_asymmetric_multi_teacher_reduces_teacher_dummies(self):
        # 非对称多 Teacher 降 dummy，且等负载同 key pack 不会在确定性/非确定性下永久锁死单一 Teacher 分层。
        cases = [
            (10, 2, 1, [8, 7, 6, 4], [1, 0, 1, 0]),
            (32, 4, 2, [30, 29, 28, 27, 26, 25, 24, 23, 18, 17, 16, 15], [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 2, 2]),
        ]
        for cap, dp, steps, lengths, teacher_indices in cases:
            with self.subTest(cap=cap, dp=dp):
                new_plan, old_plan, _, _ = self._assert_balanced(
                    cap, dp, steps, lengths, teacher_indices=teacher_indices
                )
                old_rounds, old_dummies = _teacher_repack_stats(old_plan, lengths, teacher_indices, cap)
                new_rounds, new_dummies = _teacher_repack_stats(new_plan, lengths, teacher_indices, cap)
                self.assertGreaterEqual(old_dummies, 4)
                self.assertEqual(new_dummies, 0)
                self.assertLess(new_rounds, old_rounds)

        # 等负载 Teacher Tie 混合回归：确定性下按 rank 错位混排，非确定性下不再锁死 AA/BB。
        tie_lengths, tie_gids = [10] * 4, [0, 1, 0, 1]
        det_plan, _, _, _ = self._assert_balanced(10, 2, 2, tie_lengths, teacher_indices=tie_gids)
        for step in range(2):
            self.assertEqual({tie_gids[i] for rank in det_plan for pk in rank[step] for i in pk}, {0, 1})

        with _fixed_random_seed(0):
            mixed_seen = False
            for _ in range(10):
                plan, _, _, _ = self._assert_balanced(
                    10, 2, 2, tie_lengths, teacher_indices=tie_gids, deterministic=False
                )
                if all({tie_gids[i] for rank in plan for pk in rank[s] for i in pk} == {0, 1} for s in range(2)):
                    mixed_seen = True
            self.assertTrue(mixed_seen)

    def test_multi_teacher_direct_and_pure_mm_zero_inflation(self):
        # 多 Teacher+视觉直通路径即使局部 LPT 比全局 LPT 每 DP 多 1 包，仍稳定降低 Teacher 轮数与 dummy；
        # 纯多模态蛇形路径保持零包数膨胀且均衡视觉副负载。
        mt_lengths = [16, 4, 5, 6, 14, 6, 16, 14, 10, 13, 5, 10]
        mt_gids = [1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 1]
        mt_aux = [0, 100, 0, 0, 100, 0, 0, 100, 0, 0, 100, 100]
        mt_plan, mt_base, mt_pad, mt_base_pad = self._assert_balanced(
            16, 4, 1, mt_lengths, teacher_indices=mt_gids, mm_patch_counts=mt_aux
        )
        self.assertEqual((mt_pad - mt_base_pad) // 16, 4)
        base_rounds, base_dummies = _teacher_repack_stats(mt_base, mt_lengths, mt_gids, 16)
        new_rounds, new_dummies = _teacher_repack_stats(mt_plan, mt_lengths, mt_gids, 16)
        self.assertLess(new_rounds, base_rounds)
        self.assertLess(new_dummies, base_dummies)
        self.assertEqual(new_dummies, 0)

        # 纯多模态路径：零包数膨胀且蛇形配对使各 DP 副负载极差 <= 50
        mm_lengths, aux = [10] * 8, [400, 350, 300, 250, 100, 50, 0, 0]
        mm_plan, _, mm_pad, base_mm_pad = self._assert_balanced(10, 4, 2, mm_lengths, mm_patch_counts=aux)
        self.assertEqual(mm_pad, base_mm_pad)
        dp_aux = [sum(aux[i] for s in r for p in s for i in p) for r in mm_plan]
        self.assertLessEqual(max(dp_aux) - min(dp_aux), 50)

    def test_counterexamples_and_random_alignment(self):
        # 覆盖历史 P0 反例与固定随机种子组合，断言跨 DP/step 严格对齐、无全局空 step，且非多 Teacher 路径零包数膨胀。
        rng = random.Random(20261218)
        trials: list[tuple[int, int, int, list[int], list[int] | None, list[int] | None, bool]] = [
            (
                100,
                2,
                2,
                [80, 40, 10, 20, 60, 70, 60, 60, 90, 30, 50],
                None,
                [24, 16, 20, 4, 12, 20, 0, 24, 12, 20, 4],
                True,
            ),
            (8, 2, 1, [2, 2, 1, 4, 4, 4, 6, 8, 1, 1], None, [5, 1, 8, 8, 1, 13, 0, 2, 8, 13], True),
            (
                64,
                3,
                2,
                [55, 51, 48, 44, 39, 37, 33, 31, 29, 25, 22, 19, 17, 15, 13, 11, 9, 7, 5, 3],
                [0, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1],
                [120, 0, 80, 60, 0, 100, 40, 0, 90, 30, 0, 70, 20, 0, 50, 10, 0, 40, 0, 15],
                True,
            ),
        ]
        for trial in range(20):
            dp, steps, cap, n = rng.randint(1, 4), rng.randint(1, 3), rng.choice([8, 16, 32, 64]), rng.randint(1, 32)
            ng = rng.choice([0, 1, 2, 3, 4])
            trials.append(
                (
                    cap,
                    dp,
                    steps,
                    [rng.randint(1, cap) for _ in range(n)],
                    [rng.randrange(ng) for _ in range(n)] if ng else None,
                    [rng.choice([0, 0, 5, 13, 40, 100]) for _ in range(n)] if rng.choice([False, True]) else None,
                    trial % 2 == 0,
                )
            )
        with _fixed_random_seed(20261218):
            for cap, dp, steps, lengths, gids, aux, deterministic in trials:
                balanced = dp > 1 and ((gids is not None and len(set(gids)) > 1) or bool(aux and any(aux)))
                self._assert_balanced(
                    cap,
                    dp,
                    steps,
                    lengths,
                    teacher_indices=gids,
                    mm_patch_counts=aux,
                    deterministic=deterministic,
                    check_non_empty_steps=balanced,
                )

    def test_interleaved_steps_and_nondeterministic_alignment(self):
        # 覆盖偶数/奇数宽度跨 DP 视觉槽位对齐、非确定性共享洗牌跨 DP 同步，及单槽稀疏带图包步间分散。
        def assert_slot_aligned(plan, aux):
            for s in range(len(plan[0])):
                for slot in range(len(plan[0][s])):
                    self.assertEqual(len({sum(aux[i] for i in rank[s][slot]) for rank in plan}), 1)

        cases = [
            (10, 4, 2, [10] * 16, [100] * 8 + [0] * 8, True),
            (10, 2, 2, [10] * 6, [100, 100, 50, 50, 0, 0], False),
        ]
        for cap, dp, steps, lengths, aux, expect_mixed in cases:
            plan, _, _, _ = self._assert_balanced(cap, dp, steps, lengths, mm_patch_counts=aux)
            assert_slot_aligned(plan, aux)
            if expect_mixed:
                for s in range(steps):
                    self.assertEqual({sum(aux[i] for i in p) for p in plan[0][s]}, {0, 100})

        sparse_aux = [100, 0, 100, 0]
        sparse_plan, _, _, _ = self._assert_balanced(128, 2, 2, [128] * 4, mm_patch_counts=sparse_aux)
        step_mm = [
            sum(1 for rank in sparse_plan for pack in rank[s] if any(sparse_aux[i] > 0 for i in pack))
            for s in range(2)
        ]
        self.assertEqual(step_mm, [1, 1])

        with _fixed_random_seed(0):
            lengths, aux = [10] * 16, [100] * 8 + [0] * 8
            plan, _, _, _ = self._assert_balanced(10, 4, 2, lengths, mm_patch_counts=aux, deterministic=False)
            assert_slot_aligned(plan, aux)

    def test_spread_sparse_mm_across_steps(self):
        # 稀疏带图包跨 optimizer_step 受控分散：均衡各 step 视觉包数、守恒各 DP 总视觉负载，且不破坏无 0-MM step 对齐。
        def step_mm_counts(plan, aux):
            return [
                sum(1 for rank in plan for pack in rank[s] if any(aux[i] > 0 for i in pack))
                for s in range(len(plan[0]))
            ]

        # 1) 类 mopd_1218 场景（DP=8, steps=4, 32 包下 8/16 个带图包，确定性与非确定性）
        with _fixed_random_seed(0):
            for num_mm in (8, 16):
                lengths, aux = [10] * 32, [100] * num_mm + [0] * (32 - num_mm)
                for deterministic in (True, False):
                    plan, _, _, _ = self._assert_balanced(
                        10, 8, 4, lengths, mm_patch_counts=aux, deterministic=deterministic
                    )
                    counts = step_mm_counts(plan, aux)
                    self.assertGreaterEqual(min(counts), 1)
                    self.assertLessEqual(max(counts) - min(counts), 1)
                    self.assertEqual(
                        [sum(aux[i] for s in r for p in s for i in p) for r in plan], [num_mm // 8 * 100] * 8
                    )

        # 2) total_mm < num_steps：尽可能分散至 [0, 0, 1, 1]
        few_aux = [100, 100] + [0] * 14
        few_plan, _, _, _ = self._assert_balanced(10, 4, 4, [10] * 16, mm_patch_counts=few_aux)
        self.assertEqual(sorted(step_mm_counts(few_plan, few_aux)), [0, 0, 1, 1])

        # 3) 多 Teacher + 稀疏 MM + 含空包 []：Teacher repack 与无分散一致、无全局空 step 且带图包分散
        mt_lengths = [16] * 10
        mt_gids = [0] * 6 + [1] * 4
        mt_aux = [100] * 4 + [0] * 6
        packer = RLDataPacker(16, 4, 1, 3, pack_strategy="lpt")
        with (
            patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True),
            patch.object(packer, "_spread_sparse_mm_across_steps", return_value=None),
        ):
            unspread_plan, _ = packer.pack(mt_lengths, teacher_indices=mt_gids, mm_patch_counts=mt_aux)
        mt_plan, _, _, _ = self._assert_balanced(16, 4, 3, mt_lengths, teacher_indices=mt_gids, mm_patch_counts=mt_aux)
        self.assertTrue(any(not pack for rank in mt_plan for step in rank for pack in step))
        self.assertEqual(
            _teacher_repack_stats(mt_plan, mt_lengths, mt_gids, 16),
            _teacher_repack_stats(unspread_plan, mt_lengths, mt_gids, 16),
        )
        mt_counts = step_mm_counts(mt_plan, mt_aux)
        self.assertGreaterEqual(min(mt_counts), 1)
        self.assertLessEqual(max(mt_counts) - min(mt_counts), 1)

        # 4) 无 0-MM step 时不触发分散，即使 step 间带图包数不等也保持原有 slot 对齐
        dense_aux = [100] * 12 + [0] * 4
        dense_plan, _, _, _ = self._assert_balanced(10, 4, 2, [10] * 16, mm_patch_counts=dense_aux)
        self.assertEqual(step_mm_counts(dense_plan, dense_aux), [8, 4])
        for s in range(2):
            for slot in range(len(dense_plan[0][s])):
                self.assertEqual(len({sum(dense_aux[i] for i in rank[s][slot]) for rank in dense_plan}), 1)

    def test_sparse_steps_drop_globally_empty_steps(self):
        # 稀疏 batch 跨 DP 同步剔除全局空 step，零包数膨胀且保留全部样本。
        with _fixed_random_seed(0):
            for dp, steps, lengths, gids, aux in (
                (4, 2, [8, 6], [0, 1], [32, 0]),
                (2, 2, [8], None, [1]),
                (4, 3, [8, 8], [0, 1], None),
                (8, 4, [10] * 8, None, [1] * 8),
            ):
                for deterministic in (True, False):
                    self._assert_balanced(
                        16, dp, steps, lengths, teacher_indices=gids, mm_patch_counts=aux, deterministic=deterministic
                    )

    def test_invalid_balance_args_raise(self):
        # 长度不匹配或负数 mm_patch_counts 抛出 ValueError。
        packer = RLDataPacker(16, 2, 1, 1, pack_strategy="lpt")
        with self.assertRaisesRegex(ValueError, "teacher_indices"):
            packer.pack([8, 8], teacher_indices=[0])
        for bad_patches in ([10], [-1, 0]):
            with self.assertRaisesRegex(ValueError, "mm_patch_counts"):
                packer.pack([8, 8], mm_patch_counts=bad_patches)


class TestMultimodalPatchCount(unittest.TestCase):
    """``count_mm_patches`` 解析 ``MultimodalInfo`` 视觉负载的契约测试。"""

    def test_counts_grids_fallback_and_validation(self):
        # 表驱动覆盖纯文本、多图/视频 grid、grid 优先级、空 grid 回退与像素 ref 隔离。
        class _ForbiddenPixelRef:
            def __array__(self, *args, **kwargs):
                raise AssertionError("pixel payload must never be materialized")

            def __bool__(self):
                raise AssertionError("pixel payload must never be inspected")

        valid_cases = [
            (None, 0),
            ({}, 0),
            (
                {
                    "pixel_values": _ForbiddenPixelRef(),
                    "pixel_values_videos": _ForbiddenPixelRef(),
                    "image_grid_thw": np.array([[1, 14, 14], [1, 10, 10]], dtype=np.int64),
                    "video_grid_thw": np.array([[4, 8, 8]], dtype=np.int64),
                },
                552,
            ),
            ({"image_grid_thw": np.array([[1, 2, 3]], dtype=np.int64), "num_img_tokens": [999]}, 6),
            ({"image_grid_thw": np.array([[1, 2**32, 2**32]], dtype=np.int64)}, 2**64),
            ({"image_grid_thw": np.empty((0, 3), dtype=np.int64), "num_img_tokens": [32, 64]}, 96),
            ({"num_img_tokens": [np.int64(32), np.int64(64)]}, 96),
            ({"num_img_tokens": np.array([32, 64], dtype=np.int64)}, 96),
            ({"num_img_tokens": [-10, 3]}, 0),
        ]
        for mm_info, expected in valid_cases:
            res = count_mm_patches(mm_info)  # type: ignore[arg-type]
            self.assertIs(type(res), int)
            self.assertEqual(res, expected)

        with self.assertRaises(ValueError):
            count_mm_patches({"image_grid_thw": np.array([[1, 4]], dtype=np.int64)})  # type: ignore[arg-type]


class TestDistillationPackingIntegration(unittest.TestCase):
    """``DistillationTrainerAdapter`` 与 ``TrainingController.fit`` 的装箱集成测试。"""

    @staticmethod
    def _state(n: int, src: str | None = None, mm: dict | None = None, sid: int | None = None, rid: int = 0):
        state = RolloutState(
            message=[],
            session_id=sid,
            rollout_id=rid,
            prompt_ids=[1],
            reward={"score": 1.0},
            mm_info=mm,  # type: ignore[arg-type]
            extra_fields={"origin_data_source": src} if src is not None else {},
        )
        state.set_training_fields(input_ids=[1] * (n + 1), labels=[1] * (n + 1), logprobs=None)
        return state

    @staticmethod
    def _adapter(names: list[str], *, train: bool = True) -> DistillationTrainerAdapter:
        teachers: list[RolloutTeacherConfig | TrainTeacherConfig] = (
            [TrainTeacherConfig(name=n, model_path=f"/tmp/{n}", model_cfg=Qwen3Dense4BConfig()) for n in names]
            if train
            else [RolloutTeacherConfig(name=n, endpoints=[f"http://127.0.0.1:800{i}"]) for i, n in enumerate(names)]
        )
        return DistillationTrainerAdapter(
            DistillationConfig(
                loss_config=DistillationLossConfig(policy_loss_cfg={"loss_type": "vanilla"}),
                teachers=teachers,
                data_source_teacher_map={f"src_{n}": n for n in names},
            )
        )

    @staticmethod
    def _fit(
        states: list[RolloutState],
        *,
        workers_n: int,
        rep: int = 1,
        cap: int = 32,
        steps: int = 1,
        strategy: str = "lpt",
        reduction: str = "token",
        distillation: DistillationTrainerAdapter | None = None,
    ):
        workers: list[Any] = [MagicMock() for _ in range(workers_n)]
        workers[0].get_worker_cfg.remote.return_value = SimpleNamespace(
            optimizer_steps=steps,
            pack_strategy=strategy,
            pack_seed=None,
            pack_extra_buffer_size=0,
            pack_align=None,
            pack_order="plan",
            loss_cfg=GRPOLossConfig(policy_loss_cfg={"loss_type": "vanilla"}, loss_reduction=reduction),  # type: ignore[arg-type]
        )
        workers[0].get_data_replicate_size.remote.return_value = rep
        for w in workers:
            w.actor_fit.remote.return_value = {}
        with (
            patch("ray.get", side_effect=lambda v, timeout=None: v),
            patch("ray.put", side_effect=lambda v: v),
            patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True),
        ):
            TrainingController(workers, distillation=distillation).fit([states], pack_max_length=cap, rollout_idx=1)
        return [w.load_train_batch.remote.call_args.args[1] for w in workers[::rep]]

    def test_train_teacher_indices_only_active_for_multi_teacher(self):
        # 无蒸馏、仅 Rollout Teacher 或单 Train Teacher 均返回 None 且不校验 origin_data_source；多 Train Teacher 返回索引。
        missing = [self._state(8)]
        self.assertIsNone(DistillationTrainerAdapter(None).train_teacher_indices(missing))
        self.assertIsNone(self._adapter(["t0", "t1"], train=False).train_teacher_indices(missing))
        self.assertIsNone(self._adapter(["t0"]).train_teacher_indices(missing))
        states = [self._state(8, src, rid=i) for i, src in enumerate(["src_t1", "src_t0", "src_t1"])]
        multi = self._adapter(["t0", "t1"])
        self.assertEqual(multi.train_teacher_indices(states), [1, 0, 1])
        with self.assertRaisesRegex(KeyError, "unknown_src.*rollout_id=7"):
            multi.train_teacher_indices([self._state(8, "unknown_src", rid=7)])

    def test_controller_fit_balances_and_gates_bypass(self):
        # 经公开 TrainingController.fit() 验证多 Teacher+视觉均衡、非 LPT/单 DP 旁路，以及 sample 多步保护不拆散 Trial。
        multi = self._adapter(["t0", "t1"])
        mm_100 = {"image_grid_thw": np.array([[1, 10, 10]], dtype=np.int64)}

        # 1) 6 样本贯穿场景：4 个 DP rank 各分摊 100 patches、均含 Teacher 0，且 Teacher 1 跨 2 个 DP 均摊
        specs = [(20, "src_t0", None)] * 2 + [(10, "src_t0", mm_100)] * 2 + [(10, "src_t1", mm_100)] * 2
        states = [self._state(n, src, mm, rid=i) for i, (n, src, mm) in enumerate(specs)]
        plans = self._fit(states, workers_n=4, distillation=multi)
        self.assertEqual(
            [sum(count_mm_patches(states[i].mm_info) for i in p.global_indices) for p in plans], [100] * 4
        )
        dp_sources = [{states[i].extra_fields["origin_data_source"] for i in p.global_indices} for p in plans]
        self.assertTrue(all("src_t0" in sources for sources in dp_sources))
        self.assertEqual(sum("src_t1" in sources for sources in dp_sources), 2)

        # 2) 非 LPT 与 dp_size=1 均在 Controller 规划阶段旁路（不调用 Teacher 路由，计划与无蒸馏等价）
        valid_two = [self._state(8, "src_t0", rid=0), self._state(8, "src_t1", rid=1)]
        with patch.object(multi, "train_teacher_indices", side_effect=AssertionError("must bypass")):
            self.assertEqual(
                self._fit(valid_two, workers_n=2, strategy="legacy", distillation=multi),
                self._fit(valid_two, workers_n=2, strategy="legacy"),
            )
            self.assertEqual(
                self._fit(valid_two, workers_n=2, rep=2, strategy="lpt", distillation=multi),
                self._fit(valid_two, workers_n=2, rep=2, strategy="lpt"),
            )

        # 3) loss_reduction="sample" 且 optimizer_steps > 1 时旁路新均衡调度（不引入相对基线的新回归）
        trials = [
            self._state(128, src="src_t0", mm=mm, sid=sid, rid=i)
            for i, (sid, mm) in enumerate([(0, mm_100), (0, None), (1, mm_100), (1, None)])
        ]
        with patch.object(multi, "train_teacher_indices", side_effect=AssertionError("must bypass")):
            self._fit(trials, workers_n=2, cap=128, steps=2, reduction="sample", distillation=multi)


class TestPackAlignAndOrder(unittest.TestCase):
    PACK_MAX_LENGTH = 32

    def _make_packer(self, **overrides: object) -> RLDataPacker:
        options: dict[str, object] = {
            "pack_max_length": self.PACK_MAX_LENGTH,
            "world_size": 2,
            "data_replicate_size": 1,
            "optimizer_steps": 1,
            "pack_strategy": "legacy",
        }
        return RLDataPacker(**{**options, **overrides})  # type: ignore[arg-type]

    def test_pack_capacity(self) -> None:
        # 行为:pack 容量按对齐取能容纳真实 token 的最小倍数,空 pack 取一个倍数。
        self.assertEqual(pack_capacity(0, 32, None), 32)
        self.assertEqual(pack_capacity(13, 32, None), 32)
        self.assertEqual(pack_capacity(0, 32, 8), 8)
        self.assertEqual(pack_capacity(1, 32, 8), 8)
        self.assertEqual(pack_capacity(13, 32, 8), 16)
        self.assertEqual(pack_capacity(32, 32, 8), 32)

    def test_pack_align_must_divide_pack_max_length(self) -> None:
        # 行为:对齐必须为正且整除 pack_max_length。
        for pack_align in (0, -8, 7):
            with self.subTest(pack_align=pack_align), self.assertRaisesRegex(ValueError, "pack_align"):
                self._make_packer(pack_align=pack_align)

    def test_unknown_pack_order_raises(self) -> None:
        # 行为:未知的 pack 顺序立即报错。
        with self.assertRaisesRegex(ValueError, "pack order"):
            self._make_packer(pack_order="shortest_first")  # type: ignore[arg-type]

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_pack_align_counts_each_pack_at_its_own_capacity(self) -> None:
        # Greedy packs: [16, 7] -> 23, [30] -> 30, [8, 8, 8, 7] -> 31, [10, 8, 6] -> 24. They are dealt
        # one at a time to the two DP ranks, so rank 0 holds the first and third, rank 1 the rest.
        lengths = [16, 7, 30, 8, 8, 8, 7, 10, 8, 6]

        plan, padding = self._make_packer(pack_align=8).pack(lengths)

        packs = [pack for rank in plan for step in rank for pack in step]
        self.assertEqual([[lengths[i] for i in pack] for pack in packs], [[16, 7], [8, 8, 8, 7], [30], [10, 8, 6]])
        self.assertEqual(padding, 24 + 32 + 32 + 24 - sum(lengths))
        self.assertEqual(plan, self._make_packer().pack(lengths)[0])
        self.assertEqual(self._make_packer().pack(lengths)[1], 4 * self.PACK_MAX_LENGTH - sum(lengths))

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_pack_align_empty_pack_takes_one_multiple(self) -> None:
        # 行为:空调度 slot 按一个对齐倍数计 padding,而非整段 pack_max_length。
        # Five packs of 24, 30, 23, 23 and 31 tokens; the sixth slot is empty.
        lengths = [10, 8, 6, 30, 16, 7, 12, 4, 7, 20, 2, 9]

        plan, padding = self._make_packer(pack_align=8).pack(lengths)

        self.assertEqual(plan[1][0][-1], [])
        self.assertEqual(padding, 24 + 32 + 24 + 24 + 32 + 8 - sum(lengths))

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_pack_plan_metrics_use_aligned_capacity(self) -> None:
        # 行为:plan() 统计与 pack() 对齐后的 padding 一致,效率按对齐后总 token 计算。
        lengths = [16, 7, 30, 8, 8, 8, 7, 10, 8, 6]
        packer = self._make_packer(pack_align=8, pack_order="longest_first")

        plan = packer.plan(lengths)

        _, padding = packer.pack(lengths)
        self.assertEqual(plan.metrics["packing/padding_tokens"], float(padding))
        self.assertEqual(plan.metrics["packing/real_tokens"], float(sum(lengths)))
        self.assertAlmostEqual(plan.metrics["packing/efficiency"], sum(lengths) / (sum(lengths) + padding))

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_longest_first_runs_the_padded_longest_packs_first(self) -> None:
        # 行为:longest_first 按对齐后长度降序排同一 step 内的 pack,不改变样本归属。
        lengths = [16, 7, 30, 8, 8, 8, 7, 10, 8, 6]
        dealt = [[[[0, 1], [3, 4, 5, 6]]], [[[2], [7, 8, 9]]]]

        plan, padding = self._make_packer(pack_align=8, pack_order="longest_first").pack(lengths)

        # Rank 0's second pack pads to 32 against 24, so it moves to the first slot.
        self.assertEqual(plan, [[[[3, 4, 5, 6], [0, 1]]], [[[2], [7, 8, 9]]]])
        self.assertEqual(self._make_packer(pack_align=8).pack(lengths)[0], dealt)
        self.assertEqual(padding, self._make_packer(pack_align=8).pack(lengths)[1])

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_longest_first_breaks_ties_by_attention_cost(self) -> None:
        # 行为:对齐后长度相同的 pack 按样本长度平方和(注意力开销)降序。
        # Every pack pads to 32; the squared sample lengths order [20, 2, 9] > [16, 7] > [10, 8, 6].
        lengths = [10, 8, 6, 30, 16, 7, 12, 4, 7, 20, 2, 9]

        plan, padding = self._make_packer(pack_order="longest_first").pack(lengths)

        self.assertEqual(plan, [[[[9, 10, 11], [4, 5], [0, 1, 2]]], [[[3], [6, 7, 8], []]]])
        self.assertEqual(padding, 6 * self.PACK_MAX_LENGTH - sum(lengths))


if __name__ == "__main__":
    unittest.main()
