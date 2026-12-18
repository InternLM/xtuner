"""RLDataPacker 索引装箱计划、跨 DP 均衡与蒸馏集成的公开行为测试。

测试覆盖：
- TestRLDataPacker: 基础策略（legacy / greedy / balance / native / lpt）契约与不变量。
  - test_legacy_matches_previous_schedule: legacy 与重构前 greedy + interleaved 排布完全等价。
  - test_legacy_regroups_when_packs_fewer_than_optimizer_steps: pack 少于 optimizer_steps 时按实际步数收口。
  - test_single_pack_interleaves_across_dp: 单 pack 跨 DP 交错并由其余 rank 补空 pack。
  - test_data_replicate_size_divides_world: data_replicate_size 切分 world_size 生成 DP 计划。
  - test_oversize_sample_raises: 单样本超 pack_max_length 报 ValueError。
  - test_empty_lengths: 空输入返回空计划与 0 padding。
  - test_shuffled_indices_use_matching_lengths: 非确定性打乱样本顺序时长度与下标保持对应。
  - test_greedy_fills_gaps_from_sft_candidate_buffer: greedy 利用候选缓冲填补空隙减少 padding。
  - test_zero_buffer_keeps_sequential_pack_order: 候选缓冲为 0 时 greedy 退化为顺序装箱。
  - test_unknown_strategy_raises: 未知 pack_strategy 报 ValueError。
  - test_legacy_matches_main_across_replica_and_step_layouts: 多组 DP/replica/step 组合下 legacy 精确等价。
  - test_greedy_interleaves_instead_of_contiguous_dp_blocks: greedy 采用跨 DP 交错分配而非连续切块。
  - test_balance_strategy_is_deterministic_and_invariants: balance 同 seed 确定性且满足不变量。
  - test_lpt_strategy_invariants: 基础 LPT 满足不变量与 DP 整除约束。
  - test_native_strategy_invariants: native 策略满足全部基础不变量。
  - test_native_negative_slots_become_empty_packs: native 负数占位槽位转为合法空 pack。
- TestBalancedLPTPacker: 多分组（Teacher）与副负载（多模态视觉 patch）均衡 LPT 行为与回归。
  - test_asymmetric_multi_teacher_reduces_teacher_dummies: 非对称多 Teacher 用真实 LPT 核对 dummy 显著下降/归零。
  - test_cross_teacher_aux_load_avoids_dp_skew: 跨 Teacher 视觉负载全局累计，避免单 DP 偏斜。
  - test_aux_only_preserves_global_pack_count_and_balances_dp: 纯多模态旁路零 Student pack 膨胀且跨 DP 蛇形均衡。
  - test_p0_counterexamples_and_random_dp_step_alignment: 历史 P0 反例与 500 轮随机压测断言跨 DP/step 严格对齐。
  - test_interleaved_steps_avoid_stratification_and_align_nondeterministic: 多步交错消灭分层且非确定性模式保持跨 DP 槽位同步。
  - test_boundary_and_validation_guards: dp_size=1 旁路、空 DP、长度不匹配与非法 aux_loads 校验。
- TestMultimodalPatchCount: ``count_mm_patches`` 对真实 ``MultimodalInfo`` 结构的计数契约。
  - test_counts_grids_tensors_fallback_and_ignores_pixel_refs: 覆盖纯文本、多图/视频 grid、Tensor/list、不触碰像素 ref 与 fallback/校验。
- TestDistillationPackingIntegration: ``DistillationTrainerAdapter`` 与 ``TrainingController`` 装箱透传契约。
  - test_train_teacher_indices_only_active_for_multi_teacher: 仅多 Train Teacher 启用时返回索引列表，单/无 Teacher 零开销旁路。
  - test_controller_build_pack_plan_gates_by_strategy_and_dp: 非 LPT、单 DP 与单 Teacher 旁路，多 Teacher LPT 透传均衡参数。
"""

import math
import random
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from xtuner.v1.data_proto.rl_data import RolloutState, count_mm_patches
from xtuner.v1.model import Qwen3Dense4BConfig
from xtuner.v1.rl.distillation import (
    DistillationConfig,
    DistillationTrainerAdapter,
    RolloutTeacherConfig,
    TrainTeacherConfig,
)
from xtuner.v1.rl.loss import DistillationLossConfig
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.pack import RLDataPacker, get_lpt_pack_infos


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


def _assert_plan_invariants(
    test_case: unittest.TestCase,
    plan: list[list[list[list[int]]]],
    lengths: list[int],
    pack_max_length: int,
    optimizer_steps: int,
) -> None:
    """校验装箱计划的通用不变量：全覆盖无重复、不超容量、跨 DP 步数及每步 pack 数严格一致。"""
    all_packs = [pack for rank in plan for step in rank for pack in step]
    seen = [index for pack in all_packs for index in pack]
    test_case.assertEqual(sorted(seen), list(range(len(lengths))))

    for rank in plan:
        test_case.assertGreaterEqual(len(rank), 1)
        test_case.assertLessEqual(len(rank), optimizer_steps)
        for packs in rank:
            for pack in packs:
                test_case.assertLessEqual(sum(lengths[index] for index in pack), pack_max_length)

    steps_per_rank = {len(rank) for rank in plan}
    test_case.assertEqual(len(steps_per_rank), 1)
    num_steps = next(iter(steps_per_rank))
    for step in range(num_steps):
        counts = {len(rank[step]) for rank in plan}
        test_case.assertEqual(len(counts), 1)


def _teacher_repack_stats(
    plan: list[list[list[list[int]]]],
    lengths: list[int],
    teacher_ids: list[int],
    pack_max_length: int,
) -> tuple[int, int, dict[int, list[int]]]:
    """用 TrainTeacherManager 同款 ``get_lpt_pack_infos`` 统计各 Teacher 逻辑包轮数与 dummy 数。"""
    total_rounds = 0
    total_dummies = 0
    counts_by_teacher: dict[int, list[int]] = {}
    for teacher_id in sorted(set(teacher_ids)):
        dp_counts: list[int] = []
        for dp_plan in plan:
            idxs = [index for step in dp_plan for pack in step for index in pack if teacher_ids[index] == teacher_id]
            if not idxs:
                dp_counts.append(0)
            else:
                t_lens = [lengths[index] for index in idxs]
                bins = get_lpt_pack_infos(
                    idxs,
                    t_lens,
                    pack_max_length,
                    1,
                    dp_size=1,
                )
                dp_counts.append(sum(1 for b in bins if b))
        max_rounds = max(dp_counts)
        total_rounds += max_rounds
        total_dummies += sum(max_rounds - c for c in dp_counts)
        counts_by_teacher[teacher_id] = dp_counts
    return total_rounds, total_dummies, counts_by_teacher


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
        _assert_plan_invariants(self, plan, lengths, self.PACK_MAX_LENGTH, optimizer_steps=2)
        total_packs = sum(len(packs) for rank in plan for packs in rank)
        self.assertEqual(padding, total_packs * self.PACK_MAX_LENGTH - sum(lengths))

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
        _assert_plan_invariants(self, plan, lengths, self.PACK_MAX_LENGTH, optimizer_steps=2)
        total_packs = sum(len(packs) for rank in plan for packs in rank)
        self.assertEqual(padding, total_packs * self.PACK_MAX_LENGTH - sum(lengths))

    def test_balance_strategy_is_deterministic_and_invariants(self):
        # balance 策略在同一 pack_seed 下结果确定且满足全部不变量。
        lengths = [10, 8, 6, 30, 12, 4, 7, 20, 2, 9, 15, 3]
        first = self._make_packer(optimizer_steps=2, pack_strategy="balance", pack_seed=7)
        second = self._make_packer(optimizer_steps=2, pack_strategy="balance", pack_seed=7)

        plan, padding = first.pack(lengths)
        plan_again, _ = second.pack(lengths)

        self.assertEqual(plan, plan_again)
        _assert_plan_invariants(self, plan, lengths, self.PACK_MAX_LENGTH, optimizer_steps=2)
        total_packs = sum(len(packs) for rank in plan for packs in rank)
        self.assertEqual(padding, total_packs * self.PACK_MAX_LENGTH - sum(lengths))

    def test_lpt_strategy_invariants(self):
        # 基础 LPT（无分组/副负载）满足不变量且总包数为 dp_size 整数倍。
        lengths = [10, 8, 6, 30, 12, 4, 7, 20, 2, 9, 15, 3]
        packer = self._make_packer(world_size=2, optimizer_steps=2, pack_strategy="lpt")

        plan, padding = packer.pack(lengths)

        _assert_plan_invariants(self, plan, lengths, self.PACK_MAX_LENGTH, optimizer_steps=2)
        total_packs = sum(len(packs) for rank in plan for packs in rank)
        self.assertEqual(padding, total_packs * self.PACK_MAX_LENGTH - sum(lengths))
        self.assertEqual(total_packs % 2, 0)

    def test_native_strategy_invariants(self):
        # native 策略满足基础装箱不变量与 padding 统计。
        lengths = [10, 8, 6, 30, 12, 4, 7]
        packer = self._make_packer(world_size=4, optimizer_steps=1, pack_strategy="native")

        plan, padding = packer.pack(lengths)

        _assert_plan_invariants(self, plan, lengths, self.PACK_MAX_LENGTH, optimizer_steps=1)
        total_packs = sum(len(packs) for rank in plan for packs in rank)
        self.assertEqual(padding, total_packs * self.PACK_MAX_LENGTH - sum(lengths))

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

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_asymmetric_multi_teacher_reduces_teacher_dummies(self):
        # 非对称多 Teacher 场景：旧 LPT 产生大量 Teacher dummy 与 0 样本 DP，新实现用真实 LPT 核对将 dummy 归零并压低总轮数。
        cases = [
            (10, 2, 1, [8, 7, 6, 4], [1, 0, 1, 0]),
            (
                32,
                4,
                2,
                [30, 29, 28, 27, 26, 25, 24, 23, 18, 17, 16, 15],
                [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 2, 2],
            ),
        ]
        for cap, dp_size, steps, lengths, group_ids in cases:
            with self.subTest(cap=cap, dp_size=dp_size):
                packer = RLDataPacker(cap, dp_size, 1, steps, pack_strategy="lpt")
                old_plan, _ = packer.pack(lengths)
                new_plan, new_padding = packer.pack(lengths, group_ids=group_ids)

                _assert_plan_invariants(self, new_plan, lengths, cap, steps)
                total_packs = sum(len(step) for rank in new_plan for step in rank)
                self.assertEqual(new_padding, total_packs * cap - sum(lengths))

                old_rounds, old_dummies, _ = _teacher_repack_stats(old_plan, lengths, group_ids, cap)
                new_rounds, new_dummies, new_counts = _teacher_repack_stats(new_plan, lengths, group_ids, cap)
                # 先确认旧 LPT 确实产生明显 dummy，确保用例有效区分新旧算法。
                self.assertGreaterEqual(old_dummies, 4)
                self.assertEqual(new_dummies, 0)
                self.assertLess(new_rounds, old_rounds)
                for counts in new_counts.values():
                    self.assertEqual(len(set(counts)), 1)

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_cross_teacher_aux_load_avoids_dp_skew(self):
        # 跨 Teacher 视觉负载全局累计：4 个 DP rank 各分摊 100 patches，消除跨 Teacher 视觉扎堆偏斜。
        lengths = [20, 20, 10, 10, 10, 10]
        group_ids = [0, 0, 0, 0, 1, 1]
        aux_loads = [0, 0, 100, 100, 100, 100]
        packer = RLDataPacker(32, world_size=4, data_replicate_size=1, optimizer_steps=1, pack_strategy="lpt")

        plan, _ = packer.pack(lengths, group_ids=group_ids, aux_loads=aux_loads)

        _assert_plan_invariants(self, plan, lengths, pack_max_length=32, optimizer_steps=1)
        dp_aux = [sum(aux_loads[i] for step in rank for pack in step for i in pack) for rank in plan]
        self.assertEqual(dp_aux, [100, 100, 100, 100])

    @patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True)
    def test_aux_only_preserves_global_pack_count_and_balances_dp(self):
        # 仅含 aux_loads（无多分组）时复用全局 LPT，零 Student pack 膨胀并通过蛇形分配均衡跨 DP 副负载。
        lengths = [10] * 8
        aux_loads = [400, 350, 300, 250, 100, 50, 0, 0]
        packer = RLDataPacker(10, world_size=4, data_replicate_size=1, optimizer_steps=2, pack_strategy="lpt")

        base_plan, base_padding = packer.pack(lengths)
        mm_plan, mm_padding = packer.pack(lengths, aux_loads=aux_loads)

        _assert_plan_invariants(self, mm_plan, lengths, pack_max_length=10, optimizer_steps=2)
        base_packs = sum(len(step) for rank in base_plan for step in rank)
        mm_packs = sum(len(step) for rank in mm_plan for step in rank)
        self.assertEqual(mm_packs, base_packs)
        self.assertEqual(mm_padding, base_padding)
        # 蛇形配对 (400+0, 350+0, 300+50, 250+100) -> 各 DP 视觉总负载极差缩小到 50 以内。
        dp_aux = [sum(aux_loads[i] for step in rank for pack in step for i in pack) for rank in mm_plan]
        self.assertLessEqual(max(dp_aux) - min(dp_aux), 50)

    def test_p0_counterexamples_and_random_dp_step_alignment(self):
        # 覆盖历史 P0 反例（Codex 11 样本、Kimi 10 样本、20 样本混合反例）及 500 轮随机压测，断言跨 DP/step 严格对齐。
        counterexamples = [
            # Codex 11 样本反例（曾触发二次重装箱 DP0=[2,2] vs DP1=[3,2] 错位）
            (
                100,
                2,
                2,
                [80, 40, 10, 20, 60, 70, 60, 60, 90, 30, 50],
                None,
                [24, 16, 20, 4, 12, 20, 0, 24, 12, 20, 4],
            ),
            # Kimi 10 样本反例（曾触发 DP0=3 vs DP1=4 错位）
            (
                8,
                2,
                1,
                [2, 2, 1, 4, 4, 4, 6, 8, 1, 1],
                None,
                [5, 1, 8, 8, 1, 13, 0, 2, 8, 13],
            ),
            # Pro 20 样本多分组 + 多模态混合反例
            (
                64,
                3,
                2,
                [55, 51, 48, 44, 39, 37, 33, 31, 29, 25, 22, 19, 17, 15, 13, 11, 9, 7, 5, 3],
                [0, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1, 0, 2, 1],
                [120, 0, 80, 60, 0, 100, 40, 0, 90, 30, 0, 70, 20, 0, 50, 10, 0, 40, 0, 15],
            ),
        ]
        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
            for cap, dp_size, steps, lengths, group_ids, aux_loads in counterexamples:
                packer = RLDataPacker(cap, dp_size, 1, steps, pack_strategy="lpt")
                plan, padding = packer.pack(lengths, group_ids=group_ids, aux_loads=aux_loads)
                _assert_plan_invariants(self, plan, lengths, cap, steps)
                total_packs = sum(len(step) for rank in plan for step in rank)
                self.assertEqual(padding, total_packs * cap - sum(lengths))

        rng = random.Random(20261218)
        for trial in range(500):
            dp_size = rng.randint(1, 4)
            steps = rng.randint(1, 3)
            cap = rng.choice([8, 16, 32, 64])
            n = rng.randint(1, 36)
            lengths = [rng.randint(1, cap) for _ in range(n)]
            num_groups = rng.choice([0, 1, 2, 3, 4])
            group_ids = [rng.randrange(num_groups) for _ in range(n)] if num_groups > 0 else None
            has_mm = rng.choice([False, True])
            aux_loads = [rng.choice([0, 0, 5, 13, 40, 100]) for _ in range(n)] if has_mm else None
            packer = RLDataPacker(cap, dp_size, 1, steps, pack_strategy="lpt")
            with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", trial % 2 == 0):
                plan, padding = packer.pack(lengths, group_ids=group_ids, aux_loads=aux_loads)
            _assert_plan_invariants(self, plan, lengths, cap, steps)
            total_packs = sum(len(step) for rank in plan for step in rank)
            self.assertEqual(padding, total_packs * cap - sum(lengths))

    def test_interleaved_steps_avoid_stratification_and_align_nondeterministic(self):
        # 多 optimizer_steps 按 slot%S 交错分配消灭步级模态分层，且非确定性打乱保持同微批槽位跨 DP 同步对齐。
        lengths = [10] * 16
        aux_loads = [100] * 8 + [0] * 8
        packer = RLDataPacker(10, world_size=4, data_replicate_size=1, optimizer_steps=2, pack_strategy="lpt")

        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
            det_plan, _ = packer.pack(lengths, aux_loads=aux_loads)
        _assert_plan_invariants(self, det_plan, lengths, pack_max_length=10, optimizer_steps=2)
        for step_idx in range(2):
            for dp_rank in range(4):
                slot_aux = [sum(aux_loads[i] for i in pack) for pack in det_plan[dp_rank][step_idx]]
                # 每个 step 都混入重/轻包，且同槽位跨 DP 完全一致。
                self.assertEqual(slot_aux, [100, 0])

        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", False):
            for seed in range(10):
                random.seed(seed)
                rand_plan, _ = packer.pack(lengths, aux_loads=aux_loads)
                _assert_plan_invariants(self, rand_plan, lengths, pack_max_length=10, optimizer_steps=2)
                for step_idx in range(2):
                    for slot_idx in range(2):
                        loads_at_slot = {
                            sum(aux_loads[i] for i in rand_plan[dp_rank][step_idx][slot_idx]) for dp_rank in range(4)
                        }
                        self.assertEqual(len(loads_at_slot), 1)

    def test_boundary_and_validation_guards(self):
        # 覆盖 dp_size=1 旁路、样本少于 DP 时的空 DP 补齐，以及长度不匹配与非法 aux_loads 值域报错。
        # 1) dp_size=1 旁路到原 LPT（与无辅助参数结果一致）
        lengths = [10, 8, 6, 4]
        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
            p1 = RLDataPacker(16, world_size=1, data_replicate_size=1, optimizer_steps=2, pack_strategy="lpt")
            self.assertEqual(
                p1.pack(lengths, group_ids=[0, 1, 0, 1], aux_loads=[100, 0, 50, 0]),
                p1.pack(lengths),
            )

        # 2) 样本数少于 dp_size（存在空 DP）时仍严格对齐且全覆盖
        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
            p4 = RLDataPacker(16, world_size=4, data_replicate_size=1, optimizer_steps=2, pack_strategy="lpt")
            sparse_plan, _ = p4.pack([8, 6], group_ids=[0, 1], aux_loads=[32, 0])
            _assert_plan_invariants(self, sparse_plan, [8, 6], pack_max_length=16, optimizer_steps=2)

        # 3) 即使非 LPT 策略也统一校验长度不匹配与非法 aux_loads（负数/浮点/bool/None）
        for strategy in ("lpt", "legacy"):
            packer = RLDataPacker(16, world_size=2, data_replicate_size=1, optimizer_steps=1, pack_strategy=strategy)
            with self.assertRaisesRegex(ValueError, "group_ids"):
                packer.pack([8, 8], group_ids=[0])
            with self.assertRaisesRegex(ValueError, "aux_loads"):
                packer.pack([8, 8], aux_loads=[10])
            for bad_aux in ([-1, 0], [1.5, 0], [True, 0], [None, 0]):
                with self.subTest(strategy=strategy, bad_aux=bad_aux):
                    with self.assertRaisesRegex(ValueError, "aux_loads"):
                        packer.pack([8, 8], aux_loads=bad_aux)  # type: ignore[arg-type]


class TestMultimodalPatchCount(unittest.TestCase):
    """``count_mm_patches`` 解析 ``MultimodalInfo`` 视觉负载的契约测试。"""

    def test_counts_grids_tensors_fallback_and_ignores_pixel_refs(self):
        # 覆盖空/纯文本、多图与视频 grid、Tensor/list、不触碰像素 ref、num_img_tokens fallback 与非法 grid 校验。
        class _ForbiddenPixelRef:
            def __array__(self, *args, **kwargs):
                raise AssertionError("pixel payload must never be materialized during patch counting")

            def __bool__(self):
                raise AssertionError("pixel payload must never be inspected during patch counting")

        self.assertEqual(count_mm_patches(None), 0)
        self.assertEqual(count_mm_patches({}), 0)
        self.assertEqual(count_mm_patches({"num_img_tokens": [0]}), 0)

        # 多图 np.ndarray + 视频 video_grid_thw + 含像素占位对象（不得触碰 pixel_values）
        mm_multi = {
            "pixel_values": _ForbiddenPixelRef(),
            "pixel_values_videos": _ForbiddenPixelRef(),
            "image_grid_thw": np.array([[1, 14, 14], [1, 10, 10]], dtype=np.int64),
            "video_grid_thw": np.array([[4, 8, 8]], dtype=np.int64),
        }
        self.assertEqual(count_mm_patches(mm_multi), 196 + 100 + 256)

        # CPU torch.Tensor 与规则 list
        self.assertEqual(count_mm_patches({"image_grid_thw": torch.tensor([[1, 6, 8], [2, 4, 4]])}), 48 + 32)
        self.assertEqual(count_mm_patches({"image_grid_thw": [[1, 4, 5]]}), 20)

        # 无有效 grid 时 fallback 到 num_img_tokens（含 ndarray 避免布尔歧义、Tensor、嵌套 list 与负值截断）
        self.assertEqual(
            count_mm_patches({"image_grid_thw": np.empty((0, 3), dtype=np.int64), "num_img_tokens": [32, 64]}),
            96,
        )
        self.assertEqual(count_mm_patches({"num_img_tokens": np.array([12, 34])}), 46)
        self.assertEqual(count_mm_patches({"num_img_tokens": torch.tensor([10, 20])}), 30)
        self.assertEqual(count_mm_patches({"num_img_tokens": [[10, 20], [5]]}), 35)
        self.assertEqual(count_mm_patches({"num_img_tokens": [-10, 3]}), 0)

        # 非法 grid 末维、负维度或非整数 dtype 报错
        with self.assertRaisesRegex(ValueError, "image_grid_thw"):
            count_mm_patches({"image_grid_thw": np.array([[1, 4]])})
        with self.assertRaisesRegex(ValueError, "non-negative"):
            count_mm_patches({"image_grid_thw": np.array([[1, -4, 4]])})
        with self.assertRaisesRegex(ValueError, "integer"):
            count_mm_patches({"image_grid_thw": np.array([[1.5, 4.0, 4.0]])})
        with self.assertRaisesRegex(ValueError, "integer"):
            count_mm_patches({"num_img_tokens": np.array([1.5, 2.5])})


class TestDistillationPackingIntegration(unittest.TestCase):
    """``DistillationTrainerAdapter`` 与 ``TrainingController._build_pack_plan`` 的透传集成测试。"""

    @staticmethod
    def _make_state(
        num_tokens: int,
        *,
        data_source: str | None = None,
        mm_info: dict | None = None,
        rollout_id: int = 0,
    ) -> RolloutState:
        state = RolloutState(
            message=[],
            rollout_id=rollout_id,
            mm_info=mm_info,  # type: ignore[arg-type]
            extra_fields={"origin_data_source": data_source} if data_source is not None else {},
        )
        state.set_training_fields(input_ids=[1] * (num_tokens + 1), labels=[1] * (num_tokens + 1), logprobs=None)
        return state

    @staticmethod
    def _make_distillation_config(teacher_names: list[str], *, train: bool = True) -> DistillationConfig:
        loss_cfg = DistillationLossConfig(policy_loss_cfg={"loss_type": "vanilla"})
        if train:
            teachers = [
                TrainTeacherConfig(name=name, model_path=f"/tmp/{name}", model_cfg=Qwen3Dense4BConfig())
                for name in teacher_names
            ]
        else:
            teachers = [
                RolloutTeacherConfig(name=name, endpoints=[f"http://127.0.0.1:800{idx}"])
                for idx, name in enumerate(teacher_names)
            ]
        return DistillationConfig(
            loss_config=loss_cfg,
            teachers=teachers,
            data_source_teacher_map={f"src_{name}": name for name in teacher_names},
        )

    def test_train_teacher_indices_only_active_for_multi_teacher(self):
        # 无蒸馏、仅 Rollout Teacher 或单 Train Teacher 均返回 None 且不提前校验 origin_data_source；多 Train Teacher 返回精确索引。
        missing_source_state = self._make_state(8, data_source=None)
        self.assertIsNone(DistillationTrainerAdapter(None).train_teacher_indices([missing_source_state]))
        self.assertIsNone(
            DistillationTrainerAdapter(
                self._make_distillation_config(["t0", "t1"], train=False)
            ).train_teacher_indices([missing_source_state])
        )
        self.assertIsNone(
            DistillationTrainerAdapter(self._make_distillation_config(["t0"], train=True)).train_teacher_indices(
                [missing_source_state]
            )
        )

        multi_adapter = DistillationTrainerAdapter(self._make_distillation_config(["t0", "t1"], train=True))
        states = [
            self._make_state(8, data_source="src_t1", rollout_id=0),
            self._make_state(8, data_source="src_t0", rollout_id=1),
            self._make_state(8, data_source="src_t1", rollout_id=2),
        ]
        self.assertEqual(multi_adapter.train_teacher_indices(states), [1, 0, 1])

    def test_controller_build_pack_plan_gates_by_strategy_and_dp(self):
        # 仅 pack_strategy=="lpt" 且 dp_size>1 时计算并透传 group_ids/aux_loads；非 LPT、单 DP 或单 Teacher 零触碰旁路。
        multi_adapter = DistillationTrainerAdapter(self._make_distillation_config(["t0", "t1"], train=True))
        single_adapter = DistillationTrainerAdapter(self._make_distillation_config(["t0"], train=True))
        states = [
            self._make_state(
                8,
                data_source="src_t1",
                mm_info={"image_grid_thw": np.array([[1, 4, 4]])},
                rollout_id=0,
            ),
            self._make_state(7, data_source="src_t0", rollout_id=1),
            self._make_state(6, data_source="src_t1", rollout_id=2),
            self._make_state(4, data_source="src_t0", rollout_id=3),
        ]

        def _worker_cfg(strategy: str) -> SimpleNamespace:
            return SimpleNamespace(
                optimizer_steps=1,
                pack_strategy=strategy,
                pack_seed=None,
                pack_extra_buffer_size=0,
            )

        # 1) 非 LPT 策略完全不触发 train_teacher_indices，即使样本缺 origin_data_source 也不报错
        bad_states = [self._make_state(8, data_source=None), self._make_state(8, data_source=None)]
        controller_2dp = TrainingController([MagicMock(), MagicMock()], distillation=multi_adapter)
        with patch.object(RLDataPacker, "plan", wraps=RLDataPacker(10, 2, 1, 1, "legacy").plan) as spy_plan:
            controller_2dp._build_pack_plan(bad_states, 10, _worker_cfg("legacy"), data_replicate_size=1)
            self.assertEqual(spy_plan.call_args.kwargs, {})

        # 2) dp_size==1 同样旁路
        controller_1dp = TrainingController([MagicMock(), MagicMock()], distillation=multi_adapter)
        with patch.object(RLDataPacker, "plan", wraps=RLDataPacker(10, 2, 2, 1, "lpt").plan) as spy_plan:
            controller_1dp._build_pack_plan(bad_states, 10, _worker_cfg("lpt"), data_replicate_size=2)
            self.assertEqual(spy_plan.call_args.kwargs, {})

        # 3) 单 Train Teacher 时 group_ids 为 None，仅透传非零 aux_loads
        controller_single = TrainingController([MagicMock(), MagicMock()], distillation=single_adapter)
        with patch.object(RLDataPacker, "plan", wraps=RLDataPacker(10, 2, 1, 1, "lpt").plan) as spy_plan:
            controller_single._build_pack_plan(states, 10, _worker_cfg("lpt"), data_replicate_size=1)
            self.assertEqual(spy_plan.call_args.kwargs, {"group_ids": None, "aux_loads": [16, 0, 0, 0]})

        # 4) 多 Train Teacher + LPT + dp_size>1 透传完整 group_ids 与 aux_loads 并产出均衡计划
        with patch("xtuner.v1.rl.trainer.pack.XTUNER_DETERMINISTIC", True):
            pack_plan = controller_2dp._build_pack_plan(states, 10, _worker_cfg("lpt"), data_replicate_size=1)
        for rank in pack_plan.ranks:
            rank_teachers = {multi_adapter._train_teacher_index(states[idx]) for idx in rank.global_indices}
            self.assertEqual(rank_teachers, {0, 1})


if __name__ == "__main__":
    unittest.main()
