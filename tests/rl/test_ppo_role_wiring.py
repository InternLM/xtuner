"""PPO 角色化架构的行为测试。

覆盖的行为（一级为 TestClass，二级为 test 函数）：

- TestGRPOAdvantageEstimation —— 组内奖励归一化
  - test_std_normalization —— 默认按标准差缩放，关闭后只减均值
  - test_constant_rewards —— 组内奖励相同时两种模式均返回零
- TestGAEAdvantageEstimation —— GAE 优势/回报与 session 目标语义
- TestTrainingSchedule —— pass 顺序、update 切分与 warmup 计数
- TestResidencyAndGuards —— set_residency 跨角色搬运与 role placement 守卫
- TestCriticConstruction —— critic 复用宿主 FSDP/SP 拓扑并 strict 加载
- TestRoleCheckpoint —— role checkpoint 的步号/scheduler/RNG 契约
- TestCriticSegmentTargets —— TrainBatch 上的 segment targets 写入与统计
- TestControllerPPOGuards —— token estimator / critic 构造期配对校验
- TestCheckpointOrchestration —— checkpoint 的 role-first 目录编排
- TestSessionGAEDispatch —— session GAE 按 PackPlan 恢复全局序并写入目标
- TestGAEFitSkipsGroupAdvantages —— GAE 模式不调用 group advantage 估计
- TestEmptySchedulePackTargets —— 空调度 pack () 的 critic targets 物化与 fit 路径
- TestActorStageLossKeys —— Actor Stage 1/2/4 的 rollout_logprobs 可选字段门控
- TestCriticSPAndSessionTargets —— SP 非整除 pack、跨 DP 乱序 session 与空 DP
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
from torch.testing._internal.common_distributed import DistributedTestBase

from xtuner.v1.config import AdamWConfig, FSDPConfig
from xtuner.v1.config.optim import LRConfig
from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.model.base import HeadConfig
from xtuner.v1.model.dense.qwen3 import Qwen3Dense0P6BConfig
from xtuner.v1.rl.advantage import (
    DecoupledGAEAdvantageConfig,
    DecoupledGAEEstimator,
    GAEAdvantageConfig,
    GAEEstimator,
    GRPOAdvantageConfig,
    TokenAdvantageEstimator,
    TokenStats,
    session_token_targets,
)
from xtuner.v1.rl.advantage.gae import action_gae, terminal_rewards
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.loss import CriticLossConfig
from xtuner.v1.rl.trainer import role_worker as role_worker_module
from xtuner.v1.rl.trainer.actor_worker import ActorWorker
from xtuner.v1.rl.trainer.controller import TrainingController
from xtuner.v1.rl.trainer.critic_worker import CriticWorker, CriticWorkerConfig
from xtuner.v1.rl.trainer.pack import PackPlan, RankPlan, TokenBatchProto
from xtuner.v1.rl.trainer.role_worker import RoleContext, RoleWorker
from xtuner.v1.rl.trainer.schedule import build_lr_scheduler, partition_indices, pass_order
from xtuner.v1.rl.trainer.train_batch import PackSpec, TrainBatch
from xtuner.v1.rl.trainer.worker import TrainingWorker
from xtuner.v1.train.trainer import LoadCheckpointConfig
from xtuner.v1.utils.test_utils import init_data_mesh


def _pack(batch, indices):
    return batch.pack(
        indices,
        PackSpec(need_visual=False, need_routed_experts=False, loss_keys=None, device="cpu"),
    )


def _state(**overrides) -> RolloutState:
    fields = {
        "message": [],
        "labels": [0, 1, 2],
        "reward": {"score": 1.0},
        "group_id": 0,
        "rollout_id": 1,
        "finish_reason": "stop",
    }
    fields.update(overrides)
    return RolloutState(**fields)


class TestGRPOAdvantageEstimation(unittest.TestCase):
    """GRPO 组内优势计算。"""

    def test_std_normalization(self):
        # 默认除以组内标准差加 eps，关闭后保留原始奖励差值。
        rewards = torch.tensor([1.0, 3.0, 5.0])
        centered = torch.tensor([-2.0, 0.0, 2.0])
        default = GRPOAdvantageConfig(eps=0.5).build()
        disabled = GRPOAdvantageConfig(normalize_by_std=False).build()
        torch.testing.assert_close(default.compute(rewards, []), centered / 2.5)
        torch.testing.assert_close(disabled.compute(rewards, []), centered)

    def test_constant_rewards(self):
        # 组内奖励相同时，两种模式都应给出零优势。
        rewards = torch.ones(3)
        for enabled in (True, False):
            estimator = GRPOAdvantageConfig(normalize_by_std=enabled).build()
            torch.testing.assert_close(estimator.compute(rewards, []), torch.zeros_like(rewards))


class TestGAEAdvantageEstimation(unittest.TestCase):
    """GAE 优势/回报估计的数值语义（public: GAEEstimator.compute_segment_gae / session_token_targets）。"""

    def test_gae_places_outcome_reward_on_the_last_supervised_token(self):
        # 行为：结局 reward 只落在最后一个被监督的 token 上
        estimator = GAEAdvantageConfig(
            gae_gamma=1.0,
            gae_lambda=1.0,
            normalize_actor_advantage=False,
        ).build()
        self.assertIsInstance(estimator, GAEEstimator)
        advantages, returns = estimator.compute_segment_gae(
            torch.tensor([0.0, 0.0, 0.0]),
            torch.tensor([1.0]),
            torch.tensor([False, True, True]),
            torch.tensor([0, 3]),
        )
        self.assertEqual(advantages.tolist(), [0.0, 1.0, 1.0])
        self.assertEqual(returns.tolist(), [0.0, 1.0, 1.0])

    def test_gae_uses_one_discount_for_advantage_and_return(self):
        # 行为：advantage 与 return 使用同一套折扣参数
        estimator = GAEAdvantageConfig(gae_lambda=0.0, normalize_actor_advantage=False).build()
        advantages, returns = estimator.compute_segment_gae(
            torch.tensor([0.0, 0.0]),
            torch.tensor([1.0]),
            torch.tensor([True, True]),
            torch.tensor([0, 2]),
        )
        self.assertEqual(advantages.tolist(), [0.0, 1.0])
        self.assertEqual(returns.tolist(), [0.0, 1.0])

    def test_gae_resets_at_trajectory_boundaries_and_skips_observations(self):
        # 行为：GAE 在轨迹边界重置且跳过观测位
        values = torch.tensor([0.0, 10.0])
        mask = torch.tensor([True, True])
        rewards = terminal_rewards(torch.tensor([1.0, 0.0]), mask, torch.tensor([0, 1, 2]))
        self.assertEqual(rewards.tolist(), [1.0, 0.0])
        advantages = action_gae(values, rewards, mask, torch.tensor([0, 1, 2]), gamma=1.0, gae_lambda=0.0)
        # One trajectory would bootstrap index 0 from the next value and produce 11.
        self.assertEqual(advantages.tolist(), [1.0, -10.0])

        observed = action_gae(
            torch.tensor([0.0, 99.0, 0.0]),
            torch.tensor([0.0, 0.0, 1.0]),
            torch.tensor([True, False, True]),
            torch.tensor([0, 3]),
            gamma=1.0,
            gae_lambda=1.0,
        )
        self.assertEqual(observed.tolist(), [1.0, 0.0, 1.0])

    def test_gae_preserves_float32_recursion_and_length_adaptive_lambda(self):
        advantages, returns = GAEEstimator(
            gae_gamma=1.0,
            gae_lambda=1.0,
            normalize_actor_advantage=False,
        ).compute_segment_gae(
            torch.tensor([0.1, 0.2, 0.3, 1.0, 1.2]),
            torch.tensor([1.0, -0.5]),
            torch.tensor([False, True, True, False, True]),
            torch.tensor([0, 3, 5]),
        )
        torch.testing.assert_close(advantages, torch.tensor([0.0, 0.8, 0.7, 0.0, -1.7]))
        torch.testing.assert_close(returns, torch.tensor([0.0, 1.0, 1.0, 0.0, -0.5]))

        adaptive = action_gae(
            torch.zeros(3),
            torch.tensor([0.0, 0.0, 1.0]),
            torch.ones(3, dtype=torch.bool),
            torch.tensor([0, 3]),
            gamma=1.0,
            gae_lambda=0.95,
            length_adaptive_alpha=0.5,
        )
        torch.testing.assert_close(adaptive, torch.tensor([1.0 / 9.0, 1.0 / 3.0, 1.0]))

    def test_decoupled_gae_runs_two_independent_recursions_with_asymmetric_scales(self):
        # 行为：actor (gamma=1, lambda=0.95) 与 critic (gamma=1, lambda=1.0) 各自递推，
        # 正负 advantage 分别按 positive/negative scale 缩放；critic TD(1) 回报 = 终局 reward。
        estimator = DecoupledGAEAdvantageConfig(
            normalize_actor_advantage=False,
            actor_gamma=1.0,
            actor_lambda=0.95,
            critic_gamma=1.0,
            critic_lambda=1.0,
            actor_positive_scale=2.0,
            actor_negative_scale=1.0,
        ).build()
        self.assertIsInstance(estimator, DecoupledGAEEstimator)
        actor_advantages, critic_returns = estimator.compute_segment_gae(
            values=torch.tensor([0.1, 0.2, 0.3, 0.5, 0.2]),
            scores=torch.tensor([1.0, 0.0]),
            mask=torch.tensor([False, True, True, True, True]),
            cu_seq_lens=torch.tensor([0, 3, 5]),
        )
        # 轨迹 1（reward=1.0，值 0.1/0.2/0.3）：actor 递推 0.1+0.95*0.7=0.765、0.7，
        # 均为正 -> 乘 2；轨迹 2（reward=0.0，值 0.5/0.2）：-0.3+0.95*(-0.2)=-0.49、-0.2，
        # 均为负 -> 不缩放。非动作位保持 0。
        torch.testing.assert_close(actor_advantages, torch.tensor([0.0, 1.53, 1.4, -0.49, -0.2]))
        # TD(1) 下每条轨迹的回报收敛到终局 reward：轨迹 1 -> 1.0，轨迹 2 -> 0.0。
        torch.testing.assert_close(critic_returns, torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0]))

    def test_session_scope_places_terminal_reward_on_last_segment(self):
        # 行为：session 作用域下仅在会话最后一个分段的终局动作放置 reward，前段不重复计奖。
        estimator = GAEAdvantageConfig(
            gae_lambda=0.0,
            reward_scope="session",
            normalize_actor_advantage=False,
        ).build()
        states = [
            _state(
                rollout_id=1,
                session_id=7,
                labels=[0, 1, 2],
                reward={"score": 99.0},
                extra_fields={"agent_trace_segment_index": 0},
            ),
            _state(
                rollout_id=2,
                session_id=7,
                labels=[0, 3, 4],
                reward={"score": 1.0},
                extra_fields={"agent_trace_segment_index": 1},
            ),
        ]
        advantages, returns = session_token_targets(
            estimator,
            states,
            [torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0])],
        )
        self.assertEqual([row.tolist() for row in advantages], [[0.0, 0.0], [0.0, 1.0]])
        self.assertEqual([row.tolist() for row in returns], [[0.0, 0.0], [0.0, 1.0]])

    def test_decoupled_gae_uses_all_session_actions_and_one_terminal_reward(self):
        # 行为：DecoupledGAE(reward_scope="session") 按 segment_index 线性拼接会话、使用全长 length-adaptive lambda 且仅用末段终局 reward。
        estimator = DecoupledGAEAdvantageConfig(
            reward_scope="session",
            actor_length_adaptive_alpha=2.0,
            normalize_actor_advantage=False,
        ).build()
        self.assertEqual(estimator.reward_scope, "session")
        states = [
            _state(
                session_id=7,
                labels=[0, 2, -100, 3],
                reward={"score": 1.0},
                extra_fields={"agent_trace_segment_index": 1},
            ),
            _state(
                session_id=7,
                labels=[0, -100, 1],
                reward={"score": 99.0},
                extra_fields={"agent_trace_segment_index": 0},
            ),
        ]
        advantages, returns = session_token_targets(estimator, states, [torch.zeros(3), torch.zeros(2)])
        torch.testing.assert_close(advantages[0], torch.tensor([5 / 6, 0.0, 1.0]))
        torch.testing.assert_close(advantages[1], torch.tensor([0.0, (5 / 6) ** 2]))
        torch.testing.assert_close(returns[0], torch.tensor([1.0, 0.0, 1.0]))
        torch.testing.assert_close(returns[1], torch.tensor([0.0, 1.0]))

    def test_decoupled_gae_session_scales_and_normalizes_without_rewriting_returns(self):
        # 行为：DecoupledGAE 在 session 作用域下先按正负比例缩放 actor advantage、再按 batch 有效 token 归一化，同时保留原始 critic returns。
        estimator = DecoupledGAEAdvantageConfig(
            reward_scope="session",
            actor_gamma=1.0,
            actor_lambda=0.0,
            critic_gamma=1.0,
            critic_lambda=1.0,
            actor_positive_scale=2.0,
            actor_negative_scale=0.5,
            normalize_actor_advantage=True,
        ).build()
        states = [
            _state(session_id=7, labels=[0, 1], reward={"score": 99.0}, extra_fields={"agent_trace_segment_index": 0}),
            _state(session_id=7, labels=[0, 2], reward={"score": 1.0}, extra_fields={"agent_trace_segment_index": 1}),
            _state(
                session_id=8,
                labels=[0, -100, 3],
                reward={"score": -1.0},
                extra_fields={"agent_trace_segment_index": 0},
            ),
        ]
        advantages, returns = session_token_targets(
            estimator,
            states,
            [torch.tensor([0.2]), torch.tensor([0.0]), torch.tensor([0.5, 0.0])],
        )
        raw_kept = torch.tensor([-0.1, 2.0, -0.5], dtype=torch.float32)
        expected_norm = (raw_kept - raw_kept.mean()) / (raw_kept.std(unbiased=False) + 1e-8)
        torch.testing.assert_close(advantages[0], expected_norm[:1])
        torch.testing.assert_close(advantages[1], expected_norm[1:2])
        torch.testing.assert_close(advantages[2], torch.tensor([0.0, float(expected_norm[2])]))
        torch.testing.assert_close(returns[0], torch.tensor([1.0]))
        torch.testing.assert_close(returns[1], torch.tensor([1.0]))
        torch.testing.assert_close(returns[2], torch.tensor([0.0, -1.0]))

    def test_decoupled_gae_session_matches_unsplit_trajectory_with_nonzero_values(self):
        # 行为：非零 Value 下拆段 session 与未拆段单轨的跨段 bootstrap 数学结果严格一致，且与独立解析解匹配。
        estimator = DecoupledGAEAdvantageConfig(
            reward_scope="session",
            actor_gamma=0.9,
            actor_lambda=0.5,
            critic_gamma=0.8,
            critic_lambda=0.25,
            normalize_actor_advantage=False,
        ).build()
        split_states = [
            _state(session_id=7, labels=[0, 1], reward={"score": 99.0}, extra_fields={"agent_trace_segment_index": 0}),
            _state(session_id=7, labels=[0, 2], reward={"score": 1.0}, extra_fields={"agent_trace_segment_index": 1}),
        ]
        split_adv, split_ret = session_token_targets(
            estimator,
            split_states,
            [torch.tensor([0.2]), torch.tensor([0.6])],
        )
        unsplit_states = [_state(session_id=7, labels=[0, 1, 2], reward={"score": 1.0})]
        unsplit_adv, unsplit_ret = session_token_targets(
            estimator,
            unsplit_states,
            [torch.tensor([0.2, 0.6])],
        )
        expected_adv = torch.tensor([0.52, 0.40])
        expected_ret = torch.tensor([0.56, 1.00])
        torch.testing.assert_close(torch.cat(split_adv), expected_adv)
        torch.testing.assert_close(torch.cat(split_ret), expected_ret)
        torch.testing.assert_close(torch.cat(split_adv), unsplit_adv[0])
        torch.testing.assert_close(torch.cat(split_ret), unsplit_ret[0])

    def test_session_scope_rejects_invalid_scope_and_non_linear_sessions(self):
        # 行为：GAE/DecoupledGAE 拒绝非法 reward_scope，session_token_targets 处理空输入并拒绝非法/缺失/重复 segment_index、非法 request_ids 及分支多叶会话。
        for bad_scope in ("turn", "global"):
            with self.assertRaises(ValueError):
                GAEAdvantageConfig(reward_scope=bad_scope)
            with self.assertRaises(ValueError):
                DecoupledGAEAdvantageConfig(reward_scope=bad_scope)
            with self.assertRaisesRegex(ValueError, "reward_scope"):
                GAEEstimator(reward_scope=bad_scope)
            with self.assertRaisesRegex(ValueError, "reward_scope"):
                DecoupledGAEEstimator(reward_scope=bad_scope)

        estimator = DecoupledGAEAdvantageConfig(reward_scope="session", normalize_actor_advantage=False).build()
        self.assertEqual(session_token_targets(estimator, [], []), ([], []))

        duplicate_branch_states = [
            _state(session_id=9, labels=[0, 1], extra_fields={"agent_trace_segment_index": 0}),
            _state(session_id=9, labels=[0, 2], extra_fields={"agent_trace_segment_index": 0}),
        ]
        with self.assertRaisesRegex(ValueError, "Duplicate segment_index"):
            session_token_targets(estimator, duplicate_branch_states, [torch.zeros(1), torch.zeros(1)])

        mixed_index_states = [
            _state(session_id=9, labels=[0, 1], extra_fields={"agent_trace_segment_index": 0}),
            _state(session_id=9, labels=[0, 2]),
        ]
        with self.assertRaisesRegex(ValueError, "explicit segment_index"):
            session_token_targets(estimator, mixed_index_states, [torch.zeros(1), torch.zeros(1)])

        all_missing_index_states = [
            _state(session_id=9, labels=[0, 1]),
            _state(session_id=9, labels=[0, 2]),
        ]
        with self.assertRaisesRegex(ValueError, "explicit segment_index"):
            session_token_targets(estimator, all_missing_index_states, [torch.zeros(1), torch.zeros(1)])

        for bad_index in (True, -1, "0"):
            with self.assertRaisesRegex(ValueError, "segment_index"):
                session_token_targets(
                    estimator,
                    [_state(session_id=9, labels=[0, 1], extra_fields={"agent_trace_segment_index": bad_index})],
                    [torch.zeros(1)],
                )

        for bad_request_ids in ("root", [""], ["root", 1]):
            with self.assertRaisesRegex(ValueError, "request_ids"):
                session_token_targets(
                    estimator,
                    [_state(session_id=9, labels=[0, 1], extra_fields={"request_ids": bad_request_ids})],
                    [torch.zeros(1)],
                )

        branching_states = [
            _state(
                session_id=7,
                labels=[0, 1],
                extra_fields={"agent_trace_segment_index": 0, "request_ids": ["root", "left"]},
            ),
            _state(
                session_id=7,
                labels=[0, 2],
                extra_fields={"agent_trace_segment_index": 1, "request_ids": ["root", "right"]},
            ),
        ]
        with self.assertRaisesRegex(ValueError, "Branching multi-leaf sessions"):
            session_token_targets(estimator, branching_states, [torch.zeros(1), torch.zeros(1)])

    def test_normalization_does_not_rewrite_critic_returns(self):
        # 行为：advantage 归一化不改动 critic 的 returns
        estimator = GAEAdvantageConfig(gae_lambda=1.0, normalize_actor_advantage=True).build()
        states = [
            _state(rollout_id=1, group_id=0, reward={"score": 1.0}),
            _state(rollout_id=2, group_id=0, reward={"score": 3.0}),
        ]
        advantages, returns = session_token_targets(
            estimator,
            states,
            [torch.tensor([0.0, 0.0]), torch.tensor([0.0, 0.0])],
        )
        self.assertEqual([row.tolist() for row in returns], [[1.0, 1.0], [3.0, 3.0]])
        flat = [value for row in advantages for value in row.tolist()]
        self.assertAlmostEqual(sum(flat) / len(flat), 0.0, places=5)


class TestTrainingSchedule(unittest.TestCase):
    """训练调度行为（public: pass_order / partition_indices / build_lr_scheduler）。"""

    def test_critic_pass_order_shuffles_after_the_first_pass(self):
        # 行为：多 pass 复训首 pass 保序、后续 pass 洗牌；update 切分均匀
        self.assertEqual(pass_order(4, rollout_idx=1, pass_index=0, seed=0), [0, 1, 2, 3])
        shuffled = pass_order(4, rollout_idx=1, pass_index=1, seed=0)
        self.assertEqual(sorted(shuffled), [0, 1, 2, 3])
        self.assertNotEqual(shuffled, [0, 1, 2, 3])
        self.assertEqual(partition_indices([0, 1, 2, 3, 4], 2), [[0, 1, 2], [3, 4]])

    def test_absolute_warmup_counts_optimizer_updates(self):
        # 行为：warmup 按 optimizer 更新次数而非 rollout 步数计数
        parameter = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.AdamW([parameter], lr=1e-6)
        scheduler = build_lr_scheduler(
            optimizer,
            LRConfig(lr_type="constant", warmup_ratio=2, lr_min=1e-6),
            total_steps=4,
        )
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.5e-6)
        scheduler.step()
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.5e-6)
        scheduler.step()
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 1e-6)


class _FakeRole:
    def __init__(self, name: str, *, model: bool, optimizer: bool) -> None:
        self.role_name = name
        self._model_on_device = model
        self._optimizer_on_device = optimizer
        self.calls: list[str] = []

    @property
    def model_on_device(self) -> bool:
        return self._model_on_device

    @property
    def optimizer_on_device(self) -> bool:
        return self._optimizer_on_device

    def onload_model(self) -> None:
        self.calls.append("onload_model")
        self._model_on_device = True

    def onload_optimizer(self) -> None:
        self.calls.append("onload_optimizer")
        self._optimizer_on_device = True

    def offload_model(self) -> None:
        self.calls.append("offload_model")
        self._model_on_device = False

    def offload_optimizer(self) -> None:
        self.calls.append("offload_optimizer")
        self._optimizer_on_device = False


class TestResidencyAndGuards(unittest.TestCase):
    """worker 跨角色驻留与 role 侧 RPC 守卫。"""

    def _worker(self):
        worker = TrainingWorker.__new__(TrainingWorker)
        worker.actor = _FakeRole("actor", model=True, optimizer=True)
        worker.critic = _FakeRole("critic", model=False, optimizer=False)
        return worker

    def test_set_residency_offloads_losers_then_loads_winners(self):
        worker = self._worker()

        TrainingWorker.set_residency(worker, "critic", "critic")

        self.assertEqual(worker.actor.calls, ["offload_optimizer", "offload_model"])
        self.assertEqual(worker.critic.calls, ["onload_model", "onload_optimizer"])
        self.assertFalse(worker.actor.model_on_device)
        self.assertTrue(worker.critic.optimizer_on_device)

        # Repeating the request re-runs the idempotent onload but never unloads the target.
        TrainingWorker.set_residency(worker, "critic", "critic")
        self.assertEqual(worker.actor.calls, ["offload_optimizer", "offload_model"])
        self.assertEqual(worker.critic.calls, ["onload_model", "onload_optimizer", "onload_model", "onload_optimizer"])

        TrainingWorker.set_residency(worker, None, None)
        self.assertEqual(worker.critic.calls[-2:], ["offload_optimizer", "offload_model"])
        self.assertFalse(worker.critic.model_on_device)

    def test_set_residency_rejects_unconfigured_role(self):
        worker = self._worker()
        worker.critic = None
        with self.assertRaisesRegex(ValueError, "not configured"):
            TrainingWorker.set_residency(worker, "critic", "critic")

    def test_role_guards_check_actual_placement(self):
        actor = ActorWorker.__new__(ActorWorker)
        actor.role_name = "actor"
        actor._model_on_device = True
        actor._optimizer_on_device = True
        RoleWorker.require_train_residency(actor)

        actor._optimizer_on_device = False
        with self.assertRaisesRegex(RuntimeError, "optimizer"):
            RoleWorker.require_train_residency(actor)
        actor._model_on_device = False
        with self.assertRaisesRegex(RuntimeError, "model"):
            RoleWorker.require_model_residency(actor)


class TestCriticConstruction(unittest.TestCase):
    """critic 构造复用宿主拓扑，不再持有 host。"""

    def test_critic_uses_host_fsdp_and_strict_load(self):
        self.assertNotIn("fsdp_cfg", CriticWorkerConfig.model_fields)
        self.assertNotIn("sp_size", CriticWorkerConfig.model_fields)

        model_cfg = Qwen3Dense0P6BConfig(head_config=HeadConfig(type="value_head"))
        critic_cfg = CriticWorkerConfig(
            model_cfg=model_cfg,
            optim_cfg=AdamWConfig(lr=1e-6, foreach=False),
            lr_cfg=LRConfig(lr_type="constant", warmup_ratio=0, lr_min=1e-6),
            load_from="/tmp/critic",
        )
        fsdp_cfg = FSDPConfig(torch_compile=False)
        ctx = RoleContext(
            data_mesh={"sp": object()},  # type: ignore[arg-type]
            device=torch.device("cpu"),
            rank=0,
            seed=0,
            logger=MagicMock(),
            log_dir=None,
        )

        with (
            patch("xtuner.v1.rl.trainer.critic_worker.TrainEngine") as train_engine,
            patch("xtuner.v1.rl.trainer.critic_worker.build_lr_scheduler") as build_scheduler,
        ):
            worker = CriticWorker(critic_cfg, ctx, fsdp_cfg)

        self.assertFalse(hasattr(worker, "host"))
        self.assertIs(train_engine.call_args.kwargs["fsdp_cfg"], fsdp_cfg)
        self.assertIs(build_scheduler.call_args.args[0], train_engine.return_value.optimizer)
        train_engine.return_value.from_hf.assert_called_once_with("/tmp/critic", strict=True)


class _CustomTokenEstimator(TokenAdvantageEstimator):
    reward_scope = "segment"
    normalize_actor_advantage = False

    def compute_segment_gae(self, values, scores, mask, cu_seq_lens):
        return GAEEstimator(normalize_actor_advantage=False).compute_segment_gae(values, scores, mask, cu_seq_lens)


class TestCriticSegmentTargets(unittest.TestCase):
    """critic 在 TrainBatch 上计算并写入 segment targets。"""

    @staticmethod
    def _batch(*, reward: float | None = 1.0, normalize_values: bool = True) -> TrainBatch:
        state = RolloutState(
            rollout_id=1,
            group_id=0,
            message=[],
            prompt_ids=[1],
            response_ids=[2, 3],
            input_ids=[1, 2, 3, 4],
            labels=[-100, -100, 2, 3],
            reward={"score": reward} if reward is not None else None,
            status=Status.COMPLETED,
        )
        batch = TrainBatch(
            [state],
            RankPlan(global_indices=(0,), steps=(((0,),),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": [],
                "has_routed_experts": False,
            },  # type: ignore[arg-type]
            DistillationTrainerAdapter(None),
            pack_max_length=3,
            model_cfg=SimpleNamespace(n_routed_experts=0, num_hidden_layers=1, num_experts_per_tok=1),  # type: ignore[arg-type]
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_old_values([torch.tensor([0.2, 0.1, 0.3])])
        return batch

    @staticmethod
    def _critic() -> CriticWorker:
        critic = CriticWorker.__new__(CriticWorker)
        critic.device = torch.device("cpu")
        return critic

    def test_sets_complete_segment_targets(self):
        batch = self._batch()
        stats = self._critic().compute_segment_targets(
            batch,
            GAEEstimator(gae_gamma=1.0, gae_lambda=1.0, normalize_actor_advantage=False),
            contribute=True,
        )

        batch.require_targets("critic")
        pack = _pack(batch, (0,))
        torch.testing.assert_close(
            pack.loss_fields["advantages"], torch.tensor([[0.0, 0.9, 0.7]], dtype=torch.float32)
        )
        torch.testing.assert_close(pack.loss_fields["returns"], torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float32))
        self.assertEqual(stats.count, 2)
        self.assertAlmostEqual(stats.sum, 1.6, places=5)
        self.assertAlmostEqual(stats.min, 0.7, places=5)
        self.assertAlmostEqual(stats.max, 0.9, places=5)

    def test_custom_estimator_uses_public_token_interface(self):
        batch = self._batch()
        stats = self._critic().compute_segment_targets(
            batch,
            _CustomTokenEstimator(),
            contribute=True,
        )

        batch.require_targets("critic")
        self.assertEqual(stats.count, 2)

    def test_normalizes_actor_advantage_but_not_returns(self):
        batch = self._batch()
        stats = self._critic().compute_segment_targets(
            batch,
            GAEEstimator(gae_gamma=1.0, gae_lambda=1.0, normalize_actor_advantage=True),
            contribute=True,
        )

        pack = _pack(batch, (0,))
        for actual, expected in zip(pack.loss_fields["advantages"][0, 1:].tolist(), [1.0, -1.0]):
            self.assertAlmostEqual(actual, expected, places=5)
        torch.testing.assert_close(pack.loss_fields["returns"], torch.tensor([[0.0, 1.0, 1.0]], dtype=torch.float32))
        self.assertAlmostEqual(stats.sum, 0.0, places=5)

    def test_non_contributing_replica_sets_targets_without_stats(self):
        batch = self._batch()
        stats = self._critic().compute_segment_targets(
            batch,
            GAEEstimator(gae_gamma=1.0, gae_lambda=1.0, normalize_actor_advantage=False),
            contribute=False,
        )

        self.assertEqual(stats, TokenStats.empty())
        batch.require_targets("critic")

    def test_missing_reward_score_is_rejected(self):
        batch = self._batch(reward=None)
        with self.assertRaisesRegex(ValueError, "reward score"):
            self._critic().compute_segment_targets(
                batch,
                GAEEstimator(gae_gamma=1.0, gae_lambda=1.0, normalize_actor_advantage=False),
                contribute=True,
            )


class TestControllerPPOGuards(unittest.TestCase):
    """controller 在构造时校验 token estimator / critic 配对。"""

    def test_token_estimator_requires_critic(self):
        with self.assertRaisesRegex(ValueError, "configured together"):
            TrainingController(workers=[], advantage_estimator=GAEEstimator(), has_critic=False)

    def test_critic_requires_token_estimator(self):
        with self.assertRaisesRegex(ValueError, "configured together"):
            TrainingController(
                workers=[],
                advantage_estimator=GRPOAdvantageConfig().build(),
                has_critic=True,
            )


class TestCheckpointOrchestration(unittest.TestCase):
    """checkpoint 保存/恢复的角色编排（public: save/resume/save_hf）。"""

    def test_checkpoint_cover_every_configured_role(self):
        # 行为：save/resume/save_hf 以 role-first 目录覆盖每个已配置角色及 SFT 状态
        worker = TrainingWorker.__new__(TrainingWorker)
        actor, critic = MagicMock(), MagicMock()
        actor.role_name, critic.role_name = "actor", "critic"
        worker.actor, worker.critic = actor, critic
        worker.logger = MagicMock()

        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_path = Path(tmpdir) / "ckpt-step-1"
            checkpoint_path.mkdir()
            TrainingWorker.save(worker, checkpoint_path, no_save_optimizer=True)
            actor.save.assert_called_once_with(checkpoint_path / "actor", True)
            critic.save.assert_called_once_with(checkpoint_path / "critic", True)
            # SFT state is actor-owned and written at the checkpoint root.
            actor.save_sft_state.assert_called_once_with(checkpoint_path)

            cfg = LoadCheckpointConfig(checkpoint_path=checkpoint_path, load_optimizer_states=False)
            TrainingWorker.resume(worker, cfg)
            actor.resume.assert_called_once_with(checkpoint_path / "actor", cfg)
            critic.resume.assert_called_once_with(checkpoint_path / "critic", cfg)
            actor.resume_sft_state.assert_called_once_with(checkpoint_path)

            TrainingWorker.save_hf(worker, str(checkpoint_path / "hf"), save_dtype=torch.float16)
        actor.save_hf.assert_called_once_with(checkpoint_path / "hf" / "actor", torch.float16)
        critic.save_hf.assert_called_once_with(checkpoint_path / "hf" / "critic", torch.float16)


class TestSessionGAEDispatch(unittest.TestCase):
    """Session GAE/DecoupledGAE 通过 TrainingController._prepare_ppo_targets 恢复全局序并写入各 DP rank。"""

    @staticmethod
    def _controller(estimator: TokenAdvantageEstimator | None = None) -> TrainingController:
        controller = TrainingController.__new__(TrainingController)
        controller.advantage_estimator = (
            estimator
            if estimator is not None
            else GAEEstimator(reward_scope="session", normalize_actor_advantage=False)
        )
        controller.logger = MagicMock()
        return controller

    def _run(self, rollout_items, plan, value_batches, data_replicate_size=2, estimator=None):
        workers = [
            SimpleNamespace(
                critic_collect_values=SimpleNamespace(remote=MagicMock(return_value=value)),
                set_ppo_targets=SimpleNamespace(remote=MagicMock(return_value=None)),
            )
            for value in value_batches
        ]
        controller = self._controller(estimator)
        controller.workers = workers
        with (
            patch("xtuner.v1.rl.trainer.controller.ray.get", side_effect=lambda value, timeout=None: value),
            patch("xtuner.v1.rl.trainer.controller.ray.put", side_effect=lambda value: value),
        ):
            stats = controller._prepare_ppo_targets({"rollout_items": rollout_items}, plan, data_replicate_size, {})
        return stats, workers

    def test_session_gae_scatters_values_by_pack_plan(self):
        rollout_items = [
            _state(uid=0, rollout_id=10, labels=[-100, 5, 6], reward={"score": 1.0}),
            _state(uid=1, rollout_id=11, labels=[7, 8], reward={"score": 0.0}),
            _state(uid=2, rollout_id=12, labels=[9, 10, 11], reward={"score": 0.5}),
            _state(uid=3, rollout_id=13, labels=[12, 13, 14, 15], reward={"score": -1.0}),
        ]
        dense_values = [[0.1, 0.2], [0.3], [0.4, 0.5], [0.6, 0.7, 0.8]]
        pack_plan = PackPlan(
            ranks=(
                RankPlan(global_indices=(2, 0), steps=(((0, 1),),)),
                RankPlan(global_indices=(3, 1), steps=(((0, 1),),)),
            ),
            metrics={},
        )
        decoy = TokenBatchProto.concat([torch.tensor([9.9, 9.9])])
        value_batches = [
            TokenBatchProto.concat(
                [
                    torch.tensor(dense_values[2], dtype=torch.float32),
                    torch.tensor(dense_values[0], dtype=torch.float32),
                ]
            ),
            decoy,
            TokenBatchProto.concat(
                [
                    torch.tensor(dense_values[3], dtype=torch.float32),
                    torch.tensor(dense_values[1], dtype=torch.float32),
                ]
            ),
            decoy,
        ]

        stats, workers = self._run(rollout_items, pack_plan, value_batches)

        expected_advantages, expected_returns = session_token_targets(
            self._controller().advantage_estimator,
            rollout_items,
            [torch.tensor(value, dtype=torch.float32) for value in dense_values],
        )
        expected_counts = sum(torch.tensor(rollout_items[i].labels[1:]).ne(-100).sum().item() for i in range(4))
        self.assertEqual(stats.count, int(expected_counts))

        for worker_index, worker in enumerate(workers):
            rank = pack_plan.ranks[worker_index // 2]
            payload = worker.set_ppo_targets.remote.call_args.args[0]
            advantage_rows = payload[0].chunk()
            return_rows = payload[1].chunk()
            self.assertEqual(len(advantage_rows), len(rank.global_indices))
            self.assertEqual(len(return_rows), len(rank.global_indices))
            for local_index, global_index in enumerate(rank.global_indices):
                torch.testing.assert_close(advantage_rows[local_index], expected_advantages[global_index])
                torch.testing.assert_close(return_rows[local_index], expected_returns[global_index])

    def test_session_decoupled_gae_dispatches_via_prepare_ppo_targets(self):
        # 行为：DecoupledGAE(reward_scope="session") 经 TrainingController._prepare_ppo_targets 跨 DP 重组同会话分段并分发独立解析解。
        estimator = DecoupledGAEAdvantageConfig(
            reward_scope="session",
            actor_gamma=0.9,
            actor_lambda=0.5,
            critic_gamma=0.8,
            critic_lambda=0.25,
            actor_positive_scale=2.0,
            actor_negative_scale=0.5,
            normalize_actor_advantage=True,
        ).build()
        rollout_items = [
            _state(
                uid=0,
                session_id=7,
                rollout_id=10,
                labels=[-100, 5],
                reward={"score": 1.0},
                extra_fields={"agent_trace_segment_index": 1},
            ),
            _state(
                uid=1,
                session_id=8,
                rollout_id=11,
                labels=[7, 8],
                reward={"score": -1.0},
                extra_fields={"agent_trace_segment_index": 0},
            ),
            _state(
                uid=2,
                session_id=7,
                rollout_id=12,
                labels=[9, -100, 11],
                reward={"score": 99.0},
                extra_fields={"agent_trace_segment_index": 0},
            ),
        ]
        dense_values = [[0.6], [0.4], [0.0, 0.2]]
        # 将 session 7 的 seg 0 (global 2) 与 seg 1 (global 0) 分布到不同 DP rank。
        pack_plan = PackPlan(
            ranks=(
                RankPlan(global_indices=(2, 1), steps=(((0, 1),),)),
                RankPlan(global_indices=(0,), steps=(((0,),),)),
            ),
            metrics={},
        )
        value_batches = [
            TokenBatchProto.concat([torch.tensor(dense_values[2]), torch.tensor(dense_values[1])]),
            TokenBatchProto.concat([torch.tensor(dense_values[0])]),
        ]

        stats, workers = self._run(rollout_items, pack_plan, value_batches, data_replicate_size=1, estimator=estimator)

        # 独立解析解：session 7 (V=[0.2, 0.6], R=1) -> A=[0.52, 0.40], G=[0.56, 1.00];
        # session 8 (V=[0.4], R=-1) -> A=[-1.40], G=[-1.00]。缩放后 [0.80, -0.70, 1.04] 按 batch 归一化。
        raw_kept = torch.tensor([0.80, -0.70, 1.04], dtype=torch.float64)
        norm = ((raw_kept - raw_kept.mean()) / (raw_kept.std(unbiased=False) + 1e-8)).float()
        expected_advantages = [norm[0:1], norm[1:2], torch.tensor([0.0, float(norm[2])])]
        expected_returns = [torch.tensor([1.00]), torch.tensor([-1.00]), torch.tensor([0.0, 0.56])]

        self.assertEqual(stats.count, 3)
        for worker, rank in zip(workers, pack_plan.ranks):
            adv_proto, ret_proto = worker.set_ppo_targets.remote.call_args.args[0]
            for local_index, global_index in enumerate(rank.global_indices):
                torch.testing.assert_close(adv_proto.chunk()[local_index], expected_advantages[global_index])
                torch.testing.assert_close(ret_proto.chunk()[local_index], expected_returns[global_index])

    def test_session_gae_rejects_value_count_mismatch(self):
        rollout_items = [_state(uid=0, rollout_id=10, labels=[-100, 5, 6], reward={"score": 1.0})]
        pack_plan = PackPlan(ranks=(RankPlan(global_indices=(0,), steps=(((0,),),)),), metrics={})
        value_batches = [TokenBatchProto.concat([torch.tensor([0.1, 0.2]), torch.tensor([0.3, 0.4])])]

        with self.assertRaisesRegex(ValueError, "Transport rows do not match RankPlan"):
            self._run(rollout_items, pack_plan, value_batches, data_replicate_size=1)

    def test_session_gae_rejects_uncovered_samples(self):
        rollout_items = [
            _state(uid=0, rollout_id=10, labels=[-100, 5], reward={"score": 1.0}),
            _state(uid=1, rollout_id=11, labels=[6, 7], reward={"score": 1.0}),
        ]
        pack_plan = PackPlan(ranks=(RankPlan(global_indices=(0,), steps=(((0,),),)),), metrics={})
        value_batches = [TokenBatchProto.concat([torch.tensor([0.1, 0.2])])]

        with self.assertRaisesRegex(ValueError, "same length"):
            self._run(rollout_items, pack_plan, value_batches, data_replicate_size=1)


class TestGAEFitSkipsGroupAdvantages(unittest.TestCase):
    """回归：GAE 模式下 fit 不能对 token estimator 调用 group advantage compute。"""

    def test_segment_gae_fit_does_not_call_group_estimator(self):
        def _rpc(returns=None):
            return SimpleNamespace(remote=MagicMock(return_value=returns))

        worker = SimpleNamespace(
            get_worker_cfg=_rpc(
                SimpleNamespace(
                    optimizer_steps=1,
                    pack_strategy="legacy",
                    pack_seed=None,
                    pack_extra_buffer_size=0,
                    loss_cfg=SimpleNamespace(loss_reduction="token"),
                )
            ),
            get_data_replicate_size=_rpc(1),
            load_train_batch=_rpc(None),
            release_train_batch=_rpc(None),
            set_residency=_rpc(None),
            critic_collect_values=_rpc(None),
            critic_compute_segment_targets=_rpc(TokenStats.empty()),
            critic_fit=_rpc([]),
            actor_fit=_rpc({}),
        )
        state = _state()
        prepared = {
            "rollout_items": [state],
            "reward_groups": [],
            "batch_attr": {},
            "cluster_rewards": [],
            "distillation_reward_observations": [],
        }
        controller = TrainingController.__new__(TrainingController)
        controller.workers = [worker]
        controller.advantage_estimator = GAEEstimator(reward_scope="segment")
        controller.distillation = SimpleNamespace(task_adv_weight=1.0)
        controller.logger = MagicMock()
        controller._has_critic = True
        controller._prepare_group_targets = MagicMock(side_effect=AssertionError("must not run in GAE mode"))

        with (
            patch.object(controller, "_prepare_rollout_items", return_value=prepared),
            patch.object(
                controller,
                "_build_pack_plan",
                return_value=PackPlan((RankPlan((0,), (((0,),),)),), {}),
            ),
            patch.object(controller, "_prepare_ppo_targets", return_value=TokenStats.empty()),
            patch.object(controller, "_build_trainer_log_info", return_value={}),
            patch.object(controller, "_critic_log_scalars", return_value={}),
            patch("xtuner.v1.rl.trainer.controller.ray.put", side_effect=lambda value: value),
            patch("xtuner.v1.rl.trainer.controller.ray.get", side_effect=lambda value, timeout=None: value),
        ):
            controller.fit([[state]], pack_max_length=16, rollout_idx=1)

        controller._prepare_group_targets.assert_not_called()


class _DummyRole(RoleWorker):
    role_name = "actor"

    def fit(self, batch):  # pragma: no cover - checkpoint tests only
        return {"train_entropy": 0.0, "train_metrics": []}


class TestRoleTrainUpdate(unittest.TestCase):
    """RoleWorker._train_update owns the global step and scheduler stepping."""

    def test_steps_scheduler_only_for_applied_updates(self):
        role = _DummyRole.__new__(_DummyRole)
        role.role_name = "actor"
        role.rank = 0
        role.device = torch.device("cpu")
        role.logger = MagicMock()
        role.loss_cfg = None
        role._global_train_step = 0
        role.lr_scheduler = MagicMock()
        role.engine = SimpleNamespace(
            train_step=MagicMock(
                side_effect=lambda **kwargs: {
                    "logs_info": {},
                    "extra_info": SimpleNamespace(get=lambda: {}),
                    "total_loss": 0.0,
                }
            ),
            clip_grad_norm=MagicMock(return_value=torch.tensor(1.0)),
            step_optimizer=MagicMock(return_value=True),
        )

        # torch.cpu 没有 reset_peak_memory_stats；纯 CPU 环境给 DEVICE_MODULE 打上 create=True 补丁。
        with patch.object(role_worker_module.DEVICE_MODULE, "reset_peak_memory_stats", create=True):
            log_item = RoleWorker._train_update(role, [])

            self.assertEqual(role._global_train_step, 1)
            role.lr_scheduler.step.assert_called_once_with()
            self.assertIn("grad_norm", log_item)

            role.engine.step_optimizer = MagicMock(return_value=False)
            RoleWorker._train_update(role, [])
        self.assertEqual(role._global_train_step, 2)
        self.assertEqual(role.lr_scheduler.step.call_count, 1)


class TestRoleCheckpoint(unittest.TestCase):
    """Role checkpoint owns the global step, scheduler definition and per-rank RNG."""

    @staticmethod
    def _role(
        *,
        scheduler_steps: int = 10,
        initial_lr: float | list[float] = 1e-3,
        warmup_ratio: float = 0,
        lr_type: str = "constant",
    ) -> _DummyRole:
        role = _DummyRole.__new__(_DummyRole)
        role.config = SimpleNamespace(
            lr_cfg=LRConfig(lr_type=lr_type, warmup_ratio=warmup_ratio, lr_min=1e-6),
            scheduler_steps=scheduler_steps,
        )
        role.rank = 0
        role.seed = 0
        role.logger = MagicMock()
        role._global_train_step = 0
        lrs = [initial_lr] if isinstance(initial_lr, float) else initial_lr
        optimizer = torch.optim.AdamW(
            [{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": lr} for lr in lrs],
            lr=lrs[0],
        )
        role.engine = SimpleNamespace(
            optimizer=optimizer,
            save_dcp=MagicMock(),
            load_dcp=MagicMock(),
        )
        role.lr_scheduler = build_lr_scheduler(optimizer, role.config.lr_cfg, scheduler_steps)
        return role

    def test_save_resume_restores_step_scheduler_and_rng(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "actor"
            role = self._role()
            role._global_train_step = 3
            role.lr_scheduler.step()
            expected_lr = role.lr_scheduler.get_last_lr()[0]
            torch.manual_seed(1234)
            expected_rng = torch.get_rng_state().clone()

            role.save(path)
            (path / ".metadata").touch()

            self.assertTrue((path / "role_state.pt").is_file())
            self.assertTrue((path / "rng_state_rank0.pt").is_file())

            torch.manual_seed(9999)
            resumed = self._role(initial_lr=5e-4)
            resumed.resume(path, LoadCheckpointConfig())

            self.assertEqual(resumed._global_train_step, 3)
            self.assertEqual(resumed.engine.optimizer.param_groups[0]["lr"], expected_lr)
            self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))

    def test_resume_without_scheduler_keeps_new_initial_lr(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "actor"
            role = self._role()
            role.lr_scheduler.step()
            role.save(path)
            (path / ".metadata").touch()

            resumed = self._role(initial_lr=5e-4)
            resumed.resume(path, LoadCheckpointConfig(load_scheduler=False))

            self.assertEqual(resumed.engine.optimizer.param_groups[0]["lr"], 5e-4)

    def test_resume_without_scheduler_ignores_changed_scheduler_definition(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "actor"
            role = self._role(scheduler_steps=300)
            role._global_train_step = 7
            for _ in range(50):
                role.lr_scheduler.step()
            role.save(path)
            (path / ".metadata").touch()

            resumed = self._role(scheduler_steps=200, initial_lr=5e-4)
            resumed.resume(path, LoadCheckpointConfig(load_scheduler=False))

            self.assertEqual(resumed._global_train_step, 7)
            self.assertEqual(resumed.engine.optimizer.param_groups[0]["lr"], 5e-4)

    def test_resume_continues_constant_rate_under_a_longer_horizon(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "actor"
            role = self._role(scheduler_steps=300, warmup_ratio=0.05)
            for _ in range(227):
                role.lr_scheduler.step()
            role.save(path)
            (path / ".metadata").touch()

            resumed = self._role(scheduler_steps=2000, warmup_ratio=0.05)
            resumed.resume(path, LoadCheckpointConfig())

            self.assertEqual(resumed.lr_scheduler.last_epoch, 227)
            self.assertEqual(resumed.engine.optimizer.param_groups[0]["lr"], 1e-3)
            resumed.lr_scheduler.step()
            self.assertEqual(resumed.engine.optimizer.param_groups[0]["lr"], 1e-3)

    def test_resume_requires_compatible_rate_in_every_parameter_group(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "actor"
            role = self._role(scheduler_steps=300, initial_lr=[1e-3, 2e-3])
            for _ in range(50):
                role.lr_scheduler.step()
            role.save(path)
            (path / ".metadata").touch()

            resumed = self._role(scheduler_steps=900, initial_lr=[1e-3, 2e-3])
            resumed.resume(path, LoadCheckpointConfig())
            self.assertEqual([group["lr"] for group in resumed.engine.optimizer.param_groups], [1e-3, 2e-3])

            changed_group = self._role(scheduler_steps=900, initial_lr=[1e-3, 3e-3])
            with self.assertRaisesRegex(ValueError, "Scheduler configuration changed"):
                changed_group.resume(path, LoadCheckpointConfig())

    def test_resume_rejects_horizon_extension_during_warmup(self):
        # The first case leaves the saved warmup behind, the second one does not.
        cases = [(100, 6, 0.05, 200), (100, 1, 0.5, 200)]
        for saved_steps, step, warmup_ratio, resumed_steps in cases:
            with self.subTest(saved_steps=saved_steps, step=step, warmup_ratio=warmup_ratio):
                with tempfile.TemporaryDirectory() as tmpdir:
                    path = Path(tmpdir) / "actor"
                    role = self._role(scheduler_steps=saved_steps, warmup_ratio=warmup_ratio)
                    for _ in range(step):
                        role.lr_scheduler.step()
                    role.save(path)
                    (path / ".metadata").touch()

                    resumed = self._role(scheduler_steps=resumed_steps, warmup_ratio=warmup_ratio)
                    with self.assertRaisesRegex(ValueError, "Scheduler configuration changed"):
                        resumed.resume(path, LoadCheckpointConfig())

    def test_resume_rejects_shorter_horizon(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "actor"
            role = self._role(scheduler_steps=300)
            for _ in range(50):
                role.lr_scheduler.step()
            role.save(path)
            (path / ".metadata").touch()

            resumed = self._role(scheduler_steps=200)
            with self.assertRaisesRegex(ValueError, "Scheduler configuration changed"):
                resumed.resume(path, LoadCheckpointConfig())

    def test_resume_rejects_decay_schedule_even_when_rate_matches(self):
        # At step 0 both cosine horizons prescribe the initial rate, but future rates differ.
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "actor"
            role = self._role(scheduler_steps=100, lr_type="cosine")
            role.save(path)
            (path / ".metadata").touch()

            resumed = self._role(scheduler_steps=200, lr_type="cosine")
            with self.assertRaisesRegex(ValueError, "Scheduler configuration changed"):
                resumed.resume(path, LoadCheckpointConfig())

    def test_resume_rejects_changed_scheduler_config(self):
        # The saved step lies inside the longer warmup, where the new schedule runs at another rate.
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "actor"
            role = self._role(scheduler_steps=10, warmup_ratio=0.5)
            role.lr_scheduler.step()
            role.save(path)
            (path / ".metadata").touch()

            resumed = self._role(scheduler_steps=20, warmup_ratio=0.5)
            with self.assertRaisesRegex(ValueError, "Scheduler configuration changed"):
                resumed.resume(path, LoadCheckpointConfig())


class TestEmptySchedulePackTargets(unittest.TestCase):
    """空调度 pack () 的角色级 loss 字段契约（PPO critic targets 与 actor 可选字段）。"""

    @staticmethod
    def _critic() -> CriticWorker:
        critic = CriticWorker.__new__(CriticWorker)
        critic.rank = 0
        critic.seed = 0
        critic.sp_mesh = SimpleNamespace(size=lambda: 1)
        critic.device = torch.device("cpu")
        critic.config = SimpleNamespace(
            model_cfg=Qwen3Dense0P6BConfig(),
            num_passes=1,
            optimizer_steps_per_pass=1,
            loss_cfg=CriticLossConfig(),
        )
        critic.engine = MagicMock()
        critic.engine.train_step.return_value = {
            "logs_info": {},
            "extra_info": SimpleNamespace(get=lambda: {}),
        }
        critic.engine.clip_grad_norm.return_value = torch.tensor(1.0)
        critic.engine.step_optimizer.return_value = False
        critic.lr_scheduler = None
        critic.loss_cfg = None
        critic.logger = MagicMock()
        critic._global_train_step = 0
        critic._profile_step = set()
        critic._profile_time = False
        critic._profile_memory = False
        critic._model_on_device = True
        critic._optimizer_on_device = True
        return critic

    @staticmethod
    def _batch() -> TrainBatch:
        state = RolloutState(rollout_id=1, group_id=0, message=[], prompt_ids=[1], response_ids=[2, 3])
        state.set_training_fields(input_ids=[1, 2, 3], labels=[-100, 2, 3], logprobs=None)
        batch = TrainBatch(
            [state],
            RankPlan(global_indices=(0,), steps=(((0,), ()),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": ["returns", "old_values"],
                "has_routed_experts": False,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=4,
            model_cfg=SimpleNamespace(n_routed_experts=0),  # type: ignore[arg-type]
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_old_values([torch.zeros(1, 2)])
        batch.set_ppo_targets(TokenBatchProto.concat([torch.zeros(2)]), TokenBatchProto.concat([torch.zeros(2)]))
        return batch

    def test_critic_fit_materializes_empty_pack_targets(self):
        # 行为：CriticWorker.fit 的真实 pack 与空 pack () 都带 returns/old_values，并可构建 loss 上下文。
        batch = self._batch()
        critic = self._critic()
        spec = critic._pack_spec(batch, loss_keys=("returns", "old_values"))

        for pack in batch.iter_packs([(0,), ()], spec):
            self.assertIsNotNone(pack.loss_fields["returns"])
            self.assertIsNotNone(pack.loss_fields["old_values"])
            self.assertIsNotNone(CriticLossConfig().build(pack.loss_fields, like=pack.seq_ctx))

        # torch.cpu 没有 reset_peak_memory_stats；纯 CPU 环境给 DEVICE_MODULE 打上 create=True 补丁。
        with patch.object(role_worker_module.DEVICE_MODULE, "reset_peak_memory_stats", create=True):
            log_item = critic.fit(batch)

        self.assertEqual(len(log_item["train_metrics"]), 1)
        critic.engine.train_step.assert_called_once()


class TestActorStageLossKeys(unittest.TestCase):
    """Actor Stage 1/2/4 的 pack 字段选择：rollout_logprobs 仅在 batch 启用时请求。"""

    @staticmethod
    def _actor() -> ActorWorker:
        actor = ActorWorker.__new__(ActorWorker)
        actor.sp_mesh = SimpleNamespace(size=lambda: 1)
        actor.device = torch.device("cpu")
        actor.config = SimpleNamespace(distillation_config=None, model_cfg=Qwen3Dense0P6BConfig())
        return actor

    @staticmethod
    def _batch(*, logprobs: list[float] | None, pack_loss_keys: tuple[str, ...]) -> TrainBatch:
        state = RolloutState(rollout_id=1, group_id=0, message=[], prompt_ids=[1], response_ids=[2, 3])
        state.set_training_fields(
            input_ids=[1, 2, 3],
            labels=[-100, 2, 3],
            logprobs=logprobs,
        )
        batch = TrainBatch(
            [state],
            RankPlan(global_indices=(0,), steps=(((0,), ()),)),
            {
                "rollout_idx": 0,
                "use_3d_position_ids": False,
                "pack_loss_keys": list(pack_loss_keys),
                "has_routed_experts": False,
            },
            DistillationTrainerAdapter(None),
            pack_max_length=4,
            model_cfg=Qwen3Dense0P6BConfig(),
            teacher_loss_keys=[],
            distillation_config=None,
        )
        batch.set_advantages([1.0])
        return batch

    def test_missing_rollout_logprobs_is_none_for_real_and_empty_packs(self):
        # 行为：has_rollout_logprobs=False 时 Stage 1/4 均不请求 rollout_logprobs，真实与空 pack 都保持 None。
        actor = self._actor()
        batch = self._batch(logprobs=None, pack_loss_keys=())
        for include_teacher_keys in (False, True):
            keys = actor._stage_loss_keys(batch, include_teacher_keys=include_teacher_keys)
            self.assertNotIn("rollout_logprobs", keys)
            spec = actor._pack_spec(batch, loss_keys=keys)
            for pack in batch.iter_packs([(0,), ()], spec):
                self.assertIsNone(pack.loss_fields["rollout_logprobs"])

    def test_enabled_rollout_logprobs_is_present_for_real_and_empty_packs(self):
        # 行为：batch 启用 rollout_logprobs 时真实与空 pack 都携带该字段。
        actor = self._actor()
        batch = self._batch(logprobs=[0.0, -0.1, -0.2], pack_loss_keys=("rollout_logprobs",))
        keys = actor._stage_loss_keys(batch, include_teacher_keys=False)
        self.assertIn("rollout_logprobs", keys)
        spec = actor._pack_spec(batch, loss_keys=keys)
        for pack in batch.iter_packs([(0,), ()], spec):
            self.assertIsNotNone(pack.loss_fields["rollout_logprobs"])


class _InputValueCritic(CriticWorker):
    def forward_only(self, seq_ctx):
        return seq_ctx.input_ids.float().unsqueeze(-1)


class TestCriticSPAndSessionTargets(DistributedTestBase):
    @property
    def world_size(self) -> int:
        return 6

    def test_sp_values_restore_cross_dp_session_targets(self):
        dist.init_process_group(
            "gloo",
            init_method=f"file://{self.file_name}",
            rank=self.rank,
            world_size=self.world_size,
        )
        try:
            mesh = init_data_mesh("cpu", 2)
            rank = dist.get_rank()
            states = [
                _state(
                    rollout_id=0,
                    session_id=9,
                    input_ids=[30, 31, 32, 33],
                    labels=[-100, -100, 32, 33],
                    reward={"score": 2.0},
                    extra_fields={"agent_trace_segment_index": 1},
                ),
                _state(
                    rollout_id=1,
                    session_id=9,
                    input_ids=[10, 11, 12],
                    labels=[-100, 11, 12],
                    reward={"score": 0.0},
                    extra_fields={"agent_trace_segment_index": 0},
                ),
                _state(
                    rollout_id=2,
                    session_id=10,
                    input_ids=[50, 51, 52, 53, 54],
                    labels=[-100, -100, -100, 53, 54],
                    reward={"score": -1.0},
                    extra_fields={"agent_trace_segment_index": 0},
                ),
            ]
            plan = PackPlan(
                ranks=(
                    RankPlan(global_indices=(1,), steps=(((0,),),)),
                    RankPlan(global_indices=(2, 0), steps=(((0, 1),),)),
                    RankPlan(global_indices=(), steps=(((),),)),
                ),
                metrics={},
            )
            rank_plan = plan.ranks[rank // 2]
            batch = TrainBatch(
                [states[index] for index in rank_plan.global_indices],
                rank_plan,
                {
                    "rollout_idx": 0,
                    "use_3d_position_ids": False,
                    "pack_loss_keys": ["returns", "old_values"],
                    "has_routed_experts": False,
                },
                DistillationTrainerAdapter(None),
                pack_max_length=9,
                model_cfg=SimpleNamespace(n_routed_experts=0),
                teacher_loss_keys=[],
                distillation_config=None,
            )
            critic = _InputValueCritic.__new__(_InputValueCritic)
            critic.sp_mesh = mesh["sp"]
            critic.device = torch.device("cpu")
            critic.config = SimpleNamespace(
                offload_rollout_routed_experts=False,
                model_cfg=Qwen3Dense0P6BConfig(),
            )
            critic.engine = SimpleNamespace(_maybe_precompute_float8_dynamic_scale_for_fsdp=MagicMock())

            value_payload = critic.collect_values(batch, return_values=rank % 2 == 0)
            if rank % 2 == 1:
                self.assertIsNone(value_payload)
            elif rank == 4:
                self.assertEqual(value_payload.lengths.numel(), 0)

            payloads = [None] * self.world_size
            dist.all_gather_object(payloads, value_payload)
            rows_by_dp = [payloads[index] for index in (0, 2, 4)]
            self.assertTrue(all(payload is not None for payload in rows_by_dp))
            values = plan.restore_rows(rows_by_dp)
            expected_values = [torch.tensor(state.input_ids[:-1], dtype=torch.float32) for state in states]
            for actual, expected in zip(values, expected_values):
                torch.testing.assert_close(actual, expected)

            estimator = GAEEstimator(reward_scope="session", normalize_actor_advantage=True)
            advantages, returns = session_token_targets(estimator, states, values)
            expected_advantages, expected_returns = session_token_targets(
                estimator,
                states,
                expected_values,
            )
            batch.set_ppo_targets(
                TokenBatchProto.concat([advantages[index] for index in rank_plan.global_indices]),
                TokenBatchProto.concat([returns[index] for index in rank_plan.global_indices]),
            )
            batch.require_targets("critic")

            full_pack = _pack(batch, batch.plan.steps[0][0])
            if not rank_plan.global_indices:
                torch.testing.assert_close(full_pack.loss_fields["old_values"], torch.zeros(1, 9))
                torch.testing.assert_close(full_pack.loss_fields["returns"], torch.zeros(1, 9))
            for field, expected_rows in (
                ("advantages", expected_advantages),
                ("returns", expected_returns),
            ):
                for local_index, row in batch.unpack_rows(full_pack, full_pack.loss_fields[field]):
                    global_index = rank_plan.global_indices[local_index]
                    torch.testing.assert_close(row.flatten(), expected_rows[global_index])
        finally:
            dist.destroy_process_group()
