"""RL 训练数据构造的 contract 测试（loop 侧 canonicalize + controller 侧调度准备）。

重构后训练数据构造分三段，本文件只测 loop 侧与 controller 侧的公开纯逻辑，不启动
trainer、Ray worker、模型或 rollout backend：

- loop 侧 ``canonicalize_train_fields``：基类为 prompt+response 型样本构造统一全序列字段
  （``input_ids``/``labels``/``logprobs`` 等长、未 shift）并发布 ``TrainMeta``；
  localhost/sandbox 复用基类实现，训练字段由 trainer 入口检查。
- controller 侧 ``TrainingController._prepare_rollout_items``：只消费 ``TrainMeta`` 摘要，
  完成组级 reward 分组；pack_plan 固定后再计算 advantage，不构造训练张量。
- token 级张量构造与 pack 物化在 training worker 侧（见 ``test_training_worker_rank.py``）；
  index-only 打包计划见 ``test_pack.py``。

当前测试点：
- 无效 rollout group 由 trainer 入口丢弃；缺 reward 在 task_adv_weight>0 时 fail fast，=0 时零 advantage 参训。
- 同一个 prompt 下多个 response 各自使用对应 reward / advantage；advantage 统计只计监督位。
- controller 依赖 ``set_training_fields`` 发布的 ``TrainMeta``，缺失时 fail fast。
- shuffle 只打乱调度顺序，items 与 advantages 的配对关系保持不变。
- 批级 3D position 布局位由 meta 推导（use_3d_position_ids）。
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from xtuner.v1.data_proto.rl_data import (
    RolloutState,
    SampleParams,
    Status,
    validate_train_group,
)
from xtuner.v1.rl.agent_loop.agent_loop import AgentLoop
from xtuner.v1.rl.agent_loop.localhost_agent_loop.agent_in_localhost_loop import AgentInLocalhostLoop
from xtuner.v1.rl.agent_loop.sandbox_agent_loop.agent_in_sandbox_loop import AgentInSandboxLoop
from xtuner.v1.rl.agent_loop_manager.produce_utils import take_train_batch
from xtuner.v1.rl.distillation import DistillationTrainerAdapter, RolloutTeacherScorer
from xtuner.v1.rl.replay_buffer import SyncReplayBufferConfig
from xtuner.v1.rl.trainer.controller import TrainingController


class _FakeAdvantageEstimator:
    def __init__(self, values: list[float]):
        self.values = values
        self.calls = []

    def compute(self, rewards_tensor, group):
        self.calls.append((rewards_tensor.clone(), group))
        return torch.tensor(self.values[: len(group)], dtype=torch.float32)


class _PromptResponseLoop(AgentLoop):
    """最小具体子类：single-turn 等prompt+response loop 通过继承获得基类 canonicalize 实现。"""

    async def generate_sample(self, rollout_state: RolloutState, **kwargs) -> RolloutState:
        return rollout_state


class TestAgentLoopCanonicalizeTrainFields(unittest.TestCase):
    """基类默认实现：为 prompt+response 型样本构造统一全序列字段。"""

    def _make_loop(self) -> AgentLoop:
        loop = _PromptResponseLoop.__new__(_PromptResponseLoop)
        loop.logger = MagicMock()
        loop.tokenizer = MagicMock(return_value={"input_ids": torch.tensor([[999, 998]])})
        return loop

    def _state(
        self,
        *,
        uid: int = 1,
        prompt_ids: list[int] | None = None,
        response_ids: list[int] | None = None,
        response: str | None = "response",
        logprobs: list[float] | None = None,
        status: Status = Status.COMPLETED,
        extra_fields: dict | None = None,
        input_ids: list[int] | None = None,
        labels: list[int] | None = None,
        position_ids: np.ndarray | None = None,
    ) -> RolloutState:
        return RolloutState(
            rollout_id=uid,
            group_id=1,
            message=[{"role": "user", "content": "prompt"}],
            prompt_ids=prompt_ids if prompt_ids is not None else [10, 11, 12],
            response=response,
            response_ids=response_ids if response_ids is not None else [20, 21, 22],
            logprobs=logprobs,
            status=status,
            finish_reason="stop" if status == Status.COMPLETED else "error",
            extra_fields=extra_fields or {},
            input_ids=input_ids,
            labels=labels,
            position_ids=position_ids,
        )

    def test_builds_full_sequence_fields(self):
        # prompt+response 样本构造统一约定：三者等长，labels 全监督，logprobs 前补 0。
        loop = self._make_loop()
        state = self._state(response_ids=[20, 21, 22], logprobs=[0.1, 0.2, 0.3])

        returned = loop.canonicalize_train_fields([state])

        self.assertIs(returned[0], state)
        self.assertEqual(state.input_ids, [10, 11, 12, 20, 21, 22])
        self.assertEqual(state.labels, [-100, -100, -100, 20, 21, 22])
        self.assertEqual(state.logprobs, [0.0, 0.0, 0.0, 0.1, 0.2, 0.3])
        self.assertEqual(state.status, Status.COMPLETED)

    def test_tokenizer_fallback_when_response_ids_missing(self):
        loop = self._make_loop()
        state = self._state(response="ok")
        state.response_ids = None

        loop.canonicalize_train_fields([state])

        loop.tokenizer.assert_called_once_with("ok", return_tensors="pt")
        self.assertEqual(state.response_ids, [999, 998])
        self.assertEqual(state.input_ids, [10, 11, 12, 999, 998])
        self.assertEqual(state.labels, [-100, -100, -100, 999, 998])

    def test_flattens_tensor_response_ids(self):
        # rollout backend 可能返回 Tensor 形态的 response_ids，构造前需 flatten。
        loop = self._make_loop()
        state = self._state()
        state.response_ids = torch.tensor([[20, 21, 22]])

        loop.canonicalize_train_fields([state])

        self.assertEqual(state.response_ids, [20, 21, 22])
        self.assertEqual(state.input_ids, [10, 11, 12, 20, 21, 22])

    def test_vlm_uses_train_prompt_ids(self):
        # VLM 分支用 extra_fields["train_prompt_ids"] 作为训练 prompt 构造全序列。
        loop = self._make_loop()
        state = self._state(prompt_ids=[1], response_ids=[102, 103], extra_fields={"train_prompt_ids": [100, 101]})

        loop.canonicalize_train_fields([state])

        self.assertEqual(state.input_ids, [100, 101, 102, 103])
        self.assertEqual(state.labels, [-100, -100, 102, 103])

    def test_logprobs_stay_none_when_missing(self):
        loop = self._make_loop()
        state = self._state(logprobs=None)

        loop.canonicalize_train_fields([state])

        self.assertIsNone(state.logprobs)

    def test_agentic_state_with_input_ids_is_untouched(self):
        # 已有 input_ids 的全序列样本（agentic loop 产出）满足约定，零改动。
        loop = self._make_loop()
        state = self._state(input_ids=[30, 31, 40], labels=[-100, -100, 40], logprobs=[0.0, -0.1, -0.2])
        before = (list(state.input_ids), list(state.labels), list(state.logprobs))

        loop.canonicalize_train_fields([state])

        self.assertEqual((state.input_ids, state.labels, state.logprobs), before)
        loop.tokenizer.assert_not_called()

    def test_existing_full_sequence_fields_are_validated(self):
        loop = self._make_loop()
        state = self._state(input_ids=[30, 31, 40], labels=[40], logprobs=None)
        loop.canonicalize_train_fields([state])
        self.assertEqual(state.status, Status.FAILED)
        self.assertIn("labels length mismatch", state.error_msg)
        with self.assertRaisesRegex(ValueError, "COMPLETED"):
            validate_train_group([state], task_name="test")
        loop.tokenizer.assert_not_called()

    def test_non_completed_state_is_skipped(self):
        loop = self._make_loop()
        state = self._state(status=Status.FAILED)

        loop.canonicalize_train_fields([state])

        self.assertIsNone(state.input_ids)
        self.assertIsNone(state.labels)
        self.assertEqual(state.status, Status.FAILED)

    def test_writes_train_meta_fields(self):
        # canonicalize 通过后写下游调度消费的轻量统计：训练长度、prompt/response 长度、
        # 监督 token 数与 position 布局。
        loop = self._make_loop()
        state = self._state(response_ids=[20, 21, 22], logprobs=[0.1, 0.2, 0.3])

        loop.canonicalize_train_fields([state])

        self.assertEqual(state.num_tokens, 5)
        assert state.train_meta is not None
        self.assertEqual(state.train_meta.prompt_length, 3)
        self.assertEqual(state.train_meta.response_length, 3)
        self.assertEqual(state.train_meta.supervised_tokens, 3)
        self.assertEqual(state.train_meta.position_layout, "1d")

    def test_train_meta_uses_train_prompt_ids_and_mrope_layout(self):
        # VLM 分支 prompt 长度取 train_prompt_ids；3D position_ids 标记 mrope_3d 布局。
        loop = self._make_loop()
        state = self._state(
            prompt_ids=[1],
            response_ids=[102, 103],
            extra_fields={"train_prompt_ids": [100, 101]},
            position_ids=np.array([[[0, 1, 2]], [[0, 1, 2]], [[0, 1, 2]]], dtype=np.int64),
        )

        loop.canonicalize_train_fields([state])

        self.assertEqual(state.num_tokens, 3)
        assert state.train_meta is not None
        self.assertEqual(state.train_meta.prompt_length, 2)
        self.assertEqual(state.train_meta.position_layout, "mrope_3d")

    def test_train_meta_prompt_length_falls_back_to_unsupervised_count(self):
        # prompt_ids 缺失时 prompt 长度退回 shifted_labels 的非监督位计数（与旧 data_info 口径一致）。
        loop = self._make_loop()
        state = self._state()
        state.prompt_ids = None
        state.input_ids = [30, 31, 40, 41]
        state.labels = [-100, -100, 40, 41]

        loop.canonicalize_train_fields([state])

        self.assertEqual(state.num_tokens, 3)
        assert state.train_meta is not None
        self.assertEqual(state.train_meta.prompt_length, 1)
        self.assertEqual(state.train_meta.supervised_tokens, 2)

    def test_missing_prompt_ids_marks_sample_failed(self):
        loop = self._make_loop()
        state = self._state()
        state.prompt_ids = None
        loop.canonicalize_train_fields([state])
        self.assertEqual(state.status, Status.FAILED)
        self.assertIn("Prompt ids cannot be None or empty", state.error_msg)

    def test_empty_response_marks_sample_failed(self):
        for response_ids in ([20, 21], []):
            with self.subTest(response_ids=response_ids):
                loop = self._make_loop()
                state = self._state(response="", response_ids=response_ids)
                loop.canonicalize_train_fields([state])
                self.assertEqual(state.status, Status.FAILED)
                self.assertIn("response must be non-empty", state.error_msg)

    def test_construction_error_marks_only_that_sample(self):
        loop = self._make_loop()
        bad, good = self._state(uid=1), self._state(uid=2)
        bad.prompt_ids = None
        loop.canonicalize_train_fields([bad, good])
        self.assertEqual(bad.status, Status.FAILED)
        self.assertIsNotNone(good.input_ids)
        self.assertEqual(good.status, Status.COMPLETED)

    def test_externalized_completed_state_is_skipped(self):
        from xtuner.v1.data_proto.payload_ref import PayloadRef
        from xtuner.v1.data_proto.rl_data import TrainMeta

        loop = self._make_loop()
        already_externalized = RolloutState(
            message=[{"role": "user", "content": "hi"}],
            rollout_id=10,
            uid=10,
            status=Status.COMPLETED,
            prompt_ids=None,
            input_ids=None,
            labels=None,
            response="ok",
            train_meta=TrainMeta(
                prompt_length=4,
                response_length=2,
                supervised_tokens=2,
                position_layout="1d",
                has_rollout_logprobs=False,
                has_routed_experts=False,
                segment_index=None,
            ),
            trajectory_ref=PayloadRef(
                backend="mooncake",
                kind="trajectory",
                payload={"stage_refs": {"default": {"manifest_key": "k/manifest"}}},
                nbytes=64,
                lease_key="mooncake:trajectory:k",
            ),
        )
        fresh = self._state(uid=11)
        loop.canonicalize_train_fields([already_externalized, fresh])
        self.assertEqual(already_externalized.status, Status.COMPLETED)
        self.assertIsNone(already_externalized.error_msg)
        self.assertIsNone(already_externalized.input_ids)
        self.assertEqual(fresh.status, Status.COMPLETED)
        self.assertIsNotNone(fresh.input_ids)


class TestAgenticLoopCanonicalizeTrainFields(unittest.TestCase):
    """localhost/sandbox 各自的覆写：trace 全序列字段只做统一约定校验。"""

    AGENTIC_LOOP_CLASSES = (AgentInLocalhostLoop, AgentInSandboxLoop)

    def _make_loop(self, loop_cls):
        loop = loop_cls.__new__(loop_cls)
        loop.logger = MagicMock()
        return loop

    def _agentic_state(
        self,
        *,
        uid: int = 1,
        status: Status = Status.COMPLETED,
        input_ids: list[int] | None = None,
        labels: list[int] | None = None,
        logprobs: list[float] | None = None,
    ) -> RolloutState:
        return RolloutState(
            rollout_id=uid,
            group_id=1,
            message=[{"role": "user", "content": "prompt"}],
            prompt_ids=[10, 11],
            response="ok",
            response_ids=[20, 21],
            status=status,
            finish_reason="stop",
            input_ids=input_ids,
            labels=labels,
            logprobs=logprobs,
        )

    def test_valid_full_sequence_state_is_unchanged(self):
        for loop_cls in self.AGENTIC_LOOP_CLASSES:
            with self.subTest(loop_cls=loop_cls.__name__):
                loop = self._make_loop(loop_cls)
                state = self._agentic_state(
                    input_ids=[30, 31, 40, 41, 42],
                    labels=[-100, -100, 40, 41, 42],
                    logprobs=[0.0, -0.1, -0.2, -0.3, -0.4],
                )

                returned = loop.canonicalize_train_fields([state])

                self.assertIs(returned[0], state)
                self.assertEqual(state.status, Status.COMPLETED)
                self.assertIsNone(state.error_msg)
                loop.logger.error.assert_not_called()

    def test_labels_length_mismatch_marks_sample_failed(self):
        for loop_cls in self.AGENTIC_LOOP_CLASSES:
            with self.subTest(loop_cls=loop_cls.__name__):
                loop = self._make_loop(loop_cls)
                state = self._agentic_state(input_ids=[30, 31, 40, 41, 42], labels=[-100, -100, 40, 41])
                loop.canonicalize_train_fields([state])
                self.assertEqual(state.status, Status.FAILED)
                self.assertIn("labels length mismatch", state.error_msg)

    def test_missing_labels_rejected_at_admission(self):
        for loop_cls in self.AGENTIC_LOOP_CLASSES:
            with self.subTest(loop_cls=loop_cls.__name__):
                loop = self._make_loop(loop_cls)
                state = self._agentic_state(input_ids=[30, 31, 40, 41, 42], labels=None)
                loop.canonicalize_train_fields([state])
                self.assertEqual(state.status, Status.FAILED)
                self.assertIn("Training input_ids and labels must be full and aligned", state.error_msg)

    def test_logprobs_length_mismatch_marks_sample_failed(self):
        for loop_cls in self.AGENTIC_LOOP_CLASSES:
            with self.subTest(loop_cls=loop_cls.__name__):
                loop = self._make_loop(loop_cls)
                state = self._agentic_state(
                    input_ids=[30, 31, 40, 41, 42],
                    labels=[-100, -100, 40, 41, 42],
                    logprobs=[0.0, -0.1, -0.2],
                )
                loop.canonicalize_train_fields([state])
                self.assertEqual(state.status, Status.FAILED)
                self.assertIn("logprobs length mismatch", state.error_msg)

    def test_writes_train_meta_for_valid_states(self):
        for loop_cls in self.AGENTIC_LOOP_CLASSES:
            with self.subTest(loop_cls=loop_cls.__name__):
                loop = self._make_loop(loop_cls)
                state = self._agentic_state(
                    input_ids=[30, 31, 40, 41, 42],
                    labels=[-100, -100, 40, 41, 42],
                    logprobs=[0.0, -0.1, -0.2, -0.3, -0.4],
                )

                loop.canonicalize_train_fields([state])

                self.assertEqual(state.num_tokens, 4)
                assert state.train_meta is not None
                self.assertEqual(state.train_meta.prompt_length, 2)
                self.assertEqual(state.train_meta.response_length, 2)
                self.assertEqual(state.train_meta.supervised_tokens, 3)
                self.assertEqual(state.train_meta.position_layout, "1d")

    def test_train_meta_skipped_for_invalid_states(self):
        # FAILED 与无 input_ids 的样本不写轻量统计。
        for loop_cls in self.AGENTIC_LOOP_CLASSES:
            with self.subTest(loop_cls=loop_cls.__name__):
                loop = self._make_loop(loop_cls)
                failed = self._agentic_state(status=Status.FAILED)
                eval_state = self._agentic_state()

                loop.canonicalize_train_fields([failed, eval_state])

                self.assertIsNone(failed.num_tokens)
                self.assertIsNone(failed.train_meta)
                self.assertIsNone(eval_state.num_tokens)
                self.assertIsNone(eval_state.train_meta)

    def test_state_without_input_ids_is_skipped(self):
        # eval 态样本显式置空训练字段且 COMPLETED，不能被构造或校验。
        for loop_cls in self.AGENTIC_LOOP_CLASSES:
            with self.subTest(loop_cls=loop_cls.__name__):
                loop = self._make_loop(loop_cls)
                state = self._agentic_state()

                loop.canonicalize_train_fields([state])

                self.assertIsNone(state.input_ids)
                self.assertEqual(state.status, Status.COMPLETED)
                loop.logger.error.assert_not_called()

    def test_non_completed_state_is_skipped(self):
        for loop_cls in self.AGENTIC_LOOP_CLASSES:
            with self.subTest(loop_cls=loop_cls.__name__):
                loop = self._make_loop(loop_cls)
                state = self._agentic_state(status=Status.FAILED)

                loop.canonicalize_train_fields([state])

                self.assertIsNone(state.input_ids)
                self.assertEqual(state.status, Status.FAILED)
                loop.logger.error.assert_not_called()


class TestPrepareRolloutItems(unittest.TestCase):
    """TrainingController._prepare_rollout_items 合同：组级 advantage 与 data_info 统计。

    controller 只消费 set_training_fields 发布的 TrainMeta（缺失即 fail fast；组级
    状态/对齐校验由 trainer 入口保证）；shift/张量化/pack 物化在 training worker 侧
    （见 test_training_worker_rank.py），本类不构造任何训练张量。
    """

    def _build_controller(self, advantages: list[float], task_adv_weight: float = 1.0) -> TrainingController:
        controller = TrainingController.__new__(TrainingController)
        controller.advantage_estimator = _FakeAdvantageEstimator(advantages)
        controller.task_adv_weight = task_adv_weight
        controller.distillation = DistillationTrainerAdapter(None)
        controller.logger = MagicMock()
        controller._has_critic = False
        controller.workers = [
            SimpleNamespace(
                set_advantages=SimpleNamespace(remote=MagicMock(return_value=None)),
                get_data_replicate_size=SimpleNamespace(remote=MagicMock(return_value=1)),
            )
        ]
        return controller

    @staticmethod
    def _plan(sample_count: int):
        from xtuner.v1.rl.trainer.pack import PackPlan, RankPlan

        indices = tuple(range(sample_count))
        return PackPlan(ranks=(RankPlan(global_indices=indices, steps=((indices,),)),), metrics={})

    def _prepare(self, controller, data_groups):
        prepared = controller._prepare_rollout_items(data_groups, rollout_idx=0)

        plan = self._plan(len(prepared["rollout_items"]))
        with patch("xtuner.v1.rl.trainer.controller.ray.get", side_effect=lambda value, timeout=None: value):
            advantages = controller._prepare_group_targets(prepared, plan)
        return (
            prepared["rollout_items"],
            advantages,
            controller._build_trainer_log_info(prepared, pack_plan=plan, log_infos=[], advantages=advantages),
            prepared["batch_attr"]["use_3d_position_ids"],
        )

    def _state(
        self,
        *,
        uid: int = 1,
        group_id: int = 1,
        prompt_ids: list[int] | None = None,
        response_ids: list[int] | None = None,
        logprobs: list[float] | None = None,
        supervised_mask: list[int] | None = None,
        reward: dict | None = None,
        status: Status = Status.COMPLETED,
        response: str = "response",
        position_ids: np.ndarray | None = None,
        input_ids: list[int] | None = None,
        labels: list[int] | None = None,
        write_meta: bool = True,
    ) -> RolloutState:
        resolved_prompt_ids = prompt_ids if prompt_ids is not None else [10, 11, 12]
        resolved_response_ids = response_ids if response_ids is not None else [20, 21, 22]
        state = RolloutState(
            rollout_id=uid,
            group_id=group_id,
            message=[{"role": "user", "content": f"prompt {group_id}"}],
            prompt_ids=resolved_prompt_ids,
            response=response,
            response_ids=resolved_response_ids,
            logprobs=logprobs,
            reward=reward if reward is not None else {"score": 1.0},
            status=status,
            finish_reason="stop" if status == Status.COMPLETED else "error",
            position_ids=position_ids,
            input_ids=input_ids,
            labels=labels,
            response_model_steps=[1] * len(resolved_response_ids),
        )
        if input_ids is None:
            # prompt+response 样本：模拟 loop 侧 canonicalize 后的最终形态（语义洞直接烙在 labels）。
            resp_ids = list(resolved_response_ids)
            state.input_ids = list(resolved_prompt_ids) + resp_ids
            if supervised_mask is None:
                state.labels = [-100] * len(resolved_prompt_ids) + resp_ids
            else:
                state.labels = [-100] * len(resolved_prompt_ids) + [
                    resp_id if flag else -100 for resp_id, flag in zip(resp_ids, supervised_mask)
                ]
            if state.logprobs is not None:
                state.logprobs = [0.0] * len(resolved_prompt_ids) + list(state.logprobs)
        if write_meta:
            state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        return state

    def test_noncontiguous_session_reuses_original_advantage(self):
        controller = self._build_controller([1.5, -2.0])
        states = [self._state(uid=i, reward={"score": score}) for i, score in enumerate([1.0, 3.0, 1.0])]
        for state, session_id in zip(states, [10, 20, 10]):
            state.session_id = session_id

        rewards, representatives, indices = controller._cluster_group_rewards(states)

        self.assertEqual(rewards, [1.0, 3.0])
        self.assertEqual([state.rollout_id for state in representatives], [0, 1])
        self.assertEqual(indices, [0, 1, 0])
        self.assertEqual(controller._compute_group_advantages(rewards, representatives, indices), [1.5, -2.0, 1.5])

    def test_prepare_defers_estimator_until_after_plan(self):
        controller = self._build_controller([1.0])
        prepared = controller._prepare_rollout_items([[self._state()]], rollout_idx=0)
        self.assertEqual(controller.advantage_estimator.calls, [])
        self.assertNotIn("advantages", prepared)
        with patch("xtuner.v1.rl.trainer.controller.ray.get", side_effect=lambda value, timeout=None: value):
            self.assertEqual(controller._prepare_group_targets(prepared, self._plan(1)), [1.0])
        self.assertEqual(len(controller.advantage_estimator.calls), 1)

    def test_critic_batch_requires_target_padding_fields(self):
        controller = self._build_controller([1.0])
        controller._has_critic = True

        prepared = controller._prepare_rollout_items([[self._state()]], rollout_idx=0)

        self.assertEqual(prepared["batch_attr"]["pack_loss_keys"], ["returns", "old_values"])

    def test_returns_items_with_per_sample_advantages(self):
        # controller 只做调度准备：states 原样透传，advantage 逐样本对齐，不构造训练张量。
        controller = self._build_controller([1.5])
        state = self._state(
            response_ids=[20, 21, 22],
            logprobs=[0.1, 0.2, 0.3],
            supervised_mask=[1, 0, 1],
            reward={"score": 1.0},
        )

        items, advantages, info, use_3d = self._prepare(controller, [[state]])

        self.assertEqual(len(items), 1)
        self.assertIs(items[0], state)
        self.assertEqual(advantages, [1.5])
        self.assertFalse(use_3d)
        self.assertEqual(info["training_samples"], 1)
        self.assertEqual(info["training_tokens"], 5)
        self.assertEqual(info["rewards/mean"], 1.0)
        # response_len/prompt_len 由 meta 字段推导（labels 是唯一监督载体：语义洞不计入）。
        self.assertEqual(info["response_len/mean"], 2.0)
        self.assertEqual(info["prompt_len/mean"], 3.0)

    def test_multi_sample_group_uses_each_sample_reward_and_advantage(self):
        # 同一个 prompt 下的多个 response 要分别使用自己的 reward 和 advantage。
        controller = self._build_controller([1.5, -2.0])
        first = self._state(uid=1, response_ids=[20, 21], reward={"score": 3.0})
        second = self._state(uid=2, response_ids=[30, 31], reward={"score": -1.0})

        items, advantages, info, _ = self._prepare(controller, [[first, second]])

        self.assertEqual(len(items), 2)
        self.assertIs(items[0], first)
        self.assertIs(items[1], second)
        self.assertEqual(advantages, [1.5, -2.0])
        self.assertEqual(info["batch_size"], 2)
        self.assertEqual(info["rewards/min"], -1.0)
        self.assertEqual(info["rewards/max"], 3.0)
        self.assertEqual(info["rewards/mean"], 1.0)
        self.assertEqual(info["advantages/min"], -2.0)
        self.assertEqual(info["advantages/max"], 1.5)
        self.assertEqual(controller.advantage_estimator.calls[0][0].tolist(), [3.0, -1.0])

    def test_advantage_stats_count_only_loss_active_tokens(self):
        # advantages/mean|min|max 只统计 loss-active token: prompt 占位与 labels=-100 的 token 不参与。
        controller = self._build_controller([2.0, -1.0])
        plain = self._state(
            uid=1,
            prompt_ids=[10, 11, 12],
            response_ids=[20, 21, 22, 23],
            logprobs=[0.1, 0.2, 0.3, 0.4],
            supervised_mask=[1, 0, 1, 0],
            reward={"score": 2.0},
        )
        agentic = self._state(
            uid=2,
            input_ids=[30, 31, 40, 41, 42],
            labels=[-100, -100, 40, -100, 42],
            logprobs=[0.0, -0.1, -0.2, -0.3, -0.4],
            reward={"score": -1.0},
        )

        _, _, info, _ = self._prepare(controller, [[plain, agentic]])

        # plain: 2 个 label!=-100 的 response token 计入 2.0; agentic: 同理计入 -1.0。
        self.assertEqual(info["advantages/mean"], 0.5)
        self.assertEqual(info["advantages/min"], -1.0)
        self.assertEqual(info["advantages/max"], 2.0)

    def test_missing_reward_score_fails_fast(self):
        # reward 必须包含 score，否则 advantage 计算前后语义都不明确。
        controller = self._build_controller([1.0])
        state = self._state(reward={"other": 1.0})

        with self.assertRaisesRegex(ValueError, "missing.*score"):
            self._prepare(controller, [[state]])

    def test_missing_reward_with_zero_task_adv_weight_trains_with_zero_advantage(self):
        # task_adv_weight=0 时（纯 OPD）缺 reward 不崩溃：样本以零 advantage 参训，不计入 rewards 统计。
        controller = self._build_controller([1.0], task_adv_weight=0.0)
        state = self._state()
        state.reward = None

        items, advantages, info, _ = self._prepare(controller, [[state]])

        self.assertEqual(len(items), 1)
        self.assertIs(items[0], state)
        self.assertEqual(advantages, [0.0])
        self.assertEqual(info["training_samples"], 1)
        self.assertEqual(info["rewards/mean"], 0.0)
        self.assertEqual(controller.advantage_estimator.calls, [])

    def test_group_with_mismatched_full_sequence_logprobs_is_rejected(self):
        state = self._state(
            input_ids=[30, 31, 40, 41, 42],
            labels=[-100, -100, 40, 41, 42],
            logprobs=None,
        )
        state.logprobs = [0.0, -0.1, -0.2, -0.3]

        with self.assertRaisesRegex(ValueError, "logprobs length mismatch"):
            validate_train_group([state], task_name="test")

    def test_canonical_training_contract_is_required(self):
        validate_train_group([self._state()], task_name="test")

        noncanonical = RolloutState(
            rollout_id=2,
            group_id=2,
            message=[],
            prompt_ids=[10, 11],
            response="response",
            response_ids=[20, 21],
            response_model_steps=[1, 1],
            reward={"score": 1.0},
            status=Status.COMPLETED,
        )
        missing_meta = self._state(write_meta=False)
        for state in (noncanonical, missing_meta):
            with self.subTest(state=state):
                with self.assertRaisesRegex(ValueError, "input_ids|train meta"):
                    validate_train_group([state], task_name="test")

    def test_generate_staleness_and_controller_contract(self):
        async def run():
            loop = _PromptResponseLoop.__new__(_PromptResponseLoop)
            loop.logger = MagicMock()
            loop.tokenizer = MagicMock()
            loop.sample_params = SampleParams()
            loop.judger = None
            loop.enable_batch_judge = False
            loop.is_valid_sample_fn = None
            loop._teacher_scorer = RolloutTeacherScorer.disabled()
            state = RolloutState(
                rollout_id=1,
                group_id=1,
                message=[],
                prompt_ids=[10, 11],
                response="ok",
                response_ids=[20, 21],
                response_model_steps=[0, 4],
                logprobs=[-0.1, -0.2],
                reward={"score": 1.0},
                status=Status.COMPLETED,
            )

            group = await loop.generate_group([state])
            replay_buffer = SyncReplayBufferConfig().build()
            await replay_buffer.put(group, "task", model_step=4, current_train_step=None)
            progress = MagicMock()
            progress.consume_raw_rewards.return_value = (0.0, 0)
            progress.consume_produced.return_value = (0, 0)
            progress.consume_produce_time.return_value = 0.0
            progress.consume_discarded.return_value = (0, 0)
            produce_result = await take_train_batch(
                task_runners=[SimpleNamespace(task_name="task", token_stale_threshold=4)],
                replay_buffer=replay_buffer,
                logger=MagicMock(),
                manager_name="contract-test",
                task_batch_sizes={"task": 1},
                progress=progress,
                current_train_step=5,
            )

            self.assertEqual(state.labels, [-100, -100, -100, 21])
            self.assertEqual(state.train_meta.supervised_tokens, 1)
            self.assertEqual(state.extra_fields, {})
            state.validate_training()
            controller = self._build_controller([1.5])
            items, advantages, info, use_3d = self._prepare(controller, produce_result.rollout_states)
            self.assertEqual(items, [state])
            self.assertEqual(advantages, [1.5])
            self.assertFalse(use_3d)
            self.assertEqual(info["prompt_len/mean"], 2.0)
            self.assertEqual(info["response_len/mean"], 1.0)
            self.assertEqual(info["training_tokens"], 3)

        asyncio.run(run())

    def test_use_3d_position_ids_follows_batch_meta(self):
        # 批级 3D 布局位：任一样本为 mrope_3d 时整批用 3D position（混合批文本样本会补 3D 轴）。
        controller = self._build_controller([1.0, 1.0])
        text = self._state(uid=1, response_ids=[20, 21])
        vlm = self._state(
            uid=2,
            response_ids=[30, 31],
            position_ids=np.array([[[0, 1]], [[0, 1]], [[0, 1]]], dtype=np.int64),
        )

        _, _, _, text_only = self._prepare(controller, [[text]])
        self.assertFalse(text_only)

        _, _, _, mixed = self._prepare(controller, [[text], [vlm]])
        self.assertTrue(mixed)


if __name__ == "__main__":
    unittest.main()
