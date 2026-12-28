"""AgentLoopManager 共卡 produce_batch 的 public 行为测试。

本文件从旧的 test_multi_task_agent_loop_manager.py 迁入共卡路径测试：
- produce_batch 按 task 权重分配 batch，并按 task 名稳定返回训练数据。
- produce_batch 会汇总 producer 收尾耗时和 group 生成耗时。
- 共卡 produce_batch 必须返回非空训练 batch。
- 共卡 produce_batch 不聚合 producer status，public 状态保持 NORMAL。

非共卡 get_batch / produce_loop / pause_continue 编排暂不迁入 PR-fast。
"""

import asyncio
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.agent_loop_manager.agent_loop_manager import (
    AgentLoopManager,
    AgentLoopManagerConfig,
    TaskSpecConfig,
)
from xtuner.v1.rl.agent_loop_manager.disagg_agent_loop_manager import (
    DisaggAgentLoopManager,
    DisaggAgentLoopManagerConfig,
    DisaggTaskSpecConfig,
)
from xtuner.v1.rl.agent_loop_manager.disagg_producer import DisaggAsyncProduceStrategyConfig
from xtuner.v1.rl.agent_loop_manager.produce_utils import (
    GROUP_GENERATE_TIME_KEY,
    ProduceBatchStatus,
    _TaskRunner,
)
from xtuner.v1.rl.agent_loop_manager.producer import SyncProduceStrategyConfig
from xtuner.v1.rl.replay_buffer import AsyncReplayBufferConfig
from xtuner.v1.train.rl_trainer import BaseRLTrainer, _migrate_legacy_is_valid_sample_fn


class _FakeSampler:
    def __init__(self, size: int = 1):
        self._size = size

    def __len__(self) -> int:
        return self._size


class _FakeProduceStrategy:
    def __init__(
        self,
        cleanup_pause_time_s: float = 0.0,
        stale_threshold: int = 1,
        tail_batch_trigger_size: int = -1,
        token_stale_threshold: int | None = None,
    ):
        self.cleanup_pause_time_s = cleanup_pause_time_s
        self.stale_threshold = stale_threshold
        self.token_stale_threshold = token_stale_threshold
        self.tail_batch_trigger_size = tail_batch_trigger_size
        self.called_batch_sizes: list[int] = []
        self.called_train_steps: list[int] = []
        self.called_model_steps: list[int] = []
        self.called_progresses: list[object] = []
        self.cleanup_model_steps: list[int] = []
        self.cleanup_progresses: list[object | None] = []
        self.called_expired_groups_retryable: list[bool] = []
        self.cleanup_expired_groups_retryable: list[bool] = []
        self.cleanup_call_count = 0

    async def produce_batch(self, ctx) -> None:
        self.called_batch_sizes.append(ctx.task_batch_size)
        self.called_train_steps.append(ctx.train_step)
        self.called_model_steps.append(ctx.model_step)
        self.assert_colocate_context(ctx)
        self.called_progresses.append(ctx.progress)
        self.called_expired_groups_retryable.append(ctx.expired_groups_retryable)

    def assert_colocate_context(self, ctx) -> None:
        for disagg_only_name in ("update_event", "available_count", "total_target"):
            if hasattr(ctx, disagg_only_name):
                raise AssertionError(f"colocate ProduceContext should not expose {disagg_only_name}")

    async def pause_produce(self, ctx, *, fail_on_timeout=False) -> float:
        self.cleanup_call_count += 1
        self.cleanup_model_steps.append(ctx.model_step)
        self.cleanup_progresses.append(ctx.progress)
        self.cleanup_expired_groups_retryable.append(ctx.expired_groups_retryable)
        return self.cleanup_pause_time_s


class _BlockingDisaggStrategy:
    """Disagg strategy whose scheduling round blocks until the test releases it."""

    def __init__(self) -> None:
        self.produce_calls = 0
        self.pause_calls = 0
        self.started_events: list[asyncio.Event] = [asyncio.Event(), asyncio.Event()]
        self.release = asyncio.Event()

    def is_model_expired(self, train_step: int, model_step: int) -> bool:
        return False

    def pending_task_count(self) -> int:
        return 0

    async def produce_batch(self, ctx: Any) -> ProduceBatchStatus:
        index = self.produce_calls
        self.produce_calls += 1
        if index < len(self.started_events):
            self.started_events[index].set()
        await self.release.wait()
        self.release.clear()
        return ProduceBatchStatus.NORMAL

    async def pause_produce(self, ctx: Any, *, fail_on_timeout=False) -> float:
        self.pause_calls += 1
        return 0.0

    async def close(self) -> None:
        return


class _FakeTimedProduceStrategy:
    def __init__(self, pause_time_s: float):
        self.pause_time_s = pause_time_s
        self.cleanup_call_count = 0
        self.called_train_steps: list[int] = []
        self.called_model_steps: list[int] = []
        self.called_progresses: list[object] = []
        self.cleanup_model_steps: list[int] = []
        self.cleanup_progresses: list[object | None] = []

    async def produce_batch(self, ctx) -> None:
        self.called_train_steps.append(ctx.train_step)
        self.called_model_steps.append(ctx.model_step)
        for disagg_only_name in ("update_event", "available_count", "total_target"):
            if hasattr(ctx, disagg_only_name):
                raise AssertionError(f"colocate ProduceContext should not expose {disagg_only_name}")
        self.called_progresses.append(ctx.progress)

    async def pause_produce(self, ctx, *, fail_on_timeout=False) -> float:
        self.cleanup_call_count += 1
        self.cleanup_model_steps.append(ctx.model_step)
        self.cleanup_progresses.append(ctx.progress)
        return self.pause_time_s


class _LedgerProduceStrategy:
    """Delivers one group per first window and keeps its context for a late delivery."""

    def __init__(self) -> None:
        self.ctx: Any = None
        self.delivered = False
        # Keep the late group fresh and retryable so it reaches the next report instead of expiring.
        self.stale_threshold = 100
        self.tail_batch_trigger_size = 0

    def pending_task_count(self) -> int:
        return 0

    async def produce_batch(self, ctx: Any) -> None:
        self.ctx = ctx
        if not self.delivered:
            self.delivered = True
            await ctx.put_generated_group([_named_rollout_state("ledger-0")])

    async def pause_produce(self, ctx: Any, *, fail_on_timeout=False) -> float:
        return 0.0


class _FailingProduceStrategy:
    async def produce_batch(self, ctx) -> None:
        raise RuntimeError("original produce failure")

    async def pause_produce(self, ctx, *, fail_on_timeout=False) -> float:
        raise RuntimeError("cleanup failure")


def _named_rollout_state(name: str, group_generate_time_s: float | None = None) -> RolloutState:
    extra_fields = {"test_name": name}
    if group_generate_time_s is not None:
        extra_fields[GROUP_GENERATE_TIME_KEY] = group_generate_time_s
    return RolloutState(
        rollout_id=int(name.split("-")[-1]),
        message=[],
        status=Status.COMPLETED,
        input_ids=[1, 2],
        labels=[-100, 2],
        extra_fields=extra_fields,
    )


class _FakeReplayBuffer:
    def __init__(
        self, rollout_states_by_task: dict[str, list[list[Any]]], leftover_counts: dict[tuple[str, Status], int]
    ):
        self._rollout_states_by_task = rollout_states_by_task
        self._leftover_counts = leftover_counts
        self.refresh_staleness_calls: list[tuple[str, int, int, tuple[Status, ...]]] = []
        self.expired_groups_retryable_calls: list[dict[str, bool]] = []
        self.task_token_stale_threshold_calls: list[dict[str, int]] = []

    async def get(self, batch_size: int, task_name: str, group_status: Status):
        assert group_status == Status.COMPLETED
        groups = self._rollout_states_by_task.get(task_name, [])
        selected = groups[:batch_size]
        self._rollout_states_by_task[task_name] = groups[batch_size:]
        return selected

    async def count(self, task_name: str, group_status: Status):
        return self._leftover_counts.get((task_name, group_status), 0)

    async def refresh_staleness(
        self,
        *,
        task_stale_thresholds: dict[str, int],
        task_token_stale_thresholds: dict[str, int] | None = None,
        expired_groups_retryable_by_task: dict[str, bool] | None = None,
        current_train_step: int,
        statuses: list[Status] | None = None,
    ):
        self.expired_groups_retryable_calls.append(dict(expired_groups_retryable_by_task or {}))
        self.task_token_stale_threshold_calls.append(dict(task_token_stale_thresholds or {}))
        expired_counts = {}
        for task_name, stale_threshold in task_stale_thresholds.items():
            self.refresh_staleness_calls.append(
                (task_name, current_train_step, stale_threshold, tuple(statuses or ()))
            )
            expired_counts[task_name] = 0
        return expired_counts

    async def is_ready(self, task_batch_sizes: dict[str, int], *, group_status: Status = Status.COMPLETED):
        for task_name, batch_size in task_batch_sizes.items():
            if await self.count(task_name, group_status) < batch_size:
                return False
        return True

    async def take_batch(self, task_batch_sizes: dict[str, int], *, group_status: Status = Status.COMPLETED):
        batch_by_task = {}
        consumed_counts = {}
        for task_name, batch_size in task_batch_sizes.items():
            batch = await self.get(batch_size, task_name, group_status)
            batch_by_task[task_name] = batch
            consumed_counts[task_name] = len(batch)
        return batch_by_task, consumed_counts

    async def count_statuses(self, task_names: list[str], statuses: list[Status]):
        return {
            task_name: {status: self._leftover_counts.get((task_name, status), 0) for status in statuses}
            for task_name in task_names
        }


def _fake_agent_loop():
    rollout_ctl = MagicMock()
    rollout_ctl.continue_generation.remote = AsyncMock()
    rollout_ctl.pause_generation.remote = AsyncMock()
    rollout_ctl.get_weight_update_targets.remote = AsyncMock(return_value=())
    agent_loop = MagicMock()
    agent_loop.rollout_ctl = rollout_ctl
    return agent_loop


def _fake_rollout_controller():
    rollout_controller = MagicMock()
    rollout_controller.continue_generation.remote = AsyncMock()
    rollout_controller.pause_generation.remote = AsyncMock()
    rollout_controller.get_weight_update_targets.remote = AsyncMock(return_value=())
    return rollout_controller


class TestMultiTaskAgentLoopManager(unittest.IsolatedAsyncioTestCase):
    """共卡与多 task manager 的 batch 生产、消费和统计行为。"""

    def test_manager_config_accepts_single_task_spec(self):
        # 单 task 配置可以直接传入，兼容最小 AgentLoopManager 配置。
        task = TaskSpecConfig.model_construct(
            task_name="single_task",
            agent_loop_config=MagicMock(),
            produce_strategy_config=MagicMock(tail_batch_trigger_size=-1),
            sampler_config=MagicMock(),
            weight=1.0,
        )

        manager_config = AgentLoopManagerConfig(tasks=task)

        self.assertEqual(manager_config.tasks.task_name, "single_task")

    def test_manager_config_injects_validity_check_when_building_agent_loop(self):
        is_valid_sample_fn = MagicMock()
        built_agent_loop = _fake_agent_loop()
        agent_loop_config = MagicMock()
        agent_loop_config.build.return_value = built_agent_loop
        produce_strategy_config = MagicMock(tail_batch_trigger_size=-1)
        produce_strategy_config.build.return_value = _FakeProduceStrategy()
        sampler_config = MagicMock()
        sampler_config.build.return_value = _FakeSampler()
        task = TaskSpecConfig.model_construct(
            task_name="filtered_task",
            agent_loop_config=agent_loop_config,
            judger_config=None,
            is_valid_sample_fn=is_valid_sample_fn,
            produce_strategy_config=produce_strategy_config,
            sampler_config=sampler_config,
            weight=1.0,
        )
        rollout_controller = _fake_rollout_controller()
        tokenizer = MagicMock()
        replay_buffer = MagicMock()

        manager = AgentLoopManagerConfig(tasks=task).build(
            rollout_controller=rollout_controller,
            tokenizer=tokenizer,
            replay_buffer=replay_buffer,
        )

        agent_loop_config.build.assert_called_once_with(
            rollout_controller=rollout_controller,
            judger=None,
            logger=None,
            is_valid_sample_fn=is_valid_sample_fn,
            rollout_teacher_scorer_config=None,
        )
        self.assertIs(manager.task_runners[0].agent_loop, built_agent_loop)

    def test_trainer_migrates_legacy_validity_check_from_produce_strategy(self):
        is_valid_sample_fn = MagicMock()
        colocate_task = TaskSpecConfig.model_construct(
            task_name="colocate",
            agent_loop_config=MagicMock(),
            judger_config=None,
            is_valid_sample_fn=None,
            produce_strategy_config=SyncProduceStrategyConfig(is_valid_sample_fn=is_valid_sample_fn),
            sampler_config=MagicMock(),
            weight=1.0,
        )
        disagg_task = DisaggTaskSpecConfig.model_construct(
            task_name="disagg",
            agent_loop_config=MagicMock(),
            judger_config=None,
            is_valid_sample_fn=None,
            produce_strategy_config=DisaggAsyncProduceStrategyConfig(is_valid_sample_fn=is_valid_sample_fn),
            sampler_config=MagicMock(),
            weight=1.0,
        )
        cfg = SimpleNamespace(
            agent_loop_manager_cfg=DisaggAgentLoopManagerConfig(tasks=disagg_task),
            eval_agent_loop_manager_cfg=AgentLoopManagerConfig(tasks=colocate_task),
        )
        logger = MagicMock()

        _migrate_legacy_is_valid_sample_fn(cfg, logger)

        self.assertIs(cfg.agent_loop_manager_cfg.tasks.is_valid_sample_fn, is_valid_sample_fn)
        self.assertIsNone(cfg.agent_loop_manager_cfg.tasks.produce_strategy_config.is_valid_sample_fn)
        self.assertIs(cfg.eval_agent_loop_manager_cfg.tasks.is_valid_sample_fn, is_valid_sample_fn)
        self.assertIsNone(cfg.eval_agent_loop_manager_cfg.tasks.produce_strategy_config.is_valid_sample_fn)
        self.assertEqual(logger.warning.call_count, 2)

    def test_trainer_rejects_conflicting_legacy_and_task_validity_checks(self):
        task = TaskSpecConfig.model_construct(
            task_name="conflict",
            agent_loop_config=MagicMock(),
            judger_config=None,
            is_valid_sample_fn=MagicMock(),
            produce_strategy_config=SyncProduceStrategyConfig(is_valid_sample_fn=MagicMock()),
            sampler_config=MagicMock(),
            weight=1.0,
        )
        cfg = SimpleNamespace(
            agent_loop_manager_cfg=AgentLoopManagerConfig(tasks=task),
            eval_agent_loop_manager_cfg=None,
        )

        with self.assertRaisesRegex(ValueError, "configures is_valid_sample_fn in both"):
            _migrate_legacy_is_valid_sample_fn(cfg, MagicMock())

    async def test_take_train_batch_applies_token_staleness_mask(self):
        # take_train_batch 先烙制 staleness mask，训练入口检查后保留该 mask。
        state = RolloutState(
            rollout_id=1,
            group_id=1,
            message=[{"role": "user", "content": "prompt"}],
            prompt_ids=[1, 2],
            response_ids=[3, 4],
            input_ids=[1, 2, 3, 4],
            labels=[-100, -100, 3, 4],
            response_model_steps=[0, 4],
            status=Status.COMPLETED,
        )
        state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        strategy = _FakeProduceStrategy(token_stale_threshold=4)
        replay_buffer = _FakeReplayBuffer(
            rollout_states_by_task={"task": [[state]]},
            leftover_counts={},
        )
        manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=strategy,
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                )
            ],
            replay_buffer=replay_buffer,
            rollout_controller=_fake_rollout_controller(),
        )

        result = await manager.produce_batch(batch_size=1, train_step=5, model_step=4)
        self.assertEqual(result.rollout_states[0][0].labels.tolist(), [-100, -100, -100, 4])
        trainer = SimpleNamespace(logger=MagicMock(), agent_loop_manager=manager)
        await BaseRLTrainer._prepare_train_batch(trainer, result.rollout_states, 5, result)

        trained_state = result.rollout_states[0][0]
        self.assertEqual(trained_state.labels.tolist(), [-100, -100, -100, 4])
        self.assertEqual(trained_state.train_meta.supervised_tokens, 1)
        trained_state.validate_training()
        self.assertEqual(replay_buffer.task_token_stale_threshold_calls, [{"task": 4}])

    async def test_take_train_batch_skips_states_without_response_ids(self):
        # response_ids 缺失的样本没有可对齐的 response 段，不参与 token staleness 烙制。
        state = RolloutState(
            rollout_id=1,
            group_id=1,
            message=[{"role": "user", "content": "prompt"}],
            input_ids=[1, 2],
            labels=[-100, 2],
            logprobs=[0.0, -0.1],
            status=Status.COMPLETED,
        )
        state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        strategy = _FakeProduceStrategy(token_stale_threshold=4)
        manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=strategy,
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                )
            ],
            replay_buffer=_FakeReplayBuffer(
                rollout_states_by_task={"task": [[state]]},
                leftover_counts={},
            ),
            rollout_controller=_fake_rollout_controller(),
        )

        result = await manager.produce_batch(batch_size=1, train_step=5, model_step=4)
        self.assertEqual(result.rollout_states[0][0].labels.tolist(), [-100, 2])
        trainer = SimpleNamespace(logger=MagicMock(), agent_loop_manager=manager)
        await BaseRLTrainer._prepare_train_batch(trainer, result.rollout_states, 5, result)

        self.assertEqual(result.rollout_states[0][0].labels.tolist(), [-100, 2])

    async def test_take_train_batch_bakes_full_sequence_agentic_per_token_staleness(self):
        # agentic 全序列形态（response_ids 为 input_ids 去掉 prompt 前缀的后缀，含环境 token）
        # 同样按 token 级 staleness 烙制：逐 token 按 response_model_steps 判定，仅过期 token
        # 的监督位被清零。
        state = RolloutState(
            rollout_id=1,
            group_id=1,
            message=[{"role": "user", "content": "prompt"}],
            prompt_ids=[1, 2],
            response_ids=[30, -1, 40],
            response_model_steps=[0, 4, 4],
            input_ids=[1, 2, 30, -1, 40],
            labels=[-100, -100, 30, -100, 40],
            status=Status.COMPLETED,
        )
        state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        strategy = _FakeProduceStrategy(token_stale_threshold=4)
        manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=strategy,
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                )
            ],
            replay_buffer=_FakeReplayBuffer(
                rollout_states_by_task={"task": [[state]]},
                leftover_counts={},
            ),
            rollout_controller=_fake_rollout_controller(),
        )

        result = await manager.produce_batch(batch_size=1, train_step=5, model_step=4)
        self.assertEqual(result.rollout_states[0][0].labels.tolist(), [-100, -100, -100, -100, 40])
        trainer = SimpleNamespace(logger=MagicMock(), agent_loop_manager=manager)
        await BaseRLTrainer._prepare_train_batch(trainer, result.rollout_states, 5, result)

        trained_state = result.rollout_states[0][0]
        self.assertEqual(trained_state.labels.tolist(), [-100, -100, -100, -100, 40])
        self.assertEqual(trained_state.train_meta.supervised_tokens, 1)
        trained_state.validate_training()

    async def test_take_train_batch_sync_path_leaves_labels_untouched(self):
        # 同步路径（无 token staleness）零操作：labels 在生成期已是最终态（语义洞已烙入）。
        state = RolloutState(
            rollout_id=1,
            group_id=1,
            message=[{"role": "user", "content": "prompt"}],
            prompt_ids=[1, 2],
            response_ids=[3, 4, 5],
            input_ids=[1, 2, 3, 4, 5],
            labels=[-100, -100, 4, 5, -100],
            status=Status.COMPLETED,
        )
        state.response_model_steps = [0, 0, 0]
        state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
        manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=_FakeProduceStrategy(),
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                )
            ],
            replay_buffer=_FakeReplayBuffer(
                rollout_states_by_task={"task": [[state]]},
                leftover_counts={},
            ),
            rollout_controller=_fake_rollout_controller(),
        )

        result = await manager.produce_batch(batch_size=1, train_step=5, model_step=4)
        self.assertEqual(result.rollout_states[0][0].labels.tolist(), [-100, -100, 4, 5, -100])
        trainer = SimpleNamespace(logger=MagicMock(), agent_loop_manager=manager)
        await BaseRLTrainer._prepare_train_batch(trainer, result.rollout_states, 5, result)

        self.assertEqual(result.rollout_states[0][0].labels.tolist(), [-100, -100, 4, 5, -100])

    async def test_produce_batch_allocates_by_weight_and_returns_task_sorted_results(self):
        # 共卡 produce_batch 按 task 权重分配 batch，并按 task 名稳定返回训练数据和 leftover 统计。
        strategy_a = _FakeProduceStrategy(tail_batch_trigger_size=2)
        strategy_b = _FakeProduceStrategy()
        strategy_c = _FakeProduceStrategy(tail_batch_trigger_size=0)
        replay_buffer = _FakeReplayBuffer(
            rollout_states_by_task={
                "task_a": [[_named_rollout_state("a-0")], [_named_rollout_state("a-1")]],
                "task_b": [
                    [_named_rollout_state("b-0")],
                    [_named_rollout_state("b-1")],
                    [_named_rollout_state("b-2")],
                ],
                "task_c": [],
            },
            leftover_counts={
                ("task_a", Status.COMPLETED): 1,
                ("task_b", Status.ABORTED): 2,
            },
        )

        multi_task_manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task_b",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=strategy_b,
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                ),
                _TaskRunner(
                    task_name="task_a",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=strategy_a,
                    sampler=_FakeSampler(),
                    weight=2.0,
                    order=1,
                ),
                _TaskRunner(
                    task_name="task_c",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=strategy_c,
                    sampler=_FakeSampler(),
                    weight=0.0,
                    order=2,
                ),
            ],
            replay_buffer=replay_buffer,
            rollout_controller=_fake_rollout_controller(),
        )

        result = await multi_task_manager.produce_batch(batch_size=7, train_step=3, model_step=2)

        self.assertEqual(result.task_batch_sizes, {"task_a": 5, "task_b": 2, "task_c": 0})
        self.assertEqual(
            [[item.extra_fields["test_name"] for item in group] for group in result.rollout_states],
            [["a-0"], ["a-1"], ["b-0"], ["b-1"]],
        )
        self.assertEqual(result.leftover_init, 0)
        self.assertEqual(result.leftover_completed, 1)
        self.assertEqual(result.leftover_aborted, 2)
        self.assertEqual(result.leftover_expired, 0)
        self.assertEqual(result.failed_samples, 0)
        self.assertEqual(result.filtered_samples, 0)
        self.assertIn("task_a", result.task_results)
        self.assertIn("task_b", result.task_results)
        self.assertIn("task_c", result.task_results)
        self.assertEqual(
            replay_buffer.expired_groups_retryable_calls,
            [{"task_b": False, "task_a": True, "task_c": True}],
        )
        self.assertEqual(strategy_a.called_expired_groups_retryable, [True])
        self.assertEqual(strategy_a.cleanup_expired_groups_retryable, [True])
        self.assertEqual(strategy_b.called_expired_groups_retryable, [False])
        self.assertEqual(strategy_b.cleanup_expired_groups_retryable, [False])

    async def test_colocate_ledger_carries_late_group_increment_into_next_report(self):
        # 完整组任务可跨窗口交付；旧 ctx 写入的增量必须由下一份报告消费一次，不能被新账本抹掉。
        strategy = _LedgerProduceStrategy()
        replay_buffer = AsyncReplayBufferConfig().build()
        manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task_a",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=strategy,
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                )
            ],
            replay_buffer=replay_buffer,
            rollout_controller=_fake_rollout_controller(),
        )

        first = await manager.produce_batch(batch_size=1, train_step=1, model_step=0)
        self.assertEqual((first.produced_samples, first.produced_tokens), (1, 0))

        # 窗口 1 已返回；旧 ctx 在此后完成一组交付，增量进入同一账本。
        late_state = _named_rollout_state("ledger-1")
        late_state.response_ids = [20, 21]
        await strategy.ctx.put_generated_group([late_state])

        second = await manager.produce_batch(batch_size=1, train_step=2, model_step=0)
        self.assertEqual((second.produced_samples, second.produced_tokens), (1, 2))
        self.assertEqual([group[0].extra_fields["test_name"] for group in second.rollout_states], ["ledger-1"])
        self.assertEqual(strategy.ctx.progress.next_consumer_step, 3)

    async def test_disagg_pause_waits_for_scheduling_round_and_resumes_next_round(self):
        # 过渡方案：pause 先置 UPDATE/update_event，等当前生产调用（含结果处理）退出；continue 后才开始下一轮。
        strategy = _BlockingDisaggStrategy()
        rollout_controller = _fake_rollout_controller()
        manager = DisaggAgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task_a",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=strategy,
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                )
            ],
            replay_buffer=MagicMock(),
            rollout_controller=rollout_controller,
        )

        producer_task = asyncio.create_task(manager.produce_loop(batch_size=1))
        await asyncio.wait_for(strategy.started_events[0].wait(), timeout=5)

        pause_task = asyncio.create_task(manager.pause_produce())
        await asyncio.sleep(0)
        self.assertFalse(pause_task.done())

        strategy.release.set()
        await asyncio.wait_for(pause_task, timeout=5)
        self.assertEqual(strategy.produce_calls, 1)
        self.assertEqual(strategy.pause_calls, 1)
        self.assertEqual(rollout_controller.pause_generation.remote.await_count, 1)

        # 暂停期间不会开始新的一轮；continue 发布后才恢复调度。
        await asyncio.sleep(0.05)
        self.assertEqual(strategy.produce_calls, 1)
        await manager.continue_produce(model_step=1)
        await asyncio.wait_for(strategy.started_events[1].wait(), timeout=5)
        self.assertEqual(strategy.produce_calls, 2)

        strategy.release.set()
        manager.shutdown()
        producer_task.cancel()
        await asyncio.gather(producer_task, return_exceptions=True)
        await manager.close()

    async def test_disagg_get_batch_aggregates_multi_task_results_without_colocate_surface(self):
        # 非共卡 get_batch 使用后台 progress 消费 replay buffer，不依赖共卡 produce_batch 继承面。
        replay_buffer = _FakeReplayBuffer(
            rollout_states_by_task={
                "task_a": [[_named_rollout_state("a-0")], [_named_rollout_state("a-1")]],
                "task_b": [[_named_rollout_state("b-0")]],
            },
            leftover_counts={
                ("task_a", Status.COMPLETED): 2,
                ("task_b", Status.COMPLETED): 1,
            },
        )
        manager = DisaggAgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task_a",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=_FakeProduceStrategy(),
                    sampler=_FakeSampler(),
                    weight=2.0,
                    order=0,
                ),
                _TaskRunner(
                    task_name="task_b",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=_FakeProduceStrategy(),
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=1,
                ),
            ],
            replay_buffer=replay_buffer,
            rollout_controller=_fake_rollout_controller(),
        )

        result = await manager.get_batch(batch_size=3, train_step=2)

        self.assertEqual(
            [[item.extra_fields["test_name"] for item in group] for group in result.rollout_states],
            [["a-0"], ["a-1"], ["b-0"]],
        )
        self.assertEqual(result.task_batch_sizes, {"task_a": 2, "task_b": 1})

    async def test_produce_batch_uses_cleanup_and_reconstructs_group_timing_stats(self):
        # 共卡 produce_batch 会把 producer 收尾耗时和 rollout group 生成耗时汇总到结果中。
        strategy = _FakeTimedProduceStrategy(pause_time_s=1.25)
        replay_buffer = _FakeReplayBuffer(
            rollout_states_by_task={
                "task_a": [
                    [_named_rollout_state("a-0", 0.5)],
                    [_named_rollout_state("a-1", 1.0)],
                ],
            },
            leftover_counts={},
        )

        manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task_a",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=strategy,
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                ),
            ],
            replay_buffer=replay_buffer,
            rollout_controller=_fake_rollout_controller(),
        )

        result = await manager.produce_batch(batch_size=2, train_step=7, model_step=6)

        self.assertEqual(result.group_gen_count, 2)
        self.assertAlmostEqual(result.group_gen_mean_s, 0.75)
        self.assertAlmostEqual(result.group_gen_p50_s, 1.0)
        self.assertAlmostEqual(result.group_gen_p99_s, 1.0)
        self.assertAlmostEqual(result.group_gen_pause_time_s, 1.25)

    async def test_produce_batch_requires_non_empty_rollout_states(self):
        # 共卡 produce_batch 不能返回空训练 batch，空/expired 语义只能走非共卡 get_batch。
        manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task_a",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=_FakeTimedProduceStrategy(pause_time_s=0.0),
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                ),
            ],
            replay_buffer=_FakeReplayBuffer(rollout_states_by_task={}, leftover_counts={}),
            rollout_controller=_fake_rollout_controller(),
        )

        with self.assertRaisesRegex(AssertionError, "must return non-empty rollout_states"):
            await manager.produce_batch(batch_size=1, train_step=3, model_step=2)

    async def test_produce_batch_status_stays_normal_for_colocate_flow(self):
        # 共卡生产不再消费 producer status；只要训练 batch 非空，public 状态保持 NORMAL。
        manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task_a",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=_FakeProduceStrategy(),
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                ),
                _TaskRunner(
                    task_name="task_b",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=_FakeProduceStrategy(),
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=1,
                ),
                _TaskRunner(
                    task_name="task_c",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=_FakeProduceStrategy(),
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=2,
                ),
            ],
            replay_buffer=_FakeReplayBuffer(
                rollout_states_by_task={
                    "task_a": [[_named_rollout_state("a-0")]],
                    "task_b": [[_named_rollout_state("b-0")]],
                    "task_c": [[_named_rollout_state("c-0")]],
                },
                leftover_counts={},
            ),
            rollout_controller=_fake_rollout_controller(),
        )

        result = await manager.produce_batch(batch_size=3, train_step=6, model_step=5)

        self.assertEqual(result.status, ProduceBatchStatus.NORMAL)
        self.assertEqual(
            [[item.extra_fields["test_name"] for item in group] for group in result.rollout_states],
            [["a-0"], ["b-0"], ["c-0"]],
        )

    async def test_produce_batch_waits_all_tasks_before_any_pause(self):
        # fast task 不能在 slow task 仍在生产时提前 pause rollout worker。
        events: list[str] = []
        fast_done = asyncio.Event()
        test_case = self

        class _FastStrategy(_FakeProduceStrategy):
            async def produce_batch(self, ctx) -> None:
                events.append("fast_produce_done")
                fast_done.set()

            async def pause_produce(self, ctx, *, fail_on_timeout=False) -> float:
                test_case.assertIn("slow_produce_done", events)
                events.append("fast_pause")
                return 0.0

        class _SlowStrategy(_FakeProduceStrategy):
            async def produce_batch(self, ctx) -> None:
                await fast_done.wait()
                events.append("slow_produce_done")

            async def pause_produce(self, ctx, *, fail_on_timeout=False) -> float:
                test_case.assertIn("slow_produce_done", events)
                events.append("slow_pause")
                return 0.0

        manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task_fast",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=_FastStrategy(),
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                ),
                _TaskRunner(
                    task_name="task_slow",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=_SlowStrategy(),
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=1,
                ),
            ],
            replay_buffer=_FakeReplayBuffer(
                rollout_states_by_task={
                    "task_fast": [[_named_rollout_state("fast-0")]],
                    "task_slow": [[_named_rollout_state("slow-0")]],
                },
                leftover_counts={},
            ),
            rollout_controller=_fake_rollout_controller(),
        )

        result = await manager.produce_batch(batch_size=2, train_step=4, model_step=3)

        self.assertEqual(
            [[item.extra_fields["test_name"] for item in group] for group in result.rollout_states],
            [["fast-0"], ["slow-0"]],
        )
        self.assertEqual(events[:2], ["fast_produce_done", "slow_produce_done"])

    async def test_produce_batch_preserves_original_terminal_exception(self):
        # 终止性生产异常应直接暴露给 trainer，保留生产调用处的调试堆栈。
        manager = AgentLoopManager(
            task_runners=[
                _TaskRunner(
                    task_name="task_a",
                    agent_loop=_fake_agent_loop(),
                    produce_strategy=_FailingProduceStrategy(),
                    sampler=_FakeSampler(),
                    weight=1.0,
                    order=0,
                ),
            ],
            replay_buffer=_FakeReplayBuffer(rollout_states_by_task={}, leftover_counts={}),
            rollout_controller=_fake_rollout_controller(),
        )

        with self.assertRaisesRegex(RuntimeError, "original produce failure"):
            await manager.produce_batch(batch_size=1, train_step=3, model_step=2)
