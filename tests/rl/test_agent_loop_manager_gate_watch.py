"""AgentLoopManager 共卡门控巡检的公开行为测试。

Good Tests:
- 通过 produce_batch() 的 public 入口运行真实 AgentLoopManager 的门控巡检分支。
- 只替换外部 Ray 控制面与生产负载，不 mock manager 内部方法。

Bad Tests:
- 不直接调用 _watch_request_gates / _run_production_with_gate_watch。
- 不断言任务创建顺序等实现细节。

覆盖矩阵:
- TestAgentLoopManagerGateWatch
  - test_colocated_produce_batch_aborts_promptly_when_gate_poisons_mid_rollout
  - test_colocated_produce_batch_preserves_cancellation_and_no_extra_poll_on_fast_finish
  - test_real_async_strategy_retains_live_tasks_and_close_cleans_them
  - test_watch_request_gates_times_out_when_controller_hangs
"""

import asyncio
import time
import unittest
from types import SimpleNamespace

from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.rl.agent_loop_manager.agent_loop_manager import AgentLoopManager
from xtuner.v1.rl.agent_loop_manager.produce_utils import _TaskRunner
from xtuner.v1.rl.agent_loop_manager.producer import AsyncProduceStrategyConfig
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig


class _RecordingRemote:
    def __init__(self, outcomes: list[BaseException | None] | None = None):
        self._outcomes = list(outcomes or [])
        self.calls: list[tuple[tuple, dict]] = []

    async def remote(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        outcome = self._outcomes.pop(0) if self._outcomes else None
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class _FakeController:
    def __init__(self, health_outcomes: list[BaseException | None]):
        self.continue_generation = _RecordingRemote()
        self.assert_request_gates_healthy = _RecordingRemote(health_outcomes)
        self.pause_generation = _RecordingRemote()
        self.abort_for_close = _RecordingRemote()


class _HangAfterFirstRemote:
    """Health RPC that returns once and then hangs forever."""

    def __init__(self):
        self.calls = 0
        self.hung = asyncio.Event()

    async def remote(self):
        self.calls += 1
        if self.calls == 1:
            return None
        self.hung.set()
        await asyncio.Event().wait()


class _FakeReplayBuffer:
    def __init__(self, group: list[RolloutState]):
        self._group = group

    async def refresh_staleness(self, **kwargs) -> dict[str, int]:
        return {"task": 0}

    async def take_batch(self, task_batch_sizes: dict[str, int]):
        return {"task": [self._group]}, {"task": 1}

    async def count_statuses(self, task_names, statuses):
        return {"task": {}}

    async def count(self, task_name, group_status):
        return 0


class _BlockingAgentLoop:
    """Local agent loop whose generation stays live until cancelled."""

    def __init__(self):
        self.started = asyncio.Event()
        self.cleaned = asyncio.Event()

    async def generate_group(self, states, *, enable_partial_rollout: bool = False):
        self.started.set()
        try:
            await asyncio.Event().wait()
        finally:
            self.cleaned.set()


class _FakeSampler:
    def __init__(self, group: list[RolloutState]):
        self._group = group

    async def sample(self, *, task_name: str, group_status=None):
        return self._group


class _BlockingStrategy:
    stale_threshold = None
    token_stale_threshold = None
    tail_batch_trigger_size = -1

    def __init__(self):
        self.started = asyncio.Event()
        self.closed = False

    async def produce_batch(self, context) -> None:
        self.started.set()
        await asyncio.Event().wait()

    async def pause_produce(self, context, fail_on_timeout: bool = False) -> float:
        return 0.0

    async def close(self) -> None:
        self.closed = True


class _FastStrategy(_BlockingStrategy):
    async def produce_batch(self, context) -> None:
        self.started.set()


class TestAgentLoopManagerGateWatch(unittest.IsolatedAsyncioTestCase):
    def _build(self, *, health_outcomes: list[BaseException | None], strategy):
        self.group = [RolloutState(group_id=1, rollout_id=0, session_id=1, message=[{"role": "user", "content": "x"}])]
        controller = _FakeController(health_outcomes)
        manager = AgentLoopManager(
            task_runners=[_TaskRunner("task", None, strategy, None)],
            replay_buffer=_FakeReplayBuffer(self.group),
            rollout_controller=controller,
            cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(),
        )
        return manager, controller

    async def test_colocated_produce_batch_aborts_promptly_when_gate_poisons_mid_rollout(self):
        # 门控巡检捕获第 3 层投毒后，produce_batch 必须立刻中断阻塞中的生产任务并上抛原异常，不残留巡检任务。
        strategy = _BlockingStrategy()
        manager, controller = self._build(
            health_outcomes=[None, RuntimeError("Unsettled requests stop this run: faulted")], strategy=strategy
        )
        manager._GATE_HEALTH_POLL_INTERVAL_S = 0.02

        started = time.perf_counter()
        with self.assertRaisesRegex(RuntimeError, "Unsettled requests"):
            await manager.produce_batch(1, 1, model_step=0)
        self.assertLess(time.perf_counter() - started, 0.5)
        self.assertTrue(strategy.started.is_set())
        self.assertEqual(len(controller.assert_request_gates_healthy.calls), 2)
        self.assertFalse(
            [task for task in asyncio.all_tasks() if task is not asyncio.current_task() and not task.done()]
        )

        await manager.close()
        self.assertTrue(strategy.closed)

    async def test_colocated_produce_batch_preserves_cancellation_and_no_extra_poll_on_fast_finish(self):
        # 快速完成时只在入口检查一次门控；外部取消时干净回收巡检与生产任务并保留取消语义。
        fast_manager, fast_controller = self._build(health_outcomes=[None], strategy=_FastStrategy())
        result = await fast_manager.produce_batch(1, 1, model_step=0)
        self.assertEqual(result.rollout_states, [self.group])
        self.assertEqual(len(fast_controller.assert_request_gates_healthy.calls), 1)
        await fast_manager.close()

        strategy = _BlockingStrategy()
        manager, controller = self._build(health_outcomes=[], strategy=strategy)
        task = asyncio.create_task(manager.produce_batch(1, 1, model_step=0))
        await strategy.started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(len(controller.assert_request_gates_healthy.calls), 1)
        self.assertFalse(
            [
                pending
                for pending in asyncio.all_tasks()
                if pending is not asyncio.current_task() and not pending.done()
            ]
        )

        await manager.close()
        self.assertTrue(strategy.closed)

    async def test_real_async_strategy_retains_live_tasks_and_close_cleans_them(self):
        # 真实 AsyncProduceStrategy(retain_live_tasks=True) 在门控投毒中断生产后保留活跃任务，并由 close() 完整回收。
        group = [RolloutState(group_id=1, rollout_id=0, session_id=1, message=[{"role": "user", "content": "x"}])]
        agent_loop = _BlockingAgentLoop()
        strategy = AsyncProduceStrategyConfig().build(retain_live_tasks=True)
        controller = _FakeController([None, RuntimeError("Unsettled requests stop this run: faulted")])
        manager = AgentLoopManager(
            task_runners=[_TaskRunner("task", agent_loop, strategy, _FakeSampler(group))],
            replay_buffer=_FakeReplayBuffer(group),
            rollout_controller=controller,
            cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(),
        )
        manager._GATE_HEALTH_POLL_INTERVAL_S = 0.02

        with self.assertRaisesRegex(RuntimeError, "Unsettled requests"):
            await asyncio.wait_for(manager.produce_batch(1, 1, model_step=0), timeout=5)
        self.assertTrue(agent_loop.started.is_set())
        self.assertEqual(strategy.pending_task_count(), 1)
        self.assertFalse(agent_loop.cleaned.is_set())

        await manager.close()
        self.assertEqual(strategy.pending_task_count(), 0)
        self.assertTrue(agent_loop.cleaned.is_set())

    async def test_watch_request_gates_times_out_when_controller_hangs(self):
        # Controller 自身假死时，巡检外层超时必须作为第 3 层故障上抛，不能永久挂死生产窗口。
        strategy = _BlockingStrategy()
        health = _HangAfterFirstRemote()
        controller = SimpleNamespace(
            continue_generation=_RecordingRemote(),
            assert_request_gates_healthy=health,
            pause_generation=_RecordingRemote(),
            abort_for_close=_RecordingRemote(),
        )
        manager = AgentLoopManager(
            task_runners=[_TaskRunner("task", None, strategy, None)],
            replay_buffer=_FakeReplayBuffer(
                [RolloutState(group_id=1, rollout_id=0, session_id=1, message=[{"role": "user", "content": "x"}])]
            ),
            rollout_controller=controller,
            cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(freeze_timeout=0.01),
        )
        manager._GATE_HEALTH_POLL_INTERVAL_S = 0.01
        manager._GATE_HEALTH_RPC_GRACE_S = 0.01

        started = time.perf_counter()
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(manager.produce_batch(1, 1, model_step=0), timeout=2)
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertTrue(health.hung.is_set())
        self.assertEqual(health.calls, 2)

        await manager.close()
        self.assertTrue(strategy.closed)


if __name__ == "__main__":
    unittest.main()
