"""RLDisaggregatedTrainer 的 public 行为测试。

Good Tests:
- 通过 fit()、weight_update()、同步周期校验和资源布局不变量验证行为。
- 用 _FakeManager 和轻量 controller 替代真实 Ray worker。
- 只断言 step 递进、producer 恢复 model_step、checkpoint 文件等可观察结果。
- 对 async producer/consumer 只验证最终业务结果；内部任务编排放到 AgentLoopManager 测试中。

Bad Tests:
- 不直接测试 _sync_weights_and_save、_log_step、_resume_from_checkpoint 等私有 helper。
- 不把 save/sync/eval 的内部调用顺序当成契约。
- 只保留 eval 先于 continue_produce 这类对外可见顺序。
- 不重复验证 RLThroughputBenchmark schema；统一放在 colocate trainer 测试中覆盖。

本文件主要覆盖的 public 行为:
- disaggregated fit 遇到空 EXPIRED_BATCH 时重试同一个 train_step，不推进 _cur_step。
- 非空 EXPIRED_BATCH 仍会训练，并用当前完成的 model_step 恢复 producer。
- checkpoint 保存发生在 fit 完成的 model_step 上，且 manager.save 为 async 调用。
- eval 在 producer 恢复前运行；weight_update 本身不直接 pause/continue rollout controller。
- sync/checkpoint/eval interval 必须是 sync_weights_interval 的整数倍，资源布局必须 fail fast。
- 前台训练 batch 阻塞时，后台 producer 仍能在事件循环中继续推进。
"""

import asyncio
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from xtuner.v1.data_proto.rl_data import RolloutState, Status
from xtuner.v1.rl.agent_loop_manager import (
    AgentLoopManagerStatus,
    ProduceBatchResult,
    ProduceBatchStatus,
)
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.rl.rollout.cross_weight_update_rollout import CrossWeightUpdateRolloutConfig
from xtuner.v1.train.rl_trainer import RLDisaggregatedTrainer, _validate_sync_intervals


def make_train_state(session_id=None):
    state = RolloutState(
        group_id=1,
        rollout_id=1,
        session_id=session_id,
        message=[],
        status=Status.COMPLETED,
        prompt_ids=[1],
        response_ids=[2],
        response_model_steps=[0],
        input_ids=[1, 2],
        labels=[-100, 2],
    )
    state.set_training_fields(input_ids=state.input_ids, labels=state.labels, logprobs=state.logprobs)
    return state


class _FakeManager:
    def __init__(self, get_batch_results):
        self._results = list(get_batch_results)
        self._status = AgentLoopManagerStatus.NORMAL
        self._finish_event = asyncio.Event()
        self.calls: list[object] = []

    async def produce_loop(self, batch_size: int):
        self.calls.append(("produce_loop_start", batch_size))
        await self._finish_event.wait()
        self.calls.append("produce_loop_exit")

    async def get_batch(self, batch_size: int, train_step: int):
        self.calls.append(("get_batch", batch_size, train_step))
        return self._results.pop(0)

    async def prepare_sync(self, checkpoint_due):
        self.calls.append(("prepare_sync", checkpoint_due))

    async def pause_produce(self):
        self.calls.append("pause_produce")
        return 0.25

    async def close(self):
        self.calls.append("close")

    async def continue_produce(self, model_step: int):
        self.calls.append(("continue_produce", model_step))

    def shutdown(self):
        self.calls.append("shutdown")
        self._status = AgentLoopManagerStatus.FINISH
        self._finish_event.set()


class _TickingManager(_FakeManager):
    def __init__(self, get_batch_results, training_started: threading.Event, producer_ticked: threading.Event):
        super().__init__(get_batch_results)
        self._training_started = training_started
        self._producer_ticked = producer_ticked

    async def produce_loop(self, batch_size: int):
        self.calls.append(("produce_loop_start", batch_size))
        while not self._finish_event.is_set():
            if self._training_started.is_set():
                self.calls.append("produce_loop_tick_during_training")
                self._producer_ticked.set()
            await asyncio.sleep(0)
        self.calls.append("produce_loop_exit")


class _FailingProducerManager(_FakeManager):
    async def produce_loop(self, batch_size: int):
        self.calls.append(("produce_loop_start", batch_size))
        raise RuntimeError("background producer failed")

    async def get_batch(self, batch_size: int, train_step: int):
        self.calls.append(("get_batch", batch_size, train_step))
        await asyncio.sleep(0.05)
        return self._results.pop(0)


class TestRLDisaggregatedTrainer(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def _make_trainer(self, agent_loop_manager, *, mock_step_logging: bool = True):
        trainer = RLDisaggregatedTrainer.__new__(RLDisaggregatedTrainer)
        trainer._debug_rollout = trainer._debug_train = False
        trainer.logger = MagicMock()
        trainer._cur_step = 0
        trainer._total_train_steps = 1
        trainer._global_train_step = 0
        trainer.train_batch_size = 2
        trainer._sync_weights_interval = 1
        trainer._enable_evaluate = False
        trainer._enable_initial_evaluate = False
        trainer._evaluate_step = 1
        trainer._debug_rollout = False
        trainer._debug_train = False
        trainer._checkpoint_interval = -1
        trainer._display_all_workers_log = False
        trainer._num_workers = 1.0
        trainer._rollout_num_workers = 1.0
        trainer._benchmark_start_time_s = 100.0
        trainer._benchmark_training_samples = 0
        trainer._benchmark_training_tokens = 0
        trainer._cpu_resource_manager = None
        trainer._distillation = DistillationTrainerAdapter(None)
        trainer._train_worker_cfg = SimpleNamespace(pack_max_length=16)
        trainer._rollout_config = SimpleNamespace(
            weight_update_host=None,
            weight_update_port=30000,
            cross_weight_update_rollout=None,
            skip_load_weights=False,
        )
        trainer._load_checkpoint_cfg = SimpleNamespace(checkpoint_path=None)
        trainer._meta = SimpleNamespace(
            latest_exp=SimpleNamespace(exp_dir=str(Path(self.temp_dir.name) / "exp")),
        )
        Path(trainer.exp_dir).mkdir(parents=True, exist_ok=True)
        trainer.agent_loop_manager = agent_loop_manager
        trainer.eval_agent_loop_manager = SimpleNamespace(produce_batch=AsyncMock())
        trainer.evaluator = MagicMock(eval_batch_size=1, run=MagicMock(return_value={"acc": 1.0}))
        trainer._exp_tracker = MagicMock()
        trainer._save_trajectories = MagicMock()
        trainer._save_eval_trajectories = MagicMock()
        trainer._release_trace_sessions = MagicMock(return_value=set())
        if mock_step_logging:
            trainer._log_step = MagicMock()
        trainer._maybe_save_checkpoint = AsyncMock()
        trainer._maybe_save_hf = MagicMock()
        trainer._checkpoint_no_save_replay_buffer = False
        trainer.train_controller = SimpleNamespace(
            fit=MagicMock(
                return_value=(
                    [{"train_metrics": [], "sft_train_metrics": {}}],
                    {"batch_size": 1, "rewards/mean": 1.0},
                )
            ),
            onload=MagicMock(return_value="onload"),
            offload=MagicMock(return_value="offload"),
            weight_update=MagicMock(return_value="update"),
        )
        trainer.rollout_controller = SimpleNamespace(
            abort_for_close=SimpleNamespace(remote=AsyncMock(return_value=None)),
            shutdown=SimpleNamespace(remote=AsyncMock(return_value=None)),
            shutdown_inactive_workers=SimpleNamespace(
                remote=MagicMock(return_value="rollout_inactive_workers_shutdown")
            ),
            restart_inactive_workers=SimpleNamespace(remote=MagicMock(return_value="rollout_restarted")),
            pause_generation=SimpleNamespace(remote=MagicMock(return_value="pause")),
            continue_generation=SimpleNamespace(remote=MagicMock(return_value="continue")),
            offload=SimpleNamespace(remote=AsyncMock(return_value="offload")),
            onload_weights=SimpleNamespace(remote=AsyncMock(return_value="onload_weights")),
            onload_kvcache=SimpleNamespace(remote=AsyncMock(return_value="onload_kvcache")),
            validate_registered_workers_to_proxy=SimpleNamespace(remote=AsyncMock(return_value=None)),
        )
        return trainer

    def _run_fit(self, trainer):
        trainer.fit()

    def _minimal_train_info(self, *, training_samples: int, training_tokens: int, benchmark_end_time_s: float = 108.0):
        return {
            "data_info": {
                "batch_size": training_samples,
                "training_samples": training_samples,
                "training_tokens": training_tokens,
                "benchmark_end_time_s": benchmark_end_time_s,
            },
            "workers_log_item": [
                {
                    "rollout_is_metrics": {},
                    "mismatch_metrics": {},
                    "rollout_entropy": 0.0,
                    "train_entropy": 0.0,
                    "train_metrics": [],
                    "sft_train_metrics": {},
                }
            ],
        }

    def test_debug_mode_allocates_only_the_selected_resource_pool(self):
        for mode in ("rollout", "train"):
            trainer = self._make_trainer(_FakeManager([]))
            trainer._debug_rollout = mode == "rollout"
            trainer._debug_train = mode == "train"
            with patch(
                "xtuner.v1.train.rl_trainer.AutoAcceleratorWorkers.build_placement_group",
                return_value=SimpleNamespace(id="selected"),
            ) as build:
                train_pg, rollout_pg = trainer._build_disaggregated_placement_groups("train", "rollout")
            self.assertEqual(build.call_count, 1)
            self.assertEqual(train_pg is None, mode == "rollout")
            self.assertEqual(rollout_pg is None, mode == "train")

    def test_debug_rollout_saves_three_steps_without_optimizer_or_sync(self):
        states = [[RolloutState(message=[], status=Status.COMPLETED)]]
        manager = _FakeManager([ProduceBatchResult(rollout_states=states) for _ in range(3)])
        trainer = self._make_trainer(manager)
        trainer._debug_rollout = True
        trainer._total_train_steps = 3
        trainer._save_debug_rollout_batch = MagicMock()
        trainer._sync_weights_and_save = AsyncMock()
        trainer.fit()
        self.assertEqual([c.args[1] for c in trainer._save_debug_rollout_batch.call_args_list], [1, 2, 3])
        trainer.train_controller.fit.assert_not_called()
        trainer._sync_weights_and_save.assert_not_awaited()
        self.assertEqual(trainer._cur_step, 3)

    def test_debug_train_reuses_existing_loop_and_saves_actor_optimizer(self):
        trainer = self._make_trainer(_FakeManager([]))
        trainer._debug_train = True
        trainer._fit_debug_train = AsyncMock()
        trainer.train_controller.save = MagicMock()
        trainer.fit()
        trainer._fit_debug_train.assert_awaited_once_with()
        trainer.train_controller.save.assert_called_once_with(str(trainer.exp_dir / "debug-train-dcp"), False)

    def test_final_step_stops_background_producer_before_checkpoint(self):
        """末步跳过 pause_produce 时，必须在存盘前 shutdown 生产者调度。"""
        manager = _FakeManager([ProduceBatchResult(rollout_states=[[make_train_state()]])])
        trainer = self._make_trainer(manager)
        trainer._rollout_config = SimpleNamespace(
            weight_update_host=None,
            weight_update_port=30000,
            cross_weight_update_rollout=CrossWeightUpdateRolloutConfig(
                wait_timeout=3600, freeze_timeout=5, drain_timeout=3900
            ),
            skip_load_weights=False,
        )
        trainer._initialize_rollout = AsyncMock(return_value=0)
        save_seen_shutdown: list[bool] = []

        async def save(step: int) -> None:
            # 存盘读取 sampler/replay_buffer 时后台 producer 必须已经停止调度。
            save_seen_shutdown.append("shutdown" in manager.calls)

        trainer._maybe_save_checkpoint = AsyncMock(side_effect=save)
        trainer.fit()
        self.assertEqual(save_seen_shutdown, [True])
        self.assertNotIn("pause_produce", manager.calls)
        self.assertNotIn(("continue_produce", 1), manager.calls)

    def test_fit_persists_checkpoint_for_completed_model_step(self):
        # 验证 checkpoint 以 fit 完成的 model_step 为准，并通过 async manager.save 落盘。
        train_sample = make_train_state()
        manager = _FakeManager([ProduceBatchResult(rollout_states=[[train_sample]])])
        manager.save = AsyncMock()
        trainer = self._make_trainer(manager)
        trainer._checkpoint_interval = 1
        trainer._checkpoint_maxkeep = None
        trainer._checkpoint_no_save_optimizer = False
        trainer._hf_interval = -1
        trainer._meta_path = ".xtuner_rl_disaggregated_trainer"
        trainer._meta.latest_exp.checkpoint_list = []
        trainer._meta.model_dump_json = MagicMock(return_value="{}")
        trainer.train_controller.save = MagicMock()
        trainer._maybe_save_checkpoint = RLDisaggregatedTrainer._maybe_save_checkpoint.__get__(
            trainer, RLDisaggregatedTrainer
        )

        with (
            patch("xtuner.v1.train.rl_trainer.ray.get", side_effect=lambda obj, timeout=None: obj),
            patch("xtuner.v1.train.rl_trainer.bind_train_rollout"),
        ):
            trainer.fit()

        checkpoint_path = Path(trainer.exp_dir) / trainer._CHECKPOINT_DIR / "ckpt-step-1"
        manager.save.assert_awaited_once_with(checkpoint_path, model_step=1, no_save_replay_buffer=False)
        with (checkpoint_path / trainer._SAVE_TRAIN_STATE_PATH).open("r") as f:
            self.assertEqual(json.load(f), {"cur_step": 1})
        self.assertIn(("continue_produce", 1), manager.calls)
        self.assertEqual(trainer._cur_step, 1)

    def test_fit_does_not_publish_weights_after_rollout_offload_fails(self):
        manager = _FakeManager([ProduceBatchResult(rollout_states=[[make_train_state()]])])
        trainer = self._make_trainer(manager)
        trainer.rollout_controller.offload.remote = MagicMock(side_effect=RuntimeError("rollout offload failed"))

        with (
            patch("xtuner.v1.train.rl_trainer.ray.get", side_effect=lambda obj, timeout=None: obj),
            self.assertRaisesRegex(RuntimeError, "rollout offload failed"),
        ):
            trainer.fit()

        trainer.rollout_controller.onload_weights.remote.assert_not_called()
        trainer.train_controller.weight_update.assert_not_called()
        self.assertNotIn(("continue_produce", 1), manager.calls)
        self.assertEqual(trainer._cur_step, 0)

    def test_fit_retries_same_step_after_empty_expired_skip(self):
        # 验证空 expired batch 只同步上一版模型，不推进 train_step，并重试同一步。
        train_sample = make_train_state()
        manager = _FakeManager(
            [
                ProduceBatchResult(rollout_states=[], status=ProduceBatchStatus.EXPIRED_BATCH),
                ProduceBatchResult(rollout_states=[[train_sample]], status=ProduceBatchStatus.NORMAL),
            ]
        )
        trainer = self._make_trainer(manager)
        trainer._total_train_steps = 2
        trainer._cur_step = 1
        trainer._sync_weights_and_save = AsyncMock()

        self._run_fit(trainer)

        self.assertEqual(
            [call for call in manager.calls if isinstance(call, tuple) and call[0] == "get_batch"],
            [("get_batch", 2, 2), ("get_batch", 2, 2)],
        )
        trainer.train_controller.fit.assert_called_once()
        self.assertIn(("continue_produce", 1), manager.calls)
        self.assertIn(("continue_produce", 2), manager.calls)
        self.assertEqual(trainer._cur_step, 2)
        self.assertIn("produce_loop_exit", manager.calls)

    def test_fit_trains_non_empty_expired_batch_then_syncs_current_step(self):
        # 验证非空 expired batch 仍会训练，并用当前完成的 model_step 恢复 producer。
        train_sample = make_train_state()
        manager = _FakeManager(
            [ProduceBatchResult(rollout_states=[[train_sample]], status=ProduceBatchStatus.EXPIRED_BATCH)]
        )
        trainer = self._make_trainer(manager)
        trainer._sync_weights_and_save = AsyncMock()

        self._run_fit(trainer)

        trainer.train_controller.fit.assert_called_once()
        self.assertIn(("continue_produce", 1), manager.calls)
        self.assertEqual(trainer._cur_step, 1)

    def test_fit_rebinds_weight_update_with_rollout_update_address(self):
        # 验证非共卡后续同步权重时继续沿用 rollout config 中的 NCCL update 地址。
        train_sample = make_train_state()
        manager = _FakeManager([ProduceBatchResult(rollout_states=[[train_sample]])])
        trainer = self._make_trainer(manager)
        trainer._rollout_config = SimpleNamespace(
            weight_update_host="10.0.0.1",
            weight_update_port=23456,
            cross_weight_update_rollout=None,
            skip_load_weights=False,
        )

        with (
            patch("xtuner.v1.train.rl_trainer.ray.get", side_effect=lambda obj, timeout=None: obj),
            patch("xtuner.v1.train.rl_trainer.bind_train_rollout") as bind_train_rollout_mock,
        ):
            trainer.fit()

        bind_train_rollout_mock.assert_called_once_with(
            train_controller=trainer.train_controller,
            rollout_controller=trainer.rollout_controller,
            rollout_config=trainer._rollout_config,
        )

    def test_fit_keeps_background_producer_running_while_training_blocks(self):
        # 验证真实 _train_one_batch 把阻塞训练放进线程时，后台 producer 仍能在 fit loop 上推进。
        train_sample = make_train_state()
        training_started = threading.Event()
        producer_ticked = threading.Event()
        manager = _TickingManager(
            [ProduceBatchResult(rollout_states=[[train_sample]], status=ProduceBatchStatus.NORMAL)],
            training_started,
            producer_ticked,
        )
        trainer = self._make_trainer(manager)
        trainer._sync_weights_and_save = AsyncMock()

        def blocking_fit(*args, **kwargs):
            # 在线程内阻塞，模拟真实训练；只有 fit loop 空闲时 producer 才能 tick。
            training_started.set()
            if not producer_ticked.wait(timeout=2.0):
                raise AssertionError("background producer did not run while training was blocked")
            return (
                [
                    {
                        "rollout_is_metrics": {},
                        "mismatch_metrics": {},
                        "rollout_entropy": 0.0,
                        "train_entropy": 0.0,
                        "train_metrics": [],
                        "sft_train_metrics": {},
                    }
                ],
                {"batch_size": 1, "rewards/mean": 1.0},
            )

        trainer.train_controller.fit.side_effect = blocking_fit

        self._run_fit(trainer)

        trainer.train_controller.fit.assert_called_once()
        self.assertIn("produce_loop_tick_during_training", manager.calls)
        self.assertEqual(trainer._cur_step, 1)

    def test_train_batch_releases_only_consumed_trace_sessions_for_disaggregated_rollout(self):
        # 后台 producer 在 learner 训练期间仍会创建 trace；训练结束只能释放当前消费 batch 的 session。
        train_sample = make_train_state(session_id=101)
        trainer = self._make_trainer(_FakeManager([]))
        trainer._release_trace_sessions = RLDisaggregatedTrainer._release_trace_sessions.__get__(
            trainer, RLDisaggregatedTrainer
        )
        live_session_ids = {"101", "202"}

        def release_sessions(session_ids):
            released = [session_id for session_id in session_ids if session_id in live_session_ids]
            live_session_ids.difference_update(released)
            return released

        store = SimpleNamespace(
            release_sessions=SimpleNamespace(remote=MagicMock(side_effect=release_sessions)),
        )

        with (
            patch("xtuner.v1.rl.rollout.trace_store.get_existing_store", return_value=store),
            patch("xtuner.v1.train.rl_trainer.ray.get", side_effect=lambda value: value),
        ):
            asyncio.run(
                trainer._train_one_batch(
                    [[train_sample]],
                    train_step=1,
                    step_timer_dict={},
                )
            )

        store.release_sessions.remote.assert_called_once_with(["101"])
        self.assertEqual(live_session_ids, {"202"})

    def test_evaluation_releases_only_eval_sessions_and_preserves_leftovers(self):
        eval_sample = SimpleNamespace(group_id=2, rollout_id=2, session_id="eval")
        trainer = self._make_trainer(_FakeManager([]))
        trainer._release_trace_sessions = RLDisaggregatedTrainer._release_trace_sessions.__get__(
            trainer, RLDisaggregatedTrainer
        )
        trainer.eval_agent_loop_manager.produce_batch = AsyncMock(
            return_value=ProduceBatchResult(rollout_states=[[eval_sample]])
        )
        live_session_ids = {"leftover", "eval"}

        def release_sessions(session_ids):
            released = [session_id for session_id in session_ids if session_id in live_session_ids]
            live_session_ids.difference_update(released)
            return released

        store = SimpleNamespace(
            release_sessions=SimpleNamespace(remote=MagicMock(side_effect=release_sessions)),
        )
        with (
            patch("xtuner.v1.rl.rollout.trace_store.get_existing_store", return_value=store),
            patch("xtuner.v1.train.rl_trainer.ray.get", side_effect=lambda value: value),
        ):
            metrics = asyncio.run(trainer._run_evaluation(train_step=1))

        self.assertEqual(metrics, {"acc": 1.0})
        store.release_sessions.remote.assert_called_once_with(["eval"])
        self.assertEqual(live_session_ids, {"leftover"})

    def test_evaluation_releases_eval_sessions_when_evaluator_fails(self):
        eval_sample = SimpleNamespace(group_id=2, rollout_id=2, session_id="eval")
        trainer = self._make_trainer(_FakeManager([]))
        trainer.eval_agent_loop_manager.produce_batch = AsyncMock(
            return_value=ProduceBatchResult(rollout_states=[[eval_sample]])
        )
        trainer.evaluator.run = MagicMock(side_effect=RuntimeError("evaluation failed"))

        with self.assertRaisesRegex(RuntimeError, "evaluation failed"):
            asyncio.run(trainer._run_evaluation(train_step=1))

        trainer._release_trace_sessions.assert_called_once_with(["eval"])

    def test_initial_evaluation_releases_only_its_sessions(self):
        eval_sample = SimpleNamespace(group_id=2, rollout_id=2, session_id="initial-eval")
        trainer = self._make_trainer(_FakeManager([]))
        trainer.eval_agent_loop_manager.produce_batch = AsyncMock(
            return_value=ProduceBatchResult(rollout_states=[[eval_sample]])
        )

        asyncio.run(trainer._run_initial_evaluate())

        trainer._release_trace_sessions.assert_called_once_with(["initial-eval"])

    def test_fit_observes_background_producer_failure_before_training_waited_batch(self):
        # 后台 producer 异常是终止性失败；前台 get_batch 还在等待时必须立刻暴露，不能先训练随后才失败。
        train_sample = SimpleNamespace(group_id=1, rollout_id=1, session_id=None)
        manager = _FailingProducerManager([ProduceBatchResult(rollout_states=[[train_sample]])])
        trainer = self._make_trainer(manager)

        with self.assertRaisesRegex(RuntimeError, "background producer failed"):
            self._run_fit(trainer)

        trainer.train_controller.fit.assert_not_called()
        self.assertIn(("get_batch", 2, 1), manager.calls)

    def test_fit_runs_eval_before_reset_and_stops_producer(self):
        # 验证 eval 在 producer 恢复前执行，避免生产侧提前抢占 rollout 资源。
        # 确定性排序依赖 RolloutState 的 group_id 和 rollout_id，测试用轻量对象模拟即可。
        train_sample = make_train_state()
        eval_sample = SimpleNamespace(group_id=2, rollout_id=2, session_id=None)
        manager = _FakeManager([ProduceBatchResult(rollout_states=[[train_sample]], status=ProduceBatchStatus.NORMAL)])
        trainer = self._make_trainer(manager)
        trainer._enable_evaluate = True
        events: list[str] = []

        async def sync_weights_and_save(train_step: int, step_timer_dict: dict):
            events.append("sync")

        async def eval_produce_batch(batch_size: int, train_step: int, model_step: int):
            events.append("eval")
            return ProduceBatchResult(rollout_states=[[eval_sample]])

        async def continue_produce(model_step: int):
            events.append("continue_produce")
            manager.calls.append(("continue_produce", model_step))

        trainer._sync_weights_and_save = AsyncMock(side_effect=sync_weights_and_save)
        trainer.eval_agent_loop_manager.produce_batch = AsyncMock(side_effect=eval_produce_batch)
        trainer.evaluator.run = MagicMock(return_value={"acc": 1.0})
        manager.continue_produce = continue_produce

        self._run_fit(trainer)

        trainer.train_controller.fit.assert_called_once()
        trainer.train_controller.onload.assert_not_called()
        self.assertEqual(events, ["sync", "eval", "continue_produce"])
        self.assertTrue(manager._finish_event.is_set())
        self.assertIn("produce_loop_exit", manager.calls)

    def test_log_step_records_disaggregated_effective_e2e_window(self):
        trainer = self._make_trainer(_FakeManager([]))
        trainer._log_step = RLDisaggregatedTrainer._log_step.__get__(trainer, RLDisaggregatedTrainer)
        trainer._num_workers = 3.0
        trainer._rollout_num_workers = 2.0

        trainer._log_step(
            train_step=1,
            step_timer_dict={
                "step": 10.0,
                "get_batch": 5.0,
                "prepare_data": 1.0,
                "training": 2.0,
            },
            produce_result=ProduceBatchResult(
                rollout_states=[],
                produced_samples=4,
                produced_tokens=120,
                produce_time_s=4.0,
            ),
            train_info=self._minimal_train_info(
                training_samples=3,
                training_tokens=60,
            ),
            eval_info={},
        )

        scalars = trainer._exp_tracker.add_scalars.call_args.kwargs["tag_scalar_dict"]
        self.assertAlmostEqual(scalars["throughput/e2e_effective_sgs"], 0.125)
        self.assertAlmostEqual(scalars["throughput/e2e_effective_tgs"], 2.5)
        self.assertAlmostEqual(scalars["throughput/effective_sgs"], 0.1)
        self.assertAlmostEqual(scalars["throughput/effective_tgs"], 2.0)
        self.assertAlmostEqual(scalars["throughput/training_tgs"], 10.0)
        self.assertAlmostEqual(scalars["throughput/rollout_sgs"], 0.5)
        self.assertAlmostEqual(scalars["throughput/rollout_tgs"], 15.0)

    def test_fit_logs_available_group_timings(self):
        result = ProduceBatchResult(
            rollout_states=[[make_train_state()]],
            group_gen_count=1,
            group_gen_mean_s=0.0,
        )
        trainer = self._make_trainer(_FakeManager([result]), mock_step_logging=False)
        trainer._sync_weights_and_save = AsyncMock()
        train_info = self._minimal_train_info(training_samples=1, training_tokens=1)
        trainer.train_controller.fit.return_value = (train_info["workers_log_item"], train_info["data_info"])

        trainer.fit()

        self.assertEqual(trainer._cur_step, 1)
        scalars = trainer._exp_tracker.add_scalars.call_args.kwargs["tag_scalar_dict"]
        self.assertEqual(scalars["timing/task_n"], 1)
        self.assertEqual(scalars["timing/task_mean_s"], 0.0)
        self.assertNotIn("timing/task_p50_s", scalars)
        self.assertNotIn("timing/task_p99_s", scalars)
        self.assertNotIn("timing/task_p99_p50_ratio", scalars)

    def test_log_step_records_every_teacher_timing_and_distillation_metric(self):
        trainer = self._make_trainer(_FakeManager([]))
        trainer._log_step = RLDisaggregatedTrainer._log_step.__get__(trainer, RLDisaggregatedTrainer)
        train_info = self._minimal_train_info(training_samples=2, training_tokens=8)
        train_info["workers_log_item"] = [
            {
                "rollout_is_metrics": {},
                "mismatch_metrics": {},
                "rollout_entropy": 0.0,
                "train_entropy": 0.0,
                "teacher_timings": {
                    "teacher_a": {"compute": 1.0, "onload": 2.0, "offload": 3.0},
                    "teacher_b": {"compute": 3.0, "onload": 4.0, "offload": 5.0},
                },
                "train_metrics": [{"actor_distillation_kl": 0.5, "sampled_opd_loss": 0.25, "policy_loss": 1.0}],
                "sft_train_metrics": {},
            },
            {
                "teacher_timings": {
                    "teacher_a": {"compute": 4.0, "onload": 1.0, "offload": 2.0},
                    "teacher_b": {"compute": 2.0, "onload": 3.0, "offload": 4.0},
                },
                "train_entropy": 0.0,
                "train_metrics": [],
                "sft_train_metrics": {},
            },
        ]

        trainer._log_step(
            train_step=1,
            step_timer_dict={},
            produce_result=ProduceBatchResult(rollout_states=[]),
            train_info=train_info,
            eval_info={},
        )

        scalars = trainer._exp_tracker.add_scalars.call_args.kwargs["tag_scalar_dict"]
        self.assertEqual(scalars["time/train_teacher/teacher_a/compute"], 4.0)
        self.assertEqual(scalars["time/train_teacher/teacher_a/onload"], 2.0)
        self.assertEqual(scalars["time/train_teacher/teacher_a/offload"], 3.0)
        self.assertEqual(scalars["time/train_teacher/teacher_b/compute"], 3.0)
        self.assertEqual(scalars["time/train_teacher/total/compute"], 6.0)
        self.assertEqual(scalars["time/train_teacher_compute"], 6.0)
        self.assertNotIn("distillation/actor_distillation_kl", scalars)
        self.assertNotIn("distillation/sampled_opd_loss", scalars)
        self.assertNotIn("distillation/policy_loss", scalars)

    def test_update_weights_pauses_generation_without_onloading_rollout(self):
        manager = _FakeManager([])
        trainer = self._make_trainer(manager)

        with patch("xtuner.v1.train.rl_trainer.ray.get", side_effect=lambda obj, timeout=None: obj):
            trainer.weight_update = RLDisaggregatedTrainer.weight_update.__get__(trainer, RLDisaggregatedTrainer)
            trainer.weight_update()

        trainer.rollout_controller.pause_generation.remote.assert_not_called()
        trainer.rollout_controller.continue_generation.remote.assert_not_called()
        trainer.rollout_controller.onload_weights.remote.assert_not_called()
        trainer.rollout_controller.onload_kvcache.remote.assert_not_called()

    def test_resume_from_checkpoint_makes_empty_init_workers_ready(self):
        trainer = RLDisaggregatedTrainer.__new__(RLDisaggregatedTrainer)
        trainer._debug_rollout = trainer._debug_train = False
        trainer.logger = MagicMock()
        trainer._load_checkpoint_cfg = SimpleNamespace(checkpoint_path=Path(self.temp_dir.name))
        trainer.train_controller = SimpleNamespace(resume=MagicMock(return_value="resume"))
        sleeping = {"weights", "kv_cache"}
        weights_received = False
        weights_resident = True  # Empty-init allocates GPU storage without ready weights.

        def offload():
            nonlocal weights_resident
            weights_resident = False
            sleeping.update(("weights", "kv_cache"))
            events.append("offload")

        def wake_weights():
            nonlocal weights_resident
            self.assertFalse(weights_resident, "Release initial GPU allocations before waking weights")
            self.assertFalse(weights_received, "Allocate weights before receiving the checkpoint")
            weights_resident = True
            sleeping.remove("weights")
            events.append("weights_allocated")

        def receive_weights():
            nonlocal weights_received
            self.assertNotIn("weights", sleeping, "NCCL transfer does not clear the engine's sleep tags")
            self.assertIn("kv_cache", sleeping, "Warmup must not run on uninitialized weights")
            weights_received = True
            events.append("update_weights")

        def wake_kvcache():
            self.assertTrue(weights_received)
            sleeping.remove("kv_cache")
            events.append("ready")

        trainer.rollout_controller = SimpleNamespace(
            pause_generation=SimpleNamespace(remote=AsyncMock(return_value="pause_generation")),
            continue_generation=SimpleNamespace(remote=AsyncMock(return_value="continue_generation")),
            offload=SimpleNamespace(remote=AsyncMock(side_effect=offload)),
            onload_weights=SimpleNamespace(remote=AsyncMock(side_effect=wake_weights)),
            onload_kvcache=SimpleNamespace(remote=AsyncMock(side_effect=wake_kvcache)),
        )
        trainer._rollout_config = SimpleNamespace(cross_weight_update_rollout=None, skip_load_weights=False)
        events: list[str] = []

        async def manager_resume(checkpoint_path):
            events.append(f"manager_resume:{Path(checkpoint_path).name}")
            return 3

        async def manager_continue_produce(model_step: int):
            self.assertFalse(sleeping, "Producer must not resume while inference is sleeping")
            events.append(f"continue_produce:{model_step}")

        trainer.agent_loop_manager = SimpleNamespace(
            pause_produce=AsyncMock(),
            resume=AsyncMock(side_effect=manager_resume),
            continue_produce=AsyncMock(side_effect=manager_continue_produce),
        )
        trainer.weight_update = MagicMock(side_effect=receive_weights)

        trainer._cur_step = 3

        asyncio.run(trainer._initialize_rollout(Path(self.temp_dir.name)))

        trainer.agent_loop_manager.resume.assert_awaited_once_with(Path(self.temp_dir.name))
        trainer.agent_loop_manager.continue_produce.assert_awaited_once_with(model_step=3)
        self.assertTrue(events[0].startswith("manager_resume:"))
        self.assertEqual(
            events[1:],
            ["offload", "weights_allocated", "update_weights", "ready", "continue_produce:3"],
        )

    def test_resume_failure_does_not_resume_production(self):
        for failure in ("offload", "onload_weights", "weight_update", "onload_kvcache"):
            with self.subTest(failure=failure):
                trainer = self._make_trainer(_FakeManager([]))
                trainer._cur_step = 3
                trainer._resume_agent_loop_manager = AsyncMock(return_value=3)
                trainer.agent_loop_manager.continue_produce = AsyncMock()
                operation = (
                    trainer.train_controller.weight_update
                    if failure == "weight_update"
                    else getattr(trainer.rollout_controller, failure).remote
                )
                operation.side_effect = RuntimeError(failure)
                with self.assertRaisesRegex(RuntimeError, failure):
                    asyncio.run(trainer._initialize_rollout(Path(self.temp_dir.name)))
                trainer.agent_loop_manager.continue_produce.assert_not_awaited()

    def test_validate_sync_schedule_accepts_multiples(self):
        # 验证保存、HF 导出、评测周期都可以对齐 sync_weights_interval。
        _validate_sync_intervals(sync_weights_interval=2, checkpoint_interval=4, hf_interval=6)
        _validate_sync_intervals(sync_weights_interval=2, checkpoint_interval=-1, hf_interval=None)
        _validate_sync_intervals(
            sync_weights_interval=2,
            checkpoint_interval=-1,
            hf_interval=None,
            evaluate_step=4,
            enable_evaluate=True,
        )

    def test_validate_sync_schedule_rejects_non_multiple_checkpoint_interval(self):
        # 验证 checkpoint_interval 不能落在非权重同步 step 上。
        with self.assertRaisesRegex(ValueError, "checkpoint_interval=5.*sync_weights_interval=2"):
            _validate_sync_intervals(sync_weights_interval=2, checkpoint_interval=5, hf_interval=-1)

    def test_validate_sync_schedule_rejects_non_multiple_hf_interval(self):
        # 验证 hf_interval 不能落在非权重同步 step 上。
        with self.assertRaisesRegex(ValueError, "hf_interval=5.*sync_weights_interval=2"):
            _validate_sync_intervals(sync_weights_interval=2, checkpoint_interval=4, hf_interval=5)

    def test_validate_sync_schedule_rejects_non_multiple_evaluate_step(self):
        # 验证 evaluate_step 不能落在非权重同步 step 上。
        with self.assertRaisesRegex(ValueError, "evaluate_step=5.*sync_weights_interval=2"):
            _validate_sync_intervals(
                sync_weights_interval=2,
                checkpoint_interval=4,
                hf_interval=6,
                evaluate_step=5,
                enable_evaluate=True,
            )

    def test_resource_layout_uses_distinct_train_and_rollout_group_names(self):
        # 验证 train/rollout placement group 使用不同名字，避免 Ray 复用同一组资源。
        trainer = RLDisaggregatedTrainer.__new__(RLDisaggregatedTrainer)
        trainer._debug_rollout = trainer._debug_train = False
        trainer.logger = MagicMock()
        trainer._meta = SimpleNamespace(
            latest_exp=SimpleNamespace(exp_dir=str(Path(self.temp_dir.name) / "20260416130000")),
        )
        train_pg = SimpleNamespace(id="train-pg-id")
        rollout_pg = SimpleNamespace(id="rollout-pg-id")

        with patch(
            "xtuner.v1.train.rl_trainer.AutoAcceleratorWorkers.build_placement_group",
            side_effect=[train_pg, rollout_pg],
        ) as build_pg:
            built_train_pg, built_rollout_pg = trainer._build_disaggregated_placement_groups(
                train_resources=object(),
                rollout_resources=object(),
            )

        self.assertIs(built_train_pg, train_pg)
        self.assertIs(built_rollout_pg, rollout_pg)
        self.assertEqual(
            build_pg.call_args_list[0].kwargs["name"],
            "xtuner_rl_disagg_20260416130000_train",
        )
        self.assertEqual(
            build_pg.call_args_list[1].kwargs["name"],
            "xtuner_rl_disagg_20260416130000_rollout",
        )

    def test_resource_layout_fails_fast_when_train_and_rollout_share_group(self):
        # 验证 Ray 返回同一 placement group 时 fail fast，并打印可排查的不变量。
        trainer = RLDisaggregatedTrainer.__new__(RLDisaggregatedTrainer)
        trainer._debug_rollout = trainer._debug_train = False
        trainer.logger = MagicMock()
        trainer._meta = SimpleNamespace(
            latest_exp=SimpleNamespace(exp_dir=str(Path(self.temp_dir.name) / "20260416130000")),
        )
        shared_pg = SimpleNamespace(id="shared-pg-id")

        with patch(
            "xtuner.v1.train.rl_trainer.AutoAcceleratorWorkers.build_placement_group",
            side_effect=[shared_pg, shared_pg],
        ):
            with self.assertRaisesRegex(RuntimeError, "distinct placement groups"):
                trainer._build_disaggregated_placement_groups(
                    train_resources=object(),
                    rollout_resources=object(),
                )


if __name__ == "__main__":
    unittest.main()
