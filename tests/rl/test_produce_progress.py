"""ProduceProgress / DisaggProduceProgress 的深模块契约测试。

Good Tests:
- 通过公开构造和方法验证共卡本地窗口、非共卡累计 target / consumed / metrics 的领域行为。
- 测试描述 progress 对 producer/consumer 可见的行为结果，而不是 manager 或 strategy 如何调用它。
- 这些测试应在字段内部实现调整后仍保持稳定，只要公开方法语义不变。

Bad Tests:
- 不测试 AgentLoopManager 的私有 `_produce_progress` 字段推进。
- 不通过 mock manager/strategy 调用顺序来间接证明 progress 行为。

本文件主要覆盖的 public 行为:
- DisaggProduceProgress 按 future step 维护绝对累计 target。
- ProduceProgress 表达单次共卡 produce_batch，不污染 disagg progress。
- consumer 按实际取出的 Rollout Group 推进 consumed 和 next consumer step。
- state_dict/load_state_dict 原地恢复状态，metrics 被读取一次后清零。
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from xtuner.v1.data_proto.rl_data import Status
from xtuner.v1.rl.agent_loop_manager import DisaggProduceProgress, ProduceProgress
from xtuner.v1.rl.agent_loop_manager.produce_utils import ProduceBatchResult, _TaskRunner, aggregate_task_results


class TestProduceProgress(unittest.TestCase):
    def test_global_progress_accumulates_absolute_targets_by_future_step(self):
        # 验证非共卡 progress 按 future step 累计绝对 target，而不是只记录当前 batch 缺口。
        progress = DisaggProduceProgress.build(["task_a", "task_b"])

        def allocate(batch_size: int, step: int) -> dict[str, int]:
            self.assertEqual(batch_size, 4)
            return {"task_a": step, "task_b": batch_size - step}

        current_sizes = progress.ensure_target_upto(
            batch_size=4,
            future_step=2,
            allocate_batch_sizes=allocate,
        )

        self.assertEqual(current_sizes, {"task_a": 2, "task_b": 2})
        self.assertIsInstance(progress, DisaggProduceProgress)
        self.assertEqual(progress.target_samples, {"task_a": 3, "task_b": 5})
        self.assertEqual(progress.target_upto_future_step, 2)

    def test_consumption_records_actual_taken_groups_and_next_consumer_step(self):
        # 验证 consumer 只按实际取出的 rollout group 数更新 consumed，并推进下一消费 step。
        progress = DisaggProduceProgress.build(["task_a", "task_b"])

        progress.begin_consume(2)
        progress.mark_consumed({"task_a": 1, "task_b": 2})
        progress.finish_consume(2)

        self.assertEqual(progress.next_consumer_step, 3)
        self.assertEqual(progress.consumed_samples, {"task_a": 1, "task_b": 2})

    def test_producer_future_step_advances_independently_from_consumer_step(self):
        # 验证 producer future step 是独立的生产进度，不会被 consumer step 更新隐式推进。
        progress = DisaggProduceProgress.build(["task_a"])

        progress.begin_consume(5)
        progress.finish_consume(5)
        self.assertEqual(progress.producer_future_step, 1)

        progress.advance_future_step()
        self.assertEqual(progress.producer_future_step, 2)

    def test_local_progress_keeps_global_window_untouched(self):
        # 验证共卡 local progress 只表达本次 produce_batch，不污染非共卡 global progress。
        disagg_progress = DisaggProduceProgress.build(["task_a", "task_b"])
        disagg_progress.ensure_target_upto(
            batch_size=4,
            future_step=2,
            allocate_batch_sizes=lambda batch_size, step: {"task_a": step, "task_b": batch_size - step},
        )

        local_progress = ProduceProgress.build(
            task_names=["task_a", "task_b"],
            target_samples={"task_a": 1, "task_b": 3},
        )

        self.assertEqual(local_progress.target_samples, {"task_a": 1, "task_b": 3})
        self.assertEqual(disagg_progress.target_samples, {"task_a": 3, "task_b": 5})
        self.assertFalse(hasattr(local_progress, "producer_future_step"))
        self.assertEqual(local_progress.next_consumer_step, 1)
        self.assertFalse(hasattr(local_progress, "consumed_samples"))
        self.assertFalse(hasattr(local_progress, "target_upto_future_step"))
        self.assertFalse(hasattr(local_progress, "state_dict"))

    def test_load_state_dict_updates_existing_dicts_in_place(self):
        # 验证 resume/load 原地更新 dict，避免 strategy 或 context 持有的旧引用失效。
        progress = DisaggProduceProgress.build(["task_a", "task_b"])
        consumed_ref = progress.consumed_samples
        target_ref = progress.target_samples
        raw_sum_ref = progress.raw_rewards_sum
        produced_samples_ref = progress.produced_samples

        progress.load_state_dict(
            {
                "next_consumer_step": 8,
                "producer_future_step": 9,
                "consumed_samples": {"task_a": 4, "task_b": 5},
                "target_samples": {"task_a": 6, "task_b": 7},
                "target_upto_future_step": 10,
                "raw_rewards_sum": {"task_a": 1.25, "task_b": 0.75},
                "raw_rewards_count": {"task_a": 2, "task_b": 1},
                "produced_samples": {"task_a": 3, "task_b": 4},
                "produced_tokens": {"task_a": 30, "task_b": 40},
                "failed_samples": {"task_a": 1, "task_b": 0},
                "filtered_samples": {"task_a": 0, "task_b": 2},
                "produce_time_s": 2.5,
            }
        )

        self.assertIs(progress.consumed_samples, consumed_ref)
        self.assertIs(progress.target_samples, target_ref)
        self.assertIs(progress.raw_rewards_sum, raw_sum_ref)
        self.assertIs(progress.produced_samples, produced_samples_ref)
        self.assertEqual(progress.state_dict()["target_samples"], {"task_a": 6, "task_b": 7})
        self.assertEqual(progress.raw_rewards_sum, {"task_a": 1.25, "task_b": 0.75})
        self.assertEqual(progress.produced_samples, {"task_a": 3, "task_b": 4})
        self.assertEqual(progress.produce_time_s, 2.5)

    def test_metrics_are_consumed_once_and_reset(self):
        # 验证 producer 侧统计被 trainer 读取一次后清零，避免后续 step 重复上报。
        progress = DisaggProduceProgress.build(["task_a"])
        progress.add_raw_rewards("task_a", 1.25, 2)
        progress.add_produced("task_a", samples=3, tokens=30)
        progress.add_produce_time(0.5)
        progress.add_produced("task_a", samples=1, tokens=0)
        progress.add_discarded("task_a", Status.FAILED)
        progress.add_produced("task_a", samples=1, tokens=0)
        progress.add_discarded("task_a", Status.FILTERED)

        self.assertEqual(progress.consume_raw_rewards("task_a"), (1.25, 2))
        self.assertEqual(progress.consume_produced("task_a"), (5, 30))
        self.assertEqual(progress.consume_produce_time(), 0.5)
        self.assertEqual(progress.consume_discarded("task_a"), (1, 1))
        self.assertEqual(progress.consume_raw_rewards("task_a"), (0.0, 0))
        self.assertEqual(progress.consume_produced("task_a"), (0, 0))
        self.assertEqual(progress.consume_produce_time(), 0.0)
        self.assertEqual(progress.consume_discarded("task_a"), (0, 0))

    def test_failed_code_counts_accumulate_survive_state_roundtrip_and_reset(self):
        # 验证 FAILED 丢弃按 agent_failure.code 细分：窗口内累计、读取一次后清零，
        # 且 disagg 存档往返保留计数，旧存档缺字段时按空计数恢复。
        progress = DisaggProduceProgress.build(["task_a"])
        progress.add_failed_codes("task_a", {"GDP_JUDGE_FAILED": 2})
        progress.add_failed_codes("task_a", {"GDP_JUDGE_FAILED": 1, "MODEL_REQUEST_FAILED": 3})

        restored = DisaggProduceProgress.build(["task_a"])
        restored.load_state_dict(progress.state_dict())
        self.assertEqual(restored.failed_code_samples, {"task_a": {"GDP_JUDGE_FAILED": 3, "MODEL_REQUEST_FAILED": 3}})
        legacy = DisaggProduceProgress.build(["task_a"])
        legacy.load_state_dict({key: value for key, value in progress.state_dict().items() if key != "failed_code_samples"})
        self.assertEqual(legacy.failed_code_samples, {"task_a": {}})

        self.assertEqual(
            progress.consume_failed_codes("task_a"), {"GDP_JUDGE_FAILED": 3, "MODEL_REQUEST_FAILED": 3}
        )
        self.assertEqual(progress.consume_failed_codes("task_a"), {})

    def test_aggregate_task_results_merges_failed_code_counts_across_tasks(self):
        # 验证多 task 聚合时 failed_code_samples 按失败 code 合并累加，
        # trainer 侧 async/failed_samples/{code} 指标不会因缺聚合而漏计。
        def runner(task_name):
            return _TaskRunner(
                task_name=task_name,
                agent_loop=MagicMock(),
                sampler=MagicMock(),
                produce_strategy=SimpleNamespace(),
            )

        aggregated = aggregate_task_results(
            [runner("task_a"), runner("task_b")],
            {
                "task_a": ProduceBatchResult(rollout_states=[], failed_code_samples={"GDP_JUDGE_FAILED": 2}),
                "task_b": ProduceBatchResult(
                    rollout_states=[], failed_code_samples={"GDP_JUDGE_FAILED": 1, "MODEL_REQUEST_FAILED": 3}
                ),
            },
        )

        self.assertEqual(
            aggregated.failed_code_samples, {"GDP_JUDGE_FAILED": 3, "MODEL_REQUEST_FAILED": 3}
        )
