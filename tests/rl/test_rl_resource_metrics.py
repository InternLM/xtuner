"""RL 资源与吞吐门禁行为测试。

TestRLStepResourceLogging
    test_log_step_emits_cluster_peak_gpu_memory_host_memory_and_summed_image_tokens
    test_log_step_omits_consumed_img_tokens_for_pure_text_batches
TestCheckRLResourceMetrics
    test_degradation_passes_on_speedup_and_fails_on_drop
    test_memory_metric_catches_sustained_upward_leak_over_baseline
    test_memory_metric_skips_gradient_when_matching_baseline_page_cache_warmup
"""

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from xtuner.v1._writer import get_writer
from xtuner.v1.rl.agent_loop_manager import ProduceBatchResult
from xtuner.v1.rl.distillation import DistillationTrainerAdapter
from xtuner.v1.train.rl_trainer import RLColocateTrainer


AUTOTEST_DIR = str(Path(__file__).resolve().parents[2] / "autotest")
if AUTOTEST_DIR not in sys.path:
    sys.path.insert(0, AUTOTEST_DIR)

from utils.check_metric import check_rl_result  # noqa: E402


def _build_minimal_trainer_for_log_step(log_dir: Path) -> RLColocateTrainer:
    trainer = RLColocateTrainer.__new__(RLColocateTrainer)
    trainer._benchmark_start_time_s = time.perf_counter() - 10.0
    trainer._benchmark_training_samples = 0
    trainer._benchmark_training_tokens = 0
    trainer._train_gpu_count = 8
    trainer._rollout_gpu_count = 8
    trainer._distillation = DistillationTrainerAdapter(None)
    trainer._display_all_workers_log = False
    trainer._global_train_step = 0
    trainer._total_train_steps = 16
    trainer.logger = SimpleNamespace(info=lambda *_args, **_kwargs: None)
    trainer._exp_tracker = get_writer(writer_type="jsonl", log_dir=log_dir)
    return trainer


def _empty_produce_result() -> ProduceBatchResult:
    return ProduceBatchResult(rollout_states=[])


def _write_rl_tracker(path: Path, rows: list[dict]) -> Path:
    with open(path, "w", encoding="utf-8") as f:
        for idx, row in enumerate(rows, start=1):
            payload = {"step": idx, "response/rewards/mean": 0.5, **row}
            f.write(json.dumps(payload) + "\n")
    return path


class TestRLStepResourceLogging:
    """RLTrainer._log_step 真实落盘路径下的全卡峰值显存、主机内存与图像 token 汇总行为。"""

    def test_log_step_emits_cluster_peak_gpu_memory_host_memory_and_summed_image_tokens(self, tmp_path):
        # 多卡多 mini-batch 下，_log_step 应跨全部 worker 取最大显存并累加全局 step_consumed_img_tokens。
        trainer = _build_minimal_trainer_for_log_step(tmp_path)
        train_info = {
            "data_info": {
                "rewards/mean": 0.25,
                "training_samples": 16,
                "training_tokens": 8192,
                "benchmark_end_time_s": time.perf_counter(),
            },
            "workers_log_item": [
                {
                    "train_entropy": 0.1,
                    "sft_train_metrics": {},
                    "train_metrics": [
                        {
                            "max_memory": 38.2,
                            "reserved_memory": 51.0,
                            "cuda_used": 60.1,
                            "step_consumed_img_tokens": 512.0,
                        },
                        {
                            "max_memory": 39.5,
                            "reserved_memory": 52.0,
                            "cuda_used": 61.0,
                            "step_consumed_img_tokens": 256.0,
                        },
                    ],
                },
                {
                    "train_entropy": 0.1,
                    "sft_train_metrics": {},
                    "train_metrics": [
                        {
                            "max_memory": 44.8,
                            "reserved_memory": 55.5,
                            "cuda_used": 65.2,
                            "step_consumed_img_tokens": 1024.0,
                        },
                    ],
                },
            ],
        }
        trainer._log_step(1, {"step": 20.0, "training": 12.0}, _empty_produce_result(), train_info, {})  # type: ignore[arg-type]
        trainer._exp_tracker.close()

        lines = [json.loads(line) for line in (tmp_path / "tracker.jsonl").read_text().splitlines() if line.strip()]
        summary = next(row for row in lines if "time/step" in row)
        assert summary["memory/max_gpu_allocated_gb"] == pytest.approx(44.8)
        assert summary["memory/max_gpu_reserved_gb"] == pytest.approx(55.5)
        assert summary["memory/max_gpu_used_gb"] == pytest.approx(65.2)
        assert summary["response/consumed_img_tokens"] == pytest.approx(1792.0)
        assert summary["memory/driver_rss_gb"] > 0.0
        assert summary["memory/cgroup_used_gb"] > 0.0

    def test_log_step_omits_consumed_img_tokens_for_pure_text_batches(self, tmp_path):
        # 纯文本训练未上报 step_consumed_img_tokens 时，summary 行不应凭空生成 response/consumed_img_tokens。
        trainer = _build_minimal_trainer_for_log_step(tmp_path)
        train_info = {
            "data_info": {"rewards/mean": 0.5, "training_samples": 8, "training_tokens": 2048},
            "workers_log_item": [
                {
                    "train_entropy": 0.2,
                    "sft_train_metrics": {},
                    "train_metrics": [{"max_memory": 25.0, "reserved_memory": 30.0}],
                }
            ],
        }
        trainer._log_step(1, {"step": 10.0, "training": 6.0}, _empty_produce_result(), train_info, {})  # type: ignore[arg-type]
        trainer._exp_tracker.close()

        lines = [json.loads(line) for line in (tmp_path / "tracker.jsonl").read_text().splitlines() if line.strip()]
        summary = next(row for row in lines if "time/step" in row)
        assert summary["memory/max_gpu_allocated_gb"] == pytest.approx(25.0)
        assert "response/consumed_img_tokens" not in summary


class TestCheckRLResourceMetrics:
    """check_rl_result 在 TGS 单向退化与 memory/* 持续泄漏检测下的公开门禁行为。"""

    def test_degradation_passes_on_speedup_and_fails_on_drop(self, tmp_path, monkeypatch):
        # degradation 方法应在吞吐提升时放行、吞吐下跌超过阈值时拦截。
        monkeypatch.chdir(tmp_path)
        base = _write_rl_tracker(tmp_path / "base.jsonl", [{"throughput/e2e_effective_tgs": 100.0} for _ in range(4)])
        faster = _write_rl_tracker(
            tmp_path / "faster.jsonl", [{"throughput/e2e_effective_tgs": 145.0} for _ in range(4)]
        )
        slower = _write_rl_tracker(
            tmp_path / "slower.jsonl", [{"throughput/e2e_effective_tgs": 70.0} for _ in range(4)]
        )
        assert_info = {
            "check_metrics": [
                {
                    "metric": "throughput/e2e_effective_tgs",
                    "threshold": 0.25,
                    "method": "degradation",
                    "operator": "<",
                    "aggregate": 80,
                }
            ]
        }
        ok_fast, _ = check_rl_result("case_fast", str(base), str(faster), assert_info)
        ok_slow, msg_slow = check_rl_result("case_slow", str(base), str(slower), assert_info)
        assert ok_fast is True
        assert ok_slow is False
        assert "throughput/e2e_effective_tgs" in msg_slow

    def test_memory_metric_catches_sustained_upward_leak_over_baseline(self, tmp_path, monkeypatch):
        # 即使当前内存仍低于 value 上限，只要相对基线出现新增的持续单调上涨泄漏也应拦截。
        monkeypatch.chdir(tmp_path)
        base = _write_rl_tracker(tmp_path / "base.jsonl", [{"memory/cgroup_used_gb": 700.0} for _ in range(16)])
        leaky = _write_rl_tracker(
            tmp_path / "leaky.jsonl",
            [{"memory/cgroup_used_gb": 700.0 + 1.5 * step} for step in range(16)],
        )
        assert_info = {
            "check_metrics": [
                {
                    "metric": "memory/cgroup_used_gb",
                    "threshold": 1050.0,
                    "method": "value",
                    "operator": "<",
                }
            ]
        }
        ok, msg = check_rl_result("case_leak", str(base), str(leaky), assert_info)
        assert ok is False
        assert "sustained upward gradient" in msg

    def test_memory_metric_skips_gradient_when_matching_baseline_page_cache_warmup(self, tmp_path, monkeypatch):
        # 与基线幅度一致的正常文件页缓存预热曲线不应误触发内存泄漏告警。
        monkeypatch.chdir(tmp_path)
        warmup_curve = [{"memory/cgroup_used_gb": 960.0 + 0.45 * step} for step in range(16)]
        base = _write_rl_tracker(tmp_path / "base_warmup.jsonl", warmup_curve)
        cur = _write_rl_tracker(tmp_path / "cur_warmup.jsonl", warmup_curve)
        assert_info = {
            "check_metrics": [
                {
                    "metric": "memory/cgroup_used_gb",
                    "threshold": 1050.0,
                    "method": "value",
                    "operator": "<",
                }
            ]
        }
        ok, _ = check_rl_result("case_warmup", str(base), str(cur), assert_info)
        assert ok is True
