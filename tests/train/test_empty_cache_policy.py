"""Trainer 步末 `empty_cache` 策略与 `Trainer` 接线行为测试。

- TestEmptyCacheConfigValidation
  - test_default_config_values_and_public_exports: EmptyCacheConfig 默认全关、TrainerConfig 默认 None 与公共导出契约
  - test_invalid_values_and_extra_fields_rejected: 非正/非有限阈值、非正 interval 与多余字段均被 Pydantic 拒绝
  - test_json_roundtrip_standalone_and_trainer_config: 配置自身与 TrainerConfig 内 JSON 往返及旧配置缺字段兼容
- TestEmptyCacheControllerSingleProcess
  - test_all_off_is_pure_noop_without_collectives: 全关配置在任意步均零显存查询、零集合通信、零清理
  - test_cpu_and_non_accelerator_device_are_graceful_noop: CPU 设备或不具备分配器接口模块优雅空操作且不挂起
  - test_default_build_resolves_hardware_helpers: build() 缺省参数从真实 get_device/get_torch_device_module 解析
  - test_first_step_triggers_for_fresh_and_resumed_runs: first_step 在新跑第 1 步与续跑后第 1 步各触发一次
  - test_interval_triggers_by_global_completed_step: interval 严格按 1-based 全局完成步号取模触发
  - test_high_watermark_exact_boundaries: reserved 达到阈值（>=）与 free 低于阈值（<）的精确触发边界
  - test_missing_mem_get_info_never_false_triggers_min_free: 缺少 mem_get_info 时忽略 min_free 且保留 max_reserved 判定
  - test_multiple_reasons_joined_in_canonical_order: 多触发原因按固定顺序以 + 拼接
  - test_rank0_log_reports_reason_and_pre_post_gib: rank 0 结构化日志包含原因、全局清理前与本地清理后显存
- TestEmptyCacheControllerGloo
  - test_max_reserved_breach_on_one_rank_triggers_all_ranks: 单卡 reserved 越限经 CPU Gloo 锁步触发全 rank 清理
  - test_min_free_breach_on_one_rank_triggers_all_ranks: 单卡 free 越限经 CPU Gloo 锁步触发全 rank 清理
  - test_steady_state_watermark_below_threshold_is_noop: 高水位策略稳态未越限时各 rank 零清理零日志
  - test_first_step_and_watermark_across_steps_on_gloo: 多步运行下 first_step 与水位越限在 2-rank Gloo 上按序锁步触发
  - test_gloo_missing_mem_get_info_sentinel_ignored: 部分或全部 rank 缺少 mem_get_info 时哨兵不误触发 min_free
- TestTrainerEmptyCacheIntegration
  - test_direct_init_and_from_config_build_policy: Trainer.__init__ 与 Trainer.from_config 均接受并按策略触发清理
  - test_fit_calls_policy_after_optimizer_step_with_1based_step: fit() 在 step_optimizer 后以 1-based 全局步号调用策略
  - test_fit_with_default_none_or_all_off_config_is_noop: 默认 None 或全关配置下真实 fit() 完整训练且零额外清理
"""

from __future__ import annotations

import json
import os
import socket
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from pydantic import ValidationError

from xtuner.v1.config import AdamWConfig, LRConfig
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.loss import CELossConfig
from xtuner.v1.model.core import ModelForwardExtraLogInfo
from xtuner.v1.model.core.types import XTunerBaseModelConfig
from xtuner.v1.model.qwen3 import Qwen3Dense4BConfig
from xtuner.v1.train import EmptyCacheConfig as ExportedEmptyCacheConfig
from xtuner.v1.train.empty_cache import EmptyCacheConfig
from xtuner.v1.train.trainer import Trainer, TrainerConfig


_GIB = 1024**3


class _FakeDeviceModule:
    """外部硬件分配器模块（torch.cuda 等价物）的本地替身，只暴露显存查询与 empty_cache 接口。"""

    def __init__(
        self,
        reserved_bytes: int = 0,
        free_bytes: int | None = 80 * _GIB,
        release_to_bytes: int | None = None,
        on_empty_cache: Any = None,
    ) -> None:
        self.reserved_bytes = reserved_bytes
        self.free_bytes = free_bytes
        self.release_to_bytes = release_to_bytes
        self.empty_cache_calls = 0
        self.memory_reserved_queries = 0
        self.mem_get_info_queries = 0
        self._on_empty_cache = on_empty_cache
        if free_bytes is not None:
            # 仅在有 free 数据时挂载实例级 mem_get_info，精确模拟无该硬件接口的设备模块。
            self.mem_get_info = self._mem_get_info

    def memory_reserved(self) -> int:
        self.memory_reserved_queries += 1
        return self.reserved_bytes

    def _mem_get_info(self) -> tuple[int, int]:
        self.mem_get_info_queries += 1
        assert self.free_bytes is not None
        return self.free_bytes, 180 * _GIB

    def empty_cache(self) -> None:
        self.empty_cache_calls += 1
        if self.release_to_bytes is not None:
            self.reserved_bytes = self.release_to_bytes
        if self._on_empty_cache is not None:
            self._on_empty_cache()


class _RecordingLogger:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def info(self, message: str) -> None:
        self.messages.append(message)


class _PlainModelConfig(XTunerBaseModelConfig):
    # TrainerConfig.model_cfg 声明为抽象基类；收窄 lm_loss_cfg 为具体 CELossConfig 以支持 JSON 反序列化。
    lm_loss_cfg: CELossConfig = CELossConfig()


class _RoundTripTrainerConfig(TrainerConfig):
    # TrainerConfig 的 model_cfg/optim_cfg 字段声明为抽象基类且基类 extra="forbid"，
    # 测试子类仅将字段类型收窄为具体配置类，验证 TrainerConfig 自身的 JSON 序列化/反序列化契约。
    model_cfg: _PlainModelConfig
    optim_cfg: AdamWConfig
    dataloader_cfg: DataloaderConfig


def _make_roundtrip_trainer_config(empty_cache_cfg: EmptyCacheConfig | None = None) -> _RoundTripTrainerConfig:
    return _RoundTripTrainerConfig(
        model_cfg=_PlainModelConfig(),
        optim_cfg=AdamWConfig(lr=1e-4),
        lr_cfg=LRConfig(lr_type="constant", warmup_ratio=0.0, lr_min=1e-5),
        dataloader_cfg=DataloaderConfig(pack_max_length=128),
        global_batch_size=1,
        total_step=4,
        empty_cache_cfg=empty_cache_cfg,
    )


class TestEmptyCacheConfigValidation:
    """`EmptyCacheConfig` 字段校验、`extra="forbid"` 与 JSON 序列化契约。"""

    def test_default_config_values_and_public_exports(self) -> None:
        # 验证 EmptyCacheConfig 默认全关、TrainerConfig.empty_cache_cfg 默认 None 且包顶层导出同一类
        cfg = EmptyCacheConfig()
        assert cfg.first_step is False
        assert cfg.interval is None
        assert cfg.max_reserved_gib is None
        assert cfg.min_free_gib is None
        assert ExportedEmptyCacheConfig is EmptyCacheConfig

        trainer_cfg = _make_roundtrip_trainer_config()
        assert trainer_cfg.empty_cache_cfg is None

    def test_invalid_values_and_extra_fields_rejected(self) -> None:
        # 验证 interval<=0、水位线 <=0/nan/inf 以及未声明字段均抛出 ValidationError，边界合法值正常通过
        for bad_interval in (0, -1, -10):
            with pytest.raises(ValidationError):
                EmptyCacheConfig(interval=bad_interval)

        for field in ("max_reserved_gib", "min_free_gib"):
            for bad_value in (0, 0.0, -1.0, -0.25, float("nan"), float("inf"), float("-inf")):
                with pytest.raises(ValidationError):
                    EmptyCacheConfig(**{field: bad_value})

        with pytest.raises(ValidationError):
            EmptyCacheConfig(unknown_policy=True)

        ok_cfg = EmptyCacheConfig(interval=1, max_reserved_gib=0.5, min_free_gib=0.25)
        assert ok_cfg.interval == 1

    def test_json_roundtrip_standalone_and_trainer_config(self) -> None:
        # 验证 EmptyCacheConfig 单独及嵌入 TrainerConfig 的 JSON 往返一致，且旧版不含 empty_cache_cfg 的 JSON 可加载
        variants = [
            EmptyCacheConfig(),
            EmptyCacheConfig(first_step=True),
            EmptyCacheConfig(interval=1),
            EmptyCacheConfig(max_reserved_gib=125.0, min_free_gib=4.0, first_step=True),
        ]
        for cfg in variants:
            assert EmptyCacheConfig.model_validate_json(cfg.model_dump_json()) == cfg
            trainer_cfg = _make_roundtrip_trainer_config(cfg)
            payload = trainer_cfg.model_dump_json(serialize_as_any=True)
            restored = _RoundTripTrainerConfig.model_validate_json(payload)
            assert restored.empty_cache_cfg == cfg

        # 模拟历史 checkpoint 保存的 trainer_config.json 中没有 empty_cache_cfg 字段
        legacy_data = json.loads(_make_roundtrip_trainer_config().model_dump_json(serialize_as_any=True))
        legacy_data.pop("empty_cache_cfg")
        legacy_restored = _RoundTripTrainerConfig.model_validate_json(json.dumps(legacy_data))
        assert legacy_restored.empty_cache_cfg is None

        none_cfg = _RoundTripTrainerConfig.model_validate_json(
            _make_roundtrip_trainer_config(None).model_dump_json(serialize_as_any=True)
        )
        assert none_cfg.empty_cache_cfg is None


class TestEmptyCacheControllerSingleProcess:
    """单进程下 `EmptyCacheController` 的触发语义、硬件边界退化与日志契约（不依赖 GPU）。"""

    def test_all_off_is_pure_noop_without_collectives(self) -> None:
        # 验证 EmptyCacheConfig() 全关时连续多步零 empty_cache、零 memory_reserved 查询、零集合通信
        dev = _FakeDeviceModule(reserved_bytes=150 * _GIB, free_bytes=1 * _GIB)
        ctrl = EmptyCacheConfig().build(device="cuda", device_module=dev, logger=_RecordingLogger())

        with patch("torch.distributed.all_reduce", side_effect=AssertionError("unexpected all_reduce")) as mock_ar:
            for step in range(1, 7):
                result = ctrl.maybe_empty_cache(step=step)
                assert result.triggered is False
                assert result.reason is None
            mock_ar.assert_not_called()

        assert dev.empty_cache_calls == 0
        assert dev.memory_reserved_queries == 0
        assert dev.mem_get_info_queries == 0

    def test_cpu_and_non_accelerator_device_are_graceful_noop(self) -> None:
        # 验证 device="cpu"（含真实 torch.cpu）或缺失 empty_cache/memory_reserved 接口时全触发条件也安全空操作
        aggressive_cfg = EmptyCacheConfig(first_step=True, interval=1, max_reserved_gib=0.01, min_free_gib=10000.0)
        dev = _FakeDeviceModule(reserved_bytes=150 * _GIB, free_bytes=1 * _GIB)

        with patch("torch.distributed.all_reduce", side_effect=AssertionError("unexpected all_reduce")) as mock_ar:
            cpu_fake_ctrl = aggressive_cfg.build(device="cpu", device_module=dev)
            for step in (1, 2, 3):
                assert cpu_fake_ctrl.maybe_empty_cache(step=step).triggered is False

            # 真实 torch.cpu 模块没有 memory_reserved/empty_cache 语义保证，同样不得报错或清理
            cpu_real_ctrl = aggressive_cfg.build(device="cpu")
            assert cpu_real_ctrl.maybe_empty_cache(step=1).triggered is False

            for bad_module in (object(), type("OnlyReserved", (), {"memory_reserved": lambda self: 1})()):
                partial_ctrl = aggressive_cfg.build(device="cuda", device_module=bad_module)
                assert partial_ctrl.maybe_empty_cache(step=1).triggered is False

            mock_ar.assert_not_called()
        assert dev.empty_cache_calls == 0

    def test_default_build_resolves_hardware_helpers(self) -> None:
        # 验证 build() 不传 device/device_module 时分别调用 get_device 与 get_torch_device_module 解析硬件边界
        dev = _FakeDeviceModule(reserved_bytes=10 * _GIB)
        with (
            patch("xtuner.v1.train.empty_cache.get_device", return_value="cuda") as mock_get_dev,
            patch("xtuner.v1.train.empty_cache.get_torch_device_module", return_value=dev) as mock_get_mod,
        ):
            ctrl = EmptyCacheConfig(first_step=True).build()
            result = ctrl.maybe_empty_cache(step=1)
            assert result.triggered is True
            assert result.reason == "first_step"
            mock_get_dev.assert_called_once()
            mock_get_mod.assert_called_once()
        assert dev.empty_cache_calls == 1

    def test_first_step_triggers_for_fresh_and_resumed_runs(self) -> None:
        # 验证 first_step 在新跑 step=1 和续训后 step=51 均触发一次，后续 step=2 / step=52 不再触发
        # 示例:
        #   新跑: maybe_empty_cache(1) -> True("first_step")，maybe_empty_cache(2) -> False
        #   续跑（新控制器）: maybe_empty_cache(51) -> True("first_step")，maybe_empty_cache(52) -> False
        fresh_dev = _FakeDeviceModule()
        fresh_ctrl = EmptyCacheConfig(first_step=True).build(device="cuda", device_module=fresh_dev)
        r1 = fresh_ctrl.maybe_empty_cache(step=1)
        r2 = fresh_ctrl.maybe_empty_cache(step=2)
        assert (r1.triggered, r1.reason) == (True, "first_step")
        assert r2.triggered is False
        assert fresh_dev.empty_cache_calls == 1

        resumed_dev = _FakeDeviceModule()
        resumed_ctrl = EmptyCacheConfig(first_step=True).build(device="cuda", device_module=resumed_dev)
        r51 = resumed_ctrl.maybe_empty_cache(step=51)
        r52 = resumed_ctrl.maybe_empty_cache(step=52)
        assert (r51.triggered, r51.reason) == (True, "first_step")
        assert r52.triggered is False
        assert resumed_dev.empty_cache_calls == 1

    def test_interval_triggers_by_global_completed_step(self) -> None:
        # 验证 interval=3 严格在全局完成步号 3、6 触发而不在 1、2、4、5、7 触发，interval=1 每步触发
        dev = _FakeDeviceModule()
        ctrl = EmptyCacheConfig(interval=3).build(device="cuda", device_module=dev)
        triggered_steps: list[int] = []
        for step in range(1, 8):
            result = ctrl.maybe_empty_cache(step=step)
            if result.triggered:
                triggered_steps.append(step)
                assert result.reason == "interval"
        assert triggered_steps == [3, 6]
        assert dev.empty_cache_calls == 2

        each_step_dev = _FakeDeviceModule()
        each_step_ctrl = EmptyCacheConfig(interval=1).build(device="cuda", device_module=each_step_dev)
        for step in (1, 2, 3, 4):
            assert each_step_ctrl.maybe_empty_cache(step=step).triggered is True
        assert each_step_dev.empty_cache_calls == 4

    def test_high_watermark_exact_boundaries(self) -> None:
        # 验证 reserved >= max_reserved_gib（含相等）触发，free < min_free_gib（严格小于，相等不触发）触发
        # 示例（阈值 max_reserved=100GiB, min_free=4GiB）:
        #   reserved=99.5GiB, free=4.0GiB -> 均不越限 -> 不清理
        #   reserved=100.0GiB             -> >= 命中       -> 清理
        #   free=4GiB-1B                  -> < 命中        -> 清理
        reserved_at = 100 * _GIB
        free_threshold = 4 * _GIB
        dev = _FakeDeviceModule(reserved_bytes=int(99.5 * _GIB), free_bytes=free_threshold)
        ctrl = EmptyCacheConfig(max_reserved_gib=100.0, min_free_gib=4.0).build(device="cuda", device_module=dev)

        below = ctrl.maybe_empty_cache(step=2)
        assert below.triggered is False
        assert below.global_max_reserved_gib == pytest.approx(99.5)
        assert below.global_min_free_gib == pytest.approx(4.0)
        assert dev.empty_cache_calls == 0

        dev.reserved_bytes = reserved_at
        hit_reserved = ctrl.maybe_empty_cache(step=3)
        assert (hit_reserved.triggered, hit_reserved.reason) == (True, "high_watermark")
        assert dev.empty_cache_calls == 1

        dev.reserved_bytes = 50 * _GIB
        dev.free_bytes = free_threshold
        free_equal = ctrl.maybe_empty_cache(step=4)
        assert free_equal.triggered is False
        assert dev.empty_cache_calls == 1

        dev.free_bytes = free_threshold - 1
        free_below = ctrl.maybe_empty_cache(step=5)
        assert (free_below.triggered, free_below.reason) == (True, "high_watermark")
        assert dev.empty_cache_calls == 2

        # 稳态仅配置水位线且未越限时同样零 empty_cache
        steady_dev = _FakeDeviceModule(reserved_bytes=80 * _GIB, free_bytes=10 * _GIB)
        steady_ctrl = EmptyCacheConfig(max_reserved_gib=100.0).build(device="cuda", device_module=steady_dev)
        assert steady_ctrl.maybe_empty_cache(step=2).triggered is False
        assert steady_dev.empty_cache_calls == 0

    def test_missing_mem_get_info_never_false_triggers_min_free(self) -> None:
        # 验证无 mem_get_info 时 min_free 不被误触发，max_reserved 仍正常评估，first_step 原因为纯 first_step
        dev = _FakeDeviceModule(reserved_bytes=20 * _GIB, free_bytes=None)
        assert not hasattr(dev, "mem_get_info")
        ctrl = EmptyCacheConfig(min_free_gib=1000.0, max_reserved_gib=50.0).build(device="cuda", device_module=dev)

        r1 = ctrl.maybe_empty_cache(step=1)
        assert r1.triggered is False
        assert r1.global_min_free_gib is None
        assert r1.global_max_reserved_gib == pytest.approx(20.0)

        dev.reserved_bytes = 60 * _GIB
        r2 = ctrl.maybe_empty_cache(step=2)
        assert (r2.triggered, r2.reason) == (True, "high_watermark")

        first_only_dev = _FakeDeviceModule(reserved_bytes=20 * _GIB, free_bytes=None)
        first_ctrl = EmptyCacheConfig(first_step=True, min_free_gib=1000.0).build(
            device="cuda", device_module=first_only_dev
        )
        rf = first_ctrl.maybe_empty_cache(step=51)
        assert (rf.triggered, rf.reason) == (True, "first_step")
        assert rf.global_min_free_gib is None

    def test_multiple_reasons_joined_in_canonical_order(self) -> None:
        # 验证多原因同时成立时按 first_step、interval、high_watermark 固定顺序以 + 拼接
        dev = _FakeDeviceModule(reserved_bytes=120 * _GIB, free_bytes=30 * _GIB)
        ctrl = EmptyCacheConfig(first_step=True, interval=1, max_reserved_gib=100.0, min_free_gib=4.0).build(
            device="cuda", device_module=dev
        )
        r1 = ctrl.maybe_empty_cache(step=1)
        r2 = ctrl.maybe_empty_cache(step=2)
        assert r1.reason == "first_step+interval+high_watermark"
        assert r2.reason == "interval+high_watermark"

        pair_dev = _FakeDeviceModule(reserved_bytes=20 * _GIB, free_bytes=30 * _GIB)
        pair_ctrl = EmptyCacheConfig(first_step=True, interval=1).build(device="cuda", device_module=pair_dev)
        assert pair_ctrl.maybe_empty_cache(step=1).reason == "first_step+interval"
        assert pair_ctrl.maybe_empty_cache(step=2).reason == "interval"

    def test_rank0_log_reports_reason_and_pre_post_gib(self) -> None:
        # 验证 rank 0 日志含 step/reason/全局清理前 max_reserved 与 min_free/本地清理后 reserved，未触发不输出
        dev = _FakeDeviceModule(
            reserved_bytes=int(120.5 * _GIB),
            free_bytes=int(3.25 * _GIB),
            release_to_bytes=int(50.25 * _GIB),
        )
        logger = _RecordingLogger()
        ctrl = EmptyCacheConfig(min_free_gib=4.0).build(device="cuda", device_module=dev, logger=logger)

        result = ctrl.maybe_empty_cache(step=7)
        assert result.triggered is True
        assert len(logger.messages) == 1
        msg = logger.messages[0]
        for expected in (
            "step=7",
            "reason=high_watermark",
            "pre_max_reserved_gib=120.50",
            "pre_min_free_gib=3.25",
            "post_reserved_gib=50.25",
        ):
            assert expected in msg

        # 未触发步骤（free 回升到阈值以上）不输出新日志；无 min_free 数据时日志省略 min_free 字段
        dev.free_bytes = 30 * _GIB
        below = ctrl.maybe_empty_cache(step=8)
        assert below.triggered is False
        assert len(logger.messages) == 1

        no_free_dev = _FakeDeviceModule(reserved_bytes=60 * _GIB, free_bytes=None, release_to_bytes=30 * _GIB)
        no_free_logger = _RecordingLogger()
        no_free_ctrl = EmptyCacheConfig(first_step=True).build(
            device="cuda", device_module=no_free_dev, logger=no_free_logger
        )
        no_free_ctrl.maybe_empty_cache(step=1)
        assert len(no_free_logger.messages) == 1
        assert "pre_max_reserved_gib=60.00" in no_free_logger.messages[0]
        assert "post_reserved_gib=30.00" in no_free_logger.messages[0]
        assert "min_free" not in no_free_logger.messages[0]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gloo_policy_worker(
    rank: int,
    world_size: int,
    port: int,
    phases: list[dict[str, Any]],
    result_queue: Any,
) -> None:
    """每个 rank 在真实 CPU Gloo 进程组上依次执行若干独立策略阶段，并上报公开结果与外部模块副作用。"""
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size, timeout=timedelta(seconds=60))
    try:
        phase_outputs: list[dict[str, Any]] = []
        rank_key = str(rank)
        for phase in phases:
            free_spec = phase.get("free_gib_by_rank", {}).get(rank_key)
            dev = _FakeDeviceModule(
                release_to_bytes=int(phase.get("release_after_gib", 50.0) * _GIB),
                free_bytes=None if free_spec is None else 0,
            )
            logger = _RecordingLogger()
            cfg = EmptyCacheConfig(**phase["cfg_kwargs"])
            # 刻意传 device="cuda"：验证跨卡汇总全程走 CPU Gloo，不调用任何 torch.cuda 显存接口或 NCCL 组。
            ctrl = cfg.build(device="cuda", device_module=dev, logger=logger)

            records: list[dict[str, Any]] = []
            with (
                patch("torch.cuda.empty_cache", side_effect=AssertionError("unexpected torch.cuda.empty_cache")),
                patch(
                    "torch.cuda.memory_reserved", side_effect=AssertionError("unexpected torch.cuda.memory_reserved")
                ),
                patch("torch.cuda.mem_get_info", side_effect=AssertionError("unexpected torch.cuda.mem_get_info")),
                patch("torch.distributed.all_reduce", wraps=dist.all_reduce) as spy_all_reduce,
            ):
                for idx, step in enumerate(phase["steps"]):
                    dev.reserved_bytes = int(phase["reserved_gib_by_rank"][rank_key][idx] * _GIB)
                    dev.free_bytes = None if free_spec is None else int(free_spec[idx] * _GIB)
                    result = ctrl.maybe_empty_cache(step=step)
                    records.append(
                        {
                            "step": step,
                            "triggered": result.triggered,
                            "reason": result.reason,
                            "max_reserved_gib": result.global_max_reserved_gib,
                            "min_free_gib": result.global_min_free_gib,
                            "local_after_gib": result.local_reserved_after_gib,
                            "empty_cache_calls": dev.empty_cache_calls,
                        }
                    )
                ar_calls = [
                    (
                        c.args[0].device.type,
                        str(c.args[0].dtype),
                        c.args[0].numel(),
                        str(dist.get_backend(c.kwargs["group"])),
                        c.kwargs["op"] is dist.ReduceOp.MAX,
                    )
                    for c in spy_all_reduce.call_args_list
                ]
            phase_outputs.append(
                {
                    "records": records,
                    "empty_cache_calls": dev.empty_cache_calls,
                    "logs": list(logger.messages),
                    "ar_calls": ar_calls,
                    "backend": str(dist.get_backend()),
                }
            )
        result_queue.put({"rank": rank, "phases": phase_outputs})
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestEmptyCacheControllerGloo:
    """2-rank 真实 CPU Gloo 下的跨卡锁步触发、稳态空操作与零 GPU/NCCL 触碰契约。"""

    def _run_gloo(self, phases: list[dict[str, Any]]) -> dict[int, list[dict[str, Any]]]:
        world_size = 2
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        port = _free_port()
        mp.spawn(_gloo_policy_worker, args=(world_size, port, phases, queue), nprocs=world_size, join=True)

        collected: dict[int, list[dict[str, Any]]] = {}
        for _ in range(world_size):
            item = queue.get(timeout=15)
            collected[item["rank"]] = item["phases"]
        return collected

    def test_max_reserved_breach_on_one_rank_triggers_all_ranks(self) -> None:
        # 验证 rank 0 低于阈值、rank 1 超 max_reserved_gib 时两卡同步清理且看到相同全局 max_reserved/min_free
        # 示例（阈值 max_reserved=125GiB）:
        #   step1 r0=110GiB, r1=128GiB -> 两卡均 high_watermark，全局 max=128GiB, min_free=10GiB
        #   step2 r0=105GiB, r1=118GiB -> 两卡均不触发，累计 empty_cache 次数保持 1
        phases = [
            {
                "cfg_kwargs": {"max_reserved_gib": 125.0},
                "steps": [1, 2],
                "reserved_gib_by_rank": {"0": [110.0, 105.0], "1": [128.0, 118.0]},
                "free_gib_by_rank": {"0": [20.0, 25.0], "1": [10.0, 15.0]},
            }
        ]
        out = self._run_gloo(phases)
        for rank in (0, 1):
            p = out[rank][0]
            assert p["empty_cache_calls"] == 1
            assert "gloo" in p["backend"]
            # 两步均配置了高水位 -> 每步各 1 次 2 元素 CPU int64 MAX all_reduce，且 group 为 Gloo 后端
            assert len(p["ar_calls"]) == 2
            for dev_type, dtype_str, numel, group_backend, is_max in p["ar_calls"]:
                assert (dev_type, dtype_str, numel) == ("cpu", "torch.int64", 2)
                assert "gloo" in group_backend and is_max
            step1, step2 = p["records"]
            assert (step1["triggered"], step1["reason"]) == (True, "high_watermark")
            assert step1["max_reserved_gib"] == pytest.approx(128.0)
            assert step1["min_free_gib"] == pytest.approx(10.0)
            assert step2["triggered"] is False
            assert step2["max_reserved_gib"] == pytest.approx(118.0)
            assert step2["min_free_gib"] == pytest.approx(15.0)
            assert step2["empty_cache_calls"] == 1

        assert len(out[0][0]["logs"]) == 1
        assert out[1][0]["logs"] == []

    def test_min_free_breach_on_one_rank_triggers_all_ranks(self) -> None:
        # 验证 rank 0 free 充裕、rank 1 free 低于 min_free_gib 时两卡同步触发 high_watermark
        phases = [
            {
                "cfg_kwargs": {"min_free_gib": 4.0},
                "steps": [1],
                "reserved_gib_by_rank": {"0": [100.0], "1": [105.0]},
                "free_gib_by_rank": {"0": [30.0], "1": [2.5]},
            }
        ]
        out = self._run_gloo(phases)
        for rank in (0, 1):
            p = out[rank][0]
            assert p["empty_cache_calls"] == 1
            assert len(p["ar_calls"]) == 1
            rec = p["records"][0]
            assert (rec["triggered"], rec["reason"]) == (True, "high_watermark")
            assert rec["min_free_gib"] == pytest.approx(2.5)

    def test_steady_state_watermark_below_threshold_is_noop(self) -> None:
        # 验证高水位未越限时稳态多步零 empty_cache 且各 1 次 Gloo 汇总；非触发 interval 步零集合通信
        phases = [
            {
                "cfg_kwargs": {"max_reserved_gib": 125.0, "min_free_gib": 4.0},
                "steps": [2, 3, 4],
                "reserved_gib_by_rank": {"0": [120.0, 121.0, 120.0], "1": [122.0, 121.5, 122.5]},
                "free_gib_by_rank": {"0": [12.0, 11.0, 12.0], "1": [10.0, 10.5, 9.0]},
            },
            {
                # interval=3 且无水位线：step 4、5 为非周期稳态零集合通信，step 6 触发 interval 且有 1 次汇总
                "cfg_kwargs": {"interval": 3},
                "steps": [4, 5, 6],
                "reserved_gib_by_rank": {"0": [80.0, 80.0, 80.0], "1": [80.0, 80.0, 80.0]},
                "free_gib_by_rank": {"0": [20.0, 20.0, 20.0], "1": [20.0, 20.0, 20.0]},
            },
        ]
        out = self._run_gloo(phases)
        for rank in (0, 1):
            p, pi = out[rank]
            assert p["empty_cache_calls"] == 0
            assert p["logs"] == []
            assert len(p["ar_calls"]) == 3
            assert [r["triggered"] for r in p["records"]] == [False, False, False]
            assert [r["max_reserved_gib"] for r in p["records"]] == pytest.approx([122.0, 121.5, 122.5])
            assert [r["min_free_gib"] for r in p["records"]] == pytest.approx([10.0, 10.5, 9.0])

            assert pi["empty_cache_calls"] == 1
            assert len(pi["ar_calls"]) == 1
            assert [r["triggered"] for r in pi["records"]] == [False, False, True]
            assert pi["records"][-1]["reason"] == "interval"

    def test_first_step_and_watermark_across_steps_on_gloo(self) -> None:
        # 验证 first_step=True 叠加高水位时，step1 触发 first_step、step2 稳态不触发、step3 单卡尖峰触发 high_watermark
        # 示例（阈值 max_reserved=125GiB, min_free=4GiB）:
        #   step1 r0=100, r1=110 GiB -> reason="first_step"，两卡 empty_cache_calls=1
        #   step2 r0=101, r1=111 GiB -> 不触发，次数仍 1
        #   step3 r0=105, r1=130 GiB -> rank1 尖峰使两卡同步 high_watermark，次数变 2
        phases = [
            {
                "cfg_kwargs": {"first_step": True, "max_reserved_gib": 125.0, "min_free_gib": 4.0},
                "steps": [1, 2, 3],
                "reserved_gib_by_rank": {"0": [100.0, 101.0, 105.0], "1": [110.0, 111.0, 130.0]},
                "free_gib_by_rank": {"0": [20.0, 19.0, 18.0], "1": [15.0, 14.0, 15.0]},
            }
        ]
        out = self._run_gloo(phases)
        for rank in (0, 1):
            p = out[rank][0]
            assert p["empty_cache_calls"] == 2
            assert len(p["ar_calls"]) == 3
            s1, s2, s3 = p["records"]
            assert (s1["triggered"], s1["reason"]) == (True, "first_step")
            assert s1["max_reserved_gib"] == pytest.approx(110.0)
            assert s2["triggered"] is False
            assert s2["empty_cache_calls"] == 1
            assert (s3["triggered"], s3["reason"]) == (True, "high_watermark")
            assert s3["max_reserved_gib"] == pytest.approx(130.0)
            assert s3["min_free_gib"] == pytest.approx(15.0)
        assert len(out[0][0]["logs"]) == 2
        assert out[1][0]["logs"] == []

    def test_gloo_missing_mem_get_info_sentinel_ignored(self) -> None:
        # 验证部分 rank 缺 mem_get_info 时其负哨兵被 MAX 忽略、全 rank 均缺时 global_min_free 为 None 且不误触发
        phases = [
            {
                # 阶段 A：rank0 有 free=50GiB（未越 4GiB 阈值），rank1 无 mem_get_info -> 两卡均不误触发
                "cfg_kwargs": {"min_free_gib": 4.0},
                "steps": [1],
                "reserved_gib_by_rank": {"0": [30.0], "1": [40.0]},
                "free_gib_by_rank": {"0": [50.0], "1": None},
            },
            {
                # 阶段 B：rank0 free 降到 2GiB 越限而 rank1 仍无接口 -> 两卡锁步 high_watermark
                "cfg_kwargs": {"min_free_gib": 4.0},
                "steps": [2],
                "reserved_gib_by_rank": {"0": [30.0], "1": [40.0]},
                "free_gib_by_rank": {"0": [2.0], "1": None},
            },
            {
                # 阶段 C：两卡都无 mem_get_info 且阈值极大 -> global_min_free 为 None，绝不误触发
                "cfg_kwargs": {"min_free_gib": 10000.0},
                "steps": [3],
                "reserved_gib_by_rank": {"0": [30.0], "1": [40.0]},
                "free_gib_by_rank": {"0": None, "1": None},
            },
        ]
        out = self._run_gloo(phases)
        for rank in (0, 1):
            pa, pb, pc = out[rank]
            assert pa["records"][0]["triggered"] is False
            assert pa["records"][0]["min_free_gib"] == pytest.approx(50.0)
            assert pa["empty_cache_calls"] == 0

            assert pb["records"][0]["triggered"] is True
            assert pb["records"][0]["reason"] == "high_watermark"
            assert pb["records"][0]["min_free_gib"] == pytest.approx(2.0)
            assert pb["empty_cache_calls"] == 1

            assert pc["records"][0]["triggered"] is False
            assert pc["records"][0]["min_free_gib"] is None
            assert pc["empty_cache_calls"] == 0
            assert all(len(pp["ar_calls"]) == 1 for pp in (pa, pb, pc))


class _TinyDataloaderConfig(DataloaderConfig):
    # 返回足量空 batch 列表，避免在磁盘上构建与 tokenize 数据集，专注 Trainer 步末接线行为。
    def build(self, **kwargs: Any) -> list[list[Any]]:
        return [[] for _ in range(16)]


class _TinyTrainModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight_layer = nn.Linear(2, 2)

    def build_loss_ctx_batch(self, data_batch: list[Any], sp_mesh: Any = None) -> list[Any]:
        return []

    def destroy_runtime_resources(self) -> None:
        pass


class _TinyTrainEngine:
    """提供真实 SGD 优化器与最小 train_step 返回值的本地引擎替身（替代 GPU TrainEngine 构建）。"""

    def __init__(self, events: list[str] | None = None) -> None:
        self.model = _TinyTrainModel()
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=1e-3)
        self._events = events

    def train_step(self, engine_input: list[Any]) -> dict[str, Any]:
        return {
            "total_loss": 1.0,
            "step_consumed_tokens": 10,
            "step_seqlen_tokens": 10,
            "step_consumed_img_tokens": 0.0,
            "efficient_attn_ratio": 1.0,
            "img_efficient_attn_ratio": 0.0,
            "logs_info": {"reduced_llm_loss": 1.0},
            "extra_info": ModelForwardExtraLogInfo(),
        }

    def clip_grad_norm(self, do_clip: bool = True, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.tensor(1.0)

    def step_optimizer(self, grad_norm: torch.Tensor) -> float:
        self.optimizer.step()
        self.optimizer.zero_grad()
        if self._events is not None:
            self._events.append("step_optimizer")
        return 1.0


class TestTrainerEmptyCacheIntegration:
    """通过公开 `Trainer`/`TrainerConfig` 与真实 `fit()` 主循环验证 `empty_cache_cfg` 接线。"""

    def _run_trainer(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        empty_cache_cfg: EmptyCacheConfig | None,
        total_step: int,
        use_from_config: bool,
        events: list[str] | None = None,
        hardware_module: _FakeDeviceModule | None = None,
    ) -> int:
        """在纯 CPU Gloo（1 rank）上跑真实 `Trainer.__init__` 与 `fit()`，仅替换外部加速器与模型引擎边界。"""
        events = events if events is not None else []
        hardware_module = hardware_module if hardware_module is not None else _FakeDeviceModule()

        tmp_path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", "1")
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        monkeypatch.setenv("MASTER_PORT", str(_free_port()))
        monkeypatch.setenv("XTUNER_DISABLE_NUMA", "1")

        dist.init_process_group(backend="gloo", rank=0, world_size=1, timeout=timedelta(seconds=30))
        try:
            cpu_device_module = type(
                "_CpuDeviceModule",
                (),
                {
                    "reset_peak_memory_stats": staticmethod(lambda: None),
                    "empty_cache": staticmethod(lambda: None),
                },
            )
            engine = _TinyTrainEngine(events=events)
            # TrainerConfig 声明于模型配置基类；此处使用公开 Qwen3 配置（仅元信息，不实例化模型参数）。
            model_cfg = Qwen3Dense4BConfig()
            lr_cfg = LRConfig(lr_type="constant", warmup_ratio=0.0, lr_min=1e-5)
            optim_cfg = AdamWConfig(lr=1e-3)
            dataloader_cfg = _TinyDataloaderConfig(pack_max_length=128)
            work_dir = tmp_path / "work_dir"

            with (
                patch("torch.accelerator.current_accelerator", return_value=torch.device("cpu")),
                patch("torch.accelerator.set_device_index", lambda *args, **kwargs: None),
                patch("xtuner.v1.train.trainer.DEVICE", "cpu"),
                patch("xtuner.v1.train.trainer.DEVICE_MODULE", cpu_device_module),
                patch("xtuner.v1.utils.device._DEVICE", "cpu"),
                patch("xtuner.v1.train.trainer.Trainer.build_engine", side_effect=lambda *args, **kwargs: engine),
                patch("xtuner.v1.train.empty_cache.get_device", return_value="cuda"),
                patch("xtuner.v1.train.empty_cache.get_torch_device_module", return_value=hardware_module),
            ):
                if use_from_config:
                    trainer_cfg = TrainerConfig(
                        model_cfg=model_cfg,
                        optim_cfg=optim_cfg,
                        lr_cfg=lr_cfg,
                        dataloader_cfg=dataloader_cfg,
                        global_batch_size=1,
                        total_step=total_step,
                        work_dir=work_dir,
                        log_dir=work_dir / "logs",
                        dist_backend="gloo",
                        checkpoint_interval=None,
                        snapshot_interval=None,
                        hf_interval=None,
                        debug_skip_save=True,
                        empty_cache_cfg=empty_cache_cfg,
                    )
                    trainer = Trainer.from_config(trainer_cfg)
                else:
                    trainer = Trainer(
                        model_cfg=model_cfg,
                        optim_cfg=optim_cfg,
                        lr_cfg=lr_cfg,
                        dataloader_cfg=dataloader_cfg,
                        global_batch_size=1,
                        total_step=total_step,
                        work_dir=work_dir,
                        log_dir=work_dir / "logs",
                        backend="gloo",
                        checkpoint_interval=None,
                        snapshot_interval=None,
                        hf_interval=None,
                        debug_skip_save=True,
                        empty_cache_cfg=empty_cache_cfg,
                    )
                trainer.fit()
                return trainer.cur_step
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()

    def test_direct_init_and_from_config_build_policy(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证 Trainer 直接 __init__ 与 from_config 两条公开路径都接受 empty_cache_cfg 并按各自策略触发清理
        from_config_dev = _FakeDeviceModule()
        cur_from_cfg = self._run_trainer(
            tmp_path / "from_cfg",
            monkeypatch,
            empty_cache_cfg=EmptyCacheConfig(first_step=True),
            total_step=3,
            use_from_config=True,
            hardware_module=from_config_dev,
        )
        assert cur_from_cfg == 3
        assert from_config_dev.empty_cache_calls == 1

        direct_dev = _FakeDeviceModule()
        cur_direct = self._run_trainer(
            tmp_path / "direct",
            monkeypatch,
            empty_cache_cfg=EmptyCacheConfig(interval=2),
            total_step=4,
            use_from_config=False,
            hardware_module=direct_dev,
        )
        assert cur_direct == 4
        assert direct_dev.empty_cache_calls == 2

    def test_fit_calls_policy_after_optimizer_step_with_1based_step(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 fit() 在 step_optimizer 后以 1-based 完成步号调用策略：step1(first_step) 与 step3(interval) 清理，2/4 不清理
        # 示例（first_step=True, interval=3, total_step=4）事件序列:
        #   step_optimizer → empty_cache → step_optimizer → step_optimizer → empty_cache → step_optimizer
        events: list[str] = []
        dev = _FakeDeviceModule(on_empty_cache=lambda: events.append("empty_cache"))
        cur_step = self._run_trainer(
            tmp_path,
            monkeypatch,
            empty_cache_cfg=EmptyCacheConfig(first_step=True, interval=3),
            total_step=4,
            use_from_config=True,
            events=events,
            hardware_module=dev,
        )
        assert cur_step == 4
        assert events == [
            "step_optimizer",
            "empty_cache",
            "step_optimizer",
            "step_optimizer",
            "empty_cache",
            "step_optimizer",
        ]
        assert dev.empty_cache_calls == 2

    def test_fit_with_default_none_or_all_off_config_is_noop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 TrainerConfig 默认 empty_cache_cfg=None 及显式全关配置下真实 fit() 正常训练完且零 empty_cache
        for idx, ec_cfg in enumerate((None, EmptyCacheConfig())):
            events: list[str] = []
            dev = _FakeDeviceModule()
            cur_step = self._run_trainer(
                tmp_path / f"case_{idx}",
                monkeypatch,
                empty_cache_cfg=ec_cfg,
                total_step=3,
                use_from_config=True,
                events=events,
                hardware_module=dev,
            )
            assert cur_step == 3
            assert events == ["step_optimizer", "step_optimizer", "step_optimizer"]
            assert dev.empty_cache_calls == 0
