"""Trainer 步末 `empty_cache` 策略：首步/周期/全局显存水位的同步清理控制。

公开入口为 ``EmptyCacheConfig``（经 ``build()`` 构建 ``EmptyCacheController``）：
- ``first_step``：本次运行（含断点续训后的新进程）完成的第 1 步触发一次同步清理，释放初始碎片。
- ``interval``：按 1-based 全局完成步号 ``step % interval == 0`` 周期触发（``interval=1`` 等价每步清理）。
- ``max_reserved_gib`` / ``min_free_gib``：任意 rank ``reserved >= 阈值`` 或 ``free < 阈值`` 时全卡同步触发。
- 多条件同时满足时 ``reason`` 按 ``first_step``、``interval``、``high_watermark`` 固定顺序以 ``+`` 拼接；
  ``high_watermark`` 表示 ``max_reserved_gib`` 或 ``min_free_gib`` 至少一个越限。

跨卡水位只汇总 2 个 CPU ``int64`` 元素并经 CPU Gloo ``all_reduce(MAX)``，不分配 GPU 张量、不触碰 NCCL；
集合通信分支仅由配置与步号等全 rank 一致的条件决定，绝不按本卡水位短路，保证无集合通信错位。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
from pydantic import BaseModel, ConfigDict, field_validator

from xtuner.v1.utils.device import get_device, get_torch_device_module
from xtuner.v1.utils.dist_utils import get_cpu_world_group
from xtuner.v1.utils.logger import log_rank0


_GIB_BYTES = 1024**3
# slot1 存放 -free 以用 MAX 求 min(free)；无 mem_get_info 的 rank 写入远小于真实 -free 的哨兵使 MAX 忽略它。
_MISSING_FREE_NEG_SENTINEL = -(1 << 62)


class EmptyCacheConfig(BaseModel):
    """步末 `empty_cache` 策略配置；默认全关时为零集合通信、零 `empty_cache` 的纯空操作。"""

    model_config = ConfigDict(extra="forbid")

    first_step: bool = False
    interval: int | None = None
    max_reserved_gib: float | None = None
    min_free_gib: float | None = None

    @field_validator("interval")
    @classmethod
    def _validate_interval(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError(f"interval must be >= 1, got {value}")
        return value

    @field_validator("max_reserved_gib", "min_free_gib")
    @classmethod
    def _validate_watermark(cls, value: float | None) -> float | None:
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError(f"watermark threshold must be finite and > 0, got {value}")
        return value

    def build(
        self,
        *,
        device: str | None = None,
        device_module: Any | None = None,
        logger: Any | None = None,
    ) -> EmptyCacheController:
        """按 `XXX = XXXConfig.build(...)` 构建运行期控制器；默认连接真实设备查询接口。"""
        resolved_device = str(get_device() if device is None else device)
        resolved_module = get_torch_device_module() if device_module is None else device_module
        return EmptyCacheController(
            config=self,
            device=resolved_device,
            device_module=resolved_module,
            logger=log_rank0 if logger is None else logger,
        )


@dataclass(frozen=True)
class EmptyCacheResult:
    """单次 ``maybe_empty_cache`` 的观测结果；显存数值单位均为 GiB。

    ``global_max_reserved_gib`` / ``global_min_free_gib`` 为本次评估到的全局水位（未评估水位时为 ``None``，
    全 rank 均无 ``mem_get_info`` 时 ``global_min_free_gib`` 为 ``None``）；``local_reserved_after_gib``
    仅在真正执行 ``empty_cache()`` 时记录清理后的本 rank ``reserved``。
    """

    triggered: bool
    reason: str | None
    global_max_reserved_gib: float | None
    global_min_free_gib: float | None
    local_reserved_after_gib: float | None


class EmptyCacheController:
    """由 ``EmptyCacheConfig.build`` 创建的步末缓存清理控制器（每个训练进程持有一个实例）。

    触发时在全部 rank 同步调用 ``device_module.empty_cache()``，并由 rank 0 经 ``logger.info`` 输出一行
    结构化日志：``[EmptyCache] step=... reason=... pre_max_reserved_gib=... [pre_min_free_gib=...] post_reserved_gib=...``
    （``pre_*`` 为清理前全局水位 GiB，``post_reserved_gib`` 为清理后本 rank ``reserved`` GiB）。
    """

    def __init__(
        self,
        *,
        config: EmptyCacheConfig,
        device: str,
        device_module: Any,
        logger: Any = log_rank0,
    ) -> None:
        self._first_step = config.first_step
        self._interval = config.interval
        self._max_reserved_bytes = None if config.max_reserved_gib is None else config.max_reserved_gib * _GIB_BYTES
        self._min_free_bytes = None if config.min_free_gib is None else config.min_free_gib * _GIB_BYTES
        self._has_watermark = config.max_reserved_gib is not None or config.min_free_gib is not None
        self._device = device
        self._device_module = device_module
        self._logger = logger
        self._steps_in_run = 0

    def maybe_empty_cache(self, step: int) -> EmptyCacheResult:
        """在一次训练步完成后调用；``step`` 为 1-based 全局完成步号，内部自增 ``steps_in_run``。"""
        self._steps_in_run += 1

        # 硬件类型与分配器接口在所有 rank 同构，此处全 rank 一致提前返回，不会引发集合通信挂起。
        if (
            self._device == "cpu"
            or not hasattr(self._device_module, "empty_cache")
            or not hasattr(self._device_module, "memory_reserved")
        ):
            return EmptyCacheResult(False, None, None, None, None)

        by_first_step = self._first_step and self._steps_in_run == 1
        by_interval = self._interval is not None and step % self._interval == 0
        # 稳态非周期且无水位线策略时直接返回：零显存查询、零集合通信、零 empty_cache。
        if not (by_first_step or by_interval or self._has_watermark):
            return EmptyCacheResult(False, None, None, None, None)

        # 集合通信分支仅由上面的全 rank 一致条件决定；下面只填充本卡数值，各 rank 进入完全相同分支。
        local_reserved = int(self._device_module.memory_reserved())
        local_free = (
            int(self._device_module.mem_get_info()[0]) if hasattr(self._device_module, "mem_get_info") else None
        )

        if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
            # 单次 CPU Gloo all_reduce(MAX)：slot0 求 max(reserved)，slot1 对 -free 求 MAX 即得 min(free)。
            buf = torch.tensor(
                [local_reserved, -local_free if local_free is not None else _MISSING_FREE_NEG_SENTINEL],
                dtype=torch.int64,
                device="cpu",
            )
            dist.all_reduce(buf, op=dist.ReduceOp.MAX, group=get_cpu_world_group())
            global_max_reserved = int(buf[0])
            neg_min_free = int(buf[1])
            global_min_free = None if neg_min_free == _MISSING_FREE_NEG_SENTINEL else -neg_min_free
        else:
            global_max_reserved = local_reserved
            global_min_free = local_free

        reasons: list[str] = []
        if by_first_step:
            reasons.append("first_step")
        if by_interval:
            reasons.append("interval")
        high_reserved_hit = self._max_reserved_bytes is not None and global_max_reserved >= self._max_reserved_bytes
        low_free_hit = (
            self._min_free_bytes is not None and global_min_free is not None and global_min_free < self._min_free_bytes
        )
        if high_reserved_hit or low_free_hit:
            reasons.append("high_watermark")

        max_reserved_gib = global_max_reserved / _GIB_BYTES
        min_free_gib = None if global_min_free is None else global_min_free / _GIB_BYTES
        if not reasons:
            return EmptyCacheResult(False, None, max_reserved_gib, min_free_gib, None)

        reason = "+".join(reasons)
        self._device_module.empty_cache()
        post_reserved_gib = int(self._device_module.memory_reserved()) / _GIB_BYTES

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if rank == 0:
            free_part = f" pre_min_free_gib={min_free_gib:.2f}" if min_free_gib is not None else ""
            self._logger.info(
                f"[EmptyCache] step={step} reason={reason} "
                f"pre_max_reserved_gib={max_reserved_gib:.2f}{free_part} "
                f"post_reserved_gib={post_reserved_gib:.2f}"
            )
        return EmptyCacheResult(True, reason, max_reserved_gib, min_free_gib, post_reserved_gib)
