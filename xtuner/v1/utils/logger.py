# Copyright (c) OpenMMLab. All rights reserved.
import os
import pickle
import sys
import threading
import traceback

import loguru
from loguru import logger
from mmengine.dist import get_rank


_LOGGER = None
_LOGGER_LOCK = threading.Lock()


def _render_unpicklable_exception(record: "loguru.Record") -> None:
    """把 enqueue 队列无法 pickle 的异常堆栈渲染进消息文本。

    Ray 按任务动态生成 `RayTaskError(...)` 子类，其类对象无法 pickle；`enqueue=True` 时 loguru 会把整条
    record 放进多进程队列，整条日志因此被丢弃。入队前先把原堆栈渲染到 message，并清空 exception。
    """
    exception = record["exception"]
    if exception is None:
        return
    try:
        pickle.dumps(exception.type)
    except (pickle.PicklingError, TypeError, AttributeError):
        # 除 PicklingError 外，局部类在 Python 3.12 会抛 AttributeError；TypeError 覆盖其他不可序列化对象。
        formatted = "".join(traceback.format_exception(exception.type, exception.value, exception.traceback)).rstrip(
            "\n"
        )
        record["message"] += "\n" + formatted
        record["exception"] = None


def log_format(debug: bool = False, module: str | None = None, rank: int | None = None):
    if rank is None:
        prefix = "[XTuner]"
    else:
        prefix = f"[XTuner][RANK {rank}]"

    formatter = f"{prefix}[{{time:YYYY-MM-DD HH:mm:ss}}][<level>{{level}}</level>]"

    if module is not None:
        formatter += f"[{module}]"

    if debug:
        formatter += "[<cyan>{name}</cyan>:"
        formatter += "<cyan>{function}</cyan>:"
        formatter += "<cyan>{line}</cyan>]"

    formatter += " <level>{message}</level>"
    return formatter


class _Rank0Logger:
    """Logger proxy that emits records only when the current process is rank 0.

    Use this for messages that are identical across distributed ranks — configuration
    warnings, env detection, deprecation notices, one-shot startup info. Non-rank-0
    processes skip the call entirely (so the message is absent from both stderr and the
    per-rank log file). For per-sample, per-rank, or per-process messages that
    genuinely differ across ranks, call ``get_logger()`` directly so every rank keeps
    its own record.
    """

    # `opt(depth=1)` skips this wrapper frame so loguru's `{name}:{function}:{line}`
    # in the debug log format still points to the real caller.

    def debug(self, *args, **kwargs):
        if get_rank() == 0:
            get_logger().opt(depth=1).debug(*args, **kwargs)

    def info(self, *args, **kwargs):
        if get_rank() == 0:
            get_logger().opt(depth=1).info(*args, **kwargs)

    def warning(self, *args, **kwargs):
        if get_rank() == 0:
            get_logger().opt(depth=1).warning(*args, **kwargs)

    def error(self, *args, **kwargs):
        if get_rank() == 0:
            get_logger().opt(depth=1).error(*args, **kwargs)

    def critical(self, *args, **kwargs):
        if get_rank() == 0:
            get_logger().opt(depth=1).critical(*args, **kwargs)


log_rank0 = _Rank0Logger()


def get_logger(level="INFO", log_dir=None, tag=None):
    global _LOGGER
    if _LOGGER is None:
        with _LOGGER_LOCK:
            if _LOGGER is None:
                # Remove the original logger in Python to prevent duplicate printing.
                log_level = os.environ.get("XTUNER_LOG_LEVEL", level).upper()
                logger.remove()
                logger.add(sys.stderr, level=log_level, format=log_format(debug=log_level == "DEBUG"), enqueue=True)
                # enqueue=True 依赖 pickle 传递 record，动态异常类会整条丢日志；统一在入队前转成文本。
                logger.configure(patcher=_render_unpicklable_exception)
                _LOGGER = logger

    # note: 部分推理后端会清除logger的handler，导致日志输出至文件有异常，所以这里重新add file handler
    if log_dir is not None:
        log_level = os.environ.get("XTUNER_LOG_LEVEL", level).upper()
        add_log_dir = True
        for handler in _LOGGER._core.handlers.values():
            if isinstance(handler._sink, loguru._file_sink.FileSink):
                add_log_dir = False
                break
        # 保证只打印一次
        if add_log_dir:
            _LOGGER.add(
                log_dir / f"rank_{get_rank()}.log",
                format=log_format(rank=get_rank(), module=tag if tag else None),
                level=log_level,
                enqueue=True,
            )
    return _LOGGER
