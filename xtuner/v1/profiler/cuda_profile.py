import os
import pickle
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.distributed as dist
from torch.autograd.profiler_util import FunctionEvent

from xtuner.v1.utils import get_logger


logger = get_logger()


MEMORY_SNAPSHOT_MAX_ENTRIES = 10000000


def _rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return int(os.environ.get("RANK", "0"))


def _env_flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true")


def _should_profile_rank() -> bool:
    ranks = os.environ.get("PROFILE_RANKS", "all").strip().lower()
    if ranks == "all":
        return True
    return _rank() in {int(rank.strip()) for rank in ranks.split(",") if rank.strip()}


class TimeProfiler:
    def __init__(self, profile_dir: Path):
        self.profile_dir = profile_dir
        self.profiler = None

    def _format_time(self, time_us: float):
        """Define how to format time in FunctionEvent."""
        US_IN_SECOND = 1000.0 * 1000.0
        US_IN_MS = 1000.0
        if time_us >= US_IN_SECOND:
            return f"{time_us / US_IN_SECOND:.3f}s"
        if time_us >= US_IN_MS:
            return f"{time_us / US_IN_MS:.3f}ms"
        return f"{time_us:.3f}us"

    def get_total_time(self, events: list[FunctionEvent]):
        t = sum([x.self_device_time_total for x in events])
        return self._format_time(t)

    def __enter__(self):
        if dist.is_initialized():
            rank = torch.distributed.get_rank()
        else:
            rank = 0

        def trace_handler(prof):
            self.profile_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Dumping profiler traces at step to {self.profile_dir}")
            begin = time.monotonic()
            prof.export_chrome_trace(f"{self.profile_dir}/rank{rank}_trace.json")
            logger.info(f"Finished dumping profiler traces in {time.monotonic() - begin:.2f} seconds")

        record_shapes = _env_flag("PROFILE_RECORD_SHAPES")
        activities = [torch.profiler.ProfilerActivity.CUDA]
        if _env_flag("PROFILE_CPU_ACTIVITIES"):
            activities.insert(0, torch.profiler.ProfilerActivity.CPU)
        self.profiler = torch.profiler.profile(
            activities=activities,
            on_trace_ready=trace_handler,
            record_shapes=record_shapes,
        )
        self.profiler.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        assert self.profiler is not None, "Please make sure `__enter__` is called before `__exit__`"
        self.profiler.__exit__(exc_type, exc_val, exc_tb)


# Reference: https://github.com/pytorch/torchtitan/blob/main/torchtitan/tools/profiling.py


class MemoryProfiler:
    def __init__(self, profile_dir: Path):
        torch.cuda.memory._record_memory_history(max_entries=MEMORY_SNAPSHOT_MAX_ENTRIES, stacks="python")
        self.profile_dir = profile_dir

    def close(self):
        try:
            torch.cuda.memory._record_memory_history(enabled=None)
        except TypeError:
            torch.cuda.memory._record_memory_history(False)

    def step(self, exit_ctx: bool = False):
        if dist.is_initialized():
            rank = torch.distributed.get_rank()
        else:
            rank = 0

        if exit_ctx:
            output_dir = self.profile_dir.with_name(self.profile_dir.name + "_exit")
        else:
            output_dir = self.profile_dir

        output_dir.mkdir(exist_ok=True, parents=True)
        logger.info(f"Dumping memory snapshot to {output_dir}")
        begin = time.monotonic()
        with open(self.profile_dir / f"rank{rank}_memory_snapshot.pickle", "wb") as output:
            pickle.dump(torch.cuda.memory._snapshot(), output)
        logger.info(f"Finished dumping memory snapshot in {time.monotonic() - begin:.2f} seconds")


@contextmanager
def profiling_time(profile_dir: Path):
    if _should_profile_rank():
        with TimeProfiler(profile_dir=profile_dir):
            yield
    else:
        yield


@contextmanager
def profiling_memory(profile_dir: Path):
    if not _should_profile_rank():
        yield
        return
    profiler = MemoryProfiler(profile_dir)
    try:
        try:
            yield
        except torch.OutOfMemoryError:
            profiler.step(exit_ctx=True)
            raise
        else:
            profiler.step(exit_ctx=False)
    finally:
        # close() flushes and releases profiler resources on all exit paths.
        # Without it, consecutive memory profiling runs may overwrite each other's output.
        profiler.close()
