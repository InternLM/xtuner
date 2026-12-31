import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager

from xtuner.v1.utils.logger import get_logger


logger = get_logger()

_DEFAULT_HF_LOAD_MAX_THREADS = 16
_DISABLE_THREAD_VALUES = frozenset({"", "none", "null", "off", "false", "0"})


def _get_optional_int_env(name: str, default: int | None) -> int | None:
    value = os.environ.get(name)
    if value is None:
        return default

    value = value.strip()
    if value.lower() in {"", "none", "null"}:
        return None
    return int(value)


def get_async_save_cpu_priority() -> int | None:
    return _get_optional_int_env("XTUNER_ASYNC_SAVE_CPU_PRIORITY", 19)


def get_async_save_io_priority() -> int | None:
    return _get_optional_int_env("XTUNER_ASYNC_SAVE_IO_PRIORITY", 3)


def get_async_hf_save_file_lock_slots() -> int:
    return max(0, int(os.environ.get("ASYNC_HF_FILE_WRITE_LOCK_SLOTS", "1")))


def get_async_hf_writer_join_timeout() -> int:
    return max(0, int(os.environ.get("ASYNC_HF_WRITER_JOIN_TIMEOUT", "7200")))


def _available_cpu_counts() -> tuple[int, int]:
    """Return ``(host_cpus, affinity_cpus)`` with safe positive lower
    bounds."""
    host_cpus = max(1, os.cpu_count() or 1)
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity_cpus = max(1, len(os.sched_getaffinity(0)))
        except OSError:
            affinity_cpus = host_cpus
    else:
        affinity_cpus = host_cpus
    return host_cpus, affinity_cpus


def _resolve_hf_load_threads(*, local_world_size: int | None = None) -> tuple[int | None, bool]:
    """Resolve ``(target_threads, is_explicit)`` for HF weight loading."""
    raw = os.environ.get("XTUNER_HF_LOAD_THREADS")
    if raw is not None:
        normalized = raw.strip().lower()
        if normalized in _DISABLE_THREAD_VALUES:
            return None, True
        try:
            parsed = int(normalized)
        except ValueError as exc:
            raise ValueError(
                f"XTUNER_HF_LOAD_THREADS must be a positive integer or 'off'/'none'/'0', got {raw!r}"
            ) from exc
        if parsed < 1:
            raise ValueError(f"XTUNER_HF_LOAD_THREADS must be >= 1 or 'off'/'none'/'0', got {raw!r}")
        return parsed, True

    if local_world_size is None:
        raw_lws = os.environ.get("LOCAL_WORLD_SIZE", "1").strip()
        try:
            lws = max(1, int(raw_lws))
        except ValueError:
            lws = 1
    else:
        if local_world_size < 1:
            raise ValueError(f"local_world_size must be >= 1, got {local_world_size}")
        lws = local_world_size

    host_cpus, affinity_cpus = _available_cpu_counts()
    # Cap by affinity (cgroup/NUMA slice) and per-rank host share so NUMA-pinned 4-rank/socket nodes still reach 16.
    auto_target = min(_DEFAULT_HF_LOAD_MAX_THREADS, affinity_cpus, max(1, host_cpus // lws))
    return auto_target, False


def get_hf_load_num_threads(*, local_world_size: int | None = None) -> int | None:
    """Return the target PyTorch CPU thread count during HF weight loading.

    Reads ``XTUNER_HF_LOAD_THREADS`` when set (positive integer, or ``0``/``off``/``none`` to disable boosting);
    otherwise defaults to ``min(16, affinity_cpus, max(1, host_cpus // LOCAL_WORLD_SIZE))``.
    """
    return _resolve_hf_load_threads(local_world_size=local_world_size)[0]


@contextmanager
def hf_load_cpu_threads(num_threads: int | None = None) -> Iterator[int]:
    """Temporarily adjust PyTorch intra-op CPU threads during HF weight
    loading.

    Keeps training steps at ``OMP_NUM_THREADS=1`` (zero CPU contention with DataLoader / offload / NCCL proxy)
    while accelerating CPU tensor materialization/casts/copies inside HF loading, always restoring the previous
    thread count in ``finally``. Auto mode only raises threads (never downgrades a higher caller setting).
    """
    import torch

    prev_threads = torch.get_num_threads()
    if num_threads is not None:
        if num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {num_threads}")
        target: int | None = num_threads
        is_explicit = True
    else:
        target, is_explicit = _resolve_hf_load_threads()

    if target is None or target == prev_threads or (not is_explicit and target <= prev_threads):
        yield prev_threads
        return

    torch.set_num_threads(target)
    try:
        yield target
    finally:
        torch.set_num_threads(prev_threads)


def set_async_save_process_qos() -> None:
    set_process_qos(
        cpu_priority=get_async_save_cpu_priority(),
        io_priority=get_async_save_io_priority(),
    )


def set_process_qos(cpu_priority: int | None, io_priority: int | None) -> None:
    """Set CPU and I/O scheduling priority for the current process.

    Failures are logged but not fatal.
    """
    pid = os.getpid()

    if cpu_priority is not None and 0 <= cpu_priority <= 19:
        try:
            current_nice = os.nice(0)
            increment = cpu_priority - current_nice
            if increment == 0:
                logger.debug(f"PID {pid}: CPU nice already at target {cpu_priority}")
            elif increment < 0:
                logger.warning(
                    f"PID {pid}: Skipping CPU nice change from {current_nice} to {cpu_priority}; "
                    "lowering nice requires privilege"
                )
            else:
                new_nice = os.nice(increment)
                logger.debug(f"PID {pid}: Set CPU nice from {current_nice} to {new_nice} (target {cpu_priority})")
        except OSError as e:
            logger.warning(f"PID {pid}: Failed to set CPU priority: {e}")

    if io_priority is not None:
        try:
            subprocess.run(
                ["ionice", "-c", str(io_priority), "-p", str(pid)],
                check=True,
                capture_output=True,
            )
            logger.debug(f"PID {pid}: Set I/O priority class to {io_priority}")
        except (subprocess.CalledProcessError, OSError) as e:
            logger.warning(f"PID {pid}: Failed to set I/O priority: {e}")
