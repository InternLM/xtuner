import gc
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence, TypeVar, cast

import torch
import torch.distributed as dist
from torch.distributed._tensor import DTensor

from xtuner.v1.config.fsdp import FSDPConfig
from xtuner.v1.model.base import BaseModel as XtunerBaseModel
from xtuner.v1.model.base import PreparedHFParams, TransformerConfig
from xtuner.v1.model.compose.base import BaseComposeConfig, BaseComposeModel
from xtuner.v1.utils import get_device, get_logger, get_torch_device_module


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()
logger = get_logger()

FrozenModel = BaseComposeModel | XtunerBaseModel
T = TypeVar("T")


def _precompute_float8_dynamic_scale(model: FrozenModel) -> None:
    """Precompute FP8 scales after the model's FSDP shards reach the GPU."""
    if isinstance(model, BaseComposeModel):
        target = model.language_model
    else:
        target = model
    float8_handler = target.float8_handler
    if float8_handler is not None:
        float8_handler.precompute_float8_dynamic_scale_for_fsdp(target)


def _normalize_frozen_fsdp_cfg(fsdp_cfg: FSDPConfig | None) -> FSDPConfig:
    if fsdp_cfg is None:
        return FSDPConfig(recompute_ratio=0, cpu_offload=False, requires_grad=False)
    if fsdp_cfg.requires_grad:
        return fsdp_cfg.model_copy(update={"requires_grad": False})
    return fsdp_cfg


def build_frozen_model(
    model_cfg: TransformerConfig | BaseComposeConfig,
    load_from: str | Path,
    fsdp_cfg: FSDPConfig | None = None,
    *,
    target_device: torch.device | str = "cpu",
    load_device: torch.device | str | None = None,
    precompute_fp8_scales: bool = True,
) -> FrozenModel:
    """Build a frozen FSDP model and move it to the target device.

    Common device combinations:
    - ``load_device=None, target_device="cpu"``: load on GPU, then return a CPU-resident model.
    - ``load_device=DEVICE, target_device=DEVICE``: load directly on GPU for immediate Teacher compute.
    - ``load_device="cpu", target_device="cpu"``: build entirely on CPU for background Teacher prefetch.
    """
    materialize_device = torch.device(load_device) if load_device is not None else None
    target_device = torch.device(target_device)
    if isinstance(model_cfg, BaseComposeConfig):
        float8_cfg = getattr(model_cfg.text_config, "float8_cfg", None)
    else:
        float8_cfg = getattr(model_cfg, "float8_cfg", None)
    enable_fp8 = float8_cfg is not None and bool(float8_cfg.enable_float8)
    if materialize_device is not None and materialize_device.type == "cpu" and enable_fp8:
        # FP8 checkpoint tensors cannot be dequantized on CPU.
        raise NotImplementedError("CPU materialization is not supported for Float8 Teachers")
    fsdp_cfg = _normalize_frozen_fsdp_cfg(fsdp_cfg)
    with torch.device("meta"):
        model = model_cfg.build()

    model = model.fully_shard(fsdp_cfg, materialize_device=materialize_device)  # type: ignore[assignment]
    model.from_hf(hf_path=load_from, load_device=load_device)
    model.eval()  # type: ignore

    # FP8 scales need a CUDA reduce mesh, so compute before the move.
    if precompute_fp8_scales:
        _precompute_float8_dynamic_scale(model)
    if materialize_device is None or materialize_device != target_device:
        model.to_device(target_device)  # type: ignore
    DEVICE_MODULE.empty_cache()
    return model


def build_frozen_model_shell(
    model_cfg: TransformerConfig | BaseComposeConfig,
    fsdp_cfg: FSDPConfig | None = None,
) -> FrozenModel:
    """Build an FSDP-wrapped model on meta without allocating empty tensor and
    loading checkpoint weights."""
    fsdp_cfg = _normalize_frozen_fsdp_cfg(fsdp_cfg)
    with torch.device("meta"):
        model = model_cfg.build()
    return model.fully_shard(fsdp_cfg, materialize_device="meta")  # type: ignore[return-value]


def prepare_frozen_model(
    model: FrozenModel,
    load_from: str | Path,
) -> tuple[FrozenModel, PreparedHFParams | dict[str, PreparedHFParams]]:
    """Prepare ordinary CPU tensors for a previously built model shell."""
    return model, model.prepare_hf(load_from)


def materialize_frozen_model(
    model: FrozenModel,
    prepared: PreparedHFParams | dict[str, PreparedHFParams],
    *,
    precompute_fp8_scales: bool = True,
    device: torch.device | str = DEVICE,
) -> FrozenModel:
    """Materialize prepared tensors and move the model to the compute
    device."""
    model.materialize_prepared_hf(prepared)  # type: ignore[arg-type]
    model.eval()  # type: ignore
    model.to_device(device)  # type: ignore
    if precompute_fp8_scales:
        _precompute_float8_dynamic_scale(model)
    _empty_device_cache(torch.device(device))
    return model


@dataclass(frozen=True)
class ResidencyEntry:
    """Load specification and residency policy of one frozen model.

    Args:
        name (str): Unique owner name, used as the timing bucket key.
        model_cfg (TransformerConfig | BaseComposeConfig): Model architecture config.
        load_from (str | Path): HuggingFace checkpoint path.
        fsdp_cfg (FSDPConfig | None): FSDP config; ``None`` builds a frozen default.
        residency (Literal["gpu", "cpu", "disk"]): ``gpu`` stays on device, ``cpu`` moves to device per use,
            ``disk`` is loaded on demand and dropped after each use.
    """

    name: str
    model_cfg: TransformerConfig | BaseComposeConfig
    load_from: str | Path
    fsdp_cfg: FSDPConfig | None = None
    residency: Literal["gpu", "cpu", "disk"] = "disk"


@dataclass
class TeacherTiming:
    """Wall-clock seconds spent in one frozen model lifecycle."""

    compute: float = 0.0
    onload: float = 0.0
    offload: float = 0.0


@dataclass
class TrainTeacherTimings(TeacherTiming):
    """Wall-clock seconds spent in each frozen Teacher lifecycle."""

    by_teacher: dict[str, TeacherTiming] = field(default_factory=dict)

    def to_dict(self) -> dict[str, dict[str, float]]:
        """Return per-Teacher lifecycle timings.

        Returns:
            dict[str, dict[str, float]]: Teacher names mapped to compute, onload, and offload seconds.
        """
        return {
            teacher_name: {
                "compute": timing.compute,
                "onload": timing.onload,
                "offload": timing.offload,
            }
            for teacher_name, timing in self.by_teacher.items()
        }


ModelFactory = Callable[[ResidencyEntry, torch.device, Any], FrozenModel]
PrefetchFn = Callable[[ResidencyEntry], Any]


class ModelResidencyPool:
    """Manage frozen model construction, residency, prefetch, and release.

    Args:
        entries (Sequence[ResidencyEntry]): Frozen model load specifications.
        device (torch.device | str): Compute device. Defaults to the process accelerator.
        enable_prefetch (bool): Whether ``disk`` entries are prepared on a background thread.
        model_factory (ModelFactory | None): Test seam returning a model placed on the target device.
        prefetch_fn (PrefetchFn | None): Test seam performing the background disk preparation.

    Invariants:
        - ``with_model`` is the only way to access a model. It clears its local strong reference and the
          traceback frames of a failing callback before ``gc.collect()`` and ``empty_cache()``, so ``disk``
          weights are released as soon as the callback returns, including when it raises.
        - ``gpu`` entries stay on the compute device across calls; ``cpu`` entries return to CPU after each
          call; ``disk`` entries are dropped and their process groups released after each call.
        - Process groups created while building a ``disk`` model are owned by that entry and destroyed when
          the model is dropped. ``cpu``/``gpu`` entries are built once and keep their groups for process
          lifetime.
        - ``prefetch`` only applies to ``disk`` entries. At most one prefetch may be pending; repeating the
          same index is a no-op, requesting a different index fails fast. Callers must finish with
          ``finish_prefetch()`` (or ``release_all()``) in a ``finally`` block.

    Forbidden:
        - Do not expose the raw model through a context manager: the caller's ``with ... as model`` binding
          outlives the block and defeats ``gc.collect()`` for ``disk`` weights.
        - Do not couple this pool to ``PackSpec`` or ``TrainBatch``.
        - Do not assemble the pool's private fields with ``Cls.__new__`` in tests; inject factories instead.
    """

    def __init__(
        self,
        entries: Sequence[ResidencyEntry],
        *,
        device: torch.device | str = DEVICE,
        enable_prefetch: bool = True,
        model_factory: ModelFactory | None = None,
        prefetch_fn: PrefetchFn | None = None,
    ) -> None:
        self._entries = tuple(entries)
        names = [entry.name for entry in self._entries]
        if len(names) != len(set(names)):
            raise ValueError(f"Residency entry names must be unique: {names}")
        self._device = torch.device(device)
        self._enable_prefetch = enable_prefetch
        self._model_factory = model_factory or self._build_entry_model
        self._prefetch_fn = prefetch_fn
        self._models: list[FrozenModel | None] = [None for _ in self._entries]
        self._entry_process_groups: list[list[Any]] = [[] for _ in self._entries]
        # Frozen weights never change, so FP8 dynamic scales are constant across train steps. Cache them
        # on CPU and reattach after every onload instead of redoing the amax pass each step.
        self._fp8_scale_cache: list[list[tuple[tuple[int, ...], torch.Tensor]] | None] = [None for _ in self._entries]
        # The prefetch protocol allows at most one pending entry. ``prefetch(current)`` followed by
        # ``with_model(current, ..., prefetch_next=next)`` is the only supported scheduling order.
        self._pending_prefetch: tuple[int, Future[Any]] | None = None
        self._prefetch_executor: ThreadPoolExecutor | None = None

        # ``gpu``/``cpu`` entries are built eagerly so a later with_model only pays the device move.
        for index, entry in enumerate(self._entries):
            if entry.residency == "disk":
                continue
            target_device = self._device if entry.residency == "gpu" else torch.device("cpu")
            self._models[index] = self._model_factory(entry, target_device, None)

    @property
    def entries(self) -> tuple[ResidencyEntry, ...]:
        """Return the configured residency entries.

        Returns:
            tuple[ResidencyEntry, ...]: Entries in construction order.
        """
        return self._entries

    def prefetch(self, index: int) -> None:
        """Start preparing a ``disk`` entry on the background thread.

        At most one prefetch may be pending. Repeating the same index is an idempotent no-op; requesting a
        different index while one is pending is an orchestration error and raises immediately.

        Args:
            index (int): Entry index.
        """
        entry = self._entries[index]
        if not self._enable_prefetch or entry.residency != "disk":
            return
        if self._pending_prefetch is not None:
            pending_index, _ = self._pending_prefetch
            if pending_index == index:
                return
            raise RuntimeError(f"Cannot prefetch model {index} while model {pending_index} prefetch is still pending")
        logger.info(f"[ModelResidency] prefetch scheduled: name={entry.name}")
        if self._prefetch_fn is not None:
            future = self._ensure_executor().submit(self._prefetch_fn, entry)
        else:
            # Build the meta shell on the caller thread so process-group creation stays observable here;
            # only the heavy checkpoint CPU preparation runs on the worker thread.
            groups_before = _snapshot_process_groups()
            try:
                shell = build_frozen_model_shell(entry.model_cfg, entry.fsdp_cfg)
            except BaseException:
                _destroy_process_groups(_new_process_groups(groups_before))
                raise
            self._record_process_groups(index, groups_before)
            future = self._ensure_executor().submit(prepare_frozen_model, shell, entry.load_from)
        self._pending_prefetch = (index, future)

    def with_model(
        self,
        index: int,
        fn: Callable[[FrozenModel], T],
        timings: TrainTeacherTimings | None = None,
        *,
        prefetch_next: int | None = None,
    ) -> T:
        """Run ``fn`` with the entry's model loaded and release it afterwards.

        Args:
            index (int): Entry index.
            fn (Callable[[FrozenModel], T]): Callback receiving the ready model. It must not retain the model.
            timings (TrainTeacherTimings | None): Optional accumulator updated with onload, compute, and
                offload seconds.
            prefetch_next (int | None): Next entry to prefetch after this onload. Scheduled outside the
                compute timing window.

        Returns:
            T: The callback's return value.
        """
        entry = self._entries[index]
        entry_timing = timings.by_teacher.setdefault(entry.name, TeacherTiming()) if timings is not None else None
        model: FrozenModel | None = None
        onload_elapsed = 0.0
        compute_elapsed = 0.0

        onload_begin = time.perf_counter()
        try:
            model = self._onload(index)
            model.to_device(self._device)
            self._attach_fp8_scales(model, index)
            # Start the next disk prefetch after this onload and before compute begins, so the scheduling
            # cost stays out of ``timings.compute``.
            if prefetch_next is not None:
                self.prefetch(prefetch_next)
            onload_elapsed = time.perf_counter() - onload_begin
            if timings is not None and entry_timing is not None:
                timings.onload += onload_elapsed
                entry_timing.onload += onload_elapsed

            compute_begin = time.perf_counter()
            result = fn(model)
            _synchronize_device(self._device)
            compute_elapsed = time.perf_counter() - compute_begin
            if timings is not None and entry_timing is not None:
                timings.compute += compute_elapsed
                entry_timing.compute += compute_elapsed
            return result
        except BaseException as exc:
            if entry.residency == "disk":
                # 活跃异常的 traceback 子帧仍持有 model/prepared 张量；先断链，finally 的 gc 才能立即回收。
                _clear_exception_frames(exc)
            raise
        finally:
            offload_begin = time.perf_counter()
            if model is not None and entry.residency == "cpu":
                model.to_device("cpu")
            # 关键：先清掉本栈帧里对模型的最后一个强引用，再 drop/gc/empty_cache，disk 权重才会立即卸载。
            model = None
            if entry.residency == "disk":
                self.drop(index)
                self._release_disk(index)
            elif entry.residency == "cpu":
                _empty_device_cache(self._device)
            # residency == "gpu" stays on the compute device; no offload or cache flush.
            offload_elapsed = time.perf_counter() - offload_begin
            if timings is not None and entry_timing is not None:
                timings.offload += offload_elapsed
                entry_timing.offload += offload_elapsed
            logger.info(
                f"[ModelResidency] lifecycle: name={entry.name}, residency={entry.residency}, "
                f"onload={onload_elapsed:.3f}s, compute={compute_elapsed:.3f}s, offload={offload_elapsed:.3f}s"
            )

    def offload_all_to_cpu(self) -> None:
        """Move every resident model back to CPU and release device cache."""
        for index, model in enumerate(self._models):
            if model is None:
                continue
            if self._entries[index].residency == "disk":
                self.drop(index)
            else:
                model.to_device("cpu")
        _empty_device_cache(self._device)

    def drop(self, index: int) -> None:
        """Clear a resident slot so its next use reloads the model.

        This only clears the pool's slot; the caller must already have dropped any other strong reference
        and is responsible for the following gc/empty_cache release sequence (``with_model`` does both).

        Args:
            index (int): Entry index.
        """
        self._models[index] = None

    def finish_prefetch(self) -> None:
        """Drain a pending prefetch, release its process groups, and stop the
        worker thread."""
        pending = self._pending_prefetch
        self._pending_prefetch = None
        executor = self._prefetch_executor
        self._prefetch_executor = None
        try:
            if pending is not None:
                index, future = pending
                try:
                    if not future.cancel():
                        future.result()
                except Exception as exc:
                    # 未被消费的预取没有调用方可以上抛；记录并回收它拥有的进程组。
                    logger.warning(f"[ModelResidency] discarding failed unconsumed prefetch: index={index}, err={exc}")
                finally:
                    self._release_entry_process_groups(index)
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

    def release_all(self) -> None:
        """Release every resident model, process group, and prefetch worker."""
        self.finish_prefetch()
        for index in range(len(self._entries)):
            self._models[index] = None
        _synchronize_device(self._device)
        gc.collect()
        for index in range(len(self._entries)):
            self._release_entry_process_groups(index)
        self._fp8_scale_cache = [None for _ in self._entries]
        _empty_device_cache(self._device)

    def _release_disk(self, index: int) -> None:
        # 调用前 self._models[index] 与当前栈帧的 model 都必须已置 None。
        _synchronize_device(self._device)
        gc.collect()
        self._release_entry_process_groups(index)
        _empty_device_cache(self._device)
        self._log_released(self._entries[index].name)

    def _log_released(self, name: str) -> None:
        if self._device.type != "cuda" or not hasattr(DEVICE_MODULE, "memory_allocated"):
            return
        logger.info(
            f"[ModelResidency] released: name={name}, "
            f"allocated={DEVICE_MODULE.memory_allocated(self._device) / 1024**3:.2f}GB, "
            f"reserved={DEVICE_MODULE.memory_reserved(self._device) / 1024**3:.2f}GB"
        )
        if hasattr(DEVICE_MODULE, "mem_get_info"):
            device_index = self._device.index if self._device.index is not None else DEVICE_MODULE.current_device()
            free, total = DEVICE_MODULE.mem_get_info(device_index)
            logger.info(
                f"[GPU memory] event=model released, name={name}, device=cuda:{device_index}, "
                f"free={free / 1024**3:.2f}GiB, total={total / 1024**3:.2f}GiB, "
                f"used={(total - free) / 1024**3:.2f}GiB"
            )

    def _onload(self, index: int) -> FrozenModel:
        entry = self._entries[index]
        if entry.residency == "disk":
            model = self._take_prefetch(index)
            if model is None:
                model = self._build_disk_model(index)
            self._models[index] = model
            return model
        model = self._models[index]
        if model is None:
            target_device = self._device if entry.residency == "gpu" else torch.device("cpu")
            model = self._model_factory(entry, target_device, None)
            self._models[index] = model
        return model

    def _build_entry_model(self, entry: ResidencyEntry, target_device: torch.device, prepared: Any) -> FrozenModel:
        # 缓存命中时跳过 amax 预计算，onload 阶段会 reattach 已缓存的 scale。
        precompute_fp8_scales = self._fp8_scale_cache[self._entries.index(entry)] is None
        if prepared is not None:
            shell, tensors = cast(tuple[FrozenModel, Any], prepared)
            return materialize_frozen_model(
                shell,
                tensors,
                precompute_fp8_scales=precompute_fp8_scales,
                device=target_device,
            )
        if entry.residency == "disk":
            return build_frozen_model(
                entry.model_cfg,
                entry.load_from,
                entry.fsdp_cfg,
                target_device=target_device,
                load_device=target_device,
                precompute_fp8_scales=precompute_fp8_scales,
            )
        return build_frozen_model(
            entry.model_cfg,
            entry.load_from,
            entry.fsdp_cfg,
            target_device=target_device,
            precompute_fp8_scales=precompute_fp8_scales,
        )

    def _build_disk_model(self, index: int) -> FrozenModel:
        entry = self._entries[index]
        logger.info(f"[ModelResidency] load start: name={entry.name}, device={self._device}")
        load_begin = time.monotonic()
        groups_before = _snapshot_process_groups()
        try:
            model = self._model_factory(entry, self._device, None)
        except BaseException:
            _destroy_process_groups(_new_process_groups(groups_before))
            raise
        self._record_process_groups(index, groups_before)
        logger.info(f"[ModelResidency] load finished: name={entry.name}, elapsed={time.monotonic() - load_begin:.3f}s")
        return model

    def _take_prefetch(self, index: int) -> FrozenModel | None:
        if self._pending_prefetch is None:
            return None
        pending_index, future = self._pending_prefetch
        if pending_index != index:
            raise RuntimeError(f"Model prefetch order mismatch: expected {pending_index}, got {index}")
        self._pending_prefetch = None
        entry = self._entries[index]
        wait_begin = time.monotonic()
        # materialize（FP8 handler/reduce mesh）期间新建的进程组在本函数返回后归本 entry 所有。
        groups_before = _snapshot_process_groups()
        model: FrozenModel | None = None
        try:
            prepared = future.result()
            model = self._model_factory(entry, self._device, prepared)
        except NotImplementedError:
            logger.info(
                f"[ModelResidency] prefetch unavailable, falling back to direct load: name={entry.name}, "
                f"wait={time.monotonic() - wait_begin:.3f}s"
            )
        finally:
            self._entry_process_groups[index].extend(_new_process_groups(groups_before))
            if model is None:
                self._release_entry_process_groups(index)
        if model is not None:
            logger.info(
                f"[ModelResidency] prefetch ready: name={entry.name}, wait={time.monotonic() - wait_begin:.3f}s"
            )
        return model

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._prefetch_executor is None:
            self._prefetch_executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="model-residency-prefetch",
            )
        return self._prefetch_executor

    def _record_process_groups(self, index: int, before: tuple[Any, ...]) -> None:
        groups = _new_process_groups(before)
        if self._entry_process_groups[index]:
            _destroy_process_groups(groups)
            raise RuntimeError(f"Model {index} still owns process groups from a previous build")
        self._entry_process_groups[index] = groups

    def _release_entry_process_groups(self, index: int) -> None:
        groups = self._entry_process_groups[index]
        self._entry_process_groups[index] = []
        _destroy_process_groups(groups)

    def _attach_fp8_scales(self, model: FrozenModel, index: int) -> None:
        # ``parameters()`` follows module registration order, which stays stable across ``to_device``
        # round-trips, so cache indices line up.
        if not isinstance(model, (BaseComposeModel, XtunerBaseModel)):
            return
        target = model.language_model if isinstance(model, BaseComposeModel) else model
        tensors = []
        for param in target.parameters():
            tensor = param._local_tensor if isinstance(param, DTensor) else param
            if hasattr(tensor, "_precomputed_scale"):
                tensors.append(tensor)
        if not tensors:
            return
        if all(tensor._precomputed_scale is not None for tensor in tensors):
            # Freshly built models already carry scales from the build path: snapshot them into the cache
            # if not cached yet.
            if self._fp8_scale_cache[index] is None:
                self._fp8_scale_cache[index] = [
                    (tuple(tensor.shape), tensor._precomputed_scale.detach().to("cpu", copy=True))
                    for tensor in tensors
                ]
            return
        cached = self._fp8_scale_cache[index]
        if (
            cached is not None
            and len(cached) == len(tensors)
            and all(tuple(tensor.shape) == shape for tensor, (shape, _) in zip(tensors, cached, strict=True))
        ):
            for tensor, (_, scale) in zip(tensors, cached, strict=True):
                tensor._precomputed_scale = scale.to(self._device)
            return
        # Should not happen in normal flows (either the build path computed the scales or a valid cache
        # serves them); this is a safety fallback, so log loudly whenever the amax pass has to run here.
        logger.warning(f"[ModelResidency] FP8 scale cache miss, recomputing amax: name={self._entries[index].name}")
        _precompute_float8_dynamic_scale(model)
        if all(tensor._precomputed_scale is not None for tensor in tensors):
            self._fp8_scale_cache[index] = [
                (tuple(tensor.shape), tensor._precomputed_scale.detach().to("cpu", copy=True)) for tensor in tensors
            ]


_DIST_WORLD: Any | None
try:
    from torch.distributed.distributed_c10d import _world as _DIST_WORLD
except ImportError:  # pragma: no cover - depends on the installed PyTorch internals
    _DIST_WORLD = None


def _registered_process_groups() -> tuple[Any, ...]:
    """Return PyTorch's registered process groups behind one guarded private
    seam."""
    if not dist.is_available() or not dist.is_initialized():
        return ()
    pg_map = getattr(_DIST_WORLD, "pg_map", None)
    if pg_map is None:
        raise RuntimeError(
            "Dynamic disk model loading requires PyTorch's internal process-group registry, "
            "but distributed_c10d._world.pg_map is unavailable in this PyTorch version."
        )
    return tuple(pg_map)


def _snapshot_process_groups() -> tuple[Any, ...]:
    """Return process groups registered in this worker, in creation order."""
    # PyTorch has no public process-group enumeration API. DeviceMesh uses this registry internally, so
    # taking an identity snapshot around model construction lets a model release only the groups it owns.
    return _registered_process_groups()


def _new_process_groups(before: tuple[Any, ...]) -> list[Any]:
    before_ids = {id(group) for group in before}
    world_group = dist.group.WORLD if dist.is_available() and dist.is_initialized() else None
    return [group for group in _snapshot_process_groups() if id(group) not in before_ids and group is not world_group]


def _destroy_process_groups(groups: list[Any]) -> None:
    # Every rank builds and drops models in the same order. Preserve the registry's creation order so
    # NCCL communicators are destroyed in the same order on every rank.
    for group in groups:
        dist.destroy_process_group(group)


def _clear_exception_frames(exc: BaseException) -> None:
    """Release local tensor references held by unwound traceback frames."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        current = current.__cause__ or current.__context__


def _synchronize_device(device: torch.device) -> None:
    if device.type in ("cpu", "meta"):
        return
    if str(DEVICE) == device.type and hasattr(DEVICE_MODULE, "synchronize"):
        DEVICE_MODULE.synchronize()


def _empty_device_cache(device: torch.device) -> None:
    if device.type in ("cpu", "meta"):
        return
    if str(DEVICE) == device.type and hasattr(DEVICE_MODULE, "empty_cache"):
        DEVICE_MODULE.empty_cache()
