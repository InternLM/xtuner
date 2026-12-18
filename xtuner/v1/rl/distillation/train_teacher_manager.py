from __future__ import annotations

import gc
import math
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Iterator, Mapping, Sequence, cast

import torch
import torch.distributed as dist
from torch.distributed._tensor import DTensor

from xtuner.v1.data_proto.rl_data import MM_PIXEL_FIELDS
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.loss import LogProbConfig, LogProbContext, TopKLogProbConfig, TopKLogProbContext
from xtuner.v1.loss.utils import sp_gather, sp_split
from xtuner.v1.model.base import BaseModel as XtunerBaseModel
from xtuner.v1.model.base import TransformerConfig
from xtuner.v1.model.compose.base import BaseComposeConfig, BaseComposeModel
from xtuner.v1.profiler import profiling_time
from xtuner.v1.rl.model_utils import (
    FrozenModel,
    _precompute_float8_dynamic_scale,
    build_frozen_model,
    build_frozen_model_shell,
    materialize_frozen_model,
    prepare_frozen_model,
)
from xtuner.v1.utils import get_device, get_logger, get_torch_device_module

from .config import TrainTeacherManagerConfig


_DIST_WORLD: Any | None
try:
    from torch.distributed.distributed_c10d import _world as _DIST_WORLD
except ImportError:  # pragma: no cover - depends on the installed PyTorch internals
    _DIST_WORLD = None


if TYPE_CHECKING:
    from xtuner.v1.rl.loss.base_loss import BaseRLLossContext
    from xtuner.v1.rl.trainer.train_batch import FullPack, TrainBatch


DEVICE = get_device()
DEVICE_MODULE = get_torch_device_module()
logger = get_logger()

_MIN_DUMMY_LENGTH = 128
_DUMMY_TOKENS_PER_SP_RANK = 8


def _registered_process_groups() -> tuple[Any, ...]:
    """Return PyTorch's registered process groups behind one guarded private
    seam."""
    if not dist.is_available() or not dist.is_initialized():
        return ()
    pg_map = getattr(_DIST_WORLD, "pg_map", None)
    if pg_map is None:
        raise RuntimeError(
            "Dynamic disk Teacher loading requires PyTorch's internal process-group registry, "
            "but distributed_c10d._world.pg_map is unavailable in this PyTorch version."
        )
    return tuple(pg_map)


def _global_rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def _sp_local_rank(sp_mesh: Any) -> int:
    if sp_mesh is None or sp_mesh.size() <= 1:
        return 0
    get_local_rank = getattr(sp_mesh, "get_local_rank", None)
    return int(get_local_rank()) if callable(get_local_rank) else 0


def _profile_teacher_names() -> set[str] | None:
    raw = os.environ.get("PROFILE_TEACHER_NAMES", "").strip()
    if not raw:
        return None
    return {name.strip() for name in raw.split(",") if name.strip()} or None


def _profile_teacher_max_packs() -> int:
    raw = os.environ.get("PROFILE_TEACHER_MAX_PACKS", "").strip()
    return int(raw) if raw else 1


@dataclass
class _TeacherTraceStats:
    real_packs: int = 0
    dummy_packs: int = 0
    real_lens: list[int] = field(default_factory=list)
    target_lens: list[int] = field(default_factory=list)
    dummy_len: int = 0
    mm_patches: int = 0
    load_s: float = 0.0
    materialize_s: float = 0.0
    resolve_mm_s: float = 0.0
    h2d_split_s: float = 0.0
    real_fwd_s: float = 0.0
    dummy_fwd_s: float = 0.0
    gather_s: float = 0.0


@dataclass
class TeacherTiming:
    """Wall-clock seconds spent in one frozen Teacher lifecycle."""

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


@dataclass
class TrainTeacherPack:
    """A Teacher-specific logical pack and its source sample metadata."""

    seq_ctx: SequenceContext
    shifted_labels: torch.Tensor
    sample_indices: tuple[int, ...]
    sample_lengths: tuple[int, ...]


class TrainTeacherManager:
    """Execute training-side Teachers in one TrainingWorker process.

    The manager owns Teacher model construction, Teacher-grouped logical-pack execution, CPU/device residency, and
    output scattering. The caller remains responsible for swapping the Actor and optimizer around the Teacher phase.
    """

    def __init__(self, config: TrainTeacherManagerConfig, *, chunk_size: int | None) -> None:
        self.target_config = config.target_config
        mode = "chunk" if chunk_size is not None else "eager"
        self.logprob_config = LogProbConfig(chunk_size=chunk_size, mode=mode)
        self.topk_logprob_config: TopKLogProbConfig | None = None
        if self.target_config.uses_topk_targets:
            self.topk_logprob_config = TopKLogProbConfig(
                top_k=cast(int, self.target_config.top_k),
                chunk_size=chunk_size,
                mode=mode,
            )

        self._teacher_configs = config.teachers
        self._prefetch_enabled = config.prefetch
        self._teacher_mesh_generation = 0
        self._teachers: list[FrozenModel | None] = []
        for teacher_index, teacher_config in enumerate(config.teachers):
            if teacher_config.residency == "disk":
                self._teachers.append(None)
                continue
            teacher = build_frozen_model(
                self._teacher_build_model_cfg(teacher_index),
                teacher_config.model_path,
                teacher_config.fsdp_cfg,
            )
            self._teachers.append(teacher)

        self._teacher_is_composed = [
            isinstance(teacher.model_cfg, BaseComposeConfig)
            and not getattr(teacher.model_cfg, "only_llm_forward", False)
            for teacher in config.teachers
        ]
        self._teacher_index_by_name = {
            teacher_config.name: teacher_index for teacher_index, teacher_config in enumerate(config.teachers)
        }
        self._teacher_names = [teacher_config.name for teacher_config in config.teachers]
        self._teacher_process_groups: list[list[Any]] = [[] for _ in config.teachers]
        # Frozen Teacher weights never change, so their FP8 dynamic scales are
        # constant across train steps. Cache them on CPU and reattach after
        # every onload instead of redoing the full amax pass each step.
        self._fp8_scale_cache: list[list[tuple[tuple[int, ...], torch.Tensor]] | None] = [
            None for _ in config.teachers
        ]
        self._prefetch_executor: ThreadPoolExecutor | None = None
        self._prefetch_future: Future[tuple[FrozenModel, Any]] | None = None
        self._prefetch_teacher_index: int | None = None

    @staticmethod
    def resolve_profile_dir(rollout_step: int, default_home: Path) -> Path | None:
        """Resolve the Teacher profiling directory for ``rollout_step`` from
        ``PROFILE_TEACHER_STEPS`` and optional ``PROFILE_TEACHER_DIR``."""
        raw_steps = os.environ.get("PROFILE_TEACHER_STEPS", "").strip()
        if not raw_steps:
            return None
        steps = {int(step.strip()) for step in raw_steps.split(",") if step.strip()}
        if rollout_step not in steps:
            return None
        raw_dir = os.environ.get("PROFILE_TEACHER_DIR", "").strip()
        base_dir = Path(raw_dir) if raw_dir else default_home / "profiling_time" / "teacher_stage"
        return base_dir / f"rollout-step-{rollout_step}"

    @property
    def teacher_count(self) -> int:
        """Return the number of configured training Teachers."""
        return len(self._teacher_configs)

    def _resolve_teacher_pack_length(
        self,
        teacher_index: int,
        *,
        real_len: int | None,
        sp_mesh: Any,
        pack_max_length: int | None,
    ) -> int | None:
        model_cfg = self._teacher_configs[teacher_index].model_cfg
        text_cfg = model_cfg.text_config if isinstance(model_cfg, BaseComposeConfig) else model_cfg
        sp_size = sp_mesh.size() if sp_mesh is not None and sp_mesh.size() > 1 else 1
        required_length = 1
        if sp_size > 1:
            linear_attn = getattr(text_cfg, "linear_attention", None)
            min_local_len = getattr(linear_attn, "min_sp_local_length", 1)
            if type(min_local_len) is not int or min_local_len < 1:
                raise ValueError(
                    f"Teacher {self._teacher_names[teacher_index]!r} has invalid min_sp_local_length={min_local_len!r}."
                )
            if pack_max_length is not None and math.ceil(pack_max_length / sp_size) < min_local_len:
                raise ValueError(
                    f"Teacher {self._teacher_names[teacher_index]!r} requires local SP length >= {min_local_len} "
                    f"(sp_size={sp_size}), but pack_max_length={pack_max_length} yields "
                    f"{math.ceil(pack_max_length / sp_size)}."
                )
            required_length = sp_size * min_local_len
        if getattr(text_cfg, "dispatcher", None) == "agrs":
            return None if real_len is not None else (pack_max_length or required_length)
        base_length = (
            max(real_len, required_length)
            if real_len is not None
            else max(required_length, sp_size * _DUMMY_TOKENS_PER_SP_RANK, _MIN_DUMMY_LENGTH)
        )
        return min(base_length, pack_max_length) if pack_max_length is not None else base_length

    def _teacher_build_model_cfg(self, teacher_index: int) -> Any:
        """Return a model_cfg copy with a unique mesh_prefix for this build.

        PyTorch's global ``_mesh_resources`` indexes sub-meshes by ``mesh_dim_names``.
        Giving each Teacher build its own ``mesh_prefix`` prevents concurrently-alive
        Teachers (during prefetch) or the Student Actor from sharing ``_mesh_resources``
        entries and binding FSDP parameters to another model's soon-to-be-destroyed
        process groups.
        """
        model_cfg = self._teacher_configs[teacher_index].model_cfg
        generation = getattr(self, "_teacher_mesh_generation", 0) + 1
        self._teacher_mesh_generation = generation
        prefix = f"teacher_{teacher_index}_g{generation}"
        if isinstance(model_cfg, BaseComposeConfig):
            text_cfg = model_cfg.text_config
            if isinstance(text_cfg, TransformerConfig):
                return model_cfg.model_copy(
                    update={"text_config": text_cfg.model_copy(update={"mesh_prefix": prefix})}
                )
            return model_cfg
        if isinstance(model_cfg, TransformerConfig):
            return model_cfg.model_copy(update={"mesh_prefix": prefix})
        return model_cfg

    def _build_disk_teacher(self, teacher_index: int, device: torch.device | str) -> FrozenModel:
        teacher_config = self._teacher_configs[teacher_index]
        fsdp_cfg = teacher_config.fsdp_cfg
        logger.info(f"[TrainTeacher] load start: teacher={teacher_config.name}, device={device}")
        load_begin = time.monotonic()
        process_groups_before = self._snapshot_process_groups()
        try:
            teacher = build_frozen_model(
                self._teacher_build_model_cfg(teacher_index),
                teacher_config.model_path,
                fsdp_cfg,
                target_device=device,
                load_device=device,
                # Skip the in-build amax pass when cached scales are available;
                # ``_onload_fp8_scales`` reattaches them after this build.
                precompute_fp8_scales=self._fp8_scale_cache[teacher_index] is None,
            )
        except BaseException:
            self._destroy_process_groups(self._new_process_groups(process_groups_before))
            raise
        self._record_process_groups(teacher_index, process_groups_before)
        logger.info(
            f"[TrainTeacher] load finished: teacher={teacher_config.name}, device={device}, "
            f"elapsed={time.monotonic() - load_begin:.3f}s"
        )
        return teacher

    def _start_teacher_prefetch(self, teacher_index: int) -> None:
        """Prefetch one known-to-be-used disk Teacher."""
        if not self._prefetch_enabled or self._prefetch_executor is None or self._prefetch_future is not None:
            return
        teacher_config = self._teacher_configs[teacher_index]
        if teacher_config.residency != "disk":
            return
        self._prefetch_teacher_index = teacher_index
        logger.info(f"[TrainTeacher] prefetch scheduled: teacher={self._teacher_names[teacher_index]}")
        fsdp_cfg = teacher_config.fsdp_cfg
        process_groups_before = self._snapshot_process_groups()
        try:
            model = build_frozen_model_shell(self._teacher_build_model_cfg(teacher_index), fsdp_cfg)
        except BaseException:
            self._destroy_process_groups(self._new_process_groups(process_groups_before))
            raise
        self._record_process_groups(teacher_index, process_groups_before)
        self._prefetch_future = self._prefetch_executor.submit(prepare_frozen_model, model, teacher_config.model_path)

    def _take_teacher_prefetch(self, teacher_index: int) -> FrozenModel | None:
        if self._prefetch_future is None:
            return None
        if self._prefetch_teacher_index != teacher_index:
            raise RuntimeError(
                f"Teacher prefetch order mismatch: expected {self._prefetch_teacher_index}, got {teacher_index}"
            )
        future = self._prefetch_future
        self._prefetch_future = None
        self._prefetch_teacher_index = None
        teacher_name = self._teacher_names[teacher_index]
        wait_begin = time.monotonic()
        groups_before_materialize = self._snapshot_process_groups()
        teacher: FrozenModel | None = None
        try:
            model, prepared = future.result()
            teacher = materialize_frozen_model(
                model,
                prepared,
                precompute_fp8_scales=self._fp8_scale_cache[teacher_index] is None,
            )
        except NotImplementedError:
            logger.info(
                f"[TrainTeacher] prefetch unavailable, falling back to GPU load: teacher={teacher_name}, "
                f"wait={time.monotonic() - wait_begin:.3f}s"
            )
        finally:
            # Fold process groups created by materialize (FP8 handler setup)
            # into this teacher's ownership; release all of them when the
            # prefetch failed or fell back.
            self._teacher_process_groups[teacher_index].extend(self._new_process_groups(groups_before_materialize))
            if teacher is None:
                self._release_teacher_process_groups(teacher_index)
        if teacher is None:
            return None
        logger.info(
            f"[TrainTeacher] prefetch ready: teacher={teacher_name}, wait={time.monotonic() - wait_begin:.3f}s"
        )
        return teacher

    def _finish_teacher_prefetch(self) -> None:
        future = self._prefetch_future
        teacher_index = self._prefetch_teacher_index
        self._prefetch_future = None
        self._prefetch_teacher_index = None
        if future is not None:
            try:
                future.result()
            except Exception:
                pass
            if teacher_index is not None:
                self._release_teacher_process_groups(teacher_index)
        if self._prefetch_executor is not None:
            self._prefetch_executor.shutdown(wait=True)
            self._prefetch_executor = None

    @torch.no_grad()
    def compute_teacher_outputs_for_batch(
        self,
        *,
        batch: TrainBatch,
        pack_indices: Sequence[Sequence[int]],
        loss_ctx_by_pack: dict[tuple[int, ...], BaseRLLossContext],
        build_loss_ctx: Callable[[FullPack], BaseRLLossContext],
        sp_mesh=None,
        pack_max_length: int,
        profile_dir: Path | None = None,
    ) -> TrainTeacherTimings:
        """Scan original training packs, regroup samples by Teacher, and fill
        loss contexts."""
        from xtuner.v1.rl.trainer.pack import get_lpt_pack_infos

        # Step 1: 扫描原始 pack,记录原始 pack 与 Teacher repack 的对应关系,
        # Teacher 输出通过该映射 scatter 回原始 pack。
        # teacher_sample_indices: teacher_index -> sample ids belonging to it.
        teacher_sample_indices: dict[int, list[int]] = {}
        # sample_lengths: sample id -> its token length in the original pack.
        sample_lengths: dict[int, int] = {}
        # sample_locations: sample id -> (original pack sample ids, start, end
        # token offsets) for scattering outputs back.
        sample_locations: dict[int, tuple[tuple[int, ...], int, int]] = {}

        # Step 1 only reads CPU teacher_indices and lengths; materialize directly
        # without resolving pixel_values or rollout_routed_experts ObjectRefs.
        for indices in pack_indices:
            full_pack = batch.materialize(tuple(indices))
            loss_ctx_by_pack[full_pack.indices] = build_loss_ctx(full_pack)
            teacher_indices = full_pack.full_data["teacher_indices"]
            offset = 0
            for sample_index, sample_length in zip(full_pack.indices, full_pack.lengths):
                sample_teacher_indices = teacher_indices[..., offset : offset + sample_length]
                if sample_teacher_indices.numel() == 0 or not bool(
                    torch.all(sample_teacher_indices == sample_teacher_indices[..., :1])
                ):
                    raise ValueError("Each sample must have one uniform training Teacher index")
                teacher_index = int(sample_teacher_indices.flatten()[0])
                teacher_sample_indices.setdefault(teacher_index, []).append(sample_index)
                sample_lengths[sample_index] = sample_length
                sample_locations[sample_index] = (
                    full_pack.indices,
                    offset,
                    offset + sample_length,
                )
                offset += sample_length

        # Step 2: 按 Teacher 分组,把各 Teacher 的样本用 LPT 重新装箱成轻量逻辑
        # pack 构造器;延迟到 Step 3 逐 chunk 物化并按需解析视觉 ref,避免整批 CPU
        # 像素张量同时常驻。
        def _materialize_teacher_pack(
            chunk_indices: tuple[int, ...],
            *,
            teacher_index: int,
        ) -> TrainTeacherPack:
            real_len = sum(sample_lengths[i] for i in chunk_indices)
            pad_to = self._resolve_teacher_pack_length(
                teacher_index,
                real_len=real_len,
                sp_mesh=sp_mesh,
                pack_max_length=pack_max_length,
            )
            full_pack = batch.materialize(chunk_indices, pad_to=pad_to)
            data = full_pack.full_data
            return TrainTeacherPack(
                seq_ctx=data["seq_ctx"],
                shifted_labels=data["shifted_labels"],
                sample_indices=full_pack.indices,
                sample_lengths=full_pack.lengths,
            )

        teacher_packs: dict[int, list[Callable[[], TrainTeacherPack]]] = {}
        for teacher_index in range(self.teacher_count):
            indices = teacher_sample_indices.get(teacher_index, [])
            lengths = [sample_lengths[index] for index in indices]
            logical_chunks = get_lpt_pack_infos(
                indices,
                lengths,
                pack_max_length,
                num_bins=1,
                dp_size=1,
            )
            teacher_packs[teacher_index] = [
                partial(_materialize_teacher_pack, tuple(chunk_indices), teacher_index=teacher_index)
                for chunk_indices in logical_chunks
                if chunk_indices
            ]

        # Step 3: 按 Teacher 依次前向,并把输出 scatter 回原始 pack 的 loss ctx。
        return self.compute_teacher_outputs_grouped(
            teacher_packs,
            loss_ctx_by_pack,
            sample_locations,
            sp_mesh=sp_mesh,
            pack_max_length=pack_max_length,
            **({"profile_dir": profile_dir} if profile_dir is not None else {}),
        )

    @torch.no_grad()
    def compute_teacher_outputs_grouped(
        self,
        teacher_packs: Mapping[int, Sequence[TrainTeacherPack | Callable[[], TrainTeacherPack]]],
        loss_ctx_by_pack: dict[tuple[int, ...], BaseRLLossContext],
        sample_locations: dict[int, tuple[tuple[int, ...], int, int]],
        *,
        sp_mesh=None,
        pack_max_length: int | None = None,
        profile_dir: Path | None = None,
    ) -> TrainTeacherTimings:
        """Run Teacher-specific logical packs and scatter results to source
        packs.

        The data flow has four stages:

        1. ``teacher_packs`` contains logical packs grouped by Teacher on the
           current rank; these are the only packs sent through Teacher forward.
        2. SP-local Teacher outputs are gathered back to global sequence order.
        3. Each sample's ``(original_pack_id, start, end)`` location maps the
           logical-pack output back to its original training pack.
        4. The global result is split again and stored in the original pack's
           loss context for the Actor update.
        """
        # 为每个原始 pack 预分配输出缓冲区;top-k 模式额外分配 target_token_ids。
        sp_enabled = sp_mesh is not None and sp_mesh.size() > 1
        uses_topk = self.target_config.uses_topk_targets
        output_buffers: dict[tuple[int, ...], dict[str, torch.Tensor | None]] = {}
        for original_pack_id, ctx in loss_ctx_by_pack.items():
            labels = cast(Any, ctx.loss_kwargs).shifted_labels
            global_shape = (labels.shape[0], labels.shape[1])
            if sp_enabled:
                if pack_max_length is None:
                    raise ValueError("pack_max_length is required for grouped Teacher outputs with SP")
                global_shape = (labels.shape[0], pack_max_length)
            if uses_topk:
                teacher_logprobs = torch.zeros(
                    (*global_shape, cast(int, self.target_config.top_k)),
                    dtype=torch.float32,
                    device=DEVICE,
                )
            else:
                teacher_logprobs = torch.zeros(
                    global_shape,
                    dtype=torch.float32,
                    device=DEVICE,
                )
            target_ids_buffer = None
            if uses_topk:
                target_ids_buffer = torch.zeros(
                    (*global_shape, cast(int, self.target_config.top_k)),
                    dtype=torch.long,
                    device=DEVICE,
                )
            output_buffers[original_pack_id] = {
                "teacher_logprobs": teacher_logprobs,
                "target_token_ids": target_ids_buffer,
            }

        # 全局判定本次 batch 命中了哪些 Teacher,跳过未命中的:未命中
        # (空 pack)的 Teacher 不 prefetch,否则其 future 无人消费,直到
        # 末尾清理前训练会表现为挂住。
        active_teacher_indices: list[int] = []
        active_pack_counts: dict[int, int] = {}
        for teacher_index in range(self.teacher_count):
            global_pack_count = self._global_max_count(len(teacher_packs.get(teacher_index, [])))
            if global_pack_count > 0:
                active_teacher_indices.append(teacher_index)
                active_pack_counts[teacher_index] = global_pack_count

        active_dummy_lengths: dict[int, int] = {}
        for teacher_index in active_teacher_indices:
            dummy_length = self._resolve_teacher_pack_length(
                teacher_index,
                real_len=None,
                sp_mesh=sp_mesh,
                pack_max_length=pack_max_length,
            )
            assert dummy_length is not None
            active_dummy_lengths[teacher_index] = dummy_length

        profile_names = _profile_teacher_names() if profile_dir is not None else None
        max_profile_packs = _profile_teacher_max_packs() if profile_dir is not None else 0
        timings = TrainTeacherTimings()
        try:
            if (
                self._prefetch_enabled
                and any(teacher_config.residency == "disk" for teacher_config in self._teacher_configs)
                and active_teacher_indices
            ):
                self._prefetch_executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="train-teacher-prefetch",
                )
                self._start_teacher_prefetch(active_teacher_indices[0])

            for active_pos, teacher_index in enumerate(active_teacher_indices):
                teacher_name = self._teacher_names[teacher_index]
                next_teacher_index = (
                    active_teacher_indices[active_pos + 1] if active_pos + 1 < len(active_teacher_indices) else None
                )
                teacher_local_packs = teacher_packs.get(teacher_index, [])
                num_local_packs = active_pack_counts[teacher_index]
                is_composed = self._teacher_is_composed[teacher_index]
                teacher: FrozenModel | None = None
                trace_stats = _TeacherTraceStats()
                try:
                    with self._teacher_on_device(
                        teacher_index,
                        timings,
                        teacher_name,
                        prefetch_next_teacher_index=next_teacher_index,
                    ) as teacher:
                        teacher_timing = timings.by_teacher.get(teacher_name)
                        trace_stats.load_s = teacher_timing.onload if teacher_timing is not None else 0.0

                        def _run_pack_range(start_idx: int, end_idx: int) -> None:
                            for local_pack_index in range(start_idx, end_idx):
                                pack_entry = (
                                    teacher_local_packs[local_pack_index]
                                    if local_pack_index < len(teacher_local_packs)
                                    else None
                                )
                                self._run_teacher_pack(
                                    teacher,
                                    pack_entry,
                                    teacher_name=teacher_name,
                                    is_composed=is_composed,
                                    uses_topk=uses_topk,
                                    sp_mesh=sp_mesh,
                                    sp_enabled=sp_enabled,
                                    dummy_length=active_dummy_lengths[teacher_index],
                                    output_buffers=output_buffers,
                                    sample_locations=sample_locations,
                                    trace_stats=trace_stats,
                                )

                        if profile_dir is not None and (profile_names is None or teacher_name in profile_names):
                            profiled_packs = (
                                min(max_profile_packs, num_local_packs) if max_profile_packs > 0 else num_local_packs
                            )
                            with profiling_time(profile_dir / teacher_name):
                                _run_pack_range(0, profiled_packs)
                            if profiled_packs < num_local_packs:
                                _run_pack_range(profiled_packs, num_local_packs)
                        else:
                            _run_pack_range(0, num_local_packs)
                        if _sp_local_rank(sp_mesh) == 0:
                            logger.info(
                                f"[TrainTeacherTrace] rank={_global_rank()} teacher={teacher_name} "
                                f"real_packs={trace_stats.real_packs} dummy_packs={trace_stats.dummy_packs} "
                                f"real_tokens={sum(trace_stats.real_lens)} real_lens={trace_stats.real_lens} "
                                f"target_lens={trace_stats.target_lens} dummy_len={trace_stats.dummy_len} "
                                f"mm_patches={trace_stats.mm_patches} "
                                f"load_s={trace_stats.load_s:.3f} materialize_s={trace_stats.materialize_s:.3f} "
                                f"resolve_mm_s={trace_stats.resolve_mm_s:.3f} h2d_split_s={trace_stats.h2d_split_s:.3f} "
                                f"real_fwd_s={trace_stats.real_fwd_s:.3f} dummy_fwd_s={trace_stats.dummy_fwd_s:.3f} "
                                f"gather_s={trace_stats.gather_s:.3f}"
                            )
                finally:
                    teacher = None
                    if self._teacher_configs[teacher_index].residency == "disk":
                        # This runs after the ``with`` statement has released
                        # its caller-side Teacher reference.  Logging inside
                        # _teacher_on_device() would sample memory too early.
                        self._collect_and_log_release(teacher_name)
        finally:
            self._finish_teacher_prefetch()
            for original_pack_id, ctx in loss_ctx_by_pack.items():
                loss_kwargs = cast(Any, ctx.loss_kwargs)
                buffer = output_buffers[original_pack_id]
                teacher_logprobs = cast(torch.Tensor, buffer["teacher_logprobs"])
                loss_kwargs.teacher_logprobs = (
                    sp_split(
                        teacher_logprobs,
                        sp_mesh,
                        split_dim=1,
                        padding_value=0.0,
                    )
                    if sp_enabled
                    else teacher_logprobs
                )
                target_ids_buffer = cast(torch.Tensor | None, buffer["target_token_ids"])
                if target_ids_buffer is not None:
                    loss_kwargs.target_token_ids = (
                        sp_split(
                            target_ids_buffer,
                            sp_mesh,
                            split_dim=1,
                            padding_value=0,
                        )
                        if sp_enabled
                        else target_ids_buffer
                    )
            self.offload_all_to_cpu()
        return timings

    def _run_teacher_pack(
        self,
        teacher: FrozenModel,
        pack_entry: TrainTeacherPack | Callable[[], TrainTeacherPack] | None,
        *,
        teacher_name: str,
        is_composed: bool,
        uses_topk: bool,
        sp_mesh: Any,
        sp_enabled: bool,
        dummy_length: int,
        output_buffers: dict[tuple[int, ...], dict[str, torch.Tensor | None]],
        sample_locations: dict[int, tuple[tuple[int, ...], int, int]],
        trace_stats: _TeacherTraceStats | None = None,
    ) -> None:
        from xtuner.v1.rl.trainer.train_batch import resolve_mm_inputs

        teacher_local_pack: TrainTeacherPack | None = None
        if pack_entry is not None:
            t0 = time.perf_counter()
            with torch.profiler.record_function(f"teacher.{teacher_name}.materialize"):
                local_pack = pack_entry() if callable(pack_entry) else pack_entry
            if trace_stats is not None:
                trace_stats.materialize_s += time.perf_counter() - t0
            teacher_local_pack = local_pack
            # Only one logical chunk is materialized and resident at a time.
            input_ids = local_pack.seq_ctx.input_ids
            if input_ids is None:
                raise RuntimeError("Teacher logical pack must contain input_ids")
            global_length = input_ids.shape[1]
            if trace_stats is not None:
                trace_stats.real_packs += 1
                trace_stats.real_lens.append(sum(local_pack.sample_lengths))
                trace_stats.target_lens.append(global_length)
            if not is_composed and any(
                getattr(local_pack.seq_ctx, field, None) is not None for field in MM_PIXEL_FIELDS
            ):
                raise ValueError(
                    f"Plain-text Teacher {teacher_name!r} received multimodal pixel inputs "
                    f"for samples {local_pack.sample_indices}; check data_source_teacher_map "
                    f"or configure a composed VLM Teacher."
                )
            # Construct Teacher context before device transfer / SP split:
            # clears rollout_routed_experts for all Teachers and drops visual
            # fields for plain-text Teachers so unused refs are never resolved.
            seq_ctx = self.construct_teacher_seq_ctx(
                local_pack.seq_ctx,
                is_composed=is_composed,
            )
            if is_composed:
                t0 = time.perf_counter()
                with torch.profiler.record_function(f"teacher.{teacher_name}.resolve_mm_inputs"):
                    resolve_mm_inputs(seq_ctx, sp_mesh=sp_mesh if sp_enabled else None)
                if trace_stats is not None:
                    trace_stats.resolve_mm_s += time.perf_counter() - t0
                    for field_name in MM_PIXEL_FIELDS:
                        val = getattr(seq_ctx, field_name, None)
                        if isinstance(val, torch.Tensor) and val.ndim > 0:
                            trace_stats.mm_patches += int(val.shape[0])
            t0 = time.perf_counter()
            with torch.profiler.record_function(f"teacher.{teacher_name}.h2d_split"):
                seq_ctx = seq_ctx.to(DEVICE)
                if sp_enabled:
                    seq_ctx = seq_ctx.split(sequence_parallel_mesh=sp_mesh)
            if trace_stats is not None:
                trace_stats.h2d_split_s += time.perf_counter() - t0
            shifted_labels = local_pack.shifted_labels
        else:
            if trace_stats is not None:
                trace_stats.dummy_packs += 1
                trace_stats.dummy_len = dummy_length
            dummy_input_ids = cast(
                torch.LongTensor,
                torch.zeros((1, dummy_length), dtype=torch.long, device=DEVICE),
            )
            seq_ctx = SequenceContext.from_input_ids(
                (dummy_input_ids,),
                device=DEVICE,
            )
            if sp_enabled:
                seq_ctx = seq_ctx.split(sequence_parallel_mesh=sp_mesh)
            shifted_labels = torch.full((1, dummy_length), -100, dtype=torch.long, device=DEVICE)

        loss_ctx: LogProbContext | TopKLogProbContext | None
        if uses_topk:
            loss_ctx = cast(TopKLogProbConfig, self.topk_logprob_config).build(data={})
        else:
            loss_ctx = self.logprob_config.build(
                data={"shifted_labels": shifted_labels},
                sp_mesh=sp_mesh,
                device=DEVICE,
            )
            assert loss_ctx is not None

        if teacher_local_pack is None:
            t0 = time.perf_counter()
            with torch.profiler.record_function(f"teacher.{teacher_name}.dummy_forward"):
                teacher(
                    seq_ctx=seq_ctx,
                    loss_ctx={"lm": loss_ctx},
                )
            if trace_stats is not None:
                trace_stats.dummy_fwd_s += time.perf_counter() - t0
            return

        t0 = time.perf_counter()
        with torch.profiler.record_function(f"teacher.{teacher_name}.forward"):
            output = teacher(
                seq_ctx=seq_ctx,
                loss_ctx={"lm": loss_ctx},
            )
        if trace_stats is not None:
            trace_stats.real_fwd_s += time.perf_counter() - t0

        # Teacher output is local under SP.  Gather only
        # the log-probs/top-k ids needed for distillation;
        # the model activation path remains sharded.
        t0 = time.perf_counter()
        with torch.profiler.record_function(f"teacher.{teacher_name}.gather_scatter"):
            output_loss = self._local_to_global_teacher_output(
                cast(torch.Tensor, output.loss),
                sp_mesh=sp_mesh,
                global_length=global_length,
            )
            output_logits: torch.Tensor | None = None
            if uses_topk:
                output_logits = self._local_to_global_teacher_output(
                    cast(torch.Tensor, output.logits),
                    sp_mesh=sp_mesh,
                    global_length=global_length,
                )
            output_offset = 0
            for sample_index, sample_length in zip(
                teacher_local_pack.sample_indices, teacher_local_pack.sample_lengths
            ):
                original_pack_id, start, end = sample_locations[sample_index]
                buffer = output_buffers[original_pack_id]
                buffer_teacher_logprobs = cast(torch.Tensor, buffer["teacher_logprobs"])
                if uses_topk:
                    # Top-k outputs have shape ``[B, T, K]``.  The
                    # sequence range must be selected before the
                    # final K dimension; ``output_loss[..., start:end]``
                    # would slice K instead and leave all T tokens
                    # in ``output_slice``.
                    output_slice = output_loss[..., output_offset : output_offset + sample_length, :]
                    buffer_teacher_logprobs[..., start:end, :] = output_slice
                else:
                    output_slice = output_loss[..., output_offset : output_offset + sample_length]
                    buffer_teacher_logprobs[..., start:end] = output_slice
                buffer_target_token_ids = cast(torch.Tensor | None, buffer["target_token_ids"])
                if buffer_target_token_ids is not None:
                    buffer_target_token_ids[..., start:end, :] = cast(torch.Tensor, output_logits)[
                        ..., output_offset : output_offset + sample_length, :
                    ]
                output_offset += sample_length
        if trace_stats is not None:
            trace_stats.gather_s += time.perf_counter() - t0

    @staticmethod
    def _local_to_global_teacher_output(
        output: torch.Tensor,
        *,
        sp_mesh,
        global_length: int,
    ) -> torch.Tensor:
        """Gather a local-SP Teacher output and remove sequence padding.

        Teacher forwards consume a sequence-parallel ``SequenceContext`` and
        therefore return only this rank's sequence shard.  The regrouping
        scatter is expressed in global sample coordinates, so gather the
        sequence dimension once here before copying token ranges back to the
        original packs.  ``narrow`` works for both sampled log-probs ``[B, T]``
        and top-k outputs ``[B, T, K]``.
        """
        if sp_mesh is not None and sp_mesh.size() > 1:
            output = sp_gather(output, sp_mesh, dim=1)
        return output.narrow(1, 0, global_length)

    @staticmethod
    def _global_max_count(local_count: int) -> int:
        """Make Teacher/chunk loop counts identical on every distributed
        rank."""
        if not dist.is_available() or not dist.is_initialized():
            return local_count
        count = torch.tensor(local_count, dtype=torch.long, device=DEVICE)
        dist.all_reduce(count, op=dist.ReduceOp.MAX)
        return int(count.item())

    def offload_all_to_cpu(self) -> None:
        for teacher_index, (teacher, teacher_config) in enumerate(zip(self._teachers, self._teacher_configs)):
            if teacher is None:
                continue
            if teacher_config.residency == "disk":
                self._drop_teacher(teacher_index)
            else:
                self._offload_to_cpu(teacher)

    def offload_to_disk(self, teacher_name: str) -> None:
        """Drop a Teacher's weights so its next use reloads them from disk."""
        if teacher_name not in self._teacher_index_by_name:
            raise KeyError(f"Unknown training Teacher: {teacher_name!r}")
        self._drop_teacher(self._teacher_index_by_name[teacher_name])

    @staticmethod
    def _empty_device_cache() -> None:
        if hasattr(DEVICE_MODULE, "empty_cache"):
            DEVICE_MODULE.empty_cache()

    @staticmethod
    def _offload_to_cpu(teacher: FrozenModel) -> None:
        teacher.to_device("cpu")
        TrainTeacherManager._empty_device_cache()

    @staticmethod
    def _synchronize_device() -> None:
        if str(DEVICE) != "cpu" and hasattr(DEVICE_MODULE, "synchronize"):
            DEVICE_MODULE.synchronize()

    @staticmethod
    def _snapshot_process_groups() -> tuple[Any, ...]:
        """Return process groups registered in this worker, in creation
        order."""
        # PyTorch has no public process-group enumeration API. DeviceMesh uses
        # this registry internally, so taking an identity snapshot around model
        # construction lets disk Teachers release only the groups they own.
        return _registered_process_groups()

    def _new_process_groups(self, before: tuple[Any, ...]) -> list[Any]:
        before_ids = {id(group) for group in before}
        world_group = dist.group.WORLD if dist.is_available() and dist.is_initialized() else None
        return [
            group
            for group in self._snapshot_process_groups()
            if id(group) not in before_ids and group is not world_group
        ]

    def _record_process_groups(self, teacher_index: int, before: tuple[Any, ...]) -> None:
        groups = self._new_process_groups(before)
        if self._teacher_process_groups[teacher_index]:
            self._destroy_process_groups(groups)
            raise RuntimeError(f"Teacher {teacher_index} still owns process groups from a previous build")
        self._teacher_process_groups[teacher_index] = groups

    @staticmethod
    def _destroy_process_groups(groups: list[Any]) -> None:
        # Every rank builds and drops Teachers in the same order. Preserve the
        # registry's creation order so NCCL communicators are destroyed in the
        # same order on every rank.
        for group in groups:
            dist.destroy_process_group(group)

    def _release_teacher_process_groups(self, teacher_index: int) -> None:
        process_groups = self._teacher_process_groups[teacher_index]
        self._teacher_process_groups[teacher_index] = []
        self._destroy_process_groups(process_groups)

    def _drop_teacher(self, teacher_index: int) -> None:
        self._teachers[teacher_index] = None
        self._synchronize_device()
        self._release_teacher_process_groups(teacher_index)
        self._empty_device_cache()

    def _onload_fp8_scales(self, teacher: FrozenModel, teacher_index: int) -> None:
        # ``parameters()`` follows module registration order, which stays
        # stable across ``to_device`` round-trips, so cache indices line up.
        if not isinstance(teacher, (BaseComposeModel, XtunerBaseModel)):
            return
        target = teacher.language_model if isinstance(teacher, BaseComposeModel) else teacher
        tensors = []
        for param in target.parameters():
            tensor = param._local_tensor if isinstance(param, DTensor) else param
            if hasattr(tensor, "_precomputed_scale"):
                tensors.append(tensor)
        if not tensors:
            return
        if all(tensor._precomputed_scale is not None for tensor in tensors):
            # Freshly built Teachers already carry scales from the build path:
            # snapshot them into the cache if not cached yet.
            if self._fp8_scale_cache[teacher_index] is None:
                self._fp8_scale_cache[teacher_index] = [
                    (tuple(tensor.shape), tensor._precomputed_scale.detach().to("cpu", copy=True))
                    for tensor in tensors
                ]
            return
        cached = self._fp8_scale_cache[teacher_index]
        if (
            cached is not None
            and len(cached) == len(tensors)
            and all(tuple(tensor.shape) == shape for tensor, (shape, _) in zip(tensors, cached, strict=True))
        ):
            for tensor, (_, scale) in zip(tensors, cached, strict=True):
                tensor._precomputed_scale = scale.to(DEVICE)
            return
        # Should not happen in normal flows (either the build path computed the
        # scales or a valid cache serves them); this is a safety fallback, so
        # log loudly whenever the amax pass has to run here.
        logger.warning(
            f"[TrainTeacher] FP8 scale cache miss, recomputing amax: teacher={self._teacher_names[teacher_index]}"
        )
        _precompute_float8_dynamic_scale(teacher)
        if all(tensor._precomputed_scale is not None for tensor in tensors):
            self._fp8_scale_cache[teacher_index] = [
                (tuple(tensor.shape), tensor._precomputed_scale.detach().to("cpu", copy=True)) for tensor in tensors
            ]

    def _collect_and_log_release(self, teacher_name: str) -> None:
        gc.collect()
        self._empty_device_cache()
        if str(DEVICE) != "cpu":
            logger.info(
                f"[TrainTeacher] released: teacher={teacher_name}, "
                f"allocated={DEVICE_MODULE.memory_allocated() / 1024**3:.2f}GB, "
                f"reserved={DEVICE_MODULE.memory_reserved() / 1024**3:.2f}GB"
            )
            if DEVICE == "cuda":
                device = torch.cuda.current_device()
                free, total = torch.cuda.mem_get_info(device)
                logger.info(
                    f"[GPU memory] event=teacher released, teacher={teacher_name}, device=cuda:{device}, "
                    f"free={free / 1024**3:.2f}GiB, total={total / 1024**3:.2f}GiB, "
                    f"used={(total - free) / 1024**3:.2f}GiB"
                )

    @contextmanager
    def _teacher_on_device(
        self,
        teacher_index: int,
        timings: TrainTeacherTimings,
        teacher_name: str | None = None,
        prefetch_next_teacher_index: int | None = None,
    ) -> Iterator[FrozenModel]:
        teacher_config = self._teacher_configs[teacher_index]
        teacher_timing = (
            timings.by_teacher.setdefault(teacher_name, TeacherTiming()) if teacher_name is not None else None
        )

        onload_begin = time.perf_counter()
        with torch.profiler.record_function(f"teacher.{teacher_config.name}.load"):
            teacher = self._teachers[teacher_index]
            if teacher is None and teacher_config.residency == "disk":
                teacher = self._take_teacher_prefetch(teacher_index)
                if teacher is None:
                    teacher = self._build_disk_teacher(teacher_index, DEVICE)
            elif teacher is None:
                teacher = build_frozen_model(
                    self._teacher_build_model_cfg(teacher_index),
                    teacher_config.model_path,
                    teacher_config.fsdp_cfg,
                    precompute_fp8_scales=self._fp8_scale_cache[teacher_index] is None,
                )
            if teacher is None:
                raise RuntimeError(f"Failed to materialize Teacher {teacher_config.name!r}")
            self._teachers[teacher_index] = teacher
            h2d_begin = time.monotonic()
            teacher.to_device(DEVICE)
            # ``to_device`` recreates FP8 parameter wrappers without the cached
            # dynamic scales. The Teacher is frozen, so reattach the scales cached
            # from the first onload instead of recomputing them every step.
            self._onload_fp8_scales(teacher, teacher_index)
            h2d_elapsed = time.monotonic() - h2d_begin
        # The grouped caller passes the next *active* Teacher explicitly.
        # Do not fall back to ``teacher_index + 1``: a configured Teacher may
        # have no samples in this batch and must not be prefetched.
        if teacher_config.residency == "disk" and prefetch_next_teacher_index is not None:
            self._start_teacher_prefetch(prefetch_next_teacher_index)
        onload_elapsed = time.perf_counter() - onload_begin
        timings.onload += onload_elapsed
        if teacher_timing is not None:
            teacher_timing.onload += onload_elapsed

        compute_begin = time.perf_counter()
        try:
            yield teacher
            self._synchronize_device()
        finally:
            compute_elapsed = time.perf_counter() - compute_begin
            timings.compute += compute_elapsed
            if teacher_timing is not None:
                teacher_timing.compute += compute_elapsed
            offload_begin = time.perf_counter()
            if teacher_config.residency == "disk":
                self._drop_teacher(teacher_index)
                # Clear the context-manager's local Teacher reference.  The
                # caller performs GC after the ``with`` statement so its
                # context-manager target has also been released.
                teacher = None
            else:
                self._offload_to_cpu(teacher)
            offload_elapsed = time.perf_counter() - offload_begin
            timings.offload += offload_elapsed
            if teacher_timing is not None:
                teacher_timing.offload += offload_elapsed
            logger.info(
                f"[TrainTeacher] lifecycle: teacher={teacher_config.name}, residency={teacher_config.residency}, "
                f"onload={onload_elapsed:.3f}s, h2d={h2d_elapsed:.3f}s, compute={compute_elapsed:.3f}s, "
                f"offload={offload_elapsed:.3f}s"
            )

    @staticmethod
    def construct_teacher_seq_ctx(seq_ctx: SequenceContext, *, is_composed: bool) -> SequenceContext:
        """Construct a Teacher context from the Student rollout context.

        Rollout-only expert-routing metadata must not be reused by the Teacher.

        Composed/VLM Teachers keep visual fields and M-RoPE positions. Plain-text Teachers drop visual
        tensors and rebuild 2D packed ``position_ids`` so they can still run an FSDP-safe forward on the
        shared Student ``input_ids`` (image placeholder token ids stay in-vocab; only tokens routed via
        ``teacher_indices`` are consumed as distillation targets).
        """
        position_ids = seq_ctx.position_ids
        if not is_composed and position_ids is not None and position_ids.ndim == 3:
            # SequenceContext regenerates standard 2D packed positions when position_ids is None.
            position_ids = None

        # 复用公共复制契约，保留视觉输入、CPU offsets 和 SP 元数据，只清除 teacher 不该继承的状态。
        drop_visual = (
            {}
            if is_composed
            else {
                "pixel_values": None,
                "image_grid_thw": None,
                "pixel_values_videos": None,
                "video_grid_thw": None,
                "mm_token_type_ids": None,
                "num_img_tokens": None,
            }
        )
        return seq_ctx.copy(
            position_ids=position_ids,
            deepstack_visual_embeds=None,
            visual_pos_masks=None,
            inputs_embeds=None,
            rollout_routed_experts=None,
            offload_rollout_routed_experts=False,
            raw_inputs_embeds=None,
            **drop_visual,
        )
