from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import torch
import torch.distributed as dist

from xtuner.v1.loss import LogProbConfig, LogProbContext, TopKLogProbConfig, TopKLogProbContext
from xtuner.v1.rl.model_utils import (
    ModelResidencyPool,
    ResidencyEntry,
    TeacherTiming,
    TrainTeacherTimings,
)
from xtuner.v1.utils import get_device

from .config import TrainTeacherManagerConfig


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

    from xtuner.v1.data_proto.sequence_context import SequenceContext
    from xtuner.v1.rl.model_utils import FrozenModel
    from xtuner.v1.rl.trainer.train_batch import ReadyPack, TrainBatch


__all__ = ["TeacherTiming", "TrainTeacherManager", "TrainTeacherTimings"]

DEVICE = get_device()


class TrainTeacherManager:
    """Execute training-side Teachers in one TrainingWorker process.

    The manager derives one ``PackSpec`` per Teacher, runs LPT chunked forwards, and writes the gathered outputs
    into ``TrainBatch`` as compact supervised-position targets. Model construction, residency, prefetch, FP8 scale
    caching, and process-group cleanup are delegated to ``ModelResidencyPool``.

    Invariants:
        - Each Teacher's spec comes from ``PackSpec.from_model_cfg(entry.model_cfg, ...)``, so a plain-text Teacher
          consuming a multimodal Student batch automatically resolves ``need_visual=False, position_layout="2d"``.
        - Cross-rank chunk counts are aligned with ``all_reduce(MAX)`` first. A rank with fewer chunks, including
          zero hits, still activates the Teacher and runs architecture-matched dummy packs so FSDP / MoE EP / SP
          collectives never deadlock.
        - Every chunk's output is gathered through ``pack.seq_ctx.gather_sequence`` and written back immediately;
          no full-step GPU output buffers are kept.

    Forbidden:
        - Do not route Teacher targets through ``ActorSnapshot``; ``TrainBatch`` is the single Teacher slot.
        - Do not skip model activation when ``local_chunks == []`` but ``global_chunks > 0``.
    """

    def __init__(
        self,
        config: TrainTeacherManagerConfig,
        *,
        chunk_size: int | None,
        device: torch.device | str = DEVICE,
    ) -> None:
        self.target_config = config.target_config
        # Residency and every Teacher forward must use the role's compute device;
        # collect_targets refuses a conflicting explicit device below.
        self._device = torch.device(device)
        mode: Literal["eager", "chunk"] = "chunk" if chunk_size is not None else "eager"
        self.logprob_config = LogProbConfig(chunk_size=chunk_size, mode=mode)
        self.topk_logprob_config: TopKLogProbConfig | None = None
        if self.target_config.uses_topk_targets:
            self.topk_logprob_config = TopKLogProbConfig(
                top_k=cast(int, self.target_config.top_k),
                chunk_size=chunk_size,
                mode=mode,
            )

        # 驻留、预取、FP8 scale 缓存与进程组所有权全部交给纯 ModelResidencyPool；
        # manager 只保留样本分组、分块前向与紧凑写回。
        self._pool = ModelResidencyPool(
            [
                ResidencyEntry(
                    name=teacher_config.name,
                    model_cfg=teacher_config.model_cfg,
                    load_from=teacher_config.model_path,
                    fsdp_cfg=teacher_config.fsdp_cfg,
                    residency=teacher_config.residency,
                )
                for teacher_config in config.teachers
            ],
            device=self._device,
            enable_prefetch=config.prefetch,
        )
        self._teacher_index_by_name = {
            teacher_config.name: teacher_index for teacher_index, teacher_config in enumerate(config.teachers)
        }

    @property
    def teacher_count(self) -> int:
        """Return the number of configured training Teachers."""
        return len(self._pool.entries)

    @torch.no_grad()
    def collect_targets(
        self,
        batch: TrainBatch,
        *,
        sp_mesh: DeviceMesh | None = None,
        device: torch.device | str | None = None,
    ) -> TrainTeacherTimings:
        """Run every globally active Teacher and write compact targets into
        ``batch``.

        Args:
            batch (TrainBatch): Local CPU batch. Samples are grouped by the scalar
                ``teacher_index`` recorded at construction.
            sp_mesh (DeviceMesh | None): Sequence-parallel mesh used by Teacher forwards.
            device (torch.device | str | None): Compute device; defaults to the
                manager's residency device. A conflicting explicit device fails fast.

        Returns:
            TrainTeacherTimings: Per-Teacher onload / compute / offload seconds.
        """
        from xtuner.v1.rl.trainer.pack import get_lpt_pack_infos
        from xtuner.v1.rl.trainer.train_batch import PackSpec

        compute_device = self._device if device is None else torch.device(device)
        if not _devices_match(compute_device, self._device):
            raise ValueError(
                f"collect_targets device {compute_device} conflicts with manager residency device {self._device}"
            )
        # 先跨 rank 对齐每个 Teacher 的 chunk 数；0 命中 rank 也要进入激活路径跑 dummy pack。
        active_teachers: list[tuple[int, list[tuple[int, ...]], int]] = []
        for teacher_index in range(self.teacher_count):
            indices = batch.indices_for_teacher(teacher_index)
            local_chunks = [
                tuple(chunk)
                for chunk in get_lpt_pack_infos(
                    indices,
                    batch.sample_lengths(indices),
                    batch.pack_max_length,
                    num_bins=1,
                    dp_size=1,
                )
                if chunk
            ]
            global_chunks = self._global_max_count(len(local_chunks), compute_device)
            if global_chunks > 0:
                active_teachers.append((teacher_index, local_chunks, global_chunks))

        timings = TrainTeacherTimings()
        try:
            if active_teachers:
                self._pool.prefetch(active_teachers[0][0])

            for position, (teacher_index, local_chunks, global_chunks) in enumerate(active_teachers):
                next_teacher_index = active_teachers[position + 1][0] if position + 1 < len(active_teachers) else None
                spec = PackSpec.from_model_cfg(
                    self._pool.entries[teacher_index].model_cfg,
                    need_routed_experts=False,
                    position_layout="mrope_3d" if batch.attrs["use_3d_position_ids"] else "2d",
                    loss_keys=("shifted_labels",),
                    sp_mesh=sp_mesh,
                    device=compute_device,
                )

                def _run_teacher(teacher: FrozenModel, *, _chunks=local_chunks, _global=global_chunks, _spec=spec):
                    for pack in batch.iter_chunks(_chunks, _spec):
                        self._collect_pack_targets(teacher, batch, pack)
                        # 同一时刻只保留当前 chunk 的已解析像素：先释放本迭代引用，
                        # 下一轮 next() 才会物化并解析新的 chunk。
                        del pack
                    # 本 rank 0 命中或 chunk 偏少时，用架构匹配的 1024-token 分块 dummy pack
                    # 补齐到全局 chunk 数，保证 FSDP / MoE EP / SP 通信零死锁。
                    for _ in range(_global - len(_chunks)):
                        self._collect_pack_targets(teacher, batch, batch.make_dummy_pack(_spec))

                self._pool.with_model(
                    teacher_index,
                    _run_teacher,
                    timings,
                    prefetch_next=next_teacher_index,
                )
        finally:
            self._pool.finish_prefetch()
            self.offload_all_to_cpu()
        return timings

    def _collect_pack_targets(self, teacher: FrozenModel, batch: TrainBatch, pack: ReadyPack) -> None:
        """Forward one Teacher chunk and write each sample's supervised
        targets."""
        loss_ctx: LogProbContext | TopKLogProbContext | None
        if self.topk_logprob_config is not None:
            loss_ctx = self.topk_logprob_config.build({}, like=pack.seq_ctx)
        else:
            loss_ctx = self.logprob_config.build(
                {"shifted_labels": pack.loss_fields["shifted_labels"]},
                like=pack.seq_ctx,
            )
            assert loss_ctx is not None

        output = teacher(seq_ctx=pack.seq_ctx, loss_ctx={"lm": loss_ctx})
        if not pack.indices:
            # Dummy pack keeps the cross-rank forward count aligned; it owns no
            # samples, and every rank in the SP group runs it in lockstep, so no
            # SP all-gather is needed.
            return
        # Teacher outputs are SP-local; gather_sequence trims the added SP padding.
        gathered_logprobs = pack.seq_ctx.gather_sequence(cast(torch.Tensor, output["loss"]), dim=1)
        gathered_ids = None
        if self.topk_logprob_config is not None:
            gathered_ids = pack.seq_ctx.gather_sequence(cast(torch.Tensor, output["logits"]), dim=1)
        id_rows = dict(batch.unpack_rows(pack, gathered_ids)) if gathered_ids is not None else {}
        for sample_index, row in batch.unpack_rows(pack, gathered_logprobs):
            batch.set_teacher_targets(sample_index, logprobs=row, token_ids=id_rows.get(sample_index))

    def offload_all_to_cpu(self) -> None:
        """Move every resident Teacher back to CPU."""
        self._pool.offload_all_to_cpu()

    def offload_to_disk(self, teacher_name: str) -> None:
        """Drop a Teacher's weights so its next use reloads them from disk."""
        if teacher_name not in self._teacher_index_by_name:
            raise KeyError(f"Unknown training Teacher: {teacher_name!r}")
        self._pool.drop(self._teacher_index_by_name[teacher_name])

    @staticmethod
    def construct_teacher_seq_ctx(seq_ctx: SequenceContext, *, is_composed: bool) -> SequenceContext:
        """Construct a Teacher context from the Student rollout context.

        Kept as the standalone reconstruction utility used by multimodal input
        tests; Stage 3 itself derives the same shape through ``PackSpec``.
        Rollout-only expert-routing metadata must not be reused by the Teacher.

        Args:
            seq_ctx (SequenceContext): Packed Student context.
            is_composed (bool): Whether the Teacher runs its vision tower.

        Returns:
            SequenceContext: A copy that drops visual fields for plain-text Teachers and always drops rollout routing.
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

    @staticmethod
    def _global_max_count(local_count: int, device: torch.device | str) -> int:
        """Make Teacher/chunk loop counts identical on every distributed
        rank."""
        if not dist.is_available() or not dist.is_initialized():
            return local_count
        count = torch.tensor(local_count, dtype=torch.long, device=device)
        dist.all_reduce(count, op=dist.ReduceOp.MAX)
        return int(count.item())


def _devices_match(a: torch.device, b: torch.device) -> bool:
    """Return whether two device descriptors address the same accelerator.

    ``torch.device("cuda")`` means "the current CUDA device", so it matches an
    explicit ``cuda:<current_device>`` while a different index or device type
    never matches.

    Args:
        a (torch.device): First device descriptor.
        b (torch.device): Second device descriptor.

    Returns:
        bool: True when both descriptors resolve to the same device.
    """
    if a.type != b.type:
        return False
    if a.index == b.index:
        return True
    if a.type != "cuda":
        return False
    # 两端都已显式给出不同 index 时直接判定不等，避免在纯 CPU 环境触碰 torch.cuda。
    if a.index is not None and b.index is not None:
        return False
    current = torch.cuda.current_device()
    return (a.index is None and b.index == current) or (b.index is None and a.index == current)
