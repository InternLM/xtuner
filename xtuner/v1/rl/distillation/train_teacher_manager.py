from __future__ import annotations

import math
from typing import TYPE_CHECKING, Literal, cast

import torch
import torch.distributed as dist

from xtuner.v1.loss import LogProbConfig, LogProbContext, TopKLogProbConfig, TopKLogProbContext
from xtuner.v1.rl.model_utils import (
    ModelResidencyPool,
    ModelResidencyTimings,
    ModelTiming,
    ResidencyEntry,
)
from xtuner.v1.utils import get_device

from .config import TrainTeacherManagerConfig


if TYPE_CHECKING:
    from torch.distributed.device_mesh import DeviceMesh

    from xtuner.v1.data_proto.sequence_context import SequenceContext
    from xtuner.v1.rl.model_utils import FrozenModel
    from xtuner.v1.rl.trainer.train_batch import ReadyPack, TrainBatch


__all__ = ["TeacherTiming", "TrainTeacherManager", "TrainTeacherTimings"]

# Backward-compatible Teacher-scoped aliases over the generic residency timings.
TeacherTiming = ModelTiming


class TrainTeacherTimings(ModelResidencyTimings):
    """Per-Teacher lifecycle timings kept for existing callers."""

    @property
    def by_teacher(self) -> dict[str, ModelTiming]:
        return self.by_name


DEVICE = get_device()

_MIN_DUMMY_LENGTH = 128
_DUMMY_TOKENS_PER_SP_RANK = 8


def _has_float8_enabled(model_cfg: object) -> bool:
    """Return whether the Teacher config or any sub-config enables Float8.

    Args:
        model_cfg (object): Teacher model config (possibly composed).

    Returns:
        bool: True when any ``float8_cfg.enable_float8`` is set.
    """
    sub_cfgs = [model_cfg]
    for name in ("text_config", "vision_config", "projector_config"):
        sub_cfg = getattr(model_cfg, name, None)
        if sub_cfg is not None:
            sub_cfgs.append(sub_cfg)
    for cfg in sub_cfgs:
        float8_cfg = getattr(cfg, "float8_cfg", None)
        if float8_cfg is not None and bool(getattr(float8_cfg, "enable_float8", False)):
            return True
    return False


class TrainTeacherManager:
    """Execute training-side Teachers in one TrainingWorker process.

    The manager derives one ``PackSpec`` per Teacher, runs LPT chunked forwards, and writes the gathered outputs
    into ``TrainBatch`` as compact supervised-position targets. Model construction, residency, prefetch, and FP8
    scale caching are delegated to ``ModelResidencyPool``.

    Invariants:
        - Each Teacher's spec comes from ``PackSpec.from_model_cfg(entry.model_cfg, ...)``, so a plain-text Teacher
          consuming a multimodal Student batch automatically resolves ``need_visual=False, position_layout="2d"``.
        - Cross-rank chunk counts are aligned with ``all_reduce(MAX)`` first. A rank with fewer chunks, including
          zero hits, still activates the Teacher and runs architecture-matched dummy packs so FSDP / MoE EP / SP
          collectives never deadlock.
        - Every chunk's length comes from ``_resolve_teacher_pack_length``: real chunks pad to their own token count
          and dummy packs shrink to ``_MIN_DUMMY_LENGTH`` instead of the full pack capacity; Float8 and AGRS
          Teachers fall back to the fixed ``pack_max_length`` for both real and dummy chunks.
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

        self._teacher_configs = config.teachers
        self._teacher_names = [teacher_config.name for teacher_config in config.teachers]
        # 驻留、预取与 FP8 scale 缓存全部交给纯 ModelResidencyPool；
        # manager 只保留样本分组、分块长度解析、分块前向与紧凑写回。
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

    @property
    def teacher_count(self) -> int:
        """Return the number of configured training Teachers."""
        return len(self._pool.entries)

    def _resolve_teacher_pack_length(
        self,
        teacher_index: int,
        *,
        real_len: int | None,
        sp_mesh: DeviceMesh | None,
        pack_max_length: int | None,
    ) -> int | None:
        model_cfg = self._teacher_configs[teacher_index].model_cfg
        text_cfg = model_cfg.text_config if hasattr(model_cfg, "text_config") else model_cfg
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
        if _has_float8_enabled(model_cfg) or getattr(text_cfg, "dispatcher", None) == "agrs":
            # Float8（Tensor-wise cuBLASLt 16 对齐 / Tile-wise Triton per-shape 重编译）与
            # AGRS 的等长通信都要求固定 pack_max_length；动态 pad 的 opt-in 开关与
            # force_eager 由 #2535 统一承接。
            return None if real_len is not None else (pack_max_length or required_length)
        base_length = (
            max(real_len, required_length)
            if real_len is not None
            else max(required_length, sp_size * _DUMMY_TOKENS_PER_SP_RANK, _MIN_DUMMY_LENGTH)
        )
        return min(base_length, pack_max_length) if pack_max_length is not None else base_length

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

        # #2457: 先对所有 active Teacher 解析 dummy 长度，顺带触发 KDA FLA 的
        # min_sp_local_length 预检；即使本 rank 0 命中，也要与全局报错保持一致。
        active_dummy_lengths: dict[int, int] = {}
        for teacher_index, _, _ in active_teachers:
            dummy_length = self._resolve_teacher_pack_length(
                teacher_index,
                real_len=None,
                sp_mesh=sp_mesh,
                pack_max_length=batch.pack_max_length,
            )
            assert dummy_length is not None
            active_dummy_lengths[teacher_index] = dummy_length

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
                    sp_mesh=sp_mesh,
                    device=compute_device,
                )
                # #2457: 非空 chunk 只按真实 token 数 pad（AGRS 回退固定 pack_max_length）。
                chunk_pad_lengths = [
                    self._resolve_teacher_pack_length(
                        teacher_index,
                        real_len=sum(batch.sample_lengths(chunk)),
                        sp_mesh=sp_mesh,
                        pack_max_length=batch.pack_max_length,
                    )
                    for chunk in local_chunks
                ]
                dummy_length = active_dummy_lengths[teacher_index]

                def _run_teacher(
                    teacher: FrozenModel,
                    *,
                    _chunks=local_chunks,
                    _global=global_chunks,
                    _spec=spec,
                    _pad_lengths=chunk_pad_lengths,
                    _dummy_length=dummy_length,
                ):
                    for pack in batch.iter_packs(_chunks, _spec, pad_to=_pad_lengths):
                        self._collect_pack_targets(teacher, batch, pack)
                        # 同一时刻只保留当前 chunk 的已解析像素：先释放本迭代引用，
                        # 下一轮 next() 才会物化并解析新的 chunk。
                        del pack
                    # 本 rank 0 命中或 chunk 偏少时，用架构匹配的缩小 dummy pack
                    # 补齐到全局 chunk 数，保证 FSDP / MoE EP / SP 通信零死锁。
                    for _ in range(_global - len(_chunks)):
                        self._collect_pack_targets(teacher, batch, batch.make_dummy_pack(_spec, length=_dummy_length))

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
