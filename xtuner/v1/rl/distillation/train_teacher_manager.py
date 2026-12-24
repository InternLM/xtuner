from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence, cast

import torch
import torch.distributed as dist

from xtuner.v1.data_proto.rl_data import MM_PIXEL_FIELDS
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.loss import LogProbConfig, LogProbContext, TopKLogProbConfig, TopKLogProbContext
from xtuner.v1.loss.utils import sp_gather, sp_split
from xtuner.v1.model.compose.base import BaseComposeConfig
from xtuner.v1.rl.model_utils import (
    FrozenModel,
    ModelResidencyPool,
    ModelResidencyTimings,
    ModelTiming,
    ResidencyEntry,
)
from xtuner.v1.utils import get_device

from .config import TrainTeacherManagerConfig


if TYPE_CHECKING:
    from xtuner.v1.rl.loss.base_loss import BaseRLLossContext
    from xtuner.v1.rl.trainer.train_batch import FullPack, TrainBatch


__all__ = ["TeacherTiming", "TrainTeacherManager", "TrainTeacherPack", "TrainTeacherTimings"]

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


@dataclass
class TrainTeacherPack:
    """A Teacher-specific logical pack and its source sample metadata."""

    seq_ctx: SequenceContext
    shifted_labels: torch.Tensor
    sample_indices: tuple[int, ...]
    sample_lengths: tuple[int, ...]


class TrainTeacherManager:
    """Execute training-side Teachers in one TrainingWorker process.

    The manager owns Teacher grouping, logical-pack execution, and output scattering. Model construction,
    residency, prefetch, and FP8 scale caching are delegated to ``ModelResidencyPool``. The caller remains
    responsible for swapping the Actor and optimizer around the Teacher phase.
    """

    def __init__(self, config: TrainTeacherManagerConfig, *, chunk_size: int | None) -> None:
        self.target_config = config.target_config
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
        # 驻留、预取与 FP8 scale 缓存全部交给纯 ModelResidencyPool；
        # manager 只保留样本分组、分块前向与输出 scatter。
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
            enable_prefetch=config.prefetch,
        )
        self._teacher_is_composed = [
            isinstance(teacher.model_cfg, BaseComposeConfig)
            and not getattr(teacher.model_cfg, "only_llm_forward", False)
            for teacher in config.teachers
        ]
        self._teacher_names = [teacher_config.name for teacher_config in config.teachers]

    @property
    def teacher_count(self) -> int:
        """Return the number of configured training Teachers."""
        return len(self._pool.entries)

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
            # #2457: 按真实 token 数动态 pad,避免 19-token chunk 仍撑满 262K。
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

        # #2457: 0 命中 rank 的 dummy 前向也必须走缩小后的长度；这里对所有
        # active Teacher 提前解析，保证各 rank 的低界校验与 dummy 长度一致。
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

        timings = TrainTeacherTimings()
        try:
            if active_teacher_indices:
                self._pool.prefetch(active_teacher_indices[0])

            for active_pos, teacher_index in enumerate(active_teacher_indices):
                teacher_name = self._teacher_names[teacher_index]
                next_teacher_index = (
                    active_teacher_indices[active_pos + 1] if active_pos + 1 < len(active_teacher_indices) else None
                )
                teacher_local_packs = teacher_packs.get(teacher_index, [])
                num_local_packs = active_pack_counts[teacher_index]
                is_composed = self._teacher_is_composed[teacher_index]

                def _run_teacher_packs(teacher: FrozenModel) -> None:
                    for local_pack_index in range(num_local_packs):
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
                        )

                self._pool.with_model(
                    teacher_index,
                    _run_teacher_packs,
                    timings,
                    prefetch_next=next_teacher_index,
                )
        finally:
            self._pool.finish_prefetch()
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
    ) -> None:
        from xtuner.v1.rl.trainer.train_batch import resolve_mm_inputs

        teacher_local_pack: TrainTeacherPack | None = None
        if pack_entry is not None:
            local_pack = pack_entry() if callable(pack_entry) else pack_entry
            teacher_local_pack = local_pack
            # Only one logical chunk is materialized and resident at a time.
            input_ids = local_pack.seq_ctx.input_ids
            if input_ids is None:
                raise RuntimeError("Teacher logical pack must contain input_ids")
            global_length = input_ids.shape[1]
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
                # #2463: SP rank 0 广播像素,其余 rank 复用,避免每卡各拉一次。
                resolve_mm_inputs(seq_ctx, sp_mesh=sp_mesh if sp_enabled else None)
            seq_ctx = seq_ctx.to(DEVICE)
            if sp_enabled:
                seq_ctx = seq_ctx.split(sequence_parallel_mesh=sp_mesh)
            shifted_labels = local_pack.shifted_labels
        else:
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

        output = teacher(
            seq_ctx=seq_ctx,
            loss_ctx={"lm": loss_ctx},
        )
        if teacher_local_pack is None:
            return

        # Teacher output is local under SP.  Gather only
        # the log-probs/top-k ids needed for distillation;
        # the model activation path remains sharded.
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
        for sample_index, sample_length in zip(teacher_local_pack.sample_indices, teacher_local_pack.sample_lengths):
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
        """Move every resident Teacher back to CPU."""
        self._pool.offload_all_to_cpu()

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
