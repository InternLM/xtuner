from __future__ import annotations

import heapq
import math
import random
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, NamedTuple, TypeAlias, cast

import numpy as np
import torch

from xtuner.v1.datasets.packing import get_pack_chunk_infos, get_pack_infos_by_soft_split
from xtuner.v1.datasets.sampler import get_length_grouped_indices
from xtuner.v1.utils import XTUNER_DETERMINISTIC


PackIndices: TypeAlias = list[int]
OptimizerStepPackIndices: TypeAlias = list[PackIndices]
DPRankPackIndices: TypeAlias = list[OptimizerStepPackIndices]
PackedDataIndices: TypeAlias = list[DPRankPackIndices]

_BALANCE_DEFAULT_SEED = 42


@dataclass(frozen=True)
class RankPlan:
    """One DP rank's local training plan.

    Args:
        global_indices (tuple[int, ...]): Local sample index -> global sample index.
        steps (tuple): Step -> pack -> local sample indices.
    """

    global_indices: tuple[int, ...]
    steps: tuple


@dataclass(frozen=True)
class PackPlan:
    """Index-only packing plan with global mapping and packing metrics.

    Args:
        ranks (tuple[RankPlan, ...]): One plan per DP rank.
        metrics (dict[str, float]): Packing statistics for step logging.
    """

    ranks: tuple[RankPlan, ...]
    metrics: dict[str, float]

    def restore_rows(self, rows_by_dp: list[TokenBatchProto]) -> list[torch.Tensor]:
        """Map one payload per DP rank back to global sample order.

        Args:
            rows_by_dp (list[TokenBatchProto]): Exactly one payload per DP rank.

        Returns:
            list[torch.Tensor]: Rows in global sample order.
        """
        if len(rows_by_dp) != len(self.ranks):
            raise ValueError("Expected exactly one payload per DP rank")
        size = sum(len(rank.global_indices) for rank in self.ranks)
        result: list[torch.Tensor | None] = [None] * size
        for rank, payload in zip(self.ranks, rows_by_dp):
            rows = payload.chunk()
            if len(rows) != len(rank.global_indices):
                raise ValueError("Transport rows do not match RankPlan")
            for global_index, row in zip(rank.global_indices, rows):
                if result[global_index] is not None:
                    raise ValueError("Duplicate sample in plan")
                result[global_index] = row
        if any(row is None for row in result):
            raise ValueError("Incomplete sample coverage")
        return cast(list[torch.Tensor], result)


class TokenBatchProto(NamedTuple):
    """Ragged per-sample 1D token rows packed as one flat tensor for Ray
    transfer.

    ``data`` concatenates every sample's row (float32, CPU); ``lengths[i]``
    gives sample i's row length. One tensor crosses Ray instead of a list of
    tensors. Each row is token-level (one value per token), e.g. critic
    values, token advantages, or GAE returns.

    Example:
        >>> rows = [torch.tensor([1.0, 2.0]), torch.tensor([3.0])]
        >>> proto = TokenBatchProto.concat(rows)
        >>> proto.data
        tensor([1., 2., 3.])
        >>> proto.lengths
        tensor([2, 1], dtype=torch.int32)
        >>> proto.chunk()
        [tensor([1., 2.]), tensor([3.])]
    """

    data: torch.Tensor
    lengths: torch.Tensor

    @staticmethod
    def concat(rows: Sequence[torch.Tensor]) -> TokenBatchProto:
        """``list[torch.Tensor]`` -> ``TokenBatchProto``.

        Each sample must be a 1D tensor.
        """
        if not rows:
            return TokenBatchProto(torch.empty(0, dtype=torch.float32), torch.empty(0, dtype=torch.int32))
        for index, row in enumerate(rows):
            if row.ndim != 1:
                raise ValueError(
                    f"concat requires a 1D tensor per sample, got shape {tuple(row.shape)} at index {index}"
                )
        flat = [row.detach().reshape(-1).to(dtype=torch.float32, device="cpu").contiguous() for row in rows]
        lengths = torch.tensor([row.numel() for row in flat], dtype=torch.int32)
        data = flat[0] if len(flat) == 1 else torch.cat(flat)
        return TokenBatchProto(data, lengths)

    def chunk(self) -> list[torch.Tensor]:
        """``TokenBatchProto`` -> ``list[torch.Tensor]``.

        Split into one 1D tensor per sample.
        """
        if int(self.lengths.numel()) == 0:
            return []
        return list(self.data.split(tuple(int(length) for length in self.lengths)))


def get_greedy_pack_infos(data_indices: Sequence[int], num_tokens: Sequence[int], target: int) -> list[PackIndices]:
    """Group sample indices into sequential greedy packs without touching
    sample data.

    Samples are visited in the given order and appended to the current pack while they
    fit; the first non-fitting sample starts a new pack.

    Args:
        data_indices (Sequence[int]): Sample indices to schedule, in visit order.
        num_tokens (Sequence[int]): Training token length of each sample, aligned with
            ``data_indices``.
        target (int): Maximum token budget of one pack.

    Returns:
        list[PackIndices]: The greedy pack layout; every input index appears exactly
        once.
    """
    if len(data_indices) != len(num_tokens):
        raise ValueError("data_indices and num_tokens must have the same length")

    infos = get_pack_infos_by_soft_split(
        inds=list(range(len(data_indices))),
        dataset_id=0,
        num_tokens=np.asarray(num_tokens),
        pack_max_length=target,
    )
    return [[int(data_indices[position]) for position in info["indices"]] for info in infos]


def get_lpt_pack_infos(
    data_indices: Sequence[int],
    num_tokens: Sequence[int],
    pack_max_length: int,
    num_bins: int,
    dp_size: int,
) -> list[PackIndices]:
    """Assign samples with the longest-processing-time heuristic.

    Samples are placed from longest to shortest into the currently least-loaded pack that
    still has room. Equal loads prefer the smaller pack index. When a sample fits in no
    pack, ``num_bins`` grows by ``dp_size`` and the assignment restarts.

    Args:
        data_indices (Sequence[int]): Sample indices to place.
        num_tokens (Sequence[int]): Training token length of each sample, aligned with
            ``data_indices``.
        pack_max_length (int): Maximum token budget of one pack.
        num_bins (int): Initial number of packs. Grown by ``dp_size`` until every sample fits.
        dp_size (int): Data parallel size. The returned pack count is a multiple of this.

    Returns:
        list[PackIndices]: One entry per pack, including empty packs. Indices inside a pack
        follow assignment order.
    """
    if len(data_indices) != len(num_tokens):
        raise ValueError("data_indices and num_tokens must have the same length")
    if dp_size <= 0:
        raise ValueError(f"dp_size must be positive, got {dp_size}")
    for position, token_len in enumerate(num_tokens):
        if token_len > pack_max_length:
            raise ValueError(
                f"Single sample {data_indices[position]} seq len {token_len} exceeds pack_max_length {pack_max_length}"
            )

    order = sorted(range(len(data_indices)), key=lambda position: num_tokens[position], reverse=True)
    while True:
        heap = [(0, bin_index) for bin_index in range(num_bins)]
        heapq.heapify(heap)
        bins: list[PackIndices] = [[] for _ in range(num_bins)]
        feasible = True
        for position in order:
            load, bin_index = heap[0]
            token_len = num_tokens[position]
            if load + token_len <= pack_max_length:
                heapq.heapreplace(heap, (load + token_len, bin_index))
                bins[bin_index].append(int(data_indices[position]))
            else:
                feasible = False
                break
        if feasible:
            return bins
        num_bins += dp_size


def _partition_packs(packs: list[PackIndices], max_updates: int) -> list[list[PackIndices]]:
    """Split packs into optimizer steps as evenly as possible.

    Earlier steps receive one extra pack when the count is not divisible by ``max_updates``.
    """
    if not packs:
        return []
    num_updates = min(len(packs), max_updates)
    quotient, remainder = divmod(len(packs), num_updates)
    chunks: list[list[PackIndices]] = []
    offset = 0
    for chunk_index in range(num_updates):
        chunk_size = quotient + int(chunk_index < remainder)
        chunks.append(packs[offset : offset + chunk_size])
        offset += chunk_size
    return chunks


class RLDataPacker:
    """Build an index-only packing plan for RL training data.

    The packer owns scheduling decisions only. It never creates padding tensors,
    concatenates ``SequenceContext`` objects, or otherwise materializes a pack. Empty
    packs (``[]``) are scheduling-only padding slots: the training worker materializes
    them as all-padding packs of ``pack_max_length`` tokens.

    Args:
        pack_max_length (int): Maximum token budget of one pack.
        world_size (int): Total number of training workers.
        data_replicate_size (int): Number of workers holding one data replica.
        optimizer_steps (int): Configured optimizer steps per training iteration.
        pack_strategy (Literal["legacy", "greedy", "balance", "native", "lpt"]): Packing
            strategy. ``legacy`` reproduces main's sequential greedy pack,
            interleaved DP allocation and optimizer-step grouping; ``greedy`` fills
            spare capacity from a candidate buffer; ``balance`` length-groups samples
            before partitioning; ``native`` splits samples evenly
            across DP ranks before packing; ``lpt`` assigns longest samples to the least-loaded pack. Defaults to "legacy".
        pack_extra_buffer_size (int): Candidate buffer used by greedy gap filling.
            Zero disables gap filling. Defaults to 1000.
        pack_seed (int | None): Seed for randomized strategies such as ``balance``.
            Defaults to None.

    Ordering is a per-strategy decision: ``legacy`` and ``greedy`` shuffle the visit
    order before packing unless ``XTUNER_DETERMINISTIC`` is set, ``balance`` performs
    its own seeded length grouping, ``native`` keeps the input order, and ``lpt`` shuffles
    finished packs unless ``XTUNER_DETERMINISTIC`` is set.
    """

    def __init__(
        self,
        pack_max_length: int,
        world_size: int,
        data_replicate_size: int,
        optimizer_steps: int,
        pack_strategy: Literal["legacy", "greedy", "balance", "native", "lpt"] = "legacy",
        pack_seed: int | None = None,
        pack_extra_buffer_size: int = 1000,
    ):
        self.pack_max_length = pack_max_length
        self.world_size = world_size
        self.data_replicate_size = data_replicate_size
        self.optimizer_steps = optimizer_steps
        self.dp_size = self.world_size // self.data_replicate_size
        if pack_extra_buffer_size < 0:
            raise ValueError("pack_extra_buffer_size must be non-negative")
        self.pack_extra_buffer_size = pack_extra_buffer_size
        self.pack_seed = pack_seed
        self.split_size = 1024
        strategy_map = {
            "legacy": self._legacy_pack,
            "greedy": self._greedy_pack,
            "balance": self._balance_pack,
            "native": self._native_pack,
            "lpt": self._lpt_pack,
        }
        if pack_strategy not in strategy_map:
            raise ValueError(f"Unknown packing strategy: {pack_strategy}")
        self._pack_strategy = pack_strategy
        self._impl = strategy_map[pack_strategy]

    def pack(
        self,
        data_lengths: Sequence[int],
        *,
        teacher_ids: Sequence[int] | None = None,
        mm_patches: Sequence[int] | None = None,
    ) -> tuple[PackedDataIndices, int]:
        """Return the packed plan ``[dp][optimizer_step][pack][sample_index]``
        and the padding token count.

        Args:
            data_lengths (Sequence[int]): Training token length of every sample.
            teacher_ids (Sequence[int] | None): Optional per-sample training Teacher
                index. When ``pack_strategy="lpt"`` and multiple Teachers are present,
                samples are balanced across DP ranks per Teacher to avoid dummy
                Teacher forwards.
            mm_patches (Sequence[int] | None): Optional per-sample raw visual patch
                count. When ``pack_strategy="lpt"`` and multimodal samples are present,
                visual patches are balanced across DP ranks and aligned per optimizer
                step to reduce FSDP stragglers.

        Returns:
            tuple[PackedDataIndices, int]: The packed plan and the total padding tokens
            across all packs (including empty all-padding packs).

        Raises:
            ValueError: A single sample exceeds ``pack_max_length`` or auxiliary
                sequence lengths do not match ``data_lengths``.
        """
        if teacher_ids is not None and len(teacher_ids) != len(data_lengths):
            raise ValueError("teacher_ids and data_lengths must have the same length")
        if mm_patches is not None and len(mm_patches) != len(data_lengths):
            raise ValueError("mm_patches and data_lengths must have the same length")
        if not data_lengths:
            return [], 0
        for data_index, data_length in enumerate(data_lengths):
            if data_length > self.pack_max_length:
                raise ValueError(
                    f"Single sample {data_index} seq len {data_length} exceeds pack_max_length {self.pack_max_length}"
                )

        data_indices = list(range(len(data_lengths)))
        if self._pack_strategy == "lpt" and self._should_balance_lpt(teacher_ids, mm_patches):
            packed_data_indices = self._lpt_pack_balanced(data_indices, data_lengths, teacher_ids, mm_patches)
        else:
            packed_data_indices = self._impl(data_indices, data_lengths)
        padding_tokens = self._count_padding_tokens(packed_data_indices, data_lengths)
        return packed_data_indices, padding_tokens

    def plan(
        self,
        data_lengths: Sequence[int],
        *,
        teacher_ids: Sequence[int] | None = None,
        mm_patches: Sequence[int] | None = None,
    ) -> PackPlan:
        """Build the per-rank plan with global mapping and packing metrics.

        Args:
            data_lengths (Sequence[int]): Training token length of every sample.
            teacher_ids (Sequence[int] | None): Optional per-sample training Teacher index.
            mm_patches (Sequence[int] | None): Optional per-sample visual patch count.

        Returns:
            PackPlan: One ``RankPlan`` per DP rank plus packing statistics.
        """
        plan_begin = time.perf_counter()
        packed_plan, padding_tokens = self.pack(
            data_lengths,
            teacher_ids=teacher_ids,
            mm_patches=mm_patches,
        )
        ranks: list[RankPlan] = []
        for dp_plan in packed_plan:
            global_indices = tuple(sorted({index for step in dp_plan for pack in step for index in pack}))
            global_to_local = {global_index: local_index for local_index, global_index in enumerate(global_indices)}
            ranks.append(
                RankPlan(
                    global_indices=global_indices,
                    steps=tuple(
                        tuple(tuple(global_to_local[index] for index in pack) for pack in step) for step in dp_plan
                    ),
                )
            )
        real_tokens = sum(data_lengths)
        total_packs = sum(len(step) for dp_plan in packed_plan for step in dp_plan)
        total_tokens = real_tokens + padding_tokens
        metrics = {
            "packing/real_tokens": float(real_tokens),
            "packing/padding_tokens": float(padding_tokens),
            "packing/efficiency": real_tokens / total_tokens if total_tokens > 0 else 0.0,
            "packing/num_packs": float(total_packs),
            "packing/num_optimizer_steps": float(len(packed_plan[0])) if packed_plan else 0.0,
            "packing/plan_time_s": time.perf_counter() - plan_begin,
        }
        return PackPlan(tuple(ranks), metrics)

    def _legacy_pack(self, data_indices: list[int], data_lengths: Sequence[int]) -> PackedDataIndices:
        if not XTUNER_DETERMINISTIC:
            random.shuffle(data_indices)
        visit_lengths = [data_lengths[index] for index in data_indices]
        total_pack_indices = get_greedy_pack_infos(data_indices, visit_lengths, self.pack_max_length)
        # Interleaved DP allocation over a DP-multiple pack list, then per-rank
        # sequential optimizer-step grouping: this is the exact schedule the previous
        # controller + `iters_per_step` worker regrouping produced.
        pad_num = math.ceil(len(total_pack_indices) / self.dp_size) * self.dp_size - len(total_pack_indices)
        total_pack_indices.extend([[] for _ in range(pad_num)])

        packs_per_dp = len(total_pack_indices) // self.dp_size
        iters_per_step = max(1, math.ceil(packs_per_dp / self.optimizer_steps))
        actual_optimizer_steps = math.ceil(packs_per_dp / iters_per_step)

        packed_data_indices: PackedDataIndices = []
        for dp_rank in range(self.dp_size):
            dp_pack_indices = total_pack_indices[dp_rank :: self.dp_size]
            packed_data_indices.append(
                [
                    dp_pack_indices[step * iters_per_step : (step + 1) * iters_per_step]
                    for step in range(actual_optimizer_steps)
                ]
            )
        return packed_data_indices

    def _greedy_pack(self, data_indices: list[int], data_lengths: Sequence[int]) -> PackedDataIndices:
        if not XTUNER_DETERMINISTIC:
            random.shuffle(data_indices)
        visit_lengths = [data_lengths[index] for index in data_indices]
        lengths = np.asarray(visit_lengths)
        infos = get_pack_chunk_infos(
            # SFT consumes this list from its tail; reverse a private position list.
            inds=list(reversed(range(len(data_indices)))),
            dataset_id=0,
            target=self.pack_max_length,
            pack_extra_buffer_size=self.pack_extra_buffer_size,
            num_tokens=lengths,
            proxy_attn_flops=lengths,
        )
        total_pack_indices = [[data_indices[position] for position in info["indices"]] for info in infos]
        # Interleaved DP allocation over a DP-multiple pack list, then per-rank
        # sequential optimizer-step grouping: this is the exact schedule the previous
        # controller + `iters_per_step` worker regrouping produced.
        pad_num = math.ceil(len(total_pack_indices) / self.dp_size) * self.dp_size - len(total_pack_indices)
        total_pack_indices.extend([[] for _ in range(pad_num)])

        packs_per_dp = len(total_pack_indices) // self.dp_size
        iters_per_step = max(1, math.ceil(packs_per_dp / self.optimizer_steps))
        actual_optimizer_steps = math.ceil(packs_per_dp / iters_per_step)

        packed_data_indices: PackedDataIndices = []
        for dp_rank in range(self.dp_size):
            dp_pack_indices = total_pack_indices[dp_rank :: self.dp_size]
            packed_data_indices.append(
                [
                    dp_pack_indices[step * iters_per_step : (step + 1) * iters_per_step]
                    for step in range(actual_optimizer_steps)
                ]
            )
        return packed_data_indices

    def _balance_pack(
        self,
        data_indices: list[int],
        data_lengths: Sequence[int],
    ) -> PackedDataIndices:
        seed = self.pack_seed if self.pack_seed is not None else _BALANCE_DEFAULT_SEED
        torch_generator = torch.Generator().manual_seed(seed)
        random_generator = random.Random(seed)
        grouped_indices = get_length_grouped_indices(
            max_lengths=list(data_lengths),
            group_batch_size=len(data_indices),
            group_size=self.dp_size,
            torch_generator=torch_generator,
            random_generator=random_generator,
        )

        partitioned_indices: list[list[PackIndices]] = [
            [[] for _ in range(self.optimizer_steps)] for _ in range(self.dp_size)
        ]
        for i, data_index in enumerate(grouped_indices):
            dp_rank = i % self.dp_size
            step_idx = (i // self.dp_size) % self.optimizer_steps
            partitioned_indices[dp_rank][step_idx].append(int(data_index))

        packed_data_indices: PackedDataIndices = [
            [[] for _ in range(self.optimizer_steps)] for _ in range(self.dp_size)
        ]
        max_packs_per_step = [0] * self.optimizer_steps
        for dp_rank in range(self.dp_size):
            for step_idx in range(self.optimizer_steps):
                packed_step_indices = self._pack_indices(
                    partitioned_indices[dp_rank][step_idx],
                    data_lengths,
                )
                packed_data_indices[dp_rank][step_idx] = packed_step_indices
                max_packs_per_step[step_idx] = max(max_packs_per_step[step_idx], len(packed_step_indices))

        self._align_pack_count(packed_data_indices, max_packs_per_step)
        return packed_data_indices

    def _native_pack(
        self,
        data_indices: list[int],
        data_lengths: Sequence[int],
    ) -> PackedDataIndices:
        # Use private negative indices as scheduling-only padding slots. They are
        # removed from the returned plan and materialized as padding by workers.
        scheduled_indices = data_indices.copy()
        if len(scheduled_indices) % self.dp_size != 0:
            pad_num = self.dp_size - (len(scheduled_indices) % self.dp_size)
            scheduled_indices.extend(-(index + 1) for index in range(pad_num))

        batches_per_dp_group = np.array_split(scheduled_indices, self.dp_size)
        actual_optimizer_steps = min(len(batches_per_dp_group[0]), self.optimizer_steps)
        packed_data_indices: PackedDataIndices = [
            [[] for _ in range(actual_optimizer_steps)] for _ in range(self.dp_size)
        ]
        max_packs_per_step = [0] * actual_optimizer_steps

        for dp_rank, dp_worker_indices in enumerate(batches_per_dp_group):
            indices_for_optim_steps = np.array_split(dp_worker_indices, actual_optimizer_steps)
            for step_idx, step_indices_array in enumerate(indices_for_optim_steps):
                step_indices = [int(index) for index in step_indices_array]
                packed_step_indices = self._pack_indices(step_indices, data_lengths)
                packed_data_indices[dp_rank][step_idx] = packed_step_indices
                max_packs_per_step[step_idx] = max(max_packs_per_step[step_idx], len(packed_step_indices))

        self._align_pack_count(packed_data_indices, max_packs_per_step)
        return packed_data_indices

    def _lpt_pack(
        self,
        data_indices: list[int],
        data_lengths: Sequence[int],
    ) -> PackedDataIndices:
        num_tokens = [data_lengths[index] for index in data_indices]
        min_bins = self.optimizer_steps * self.dp_size
        cap_bins = math.ceil(math.ceil(sum(num_tokens) / self.pack_max_length) / self.dp_size) * self.dp_size
        packs = get_lpt_pack_infos(
            data_indices,
            num_tokens,
            self.pack_max_length,
            max(min_bins, cap_bins),
            self.dp_size,
        )
        # Length-sorted assignment correlates pack order with sequence length. Shuffle finished
        # packs so optimizer steps are not length-stratified.
        if not XTUNER_DETERMINISTIC:
            random.shuffle(packs)
        return [
            _partition_packs(packs[dp_rank :: self.dp_size], self.optimizer_steps) for dp_rank in range(self.dp_size)
        ]

    @staticmethod
    def _should_balance_lpt(
        teacher_ids: Sequence[int] | None,
        mm_patches: Sequence[int] | None,
    ) -> bool:
        has_multi_teacher = teacher_ids is not None and len(set(teacher_ids)) > 1
        has_mm = mm_patches is not None and any(patches > 0 for patches in mm_patches)
        return has_multi_teacher or has_mm

    def _lpt_pack_balanced(
        self,
        data_indices: list[int],
        data_lengths: Sequence[int],
        teacher_ids: Sequence[int] | None,
        mm_patches: Sequence[int] | None,
    ) -> PackedDataIndices:
        # Step 1: 按 Teacher 分组将样本均衡分配到各 DP rank，同时兼顾每组 Teacher 的
        # pack 数、视觉 patch 负载与全局 token 总量，避免 Teacher 阶段产生大量 dummy forward。
        patches = mm_patches if mm_patches is not None else [0] * len(data_lengths)
        dp_samples = self._assign_samples_to_dp(data_indices, data_lengths, teacher_ids, patches)

        # Step 2: 在各 DP rank 内部装箱，并对齐所有 DP rank 的总 pack 数。
        per_dp_packs = [
            self._pack_dp_bins(samples, data_lengths, patches, self.optimizer_steps) for samples in dp_samples
        ]
        target_packs = max(len(packs) for packs in per_dp_packs)
        for dp_rank, samples in enumerate(dp_samples):
            if len(per_dp_packs[dp_rank]) < target_packs:
                per_dp_packs[dp_rank] = self._pack_dp_bins(samples, data_lengths, patches, target_packs)

        # Step 3: 按 (视觉 patch 数, token 数) 降序对齐各 DP rank 的 pack 槽位，使同一
        # optimizer step 内各 DP 的视觉与文本计算量匹配；再按统一顺序打乱 step 避免长度分层。
        for packs in per_dp_packs:
            packs.sort(
                key=lambda pack: (
                    sum(patches[index] for index in pack),
                    sum(data_lengths[index] for index in pack),
                ),
                reverse=True,
            )

        partitioned = [_partition_packs(packs, self.optimizer_steps) for packs in per_dp_packs]
        num_steps = len(partitioned[0]) if partitioned else 0
        if not XTUNER_DETERMINISTIC and num_steps > 1:
            step_order = list(range(num_steps))
            random.shuffle(step_order)
            partitioned = [[rank_steps[step_idx] for step_idx in step_order] for rank_steps in partitioned]
        return partitioned

    def _assign_samples_to_dp(
        self,
        data_indices: list[int],
        data_lengths: Sequence[int],
        teacher_ids: Sequence[int] | None,
        mm_patches: Sequence[int],
    ) -> list[list[int]]:
        grouped: dict[int, list[int]] = {}
        for index in data_indices:
            group_id = teacher_ids[index] if teacher_ids is not None else 0
            grouped.setdefault(group_id, []).append(index)

        dp_samples: list[list[int]] = [[] for _ in range(self.dp_size)]
        dp_total_tokens = [0] * self.dp_size
        # 先处理总 token 更多的 Teacher 组，小负载组通过 dp_total_tokens 补齐全局均衡。
        ordered_groups = sorted(
            grouped.items(),
            key=lambda item: (-sum(data_lengths[index] for index in item[1]), item[0]),
        )
        for _, group_indices in ordered_groups:
            group_has_mm = any(mm_patches[index] > 0 for index in group_indices)
            group_bins: list[list[int]] = [[] for _ in range(self.dp_size)]
            group_tokens = [0] * self.dp_size
            group_patches = [0] * self.dp_size
            sorted_indices = sorted(
                group_indices,
                key=lambda index: (data_lengths[index], mm_patches[index]),
                reverse=True,
            )
            for index in sorted_indices:
                length = data_lengths[index]
                patch_count = mm_patches[index]
                best_dp = 0
                best_bin: int | None = None
                best_key: tuple[int, int, int, int, int] | None = None
                for dp_rank in range(self.dp_size):
                    bins = group_bins[dp_rank]
                    fit_bin: int | None = None
                    min_load = self.pack_max_length + 1
                    for bin_idx, bin_load in enumerate(bins):
                        if bin_load + length <= self.pack_max_length and bin_load < min_load:
                            min_load = bin_load
                            fit_bin = bin_idx
                    new_num_bins = len(bins) if fit_bin is not None else len(bins) + 1
                    key = (
                        new_num_bins,
                        group_patches[dp_rank] if group_has_mm else 0,
                        group_tokens[dp_rank],
                        dp_total_tokens[dp_rank],
                        dp_rank,
                    )
                    if best_key is None or key < best_key:
                        best_key = key
                        best_dp = dp_rank
                        best_bin = fit_bin

                if best_bin is not None:
                    group_bins[best_dp][best_bin] += length
                else:
                    group_bins[best_dp].append(length)
                group_tokens[best_dp] += length
                group_patches[best_dp] += patch_count
                dp_total_tokens[best_dp] += length
                dp_samples[best_dp].append(index)
        return dp_samples

    def _pack_dp_bins(
        self,
        indices: list[int],
        data_lengths: Sequence[int],
        mm_patches: Sequence[int],
        num_bins: int,
    ) -> list[PackIndices]:
        if not indices:
            return [[] for _ in range(num_bins)]
        if not any(mm_patches[index] > 0 for index in indices):
            return get_lpt_pack_infos(
                indices,
                [data_lengths[index] for index in indices],
                self.pack_max_length,
                num_bins,
                dp_size=1,
            )

        mm_order = sorted(
            (index for index in indices if mm_patches[index] > 0),
            key=lambda index: (mm_patches[index], data_lengths[index]),
            reverse=True,
        )
        text_order = sorted(
            (index for index in indices if mm_patches[index] == 0),
            key=lambda index: data_lengths[index],
            reverse=True,
        )
        bins_count = num_bins
        while True:
            bins: list[PackIndices] = [[] for _ in range(bins_count)]
            bin_tokens = [0] * bins_count
            bin_patches = [0] * bins_count
            feasible = True

            for index in mm_order:
                length = data_lengths[index]
                candidates = [b for b in range(bins_count) if bin_tokens[b] + length <= self.pack_max_length]
                if not candidates:
                    feasible = False
                    break
                best_bin = min(candidates, key=lambda b: (bin_patches[b], bin_tokens[b], b))
                bins[best_bin].append(index)
                bin_tokens[best_bin] += length
                bin_patches[best_bin] += mm_patches[index]

            if feasible:
                for index in text_order:
                    length = data_lengths[index]
                    candidates = [b for b in range(bins_count) if bin_tokens[b] + length <= self.pack_max_length]
                    if not candidates:
                        feasible = False
                        break
                    best_bin = min(candidates, key=lambda b: (bin_tokens[b], b))
                    bins[best_bin].append(index)
                    bin_tokens[best_bin] += length

            if feasible:
                return bins
            bins_count += 1

    def _pack_indices(self, data_indices: Sequence[int], data_lengths: Sequence[int]) -> OptimizerStepPackIndices:
        scheduled_lengths = [self._get_scheduled_length(data_index, data_lengths) for data_index in data_indices]
        if sum(scheduled_lengths) > self.pack_max_length:
            packs = get_greedy_pack_infos(data_indices, scheduled_lengths, self.pack_max_length)
        else:
            packs = [[int(data_index) for data_index in data_indices]]
        return [[data_index for data_index in pack if data_index >= 0] for pack in packs]

    def _get_scheduled_length(self, data_index: int, data_lengths: Sequence[int]) -> int:
        if data_index >= 0:
            return data_lengths[data_index]
        return min(self.split_size, self.pack_max_length)

    def _align_pack_count(self, packed_data_indices: PackedDataIndices, max_packs_per_step: Sequence[int]) -> None:
        for step_idx, max_packs in enumerate(max_packs_per_step):
            for dp_rank in range(self.dp_size):
                missing_packs = max_packs - len(packed_data_indices[dp_rank][step_idx])
                packed_data_indices[dp_rank][step_idx].extend([[] for _ in range(missing_packs)])

    def _count_padding_tokens(
        self,
        packed_data_indices: PackedDataIndices,
        data_lengths: Sequence[int],
    ) -> int:
        total_packs = 0
        scheduled_tokens = 0
        seen_indices: list[int] = []
        for dp_rank_indices in packed_data_indices:
            for step_indices in dp_rank_indices:
                total_packs += len(step_indices)
                for pack_indices in step_indices:
                    seen_indices.extend(pack_indices)
                    pack_tokens = sum(data_lengths[data_index] for data_index in pack_indices)
                    if pack_tokens > self.pack_max_length:
                        raise RuntimeError(f"Pack tokens {pack_tokens} exceed pack_max_length {self.pack_max_length}")
                    scheduled_tokens += pack_tokens

        if sorted(seen_indices) != list(range(len(data_lengths))):
            raise RuntimeError("Packing plan must contain every data index exactly once")
        return total_packs * self.pack_max_length - scheduled_tokens
