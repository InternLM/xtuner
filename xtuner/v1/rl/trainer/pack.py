from __future__ import annotations

import heapq
import itertools
import math
import random
import time
from collections.abc import Callable, Sequence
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


def check_pack_align(pack_align: int | None, pack_max_length: int) -> None:
    """Validate a pack alignment against the pack budget.

    Args:
        pack_align (int | None): Tail alignment of one pack; ``None`` pads every pack to
            ``pack_max_length``.
        pack_max_length (int): Maximum token budget of one pack. ``pack_align`` must divide it so
            that no aligned pack exceeds the budget.
    """
    if pack_align is None:
        return
    if pack_align <= 0:
        raise ValueError(f"pack_align must be positive, got {pack_align}")
    if pack_max_length % pack_align:
        raise ValueError(f"pack_align {pack_align} must divide pack_max_length {pack_max_length}")


def pack_capacity(real_tokens: int, pack_max_length: int, pack_align: int | None) -> int:
    """Token capacity of one pack holding ``real_tokens`` tokens.

    Args:
        real_tokens (int): Sum of the sample lengths in the pack; zero for an empty pack.
        pack_max_length (int): Maximum token budget of one pack.
        pack_align (int | None): Tail alignment of one pack. ``None`` gives every pack
            ``pack_max_length``; otherwise a pack takes the smallest multiple of ``pack_align``
            that holds its tokens, and an empty pack takes one multiple.

    Returns:
        int: The pack's padded token count.
    """
    if pack_align is None:
        return pack_max_length
    return max(pack_align, -(-real_tokens // pack_align) * pack_align)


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
    them as all-padding packs of :func:`pack_capacity` tokens.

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
        pack_align (int | None): Tail alignment of one pack. ``None`` pads every pack to
            ``pack_max_length``; an integer pads it to the smallest multiple that holds its
            samples, so the model runs on the padding that is left. Must divide
            ``pack_max_length``. Defaults to None.
        pack_order (Literal["plan", "longest_first"]): Order of the packs inside one DP
            rank's optimizer step. FSDP synchronizes every rank per pack, so
            ``longest_first`` runs the ranks' padded-longest packs in the same slots and
            keeps the slowest pack of each slot small; it sorts by padded length, then by
            the samples' squared lengths (the attention cost). ``plan`` keeps the
            strategy's order. Defaults to "plan".

    Ordering is a per-strategy decision: ``legacy`` and ``greedy`` shuffle the visit
    order before packing unless ``XTUNER_DETERMINISTIC`` is set, ``balance`` performs
    its own seeded length grouping, ``native`` keeps the input order, and ``lpt`` shuffles
    finished packs on the baseline path (or shuffles equal-load tie runs and shared
    step/slot orders on the balanced path) unless ``XTUNER_DETERMINISTIC`` is set.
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
        pack_align: int | None = None,
        pack_order: Literal["plan", "longest_first"] = "plan",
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
        check_pack_align(pack_align, pack_max_length)
        self.pack_align = pack_align
        if pack_order not in ("plan", "longest_first"):
            raise ValueError(f"Unknown pack order: {pack_order}")
        self.pack_order = pack_order
        self.split_size = 1024
        strategy_map: dict[str, Callable[[list[int], Sequence[int]], PackedDataIndices]] = {
            "legacy": self._legacy_pack,
            "greedy": self._greedy_pack,
            "balance": self._balance_pack,
            "native": self._native_pack,
            "lpt": self._lpt_pack,
        }
        if pack_strategy not in strategy_map:
            raise ValueError(f"Unknown packing strategy: {pack_strategy}")
        self.pack_strategy = pack_strategy
        self._impl = strategy_map[pack_strategy]

    @property
    def supports_load_balance(self) -> bool:
        """Whether this packer consumes ``teacher_indices`` /
        ``mm_patch_counts`` for cross-DP load balancing."""
        return self.pack_strategy == "lpt" and self.dp_size > 1

    def pack(
        self,
        data_lengths: Sequence[int],
        *,
        teacher_indices: Sequence[int] | None = None,
        mm_patch_counts: Sequence[int] | None = None,
    ) -> tuple[PackedDataIndices, int]:
        """Return the packed plan ``[dp][optimizer_step][pack][sample_index]``
        and the padding token count.

        Args:
            data_lengths (Sequence[int]): Training token length of every sample.
            teacher_indices (Sequence[int] | None): Optional per-sample training
                Teacher index balanced across DP ranks under ``lpt``.
            mm_patch_counts (Sequence[int] | None): Optional per-sample non-negative
                integer visual patch count balanced across DP ranks under ``lpt``.
                Load balancing is heuristic and is not trial-atomic; hard guarantees are
                capacity, full coverage, and cross-DP alignment. When multiple training
                Teachers are active, grouping prioritizes Teacher-round and visual load
                balance without enforcing zero Student pack inflation over global LPT,
                whereas single/no-Teacher text and pure-visual paths preserve global LPT
                pack counts.

        Returns:
            tuple[PackedDataIndices, int]: The packed plan and the total padding tokens
            across all packs (including empty all-padding packs).

        Raises:
            ValueError: A single sample exceeds ``pack_max_length``, or
                ``teacher_indices`` / ``mm_patch_counts`` have mismatched lengths or
                invalid values.
        """
        for name, values in (("teacher_indices", teacher_indices), ("mm_patch_counts", mm_patch_counts)):
            if values is not None and len(values) != len(data_lengths):
                raise ValueError(f"{name} length {len(values)} must match data_lengths length {len(data_lengths)}")
        if mm_patch_counts is not None and any(count < 0 for count in mm_patch_counts):
            raise ValueError("mm_patch_counts must be non-negative")
        if not data_lengths:
            return [], 0
        for data_index, data_length in enumerate(data_lengths):
            if data_length > self.pack_max_length:
                raise ValueError(
                    f"Single sample {data_index} seq len {data_length} exceeds pack_max_length {self.pack_max_length}"
                )

        data_indices = list(range(len(data_lengths)))
        if self.supports_load_balance and (teacher_indices is not None or mm_patch_counts is not None):
            packed_data_indices = self._lpt_pack(
                data_indices, data_lengths, teacher_indices=teacher_indices, mm_patch_counts=mm_patch_counts
            )
        else:
            packed_data_indices = self._impl(data_indices, data_lengths)
        self._order_packs(packed_data_indices, data_lengths)
        padding_tokens = self._count_padding_tokens(packed_data_indices, data_lengths)
        return packed_data_indices, padding_tokens

    def plan(
        self,
        data_lengths: Sequence[int],
        *,
        teacher_indices: Sequence[int] | None = None,
        mm_patch_counts: Sequence[int] | None = None,
    ) -> PackPlan:
        """Build the per-rank plan with global mapping and packing metrics.

        See ``pack`` for ``data_lengths``, ``teacher_indices``, and ``mm_patch_counts``.
        """
        plan_begin = time.perf_counter()
        packed_plan, padding_tokens = self.pack(
            data_lengths, teacher_indices=teacher_indices, mm_patch_counts=mm_patch_counts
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
        *,
        teacher_indices: Sequence[int] | None = None,
        mm_patch_counts: Sequence[int] | None = None,
    ) -> PackedDataIndices:
        min_per_dp = max(self.optimizer_steps, math.ceil(sum(data_lengths) / (self.pack_max_length * self.dp_size)))
        has_mm_patches = mm_patch_counts is not None and any(mm_patch_counts)
        active_mm_patches = mm_patch_counts if has_mm_patches else None

        def pack_load_key(pack: PackIndices) -> tuple[int, int]:
            patch_sum = sum(active_mm_patches[index] for index in pack) if active_mm_patches is not None else 0
            return (patch_sum, sum(data_lengths[index] for index in pack))

        # 1. Multi-teacher heuristic: assign per-teacher samples across DP ranks and pack each rank
        # locally with LPT, prioritizing cross-DP Teacher round and visual load balance.
        if self.dp_size > 1 and teacher_indices is not None and len(set(teacher_indices)) > 1:
            per_dp: list[list[PackIndices]] = []
            for samples in self._assign_grouped_samples_to_dp(
                data_indices, data_lengths, teacher_indices, active_mm_patches
            ):
                sample_lengths = [data_lengths[index] for index in samples]
                init_bins = max(self.optimizer_steps, math.ceil(sum(sample_lengths) / self.pack_max_length))
                per_dp.append(get_lpt_pack_infos(samples, sample_lengths, self.pack_max_length, init_bins, dp_size=1))

            target_packs = max(len(packs) for packs in per_dp)
            for dp_rank, packs in enumerate(per_dp):
                non_empty = sorted((p for p in packs if p), key=pack_load_key, reverse=True)
                ordered: list[PackIndices] = []
                for _, run_iter in itertools.groupby(non_empty, key=pack_load_key):
                    run = list(run_iter)
                    if len(run) > 1:
                        if XTUNER_DETERMINISTIC:
                            shift = dp_rank % len(run)
                            run = run[shift:] + run[:shift]
                        else:
                            random.shuffle(run)
                    ordered.extend(run)
                ordered.extend([] for _ in range(target_packs - len(ordered)))
                per_dp[dp_rank] = ordered
            return self._schedule_balanced_packs(per_dp, data_lengths, active_mm_patches)

        # 2. Global LPT path (baseline or visual-load balanced).
        packs = get_lpt_pack_infos(
            data_indices, data_lengths, self.pack_max_length, min_per_dp * self.dp_size, self.dp_size
        )
        if self.dp_size <= 1 or not has_mm_patches:
            # Length-sorted assignment correlates pack order with sequence length. Shuffle finished
            # packs so optimizer steps are not length-stratified.
            if not XTUNER_DETERMINISTIC:
                random.shuffle(packs)
            return [
                _partition_packs(packs[dp_rank :: self.dp_size], self.optimizer_steps)
                for dp_rank in range(self.dp_size)
            ]

        # 3. Visual-load balanced global path: row-wise snake assignment preserves global pack
        # count (zero Student pack inflation) and aligns per-micro-step visual loads across DP.
        packs.sort(key=pack_load_key, reverse=True)
        rows = [
            packs[i : i + self.dp_size][::-1] if (i // self.dp_size) % 2 else packs[i : i + self.dp_size]
            for i in range(0, len(packs), self.dp_size)
        ]
        return self._schedule_balanced_packs([list(col) for col in zip(*rows)], data_lengths, active_mm_patches)

    def _assign_grouped_samples_to_dp(
        self,
        data_indices: list[int],
        data_lengths: Sequence[int],
        teacher_indices: Sequence[int],
        mm_patch_counts: Sequence[int] | None,
    ) -> list[list[int]]:
        grouped: dict[int, list[int]] = {}
        for index in data_indices:
            grouped.setdefault(teacher_indices[index], []).append(index)

        ordered_groups = sorted(
            grouped.items(),
            key=lambda item: (-sum(data_lengths[index] for index in item[1]), item[0]),
        )
        dp_samples: list[list[int]] = [[] for _ in range(self.dp_size)]
        dp_total_tokens = [0] * self.dp_size
        dp_total_patches = [0] * self.dp_size

        for _, group_indices in ordered_groups:
            group_indices.sort(
                key=lambda index: (data_lengths[index], mm_patch_counts[index] if mm_patch_counts is not None else 0),
                reverse=True,
            )
            # Each DP keeps a min-heap of per-teacher bin token loads so checking whether a sample
            # fits into the least-loaded bin is O(1) and updating it is O(log B).
            group_bins: list[list[int]] = [[] for _ in range(self.dp_size)]
            group_tokens = [0] * self.dp_size
            group_patches = [0] * self.dp_size

            for index in group_indices:
                length = data_lengths[index]
                patches = mm_patch_counts[index] if mm_patch_counts is not None else 0
                best_dp = min(
                    range(self.dp_size),
                    key=lambda dp: (
                        len(group_bins[dp])
                        + (0 if group_bins[dp] and group_bins[dp][0] + length <= self.pack_max_length else 1),
                        dp_total_patches[dp] if patches > 0 else 0,
                        group_patches[dp] if patches > 0 else 0,
                        group_tokens[dp],
                        dp_total_tokens[dp],
                        dp,
                    ),
                )
                bins = group_bins[best_dp]
                if bins and bins[0] + length <= self.pack_max_length:
                    heapq.heapreplace(bins, bins[0] + length)
                else:
                    heapq.heappush(bins, length)
                dp_samples[best_dp].append(index)
                group_tokens[best_dp] += length
                dp_total_tokens[best_dp] += length
                group_patches[best_dp] += patches
                dp_total_patches[best_dp] += patches

        return dp_samples

    def _schedule_balanced_packs(
        self,
        per_dp: list[list[PackIndices]],
        data_lengths: Sequence[int],
        mm_patch_counts: Sequence[int] | None = None,
    ) -> PackedDataIndices:
        """Schedule per-DP sorted packs across optimizer steps.

        Slots are interleaved by ``slot % num_steps`` so multi-pack steps mix heavy and light
        packs while keeping each micro-batch slot aligned across DP ranks. When any step still
        has zero visual packs, intra-DP swaps spread visual packs across optimizer steps while
        preserving cross-DP slot counts.
        """
        width = len(per_dp[0])
        num_steps = self.optimizer_steps
        slots = [list(range(step, width, num_steps)) for step in range(num_steps)]
        if not XTUNER_DETERMINISTIC:
            random.shuffle(slots)
            for row in slots:
                random.shuffle(row)
        partitioned: PackedDataIndices = [[[packs[i] for i in row] for row in slots] for packs in per_dp]

        # Drop globally empty steps synchronously across all DP ranks to prevent zero-gradient optimizer steps.
        valid_steps = [step for step in range(num_steps) if any(pack for rank in partitioned for pack in rank[step])]
        result = (
            partitioned
            if len(valid_steps) == num_steps
            else [[rank[step] for step in valid_steps] for rank in partitioned]
        )
        if mm_patch_counts is not None:
            self._spread_sparse_mm_across_steps(result, data_lengths, mm_patch_counts)
        return result

    def _spread_sparse_mm_across_steps(
        self,
        partitioned: PackedDataIndices,
        data_lengths: Sequence[int],
        mm_patch_counts: Sequence[int],
    ) -> None:
        num_steps = len(partitioned[0])
        if num_steps <= 1:
            return

        def is_mm(pack: PackIndices) -> bool:
            return any(mm_patch_counts[index] > 0 for index in pack)

        def pack_len(pack: PackIndices) -> int:
            return sum(data_lengths[index] for index in pack)

        step_mm = [sum(1 for rank in partitioned for pack in rank[step] if is_mm(pack)) for step in range(num_steps)]
        if min(step_mm) > 0 or max(step_mm) <= 1:
            return

        while True:
            src = max(range(num_steps), key=step_mm.__getitem__)
            dst = min(range(num_steps), key=step_mm.__getitem__)
            if step_mm[src] - step_mm[dst] <= 1:
                break

            src_mm = [sum(1 for pack in rank[src] if is_mm(pack)) for rank in partitioned]
            dst_mm = [sum(1 for pack in rank[dst] if is_mm(pack)) for rank in partitioned]
            slot_dst_mm = [
                sum(1 for rank in partitioned if is_mm(rank[dst][di])) for di in range(len(partitioned[0][dst]))
            ]
            candidates = [
                (
                    not dst_pack,
                    dst_mm[dp],
                    -src_mm[dp],
                    -slot_dst_mm[di],
                    abs(pack_len(src_pack) - pack_len(dst_pack)),
                    dp,
                    si,
                    di,
                )
                for dp, rank in enumerate(partitioned)
                for si, src_pack in enumerate(rank[src])
                if is_mm(src_pack)
                for di, dst_pack in enumerate(rank[dst])
                if not is_mm(dst_pack)
            ]
            if not candidates:
                break

            _, _, _, _, _, dp, si, di = min(candidates)
            partitioned[dp][src][si], partitioned[dp][dst][di] = partitioned[dp][dst][di], partitioned[dp][src][si]
            step_mm[src] -= 1
            step_mm[dst] += 1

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

    def _order_packs(self, packed_data_indices: PackedDataIndices, data_lengths: Sequence[int]) -> None:
        if self.pack_order == "plan":
            return
        for dp_plan in packed_data_indices:
            for step in dp_plan:
                step.sort(
                    key=lambda pack: (
                        pack_capacity(sum(data_lengths[i] for i in pack), self.pack_max_length, self.pack_align),
                        sum(data_lengths[i] ** 2 for i in pack),
                    ),
                    reverse=True,
                )

    def _count_padding_tokens(
        self,
        packed_data_indices: PackedDataIndices,
        data_lengths: Sequence[int],
    ) -> int:
        if len(packed_data_indices) != self.dp_size:
            raise RuntimeError(
                f"Packing plan DP rank count {len(packed_data_indices)} does not match dp_size {self.dp_size}"
            )
        expected_step_pack_counts = [len(step_indices) for step_indices in packed_data_indices[0]]
        padded_tokens = 0
        seen_indices: list[int] = []
        for dp_rank, dp_rank_indices in enumerate(packed_data_indices):
            step_pack_counts = [len(step_indices) for step_indices in dp_rank_indices]
            if step_pack_counts != expected_step_pack_counts:
                raise RuntimeError(
                    "Packing plan pack counts per step mismatch across DP ranks: "
                    f"rank 0 has {expected_step_pack_counts}, rank {dp_rank} has {step_pack_counts}"
                )
            for step_indices in dp_rank_indices:
                for pack_indices in step_indices:
                    seen_indices.extend(pack_indices)
                    pack_tokens = sum(data_lengths[data_index] for data_index in pack_indices)
                    if pack_tokens > self.pack_max_length:
                        raise RuntimeError(f"Pack tokens {pack_tokens} exceed pack_max_length {self.pack_max_length}")
                    padded_tokens += pack_capacity(pack_tokens, self.pack_max_length, self.pack_align)

        if sorted(seen_indices) != list(range(len(data_lengths))):
            raise RuntimeError("Packing plan must contain every data index exactly once")
        return padded_tokens - sum(data_lengths)
