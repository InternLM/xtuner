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
        """Whether this packer consumes ``group_ids`` / ``aux_loads`` for
        cross-DP load balancing."""
        return self.pack_strategy == "lpt" and self.dp_size > 1

    def pack(
        self,
        data_lengths: Sequence[int],
        *,
        group_ids: Sequence[int] | None = None,
        aux_loads: Sequence[int] | None = None,
    ) -> tuple[PackedDataIndices, int]:
        """Return the packed plan ``[dp][optimizer_step][pack][sample_index]``
        and the padding token count.

        Args:
            data_lengths (Sequence[int]): Training token length of every sample.
            group_ids (Sequence[int] | None): Optional per-sample group id (e.g.
                training Teacher index) balanced across DP ranks under ``lpt``.
            aux_loads (Sequence[int] | None): Optional per-sample non-negative integer
                auxiliary load (e.g. visual patch count) balanced across DP ranks under ``lpt``.

        Returns:
            tuple[PackedDataIndices, int]: The packed plan and the total padding tokens
            across all packs (including empty all-padding packs).

        Raises:
            ValueError: A single sample exceeds ``pack_max_length``, or ``group_ids`` /
                ``aux_loads`` have mismatched lengths or invalid values.
        """
        for name, values in (("group_ids", group_ids), ("aux_loads", aux_loads)):
            if values is not None and len(values) != len(data_lengths):
                raise ValueError(f"{name} length {len(values)} must match data_lengths length {len(data_lengths)}")
        if group_ids is not None:
            for data_index, group_id in enumerate(group_ids):
                if type(group_id) is not int:
                    raise ValueError(f"group_ids[{data_index}] must be an int, got {group_id!r}")
        if aux_loads is not None:
            for data_index, load in enumerate(aux_loads):
                if type(load) is not int or load < 0:
                    raise ValueError(f"aux_loads[{data_index}] must be a non-negative int, got {load!r}")
        if not data_lengths:
            return [], 0
        for data_index, data_length in enumerate(data_lengths):
            if data_length > self.pack_max_length:
                raise ValueError(
                    f"Single sample {data_index} seq len {data_length} exceeds pack_max_length {self.pack_max_length}"
                )

        data_indices = list(range(len(data_lengths)))
        if self.supports_load_balance and (group_ids is not None or aux_loads is not None):
            packed_data_indices = self._lpt_pack(data_indices, data_lengths, group_ids=group_ids, aux_loads=aux_loads)
        else:
            packed_data_indices = self._impl(data_indices, data_lengths)
        padding_tokens = self._count_padding_tokens(packed_data_indices, data_lengths)
        return packed_data_indices, padding_tokens

    def plan(
        self,
        data_lengths: Sequence[int],
        *,
        group_ids: Sequence[int] | None = None,
        aux_loads: Sequence[int] | None = None,
    ) -> PackPlan:
        """Build the per-rank plan with global mapping and packing metrics.

        See ``pack`` for ``data_lengths``, ``group_ids``, and ``aux_loads``.
        """
        plan_begin = time.perf_counter()
        packed_plan, padding_tokens = self.pack(data_lengths, group_ids=group_ids, aux_loads=aux_loads)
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
        group_ids: Sequence[int] | None = None,
        aux_loads: Sequence[int] | None = None,
    ) -> PackedDataIndices:
        min_per_dp = max(self.optimizer_steps, math.ceil(sum(data_lengths) / (self.pack_max_length * self.dp_size)))
        has_aux_loads = bool(aux_loads and any(aux_loads))
        loads = aux_loads if aux_loads is not None else [0] * len(data_lengths)

        def pack_load_key(pack: PackIndices) -> tuple[int, int]:
            return (sum(loads[index] for index in pack), sum(data_lengths[index] for index in pack))

        def run_global_lpt() -> list[PackIndices]:
            return get_lpt_pack_infos(
                data_indices, data_lengths, self.pack_max_length, min_per_dp * self.dp_size, self.dp_size
            )

        # 1. Multi-group heuristic: assign per-group samples across DP ranks and pack each rank
        # locally with LPT; keep it whenever it fits within global LPT's Student pack budget.
        global_packs: list[PackIndices] | None = None
        if self.dp_size > 1 and group_ids is not None and len(set(group_ids)) > 1:
            per_dp: list[list[PackIndices]] = []
            for samples in self._assign_grouped_samples_to_dp(data_indices, data_lengths, group_ids, loads):
                s_lens = [data_lengths[index] for index in samples]
                init_bins = max(self.optimizer_steps, math.ceil(sum(s_lens) / self.pack_max_length))
                per_dp.append(get_lpt_pack_infos(samples, s_lens, self.pack_max_length, init_bins, dp_size=1))
            target_packs = max(len(packs) for packs in per_dp)
            if target_packs > min_per_dp:
                global_packs = run_global_lpt()
            if global_packs is None or target_packs <= len(global_packs) // self.dp_size:
                for dp_rank, packs in enumerate(per_dp):
                    packs.sort(key=pack_load_key, reverse=True)
                    ordered: list[PackIndices] = []
                    for (non_empty, _), run_iter in itertools.groupby(
                        packs, key=lambda p: (bool(p), pack_load_key(p))
                    ):
                        run = list(run_iter)
                        if non_empty and len(run) > 1:
                            if XTUNER_DETERMINISTIC:
                                shift = dp_rank % len(run)
                                run = run[shift:] + run[:shift]
                            else:
                                random.shuffle(run)
                        ordered.extend(run)
                    ordered.extend([] for _ in range(target_packs - len(ordered)))
                    per_dp[dp_rank] = ordered
                return self._schedule_balanced_packs(per_dp)

        # 2. Global LPT path (baseline or over-budget fallback).
        packs = global_packs if global_packs is not None else run_global_lpt()
        if self.dp_size <= 1 or (not has_aux_loads and (global_packs is None or all(packs))):
            # Length-sorted assignment correlates pack order with sequence length. Shuffle finished
            # packs so optimizer steps are not length-stratified.
            if not XTUNER_DETERMINISTIC:
                random.shuffle(packs)
            return [
                _partition_packs(packs[dp_rank :: self.dp_size], self.optimizer_steps)
                for dp_rank in range(self.dp_size)
            ]

        # 3. Auxiliary-load balanced global path: row-wise snake assignment preserves global pack
        # count (zero Student pack inflation) and aligns per-micro-step visual loads across DP.
        packs.sort(key=pack_load_key, reverse=True)
        rows = [
            packs[i : i + self.dp_size][::-1] if (i // self.dp_size) % 2 else packs[i : i + self.dp_size]
            for i in range(0, len(packs), self.dp_size)
        ]
        return self._schedule_balanced_packs([list(col) for col in zip(*rows)])

    def _assign_grouped_samples_to_dp(
        self,
        data_indices: list[int],
        data_lengths: Sequence[int],
        group_ids: Sequence[int],
        aux_loads: Sequence[int],
    ) -> list[list[int]]:
        grouped: dict[int, list[int]] = {}
        for index in data_indices:
            grouped.setdefault(group_ids[index], []).append(index)

        ordered_groups = sorted(
            grouped.items(),
            key=lambda item: (-sum(data_lengths[index] for index in item[1]), item[0]),
        )
        dp_samples: list[list[int]] = [[] for _ in range(self.dp_size)]
        dp_total_tokens = [0] * self.dp_size
        dp_total_aux = [0] * self.dp_size

        for _, group_indices in ordered_groups:
            group_indices.sort(key=lambda index: (data_lengths[index], aux_loads[index]), reverse=True)
            # Each DP keeps a min-heap of per-group bin token loads so checking whether a sample
            # fits into the least-loaded bin is O(1) and updating it is O(log B).
            group_bins: list[list[int]] = [[] for _ in range(self.dp_size)]
            group_tokens = [0] * self.dp_size
            group_aux = [0] * self.dp_size

            for index in group_indices:
                length = data_lengths[index]
                aux = aux_loads[index]
                best_dp = min(
                    range(self.dp_size),
                    key=lambda dp: (
                        len(group_bins[dp])
                        + (0 if group_bins[dp] and group_bins[dp][0] + length <= self.pack_max_length else 1),
                        dp_total_aux[dp] if aux > 0 else 0,
                        group_aux[dp] if aux > 0 else 0,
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
                group_aux[best_dp] += aux
                dp_total_aux[best_dp] += aux

        return dp_samples

    def _schedule_balanced_packs(self, per_dp: list[list[PackIndices]]) -> PackedDataIndices:
        """Schedule per-DP sorted packs across optimizer steps.

        Slots are interleaved by ``slot % num_steps`` so multi-pack steps mix heavy and light
        packs while keeping each micro-batch slot aligned across DP ranks. Note that when
        ``width == optimizer_steps`` (one pack per DP per step), cross-DP micro-step alignment
        takes precedence over intra-step modality mixing.
        """
        width = len(per_dp[0])
        num_steps = self.optimizer_steps
        slots = [list(range(step, width, num_steps)) for step in range(num_steps)]
        if not XTUNER_DETERMINISTIC:
            random.shuffle(slots)
            for row in slots:
                random.shuffle(row)
        partitioned: PackedDataIndices = [[[packs[i] for i in row] for row in slots] for packs in per_dp]

        # When sparse batches produce globally empty steps, rebalance real packs across steps
        # within the fixed per-DP slot matrix and drop any remaining globally empty steps.
        step_non_empty = [
            [(dp, slot) for dp, rank in enumerate(partitioned) for slot, pack in enumerate(rank[step]) if pack]
            for step in range(num_steps)
        ]
        if any(not entries for entries in step_non_empty):
            while True:
                order = sorted(range(num_steps), key=lambda step: len(step_non_empty[step]))
                move = None
                for target in order:
                    target_empty = {
                        dp: slot
                        for dp, rank in enumerate(partitioned)
                        for slot, pk in enumerate(rank[target])
                        if not pk
                    }
                    move = next(
                        (
                            (donor, idx, target, target_empty[dp])
                            for donor in reversed(order)
                            if len(step_non_empty[donor]) > len(step_non_empty[target]) + 1
                            for idx in range(len(step_non_empty[donor]) - 1, -1, -1)
                            if (dp := step_non_empty[donor][idx][0]) in target_empty
                        ),
                        None,
                    )
                    if move is not None:
                        break
                if move is None:
                    break
                donor, idx, target, target_slot = move
                dp, donor_slot = step_non_empty[donor].pop(idx)
                partitioned[dp][target][target_slot] = partitioned[dp][donor][donor_slot]
                partitioned[dp][donor][donor_slot] = []
                step_non_empty[target].append((dp, target_slot))
        valid_steps = [step for step, entries in enumerate(step_non_empty) if entries]
        return [[rank[step] for step in valid_steps] for rank in partitioned]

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
        if len(packed_data_indices) != self.dp_size:
            raise RuntimeError(
                f"Packing plan DP rank count {len(packed_data_indices)} does not match dp_size {self.dp_size}"
            )
        expected_step_pack_counts = [len(step_indices) for step_indices in packed_data_indices[0]]
        total_packs = 0
        scheduled_tokens = 0
        seen_indices: list[int] = []
        for dp_rank, dp_rank_indices in enumerate(packed_data_indices):
            step_pack_counts = [len(step_indices) for step_indices in dp_rank_indices]
            if step_pack_counts != expected_step_pack_counts:
                raise RuntimeError(
                    "Packing plan pack counts per step mismatch across DP ranks: "
                    f"rank 0 has {expected_step_pack_counts}, rank {dp_rank} has {step_pack_counts}"
                )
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
