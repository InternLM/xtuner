from __future__ import annotations

import heapq
import itertools
import math
import random
import time
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal, NamedTuple, TypeAlias, cast

import numpy as np
import torch

from xtuner.v1.datasets.packing import get_pack_chunk_infos, get_pack_infos_by_soft_split
from xtuner.v1.datasets.sampler import get_length_grouped_indices
from xtuner.v1.ops.tree_packing import DEFAULT_FALLBACK_COMPRESSION_RATIO
from xtuner.v1.utils import XTUNER_DETERMINISTIC


PackIndices: TypeAlias = list[int]
OptimizerStepPackIndices: TypeAlias = list[PackIndices]
DPRankPackIndices: TypeAlias = list[OptimizerStepPackIndices]
PackedDataIndices: TypeAlias = list[DPRankPackIndices]

_BALANCE_DEFAULT_SEED = 42
_TREE_PACK_LENGTH_LADDER: Final = (
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
    49152,
    65536,
    98304,
    131072,
)


def default_tree_pad_align(pack_max_length: int, sp_size: int) -> int | None:
    """Return the coarse-bucket alignment multiple matching
    ``RoleWorker._dynamic_tree_pad_align``, or ``None`` if no alignment divides
    ``pack_max_length``."""
    if type(pack_max_length) is not int or pack_max_length <= 0:
        return None
    sp = max(sp_size, 1)
    sp_base = sp * 128
    for align in (max(sp_base, 512), sp_base, sp):
        if pack_max_length >= align and pack_max_length % align == 0 and align % sp == 0:
            return align
    return None


def select_tree_pack_length(num_real_tokens: int, *, pack_max_length: int, align: int) -> int:
    """Pick the coarse padded length bucket for one prefix-tree pack.

    Args:
        num_real_tokens (int): Unique real trie nodes of the pack.
        pack_max_length (int): Maximum pack capacity.
        align (int): Alignment multiple for the selected bucket.

    Returns:
        int: Coarse bucket length in ``[num_real_tokens, pack_max_length]`` aligned to ``align``
        when possible.
    """
    if type(num_real_tokens) is not int or num_real_tokens < 0:
        raise ValueError(f"num_real_tokens must be a non-negative int, got {num_real_tokens!r}")
    if type(pack_max_length) is not int or pack_max_length <= 0:
        raise ValueError(f"pack_max_length must be a positive int, got {pack_max_length!r}")
    if type(align) is not int or align <= 0:
        raise ValueError(f"align must be a positive int, got {align!r}")
    if num_real_tokens > pack_max_length:
        raise ValueError(f"num_real_tokens ({num_real_tokens}) exceeds pack_max_length ({pack_max_length})")
    target: int | None = None
    for bucket in _TREE_PACK_LENGTH_LADDER:
        if bucket >= num_real_tokens:
            target = bucket
            break
    if target is None:
        target = _TREE_PACK_LENGTH_LADDER[-1]
        use_half = True
        while target < num_real_tokens:
            target = target * 3 // 2 if use_half else target * 2
            use_half = not use_half
    rounded = ((target + align - 1) // align) * align
    if rounded <= pack_max_length:
        return rounded
    floor_aligned = (pack_max_length // align) * align
    if floor_aligned >= num_real_tokens:
        return floor_aligned
    return pack_max_length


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


@dataclass(frozen=True)
class TreePackSample:
    """Lightweight token view of one rollout sample used by tree packing.

    Args:
        input_ids (tuple[int, ...]): Full unshifted input token sequence (``num_tokens + 1``).
        labels (tuple[int, ...]): Full token-aligned labels matching ``input_ids``.
        group_id (int | None): Rollout group id used for prefix-affinity clustering.
        has_routed_experts (bool): Whether the sample carries R3 routed-expert routes.
        match_input_ids (tuple[int, ...] | None): Optional folded comparison tokens (same
            length as ``input_ids``, or ``num_tokens`` edges) carrying block-64 R3 digests at
            block starts and/or collision-free negative image IDs (``<= -2``) for image
            placeholder runs; None keeps raw ``input_ids`` comparison.
        has_r3_digest (bool): Whether ``has_routed_experts`` is backed by an exact R3 block
            digest, unlocking tree-compressed (non-linear) capacity.
        is_multimodal (bool): Whether the sample must route to linear LPT (e.g. videos or
            unverified visual layouts).
        image_spans (tuple[tuple[int, int, int], ...]): Verified ``(start, end, patches)``
            spans of images eligible for prefix-tree deduplication.
        image_keys (tuple[Hashable, ...]): Zero-I/O identity keys aligned with
            ``image_spans``; equal keys share one ViT feature pass even when the LLM trie
            forks inside the image span.
    """

    input_ids: tuple[int, ...]
    labels: tuple[int, ...]
    group_id: int | None = None
    has_routed_experts: bool = False
    match_input_ids: tuple[int, ...] | None = None
    has_r3_digest: bool = False
    is_multimodal: bool = False
    image_spans: tuple[tuple[int, int, int], ...] = ()
    image_keys: tuple[Hashable, ...] = ()


def fold_route_block_hashes_into_match_ids(
    input_ids: Sequence[int],
    route_block_hashes: Sequence[tuple[int, int]],
    key_to_neg: dict[Any, int],
    *,
    rollout_id: int | None = None,
    match_ids: Sequence[int] | None = None,
    image_spans: Sequence[tuple[int, int]] = (),
) -> tuple[tuple[int, ...], bool]:
    """Fold block-aligned R3 route digests onto the first token of each block.

    Each ``route_block_hashes`` entry ``(blk_len, blk_hash)`` replaces the comparison token
    at its block start with a shared negative sentinel derived from ``(token, blk_len, blk_hash)``,
    so both the planner and the trie materializer fork at exactly the same block boundaries.
    Image-span starts overlapped by any R3 block additionally fold their complete in-span
    block list into an atomic ``("img_r3", ...)`` sentinel.

    Args:
        input_ids (Sequence[int]): Full unshifted token ids of one sample.
        route_block_hashes (Sequence[tuple[int, int]]): ``(block_len, hash64)`` entries
            partitioning ``len(input_ids) - 1`` edges.
        key_to_neg (dict[Any, int]): Shared mapping from folded key to negative sentinel;
            identical keys map to identical sentinels.
        rollout_id (int | None): Rollout id used in validation error messages.
        match_ids (Sequence[int] | None): Optional pre-folded comparison ids (same length as
            ``input_ids``), e.g. carrying collision-free image-span sentinels.
        image_spans (Sequence[tuple[int, int]]): Optional ``(start, end)`` image spans whose
            start position receives the atomic R3 fold.

    Returns:
        tuple[tuple[int, ...], bool]: Folded comparison token ids and ``True``.
    """
    num_edges = len(input_ids) - 1
    if not route_block_hashes or sum(int(blk_len) for blk_len, _ in route_block_hashes) != num_edges:
        raise ValueError(
            f"Invalid route_block_hashes for rollout {rollout_id}: lengths must partition num_edges={num_edges}"
        )
    if match_ids is None:
        match_input_ids = list(input_ids)
    else:
        if len(match_ids) != len(input_ids):
            raise ValueError(
                f"match_ids length {len(match_ids)} must match input_ids length {len(input_ids)} "
                f"for rollout {rollout_id}"
            )
        match_input_ids = list(match_ids)
    spans = list(image_spans)
    span_blocks: dict[int, list[tuple[int, int, int]]] = {}
    cursor = 0
    for entry in route_block_hashes:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError(f"Invalid route_block_hashes entry for rollout {rollout_id}: {entry!r}")
        blk_len, blk_hash = entry
        if type(blk_len) is not int or blk_len <= 0 or cursor + blk_len > num_edges:
            raise ValueError(
                f"Invalid route_block_hashes block length for rollout {rollout_id}: "
                f"blk_len={blk_len!r}, cursor={cursor}, num_edges={num_edges}"
            )
        if spans:
            for start, end in spans:
                if cursor < end and cursor + blk_len > start:
                    span_blocks.setdefault(start, []).append((cursor - start, blk_len, blk_hash))
        key = ("r3blk", match_input_ids[cursor], blk_len, blk_hash)
        match_input_ids[cursor] = key_to_neg.setdefault(key, -(len(key_to_neg) + 2))
        cursor += blk_len
    for start, blocks in span_blocks.items():
        span_key = ("img_r3", match_input_ids[start], tuple(blocks))
        match_input_ids[start] = key_to_neg.setdefault(span_key, -(len(key_to_neg) + 2))
    return tuple(match_input_ids), True


def fold_tree_match_input_ids(
    input_ids: Sequence[int],
    spans: Sequence[tuple[int, int, Hashable, int]],
    route_block_hashes: Sequence[tuple[int, int]] | None,
    position_ids: np.ndarray | torch.Tensor | None,
    key_to_neg: dict[Any, int],
    *,
    rollout_id: int | None = None,
) -> tuple[tuple[int, ...] | None, bool, tuple[tuple[int, int, int], ...], bool]:
    """Build one sample's folded tree-packing comparison key.

    Shared by the planner (``TrainingController._build_pack_plan``) and the trie
    materializer (``TrainBatch._build_tree_pack_from_tokens``) so both fork at identical
    positions for image spans, atomic R3 route digests, and 3D MRoPE coordinates.

    Args:
        input_ids (Sequence[int]): Full unshifted token ids of one sample (length ``L``).
        spans (Sequence[tuple[int, int, Hashable, int]]): Verified image spans
            ``(start, end, img_key, patches)``; empty for pure-text samples.
        route_block_hashes (Sequence[tuple[int, int]] | None): ``(block_len, hash64)``
            entries partitioning ``L - 1`` edges, or ``None`` when no digest is available.
        position_ids (np.ndarray | torch.Tensor | None): Optional 3D MRoPE positions shaped
            ``(3, 1, L')``; positions not equal to ``arange`` are folded onto the comparison
            token.
        key_to_neg (dict[Any, int]): Shared mapping from folded key to negative sentinel.
        rollout_id (int | None): Rollout id used in validation error messages.

    Returns:
        tuple[tuple[int, ...] | None, bool, tuple[tuple[int, int, int], ...], bool]: Folded
        comparison ids (``None`` when no folding applies), ``has_r3_digest``, ``(start, end,
        patches)`` span records, and whether an unsupported 3D position layout requires
        routing the sample to linear packing.
    """
    match_list: list[int] | None = None
    image_spans: list[tuple[int, int]] = []
    span_records: list[tuple[int, int, int]] = []
    if spans:
        match_list = list(input_ids)
        for start, end, img_key, patches in spans:
            neg_id = key_to_neg.setdefault(img_key, -(len(key_to_neg) + 2))
            match_list[start:end] = [neg_id] * (end - start)
            image_spans.append((start, end))
            span_records.append((start, end, patches))
    has_r3_digest = False
    if route_block_hashes is not None:
        folded, has_r3_digest = fold_route_block_hashes_into_match_ids(
            input_ids,
            route_block_hashes,
            key_to_neg,
            rollout_id=rollout_id,
            match_ids=match_list if match_list is not None else input_ids,
            image_spans=image_spans,
        )
        match_list = list(folded)
    if position_ids is not None:
        if isinstance(position_ids, torch.Tensor):
            pos_arr = position_ids.detach().cpu().numpy()
        else:
            pos_arr = np.asarray(position_ids)
        pos_arr = np.asarray(pos_arr, dtype=np.int64)
        if pos_arr.ndim == 3:
            if pos_arr.shape[0] != 3 or pos_arr.shape[1] != 1:
                return None, False, (), True
            num_edges = len(input_ids) - 1
            p3 = pos_arr[:, 0, :]
            if p3.shape[1] < num_edges:
                max_v = int(p3.max()) if p3.size else -1
                ext = np.arange(1, num_edges - p3.shape[1] + 1, dtype=np.int64) + max_v
                p3 = np.concatenate([p3, np.broadcast_to(ext, (3, ext.shape[0]))], axis=1)
            else:
                p3 = p3[:, :num_edges]
            ar = np.arange(num_edges, dtype=np.int64)
            diff_pos = np.flatnonzero((p3[0] != ar) | (p3[1] != ar) | (p3[2] != ar))
            if diff_pos.size:
                if match_list is None:
                    match_list = list(input_ids)
                for pos_idx in diff_pos.tolist():
                    pos_key = (
                        "mrope",
                        match_list[pos_idx],
                        int(p3[0, pos_idx]),
                        int(p3[1, pos_idx]),
                        int(p3[2, pos_idx]),
                    )
                    match_list[pos_idx] = key_to_neg.setdefault(pos_key, -(len(key_to_neg) + 2))
    match_ids = tuple(match_list) if match_list is not None else None
    return match_ids, has_r3_digest, tuple(span_records), False


@dataclass
class _TreePackState:
    """Compact RL merge-or-fork trie state mirroring ``pack_samples_to_tree``.

    Node ``0`` is a virtual root; real nodes occupy ``1..next_node_id``. Children are
    stored as newest-first sibling chains (``first_child`` / ``next_sibling``) in place of
    per-edge bucket dicts/lists: the semantics stay identical to bucketing siblings by
    ``(parent_id, tok_in)`` while keeping planning time at seconds scale.
    """

    token_ids: list[int] = field(default_factory=lambda: [-1])
    first_child: list[int] = field(default_factory=lambda: [-1])
    next_sibling: list[int] = field(default_factory=lambda: [-1])
    supervised: bytearray = field(default_factory=lambda: bytearray(1))
    tree_patches: int = 0

    @property
    def next_node_id(self) -> int:
        return len(self.token_ids) - 1

    def try_add_sample(
        self,
        tokens: tuple[int, ...],
        labels: tuple[int, ...],
        pack_max_length: int,
        image_spans: tuple[tuple[int, int, int], ...] = (),
    ) -> bool:
        start_len = len(self.token_ids)
        start_patches = self.tree_patches
        changed_links: list[tuple[int, int]] = []
        changed_supervised: list[tuple[int, int]] = []
        if self._apply_sample(
            tokens, labels, pack_max_length, start_len, changed_links, changed_supervised, image_spans=image_spans
        ):
            return True
        self._rollback(start_len, start_patches, changed_links, changed_supervised)
        return False

    def try_add_unit(
        self,
        unit_indices: Sequence[int],
        tree_samples: Sequence[TreePackSample],
        pack_max_length: int,
    ) -> bool:
        start_len = len(self.token_ids)
        start_patches = self.tree_patches
        changed_links: list[tuple[int, int]] = []
        changed_supervised: list[tuple[int, int]] = []
        for index in unit_indices:
            sample = tree_samples[index]
            if not self._apply_sample(
                _tree_sample_tokens(sample, index),
                sample.labels,
                pack_max_length,
                start_len,
                changed_links,
                changed_supervised,
                image_spans=sample.image_spans,
            ):
                self._rollback(start_len, start_patches, changed_links, changed_supervised)
                return False
        return True

    def _apply_sample(
        self,
        tokens: tuple[int, ...],
        labels: tuple[int, ...],
        pack_max_length: int,
        start_len: int,
        changed_links: list[tuple[int, int]],
        changed_supervised: list[tuple[int, int]],
        *,
        image_spans: tuple[tuple[int, int, int], ...] = (),
    ) -> bool:
        token_ids = self.token_ids
        first_child = self.first_child
        next_sibling = self.next_sibling
        supervised = self.supervised
        span_patches = {start: patches for start, _, patches in image_spans} if image_spans else None
        span_ends = {start: end for start, end, _ in image_spans} if image_spans else None
        parent = -1
        num_edges = len(tokens) - 1
        t = 0
        while t < num_edges:
            tok_in = tokens[t]
            is_supervised = labels[t + 1] != -100
            parent_idx = 0 if parent == -1 else parent
            chosen = -1
            if span_ends is not None and t in span_ends:
                # Atomic image span: only reuse an existing chain if the entire span [t, span_end)
                # matches without dual-supervision, mirroring pack_samples_to_tree's atomic rewind.
                span_end = span_ends[t]
                child = first_child[parent_idx]
                matched_path: list[int] | None = None
                while child != -1:
                    if token_ids[child] == tok_in and not (is_supervised and supervised[child]):
                        path = [child]
                        cur_p = child
                        ok = True
                        for pos in range(t + 1, span_end):
                            want_tok = tokens[pos]
                            want_sup = labels[pos + 1] != -100
                            nxt = first_child[cur_p]
                            found = -1
                            while nxt != -1:
                                if token_ids[nxt] == want_tok and not (want_sup and supervised[nxt]):
                                    found = nxt
                                    if not want_sup:
                                        break
                                nxt = next_sibling[nxt]
                            if found == -1:
                                ok = False
                                break
                            path.append(found)
                            cur_p = found
                        if ok:
                            matched_path = path
                            if not is_supervised:
                                break
                    child = next_sibling[child]
                if matched_path is not None:
                    for offset, node_id in enumerate(matched_path):
                        if labels[t + offset + 1] != -100:
                            if node_id < start_len:
                                changed_supervised.append((node_id, supervised[node_id]))
                            supervised[node_id] = 1
                    parent = matched_path[-1]
                    t = span_end
                    continue
            elif is_supervised:
                # Sibling chains are newest-first; keep scanning so the oldest
                # unsupervised matching sibling wins (bucket insertion order).
                child = first_child[parent_idx]
                while child != -1:
                    if token_ids[child] == tok_in and not supervised[child]:
                        chosen = child
                    child = next_sibling[child]
                if chosen != -1:
                    if chosen < start_len:
                        changed_supervised.append((chosen, supervised[chosen]))
                    supervised[chosen] = 1
            else:
                first_match = -1
                lookahead = t + 1 < num_edges
                next_tok = tokens[t + 1] if lookahead else -1
                child = first_child[parent_idx]
                while child != -1:
                    if token_ids[child] == tok_in:
                        if first_match == -1:
                            first_match = child
                        if lookahead:
                            grandchild = first_child[child]
                            while grandchild != -1:
                                if token_ids[grandchild] == next_tok:
                                    chosen = child
                                    break
                                grandchild = next_sibling[grandchild]
                            if chosen != -1:
                                break
                    child = next_sibling[child]
                if chosen == -1:
                    chosen = first_match
            if chosen != -1:
                parent = chosen
                t += 1
                continue
            # Fresh chain: every deeper edge now starts from a fresh node id, so no
            # existing sibling can match; append the rest without lookups.
            remaining = num_edges - t - 1
            if (len(token_ids) - 1) + 1 + remaining > pack_max_length:
                return False
            while t < num_edges:
                if span_patches is not None and t in span_patches:
                    self.tree_patches += span_patches[t]
                node_id = len(token_ids)
                old_head = first_child[parent_idx]
                if parent_idx < start_len:
                    changed_links.append((parent_idx, old_head))
                token_ids.append(tokens[t])
                first_child.append(-1)
                next_sibling.append(old_head)
                supervised.append(1 if labels[t + 1] != -100 else 0)
                first_child[parent_idx] = node_id
                parent_idx = node_id
                parent = node_id
                t += 1
        return True

    def _rollback(
        self,
        start_len: int,
        start_patches: int,
        changed_links: list[tuple[int, int]],
        changed_supervised: list[tuple[int, int]],
    ) -> None:
        self.tree_patches = start_patches
        for node_id, previous in reversed(changed_links):
            self.first_child[node_id] = previous
        for node_id, previous in reversed(changed_supervised):
            self.supervised[node_id] = previous
        del self.token_ids[start_len:]
        del self.first_child[start_len:]
        del self.next_sibling[start_len:]
        del self.supervised[start_len:]


@dataclass
class _TreeUnit:
    """One compact tree bin used by the two-stage forest LPT packer."""

    indices: list[int]
    tree_tokens: int
    linear_tokens: int
    has_unchecked_routed_experts: bool
    prefix_tokens: np.ndarray
    tree_patches: int = 0
    linear_patches: int = 0
    state: _TreePackState | None = None


def _tree_sample_tokens(sample: TreePackSample, index: int) -> tuple[int, ...]:
    if sample.match_input_ids is None:
        return sample.input_ids
    if len(sample.match_input_ids) == len(sample.input_ids):
        return sample.match_input_ids
    if len(sample.match_input_ids) == len(sample.input_ids) - 1:
        return (*sample.match_input_ids, sample.input_ids[-1])
    raise ValueError(
        f"TreePackSample {index} match_input_ids length {len(sample.match_input_ids)} must be "
        f"{len(sample.input_ids)} or {len(sample.input_ids) - 1}"
    )


def _ensure_unit_state(
    unit: _TreeUnit,
    tree_samples: Sequence[TreePackSample],
    pack_max_length: int,
) -> _TreePackState:
    if unit.state is None:
        state = _TreePackState()
        if not state.try_add_unit(unit.indices, tree_samples, pack_max_length):
            raise RuntimeError("Stored tree unit cannot fit its configured pack capacity")
        if state.next_node_id != unit.tree_tokens:
            raise RuntimeError(
                f"Stored tree unit tokens {unit.tree_tokens} != rebuilt trie nodes {state.next_node_id}"
            )
        unit.state = state
    return unit.state


def _lcp_len(left: np.ndarray, right: np.ndarray) -> int:
    limit = min(int(left.size), int(right.size))
    if limit == 0:
        return 0
    diff = left[:limit] != right[:limit]
    if not bool(diff.any()):
        return limit
    return int(np.argmax(diff))


def _merge_tree_unit(
    candidate: _TreeUnit,
    unit: _TreeUnit,
    tree_samples: Sequence[TreePackSample],
    pack_max_length: int,
) -> bool:
    """Try merging ``unit`` into ``candidate`` in place, updating node and
    linear counts."""
    candidate_state = _ensure_unit_state(candidate, tree_samples, pack_max_length)
    if not candidate_state.try_add_unit(unit.indices, tree_samples, pack_max_length):
        return False
    candidate.indices.extend(unit.indices)
    candidate.tree_tokens = candidate_state.next_node_id
    candidate.linear_tokens += unit.linear_tokens
    candidate.tree_patches = candidate_state.tree_patches
    candidate.linear_patches += unit.linear_patches
    candidate.has_unchecked_routed_experts = (
        candidate.has_unchecked_routed_experts or unit.has_unchecked_routed_experts
    )
    unit.state = None
    return True


def _effective_tree_pack_cost(
    pack: _TreeUnit,
    tree_samples: Sequence[TreePackSample],
    pack_max_length: int,
) -> tuple[int, int, int, bool]:
    """Effective ``(tokens, tree_patches, vit_patches, falls_back_to_linear)``
    matching TrainBatch._materialize_tree_pack fallback."""
    lin = pack.linear_tokens
    tree = pack.tree_tokens
    t_patches = pack.tree_patches
    l_patches = pack.linear_patches
    unique_patches = _unique_image_patches(pack.indices, tree_samples) if l_patches > 0 else 0
    has_img_dedup = t_patches < l_patches or unique_patches < l_patches
    falls_back = len(pack.indices) < 2 or (
        not has_img_dedup
        and lin <= pack_max_length
        and (tree == lin or lin / tree < DEFAULT_FALLBACK_COMPRESSION_RATIO)
    )
    return (
        lin if falls_back else tree,
        l_patches if falls_back else t_patches,
        l_patches if falls_back else unique_patches,
        falls_back,
    )


def _tree_pack_schedule_loads(
    effective_tokens: Sequence[int],
    falls_back: Sequence[bool],
    pack_max_length: int,
    pad_align: int | None,
) -> tuple[list[int], list[int]]:
    """Return ``(bucket_loads, raw_loads)`` per pack matching dynamic tree
    padding and full-length linear fallback."""
    bucket_loads = (
        [pack_max_length] * len(effective_tokens)
        if pad_align is None
        else [
            pack_max_length if fb else select_tree_pack_length(tok, pack_max_length=pack_max_length, align=pad_align)
            for tok, fb in zip(effective_tokens, falls_back)
        ]
    )
    raw_loads = [pack_max_length if fb else tok for tok, fb in zip(effective_tokens, falls_back)]
    return bucket_loads, raw_loads


def _scheduled_wave_critical_load(rank_units: Sequence[Sequence[int]], pack_loads: Sequence[int]) -> int:
    """Exact sum of per-wave max loads for a Stage-3 DP schedule."""
    max_waves = max((len(rank) for rank in rank_units), default=0)
    return sum(
        max((pack_loads[rank[wave]] if wave < len(rank) else 0) for rank in rank_units) for wave in range(max_waves)
    )


def _unit_image_keys(unit: _TreeUnit, tree_samples: Sequence[TreePackSample]) -> set[Hashable]:
    keys: set[Hashable] = set()
    for index in unit.indices:
        keys.update(tree_samples[index].image_keys)
    return keys


def _merge_shared_image_units(
    units: Sequence[_TreeUnit],
    tree_samples: Sequence[TreePackSample],
    pack_max_length: int,
) -> list[_TreeUnit]:
    """Pre-merge Stage-1 units that share an image key before DP wave
    spreading."""
    merged: list[_TreeUnit] = []
    merged_keys: list[set[Hashable]] = []
    for unit in units:
        u_keys = _unit_image_keys(unit, tree_samples) if unit.linear_patches > 0 else set()
        placed = False
        if u_keys:
            trials: list[tuple[int, int, _TreeUnit, set[Hashable]]] = []
            for candidate, c_keys in zip(merged, merged_keys):
                if not (u_keys & c_keys):
                    continue
                if (candidate.has_unchecked_routed_experts or unit.has_unchecked_routed_experts) and (
                    candidate.linear_tokens + unit.linear_tokens > pack_max_length
                ):
                    continue
                shared = min(
                    _lcp_len(candidate.prefix_tokens, unit.prefix_tokens),
                    candidate.tree_tokens,
                    unit.tree_tokens,
                )
                if candidate.tree_tokens + unit.tree_tokens - shared <= pack_max_length:
                    trials.append((shared, candidate.tree_tokens, candidate, c_keys))
            trials.sort(key=lambda item: (-item[0], -item[1]))
            for _, _, candidate, c_keys in trials[:8]:
                if _merge_tree_unit(candidate, unit, tree_samples, pack_max_length):
                    c_keys.update(u_keys)
                    placed = True
                    break
        if not placed:
            merged.append(unit)
            merged_keys.append(u_keys)
    return merged


def _try_balance_tree_units(
    stage1_units: Sequence[_TreeUnit],
    tree_samples: Sequence[TreePackSample],
    target_bins: int,
    pack_max_length: int,
) -> list[_TreeUnit] | None:
    """Spread Stage-1 tree units evenly across ``target_bins`` DP wave slots
    via LPT."""
    work_units = (
        _merge_shared_image_units(stage1_units, tree_samples, pack_max_length)
        if any(unit.linear_patches > 0 for unit in stage1_units)
        else list(stage1_units)
    )
    eff_target_bins = min(len(work_units), target_bins)
    if eff_target_bins <= 1:
        return None
    work_units.sort(key=lambda unit: (-unit.tree_tokens, -unit.tree_patches, -unit.linear_tokens))
    bins: list[_TreeUnit] = []
    for unit in work_units:
        if len(bins) < eff_target_bins:
            bins.append(unit)
            continue
        placed = False
        ordered_bins = sorted(bins, key=lambda b: (b.tree_tokens, b.tree_patches, b.linear_tokens))
        for candidate in ordered_bins:
            if (candidate.has_unchecked_routed_experts or unit.has_unchecked_routed_experts) and (
                candidate.linear_tokens + unit.linear_tokens > pack_max_length
            ):
                continue
            if candidate.tree_tokens + unit.tree_tokens > pack_max_length:
                continue
            if _merge_tree_unit(candidate, unit, tree_samples, pack_max_length):
                placed = True
                break
        if placed:
            continue
        trials: list[tuple[int, int, _TreeUnit]] = []
        for candidate in ordered_bins:
            if (candidate.has_unchecked_routed_experts or unit.has_unchecked_routed_experts) and (
                candidate.linear_tokens + unit.linear_tokens > pack_max_length
            ):
                continue
            shared = min(
                _lcp_len(candidate.prefix_tokens, unit.prefix_tokens),
                candidate.tree_tokens,
                unit.tree_tokens,
            )
            if candidate.tree_tokens + unit.tree_tokens - shared <= pack_max_length:
                trials.append((candidate.tree_tokens, candidate.tree_patches, candidate))
        for _, _, candidate in trials[:8]:
            if _merge_tree_unit(candidate, unit, tree_samples, pack_max_length):
                placed = True
                break
        if not placed:
            return None
    return bins


def _unique_image_patches(indices: Sequence[int], tree_samples: Sequence[TreePackSample]) -> int:
    """Count distinct-image patches in one pack, mirroring materializer ViT
    dedup."""
    seen: set[Hashable] = set()
    total = 0
    for index in indices:
        sample = tree_samples[index]
        if len(sample.image_keys) != len(sample.image_spans):
            total += sum(patches for _, _, patches in sample.image_spans)
            continue
        for (_, _, patches), key in zip(sample.image_spans, sample.image_keys):
            if key not in seen:
                seen.add(key)
                total += patches
    return total


def _assign_tree_units_2d_lpt(
    tree_tokens: Sequence[int],
    linear_tokens: Sequence[int],
    dp_size: int,
) -> list[list[int]]:
    """Assign tree packs to DP ranks with 2-D longest-processing-time-first."""
    order = sorted(
        range(len(tree_tokens)),
        key=lambda unit: (-tree_tokens[unit], -linear_tokens[unit], unit),
    )
    assignments: list[list[int]] = [[] for _ in range(dp_size)]
    tree_loads = [0] * dp_size
    linear_loads = [0] * dp_size
    for unit in order:
        rank = min(range(dp_size), key=lambda r: (tree_loads[r] + linear_loads[r], tree_loads[r], r))
        assignments[rank].append(unit)
        tree_loads[rank] += tree_tokens[unit]
        linear_loads[rank] += linear_tokens[unit]
    return assignments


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
        pack_strategy (Literal["legacy", "greedy", "balance", "native", "lpt", "tree"]): Packing
            strategy. ``legacy`` reproduces main's sequential greedy pack,
            interleaved DP allocation and optimizer-step grouping; ``greedy`` fills
            spare capacity from a candidate buffer; ``balance`` length-groups samples
            before partitioning; ``native`` splits samples evenly
            across DP ranks before packing; ``lpt`` assigns longest samples to the least-loaded pack;
            ``tree`` builds a two-stage prefix-forest LPT plan. Defaults to "legacy".
        pack_extra_buffer_size (int): Candidate buffer used by greedy gap filling.
            Zero disables gap filling. Defaults to 1000.
        pack_seed (int | None): Seed for randomized strategies such as ``balance``.
            Defaults to None.

    Ordering is a per-strategy decision: ``legacy`` and ``greedy`` shuffle the visit
    order before packing unless ``XTUNER_DETERMINISTIC`` is set, ``balance`` performs
    its own seeded length grouping, ``native`` keeps the input order, ``lpt`` shuffles
    finished packs on the baseline path (or shuffles equal-load tie runs and shared
    step/slot orders on the balanced path) unless ``XTUNER_DETERMINISTIC`` is set,
    and ``tree`` sorts by prefix.
    """

    def __init__(
        self,
        pack_max_length: int,
        world_size: int,
        data_replicate_size: int,
        optimizer_steps: int,
        pack_strategy: Literal["legacy", "greedy", "balance", "native", "lpt", "tree"] = "legacy",
        pack_seed: int | None = None,
        pack_extra_buffer_size: int = 1000,
        tree_pad_align: int | None = None,
    ):
        self.pack_max_length = pack_max_length
        self.world_size = world_size
        self.data_replicate_size = data_replicate_size
        self.optimizer_steps = optimizer_steps
        self.dp_size = self.world_size // self.data_replicate_size
        if pack_extra_buffer_size < 0:
            raise ValueError("pack_extra_buffer_size must be non-negative")
        if tree_pad_align is not None and (type(tree_pad_align) is not int or tree_pad_align <= 0):
            raise ValueError(f"tree_pad_align must be a positive int or None, got {tree_pad_align!r}")
        self.pack_extra_buffer_size = pack_extra_buffer_size
        self.pack_seed = pack_seed
        self.tree_pad_align = tree_pad_align
        self.split_size = 1024
        strategy_map: dict[str, Callable[[list[int], Sequence[int]], PackedDataIndices]] = {
            "legacy": self._legacy_pack,
            "greedy": self._greedy_pack,
            "balance": self._balance_pack,
            "native": self._native_pack,
            "lpt": self._lpt_pack,
        }
        self._impl: Callable[[list[int], Sequence[int]], PackedDataIndices]
        if pack_strategy == "tree":
            self._impl = self._legacy_pack  # tree dispatches explicitly in pack()
        elif pack_strategy in strategy_map:
            self._impl = strategy_map[pack_strategy]
        else:
            raise ValueError(f"Unknown packing strategy: {pack_strategy}")
        self.pack_strategy = pack_strategy
        self._last_tree_metrics: dict[str, float] = {}
        self._last_tree_tokens: dict[tuple[int, ...], int] = {}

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
        tree_samples: Sequence[TreePackSample] | None = None,
        trial_ids: Sequence[int] | None = None,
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
            tree_samples (Sequence[TreePackSample] | None): Lightweight token views required
                by the ``tree`` strategy (one per sample, aligned with ``data_lengths``).

        Returns:
            tuple[PackedDataIndices, int]: The packed plan and the total padding tokens
            across all packs (including empty all-padding packs).

        Raises:
            ValueError: A single sample exceeds ``pack_max_length``, or
                ``teacher_indices`` / ``mm_patch_counts`` have mismatched lengths or
                invalid values.
        """
        self._last_tree_metrics = {}
        self._last_tree_tokens = {}
        self._last_tree_patches: dict[tuple[int, ...], int] = {}
        for name, values in (
            ("teacher_indices", teacher_indices),
            ("mm_patch_counts", mm_patch_counts),
            ("trial_ids", trial_ids),
        ):
            if values is not None and len(values) != len(data_lengths):
                raise ValueError(f"{name} length {len(values)} must match data_lengths length {len(data_lengths)}")
        if mm_patch_counts is not None and any(count < 0 for count in mm_patch_counts):
            raise ValueError("mm_patch_counts must be non-negative")
        if self.pack_strategy == "tree" and teacher_indices is not None:
            raise NotImplementedError("pack_strategy='tree' does not support teacher_indices")
        if not data_lengths:
            return [], 0
        for data_index, data_length in enumerate(data_lengths):
            if data_length > self.pack_max_length:
                raise ValueError(
                    f"Single sample {data_index} seq len {data_length} exceeds pack_max_length {self.pack_max_length}"
                )

        data_indices = list(range(len(data_lengths)))
        if self.pack_strategy == "tree":
            if tree_samples is None or len(tree_samples) != len(data_lengths):
                raise ValueError("pack_strategy='tree' requires one TreePackSample per sample")
            packed_data_indices = self._tree_pack(
                data_indices, data_lengths, tree_samples, mm_patch_counts=mm_patch_counts, trial_ids=trial_ids
            )
            padding_tokens = self._count_tree_padding(packed_data_indices)
        elif self.supports_load_balance and (teacher_indices is not None or mm_patch_counts is not None):
            packed_data_indices = self._lpt_pack(
                data_indices, data_lengths, teacher_indices=teacher_indices, mm_patch_counts=mm_patch_counts
            )
        else:
            packed_data_indices = self._impl(data_indices, data_lengths)
        if self.pack_strategy != "tree":
            padding_tokens = self._count_padding_tokens(packed_data_indices, data_lengths)
        return packed_data_indices, padding_tokens

    def plan(
        self,
        data_lengths: Sequence[int],
        *,
        teacher_indices: Sequence[int] | None = None,
        mm_patch_counts: Sequence[int] | None = None,
        tree_samples: Sequence[TreePackSample] | None = None,
        trial_ids: Sequence[int] | None = None,
    ) -> PackPlan:
        """Build the per-rank plan with global mapping and packing metrics.

        See ``pack`` for ``data_lengths``, ``teacher_indices``, ``mm_patch_counts``,
        ``tree_samples``, and ``trial_ids``.
        """
        plan_begin = time.perf_counter()
        packed_plan, padding_tokens = self.pack(
            data_lengths,
            teacher_indices=teacher_indices,
            mm_patch_counts=mm_patch_counts,
            tree_samples=tree_samples,
            trial_ids=trial_ids,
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
        if self.pack_strategy == "tree":
            packed_tokens = self._last_tree_metrics.get("tree_packed_tokens", 0.0)
            capacity = total_packs * self.pack_max_length
            metrics.update(self._last_tree_metrics)
            metrics["packing/padding_tokens"] = float(padding_tokens)
            metrics["packing/efficiency"] = packed_tokens / capacity if capacity > 0 else 0.0
        return PackPlan(tuple(ranks), metrics)

    def _tree_pack(
        self,
        data_indices: list[int],
        data_lengths: Sequence[int],
        tree_samples: Sequence[TreePackSample] | None = None,
        *,
        mm_patch_counts: Sequence[int] | None = None,
        trial_ids: Sequence[int] | None = None,
    ) -> PackedDataIndices:
        """Two-stage prefix-forest LPT packing with multimodal tree & linear
        fallback.

        Pure-text and verified image samples go through Stage 1 (per-group first-fit tree
        units) and Stage 2 (cross-group forest packs with prefix priority for image units).
        Linear-only visual samples (e.g. videos) use linear LPT and are pooled before DP
        scheduling. When ``trial_ids`` is given with ``optimizer_steps > 1``, whole trials
        are partitioned across optimizer steps first so multi-segment trials never split
        across parameter updates.
        """
        if tree_samples is None or len(tree_samples) != len(data_lengths):
            raise ValueError("pack_strategy='tree' requires one TreePackSample per sample")
        if trial_ids is not None and self.optimizer_steps > 1:
            return self._tree_pack_by_trial_steps(
                data_indices, data_lengths, tree_samples, mm_patch_counts=mm_patch_counts, trial_ids=trial_ids
            )
        return self._tree_pack_subset(
            data_indices,
            data_lengths,
            tree_samples,
            mm_patch_counts=mm_patch_counts,
            optimizer_steps=self.optimizer_steps,
        )

    def _tree_pack_by_trial_steps(
        self,
        data_indices: list[int],
        data_lengths: Sequence[int],
        tree_samples: Sequence[TreePackSample],
        *,
        mm_patch_counts: Sequence[int] | None,
        trial_ids: Sequence[int],
    ) -> PackedDataIndices:
        trials: dict[int, list[int]] = {}
        for idx in data_indices:
            trials.setdefault(trial_ids[idx], []).append(idx)
        ordered_trials = sorted(
            trials.values(),
            key=lambda grp: (-sum(data_lengths[i] for i in grp), grp[0]),
        )
        num_steps = min(self.optimizer_steps, len(ordered_trials))
        step_buckets: list[list[int]] = [[] for _ in range(num_steps)]
        step_loads = [0] * num_steps
        for grp in ordered_trials:
            step = min(range(num_steps), key=lambda s: (step_loads[s], s))
            step_buckets[step].extend(grp)
            step_loads[step] += sum(data_lengths[i] for i in grp)

        per_rank_steps: list[list[OptimizerStepPackIndices]] = [[] for _ in range(self.dp_size)]
        agg_tokens: dict[tuple[int, ...], int] = {}
        agg_patches: dict[tuple[int, ...], int] = {}
        total_text_packs = 0.0
        total_linear = 0.0
        total_packed = 0.0
        total_lin_patches = 0.0
        total_packed_patches = 0.0
        for bucket in step_buckets:
            if not bucket:
                continue
            step_plan = self._tree_pack_subset(
                bucket, data_lengths, tree_samples, mm_patch_counts=mm_patch_counts, optimizer_steps=1
            )
            agg_tokens.update(self._last_tree_tokens)
            agg_patches.update(self._last_tree_patches)
            total_text_packs += self._last_tree_metrics.get("tree_pack_count", 0.0)
            total_linear += self._last_tree_metrics.get("tree_linear_tokens", 0.0)
            total_packed += self._last_tree_metrics.get("tree_packed_tokens", 0.0)
            total_lin_patches += self._last_tree_metrics.get("tree_linear_mm_patches", 0.0)
            total_packed_patches += self._last_tree_metrics.get("tree_packed_mm_patches", 0.0)
            for dp_rank in range(self.dp_size):
                per_rank_steps[dp_rank].append(step_plan[dp_rank][0])

        self._last_tree_tokens = agg_tokens
        self._last_tree_patches = agg_patches
        self._last_tree_metrics = {
            "tree_pack_count": total_text_packs,
            "tree_linear_tokens": total_linear,
            "tree_packed_tokens": total_packed,
            "tree_compression_ratio": float(total_linear / total_packed) if total_packed > 0 else 0.0,
        }
        if total_lin_patches > 0:
            self._last_tree_metrics["tree_linear_mm_patches"] = total_lin_patches
            self._last_tree_metrics["tree_packed_mm_patches"] = total_packed_patches
        return per_rank_steps

    def _tree_pack_subset(
        self,
        data_indices: list[int],
        data_lengths: Sequence[int],
        tree_samples: Sequence[TreePackSample],
        *,
        mm_patch_counts: Sequence[int] | None,
        optimizer_steps: int,
    ) -> PackedDataIndices:
        mm_indices = [
            index
            for index in data_indices
            if tree_samples[index].is_multimodal
            or (mm_patch_counts is not None and mm_patch_counts[index] > 0 and not tree_samples[index].image_spans)
        ]
        mm_set = set(mm_indices)
        text_indices = [index for index in data_indices if index not in mm_set]
        ordered = sorted(
            text_indices,
            key=lambda index: (
                tree_samples[index].group_id if tree_samples[index].group_id is not None else -1,
                tree_samples[index].input_ids[0] if tree_samples[index].input_ids else -1,
                tree_samples[index].input_ids,
            ),
        )

        # Stage 1: per-group first-fit into compact tree units. Pure-text units are capped at
        # one third of the pack budget so Stage 2 keeps bin-packing granularity; image-bearing
        # sibling groups allow merging up to pack_max_length so long multimodal prompts keep
        # full ViT + LLM prefix sharing instead of scattering into singleton units.
        unit_cap = max(1, self.pack_max_length // 3)
        units: list[_TreeUnit] = []
        group_units: dict[int, list[_TreeUnit]] = {}
        state: _TreePackState | None = None
        for index in ordered:
            sample = tree_samples[index]
            length = data_lengths[index]
            tokens = _tree_sample_tokens(sample, index)
            labels = sample.labels
            sample_patches = sum(patches for _, _, patches in sample.image_spans)
            if len(tokens) < 2 or len(labels) != len(tokens):
                raise ValueError(f"Sample {index} needs at least 2 tokens and matching labels")
            if len(tokens) != length + 1:
                raise ValueError(
                    f"TreePackSample {index} has {len(tokens)} input_ids, expected num_tokens + 1 = {length + 1}"
                )
            unchecked_routed_experts = sample.has_routed_experts and not sample.has_r3_digest
            group_key = sample.group_id if sample.group_id is not None else -1
            candidates = group_units.setdefault(group_key, [])
            placed = False
            for unit in candidates:
                cap = self.pack_max_length if (sample_patches > 0 or unit.tree_patches > 0) else unit_cap
                if unit.tree_tokens > cap:
                    continue
                if (unchecked_routed_experts or unit.has_unchecked_routed_experts) and (
                    unit.linear_tokens + length > self.pack_max_length
                ):
                    continue
                state = _ensure_unit_state(unit, tree_samples, self.pack_max_length)
                if not state.try_add_sample(tokens, labels, cap, image_spans=sample.image_spans):
                    continue
                unit.indices.append(index)
                unit.tree_tokens = state.next_node_id
                unit.linear_tokens += length
                unit.tree_patches = state.tree_patches
                unit.linear_patches += sample_patches
                unit.has_unchecked_routed_experts = unit.has_unchecked_routed_experts or unchecked_routed_experts
                placed = True
                break
            if placed:
                continue
            # A single sample's trie is a fresh chain with exactly ``length`` nodes; its
            # trie state is built lazily only if a later trial actually needs it.
            unit = _TreeUnit(
                indices=[index],
                tree_tokens=length,
                linear_tokens=length,
                has_unchecked_routed_experts=unchecked_routed_experts,
                prefix_tokens=np.asarray(tokens, dtype=np.int64),
                tree_patches=sample_patches,
                linear_patches=sample_patches,
                state=None,
            )
            units.append(unit)
            candidates.append(unit)

        # Stage 2: LPT forest bin packing across units. For image-bearing units, prioritize
        # prefix-sharing merges (maximizing ViT deduplication) before blind best-fit.
        final_packs: list[_TreeUnit] = []
        ordered_units = sorted(units, key=lambda unit: (-unit.tree_patches, -unit.tree_tokens, -unit.linear_tokens))
        routed_flags = {tree_samples[index].has_routed_experts for index in data_indices}
        # Keep multi-step schedules (optimizer_steps > 1) on best-fit so we never split
        # multi-segment trials across optimizer steps under sample-level reduction; skip
        # batches with unchecked routed experts (runtime divergence/fallback is unknown)
        # or mixed routed/unrouted samples (TrainBatch forbids mixing them in one pack).
        stage1_units = (
            [
                _TreeUnit(
                    indices=list(unit.indices),
                    tree_tokens=unit.tree_tokens,
                    linear_tokens=unit.linear_tokens,
                    has_unchecked_routed_experts=unit.has_unchecked_routed_experts,
                    prefix_tokens=unit.prefix_tokens,
                    tree_patches=unit.tree_patches,
                    linear_patches=unit.linear_patches,
                    state=None,
                )
                for unit in ordered_units
            ]
            if (
                self.dp_size > 1
                and optimizer_steps == 1
                and len(ordered_units) >= 2
                and len(routed_flags) <= 1
                and not any(unit.has_unchecked_routed_experts for unit in ordered_units)
            )
            else []
        )
        for unit in ordered_units:
            target: _TreeUnit | None = None
            if unit.tree_patches > 0:
                mm_trials: list[tuple[int, int, _TreeUnit]] = []
                for candidate in final_packs:
                    if (candidate.has_unchecked_routed_experts or unit.has_unchecked_routed_experts) and (
                        candidate.linear_tokens + unit.linear_tokens > self.pack_max_length
                    ):
                        continue
                    shared = min(
                        _lcp_len(candidate.prefix_tokens, unit.prefix_tokens),
                        candidate.tree_tokens,
                        unit.tree_tokens,
                    )
                    if shared > 0 and candidate.tree_tokens + unit.tree_tokens - shared <= self.pack_max_length:
                        mm_trials.append((shared, candidate.tree_tokens, candidate))
                mm_trials.sort(key=lambda item: (-item[0], -item[1]))
                for _, _, candidate in mm_trials[:8]:
                    if _merge_tree_unit(candidate, unit, tree_samples, self.pack_max_length):
                        target = candidate
                        break
                if target is not None:
                    continue

            best_fit_load = -1
            for candidate in final_packs:
                if (candidate.has_unchecked_routed_experts or unit.has_unchecked_routed_experts) and (
                    candidate.linear_tokens + unit.linear_tokens > self.pack_max_length
                ):
                    continue
                if candidate.tree_tokens + unit.tree_tokens > self.pack_max_length:
                    continue
                if candidate.tree_tokens > best_fit_load:
                    best_fit_load = candidate.tree_tokens
                    target = candidate
            if target is not None and _merge_tree_unit(target, unit, tree_samples, self.pack_max_length):
                continue
            target = None
            # Slow path: try prefix-sharing packs whose shared prefix can bring the
            # merged trie back under capacity, best-fit order, bounded trials.
            trials: list[tuple[int, int, _TreeUnit]] = []
            for candidate in final_packs:
                if (candidate.has_unchecked_routed_experts or unit.has_unchecked_routed_experts) and (
                    candidate.linear_tokens + unit.linear_tokens > self.pack_max_length
                ):
                    continue
                shared = min(
                    _lcp_len(candidate.prefix_tokens, unit.prefix_tokens),
                    candidate.tree_tokens,
                    unit.tree_tokens,
                )
                predicted = candidate.tree_tokens + unit.tree_tokens - shared
                if predicted <= self.pack_max_length:
                    trials.append((predicted, candidate.tree_tokens, candidate))
            trials.sort(key=lambda item: (-item[0], -item[1]))
            for _, _, candidate in trials[:8]:
                if _merge_tree_unit(candidate, unit, tree_samples, self.pack_max_length):
                    target = candidate
                    break
            if target is not None:
                continue
            final_packs.append(unit)

        has_mm_patches = (mm_patch_counts is not None and any(mm_patch_counts)) or any(
            unit.linear_patches > 0 for unit in final_packs
        )
        active_mm_patches = mm_patch_counts if (mm_patch_counts is not None and any(mm_patch_counts)) else None
        mm_packs: list[PackIndices] = []
        if mm_indices:
            mm_lengths = [data_lengths[index] for index in mm_indices]
            min_len_bins = max(1, math.ceil(sum(mm_lengths) / self.pack_max_length))
            # Spread linear-only visual samples (e.g. videos) across at least
            # min(len(mm_indices), dp_size) bins when visual-load balancing is active.
            init_bins = (
                min(len(mm_indices), max(min_len_bins, self.dp_size))
                if has_mm_patches and self.dp_size > 1
                else min_len_bins
            )
            mm_packs = [
                pack
                for pack in get_lpt_pack_infos(mm_indices, mm_lengths, self.pack_max_length, init_bins, dp_size=1)
                if pack
            ]
        mm_linear_tokens = [sum(data_lengths[index] for index in pack) for pack in mm_packs]
        mm_linear_patches = [
            sum(mm_patch_counts[index] for index in pack) if mm_patch_counts is not None else 0 for pack in mm_packs
        ]

        # Release Stage-1 / best-fit trie states before building any DP-balanced candidate so
        # planning never holds two full trie forests in memory simultaneously.
        state = None
        for pack in final_packs:
            pack.state = None

        if final_packs and stage1_units:
            bf_costs = [_effective_tree_pack_cost(pack, tree_samples, self.pack_max_length) for pack in final_packs]
            bf_eff = [tokens for tokens, _, _, _ in bf_costs]
            bf_patches = [patches for _, patches, _, _ in bf_costs]
            bf_vit_patches = [vit_patches for _, _, vit_patches, _ in bf_costs]
            bf_falls_back = [fb for _, _, _, fb in bf_costs]
            bf_lin = [pack.linear_tokens for pack in final_packs]
            bf_bucket, bf_raw = _tree_pack_schedule_loads(
                bf_eff, bf_falls_back, self.pack_max_length, self.tree_pad_align
            )
            mm_sched = [self.pack_max_length] * len(mm_packs)
            use_hybrid = has_mm_patches and (
                active_mm_patches is not None or any(bf_patches) or any(mm_linear_patches)
            )
            if use_hybrid:
                bf_total_waves = math.ceil((len(final_packs) + len(mm_packs)) / self.dp_size)
                bf_unique = sum(bf_vit_patches)
                target_bins = min(len(stage1_units), bf_total_waves * self.dp_size - len(mm_packs))
                if target_bins > 1:
                    balanced = _try_balance_tree_units(stage1_units, tree_samples, target_bins, self.pack_max_length)
                    if balanced is not None:
                        for pack in balanced:
                            pack.state = None
                        bal_costs = [
                            _effective_tree_pack_cost(pack, tree_samples, self.pack_max_length) for pack in balanced
                        ]
                        bal_eff = [tokens for tokens, _, _, _ in bal_costs]
                        bal_patches = [patches for _, patches, _, _ in bal_costs]
                        bal_vit_patches = [vit_patches for _, _, vit_patches, _ in bal_costs]
                        bal_falls_back = [fb for _, _, _, fb in bal_costs]
                        bal_lin = [pack.linear_tokens for pack in balanced]
                        bal_bucket, bal_raw = _tree_pack_schedule_loads(
                            bal_eff, bal_falls_back, self.pack_max_length, self.tree_pad_align
                        )
                        bal_unique = sum(bal_vit_patches)

                        def _hybrid_wave_cost(
                            t_patches: Sequence[int],
                            t_vit_patches: Sequence[int],
                            t_eff: Sequence[int],
                            t_lin: Sequence[int],
                            t_bucket: Sequence[int],
                            t_raw: Sequence[int],
                        ) -> tuple[int, int, int]:
                            items = [
                                ((pat, eff, lin), b_load, v_load, r_load)
                                for pat, v_load, eff, lin, b_load, r_load in zip(
                                    list(t_patches) + mm_linear_patches,
                                    list(t_vit_patches) + mm_linear_patches,
                                    list(t_eff) + mm_linear_tokens,
                                    list(t_lin) + mm_linear_tokens,
                                    list(t_bucket) + mm_sched,
                                    list(t_raw) + mm_sched,
                                )
                            ]
                            items.sort(key=lambda item: item[0], reverse=True)
                            b_loads = [b_load for _, b_load, _, _ in items]
                            v_loads = [v_load for _, _, v_load, _ in items]
                            r_loads = [r_load for _, _, _, r_load in items]
                            return (
                                sum(max(b_loads[i : i + self.dp_size]) for i in range(0, len(b_loads), self.dp_size)),
                                sum(max(v_loads[i : i + self.dp_size]) for i in range(0, len(v_loads), self.dp_size)),
                                sum(max(r_loads[i : i + self.dp_size]) for i in range(0, len(r_loads), self.dp_size)),
                            )

                        bal_total_waves = math.ceil((len(balanced) + len(mm_packs)) / self.dp_size)
                        bf_bucket_load, bf_vit_load, bf_raw_load = _hybrid_wave_cost(
                            bf_patches, bf_vit_patches, bf_eff, bf_lin, bf_bucket, bf_raw
                        )
                        bal_bucket_load, bal_vit_load, bal_raw_load = _hybrid_wave_cost(
                            bal_patches, bal_vit_patches, bal_eff, bal_lin, bal_bucket, bal_raw
                        )
                        if (
                            sum(bal_patches) <= sum(bf_patches)
                            and bal_unique <= bf_unique
                            and bal_total_waves <= bf_total_waves
                            and bal_vit_load <= bf_vit_load
                            and max(bal_vit_patches + mm_linear_patches, default=0)
                            <= max(bf_vit_patches + mm_linear_patches, default=0)
                            and (
                                bal_bucket_load < bf_bucket_load
                                or (
                                    bal_bucket_load == bf_bucket_load
                                    and sum(bal_eff) <= sum(bf_eff)
                                    and bal_raw_load < bf_raw_load
                                )
                            )
                        ):
                            final_packs = balanced
            else:
                bf_rank_units = _assign_tree_units_2d_lpt(
                    bf_eff + mm_linear_tokens, bf_lin + mm_linear_tokens, self.dp_size
                )
                bf_max_packs = max(len(rank) for rank in bf_rank_units)
                target_bins = min(len(stage1_units), bf_max_packs * self.dp_size - len(mm_packs))
                if target_bins > 1:
                    balanced = _try_balance_tree_units(stage1_units, tree_samples, target_bins, self.pack_max_length)
                    if balanced is not None:
                        for pack in balanced:
                            pack.state = None
                        bal_costs = [
                            _effective_tree_pack_cost(pack, tree_samples, self.pack_max_length) for pack in balanced
                        ]
                        bal_eff = [tokens for tokens, _, _, _ in bal_costs]
                        bal_falls_back = [fb for _, _, _, fb in bal_costs]
                        bal_lin = [pack.linear_tokens for pack in balanced]
                        bal_rank_units = _assign_tree_units_2d_lpt(
                            bal_eff + mm_linear_tokens, bal_lin + mm_linear_tokens, self.dp_size
                        )
                        bal_max_packs = max(len(rank) for rank in bal_rank_units)
                        bal_bucket, bal_raw = _tree_pack_schedule_loads(
                            bal_eff, bal_falls_back, self.pack_max_length, self.tree_pad_align
                        )
                        bf_bucket_load = _scheduled_wave_critical_load(bf_rank_units, bf_bucket + mm_sched)
                        bal_bucket_load = _scheduled_wave_critical_load(bal_rank_units, bal_bucket + mm_sched)
                        bf_raw_load = _scheduled_wave_critical_load(bf_rank_units, bf_raw + mm_sched)
                        bal_raw_load = _scheduled_wave_critical_load(bal_rank_units, bal_raw + mm_sched)
                        if bal_max_packs <= bf_max_packs and (
                            bal_bucket_load < bf_bucket_load
                            or (
                                bal_bucket_load == bf_bucket_load
                                and sum(bal_eff) <= sum(bf_eff)
                                and bal_raw_load < bf_raw_load
                            )
                        ):
                            final_packs = balanced

        text_packs = [pack.indices for pack in final_packs]
        text_linear_tokens = [pack.linear_tokens for pack in final_packs]
        text_linear_patches = [pack.linear_patches for pack in final_packs]
        text_costs = [_effective_tree_pack_cost(pack, tree_samples, self.pack_max_length) for pack in final_packs]
        text_effective_tokens = [tokens for tokens, _, _, _ in text_costs]
        text_effective_patches = [patches for _, patches, _, _ in text_costs]

        packs = text_packs + mm_packs
        if not packs:
            raise RuntimeError("Tree packing produced no packs for non-empty input")
        effective_pack_tokens = text_effective_tokens + mm_linear_tokens
        pack_linear_tokens = text_linear_tokens + mm_linear_tokens
        effective_pack_patches = text_effective_patches + mm_linear_patches
        pack_linear_patches = text_linear_patches + mm_linear_patches
        self._last_tree_tokens = {tuple(pack): tokens for pack, tokens in zip(packs, effective_pack_tokens)}
        self._last_tree_patches = {tuple(pack): patches for pack, patches in zip(packs, effective_pack_patches)}

        if has_mm_patches and (active_mm_patches is not None or any(effective_pack_patches)):
            all_packs: list[PackIndices] = list(packs)
            min_total = max(optimizer_steps, math.ceil(len(all_packs) / self.dp_size)) * self.dp_size
            all_packs.extend([] for _ in range(min_total - len(all_packs)))

            def hybrid_load_key(pack: PackIndices) -> tuple[int, int, int]:
                if not pack:
                    return (0, 0, 0)
                key = tuple(pack)
                patch_sum = self._last_tree_patches.get(key, 0)
                seq_tokens = self._last_tree_tokens[key]
                lin_tokens = sum(data_lengths[index] for index in pack)
                return (patch_sum, seq_tokens, lin_tokens)

            all_packs.sort(key=hybrid_load_key, reverse=True)
            rows = [
                all_packs[i : i + self.dp_size][::-1] if (i // self.dp_size) % 2 else all_packs[i : i + self.dp_size]
                for i in range(0, len(all_packs), self.dp_size)
            ]
            per_dp = [list(col) for col in zip(*rows)]
            spread_patches = (
                active_mm_patches
                if active_mm_patches is not None
                else [sum(p for _, _, p in tree_samples[i].image_spans) for i in range(len(data_lengths))]
            )
            if optimizer_steps == self.optimizer_steps:
                packed_data_indices = self._schedule_balanced_packs(per_dp, data_lengths, spread_patches)
            else:
                packed_data_indices = [[rank_p] for rank_p in per_dp]
        else:
            rank_units = _assign_tree_units_2d_lpt(effective_pack_tokens, pack_linear_tokens, self.dp_size)
            rank_packs = [[packs[unit] for unit in units] for units in rank_units]
            max_packs = max(len(rank) for rank in rank_packs)
            for rank in rank_packs:
                rank.extend([[] for _ in range(max_packs - len(rank))])
            packed_data_indices = [
                _partition_packs(rank_packs[dp_rank], optimizer_steps) for dp_rank in range(self.dp_size)
            ]

        seen = [index for rank in packed_data_indices for step in rank for pack in step for index in pack]
        if sorted(seen) != sorted(data_indices):
            raise RuntimeError("Tree packing plan must contain every data index exactly once")
        total_linear = sum(pack_linear_tokens)
        total_tree = sum(effective_pack_tokens)
        total_linear_patches = sum(pack_linear_patches)
        total_packed_patches = sum(effective_pack_patches)
        self._last_tree_metrics = {
            "tree_pack_count": float(len(text_packs)),
            "tree_linear_tokens": float(total_linear),
            "tree_packed_tokens": float(total_tree),
            "tree_compression_ratio": float(total_linear / total_tree) if total_tree > 0 else 0.0,
        }
        if total_linear_patches > 0:
            self._last_tree_metrics["tree_linear_mm_patches"] = float(total_linear_patches)
            self._last_tree_metrics["tree_packed_mm_patches"] = float(total_packed_patches)
        return packed_data_indices

    def _count_tree_padding(self, packed_data_indices: PackedDataIndices) -> int:
        total_packs = 0
        scheduled_tree_tokens = 0
        for dp_rank_indices in packed_data_indices:
            for step_indices in dp_rank_indices:
                total_packs += len(step_indices)
                for pack_indices in step_indices:
                    if not pack_indices:
                        continue
                    key = tuple(pack_indices)
                    if key not in self._last_tree_tokens:
                        raise RuntimeError("Tree pack missing from packing metrics")
                    scheduled_tree_tokens += self._last_tree_tokens[key]
        return total_packs * self.pack_max_length - scheduled_tree_tokens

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
            return self._last_tree_tokens.get(tuple(pack), sum(data_lengths[index] for index in pack))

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
