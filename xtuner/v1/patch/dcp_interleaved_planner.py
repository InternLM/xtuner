"""DCP planners that make ``InterleavedShard`` (tpep) DTensors participate in
DCP.

An ``InterleavedShard`` DTensor (per-expert column-parallel fused MoE weights, produced when
``tp_size > 1``) stores a local tensor that is **several interleaved runs** of the global
tensor rather than one contiguous slice. DCP's default planners model each DTensor as a single
contiguous chunk via ``compute_local_shape_and_global_offset`` — which cannot describe this
placement: on torch >= 2.9 it raises (``_StridedShard`` split_factor != aggregate mesh size),
and on 2.8 it silently returns a wrong ``(size, offset)``. Either way the default path is
unusable for these params, which is why they used to be dropped from DCP.

The fix routes those DTensors through ``RuntimeLayout.owned_runs()``, which
decomposes the local tensor into contiguous ``Run`` records mapped to their true global
offsets. Each run becomes one ``WriteItem`` (save) / ``ReadItem`` (load), so the checkpoint is
stored in global coordinates and reshards correctly across different tp/ep topologies.

Every other object (plain tensors, non-interleaved DTensors, optimizer state) falls through to
the default planner unchanged.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch.distributed._shard._utils import narrow_tensor_by_index
from torch.distributed.checkpoint.default_planner import DefaultLoadPlanner
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    MetadataIndex,
    TensorProperties,
    TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner import (
    LoadPlan,
    ReadItem,
    SavePlan,
    SavePlanner,
    TensorWriteData,
    WriteItem,
    WriteItemType,
)
from torch.distributed.checkpoint.planner_helpers import (  # type: ignore[attr-defined]
    _compare_save_plans,
    _create_read_items,
    _create_write_items,
    create_read_items_for_chunk_list,
)
from torch.distributed.tensor import DTensor

from xtuner.v1.utils.interleaved_shard import Run, RuntimeLayout

from .xtuner_cache_planner import XtunerCacheSavePlanner


__all__ = ["InterleavedShardSavePlanner", "InterleavedShardLoadPlanner"]


class InterleavedShardSavePlanner(XtunerCacheSavePlanner):
    """DCP ``SavePlanner`` that emits per-run ``WriteItem``s for interleaved or
    logically-trimmed dim-0 sharded DTensors, while preserving
    :class:`XtunerCacheSavePlanner`'s incremental-save plan caching for every
    other object."""

    _interleaved_runs: dict[str, dict[tuple, Run]]

    def __init__(
        self,
        flatten_state_dict: bool = True,
        flatten_sharded_tensors: bool = True,
        dedup_replicated_tensors: bool | None = None,
        dedup_save_to_lowest_rank: bool = False,
        enable_plan_caching: bool = False,
        cache_key_prefix: str = "",
        logical_row_layouts: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(
            flatten_state_dict=flatten_state_dict,
            flatten_sharded_tensors=flatten_sharded_tensors,
            dedup_replicated_tensors=dedup_replicated_tensors,
            dedup_save_to_lowest_rank=dedup_save_to_lowest_rank,
            enable_plan_caching=enable_plan_caching,
            cache_key_prefix=cache_key_prefix,
        )
        self._logical_row_layouts = _normalize_logical_row_layouts(logical_row_layouts)

    def create_local_plan(self) -> SavePlan:
        # Build write items directly. Interleaved DTensors must NOT reach torch's default write-item
        # builder: ``compute_local_shape_and_global_offset`` raises for their ``_StridedShard``
        # placement (split_factor != aggregate mesh size) on torch >= 2.9, and silently returns a
        # wrong single chunk on 2.8. Padded dim-0 sharded tables declared via ``logical_row_layouts``
        # also route here so only valid rows [0, logical_rows) are written under logical global shape.
        requests: list[WriteItem] = []
        self._interleaved_runs = {}
        for fqn, obj in self.state_dict.items():
            if isinstance(obj, DTensor):
                if obj.device_mesh.get_coordinate() is None:
                    continue
                layout = RuntimeLayout.from_dtensor(obj)
                logical_rows = _match_logical_rows(fqn, obj, self._logical_row_layouts)
                if layout.is_interleaved or logical_rows is not None:
                    runs = layout.owned_runs()
                    if logical_rows is not None:
                        runs = _clip_runs_to_logical_rows(runs, logical_rows)
                        global_size = torch.Size((logical_rows, *obj.shape[1:]))
                    else:
                        global_size = torch.Size(obj.shape)
                    items, run_map = _interleaved_write_items(fqn, obj, runs, global_size=global_size)
                    requests.extend(items)
                    if run_map:
                        self._interleaved_runs[fqn] = run_map
                else:
                    requests.extend(_create_write_items(fqn, obj))
            else:
                requests.extend(_create_write_items(fqn, obj))
        plan = SavePlan(requests)
        if self.flatten_state_dict:
            plan = dataclasses.replace(plan, planner_data=self.mappings)
        self.plan = plan

        # Mirror DefaultSavePlanner.create_local_plan's caching short-circuit (torch 2.7.x
        # incremental save): skip re-sending an unchanged local plan to the coordinator.
        if self._enable_plan_caching:  # type: ignore[attr-defined]
            cached = SavePlanner._cached_save_plan  # type: ignore[attr-defined]
            if self._cached_plans_key in cached and _compare_save_plans(plan, cached[self._cached_plans_key]):
                return SavePlan([], usable=False)  # type: ignore[call-arg]
            cached[self._cached_plans_key] = plan
        return self.plan

    def resolve_data(self, write_item: WriteItem):
        offset = write_item.index.offset
        if offset is not None:
            run = self._interleaved_runs.get(write_item.index.fqn, {}).get(tuple(offset))
            if run is not None:
                local = self.state_dict[write_item.index.fqn]._local_tensor
                return local.narrow(0, run.local_start, run.local_size).contiguous()
        return super().resolve_data(write_item)


class InterleavedShardLoadPlanner(DefaultLoadPlanner):
    """DCP ``LoadPlanner`` that reads interleaved or logically-trimmed dim-0
    sharded DTensors per run, resharding across topologies and zeroing any
    runtime padding tails."""

    _interleaved_runs: dict[str, dict[tuple, Run]]

    def __init__(
        self,
        flatten_state_dict: bool = True,
        flatten_sharded_tensors: bool = True,
        allow_partial_load: bool = False,
        logical_row_layouts: Mapping[str, int] | None = None,
    ) -> None:
        super().__init__(
            flatten_state_dict=flatten_state_dict,
            flatten_sharded_tensors=flatten_sharded_tensors,
            allow_partial_load=allow_partial_load,
        )
        self._logical_row_layouts = _normalize_logical_row_layouts(logical_row_layouts)

    def create_local_plan(self) -> LoadPlan:
        assert self.metadata is not None
        # Reimplement the default per-fqn read-item loop so interleaved and logically-trimmed DTensors
        # never reach torch's default chunk builder. Every other object uses the default builder unchanged.
        self._interleaved_runs = {}
        requests: list[ReadItem] = []
        strict = not self.allow_partial_load
        for fqn, obj in self.state_dict.items():
            if fqn not in self.metadata.state_dict_metadata:
                if strict:
                    raise RuntimeError(f"Missing key in checkpoint state_dict: {fqn}.")
                continue
            md = self.metadata.state_dict_metadata[fqn]
            if isinstance(obj, DTensor):
                if obj.device_mesh.get_coordinate() is None:
                    continue
                layout = RuntimeLayout.from_dtensor(obj)
                logical_rows = _match_logical_rows(fqn, obj, self._logical_row_layouts)
                if layout.is_interleaved or logical_rows is not None:
                    runs = layout.owned_runs()
                    if logical_rows is not None:
                        _validate_logical_metadata(fqn, obj, md, logical_rows)
                        # Zero every local padding tail here so padding-only ranks (0 ReadItems)
                        # are guaranteed deterministic zeros with no stale memory.
                        _zero_padding_rows(obj._local_tensor, runs, logical_rows)
                        runs = _clip_runs_to_logical_rows(runs, logical_rows)
                    if runs:
                        local_chunks = [
                            ChunkStorageMetadata(offsets=torch.Size(run.global_offset), sizes=torch.Size(run.sizes))
                            for run in runs
                        ]
                        self._interleaved_runs[fqn] = {tuple(run.global_offset): run for run in runs}
                        requests.extend(create_read_items_for_chunk_list(fqn, md, local_chunks))  # type: ignore[arg-type]
                else:
                    requests.extend(_create_read_items(fqn, md, obj))
            else:
                requests.extend(_create_read_items(fqn, md, obj))
        return LoadPlan(requests)

    def resolve_tensor(self, read_item: ReadItem):
        offset = read_item.dest_index.offset
        run = (
            self._interleaved_runs.get(read_item.dest_index.fqn, {}).get(tuple(offset)) if offset is not None else None
        )
        if run is not None:
            local = self.state_dict[read_item.dest_index.fqn]._local_tensor
            run_slice = local.narrow(0, run.local_start, run.local_size)
            # ``dest_offsets`` / ``lengths`` are relative to the run (the "current shard"), so narrow
            # the run slice — not the whole local tensor — to land the checkpoint bytes correctly.
            return narrow_tensor_by_index(run_slice, read_item.dest_offsets, read_item.lengths)
        return super().resolve_tensor(read_item)


def _strip_checkpoint_wrapper(fqn: str) -> str:
    return ".".join(part for part in fqn.split(".") if part not in ("_checkpoint_wrapped_module", "_orig_mod"))


def _normalize_logical_row_layouts(logical_row_layouts: Mapping[str, int] | None) -> dict[str, int]:
    if not logical_row_layouts:
        return {}
    normalized: dict[str, int] = {}
    for raw_fqn, num_rows in logical_row_layouts.items():
        if not isinstance(num_rows, int) or isinstance(num_rows, bool) or num_rows <= 0:
            raise ValueError(f"Logical row count for {raw_fqn!r} must be a positive int, got {num_rows!r}")
        clean_fqn = _strip_checkpoint_wrapper(raw_fqn)
        existing = normalized.get(clean_fqn)
        if existing is not None and existing != num_rows:
            raise ValueError(f"Conflicting logical row counts for {clean_fqn!r}: {existing} vs {num_rows}")
        normalized[clean_fqn] = num_rows
    return normalized


def _match_logical_rows(
    fqn: str,
    obj: Any,
    logical_row_layouts: Mapping[str, int],
) -> int | None:
    if not logical_row_layouts or not isinstance(obj, DTensor) or obj.ndim < 1:
        return None
    clean = fqn
    if clean.startswith("model."):
        clean = clean[len("model.") :]
    elif clean.startswith("optimizer.state."):
        clean = clean[len("optimizer.state.") :]
    clean = _strip_checkpoint_wrapper(clean)

    matched_rows = logical_row_layouts.get(clean)
    if matched_rows is None:
        parent, sep, _leaf = clean.rpartition(".")
        if sep:
            # Direct optimizer state leaf (e.g. exp_avg, exp_avg_sq, momentum, variance).
            matched_rows = logical_row_layouts.get(parent)
    if matched_rows is None:
        return None
    if obj.shape[0] < matched_rows:
        raise ValueError(f"Tensor {fqn!r} has global dim-0 size {obj.shape[0]} < logical_rows={matched_rows}")
    return matched_rows


def _clip_runs_to_logical_rows(runs: Sequence[Run], logical_rows: int) -> list[Run]:
    clipped: list[Run] = []
    for run in runs:
        global_start = run.global_offset[0]
        if global_start >= logical_rows:
            continue
        valid_rows = min(run.local_size, logical_rows - global_start)
        if valid_rows <= 0:
            continue
        clipped.append(
            Run(
                global_offset=run.global_offset,
                sizes=(valid_rows,) + run.sizes[1:],
                local_start=run.local_start,
                local_size=valid_rows,
            )
        )
    return clipped


def _zero_padding_rows(local_tensor: torch.Tensor, runs: Sequence[Run], logical_rows: int) -> None:
    for run in runs:
        global_start = run.global_offset[0]
        valid_rows = max(0, min(run.local_size, logical_rows - global_start))
        pad_rows = run.local_size - valid_rows
        if pad_rows > 0:
            local_tensor.narrow(0, run.local_start + valid_rows, pad_rows).zero_()


def _validate_logical_metadata(
    fqn: str,
    obj: DTensor,
    md: Any,
    logical_rows: int,
) -> None:
    if not isinstance(md, TensorStorageMetadata):
        raise TypeError(f"Expected TensorStorageMetadata for {fqn!r}, got {type(md).__name__}")
    if len(md.size) != obj.ndim or tuple(md.size[1:]) != tuple(obj.shape[1:]):
        raise ValueError(
            f"Checkpoint tensor {fqn!r} shape {tuple(md.size)} does not match expected trailing shape {tuple(obj.shape)}"
        )
    if md.size[0] != logical_rows:
        raise ValueError(
            f"Checkpoint tensor {fqn!r} has dim-0 size {md.size[0]}, expected logical_rows={logical_rows}"
        )


def _interleaved_write_items(
    fqn: str,
    dt: DTensor,
    runs: list[Run],
    *,
    global_size: torch.Size | None = None,
) -> tuple[list[WriteItem], dict[tuple, Run]]:
    properties = TensorProperties.create_from_tensor(dt._local_tensor)
    resolved_global_size = torch.Size(dt.shape) if global_size is None else global_size
    items: list[WriteItem] = []
    run_map: dict[tuple, Run] = {}
    for run in runs:
        offsets = torch.Size(run.global_offset)
        sizes = torch.Size(run.sizes)
        items.append(
            WriteItem(
                index=MetadataIndex(fqn, offsets),
                type=WriteItemType.SHARD,
                tensor_data=TensorWriteData(
                    chunk=ChunkStorageMetadata(offsets=offsets, sizes=sizes),
                    properties=properties,
                    size=resolved_global_size,
                ),
            )
        )
        run_map[tuple(run.global_offset)] = run
    return items, run_map
