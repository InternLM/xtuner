from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import ray
import torch

from xtuner.v1.model.base import TransformerConfig
from xtuner.v1.model.compose.base import BaseComposeConfig


_UINT16_CAPACITY = 1 << 16


@dataclass(frozen=True)
class _RoutedExpertsPadding:
    length: int


@dataclass(frozen=True)
class _TreeRoutedExperts:
    """Compact CPU real-token routes of a prefix-tree pack; tail padding is
    filled per SP shard."""

    real_routes: torch.Tensor
    total_len: int


def _resolve_tree_pack_routed_experts(
    raw_entries: Sequence[object],
    *,
    lengths: Sequence[int],
    model_cfg: TransformerConfig | BaseComposeConfig,
) -> tuple[list[torch.Tensor], torch.dtype] | None:
    """Resolve one tree pack's per-sample Ray refs into aligned ``(L, layers,
    topk)`` route tensors without mutating source samples."""
    language_cfg = _language_cfg(model_cfg)
    n_routed_experts = getattr(language_cfg, "n_routed_experts", 0)
    if not n_routed_experts:
        return None
    if len(raw_entries) != len(lengths):
        raise ValueError(f"Tree routed_experts count ({len(raw_entries)}) != sample count ({len(lengths)})")
    num_layers = language_cfg.num_hidden_layers
    num_experts = language_cfg.num_experts_per_tok
    storage_dtype = _rollout_routed_experts_storage_dtype(n_routed_experts)

    pending_refs: list[ray.ObjectRef] = []
    for entry in raw_entries:
        if isinstance(entry, ray.ObjectRef):
            pending_refs.append(entry)
        elif isinstance(entry, list):
            for ref in entry:
                if not isinstance(ref, ray.ObjectRef):
                    raise ValueError(f"Invalid rollout_routed_expert_refs element type: {type(ref)}")
                pending_refs.append(ref)
        else:
            raise ValueError(f"Invalid rollout_routed_expert_refs type: {type(entry)}")

    resolved_refs = ray.get(pending_refs) if pending_refs else []
    aligned_list: list[torch.Tensor] = []
    ref_idx = 0
    for entry, expected_len in zip(raw_entries, lengths):
        if isinstance(entry, list):
            n_chunks, drop = len(entry), 1
        else:
            n_chunks, drop = 1, 0
        rows: list[np.ndarray] = []
        for chunk in resolved_refs[ref_idx : ref_idx + n_chunks]:
            arr = np.asarray(chunk).reshape(-1, num_layers, num_experts)
            if drop:
                n_drop = min(drop, arr.shape[0])
                arr, drop = arr[n_drop:], drop - n_drop
            if arr.shape[0] == 0:
                continue
            if storage_dtype == torch.uint16:
                _validate_routed_experts_uint16_range(arr)
            min_id = int(arr.min())
            max_id = int(arr.max())
            if min_id < 0 or max_id >= n_routed_experts:
                raise ValueError(f"Routed-expert IDs out of range [0, {n_routed_experts}): min={min_id}, max={max_id}")
            rows.append(arr)
        ref_idx += n_chunks
        aligned = np.concatenate(rows, axis=0) if rows else np.zeros((0, num_layers, num_experts), dtype=np.int64)
        if aligned.shape[0] != expected_len:
            raise ValueError(
                f"Sample routed_experts rows ({aligned.shape[0]}) does not match sample tokens ({expected_len})"
            )
        storage_np_dtype = np.uint16 if storage_dtype == torch.uint16 else np.int64
        aligned_list.append(torch.from_numpy(aligned.astype(storage_np_dtype, copy=False)))
    return aligned_list, storage_dtype


def _build_routed_experts_shard(
    raw_routed_experts: object,
    *,
    total_len: int,
    shard_start: int,
    shard_size: int,
    model_cfg: TransformerConfig | BaseComposeConfig,
) -> torch.Tensor | None:
    """Resolve refs and copy only this SP rank's route rows.

    Every rank fetches and validates the whole pack before clipping to its local
    interval, so malformed routes fail symmetrically before any collective runs.

    Args:
        raw_routed_experts (object): Per-sample Ray refs or explicit padding sentinels.
        total_len (int): Global padded token count of the pack.
        shard_start (int): Global offset of this SP rank's first local token.
        shard_size (int): Local token count of this SP rank.
        model_cfg (TransformerConfig | BaseComposeConfig): Model config carrying the MoE sizes.

    Returns:
        torch.Tensor | None: Local routed-expert shard, or None for dense models.
    """
    language_cfg = _language_cfg(model_cfg)
    n_routed_experts = getattr(language_cfg, "n_routed_experts", 0)
    if not n_routed_experts:
        return None
    num_layers = language_cfg.num_hidden_layers
    num_experts = language_cfg.num_experts_per_tok
    storage_dtype = _rollout_routed_experts_storage_dtype(n_routed_experts)

    if isinstance(raw_routed_experts, _TreeRoutedExperts):
        if raw_routed_experts.total_len != total_len:
            raise ValueError(
                f"Tree routed_experts total_len ({raw_routed_experts.total_len}) != pack length ({total_len})"
            )
        real_routes = raw_routed_experts.real_routes
        num_real = int(real_routes.shape[0])
        if num_real > total_len:
            raise ValueError(f"Tree real routed_experts rows ({num_real}) exceed pack length ({total_len})")
        shard_end = shard_start + shard_size
        out = torch.empty((shard_size, num_layers, num_experts), dtype=storage_dtype)
        real_start, real_end = max(0, shard_start), min(num_real, shard_end)
        if real_start < real_end:
            out[real_start - shard_start : real_end - shard_start].copy_(real_routes[real_start:real_end])
        pad_start, pad_end = max(num_real, shard_start), min(total_len, shard_end)
        if pad_start < pad_end:
            _fill_padding_routed_experts(
                out[pad_start - shard_start : pad_end - shard_start],
                global_start=pad_start,
                n_routed_experts=n_routed_experts,
            )
        if shard_end > total_len:
            out[max(0, total_len - shard_start) :].zero_()
        return out

    if not isinstance(raw_routed_experts, (list, tuple)):
        raise ValueError(f"Invalid rollout_routed_expert_refs type: {type(raw_routed_experts)}")
    entries: Sequence[object] = raw_routed_experts

    # 各 SP rank 收齐同一组 Ref 并一次 ray.get，保证后续校验在任何集体通信前对称失败。
    pending_refs: list[ray.ObjectRef] = []
    for entry in entries:
        if isinstance(entry, ray.ObjectRef):
            pending_refs.append(entry)
        elif isinstance(entry, list):
            for ref in entry:
                if not isinstance(ref, ray.ObjectRef):
                    raise ValueError(f"Invalid rollout_routed_expert_refs element type: {type(ref)}")
                pending_refs.append(ref)
        elif not isinstance(entry, _RoutedExpertsPadding):
            raise ValueError(f"Invalid rollout_routed_expert_refs type: {type(entry)}")

    resolved_refs = ray.get(pending_refs) if pending_refs else []
    shard_end = shard_start + shard_size
    out = torch.empty((shard_size, num_layers, num_experts), dtype=storage_dtype)

    pos = 0
    ref_idx = 0
    for entry in entries:
        if isinstance(entry, _RoutedExpertsPadding):
            ov_start, ov_end = max(pos, shard_start), min(pos + entry.length, shard_end)
            if ov_start < ov_end:
                _fill_padding_routed_experts(
                    out[ov_start - shard_start : ov_end - shard_start],
                    global_start=ov_start,
                    n_routed_experts=n_routed_experts,
                )
            pos += entry.length
            continue
        # 多轮轨迹首行是首轮前置的零对齐行，打包前统一丢弃。
        if isinstance(entry, list):
            n_chunks, drop = len(entry), 1
        else:
            n_chunks, drop = 1, 0
        for chunk in resolved_refs[ref_idx : ref_idx + n_chunks]:
            arr: np.ndarray = np.asarray(chunk).reshape(-1, num_layers, num_experts)
            if drop:
                n_drop = min(drop, arr.shape[0])
                arr, drop = arr[n_drop:], drop - n_drop
            if arr.shape[0] == 0:
                continue
            if storage_dtype == torch.uint16:
                _validate_routed_experts_uint16_range(arr)
            ov_start, ov_end = max(pos, shard_start), min(pos + arr.shape[0], shard_end)
            if ov_start < ov_end:
                out[ov_start - shard_start : ov_end - shard_start].numpy()[:] = arr[ov_start - pos : ov_end - pos]
            pos += arr.shape[0]
        ref_idx += n_chunks

    del resolved_refs
    assert pos == total_len, f"rollout_routed_experts.size(0) {pos} != input_ids.size(1) {total_len}"
    if shard_end > total_len:
        out[max(0, total_len - shard_start) :].zero_()
    return out


def _fill_padding_routed_experts(dst: torch.Tensor, *, global_start: int, n_routed_experts: int) -> None:
    """Fill padding routes deterministically and evenly across experts.

    Args:
        dst (torch.Tensor): Local ``(n_tokens, num_layers, num_experts)`` slice to fill.
        global_start (int): Global position of ``dst[0]``.
        n_routed_experts (int): Number of routed experts.
    """
    n_tokens, num_layers, num_experts = dst.shape
    if n_tokens == 0:
        return
    period = n_routed_experts // math.gcd(n_routed_experts, num_experts)
    layer_slot = torch.arange(num_layers, dtype=torch.int64).view(1, num_layers, 1) + torch.arange(
        num_experts, dtype=torch.int64
    ).view(1, 1, num_experts)
    if period <= 1024 and n_tokens > period:
        offsets = (torch.arange(period, dtype=torch.int64) * num_experts).view(period, 1, 1)
        tile = ((offsets + layer_slot) % n_routed_experts).to(dst.dtype)
        phase = global_start % period
        if phase:
            tile = torch.roll(tile, shifts=-phase, dims=0)
        for start in range(0, n_tokens, period):
            end = min(start + period, n_tokens)
            dst[start:end].copy_(tile[: end - start])
        return
    for start in range(0, n_tokens, 256):
        end = min(start + 256, n_tokens)
        positions = (torch.arange(global_start + start, global_start + end, dtype=torch.int64) * num_experts).view(
            -1, 1, 1
        )
        dst[start:end].copy_(((positions + layer_slot) % n_routed_experts).to(dst.dtype))


def _validate_routed_experts_uint16_range(rollout_routed_experts: np.ndarray) -> None:
    """Verify non-compact routed-expert IDs fit uint16 before narrowing copy.

    Args:
        rollout_routed_experts (np.ndarray): One resolved chunk of expert ids.
    """
    if rollout_routed_experts.size == 0 or rollout_routed_experts.dtype in (np.uint8, np.uint16):
        return
    min_expert_id = rollout_routed_experts.min()
    max_expert_id = rollout_routed_experts.max()
    if min_expert_id < 0 or max_expert_id >= _UINT16_CAPACITY:
        raise ValueError(
            f"Routed-expert IDs cannot be represented as uint16: min={min_expert_id}, max={max_expert_id}"
        )


def _language_cfg(model_cfg: TransformerConfig | BaseComposeConfig):
    return model_cfg.text_config if isinstance(model_cfg, BaseComposeConfig) else model_cfg


def _rollout_routed_experts_storage_dtype(n_routed_experts: int) -> torch.dtype:
    """Choose a compact lossless dtype for stored routed-expert IDs."""
    if n_routed_experts <= _UINT16_CAPACITY:
        return torch.uint16
    return torch.long
