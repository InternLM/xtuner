# Copyright (c) OpenMMLab. All rights reserved.
"""Save a 1D or 2D/padded sharded Engram table in one standard safetensors file."""

from __future__ import annotations

import json
import struct
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor

from xtuner.v1.utils.dtensor import is_sharded_placement
from xtuner.v1.utils.interleaved_shard import RuntimeLayout


_MAX_CHUNK_BYTES = 32 * 1024**2


def save_engram_rows(
    path: Path,
    key: str,
    weight: torch.Tensor,
    dtype: torch.dtype,
    bucket_size: int,
    *,
    logical_rows: int | None = None,
) -> None:
    """Write a world-sharded Engram table collectively on a shared filesystem.

    Supports both 1D ``Shard(0)`` and 2D ``(_StridedShard, Shard)`` dim-0 sharded tables with optional
    alignment padding: writes only ``[0, logical_rows)`` under header shape ``[logical_rows, width]``.

    Args:
        path (Path): Destination for the single-key safetensors file.
        key (str): Name of the table in the Hugging Face checkpoint.
        weight (torch.Tensor): Two-dimensional DTensor sharded on dim 0 across the world.
        dtype (torch.dtype): Checkpoint precision selected by the model.
        bucket_size (int): Maximum bytes per copy, subject to a one-row minimum.
        logical_rows (int | None): Logical row count excluding alignment padding; defaults to
            ``weight.shape[0]``.
    """
    rank = dist.get_rank()
    nonce = [uuid4().hex if rank == 0 else ""]
    dist.broadcast_object_list(nonce, src=0)
    tmp = path.with_name(f".{path.name}.{nonce[0]}.tmp")
    try:
        with _check_ranks(key, "create"):
            if not isinstance(weight, DTensor) or weight.ndim != 2:
                raise ValueError("Expected a 2D sharded Engram DTensor")
            if not weight.placements or not all(
                is_sharded_placement(p) and p.dim == 0 for p in weight.placements
            ):
                raise ValueError(f"Expected dim-0 sharded Engram DTensor placements, got {weight.placements}")
            mesh = weight.device_mesh
            if mesh.size() != dist.get_world_size():
                raise ValueError("The Engram mesh must span the world")
            storage_rows, width = weight.shape
            target_rows = storage_rows if logical_rows is None else logical_rows
            if not 0 < target_rows <= storage_rows:
                raise ValueError(f"Expected 0 < logical_rows ({target_rows}) <= storage_rows ({storage_rows})")

            # 通过 RuntimeLayout.owned_runs 统一提取 1D/2D 有效行段并裁剪至 [0, target_rows)，跳过 padding 行。
            runs = RuntimeLayout.from_dtensor(weight).owned_runs()
            local = weight.to_local().detach()
            expected_local_rows = sum(run.local_size for run in runs)
            if local.shape != (expected_local_rows, width):
                raise ValueError(f"Expected local shape ({expected_local_rows}, {width}), got {tuple(local.shape)}")

            valid_slices: list[tuple[int, torch.Tensor]] = []
            for run in runs:
                g_start = run.global_offset[0]
                if g_start >= target_rows:
                    continue
                valid_len = min(run.local_size, target_rows - g_start)
                if valid_len > 0:
                    valid_slices.append((g_start, local.narrow(0, run.local_start, valid_len)))

            header = _safetensors_header(key, target_rows, width, dtype)
            size = len(header) + target_rows * width * dtype.itemsize
            if rank == 0:
                with tmp.open("xb") as file:
                    file.write(header)
                    file.truncate(size)
        with _check_ranks(key, "write"):
            for g_start, slice_tensor in valid_slices:
                _write_rows(tmp, header, g_start, slice_tensor, dtype, bucket_size)
        with _check_ranks(key, "publish"):
            if rank == 0:
                if tmp.stat().st_size != size:
                    raise OSError(f"Expected an Engram file of {size} bytes")
                tmp.replace(path)
    finally:
        if rank == 0:
            tmp.unlink(missing_ok=True)


def _safetensors_header(key: str, rows: int, width: int, dtype: torch.dtype) -> bytes:
    # safetensors.torch.save_file requires a complete tensor. Encode just its length-prefixed JSON
    # header here so that a standard safe_open reader can still slice the result by row.
    if sys.byteorder != "little":
        raise ValueError("Streaming safetensors requires little-endian tensor storage")
    tag = {torch.bfloat16: "BF16", torch.float32: "F32"}[dtype]
    spec = {"dtype": tag, "shape": [rows, width], "data_offsets": [0, rows * width * dtype.itemsize]}
    header = json.dumps({key: spec}, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 8)
    return struct.pack("<Q", len(header)) + header


def _write_rows(
    path: Path, header: bytes, start: int, local: torch.Tensor, dtype: torch.dtype, bucket_size: int
) -> None:
    row_bytes = local.shape[1] * dtype.itemsize
    chunk_rows = max(1, min(bucket_size, _MAX_CHUNK_BYTES) // row_bytes)
    with path.open("r+b") as file:
        if file.read(len(header)) != header:
            raise ValueError("Inconsistent Engram checkpoint headers across ranks")
        file.seek(len(header) + start * row_bytes)
        for offset in range(0, local.shape[0], chunk_rows):
            block = local[offset : offset + chunk_rows].to(device="cpu", dtype=dtype).contiguous()
            # View bytes without a second copy, including BF16 which NumPy cannot represent directly.
            payload = memoryview(block.view(torch.uint8).numpy()).cast("B")
            if file.write(payload) != len(payload):
                raise OSError("Short write while saving Engram rows")
            del payload, block


@contextmanager
def _check_ranks(key: str, stage: str) -> Iterator[None]:
    # A failed writer must not leave the other ranks waiting at a barrier or publish a sparse hole.
    error = None
    try:
        yield
    except Exception as exc:
        error = f"rank {dist.get_rank()}: {type(exc).__name__}: {exc}"
    errors: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    failures = [message for message in errors if message]
    if failures:
        raise RuntimeError(f"Failed to {stage} {key}: {', '.join(failures)}")
