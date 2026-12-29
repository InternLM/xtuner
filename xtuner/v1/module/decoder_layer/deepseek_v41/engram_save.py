# Copyright (c) OpenMMLab. All rights reserved.
"""Save a sharded Engram table in one safetensors file."""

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

from .engram import table_row_range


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

    Rank zero creates the header. Each rank writes its own contiguous range to a separate file offset.
    Only the temporary name and the success or failure of each stage travel between ranks.

    Args:
        path (Path): Destination for the single-key safetensors file.
        key (str): Name of the table in the Hugging Face checkpoint.
        weight (torch.Tensor): Two-dimensional DTensor sharded by row over the world.
        dtype (torch.dtype): Checkpoint precision selected by the model.
        bucket_size (int): Maximum bytes per copy, subject to a one-row minimum.
        logical_rows (int | None): Rows to export, excluding any FSDP alignment padding.
    """
    rank = dist.get_rank()
    nonce = [uuid4().hex if rank == 0 else ""]
    dist.broadcast_object_list(nonce, src=0)
    tmp = path.with_name(f".{path.name}.{nonce[0]}.tmp")
    try:
        with _check_ranks(key, "create"):
            if not isinstance(weight, DTensor):
                raise ValueError("Expected a row-sharded Engram DTensor")
            mesh = weight.device_mesh
            if mesh.size() != dist.get_world_size():
                raise ValueError("The Engram mesh must span the world")
            rows = weight.size(0) if logical_rows is None else logical_rows
            width = weight.size(1)
            start, end = table_row_range(weight, rows)
            local = weight.to_local().detach()[: end - start]
            if local.shape != (end - start, width):
                raise ValueError(f"Expected rows [{start}, {end}) of width {width}, got {local.shape}")
            header = _safetensors_header(key, rows, width, dtype)
            size = len(header) + rows * width * dtype.itemsize
            if rank == 0:
                with tmp.open("xb") as file:
                    file.write(header)
                    file.truncate(size)
        with _check_ranks(key, "write"):
            _write_rows(tmp, header, start, local, dtype, bucket_size)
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
