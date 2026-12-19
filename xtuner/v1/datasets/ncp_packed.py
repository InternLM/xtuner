"""Dataset and collator for NCP packed numeric arrays."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from typing_extensions import TypedDict

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.utils import IGNORE_INDEX

from .data_item import DataItem


class NCPPackedDataItem(DataItem):
    position_ids: list[int]
    cu_seqlens: list[int]
    max_seqlen: int


class NCPPackedCollateItem(TypedDict):
    seq_ctx: SequenceContext
    shifted_labels: torch.Tensor


@dataclass
class _NpyHeader:
    shape: tuple[int, ...]
    fortran_order: bool
    dtype: np.dtype
    data_offset: int


class _NpyReader:
    """Share NPY header parsing and pread handling without materializing
    arrays."""

    def __init__(self, path: Path, ndim: int) -> None:
        self.path = path
        with path.open("rb") as stream:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(stream)
            elif version == (2, 0):
                shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(stream)
            else:
                raise ValueError(f"Unsupported NPY version {version}: {path}")
            self.header = _NpyHeader(tuple(shape), bool(fortran_order), dtype, stream.tell())
        if self.header.fortran_order or len(self.header.shape) != ndim:
            raise ValueError(f"Expected C-order {ndim}-D NPY: {path} ({self.header.shape})")
        self.fd: int | None = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.header.shape

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

    def _read(self, start: int, count: int, description: str) -> np.ndarray:
        if self.fd is None:
            self.fd = os.open(self.path, os.O_RDONLY)
        nbytes = count * self.header.dtype.itemsize
        raw = os.pread(self.fd, nbytes, self.header.data_offset + start * self.header.dtype.itemsize)
        if len(raw) != nbytes:
            raise OSError(f"Short read for {description}: {self.path}")
        return np.frombuffer(raw, dtype=self.header.dtype, count=count)


class _NpyRows(_NpyReader):
    """Read one row at a time with pread to support GPFS without mmap."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, ndim=2)

    def row(self, index: int) -> np.ndarray:
        if index < 0 or index >= self.shape[0]:
            raise IndexError(f"row {index} outside {self.shape}: {self.path}")
        width = int(self.shape[1])
        return self._read(int(index) * width, width, f"row {index}")


class _NpyVector(_NpyReader):
    """Read a 1-D NPY range with pread."""

    def __init__(self, path: Path) -> None:
        super().__init__(path, ndim=1)

    def range(self, start: int, end: int) -> np.ndarray:
        if start < 0 or end < start or end > self.shape[0]:
            raise IndexError(f"range {start}:{end} outside {self.shape}: {self.path}")
        count = int(end - start)
        if count == 0:
            return np.empty((0,), dtype=self.header.dtype)
        return self._read(int(start), count, f"range {start}:{end}")


class NCPPackedDataset(torch.utils.data.Dataset[NCPPackedDataItem]):
    """Read one sharded NCP pack directory without materializing arrays."""

    def __init__(
        self,
        anno_path: str | Path,
        sequence_length: int | None = None,
        **_kwargs,
    ) -> None:
        self.pack_dir = Path(anno_path)
        self.manifest = json.loads((self.pack_dir / "manifest.json").read_text())
        self.sequence_length = int(sequence_length or self.manifest["sequence_length"])
        if self.sequence_length != int(self.manifest["sequence_length"]):
            raise ValueError(
                f"Requested sequence length {sequence_length} does not match "
                f"pack manifest {self.manifest['sequence_length']}"
            )
        if self.manifest.get("format") != "conceptlm_offline_packed_numeric_npy":
            raise ValueError(f"Unsupported NCP pack format: {self.manifest.get('format')!r}")

        arrays = self.manifest["arrays"]
        self.token_parts = self._load_parts(arrays["token_ids.npy"])
        self.target_parts = self._load_parts(arrays["target_ids.npy"])
        self.position_parts = self._load_parts(arrays["position_ids.npy"])
        self.loss_parts = self._load_parts(arrays["loss_mask.npy"])
        self.max_parts = self._load_vectors(arrays["max_seqlen.npy"])
        self.cu_offsets = np.load(self.pack_dir / arrays["cu_seqlens_offsets.npy"][0])
        self.cu_values = _NpyVector(self.pack_dir / arrays["cu_seqlens_values.npy"][0])
        part_counts = {
            len(self.token_parts),
            len(self.target_parts),
            len(self.position_parts),
            len(self.loss_parts),
            len(self.max_parts),
        }
        if len(part_counts) != 1:
            raise ValueError("NCP pack part counts are inconsistent")

        self.row_starts: list[int] = []
        cursor = 0
        for part in self.token_parts:
            self.row_starts.append(cursor)
            cursor += part.shape[0]
        self._len = cursor
        expected_rows = int(self.manifest["rows"])
        if self._len != expected_rows:
            raise ValueError(f"NCP pack contains {self._len} rows, manifest declares {expected_rows}")
        if self.cu_offsets.shape != (self._len + 1,):
            raise ValueError(f"cu_seqlens_offsets shape {self.cu_offsets.shape} does not match {self._len} rows")
        if self.cu_values.shape != (int(self.cu_offsets[-1]),):
            raise ValueError("cu_seqlens_values does not match cu_seqlens_offsets")
        if self.cu_offsets[0] != 0 or np.any(np.diff(self.cu_offsets) < 2):
            raise ValueError("Each NCP row must have at least two cu_seqlens boundaries")
        self._validate_array_shapes()
        self._validate_metadata()
        self._attention_costs: np.ndarray | None = None

    def _validate_array_shapes(self) -> None:
        """Validate the on-disk NCP packed schema before any row is read.

        A packed row contains ``sequence_length + 1`` source tokens. Causal
        shifting consumes the first token, so the model sees ``sequence_length``
        inputs and ``loss_mask`` has exactly ``sequence_length`` entries. The
        final stored token is the next-token target for the last input token and
        its position entry is unused; position IDs reset to zero at every
        document boundary and the final unused entry is zero.
        """
        expected_widths = {
            "token_ids": self.sequence_length + 1,
            "target_ids": self.sequence_length + 1,
            "position_ids": self.sequence_length + 1,
            "loss_mask": self.sequence_length,
        }
        for label, parts, width in (
            ("token_ids", self.token_parts, expected_widths["token_ids"]),
            ("target_ids", self.target_parts, expected_widths["target_ids"]),
            ("position_ids", self.position_parts, expected_widths["position_ids"]),
            ("loss_mask", self.loss_parts, expected_widths["loss_mask"]),
        ):
            if not parts:
                raise ValueError(f"NCP pack declares no {label} parts")
            for part in parts:
                if part.shape[1] != width:
                    raise ValueError(
                        f"NCP {label} row width {part.shape[1]} does not match declared schema width {width} "
                        f"for sequence_length={self.sequence_length}"
                    )
        if not self.max_parts:
            raise ValueError("NCP pack declares no max_seqlen parts")

    def _validate_metadata(self) -> None:
        """Validate cu_seqlens and max_seqlen consistency without reading token rows."""
        for begin in range(0, self._len, 4096):
            end = min(begin + 4096, self._len)
            offsets = self.cu_offsets[begin : end + 1].astype(np.int64)
            values = self.cu_values.range(int(offsets[0]), int(offsets[-1])).astype(np.int64)
            local_offsets = offsets - offsets[0]
            for row_index in range(end - begin):
                start, stop = int(local_offsets[row_index]), int(local_offsets[row_index + 1])
                boundaries = values[start:stop]
                if boundaries[0] != 0 or boundaries[-1] != self.sequence_length:
                    raise ValueError(
                        f"NCP cu_seqlens for row {begin + row_index} must start at 0 and cover "
                        f"exactly {self.sequence_length} tokens"
                    )
                lengths = np.diff(boundaries)
                if len(lengths) < 1 or np.any(lengths <= 0):
                    raise ValueError(
                        f"NCP cu_seqlens for row {begin + row_index} must be strictly increasing"
                    )
                part_index = int(np.searchsorted(self.row_starts, begin + row_index, side="right") - 1)
                local_index = begin + row_index - self.row_starts[part_index]
                recorded = int(self.max_parts[part_index].range(local_index, local_index + 1)[0])
                if recorded != int(lengths.max()):
                    raise ValueError(
                        f"NCP max_seqlen for row {begin + row_index} is {recorded}, "
                        f"expected {int(lengths.max())}"
                    )

    def _load_parts(self, names: list[str]) -> list[_NpyRows]:
        return [_NpyRows(self.pack_dir / name) for name in names]

    def _load_vectors(self, names: list[str]) -> list[_NpyVector]:
        return [_NpyVector(self.pack_dir / name) for name in names]

    def __len__(self) -> int:
        return self._len

    @property
    def num_tokens(self) -> np.ndarray:
        return np.full(self._len, self.sequence_length, dtype=np.int64)

    @property
    def proxy_attn_flops(self) -> np.ndarray:
        return np.full(self._len, self.sequence_length, dtype=np.float64)

    @property
    def attention_costs(self) -> np.ndarray:
        """Lazy sum of squared document lengths, including attended padding.

        Only read the small cu_seqlens metadata, in bounded row blocks. Token, label and loss-mask arrays are never
        read to construct sampling costs. The separate property leaves the existing proxy/token accounting intact.
        """
        if self._attention_costs is None:
            costs = np.empty(self._len, dtype=np.float64)
            for begin in range(0, self._len, 4096):
                end = min(begin + 4096, self._len)
                offsets = self.cu_offsets[begin : end + 1].astype(np.int64)
                if np.any(np.diff(offsets) < 2):
                    raise ValueError("Each NCP row must have at least two cu_seqlens boundaries")
                values = self.cu_values.range(int(offsets[0]), int(offsets[-1])).astype(np.float64)
                offsets = offsets - offsets[0]
                if np.any(values[offsets[:-1]] != 0) or np.any(values[offsets[1:] - 1] != self.sequence_length):
                    raise ValueError("NCP cu_seqlens must cover exactly the packed sequence length")
                lengths = np.diff(values)
                # Remove the artificial last-boundary -> next-row-zero edges.
                lengths[offsets[1:-1] - 1] = 0
                if not np.all(np.isfinite(lengths)) or np.any(lengths < 0):
                    raise ValueError("NCP cu_seqlens must be finite and nondecreasing within each row")
                costs[begin:end] = np.add.reduceat(lengths * lengths, offsets[:-1])
            self._attention_costs = costs
        return self._attention_costs

    def __getitem__(self, index: int) -> NCPPackedDataItem:
        if index < 0:
            index += self._len
        if index < 0 or index >= self._len:
            raise IndexError(index)
        part_index = int(np.searchsorted(self.row_starts, index, side="right") - 1)
        local_index = index - self.row_starts[part_index]
        tokens = self.token_parts[part_index].row(local_index)
        targets = self.target_parts[part_index].row(local_index)
        positions = self.position_parts[part_index].row(local_index)
        mask = self.loss_parts[part_index].row(local_index)
        if not np.array_equal(tokens, targets):
            raise ValueError(f"token_ids != target_ids at packed row {index}")
        if positions.size != tokens.size or mask.size != self.sequence_length:
            raise ValueError(f"NCP packed row {index} width does not match the declared schema")

        cu_begin = int(self.cu_offsets[index])
        cu_end = int(self.cu_offsets[index + 1])
        cu_seqlens = self.cu_values.range(cu_begin, cu_end).astype(np.int64)
        if cu_seqlens[0] != 0 or cu_seqlens[-1] != self.sequence_length:
            raise ValueError(f"NCP cu_seqlens for row {index} must cover exactly {self.sequence_length} tokens")
        doc_lengths = np.diff(cu_seqlens)
        if np.any(doc_lengths <= 0):
            raise ValueError(f"NCP cu_seqlens for row {index} must be strictly increasing")
        expected_positions = np.concatenate([np.arange(int(length)) for length in doc_lengths] + [np.zeros(1, dtype=np.int64)])
        if not np.array_equal(positions.astype(np.int64, copy=False), expected_positions):
            raise ValueError(
                f"NCP position_ids for row {index} must reset to 0 per document and end with 0"
            )
        max_seqlen = int(self.max_parts[part_index].range(local_index, local_index + 1)[0])
        if max_seqlen != int(doc_lengths.max()):
            raise ValueError(
                f"NCP max_seqlen for row {index} is {max_seqlen}, expected {int(doc_lengths.max())}"
            )

        labels = np.asarray(tokens, dtype=np.int64).copy()
        labels[0] = IGNORE_INDEX
        labels[1:][mask == 0] = IGNORE_INDEX
        return {
            "input_ids": tokens.astype(np.int64, copy=False).tolist(),
            "labels": labels.tolist(),
            "num_tokens": int(tokens.size),
            "proxy_attn_flops": float(self.sequence_length),
            "position_ids": positions.astype(np.int64, copy=False).tolist(),
            "cu_seqlens": cu_seqlens.tolist(),
            "max_seqlen": max_seqlen,
        }


def ncp_packed_collator(
    instances: list[NCPPackedDataItem],
    pack_max_length: int,
    padding_token_idx: int | None = None,
    **_kwargs,
) -> list[NCPPackedCollateItem]:
    """Collate exact-length NCP rows without changing document boundaries."""
    del padding_token_idx
    if not instances:
        raise ValueError("NCP packed collator received an empty batch")
    outputs: list[NCPPackedCollateItem] = []
    for item in instances:
        if pack_max_length != item["num_tokens"] - 1:
            raise ValueError(
                f"pack_max_length={pack_max_length} does not match NCP physical sequence {item['num_tokens'] - 1}"
            )
        input_ids = torch.tensor(item["input_ids"][:-1], dtype=torch.long).unsqueeze(0)
        shifted_labels = torch.tensor(item["labels"][1:], dtype=torch.long).unsqueeze(0)
        cu_seqlens = torch.tensor(item["cu_seqlens"], dtype=torch.int32)
        position_ids = torch.tensor(item["position_ids"][:-1], dtype=torch.long).unsqueeze(0)
        seq_ctx = SequenceContext(
            input_ids=cast(torch.LongTensor, input_ids),
            cu_seq_lens_q=cast(torch.IntTensor, cu_seqlens),
            cu_seq_lens_k=cast(torch.IntTensor, cu_seqlens),
            max_length_q=int(item["max_seqlen"]),
            max_length_k=int(item["max_seqlen"]),
            num_padding=0,
            position_ids=cast(torch.LongTensor, position_ids),
        )
        outputs.append({"seq_ctx": seq_ctx, "shifted_labels": shifted_labels})
    return outputs
