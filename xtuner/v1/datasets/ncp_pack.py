"""Pack pre-tokenized documents into the NCP packed numeric NPY format.

Input is JSONL where every line is a document object with one of
``tokens`` / ``input_ids`` / ``token_ids`` (a list of integer token IDs) and an
optional per-token ``loss_mask`` (1 = supervise, 0 = ignore).

Output follows ``conceptlm_offline_packed_numeric_npy``:

* ``sequence_length`` is the model sequence length ``L``.
* Every row stores ``L + 1`` source tokens, ``L + 1`` position IDs and an
  ``L``-wide loss mask. Causal shifting consumes the first token, so the model
  sees ``L`` inputs and ``L`` shifted targets.
* ``cu_seqlens_values.npy`` stores document boundaries that start at 0 and end
  at ``L`` for every row; ``cu_seqlens_offsets.npy`` indexes those boundaries.
* Position IDs reset to zero at every document boundary; the final unused
  position entry is zero.
* Cross-document next-token predictions are masked out in ``loss_mask``.

Usage:
    python -m xtuner.v1.datasets.ncp_pack --input docs.jsonl --output packed/ --sequence-length 65536
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np


PACK_FORMAT = "conceptlm_offline_packed_numeric_npy"


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if not isinstance(item, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            yield item


def _parse_document(item: dict[str, Any], path: str, line_number: int) -> tuple[list[int], list[int]]:
    tokens = None
    for key in ("tokens", "input_ids", "token_ids"):
        if key in item:
            tokens = item[key]
            break
    if tokens is None:
        raise ValueError(f"{path}:{line_number}: document needs tokens/input_ids/token_ids")
    tokens = [int(token) for token in tokens]
    if not tokens:
        raise ValueError(f"{path}:{line_number}: document is empty")
    raw_mask = item.get("loss_mask")
    if raw_mask is None:
        mask = [1] * len(tokens)
    else:
        mask = [1 if int(value) else 0 for value in raw_mask]
        if len(mask) != len(tokens):
            raise ValueError(f"{path}:{line_number}: loss_mask length must match tokens length")
    return tokens, mask


def _split_long_document(tokens: list[int], mask: list[int], row_length: int) -> list[tuple[list[int], list[int]]]:
    documents: list[tuple[list[int], list[int]]] = []
    for start in range(0, len(tokens), row_length):
        documents.append((tokens[start : start + row_length], mask[start : start + row_length]))
    return documents


def pack_documents(
    documents: Iterable[tuple[list[int], list[int]]],
    *,
    sequence_length: int,
    pad_token_id: int = 0,
    max_rows: int | None = None,
) -> dict[str, np.ndarray]:
    """Build NCP packed arrays from ``(tokens, loss_mask)`` documents."""
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    rows_tokens: list[np.ndarray] = []
    rows_positions: list[np.ndarray] = []
    rows_masks: list[np.ndarray] = []
    rows_max_seqlen: list[int] = []
    cu_offsets: list[int] = [0]
    cu_values: list[int] = []

    pending: list[tuple[list[int], list[int]]] = []
    pending_tokens = 0

    def flush() -> None:
        nonlocal pending, pending_tokens
        if not pending:
            return
        tokens_row = np.empty(sequence_length + 1, dtype=np.int32)
        positions_row = np.zeros(sequence_length + 1, dtype=np.int32)
        mask_row = np.zeros(sequence_length, dtype=np.uint8)
        cursor = 0
        boundaries = [0]
        for doc_tokens, doc_mask in pending:
            length = len(doc_tokens)
            tokens_row[cursor : cursor + length] = doc_tokens
            positions_row[cursor : cursor + length] = np.arange(length, dtype=np.int32)
            for offset in range(length - 1):
                mask_row[cursor + offset] = doc_mask[offset + 1]
            # The last token of a non-final document must not predict the next
            # document's first token; the mask stays zero for that position.
            # For the final document in the row, cursor + length == sequence_length
            # may still leave an unmasked final target for the extra stored token.
            if cursor + length < sequence_length:
                mask_row[cursor + length - 1] = 0
            cursor += length
            boundaries.append(cursor)
        if cursor != sequence_length:
            raise ValueError(f"internal packing error: row has {cursor} tokens, expected {sequence_length}")
        # The stored extra target token does not participate in attention. Keep
        # the final target masked unless it was explicitly supervised by the
        # document mask (it is not, because the last document ends at cursor).
        mask_row[sequence_length - 1] = 0
        tokens_row[sequence_length] = pad_token_id
        rows_tokens.append(tokens_row)
        rows_positions.append(positions_row)
        rows_masks.append(mask_row)
        rows_max_seqlen.append(max(len(doc_tokens) for doc_tokens, _ in pending))
        cu_values.extend(boundaries)
        cu_offsets.append(len(cu_values))
        pending = []
        pending_tokens = 0

    for tokens, mask in documents:
        if len(tokens) > sequence_length:
            normalized = _split_long_document(tokens, mask, sequence_length)
        else:
            normalized = [(tokens, mask)]
        for doc_tokens, doc_mask in normalized:
            if pending and pending_tokens + len(doc_tokens) > sequence_length:
                # Drop the partial row rather than silently padding: exact
                # sequence length is required by the NCP attention contract.
                pending = []
                pending_tokens = 0
            pending.append((doc_tokens, doc_mask))
            pending_tokens += len(doc_tokens)
            if pending_tokens == sequence_length:
                flush()
                if max_rows is not None and len(rows_tokens) >= max_rows:
                    break
        if max_rows is not None and len(rows_tokens) >= max_rows:
            break
    # A trailing partial row is dropped; callers needing exact coverage should
    # pad or rebalance documents before packing.

    if not rows_tokens:
        raise ValueError(
            f"No complete {sequence_length}-token packed row could be formed from the input documents"
        )
    return {
        "token_ids.npy": np.stack(rows_tokens),
        "target_ids.npy": np.stack(rows_tokens),
        "position_ids.npy": np.stack(rows_positions),
        "loss_mask.npy": np.stack(rows_masks),
        "max_seqlen.npy": np.asarray(rows_max_seqlen, dtype=np.int32),
        "cu_seqlens_offsets.npy": np.asarray(cu_offsets, dtype=np.int64),
        "cu_seqlens_values.npy": np.asarray(cu_values, dtype=np.int32),
    }


def write_packed_dataset(arrays: dict[str, np.ndarray], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in arrays.items():
        np.save(output_dir / name, values)
    manifest = {
        "format": PACK_FORMAT,
        "sequence_length": int(arrays["loss_mask.npy"].shape[1]),
        "rows": int(arrays["token_ids.npy"].shape[0]),
        "arrays": {
            "token_ids.npy": ["token_ids.npy"],
            # The causal target stream equals the token stream; saving an alias
            # avoids duplicating the float32/int32 token payload on disk.
            "target_ids.npy": ["token_ids.npy"],
            "position_ids.npy": ["position_ids.npy"],
            "loss_mask.npy": ["loss_mask.npy"],
            "max_seqlen.npy": ["max_seqlen.npy"],
            "cu_seqlens_offsets.npy": ["cu_seqlens_offsets.npy"],
            "cu_seqlens_values.npy": ["cu_seqlens_values.npy"],
        },
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def pack_jsonl(
    input_path: str | Path,
    output_dir: str | Path,
    sequence_length: int,
    *,
    pad_token_id: int = 0,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Pack a JSONL document file and return the manifest."""
    path = Path(input_path)

    def _documents() -> Iterator[tuple[list[int], list[int]]]:
        for line_number, item in enumerate(_iter_jsonl(path), 1):
            yield _parse_document(item, str(path), line_number)

    arrays = pack_documents(
        _documents(),
        sequence_length=sequence_length,
        pad_token_id=pad_token_id,
        max_rows=max_rows,
    )
    write_packed_dataset(arrays, Path(output_dir))
    return json.loads((Path(output_dir) / "manifest.json").read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", required=True, type=Path, help="JSONL documents (pre-tokenized)")
    parser.add_argument("--output", required=True, type=Path, help="Output packed dataset directory")
    parser.add_argument("--sequence-length", required=True, type=int, help="Model sequence length L")
    parser.add_argument("--pad-token-id", type=int, default=0, help="Value stored in the unused extra token slot")
    parser.add_argument("--max-rows", type=int, default=None, help="Optional cap for quick smoke datasets")
    args = parser.parse_args()
    manifest = pack_jsonl(
        args.input,
        args.output,
        args.sequence_length,
        pad_token_id=args.pad_token_id,
        max_rows=args.max_rows,
    )
    print(json.dumps({"manifest": manifest}, indent=2))


if __name__ == "__main__":
    main()
