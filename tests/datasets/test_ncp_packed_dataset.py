"""CPU tests for NCP packed data schema, packer and exact-length SFT collator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from xtuner.v1.datasets.collator import exact_length_sft_llm_collator
from xtuner.v1.datasets.ncp_pack import pack_documents, pack_jsonl, write_packed_dataset
from xtuner.v1.datasets.ncp_packed import NCPPackedDataset, ncp_packed_collator


def _build_packed(directory: Path, sequence_length: int = 8) -> Path:
    documents = [
        ([10, 11, 12, 13], [1, 1, 1, 1]),
        ([20, 21, 22, 23], [1, 0, 1, 1]),
    ]
    arrays = pack_documents(documents, sequence_length=sequence_length, pad_token_id=99)
    write_packed_dataset(arrays, directory)
    return directory


def test_packer_and_dataset_preserve_document_boundaries(tmp_path: Path) -> None:
    directory = _build_packed(tmp_path / "packed")
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["format"] == "conceptlm_offline_packed_numeric_npy"
    assert manifest["sequence_length"] == 8
    assert manifest["rows"] == 1

    dataset = NCPPackedDataset(directory, sequence_length=8)
    item = dataset[0]
    assert item["input_ids"] == [10, 11, 12, 13, 20, 21, 22, 23, 99]
    assert item["cu_seqlens"] == [0, 4, 8]
    assert item["max_seqlen"] == 4
    assert item["position_ids"] == [0, 1, 2, 3, 0, 1, 2, 3, 0]
    # labels[0] is ignored; cross-document target (index 3 -> token 20) is masked;
    # the source loss_mask shifts onto targets within the second document.
    labels = item["labels"]
    assert labels[0] == -100
    assert labels[3] == 13
    assert labels[4] == -100  # cross-document target 20 is masked
    assert labels[5] == -100  # target 21 has loss_mask[1] == 0
    assert labels[6] == 22
    assert labels[7] == 23
    assert labels[8] == -100  # placeholder target masked

    batch = ncp_packed_collator([item], pack_max_length=8)
    assert batch[0]["seq_ctx"].input_ids.shape == (1, 8)
    assert batch[0]["seq_ctx"].cu_seq_lens_q.tolist() == [0, 4, 8]
    assert batch[0]["shifted_labels"].shape == (1, 8)


def test_packer_jsonl_cli_round_trip(tmp_path: Path) -> None:
    jsonl = tmp_path / "docs.jsonl"
    jsonl.write_text(
        "\n".join(
            [
                json.dumps({"tokens": [1, 2, 3, 4], "loss_mask": [1, 1, 1, 1]}),
                json.dumps({"input_ids": [5, 6, 7, 8]}),
                json.dumps({"token_ids": list(range(9, 13))}),
                json.dumps({"tokens": list(range(13, 17))}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = pack_jsonl(jsonl, tmp_path / "packed", sequence_length=8, max_rows=2)
    assert manifest["rows"] == 2
    dataset = NCPPackedDataset(tmp_path / "packed", sequence_length=8)
    assert len(dataset) == 2
    assert dataset[0]["cu_seqlens"] == [0, 4, 8]
    assert dataset[1]["cu_seqlens"] == [0, 4, 8]


@pytest.mark.parametrize("mutation", ["position", "max_seqlen", "mask_width"])
def test_schema_validation_rejects_inconsistent_arrays(tmp_path: Path, mutation: str) -> None:
    directory = _build_packed(tmp_path / f"bad-{mutation}")
    if mutation == "position":
        positions = np.load(directory / "position_ids.npy")
        positions[0, 1] = 7
        np.save(directory / "position_ids.npy", positions)
    elif mutation == "max_seqlen":
        max_seqlen = np.load(directory / "max_seqlen.npy")
        max_seqlen[0] = 3
        np.save(directory / "max_seqlen.npy", max_seqlen)
    else:
        manifest = json.loads((directory / "manifest.json").read_text())
        mask = np.zeros((1, 7), dtype=np.uint8)
        np.save(directory / "loss_mask.npy", mask)
        (directory / "manifest.json").write_text(json.dumps(manifest))

    if mutation == "mask_width":
        with pytest.raises(ValueError, match="width"):
            NCPPackedDataset(directory, sequence_length=8)
    elif mutation == "position":
        with pytest.raises(ValueError, match="position_ids"):
            NCPPackedDataset(directory, sequence_length=8)[0]
    else:
        with pytest.raises(ValueError, match="max_seqlen"):
            NCPPackedDataset(directory, sequence_length=8)


def test_exact_length_collator_preserves_documents_and_masks_boundaries() -> None:
    instances = [
        [
            {"input_ids": [1, 2, 3], "labels": [1, 2, 3], "num_tokens": 3},
            {"input_ids": [4, 5, 6, 7, 8, 9], "labels": [4, 5, 6, 7, 8, 9], "num_tokens": 6},
        ]
    ]
    batch = exact_length_sft_llm_collator(instances, pack_max_length=8, padding_token_idx=0)
    seq_ctx = batch[0]["seq_ctx"]
    assert seq_ctx.input_ids.tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]
    assert seq_ctx.cu_seq_lens_q.tolist() == [0, 3, 8]
    assert seq_ctx.position_ids.tolist() == [[0, 1, 2, 0, 1, 2, 3, 4]]
    assert seq_ctx.num_padding == 0
    labels = batch[0]["shifted_labels"].tolist()[0]
    assert labels == [2, 3, -100, 5, 6, 7, 8, 9]


def test_exact_length_collator_rejects_wrong_source_length() -> None:
    with pytest.raises(ValueError, match="pack_max_length"):
        exact_length_sft_llm_collator(
            [[{"input_ids": [1, 2, 3], "labels": [1, 2, 3], "num_tokens": 3}]],
            pack_max_length=8,
            padding_token_idx=0,
        )
