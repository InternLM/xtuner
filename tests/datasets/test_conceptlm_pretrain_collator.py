"""Fixed-length NCP inputs use a different causal-shift contract from SFT."""

from copy import deepcopy
from functools import partial

import pytest
import torch

from xtuner.v1.datasets import config as dataset_config
from xtuner.v1.datasets.collator import conceptlm_pretrain_collator, sft_llm_collator
from xtuner.v1.datasets.config import DataloaderConfig
from xtuner.v1.utils import IGNORE_INDEX


def _document(tokens, labels=None):
    return {"input_ids": list(tokens), "labels": list(tokens if labels is None else labels), "num_tokens": len(tokens)}


@pytest.mark.parametrize("pack_to_max_length", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_ncp_retains_all_source_inputs_and_ignores_terminal_target(pack_to_max_length, wrapped):
    source = _document([1, 2, 3, 4])
    instances = [[source] if wrapped else source]
    before = deepcopy(instances)
    batch = conceptlm_pretrain_collator(instances, 4, 999, pack_to_max_length=pack_to_max_length)
    assert instances == before
    assert len(batch) == 1
    ctx, labels = batch[0]["seq_ctx"], batch[0]["shifted_labels"]
    assert ctx.input_ids.tolist() == [[1, 2, 3, 4]]
    assert labels.tolist() == [[2, 3, 4, IGNORE_INDEX]]
    assert ctx.cu_seq_lens_q.tolist() == ctx.cu_seq_lens_k.tolist() == [0, 4]
    assert ctx.position_ids.tolist() == [[0, 1, 2, 3]]
    assert ctx.max_length_q.item() == ctx.max_length_k.item() == 4
    assert ctx.num_padding == 0
    assert ctx.input_ids.dtype == labels.dtype == torch.long
    assert ctx.cu_seq_lens_q.dtype == torch.int32
    assert ctx.input_ids.numel() == 4
    assert labels.ne(IGNORE_INDEX).sum().item() == 3


def test_independent_batch_documents_preserve_boundaries_and_existing_label_masks():
    sources = [
        _document([1, 2, 3, 4], [IGNORE_INDEX, 20, IGNORE_INDEX, 40]),
        _document([5, 6, 7, 8]),
    ]
    batch = conceptlm_pretrain_collator(sources, 4, 0)
    assert [item["seq_ctx"].cu_seq_lens_q.tolist() for item in batch] == [[0, 4], [0, 4]]
    assert batch[0]["shifted_labels"].tolist() == [[20, IGNORE_INDEX, 40, IGNORE_INDEX]]
    assert batch[1]["shifted_labels"].tolist() == [[6, 7, 8, IGNORE_INDEX]]
    assert sum(item["seq_ctx"].input_ids.numel() for item in batch) == 8
    assert sum(item["shifted_labels"].ne(IGNORE_INDEX).sum().item() for item in batch) == 5


def test_one_token_document_has_no_supervised_successor():
    batch = conceptlm_pretrain_collator([_document([7])], 1, 0)
    assert batch[0]["seq_ctx"].input_ids.tolist() == [[7]]
    assert batch[0]["shifted_labels"].tolist() == [[IGNORE_INDEX]]


@pytest.mark.parametrize("source_length", [3, 5])
def test_requires_exact_source_length(source_length):
    with pytest.raises(ValueError, match="exact-length source documents"):
        conceptlm_pretrain_collator([_document(range(source_length))], 4, 0)


@pytest.mark.parametrize("field,value", [("num_tokens", 3), ("labels", [1, 2, 3]), ("input_ids", [1, 2, 3])])
def test_rejects_inconsistent_data_item_lengths(field, value):
    source = _document([1, 2, 3, 4])
    source[field] = value
    with pytest.raises(ValueError, match="exact-length source documents"):
        conceptlm_pretrain_collator([source], 4, 0)


@pytest.mark.parametrize("documents", [[], [_document([1, 2]), _document([3, 4])]])
def test_rejects_empty_or_multiple_source_documents_in_one_sample(documents):
    with pytest.raises(ValueError, match="one source document per sample"):
        conceptlm_pretrain_collator([documents], 4, 0)


@pytest.mark.parametrize("length", [0, -1])
def test_requires_positive_pack_length(length):
    with pytest.raises(ValueError, match="positive pack_max_length"):
        conceptlm_pretrain_collator([], length, 0)


def test_dataloader_registration_uses_standard_collator_keywords():
    config = DataloaderConfig(collator="conceptlm_pretrain_collator", pack_level="none", pack_max_length=4)
    restored = DataloaderConfig.model_validate_json(config.model_dump_json())
    assert restored.build_collator() is conceptlm_pretrain_collator
    # Match the actual DataloaderConfig.build partial, including pack_to_max_length.
    collator = partial(
        restored.build_collator(),
        pack_max_length=restored.pack_max_length,
        padding_token_idx=0,
        pack_to_max_length=restored.pack_to_max_length,
    )
    assert collator([_document([1, 2, 3, 4])])[0]["seq_ctx"].input_ids.shape == (1, 4)


def test_sft_l_plus_one_contract_remains_distinct():
    source = _document([1, 2, 3, 4, 5])
    before = deepcopy(source)
    sft = sft_llm_collator([[source]], 5, 0, pack_to_max_length=False)[0]
    ncp = conceptlm_pretrain_collator([_document([1, 2, 3, 4])], 4, 0)[0]
    assert source == before
    assert sft["seq_ctx"].input_ids.tolist() == ncp["seq_ctx"].input_ids.tolist() == [[1, 2, 3, 4]]
    assert sft["shifted_labels"].tolist() == [[2, 3, 4, 5]]
    assert ncp["shifted_labels"].tolist() == [[2, 3, 4, IGNORE_INDEX]]
    assert sft["shifted_labels"].ne(IGNORE_INDEX).sum() == 4
    assert ncp["shifted_labels"].ne(IGNORE_INDEX).sum() == 3


@pytest.mark.parametrize("pack_to_max_length", [False, True])
def test_dataloader_build_preserves_ncp_shapes_and_sample_accounting(monkeypatch, pack_to_max_length):
    sources = [_document([1, 2, 3, 4]), _document([5, 6, 7, 8])]
    monkeypatch.setattr(dataset_config, "build_datasets", lambda *args, **kwargs: [sources])
    config = DataloaderConfig(
        dataset_config_list=[],
        collator="conceptlm_pretrain_collator",
        pack_level="none",
        pack_max_length=4,
        pack_to_max_length=pack_to_max_length,
        num_workers=0,
    )
    dataloader = config.build(
        tokenizer=None, dp_mesh=None, global_batch_size=2, micro_batch_size=2, seed=13, shuffle=False
    )
    batch = next(iter(dataloader))
    assert len(batch) == 2
    assert [item["seq_ctx"].input_ids.tolist() for item in batch] == [[[1, 2, 3, 4]], [[5, 6, 7, 8]]]
    assert sum(item["seq_ctx"].input_ids.numel() for item in batch) == 8
    assert sum(item["shifted_labels"].ne(IGNORE_INDEX).sum().item() for item in batch) == 6
    assert dataloader.get_state_dict()["total_consumed_samples"] == 2
