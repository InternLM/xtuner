# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 numerics against the reference training implementation (NVIDIA NeMo AutoModel).

The tests run on CPU in FP32 on scaled-down configurations and skip when the reference is not
importable (see ``xtuner/_testing/deepseek_v41_automodel.py``). Weights travel between the two
implementations under the released checkpoint names, so the XTuner key mapping is exercised too.

The acceptance limits below were declared before any whole-model comparison was run.
"""

import json
import os
import re
from contextlib import nullcontext
from pathlib import Path
from typing import cast
from unittest.mock import patch

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
from torch.nn import functional as F

from transformers import PreTrainedTokenizerFast
from xtuner._testing.deepseek_v41_automodel import automodel_deepseek_v41_available, load_automodel_deepseek_v41
from xtuner._testing.deepseek_v41_torch_moe import torch_moe_path
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model import DeepseekV41Config
from xtuner.v1.module.attention.csa2.compressor import CSA2Compressor
from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.module.attention.csa2.rope import apply_tail_rope, rope_angles
from xtuner.v1.module.decoder_layer.deepseek_v41.engram import (
    DeepseekV41Engram,
    EngramConfig,
    EngramNgramHash,
    compressed_token_map,
    load_token_map,
)
from xtuner.v1.module.decoder_layer.deepseek_v41.hc import hc_coefficients, hc_collapse
from xtuner.v1.module.decoder_layer.mhc import hc_post
from xtuner.v1.ops.kv_cache_quant import quantize_cache
from xtuner.v1.ops.weight_dequant import dequantize_released_weight
from xtuner.v1.utils.loader import HFCheckpointLoader


# Acceptance limits of the whole-model comparison, declared before any comparison was run, with one
# revision: a gradient tensor passes when its difference is at most GRADIENT_MAX_RELATIVE_L2 of the
# larger of its norm and GRADIENT_NORM_FLOOR. The first version had the relative limit alone. The
# mHC coefficient tensors cancel to gradients of norm 2e-7 to 2.4e-6, where a difference of 3e-10 reads
# as 2e-4; their absolute differences lie inside those of the other mHC tensors, and a seed sweep
# gives tensors over the limit without Engram as well. The floor changes nothing for a tensor of norm
# 1e-5 or more.
LOGITS_MAX_RELATIVE_L2 = 1e-4
LOGITS_MIN_COSINE = 1.0 - 1e-6
GRADIENT_MAX_RELATIVE_L2 = 1e-4
GRADIENT_NORM_FLOOR = 1e-5

pytestmark = pytest.mark.skipif(
    not automodel_deepseek_v41_available(), reason="the AutoModel DeepSeek-V4.1 reference is not importable"
)

SCHEDULE = dict(
    compress_ratios=[0, 0, 2, 2, 1, 1],
    kv_source_layer_ids=[2, 4],
    index_source_layer_ids=[2, 4, 5],
    candidate_source_layer_id=4,
    candidate_topk_blocks=2,
    candidate_block_size=2,
)

TINY_TEXT = dict(
    vocab_size=64,
    hidden_size=16,
    moe_intermediate_size=16,
    num_hidden_layers=6,
    num_attention_heads=2,
    head_dim=8,
    qk_rope_head_dim=4,
    q_lora_rank=8,
    o_lora_rank=8,
    o_groups=1,
    n_routed_experts=4,
    num_experts_per_tok=2,
    index_n_heads=2,
    index_head_dim=8,
    index_topk=2,
    engram_layer_ids=[],
    engram_num_embeddings=[],
    num_nextn_predict_layers=0,
    dspark_block_size=0,
    dspark_noise_token_id=0,
    dtype="float32",
    **SCHEDULE,
)

TINY_ATTENTION = dict(
    num_attention_heads=2,
    head_dim=8,
    qk_rope_head_dim=4,
    q_lora_rank=8,
    o_lora_rank=8,
    o_groups=1,
    sliding_window=128,
    rms_norm_eps=1e-20,
    rope_theta=10000.0,
    rope_scaling=DEFAULT_ROPE_SCALING,
    compress_rope_theta=160000.0,
    index_n_heads=2,
    index_head_dim=8,
    index_topk=2,
    **SCHEDULE,
)

TINY_TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


@pytest.fixture(scope="module")
def reference():
    return load_automodel_deepseek_v41()


@pytest.fixture(scope="module")
def backend(reference):
    from nemo_automodel.components.models.common import BackendConfig

    return BackendConfig(attn="eager", linear="torch", rms_norm="torch_fp32", experts="torch_mm", dispatcher="torch")


def text_config(reference, **overrides):
    return reference.config.DeepseekV41TextConfig(**{**TINY_TEXT, **overrides})


def tiny_tokenizer():
    return PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(TINY_TOKENS, unk_token="[UNK]")), unk_token="[UNK]"
    )


def packed_ctx(lengths, seed=0, vocab_size=64, padding=0, device="cpu"):
    """One packed row of the given document lengths, optionally right-padded.

    The cumulative lengths cover every token of the row: the padding extends the last document,
    as XTuner's collators do, and ``num_padding`` is what marks those tokens invalid.
    """
    generator = torch.Generator().manual_seed(seed)
    pieces = [torch.randint(0, vocab_size, (1, length), generator=generator) for length in lengths]
    ids = F.pad(torch.cat(pieces, dim=1), (0, padding), value=2)
    segments = [*lengths[:-1], lengths[-1] + padding] if padding else list(lengths)
    cu_seq_lens = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
    ctx = SequenceContext(
        input_ids=ids,
        cu_seq_lens_q=cu_seq_lens,
        cu_seq_lens_k=cu_seq_lens,
        max_length_q=max(segments),
        max_length_k=max(segments),
        num_padding=padding,
        device="cpu",
        cu_seq_lens_q_cpu=cu_seq_lens,
    )
    return ctx.to(device)


def relative_l2(actual, expected):
    actual, expected = actual.detach().float().flatten(), expected.detach().float().flatten()
    return float((actual - expected).norm() / expected.norm().clamp_min(1e-12))


def build_xtuner(config, device="cpu"):
    with patch("torch.cuda.Stream"):
        model = config.build()
    model.to(device)
    model.init_weights()
    return model


# --------------------------------------------------------------------------- building blocks


@pytest.mark.parametrize("fmt,block_size", [("fp8", 32), ("mxfp4", 32), ("nvfp4", 16)])
def test_cache_quantization_matches_reference(reference, fmt, block_size):
    torch.manual_seed(0)
    values = torch.randn(3, 70) * torch.logspace(-4, 3, 70)
    mine = quantize_cache(values, format=fmt, block_size=block_size)
    theirs = reference.quantization.quantize_cache(values, format=fmt, block_size=block_size)
    assert torch.equal(mine, theirs)


@pytest.mark.parametrize("compressed", [False, True])
def test_rope_matches_reference(reference, compressed):
    config = text_config(reference)
    rotary = reference.attention._RotaryEmbedding(config, compressed=compressed)
    positions = torch.tensor([[0, 1, 7, 33]])
    # A compressed layer rotates with the compression base and the YaRN adjustment; a window-only
    # layer with the plain base and no scaling. Queries and main KV share the layer's rotation.
    angles = rope_angles(
        positions,
        dim=config.qk_rope_head_dim,
        theta=config.compress_rope_theta if compressed else config.rope_theta,
        scaling=config.rope_scaling if compressed else None,
    )
    assert torch.equal(angles, rotary(positions))
    values = torch.randn(1, 4, 2, 8)
    assert torch.equal(apply_tail_rope(values, angles), reference.attention._apply_rope(values, angles))
    assert torch.equal(
        apply_tail_rope(values, angles, inverse=True),
        reference.attention._apply_rope(values, angles, inverse=True),
    )


def test_hyper_connection_matches_reference(reference):
    config = text_config(reference)
    torch.manual_seed(0)
    theirs = reference.layers.DeepseekV41HyperConnection(config, sinkhorn_backend="torch")
    streams = torch.randn(1, 5, config.hc_mult, config.hidden_size)
    mix = theirs(streams)
    mine = hc_coefficients(
        streams,
        theirs.fn,
        theirs.base,
        theirs.scale,
        hc_mult=config.hc_mult,
        norm_eps=config.rms_norm_eps,
        iters=config.hc_sinkhorn_iters,
        eps=config.hc_eps,
    )
    assert torch.equal(mine.pre, mix.pre)
    assert torch.equal(mine.post, mix.post)
    assert torch.equal(mine.comb, mix.comb)
    output = torch.randn(1, 5, config.hidden_size)
    assert torch.equal(hc_collapse(streams, mix.pre), theirs.collapse(streams, mix.pre))
    torch.testing.assert_close(
        hc_post(output, streams, mix.post, mix.comb), theirs.expand(output, streams, mix), rtol=1e-6, atol=1e-6
    )


@pytest.mark.parametrize("ratio", [1, 2])
def test_compressor_matches_reference(reference, ratio):
    config = text_config(reference)
    torch.manual_seed(ratio)
    theirs = reference.attention._Compressor(config, ratio=ratio, dtype=torch.float32)
    mine = CSA2Compressor(config.hidden_size, config.head_dim, ratio=ratio, eps=config.rms_norm_eps)
    source, target = dict(theirs.named_parameters()), dict(mine.named_parameters())
    with torch.no_grad():
        for name in source:
            target[name].copy_(source[name])
    x = torch.randn(2, 12, config.hidden_size)
    torch.testing.assert_close(mine(x), theirs(x), rtol=1e-6, atol=1e-6)


def _engram_text_config(reference):
    return text_config(
        reference,
        hidden_size=8,
        hc_mult=2,
        initializer_range=0.1,
        engram_layer_ids=[1],
        engram_num_embeddings=[113],
        engram_max_ngram_size=4,
        engram_vocab_size=11,
        engram_n_heads=2,
        engram_head_dim=4,
        engram_pad_token_id=2,
        engram_compressed_vocab_size=6,
    )


def _engram_config(reference_config, token_map):
    return EngramConfig(
        layer_ids=list(reference_config.engram_layer_ids),
        num_embeddings=list(reference_config.engram_num_embeddings),
        max_ngram_size=reference_config.engram_max_ngram_size,
        vocab_size=reference_config.engram_vocab_size,
        n_heads=reference_config.engram_n_heads,
        head_dim=reference_config.engram_head_dim,
        pad_token_id=reference_config.engram_pad_token_id,
        compressed_vocab_size=reference_config.engram_compressed_vocab_size,
        initializer_range=reference_config.initializer_range,
        token_map=list(token_map),
    )


def test_engram_hash_and_module_match_reference(reference, backend):
    config = _engram_text_config(reference)
    tokenizer = tiny_tokenizer()
    token_map = compressed_token_map(tokenizer)[0]
    theirs_hash = reference.engram.DeepseekV41NgramHash(config, tokenizer)
    mine_hash = EngramNgramHash(_engram_config(config, token_map), token_map)
    assert mine_hash.primes.tolist() == theirs_hash.primes.tolist()
    assert mine_hash.multipliers.tolist() == theirs_hash.multipliers.tolist()
    assert mine_hash.offsets.tolist() == theirs_hash.offsets.tolist()
    torch.manual_seed(0)
    input_ids = torch.randint(0, 9, (2, 12))
    token_mask = torch.rand(2, 12) > 0.2
    sequence_ids = torch.tensor([[1] * 6 + [2] * 6, [3] * 12])
    assert torch.equal(
        mine_hash(input_ids, token_mask=token_mask, sequence_ids=sequence_ids),
        theirs_hash(input_ids, token_mask=token_mask, sequence_ids=sequence_ids),
    )
    theirs = reference.engram.DeepseekV41Engram(config, 1, backend, process_group=None)
    theirs.init_weights()
    mine = DeepseekV41Engram(
        config.hidden_size,
        config.hc_mult,
        layer_idx=1,
        config=_engram_config(config, token_map),
        rms_norm_eps=config.rms_norm_eps,
    )
    with torch.no_grad():
        mine.embed.weight.copy_(theirs.embed.weight)
        mine.wkv.weight.copy_(theirs.wkv.weight)
        mine.q_weight.copy_(theirs.q_weight)
        mine.k_weight.copy_(theirs.k_weight)
    hash_ids = mine_hash(input_ids, token_mask=token_mask, sequence_ids=sequence_ids)[:, :, 0]
    hidden_states = torch.randn(2, 12, config.hc_mult, config.hidden_size)
    torch.testing.assert_close(
        mine(hidden_states, hash_ids, token_mask=token_mask),
        theirs(hidden_states, hash_ids, token_mask=token_mask),
        rtol=1e-6,
        atol=1e-6,
    )


# --------------------------------------------------------------------------- attention modules

ATTENTION_PARAMS = (
    "wq_a.weight",
    "q_norm.weight",
    "wq_b.weight",
    "wkv.weight",
    "kv_norm.weight",
    "wo_a.weight",
    "wo_b.weight",
)
SUBMODULE_PARAMS = {
    "compressor": ("wkv.weight", "wgate.weight", "norm.weight"),
    "indexer": ("wq_b.weight", "weights_proj.weight", "wk.weight", "k_norm.weight"),
}


def copy_attention(theirs, mine):
    """Copy every reference weight into the XTuner attention, under the released names."""
    source, target = dict(theirs.named_parameters()), dict(mine.named_parameters())
    with torch.no_grad():
        for name in ATTENTION_PARAMS:
            target[name].copy_(source[name])
        target["attn_sink"].copy_(source["sinks_param.weight"])
        for module_name, names in SUBMODULE_PARAMS.items():
            for leaf in names:
                key = f"{module_name}.{leaf}"
                assert (key in source) == (key in target), key
                if key in source:
                    target[key].copy_(source[key])


@pytest.mark.parametrize("layout", ["single", "padded", "packed"])
def test_attention_stack_matches_reference(reference, backend, layout):
    """Run all six layers of the tiny schedule on both sides and compare every layer."""
    config = text_config(reference)
    xtuner_config = CSA2Config(**TINY_ATTENTION)
    if layout == "single":
        ctx = packed_ctx([12], seed=1)
    elif layout == "padded":
        ctx = packed_ctx([12], seed=1, padding=3)
    else:
        ctx = packed_ctx([6, 6], seed=1)
    torch.manual_seed(0)
    x = torch.randn(1, ctx.input_ids.shape[1], config.hidden_size)
    position_ids = ctx.position_ids
    attention_mask = ctx.mask.long()
    packed_seq_ids = None
    if layout != "single":
        # Packed mode of the reference with XTuner's document IDs, zero for padding (see reference_logits).
        boundaries = ctx.cu_seq_lens_q[1:-1].long()
        positions = torch.arange(ctx.input_ids.shape[1])
        packed_seq_ids = (torch.searchsorted(boundaries, positions, right=True) + 1).unsqueeze(0)
        packed_seq_ids = torch.where(ctx.mask, packed_seq_ids, torch.zeros_like(packed_seq_ids))
    theirs_state = reference.attention.DeepseekV41AttentionState()
    mine_state = None
    for layer_idx in range(6):
        theirs = reference.attention.DeepseekV41Attention(config, layer_idx, backend)
        mine = xtuner_config.build(hidden_size=config.hidden_size, layer_idx=layer_idx)
        copy_attention(theirs, mine)
        out = theirs(
            x,
            position_ids=position_ids,
            state=theirs_state,
            attention_mask=attention_mask,
            packed_seq_ids=packed_seq_ids,
        )
        theirs_state = out.state
        mine_out = mine(x, None, ctx, csa2_state=mine_state)
        mine_state = mine_out["csa2_state"]
        torch.testing.assert_close(mine_out["projected_output"], out.hidden_states, rtol=1e-5, atol=2e-6)
        if theirs_state.compressed_kv is not None:
            assert torch.equal(mine_state.compressed_kv, theirs_state.compressed_kv)
            assert torch.equal(mine_state.index_keys, theirs_state.index_keys)
            assert torch.equal(mine_state.topk_indices, theirs_state.topk_indices), (
                f"layer {layer_idx} selection differs"
            )
            assert torch.equal(mine_state.compressed_valid, theirs_state.compressed_valid)


# --------------------------------------------------------------------------- whole model


def released_state(reference_model):
    return dict(reference_model.state_dict_adapter.to_hf(reference_model.state_dict()))


def load_released(model, released):
    """Copy released-name tensors into an XTuner model through its own key mapping."""
    for name, tensor in model.state_dict().items():
        if name.startswith("engram_hash."):
            continue
        pieces = [released[key] for key in model.to_hf_key_list(name)]
        value = pieces[0] if len(pieces) == 1 else torch.cat([piece.reshape(piece.shape[0], -1) for piece in pieces])
        assert value.shape == tensor.shape, (name, value.shape, tensor.shape)
        tensor.copy_(value)


def released_gradients(model):
    """Released-name gradients of an XTuner model."""
    released = {}
    n_experts = model.config.n_routed_experts
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        keys = model.to_hf_key_list(name)
        if len(keys) == 1:
            released[keys[0]] = parameter.grad
        elif "fused_w1w3" in name:
            view = parameter.grad.view(n_experts, -1, parameter.grad.shape[-1])
            half = view.shape[1] // 2
            for expert in range(n_experts):
                released[keys[2 * expert]] = view[expert, :half]
                released[keys[2 * expert + 1]] = view[expert, half:]
        else:
            view = parameter.grad.view(n_experts, model.config.hidden_size, parameter.grad.shape[-1])
            for expert in range(n_experts):
                released[keys[expert]] = view[expert]
    return released


# Whole-model comparison. XTuner's MoE token routing and grouped GEMM have no CPU implementation
# and no FP32 support, so the XTuner model runs its decoder layers under
# `torch_moe_path()`: a pure-torch expert loop replaces only the dispatch and grouped GEMM, using
# XTuner's own fused expert weights and activation. Both implementations run on the CPU in FP32
# against the limits declared at the top of this file. The production kernels themselves are a
# BF16 GPU matter and are not covered here.


def build_reference_model(reference, backend, text, tokenizer=None):
    config = reference.config.DeepseekV41Config(
        vision_config=reference.config.DeepseekV41VisionConfig(num_hidden_layers=0), text_config=text
    )
    model = reference.model.DeepseekV41ForCausalLM(config, backend=backend, tokenizer=tokenizer)
    model.to_empty(device="cpu")
    model.initialize_weights(torch.device("cpu"), dtype=torch.float32)
    return model


def tiny_xtuner_config(**overrides):
    values = dict(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=2,
        eos_token_id=1,
        num_hidden_layers=6,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-20,
        attention=CSA2Config(**TINY_ATTENTION),
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        engram=None,
    )
    values.update(overrides)
    return DeepseekV41Config(**values)


def xtuner_logits(model, ctx):
    with torch_moe_path():
        return model(ctx, None).logits


def reference_logits(reference_model, ctx):
    """Reference logits of one XTuner row, with document-local positions and right padding.

    A row that holds several documents or padding goes through the reference's packed mode with
    XTuner's document IDs (zero for padding). That is the mode an XTuner row corresponds to: padding is
    an invalid tail of the last document, and an invalid compression group is never a candidate key.
    The reference's unpacked right-padded mode keeps the padded width as key columns instead.
    """
    ids = ctx.input_ids
    if ctx.cu_seq_lens_q.numel() == 2 and not ctx.num_padding:
        return reference_model(ids, position_ids=ctx.position_ids, attention_mask=ctx.mask.long()).logits
    boundaries = ctx.cu_seq_lens_q[1:-1].long()
    positions = torch.arange(ids.shape[1])
    packed_seq_ids = (torch.searchsorted(boundaries, positions, right=True) + 1).unsqueeze(0)
    packed_seq_ids = torch.where(ctx.mask, packed_seq_ids, torch.zeros_like(packed_seq_ids))
    backbone = reference_model.model(
        ids, position_ids=ctx.position_ids, attention_mask=ctx.mask.long(), packed_seq_ids=packed_seq_ids
    )
    return reference_model.lm_head(backbone.hidden_states)


# One Engram block on a nine-token vocabulary.
ENGRAM_TEXT = dict(
    vocab_size=9,
    engram_layer_ids=[1],
    engram_num_embeddings=[113],
    engram_max_ngram_size=4,
    engram_vocab_size=11,
    engram_n_heads=2,
    engram_head_dim=4,
    engram_pad_token_id=2,
    engram_compressed_vocab_size=6,
)


def pair(reference, backend, with_engram, seed):
    """A reference model and an XTuner model that carry the same weights."""
    tokenizer = tiny_tokenizer()
    text_overrides, xtuner_overrides = {}, {}
    if with_engram:
        text_overrides = dict(ENGRAM_TEXT)
        xtuner_overrides = dict(
            vocab_size=9,
            engram=EngramConfig(
                layer_ids=[1],
                num_embeddings=[113],
                max_ngram_size=4,
                vocab_size=11,
                n_heads=2,
                head_dim=4,
                pad_token_id=2,
                compressed_vocab_size=6,
                token_map=list(compressed_token_map(tokenizer)[0]),
            ),
        )
    torch.manual_seed(seed)
    theirs = build_reference_model(reference, backend, text_config(reference, **text_overrides), tokenizer=tokenizer)
    mine = build_xtuner(tiny_xtuner_config(**xtuner_overrides))
    load_released(mine, released_state(theirs))
    return theirs, mine, text_overrides.get("vocab_size", 64)


def check_logits(mine_logits, theirs_logits, label, valid=None):
    """Compare the logits, on the real tokens only when ``valid`` masks a padded row."""
    if valid is not None:
        mine_logits, theirs_logits = mine_logits[valid], theirs_logits[valid]
    assert mine_logits.shape == theirs_logits.shape
    relative = relative_l2(mine_logits, theirs_logits)
    cosine = float(F.cosine_similarity(mine_logits.flatten(), theirs_logits.flatten(), dim=0))
    print(f"{label}: logits relative L2 {relative:.3e}, cosine {cosine:.9f}")
    assert relative <= LOGITS_MAX_RELATIVE_L2, f"logits relative L2 {relative:.3e} exceeds {LOGITS_MAX_RELATIVE_L2}"
    assert cosine >= LOGITS_MIN_COSINE, f"logits cosine {cosine:.9f} is below {LOGITS_MIN_COSINE}"


def check_gradients(mine, theirs, label):
    """Compare every released gradient, except the pad row of the token embedding.

    XTuner builds the embedding with ``pad_token_id`` as its padding index, which freezes that row; the
    reference trains it. The two differ only where a pad token is part of the real text, as happens with
    the small random vocabularies here.
    """
    theirs_gradients = dict(
        theirs.state_dict_adapter.to_hf({name: p.grad for name, p in theirs.named_parameters() if p.grad is not None})
    )
    mine_gradients = released_gradients(mine)
    assert set(mine_gradients) == set(theirs_gradients), (
        sorted(set(mine_gradients) ^ set(theirs_gradients)),
        "the two implementations do not differentiate the same released tensors",
    )
    real_rows = torch.arange(mine.config.vocab_size) != mine.config.pad_token_id

    def difference(key, expected):
        actual = mine_gradients[key]
        if key == "embed.weight":
            actual, expected = actual[real_rows], expected[real_rows]
        return relative_l2(actual, expected), key

    def held(key, expected):
        """The reference gradient, its norm and the difference allowed for it."""
        actual, expected = mine_gradients[key].detach().float(), expected.detach().float()
        if key == "embed.weight":
            actual, expected = actual[real_rows], expected[real_rows]
        norm = float(expected.norm())
        return (
            expected,
            norm,
            float((actual - expected).norm()),
            GRADIENT_MAX_RELATIVE_L2 * max(norm, GRADIENT_NORM_FLOOR),
        )

    worst = sorted((difference(key, expected) for key, expected in theirs_gradients.items()), reverse=True)
    print(
        f"{label}: worst gradient relative L2 "
        + "; ".join(
            f"{value:.3e} at {key} (norm {norm:.3e}, difference {difference_from:.3e}, allowed {allowed:.3e})"
            for value, key in worst[:5]
            for _, norm, difference_from, allowed in (held(key, theirs_gradients[key]),)
        )
    )
    for value, key in worst:
        _, _, difference_from, allowed = held(key, theirs_gradients[key])
        assert difference_from <= allowed, (
            f"gradient {key} difference {difference_from:.3e} exceeds {allowed:.3e} "
            f"(relative L2 {value:.3e} against {GRADIENT_MAX_RELATIVE_L2}, floor {GRADIENT_NORM_FLOOR})"
        )


def real_token_loss(logits, ids, valid):
    """Next-token cross entropy of one row over its real targets."""
    targets, valid = ids[0, 1:], valid[0, :-1]
    return F.cross_entropy(logits[0, :-1].float()[valid], targets[valid])


def check_row(reference, backend, *, label, with_engram, seed, lengths, padding=0):
    """Logits, loss and gradients of one row against the reference.

    A padded row is compared on its real tokens: the two implementations leave different values at
    padding positions (the reference keeps them out of its expert routing, XTuner computes every
    physical token), and the training loss never reads them. The loss is taken over the real targets
    only, so equal gradients show that padding reaches no parameter.
    """
    theirs, mine, vocab_size = pair(reference, backend, with_engram, seed=seed)
    ctx = packed_ctx(lengths, seed=seed, vocab_size=vocab_size, padding=padding)
    theirs_logits, mine_logits = reference_logits(theirs, ctx), xtuner_logits(mine, ctx)
    check_logits(mine_logits, theirs_logits, label, valid=ctx.mask if padding else None)
    theirs_loss = real_token_loss(theirs_logits, ctx.input_ids, ctx.mask)
    mine_loss = real_token_loss(mine_logits, ctx.input_ids, ctx.mask)
    torch.testing.assert_close(mine_loss, theirs_loss, rtol=1e-5, atol=1e-6)
    theirs_loss.backward()
    mine_loss.backward()
    check_gradients(mine, theirs, label)


@pytest.mark.parametrize("with_engram", [False, True])
def test_whole_model_matches_reference_on_a_single_sequence(reference, backend, with_engram):
    check_row(
        reference,
        backend,
        label=f"single sequence, engram={with_engram}",
        with_engram=with_engram,
        seed=8,
        lengths=[12],
    )


def test_whole_model_matches_reference_on_a_packed_row(reference, backend):
    check_row(reference, backend, label="two packed documents", with_engram=False, seed=11, lengths=[6, 6])


def test_whole_model_matches_reference_on_a_padded_row(reference, backend):
    check_row(reference, backend, label="right-padded sequence", with_engram=False, seed=12, lengths=[12], padding=3)


# --------------------------------------------------------------------------- compression alignment


def reference_aligned_logits(reference_model, ctx, lengths):
    """Reference logits of a row the reference aligns itself, given the lengths of its documents.

    Its tail padding is an empty last document.
    """
    ids = ctx.input_ids
    position_ids = torch.arange(ids.shape[1]).expand_as(ids)
    seq_lens = torch.tensor([*lengths, 0]).unsqueeze(0)
    return reference_model(ids, position_ids=position_ids, attention_mask=ctx.mask.long(), seq_lens=seq_lens).logits


@pytest.mark.parametrize(
    "with_engram, seed, lengths, padding",
    [(False, 21, [3, 5], 0), (False, 22, [3, 5], 3), (True, 23, [3, 5], 0), (False, 24, [1, 2, 7], 2)],
)
def test_a_misaligned_packed_row_matches_reference(reference, backend, with_engram, seed, lengths, padding):
    """A row whose documents start off a compression boundary: both sides align it themselves.

    The limits are those of the whole-model comparison.
    """
    theirs, mine, vocab_size = pair(reference, backend, with_engram, seed=seed)
    ctx = packed_ctx(lengths, seed=seed, vocab_size=vocab_size, padding=padding)
    label = f"documents {lengths}, padding {padding}, engram={with_engram}"
    theirs_logits, mine_logits = reference_aligned_logits(theirs, ctx, lengths), xtuner_logits(mine, ctx)
    check_logits(mine_logits, theirs_logits, label, valid=ctx.mask)
    theirs_loss = real_token_loss(theirs_logits, ctx.input_ids, ctx.mask)
    mine_loss = real_token_loss(mine_logits, ctx.input_ids, ctx.mask)
    torch.testing.assert_close(mine_loss, theirs_loss, rtol=1e-5, atol=1e-6)
    theirs_loss.backward()
    mine_loss.backward()
    check_gradients(mine, theirs, label)


# --------------------------------------------------------------------------- released weight formats
# The release stores the projections in FP8 with E8M0 scales over 32x32 blocks, the routed experts in
# packed FP4 with one E8M0 scale per row and 32 columns, and the Engram tables in FP8 the same way.

QUANTIZED_WEIGHT = re.compile(
    r"^layers\.\d+\.(?:attn\.(?:wq_a|wq_b|wkv|wo_a|wo_b|indexer\.wq_b)"
    r"|ffn\.(?:shared_experts|experts\.\d+)\.w[123]|engram\.(?:embed|wkv))\.weight$"
)
RELEASED_WEIGHTS = "XTUNER_TEST_DEEPSEEK_V41_WEIGHTS"


def power_of_two_ceiling(value):
    """The smallest power of two that is at least ``value``, for positive FP32 values."""
    bits = value.contiguous().view(torch.int32)
    exponent = (bits >> 23) & 255
    increment = (bits & ((1 << 23) - 1)) != 0
    return ((exponent + increment.to(torch.int32)) << 23).view(torch.float32)


def e8m0(power_of_two):
    """The E8M0 code of powers of two given as FP32."""
    return (power_of_two.view(torch.int32) >> 23).to(torch.uint8).view(torch.float8_e8m0fnu)


def encode_fp8(matrix, row_block):
    """Store ``matrix`` in FP8, with one power-of-two scale per ``row_block x 32`` block."""
    rows, columns = matrix.shape
    padded = torch.zeros(((rows + row_block - 1) // row_block * row_block, (columns + 31) // 32 * 32))
    padded[:rows, :columns] = matrix.float()
    blocks = padded.unflatten(0, (-1, row_block)).unflatten(2, (-1, 32))
    scale = power_of_two_ceiling(blocks.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-4) / 448)
    weight = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    weight = weight.flatten(0, 1)[:rows].flatten(1, 2)[:, :columns].contiguous()
    return weight, e8m0(scale.flatten(0, 1).flatten(1))


def encode_fp4(matrix):
    """Store ``matrix`` in packed FP4, with one power-of-two scale per row and 32 columns."""
    rows, columns = matrix.shape
    padded = torch.zeros(rows, (columns + 31) // 32 * 32)
    padded[:, :columns] = matrix.float()
    groups = padded.unflatten(-1, (-1, 32))
    scale = power_of_two_ceiling(groups.abs().amax(-1, keepdim=True).clamp_min(6 * 2**-126) / 6)
    normalized = (groups / scale).clamp(-6, 6)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    code = (normalized.abs().unsqueeze(-1) - levels).abs().argmin(-1) + (normalized < 0).long() * 8
    code = code.flatten(-2)[:, :columns]
    return (code[:, 0::2] | (code[:, 1::2] << 4)).to(torch.uint8).view(torch.int8).contiguous(), e8m0(
        scale.squeeze(-1)
    )


def store_released(checkpoint, key, tensor):
    """Put one released-name tensor into ``checkpoint`` in the released format."""
    scale_key = key.removesuffix(".weight") + ".scale"
    if not QUANTIZED_WEIGHT.match(key):
        checkpoint[key] = tensor.to(torch.bfloat16).contiguous()
    elif ".ffn.experts." in key:
        checkpoint[key], checkpoint[scale_key] = encode_fp4(tensor)
    else:
        checkpoint[key], checkpoint[scale_key] = encode_fp8(tensor, 1 if ".engram.embed." in key else 32)


def load_on_cpu(model, source):
    """Load a checkpoint into a model that lives on the CPU.

    The base class profiles accelerator memory while loading and synchronizes the accelerator afterwards;
    a CPU-only process has neither.
    """
    with (
        patch("xtuner.v1.model.base.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
        patch("torch.accelerator.synchronize", lambda *_args, **_kwargs: None),
    ):
        return model.from_hf(source, strict=True)


def reference_decode(checkpoint, key, reference):
    """The reference decoding of one stored tensor."""
    scale_key = key.removesuffix(".weight") + ".scale"
    if scale_key not in checkpoint:
        return checkpoint[key]
    return reference.state_dict_adapter.dequantize_checkpoint_weight(
        checkpoint[key], checkpoint[scale_key], rowwise=".engram.embed." in key
    )


def released_raw(vocab_size, *, with_engram):
    """A released-style ``config.json`` content, with or without Engram.

    The text fields sit under ``text_config`` as in the release. The tokenizer loader reads this file
    too, and only the released layout parses with a ``model_type`` it does not know.
    """
    engram = {"engram_layer_ids": [1], "engram_num_embeddings": [113]} if with_engram else {}
    return {
        "model_type": "deepseek_v41",
        "pad_token_id": 2,
        "eos_token_id": 1,
        "text_config": _RELEASED_TEXT | {"vocab_size": vocab_size} | engram,
    }


_RELEASED_TEXT = {
    "max_position_embeddings": 64,
    "num_hidden_layers": 6,
    "hidden_size": 16,
    "moe_intermediate_size": 16,
    "rms_norm_eps": 1e-20,
    "swiglu_limit": 10.0,
    "num_attention_heads": 2,
    "head_dim": 8,
    "qk_rope_head_dim": 4,
    "q_lora_rank": 8,
    "o_lora_rank": 8,
    "o_groups": 1,
    "sliding_window": 128,
    "rope_theta": 10000.0,
    "rope_scaling": DEFAULT_ROPE_SCALING,
    "compress_ratios": SCHEDULE["compress_ratios"],
    "compress_rope_theta": 160000.0,
    "kv_source_layer_ids": SCHEDULE["kv_source_layer_ids"],
    "index_source_layer_ids": SCHEDULE["index_source_layer_ids"],
    "index_n_heads": TINY_ATTENTION["index_n_heads"],
    "index_head_dim": TINY_ATTENTION["index_head_dim"],
    "index_topk": TINY_ATTENTION["index_topk"],
    "candidate_source_layer_id": SCHEDULE["candidate_source_layer_id"],
    "candidate_topk_blocks": SCHEDULE["candidate_topk_blocks"],
    "candidate_block_size": SCHEDULE["candidate_block_size"],
    "n_routed_experts": TINY_TEXT["n_routed_experts"],
    "n_shared_experts": 1,
    "num_experts_per_tok": TINY_TEXT["num_experts_per_tok"],
    "scoring_func": "sqrtsoftplus",
    "norm_topk_prob": True,
    "routed_scaling_factor": 1.5,
    "tie_word_embeddings": False,
    "hc_mult": 4,
    "hc_eps": 1e-6,
    "hc_sinkhorn_iters": 20,
    "engram_max_ngram_size": 4,
    "engram_vocab_size": 11,
    "engram_n_heads": 2,
    "engram_head_dim": 4,
    "engram_pad_token_id": 2,
    "engram_compressed_vocab_size": 6,
    "initializer_range": 0.02,
}


def quantized_checkpoint(reference, backend, directory, *, quantized=True):
    """Write a tiny checkpoint under the released names; return its tensors and its directory.

    With ``quantized`` the tensors are stored in the released formats, otherwise as plain BF16.
    """
    theirs, _, vocab_size = pair(reference, backend, True, seed=5)
    checkpoint = {}
    for key, tensor in released_state(theirs).items():
        if quantized:
            store_released(checkpoint, key, tensor)
        else:
            checkpoint[key] = tensor.to(torch.bfloat16).contiguous()
    # Parts of the release that the text backbone does not build.
    experts = TINY_TEXT["n_routed_experts"]
    checkpoint |= {
        "vision.blocks.0.attn.wo.weight": torch.zeros(8, 8, dtype=torch.bfloat16),
        "aligner.w1.weight": torch.zeros(8, 8, dtype=torch.bfloat16),
        "image_start": torch.zeros(1, dtype=torch.bfloat16),
        "image_end": torch.zeros(1, dtype=torch.bfloat16),
        "image_newline": torch.zeros(1, dtype=torch.bfloat16),
        "mtp.0.norm.weight": torch.zeros(16, dtype=torch.bfloat16),
        "mtp.0.ffn.experts.0.w1.weight": torch.zeros(16, 8, dtype=torch.bfloat16),
        "layers.0.ffn.gate.bias_vl": torch.zeros(experts),
    }
    if quantized:
        checkpoint["mtp.0.ffn.experts.0.w1.weight"] = torch.zeros(16, 8, dtype=torch.int8)
        checkpoint["mtp.0.ffn.experts.0.w1.scale"] = torch.full((16, 1), 127, dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
    directory.mkdir(parents=True)
    save_file(checkpoint, directory / "model.safetensors")
    (directory / "config.json").write_text(json.dumps(released_raw(vocab_size, with_engram=True)))
    tiny_tokenizer().save_pretrained(directory)
    return checkpoint, directory


def released_value(checkpoint, key, reference):
    """The BF16 value a model must hold for one released-name tensor."""
    return reference_decode(checkpoint, key, reference).to(torch.bfloat16)


@pytest.mark.parametrize("kind", ["fp8-blocks", "fp8-rows", "fp4"])
@pytest.mark.parametrize("shape", [(40, 64), (70, 96), (5, 40), (1, 2)])
def test_weight_decoding_matches_reference(reference, kind, shape):
    """Decoding a released matrix gives the reference result bit for bit."""
    torch.manual_seed(0)
    matrix = torch.randn(*shape) * 8
    if kind == "fp4":
        weight, scale = encode_fp4(matrix)
    else:
        weight, scale = encode_fp8(matrix, 1 if kind == "fp8-rows" else 32)
    rowwise = kind == "fp8-rows"
    theirs = reference.state_dict_adapter.dequantize_checkpoint_weight
    assert torch.equal(
        dequantize_released_weight(weight, scale, rowwise=rowwise), theirs(weight, scale, rowwise=rowwise)
    )
    assert torch.equal(
        dequantize_released_weight(weight, scale, rowwise=rowwise, dtype=torch.float32),
        theirs(weight, scale, rowwise=rowwise, dtype=torch.float32),
    )


def test_quantized_released_checkpoint_loads_bitwise(reference, backend, tmp_path):
    """A checkpoint in the released formats loads into the XTuner model with every value intact.

    The reference model provides the values. They are stored the way the release stores them, next to
    tensors of the parts XTuner does not build, and strict loading must accept all of it. Each XTuner
    parameter is then compared, under the released names, with the reference decoding of the stored
    tensors.
    """
    checkpoint, source = quantized_checkpoint(reference, backend, tmp_path / "released")
    mine = build_xtuner(DeepseekV41Config.from_hf(source))
    _, unloaded, missing = load_on_cpu(mine, source)
    assert not unloaded and not missing
    compared = 0
    for name, parameter in mine.state_dict().items():
        if name.startswith("engram_hash."):
            continue
        keys = mine.to_hf_key_list(name)
        expected = torch.cat([released_value(checkpoint, key, reference) for key in keys])
        assert torch.equal(parameter.to(torch.bfloat16), expected), name
        compared += 1
    assert compared == len([name for name in mine.state_dict() if not name.startswith("engram_hash.")])
    # Both implementations read the same stored tensors: the reference through its own checkpoint adapter.
    theirs = build_reference_model(
        reference, backend, text_config(reference, **ENGRAM_TEXT), tokenizer=tiny_tokenizer()
    )
    native = theirs.state_dict_adapter.from_hf(dict(checkpoint))
    incompatible = theirs.load_state_dict(native, strict=False)
    # The reference text model drops the draft tensors itself; the vision tower and the image tokens are
    # the only tensors it does not know.
    unexpected = set(incompatible.unexpected_keys)
    assert unexpected == {
        "model.vision.blocks.0.attn.wo.weight",
        "model.aligner.w1.weight",
        "model.image_start",
        "model.image_end",
        "model.image_newline",
    }, unexpected
    assert {name.split(".")[-1] for name in incompatible.missing_keys} <= {"bias_vl"}, incompatible.missing_keys
    ctx = packed_ctx([12], seed=5, vocab_size=9)
    check_logits(xtuner_logits(mine, ctx), reference_logits(theirs, ctx), "quantized checkpoint, both sides loaded")


def test_quantized_weight_without_its_scale_is_rejected(reference, backend, tmp_path):
    """A quantized weight whose scale tensor is missing is an error, not a silently misread weight."""
    checkpoint, source = quantized_checkpoint(reference, backend, tmp_path / "released")
    del checkpoint["layers.2.attn.wq_a.scale"]
    save_file(checkpoint, source / "model.safetensors")
    mine = build_xtuner(DeepseekV41Config.from_hf(source))
    with pytest.raises(ValueError, match="layers.2.attn.wq_a.weight has no scale tensor"):
        load_on_cpu(mine, source)


def test_unquantized_released_layout_loads_bitwise(reference, backend, tmp_path):
    """A checkpoint of plain tensors under the released names loads the same way.

    This is the layout a fine-tuned model is saved in: no scales, and the parts XTuner does not build
    may still be present.
    """
    checkpoint, source = quantized_checkpoint(reference, backend, tmp_path / "released", quantized=False)
    assert not any(key.endswith(".scale") for key in checkpoint)
    mine = build_xtuner(DeepseekV41Config.from_hf(source))
    _, unloaded, missing = load_on_cpu(mine, source)
    assert not unloaded and not missing
    for name, parameter in mine.state_dict().items():
        if name.startswith("engram_hash."):
            continue
        expected = torch.cat([released_value(checkpoint, key, reference) for key in mine.to_hf_key_list(name)])
        assert torch.equal(parameter.to(torch.bfloat16), expected), name


@pytest.mark.skipif(
    not os.environ.get(RELEASED_WEIGHTS), reason=f"set {RELEASED_WEIGHTS} to a released checkpoint directory"
)
def test_released_checkpoint_tensors_decode_like_reference(reference):
    """Real tensors of a released checkpoint decode to the reference result bit for bit."""
    root = Path(os.environ[RELEASED_WEIGHTS])
    checkpoint = {}
    keys = [
        "layers.2.attn.wq_a.weight",
        "layers.2.attn.wq_b.weight",
        "layers.2.attn.wo_a.weight",
        "layers.2.attn.wo_b.weight",
        "layers.2.attn.indexer.wq_b.weight",
        "layers.2.ffn.shared_experts.w1.weight",
        "layers.2.ffn.shared_experts.w2.weight",
        "layers.2.ffn.experts.0.w1.weight",
        "layers.2.ffn.experts.0.w2.weight",
        "layers.39.ffn.experts.383.w3.weight",
        "layers.1.engram.wkv.weight",
    ]
    reader = HFCheckpointLoader(str(root))
    for key in keys:
        checkpoint[key] = reader.load(key)
        checkpoint[key.removesuffix(".weight") + ".scale"] = reader.load(key.removesuffix(".weight") + ".scale")
    # The Engram tables are far too large to read whole; compare a slice of rows.
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(root / index["layers.1.engram.embed.weight"], framework="pt", device="cpu") as file:
        checkpoint["layers.1.engram.embed.weight"] = file.get_slice("layers.1.engram.embed.weight")[0:4096]
        checkpoint["layers.1.engram.embed.scale"] = file.get_slice("layers.1.engram.embed.scale")[0:4096]
    for key in keys + ["layers.1.engram.embed.weight"]:
        mine = dequantize_released_weight(
            checkpoint[key], checkpoint[key.removesuffix(".weight") + ".scale"], rowwise=".engram.embed." in key
        )
        assert torch.equal(mine, reference_decode(checkpoint, key, reference)), key
        print(
            f"{key}: {checkpoint[key].dtype} {tuple(checkpoint[key].shape)} decoded, max |w| {float(mine.float().abs().max()):.4g}"
        )
    # Engram hashes with the checkpoint's own tokenizer.
    engram = cast("EngramConfig | None", DeepseekV41Config.from_hf(root).engram)
    assert engram is not None
    token_map, distinct = load_token_map(engram)
    assert len(token_map) == 129280 and distinct == engram.compressed_vocab_size == 99092
    print(f"tokenizer: {len(token_map)} ids, {distinct} compressed keys")
