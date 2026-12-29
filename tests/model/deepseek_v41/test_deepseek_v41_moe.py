# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 text model: construction, forward/backward, cross-layer state
and checkpoint I/O.

Reference numerics against AutoModel live in ``test_deepseek_v41_reference_parity.py``.

XTuner's MoE token routing and grouped GEMM have no CPU implementation and no FP32 support, so the
tests split in two:

* CPU tests run the decoder layers under
  :func:`~tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe.torch_moe_path`, a pure-torch expert loop. They
  cover everything DeepSeek-V4.1 adds on top of that loop: the layer schedule, the mHC coefficient
  handoff, Engram, the CSA² state through activation checkpointing, and the checkpoint keys.
* GPU tests (``gpu`` mark) run the production expert path in the training dtype.
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from tokenizers import Tokenizer, models
from torch.nn import functional as F

import tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe as torch_moe
from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import (
    plain_routed_experts,
    routed_expert_records,
    torch_moe_path,
)
from transformers import PreTrainedTokenizerFast
from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.float8 import Float8Config, ScalingGranularity
from xtuner.v1.model import DeepseekV41Config, get_model_config, get_model_config_from_hf
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.decoder_layer import DeepseekV41LayerCtx
from xtuner.v1.model.deepseek_v41.engram import EngramConfig, compressed_token_map
from xtuner.v1.model_core.checkpointing import apply_activation_checkpointing, clean_checkpoint_fqn
from xtuner.v1.module.mtp import MTPConfig
from xtuner.v1.module.residual.hyper_connection import SinglePassHCConfig
from xtuner.v1.module.rope import RopeParametersConfig
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.module_core.decoder_layer.moe_components import MoEActFnConfig
from xtuner.v1.module_core.dispatcher import NaiveDispatcher, TorchAll2AllDispatcher


TINY_ATTENTION = {
    "num_attention_heads": 2,
    "head_dim": 8,
    "qk_rope_head_dim": 4,
    "q_lora_rank": 8,
    "o_lora_rank": 8,
    "o_groups": 1,
    "sliding_window": 128,
    "rms_norm_eps": 1e-20,
    "rope_theta": 10000.0,
    "rope_scaling": DEFAULT_ROPE_SCALING,
    "compress_ratios": [0, 0, 2, 2, 1, 1],
    "compress_rope_theta": 160000.0,
    "kv_source_layer_ids": [2, 4],
    "index_source_layer_ids": [2, 4, 5],
    "index_n_heads": 2,
    "index_head_dim": 8,
    "index_topk": 2,
    "candidate_source_layer_id": 4,
    "candidate_topk_blocks": 2,
    "candidate_block_size": 2,
}

TINY_TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="the MoE token routing needs a GPU")


def tiny_config(**overrides):
    values = {
        "vocab_size": 64,
        "max_position_embeddings": 64,
        "pad_token_id": 2,
        "eos_token_id": 1,
        "num_hidden_layers": 6,
        "hidden_size": 16,
        "intermediate_size": 16,
        "moe_intermediate_size": 16,
        "rms_norm_eps": 1e-20,
        "attention": CSA2Config(**TINY_ATTENTION),
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "engram": None,  # the Flash default needs the checkpoint tokenizer; tests opt in explicitly
    }
    values.update(overrides)
    return DeepseekV41Config(**values)


def tiny_engram_config():
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(TINY_TOKENS, unk_token="[UNK]")), unk_token="[UNK]"
    )
    return EngramConfig(
        layer_ids=[1],
        num_embeddings=[113],
        max_ngram_size=4,
        vocab_size=11,
        n_heads=2,
        head_dim=4,
        pad_token_id=2,
        compressed_vocab_size=6,
        token_map=list(compressed_token_map(tokenizer)[0]),
    )


def build(config=None, device="cpu"):
    with patch("torch.cuda.Stream"):
        model = (config or tiny_config()).build()
    model.to(device)
    model.init_weights()
    return model


def seq_ctx(sequence=12, seed=0, padding=0, vocab_size=64, device="cpu"):
    generator = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab_size, (1, sequence), generator=generator)
    ctx = SequenceContext.from_input_ids((ids,), device=device)
    ctx.num_padding = padding
    return ctx, ids.to(device)


def packed_row(ids, lengths, padding=0):
    """A context of one row holding documents of the given lengths, cut from
    ``ids`` in order."""
    segments = [*lengths[:-1], lengths[-1] + padding] if padding else list(lengths)
    cu_seq_lens = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
    return SequenceContext(
        input_ids=ids[:, : sum(lengths) + padding],
        cu_seq_lens_q=cu_seq_lens,
        cu_seq_lens_k=cu_seq_lens,
        cu_seq_lens_q_cpu=cu_seq_lens,
        max_length_q=max(segments),
        max_length_k=max(segments),
        num_padding=padding,
        device="cpu",
    )


def cross_entropy(logits, ids):
    return F.cross_entropy(logits[0, :-1].float(), ids[0, 1:])


def released_config(directory, scoring_func="sqrtsoftplus"):
    """Write a released-style ``config.json`` of the tiny model and return its
    directory."""
    raw = {
        "model_type": "deepseek_v41",
        "pad_token_id": 2,
        "eos_token_id": 1,
        "text_config": {
            "vocab_size": 64,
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
            "compress_ratios": [0, 0, 2, 2, 1, 1],
            "compress_rope_theta": 160000.0,
            "kv_source_layer_ids": [2, 4],
            "index_source_layer_ids": [2, 4, 5],
            "index_n_heads": 2,
            "index_head_dim": 8,
            "index_topk": 2,
            "candidate_source_layer_id": 4,
            "candidate_topk_blocks": 2,
            "candidate_block_size": 2,
            "n_routed_experts": 4,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "scoring_func": scoring_func,
            "norm_topk_prob": True,
            "routed_scaling_factor": 1.5,
            "tie_word_embeddings": False,
            "hc_mult": 4,
            "hc_eps": 1e-6,
            "hc_sinkhorn_iters": 20,
            "engram_layer_ids": [],
            "initializer_range": 0.02,
        },
    }
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(raw))
    return directory


def run_two_layers(model, checkpointed=()):
    """Run layer 2 (Full) then layer 3 (Reuse) and differentiate a scalar
    through both.

    The gradients are read from ``parameter.grad``: reentrant checkpointing accumulates them with
    ``backward()`` inside its recompute, so ``torch.autograd.grad`` on the parameters returns nothing.
    """
    for index in checkpointed:
        model.layers[index] = apply_activation_checkpointing(model.layers[index])
    torch.manual_seed(0)
    ctx, _ = seq_ctx()
    streams = torch.randn(1, 12, 4, 16)
    pos = (torch.zeros(1, 12, 4), torch.zeros(1, 12, 4))
    first = model.layers["2"](
        streams,
        position_embeddings=pos,
        seq_ctx=ctx,
        layer_ctx=DeepseekV41LayerCtx(pre_mix=None, static_meta=model._row_state(ctx, None), carry=None),
    )
    second = model.layers["3"](
        first.hidden_states,
        position_embeddings=pos,
        seq_ctx=ctx,
        layer_ctx=DeepseekV41LayerCtx(
            pre_mix=first.layer_extra.pre_mix,
            static_meta=model._row_state(ctx, None),
            carry=first.layer_extra.csa2_carry,
        ),
    )
    main_kv = first.layer_extra.csa2_carry.compressed_kv
    objective = second.hidden_states.square().sum() + second.layer_extra.pre_mix.sum() + main_kv.square().sum()
    objective.backward()
    gradients = {clean_checkpoint_fqn(name): parameter.grad for name, parameter in model.named_parameters()}
    return second.hidden_states.detach(), main_kv.detach(), gradients


def cast_like_fsdp(model, dtype=torch.bfloat16):
    """Store every parameter that FSDP would cast in ``dtype``; keep the pinned
    FP32 ones."""
    pinned = set()
    for module_name, module in model.named_modules():
        prefix = f"{module_name}." if module_name else ""
        pinned.update(prefix + name for name in getattr(module, "fp32_param_names", ()))
    for name, parameter in model.named_parameters():
        if name not in pinned:
            parameter.data = parameter.data.to(dtype)
    return pinned


# --------------------------------------------------------------------------- construction (CPU)


def test_default_configuration_is_the_release_and_has_no_alias():
    config = DeepseekV41Config()
    assert config.num_hidden_layers == 40 and config.attention.index_topk == 512
    assert config.engram.layer_ids == [1, 14] and config.n_routed_experts == 384
    assert config.layers_type == ["full_attention"] * 40
    # The release applies YaRN to the query, window-KV and indexer rotations: the defaults carry it,
    # validated by the repository's rope parameters rather than parsed by the attention.
    assert config.attention.rope_scaling == RopeParametersConfig(**DEFAULT_ROPE_SCALING)
    assert config.attention.rope_scaling.rope_type == "yarn" and config.attention.rope_scaling.factor == 16
    # The default Engram needs the checkpoint's tokenizer, so the default configuration does not
    # build: there is no alias for a configuration that cannot run. Checkpoints are recognized by
    # their ``model_type`` instead.
    assert get_model_config("deepseek-v4.1-flash") is None


@patch("torch.cuda.Stream")  # the base MoE block opens a CUDA stream as it is built
def test_build_rejects_broken_configurations(_stream):
    with pytest.raises(ValueError, match="compress_ratios"):
        tiny_config(attention=CSA2Config(**{**TINY_ATTENTION, "compress_ratios": [0, 0]})).build()
    with pytest.raises(NotImplementedError, match="hidden states"):
        tiny_config(return_hidden_states=True).build()
    with pytest.raises(ValueError, match="engram.tokenizer_path"):
        DeepseekV41Config().build()
    # The shared and the routed experts clamp alike.
    with pytest.raises(ValueError, match="clip_limit"):
        tiny_config(swiglu_limit=5.0).build()
    # The layers take the routing weight into the experts' activation; the layer itself refuses an
    # activation that cannot take it, as build() constructs the layers.
    with pytest.raises(ValueError, match="clamped_swiglu_fp32"):
        tiny_config(moe_act_fn_cfg=MoEActFnConfig(act_type="swiglu")).build()
    # The layered compile whitelist is the default compile config; eager still builds.
    compiled_model = tiny_config(compile_cfg=False).build()
    assert set(compiled_model.default_compile_cfg) == {
        "xtuner.v1.module_core.grouped_linear.moe_block.MoEBlock.forward",
        "xtuner.v1.module_core.decoder_layer.moe_components.MoEMLP.forward",
        "xtuner.v1.module_core.decoder_layer.moe_ffn.MoEFFN._combine_epilogue",
        "xtuner.v1.module.residual.hyper_connection.hc_collapse",
        "xtuner.v1.model.deepseek_v41.engram._engram_gate",
        "xtuner.v1.model.deepseek_v41.csa2.compressor.CSA2Compressor.pool",
    }
    with pytest.raises(NotImplementedError, match="FP8"):
        tiny_config(float8_cfg=Float8Config(scaling_granularity_gemm=ScalingGranularity.TILEWISE)).build()
    with pytest.raises(NotImplementedError, match="MTP"):
        tiny_config(mtp_config=MTPConfig(num_layers=1)).build()
    with pytest.raises(NotImplementedError, match="first_k_dense_replace"):
        tiny_config(first_k_dense_replace=2).build()
    with pytest.raises(NotImplementedError, match="n_group"):
        tiny_config(
            router=NoAuxRouterConfig(
                n_group=2, topk_group=1, scoring_func="sqrtsoftplus", norm_topk_prob=True, router_scaling_factor=1.5
            )
        ).build()
    # Sources and Engram layers beyond the last layer are a crop of the first layers, not an error.
    cropped = tiny_config(
        attention=CSA2Config(**TINY_ATTENTION),
        num_hidden_layers=3,
        # The second table takes the next six primes of the hash, 31 to 53: 252 rows.
        engram=tiny_engram_config().model_copy(update={"layer_ids": [1, 5], "num_embeddings": [113, 253]}),
    )
    model = cropped.build()
    assert [name for name, _ in model.named_modules() if name.endswith("engram")] == ["layers.1.engram"]


def test_the_cpu_stand_in_cuts_an_expert_right_where_hidden_and_intermediate_differ(monkeypatch):
    """The release has a hidden size of 5120 and an intermediate size of 2304.

    The stand-in once took an expert's down rows to be as many as the intermediate size, which is the number of their
    columns; every other small test has 16 for both, where the two agree.
    """
    torch.manual_seed(0)
    model = build(tiny_config(moe_intermediate_size=8))
    ctx, _ = seq_ctx()
    seen = []
    stand_in = torch_moe.torch_routed_experts

    def recording(layer, hidden_states, router_results):
        seen.append((layer, hidden_states, router_results))
        return stand_in(layer, hidden_states, router_results)

    monkeypatch.setattr(torch_moe, "torch_routed_experts", recording)
    with torch_moe_path():
        logits = model(ctx, None).logits
    assert logits.shape == (1, 12, 64) and len(seen) == len(model.layers)
    for layer, hidden_states, router_results in seen:
        assert layer.experts.hidden_size == 16 and layer.experts.intermediate_size == 8
        # What the stand-in gives against the plain loop on the same router results; the plain loop
        # answers flattened, [tokens, hidden], in FP32.
        cut = stand_in(layer, hidden_states, router_results).reshape(-1, layer.experts.hidden_size).float()
        plain = plain_routed_experts(layer, hidden_states, router_results)
        torch.testing.assert_close(cut, plain, rtol=1e-4, atol=1e-6)


def test_projection_block_sizes_reach_the_router_and_the_mixing_coefficients():
    """The block sizes make the FP32 projections that decide routing and mixing
    round the same on every stretch of a row; they must reach the modules that
    run them."""
    config = tiny_config(router_projection_block_size=64, hc=SinglePassHCConfig(hc_mult=4, projection_block_size=64))
    assert config.router_projection_block_size == 64 and config.hc.projection_block_size == 64
    with torch.device("meta"), patch("torch.cuda.Stream"):
        model = config.build()
    layer = model.layers["0"]
    assert layer.gate.router_projection_block_size == 64 and layer.hc_cfg.projection_block_size == 64
    # Off by default: the released model's projections run with their native row count.
    assert DeepseekV41Config().router_projection_block_size == 0
    assert DeepseekV41Config().hc.projection_block_size == 0


def test_layer_ctx_drops_static_router_layout_and_reuses_moe_ffn_cfg():
    # F8.2: 非张量静态布局移出 LayerCtx PyTree，层构件直接复用 config.moe_ffn_cfg 单一真源。
    assert "router_layout" not in DeepseekV41LayerCtx._fields
    config = tiny_config()
    config.moe_ffn_cfg = config.moe_ffn_cfg.model_copy(update={"hidden_factor": 0.5})
    with patch("torch.cuda.Stream"):
        model = config.build()
    assert model.layers["0"].mlp.hidden_factor == 0.5


def test_meta_device_build_then_init_weights_runs():
    # The production path: build on meta, materialize on the device, initialize.
    with patch("torch.cuda.Stream"), torch.device("meta"):
        model = tiny_config().build()
    assert all(parameter.is_meta for parameter in model.parameters())
    model.to_empty(device="cpu")
    model.init_weights()
    assert model.engram_hash is None
    for name, tensor in model.state_dict().items():
        assert not tensor.is_meta and bool(torch.isfinite(tensor).all()), name
    ctx, ids = seq_ctx()
    with torch_moe_path():
        cross_entropy(model(ctx, None).logits, ids).backward()


def test_meta_device_engram_model_restores_its_hash_buffers():
    config = tiny_config(vocab_size=9, engram=tiny_engram_config())
    with patch("torch.cuda.Stream"), torch.device("meta"):
        model = config.build()
    model.to_empty(device="cpu")
    model.init_weights()
    hash_module = model.engram_hash
    assert hash_module is not None
    assert hash_module.token_map.device.type == "cpu" and hash_module.token_map.dtype == torch.long
    assert hash_module.token_map.tolist() == config.engram.token_map
    assert hash_module.primes.shape == (1, 6) and hash_module.multipliers.shape == (1, 4)
    assert model.layers["0"].engram is None and model.layers["1"].engram is not None
    assert "engram_hash.token_map" not in model.state_dict()  # derived, never a checkpoint tensor


def test_init_weights_gives_the_documented_starting_values():
    model = build()
    layer = model.layers["2"]
    assert torch.equal(layer.attn_hc.base, torch.zeros_like(layer.attn_hc.base))
    assert torch.equal(layer.mlp_hc.scale, torch.ones_like(layer.mlp_hc.scale))
    assert torch.equal(layer.self_attn.attn_sink, torch.zeros_like(layer.self_attn.attn_sink))
    assert 0.0 < float(layer.attn_hc.fn.std()) < 0.1
    assert layer.self_attn.compressor.wkv.weight.dtype == torch.float32
    # The three hyper-connection tensors per site, the sink and the compressor stay FP32 under FSDP.
    assert set(layer.attn_hc.fp32_param_names) == {"fn", "base", "scale"}
    pinned = set(model.precision.param_names)
    assert {f"layers.2.{site}_hc.{name}" for site in ("attn", "mlp") for name in ("fn", "base", "scale")} <= pinned
    assert set(layer.self_attn.fp32_param_names) == {"attn_sink"}
    assert set(layer.self_attn.compressor.fp32_param_names) == {"wkv.weight", "wgate.weight"}


def test_engram_is_off_without_a_tokenizer_and_on_with_one():
    assert build().engram_hash is None
    model = build(tiny_config(vocab_size=9, engram=tiny_engram_config()))
    assert model.engram_hash is not None and model.layers["1"].engram is not None


# --------------------------------------------------------------------------- forward / backward (CPU, torch expert loop)


def test_forward_returns_logits_and_backward_reaches_every_trainable_tensor():
    torch.manual_seed(0)
    model = build()
    ctx, ids = seq_ctx()
    with torch_moe_path():
        logits = model(ctx, None).logits
    assert logits.shape == (1, 12, 64) and logits.dtype == torch.float32
    loss = cross_entropy(logits, ids)
    assert torch.isfinite(loss)
    loss.backward()
    missing = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and (parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())):
            missing.append(name)
    assert missing == []
    # Gradients cross the sites and the layers: the mHC projection, the sink, and the compressor
    # of the Full layer through the Reuse layer that consumes its main KV.
    assert float(model.layers["2"].attn_hc.fn.grad.abs().sum()) > 0
    assert float(model.layers["2"].self_attn.attn_sink.grad.abs().sum()) > 0
    assert float(model.layers["2"].self_attn.compressor.wkv.weight.grad.abs().sum()) > 0
    assert float(model.layers["3"].self_attn.wo_b.weight.grad.abs().sum()) > 0
    assert not any(parameter.requires_grad for parameter in model.layers["2"].self_attn.indexer.parameters())


def test_one_optimizer_step_lowers_the_loss():
    torch.manual_seed(0)
    model = build()
    ctx, ids = seq_ctx()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    with torch_moe_path():
        first = cross_entropy(model(ctx, None).logits, ids)
        first.backward()
        optimizer.step()
        optimizer.zero_grad()
        second = cross_entropy(model(ctx, None).logits, ids)
    assert float(second) < float(first)


def run_traced(model, ctx, replay=None):
    """One forward that records what every frozen indexer decided, optionally
    replaying earlier decisions.

    Args:
        model (torch.nn.Module): The DeepSeek-V4.1 model.
        ctx (SequenceContext): The packed row.
        replay (dict | None): Decisions recorded by an earlier call on the same row without padding.
            The indexers reuse them. This is meaningful only when the padding is the tail of the one
            document, so that the padded row's queries and keys are leading slices of the recorded ones.

    Returns:
        tuple[torch.Tensor, dict]: The detached logits, and the scores, candidate-block masks and
            selections of every indexer call in call order.
    """
    from xtuner.v1.model.deepseek_v41.csa2 import indexer

    record = {"scores": [], "candidates": [], "selections": []}
    functions = (indexer.indexer_scores, indexer.select_candidate_blocks, indexer.select_topk)

    def scores(*args, **kwargs):
        value = functions[0](*args, **kwargs)
        record["scores"].append(value.clone())
        return value

    def candidates(*args, **kwargs):
        value = functions[1](*args, **kwargs)
        record["candidates"].append(value.clone())
        if replay is not None:
            value = replay["candidates"][len(record["candidates"]) - 1][:, : value.shape[1], : value.shape[2]]
        return value

    def selection(*args, **kwargs):
        value = functions[2](*args, **kwargs)
        record["selections"].append(value.clone())
        if replay is not None:
            value = replay["selections"][len(record["selections"]) - 1][:, : value.shape[1]]
        return value

    with (
        patch.object(indexer, "indexer_scores", scores),
        patch.object(indexer, "select_candidate_blocks", candidates),
        patch.object(indexer, "select_topk", selection),
        torch_moe_path(),
    ):
        logits = model(ctx, None).logits.detach()
    return logits, record


def test_padding_tokens_do_not_change_the_real_tokens():
    """Right padding leaves the real tokens unchanged, apart from top-k tie-
    breaking.

    Indexer queries and keys are MXFP4-quantized, so different keys often score exactly equal. Which of the tied keys a
    top-k keeps depends on the width of the score tensor, and padding changes that width: the padded row has fewer
    complete compression groups. The check is therefore split. With the selections held equal, padding must change
    nothing. Left free, it may only change a token that is downstream of a selection that differs.
    """
    torch.manual_seed(0)
    model = build()
    padding = 4
    full, decisions = run_traced(model, seq_ctx(seed=3)[0])
    real = full.shape[1] - padding
    assert len(decisions["selections"]) == 3  # layers 2, 4 and 5 own an indexer

    replayed, replayed_decisions = run_traced(model, seq_ctx(seed=3, padding=padding)[0], replay=decisions)
    for computed, recorded in zip(replayed_decisions["scores"], decisions["scores"]):
        # A real token scores its keys exactly as it does without the padding.
        assert torch.equal(computed, recorded[:, :real, : computed.shape[-1]])
    torch.testing.assert_close(replayed[0, :real], full[0, :real], rtol=0, atol=0)
    assert bool(torch.isfinite(replayed[0, real:]).all())

    free, free_decisions = run_traced(model, seq_ctx(seed=3, padding=padding)[0])
    changed = torch.zeros(full.shape[1], dtype=torch.bool)
    for chosen, before in zip(free_decisions["selections"], decisions["selections"]):
        changed[:real] |= (chosen[0].sort(-1).values != before[0, :real].sort(-1).values).any(-1)
    # A token also depends on the tokens before it, so a changed selection reaches every later token.
    affected = changed.cumsum(0) > 0
    torch.testing.assert_close(free[0, ~affected], full[0, ~affected], rtol=0, atol=0)


def test_a_packed_row_whose_documents_start_off_a_compression_boundary():
    """The stack is re-laid out inside the model, so every document gets the
    result it has on its own."""
    torch.manual_seed(0)
    model = build()
    _, ids = seq_ctx(sequence=11, seed=5)
    ctx = packed_row(ids, [3, 5], padding=3)
    with torch_moe_path():
        packed = model(ctx, None).logits.detach()
        for begin, end in ((0, 3), (3, 8)):
            alone = model(packed_row(ids[:, begin:end], [end - begin]), None).logits.detach()
            torch.testing.assert_close(packed[0, begin:end], alone[0], rtol=1e-4, atol=1e-6)
    # The padding of the row is not part of the aligned row and comes back as zeros.
    assert torch.equal(packed[0, 8:], torch.zeros(3, packed.shape[-1]))


def test_a_misaligned_row_trains_and_keeps_router_outputs_in_the_callers_order():
    torch.manual_seed(0)
    model = build(tiny_config(return_router_results=True))
    _, ids = seq_ctx(sequence=8, seed=6)
    ctx = packed_row(ids, [3, 5])
    with torch_moe_path():
        output = model(ctx, None)
        second_alone = model(packed_row(ids[:, 3:], [5]), None)
    # Router outputs come back on the caller's row: one token per token of the row, none for the padding
    # the alignment inserted.
    assert output.router_logits["layer0"].shape == (1, 8, 4)
    assert output.router_logits["layer3"].shape == (1, 8, 4)
    torch.testing.assert_close(
        output.router_logits["layer5"][:, 3:8], second_alone.router_logits["layer5"], rtol=1e-4, atol=1e-6
    )
    with torch_moe_path():
        first = cross_entropy(output.logits, ids)
        first.backward()
    missing = []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad and (parameter.grad is None or not bool(torch.isfinite(parameter.grad).all())):
            missing.append(name)
    assert missing == []
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    optimizer.step()
    optimizer.zero_grad()
    with torch_moe_path():
        second = cross_entropy(model(ctx, None).logits, ids)
    assert float(second) < float(first)


def test_final_norm_reads_one_collapsed_stream():
    model = build()
    seen = []

    def record(module, args):
        seen.append(tuple(args[0].shape))

    hook = model.norm.register_forward_pre_hook(record)
    with torch_moe_path():
        model(seq_ctx()[0], None)
    hook.remove()
    assert seen == [(1, 12, 16)]


def test_engram_model_forward_backward():
    torch.manual_seed(0)
    model = build(tiny_config(vocab_size=9, engram=tiny_engram_config()))
    ctx, ids = seq_ctx(vocab_size=9)
    with torch_moe_path():
        loss = cross_entropy(model(ctx, None).logits, ids)
    loss.backward()
    engram = model.layers["1"].engram
    gradients = {
        "embed": engram.embed.weight.grad,
        "wkv": engram.wkv.weight.grad,
        "q_weight": engram.q_weight.grad,
        "k_weight": engram.k_weight.grad,
    }
    for name, gradient in gradients.items():
        assert gradient is not None and float(gradient.abs().sum()) > 0, name
    assert gradients["embed"].shape == (113, 4)


def test_the_engram_tables_can_be_left_out_of_training():
    config = tiny_config(vocab_size=9, engram=tiny_engram_config())
    config.freeze_engram_tables = True
    model = build(config)
    assert model.layers["1"].engram.embed.weight.requires_grad is False
    assert "layers.1.engram.embed.weight" not in {name for name, _ in model.trainable_parameters()}

    # The same weights with the table trained give the same forward.
    trained = build(tiny_config(vocab_size=9, engram=tiny_engram_config()))
    with torch.no_grad():
        trained.load_state_dict(model.state_dict())
    ctx, ids = seq_ctx(vocab_size=9)
    with torch_moe_path():
        logits = model(ctx, None).logits
        expected = trained(ctx, None).logits
    assert torch.equal(logits, expected)

    cross_entropy(logits, ids).backward()
    engram = model.layers["1"].engram
    assert engram.embed.weight.grad is None
    for name in ("wkv.weight", "q_weight", "k_weight"):
        gradient = model.get_parameter(f"layers.1.engram.{name}").grad
        assert gradient is not None and float(gradient.abs().sum()) > 0, name


def muon_groups(model):
    """The parameter groups ``MuonConfig.build`` assembles for the model, and
    the row blocks it was told to keep apart, with the Muon constructor
    intercepted: the real one needs the distributed runtime."""
    with patch("xtuner.v1.config.optim.Muon") as muon_cls, patch("xtuner.v1.config.optim.dist"):
        MuonConfig().build(model)
    return (
        {id(p): group for group in muon_cls.call_args.args[0] for p in group["params"]},
        muon_cls.call_args.kwargs["muon_split_sizes"],
    )


def test_muon_keeps_heads_apart_and_leaves_the_engram_lookup_to_adamw():
    model = build(tiny_config(vocab_size=9, engram=tiny_engram_config()))
    groups, splits = muon_groups(model)
    attention, engram = model.layers["0"].self_attn, model.layers["1"].engram

    # The fused projections declare one block per head, per group and per output of Engram's wkv,
    # covering the rows exactly.
    blocks = {
        attention.wq_b.weight: (attention.head_dim, attention.num_heads),
        attention.wo_a.weight: (attention.wo_a.out_features // attention.num_groups, attention.num_groups),
        engram.wkv.weight: (engram.hidden_size, engram.hc_mult + 1),
    }
    for parameter, (rows, count) in blocks.items():
        assert splits[parameter] == (rows,) * count
        assert sum(splits[parameter]) == parameter.shape[0]
        assert "algorithm" not in groups[id(parameter)]

    # The table is a lookup and the two gains scale channel by channel: AdamW, as the embeddings.
    for parameter in (engram.embed.weight, engram.q_weight, engram.k_weight):
        assert parameter.ndim == 2
        assert groups[id(parameter)].get("algorithm") == "adamw"

    # The routed experts keep their expert counts: w1 and w3 are fused.
    assert groups[id(model.get_parameter("layers.0.mlp.experts.fused_w1w3.weight"))]["num_experts"] == 8
    assert groups[id(model.get_parameter("layers.0.mlp.experts.fused_w2.weight"))]["num_experts"] == 4

    # Every trainable parameter is in a group.
    assert len(groups) == len(list(model.trainable_parameters()))


def test_muon_can_take_automodels_conventions():
    # The DeepSeek-V4.1 example sets AutoModel's Muon conventions. With them the groups are the ones
    # its alignment with AutoModel compared: every fused projection whole, one matrix per expert for
    # the fused gate and up, every group clipped, and no decay on the embedding and the head.
    model = build(tiny_config(vocab_size=9, engram=tiny_engram_config()))
    conventions = {
        "split_fused_projections": False,
        "moe_gate_up_joint": True,
        "embed_weight_decay": 0.0,
        "lm_head_weight_decay": 0.0,
        "clip_grad_mode": "all",
    }
    with patch("xtuner.v1.config.optim.Muon") as muon_cls, patch("xtuner.v1.config.optim.dist"):
        MuonConfig(**conventions).build(model)
    groups = {id(p): group for group in muon_cls.call_args.args[0] for p in group["params"]}

    # Whole fused projections: nothing is told to keep blocks apart, and they stay ordinary matrices.
    assert muon_cls.call_args.kwargs["muon_split_sizes"] == {}
    attention = model.layers["0"].self_attn
    assert "num_experts" not in groups[id(attention.wq_b.weight)]
    assert groups[id(attention.wq_b.weight)]["clip_grad"] is True

    # Gate and up form one matrix per expert: the count is the number of routed experts, not twice it.
    assert groups[id(model.get_parameter("layers.0.mlp.experts.fused_w1w3.weight"))]["num_experts"] == 4

    # The embedding and the head are not decayed.
    assert groups[id(model.embed_tokens.weight)]["weight_decay"] == 0.0
    assert groups[id(model.lm_head.weight)]["weight_decay"] == 0.0


def test_activation_checkpointing_keeps_outputs_and_gradients_bitwise():
    eager = build()
    checkpointed = build()
    checkpointed.load_state_dict(eager.state_dict())
    with torch_moe_path():
        out_eager, kv_eager, grads_eager = run_two_layers(eager)
        out_ckpt, kv_ckpt, grads_ckpt = run_two_layers(checkpointed, checkpointed=("2", "3"))
    assert torch.equal(out_eager, out_ckpt)
    assert torch.equal(kv_eager, kv_ckpt)
    assert grads_ckpt.keys() == grads_eager.keys()
    trainable = 0
    for name, grad_eager in grads_eager.items():
        assert (grads_ckpt[name] is None) == (grad_eager is None), name
        if grad_eager is not None:
            assert torch.equal(grad_eager, grads_ckpt[name]), name
            trainable += 1
    # Every trainable parameter of the two layers gets its gradient, across the checkpoint boundary and
    # through the CSA² state: the compressor of the Full layer gets gradient from the Reuse layer.
    assert trainable == sum(
        parameter.requires_grad for layer in ("2", "3") for parameter in eager.layers[layer].parameters()
    )
    assert float(grads_ckpt["layers.2.self_attn.compressor.wkv.weight"].abs().sum()) > 0


def test_intra_layer_micro_batches_match_single_batch_logits_and_expert_counts():
    # 验证 Domino 微批走 MoE 内建栈循环，逐微批对齐/恢复原行后 logits、专家计数与逐批运行一致
    torch.manual_seed(0)
    model = build(tiny_config(return_router_results=True))
    _, ids_a = seq_ctx(sequence=8, seed=3)
    _, ids_b = seq_ctx(sequence=8, seed=4)
    # Same caller length 8; the misaligned row re-lays out to a different stack length than the aligned one.
    ctx_a = packed_row(ids_a, [3, 5])
    ctx_b = packed_row(ids_b, [4, 4])

    def data(ctx, ids):
        labels = torch.where(ctx.mask[0, 1:] & ctx.mask[0, :-1], ids[0, 1:], -100)
        labels = torch.cat((labels, torch.full((1,), -100, dtype=torch.long)))
        return {"seq_ctx": ctx, "shifted_labels": labels.view(1, -1)}

    def lm_ctx(d):
        return {"lm": model.config.lm_loss_cfg.build(d, sp_mesh=None, device="cpu")}

    with torch_moe_path():
        single_a = model(ctx_a, lm_ctx(data(ctx_a, ids_a)))
        single_b = model(ctx_b, lm_ctx(data(ctx_b, ids_b)))
        loss_ctx_list = [lm_ctx(data(ctx_a, ids_a)), lm_ctx(data(ctx_b, ids_b))]
        domino = model([ctx_a, ctx_b], loss_ctx_list)

    assert domino.logits.shape == (16, 64)
    torch.testing.assert_close(domino.logits[:8], single_a.logits.reshape(-1, 64), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(domino.logits[8:], single_b.logits.reshape(-1, 64), rtol=1e-4, atol=1e-5)
    assert domino.router_logits is not None and "layer0" in domino.router_logits
    torch.testing.assert_close(
        domino.tokens_per_expert_global,
        single_a.tokens_per_expert_global + single_b.tokens_per_expert_global,
        rtol=0,
        atol=0,
    )
    domino.loss.backward()
    fn_grad = model.get_parameter("layers.2.attn_hc.fn").grad
    assert fn_grad is not None and torch.isfinite(fn_grad).all()


@pytest.mark.gpu
@needs_gpu
def test_production_domino_micro_batches_on_gpu():
    # 验证 GPU 生产专家路径下 Domino 微批经 MoE 内建微批栈与 DecoderLayer list 分支前反向正确
    torch.manual_seed(0)
    model = build(device="cuda")
    cast_like_fsdp(model)
    _, ids_a = seq_ctx(sequence=8, seed=5, device="cuda")
    _, ids_b = seq_ctx(sequence=8, seed=6, device="cuda")
    ctx_a = packed_row(ids_a, [3, 5]).to("cuda")
    ctx_b = packed_row(ids_b, [4, 4]).to("cuda")

    def data(ctx, ids):
        labels = torch.where(ctx.mask[0, 1:] & ctx.mask[0, :-1], ids[0, 1:], -100)
        labels = torch.cat((labels, torch.full((1,), -100, dtype=torch.long, device="cuda")))
        return {"seq_ctx": ctx, "shifted_labels": labels.view(1, -1)}

    def lm_ctx(d):
        return {"lm": model.config.lm_loss_cfg.build(d, sp_mesh=None, device="cuda")}

    single_a = model(ctx_a, lm_ctx(data(ctx_a, ids_a)))
    single_b = model(ctx_b, lm_ctx(data(ctx_b, ids_b)))
    loss_ctx_list = [lm_ctx(data(ctx_a, ids_a)), lm_ctx(data(ctx_b, ids_b))]
    domino = model([ctx_a, ctx_b], loss_ctx_list)

    torch.testing.assert_close(
        domino.logits.reshape(-1, 64)[:8], single_a.logits.reshape(-1, 64), rtol=2e-2, atol=1e-2
    )
    torch.testing.assert_close(
        domino.logits.reshape(-1, 64)[8:], single_b.logits.reshape(-1, 64), rtol=2e-2, atol=1e-2
    )
    torch.testing.assert_close(
        domino.tokens_per_expert_global,
        single_a.tokens_per_expert_global + single_b.tokens_per_expert_global,
        rtol=0,
        atol=0,
    )
    domino.loss.backward()
    fn_grad = model.get_parameter("layers.2.attn_hc.fn").grad
    assert fn_grad is not None and bool(torch.isfinite(fn_grad).all()) and float(fn_grad.abs().sum()) > 0


def test_reentrant_ac_preserves_stack_carry_and_csa2_kv_gradients():
    # 验证整条主干经 StackHooks 传递 pre_mix/CSA² KV 时，重入 AC 与 eager 的 logits 和全部可训练梯度一致
    torch.manual_seed(0)
    eager = build()
    checkpointed = build()
    checkpointed.load_state_dict(eager.state_dict())
    for index in checkpointed.layers:
        checkpointed.layers[index] = apply_activation_checkpointing(checkpointed.layers[index])
    _, ids = seq_ctx(sequence=11, seed=7)
    ctx = packed_row(ids, [3, 5], padding=3)  # compression alignment and tail padding across all six layers

    with torch_moe_path():
        out_eager = eager(ctx, None)
        cross_entropy(out_eager.logits, ids).backward()
        out_ckpt = checkpointed(ctx, None)
        cross_entropy(out_ckpt.logits, ids).backward()

    torch.testing.assert_close(out_ckpt.logits, out_eager.logits, rtol=0, atol=0)
    compared = 0
    for name, param in eager.named_parameters():
        if not param.requires_grad:
            continue
        grad_ckpt = checkpointed.get_parameter(name).grad
        assert grad_ckpt is not None, name
        torch.testing.assert_close(grad_ckpt, param.grad, rtol=1e-5, atol=1e-7)
        compared += 1
    assert compared > 0
    # Reuse-layer losses reach back through checkpoints into layer 2's compressor KV and mHC coefficients.
    kv_grad = checkpointed.get_parameter("layers.2.self_attn.compressor.wkv.weight").grad
    assert kv_grad is not None and float(kv_grad.abs().sum()) > 0


# --------------------------------------------------------------------------- expert parallelism (CPU, two processes)


def _run_with_replicated_parameters(rank, world_size, store, output):
    """One process of two: every non-expert parameter replicated on the mesh, as expert parallelism
    has it, and plain activations all the way."""

    import torch.distributed as dist
    import torch.nn as nn
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import DTensor, Replicate, distribute_tensor

    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        torch.manual_seed(0)
        model = build(tiny_config(vocab_size=9, engram=tiny_engram_config()))
        for name, parameter in list(model.named_parameters()):
            if ".experts." in name:  # the expert parameters are sharded and belong to the dispatcher
                continue
            module_name, leaf = name.rsplit(".", 1)
            module = model.get_submodule(module_name)
            module.register_parameter(
                leaf,
                nn.Parameter(
                    distribute_tensor(parameter.data, mesh, [Replicate()]), requires_grad=parameter.requires_grad
                ),
            )
        ctx, ids = seq_ctx(vocab_size=9)
        with torch_moe_path():
            logits = model(ctx, None).logits
            loss = cross_entropy(logits, ids)
        assert type(logits) is torch.Tensor and bool(torch.isfinite(logits).all())
        loss.backward()
        gradients = {
            name: parameter.grad
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and ".experts." not in name
        }
        plain = [name for name, grad in gradients.items() if not isinstance(grad, DTensor)]
        missing = [
            name
            for name, parameter in model.named_parameters()
            if parameter.requires_grad and ".experts." not in name and parameter.grad is None
        ]
        assert gradients and not plain and not missing, (plain, missing)
        not_finite = [name for name, grad in gradients.items() if not bool(torch.isfinite(grad.to_local()).all())]
        assert not not_finite, not_finite
        if rank == 0:
            with open(output, "w") as file:
                file.write(f"{len(gradients)} replicated parameters differentiated")
    finally:
        dist.destroy_process_group()


def test_plain_activations_run_with_replicated_parameters(tmp_path):
    """Under expert parallelism XTuner replicates the non-expert parameters on
    its mesh and keeps the activations plain.

    Every module of this model has to take a plain activation with such a weight:
    ``nn.Linear`` does not, XTuner's linear layer does.
    """
    import subprocess
    import sys

    world_size = 2
    store, output = tmp_path / "store", tmp_path / "output"
    # Each process is a fresh interpreter: a process forked after earlier tests already used torch's
    # threads can be left waiting on one of their locks.
    repo_root = str(Path(__file__).resolve().parents[3])
    worker_env = {**os.environ, "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")}
    processes = [
        subprocess.Popen(
            [sys.executable, __file__, str(rank), str(world_size), str(store), str(output)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=worker_env,
        )
        for rank in range(world_size)
    ]
    try:
        outcomes = [process.communicate(timeout=240)[1] for process in processes]
    except subprocess.TimeoutExpired:
        for process in processes:
            process.kill()
        raise
    assert [process.returncode for process in processes] == [0] * world_size, outcomes
    trainable = build(tiny_config(vocab_size=9, engram=tiny_engram_config())).named_parameters()
    expected = sum(parameter.requires_grad and ".experts." not in name for name, parameter in trainable)
    assert output.read_text() == f"{expected} replicated parameters differentiated"


def _run_dispatcher_selection(rank, world_size, store, output):
    """One process of two: build backbones through public ``build()`` on two-rank CPU Gloo and inspect dispatchers."""
    import torch.distributed as dist
    from mmengine.utils import is_installed

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world_size)
    try:
        # TorchAll2AllDispatcher builds a fixed CUDA expert-id table and MoE.__init__ creates CUDA streams;
        # keep both on CPU so the real public build path runs on a CPU-only worker.
        real_tensor = torch.tensor

        def cpu_tensor(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return real_tensor(*args, **kwargs)

        with patch("torch.cuda.Stream"), patch("torch.tensor", side_effect=cpu_tensor):
            default_model = tiny_config(num_hidden_layers=1, ep_size=2, dispatcher=None).build()
            default = default_model.layers["0"].dispatcher
            assert type(default) is TorchAll2AllDispatcher, type(default)
            assert default._router_weight_in_activation is True
            assert default_model.ep_mesh is not None and default_model.ep_mesh.size() == 2

            all2all = tiny_config(num_hidden_layers=1, ep_size=2, dispatcher="all2all").build().layers["0"].dispatcher
            assert isinstance(all2all, TorchAll2AllDispatcher)
            assert all2all._router_weight_in_activation is True

            if is_installed("deep_ep"):
                from xtuner.v1.module_core.dispatcher.deepep import DeepEPDispatcher

                assert not isinstance(default, DeepEPDispatcher)
                deepep = (
                    tiny_config(num_hidden_layers=1, ep_size=2, dispatcher="deepep").build().layers["0"].dispatcher
                )
                assert isinstance(deepep, DeepEPDispatcher)
                assert deepep._router_weight_in_activation is True

            # Without expert parallelism the unset default stays Naive.
            naive = tiny_config(num_hidden_layers=1, ep_size=1, dispatcher=None).build().layers["0"].dispatcher
            assert isinstance(naive, NaiveDispatcher)
            assert naive._router_weight_in_activation is True

            # DeepSeek-V4.1 routes without groups, so public build() rejects opt-in AGRS on its ungrouped router.
            with pytest.raises(AssertionError, match="AGRS dispatcher requires grouped router"):
                tiny_config(num_hidden_layers=1, ep_size=2, dispatcher="agrs").build()

        dist.barrier()
        if rank == 0:
            with open(output, "w") as file:
                file.write("public build() dispatcher selection and RWA verified")
    finally:
        dist.destroy_process_group()


def test_expert_parallelism_dispatches_with_all2all_by_default(tmp_path):
    # 验证公开 build() 在 ep_size > 1 时 dispatcher=None 默认构建 TorchAll2AllDispatcher（router_weight_in_activation=True），
    # 不再默认切到 DeepEP；显式 "all2all" 与（已安装 deep_ep 时的）"deepep" 原样传给各层，ep_size=1 默认 Naive，
    # 而 "agrs" 因 DeepSeek-V4.1 非分组 router 在公开 build() 中触发 AssertionError。
    # 示例:
    #   ep_size=2, dispatcher=None   -> TorchAll2AllDispatcher (改前为 DeepEPDispatcher)
    #   ep_size=2, dispatcher="agrs" -> AssertionError (AGRS requires grouped router)
    import subprocess
    import sys

    world_size = 2
    store, output = tmp_path / "dispatcher_store", tmp_path / "dispatcher_output"
    repo_root = str(Path(__file__).resolve().parents[3])
    worker_env = {**os.environ, "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":")}
    processes = [
        subprocess.Popen(
            [sys.executable, __file__, "dispatcher", str(rank), str(world_size), str(store), str(output)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=worker_env,
        )
        for rank in range(world_size)
    ]
    try:
        outcomes = [process.communicate(timeout=240)[1] for process in processes]
    except subprocess.TimeoutExpired:
        for process in processes:
            process.kill()
        raise
    assert [process.returncode for process in processes] == [0] * world_size, outcomes
    assert output.read_text() == "public build() dispatcher selection and RWA verified"


if __name__ == "__main__":
    # A process of the tests above: `python test_deepseek_v41_moe.py RANK WORLD_SIZE STORE OUTPUT`
    # or `python test_deepseek_v41_moe.py dispatcher RANK WORLD_SIZE STORE OUTPUT`.
    if len(sys.argv) == 5:
        _run_with_replicated_parameters(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif len(sys.argv) == 6 and sys.argv[1] == "dispatcher":
        _run_dispatcher_selection(int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5])

# --------------------------------------------------------------------------- checkpoint keys (CPU)


def test_hf_keys_follow_the_released_names():
    model = build(tiny_config(vocab_size=9, engram=tiny_engram_config()))
    hf_keys = [key for name in model.state_dict() for key in model.to_hf_key_list(name)]
    assert len(hf_keys) == len(set(hf_keys)), "two XTuner tensors map to the same checkpoint key"
    keys = set(hf_keys)
    for expected in (
        "embed.weight",
        "norm.weight",
        "head.weight",
        "layers.2.attn_norm.weight",
        "layers.2.ffn_norm.weight",
        "layers.2.hc_attn_fn",
        "layers.2.hc_ffn_scale",
        "layers.2.attn.attn_sink",
        "layers.2.attn.wq_a.weight",
        "layers.2.attn.q_norm.weight",
        "layers.2.attn.wo_a.weight",
        "layers.2.attn.compressor.wkv.weight",
        "layers.2.attn.compressor.wgate.weight",
        "layers.2.attn.compressor.norm.weight",
        "layers.2.attn.indexer.wq_b.weight",
        "layers.2.attn.indexer.weights_proj.weight",
        "layers.2.attn.indexer.wk.weight",
        "layers.2.attn.indexer.k_norm.weight",
        "layers.2.ffn.gate.weight",
        "layers.2.ffn.gate.bias",
        "layers.2.ffn.shared_experts.w1.weight",
        "layers.2.ffn.shared_experts.w3.weight",
        "layers.2.ffn.shared_experts.w2.weight",
        "layers.2.ffn.experts.0.w1.weight",
        "layers.2.ffn.experts.3.w2.weight",
        "layers.1.engram.embed.weight",
        "layers.1.engram.wkv.weight",
        "layers.1.engram.q_weight",
        "layers.1.engram.k_weight",
    ):
        assert expected in keys, expected
    # A Reuse layer publishes no main KV and owns no indexer.
    assert "layers.3.attn.compressor.wkv.weight" not in keys
    assert "layers.3.attn.indexer.wq_b.weight" not in keys
    # A Reindex layer owns an indexer but no compressor, and reuses the keys of layer 4.
    assert "layers.5.attn.indexer.wq_b.weight" in keys
    assert "layers.5.attn.compressor.wkv.weight" not in keys
    assert "layers.5.attn.indexer.wk.weight" not in keys
    fused = model.to_hf_key_list("layers.2.mlp.experts.fused_w1w3.weight")
    assert fused[:4] == [
        "layers.2.ffn.experts.0.w1.weight",
        "layers.2.ffn.experts.0.w3.weight",
        "layers.2.ffn.experts.1.w1.weight",
        "layers.2.ffn.experts.1.w3.weight",
    ]
    assert model.to_hf_key_list("layers.2.mlp.experts.fused_w2.weight") == [
        f"layers.2.ffn.experts.{expert}.w2.weight" for expert in range(4)
    ]
    assert model.to_hf_key_list("layers.2.mlp.shared_experts.gate_proj.weight") == [
        "layers.2.ffn.shared_experts.w1.weight"
    ]
    assert model.to_hf_key_list("layers.2.mlp.shared_experts.up_proj.weight") == [
        "layers.2.ffn.shared_experts.w3.weight"
    ]
    assert model.to_hf_key_list("layers.2.mlp.shared_experts.down_proj.weight") == [
        "layers.2.ffn.shared_experts.w2.weight"
    ]


def test_from_hf_reads_the_released_config_without_transformers(tmp_path):
    parsed = get_model_config_from_hf(released_config(tmp_path))
    expected = tiny_config()
    assert parsed.attention == expected.attention
    assert parsed.hc == expected.hc and parsed.engram is None
    assert parsed.router.router_scaling_factor == 1.5 and parsed.router.router_bias_update_speed == 0.0
    assert parsed.balancing_loss_cfg is None and parsed.mtp_config is None
    assert parsed.moe_act_fn_cfg.clip_limit == 10.0 and parsed.swiglu_limit == 10.0
    with pytest.raises(ValueError, match="sqrtsoftplus"):
        DeepseekV41Config.from_hf(released_config(tmp_path / "softmax", scoring_func="softmax"))
    # The router groups and the dense prefix are read from the checkpoint; the release has neither.
    grouped = released_config(tmp_path / "grouped")
    raw = json.loads((grouped / "config.json").read_text())
    raw["text_config"].update(n_group=4, topk_group=2, first_k_dense_replace=1, hidden_factor=0.5)
    (grouped / "config.json").write_text(json.dumps(raw))
    parsed = DeepseekV41Config.from_hf(grouped)
    assert parsed.hidden_factor == 0.5 and parsed.router.n_group == 4 and parsed.first_k_dense_replace == 1
    with pytest.raises(NotImplementedError, match="first_k_dense_replace"):
        parsed.build()
    raw["text_config"]["first_k_dense_replace"] = 0
    (grouped / "config.json").write_text(json.dumps(raw))
    with pytest.raises(NotImplementedError, match="n_group"):
        DeepseekV41Config.from_hf(grouped).build()
    # The rotation is validated: a rope type CSA² does not implement is refused when the file is read.
    linear = released_config(tmp_path / "linear")
    raw = json.loads((linear / "config.json").read_text())
    raw["text_config"]["rope_scaling"] = {"rope_type": "linear", "factor": 2}
    (linear / "config.json").write_text(json.dumps(raw))
    with pytest.raises(NotImplementedError, match="YaRN only"):
        DeepseekV41Config.from_hf(linear)
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v3"}))
    with pytest.raises(ValueError, match="Not a DeepSeek-V4.1 checkpoint"):
        DeepseekV41Config.from_hf(tmp_path)


# --------------------------------------------------------------------------- production expert path (GPU)


# The tolerance the released-weights test holds the same plain loop against, on the real weights.
ROUTED_EXPERTS_MAX_RELATIVE_L2 = 3e-2


@pytest.mark.gpu
@needs_gpu
def test_production_expert_path_forward_backward_and_step():
    torch.manual_seed(0)
    model = build(device="cuda")
    cast_like_fsdp(model)  # the expert kernels run in BF16; FP32-pinned tensors stay FP32
    ctx, ids = seq_ctx(device="cuda")
    with routed_expert_records(model) as records:
        logits = model(ctx, None).logits
    assert logits.shape == (1, 12, 64) and logits.dtype == torch.float32
    assert bool(torch.isfinite(logits).all())
    # Every layer, what dispatch, grouped GEMM, the activation with the routing weight and the
    # combine produced against the plain FP32 loop, on what the router saw: only the rounding to
    # BF16 of the production path separates the two. The CPU stand-in never runs these kernels, so
    # this is the check of the path a GPU trains with.
    assert len(records) == len(model.layers)
    for index, layer in enumerate(model.layers.values()):
        hidden_states, router_results, combined = records[index]
        plain = plain_routed_experts(layer, hidden_states, router_results)
        combined = combined.reshape(-1, combined.shape[-1]).float()
        relative = (combined - plain).flatten(1).norm(dim=-1) / plain.flatten(1).norm(dim=-1).clamp_min(1e-12)
        assert float(relative.max()) <= ROUTED_EXPERTS_MAX_RELATIVE_L2, (
            f"layer {index}: routed experts against the plain loop"
        )
    loss = cross_entropy(logits, ids)
    loss.backward()
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            assert parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()), name
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    optimizer.step()
    optimizer.zero_grad()
    assert float(cross_entropy(model(ctx, None).logits, ids)) < float(loss)


@pytest.mark.gpu
@needs_gpu
def test_production_expert_path_with_activation_checkpointing():
    model = build(device="cuda")
    cast_like_fsdp(model)
    for index in ("2", "3"):
        model.layers[index] = apply_activation_checkpointing(model.layers[index])
    ctx, ids = seq_ctx(device="cuda", seed=4)
    loss = cross_entropy(model(ctx, None).logits, ids)
    loss.backward()
    assert bool(torch.isfinite(loss))
    assert float(model.layers["2"].self_attn.compressor.wkv.weight.grad.abs().sum()) > 0


@pytest.mark.gpu
@needs_gpu
def test_save_and_reload_round_trip_within_the_saved_dtype(tmp_path):
    torch.manual_seed(0)
    source = released_config(tmp_path / "source")
    target = tmp_path / "saved"
    model = build(device="cuda")
    model.set_hf(source)  # `save_hf` copies the released non-weight files from the source
    model.save_hf(target)
    assert (target / "config.json").is_file()
    reloaded = build()
    _, unloaded, missing = reloaded.from_hf(target, strict=True)
    assert not unloaded and not missing
    rounded, exact = 0, 0
    for name, tensor in model.state_dict().items():
        other = reloaded.state_dict()[name].to(tensor.device)
        if torch.equal(tensor, other):
            exact += 1
        else:
            # A tensor that is not stored in FP32 comes back rounded to BF16.
            assert torch.equal(tensor.to(torch.bfloat16), other), name
            rounded += 1
    assert rounded + exact == len(model.state_dict()) and exact > 0


def test_deepseek_v41_default_compile_cfg_and_dynamic_marks(monkeypatch):
    # 验证 DeepSeek-V4.1 的 6 区域编译白名单（含 MoEMLP.forward 纠偏）、SinglePassHC 同步目标、
    # VL compile_cfg=False/True/None 覆盖传播以及弱动态维标记（maybe_mark_dynamic）。
    from xtuner.v1.model.deepseek_v41.config import (
        DeepseekV41AlignerConfig,
        DeepseekV41BaseConfig,
        DeepseekV41VisionConfig,
    )
    from xtuner.v1.model.deepseek_v41.engram import _engram_gate
    from xtuner.v1.model.deepseek_v41.text import DEEPSEEK_V41_COMPILE_CFG, DeepseekV41
    from xtuner.v1.module.residual.hyper_connection import SinglePassHC, hc_collapse

    captured = {}

    def _capture(self, compile_cfg):
        captured.update(compile_cfg)

    monkeypatch.setattr(DeepseekV41, "_maybe_enable_compile", _capture)
    with patch("torch.cuda.Stream"):
        model = tiny_config(compile_cfg=True).build()
    expected = {
        "xtuner.v1.module_core.grouped_linear.moe_block.MoEBlock.forward",
        "xtuner.v1.module_core.decoder_layer.moe_components.MoEMLP.forward",
        "xtuner.v1.module_core.decoder_layer.moe_ffn.MoEFFN._combine_epilogue",
        "xtuner.v1.module.residual.hyper_connection.hc_collapse",
        "xtuner.v1.model.deepseek_v41.engram._engram_gate",
        "xtuner.v1.model.deepseek_v41.csa2.compressor.CSA2Compressor.pool",
    }
    assert set(DEEPSEEK_V41_COMPILE_CFG) == expected
    assert set(model.default_compile_cfg) == expected
    assert set(captured) == expected
    assert all(option.get("fullgraph") is True for option in DEEPSEEK_V41_COMPILE_CFG.values())
    for dynamic_key in (
        "xtuner.v1.module.residual.hyper_connection.hc_collapse",
        "xtuner.v1.model.deepseek_v41.engram._engram_gate",
        "xtuner.v1.model.deepseek_v41.csa2.compressor.CSA2Compressor.pool",
    ):
        assert DEEPSEEK_V41_COMPILE_CFG[dynamic_key].get("dynamic") is True

    # SinglePassHC 默认编译目标已将 _single_pass_hc_pre 替换为 hc_collapse
    hc_targets = SinglePassHC(16).default_compile_targets()
    assert hc_collapse in hc_targets and hc_targets[hc_collapse] == {"fullgraph": True, "dynamic": True}

    # VL 组合配置：text_config.compile_cfg=False、顶层 compile_cfg=False（透传至 text_config=None 副本）与 compile_cfg=True/None
    vision_off = DeepseekV41VisionConfig(
        num_hidden_layers=1,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=32,
        patch_size=7,
        attn_impl="eager_attention",
        fully_shard=False,
        compile_cfg=False,
    )
    proj_cfg = DeepseekV41AlignerConfig(vision_hidden_size=16, out_hidden_size=16, fully_shard=False)
    vl_cfg_off = DeepseekV41BaseConfig(
        text_config=tiny_config(compile_cfg=False),
        vision_config=vision_off,
        projector_config=proj_cfg,
    )
    with patch("torch.cuda.Stream"):
        vl_model_off = vl_cfg_off.build()
    assert vl_model_off.default_compile_cfg == {}
    assert vl_model_off.compile_cfg == {}

    # 顶层 VL 显式 compile_cfg=False 时透传到 text_config 副本（不修改调用方原始 text_config），彻底关闭语言塔编译
    orig_text_none = tiny_config(compile_cfg=None)
    vl_cfg_top_off = DeepseekV41BaseConfig(
        compile_cfg=False,
        text_config=orig_text_none,
        vision_config=vision_off,
        projector_config=proj_cfg,
    )
    assert orig_text_none.compile_cfg is None
    assert vl_cfg_top_off.text_config.compile_cfg is False
    captured.clear()
    with patch("torch.cuda.Stream"):
        vl_model_top_off = vl_cfg_top_off.build()
    assert captured == {}
    assert vl_model_top_off.language_model.compile_cfg == {}
    assert vl_model_top_off.compile_cfg == {}

    try:
        vl_cfg_on = DeepseekV41BaseConfig(
            text_config=tiny_config(compile_cfg=True),
            vision_config=vision_off,
            projector_config=proj_cfg,
        )
        with patch("torch.cuda.Stream"):
            vl_model_on = vl_cfg_on.build()
        assert set(vl_model_on.compile_cfg) == expected

        vl_cfg_default = DeepseekV41BaseConfig(
            compile_cfg=None,
            text_config=tiny_config(compile_cfg=None),
            vision_config=vision_off,
            projector_config=proj_cfg,
        )
        with patch("torch.cuda.Stream"):
            vl_model_default = vl_cfg_default.build()
        assert set(vl_model_default.compile_cfg) == expected
    finally:
        # 还原全局 @maybe_compile 包装，避免跨用例污染
        hc_collapse.disable_compile()
        _engram_gate.disable_compile()

    # 弱动态标记 _mark_dynamic 与 before_stack 均走 maybe_mark_dynamic，避免单文档特化触发 ConstraintViolationError
    md_calls: list[tuple[tuple[int, ...], int]] = []
    orig_maybe_md = torch._dynamo.maybe_mark_dynamic

    def _record_maybe_md(tensor: torch.Tensor, dim: int, **kwargs):
        md_calls.append((tuple(tensor.shape), dim))
        return orig_maybe_md(tensor, dim, **kwargs)

    monkeypatch.setattr(torch._dynamo, "maybe_mark_dynamic", _record_maybe_md)
    ctx = SimpleNamespace(
        cu_seq_lens_q=torch.tensor([0, 4, 8], dtype=torch.int32),
        cu_seq_lens_k=torch.tensor([0, 8], dtype=torch.int32),
        cu_seq_lens_q_cpu=None,
    )
    model._mark_dynamic(ctx, dim=0)
    assert torch.equal(ctx.cu_seq_lens_q, torch.tensor([0, 4, 8], dtype=torch.int32))
    assert md_calls == [((3,), 0), ((2,), 0)]

    md_calls.clear()
    seq_ctx_obj, _ = seq_ctx(sequence=8)
    hidden = torch.randn(1, 8, 16)
    streams, _, _ = model.stack_hooks.before_stack(hidden, seq_ctx_obj)
    assert (tuple(streams.shape), 1) in md_calls


def test_glm53_default_compile_cfg_builds_cleanly():
    # GLM-5.3 注册共享 mhc.hc_pre 为 fullgraph=True；SinglePassHC 改动不得影响共享 mhc.hc_pre 的 @maybe_compile 包装。
    from xtuner.v1.model.glm53.nope_dsa_mla import NoPEDSAMLAConfig
    from xtuner.v1.model.glm53.text import Glm53TextMoEConfig
    from xtuner.v1.model_core.compile_resolver import clear_compiled_method_cache
    from xtuner.v1.module.residual.mhc import MHCConfig, _hc_post_eager, hc_pre

    config = Glm53TextMoEConfig(
        compile_cfg=True,
        vocab_size=64,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=1,
        hf_eos_token_id=[1],
        num_hidden_layers=4,
        first_k_dense_replace=1,
        hidden_size=64,
        intermediate_size=64,
        moe_intermediate_size=64,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        attention=NoPEDSAMLAConfig(
            num_attention_heads=4,
            head_dim=16,
            kv_lora_rank=24,
            q_lora_rank=16,
            qk_rope_head_dim=0,
            qk_nope_head_dim=8,
            v_head_dim=8,
            index_topk=4,
            index_head_dim=8,
            index_n_heads=2,
            index_kpool=2,
            sparse_mla_backend="torch",
            indexer_backend="torch",
        ),
        router=NoAuxRouterConfig(
            n_group=1, topk_group=1, scoring_func="sigmoid", norm_topk_prob=True, router_scaling_factor=1.0
        ),
        mtp_config=None,
        balancing_loss_cfg=None,
        z_loss_cfg=None,
        mhc=MHCConfig(hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=4),
        glm53_layer_types=["deepseek_sparse_attention"] * 4,
    )
    try:
        with patch("torch.compile", lambda fn, **kwargs: fn), patch("torch.cuda.Stream"):
            model = config.build()
        assert type(model).__name__ == "Glm53TextMoE" and len(model.layers) == 4
    finally:
        # 还原 patched torch.compile 写入的方法缓存与全局 @maybe_compile 状态，避免影响后续测试
        clear_compiled_method_cache()
        hc_pre.disable_compile()
        _hc_post_eager.disable_compile()
