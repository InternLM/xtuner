# Copyright (c) OpenMMLab. All rights reserved.
"""CPU regressions for DeepSeek-V4.1 RL unblock seams (PR A).

Covered behavior:
- R3 ``rollout_routed_experts`` mapping for odd multi-document rows, ``SP>1`` stretches,
  uniform padding spread, and end-to-end ``DeepseekV41`` forward route replay.
- Online weight sync (``_weight_sync_params`` from live ``named_parameters``) skipping frozen
  row-sharded Engram tables, rejecting trainable row-sharded Engram tables, and refusing
  layer-wise ``iter_layer_batches`` for DeepSeek-V4.1.
- ``_stash_frozen_engram_tables`` keeping split frozen Engram ``Shard(0)`` DTensors untouched
  across ``to_device`` on both text ``DeepseekV41`` and VL compose
  ``DeepseekV41ForConditionalGeneration``.
- 512 MiB bucketing in ``reduce_replicated_grads`` and inactive-DSpark ``_should_recompute``.
- ``LogProbContext.chunk_mode`` supervised-token compaction equivalence and zero-FLOP early exit.
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from xtuner._testing.deepseek_v41_torch_moe import routed_expert_records, torch_moe_path
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss.rl_loss import LogProbConfig
from xtuner.v1.model import DeepseekV41Config
from xtuner.v1.model.base import reduce_replicated_grads
from xtuner.v1.model.compose.deepseek_v41 import (
    DeepseekV41AlignerConfig,
    DeepseekV41BaseConfig,
    DeepseekV41VisionConfig,
)
from xtuner.v1.module.attention.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.module.attention.csa2.sequence import (
    ShardAlignedRow,
    compression_aligned_row,
    uniform_padding_experts,
)
from xtuner.v1.module.decoder_layer.deepseek_v41.dspark import DeepseekV41DSparkConfig
from xtuner.v1.rl.utils.misc import gather_logprobs
from xtuner.v1.rl.weight_update.weight_iterator import WeightIterator


_TINY_V41_TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


def _row(lengths: list[int], padding: int = 0) -> SequenceContext:
    ids = torch.arange(sum(lengths) + padding).view(1, -1)
    segments = [*lengths[:-1], lengths[-1] + padding] if padding else list(lengths)
    cu_seq_lens = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
    return SequenceContext(
        input_ids=ids,
        cu_seq_lens_q=cu_seq_lens,
        cu_seq_lens_k=cu_seq_lens,
        cu_seq_lens_q_cpu=cu_seq_lens,
        max_length_q=max(segments),
        max_length_k=max(segments),
        num_padding=padding,
        device="cpu",
    )


def _tiny_v41_engram_config():
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast

    from xtuner.v1.module.decoder_layer.deepseek_v41.engram import EngramConfig, compressed_token_map

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(_TINY_V41_TOKENS, unk_token="[UNK]")), unk_token="[UNK]"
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


def _tiny_engram_v41_config(
    *,
    freeze_engram_tables: bool = False,
    with_dspark: bool = False,
    dspark_frozen: bool = False,
    return_router_results: bool = False,
):
    return DeepseekV41Config(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=2,
        eos_token_id=1,
        num_hidden_layers=6,
        hidden_size=16,
        intermediate_size=16,
        moe_intermediate_size=16,
        rms_norm_eps=1e-20,
        attention=CSA2Config(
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
            compress_ratios=[0, 0, 2, 2, 1, 1, 0, 0] if with_dspark else [0, 0, 2, 2, 1, 1],
            compress_rope_theta=160000.0,
            kv_source_layer_ids=[2, 4],
            index_source_layer_ids=[2, 4, 5],
            index_n_heads=2,
            index_head_dim=8,
            index_topk=2,
            candidate_source_layer_id=4,
            candidate_topk_blocks=2,
            candidate_block_size=2,
        ),
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        engram=_tiny_v41_engram_config(),
        freeze_engram_tables=freeze_engram_tables,
        dspark=(
            DeepseekV41DSparkConfig(num_layers=2, target_layer_ids=[4, 5], noise_token_id=3, frozen=dspark_frozen)
            if with_dspark
            else None
        ),
        return_router_results=return_router_results,
    )


def _build_tiny_v41(
    *,
    freeze_engram_tables: bool = False,
    with_dspark: bool = False,
    dspark_frozen: bool = False,
    return_router_results: bool = False,
):
    with patch("torch.cuda.Stream"):
        model = _tiny_engram_v41_config(
            freeze_engram_tables=freeze_engram_tables,
            with_dspark=with_dspark,
            dspark_frozen=dspark_frozen,
            return_router_results=return_router_results,
        ).build()
    model.to("cpu")
    model.init_weights()
    return model


def _weight_iterator(model):
    return WeightIterator(
        config=SimpleNamespace(update_weight_bucket_size_in_gb=1.0, model_cfg=None),
        engine=SimpleNamespace(model=model),
        rollout_info=SimpleNamespace(transport_type="ipc", backend="pytorch", ep=1),
        global_hf_keys_mapping_cache={},
    )


# ---------------------------------------------------------------------------
# 1. R3 mapped routed experts: odd multi-document rows, SP>1 stretches, replay
# ---------------------------------------------------------------------------
def test_aligned_row_map_routed_experts_odd_docs():
    n_experts, top_k = 384, 6
    ctx = _row([5, 8, 7])
    ctx.rollout_routed_experts = torch.zeros(1)
    layout = compression_aligned_row(ctx, alignment=2)
    assert layout is not None
    routed = torch.arange(20 * top_k, dtype=torch.long).reshape(20, top_k) % n_experts
    mapped = layout.map_routed_experts(routed, n_experts)
    assert mapped.shape == (layout.source.shape[1], top_k)
    kept = layout.source[0] >= 0
    assert torch.equal(mapped[kept], routed[layout.source[0][kept]])

    inserted = ~kept
    assert int(inserted.sum()) > 0
    positions = torch.arange(mapped.shape[0])
    slots = torch.arange(top_k)
    spread = (positions[:, None] * top_k + slots[None, :]) % n_experts
    assert torch.equal(mapped[inserted], spread[inserted])
    assert bool(((mapped >= 0) & (mapped < n_experts)).all())
    for experts_for_slot in spread[inserted].tolist():
        assert len(set(experts_for_slot)) == top_k


def test_shard_aligned_row_map_routed_experts():
    # A rank's stretch of 5 positions with one inserted alignment slot and two caller
    # padding tokens (including SP tail zero rows): positions 0 and 2 are real, 1/3/4 spread.
    top_k, n_experts, start = 6, 384, 10
    caller_padding = torch.tensor([False, False, True, True])
    inserted = torch.tensor([False, True, False, False, False])
    gather_index = torch.tensor([0, 0, 1, 2, 3])
    shard = ShardAlignedRow(
        maps=None,  # type: ignore[arg-type]
        start=start,
        length=5,
        capacity=5,
        num_padding=2,
        gather_index=gather_index,
        inserted=inserted,
        restore_index=torch.zeros(4, dtype=torch.long),
        caller_padding=caller_padding,
        row_index=torch.zeros(1, dtype=torch.long),
        sp_mesh=None,  # type: ignore[arg-type]
    )
    routed = (torch.arange(4 * top_k, dtype=torch.long).reshape(4, top_k) + 1) % n_experts
    routed[2:].zero_()  # matches SP tail-zero contract from routed_experts.py
    mapped = shard.map_routed_experts(routed, n_experts)
    assert mapped.shape == (5, top_k)
    assert torch.equal(mapped[0], routed[0])
    assert torch.equal(mapped[2], routed[1])
    positions = torch.arange(5) + start
    slots = torch.arange(top_k)
    spread = (positions[:, None] * top_k + slots[None, :]) % n_experts
    assert torch.equal(mapped[[1, 3, 4]], spread[[1, 3, 4]])


def test_uniform_padding_experts_spreads_over_all_ranks():
    spread = uniform_padding_experts(384, 6, 384, torch.device("cpu"), torch.long)
    assert spread.shape == (384, 6)
    counts = torch.bincount(spread.flatten(), minlength=384)
    assert bool((counts == 6).all())
    assert bool((spread[:, 0].unsqueeze(1) != spread[:, 1:]).all())


def test_deepseek_v41_forward_replays_odd_doc_routed_experts():
    torch.manual_seed(11)
    model = _build_tiny_v41(freeze_engram_tables=True, return_router_results=True)
    ctx = _row([5, 7])
    ctx.input_ids = torch.randint(0, 10, (1, 12), dtype=torch.long)
    num_layers = model.config.num_hidden_layers
    routed = torch.zeros(12, num_layers, 2, dtype=torch.uint16)
    for token_idx in range(12):
        for layer_idx in range(num_layers):
            first = (token_idx + layer_idx) % 4
            routed[token_idx, layer_idx, 0] = first
            routed[token_idx, layer_idx, 1] = (first + 1) % 4
    ctx.rollout_routed_experts = routed

    with torch_moe_path(), routed_expert_records(model) as records, torch.no_grad():
        output = model(ctx, None)
    assert output.router_logits is not None and output.router_logits["layer0"].shape == (1, 12, 4)
    # Row [5, 7] with alignment=2 inserts one padding slot at aligned index 5, then 7 tokens at 6..12,
    # plus 1 tail slot at aligned index 13 (total aligned width 14).
    for layer_idx in range(num_layers):
        _, router_results, _ = records[layer_idx]
        topk_ids = router_results["topk_ids"]
        assert topk_ids.shape == (14, 2)
        assert torch.equal(topk_ids[:5], routed[:5, layer_idx, :].long())
        assert torch.equal(topk_ids[6:13], routed[5:12, layer_idx, :].long())
        assert topk_ids[5].tolist() == [(5 * 2 + 0) % 4, (5 * 2 + 1) % 4]
        assert topk_ids[13].tolist() == [(13 * 2 + 0) % 4, (13 * 2 + 1) % 4]


# ---------------------------------------------------------------------------
# 2. WeightIterator & to_device: frozen Engram skipped/stashed; trainable fails
# ---------------------------------------------------------------------------
def test_deepseek_v41_weight_sync_skips_frozen_engram_and_rejects_trainable(tmp_path):
    frozen_model = _build_tiny_v41(freeze_engram_tables=True)
    table = frozen_model.layers["1"].engram.embed
    assert not table.weight.requires_grad
    exported_keys: set[str] = set()
    for batch in _weight_iterator(frozen_model).iter_hf_batches(final_update=True):
        state_dict = batch["state_dict"] if isinstance(batch, dict) else batch.state_dict
        exported_keys.update(state_dict.keys())
    assert "layers.1.engram.embed.weight" not in exported_keys
    assert {"layers.1.engram.q_weight", "layers.1.engram.k_weight", "layers.1.engram.wkv.weight"} <= exported_keys

    trainable_model = _build_tiny_v41(freeze_engram_tables=False)
    table = trainable_model.layers["1"].engram.embed
    assert table.weight.requires_grad
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
    try:
        table.shard_rows(init_device_mesh("cpu", (1,), mesh_dim_names=("ep",)))
        trainable_model.engram_tables_split = True
        assert isinstance(table.weight, DTensor) and table.weight.requires_grad
        with pytest.raises(NotImplementedError, match="trainable row-sharded Engram"):
            next(_weight_iterator(trainable_model).iter_hf_batches(final_update=True))
    finally:
        dist.destroy_process_group()


def test_weight_iterator_refuses_layer_batches_for_deepseek_v41():
    config = SimpleNamespace(model_type="deepseek_v41", float8_cfg=None)
    model = SimpleNamespace(config=config)
    iterator = WeightIterator(
        config=SimpleNamespace(update_weight_bucket_size_in_gb=1.0, model_cfg=None),
        engine=SimpleNamespace(model=model),
        rollout_info=SimpleNamespace(transport_type="ipc", backend="turbomind"),
        global_hf_keys_mapping_cache={},
    )
    with pytest.raises(NotImplementedError, match="layer-wise"):
        next(iterator.iter_layer_batches())


def test_deepseek_v41_and_compose_to_device_preserve_split_frozen_engram(tmp_path):
    text_model = _build_tiny_v41(freeze_engram_tables=True)
    compose_cfg = DeepseekV41BaseConfig(
        text_config=_tiny_engram_v41_config(freeze_engram_tables=True),
        vision_config=DeepseekV41VisionConfig(
            num_hidden_layers=1,
            hidden_size=16,
            num_attention_heads=2,
            intermediate_size=32,
            patch_size=7,
            attn_impl="eager_attention",
            fully_shard=False,
            compile_cfg=False,
        ),
        projector_config=DeepseekV41AlignerConfig(
            vision_hidden_size=16, out_hidden_size=16, fully_shard=False
        ),
    )
    with patch("torch.cuda.Stream"):
        compose_model = compose_cfg.build()

    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'engram_store'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("ep",))
        for model, language in ((text_model, text_model), (compose_model, compose_model.language_model)):
            table = language.layers["1"].engram.embed
            table.shard_rows(mesh)
            language.engram_tables_split = True
            model.to_empty(device="cpu")
            model.init_weights()
            weight = table.weight
            assert isinstance(weight, DTensor) and weight.placements == (Shard(0),)
            local_before = weight.to_local().clone()

            seen: dict[str, bool] = {}
            original_to = type(model).to

            def spy_to(self, *args, _orig=original_to, _w=weight, _seen=seen, **kwargs):
                _seen["table_present"] = any(id(parameter) == id(_w) for parameter in self.parameters())
                return _orig(self, *args, **kwargs)

            with patch.object(type(model), "to", spy_to):
                model.to_device("cpu")
            assert seen["table_present"] is False
            restored = language.layers["1"].engram.embed.weight
            assert restored is weight
            assert isinstance(restored, DTensor) and restored.placements == (Shard(0),)
            assert torch.equal(restored.to_local(), local_before)
    finally:
        dist.destroy_process_group()


# ---------------------------------------------------------------------------
# 3. Post-backward OOM guards: 512 MiB grad bucketing & inactive DSpark ckpt
# ---------------------------------------------------------------------------
def test_reduce_replicated_grads_buckets_large_gradients(tmp_path):
    # Three 200 MiB grads exceed the 512 MiB bucket ceiling (200+200 <= 512 < 600), so two
    # coalescing batches must run. Exercise real Replicate DTensors on a 1-rank Gloo mesh.
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'bucket_store'}", rank=0, world_size=1)
    try:
        mesh = init_device_mesh("cpu", (1,), mesh_dim_names=("dp",))
        params: list[tuple[str, torch.Tensor]] = []
        for i in range(3):
            dt = distribute_tensor(torch.zeros(4, dtype=torch.float32), mesh, [Replicate()])
            dt.grad = distribute_tensor(torch.full((4,), float(i + 1), dtype=torch.float32), mesh, [Replicate()])
            params.append((f"p{i}", dt))

        bucket_sizes: list[int] = []
        current_bucket: list[torch.Tensor] = []

        @contextmanager
        def spy_coalescing(group=None):
            current_bucket.clear()
            yield
            bucket_sizes.append(len(current_bucket))

        def spy_all_reduce(tensor, op, group=None):
            current_bucket.append(tensor)

        # 3 tensors * 4 elements * 50 MiB/elem = 200 MiB each -> buckets of [2, 1].
        with (
            patch.object(torch.Tensor, "element_size", return_value=50 * 1024**2),
            patch.object(dist, "_coalescing_manager", spy_coalescing),
            patch.object(dist, "all_reduce", spy_all_reduce),
        ):
            reduce_replicated_grads(params)

        assert bucket_sizes == [2, 1]
        for i, (_, p) in enumerate(params):
            assert p.grad is not None
            local_grad = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
            assert torch.allclose(local_grad, torch.full((4,), float(i + 1)))
    finally:
        dist.destroy_process_group()


def test_deepseek_v41_should_recompute_ignores_inactive_dspark_stages():
    inactive = _build_tiny_v41(freeze_engram_tables=True, with_dspark=True, dspark_frozen=True)
    inactive.fsdp_config = FSDPConfig(recompute_ratio=1.0, torch_compile=False)
    assert not inactive._dspark_training_enabled
    # With DSpark training disabled, the last backbone layer is the final active layer and must
    # not be recomputed; inactive MTP stages must also skip recomputation.
    assert inactive._should_recompute(inactive.config.num_hidden_layers - 1, None) is False
    assert inactive._should_recompute(0, None) is True
    assert inactive._should_recompute(None, 0) is False

    # Contrast: when DSpark training is active, the last backbone layer is recomputed and the last
    # draft stage becomes the final non-recomputed layer.
    active = _build_tiny_v41(freeze_engram_tables=True, with_dspark=True, dspark_frozen=False)
    active.fsdp_config = FSDPConfig(recompute_ratio=1.0, torch_compile=False)
    assert active._dspark_training_enabled
    assert active._should_recompute(active.config.num_hidden_layers - 1, None) is True
    assert active._should_recompute(None, 0) is True
    assert active._should_recompute(None, 1) is False


# ---------------------------------------------------------------------------
# 4. LogProbContext.chunk_mode supervised-token compaction
# ---------------------------------------------------------------------------
def test_logprob_context_chunk_mode_compaction():
    torch.manual_seed(0)
    hidden = torch.randn(1, 11, 8)
    weight = torch.randn(16, 8)
    labels = torch.randint(0, 16, (1, 11))
    labels[0, :5] = -100
    labels[0, 9:] = -100
    ctx = LogProbConfig(mode="chunk", chunk_size=4).build({"shifted_labels": labels}, device="cpu")
    assert ctx is not None
    logprobs, _ = ctx.forward(hidden, weight)

    expected = torch.zeros(1, 11)
    for begin in range(0, 11, 4):
        chunk_labels = labels[:, begin : begin + 4]
        logits = F.linear(hidden[:, begin : begin + 4], weight).float()
        chunk_logprobs = gather_logprobs(logits, chunk_labels)
        valid = chunk_labels != -100
        expected[0, begin : begin + 4] = torch.where(valid[0], chunk_logprobs[0], torch.zeros_like(chunk_logprobs[0]))
    assert torch.allclose(logprobs, expected, atol=1e-5, rtol=1e-4)
    assert bool((logprobs[labels == -100] == 0).all())

    all_ignored = torch.full((1, 11), -100, dtype=torch.long)
    empty_ctx = LogProbConfig(mode="chunk", chunk_size=4).build({"shifted_labels": all_ignored}, device="cpu")
    assert empty_ctx is not None
    with patch.object(F, "linear", side_effect=AssertionError("all-ignored shard must not run lm_head")):
        empty_logprobs, _ = empty_ctx.forward(hidden, weight)
    assert torch.equal(empty_logprobs, torch.zeros_like(empty_logprobs))
