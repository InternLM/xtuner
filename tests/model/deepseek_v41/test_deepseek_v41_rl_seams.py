# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 RL 关键接缝 CPU 回归测试（Stage 2 架构）。

- TestDeepseekV41RLRouteReplay
  - test_aligned_row_map_routed_experts_odd_docs
  - test_shard_aligned_row_map_routed_experts
  - test_uniform_padding_experts_spreads_over_all_ranks
  - test_deepseek_v41_forward_replays_odd_doc_routed_experts
- TestDeepseekV41RLWeightSyncAndOffload
  - test_deepseek_v41_weight_sync_skips_frozen_engram_and_rejects_trainable
  - test_weight_iterator_refuses_layer_batches_for_deepseek_v41
  - test_deepseek_v41_and_compose_to_device_preserve_split_frozen_engram
- TestDeepseekV41RLMemoryAndLogProbGuards
  - test_reduce_replicated_grads_buckets_large_gradients
  - test_deepseek_v41_fsdp_block_groups_ignores_inactive_dspark_stages
  - test_logprob_context_chunk_mode_compaction
"""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor

from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import routed_expert_records, torch_moe_path
from xtuner.v1.config import FSDPConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.loss.rl_loss import LogProbConfig
from xtuner.v1.model.core import reduce_replicated_grads
from xtuner.v1.model.deepseek_v41 import (
    DeepseekV41AlignerConfig,
    DeepseekV41BaseConfig,
    DeepseekV41Config,
    DeepseekV41DSparkConfig,
    DeepseekV41VisionConfig,
)
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.csa2.sequence import (
    ShardAlignedRow,
    compression_aligned_row,
    uniform_padding_experts,
)
from xtuner.v1.model.deepseek_v41.engram import EngramConfig, compressed_token_map
from xtuner.v1.ops.base import OpBackendConfig
from xtuner.v1.rl.utils.misc import gather_logprobs
from xtuner.v1.rl.weight_update.weight_iterator import WeightIterator
from xtuner.v1.utils.dist_utils import get_device_mesh


_TINY_V41_TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


def _row(lengths: list[int], padding: int = 0) -> SequenceContext:
    ids = torch.arange(sum(lengths) + padding).view(1, -1)
    segments = [*lengths[:-1], lengths[-1] + padding] if padding else list(lengths)
    cu_seq_lens = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
    return SequenceContext(
        input_ids=cast(torch.LongTensor, ids),
        cu_seq_lens_q=cast(torch.IntTensor, cu_seq_lens),
        cu_seq_lens_k=cast(torch.IntTensor, cu_seq_lens),
        cu_seq_lens_q_cpu=cast(torch.IntTensor, cu_seq_lens),
        max_length_q=max(segments),
        max_length_k=max(segments),
        num_padding=padding,
        device="cpu",
    )


def _tiny_v41_engram_config() -> EngramConfig:
    from tokenizers import Tokenizer, models

    from transformers import PreTrainedTokenizerFast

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
) -> DeepseekV41Config:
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
        compile_cfg=False,
        op_cfg=OpBackendConfig(
            rms_norm="torch",
            group_gemm="torch",
            moe_permute="torch",
            sparse_mla="torch",
            mhc="torch",
        ),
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


def _weight_iterator(model) -> WeightIterator:
    return WeightIterator(
        config=SimpleNamespace(update_weight_bucket_size_in_gb=1.0, model_cfg=None),
        engine=SimpleNamespace(model=model),
        rollout_info=cast(Any, SimpleNamespace(transport_type="ipc", backend="pytorch", ep=1)),
        global_hf_keys_mapping_cache={},
    )


class TestDeepseekV41RLRouteReplay:
    """奇数长度多文档与 SP 分片下的 R3 路由专家映射与回放测试。"""

    def test_aligned_row_map_routed_experts_odd_docs(self):
        # 验证奇数长度多文档对齐行保留真实 token 的专家 ID，并对插入对齐位均匀摊开专家 ID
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

    def test_shard_aligned_row_map_routed_experts(self):
        # 验证 SP 分片 stretch 对真实位保留路由专家、对插入位与尾部 padding 走全局位置均匀铺开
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
        routed[2:].zero_()
        mapped = shard.map_routed_experts(routed, n_experts)
        assert mapped.shape == (5, top_k)
        assert torch.equal(mapped[0], routed[0])
        assert torch.equal(mapped[2], routed[1])
        positions = torch.arange(5) + start
        slots = torch.arange(top_k)
        spread = (positions[:, None] * top_k + slots[None, :]) % n_experts
        assert torch.equal(mapped[[1, 3, 4]], spread[[1, 3, 4]])

    def test_uniform_padding_experts_spreads_over_all_ranks(self):
        # 验证 uniform_padding_experts 在所有专家上等频分布且同一位置各槽互不重复
        spread = uniform_padding_experts(384, 6, 384, torch.device("cpu"), torch.long)
        assert spread.shape == (384, 6)
        counts = torch.bincount(spread.flatten(), minlength=384)
        assert bool((counts == 6).all())
        assert bool((spread[:, 0].unsqueeze(1) != spread[:, 1:]).all())

    def test_deepseek_v41_forward_replays_odd_doc_routed_experts(self):
        # 验证 DeepseekV41 端到端前向在奇数多文档 [5, 7] 下按对齐行精确回放 rollout_routed_experts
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
        for layer_idx in range(num_layers):
            _, router_results, _ = records[layer_idx]
            topk_ids = router_results["topk_ids"]
            assert topk_ids.shape == (14, 2)
            assert torch.equal(topk_ids[:5], routed[:5, layer_idx, :].long())
            assert torch.equal(topk_ids[6:13], routed[5:12, layer_idx, :].long())
            assert topk_ids[5].tolist() == [(5 * 2 + 0) % 4, (5 * 2 + 1) % 4]
            assert topk_ids[13].tolist() == [(13 * 2 + 0) % 4, (13 * 2 + 1) % 4]


class TestDeepseekV41RLWeightSyncAndOffload:
    """冻结 Engram 在线权重同步跳过、可训练分片拒绝、逐层同步拒绝与 offload 驻留保护测试。"""

    def test_deepseek_v41_weight_sync_skips_frozen_engram_and_rejects_trainable(self, tmp_path):
        # 验证 iter_hf_batches 跳过冻结 Engram 表，并对可训练的按行切分 Engram 表快速报错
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
            mesh = get_device_mesh("cpu", (1,), mesh_dim_names=("rl_seams.ep",))
            table.apply_routing_policy("direct_all2all", device="cpu", world_mesh=mesh)
            trainable_model.engram_tables_split = True
            assert isinstance(table.weight, DTensor) and table.weight.requires_grad
            with pytest.raises(NotImplementedError, match="trainable row-sharded Engram"):
                next(_weight_iterator(trainable_model).iter_hf_batches(final_update=True))
        finally:
            dist.destroy_process_group()

    def test_weight_iterator_refuses_layer_batches_for_deepseek_v41(self):
        # 验证 DeepSeek-V4.1 明确拒绝逐层权重同步入口 iter_layer_batches
        real_model = _build_tiny_v41(freeze_engram_tables=True)
        with pytest.raises(NotImplementedError, match="layer-wise"):
            next(_weight_iterator(real_model).iter_layer_batches())

        stub_model = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v41", float8_cfg=None))
        stub_iter = WeightIterator(
            config=SimpleNamespace(update_weight_bucket_size_in_gb=1.0, model_cfg=None),
            engine=SimpleNamespace(model=stub_model),
            rollout_info=SimpleNamespace(transport_type="ipc", backend="turbomind"),
            global_hf_keys_mapping_cache={},
        )
        with pytest.raises(NotImplementedError, match="layer-wise"):
            next(stub_iter.iter_layer_batches())

    def test_deepseek_v41_and_compose_to_device_preserve_split_frozen_engram(self, tmp_path):
        # 验证纯文本 DeepseekV41 与多模态 DeepseekV41ForConditionalGeneration 在 to_device 时不搬运已分片冻结 Engram 表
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
            projector_config=DeepseekV41AlignerConfig(vision_hidden_size=16, out_hidden_size=16, fully_shard=False),
        )
        with patch("torch.cuda.Stream"):
            compose_model = compose_cfg.build()

        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'engram_store'}", rank=0, world_size=1)
        try:
            mesh = get_device_mesh("cpu", (1,), mesh_dim_names=("rl_seams_stash.ep",))
            for model, language in ((text_model, text_model), (compose_model, compose_model.language_model)):
                table = language.layers["1"].engram.embed
                table.apply_routing_policy("direct_all2all", device="cpu", world_mesh=mesh)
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


class TestDeepseekV41RLMemoryAndLogProbGuards:
    """512 MiB 副本梯度归约分桶、冻结 DSpark 的 AC 重算隔离与 LogProb 有效位压缩测试。"""

    def test_reduce_replicated_grads_buckets_large_gradients(self, tmp_path):
        # 验证 reduce_replicated_grads 按 512 MiB 上限对大梯度分桶 coalesced all-reduce
        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'bucket_store'}", rank=0, world_size=1)
        try:
            mesh = get_device_mesh("cpu", (1,), mesh_dim_names=("rl_seams_bucket.dp",))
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

    def test_deepseek_v41_fsdp_block_groups_ignores_inactive_dspark_stages(self):
        # 验证 DSpark 冻结时主干末层作为最后活跃层跳过 AC 重算且不向冻结 mtp 挂预取
        fsdp_cfg = FSDPConfig(recompute_ratio=1.0, torch_compile=False)
        inactive = _build_tiny_v41(freeze_engram_tables=True, with_dspark=True, dspark_frozen=True)
        assert not inactive._dspark_training_enabled
        inact_groups = inactive.fsdp_block_groups(fsdp_cfg)
        assert len(inact_groups) == 2
        assert inact_groups[0].recompute_block_indices == frozenset(range(inactive.config.num_hidden_layers - 1))
        assert inact_groups[0].last_block_reshard_after_forward is False
        assert inact_groups[1].recompute_block_indices == frozenset()
        assert inact_groups[1].prefetch is False

        active = _build_tiny_v41(freeze_engram_tables=True, with_dspark=True, dspark_frozen=False)
        assert active._dspark_training_enabled
        act_groups = active.fsdp_block_groups(fsdp_cfg)
        assert len(act_groups) == 2
        assert act_groups[0].recompute_block_indices == frozenset(range(active.config.num_hidden_layers))
        assert act_groups[0].last_block_reshard_after_forward is True
        assert act_groups[1].recompute_block_indices == frozenset({0})
        assert act_groups[1].prefetch is True

    def test_logprob_context_chunk_mode_compaction(self):
        # 验证 LogProbContext.chunk_mode 仅对有效监督 token 计算 lm_head，且全忽略分片 0 FLOP 早退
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
            expected[0, begin : begin + 4] = torch.where(
                valid[0], chunk_logprobs[0], torch.zeros_like(chunk_logprobs[0])
            )
        assert torch.allclose(logprobs, expected, atol=1e-5, rtol=1e-4)
        assert bool((logprobs[labels == -100] == 0).all())

        all_ignored = torch.full((1, 11), -100, dtype=torch.long)
        empty_ctx = LogProbConfig(mode="chunk", chunk_size=4).build({"shifted_labels": all_ignored}, device="cpu")
        assert empty_ctx is not None
        with patch.object(F, "linear", side_effect=AssertionError("all-ignored shard must not run lm_head")):
            empty_logprobs, _ = empty_ctx.forward(hidden, weight)
        assert torch.equal(empty_logprobs, torch.zeros_like(empty_logprobs))
