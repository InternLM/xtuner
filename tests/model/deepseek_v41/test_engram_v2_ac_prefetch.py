# Copyright (c) OpenMMLab. All rights reserved.
"""Engram v2 重入 AC 重算零二次查表、跨层异步预取与 CSA² reuse_during_recompute 共存测试。

- TestEngramV2ACBypassAndPrefetch
  - test_reentrant_ac_bypass_and_prefetch_zero_recompute_lookups_and_csa2_coexistence
  - test_bypass_false_with_prefetch_true_never_launches_orphaned_prefetch
  - test_domino_ac_bypass_prefetch_and_downstream_zero_retention
  - test_distributed_ac_bypass_and_prefetch_zero_extra_comm_in_gloo
- TestEngramV2AsyncStreamMemory
  - test_cuda_async_lookup_single_stream_zero_phantom_grad_and_inplace_ga2
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tokenizers import Tokenizer, models
from torch.distributed.tensor import DTensor

from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path
from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.runtime_compile import (
    apply_activation_checkpointing,
    clean_checkpoint_fqn,
    unwrap_checkpoint,
)
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config, DeepseekV41MTPConfig
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.engram import EngramConfig, EngramTable, compressed_token_map
from xtuner.v1.model.deepseek_v41.engram_table import _TableStreamManager
from xtuner.v1.model.deepseek_v41.text import DeepseekV41StackHooks
from xtuner.v1.utils.interleaved_shard import RuntimeLayout


TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


def _token_map() -> list[int]:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(TOKENS, unk_token="[UNK]")), unk_token="[UNK]"
    )
    return list(compressed_token_map(tokenizer)[0])


def _six_layer_config(
    *,
    routing_policy: str = "replicated",
    intra_group_size: int = 2,
    bypass_lookup_on_recompute: bool = True,
    prefetch_across_layers: bool = True,
    mesh_prefix: str = "ac_test",
    with_dspark: bool = False,
) -> DeepseekV41Config:
    dspark = (
        DeepseekV41MTPConfig(
            num_layers=3,
            block_size=5,
            noise_token_id=63,
            target_layer_ids=[1, 3, 5],
            markov_rank=4,
            n_routed_experts=2,
            num_experts_per_tok=2,
            num_anchors=2,
            attn_backend="eager",
            anchor_seed=7,
        )
        if with_dspark
        else None
    )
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
            compress_ratios=[0, 0, 2, 2, 1, 1] + ([0, 0, 0] if with_dspark else []),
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
        compile_cfg=False,
        mesh_prefix=mesh_prefix,
        dspark=dspark,
        engram=EngramConfig(
            layer_ids=[1, 4],
            num_embeddings=[113, 253],
            max_ngram_size=4,
            vocab_size=11,
            n_heads=2,
            head_dim=4,
            pad_token_id=2,
            compressed_vocab_size=6,
            token_map=_token_map(),
            routing_policy=routing_policy,  # type: ignore[arg-type]
            intra_group_size=intra_group_size,
            bypass_lookup_on_recompute=bypass_lookup_on_recompute,
            prefetch_across_layers=prefetch_across_layers,
        ),
    )


def _build_cpu_model(cfg: DeepseekV41Config, *, with_ac: bool) -> Any:
    with patch("torch.cuda.Stream"):
        model = cfg.build()
    model.to("cpu")
    model.init_weights()
    if with_ac:
        for key in list(model.layers.keys()):
            model.layers[key] = apply_activation_checkpointing(model.layers[key])
    return model


def _clean_grads(model: Any) -> dict[str, torch.Tensor]:
    grads: dict[str, torch.Tensor] = {}
    for name, param in model.named_parameters():
        if param.grad is not None:
            grads[clean_checkpoint_fqn(name)] = param.grad.detach().clone()
    return grads


def _worker_distributed_ac(rank: int, world_size: int, store: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        gen = torch.Generator().manual_seed(300 + rank)
        ids = torch.randint(0, len(TOKENS), (1, 12), generator=gen)
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")

        def _run_case(
            *, with_ac: bool, bypass: bool, prefetch: bool, prefix: str
        ) -> tuple[float, int, dict[str, torch.Tensor], dict[str, torch.Tensor]]:
            torch.manual_seed(21)
            cfg = _six_layer_config(
                routing_policy="hierarchical_all2all",
                intra_group_size=2,
                bypass_lookup_on_recompute=bypass,
                prefetch_across_layers=prefetch,
                mesh_prefix=prefix,
            )
            with patch("torch.cuda.Stream"):
                model = cfg.build()
            model._shard_engram_tables("cpu")
            model.to_empty(device="cpu")
            model.init_weights()
            if with_ac:
                for key in list(model.layers.keys()):
                    model.layers[key] = apply_activation_checkpointing(model.layers[key])
            for table in model._engram_tables():
                table.reset_diagnostics()

            with torch_moe_path():
                out = model(seq_ctx, None)
                loss = F.cross_entropy(out.logits[0, :-1].float(), ids[0, 1:])
                loss.backward()
            model.scale_and_reduce_grad()

            total_comms = sum(t.lookup_comm_count for t in model._engram_tables())
            table_grads: dict[str, torch.Tensor] = {}
            wkv_grads: dict[str, torch.Tensor] = {}
            for layer_idx in (1, 4):
                engram_mod = model._engram_tables()[0 if layer_idx == 1 else 1]
                g = engram_mod.weight.grad
                assert isinstance(g, DTensor)
                rebuilt = torch.zeros(engram_mod.num_embeddings, engram_mod.embedding_dim, dtype=torch.float32)
                for run in RuntimeLayout.from_dtensor(g).owned_runs():
                    g0 = run.global_offset[0]
                    rebuilt[g0 : g0 + run.local_size] = g.to_local().narrow(0, run.local_start, run.local_size).float()
                dist.all_reduce(rebuilt, op=dist.ReduceOp.SUM)
                table_grads[str(layer_idx)] = rebuilt

                layer = getattr(
                    model.layers[str(layer_idx)], "_checkpoint_wrapped_module", model.layers[str(layer_idx)]
                )
                wg = layer.engram.wkv.weight.grad.detach().clone() / world_size
                dist.all_reduce(wg, op=dist.ReduceOp.SUM)
                wkv_grads[str(layer_idx)] = wg
            return float(loss.detach()), total_comms, table_grads, wkv_grads

        loss_base, comm_base, tab_base, wkv_base = _run_case(
            with_ac=False, bypass=False, prefetch=False, prefix="dist_ac_base"
        )
        loss_ac_nobypass, comm_ac_nobypass, tab_ac_nobypass, wkv_ac_nobypass = _run_case(
            with_ac=True, bypass=False, prefetch=False, prefix="dist_ac_off"
        )
        loss_ac_nobypass_pf, comm_ac_nobypass_pf, tab_ac_nobypass_pf, wkv_ac_nobypass_pf = _run_case(
            with_ac=True, bypass=False, prefetch=True, prefix="dist_ac_off_pf"
        )
        loss_ac_bypass, comm_ac_bypass, tab_ac_bypass, wkv_ac_bypass = _run_case(
            with_ac=True, bypass=True, prefetch=True, prefix="dist_ac_on"
        )

        # 2 个 Engram 层（L1, L4）：关闭 bypass 时（即使 prefetch=True）不产生孤儿预取，重入 AC 严格 4 次；
        # 开启 bypass+prefetch 严格只查 2 次！
        assert comm_base == 2
        assert comm_ac_nobypass == 4
        assert comm_ac_nobypass_pf == 4, (
            f"expected 4 lookups (zero orphaned prefetch) when bypass=False, prefetch=True; got {comm_ac_nobypass_pf}"
        )
        assert comm_ac_bypass == 2, f"expected 2 distributed lookups under AC bypass, got {comm_ac_bypass}"

        torch.testing.assert_close(torch.tensor(loss_ac_bypass), torch.tensor(loss_base), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(torch.tensor(loss_ac_nobypass), torch.tensor(loss_base), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(torch.tensor(loss_ac_nobypass_pf), torch.tensor(loss_base), rtol=1e-5, atol=1e-6)
        for key in ("1", "4"):
            assert tab_base[key].norm().item() > 0, f"expected non-zero table grad for layer {key}"
            assert wkv_base[key].norm().item() > 0, f"expected non-zero wkv grad for layer {key}"
            torch.testing.assert_close(tab_ac_bypass[key], tab_base[key], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(wkv_ac_bypass[key], wkv_base[key], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(tab_ac_nobypass[key], tab_base[key], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(wkv_ac_nobypass[key], wkv_base[key], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(tab_ac_nobypass_pf[key], tab_base[key], rtol=1e-5, atol=1e-6)
            torch.testing.assert_close(wkv_ac_nobypass_pf[key], wkv_base[key], rtol=1e-5, atol=1e-6)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestEngramV2ACBypassAndPrefetch:
    """重入 AC 激活重算零二次查表、跨层异步预取时序及 CSA² reuse_during_recompute 共存测试。"""

    def test_reentrant_ac_bypass_and_prefetch_zero_recompute_lookups_and_csa2_coexistence(self) -> None:
        # 6 层模型（Engram 挂在 L1/L4 + CSA² 全套压缩/稀疏重算复用）：重入 AC 开启 bypass+prefetch 后
        # 总查表次数严格等于 2（重算期额外查表=0），且预取在 L0 前/L1 后触发，输出与全模型梯度对齐无 AC 基线。
        # 示例:
        #   AC + bypass=False -> L1/L4 各查 2 次 (total=4)
        #   AC + bypass=True + prefetch=True -> L1@before_L0, L4@after_L1, total=2 (recompute lookups == 0)
        gen = torch.Generator().manual_seed(42)
        ids = torch.randint(0, len(TOKENS), (1, 14), generator=gen)
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")

        torch.manual_seed(11)
        baseline = _build_cpu_model(
            _six_layer_config(bypass_lookup_on_recompute=False, prefetch_across_layers=False), with_ac=False
        )
        torch.manual_seed(11)
        ac_no_bypass = _build_cpu_model(
            _six_layer_config(bypass_lookup_on_recompute=False, prefetch_across_layers=False), with_ac=True
        )
        torch.manual_seed(11)
        ac_bypass_prefetch = _build_cpu_model(
            _six_layer_config(bypass_lookup_on_recompute=True, prefetch_across_layers=True), with_ac=True
        )

        # 记录前向时间线，验证 L1 在 L0 开始前预取、L4 在 L1 结束后 L2 开始前预取。
        timeline: list[str] = []
        handles = []
        for layer_idx in range(6):
            raw_layer = getattr(
                ac_bypass_prefetch.layers[str(layer_idx)],
                "_checkpoint_wrapped_module",
                ac_bypass_prefetch.layers[str(layer_idx)],
            )
            handles.append(
                raw_layer.register_forward_pre_hook(lambda _m, _inp, idx=layer_idx: timeline.append(f"layer:L{idx}"))
            )
        for layer_idx, table in zip((1, 4), ac_bypass_prefetch._engram_tables(), strict=True):
            handles.append(
                table.register_forward_pre_hook(lambda _m, _inp, idx=layer_idx: timeline.append(f"lookup:L{idx}"))
            )

        try:
            with torch_moe_path():
                out_base = baseline(seq_ctx, None)
                loss_base = F.cross_entropy(out_base.logits[0, :-1].float(), ids[0, 1:])
                loss_base.backward()

                out_ac_off = ac_no_bypass(seq_ctx, None)
                loss_ac_off = F.cross_entropy(out_ac_off.logits[0, :-1].float(), ids[0, 1:])
                loss_ac_off.backward()

                out_ac_on = ac_bypass_prefetch(seq_ctx, None)
                loss_ac_on = F.cross_entropy(out_ac_on.logits[0, :-1].float(), ids[0, 1:])
                loss_ac_on.backward()
        finally:
            for handle in handles:
                handle.remove()

        # 1) 重算期额外查表次数严格为 0（AC+bypass 总次数 2 vs AC 无 bypass 4）。
        assert [t.lookup_count for t in baseline._engram_tables()] == [1, 1]
        assert [t.lookup_count for t in ac_no_bypass._engram_tables()] == [2, 2]
        assert [t.lookup_count for t in ac_bypass_prefetch._engram_tables()] == [1, 1]

        # 2) 前向预取顺序验证（仅取前向阶段，早于反向重算）：L1 预取先于 L0，L4 预取在 L1 与 L2 之间。
        fwd_events = timeline[:8]
        assert fwd_events == [
            "lookup:L1",
            "layer:L0",
            "layer:L1",
            "lookup:L4",
            "layer:L2",
            "layer:L3",
            "layer:L4",
            "layer:L5",
        ], fwd_events

        # 3) 前向 logits、loss 及全模型（含 table.weight、wkv.weight 及 CSA² 各层）梯度与无 AC 基线严格一致。
        torch.testing.assert_close(out_ac_on.logits, out_base.logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(loss_ac_on, loss_base, rtol=1e-5, atol=1e-6)
        grads_base = _clean_grads(baseline)
        grads_ac_on = _clean_grads(ac_bypass_prefetch)
        assert grads_ac_on.keys() == grads_base.keys()
        assert grads_base["layers.1.engram.embed.weight"].norm().item() > 0
        assert grads_base["layers.4.engram.embed.weight"].norm().item() > 0
        for name, expected in grads_base.items():
            assert expected.norm().item() > 0, f"zero reference grad for {name}"
            torch.testing.assert_close(grads_ac_on[name], expected, rtol=1e-5, atol=1e-6, msg=f"grad mismatch: {name}")

    def test_bypass_false_with_prefetch_true_never_launches_orphaned_prefetch(self) -> None:
        # 回归 F3.1 & F3.2：bypass_lookup_on_recompute=False 且 prefetch_across_layers=True 时严禁在
        # before_stack / on_layer_end 发起孤儿预取，查表保留在层内、全模型非零梯度严格对齐基线，
        # 且 DeepseekV41StackHooks 不再暴露私有 before_forward_step 回调。
        # 示例:
        #   bypass=False, prefetch=True, AC on L0..L5 -> lookup:L1 位于 layer:L1 之后（不在 L0 之前）
        #   lookup_count == [2, 2]（前向 1 次 + 重算 1 次，零孤儿预取），engram 表梯度 norm > 0 且精确对齐基线
        assert not hasattr(DeepseekV41StackHooks, "before_forward_step")

        gen = torch.Generator().manual_seed(42)
        ids = torch.randint(0, len(TOKENS), (1, 14), generator=gen)
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")

        torch.manual_seed(11)
        baseline = _build_cpu_model(
            _six_layer_config(bypass_lookup_on_recompute=False, prefetch_across_layers=False), with_ac=False
        )
        torch.manual_seed(11)
        ac_nobypass_prefetch = _build_cpu_model(
            _six_layer_config(bypass_lookup_on_recompute=False, prefetch_across_layers=True), with_ac=True
        )

        timeline: list[str] = []
        handles = []
        for layer_idx in range(6):
            raw_layer = unwrap_checkpoint(ac_nobypass_prefetch.layers[str(layer_idx)])
            handles.append(
                raw_layer.register_forward_pre_hook(lambda _m, _inp, idx=layer_idx: timeline.append(f"layer:L{idx}"))
            )
        for layer_idx, table in zip((1, 4), ac_nobypass_prefetch._engram_tables(), strict=True):
            handles.append(
                table.register_forward_pre_hook(lambda _m, _inp, idx=layer_idx: timeline.append(f"lookup:L{idx}"))
            )

        try:
            with torch_moe_path():
                out_base = baseline(seq_ctx, None)
                loss_base = F.cross_entropy(out_base.logits[0, :-1].float(), ids[0, 1:])
                loss_base.backward()

                out_ac = ac_nobypass_prefetch(seq_ctx, None)
                loss_ac = F.cross_entropy(out_ac.logits[0, :-1].float(), ids[0, 1:])
                loss_ac.backward()
        finally:
            for handle in handles:
                handle.remove()

        # 关闭 bypass 时即使 prefetch=True 也不在 L0 前/L1 后预取，查表在所属层内执行。
        fwd_events = timeline[:8]
        assert fwd_events == [
            "layer:L0",
            "layer:L1",
            "lookup:L1",
            "layer:L2",
            "layer:L3",
            "layer:L4",
            "lookup:L4",
            "layer:L5",
        ], fwd_events
        assert [t.lookup_count for t in ac_nobypass_prefetch._engram_tables()] == [2, 2]

        torch.testing.assert_close(out_ac.logits, out_base.logits, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(loss_ac, loss_base, rtol=1e-5, atol=1e-6)
        grads_base = _clean_grads(baseline)
        grads_ac = _clean_grads(ac_nobypass_prefetch)
        assert grads_ac.keys() == grads_base.keys()
        assert grads_base["layers.1.engram.embed.weight"].norm().item() > 0
        assert grads_base["layers.4.engram.embed.weight"].norm().item() > 0
        for name, expected in grads_base.items():
            assert expected.norm().item() > 0, f"zero reference grad for {name}"
            torch.testing.assert_close(grads_ac[name], expected, rtol=1e-5, atol=1e-6, msg=f"grad mismatch: {name}")

    def test_domino_ac_bypass_prefetch_and_downstream_zero_retention(self) -> None:
        # 验证 Domino 多微批（与单批 DSpark tap_feature/_V41StackAcc）下 StackHooks.before_layer + Engram v2 重入 AC
        # 零重算查表与 CSA² 正交，且 Engram 层出口立刻清空 engram_embeddings=None（下游非 Engram 层 0 持有）。
        gen0 = torch.Generator().manual_seed(101)
        gen1 = torch.Generator().manual_seed(202)
        ids0 = torch.randint(0, len(TOKENS), (1, 14), generator=gen0)
        ids1 = torch.randint(0, len(TOKENS), (1, 14), generator=gen1)
        s0 = SequenceContext.from_input_ids((ids0,), device="cpu")
        s1 = SequenceContext.from_input_ids((ids1,), device="cpu")
        batch = [
            {"seq_ctx": s0, "shifted_labels": ids0.roll(-1, dims=1)},
            {"seq_ctx": s1, "shifted_labels": ids1.roll(-1, dims=1)},
        ]

        # 1) Domino 2-microbatch + Engram v2 AC bypass/prefetch + CSA² + 下游 0 持有
        torch.manual_seed(33)
        ref_dom = _build_cpu_model(
            _six_layer_config(bypass_lookup_on_recompute=False, prefetch_across_layers=False, with_dspark=False),
            with_ac=False,
        )
        torch.manual_seed(33)
        ac_dom = _build_cpu_model(
            _six_layer_config(bypass_lookup_on_recompute=True, prefetch_across_layers=True, with_dspark=False),
            with_ac=True,
        )
        with patch("xtuner.v1.loss.ce_loss.DEVICE", "cpu"):
            lcs_ref = ref_dom.build_loss_ctx_batch(batch, sp_mesh=None)
            lcs_ac = ac_dom.build_loss_ctx_batch(batch, sp_mesh=None)

        seen_engram_emb: dict[int, list[bool]] = {i: [] for i in range(6)}
        handles = []
        for layer_idx in range(6):
            raw_layer = unwrap_checkpoint(ac_dom.layers[str(layer_idx)])

            def _observe(_m: Any, _args: tuple, kwargs: dict, idx: int = layer_idx) -> None:
                carry = kwargs.get("carry")
                carries = carry if isinstance(carry, list) else [carry]
                seen_engram_emb[idx].extend(
                    bool(c is not None and getattr(c, "engram_embeddings", None) is not None) for c in carries
                )

            handles.append(raw_layer.register_forward_pre_hook(_observe, with_kwargs=True))

        try:
            with torch_moe_path():
                out_ref = ref_dom([s0, s1], lcs_ref)
                out_ref.loss.backward()

                out_ac = ac_dom([s0, s1], lcs_ac)
                out_ac.loss.backward()
        finally:
            for h in handles:
                h.remove()

        # 2 个微批 × 每 Engram 层 1 次前向查表，重入 AC 重算期额外查表次数严格为 0
        assert [t.lookup_count for t in ref_dom._engram_tables()] == [2, 2]
        assert [t.lookup_count for t in ac_dom._engram_tables()] == [2, 2]

        # 只有 Engram 层（L1, L4）拿到非 None engram_embeddings，下游非 Engram 层（L0, L2, L3, L5）恒为 False（0 持有）
        for idx in (1, 4):
            assert seen_engram_emb[idx] and all(seen_engram_emb[idx]), (idx, seen_engram_emb[idx])
        for idx in (0, 2, 3, 5):
            assert seen_engram_emb[idx] and not any(seen_engram_emb[idx]), (idx, seen_engram_emb[idx])

        torch.testing.assert_close(out_ac.loss, out_ref.loss, rtol=1e-5, atol=1e-6)
        grads_ref = _clean_grads(ref_dom)
        grads_ac = _clean_grads(ac_dom)
        assert grads_ac.keys() == grads_ref.keys()
        assert grads_ref["layers.1.engram.embed.weight"].norm().item() > 0
        assert grads_ref["layers.4.engram.embed.weight"].norm().item() > 0
        for name, expected in grads_ref.items():
            assert expected.norm().item() > 0, f"zero reference grad for {name}"
            torch.testing.assert_close(grads_ac[name], expected, rtol=1e-5, atol=1e-6, msg=f"grad mismatch: {name}")

        # 2) 单批 + DSpark tap_feature/_V41StackAcc（捕获点含 Engram 层 L1 与非 Engram 层 L3/L5）+ Engram v2 重入 AC 正交
        torch.manual_seed(44)
        ref_ds = _build_cpu_model(
            _six_layer_config(bypass_lookup_on_recompute=False, prefetch_across_layers=False, with_dspark=True),
            with_ac=False,
        )
        torch.manual_seed(44)
        ac_ds = _build_cpu_model(
            _six_layer_config(bypass_lookup_on_recompute=True, prefetch_across_layers=True, with_dspark=True),
            with_ac=True,
        )
        with patch("xtuner.v1.loss.ce_loss.DEVICE", "cpu"):
            lc_ref_ds = ref_ds.build_loss_ctx_batch([batch[0]], sp_mesh=None)[0]
            lc_ac_ds = ac_ds.build_loss_ctx_batch([batch[0]], sp_mesh=None)[0]
        with torch_moe_path():
            out_ref_ds = ref_ds(s0, lc_ref_ds)
            (out_ref_ds.loss + out_ref_ds.mtp_loss).backward()

            out_ac_ds = ac_ds(s0, lc_ac_ds)
            (out_ac_ds.loss + out_ac_ds.mtp_loss).backward()

        assert [t.lookup_count for t in ref_ds._engram_tables()] == [1, 1]
        assert [t.lookup_count for t in ac_ds._engram_tables()] == [1, 1]
        torch.testing.assert_close(out_ac_ds.loss, out_ref_ds.loss, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(out_ac_ds.mtp_loss, out_ref_ds.mtp_loss, rtol=1e-5, atol=1e-6)
        grads_ref_ds = _clean_grads(ref_ds)
        grads_ac_ds = _clean_grads(ac_ds)
        assert grads_ac_ds.keys() == grads_ref_ds.keys()
        assert grads_ref_ds["layers.1.engram.embed.weight"].norm().item() > 0
        assert grads_ref_ds["layers.4.engram.embed.weight"].norm().item() > 0
        for name, expected in grads_ref_ds.items():
            assert expected.norm().item() > 0, f"zero reference grad for {name}"
            torch.testing.assert_close(grads_ac_ds[name], expected, rtol=1e-5, atol=1e-6, msg=f"grad mismatch: {name}")

    def test_distributed_ac_bypass_and_prefetch_zero_extra_comm_in_gloo(self, tmp_path: Path) -> None:
        # CPU+Gloo 4 卡 hierarchical_all2all 下，重入 AC + bypass + prefetch 分布式查表通信次数严格为 len(layer_ids)=2。
        # 示例:
        #   4 ranks, hierarchical_all2all, layer_ids=[1, 4], AC on all 6 layers:
        #   bypass=False -> lookup_comm_count == 4; bypass=True + prefetch=True -> lookup_comm_count == 2
        script = Path(__file__).resolve()
        repo_root = str(script.parents[3])
        worker_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
        }
        store = tmp_path / "ac_gloo_store"
        world_size = 4
        procs = [
            subprocess.Popen(
                [sys.executable, str(script), str(rank), str(world_size), str(store)],
                env=worker_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for rank in range(world_size)
        ]
        outputs = []
        for proc in procs:
            try:
                out, err = proc.communicate(timeout=240)
            except subprocess.TimeoutExpired:
                for running in procs:
                    running.kill()
                raise
            outputs.append((proc.returncode, out, err))
        for rank, (rc, out, err) in enumerate(outputs):
            assert rc == 0, f"rank {rank} failed ({rc}):\n{out}\n{err}"


def _worker_cuda_async_stream_memory(rank: int, world_size: int, store: Path) -> None:
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        rows_per_rank = 65536
        num_embeddings = world_size * rows_per_rank
        embedding_dim = 64
        # 单卡本地分片 16 MiB（FP32），足够在分配器快照里与小张量严格区分。
        full_shard_bytes = rows_per_rank * embedding_dim * 4

        gen = torch.Generator(device="cpu").manual_seed(777)
        init_weight = torch.randn((num_embeddings, embedding_dim), generator=gen, dtype=torch.float32)

        def _gather_sharded_grad(grad: torch.Tensor) -> torch.Tensor:
            assert isinstance(grad, DTensor)
            local = grad.to_local().detach().float()
            gathered = [torch.empty_like(local) for _ in range(world_size)]
            dist.all_gather(gathered, local)
            return torch.cat(gathered, dim=0)

        for policy in ("hierarchical_all2all", "direct_all2all"):
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

            table = EngramTable(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                coalesce_requests=True,
                grad_accum_dtype="fp32",
            )
            with torch.no_grad():
                table.weight.copy_(init_weight)
            table.to(device)
            table.apply_routing_policy(
                policy,  # type: ignore[arg-type]
                device="cuda",
                mesh_prefix=f"cuda_async_{policy}",
                intra_group_size=2,
            )
            assert isinstance(table.weight, DTensor)

            stream_mgr = _TableStreamManager()
            try:
                # 1) 验证 no_grad / inference_mode 下异步查表安全返回且不挂 grad_fn。
                probe_ids = torch.randint(0, num_embeddings, (1, 16), device=device, dtype=torch.int64)
                with torch.no_grad():
                    ng_out = table.launch_lookup(probe_ids, layer_idx=1, stream_manager=stream_mgr).wait_and_consume()
                    assert not ng_out.requires_grad and ng_out.grad_fn is None
                with torch.inference_mode():
                    im_out = table.launch_lookup(probe_ids, layer_idx=1, stream_manager=stream_mgr).wait_and_consume()
                    assert not im_out.requires_grad and im_out.grad_fn is None

                # 2) 构造 2 个微批，分别记录 MB1（新建 weight.grad）与 MB2（原地累加）的真实分配器事件。
                mb_rows = []
                mb_douts = []
                for mb in range(2):
                    g_mb = torch.Generator(device="cpu").manual_seed(1000 + mb * 100 + rank)
                    # 含重复行以同时覆盖 coalesce 与 FP32 累加路径。
                    base = torch.randint(0, num_embeddings, (1, 64), generator=g_mb, dtype=torch.int64)
                    mb_rows.append(torch.cat([base, base[:, :32]], dim=1).to(device))
                    mb_douts.append(
                        torch.randn((1, 96, embedding_dim), generator=g_mb, dtype=torch.bfloat16).to(device)
                    )

                # 先算单卡参考梯度（跨 world_size 取均值，与分布式分片表梯度口径一致）。
                ref_weight = init_weight.to(device).requires_grad_(True)
                for mb in range(2):
                    ref_out = F.embedding(mb_rows[mb], ref_weight).to(torch.bfloat16)
                    ref_out.backward(mb_douts[mb])
                assert ref_weight.grad is not None
                ref_grad = ref_weight.grad.detach().float() / world_size
                dist.all_reduce(ref_grad, op=dist.ReduceOp.SUM)
                assert ref_grad.norm().item() > 0

                # 正式测量：清空缓存后执行 MB1 + MB2，检查整表级分配次数与非默认 CUDA 流池数量。
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()

                def _count_full_table_allocs_in_backward(mb_idx: int) -> tuple[int, set[int]]:
                    handle = table.launch_lookup(
                        mb_rows[mb_idx], layer_idx=1, dtype=torch.bfloat16, stream_manager=stream_mgr
                    )
                    out = handle.wait_and_consume()
                    torch.cuda.synchronize(device)
                    torch.cuda.memory._record_memory_history(max_entries=100000)
                    try:
                        out.backward(mb_douts[mb_idx])
                        stream_mgr.wait_grad_stream()
                        torch.cuda.synchronize(device)
                        snap = torch.cuda.memory._snapshot()
                    finally:
                        torch.cuda.memory._record_memory_history(enabled=None)

                    trace = snap["device_traces"][rank]
                    large_allocs = [
                        ev for ev in trace if ev.get("action") == "alloc" and ev.get("size", 0) >= full_shard_bytes
                    ]
                    non_default_streams = {
                        seg["stream"]
                        for seg in snap["segments"]
                        if seg.get("device") == rank and seg.get("stream", 0) != 0
                    }
                    return len(large_allocs), non_default_streams

                mb1_large_allocs, mb1_streams = _count_full_table_allocs_in_backward(0)
                mb2_large_allocs, mb2_streams = _count_full_table_allocs_in_backward(1)

                # 改前: _ToTorchTensorBackward 每次反向额外物化 1 份全零整表 -> mb1=2, mb2=2，且 comm/grad 占 2 条流池；
                # 改后: mb1 仅 1 次真实 weight_grad，mb2 原地累加为 0 次，且仅占 1 条非默认 Engram 流池。
                assert mb1_large_allocs == 1, (
                    f"[{policy} rank {rank}] expected 1 full-shard alloc in MB1 backward (no phantom zeros), "
                    f"got {mb1_large_allocs}"
                )
                assert mb2_large_allocs == 0, (
                    f"[{policy} rank {rank}] expected 0 full-shard allocs in MB2 backward (in-place grad accum), "
                    f"got {mb2_large_allocs}"
                )
                assert len(mb1_streams) == 1 and len(mb2_streams) == 1, (
                    f"[{policy} rank {rank}] expected 1 unified non-default Engram stream pool, "
                    f"got MB1={mb1_streams}, MB2={mb2_streams}"
                )

                assert table.weight.grad is not None
                actual_grad = _gather_sharded_grad(table.weight.grad)
                torch.testing.assert_close(actual_grad, ref_grad, rtol=1e-5, atol=1e-5)
            finally:
                stream_mgr.destroy()
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestEngramV2AsyncStreamMemory:
    """CUDA 异步查表与反向梯度流合一、零幽灵全零梯度及多微批原地累加回归测试。"""

    @pytest.mark.skipif(torch.cuda.device_count() < 4, reason="requires >= 4 CUDA GPUs for 2-hop NCCL test")
    def test_cuda_async_lookup_single_stream_zero_phantom_grad_and_inplace_ga2(self, tmp_path: Path) -> None:
        # 4 卡 NCCL 实跑 hierarchical_all2all 与 direct_all2all 异步预取+反向：验证单条合并流池、
        # MB1 零 _ToTorchTensorBackward 幽灵全零整表物化、MB2 原地梯度累加且两微批梯度精确对齐参考。
        # 示例:
        #   4xCUDA, shard=16MiB: MB1 large_allocs 2->1, MB2 large_allocs 2->0, non_default_streams 2->1
        #   2-microbatch table.weight.grad 与单卡 F.embedding 参考严格一致 (norm > 0, rtol=1e-5)
        script = Path(__file__).resolve()
        repo_root = str(script.parents[3])
        worker_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3"),
            "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
        }
        store = tmp_path / "cuda_async_store"
        world_size = 4
        procs = [
            subprocess.Popen(
                [sys.executable, str(script), "cuda_async", str(rank), str(world_size), str(store)],
                env=worker_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for rank in range(world_size)
        ]
        outputs = []
        for proc in procs:
            try:
                out, err = proc.communicate(timeout=180)
            except subprocess.TimeoutExpired:
                for running in procs:
                    running.kill()
                raise
            outputs.append((proc.returncode, out, err))
        for rank, (rc, out, err) in enumerate(outputs):
            assert rc == 0, f"rank {rank} failed ({rc}):\n{out}\n{err}"


if __name__ == "__main__":
    if sys.argv[1] == "cuda_async":
        _worker_cuda_async_stream_memory(int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
    else:
        _worker_distributed_ac(int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]))
