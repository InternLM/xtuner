# Copyright (c) OpenMMLab. All rights reserved.
"""Engram v2 分布式路由、混合精度空桶、外层 FSDP replicated、跨拓扑 DCP/HF 续训与微批缓存测试。

- TestEngramV2RoutingParity
  - test_four_policies_parity_coalescing_and_fp32_duplicate_witness
  - test_mixed_precision_empty_proxy_lane_and_empty_rank_backward_parity
- TestEngramV2ReplicatedOuterFSDP
  - test_replicated_policy_under_outer_fsdp_1rank_and_2rank
- TestEngramV2CrossTopologyResume
  - test_dcp_4_to_6_rank_cross_policy_adamw_muon_and_hf_roundtrip
- TestEngramV2ResumeCompatibility
  - test_resume_compatibility_allows_topology_change_and_rejects_addressing_drift
- TestEngramV2MicrobatchCache
  - test_intra_group_fsdp_microbatch_cache_reduces_unshards_and_reshards_on_error
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer, models
from torch.distributed.fsdp import FSDPModule
from torch.distributed.tensor import DTensor

from tests.model.deepseek_v41._helpers.deepseek_v41_torch_moe import torch_moe_path
from transformers import PreTrainedTokenizerFast
from xtuner.v1.config import AdamWConfig, FSDPConfig
from xtuner.v1.config.optim import MuonConfig
from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.core.types import DEVICE_MODULE
from xtuner.v1.model.deepseek_v41 import (
    DeepseekV41AlignerConfig,
    DeepseekV41BaseConfig,
    DeepseekV41Config,
    DeepseekV41VisionConfig,
)
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.engram import EngramConfig, EngramTable, compressed_token_map
from xtuner.v1.train.trainer import validate_resume_model_config, write_resume_config_files
from xtuner.v1.utils.interleaved_shard import HasLogicalRows, RuntimeLayout


TABLE_KEY = "layers.1.engram.embed.weight"
TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


def _get_fsdp_state(mod: Any) -> Any:
    from torch.distributed.fsdp._fully_shard._fsdp_state import _get_module_fsdp_state

    state = _get_module_fsdp_state(mod)
    assert state is not None
    return state._fsdp_param_group


def _token_map() -> list[int]:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(TOKENS, unk_token="[UNK]")), unk_token="[UNK]"
    )
    return list(compressed_token_map(tokenizer)[0])


def _tiny_engram_config(**overrides: Any) -> EngramConfig:
    values: dict[str, Any] = {
        "layer_ids": [1],
        "num_embeddings": [115],
        "max_ngram_size": 4,
        "vocab_size": 11,
        "n_heads": 2,
        "head_dim": 4,
        "pad_token_id": 2,
        "compressed_vocab_size": 6,
        "token_map": _token_map(),
    }
    values.update(overrides)
    return EngramConfig(**values)


def _tiny_model_config(*, num_embeddings: int = 115, **engram_overrides: Any) -> DeepseekV41Config:
    return DeepseekV41Config(
        vocab_size=72,
        max_position_embeddings=64,
        pad_token_id=2,
        eos_token_id=1,
        num_hidden_layers=4,
        hidden_size=24,
        intermediate_size=24,
        moe_intermediate_size=24,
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
            compress_ratios=[0, 0, 2, 2],
            compress_rope_theta=160000.0,
            kv_source_layer_ids=[2],
            index_source_layer_ids=[2],
            index_n_heads=2,
            index_head_dim=8,
            index_topk=2,
            candidate_source_layer_id=2,
            candidate_topk_blocks=2,
            candidate_block_size=2,
        ),
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        compile_cfg=False,
        engram=_tiny_engram_config(num_embeddings=[num_embeddings], **engram_overrides),
    )


def _reconstruct_logical_rows(tensor: torch.Tensor, logical_rows: int) -> torch.Tensor:
    """Gather logical ``[0, logical_rows)`` rows from a 1D or 2D DTensor across
    world."""
    if not isinstance(tensor, DTensor):
        return tensor[:logical_rows].detach().clone()
    runs = RuntimeLayout.from_dtensor(tensor).owned_runs()
    local = tensor.to_local().detach()
    rebuilt = torch.zeros((logical_rows, tensor.shape[1]), dtype=torch.float32)
    for run in runs:
        g_start = run.global_offset[0]
        valid = max(0, min(run.local_size, logical_rows - g_start))
        if valid > 0:
            rebuilt[g_start : g_start + valid] = local.narrow(0, run.local_start, valid).float()
    dist.all_reduce(rebuilt, op=dist.ReduceOp.SUM)
    return rebuilt.to(tensor.dtype)


def _assert_padding_zero(tensor: torch.Tensor, logical_rows: int) -> None:
    """Verify every owned runtime alignment padding row ``>= logical_rows`` is
    strictly zero."""
    if not isinstance(tensor, DTensor):
        return
    local = tensor.to_local().detach()
    for run in RuntimeLayout.from_dtensor(tensor).owned_runs():
        g_start = run.global_offset[0]
        valid = max(0, min(run.local_size, logical_rows - g_start))
        pad = run.local_size - valid
        if pad > 0:
            tail = local.narrow(0, run.local_start + valid, pad)
            assert bool((tail == 0).all()), f"non-zero padding tail on rank {dist.get_rank()}: {tail}"


def _spawn_workers(mode: str, world_size: int, workdir: Path, extra_args: tuple[str, ...] = ()) -> None:
    script = Path(__file__).resolve()
    repo_root = str(script.parents[3])
    worker_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
    }
    store = workdir / f"store_{mode}_{world_size}"
    procs = [
        subprocess.Popen(
            [sys.executable, str(script), mode, str(rank), str(world_size), str(store), str(workdir), *extra_args],
            env=worker_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for rank in range(world_size)
    ]
    outputs: list[tuple[int, str, str]] = []
    for proc in procs:
        try:
            out, err = proc.communicate(timeout=300)
        except subprocess.TimeoutExpired:
            for running in procs:
                running.kill()
            raise
        outputs.append((proc.returncode, out, err))
    for rank, (rc, out, err) in enumerate(outputs):
        assert rc == 0, f"{mode} rank {rank}/{world_size} failed ({rc}):\n{out}\n{err}"


def _worker_routing_parity(rank: int, world_size: int, store: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        logical_rows, width = 113, 8
        torch.manual_seed(7)
        base_fp32 = torch.randn(logical_rows, width, dtype=torch.float32)

        # Zipf 偏斜热点 ID，用于验证机内去重对跨机流量的真实压缩。
        hot_pool = torch.tensor([112, 0, 7, 60, 112, 112, 0, 7, 112, 60, 0, 112, 31, 85, 112, 0], dtype=torch.long)
        rows = hot_pool.roll(rank).view(2, 8)
        g = torch.Generator().manual_seed(50 + rank)
        upstream_fp32 = torch.randn(2, 8, width, generator=g, dtype=torch.float32)

        # 1) 4 策略（replicated / direct_all2all / hierarchical_all2all[coalesce=T/F] / intra_group_fsdp）前反向对齐。
        ref_table = EngramTable(logical_rows, width)
        with torch.no_grad():
            ref_table.weight.copy_(base_fp32)
        ref_out = ref_table(rows, dtype=torch.float32)
        ref_out.backward(upstream_fp32)
        assert ref_table.weight.grad is not None
        ref_grad = ref_table.weight.grad.detach().clone() / world_size
        dist.all_reduce(ref_grad, op=dist.ReduceOp.SUM)

        ib_elems_by_coalesce: dict[bool, int] = {}
        for idx, (policy, coalesce) in enumerate(
            [
                ("direct_all2all", True),
                ("direct_all2all", False),
                ("hierarchical_all2all", False),
                ("hierarchical_all2all", True),
                ("intra_group_fsdp", True),
                ("intra_group_fsdp", False),
            ]
        ):
            table = EngramTable(logical_rows, width, coalesce_requests=coalesce, grad_accum_dtype="fp32")
            with torch.no_grad():
                table.weight.copy_(base_fp32)
            table.apply_routing_policy(
                policy,  # type: ignore[arg-type]
                device="cpu",
                mesh_prefix=f"parity_{idx}",
                intra_group_size=2,
            )
            assert isinstance(table, HasLogicalRows)
            assert table.dcp_logical_rows() == {"weight": logical_rows}

            out = table(rows, dtype=torch.float32)
            assert torch.equal(out, ref_out), f"forward mismatch for {policy} coalesce={coalesce}"
            out.backward(upstream_fp32)
            assert table.weight.grad is not None
            rebuilt_grad = _reconstruct_logical_rows(table.weight.grad, logical_rows)
            assert ref_grad.norm().item() > 0
            torch.testing.assert_close(rebuilt_grad, ref_grad, rtol=1e-5, atol=1e-6)
            _assert_padding_zero(table.weight, logical_rows)
            _assert_padding_zero(table.weight.grad, logical_rows)
            if policy == "hierarchical_all2all":
                total_ib = torch.tensor([table.inter_node_lookup_elems], dtype=torch.long)
                dist.all_reduce(total_ib, op=dist.ReduceOp.SUM)
                ib_elems_by_coalesce[coalesce] = int(total_ib.item())

        # 机内 torch.unique 必须实质压降跨机 IB 查表流量（热点分布下 >40%）。
        assert ib_elems_by_coalesce[True] < 0.6 * ib_elems_by_coalesce[False], ib_elems_by_coalesce

        # 2) BF16 高频重复行精度证人：[128.0, 0.5*4] -> 130.0 / 4 = 32.5（纯 BF16 累加丢 0.5 得 32.0）。
        witness_rows = (
            torch.full((1, 5), 109, dtype=torch.long) if rank == 0 else torch.zeros((1, 5), dtype=torch.long)
        )
        witness_up = torch.zeros((1, 5, width), dtype=torch.bfloat16)
        if rank == 0:
            witness_up[0, :, 0] = torch.tensor([128.0, 0.5, 0.5, 0.5, 0.5], dtype=torch.bfloat16)
        bf16_base = base_fp32.to(torch.bfloat16)

        for idx, (policy, coalesce) in enumerate(
            [
                ("direct_all2all", True),
                ("direct_all2all", False),
                ("hierarchical_all2all", True),
                ("hierarchical_all2all", False),
                ("intra_group_fsdp", True),
            ]
        ):
            t_fp32 = EngramTable(logical_rows, width, coalesce_requests=coalesce, grad_accum_dtype="fp32")
            with torch.no_grad():
                t_fp32.weight.data = bf16_base.clone()
            t_fp32.apply_routing_policy(
                policy,  # type: ignore[arg-type]
                device="cpu",
                mesh_prefix=f"wit_{idx}",
                intra_group_size=2,
            )
            out_w = t_fp32(witness_rows, dtype=torch.bfloat16)
            out_w.backward(witness_up)
            assert t_fp32.weight.grad is not None
            g_full = _reconstruct_logical_rows(t_fp32.weight.grad, logical_rows)
            assert float(g_full[109, 0]) == 32.5, f"{policy} coalesce={coalesce}: got {float(g_full[109, 0])}"

        # 确认 grad_accum_dtype="table" 同样可执行并产出有效 BF16 梯度（CPU index_add_ 内部精度因后端而异，仅验有限与类型）。
        t_table = EngramTable(logical_rows, width, coalesce_requests=False, grad_accum_dtype="table")
        with torch.no_grad():
            t_table.weight.data = bf16_base.clone()
        t_table.apply_routing_policy("direct_all2all", device="cpu", mesh_prefix="wit_table")
        t_table(witness_rows, dtype=torch.bfloat16).backward(witness_up)
        assert t_table.weight.grad is not None and t_table.weight.grad.dtype == torch.bfloat16
        assert bool(torch.isfinite(_reconstruct_logical_rows(t_table.weight.grad, logical_rows)).all())

        # 3) 冻结 intra_group_fsdp 表（requires_grad=False）前向无梯度、结果与整表一致且单次前向后立刻 reshard。
        t_frozen = EngramTable(logical_rows, width)
        with torch.no_grad():
            t_frozen.weight.copy_(base_fp32)
        t_frozen.requires_grad_(False)
        t_frozen.apply_routing_policy(
            "intra_group_fsdp",
            device="cpu",
            mesh_prefix="frozen_fsdp",
            intra_group_size=2,
            frozen_dtype=torch.bfloat16,
        )
        frozen_out = t_frozen(rows, dtype=torch.bfloat16)
        assert not frozen_out.requires_grad and frozen_out.dtype == torch.bfloat16
        assert torch.equal(frozen_out, F.embedding(rows, bf16_base))
        frozen_pg = _get_fsdp_state(t_frozen)
        assert frozen_pg is not None and all(p.sharded_state.name == "SHARDED" for p in frozen_pg.fsdp_params)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _worker_mixed_precision_empty_buckets(rank: int, world_size: int, store: Path) -> None:
    """回归 F1：FP32 权重 + BF16 前向 + coalesce_requests=True 下空代理 lane 与空 rank
    反向线宽一致。"""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        logical_rows, width = 113, 8
        torch.manual_seed(11)
        base_fp32 = torch.randn(logical_rows, width, dtype=torch.float32)

        def _ref_bf16_grad(rows: torch.Tensor, upstream_bf16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            ref = EngramTable(logical_rows, width)
            with torch.no_grad():
                ref.weight.copy_(base_fp32)
            ref_out = ref(rows, dtype=torch.bfloat16)
            ref_out.backward(upstream_bf16)
            assert ref.weight.grad is not None
            grad = ref.weight.grad.detach().clone() / world_size
            dist.all_reduce(grad, op=dist.ReduceOp.SUM)
            return ref_out, grad

        # 1) hierarchical_all2all（4 卡 G=2）：Node 0 仅查 lane 0（proxy lane 1 收到 0 行），Node 1 仅查 lane 1（proxy lane 0 收到 0 行）。
        lane_rows = (
            torch.tensor([[0, 60, 0, 60]], dtype=torch.long)
            if rank in (0, 1)
            else torch.tensor([[30, 90, 30, 90]], dtype=torch.long)
        )
        g_lane = torch.Generator().manual_seed(70 + rank)
        lane_up = torch.randn(1, 4, width, generator=g_lane, dtype=torch.bfloat16)
        ref_lane_out, ref_lane_grad = _ref_bf16_grad(lane_rows, lane_up)

        t_hier = EngramTable(logical_rows, width, coalesce_requests=True, grad_accum_dtype="fp32")
        with torch.no_grad():
            t_hier.weight.copy_(base_fp32)
        t_hier.apply_routing_policy("hierarchical_all2all", device="cpu", mesh_prefix="f1_hier", intra_group_size=2)
        out_hier = t_hier(lane_rows, dtype=torch.bfloat16)
        assert torch.equal(out_hier, ref_lane_out)
        out_hier.backward(lane_up)
        assert t_hier.weight.grad is not None
        assert ref_lane_grad.norm().item() > 0
        torch.testing.assert_close(
            _reconstruct_logical_rows(t_hier.weight.grad, logical_rows), ref_lane_grad, rtol=1e-5, atol=1e-6
        )

        # 2) direct_all2all & intra_group_fsdp：rank 0 传空输入 (1, 0)，其余 rank 命中包含 rank 0 所持行在内的全表行。
        empty_rows = (
            torch.empty((1, 0), dtype=torch.long)
            if rank == 0
            else torch.tensor([[0, 35, 65, 95, 0]], dtype=torch.long)
        )
        g_empty = torch.Generator().manual_seed(90 + rank)
        empty_up = (
            torch.empty((1, 0, width), dtype=torch.bfloat16)
            if rank == 0
            else torch.randn(1, 5, width, generator=g_empty, dtype=torch.bfloat16)
        )
        ref_empty_out, ref_empty_grad = _ref_bf16_grad(empty_rows, empty_up)

        for policy in ("direct_all2all", "intra_group_fsdp"):
            t_empty = EngramTable(logical_rows, width, coalesce_requests=True, grad_accum_dtype="fp32")
            with torch.no_grad():
                t_empty.weight.copy_(base_fp32)
            t_empty.apply_routing_policy(
                policy,  # type: ignore[arg-type]
                device="cpu",
                mesh_prefix=f"f1_{policy}",
                intra_group_size=2,
            )
            out_empty = t_empty(empty_rows, dtype=torch.bfloat16)
            assert torch.equal(out_empty, ref_empty_out)
            out_empty.backward(empty_up)
            assert t_empty.weight.grad is not None
            assert ref_empty_grad.norm().item() > 0
            torch.testing.assert_close(
                _reconstruct_logical_rows(t_empty.weight.grad, logical_rows), ref_empty_grad, rtol=1e-5, atol=1e-6
            )
            _assert_padding_zero(t_empty.weight.grad, logical_rows)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _worker_replicated_outer_fsdp(rank: int, world_size: int, store: Path) -> None:
    """回归 F2：replicated 策略在外层 fully_shard 下（1 卡与 2 卡，含默认 bypass/prefetch 与
    AC）留在层内查表。"""
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        gen = torch.Generator().manual_seed(300 + rank)
        ids = torch.randint(0, len(TOKENS), (1, 8), generator=gen)
        seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")

        def _build_and_run(
            policy: str, *, recompute_ratio: float, prefix: str
        ) -> tuple[float, list[torch.Tensor], list[int]]:
            torch.manual_seed(29)
            cfg = _tiny_model_config(
                routing_policy=policy,
                bypass_lookup_on_recompute=True,
                prefetch_across_layers=True,
            )
            assert cfg.engram is not None
            cfg.engram = cfg.engram.model_copy(update={"layer_ids": [1, 3], "num_embeddings": [113, 253]})
            cfg.mesh_prefix = prefix
            p1, p2, p3, p4, p5 = _runtime_cpu_patches()
            with p1, p2, p3, p4, p5:
                with torch.device("meta"):
                    model = cfg.build()
                model.fully_shard(
                    FSDPConfig(
                        torch_compile=False,
                        recompute_ratio=recompute_ratio,
                        param_dtype=torch.bfloat16,
                        reduce_dtype=torch.float32,
                    ),
                    materialize_device="cpu",
                )
                torch.manual_seed(29)
                model.init_weights()

            tables = model._engram_tables()
            assert len(tables) == 2
            with torch_moe_path():
                out = model(seq_ctx, None)
                logits = out.logits.to_local() if isinstance(out.logits, DTensor) else out.logits
                loss = F.cross_entropy(logits[0, :-1].float(), ids[0, 1:])
                loss.backward()

            grads: list[torch.Tensor] = []
            comm_counts: list[int] = []
            for table in tables:
                assert table.weight.grad is not None
                grads.append(_reconstruct_logical_rows(table.weight.grad, table.num_embeddings))
                comm_counts.append(table.lookup_comm_count)
                if policy == "replicated":
                    assert not table.split_by_rows
            return float(loss.detach()), grads, comm_counts

        loss_rep, grads_rep, comms_rep = _build_and_run("replicated", recompute_ratio=0.0, prefix=f"rep_w{world_size}")
        assert comms_rep == [0, 0], f"replicated under outer FSDP must never trigger sparse comm: {comms_rep}"

        # 叠加重入 AC，确认外层 FSDP replicated 表在重算期同样留在层内正常前反向且 lookup_comm_count == 0。
        loss_rep_ac, grads_rep_ac, comms_rep_ac = _build_and_run(
            "replicated", recompute_ratio=1.0, prefix=f"rep_ac_w{world_size}"
        )
        assert comms_rep_ac == [0, 0]
        torch.testing.assert_close(torch.tensor(loss_rep_ac), torch.tensor(loss_rep), rtol=1e-5, atol=1e-6)
        for g_ac, g_ref in zip(grads_rep_ac, grads_rep):
            assert g_ref.norm().item() > 0
            torch.testing.assert_close(g_ac, g_ref, rtol=1e-5, atol=1e-6)

        if world_size == 2:
            loss_direct, grads_direct, comms_direct = _build_and_run(
                "direct_all2all", recompute_ratio=0.0, prefix="direct_w2"
            )
            assert comms_direct == [1, 1]
            torch.testing.assert_close(torch.tensor(loss_rep), torch.tensor(loss_direct), rtol=1e-4, atol=1e-4)
            for g_rep, g_dir in zip(grads_rep, grads_direct):
                assert g_dir.norm().item() > 0
                torch.testing.assert_close(g_rep, g_dir, rtol=1e-2, atol=1e-2)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _runtime_cpu_patches():
    return (
        patch("torch.cuda.Stream"),
        patch("torch.accelerator.synchronize", lambda *_args, **_kwargs: None),
        patch.object(DEVICE_MODULE, "empty_cache", create=True),
        patch("xtuner.v1.model.hf.checkpoint_io.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
        patch("xtuner.v1.engine.train_engine.profile_time_and_memory", lambda *_args, **_kwargs: nullcontext()),
    )


def _deterministic_step(engine: Any, grad_value: float) -> None:
    engine.optimizer.zero_grad()
    for param in engine.model.parameters():
        if param.requires_grad:
            param.grad = torch.full_like(param, grad_value)
    engine.optimizer.step()


def _worker_dcp_save_4rank(rank: int, world_size: int, store: Path, workdir: Path) -> None:
    from xtuner.v1.engine.train_engine import TrainEngine

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        source = workdir / "source_hf"
        if rank == 0:
            source.mkdir(exist_ok=True)
            (source / "config.json").write_text(json.dumps({"model_type": "deepseek_v41"}))
        dist.barrier()

        logical_rows = 115
        p1, p2, p3, p4, p5 = _runtime_cpu_patches()
        with p1, p2, p3, p4, p5:
            for opt_name, opt_cfg in (
                ("adamw", AdamWConfig(lr=0.01, foreach=False)),
                ("muon", MuonConfig(lr=0.01)),
            ):
                torch.manual_seed(17)
                cfg = _tiny_model_config(
                    num_embeddings=logical_rows, routing_policy="intra_group_fsdp", intra_group_size=2
                )
                cfg.mesh_prefix = f"save4_{opt_name}"
                fsdp_cfg = FSDPConfig(torch_compile=False, param_dtype=torch.float32, reduce_dtype=torch.float32)
                engine = TrainEngine(cfg, opt_cfg, fsdp_cfg)
                model = cast(Any, engine.model)
                model.init_weights()
                model.set_hf(source)

                table_mod = model._engram_tables()[0]
                table_param = table_mod.weight
                assert isinstance(table_mod, FSDPModule)
                assert cast(Any, table_mod).storage_rows == 116
                assert cast(Any, table_mod).dcp_logical_rows() == {"weight": logical_rows}

                # 先跑 1 步产生非零优化器一二阶矩，再蓄意污染尾部 padding 行（行 115），验证 save 时剥离。
                _deterministic_step(engine, 0.25)
                saved_weight = _reconstruct_logical_rows(table_param, logical_rows)
                state = engine.optimizer.state[table_param]
                moment_keys = ("exp_avg", "exp_avg_sq") if opt_name == "adamw" else ("momentum", "variance")
                saved_moments = {k: _reconstruct_logical_rows(state[k], logical_rows) for k in moment_keys}

                with torch.no_grad():
                    for tensor in (table_param, *(state[k] for k in moment_keys)):
                        loc = tensor.to_local()
                        for run in RuntimeLayout.from_dtensor(tensor).owned_runs():
                            valid = max(0, min(run.local_size, logical_rows - run.global_offset[0]))
                            if valid < run.local_size:
                                loc.narrow(0, run.local_start + valid, run.local_size - valid).fill_(777.0)

                dcp_dir = workdir / f"dcp_{opt_name}"
                engine.save_dcp(dcp_dir)
                if opt_name == "adamw":
                    # 回归 F4.1：HasLogicalRows 在 CheckpointIO.init_load_spec 设置 origin_shape=(115, 4)，
                    # get_hf_param 与 iter_hf_buckets 均自动裁掉尾部 777.0 对齐 padding 行。
                    model.checkpoint_io.init_load_spec()
                    table_spec = model.checkpoint_io.load_spec_mapping[TABLE_KEY]
                    assert table_spec.origin_shape == (logical_rows, 4)
                    gathered_items = list(
                        model.checkpoint_io.get_hf_param(
                            [(table_param, table_spec)], dtype=torch.float32, device="cpu"
                        )
                    )
                    assert len(gathered_items) == 1 and gathered_items[0][0] == [TABLE_KEY]
                    assert tuple(gathered_items[0][1][0].shape) == (logical_rows, 4)
                    assert torch.equal(gathered_items[0][1][0], saved_weight)
                    bucket_table = next(
                        bucket[TABLE_KEY]
                        for bucket, _ in model.checkpoint_io.iter_hf_buckets(dtype=torch.bfloat16, device="cpu")
                        if TABLE_KEY in bucket
                    )
                    assert tuple(bucket_table.shape) == (logical_rows, 4)
                    assert torch.equal(bucket_table, saved_weight.to(torch.bfloat16))

                    engine.save_hf(workdir / "hf_from_4rank", save_dtype=torch.bfloat16)
                    # 回归 F4.3：save_dtype=torch.float8_e4m3fn 时分片 Engram 表保持 BF16 落盘不抛 KeyError。
                    engine.save_hf(workdir / "hf_fp8_from_4rank", save_dtype=torch.float8_e4m3fn)

                # 把被污染的 padding 清回 0 后再走 1 步 -0.5 梯度，记录期望的续训下一步权重。
                with torch.no_grad():
                    for tensor in (table_param, *(state[k] for k in moment_keys)):
                        loc = tensor.to_local()
                        for run in RuntimeLayout.from_dtensor(tensor).owned_runs():
                            valid = max(0, min(run.local_size, logical_rows - run.global_offset[0]))
                            if valid < run.local_size:
                                loc.narrow(0, run.local_start + valid, run.local_size - valid).zero_()
                _deterministic_step(engine, -0.5)
                next_weight = _reconstruct_logical_rows(table_param, logical_rows)
                if rank == 0:
                    torch.save(
                        {"weight": saved_weight, "moments": saved_moments, "next_weight": next_weight},
                        workdir / f"ref_{opt_name}.pt",
                    )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _worker_dcp_load_6rank(rank: int, world_size: int, store: Path, workdir: Path) -> None:
    from xtuner.v1.engine.train_engine import TrainEngine

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        logical_rows = 115
        hf_dir = workdir / "hf_from_4rank"
        # 校验 4 卡 intra_group_fsdp（storage_rows=116）导出的 safetensors 严格只含 115 逻辑行！
        index = json.loads((hf_dir / "model.safetensors.index.json").read_text())["weight_map"]
        engram_file = hf_dir / index[TABLE_KEY]
        ref_adamw = torch.load(workdir / "ref_adamw.pt", weights_only=True)
        with safe_open(engram_file, framework="pt") as file:
            saved_hf_table = file.get_tensor(TABLE_KEY)
            assert tuple(saved_hf_table.shape) == (logical_rows, 4)
            assert torch.equal(saved_hf_table, ref_adamw["weight"].to(torch.bfloat16))

        # 校验 FP8 导出时 Engram 表保持 BF16 且逻辑行完整。
        fp8_dir = workdir / "hf_fp8_from_4rank"
        fp8_index = json.loads((fp8_dir / "model.safetensors.index.json").read_text())["weight_map"]
        with safe_open(fp8_dir / fp8_index[TABLE_KEY], framework="pt") as file:
            fp8_engram = file.get_tensor(TABLE_KEY)
            assert fp8_engram.dtype == torch.bfloat16
            assert tuple(fp8_engram.shape) == (logical_rows, 4)
            assert torch.equal(fp8_engram, ref_adamw["weight"].to(torch.bfloat16))

        p1, p2, p3, p4, p5 = _runtime_cpu_patches()
        with p1, p2, p3, p4, p5:
            # 分别在 6 卡 direct_all2all（115 不均分：20*5+15）和 6 卡 intra_group_fsdp（intra_group_size=3，padded 120）加载！
            for target_policy, group_size in (("direct_all2all", 3), ("intra_group_fsdp", 3)):
                for opt_name, opt_cfg in (
                    ("adamw", AdamWConfig(lr=0.01, foreach=False)),
                    ("muon", MuonConfig(lr=0.01)),
                ):
                    ref = torch.load(workdir / f"ref_{opt_name}.pt", weights_only=True)
                    torch.manual_seed(99)
                    cfg = _tiny_model_config(
                        num_embeddings=logical_rows,
                        routing_policy=target_policy,
                        intra_group_size=group_size,
                    )
                    cfg.mesh_prefix = f"load6_{target_policy}_{opt_name}"
                    fsdp_cfg = FSDPConfig(torch_compile=False, param_dtype=torch.float32, reduce_dtype=torch.float32)
                    engine = TrainEngine(cfg, opt_cfg, fsdp_cfg)
                    model = cast(Any, engine.model)
                    model.init_weights()

                    table_mod = model._engram_tables()[0]
                    table_param = table_mod.weight
                    if target_policy == "intra_group_fsdp":
                        assert table_mod.storage_rows == 120
                    else:
                        assert table_mod.storage_rows == logical_rows

                    # 蓄意写入脏值，确保 load_dcp 覆盖有效行并清零所有新拓扑 padding 尾！
                    with torch.no_grad():
                        table_param.to_local().fill_(-99.0)

                    engine.load_dcp(workdir / f"dcp_{opt_name}")
                    loaded_w = _reconstruct_logical_rows(table_param, logical_rows)
                    assert torch.equal(loaded_w, ref["weight"]), f"{target_policy}/{opt_name} weight mismatch"
                    _assert_padding_zero(table_param, logical_rows)

                    state = engine.optimizer.state[table_param]
                    for m_key, expected_m in ref["moments"].items():
                        loaded_m = _reconstruct_logical_rows(state[m_key], logical_rows)
                        assert torch.equal(loaded_m, expected_m), f"{target_policy}/{opt_name} {m_key} mismatch"
                        _assert_padding_zero(state[m_key], logical_rows)

                    # 续训再跑同样梯度 -0.5，验证优化器步进结果 100% 一致！
                    _deterministic_step(engine, -0.5)
                    stepped_w = _reconstruct_logical_rows(table_param, logical_rows)
                    torch.testing.assert_close(stepped_w, ref["next_weight"], rtol=1e-5, atol=1e-6)

                    # 跨拓扑 HF from_hf(strict=True) 重读，验证逻辑行一致且新 padding 尾全零。
                    if opt_name == "adamw":
                        with torch.no_grad():
                            table_param.to_local().fill_(-42.0)
                        _, unloaded, missing = model.from_hf(hf_dir, strict=True)
                        assert not unloaded and not missing
                        hf_loaded = _reconstruct_logical_rows(table_param, logical_rows)
                        assert torch.equal(hf_loaded, ref["weight"].to(torch.bfloat16).to(torch.float32))
                        _assert_padding_zero(table_param, logical_rows)

                        # 回归 F4.2：prepare_hf 跳过自定义分片 Engram 表全量 CPU 预读，
                        # materialize_prepared_hf 按本卡 owned_runs 流式加载并经 on_weights_materialized 重建 engram_hash。
                        expected_hash = {n: b.clone() for n, b in model.engram_hash.named_buffers()}
                        with torch.no_grad():
                            table_param.to_local().fill_(-99.0)
                            for _, buf in model.engram_hash.named_buffers():
                                buf.fill_(-12345)
                        prepared = model.prepare_hf(hf_dir, strict=True)
                        assert TABLE_KEY in prepared.deferred_custom_keys
                        assert TABLE_KEY not in prepared.load_plans
                        model.materialize_prepared_hf(prepared, device="cpu")
                        staged_loaded = _reconstruct_logical_rows(table_param, logical_rows)
                        assert torch.equal(staged_loaded, ref["weight"].to(torch.bfloat16).to(torch.float32))
                        _assert_padding_zero(table_param, logical_rows)
                        for bname, buf in model.engram_hash.named_buffers():
                            assert torch.equal(buf, expected_hash[bname]), bname
        # 回归 F5：6 卡同时支持 intra_group_size=2 与 3；同配置重复分片幂等，切不同 intra_group_size 必须 fail-fast。
        t_idem = EngramTable(logical_rows, 4)
        t_idem.apply_routing_policy("hierarchical_all2all", device="cpu", mesh_prefix="f5_idem_g2", intra_group_size=2)
        t_idem.apply_routing_policy("hierarchical_all2all", device="cpu", mesh_prefix="f5_idem_g2", intra_group_size=2)
        with pytest.raises(RuntimeError, match="already sharded"):
            t_idem.apply_routing_policy(
                "hierarchical_all2all", device="cpu", mesh_prefix="f5_idem_g3", intra_group_size=3
            )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _worker_microbatch_cache(rank: int, world_size: int, store: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        logical_rows = 113
        num_mbs = 3

        def _make_batch(mb_idx: int) -> dict[str, Any]:
            gen = torch.Generator().manual_seed(200 + mb_idx * 10 + rank)
            ids = torch.randint(0, len(TOKENS), (1, 8), generator=gen)
            seq_ctx = SequenceContext.from_input_ids((ids,), device="cpu")
            return {"seq_ctx": seq_ctx, "ids": ids}

        batches = [_make_batch(mb) for mb in range(num_mbs)]

        def _run_cached_vs_uncached(
            cache_enabled: bool, prefix: str
        ) -> tuple[list[float], torch.Tensor, torch.Tensor, int, list[bool], bool]:
            torch.manual_seed(13)
            cfg = _tiny_model_config(
                num_embeddings=logical_rows,
                routing_policy="intra_group_fsdp",
                intra_group_size=2,
                cache_unsharded_across_microbatches=cache_enabled,
            )
            cfg.mesh_prefix = prefix
            p1, p2, p3, p4, p5 = _runtime_cpu_patches()
            with p1, p2, p3, p4, p5:
                # 覆盖真实生产路径：meta 设备建图 + bf16/fp32 混精 FSDPConfig + cast_trainable_params_to_fp32 顺序安全。
                with torch.device("meta"):
                    model = cfg.build()
                model.fully_shard(
                    FSDPConfig(
                        torch_compile=False,
                        recompute_ratio=0.0,
                        param_dtype=torch.bfloat16,
                        reduce_dtype=torch.float32,
                    ),
                    materialize_device="cpu",
                )
                torch.manual_seed(13)
                model.init_weights()

            table = model._engram_tables()[0]
            assert isinstance(table, FSDPModule)
            assert table.weight.dtype == torch.float32
            pg = _get_fsdp_state(table)
            assert pg is not None and any(p.sharded_param is table.weight for p in pg.fsdp_params)
            orig_unshard = pg.unshard
            real_unshards = [0]

            def _counted_unshard(*args: Any, **kwargs: Any) -> Any:
                # 仅统计真正发起 all-gather 的调用（通过 _all_gather_result None -> 非 None 跃迁判定）。
                had_pending = pg._all_gather_result is not None
                res = orig_unshard(*args, **kwargs)
                if not had_pending and pg._all_gather_result is not None:
                    real_unshards[0] += 1
                return res

            pg.unshard = _counted_unshard

            losses: list[float] = []
            reduce_flags: list[bool] = []
            sharded_after_mb0_fwd = False
            outputs = []
            with torch_moe_path():
                model.pre_micro_batch_forward(cast(Any, [{"seq_ctx": b["seq_ctx"]} for b in batches]))
                for mb_idx, b in enumerate(batches):
                    out = model(b["seq_ctx"], None)
                    reduce_flags.append(bool(pg.reduce_grads))
                    if mb_idx == 0:
                        sharded_after_mb0_fwd = all(p.sharded_state.name == "SHARDED" for p in pg.fsdp_params)
                    logits = out.logits.to_local() if isinstance(out.logits, DTensor) else out.logits
                    loss = F.cross_entropy(logits[0, :-1].float(), b["ids"][0, 1:])
                    losses.append(float(loss.detach()))
                    loss.backward()
                    outputs.append(out)
                model.post_micro_batch_forward(outputs)
            model.scale_and_reduce_grad()

            assert all(p.sharded_state.name == "SHARDED" for p in pg.fsdp_params)
            assert table.weight.grad is not None
            table_grad = _reconstruct_logical_rows(table.weight.grad, logical_rows)
            wkv_grad = model.layers["1"].engram.wkv.weight.grad
            assert wkv_grad is not None
            wkv_full = (
                wkv_grad.full_tensor().detach().clone() if isinstance(wkv_grad, DTensor) else wkv_grad.detach().clone()
            )
            return losses, table_grad, wkv_full, real_unshards[0], reduce_flags, sharded_after_mb0_fwd

        (
            losses_uncached,
            g_tab_uncached,
            g_wkv_uncached,
            unshards_uncached,
            reduce_uncached,
            sharded_after_fwd_uncached,
        ) = _run_cached_vs_uncached(False, "mb_off")
        (
            losses_cached,
            g_tab_cached,
            g_wkv_cached,
            unshards_cached,
            reduce_cached,
            sharded_after_fwd_cached,
        ) = _run_cached_vs_uncached(True, "mb_on")

        # 回归 F3.2：cache=False 时每微批前向后立即 reshard 释放显存（2*K 次真正 unshard），
        # 但 ReduceScatter 仍与 cache=True 一样仅在末微批（is_last_step）触发一次。
        assert sharded_after_fwd_uncached, "cache=False must reshard after forward to release memory per layer"
        assert not sharded_after_fwd_cached, "cache=True must keep table unsharded across microbatches"
        assert reduce_uncached == [False, False, True], reduce_uncached
        assert reduce_cached == [False, False, True], reduce_cached
        assert unshards_uncached == 2 * num_mbs, (
            f"expected {2 * num_mbs} real unshards (fwd+bwd per MB) when cache=False, got {unshards_uncached}"
        )
        assert unshards_cached == 1, (
            f"expected 1 unshard across {num_mbs} microbatches when cache=True, got {unshards_cached}"
        )
        assert g_tab_uncached.norm().item() > 0
        assert g_wkv_uncached.norm().item() > 0
        torch.testing.assert_close(torch.tensor(losses_cached), torch.tensor(losses_uncached), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(g_tab_cached, g_tab_uncached, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(g_wkv_cached, g_wkv_uncached, rtol=1e-5, atol=1e-6)

        # 回归 F3.2（Domino intra_layer_micro_batch=2）：微批计数按单次 forward() 推进，
        # 冻结与可训练 intra_group_fsdp 表均不在末步序列 0/1 间提前翻转 reshard_after_forward。
        dom_batches = [_make_batch(mb) for mb in range(4)]

        def _build_domino_model(prefix: str, *, freeze_engram: bool) -> Any:
            torch.manual_seed(13)
            cfg = _tiny_model_config(
                num_embeddings=logical_rows,
                routing_policy="intra_group_fsdp",
                intra_group_size=2,
                cache_unsharded_across_microbatches=False,
            )
            cfg.mesh_prefix = prefix
            cfg.freeze_engram_tables = freeze_engram
            p1, p2, p3, p4, p5 = _runtime_cpu_patches()
            with p1, p2, p3, p4, p5:
                with torch.device("meta"):
                    m = cfg.build()
                m.fully_shard(
                    FSDPConfig(
                        torch_compile=False,
                        recompute_ratio=0.0,
                        param_dtype=torch.float32,
                        reduce_dtype=torch.float32,
                    ),
                    materialize_device="cpu",
                )
                torch.manual_seed(13)
                m.init_weights()
            return m

        dom_model = _build_domino_model("dom_train", freeze_engram=False)
        dom_table = dom_model._engram_tables()[0]
        dom_pg = _get_fsdp_state(dom_table)
        assert dom_pg is not None
        dom_reduce_flags: list[bool] = []
        dom_seen_steps: list[int] = []
        with torch_moe_path(), patch("xtuner.v1.loss.ce_loss.DEVICE", "cpu"):
            dom_items = [{"seq_ctx": b["seq_ctx"], "shifted_labels": b["ids"].roll(-1, dims=1)} for b in dom_batches]
            dom_lcs = dom_model.build_loss_ctx_batch(dom_items, sp_mesh=None)
            dom_model.pre_micro_batch_forward(dom_items)
            for step_start in (0, 2):
                out_dom = dom_model(
                    [dom_batches[step_start]["seq_ctx"], dom_batches[step_start + 1]["seq_ctx"]],
                    [dom_lcs[step_start], dom_lcs[step_start + 1]],
                )
                dom_reduce_flags.append(bool(dom_pg.reduce_grads))
                dom_seen_steps.append(dom_model._engram_mb_seen)
                out_dom.loss.backward()
            dom_model.post_micro_batch_forward([])
        dom_model.scale_and_reduce_grad()
        assert dom_seen_steps == [2, 4], dom_seen_steps
        assert dom_reduce_flags == [False, True], dom_reduce_flags
        assert all(p.sharded_state.name == "SHARDED" for p in dom_pg.fsdp_params)
        assert dom_table.weight.grad is not None
        dom_grad = _reconstruct_logical_rows(dom_table.weight.grad, logical_rows)
        assert dom_grad.norm().item() > 0

        # 对比同 4 条样本的逐微批参考梯度（验证 Domino 计数修复后梯度严格对齐）。
        seq_model = _build_domino_model("dom_seq_ref", freeze_engram=False)
        with torch_moe_path(), patch("xtuner.v1.loss.ce_loss.DEVICE", "cpu"):
            seq_items = [{"seq_ctx": b["seq_ctx"], "shifted_labels": b["ids"].roll(-1, dims=1)} for b in dom_batches]
            seq_lcs = seq_model.build_loss_ctx_batch(seq_items, sp_mesh=None)
            seq_model.pre_micro_batch_forward(seq_items)
            for idx in range(4):
                out_seq = seq_model(dom_batches[idx]["seq_ctx"], seq_lcs[idx])
                out_seq.loss.backward()
            seq_model.post_micro_batch_forward([])
        seq_model.scale_and_reduce_grad()
        seq_table = seq_model._engram_tables()[0]
        assert seq_table.weight.grad is not None
        seq_grad = _reconstruct_logical_rows(seq_table.weight.grad, logical_rows)
        assert seq_grad.norm().item() > 0
        torch.testing.assert_close(dom_grad, seq_grad, rtol=1e-5, atol=1e-6)

        # 冻结表 Domino：每 Domino 步内（2 条序列）仅 unshard 1 次，整步结束后立刻 reshard。
        frozen_dom = _build_domino_model("dom_frozen", freeze_engram=True)
        frozen_table = frozen_dom._engram_tables()[0]
        assert not frozen_table.weight.requires_grad
        frozen_pg = _get_fsdp_state(frozen_table)
        assert frozen_pg is not None
        orig_frozen_unshard = frozen_pg.unshard
        frozen_unshards = [0]

        def _count_frozen_unshard(*args: Any, **kwargs: Any) -> Any:
            had_pending = frozen_pg._all_gather_result is not None
            res = orig_frozen_unshard(*args, **kwargs)
            if not had_pending and frozen_pg._all_gather_result is not None:
                frozen_unshards[0] += 1
            return res

        frozen_pg.unshard = _count_frozen_unshard
        with torch_moe_path(), patch("xtuner.v1.loss.ce_loss.DEVICE", "cpu"):
            frozen_items = [
                {"seq_ctx": b["seq_ctx"], "shifted_labels": b["ids"].roll(-1, dims=1)} for b in dom_batches
            ]
            frozen_lcs = frozen_dom.build_loss_ctx_batch(frozen_items, sp_mesh=None)
            frozen_dom.pre_micro_batch_forward(frozen_items)
            for step_start in (0, 2):
                out_f = frozen_dom(
                    [dom_batches[step_start]["seq_ctx"], dom_batches[step_start + 1]["seq_ctx"]],
                    [frozen_lcs[step_start], frozen_lcs[step_start + 1]],
                )
                assert all(p.sharded_state.name == "SHARDED" for p in frozen_pg.fsdp_params)
                out_f.loss.backward()
            frozen_dom.post_micro_batch_forward([])
        assert frozen_unshards[0] == 2, f"expected 1 unshard per Domino step (total 2), got {frozen_unshards[0]}"

        # 验证异常兜底与单步退化安全：MB 0 后中途抛错必须自动 reshard 并恢复默认标志，后续独立 forward 正常收尾。
        torch.manual_seed(13)
        cfg_err = _tiny_model_config(
            num_embeddings=logical_rows,
            routing_policy="intra_group_fsdp",
            intra_group_size=2,
            cache_unsharded_across_microbatches=True,
        )
        cfg_err.mesh_prefix = "mb_err"
        p1, p2, p3, p4, p5 = _runtime_cpu_patches()
        with p1, p2, p3, p4, p5:
            with torch.device("meta"):
                model_err = cfg_err.build()
            model_err.fully_shard(
                FSDPConfig(
                    torch_compile=False, recompute_ratio=0.0, param_dtype=torch.bfloat16, reduce_dtype=torch.float32
                ),
                materialize_device="cpu",
            )
            torch.manual_seed(13)
            model_err.init_weights()

        table_err = model_err._engram_tables()[0]
        pg_err = _get_fsdp_state(table_err)
        assert pg_err is not None
        with torch_moe_path():
            model_err.pre_micro_batch_forward(cast(Any, [{"seq_ctx": b["seq_ctx"]} for b in batches]))
            out0 = model_err(batches[0]["seq_ctx"], None)
            out0.logits.float().mean().backward()
            # MB 0 结束后表仍保持 unsharded 缓存态
            assert any(p.sharded_state.name != "SHARDED" for p in pg_err.fsdp_params)
            # 在 MB 1 前向中注入异常，验证模型捕获后立刻 reshard
            with (
                patch.object(model_err.layers["2"], "forward", side_effect=RuntimeError("boom")),
                pytest.raises(RuntimeError, match="boom"),
            ):
                model_err(batches[1]["seq_ctx"], None)
            assert all(p.sharded_state.name == "SHARDED" for p in pg_err.fsdp_params)
            # 不经 pre_micro_batch_forward 直接独立前反向：单步结束后立刻 reshard，零显存泄漏
            model_err.zero_grad(set_to_none=True)
            out_solo = model_err(batches[0]["seq_ctx"], None)
            out_solo.logits.float().mean().backward()
            assert all(p.sharded_state.name == "SHARDED" for p in pg_err.fsdp_params)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestEngramV2RoutingParity:
    """Engram v2 四种路由策略数值对齐、跨机跳前去重降流与 BF16 高频重复行 FP32 累加精度测试。"""

    @pytest.fixture(autouse=True, params=["0", "1"], ids=["default", "deterministic_rows"])
    def _row_reduction(self, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
        # 子进程继承开关，两条路径都要对齐整表梯度，并覆盖中转卡去重与空桶。
        monkeypatch.setenv("DCP_DETERMINISTIC_ROWS", request.param)

    def test_four_policies_parity_coalescing_and_fp32_duplicate_witness(self, tmp_path: Path) -> None:
        # CPU+Gloo 4 卡对比 replicated/direct_all2all/hierarchical_all2all/intra_group_fsdp 前反向一致性与去重/FP32 精度。
        # 示例:
        #   4 卡 (intra_group_size=2, 113 行): 4 种策略前向逐位一致、梯度对标单卡均值 (rtol=1e-5)
        #   热点 ID: hierarchical coalesce=True 跨机流量 < 0.6 * coalesce=False
        #   重复行 BF16 梯度 [128.0, 0.5*4]: grad_accum_dtype="fp32" 得 32.5（纯 BF16 累加退化为 32.0）
        _spawn_workers("routing_parity", 4, tmp_path)

    def test_mixed_precision_empty_proxy_lane_and_empty_rank_backward_parity(self, tmp_path: Path) -> None:
        # 验证 FP32 主权重 + BF16 前向 + coalesce_requests=True 下空代理 lane 与空 rank 反向线宽全局一致不崩溃。
        # 示例:
        #   hierarchical(4r, G=2): Node 0 仅查 lane 0, Node 1 仅查 lane 1 -> 空 proxy lane 与对端线宽一致
        #   direct/intra_group_fsdp: rank 0 传空 (1, 0), 其余 rank 非空 -> 反向无字节错配且梯度对齐参考
        _spawn_workers("mixed_precision_empty_buckets", 4, tmp_path)


class TestEngramV2ReplicatedOuterFSDP:
    """Engram v2 ``routing_policy='replicated'`` 叠加外层 ``fully_shard``
    保持层内查表行为测试。"""

    def test_replicated_policy_under_outer_fsdp_1rank_and_2rank(self, tmp_path: Path) -> None:
        # 验证 replicated 策略在外层 fully_shard 下（1 卡与 2 卡，含默认 bypass/prefetch 与 AC）留在层内等待外层 unshard。
        # 示例:
        #   1 卡/2 卡 fully_shard(bf16/fp32) + replicated: 不提前提升查表，lookup_comm_count == 0
        #   2 卡 loss 与梯度对齐 direct_all2all
        _spawn_workers("replicated_outer_fsdp", 1, tmp_path)
        _spawn_workers("replicated_outer_fsdp", 2, tmp_path)


class TestEngramV2CrossTopologyResume:
    """Engram v2 跨卡数跨策略（4 卡 -> 6 卡）DCP 端到端续训（AdamW + Muon）与跨拓扑 HF 往返测试。"""

    def test_dcp_4_to_6_rank_cross_policy_adamw_muon_and_hf_roundtrip(self, tmp_path: Path) -> None:
        # 4 卡 intra_group_fsdp(115 逻辑行->116 padded, 污染 padding 尾) 保存 DCP(AdamW/Muon) 与 HF，
        # 6 卡 direct_all2all(115 不均分) 与 6 卡 intra_group_fsdp(120 padded) 加载后权重/动量/padding 清零/下一步一致。
        # 示例:
        #   save(4r, intra_group_fsdp, 116 rows, pad=777) -> load(6r, direct_all2all, 115 rows)
        #   save(4r, intra_group_fsdp, 116 rows, pad=777) -> load(6r, intra_group_fsdp, 120 rows, pad==0)
        _spawn_workers("dcp_save_4rank", 4, tmp_path)
        _spawn_workers("dcp_load_6rank", 6, tmp_path)


class TestEngramV2ResumeCompatibility:
    """Engram v2 续训配置门禁：允许拓扑策略自由变更，拦截哈希寻址不变量漂移。"""

    def test_resume_compatibility_allows_topology_change_and_rejects_addressing_drift(self, tmp_path: Path) -> None:
        # 改 routing_policy/intra_group_size/prefetch 允许续训；改 vocab_size/n_heads/num_embeddings 在 DCP 加载前校验即抛错。
        # 示例:
        #   saved: routing_policy="hierarchical_all2all", vocab_size=11
        #   resume with routing_policy="intra_group_fsdp", intra_group_size=4 -> 公开续训校验通过并返回保存配置
        #   resume with vocab_size=13 or n_heads=4 or num_embeddings=127 -> validate_resume_model_config 抛 ValueError
        saved_text_cfg = _tiny_model_config(routing_policy="hierarchical_all2all", intra_group_size=8)
        saved_dump = saved_text_cfg.model_dump(mode="json")

        # 1) 允许变更所有拓扑与执行字段（文本与 VL Compose 均通过）。
        topology_changed = _tiny_model_config(
            routing_policy="intra_group_fsdp",
            intra_group_size=4,
            coalesce_requests=False,
            grad_accum_dtype="table",
            cache_unsharded_across_microbatches=False,
            bypass_lookup_on_recompute=False,
            prefetch_across_layers=False,
            tokenizer_path="/other/tokenizer",
        )
        topology_changed.validate_resume_compatibility(saved_dump)

        vl_saved = DeepseekV41BaseConfig(
            text_config=saved_text_cfg,
            vision_config=DeepseekV41VisionConfig(
                num_hidden_layers=1, hidden_size=16, num_attention_heads=2, intermediate_size=32, patch_size=7
            ),
            projector_config=DeepseekV41AlignerConfig(vision_hidden_size=16, out_hidden_size=24),
        )
        vl_resumed = vl_saved.model_copy(update={"text_config": topology_changed})
        vl_resumed.validate_resume_compatibility(vl_saved.model_dump(mode="json"))

        # 2) 变更任一哈希寻址字段，通过公开 validate_resume_model_config（Trainer 加载前同一入口）验证立即 fail-fast
        ckpt_dir = tmp_path / "ckpt"
        write_resume_config_files(ckpt_dir, trainer_cfg=None, model_cfg=saved_text_cfg)

        validated = validate_resume_model_config(ckpt_dir, topology_changed)
        assert validated is not None and validated["engram"] == saved_dump["engram"]

        for bad_override in (
            {"vocab_size": 13},
            {"n_heads": 4},
            {"num_embeddings": 127},
            {"layer_ids": [2]},
            {"max_ngram_size": 3},
            {"head_dim": 8},
            {"pad_token_id": 0},
            {"compressed_vocab_size": 7},
        ):
            bad_cfg = _tiny_model_config(**bad_override)
            with pytest.raises(ValueError, match="Incompatible Engram addressing"):
                validate_resume_model_config(ckpt_dir, bad_cfg)

        disabled_cfg = saved_text_cfg.model_copy(update={"engram": None})
        with pytest.raises(ValueError, match="Incompatible Engram configuration"):
            validate_resume_model_config(ckpt_dir, disabled_cfg)


class TestEngramV2MicrobatchCache:
    """Engram v2 ``intra_group_fsdp`` 微批间 unshard 缓存与异常/收尾安全 reshard 测试。"""

    def test_intra_group_fsdp_microbatch_cache_reduces_unshards_and_reshards_on_error(self, tmp_path: Path) -> None:
        # K=3 微批下 cache=False 每步前向后 reshard（2*K 次真正 unshard）而 cache=True 仅 1 次，且两者仅末步
        # ReduceScatter、非零梯度一致；Domino（intra_layer_micro_batch=2）按 forward() 步计数且异常/单步均安全 reshard。
        # 示例:
        #   K=3 microbatches: cache=False -> 6 unshards (fwd+bwd), cache=True -> 1 unshard, reduce_grads=[F,F,T]
        #   Domino 2x2: seen=[2,4], reduce_grads=[F,T], frozen table unshards=2 (1/step)
        _spawn_workers("microbatch_cache", 4, tmp_path)


if __name__ == "__main__":
    mode = sys.argv[1]
    rank = int(sys.argv[2])
    world_size = int(sys.argv[3])
    store = Path(sys.argv[4])
    workdir = Path(sys.argv[5])
    if mode == "routing_parity":
        _worker_routing_parity(rank, world_size, store)
    elif mode == "mixed_precision_empty_buckets":
        _worker_mixed_precision_empty_buckets(rank, world_size, store)
    elif mode == "replicated_outer_fsdp":
        _worker_replicated_outer_fsdp(rank, world_size, store)
    elif mode == "dcp_save_4rank":
        _worker_dcp_save_4rank(rank, world_size, store, workdir)
    elif mode == "dcp_load_6rank":
        _worker_dcp_load_6rank(rank, world_size, store, workdir)
    elif mode == "microbatch_cache":
        _worker_microbatch_cache(rank, world_size, store)
    else:
        raise ValueError(f"Unknown worker mode: {mode}")
