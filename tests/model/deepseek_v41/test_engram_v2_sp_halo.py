# Copyright (c) OpenMMLab. All rights reserved.
"""Engram v2 SP 局部 n-1 前驱 Halo 哈希 0-bit 一致性测试（含 V41ImageMarkersExtra 零
AllGather 与回退路径）。

- TestEngramV2SPLocalHalo
  - test_sp_halo_zero_allgather_with_v41_image_markers_bitwise_parity
  - test_sp_halo_fallback_with_mm_token_type_ids_only_bitwise_parity
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import torch
import torch.distributed as dist
from tokenizers import Tokenizer, models

from transformers import PreTrainedTokenizerFast
from xtuner.v1.data_proto import ModalityId, SequenceContext
from xtuner.v1.data_proto.messages.deepseek_v41_chat import (
    IMAGE,
    IMAGE_END,
    IMAGE_NEW_LINE,
    IMAGE_START,
    TEXT,
    V41ImageMarkersExtra,
)
from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
from xtuner.v1.model.deepseek_v41 import text as text_mod
from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
from xtuner.v1.model.deepseek_v41.csa2.sequence import compression_aligned_row, shard_aligned_row
from xtuner.v1.model.deepseek_v41.csa2.sequence_parallel import all_gather_stretch
from xtuner.v1.model.deepseek_v41.engram import EngramConfig, compressed_token_map
from xtuner.v1.model.deepseek_v41.router import DeepseekV41NoAuxRouterConfig
from xtuner.v1.utils.dist_utils import get_device_mesh


TOKENS = {"[UNK]": 0, " The": 1, "the": 2, "THE": 3, "é": 4, "E": 5, " ": 6, "x": 7, "\ufffd": 8}


def _token_map() -> list[int]:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel(TOKENS, unk_token="[UNK]")), unk_token="[UNK]"
    )
    return list(compressed_token_map(tokenizer)[0])


def _build_vl_text_model() -> Any:
    cfg = DeepseekV41Config(
        vocab_size=64,
        max_position_embeddings=64,
        pad_token_id=2,
        eos_token_id=1,
        num_hidden_layers=4,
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
        router=DeepseekV41NoAuxRouterConfig(
            n_group=1,
            topk_group=1,
            scoring_func="sqrtsoftplus",
            norm_topk_prob=True,
            router_scaling_factor=1.5,
            router_bias_update_speed=0.0,
            vision_bias=True,
        ),
        compile_cfg=False,
        engram=EngramConfig(
            layer_ids=[1, 3],
            num_embeddings=[113, 253],
            max_ngram_size=4,
            vocab_size=11,
            n_heads=2,
            head_dim=4,
            pad_token_id=2,
            compressed_vocab_size=6,
            token_map=_token_map(),
            routing_policy="replicated",
        ),
    )
    with patch("torch.cuda.Stream"):
        model = cfg.build()
    model.to("cpu")
    model.init_weights()
    return model


def _packed_multimodal_rows() -> list[SequenceContext]:
    """Build multi-document packed rows with image spans crossing SP boundaries
    and varying tail padding."""
    rows: list[SequenceContext] = []
    # 文档 1 (len 11, 含中间图像 span [3..7]) + 文档 2 (len 9, 含首尾图像 span [0..3]) + 文档 3 (len 7) + padding 0/3/5
    doc1_markers = [TEXT, TEXT, TEXT, IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE, IMAGE_END, TEXT, TEXT, TEXT]
    doc2_markers = [IMAGE_START, IMAGE, IMAGE_END, TEXT, TEXT, TEXT, TEXT, TEXT, TEXT]
    doc3_markers = [TEXT, TEXT, TEXT, IMAGE_START, IMAGE, IMAGE_END, TEXT]
    base_markers = doc1_markers + doc2_markers + doc3_markers
    doc_lens = [len(doc1_markers), len(doc2_markers), len(doc3_markers)]

    gen = torch.Generator().manual_seed(2026)
    base_ids = torch.randint(0, len(TOKENS), (len(base_markers),), generator=gen).tolist()

    for padding in (0, 3, 5):
        ids = base_ids + [2] * padding
        markers_list = base_markers + [TEXT] * padding
        segments = [*doc_lens[:-1], doc_lens[-1] + padding] if padding else list(doc_lens)
        cu_seq_lens = torch.tensor([0, *torch.cumsum(torch.tensor(segments), 0).tolist()], dtype=torch.int32)
        markers = torch.tensor([markers_list], dtype=torch.long)
        mm_types = torch.where(
            markers != TEXT,
            torch.full_like(markers, int(ModalityId.IMAGE)),
            torch.full_like(markers, int(ModalityId.TEXT)),
        )
        rows.append(
            SequenceContext(
                input_ids=cast("torch.LongTensor", torch.tensor([ids], dtype=torch.long)),
                cu_seq_lens_q=cast("torch.IntTensor", cu_seq_lens),
                cu_seq_lens_k=cast("torch.IntTensor", cu_seq_lens),
                cu_seq_lens_q_cpu=cast("torch.IntTensor", cu_seq_lens),
                max_length_q=max(segments),
                max_length_k=max(segments),
                num_padding=padding,
                device="cpu",
                mm_token_type_ids=mm_types,
                extras={"v41_image_markers": V41ImageMarkersExtra(markers=markers)},
            )
        )
    return rows


def _worker_sp_halo(mode: str, rank: int, world_size: int, store: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{store}", rank=rank, world_size=world_size, timeout=timedelta(seconds=120)
    )
    try:
        sp_mesh = get_device_mesh("cpu", (world_size,), mesh_dim_names=(f"sp_halo_{mode}_{world_size}",))
        model = _build_vl_text_model()
        alignment = model._compression_alignment()

        for full_ctx in _packed_multimodal_rows():
            # SP=1 整行参考哈希
            aligned_ref = compression_aligned_row(full_ctx, alignment)
            ref_state = model.build_row_state(full_ctx, aligned_ref)
            assert ref_state.engram_hash_ids is not None

            # SP 切分上下文；fallback 模式去掉 v41_image_markers 仅留 mm_token_type_ids
            ctx_to_split = full_ctx if mode == "with_extra" else full_ctx.copy(extras={})
            sp_ctx = ctx_to_split.split(sp_mesh)
            shard = shard_aligned_row(sp_ctx, alignment, sp_mesh)

            ag_calls = [0]

            def _spy_all_gather(stretch: torch.Tensor, sh: Any) -> torch.Tensor:
                ag_calls[0] += 1
                return all_gather_stretch(stretch, sh)

            with patch.object(text_mod, "all_gather_stretch", side_effect=_spy_all_gather):
                sp_state = model.build_shard_row_state(sp_ctx, shard)

            assert sp_state.engram_hash_ids is not None
            if mode == "with_extra":
                # 携带 V41ImageMarkersExtra 时必须零 SP AllGather！
                assert ag_calls[0] == 0, f"expected 0 SP all_gather_stretch calls, got {ag_calls[0]}"
            else:
                # 仅带 mm_token_type_ids 回退路径走安全 all_gather_stretch
                assert ag_calls[0] == 1, f"expected 1 fallback all_gather_stretch call, got {ag_calls[0]}"

            # 先汇总全行再与 SP=1 整行参考比对（SP split 可能为整除 SP_SIZE 补尾 pad，所有原始对齐位必须 0-bit 严格一致）
            gathered = all_gather_stretch(sp_state.engram_hash_ids, shard)
            ref_len = ref_state.engram_hash_ids.shape[1]
            assert gathered.shape[1] >= ref_len
            assert torch.equal(gathered[:, :ref_len], ref_state.engram_hash_ids), (
                f"mode={mode} SP={world_size} rank={rank} full-row hash mismatch"
            )
            if gathered.shape[1] > ref_len:
                assert sp_state.row_token_valid is not None
                assert not bool(sp_state.row_token_valid[:, ref_len:].any())
            # 再核验本卡局部 halo 输出与整行参考切片（覆盖本卡内所有有效位置）逐位相等
            valid_local_end = min(shard.start + shard.length, ref_len)
            if valid_local_end > shard.start:
                local_count = valid_local_end - shard.start
                assert torch.equal(
                    sp_state.engram_hash_ids[:, :local_count],
                    ref_state.engram_hash_ids[:, shard.start : valid_local_end],
                )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _run_sp_mode(mode: str, tmp_path: Path) -> None:
    script = Path(__file__).resolve()
    repo_root = str(script.parents[3])
    worker_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
    }
    for world_size in (2, 4):
        store = tmp_path / f"store_{mode}_{world_size}"
        procs = [
            subprocess.Popen(
                [sys.executable, str(script), mode, str(rank), str(world_size), str(store)],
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
            assert rc == 0, f"{mode} SP={world_size} rank {rank} failed ({rc}):\n{out}\n{err}"


class TestEngramV2SPLocalHalo:
    """SP 局部 n-1 前驱 halo 哈希在多文档打包 + padding + 图像 span 下的 0-bit 一致性测试。"""

    def test_sp_halo_zero_allgather_with_v41_image_markers_bitwise_parity(self, tmp_path: Path) -> None:
        # 携带 V41ImageMarkersExtra 时，SP=2/4 下零 SP AllGather 且局部 halo 哈希与 SP=1 整行参考 torch.equal 0-bit 一致。
        # 示例:
        #   3 docs (11+9+7 tokens, 3 image spans) + padding (0/3/5), SP=2 & SP=4:
        #   all_gather_stretch calls == 0, torch.equal(sp_hash, full_hash[:, start:end]) == True
        _run_sp_mode("with_extra", tmp_path)

    def test_sp_halo_fallback_with_mm_token_type_ids_only_bitwise_parity(self, tmp_path: Path) -> None:
        # 仅提供 mm_token_type_ids（无 v41_image_markers）时安全回退，SP=2/4 下仍与 SP=1 整行参考 0-bit 一致。
        # 示例:
        #   extras={} + mm_token_type_ids, SP=2 & SP=4:
        #   fallback all_gather_stretch == 1, torch.equal(sp_hash, full_hash[:, start:end]) == True
        _run_sp_mode("fallback", tmp_path)


if __name__ == "__main__":
    _worker_sp_halo(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]))
