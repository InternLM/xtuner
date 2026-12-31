"""roll_sequence_context 双字段共存与 MTP SP 冗余通信清理公开行为测试（8A Stage 1 PR 1.1）。

- TestRollSequenceContextUnit
  - test_non_sp_dual_field_rolls_embeds_and_preserves_input_ids
  - test_text_only_roll_sequence_context_unchanged
  - test_roll_packed_tensor_vectorized_edge_cases_and_zero_item_sync
- TestRollSequenceContextSP
  - test_sp_dual_field_cpu_gloo_skips_id_gather_and_matches_reference
  - test_sp_dual_field_nccl_vlm_mtp_visual_gradient
"""

from __future__ import annotations

import copy
import os
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.device_mesh import init_device_mesh

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.decoder_layer import LayerForwardOutput
from xtuner.v1.module.mtp import MTPBlock, MTPConfig, MTPLayer, roll_packed_tensor, roll_sequence_context


class _PerTokenMTPDecoder(nn.Module):
    """逐 token 独立的轻量解码层（无跨位置混合），使非 SP 整段参考可按 shard 切片严格对照梯度。"""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.lin = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        seq_ctx: SequenceContext,
    ) -> LayerForwardOutput:
        out = torch.tanh(self.lin(hidden_states)) * seq_ctx.mask.unsqueeze(-1)
        return LayerForwardOutput(hidden_states=out)


def _build_mtp_block(hidden_size: int, num_layers: int = 2) -> MTPBlock:
    torch.manual_seed(123)
    layers = [
        MTPLayer(
            hidden_size=hidden_size,
            rms_norm_eps=1e-6,
            rms_norm_type="default",
            decoder_layer=_PerTokenMTPDecoder(hidden_size),
        )
        for _ in range(num_layers)
    ]
    return MTPBlock(
        mtp_config=MTPConfig(num_layers=num_layers, share_weights=False, use_local_future_embeddings=False),
        mtp_layers=layers,
    )


class TestRollSequenceContextUnit:
    """验证非分布式下 roll_sequence_context 对双字段与纯文本输入的滚动语义。"""

    def test_non_sp_dual_field_rolls_embeds_and_preserves_input_ids(self) -> None:
        # 验证双字段时 inputs_embeds 按 pack 边界滚动、input_ids 保留原值不重复 roll
        ids = cast(torch.LongTensor, torch.arange(1, 8, dtype=torch.long).unsqueeze(0))
        cu = torch.IntTensor([0, 3, 7])
        embeds = cast(torch.FloatTensor, torch.arange(14, dtype=torch.float32).reshape(1, 7, 2).requires_grad_(True))
        ctx = SequenceContext(
            input_ids=ids,
            inputs_embeds=embeds,
            cu_seq_lens_q=cu,
            cu_seq_lens_k=cu,
            max_length_q=4,
            max_length_k=4,
            num_padding=0,
        )
        rolled = roll_sequence_context(ctx, shifts=-1)

        expected_embeds = roll_packed_tensor(embeds, cu, shifts=-1, dim=-2)
        torch.testing.assert_close(rolled.inputs_embeds, expected_embeds)
        assert rolled.inputs_embeds is not embeds
        assert rolled.input_ids is ids and torch.equal(rolled.input_ids, ids)
        assert ctx.input_ids is ids and torch.equal(ctx.input_ids, ids)
        assert rolled.sequence_parallel_mesh is None

    def test_text_only_roll_sequence_context_unchanged(self) -> None:
        # 验证无 inputs_embeds 的纯文本输入仍滚动 input_ids 并将 pack 末尾填 0
        ids = cast(torch.LongTensor, torch.arange(1, 8, dtype=torch.long).unsqueeze(0))
        cu = torch.IntTensor([0, 3, 7])
        ctx = SequenceContext(input_ids=ids, cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=4, max_length_k=4)
        rolled = roll_sequence_context(ctx, shifts=-1)
        assert rolled.input_ids is not None and rolled.input_ids.tolist() == [[2, 3, 0, 5, 6, 7, 0]]
        assert rolled.inputs_embeds is None

    def test_roll_packed_tensor_vectorized_edge_cases_and_zero_item_sync(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 F10.1：向量化 roll_packed_tensor 在多 pack、空 pack、shifts=0/-1/-2/-5、尾部未覆盖位置及 3D 反向梯度下与逐包参考完全一致，且全程零 .item() 调用。
        def _ref_roll(
            tensor: torch.Tensor, cu: torch.Tensor, shifts: int, dim: int, fill_value: float | int
        ) -> torch.Tensor:
            d = dim % tensor.dim()
            out = tensor.clone()
            for i in range(len(cu) - 1):
                s, e = int(cu[i]), int(cu[i + 1])
                if e == s:
                    continue
                seg = torch.roll(tensor.narrow(d, s, e - s), shifts=shifts, dims=d)
                fill_len = min(-shifts, e - s)
                if fill_len > 0:
                    seg.narrow(d, e - s - fill_len, fill_len).fill_(fill_value)
                out.narrow(d, s, e - s).copy_(seg)
            return out

        cu_cases = [
            torch.tensor([0, 3, 6], dtype=torch.int32),
            torch.tensor([0, 0, 3, 3, 6], dtype=torch.int32),
            torch.tensor([0, 2, 5], dtype=torch.int32),  # trailing uncovered position 5
        ]
        # 2D int tokens across shifts=0/-1/-2/-5 and custom fill_value=-100
        tok = torch.tensor([[10, 11, 12, 20, 21, 22]], dtype=torch.long)
        for cu in cu_cases:
            for shifts in (0, -1, -2, -5):
                got = roll_packed_tensor(tok, cast(torch.IntTensor, cu), shifts=shifts, dim=-1, fill_value=-100)
                exp = _ref_roll(tok, cu, shifts=shifts, dim=-1, fill_value=-100)
                assert torch.equal(got, exp), f"mismatch for cu={cu.tolist()}, shifts={shifts}"

        # 3D float embeddings with autograd and zero .item() sync calls
        emb_ref = torch.randn(1, 6, 4, requires_grad=True)
        emb_vec = emb_ref.detach().clone().requires_grad_(True)
        cu_grad = torch.tensor([0, 0, 3, 6], dtype=torch.int32)
        weights = torch.randn(1, 6, 4)

        ref_out = _ref_roll(emb_ref, cu_grad, shifts=-2, dim=-2, fill_value=0.0)
        (ref_out * weights).sum().backward()

        orig_item = torch.Tensor.item

        def _forbid_item(self_t: torch.Tensor):
            raise AssertionError("roll_packed_tensor must not call .item() host sync")

        monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
        try:
            vec_out = roll_packed_tensor(emb_vec, cast(torch.IntTensor, cu_grad), shifts=-2, dim=-2, fill_value=0.0)
        finally:
            monkeypatch.setattr(torch.Tensor, "item", orig_item)

        torch.testing.assert_close(vec_out, ref_out, rtol=0, atol=0)
        (vec_out * weights).sum().backward()
        assert emb_vec.grad is not None and emb_ref.grad is not None
        torch.testing.assert_close(emb_vec.grad, emb_ref.grad, rtol=0, atol=0)


def _sp_dual_field_worker(rank: int, world_size: int, store_path: str, backend: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = "29611"
    torch.set_num_threads(1)
    is_cuda = backend == "nccl"
    if is_cuda:
        torch.cuda.set_device(rank)
        device = torch.device(f"cuda:{rank}")
        device_type = "cuda"
    else:
        device = torch.device("cpu")
        device_type = "cpu"

    dist.init_process_group(
        backend,
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    try:
        mesh = init_device_mesh(device_type, (world_size,), mesh_dim_names=("sp",))
        hidden_size = 8
        # 12 个 token 可被 SP=2 整除（shard=6），cu=[0,9,12] 的第 1 个 pack 跨越 SP 分片边界（位置 6），末 2 个为尾部 padding。
        full_ids = cast(torch.LongTensor, torch.arange(1, 13, dtype=torch.long, device=device).unsqueeze(0))
        full_pos = cast(torch.LongTensor, torch.arange(12, dtype=torch.long, device=device).unsqueeze(0))
        cu_q = cast(torch.IntTensor, torch.IntTensor([0, 9, 12]).to(device))
        torch.manual_seed(321)
        full_embeds_init = torch.randn(1, 12, hidden_size, device=device) * 0.5
        hidden_full = torch.randn(1, 12, hidden_size, device=device)

        s = rank * 6
        e = s + 6
        local_ids = cast(torch.LongTensor, full_ids[:, s:e].clone())
        local_ids_snapshot = local_ids.clone()
        local_pos = cast(torch.LongTensor, full_pos[:, s:e].clone())
        sp_num_padding = 0 if rank == 0 else 2

        # _raw_input_ids 冷缓存（None）：若未跳过 raw_input_ids 路径将触发 dist.all_gather。
        local_embeds = cast(torch.FloatTensor, full_embeds_init[:, s:e].clone().requires_grad_(True))
        sp_ctx = SequenceContext(
            input_ids=local_ids,
            inputs_embeds=local_embeds,
            raw_input_ids=None,
            cu_seq_lens_q=cu_q,
            cu_seq_lens_k=cu_q,
            max_length_q=12,
            max_length_k=12,
            num_padding=sp_num_padding,
            sequence_parallel_mesh=mesh,
            position_ids=local_pos,
            shard_start=s,
            shard_size=6,
            device=device,
        )
        assert sp_ctx.sp_rank == rank and sp_ctx.sequence_parallel_mesh is mesh

        block = _build_mtp_block(hidden_size).to(device=device, dtype=torch.float32)
        ref_block = copy.deepcopy(block)

        real_all_gather = dist.all_gather
        all_gather_calls = 0

        def counting_all_gather(*args: Any, **kwargs: Any) -> Any:
            nonlocal all_gather_calls
            all_gather_calls += 1
            return real_all_gather(*args, **kwargs)

        def embed_fn(x: torch.Tensor) -> torch.Tensor:
            return x.float().unsqueeze(-1).expand(-1, -1, hidden_size)

        pos_emb = (torch.empty(0, device=device), torch.empty(0, device=device))

        dist.all_gather = counting_all_gather  # type: ignore[assignment]
        try:
            # 1. 直接验证 roll_sequence_context：零 dist.all_gather，input_ids 未被滚动覆盖，inputs_embeds 已滚动。
            rolled = roll_sequence_context(sp_ctx, shifts=-1)
            assert all_gather_calls == 0, f"dual-field roll triggered {all_gather_calls} input_ids all_gathers"
            assert sp_ctx.input_ids is not None and torch.equal(sp_ctx.input_ids, local_ids_snapshot)
            assert rolled.input_ids is local_ids
            assert sp_ctx._raw_input_ids is None

            # 2. 对比文本-only 上下文（gather_for_sequence_parallel 要求 CUDA）：inputs_embeds 为 None 时仍对 input_ids 做真实 all_gather。
            if is_cuda:
                all_gather_calls = 0
                text_ctx = sp_ctx.copy(inputs_embeds=None)
                text_rolled = roll_sequence_context(text_ctx, shifts=-1)
                assert all_gather_calls == 1, f"text-only roll expected 1 input_ids all_gather, got {all_gather_calls}"
                expected_text = roll_packed_tensor(full_ids, cu_q, shifts=-1, dim=-1)[:, s:e]
                torch.testing.assert_close(text_rolled.input_ids, expected_text)

            # 3. 运行真实 MTPBlock（use_local_future_embeddings=False 路径），验证全程零 input_ids all_gather。
            all_gather_calls = 0
            mtp_out = block(
                hidden_full[:, s:e].clone(), embed_tokens_fn=embed_fn, position_embeddings=pos_emb, seq_ctx=sp_ctx
            )
            loss = sum(o["hidden_states"].square().sum() for o in mtp_out)
            loss.backward()
            assert all_gather_calls == 0, f"dual-field MTPBlock triggered {all_gather_calls} input_ids all_gathers"
            assert local_embeds.grad is not None
            sp_embed_grad = local_embeds.grad.detach().clone()
            assert torch.isfinite(sp_embed_grad).all() and sp_embed_grad.abs().sum() > 0
        finally:
            dist.all_gather = real_all_gather  # type: ignore[assignment]

        # 4. 非 SP 单进程整段参考：逐 token 解码层下，全序列梯度切片应与 SP 本地分片梯度一致（含跨 rank 边界位置）。
        ref_embeds = cast(torch.FloatTensor, full_embeds_init.clone().requires_grad_(True))
        ref_ctx = SequenceContext(
            input_ids=full_ids,
            inputs_embeds=ref_embeds,
            cu_seq_lens_q=cu_q,
            cu_seq_lens_k=cu_q,
            max_length_q=12,
            max_length_k=12,
            num_padding=2,
            position_ids=full_pos,
            device=device,
        )
        ref_out = ref_block(
            hidden_full.clone(), embed_tokens_fn=embed_fn, position_embeddings=pos_emb, seq_ctx=ref_ctx
        )
        ref_loss = sum(o["hidden_states"].square().sum() for o in ref_out)
        ref_loss.backward()
        assert ref_embeds.grad is not None
        torch.testing.assert_close(sp_embed_grad, ref_embeds.grad[:, s:e], rtol=1e-4, atol=1e-4)
        # rank 1 的首个位置（全局位置 6）被 rank 0 的位置 5 作为未来 token 读取，其非零梯度证明跨 rank 边界视觉梯度回流。
        if rank == 1:
            assert sp_embed_grad[0, 0].abs().sum() > 0
    finally:
        dist.destroy_process_group()


class TestRollSequenceContextSP:
    """验证 SP>1 下双字段 MTP 跳过冗余 input_ids 集合通信且视觉嵌入梯度跨 rank 正确回流。"""

    def test_sp_dual_field_cpu_gloo_skips_id_gather_and_matches_reference(self, tmp_path: Path) -> None:
        # 在 2 进程 CPU Gloo SP 下验证双字段零 input_ids gather、inputs_embeds 正常滚动及梯度与非 SP 参考一致（CPU 不支持文本路径懒 gather）
        mp.spawn(_sp_dual_field_worker, args=(2, str(tmp_path / "gloo_store"), "gloo"), nprocs=2, join=True)

    @pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.device_count() < 2,
        reason="needs two CUDA devices for NCCL SP",
    )
    def test_sp_dual_field_nccl_vlm_mtp_visual_gradient(self, tmp_path: Path) -> None:
        # 在 2 卡 NCCL SP 下额外验证文本路径仍触发一次 input_ids all_gather，且双字段全程零 gather、视觉梯度与非 SP 参考一致
        mp.spawn(_sp_dual_field_worker, args=(2, str(tmp_path / "nccl_store"), "nccl"), nprocs=2, join=True)
