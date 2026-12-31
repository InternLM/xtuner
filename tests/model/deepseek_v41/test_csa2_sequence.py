# Copyright (c) OpenMMLab. All rights reserved.
"""Compression alignment of a packed row for the DeepSeek-V4.1 CSA² attention.

- TestCSA2Tail
  - test_incomplete_final_group
- TestCSA2StaticMetaDocSpans
  - test_static_meta_is_plain_slots_not_dataclass
  - test_initial_state_and_aligned_row_doc_spans_match_row_valid
  - test_empty_pack_doc_spans_is_empty
  - test_sp_shard_row_state_and_v41_meta_propagate_doc_spans
- TestShardAlignedRowTailBalance
  - test_empty_tail_ranks_balance_length_and_capacity
  - test_heavy_alignment_padding_respects_tail_lower_bound
"""

import dataclasses
from typing import cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.model.deepseek_v41.csa2.sequence import (
    CSA2StaticMeta,
    ShardAlignedRow,
    aligned_row_maps,
    compression_aligned_row,
    document_offsets,
    initial_state,
    shard_aligned_row,
)


def row(lengths, padding=0):
    """One packed row of documents of the given lengths, right-padded with
    ``padding`` tokens."""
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


def test_a_row_without_ids_takes_its_length_from_the_embeds():
    ctx = row([4, 8], padding=3).copy(input_ids=None, inputs_embeds=torch.zeros(1, 15, 4))
    assert document_offsets(ctx) == (0, 4, 12)


@pytest.mark.parametrize("shape", [(1, 8, 16), (1, 16, 4)])
def test_compression_aligned_row_without_ids_uses_the_sequence_axis_of_embeds(shape):
    # 无 input_ids 时行宽取 inputs_embeds 的第 1 维：hidden_size 大于或小于 seq_len 都不能拿错维度。
    padding = shape[1] - 8
    ctx = row([3, 5], padding=padding).copy(input_ids=None, inputs_embeds=torch.zeros(shape))
    layout = compression_aligned_row(ctx, alignment=2)
    expected = compression_aligned_row(row([3, 5], padding=padding), alignment=2)
    assert layout is not None and expected is not None
    assert layout.context.input_ids is None
    assert layout.target.shape == (1, shape[1])
    assert layout.source.tolist() == expected.source.tolist()
    assert layout.target.tolist() == expected.target.tolist()
    assert layout.state.doc_offsets == expected.state.doc_offsets
    assert layout.state.token_valid.tolist() == expected.state.token_valid.tolist()
    assert layout.context.position_ids.tolist() == expected.context.position_ids.tolist()


def test_a_misaligned_row_of_a_rollout_is_refused_rather_than_rerouted():
    # The second document starts at token 5, off a boundary of 2: the row would be re-laid-out.
    ctx = row([5, 8])
    ctx.rollout_routed_experts = torch.zeros(1)
    with pytest.raises(NotImplementedError, match="routed experts"):
        compression_aligned_row(ctx, alignment=2)
    # A row already on boundaries keeps its context, rollout experts and all.
    ctx = row([4, 8])
    ctx.rollout_routed_experts = torch.zeros(1)
    assert compression_aligned_row(ctx, alignment=2) is None


@pytest.mark.parametrize("lengths, padding", [([12], 0), ([4, 8], 0), ([4, 8], 2), ([6, 2, 8], 6)])
def test_a_row_whose_documents_start_on_boundaries_is_left_alone(lengths, padding):
    assert compression_aligned_row(row(lengths, padding), alignment=2) is None


def test_every_compression_ratio_of_one_needs_no_alignment():
    assert compression_aligned_row(row([3, 5]), alignment=1) is None


class TestCSA2Tail:
    """验证文档起点已对齐时的末尾压缩组。"""

    @pytest.mark.parametrize("lengths, padding", [([4, 8], 3), ([6, 2, 8], 5), ([3], 0)])
    def test_incomplete_final_group(self, lengths, padding):
        # 最后一篇文档也补齐到压缩组边界，原行 padding 不参与输入或梯度。
        count = sum(lengths)
        layout = compression_aligned_row(row(lengths, padding), alignment=2)
        assert layout.source.tolist() == [[*range(count), *([-1] * (padding + 1))]]
        assert layout.state.doc_offsets[-1] == count + padding + 1
        assert layout.state.seq_ids[0, count:].eq(0).all()
        assert layout.target[0, count:].eq(-1).all()


def test_padding_is_inserted_after_a_document_that_leaves_the_next_one_off_a_boundary():
    layout = compression_aligned_row(row([3, 5], padding=3), alignment=2)
    assert layout.source.tolist() == [[0, 1, 2, -1, 3, 4, 5, 6, 7, -1, -1, -1]]
    assert layout.target.tolist() == [[0, 1, 2, 4, 5, 6, 7, 8, -1, -1, -1]]
    assert layout.state.doc_offsets == (0, 4, 12)
    assert layout.state.token_valid.tolist() == [[True] * 3 + [False] + [True] * 5 + [False] * 3]
    assert layout.state.seq_ids.tolist() == [[1] * 3 + [0] + [2] * 5 + [0] * 3]
    # 末尾三项无效，只为保持行宽并补全最后一个压缩组。
    assert layout.context.cu_seq_lens_q.tolist() == [0, 4, 12]
    assert layout.context.position_ids.tolist() == [[0, 1, 2, 0, 0, 1, 2, 3, 4, 0, 0, 0]]
    assert layout.context.input_ids.tolist() == [[0, 1, 2, 0, 3, 4, 5, 6, 7, 0, 0, 0]]
    assert layout.context.num_padding == 0 and layout.context.mask.all()


def test_only_documents_with_an_odd_span_push_the_next_one():
    layout = compression_aligned_row(row([3, 5, 4], padding=3), alignment=2)
    assert layout.state.doc_offsets == (0, 4, 10, 16)
    assert layout.state.seq_ids.tolist() == [[1] * 3 + [0] + [2] * 5 + [0] + [3] * 4 + [0] * 2]
    assert layout.source.tolist() == [[0, 1, 2, -1, 3, 4, 5, 6, 7, -1, 8, 9, 10, 11, -1, -1]]
    assert layout.context.cu_seq_lens_q.tolist() == [0, 4, 10, 16]


def test_gather_and_restore_round_trip_keeps_real_tokens_and_their_gradients():
    layout = compression_aligned_row(row([3, 5], padding=3), alignment=2)
    values = torch.randn(1, 11, 4, 3, requires_grad=True)
    gathered = layout.gather(values)
    assert gathered.shape == (1, 12, 4, 3)
    assert gathered[0, 9:].eq(0).all()
    assert torch.equal(gathered[0, 3], torch.zeros(4, 3))
    assert torch.equal(gathered[0, [0, 1, 2, 4, 5, 6, 7, 8]], values[0, :8])
    restored = layout.restore(gathered)
    assert torch.equal(restored[0, :8], values[0, :8]) and torch.equal(restored[0, 8:], torch.zeros(3, 4, 3))
    restored.sum().backward()
    assert torch.equal(values.grad[0, :8], torch.ones(8, 4, 3)) and torch.equal(
        values.grad[0, 8:], torch.zeros(3, 4, 3)
    )


def test_token_tensors_and_positions_map_between_the_rows():
    layout = compression_aligned_row(row([3, 5], padding=3), alignment=2)
    tokens = torch.randn(12, 7)
    restored = layout.restore_tokens(tokens)
    assert restored.shape == (11, 7)
    assert torch.equal(restored[[0, 1, 2, 3, 4, 5, 6, 7]], tokens[[0, 1, 2, 4, 5, 6, 7, 8]])
    assert torch.equal(restored[8:], torch.zeros(3, 7))
    assert layout.aligned_positions(torch.tensor([0, 2, 7])).tolist() == [0, 2, 8]


def test_longer_alignments_insert_more_than_one_token():
    layout = compression_aligned_row(row([5, 4]), alignment=4)
    # 5 tokens leave the next document 1 past a boundary of 4: three tokens bring it to 8.
    assert layout.source.tolist() == [[0, 1, 2, 3, 4, -1, -1, -1, 5, 6, 7, 8]]
    assert layout.state.doc_offsets == (0, 8, 12)


class _StubSPMesh:
    """最小 SP mesh 替身，仅提供 SequenceContext.split 与 shard_aligned_row 读取的拓扑接口。"""

    def __init__(self, world_size: int, rank: int) -> None:
        self._world_size = world_size
        self._rank = rank

    def size(self) -> int:
        return self._world_size

    def get_local_rank(self) -> int:
        return self._rank

    def get_group(self) -> "_StubSPMesh":
        return self


def _mask_from_doc_spans(length: int, doc_spans: tuple[tuple[int, int], ...]) -> torch.Tensor:
    mask = torch.zeros(1, length, dtype=torch.bool)
    for begin, end in doc_spans:
        mask[0, begin:end] = True
    return mask


class TestCSA2StaticMetaDocSpans:
    """CSA2StaticMeta 非 dataclass 契约及单卡/对齐/空包/SP 下 doc_spans 与 row_valid
    数学等价测试。"""

    def test_static_meta_is_plain_slots_not_dataclass(self) -> None:
        # 验证 CSA2StaticMeta 维持纯 __slots__（非 @dataclass、无 __dict__），且 replace 正确保留与更新 doc_spans
        assert not dataclasses.is_dataclass(CSA2StaticMeta)
        assert "doc_spans" in CSA2StaticMeta.__slots__
        meta = CSA2StaticMeta(doc_offsets=(0, 4), doc_spans=((0, 3),))
        assert not dataclasses.is_dataclass(meta)
        assert not hasattr(meta, "__dict__")
        assert meta.doc_spans == ((0, 3),)
        assert meta.replace(query_start=2).doc_spans == ((0, 3),)
        assert meta.replace(doc_spans=((0, 2),)).doc_spans == ((0, 2),)

    @pytest.mark.parametrize(
        "lengths, padding, alignment, expected_spans",
        [
            ([8], 0, 2, ((0, 8),)),
            ([4, 8], 0, 2, ((0, 4), (4, 12))),
            ([4, 8], 2, 2, ((0, 4), (4, 12))),
            ([4, 8], 3, 2, ((0, 4), (4, 12))),
            ([3, 5], 3, 2, ((0, 3), (4, 9))),
            ([3, 5, 4], 3, 2, ((0, 3), (4, 9), (10, 14))),
            ([5, 4], 0, 4, ((0, 5), (8, 12))),
        ],
    )
    def test_initial_state_and_aligned_row_doc_spans_match_row_valid(
        self,
        lengths: list[int],
        padding: int,
        alignment: int,
        expected_spans: tuple[tuple[int, int], ...],
    ) -> None:
        # 验证单文档/多文档/trailing pad 经 initial_state 或 compression_aligned_row 预填的 doc_spans 与 row_valid 数学等价
        # 示例:
        #   lengths=[3, 5], padding=3, alignment=2 -> aligned len=12
        #   doc_spans=((0, 3), (4, 9)), token_valid=[T,T,T,F,T,T,T,T,T,F,F,F]
        ctx = row(lengths, padding=padding)
        layout = compression_aligned_row(ctx, alignment=alignment)
        state = layout.state if layout is not None else initial_state(ctx)
        assert state.doc_spans == expected_spans
        assert state.token_valid is not None
        assert torch.equal(_mask_from_doc_spans(state.token_valid.shape[-1], state.doc_spans), state.token_valid)

    def test_empty_pack_doc_spans_is_empty(self) -> None:
        # 验证全 padding 空包与 0-token 空包均生成 doc_spans == () 且与 token_valid 全 False 一致
        all_pad_ctx = row([4], padding=0).copy(num_padding=4)
        all_pad_state = initial_state(all_pad_ctx)
        assert all_pad_state.doc_spans == ()
        assert all_pad_state.token_valid is not None and not all_pad_state.token_valid.any()
        empty_cu = cast(torch.IntTensor, torch.tensor([0], dtype=torch.int32))
        empty_ctx = SequenceContext(
            input_ids=cast(torch.LongTensor, torch.empty((1, 0), dtype=torch.long)),
            cu_seq_lens_q=empty_cu,
            cu_seq_lens_k=empty_cu,
            cu_seq_lens_q_cpu=empty_cu,
            position_ids=cast(torch.LongTensor, torch.empty((1, 0), dtype=torch.long)),
            max_length_q=0,
            max_length_k=0,
            num_padding=0,
            device="cpu",
        )
        assert initial_state(empty_ctx).doc_spans == ()

    @pytest.mark.parametrize(
        "lengths, padding, world_size, expected_spans",
        [
            ([3, 5], 3, 2, ((0, 3), (4, 9))),
            ([2], 10, 4, ((0, 2),)),
        ],
    )
    def test_sp_shard_row_state_and_v41_meta_propagate_doc_spans(
        self,
        lengths: list[int],
        padding: int,
        world_size: int,
        expected_spans: tuple[tuple[int, int], ...],
    ) -> None:
        # 验证 SP 分片下 DeepseekV41StackHooks.before_stack（build_shard_row_state + DeepseekV41StaticMeta）在每个 rank 正确预填 doc_spans
        # 示例:
        #   lengths=[3, 5], padding=3, SP=2 -> 每 rank static_meta.doc_spans == ((0, 3), (4, 9)) 且与 row_token_valid 等价
        from xtuner.v1.model.deepseek_v41 import DeepseekV41Config
        from xtuner.v1.model.deepseek_v41.csa2.config import DEFAULT_ROPE_SCALING, CSA2Config
        from xtuner.v1.module.decoder_layer.dense_mlp import DenseMLPConfig
        from xtuner.v1.module.decoder_layer.moe_components import MoEActFnConfig
        from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFNConfig
        from xtuner.v1.module.rms_norm import RMSNormConfig
        from xtuner.v1.module.rope import RopeParametersConfig
        from xtuner.v1.module.router import NoAuxRouterConfig
        from xtuner.v1.ops.base import OpBackendConfig

        cfg = DeepseekV41Config(
            vocab_size=64,
            max_position_embeddings=64,
            pad_token_id=0,
            eos_token_id=1,
            num_hidden_layers=2,
            hidden_size=16,
            norm_cfg=RMSNormConfig(eps=1e-20),
            mlp_cfg=DenseMLPConfig(intermediate_size=16, hidden_act="silu", swiglu_limit=10.0),
            moe_ffn_cfg=MoEFFNConfig(
                moe_intermediate_size=16,
                n_routed_experts=4,
                n_shared_experts=1,
                num_experts_per_tok=2,
                hidden_factor=1.0,
                swiglu_limit=10.0,
                act_in_fp32=True,
                moe_act_fn_cfg=MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=10.0),
                router_weight_in_activation=True,
                router_config=NoAuxRouterConfig(
                    n_group=1,
                    topk_group=1,
                    scoring_func="sqrtsoftplus",
                    norm_topk_prob=True,
                    router_scaling_factor=1.5,
                ),
            ),
            attention=CSA2Config(
                num_attention_heads=2,
                head_dim=8,
                qk_rope_head_dim=4,
                q_lora_rank=8,
                o_lora_rank=8,
                o_groups=1,
                sliding_window=4,
                rms_norm_eps=1e-20,
                rope_theta=10000.0,
                rope_scaling=RopeParametersConfig(**DEFAULT_ROPE_SCALING),
                compress_ratios=[0, 2],
                compress_rope_theta=160000.0,
                kv_source_layer_ids=[1],
                index_source_layer_ids=[1],
                index_n_heads=2,
                index_head_dim=8,
                index_topk=2,
                candidate_source_layer_id=1,
                candidate_topk_blocks=2,
                candidate_block_size=2,
            ),
            engram=None,
            compile_cfg=False,
            mtp_config=None,
            op_cfg=OpBackendConfig(
                rms_norm="torch",
                group_gemm="torch",
                moe_permute="torch",
                sparse_mla="torch",
                mhc="torch",
            ),
        )
        model = cfg.build()
        whole = row(lengths, padding=padding)
        with patch.object(dist, "get_rank", side_effect=lambda group=None: group.get_local_rank()):
            for rank in range(world_size):
                sharded = whole.split(_StubSPMesh(world_size, rank))  # type: ignore[arg-type]
                assert sharded.input_ids is not None
                hidden = torch.zeros(1, sharded.input_ids.shape[-1], cfg.hidden_size)
                _, static_meta, _, _ = model.stack_hooks.before_stack(hidden, sharded)
                assert isinstance(static_meta, CSA2StaticMeta)
                assert not dataclasses.is_dataclass(static_meta)
                assert static_meta.doc_spans == expected_spans
                assert static_meta.row_token_valid is not None
                assert torch.equal(
                    _mask_from_doc_spans(static_meta.row_token_valid.shape[-1], static_meta.doc_spans),
                    static_meta.row_token_valid,
                )


def _sp_shards(whole: SequenceContext, alignment: int, world_size: int) -> list[ShardAlignedRow]:
    with patch.object(dist, "get_rank", side_effect=lambda group=None: group.get_local_rank()):
        shards = []
        for rank in range(world_size):
            mesh = _StubSPMesh(world_size, rank)
            ctx = whole.copy().split(mesh)  # type: ignore[arg-type]
            shards.append(shard_aligned_row(ctx, alignment, mesh))  # type: ignore[arg-type]
        return shards


class TestShardAlignedRowTailBalance:
    """shard_aligned_row 在 empty >= 1 时的尾部分片均分、容量上界与真实 token 原位保留行为。"""

    @pytest.mark.parametrize(
        "world, shard_len, alignment, empty",
        [
            (8, 128, 2, 1),
            (8, 128, 2, 2),
            (8, 128, 2, 4),
            (8, 128, 4, 1),
            (16, 128, 2, 1),
        ],
    )
    def test_empty_tail_ranks_balance_length_and_capacity(
        self, world: int, shard_len: int, alignment: int, empty: int
    ) -> None:
        # 验证 empty=1/2/4 尾部偏斜下所有 rank length>=1、max_length<=shard_len+alignment、capacity==max_length，
        # 且各卡 gather/restore 与整行对齐结果逐位相等。
        # 示例:
        #   world=8, shard_len=128, last_valid=853 (6*128+85, empty=1):
        #   改前分片长度为 [128]*6+[85, 595]（capacity=595）→ 改后 8 卡均为 128（capacity=128）。
        row_width = shard_len * world
        occupied = world - empty
        for offset_in_last in (1, 85, shard_len - 1):
            last_valid = (occupied - 1) * shard_len + offset_in_last
            assert (last_valid + shard_len - 1) // shard_len == occupied
            whole = row([last_valid], padding=row_width - last_valid)
            whole_cu = whole.cu_seq_lens_q_cpu
            assert whole_cu is not None
            full_vals = torch.randn(1, row_width, 4)

            shards = _sp_shards(whole, alignment, world)
            maps_ref = aligned_row_maps(whole_cu, row_width, last_valid, alignment, torch.device("cpu"))
            source = maps_ref.source[0]
            ref_aligned = full_vals[:, source.clamp_min(0)].masked_fill((source < 0).unsqueeze(-1), 0)
            ref_restored = ref_aligned[:, maps_ref.target[0].clamp_min(0)].masked_fill(
                (maps_ref.target < 0).unsqueeze(-1), 0
            )

            lengths = [sh.length for sh in shards]
            max_length = max(lengths)
            assert min(lengths) >= 1
            assert max_length <= shard_len + alignment
            for sh in shards:
                assert sh.length >= 1 and sh.capacity == max_length

            cursor = 0
            for rank, sh in enumerate(shards):
                assert sh.start == cursor
                cursor += sh.length
                local_vals = full_vals[:, rank * shard_len : (rank + 1) * shard_len]
                stretch_ref = ref_aligned[:, sh.start : sh.start + sh.length]
                assert torch.equal(sh.gather(local_vals), stretch_ref)
                assert torch.equal(sh.restore(stretch_ref), ref_restored[:, rank * shard_len : (rank + 1) * shard_len])
            assert cursor == maps_ref.length == ref_aligned.shape[1]

    def test_heavy_alignment_padding_respects_tail_lower_bound(self) -> None:
        # 验证 tail > starts[-1] + span // (empty + 1) 时严守 tail 下界：真实 token 全留在 occupied-1 且 empty 分片非空。
        # 示例:
        #   lengths=[1]*6, padding=2, alignment=4, world=4 -> shard_len=2, occupied=3, empty=1, tail=21 > 16+8//2=20：
        #   stretches 为 [0,8)/[8,16)/[16,21)/[21,24)，rank 2 拿到真实 caller 位置 [4, 5]，rank 3 长度 3。
        lengths, padding, alignment, world = [1] * 6, 2, 4, 4
        whole = row(lengths, padding=padding)
        row_width = whole.input_ids.shape[-1]
        last_valid = sum(lengths)
        shard_len = row_width // world
        occupied = (last_valid + shard_len - 1) // shard_len
        empty = world - occupied
        assert (shard_len, last_valid, occupied, empty) == (2, 6, 3, 1)

        shards = _sp_shards(whole, alignment, world)
        last_occ = shards[occupied - 1]
        maps = last_occ.maps
        _, tail_aligned_start, tail_size = maps.documents[-1]
        tail = tail_aligned_start + tail_size
        span = maps.length - last_occ.start
        assert tail > last_occ.start + span // (empty + 1)

        occ_source = maps.source[0, last_occ.start : last_occ.start + last_occ.length]
        occ_real_caller_pos = occ_source[occ_source >= 0]
        assert torch.equal(occ_real_caller_pos, torch.tensor([4, 5]))
        assert last_occ.length == 5 and shards[world - 1].length == 3

        for rank, sh in enumerate(shards):
            assert sh.length >= 1
            stretch_source = sh.maps.source[0, sh.start : sh.start + sh.length]
            real_caller_pos = stretch_source[stretch_source >= 0]
            assert (real_caller_pos // shard_len == rank).all()
            if rank >= occupied:
                assert real_caller_pos.numel() == 0
