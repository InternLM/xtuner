"""Routed-expert storage dtype, SP pre-sharding and deterministic padding invariants.

Covered behavior:
- TestRoutedExpertsStorageDtype
    - test_storage_dtype_uses_uint16_up_to_capacity_and_long_above: 紧凑存储 dtype 边界
    - test_uint8_and_uint16_keep_uint16_through_train_batch: uint8 / 只读 uint16 经 TrainBatch 保真
    - test_overflow_above_uint16_capacity_falls_back_to_long: 超容量回退 long 且数值原样保留
    - test_uint16_layer_slice_converts_to_router_index_dtype: 单层切片转为 router 索引 dtype
- TestRoutedExpertsSPPreSharding
    - test_sequence_context_split_does_not_mutate_full_length_fields: SP 切分不覆写原全长路由、位置与模态标记
    - test_mixed_pack_sp_shard_bit_exact_parity: 混合 pack（含 0/1 行首 chunk 的 drop=1）逐比特一致
    - test_empty_pack_and_dummy_pack_sp_shard_parity: 空 pack / dummy pack 含 torch.roll 非零相位与尾零
    - test_pack_align_short_and_empty_pack_sp_shard_parity: pack_align 下短 pack / 空 pack 的路由分片逐比特一致
    - test_int32_routes_match_reference_across_sp_ranks: SGLang int32 路由表在 SP>1 下逐比特一致
    - test_uint16_overflow_fails_symmetrically_across_sp_ranks: 本 rank 分片外的坏值也对称报错
    - test_row_count_mismatch_fails_symmetrically_across_sp_ranks: 行数错配在全 SP rank 对称断言
    - test_bare_tensor_input_is_rejected: 裸张量入参直接报错而非静默改填 padding
    - test_non_ref_element_in_multiturn_list_is_rejected: 多轮 list 内非法元素立即报错
    - test_offload_flag_controls_local_shard_device_only: 只有本地分片上卡, split 期间无全长路由表
    - test_dense_model_and_disabled_spec_skip_ray_get: 稠密模型 / 关闭解析时零 ray.get
- TestRoutedExpertsPaddingAndMemoryInvariants
    - test_padding_routes_balance_ep_and_preserve_global_cpu_rng: padding 路由均衡且零全局 RNG 扰动
    - test_multistage_reuse_preserves_pristine_sample_refs: Stage 1/2/3/4 复用不污染样本原 Ref
    - test_large_256k_sp16_dummy_pack_peak_allocation_bounded: 单张量分配上限锁在本地 1/16 分片
"""

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import ray
import torch

from xtuner.v1.data_proto import sequence_context as sequence_context_module
from xtuner.v1.data_proto.rl_data import RolloutState
from xtuner.v1.data_proto.sequence_context import SequenceContext
from xtuner.v1.module.decoder_layer.moe_decoder_layer import _prepare_rollout_routed_experts_for_router
from xtuner.v1.rl.distillation.trainer_adapter import DistillationTrainerAdapter
from xtuner.v1.rl.trainer.pack import RankPlan
from xtuner.v1.rl.trainer.train_batch import (
    PackSpec,
    TrainBatch,
    _rollout_routed_experts_storage_dtype,
)


class _FakeSPMesh:
    """Single-process stand-in for one rank of a one-dimension SP device mesh."""

    def __init__(self, size: int, rank: int) -> None:
        self._size = size
        self._rank = rank

    def size(self) -> int:
        return self._size

    def get_local_rank(self) -> int:
        return self._rank


def _fake_split_for_sequence_parallel(input, dim, sp_mesh, split_size=None):
    """Replica of ``data_proto.utils.split_for_sequence_parallel`` without a process group."""
    sp_size = sp_mesh.size()
    if sp_size == 1:
        return input
    rank = sp_mesh.get_local_rank()
    if split_size is None:
        split_size = (input.size(dim) + sp_size - 1) // sp_size
    start = min(rank * split_size, input.size(dim))
    end = min(start + split_size, input.size(dim))
    return input.narrow(dim, start, end - start).contiguous()


@pytest.fixture(autouse=True)
def _single_process_sp(monkeypatch):
    # 假 mesh 只替换必须走 dist.get_rank 的底层切分原语, SequenceContext 的其余算术保持真实。
    monkeypatch.setattr(sequence_context_module, "split_for_sequence_parallel", _fake_split_for_sequence_parallel)


class _RouteStore:
    """Deterministic stand-in for Ray's object store."""

    def __init__(self) -> None:
        self._arrays: dict[ray.ObjectRef, np.ndarray] = {}
        self.calls: list[list[ray.ObjectRef]] = []

    def put(self, array: np.ndarray) -> ray.ObjectRef:
        ref = ray.ObjectRef.from_random()
        self._arrays[ref] = array
        return ref

    def get(self, refs):
        if isinstance(refs, list):
            self.calls.append(list(refs))
            return [self._arrays[ref] for ref in refs]
        self.calls.append([refs])
        return self._arrays[refs]


def _language_cfg(
    *,
    n_routed_experts: int,
    num_hidden_layers: int = 2,
    num_experts_per_tok: int = 2,
) -> SimpleNamespace:
    return SimpleNamespace(
        n_routed_experts=n_routed_experts,
        num_hidden_layers=num_hidden_layers,
        num_experts_per_tok=num_experts_per_tok,
    )


def _routes(values, *, num_layers: int = 2, num_experts: int = 2) -> np.ndarray:
    return np.asarray(values, dtype=np.int64).reshape(-1, num_layers, num_experts)


def _state(input_ids: list[int], *, routed_experts) -> RolloutState:
    state = RolloutState(message=[], prompt_ids=input_ids[:1], response_ids=input_ids[1:])
    state.set_training_fields(input_ids=input_ids, labels=[-100] + input_ids[1:], logprobs=None)
    state.routed_experts = routed_experts
    return state


def _batch(
    states: list[RolloutState],
    *,
    model_cfg: SimpleNamespace,
    pack_max_length: int,
    pack_align: int | None = None,
    has_routed_experts: bool = True,
) -> TrainBatch:
    return TrainBatch(
        states,
        RankPlan(global_indices=tuple(range(len(states))), steps=((tuple(range(len(states))),),)),
        {
            "rollout_idx": 0,
            "use_3d_position_ids": False,
            "pack_loss_keys": [],
            "has_routed_experts": has_routed_experts,
        },
        DistillationTrainerAdapter(None),
        pack_max_length=pack_max_length,
        pack_align=pack_align,
        model_cfg=model_cfg,  # type: ignore[arg-type]
        teacher_loss_keys=[],
        distillation_config=None,
    )


def _spec(*, sp_mesh=None, offload: bool = False, need: bool = True, device: str = "cpu") -> PackSpec:
    return PackSpec(
        need_visual=False,
        need_routed_experts=need,
        offload_rollout_routed_experts=offload,
        sp_mesh=sp_mesh,
        device=device,
    )


def _expected_padding_routes(
    n_tokens: int,
    *,
    global_start: int,
    num_layers: int,
    num_experts: int,
    n_routed_experts: int,
) -> np.ndarray:
    # 独立于实现的慢速参考: expert_id(g, l, k) = (g * K + l + k) % E。
    rows = [
        [
            [(g * num_experts + layer + slot) % n_routed_experts for slot in range(num_experts)]
            for layer in range(num_layers)
        ]
        for g in range(global_start, global_start + n_tokens)
    ]
    return np.asarray(rows, dtype=np.int64).reshape(n_tokens, num_layers, num_experts)


def _reference_split(
    batch: TrainBatch,
    indices: tuple[int, ...],
    expected_routes: np.ndarray,
    mesh,
    *,
    dtype: torch.dtype = torch.uint16,
):
    # 参考实现: 全长 SequenceContext 加载完整路由表后走真实的 split(sp_mesh)。
    full_ctx = batch.pack(indices, _spec(need=False)).seq_ctx
    return full_ctx.copy(rollout_routed_experts=torch.as_tensor(expected_routes, dtype=dtype)).split(mesh)


class TestRoutedExpertsStorageDtype:
    """紧凑存储 dtype 选择与跨 TrainBatch 保真。"""

    @pytest.mark.parametrize(
        ("n_routed_experts", "expected"),
        [(256, torch.uint16), (257, torch.uint16), (65536, torch.uint16), (65537, torch.long)],
    )
    def test_storage_dtype_uses_uint16_up_to_capacity_and_long_above(self, n_routed_experts, expected):
        # 行为：n_routed_experts <= 65536 用 uint16 存储, 超出容量回退 long。
        assert _rollout_routed_experts_storage_dtype(n_routed_experts) == expected

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
    @pytest.mark.parametrize("sp_size", [None, 1])
    def test_uint8_and_uint16_keep_uint16_through_train_batch(self, dtype, sp_size, monkeypatch):
        # 行为：np.uint8 与只读 np.uint16 路由表经 TrainBatch 物化后保持 uint16 且数值原样。
        store = _RouteStore()
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", store.get)
        route_array = np.asarray([[[0, 255], [1, 2]], [[3, 4], [5, 6]]], dtype=dtype)
        route_array.setflags(write=False)  # 模拟 Ray Plasma 只读 mmap。
        batch = _batch(
            [_state([5, 6, 7], routed_experts=store.put(route_array))],
            model_cfg=_language_cfg(n_routed_experts=65536),
            pack_max_length=2,
        )
        mesh = None if sp_size is None else _FakeSPMesh(1, 0)

        (pack,) = list(batch.iter_packs([(0,)], _spec(sp_mesh=mesh)))

        routed_experts = pack.seq_ctx.rollout_routed_experts
        assert routed_experts.dtype == torch.uint16
        assert routed_experts.shape == (2, 2, 2)
        torch.testing.assert_close(routed_experts.long(), torch.tensor(route_array.tolist(), dtype=torch.long))

    def test_overflow_above_uint16_capacity_falls_back_to_long(self, monkeypatch):
        # 行为：expert id 超出 uint16 容量时回退 long, 且 65536 等大值原样保留。
        store = _RouteStore()
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", store.get)
        routes = np.asarray([[[0, 0], [0, 0]], [[65536, 0], [1, 2]]], dtype=np.int64)
        batch = _batch(
            [_state([5, 6, 7], routed_experts=store.put(routes))],
            model_cfg=_language_cfg(n_routed_experts=65537),
            pack_max_length=2,
        )

        (pack,) = list(batch.iter_packs([(0,)], _spec()))

        routed_experts = pack.seq_ctx.rollout_routed_experts
        assert routed_experts.dtype == torch.long
        assert routed_experts[1, 0, 0].item() == 65536

    @pytest.mark.parametrize("offload_rollout_routed_experts", [False, True])
    def test_uint16_layer_slice_converts_to_router_index_dtype(self, offload_rollout_routed_experts: bool):
        # 行为：uint16 存储的单层非连续切片在 router 前转为 long, offload 不影响取值。
        stored_routes = torch.tensor(
            [
                [[0, 255], [256, 65535]],
                [[1, 2], [3, 4]],
            ],
            dtype=torch.uint16,
        )
        layer_slice = stored_routes[:, 1, :]
        assert not layer_slice.is_contiguous()

        router_routes = _prepare_rollout_routed_experts_for_router(
            layer_slice,
            torch.zeros((2, 4)),
            offload_rollout_routed_experts=offload_rollout_routed_experts,
        )

        assert router_routes.dtype == torch.long
        torch.testing.assert_close(router_routes, torch.tensor([[256, 65535], [3, 4]], dtype=torch.long))


class TestRoutedExpertsSPPreSharding:
    """split(sp_mesh) 之后按本地 SP 区间流式预分片的正确性与对称防死锁。"""

    def test_sequence_context_split_does_not_mutate_full_length_fields(self):
        # 全长 T=4 的路由、位置和模态标记切给两个 SP rank 后，原对象仍持有同一张全长张量。
        full_ids = torch.arange(4, dtype=torch.long).view(1, 4)
        full_routes = torch.arange(16, dtype=torch.int64).to(torch.uint16).view(4, 2, 2)
        full_position_ids = torch.arange(4, dtype=torch.long).view(1, 4)
        full_mm_token_type_ids = torch.tensor([[0, 1, 0, 1]])
        full_ctx = SequenceContext.from_input_ids((full_ids,), device="cpu")
        full_ctx.rollout_routed_experts = full_routes
        full_ctx.position_ids = full_position_ids
        full_ctx.mm_token_type_ids = full_mm_token_type_ids

        rank0_shard = full_ctx.split(_FakeSPMesh(size=2, rank=0))
        assert full_ctx.rollout_routed_experts is full_routes
        assert full_ctx.position_ids is full_position_ids
        assert full_ctx.mm_token_type_ids is full_mm_token_type_ids
        assert full_ctx.rollout_routed_experts.shape == (4, 2, 2)
        assert full_ctx.position_ids.shape == (1, 4)
        assert full_ctx.mm_token_type_ids.shape == (1, 4)
        assert torch.equal(rank0_shard.rollout_routed_experts, full_routes[:2])
        assert torch.equal(rank0_shard.position_ids, full_position_ids[:, :2])
        assert torch.equal(rank0_shard.mm_token_type_ids, full_mm_token_type_ids[:, :2])

        rank1_shard = full_ctx.split(_FakeSPMesh(size=2, rank=1))
        assert torch.equal(rank1_shard.rollout_routed_experts, full_routes[2:])
        assert torch.equal(rank1_shard.position_ids, full_position_ids[:, 2:])
        assert torch.equal(rank1_shard.mm_token_type_ids, full_mm_token_type_ids[:, 2:])

    @pytest.mark.parametrize("sp_size", [1, 4, 5])
    @pytest.mark.parametrize("offload", [False, True])
    def test_mixed_pack_sp_shard_bit_exact_parity(self, sp_size, offload, monkeypatch):
        # 行为：单 ref + 多轮 list[ref]（首 chunk 2/1/0 行, drop=1）+ 尾部 padding 的混合 pack
        # 在每个 SP rank 上与全长 SequenceContext.split(sp_mesh) 逐比特一致（含非整除尾补零与全溢出尾 rank）。
        store = _RouteStore()
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", store.get)
        routes0 = _routes(np.arange(20) % 8)
        routes1a = _routes(np.arange(8, 16) % 8)
        routes1b = _routes(np.arange(16, 24) % 8)
        routes2a = _routes(np.arange(24, 28) % 8)
        routes2b = _routes(np.arange(28, 40) % 8)
        routes3a = _routes(np.empty(0, dtype=np.int64))
        routes3b = _routes(np.arange(40, 56) % 8)
        batch = _batch(
            [
                _state([10, 11, 20, 21, 22, 23], routed_experts=store.put(routes0)),
                _state([30, 31, 40, 41], routed_experts=[store.put(routes1a), store.put(routes1b)]),
                _state([50, 51, 60, 61], routed_experts=[store.put(routes2a), store.put(routes2b)]),
                _state([70, 71, 80, 81], routed_experts=[store.put(routes3a), store.put(routes3b)]),
            ],
            model_cfg=_language_cfg(n_routed_experts=8),
            pack_max_length=18,
        )
        expected_real = np.concatenate(
            [
                routes0,
                np.concatenate([routes1a, routes1b])[1:],
                np.concatenate([routes2a, routes2b])[1:],
                np.concatenate([routes3a, routes3b])[1:],
            ],
            axis=0,
        )
        padding = _expected_padding_routes(4, global_start=14, num_layers=2, num_experts=2, n_routed_experts=8)
        expected = np.concatenate([expected_real, padding], axis=0)
        shard_size = math.ceil(18 / sp_size)

        for rank in range(sp_size):
            mesh = _FakeSPMesh(sp_size, rank)
            (pack,) = list(batch.iter_packs([(0, 1, 2, 3)], _spec(sp_mesh=mesh, offload=offload)))
            reference = _reference_split(batch, (0, 1, 2, 3), expected, mesh)

            routed_experts = pack.seq_ctx.rollout_routed_experts
            assert routed_experts.shape == (shard_size, 2, 2)
            assert routed_experts.dtype == torch.uint16
            assert torch.equal(routed_experts, reference.rollout_routed_experts)
            assert pack.seq_ctx.offload_rollout_routed_experts is offload

    @pytest.mark.parametrize("length", [5, 25])
    @pytest.mark.parametrize("sp_size", [1, 4, 5])
    def test_empty_pack_and_dummy_pack_sp_shard_parity(self, sp_size, length):
        # 行为：空调度 pack () 与 make_dummy_pack 在非整除长度下与全长 split 逐比特一致,
        # length=25 覆盖周期 tile 的 torch.roll 非零相位与 SP 对齐尾零。
        model_cfg = _language_cfg(n_routed_experts=8)
        batch = _batch([], model_cfg=model_cfg, pack_max_length=length)
        expected = _expected_padding_routes(length, global_start=0, num_layers=2, num_experts=2, n_routed_experts=8)
        shard_size = math.ceil(length / sp_size)

        for rank in range(sp_size):
            mesh = _FakeSPMesh(sp_size, rank)
            (empty_pack,) = list(batch.iter_packs([()], _spec(sp_mesh=mesh)))
            dummy_pack = batch.make_dummy_pack(_spec(sp_mesh=mesh))
            reference = _reference_split(batch, (), expected, mesh)
            for pack in (empty_pack, dummy_pack):
                assert pack.seq_ctx.rollout_routed_experts.shape == (shard_size, 2, 2)
                assert pack.seq_ctx.rollout_routed_experts.dtype == torch.uint16
                assert torch.equal(pack.seq_ctx.rollout_routed_experts, reference.rollout_routed_experts)

    @pytest.mark.parametrize("sp_size", [1, 4, 5])
    def test_pack_align_short_and_empty_pack_sp_shard_parity(self, sp_size, monkeypatch):
        # 行为：pack_align 下短 pack 物化到对齐长度(9 -> 16)、空 pack 取一个倍数(8),
        # 真实路由与尾 padding 在 SP 各 rank 上与全长 split 逐比特一致。
        store = _RouteStore()
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", store.get)
        routes = _routes(np.arange(36) % 8)
        batch = _batch(
            [_state(list(range(10, 20)), routed_experts=store.put(routes))],
            model_cfg=_language_cfg(n_routed_experts=8),
            pack_max_length=32,
            pack_align=8,
        )
        padding = _expected_padding_routes(7, global_start=9, num_layers=2, num_experts=2, n_routed_experts=8)
        expected_short = np.concatenate([routes, padding], axis=0)
        empty_padding = _expected_padding_routes(8, global_start=0, num_layers=2, num_experts=2, n_routed_experts=8)
        shard_size_short = math.ceil(16 / sp_size)
        shard_size_empty = math.ceil(8 / sp_size)

        for rank in range(sp_size):
            mesh = _FakeSPMesh(sp_size, rank)
            (short_pack,) = list(batch.iter_packs([(0,)], _spec(sp_mesh=mesh)))
            short_reference = _reference_split(batch, (0,), expected_short, mesh)
            assert short_pack.seq_ctx.rollout_routed_experts.shape == (shard_size_short, 2, 2)
            assert torch.equal(short_pack.seq_ctx.rollout_routed_experts, short_reference.rollout_routed_experts)
            (empty_pack,) = list(batch.iter_packs([()], _spec(sp_mesh=mesh)))
            empty_reference = _reference_split(batch, (), empty_padding, mesh)
            for pack in (empty_pack, batch.make_dummy_pack(_spec(sp_mesh=mesh), length=8)):
                assert pack.seq_ctx.rollout_routed_experts.shape == (shard_size_empty, 2, 2)
                assert torch.equal(pack.seq_ctx.rollout_routed_experts, empty_reference.rollout_routed_experts)

    @pytest.mark.parametrize("sp_size", [1, 4])
    def test_int32_routes_match_reference_across_sp_ranks(self, sp_size):
        # 行为：SGLang 真实的 int32 路由表在 sp_size>1 下仍与全长 split 逐比特一致并紧凑存为 uint16。
        store = _RouteStore()
        with patch("xtuner.v1.rl.trainer.train_batch.ray.get", store.get):
            routes = (np.arange(20, dtype=np.int32).reshape(5, 2, 2) % 8).astype(np.int32)
            batch = _batch(
                [_state([10, 11, 20, 21, 22, 23], routed_experts=store.put(routes))],
                model_cfg=_language_cfg(n_routed_experts=8),
                pack_max_length=5,
            )
            for rank in range(sp_size):
                mesh = _FakeSPMesh(sp_size, rank)
                (pack,) = list(batch.iter_packs([(0,)], _spec(sp_mesh=mesh)))
                reference = _reference_split(batch, (0,), routes.astype(np.int64), mesh)
                assert pack.seq_ctx.rollout_routed_experts.dtype == torch.uint16
                assert torch.equal(pack.seq_ctx.rollout_routed_experts, reference.rollout_routed_experts)

    @pytest.mark.parametrize("bad_value", [-1, 65536])
    @pytest.mark.parametrize("rank", [None, 0, 1])
    def test_uint16_overflow_fails_symmetrically_across_sp_ranks(self, bad_value, rank, monkeypatch):
        # 行为：坏 expert id 落在 rank 1 分片内时, rank 0 也在进入任何集体通信前抛同样的 ValueError。
        store = _RouteStore()
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", store.get)
        good_routes = _routes(np.zeros(8, dtype=np.int64))
        bad_routes = _routes(np.zeros(8, dtype=np.int64))
        bad_routes[1, 0, 0] = bad_value
        batch = _batch(
            [
                _state([10, 11, 20], routed_experts=store.put(good_routes)),
                _state([30, 31, 40], routed_experts=store.put(bad_routes)),
            ],
            model_cfg=_language_cfg(n_routed_experts=8),
            pack_max_length=4,
        )
        mesh = None if rank is None else _FakeSPMesh(2, rank)

        with pytest.raises(ValueError, match="cannot be represented as uint16"):
            list(batch.iter_packs([(0, 1)], _spec(sp_mesh=mesh)))

    @pytest.mark.parametrize("rank", [None, 0, 1])
    def test_row_count_mismatch_fails_symmetrically_across_sp_ranks(self, rank, monkeypatch):
        # 行为：某样本路由行数比 shifted token 少 1 时, 缺行不在 rank 0 分片内, rank 0 也对称抛行数断言。
        store = _RouteStore()
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", store.get)
        short_routes = _routes(np.zeros(12, dtype=np.int64))
        good_routes = _routes(np.zeros(8, dtype=np.int64))
        batch = _batch(
            [
                _state([10, 11, 20, 21, 22], routed_experts=store.put(short_routes)),
                _state([30, 31, 40], routed_experts=store.put(good_routes)),
            ],
            model_cfg=_language_cfg(n_routed_experts=8),
            pack_max_length=6,
        )
        mesh = None if rank is None else _FakeSPMesh(2, rank)

        with pytest.raises(AssertionError, match=r"rollout_routed_experts\.size\(0\) 5 != input_ids\.size\(1\) 6"):
            list(batch.iter_packs([(0, 1)], _spec(sp_mesh=mesh)))

    def test_bare_tensor_input_is_rejected(self):
        # 样本路由列表内误放裸张量时，公开 pack 入口直接 ValueError，不把它当 padding 覆写。
        batch = _batch(
            [_state([10, 11, 20], routed_experts=torch.zeros((2, 2, 2), dtype=torch.uint16))],
            model_cfg=_language_cfg(n_routed_experts=8),
            pack_max_length=2,
        )

        with pytest.raises(ValueError, match="Invalid rollout_routed_expert_refs type"):
            list(batch.iter_packs([(0,)], _spec()))

    def test_non_ref_element_in_multiturn_list_is_rejected(self, monkeypatch):
        # 行为：多轮 list[ObjectRef] 中混入非 ObjectRef 元素时立即报错, 不再静默拼装。
        store = _RouteStore()
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", store.get)
        good_routes = _routes(np.zeros(4, dtype=np.int64))
        batch = _batch(
            [_state([10, 11, 20], routed_experts=[store.put(good_routes), 42])],
            model_cfg=_language_cfg(n_routed_experts=8),
            pack_max_length=2,
        )

        with pytest.raises(ValueError, match="Invalid rollout_routed_expert_refs element type"):
            list(batch.iter_packs([(0,)], _spec()))

    def test_offload_flag_controls_local_shard_device_only(self, monkeypatch):
        # 行为：SequenceContext.to 期间 routed_experts 恒为 None（绝无全长 H2D）,
        # offload=False 只把本地 1/sp_size 分片搬到 pack 设备, offload=True 留在 CPU。
        store = _RouteStore()
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", store.get)
        seen_during_to: list = []
        real_to = sequence_context_module.SequenceContext.to

        def spy_to(self, device):
            seen_during_to.append(self.rollout_routed_experts)
            return real_to(self, device)

        monkeypatch.setattr(sequence_context_module.SequenceContext, "to", spy_to)
        batch = _batch(
            [_state([10, 11, 20], routed_experts=store.put(_routes(np.arange(8))))],
            model_cfg=_language_cfg(n_routed_experts=8),
            pack_max_length=3,
        )
        mesh = _FakeSPMesh(4, 1)

        (on_device,) = list(batch.iter_packs([(0,)], _spec(sp_mesh=mesh, offload=False, device="meta")))
        (offloaded,) = list(batch.iter_packs([(0,)], _spec(sp_mesh=mesh, offload=True, device="meta")))

        assert seen_during_to and all(value is None for value in seen_during_to)
        assert on_device.seq_ctx.rollout_routed_experts.shape == (1, 2, 2)
        assert on_device.seq_ctx.rollout_routed_experts.device.type == "meta"
        assert offloaded.seq_ctx.rollout_routed_experts.shape == (1, 2, 2)
        assert offloaded.seq_ctx.rollout_routed_experts.device.type == "cpu"

    def test_dense_model_and_disabled_spec_skip_ray_get(self, monkeypatch):
        # 行为：稠密模型（n_routed_experts=0）或 need_routed_experts=False 时零 ray.get 且结果为 None。
        store = _RouteStore()
        ray_get = MagicMock(side_effect=store.get)
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", ray_get)
        ref = store.put(_routes(np.arange(8)))
        dense_batch = _batch(
            [_state([10, 11, 20], routed_experts=ref)],
            model_cfg=_language_cfg(n_routed_experts=0),
            pack_max_length=3,
        )
        sparse_batch = _batch(
            [_state([10, 11, 20], routed_experts=ref)],
            model_cfg=_language_cfg(n_routed_experts=8),
            pack_max_length=3,
        )

        (dense_pack,) = list(dense_batch.iter_packs([(0,)], _spec()))
        (dropped_pack,) = list(sparse_batch.iter_packs([(0,)], _spec(need=False)))

        assert dense_pack.seq_ctx.rollout_routed_experts is None
        assert dropped_pack.seq_ctx.rollout_routed_experts is None
        assert ray_get.call_count == 0


class TestRoutedExpertsPaddingAndMemoryInvariants:
    """确定性 padding 的 EP 均衡 / RNG 隔离 / 多阶段复用与峰值分配护栏。"""

    def test_padding_routes_balance_ep_and_preserve_global_cpu_rng(self):
        # 行为：padding 路由按全局位置确定性平铺, 不改全局 CPU RNG, 单 token top-K 无重复,
        # EP 分片负载偏斜 < 1%; 超 uint16 容量的素数周期走分块分支且同样确定。
        model_cfg = _language_cfg(n_routed_experts=288, num_hidden_layers=4, num_experts_per_tok=8)
        batch = _batch([], model_cfg=model_cfg, pack_max_length=16384)
        rng_before = torch.get_rng_state()

        pack = batch.make_dummy_pack(_spec())

        assert torch.equal(rng_before, torch.get_rng_state())
        routes = pack.seq_ctx.rollout_routed_experts
        assert routes.shape == (16384, 4, 8)
        counts = torch.bincount(routes.reshape(-1).long(), minlength=288)
        assert int(counts.max() - counts.min()) <= 8
        ep_counts = counts.reshape(8, 36).sum(dim=1)
        ep_skew = float(ep_counts.max() - ep_counts.min()) / float(ep_counts.float().mean())
        assert ep_skew < 0.01
        slots = routes.reshape(-1, 8).sort(dim=1).values
        assert bool((slots[:, 1:] != slots[:, :-1]).all())

        prime_cfg = _language_cfg(n_routed_experts=65537, num_hidden_layers=2, num_experts_per_tok=8)
        prime_batch = _batch([], model_cfg=prime_cfg, pack_max_length=1024)
        rng_before = torch.get_rng_state()

        prime_routes = prime_batch.make_dummy_pack(_spec()).seq_ctx.rollout_routed_experts

        assert torch.equal(rng_before, torch.get_rng_state())
        assert prime_routes.dtype == torch.long
        assert prime_routes[0, 0].tolist() == list(range(8))

    def test_multistage_reuse_preserves_pristine_sample_refs(self, monkeypatch):
        # 行为：同一 TrainBatch 依次跑 Stage 1/2/3/4, 需要路由的阶段输出完全一致,
        # Stage 3 不解析, 后续重复物化仍读到未被改动/释放的原 Ref。
        store = _RouteStore()
        ray_get = MagicMock(side_effect=store.get)
        monkeypatch.setattr("xtuner.v1.rl.trainer.train_batch.ray.get", ray_get)
        ref0 = store.put(_routes(np.arange(20) % 8))
        ref1a = store.put(_routes(np.arange(8, 16) % 8))
        ref1b = store.put(_routes(np.arange(16, 24) % 8))
        multi_turn_refs = [ref1a, ref1b]
        batch = _batch(
            [
                _state([10, 11, 20, 21, 22, 23], routed_experts=ref0),
                _state([30, 31, 40, 41], routed_experts=multi_turn_refs),
            ],
            model_cfg=_language_cfg(n_routed_experts=8),
            pack_max_length=10,
        )
        mesh = _FakeSPMesh(4, 2)

        (stage1,) = list(batch.iter_packs([(0, 1)], _spec(sp_mesh=mesh)))
        (stage2,) = list(batch.iter_packs([(0, 1)], _spec(sp_mesh=mesh)))
        (stage3,) = list(batch.iter_packs([(0, 1)], _spec(sp_mesh=mesh, need=False)))
        (stage4,) = list(batch.iter_packs([(0, 1)], _spec(sp_mesh=mesh)))

        assert stage3.seq_ctx.rollout_routed_experts is None
        assert torch.equal(stage1.seq_ctx.rollout_routed_experts, stage2.seq_ctx.rollout_routed_experts)
        assert torch.equal(stage1.seq_ctx.rollout_routed_experts, stage4.seq_ctx.rollout_routed_experts)
        assert ray_get.call_count == 3
        (repeated,) = list(batch.iter_packs([(0, 1)], _spec(sp_mesh=mesh)))
        assert torch.equal(stage1.seq_ctx.rollout_routed_experts, repeated.seq_ctx.rollout_routed_experts)

    def test_large_256k_sp16_dummy_pack_peak_allocation_bounded(self):
        # 行为：256K × 45 层 × top-8 的 dummy pack 经 torch.empty/zeros/randint/cat 申请的
        # 最大单张量被锁在本地 1/16 分片 11.25 MiB, 绝不构造 180 MiB 全长路由表。
        model_cfg = _language_cfg(n_routed_experts=288, num_hidden_layers=45, num_experts_per_tok=8)
        batch = _batch([], model_cfg=model_cfg, pack_max_length=262144)
        mesh = _FakeSPMesh(16, 5)
        created: list[int] = []
        real_empty, real_zeros, real_randint, real_cat = torch.empty, torch.zeros, torch.randint, torch.cat

        def record(tensor):
            created.append(tensor.numel() * tensor.element_size())
            return tensor

        with (
            patch.object(torch, "empty", lambda *args, **kwargs: record(real_empty(*args, **kwargs))),
            patch.object(torch, "zeros", lambda *args, **kwargs: record(real_zeros(*args, **kwargs))),
            patch.object(torch, "randint", lambda *args, **kwargs: record(real_randint(*args, **kwargs))),
            patch.object(torch, "cat", lambda *args, **kwargs: record(real_cat(*args, **kwargs))),
        ):
            pack = batch.make_dummy_pack(_spec(sp_mesh=mesh))

        routed_experts = pack.seq_ctx.rollout_routed_experts
        local_bytes = routed_experts.numel() * routed_experts.element_size()
        assert routed_experts.shape == (16384, 45, 8)
        assert routed_experts.dtype == torch.uint16
        assert local_bytes == 16384 * 45 * 8 * 2
        assert pack.seq_ctx.input_ids.size(1) == 16384
        assert created and local_bytes in created
        assert max(created) <= local_bytes
        assert local_bytes < 12 * 1024 * 1024
