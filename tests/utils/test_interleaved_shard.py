"""Distributed and layout behavior tests for ``xtuner.v1.utils.interleaved_shard``.

TestInterleavedShard2D
    test_layout_and_reconstruct                    2D (Shard, InterleavedShard) 切分与重建一致性。
    test_hf_round_trip                             2D InterleavedShard 通过 BaseModel HF 保存恢复一致。

TestInterleavedShardPostFSDP
    test_reconstruct_and_load                      3D FSDP+EP+TP 布局重建与 LoadSpec 加载一致。

TestRuntimeLayoutOwnedRuns
    test_uneven_1d_shard_matches_pytorch_dtensor   不均分 1D Shard(0)（如 115 行 6 卡）对齐 PyTorch DTensor。
    test_2d_strided_shard_matches_pytorch_dtensor  2D (_StridedShard, Shard) 所有 rank 对齐 PyTorch DTensor。
    test_giant_table_owned_runs_o_runs_under_1ms   3.84 亿行大表 O(runs) owned_runs 耗时 < 1ms 且坐标精确。
    test_has_logical_rows_protocol_contract        HasLogicalRows 协议运行时判定契约。
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Mapping

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard
from torch.testing._internal.distributed.fake_pg import FakeStore

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.model.hf import bind_hf_checkpoint_io
from xtuner.v1.utils.interleaved_shard import (
    HasLogicalRows,
    InterleavedShard,
    Run,
    RuntimeLayout,
    RuntimeShard,
    reconstruct_full_tensor,
)


NUM_EXPERTS = 4
OUT_PER_EXPERT = 4
IN_FEATURES = 8
GLOBAL_ROWS = NUM_EXPERTS * OUT_PER_EXPERT


def _build_expected_local(
    global_tensor: torch.Tensor,
    ep_rank: int,
    tp_rank: int,
    ep_size: int,
    tp_size: int,
) -> torch.Tensor:
    """Return the hand-computed per-expert column-parallel slice."""
    experts_per_ep = NUM_EXPERTS // ep_size
    rows_per_expert = global_tensor.shape[0] // NUM_EXPERTS
    rows_per_tp_per_expert = rows_per_expert // tp_size
    chunks = []
    for local_expert in range(experts_per_ep):
        global_expert = ep_rank * experts_per_ep + local_expert
        expert_start = global_expert * rows_per_expert
        row_start = expert_start + tp_rank * rows_per_tp_per_expert
        chunks.append(global_tensor[row_start : row_start + rows_per_tp_per_expert])
    return torch.cat(chunks, dim=0)


class TestInterleavedShard2D(DeterministicDDPTestCase):
    """2D (Shard, InterleavedShard) 切分重建与 HF 保存加载 GPU 测试。"""

    def test_layout_and_reconstruct(self) -> None:
        # 验证 2D InterleavedShard 本地分块与手算切分一致且可精确重建全局张量
        self.create_pg("cuda")
        mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("ep", "tp"))
        ep_rank = mesh.get_local_rank("ep")
        tp_rank = mesh.get_local_rank("tp")

        global_tensor = torch.arange(
            GLOBAL_ROWS * IN_FEATURES,
            device="cuda",
            dtype=torch.float32,
        ).reshape(GLOBAL_ROWS, IN_FEATURES)
        dist.broadcast(global_tensor, src=0)

        placements = (Shard(0), InterleavedShard(0, num_local_stripes=NUM_EXPERTS // 2))
        tensor = distribute_tensor(global_tensor, mesh, placements)

        expected = _build_expected_local(global_tensor, ep_rank, tp_rank, 2, 2)
        torch.testing.assert_close(tensor.to_local(), expected)
        assert RuntimeLayout.from_dtensor(tensor).is_interleaved
        torch.testing.assert_close(reconstruct_full_tensor(tensor), global_tensor)

    def test_hf_round_trip(self) -> None:
        # 验证经公开 BaseModel HF 保存/加载路径后 2D InterleavedShard 数值一致
        from transformers import PretrainedConfig
        from xtuner.v1.model.core.base import BaseModel, XTunerBaseModelConfig

        class _ToyConfig(XTunerBaseModelConfig):
            @property
            def hf_config(self) -> PretrainedConfig:
                return PretrainedConfig()

        class _ToyModel(BaseModel):
            def __init__(self, weight: DTensor):
                super().__init__(_ToyConfig())
                bind_hf_checkpoint_io(self)
                self.weight = nn.Parameter(weight)
                self._notify_weights_rematerialized()

        self.create_pg("cuda")
        mesh = init_device_mesh("cuda", (2, 2), mesh_dim_names=("ep", "tp"))
        placements = (Shard(0), InterleavedShard(0, num_local_stripes=NUM_EXPERTS // 2))
        global_weight = torch.arange(
            GLOBAL_ROWS * IN_FEATURES,
            device="cuda",
            dtype=torch.bfloat16,
        ).reshape(GLOBAL_ROWS, IN_FEATURES)
        dist.broadcast(global_weight, src=0)
        model = _ToyModel(distribute_tensor(global_weight, mesh, placements))

        checkpoint_dirs = [tempfile.mkdtemp() if dist.get_rank() == 0 else None]
        dist.broadcast_object_list(checkpoint_dirs, src=0)
        checkpoint_dir = checkpoint_dirs[0]
        assert checkpoint_dir is not None

        try:
            model.save_hf(checkpoint_dir)
            restored_weight = distribute_tensor(torch.zeros_like(global_weight), mesh, placements)
            restored = _ToyModel(restored_weight)
            restored.from_hf(checkpoint_dir)
            torch.testing.assert_close(restored.weight.to_local(), model.weight.to_local(), rtol=0, atol=0)
        finally:
            dist.barrier()
            if dist.get_rank() == 0:
                shutil.rmtree(checkpoint_dir)

    @property
    def world_size(self) -> int:
        return 4


class _ToyGroupedLinear(nn.Module):
    def __init__(self, weight: DTensor):
        super().__init__()
        self.weight = nn.Parameter(weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = self.weight.to_local() if isinstance(self.weight, DTensor) else self.weight
        return torch.nn.functional.linear(inputs, weight)


class TestInterleavedShardPostFSDP(DeterministicDDPTestCase):
    """FSDP+EP+TP 三维布局下 InterleavedShard 重建与 LoadSpec 加载测试。"""

    def test_reconstruct_and_load(self) -> None:
        # 验证 FSDP 包装后 3D InterleavedShard 布局重建全局一致且 LoadSpec 按布局加载到本地分片
        self.create_pg("cuda")
        mesh = init_device_mesh("cuda", (2, 2, 2), mesh_dim_names=("fsdp", "ep", "tp"))
        ep_tp_mesh = mesh["ep", "tp"]
        fsdp_mesh = mesh["fsdp"]

        global_tensor = torch.arange(
            GLOBAL_ROWS * IN_FEATURES,
            device="cuda",
            dtype=torch.float32,
        ).reshape(GLOBAL_ROWS, IN_FEATURES)
        dist.broadcast(global_tensor, src=0)

        placements = (Shard(0), InterleavedShard(0, num_local_stripes=NUM_EXPERTS // 2))
        tensor = distribute_tensor(global_tensor, ep_tp_mesh, placements)
        model = _ToyGroupedLinear(tensor).cuda()
        fully_shard(
            model,
            mesh=fsdp_mesh,
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
            reshard_after_forward=True,
        )

        inputs = torch.randn(6, IN_FEATURES, device="cuda", dtype=torch.bfloat16)
        dist.broadcast(inputs, src=0)
        output = model(inputs)
        expected_local = _build_expected_local(
            global_tensor,
            mesh.get_local_rank("ep"),
            mesh.get_local_rank("tp"),
            2,
            2,
        ).to(torch.bfloat16)
        expected_output = torch.nn.functional.linear(inputs, expected_local)
        torch.testing.assert_close(output.detach(), expected_output, atol=1e-2, rtol=1e-2)
        output.sum().backward()

        assert RuntimeLayout.from_dtensor(model.weight).is_interleaved
        torch.testing.assert_close(reconstruct_full_tensor(model.weight), global_tensor)

        # LoadSpec compiles the same post-FSDP layout into source-to-local copy
        # runs, so loading does not need model-specific Expert TP branches.
        from xtuner.v1.utils.load_spec import LoadSpec

        local = model.weight._local_tensor
        loaded_local = torch.empty_like(local, dtype=global_tensor.dtype)
        load_spec = LoadSpec.from_tensor(name="weight", hf_keys=["weight"], tensor=model.weight)
        load_spec.plan_hf_load().load_into(
            [global_tensor],
            loaded_local,
            lambda _, checkpoint_tensor: checkpoint_tensor,
        )
        torch.testing.assert_close(loaded_local, local.to(global_tensor.dtype))

    @property
    def world_size(self) -> int:
        return 8


class TestRuntimeLayoutOwnedRuns:
    """RuntimeLayout.owned_runs 与 HasLogicalRows 的纯 CPU 行为与性能回归测试。"""

    def test_uneven_1d_shard_matches_pytorch_dtensor(self) -> None:
        # 不均分 1D Shard(0) 须采用与 PyTorch 一致的向上取整分块，而非均衡 divmod。
        # 示例 (115 行分 6 卡):
        #   旧 divmod: [20, 19, 19, 19, 19, 19] (与 PyTorch Shard(0) 错位)
        #   修复后:    [20, 20, 20, 20, 20, 15] (逐 rank 对齐 distribute_tensor)
        for total_rows, world_size, expected_sizes in (
            (115, 6, [20, 20, 20, 20, 20, 15]),
            (5, 6, [1, 1, 1, 1, 1, 0]),
            (1, 4, [1, 0, 0, 0]),
        ):
            full = torch.arange(total_rows * 4, dtype=torch.float32).reshape(total_rows, 4)
            observed_sizes: list[int] = []
            for rank in range(world_size):
                dist.init_process_group("fake", rank=rank, world_size=world_size, store=FakeStore())
                try:
                    mesh = init_device_mesh("cpu", (world_size,))
                    dt = distribute_tensor(full, mesh, (Shard(0),))
                    runs = RuntimeLayout.from_dtensor(dt).owned_runs()
                    local_size, expected_offset = Shard(0)._local_shard_size_and_offset(  # type: ignore[attr-defined]
                        total_rows, world_size, rank
                    )
                    assert dt.to_local().shape == (local_size, 4)
                    observed_sizes.append(local_size)
                    if local_size == 0:
                        assert runs == []
                    else:
                        assert runs == [
                            Run(
                                global_offset=(expected_offset, 0),
                                sizes=(local_size, 4),
                                local_start=0,
                                local_size=local_size,
                            )
                        ]
                finally:
                    dist.destroy_process_group()
            assert observed_sizes == expected_sizes

    def test_2d_strided_shard_matches_pytorch_dtensor(self) -> None:
        # 2D (_StridedShard(0, split_factor=G), Shard(0)) 在 (num_groups=3, G=2) 网格上
        # 每个 (node, lane) rank 的 owned_runs 与 PyTorch 分片坐标完全一致。
        num_groups, group_size = 3, 2
        world_size = num_groups * group_size
        total_rows, width = 120, 4
        rows_per_owner = total_rows // group_size
        rows_per_rank = rows_per_owner // num_groups
        full = torch.arange(total_rows * width, dtype=torch.float32).reshape(total_rows, width)
        placements = (_StridedShard(0, split_factor=group_size), Shard(0))

        for rank in range(world_size):
            dist.init_process_group("fake", rank=rank, world_size=world_size, store=FakeStore())
            try:
                mesh = init_device_mesh("cpu", (num_groups, group_size), mesh_dim_names=("fsdp", "owner"))
                node = mesh.get_local_rank("fsdp")
                lane = mesh.get_local_rank("owner")
                expected_start = lane * rows_per_owner + node * rows_per_rank
                local = full[expected_start : expected_start + rows_per_rank].clone()
                dt = DTensor.from_local(
                    local,
                    mesh,
                    placements,
                    run_check=False,
                    shape=full.shape,
                    stride=full.stride(),
                )
                runs = RuntimeLayout.from_dtensor(dt).owned_runs()
                assert runs == [
                    Run(
                        global_offset=(expected_start, 0),
                        sizes=(rows_per_rank, width),
                        local_start=0,
                        local_size=rows_per_rank,
                    )
                ]
            finally:
                dist.destroy_process_group()

    def test_giant_table_owned_runs_o_runs_under_1ms(self) -> None:
        # 3.84 亿行分片大表调用 owned_runs() 走 O(runs) 区间复合，不物化行号列表，耗时 < 1ms。
        # 示例:
        #   global_shape=(384_006_168, 256), 256 卡 (32, 8) -> < 1ms，零内存膨胀
        giant_rows = 384_006_168
        padded_rows = ((giant_rows + 255) // 256) * 256
        dummy_pg = object()

        layout_1d = RuntimeLayout(
            global_shape=(giant_rows, 256),
            ordered_shards=(RuntimeShard(dim=0, group=dummy_pg, world_size=32, rank=31, interleave_factor=1),),  # type: ignore[arg-type]
        )
        layout_2d = RuntimeLayout(
            global_shape=(padded_rows, 256),
            ordered_shards=(
                RuntimeShard(dim=0, group=dummy_pg, world_size=8, rank=5, interleave_factor=1),  # type: ignore[arg-type]
                RuntimeShard(dim=0, group=dummy_pg, world_size=32, rank=17, interleave_factor=1),  # type: ignore[arg-type]
            ),
        )

        # Warm up once, then verify both 1D and 2D run well under 1ms with exact offsets.
        layout_1d.owned_runs()
        layout_2d.owned_runs()

        t0 = time.perf_counter()
        runs_1d = layout_1d.owned_runs()
        runs_2d = layout_2d.owned_runs()
        elapsed = time.perf_counter() - t0

        assert elapsed < 0.001, f"O(runs) owned_runs exceeded 1ms budget: {elapsed * 1e3:.3f} ms"
        chunk_1d = (giant_rows + 31) // 32
        assert runs_1d == [
            Run(
                global_offset=(31 * chunk_1d, 0),
                sizes=(giant_rows - 31 * chunk_1d, 256),
                local_start=0,
                local_size=giant_rows - 31 * chunk_1d,
            )
        ]
        rows_per_owner = padded_rows // 8
        rows_per_rank = rows_per_owner // 32
        expected_2d_start = 5 * rows_per_owner + 17 * rows_per_rank
        assert runs_2d == [
            Run(
                global_offset=(expected_2d_start, 0),
                sizes=(rows_per_rank, 256),
                local_start=0,
                local_size=rows_per_rank,
            )
        ]

    def test_has_logical_rows_protocol_contract(self) -> None:
        # 仅实现 dcp_logical_rows() 的模块通过 HasLogicalRows 运行时协议检查。
        class _PaddedTable(nn.Module):
            def dcp_logical_rows(self) -> Mapping[str, int]:
                return {"weight": 115}

        class _PlainModule(nn.Module):
            pass

        assert isinstance(_PaddedTable(), HasLogicalRows)
        assert not isinstance(_PlainModule(), HasLogicalRows)
