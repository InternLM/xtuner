"""Regression tests for the InterleavedShard (tpep) & HasLogicalRows DCP planners.

TestDCPInterleavedPlanner
    test_interleaved_round_trip                                          同拓扑 InterleavedShard DCP 读写一致。
    test_interleaved_reshard_across_topology                             跨 (ep, tp) 拓扑 InterleavedShard 重分片一致。

TestDCPLogicalRowsPlanner
    test_cross_world_size_and_topology_save_load_with_adamw_and_muon     4 卡 padded 2D 保存 -> 6 卡 1D 不均分 & 6 卡 2D 加载（含纯 padding 0-ReadItem 清零、AdamW 与 Muon 状态）。
    test_logical_rows_validation_and_engine_collection                   校验元数据/形状冲突报错及 collect_dcp_logical_rows 收集契约（含 _orig_mod 与 _checkpoint_wrapped_module 剥离）。
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Mapping
from datetime import timedelta
from pathlib import Path

import parametrize
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.checkpoint.api import CheckpointException
from torch.distributed.checkpoint.filesystem import FileSystemReader
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.distributed.tensor.placement_types import _StridedShard

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.engine.train_engine import collect_dcp_logical_rows
from xtuner.v1.patch import InterleavedShardLoadPlanner, InterleavedShardSavePlanner
from xtuner.v1.utils.interleaved_shard import (
    HasLogicalRows,
    InterleavedShard,
    RuntimeLayout,
    reconstruct_full_tensor,
)


NUM_EXPERTS = 4
NUM_FUSED_PROJECTIONS = 2  # fused_w1w3 packs gate_proj + up_proj per expert.
PER_PROJ_OUT = 8
IN_FEATURES = 6
GLOBAL_ROWS = NUM_EXPERTS * NUM_FUSED_PROJECTIONS * PER_PROJ_OUT


def _global_source() -> torch.Tensor:
    # Deterministic, rank-independent global tensor so every rank agrees on ground truth.
    return torch.arange(GLOBAL_ROWS * IN_FEATURES, device="cuda", dtype=torch.float32).reshape(
        GLOBAL_ROWS, IN_FEATURES
    )


def _build_interleaved_dtensor(ep_size: int, tp_size: int) -> DTensor:
    # Build with ``from_local`` (not ``distribute_tensor``) to mirror ``GroupedLinear``: the latter
    # goes through ``redistribute``, which crashes on ``(Shard, InterleavedShard)`` on torch >= 2.9.
    mesh = init_device_mesh("cuda", (ep_size, tp_size), mesh_dim_names=("ep", "tp"))
    local_experts = NUM_EXPERTS // ep_size
    num_local_stripes = local_experts * NUM_FUSED_PROJECTIONS
    placements = (Shard(0), InterleavedShard(0, num_local_stripes=num_local_stripes))
    g = _global_source()
    # Scatter the deterministic global source into this rank's interleaved runs so every rank holds
    # real, distinct data (from_local does not scatter — the caller must supply the local shard).
    local = torch.empty(GLOBAL_ROWS // (ep_size * tp_size), IN_FEATURES, device="cuda")
    dt = DTensor.from_local(local, mesh, placements, run_check=False)
    for run in RuntimeLayout.from_dtensor(dt).owned_runs():
        start = run.global_offset[0]
        local[run.local_start : run.local_start + run.local_size] = g[start : start + run.local_size]
    return dt


class TestDCPInterleavedPlanner(DeterministicDDPTestCase):
    """InterleavedShard DCP 同拓扑读写与跨拓扑重分片 GPU 行为测试。"""

    @parametrize.parametrize("device", [("cuda",)])
    def test_interleaved_round_trip(self, device: str) -> None:
        # 验证同 (ep, tp) 拓扑下 InterleavedShard、常规 Shard 与普通张量 DCP 保存加载逐位一致
        pg = self.create_pg(device)

        src = _build_interleaved_dtensor(ep_size=2, tp_size=2)
        assert len(RuntimeLayout.from_dtensor(src).owned_runs()) > 1, "expected multiple interleaved runs per rank"
        local_before = src._local_tensor.clone()
        full_before = reconstruct_full_tensor(src).clone()
        optimizer_moment = _build_interleaved_dtensor(ep_size=2, tp_size=2)
        optimizer_moment._local_tensor.add_(1000)
        moment_before = optimizer_moment._local_tensor.clone()

        dp_mesh = init_device_mesh("cuda", (self.world_size,), mesh_dim_names=("dp",))
        regular_global = torch.arange(32, device="cuda", dtype=torch.float32).reshape(8, 4)
        regular = distribute_tensor(regular_global, dp_mesh, (Shard(0),))
        regular_before = regular._local_tensor.clone()
        plain = torch.tensor([3.0, 5.0], device="cuda")

        tmp = [tempfile.mkdtemp()] if dist.get_rank() == 0 else [None]
        dist.broadcast_object_list(tmp, src=0)
        ckpt = Path(tmp[0])

        state = {
            "model": {"w": src, "regular": regular, "plain": plain},
            "optimizer": {
                "state": {"w": {"exp_avg": optimizer_moment}},
                "param_groups": [{"params": ["w"], "lr": 1e-3}],
            },
        }
        dcp.save(state, checkpoint_id=ckpt, planner=InterleavedShardSavePlanner())
        dist.barrier()

        dst = _build_interleaved_dtensor(ep_size=2, tp_size=2)
        dst._local_tensor.zero_()
        dst_moment = _build_interleaved_dtensor(ep_size=2, tp_size=2)
        dst_moment._local_tensor.zero_()
        regular_dst = distribute_tensor(torch.zeros_like(regular_global), dp_mesh, (Shard(0),))
        plain_dst = torch.zeros_like(plain)
        loaded_state = {
            "model": {"w": dst, "regular": regular_dst, "plain": plain_dst},
            "optimizer": {
                "state": {"w": {"exp_avg": dst_moment}},
                "param_groups": [{"params": ["w"], "lr": 0.0}],
            },
        }
        dcp.load(loaded_state, checkpoint_id=ckpt, planner=InterleavedShardLoadPlanner())
        dist.barrier()

        self.assertTrue(torch.equal(local_before, dst._local_tensor), "local shard mismatch after DCP round-trip")
        self.assertTrue(torch.equal(full_before, reconstruct_full_tensor(dst)), "global tensor mismatch")
        self.assertTrue(torch.equal(moment_before, dst_moment._local_tensor), "optimizer state mismatch")
        self.assertTrue(torch.equal(regular_before, regular_dst._local_tensor), "regular DTensor mismatch")
        self.assertTrue(torch.equal(plain, plain_dst), "plain tensor mismatch")
        self.assertEqual(loaded_state["optimizer"]["param_groups"][0]["lr"], 1e-3)

        dist.barrier()
        if dist.get_rank() == 0:
            shutil.rmtree(ckpt)
        torch.cuda.empty_cache()
        try:
            dist.destroy_process_group(pg)
        except Exception:
            pass

    @parametrize.parametrize("device", [("cuda",)])
    def test_interleaved_reshard_across_topology(self, device: str) -> None:
        # 验证 (ep=2, tp=2) 保存的 checkpoint 在 (ep=1, tp=4) 拓扑按全局坐标重分片加载一致
        pg = self.create_pg(device)

        src = _build_interleaved_dtensor(ep_size=2, tp_size=2)
        full_before = reconstruct_full_tensor(src).clone()

        tmp = [tempfile.mkdtemp()] if dist.get_rank() == 0 else [None]
        dist.broadcast_object_list(tmp, src=0)
        ckpt = Path(tmp[0])

        dcp.save({"w": src}, checkpoint_id=ckpt, planner=InterleavedShardSavePlanner())
        dist.barrier()

        dst = _build_interleaved_dtensor(ep_size=1, tp_size=4)
        dst._local_tensor.zero_()
        dcp.load({"w": dst}, checkpoint_id=ckpt, planner=InterleavedShardLoadPlanner())
        dist.barrier()

        self.assertTrue(
            torch.equal(full_before, reconstruct_full_tensor(dst)),
            "global tensor mismatch after resharding (ep=2,tp=2) -> (ep=1,tp=4)",
        )

        dist.barrier()
        if dist.get_rank() == 0:
            shutil.rmtree(ckpt)
        torch.cuda.empty_cache()
        try:
            dist.destroy_process_group(pg)
        except Exception:
            pass

    @property
    def world_size(self) -> int:
        # (ep, tp) = (2, 2) → 4 GPUs.
        return 4

    @property
    def destroy_pg_upon_exit(self) -> bool:
        return False


def _spawn_gloo(fn, args: tuple, nprocs: int, timeout_s: int = 180) -> None:
    context = mp.spawn(fn, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            if context.join(timeout=1):
                return
        raise TimeoutError(f"Gloo DCP test exceeded {timeout_s} seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=10)


def _logical_ground_truth(rows: int, width: int, offset: float = 1.0) -> torch.Tensor:
    return (torch.arange(rows * width, dtype=torch.float32).reshape(rows, width) + offset) / 13.0


def _build_2d_padded_dtensor(
    full_logical: torch.Tensor | None,
    *,
    storage_rows: int,
    width: int,
    num_groups: int,
    group_size: int,
    fill_padding: float,
) -> DTensor:
    mesh = init_device_mesh("cpu", (num_groups, group_size), mesh_dim_names=("fsdp", "owner"))
    node = mesh.get_local_rank("fsdp")
    lane = mesh.get_local_rank("owner")
    rows_per_owner = storage_rows // group_size
    rows_per_rank = rows_per_owner // num_groups
    global_start = lane * rows_per_owner + node * rows_per_rank
    global_end = global_start + rows_per_rank

    local = torch.full((rows_per_rank, width), fill_padding, dtype=torch.float32)
    if full_logical is not None:
        valid = max(0, min(global_end, full_logical.shape[0]) - global_start)
        if valid > 0:
            local[:valid].copy_(full_logical[global_start : global_start + valid])
    placements = (_StridedShard(0, split_factor=group_size), Shard(0))
    return DTensor.from_local(
        local,
        mesh,
        placements,
        run_check=False,
        shape=(storage_rows, width),
        stride=(width, 1),
    )


def _build_1d_sharded_dtensor(
    *,
    global_rows: int,
    width: int,
    world_size: int,
    fill_value: float,
) -> DTensor:
    mesh = init_device_mesh("cpu", (world_size,), mesh_dim_names=("shard",))
    rank = mesh.get_local_rank("shard")
    chunk = (global_rows + world_size - 1) // world_size
    start = min(rank * chunk, global_rows)
    end = min(start + chunk, global_rows)
    local = torch.full((end - start, width), fill_value, dtype=torch.float32)
    return DTensor.from_local(
        local,
        mesh,
        (Shard(0),),
        run_check=False,
        shape=(global_rows, width),
        stride=(width, 1),
    )


def _assert_dtensor_matches_logical(dt: DTensor, expected_logical: torch.Tensor) -> None:
    logical_rows = expected_logical.shape[0]
    local = dt._local_tensor
    for run in RuntimeLayout.from_dtensor(dt).owned_runs():
        global_start = run.global_offset[0]
        valid = max(0, min(run.local_size, logical_rows - global_start))
        if valid > 0:
            actual_valid = local.narrow(0, run.local_start, valid)
            expected_valid = expected_logical[global_start : global_start + valid]
            assert torch.equal(actual_valid, expected_valid)
        pad_rows = run.local_size - valid
        if pad_rows > 0:
            actual_pad = local.narrow(0, run.local_start + valid, pad_rows)
            assert torch.equal(actual_pad, torch.zeros_like(actual_pad))


def _save_4rank_2d_worker(rank: int, world_size: int, init_method: str, ckpt_dir: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        # Table A: 115 logical rows padded to 120 on 4 ranks (2, 2); Table B: 70 logical rows padded to 96
        # so rank (node=1, lane=1) owning [72, 96) is 100% padding (emits 0 WriteItems).
        table_a = _logical_ground_truth(115, 8, offset=1.0)
        exp_avg_a = _logical_ground_truth(115, 8, offset=200.0)
        exp_avg_sq_a = _logical_ground_truth(115, 8, offset=400.0)

        table_b = _logical_ground_truth(70, 4, offset=50.0)
        momentum_b = _logical_ground_truth(70, 4, offset=600.0)
        variance_b = _logical_ground_truth(70, 4, offset=800.0)

        fqn_a_wrapped = "layers.1._checkpoint_wrapped_module.table.weight"
        fqn_b = "layers.2.small_table.weight"

        state = {
            "model": {
                fqn_a_wrapped: _build_2d_padded_dtensor(
                    table_a, storage_rows=120, width=8, num_groups=2, group_size=2, fill_padding=777.0
                ),
                fqn_b: _build_2d_padded_dtensor(
                    table_b, storage_rows=96, width=4, num_groups=2, group_size=2, fill_padding=888.0
                ),
            },
            "optimizer": {
                "state": {
                    fqn_a_wrapped: {
                        "exp_avg": _build_2d_padded_dtensor(
                            exp_avg_a, storage_rows=120, width=8, num_groups=2, group_size=2, fill_padding=777.0
                        ),
                        "exp_avg_sq": _build_2d_padded_dtensor(
                            exp_avg_sq_a, storage_rows=120, width=8, num_groups=2, group_size=2, fill_padding=777.0
                        ),
                        "step": torch.tensor(7.0),
                    },
                    fqn_b: {
                        "momentum": _build_2d_padded_dtensor(
                            momentum_b, storage_rows=96, width=4, num_groups=2, group_size=2, fill_padding=888.0
                        ),
                        "variance": _build_2d_padded_dtensor(
                            variance_b, storage_rows=96, width=4, num_groups=2, group_size=2, fill_padding=888.0
                        ),
                    },
                },
            },
        }
        logical_layouts = {
            "layers.1.table.weight": 115,
            "layers.2.small_table.weight": 70,
        }
        dcp.save(
            state,
            checkpoint_id=Path(ckpt_dir),
            planner=InterleavedShardSavePlanner(logical_row_layouts=logical_layouts),
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _load_6rank_worker(rank: int, world_size: int, init_method: str, ckpt_dir: str, mode: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        table_a = _logical_ground_truth(115, 8, offset=1.0)
        exp_avg_a = _logical_ground_truth(115, 8, offset=200.0)
        exp_avg_sq_a = _logical_ground_truth(115, 8, offset=400.0)

        table_b = _logical_ground_truth(70, 4, offset=50.0)
        momentum_b = _logical_ground_truth(70, 4, offset=600.0)
        variance_b = _logical_ground_truth(70, 4, offset=800.0)

        fqn_a_wrapped = "layers.1._checkpoint_wrapped_module.table.weight"
        fqn_b = "layers.2.small_table.weight"

        # Fill all destinations with dirty sentinel 999.0 to verify valid overwrite & deterministic zero tail.
        if mode == "1d_uneven":
            dst_a = _build_1d_sharded_dtensor(global_rows=115, width=8, world_size=world_size, fill_value=999.0)
            dst_exp_avg_a = _build_1d_sharded_dtensor(
                global_rows=115, width=8, world_size=world_size, fill_value=999.0
            )
            dst_exp_avg_sq_a = _build_1d_sharded_dtensor(
                global_rows=115, width=8, world_size=world_size, fill_value=999.0
            )
            # Table B padded to 96 on 6 ranks (16/rank) -> rank 5 owns [80, 96) pure padding (0 ReadItems)!
            dst_b = _build_1d_sharded_dtensor(global_rows=96, width=4, world_size=world_size, fill_value=999.0)
            dst_mom_b = _build_1d_sharded_dtensor(global_rows=96, width=4, world_size=world_size, fill_value=999.0)
            dst_var_b = _build_1d_sharded_dtensor(global_rows=96, width=4, world_size=world_size, fill_value=999.0)
        else:
            assert mode == "2d_padded"
            dst_a = _build_2d_padded_dtensor(
                None, storage_rows=120, width=8, num_groups=3, group_size=2, fill_padding=999.0
            )
            dst_exp_avg_a = _build_2d_padded_dtensor(
                None, storage_rows=120, width=8, num_groups=3, group_size=2, fill_padding=999.0
            )
            dst_exp_avg_sq_a = _build_2d_padded_dtensor(
                None, storage_rows=120, width=8, num_groups=3, group_size=2, fill_padding=999.0
            )
            # Table B on (3, 2) padded to 96 -> (node=2, lane=1) owns [80, 96) pure padding (0 ReadItems)!
            dst_b = _build_2d_padded_dtensor(
                None, storage_rows=96, width=4, num_groups=3, group_size=2, fill_padding=999.0
            )
            dst_mom_b = _build_2d_padded_dtensor(
                None, storage_rows=96, width=4, num_groups=3, group_size=2, fill_padding=999.0
            )
            dst_var_b = _build_2d_padded_dtensor(
                None, storage_rows=96, width=4, num_groups=3, group_size=2, fill_padding=999.0
            )

        dst_step = torch.tensor(0.0)
        loaded_state = {
            "model": {
                fqn_a_wrapped: dst_a,
                fqn_b: dst_b,
            },
            "optimizer": {
                "state": {
                    fqn_a_wrapped: {
                        "exp_avg": dst_exp_avg_a,
                        "exp_avg_sq": dst_exp_avg_sq_a,
                        "step": dst_step,
                    },
                    fqn_b: {
                        "momentum": dst_mom_b,
                        "variance": dst_var_b,
                    },
                },
            },
        }
        logical_layouts = {
            "layers.1.table.weight": 115,
            "layers.2.small_table.weight": 70,
        }
        planner = InterleavedShardLoadPlanner(logical_row_layouts=logical_layouts)
        dcp.load(loaded_state, checkpoint_id=Path(ckpt_dir), planner=planner)
        dist.barrier()

        _assert_dtensor_matches_logical(dst_a, table_a)
        _assert_dtensor_matches_logical(dst_exp_avg_a, exp_avg_a)
        _assert_dtensor_matches_logical(dst_exp_avg_sq_a, exp_avg_sq_a)
        assert dst_step.item() == 7.0
        _assert_dtensor_matches_logical(dst_b, table_b)
        _assert_dtensor_matches_logical(dst_mom_b, momentum_b)
        _assert_dtensor_matches_logical(dst_var_b, variance_b)
    finally:
        dist.destroy_process_group()


def _mismatch_worker(rank: int, world_size: int, init_method: str, ckpt_dir: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=world_size, timeout=timedelta(seconds=180)
    )
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        # Save fails if local global dim-0 < logical_rows.
        too_small = DTensor.from_local(
            torch.zeros((5, 4), dtype=torch.float32),
            mesh,
            (Shard(0),),
            run_check=False,
            shape=(10, 4),
            stride=(4, 1),
        )
        with pytest.raises(CheckpointException, match=r"ValueError:.*logical_rows=12"):
            dcp.save(
                {"model": {"table.weight": too_small}},
                checkpoint_id=Path(ckpt_dir) / "bad_save",
                planner=InterleavedShardSavePlanner(logical_row_layouts={"table.weight": 12}),
            )

        # Save valid 10 logical rows (padded to 12), then load claiming logical_rows=11 -> ValueError.
        valid = DTensor.from_local(
            torch.ones((6, 4), dtype=torch.float32),
            mesh,
            (Shard(0),),
            run_check=False,
            shape=(12, 4),
            stride=(4, 1),
        )
        good_dir = Path(ckpt_dir) / "good"
        dcp.save(
            {"model": {"table.weight": valid}},
            checkpoint_id=good_dir,
            planner=InterleavedShardSavePlanner(logical_row_layouts={"table.weight": 10}),
        )
        dist.barrier()

        dst = DTensor.from_local(
            torch.zeros((6, 4), dtype=torch.float32),
            mesh,
            (Shard(0),),
            run_check=False,
            shape=(12, 4),
            stride=(4, 1),
        )
        with pytest.raises(CheckpointException, match=r"ValueError:.*expected logical_rows=11"):
            dcp.load(
                {"model": {"table.weight": dst}},
                checkpoint_id=good_dir,
                planner=InterleavedShardLoadPlanner(logical_row_layouts={"table.weight": 11}),
            )
    finally:
        dist.destroy_process_group()


class TestDCPLogicalRowsPlanner:
    """HasLogicalRows 逻辑行裁剪保存与跨拓扑/跨卡数 DCP 加载的 CPU+Gloo 真实测试。"""

    def test_cross_world_size_and_topology_save_load_with_adamw_and_muon(self, tmp_path: Path) -> None:
        # 4 卡 padded 2D (_StridedShard, Shard) 仅写出逻辑行 [0, logical_rows)，随后在 6 卡 1D 不均分与
        # 6 卡 padded 2D 上无损加载模型权重、AdamW (exp_avg/exp_avg_sq/step) 与 Muon (momentum/variance)，
        # 且纯 padding rank（0 ReadItem）与部分 padding 尾部均确定性清零。
        # 示例:
        #   Save (4 ranks 2D): table_a=(120 padded, 115 logical), table_b=(96 padded, 70 logical; rank 3 零 WriteItem)
        #   Metadata on disk:  table_a.size==(115, 8), table_b.size==(70, 4)
        #   Load (6 ranks 1D): table_a 115 行不均分 [20,20,20,20,20,15]; table_b rank 5 全零
        #   Load (6 ranks 2D): table_a 尾部 [115:120) 全零; table_b (node=2,lane=1) 0 ReadItem 全零
        ckpt_dir = tmp_path / "ckpt_4rank_2d"
        _spawn_gloo(
            _save_4rank_2d_worker,
            args=(4, f"file://{tmp_path / 'store_save'}", str(ckpt_dir)),
            nprocs=4,
        )

        # Verify on-disk metadata records logical global shape (padding-free).
        metadata = FileSystemReader(ckpt_dir).read_metadata()
        assert metadata.state_dict_metadata[
            "model.layers.1._checkpoint_wrapped_module.table.weight"
        ].size == torch.Size((115, 8))
        assert metadata.state_dict_metadata[
            "optimizer.state.layers.1._checkpoint_wrapped_module.table.weight.exp_avg"
        ].size == torch.Size((115, 8))
        assert metadata.state_dict_metadata[
            "optimizer.state.layers.1._checkpoint_wrapped_module.table.weight.exp_avg_sq"
        ].size == torch.Size((115, 8))
        assert metadata.state_dict_metadata["model.layers.2.small_table.weight"].size == torch.Size((70, 4))
        assert metadata.state_dict_metadata["optimizer.state.layers.2.small_table.weight.momentum"].size == torch.Size(
            (70, 4)
        )
        assert metadata.state_dict_metadata["optimizer.state.layers.2.small_table.weight.variance"].size == torch.Size(
            (70, 4)
        )

        # Reload onto 6-rank 1D uneven Shard(0) and 6-rank 2D padded (_StridedShard, Shard).
        _spawn_gloo(
            _load_6rank_worker,
            args=(6, f"file://{tmp_path / 'store_load_1d'}", str(ckpt_dir), "1d_uneven"),
            nprocs=6,
        )
        _spawn_gloo(
            _load_6rank_worker,
            args=(6, f"file://{tmp_path / 'store_load_2d'}", str(ckpt_dir), "2d_padded"),
            nprocs=6,
        )

    def test_logical_rows_validation_and_engine_collection(self, tmp_path: Path) -> None:
        # 形状/元数据不匹配抛 ValueError；collect_dcp_logical_rows 剥离 CheckpointWrapper 路径并拒绝冲突声明，
        # 公开 planner 构造器规范化 _orig_mod 与 _checkpoint_wrapped_module 键。
        _spawn_gloo(
            _mismatch_worker,
            args=(2, f"file://{tmp_path / 'store_mismatch'}", str(tmp_path / "mismatch_ckpts")),
            nprocs=2,
        )

        class _PaddedTable(nn.Module):
            def __init__(self, rows: int) -> None:
                super().__init__()
                self._rows = rows
                self.weight = nn.Parameter(torch.zeros(rows, 4))

            def dcp_logical_rows(self) -> Mapping[str, int]:
                return {"weight": self._rows}

        class _Layer(nn.Module):
            def __init__(self, rows: int) -> None:
                super().__init__()
                self.table = _PaddedTable(rows)

        class _Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.layers = nn.ModuleList([checkpoint_wrapper(_Layer(115)), _Layer(70)])

        model = _Model()
        assert isinstance(_PaddedTable(115), HasLogicalRows)
        assert collect_dcp_logical_rows(model) == {
            "layers.0.table.weight": 115,
            "layers.1.table.weight": 70,
        }

        # 清洗后同名 FQN 冲突声明必须抛 ValueError。
        class _ConflictingModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.table = _PaddedTable(115)

            def dcp_logical_rows(self) -> Mapping[str, int]:
                return {"table.weight": 99}

        with pytest.raises(ValueError, match="Conflicting logical row declarations"):
            collect_dcp_logical_rows(_ConflictingModel())

        # 非正整数行数同样经公开收集函数拒绝
        class _InvalidRowsTable(_PaddedTable):
            def dcp_logical_rows(self) -> Mapping[str, int]:
                return {"weight": 0}

        with pytest.raises(ValueError, match="invalid logical row count"):
            collect_dcp_logical_rows(nn.ModuleDict({"t": _InvalidRowsTable(10)}))

        # F8.3: 公开 planner 构造器将 _orig_mod 与 _checkpoint_wrapped_module 同时剥离到同一规范 FQN：
        # 两条带包装段键值不同会在归一化后冲突并抛出携带清洗后 FQN 的 ValueError。
        for planner_cls in (InterleavedShardSavePlanner, InterleavedShardLoadPlanner):
            with pytest.raises(ValueError, match="layers.0.table.weight"):
                planner_cls(
                    logical_row_layouts={
                        "layers.0._checkpoint_wrapped_module._orig_mod.table.weight": 115,
                        "layers.0.table.weight": 99,
                    }
                )
            # 归一化到同一键且值一致时不冲突，可被公开构造器正常接受
            planner_cls(
                logical_row_layouts={
                    "layers.0._checkpoint_wrapped_module._orig_mod.table.weight": 115,
                    "layers.0._orig_mod.table.weight": 115,
                }
            )
