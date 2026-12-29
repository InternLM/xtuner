"""真实进程下的梯度归约与裁剪，可通过 torchrun 补充 NCCL 检查。

TestCalTotalNormDistributed
    test_real_gloo_norm_clipping_and_adam               检查分片范数、副本均值、裁剪和 Adam 更新。
    test_chunked_distributed_norm_and_clip_1d_and_2d    检查超 SAFE_FOREACH_NUMEL 分块范数与裁剪（1D 与 2D）。

TestChunkedForeachNormAndScaling
    test_needs_chunked_foreach_single_and_cumulative    单张量或总元素超限时触发分块判定。
    test_chunked_l2_norm_matches_dense_and_strided      连续、非连续与空张量的分块 L2 范数与稠密参考一致。
    test_scale_local_tensors_bitwise_parity_with_foreach 分块缩放与 foreach 缩放逐位一致。
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import DeviceMesh, init_device_mesh
from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
from torch.distributed.tensor.placement_types import Placement, _StridedShard

from xtuner.v1.utils import dtensor as dtensor_utils
from xtuner.v1.utils.dtensor import (
    SAFE_FOREACH_NUMEL,
    cal_total_norm,
    chunked_l2_norm,
    needs_chunked_foreach,
    scale_local_tensors_,
)
from xtuner.v1.utils.grad_norm import cal_grad_norm


def _run_spawn(fn, args: tuple, nprocs: int, timeout_s: int = 180) -> None:
    context = mp.spawn(fn, args=args, nprocs=nprocs, join=False)
    deadline = time.monotonic() + timeout_s
    try:
        while time.monotonic() < deadline:
            if context.join(timeout=1):
                return
        raise TimeoutError(f"Distributed norm regression exceeded {timeout_s} seconds")
    finally:
        for process in context.processes:
            if process.is_alive():
                process.terminate()
        for process in context.processes:
            process.join(timeout=10)


class TestChunkedForeachNormAndScaling:
    """超 SAFE_FOREACH_NUMEL 阈值的本地分块范数与原位缩放行为测试。"""

    def test_needs_chunked_foreach_single_and_cumulative(self) -> None:
        # 单张量元素数超限或批次元素总和超限时返回 True，等于阈值返回 False。
        # 示例:
        #   limit=16, [Tensor(16)]       -> False
        #   limit=16, [Tensor(17)]       -> True
        #   limit=16, [Tensor(10), (7)]  -> True (总和 17 > 16)
        assert SAFE_FOREACH_NUMEL == (1 << 30)
        assert not needs_chunked_foreach([], limit=16)
        assert not needs_chunked_foreach([torch.zeros(4, 4)], limit=16)
        assert needs_chunked_foreach([torch.zeros(17)], limit=16)
        assert needs_chunked_foreach([torch.zeros(2, 5), torch.zeros(7)], limit=16)

    def test_chunked_l2_norm_matches_dense_and_strided(self) -> None:
        # 连续、转置非连续及空张量在小阈值分块下，L2 范数应与整张量参考一致。
        torch.manual_seed(0)
        dense = torch.randn(13, 11, dtype=torch.float32)
        strided = dense.t()
        assert not strided.is_contiguous()

        for dtype, rtol in ((torch.float32, 1e-5), (torch.float64, 1e-13)):
            expected = torch.linalg.vector_norm(dense, ord=2.0, dtype=dtype)
            torch.testing.assert_close(chunked_l2_norm(dense, dtype=dtype, limit=17), expected, rtol=rtol, atol=0.0)
            torch.testing.assert_close(chunked_l2_norm(strided, dtype=dtype, limit=17), expected, rtol=rtol, atol=0.0)

        empty = torch.empty(0, 8, dtype=torch.float32)
        zero_norm = chunked_l2_norm(empty, dtype=torch.float64, limit=4)
        assert zero_norm.shape == ()
        assert zero_norm.dtype == torch.float64
        assert zero_norm.item() == 0.0

    def test_scale_local_tensors_bitwise_parity_with_foreach(self) -> None:
        # 小阈值触发最大维二分递归缩放后，结果应与 torch._foreach_mul_ 逐位一致。
        # 示例:
        #   shapes=[(7, 5), (3, 4, 3)], limit=8, scale=0.375
        #   scale_local_tensors_ 结果 == torch._foreach_mul_ (torch.equal)
        torch.manual_seed(1)
        originals = [
            torch.randn(7, 5, dtype=torch.float32),
            torch.randn(3, 4, 3, dtype=torch.bfloat16),
            torch.randn(9, 6, dtype=torch.float32).t(),  # non-contiguous view
        ]
        scale = torch.tensor(0.375, dtype=torch.float32)

        ref = [t.clone() for t in originals]
        torch._foreach_mul_(ref, scale)

        chunked = [t.clone() for t in originals]
        scale_local_tensors_(chunked, scale, limit=8)

        for got, expected in zip(chunked, ref, strict=True):
            assert torch.equal(got, expected)


class TestCalTotalNormDistributed:
    """分布式梯度与未分片参考值的对比。"""

    def test_real_gloo_norm_clipping_and_adam(self, tmp_path: Path) -> None:
        """Compare distributed clipping and Adam against a dense reference.

        Args:
            tmp_path (Path): Directory for the temporary Gloo rendezvous.
        """
        # 在真实 Gloo 进程上检查分片和副本，确保精度选择能传到裁剪之前。
        _run_spawn(_worker, args=(4, f"file://{tmp_path / 'store'}", "cpu", 2), nprocs=4)

    def test_chunked_distributed_norm_and_clip_1d_and_2d(self, tmp_path: Path) -> None:
        # 缩小 SAFE_FOREACH_NUMEL 触发分块路径后，1D 不均分 Shard(0) 与 2D (_StridedShard, Shard)
        # 的 cal_total_norm(foreach=True) 及 TrainEngine._clip_gradients 均与未分块参考逐位一致。
        _run_spawn(_chunked_worker, args=(4, f"file://{tmp_path / 'chunked_store'}"), nprocs=4)


def _wrap(full: torch.Tensor, local: torch.Tensor, mesh: DeviceMesh, placements: tuple[Placement, ...]) -> DTensor:
    return DTensor.from_local(local.clone(), mesh, placements, run_check=False, shape=full.shape, stride=full.stride())


def _check_norms(device_type: str, ep_size: int) -> None:
    # Strided FSDP sharding of an existing EP shard reverses the ownership order:
    # local = full.chunk(EP)[ep_rank].chunk(FSDP)[fsdp_rank].
    mesh = init_device_mesh(device_type, (2, ep_size), mesh_dim_names=("fsdp", "ep"))
    fsdp_rank, ep_rank = mesh.get_coordinate()
    device = torch.device(device_type, int(os.environ.get("LOCAL_RANK", "0"))) if device_type == "cuda" else "cpu"
    full = (torch.arange(2 * ep_size * 12, dtype=torch.float32, device=device).reshape(-1, 3) - 11) / 17
    strided = (_StridedShard(0, split_factor=ep_size), Shard(0))
    cases = [
        (strided, full.chunk(ep_size)[ep_rank].chunk(2)[fsdp_rank]),
        ((Shard(0), Shard(0)), full.chunk(2)[fsdp_rank].chunk(ep_size)[ep_rank]),
        ((Shard(0), Replicate()), full.chunk(2)[fsdp_rank]),
        ((Replicate(), Shard(0)), full.chunk(ep_size)[ep_rank]),
        ((Replicate(), Replicate()), full),
    ]
    expected = torch.linalg.vector_norm(torch.cat((full.flatten(), (full * 0.3).flatten())))
    mixed = []
    for placements, local in cases:
        grads = [_wrap(full, local, mesh, placements), _wrap(full * 0.3, local * 0.3, mesh, placements)]
        # Three dispatch paths on the regression layout; avoid a redundant full product.
        for foreach in (False, True, None) if placements == strided else (True,):
            torch.testing.assert_close(cal_total_norm(grads, foreach=foreach), expected)
        mixed.extend(grads)
    actual, groups = cal_grad_norm(mixed)
    assert len(groups) == len(cases)
    torch.testing.assert_close(actual, expected * len(cases) ** 0.5)

    local = full.chunk(ep_size)[ep_rank].chunk(2)[fsdp_rank]
    grads = [_wrap(full, local, mesh, strided)]
    torch.testing.assert_close(grads[0].full_tensor(), full)
    torch.testing.assert_close(cal_total_norm(grads, dtype=torch.float64), full.double().norm())
    # 显式请求的高精度范数应保留到计算裁剪系数时。
    precise, _ = cal_grad_norm(grads, dtype=torch.float64)
    torch.testing.assert_close(precise, full.double().norm(), rtol=1e-13, atol=0)
    torch.testing.assert_close(
        cal_total_norm([_wrap(full, torch.zeros_like(local), mesh, strided)]), full.new_zeros(())
    )
    assert cal_total_norm([]).item() == 0

    partial = _wrap(full, full, mesh, (Partial(), Replicate()))
    with pytest.raises(ValueError, match="Unsupported placement type"):
        cal_total_norm([partial], foreach=True)

    # Ordinary Shard supports nonuniform and empty slices; do not synthesize
    # unsupported uneven strided layouts. All ranks still join the reduction.
    flat_mesh = init_device_mesh(device_type, (2 * ep_size,))
    rank = dist.get_rank()
    from xtuner.v1.model_core.base import reduce_replicated_grads

    # 正负大数互相抵消，验证以 FP64 聚合后仍将结果写回原 FP32 梯度。
    replicas = full.new_ones((flat_mesh.size(), 2))
    replicas[0, 0], replicas[-1, 0] = 2**26, -(2**26)
    replica = torch.nn.Parameter(_wrap(replicas[rank], replicas[rank], flat_mesh, (Replicate(),)))
    replica.grad = _wrap(replicas[rank], replicas[rank], flat_mesh, (Replicate(),))
    original = replica.grad
    reduce_replicated_grads([("replica", replica)], accumulation_dtype=torch.float64)
    assert replica.grad is original
    torch.testing.assert_close(original.to_local(), replicas.double().mean(0).float(), rtol=0, atol=0)

    for rows in (2 * ep_size + 1, 1):
        reference = torch.arange(rows * 3, dtype=torch.float32, device=device).reshape(rows, 3) + 1
        width = (rows + flat_mesh.size() - 1) // flat_mesh.size()
        shard = reference[rank * width : (rank + 1) * width]
        grad = _wrap(reference, shard, flat_mesh, (Shard(0),))
        torch.testing.assert_close(cal_total_norm([grad], foreach=True), reference.norm())

    # Exercise production clipping, not a test-only reimplementation. Compare
    # Adam moments as well: first-step Adam updates can mask uniform scale errors.
    from xtuner.v1.engine.train_engine import TrainEngine

    for max_norm in (0.25, 1000.0):
        grad = _wrap(full, local, mesh, strided)
        before, grouped = cal_grad_norm([grad])
        torch.testing.assert_close(before, full.norm())
        TrainEngine._clip_gradients([grad], max_norm, torch.float32, (before, grouped))
        coefficient = torch.clamp(max_norm / (full.norm() + 1e-6), max=1)
        torch.testing.assert_close(grad.to_local(), local * coefficient)
        torch.testing.assert_close(cal_total_norm([grad]), full.norm() * coefficient)
        param = torch.nn.Parameter(torch.ones_like(local))
        dense_param = torch.nn.Parameter(torch.ones_like(full))
        param.grad = grad.to_local().clone()
        dense_param.grad = full * coefficient
        optimizer = torch.optim.AdamW([param], lr=0.01)
        dense_optimizer = torch.optim.AdamW([dense_param], lr=0.01)
        optimizer.step()
        dense_optimizer.step()
        torch.testing.assert_close(param, dense_param.chunk(ep_size)[ep_rank].chunk(2)[fsdp_rank])
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                optimizer.state[param][key],
                dense_optimizer.state[dense_param][key].chunk(ep_size)[ep_rank].chunk(2)[fsdp_rank],
            )
        assert optimizer.state[param]["step"].item() == 1
    dist.barrier()
    if dist.get_rank() == 0:
        print(
            f"PASS: {device_type} {2 * ep_size} ranks, split_factor={ep_size}, norms/clipping/Adam moments", flush=True
        )


def _worker(rank: int, world_size: int, init_method: str, device_type: str, ep_size: int) -> None:
    torch.set_num_threads(1)
    if device_type == "cuda":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl" if device_type == "cuda" else "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=180),
    )
    try:
        _check_norms(device_type, ep_size)
    finally:
        dist.destroy_process_group()


def _chunked_worker(rank: int, world_size: int, init_method: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=180),
    )
    orig_limit = dtensor_utils.SAFE_FOREACH_NUMEL
    try:
        from xtuner.v1.engine.train_engine import TrainEngine

        mesh_2d = init_device_mesh("cpu", (2, 2), mesh_dim_names=("fsdp", "owner"))
        fsdp_rank, owner_rank = mesh_2d.get_coordinate()
        mesh_1d = init_device_mesh("cpu", (world_size,), mesh_dim_names=("shard",))

        # 2D (_StridedShard(0, split_factor=2), Shard(0)): local shard has 24 elements (> shrunk limit 7).
        full_2d = (torch.arange(16 * 6, dtype=torch.float32).reshape(16, 6) - 31) / 13
        local_2d = full_2d.chunk(2)[owner_rank].chunk(2)[fsdp_rank]
        strided_placements = (_StridedShard(0, split_factor=2), Shard(0))

        # 1D uneven Shard(0) with 11 rows across 4 ranks -> row counts [3, 3, 3, 2], elements [12, 12, 12, 8].
        full_1d = (torch.arange(11 * 4, dtype=torch.float32).reshape(11, 4) - 19) / 11
        chunk_rows = (11 + world_size - 1) // world_size
        start = min(rank * chunk_rows, 11)
        end = min(start + chunk_rows, 11)
        local_1d = full_1d[start:end]

        # Shrink threshold so ranks straddle/exceed limit and force chunked norm + chunked clip.
        dtensor_utils.SAFE_FOREACH_NUMEL = 9
        grad_2d = _wrap(full_2d, local_2d, mesh_2d, strided_placements)
        grad_1d = _wrap(full_1d, local_1d, mesh_1d, (Shard(0),))

        # Even with foreach=True, chunked path triggers cleanly without RuntimeError.
        torch.testing.assert_close(cal_total_norm([grad_2d], foreach=True), full_2d.norm())
        torch.testing.assert_close(
            cal_total_norm([grad_2d], foreach=True, dtype=torch.float64),
            full_2d.double().norm(),
            rtol=1e-13,
            atol=0.0,
        )
        torch.testing.assert_close(cal_total_norm([grad_1d], foreach=True), full_1d.norm())

        # Clip via production TrainEngine._clip_gradients and verify bitwise parity vs unchunked scale.
        ref_2d = _wrap(full_2d, local_2d, mesh_2d, strided_placements)
        ref_1d = _wrap(full_1d, local_1d, mesh_1d, (Shard(0),))
        norm_2d, grouped_2d = cal_grad_norm([grad_2d])
        norm_1d, grouped_1d = cal_grad_norm([grad_1d])

        TrainEngine._clip_gradients([grad_2d], 0.5, torch.float32, (norm_2d, grouped_2d))
        TrainEngine._clip_gradients([grad_1d], 0.5, torch.float32, (norm_1d, grouped_1d))

        dtensor_utils.SAFE_FOREACH_NUMEL = orig_limit
        TrainEngine._clip_gradients([ref_2d], 0.5, torch.float32, (norm_2d, group_tensors(ref_2d)))
        TrainEngine._clip_gradients([ref_1d], 0.5, torch.float32, (norm_1d, group_tensors(ref_1d)))

        assert torch.equal(grad_2d.to_local(), ref_2d.to_local())
        assert torch.equal(grad_1d.to_local(), ref_1d.to_local())
        dist.barrier()
    finally:
        dtensor_utils.SAFE_FOREACH_NUMEL = orig_limit
        dist.destroy_process_group()


def group_tensors(grad: DTensor) -> dict:
    return {(grad.device_mesh, grad.placements): [grad]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--ep-size", type=int, default=2)
    args = parser.parse_args()
    _worker(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), "env://", args.device, args.ep_size)
