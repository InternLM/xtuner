# Copyright (c) OpenMMLab. All rights reserved.
"""DeepSeek-V4.1 Engram 行分片表的流式 safetensors 导出：标准读取器回读与失败原子性。

TestEngramSave
    test_single_rank_save_is_readable_by_key_and_row_slice               单卡导出的文件可被标准 safetensors 按键和行区间读取
    test_two_ranks_assemble_rows_and_failed_rank_preserves_old_file      两卡拼接完整表且单卡失败时各卡报错、旧文件不被破坏
"""

import os
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
from safetensors import safe_open
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from xtuner.v1.model.deepseek_v41.engram import shard_row_range
from xtuner.v1.model.deepseek_v41.engram_save import save_engram_rows


TABLE_KEY = "model.layers.1.engram.embed.weight"


class TestEngramSave:
    """save_engram_rows 公开契约：标准 safetensors 格式、跨 rank 行区间拼接与失败不发布。"""

    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
    def test_single_rank_save_is_readable_by_key_and_row_slice(self, tmp_path: Path, dtype: torch.dtype):
        # 单进程 world 导出后，safe_open 能按完整张量和任意行切片读到精确值，且不残留临时文件。
        num_embeddings, width = 23, 7
        start, end = shard_row_range(0, num_embeddings, 1)
        full = (torch.arange(num_embeddings * width).view(num_embeddings, width) % 19 - 9).to(dtype)
        dest = tmp_path / "engram.safetensors"

        dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'store'}", rank=0, world_size=1)
        try:
            weight = DTensor.from_local(
                full[start:end],
                device_mesh=init_device_mesh("cpu", (1,), mesh_dim_names=("world",)),
                placements=(Shard(0),),
                run_check=False,
                shape=torch.Size((num_embeddings, width)),
                stride=(width, 1),
            )
            save_engram_rows(dest, TABLE_KEY, weight, dtype, bucket_size=53)
        finally:
            dist.destroy_process_group()

        with safe_open(dest, framework="pt") as file:
            assert list(file.keys()) == [TABLE_KEY]
            tensor = file.get_tensor(TABLE_KEY)
            assert tensor.dtype == dtype
            assert torch.equal(tensor, full)
            row_slice = file.get_slice(TABLE_KEY)
            assert torch.equal(row_slice[5:17], full[5:17])
            assert torch.equal(row_slice[20:], full[20:])
        assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]

    def test_two_ranks_assemble_rows_and_failed_rank_preserves_old_file(self, tmp_path: Path):
        # 两个独立解释器各写一段不整除的行区间（37 行切 19 + 18），标准读取器拼回完整表；
        # 随后 rank 1 传入非法权重触发失败，两个 rank 都收到含 rank 1 的 RuntimeError，旧文件与目录保持干净。
        script = Path(__file__).resolve()
        repo_root = str(script.parents[3])
        worker_env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": f"{repo_root}:{os.environ.get('PYTHONPATH', '')}".rstrip(":"),
        }
        procs = [
            subprocess.Popen(
                [sys.executable, str(script), str(tmp_path), str(rank)],
                env=worker_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for rank in range(2)
        ]
        outputs = []
        for proc in procs:
            try:
                out, err = proc.communicate(timeout=180)
            except subprocess.TimeoutExpired:
                for running in procs:
                    running.kill()
                pytest.fail("Two-rank Engram save timed out and was killed")
            outputs.append((proc.returncode, out, err))
        for returncode, out, err in outputs:
            assert returncode == 0, f"rank worker failed ({returncode}):\n{out}\n{err}"


def _run_two_rank_worker(tmp_dir: Path, rank: int) -> None:
    num_embeddings, width = 37, 5
    full = (torch.arange(num_embeddings * width).view(num_embeddings, width) % 23 - 11).to(torch.bfloat16)
    start, end = shard_row_range(rank, num_embeddings, 2)
    dest = tmp_dir / "engram.safetensors"

    dist.init_process_group(
        "gloo",
        init_method=f"file://{tmp_dir / 'store'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        mesh = init_device_mesh("cpu", (2,), mesh_dim_names=("world",))
        weight = DTensor.from_local(
            full[start:end],
            device_mesh=mesh,
            placements=(Shard(0),),
            run_check=False,
            shape=torch.Size((num_embeddings, width)),
            stride=(width, 1),
        )
        save_engram_rows(dest, TABLE_KEY, weight, torch.bfloat16, bucket_size=41)
        dist.barrier()
        with safe_open(dest, framework="pt") as file:
            assert list(file.keys()) == [TABLE_KEY]
            saved = file.get_tensor(TABLE_KEY)
            assert saved.dtype == torch.bfloat16 and torch.equal(saved, full)
            assert torch.equal(file.get_slice(TABLE_KEY)[start:end], full[start:end])

        # rank 1 在写盘前的 create 阶段校验失败，_check_ranks 必须把失败广播给 rank 0。
        bad_weight = torch.zeros(end - start, width) if rank == 1 else weight
        raised = False
        try:
            save_engram_rows(dest, TABLE_KEY, bad_weight, torch.bfloat16, bucket_size=41)
        except RuntimeError as exc:
            raised = True
            assert "rank 1" in str(exc), str(exc)
        assert raised, "expected collective RuntimeError when rank 1 fails validation"
        dist.barrier()

        with safe_open(dest, framework="pt") as file:
            assert torch.equal(file.get_tensor(TABLE_KEY), full)
        assert not [p for p in tmp_dir.iterdir() if p.name.endswith(".tmp")]
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    _run_two_rank_worker(Path(sys.argv[1]), int(sys.argv[2]))
