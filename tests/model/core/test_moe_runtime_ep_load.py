"""``get_cpu_world_group`` 与 ``MoERuntime`` CPU Gloo EP 负载统计契约测试。

- TestCPUWorldGroup
  - test_reuses_world_with_cpu_backend_and_resets_on_reinit: WORLD 含 CPU 后端时直接复用并在重建后自动失效旧缓存
  - test_creates_and_caches_gloo_group_when_world_lacks_cpu_backend: WORLD 缺少 CPU 后端时仅惰性创建一个 Gloo 组并缓存复用
- TestMoERuntimeEPLoadCPU
  - test_ep_load_metrics_over_4rank_cpu_gloo_without_gpu: 4-rank CPU Gloo 真实收集双 EP 组负载指标且零 GPU 依赖
  - test_ep_load_tracking_noop_for_single_rank_ep_without_collective: ep_size=1 时跳过钩子与集合通信
"""

from __future__ import annotations

import os
import socket
from contextlib import contextmanager
from typing import Any, cast
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

from xtuner.v1.model.core.moe_runtime import MoERuntime
from xtuner.v1.model.core.outputs import BatchForwardInfo
from xtuner.v1.module.decoder_layer.moe_ffn import MoEFFNConfig
from xtuner.v1.module.router.greedy import GreedyRouterConfig
from xtuner.v1.utils.dist_utils import get_cpu_world_group, get_device_mesh


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def _gloo_1rank():
    prev = {k: os.environ.get(k) for k in ("MASTER_ADDR", "MASTER_PORT")}
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(_free_port())
    dist.init_process_group("gloo", rank=0, world_size=1)
    try:
        yield
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        for k, v in prev.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# 4-rank 双 EP 组（EP0=[0,1], EP1=[2,3]）每卡 2 次 dispatch 的接收行数：
# EP0: r0=[60,20], r1=[20,20] -> fair=[40,20], load=(4/3, 2/3), peak=(1.5, 1.0), straggler=4/3
# EP1: r2=[10,90], r3=[90,10] -> fair=[50,50], load=(1.0, 1.0), peak=(1.8, 1.8), straggler=1.8
_DISPATCH_ROWS_BY_RANK: dict[int, tuple[int, int]] = {
    0: (60, 20),
    1: (20, 20),
    2: (10, 90),
    3: (90, 10),
}


def _build_tiny_moe_root(ep_mesh: Any) -> Any:
    ffn = MoEFFNConfig(
        hidden_size=8,
        moe_intermediate_size=16,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_shared_experts=0,
        router_config=GreedyRouterConfig(scoring_func="softmax", router_scaling_factor=1.0, norm_topk_prob=True),
        dispatcher=None,
    ).build(ep_mesh=ep_mesh)
    root = nn.Module()
    root.mlp = ffn
    return root


def _ep_load_4rank_worker(rank: int, world_size: int, port: int, result_queue: Any) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world_size)
    try:
        mesh_2d = get_device_mesh("cpu", (2, 2), mesh_dim_names=("dp", "ep"))
        ep_mesh = mesh_2d["ep"]
        root = _build_tiny_moe_root(ep_mesh)
        runtime = MoERuntime(ep_size=2)

        runtime.begin_step_load_tracking(root, ep_mesh=ep_mesh)
        assert root.mlp.recv_tokens_hook is not None
        for rows in _DISPATCH_ROWS_BY_RANK[rank]:
            root.mlp.recv_tokens_hook(rows)

        # 刻意传入 cuda:0 设备对象，验证 _ep_load_info 全程在 CPU Gloo 上执行且零 GPU 张量分配
        out = runtime.finalize_step_metrics(
            [],
            cast(BatchForwardInfo, {"logs_info": {}}),
            root=root,
            layers=nn.ModuleDict(),
            draft_head=None,
            config=object(),
            ep_mesh=ep_mesh,
            device=torch.device("cuda:0"),
        )
        result_queue.put(
            (
                rank,
                dict(out["logs_info"]),
                root.mlp.recv_tokens_hook is None,
            )
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestCPUWorldGroup:
    """``get_cpu_world_group`` 复用、惰性建组、缓存与生命周期失效契约。"""

    def test_reuses_world_with_cpu_backend_and_resets_on_reinit(self) -> None:
        # 验证未初始化时报错；WORLD 含 CPU 后端时直接复用 WORLD 并在重建后刷新缓存
        # 例: WORLD(gloo) -> get_cpu_world_group() is WORLD；destroy + reinit -> 返回新 WORLD
        with pytest.raises(RuntimeError, match="not initialized"):
            get_cpu_world_group()

        with _gloo_1rank():
            first_world = dist.group.WORLD
            group_a = get_cpu_world_group()
            group_b = get_cpu_world_group()
            assert group_a is first_world
            assert group_b is first_world

            local = torch.tensor([7, 11], dtype=torch.int64, device="cpu")
            gathered = local.new_empty(1, 2)
            dist.all_gather(list(gathered.unbind(0)), local, group=group_a)
            assert gathered.tolist() == [[7, 11]]

        with _gloo_1rank():
            second_world = dist.group.WORLD
            assert second_world is not first_world
            assert get_cpu_world_group() is second_world

    def test_creates_and_caches_gloo_group_when_world_lacks_cpu_backend(self) -> None:
        # 验证 WORLD 仅有 CUDA(nccl) 后端时惰性新建并缓存单个 Gloo 组，WORLD 重建后失效重拉
        # 例: get_backend_config="nccl" -> new_group(backend="gloo") 调用 1 次并缓存返回
        with _gloo_1rank():
            with (
                patch("xtuner.v1.utils.dist_utils.dist.get_backend_config", return_value="nccl"),
                patch("xtuner.v1.utils.dist_utils.dist.new_group", wraps=dist.new_group) as mock_new_group,
            ):
                pg1 = get_cpu_world_group()
                pg2 = get_cpu_world_group()
                assert pg1 is pg2
                assert pg1 is not dist.group.WORLD
                assert mock_new_group.call_count == 1
                assert mock_new_group.call_args.kwargs["backend"] == "gloo"

                local = torch.tensor([3, 5], dtype=torch.int64, device="cpu")
                gathered = local.new_empty(1, 2)
                dist.all_gather(list(gathered.unbind(0)), local, group=pg1)
                assert gathered.tolist() == [[3, 5]]

        # 重建 WORLD 后旧缓存自动失效，回到直接复用新 WORLD
        with _gloo_1rank():
            assert get_cpu_world_group() is dist.group.WORLD


class TestMoERuntimeEPLoadCPU:
    """``MoERuntime`` 通过 CPU Gloo 汇总 EP 负载指标且零 GPU/NCCL 依赖的行为契约。"""

    def test_ep_load_metrics_over_4rank_cpu_gloo_without_gpu(self) -> None:
        # 验证 4-rank 双 EP 组在无 GPU 环境下经 CPU Gloo 准确汇总负载、峰值、最大 rank 与 straggler 指标
        # 例: EP0(r0=[60,20], r1=[20,20]) + EP1(r2=[10,90], r3=[90,10]) -> load_max=4/3@r0, peak_max=1.8@r2, straggler=1.8
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        port = _free_port()
        mp.spawn(_ep_load_4rank_worker, args=(4, port, queue), nprocs=4, join=True)

        results: dict[int, tuple[dict[str, float], bool]] = {}
        for _ in range(4):
            rank, logs_info, hook_cleared = queue.get(timeout=10)
            results[rank] = (logs_info, hook_cleared)

        assert set(results.keys()) == {0, 1, 2, 3}
        expected_load = {0: 4.0 / 3.0, 1: 2.0 / 3.0, 2: 1.0, 3: 1.0}
        expected_peak = {0: 1.5, 1: 1.0, 2: 1.8, 3: 1.8}
        for rank in range(4):
            logs_info, hook_cleared = results[rank]
            assert hook_cleared is True
            assert logs_info["ep_load_ratio"] == pytest.approx(expected_load[rank])
            assert logs_info["ep_load_peak_ratio"] == pytest.approx(expected_peak[rank])
            assert logs_info["ep_load_ratio_max"] == pytest.approx(4.0 / 3.0)
            assert logs_info["ep_load_ratio_max_rank"] == 0.0
            assert logs_info["ep_load_peak_ratio_max"] == pytest.approx(1.8)
            assert logs_info["ep_load_peak_ratio_max_rank"] == 2.0
            assert logs_info["ep_straggler_ratio"] == pytest.approx(1.8)

    def test_ep_load_tracking_noop_for_single_rank_ep_without_collective(self) -> None:
        # 验证 ep_size=1 时不挂载 recv_tokens_hook 且 finalize_step_metrics 不发起集合通信
        with _gloo_1rank():
            ep_mesh = get_device_mesh("cpu", (1,), mesh_dim_names=("ep",))
            root = _build_tiny_moe_root(ep_mesh)
            runtime = MoERuntime(ep_size=1)

            with patch("xtuner.v1.model.core.moe_runtime.dist.all_gather") as mock_all_gather:
                runtime.begin_step_load_tracking(root, ep_mesh=ep_mesh)
                assert root.mlp.recv_tokens_hook is None
                out = runtime.finalize_step_metrics(
                    [],
                    cast(BatchForwardInfo, {"logs_info": {}}),
                    root=root,
                    layers=nn.ModuleDict(),
                    draft_head=None,
                    config=object(),
                    ep_mesh=ep_mesh,
                    device=torch.device("cpu"),
                )
                assert out["logs_info"] == {}
                mock_all_gather.assert_not_called()
