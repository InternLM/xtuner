"""Vision SP 原语（ImageFrameSharder / PatchSequenceSharder / splice_visual_features）行为测试。

TestImageFrameSharderCPU
    test_partition_images_balances_and_covers_all  按整图 patch 数在 CPU 贪心均衡分配，索引不重复不遗漏且确定性
    test_single_rank_patch_and_image_batch_layouts  非 SP 支持扁平 patch 与 [N,C,H,W] 图像批两种布局并返回全局顺序特征
    test_empty_images_returns_zero_token_dummy_graph  零图像输入返回 0 行输出并接入 dummy 计算图
TestPatchSequenceSharderAndSpliceCPU
    test_shard_patches_merge_alignment  merge_unit 对齐切分、尾部补零与 orig_total 返回
    test_splice_visual_features_values_grad_and_count_guard  向量化拼接不改原张量、梯度正确且 expected_count 不符显式报错
TestVisionSPInputGuards
    test_splice_rejects_non_bool_mask  非 bool mask 显式抛出 TypeError
    test_shard_patches_sp_size_guard_and_local_only_padding  sp_size<1 报错且切片仅本地补零、非补零 rank 共享原存储零全量拷贝
    test_image_frame_single_rank_empty_pixel_guard_and_scalar_dummy  单卡有 grids 但空 pixel_values 报 ValueError 且 0-D/1-D dummy 安全
    test_image_frame_rejects_non_cpu_grids  CUDA image_grids_cpu 张量显式 ValueError 防隐式 .tolist() 同步
    test_image_frame_encode_output_shape_contract  2D 多图行数不符、3D 图数不符与 C 维不一致均显式 ValueError
TestVisionSPDistributed (2-GPU NCCL)
    test_image_frame_sharder_2rank_variable_gather_unpad_backward  2 卡乱序均衡分图 + 变长输出 gather/unpad 全局顺序及反向梯度等价
    test_image_frame_sharder_empty_rank_fsdp_dummy_symmetry  空 rank 触发 dummy 视觉前向，与有图 rank 在 FSDP 下前后向对称不死锁
    test_patch_sequence_sharder_2rank_gather_merged_features  merge 对齐分片后经可微 gather 还原全局合并特征并正确反传
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from xtuner.v1.model.compose import (
    ImageFrameSharder,
    PatchSequenceSharder,
    splice_visual_features,
)


def _free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class TestImageFrameSharderCPU:
    """ImageFrameSharder 纯 CPU 分区与单卡布局/空图行为。"""

    def test_partition_images_balances_and_covers_all(self) -> None:
        # 按 patch 数 LPT 均衡分箱：负载差不超过最大单图 patch 数，索引全集覆盖且结果确定性
        grids = [(1, 4, 4), (1, 2, 2), (1, 6, 2), (1, 2, 6), (1, 2, 2), (1, 4, 2)]
        a1 = ImageFrameSharder.partition_images(grids, sp_size=2)
        a2 = ImageFrameSharder.partition_images(torch.tensor(grids, dtype=torch.long), sp_size=2)
        assert a1 == a2
        assert sorted(i for sub in a1 for i in sub) == list(range(len(grids)))
        loads = [sum(grids[i][0] * grids[i][1] * grids[i][2] for i in sub) for sub in a1]
        assert abs(loads[0] - loads[1]) <= 16

        # 图像数少于 SP 数时部分 rank 分到空列表（触发 dummy 分支的前提）
        few = ImageFrameSharder.partition_images([(1, 2, 2)], sp_size=4)
        assert sum(1 for sub in few if not sub) == 3

    def test_single_rank_patch_and_image_batch_layouts(self) -> None:
        # sp_mesh=None 时扁平 patch 与 [N,C,H,W] 图像批布局均按原图顺序输出 2D 特征
        torch.manual_seed(0)
        lin = nn.Linear(8, 5, bias=False)
        grids = [(1, 2, 2), (1, 1, 2)]

        # 扁平 [total_patches, D] 布局（每 patch 输出 1 个特征 -> 拼接长度 = 总 patch 数）
        pv_flat = torch.randn(6, 8)
        out_flat = ImageFrameSharder.run_sharded(
            pv_flat,
            grids,
            encode_fn=lambda pv, g: lin(pv),
            dummy_fn=lambda: torch.zeros(1, 5),
        )
        assert out_flat.shape == (6, 5)
        torch.testing.assert_close(out_flat, lin(pv_flat))

        # [N, C, H, W] 每图一个样本布局：encode_fn 返回 [N_local, tokens_per_img, C] 3D 张量
        pv_imgs = torch.randn(2, 3, 4, 4)
        img_grids = [(1, 4, 4), (1, 4, 4)]

        def encode_imgs(pv: torch.Tensor, g: list[tuple[int, int, int]]) -> torch.Tensor:
            assert pv.shape[0] == len(g)
            assert pv.shape[1:] == (3, 4, 4)
            # 每图压成固定 2 个 5 维 token
            pooled = pv.flatten(1)[:, :5]
            return torch.stack([pooled, pooled + 1.0], dim=1)

        out_imgs = ImageFrameSharder.run_sharded(
            pv_imgs,
            img_grids,
            encode_fn=encode_imgs,
            dummy_fn=lambda: torch.zeros(1, 5),
        )
        assert out_imgs.shape == (4, 5)
        torch.testing.assert_close(out_imgs.reshape(2, 2, 5), encode_imgs(pv_imgs, img_grids))

    def test_empty_images_returns_zero_token_dummy_graph(self) -> None:
        # 0 图像时输出 [0, C] 空张量，dummy_fn 被调用 1 次用于维持图连接
        calls: list[int] = []

        def dummy() -> torch.Tensor:
            calls.append(1)
            return torch.ones(4, 6) * 2.0

        out = ImageFrameSharder.run_sharded(
            torch.empty(0, 8),
            [],
            encode_fn=lambda pv, g: pv,
            dummy_fn=dummy,
        )
        assert out.shape == (0, 6)
        assert calls == [1]


class TestPatchSequenceSharderAndSpliceCPU:
    """PatchSequenceSharder 对齐切分与 splice_visual_features 行为。"""

    def test_shard_patches_merge_alignment(self) -> None:
        # merge_unit=4, sp_size=2 时 total=12 补齐到 16，每 rank 8 行且尾部 4 行为 0，orig_total=12
        patches = torch.arange(12 * 4, dtype=torch.float32).reshape(12, 4)
        s0, total0 = PatchSequenceSharder.shard_patches(patches, merge_unit=4, sp_rank=0, sp_size=2)
        s1, total1 = PatchSequenceSharder.shard_patches(patches, merge_unit=4, sp_rank=1, sp_size=2)
        assert s0.shape == (8, 4) and s1.shape == (8, 4)
        assert total0 == total1 == 12
        torch.testing.assert_close(torch.cat([s0, s1], dim=0)[:12], patches)
        assert torch.count_nonzero(s1[4:]) == 0

        # sp_size=1 直接原样返回不补零
        single, orig = PatchSequenceSharder.shard_patches(patches, merge_unit=4, sp_rank=0, sp_size=1)
        assert single is patches and orig == 12
        with pytest.raises(ValueError, match="merge_unit"):
            PatchSequenceSharder.shard_patches(patches, merge_unit=0, sp_rank=0, sp_size=2)

    def test_splice_visual_features_values_grad_and_count_guard(self) -> None:
        # 布尔 mask 位置写入视觉特征，非 mask 位置保留文本嵌入梯度，原输入不被原地修改，expected_count 校验无 .item() 同步
        device = "cuda" if torch.cuda.is_available() else "cpu"
        base = torch.randn(1, 8, 6, device=device, requires_grad=True)
        base_clone = base.detach().clone()
        mask = torch.zeros(1, 8, dtype=torch.bool, device=device)
        mask[0, [1, 2, 5]] = True
        feats = torch.randn(3, 6, device=device, requires_grad=True)

        out = splice_visual_features(base, mask, feats, expected_count=3)
        torch.testing.assert_close(base, base_clone)  # 不原地污染输入
        torch.testing.assert_close(out[mask], feats)
        torch.testing.assert_close(out[~mask], base_clone[~mask])

        out.sum().backward()
        assert feats.grad is not None and torch.equal(feats.grad, torch.ones_like(feats))
        expected_base_grad = torch.ones_like(base_clone)
        expected_base_grad[mask] = 0.0
        assert base.grad is not None and torch.equal(base.grad, expected_base_grad)

        with pytest.raises(ValueError, match="expected_count"):
            splice_visual_features(base, mask, feats, expected_count=4)
        with pytest.raises(ValueError, match="Boolean mask shape"):
            splice_visual_features(base, torch.zeros(1, 7, dtype=torch.bool, device=device), feats)


class TestVisionSPInputGuards:
    """输入合法性、CPU 内存避免全量拷贝与 dummy/输出形状边界守卫。"""

    def test_splice_rejects_non_bool_mask(self) -> None:
        # long 索引 mask 不再被隐式接受为高级索引，显式抛出 TypeError
        x = torch.ones(1, 4, 3)
        mask_idx = torch.tensor([0, 2], dtype=torch.long)
        with pytest.raises(TypeError, match="torch.bool"):
            splice_visual_features(x, mask_idx, torch.zeros(2, 3))

    def test_shard_patches_sp_size_guard_and_local_only_padding(self) -> None:
        # sp_size=0 或负数抛 ValueError；整除时各 rank 返回视图共享原 patches 存储（证明未 torch.cat 全量张量）
        patches = torch.arange(16 * 3, dtype=torch.float32).reshape(16, 3)
        for bad_sp in (0, -2):
            with pytest.raises(ValueError, match="sp_size"):
                PatchSequenceSharder.shard_patches(patches, merge_unit=4, sp_rank=0, sp_size=bad_sp)

        for r in range(2):
            local, total = PatchSequenceSharder.shard_patches(patches, merge_unit=4, sp_rank=r, sp_size=2)
            assert total == 16 and local.shape == (8, 3)
            assert local.untyped_storage().data_ptr() == patches.untyped_storage().data_ptr()

        # 非整除需补零的尾 rank（total=13, sp=4, merge_unit=4 -> split_size=4）：非补零 rank 仍共享存储，所有 rank 长度均 4 且拼回前缀一致
        p13 = torch.arange(13 * 3, dtype=torch.float32).reshape(13, 3)
        shards = [PatchSequenceSharder.shard_patches(p13, merge_unit=4, sp_rank=r, sp_size=4)[0] for r in range(4)]
        assert all(s.shape == (4, 3) for s in shards)
        assert shards[0].untyped_storage().data_ptr() == p13.untyped_storage().data_ptr()
        torch.testing.assert_close(torch.cat(shards, dim=0)[:13], p13)
        assert torch.count_nonzero(shards[-1][1:]) == 0
        # 尾部完全落在补零区间的 rank（start > total）：slice_start 正确夹紧不越界且输出等长
        p9 = torch.arange(9 * 2, dtype=torch.float32).reshape(9, 2)
        s3, tot9 = PatchSequenceSharder.shard_patches(p9, merge_unit=4, sp_rank=3, sp_size=4)
        assert tot9 == 9 and s3.shape == (4, 2) and torch.count_nonzero(s3) == 0

    def test_image_frame_single_rank_empty_pixel_guard_and_scalar_dummy(self) -> None:
        # 有 grids 但 pixel_values 0 行时单卡也抛 ValueError（不静默跑 dummy）；0-D 与 1-D dummy 不触发 IndexError
        with pytest.raises(ValueError, match="0 rows"):
            ImageFrameSharder.run_sharded(
                torch.empty(0, 8),
                [(1, 1, 1)],
                encode_fn=lambda pv, g: pv,
                dummy_fn=lambda: torch.zeros(4),
            )
        with pytest.raises(ValueError, match="matches neither"):
            ImageFrameSharder.run_sharded(
                torch.randn(3, 8),  # dim0=3 既非 total_patches=5 也非 num_images=2
                [(1, 2, 2), (1, 1, 1)],
                encode_fn=lambda pv, g: pv,
                dummy_fn=lambda: torch.zeros(4),
            )

        scalar_param = torch.tensor(2.0, requires_grad=True)
        out0 = ImageFrameSharder.run_sharded(
            torch.empty(0, 8),
            [],
            encode_fn=lambda pv, g: pv,
            dummy_fn=lambda: scalar_param * 3.0,  # 0-D 标量输出
        )
        assert out0.shape == (0, 1)
        out0.sum().backward()
        assert scalar_param.grad is not None

        out1 = ImageFrameSharder.run_sharded(
            torch.empty(0, 8),
            [],
            encode_fn=lambda pv, g: pv,
            dummy_fn=lambda: torch.ones(6) * 0.0,  # 1-D 向量输出视为 [1, C]
        )
        assert out1.shape == (0, 6)

    def test_image_frame_rejects_non_cpu_grids(self) -> None:
        # CUDA grid 张量传给 CPU grids 接口立即 ValueError，拒绝隐式 .tolist() GPU->CPU 同步
        if not torch.cuda.is_available():
            pytest.skip("CUDA required to build non-CPU tensor")
        cuda_grids = torch.tensor([(1, 2, 2)], dtype=torch.long, device="cuda")
        with pytest.raises(ValueError, match="CPU"):
            ImageFrameSharder.partition_images(cuda_grids, sp_size=2)
        with pytest.raises(ValueError, match="CPU"):
            ImageFrameSharder.run_sharded(
                torch.zeros(4, 8, device="cuda"),
                cuda_grids,
                encode_fn=lambda pv, g: pv,
                dummy_fn=lambda: torch.zeros(4, device="cuda"),
            )

    def test_image_frame_encode_output_shape_contract(self) -> None:
        # 多图时 2D 行数不等于输入 patch 和、3D 首维不等于图数、序列各块 C 维不一致均明确报 ValueError
        pv = torch.randn(8, 4)
        grids = [(1, 2, 2), (1, 2, 2)]  # 各 4 patches，共 8
        with pytest.raises(ValueError, match="2D encode_fn output rows"):
            ImageFrameSharder.run_sharded(
                pv,
                grids,
                encode_fn=lambda p, g: torch.ones(6, 5),  # 下采样到 6 行但只给 2D，无法确定每图行数
                dummy_fn=lambda: torch.zeros(5),
            )
        with pytest.raises(ValueError, match="3D encode_fn output dim0"):
            ImageFrameSharder.run_sharded(
                pv,
                grids,
                encode_fn=lambda p, g: torch.ones(3, 2, 5),  # 3 图维 != 2 张图
                dummy_fn=lambda: torch.zeros(5),
            )
        with pytest.raises(ValueError, match="feature dimension C"):
            ImageFrameSharder.run_sharded(
                pv,
                grids,
                encode_fn=lambda p, g: [torch.ones(4, 5), torch.ones(4, 7)],  # C 维不一致
                dummy_fn=lambda: torch.zeros(5),
            )
        # 单图 2D 下采样输出（任意行数）允许通过
        single = ImageFrameSharder.run_sharded(
            pv[:4],
            [(1, 2, 2)],
            encode_fn=lambda p, g: torch.ones(2, 5),
            dummy_fn=lambda: torch.zeros(5),
        )
        assert single.shape == (2, 5)


# =============================================================================
# 2-GPU distributed tests
# =============================================================================


def _image_out_len(g: tuple[int, int, int]) -> int:
    t, h, w = g
    c = t * h * w
    # 输出长度只依赖图像自身高宽属性（与所在 rank / 批次位置无关）：偶数高压缩一半，奇数高最多 3 个
    return max(1, c // 2) if h % 2 == 0 else min(3, c)


def _image_frame_varlen_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        sp_mesh = init_device_mesh("cuda", (2,))
        sp_group = sp_mesh.get_group()
        dev = torch.device("cuda", rank)
        patch_dim, hidden = 12, 10
        grids = [(1, 4, 4), (1, 3, 2), (1, 6, 2), (1, 2, 6), (1, 3, 4), (1, 4, 2)]
        patch_counts = [t * h * w for t, h, w in grids]
        global_out_lens = [_image_out_len(g) for g in grids]

        enc1 = nn.Linear(patch_dim, 16, bias=True).to(dev)
        enc2 = nn.Linear(16, hidden, bias=True).to(dev)
        with torch.random.fork_rng(devices=[rank]), torch.no_grad():
            torch.manual_seed(77)
            for p in list(enc1.parameters()) + list(enc2.parameters()):
                p.copy_(torch.randn_like(p) * 0.5)
        enc1_ref, enc2_ref = nn.Linear(patch_dim, 16, bias=True).to(dev), nn.Linear(16, hidden, bias=True).to(dev)
        enc1_ref.load_state_dict(enc1.state_dict())
        enc2_ref.load_state_dict(enc2.state_dict())

        def encode_fn(pv: torch.Tensor, local_grids: list[tuple[int, int, int]]) -> list[torch.Tensor]:
            # 模拟 ViT + Aligner：按 local_grids 每图 patch 数切分后各自按图属性池化成变长 token 序列
            pv = pv.to(dev)
            h = torch.nn.functional.silu(enc1(pv))
            counts = [t * hh * w for t, hh, w in local_grids]
            pieces = []
            offset = 0
            for (t, hh, w), c in zip(local_grids, counts):
                seg = h[offset : offset + c]
                offset += c
                if hh % 2 == 0:
                    out = seg[::2]
                else:
                    k = _image_out_len((t, hh, w))
                    out = seg.mean(dim=0, keepdim=True).expand(k, -1)
                pieces.append(enc2(out))
            return pieces

        def dummy_fn() -> torch.Tensor:
            d = torch.zeros(2, patch_dim, device=dev)
            return enc2(torch.nn.functional.silu(enc1(d))).sum() * 0.0

        def ref_encode(pv: torch.Tensor, g: tuple[int, int, int]) -> torch.Tensor:
            h = torch.nn.functional.silu(enc1_ref(pv))
            t, hh, w = g
            if hh % 2 == 0:
                out = h[::2]
            else:
                out = h.mean(dim=0, keepdim=True).expand(_image_out_len(g), -1)
            return enc2_ref(out)

        # 参考：逐张图独立编码再按原图顺序拼接（完全独立于 sharder 内部切分与还原逻辑）
        with torch.random.fork_rng(devices=[rank]):
            torch.manual_seed(55)
            pv_base = torch.randn(sum(patch_counts), patch_dim, device=dev)
            torch.manual_seed(999)
            global_w = torch.randn(sum(global_out_lens), hidden, device=dev)

        pv_ref = pv_base.clone().requires_grad_(True)
        ref_parts: list[torch.Tensor] = []
        off = 0
        for i, c in enumerate(patch_counts):
            ref_parts.append(ref_encode(pv_ref[off : off + c], grids[i]))
            off += c
        ref_cat = torch.cat(ref_parts, dim=0)
        (ref_cat * global_w).sum().backward()

        pv_sp = pv_base.clone().requires_grad_(True)
        sp_out = ImageFrameSharder.run_sharded(
            pv_sp,
            grids,
            encode_fn=encode_fn,
            dummy_fn=dummy_fn,
            sp_mesh=sp_mesh,
        )
        assert sp_out.shape == ref_cat.shape
        torch.testing.assert_close(sp_out, ref_cat, rtol=1e-5, atol=1e-6)

        # 各 rank 对完整全局输出乘相同 w 求和并除以 sp_size -> all_gather 反传 SUM 合并后本地 shard 梯度恰好等于 w
        ((sp_out * global_w).sum() / sp_mesh.size()).backward()

        # 参数梯度跨 SP rank SUM 后与单卡参考完全一致
        for p_ref, p_sp in zip(
            list(enc1_ref.parameters()) + list(enc2_ref.parameters()),
            list(enc1.parameters()) + list(enc2.parameters()),
        ):
            assert p_sp.grad is not None and p_ref.grad is not None
            g = p_sp.grad.clone()
            dist.all_reduce(g, op=dist.ReduceOp.SUM, group=sp_group)
            torch.testing.assert_close(g, p_ref.grad, rtol=1e-4, atol=1e-5)

        assert pv_sp.grad is not None and pv_ref.grad is not None
        pv_grad_sum = pv_sp.grad.clone()
        dist.all_reduce(pv_grad_sum, op=dist.ReduceOp.SUM, group=sp_group)
        torch.testing.assert_close(pv_grad_sum, pv_ref.grad, rtol=1e-4, atol=1e-5)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _image_frame_empty_rank_fsdp_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        mesh = init_device_mesh("cuda", (2,))
        patch_dim, hidden = 8, 6

        class _ViT(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.p0 = nn.Linear(patch_dim, hidden, bias=True)
                self.p1 = nn.Linear(hidden, hidden, bias=True)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.p1(torch.relu(self.p0(x)))

        torch.manual_seed(3)
        vit = _ViT().to("cuda", torch.bfloat16)
        fully_shard(vit.p0, mesh=mesh)
        fully_shard(vit.p1, mesh=mesh)
        fully_shard(vit, mesh=mesh)

        dummy_calls: list[int] = []

        def encode_fn(pv: torch.Tensor, local_grids: Sequence[tuple[int, int, int]]) -> torch.Tensor:
            # 单次调用塔 -> FSDP 前向 all-gather 次数与是否有图无关，严格为 1 次
            return vit(pv.to("cuda"))

        def dummy_fn() -> torch.Tensor:
            dummy_calls.append(1)
            d = torch.ones(4, patch_dim, device="cuda", dtype=torch.bfloat16)
            return vit(d)

        # 只有 1 张图：rank 0 分到该图，rank 1 分到空列表 -> 必须走 dummy_fn * 0.0
        pv = torch.randn(4, patch_dim, device="cuda", dtype=torch.bfloat16)
        grids = [(1, 2, 2)]
        sp_out = ImageFrameSharder.run_sharded(
            pv,
            grids,
            encode_fn=encode_fn,
            dummy_fn=dummy_fn,
            sp_mesh=mesh,
        )
        if rank == 0:
            assert dummy_calls == []
        else:
            assert dummy_calls == [1], f"Empty rank 1 must run dummy_fn exactly once, got {dummy_calls}"
        assert sp_out.shape == (4, hidden)

        # 两 rank 各自对全局返回特征算 loss 再 backward：FSDP 前反向集合通信对称完成不挂起
        (sp_out.float().sum() / mesh.size()).backward()
        grads = [p.grad for p in vit.parameters()]
        assert all(g is not None for g in grads), (
            "FSDP vision tower params must get grads on BOTH ranks (incl. dummy rank)"
        )
        dist.barrier()

        # 全局 0 图边界：各 rank 均走 dummy，输出 0 行，反传安全完成
        dummy_calls.clear()
        empty_out = ImageFrameSharder.run_sharded(
            pv[:0],
            [],
            encode_fn=encode_fn,
            dummy_fn=dummy_fn,
            sp_mesh=mesh,
        )
        assert empty_out.shape == (0, hidden)
        assert dummy_calls == [1]
        empty_out.sum().backward()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _patch_sequence_sp_worker(rank: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        sp_mesh = init_device_mesh("cuda", (2,))
        sp_group = sp_mesh.get_group()
        merge_size = 2
        merge_unit = merge_size**2
        total_patches = 36  # 36 % (2*4) = 4 -> 尾部补 4 个零 patch 到 40，每 rank 20 个 patch -> 5 个合并 token
        patch_dim = 8
        proj = nn.Linear(merge_unit * patch_dim, 6, bias=False).to("cuda")
        torch.manual_seed(5)
        for p in proj.parameters():
            p.data.copy_(torch.randn_like(p) * 0.3)

        torch.manual_seed(66)
        pv_base = torch.randn(total_patches, patch_dim, device="cuda")
        patches = pv_base.clone().requires_grad_(True)
        local_p, orig_total = PatchSequenceSharder.shard_patches(patches, merge_unit=merge_unit, sp_mesh=sp_mesh)
        assert orig_total == total_patches and local_p.shape[0] == 20

        # 模拟本地 ViT 后的 merge block 压缩：每 merge_unit 个连续 patch 拼成一个向量过 projector
        local_feats = proj(local_p.reshape(-1, merge_unit * patch_dim))  # [5, 6]
        real_tokens = orig_total // merge_unit  # 9：块 0..8 恰好覆盖全部 36 个真实 patch，块 9 为纯补零
        gathered = PatchSequenceSharder.gather_merged_features(local_feats, total_tokens=real_tokens, sp_mesh=sp_mesh)
        assert gathered.shape == (real_tokens, 6)

        ref_p = pv_base.clone().requires_grad_(True)
        ref_out = proj(ref_p.reshape(real_tokens, merge_unit * patch_dim))
        torch.testing.assert_close(gathered, ref_out, rtol=1e-5, atol=1e-6)

        w = torch.ones_like(ref_out)
        # 各 rank 都持有完整 gathered 并各算一份本地 loss，除以 sp_size 使跨 rank 总目标等于单卡参考 loss
        (gathered * w).sum().div_(sp_mesh.size()).backward()
        (ref_out * w).sum().backward()
        assert patches.grad is not None and ref_p.grad is not None
        dist.all_reduce(patches.grad, op=dist.ReduceOp.SUM, group=sp_group)
        torch.testing.assert_close(patches.grad, ref_p.grad, rtol=1e-5, atol=1e-6)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestVisionSPDistributed:
    """真实 2-GPU NCCL 下验证两种视觉 SP 原语的前向还原、反向梯度与 FSDP 对称性。"""

    def test_image_frame_sharder_2rank_variable_gather_unpad_backward(self) -> None:
        # 2 卡交错分图 + 变长每图输出 token 数，gather/unpad 后全局顺序与数值、参数与像素梯度均与逐图参考一致
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            pytest.skip("Requires 2 CUDA devices")
        mp.spawn(_image_frame_varlen_worker, args=(_free_port(),), nprocs=2, join=True)

    def test_image_frame_sharder_empty_rank_fsdp_dummy_symmetry(self) -> None:
        # 空 rank 调用 dummy_fn 一次且 FSDP 塔前后向与有图 rank 对称完成，两 rank 参数均有梯度
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            pytest.skip("Requires 2 CUDA devices")
        mp.spawn(_image_frame_empty_rank_fsdp_worker, args=(_free_port(),), nprocs=2, join=True)

    def test_patch_sequence_sharder_2rank_gather_merged_features(self) -> None:
        # merge_unit 对齐切分 36 个 patch（补零到 40），本地合并后经可微 gather 还原 9 个真实 token 且梯度精确回传
        if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
            pytest.skip("Requires 2 CUDA devices")
        mp.spawn(_patch_sequence_sp_worker, args=(_free_port(),), nprocs=2, join=True)
