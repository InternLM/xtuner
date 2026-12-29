"""CausalConv1d 与跨卡 Halo 通信 Good Tests（k=7/k=4、FP32 master 梯度、SP halo 零泄漏）。

- TestCausalConv1dBehavior
  - test_dao_kernel_size_guard_and_auto_fallback  dao_cuda k>4 抛 ValueError，auto k=7 回退到 FLA 或 Torch
  - test_legacy_reexports_and_hf_env_unification  重复包装已删除且 _hf_impl_enabled 走 use_hf_oracle
  - test_build_sp_causal_halos_zeroes_cross_doc  build_sp_causal_halos 跨文档 token 严格置零且可微
  - test_causal_halo_exchange_distributed_gloo_2rank  2 进程 gloo 上真实 all_to_all_single_autograd halo 交换与 SP=1 前反向一致
  - test_torch_causal_conv_fullgraph_compile  纯 PyTorch oracle 在单文档与打包文档下 torch.compile(fullgraph=True) 前后向一致
  - test_torch_causal_conv_single_pass_and_exact_f_silu  单文档只走一次 F.conv1d、打包/halo 只走 tap 循环，且激活精确调用 F.silu
- TestTorchCausalConv1dConformance
  - CPU 上对 TorchCausalConv1dOp(k=7) 跑 FP64 unfold 数学 Gold 与 Gate 1~7（Gate 7 用 [0,5,9,16] 跨片文档验证 SP=2==SP=1）
- TestFLACausalConv1dConformance / TestDaoCausalConv1dConformance
  - GPU 上分别对 FLA Triton (k=7) 与 Dao CUDA C++ (k=4) 跑相对锚定 Torch Oracle 的 GPU 门禁及 halo_prefix 验证
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from xtuner._testing.op_conformance import (
    OpConformanceSpec,
    OpConformanceSuite,
    verify_sp_shard_parity,
)
from xtuner.v1.ops.causal_conv1d import (
    DAO_CAUSAL_CONV1D,
    FLA_CAUSAL_CONV1D,
    TORCH_CAUSAL_CONV1D,
    resolve_causal_conv1d_op,
)
from xtuner.v1.ops_core.comm import build_sp_causal_halos


def _conv_unfold_gold(x, weight, bias, cu, activation):
    # 独立参考实现：用 unfold 构造滑窗后点乘，按文档归属屏蔽跨边界 tap
    k = weight.shape[-1]
    pad = k - 1
    b, s, c = x.shape
    xp = F.pad(x.to(torch.float64), (0, 0, pad, 0))
    win = xp.unfold(1, k, 1)  # [b, s, c, k]
    # unfold 窗口顺序为最旧->最新，weight [C, K] tap 序亦最旧->最新
    weighted = win * weight.to(torch.float64).view(1, 1, c, k)
    # 计算每个输出位置各 tap 的来源全局位置，不在同一文档则置零
    cu_f = cu.to(torch.float64)
    pos = torch.arange(s, device=x.device, dtype=torch.float64)
    doc = torch.searchsorted(cu_f, pos, right=True) - 1
    src_pos = pos.unsqueeze(1) - (k - 1 - torch.arange(k, device=x.device, dtype=torch.float64)).unsqueeze(0)
    src_doc = torch.where(
        src_pos >= 0,
        torch.searchsorted(cu_f, src_pos.clamp(min=0), right=True) - 1,
        torch.full_like(src_pos, -1.0),
    )
    tap_ok = (src_doc == doc.unsqueeze(1)).unsqueeze(-1)  # [s, k, 1]
    res = (weighted * tap_ok.view(1, s, 1, k)).sum(dim=-1)
    if bias is not None:
        res = res + bias.to(torch.float64).view(1, 1, c)
    if activation in ("silu", "swish"):
        res = F.silu(res)
    return res


def _make_conv_inputs(k: int, channels: int = 12):
    def factory(dtype: torch.dtype, device: str):
        torch.manual_seed(77)
        x = torch.randn(1, 16, channels, device=device, dtype=dtype, requires_grad=True)
        w = (torch.randn(channels, k, device=device, dtype=torch.float32) * 0.2).to(dtype).requires_grad_(True)
        b = (torch.randn(channels, device=device, dtype=torch.float32) * 0.1).to(dtype).requires_grad_(True)
        cu = torch.tensor([0, 1, 7, 16], device=device, dtype=torch.int32)
        return x, w, b, cu

    return factory


def _conv_call(k: int):
    def call(op, ins):
        x, w, b, cu = ins
        return op(x, w, cu_seqlens=cu, bias=b, activation="silu")

    return call


def _conv_edge_inputs(k: int, device: str, dtype: torch.dtype):
    cases = []
    for label, cu_list in (("single_token", [0, 1]), ("ragged_odd", [0, 3, 4, 9])):
        s = cu_list[-1]
        x = torch.randn(1, s, 16, device=device, dtype=dtype, requires_grad=True)
        w = torch.randn(16, k, device=device, dtype=dtype, requires_grad=True) * 0.2
        b = torch.randn(16, device=device, dtype=dtype, requires_grad=True) * 0.1
        cases.append((label, (x, w, b, torch.tensor(cu_list, device=device, dtype=torch.int32))))
    return cases


def _sp_conv_check(op, k: int, device: str = "cpu") -> None:
    cu_sp = torch.tensor([0, 5, 9, 16], dtype=torch.int32, device=device)
    w = torch.randn(16, k, device=device) * 0.2

    def sp1(x_full, cu_global):
        return op(x_full, w, cu_seqlens=cu_global.to(torch.int32), activation="silu")

    def sp2(x0, x1, cu_global):
        halos = build_sp_causal_halos((x0, x1), cu_global, kernel_size=k)
        cu0 = torch.tensor([0, 5, 8], dtype=torch.int32, device=device)
        cu1 = torch.tensor([0, 1, 8], dtype=torch.int32, device=device)
        y0 = op(x0, w, cu_seqlens=cu0, activation="silu", halo_prefix=halos[0])
        y1 = op(x1, w, cu_seqlens=cu1, activation="silu", halo_prefix=halos[1])
        return y0, y1

    verify_sp_shard_parity(sp1, sp2, cu_seqlens=cu_sp, dim=16, atol=2e-2 if op.name != "torch" else 1e-5)


class TestCausalConv1dBehavior:
    """验证卷积解析器边界保护、旧导出兼容、halo 置零规则及 2-rank 分布式 halo 交换。"""

    def test_dao_kernel_size_guard_and_auto_fallback(self) -> None:
        # 验证 dao_cuda 仅接受 2<=k<=4，非法宽度报错，auto 在 k=1/k=7 回退 FLA 或 Torch
        with pytest.raises(ValueError, match="kernel_size <= 4"):
            resolve_causal_conv1d_op("dao_cuda", kernel_size=7, device="cpu")
        with pytest.raises(ValueError, match="kernel_size <= 4"):
            resolve_causal_conv1d_op("dao_cuda", kernel_size=1, device="cpu")
        op = resolve_causal_conv1d_op("auto", kernel_size=7, device="cpu")
        assert op is TORCH_CAUSAL_CONV1D
        y = op(torch.randn(1, 10, 8), torch.randn(8, 7), cu_seqlens=torch.tensor([0, 10], dtype=torch.int32))
        assert y.shape == (1, 10, 8)
        op_k1 = resolve_causal_conv1d_op("auto", kernel_size=1, device="cpu")
        assert op_k1 is TORCH_CAUSAL_CONV1D
        y1 = op_k1(torch.randn(1, 10, 8), torch.randn(8, 1), cu_seqlens=torch.tensor([0, 10], dtype=torch.int32))
        assert y1.shape == (1, 10, 8)

    def test_legacy_reexports_and_hf_env_unification(self) -> None:
        # 验证 kda/gdn 重复卷积包装已删除、统一实现可用，且 _hf_impl_enabled 与 use_hf_oracle 真值表一致
        import importlib

        import xtuner.v1.ops.gated_deltanet as gdn_pkg
        import xtuner.v1.ops.kda as kda_pkg
        from xtuner.v1.ops.causal_conv1d.dao_cuda import CausalConv1dFn, causal_conv1d_fn
        from xtuner.v1.ops.causal_conv1d.fla_triton import CausalConv1dFunction, causal_conv1d

        assert callable(CausalConv1dFunction.apply) and callable(causal_conv1d)
        assert callable(CausalConv1dFn.apply) and callable(causal_conv1d_fn)
        assert not hasattr(kda_pkg, "get_causal_conv1d_fn") and not hasattr(gdn_pkg, "get_causal_conv1d_fn")
        for removed in ("xtuner.v1.ops.kda.causal_conv1d", "xtuner.v1.ops.gated_deltanet.causal_conv1d"):
            with pytest.raises(ModuleNotFoundError):
                importlib.import_module(removed)
        for val in ("true", "1", "yes", "on"):
            with patch.dict("os.environ", {"XTUNER_HF_IMPL": val}):
                assert kda_pkg._hf_impl_enabled() and gdn_pkg._hf_impl_enabled()
        for val in ("false", "0", ""):
            with patch.dict("os.environ", {"XTUNER_HF_IMPL": val}):
                assert not kda_pkg._hf_impl_enabled() and not gdn_pkg._hf_impl_enabled()

    def test_build_sp_causal_halos_zeroes_cross_doc(self) -> None:
        # 验证当分片边界恰好落在文档边界时，左分片尾部跨文档 halo token 被严格置零
        cu = torch.tensor([0, 8, 16], dtype=torch.int64)
        x0 = torch.ones(1, 8, 4, requires_grad=True)
        x1 = torch.ones(1, 8, 4, requires_grad=True) * 2.0
        halos = build_sp_causal_halos((x0, x1), cu, kernel_size=5)
        assert halos[0] is None and halos[1] is not None
        assert torch.all(halos[1] == 0)
        # 单文档跨边界时则保留真实尾部值
        halos_same = build_sp_causal_halos((x0, x1), torch.tensor([0, 16]), kernel_size=5)
        h_same = halos_same[1]
        assert h_same is not None and torch.all(h_same == 1.0)
        h_same.sum().backward()
        assert x0.grad is not None and torch.all(x0.grad[:, -4:] == 1.0)

    def test_torch_causal_conv_fullgraph_compile(self) -> None:
        # 验证纯 TorchCausalConv1dOp 单文档与打包文档都能在 fullgraph=True 下编译且前后向与 eager 一致
        device = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.randn(1, 16, 12, device=device, dtype=torch.float32, requires_grad=True)
        w = torch.randn(12, 4, device=device, dtype=torch.float32, requires_grad=True)
        compiled = torch.compile(TORCH_CAUSAL_CONV1D, fullgraph=True)
        for cu_vals in ([0, 16], [0, 1, 7, 16]):
            cu = torch.tensor(cu_vals, device=device, dtype=torch.int32)
            y_eager = TORCH_CAUSAL_CONV1D(x, w, cu_seqlens=cu, activation="silu")
            y_comp = compiled(x, w, cu_seqlens=cu, activation="silu")
            torch.testing.assert_close(y_comp, y_eager, rtol=1e-5, atol=1e-6)
            g_eager = torch.autograd.grad(y_eager.square().sum(), (x, w))
            g_comp = torch.autograd.grad(y_comp.square().sum(), (x, w))
            for ge, gc in zip(g_eager, g_comp):
                torch.testing.assert_close(gc, ge, rtol=1e-5, atol=1e-5)

    def test_torch_causal_conv_single_pass_and_exact_f_silu(self) -> None:
        # 验证单文档只走一次 F.conv1d、打包/halo 只走 tap 循环，且激活精确调用 F.silu 与参考逐位一致
        from torch.utils._python_dispatch import TorchDispatchMode

        class _OpRecorder(TorchDispatchMode):
            def __init__(self) -> None:
                self.conv_count = 0
                self.silu_count = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                name = str(func)
                if "convolution" in name:
                    self.conv_count += 1
                if "aten.silu" in name:
                    self.silu_count += 1
                return func(*args, **(kwargs or {}))

        torch.manual_seed(19)
        x = torch.randn(1, 12, 16)
        w = torch.randn(16, 4) * 0.2
        b = torch.randn(16) * 0.1
        single_cu = torch.tensor([0, 12], dtype=torch.int32)
        with _OpRecorder() as single_rec:
            out_single = TORCH_CAUSAL_CONV1D(x, w, cu_seqlens=single_cu, bias=b, activation="silu")
        assert single_rec.conv_count == 1 and single_rec.silu_count == 1

        # 单文档精确参考：FP32 卷积累加 -> bias -> 精确 F.silu，与实现逐位相等
        ref_acc = F.conv1d(
            x.transpose(1, 2),
            w.unsqueeze(1),
            padding=w.shape[-1] - 1,
            groups=16,
        )[:, :, :12].transpose(1, 2)
        ref = F.silu(ref_acc + b.view(1, 1, 16))
        assert torch.equal(out_single, ref)

        packed_cu = torch.tensor([0, 3, 12], dtype=torch.int32)
        with _OpRecorder() as packed_rec:
            _ = TORCH_CAUSAL_CONV1D(x, w, cu_seqlens=packed_cu, bias=b, activation="silu")
        assert packed_rec.conv_count == 0 and packed_rec.silu_count == 1

        halo = torch.zeros(1, 3, 16)
        with _OpRecorder() as halo_rec:
            _ = TORCH_CAUSAL_CONV1D(x, w, cu_seqlens=single_cu, bias=b, activation="silu", halo_prefix=halo)
        assert halo_rec.conv_count == 0 and halo_rec.silu_count == 1

    def test_causal_halo_exchange_distributed_gloo_2rank(self, tmp_path) -> None:
        # 在独立 Python 子进程内用 mp.spawn + gloo 运行 2-rank all_to_all_single_autograd halo 交换并与 SP=1 对比
        script = r"""
import socket
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.device_mesh import init_device_mesh
from xtuner.v1.ops.causal_conv1d import TORCH_CAUSAL_CONV1D
from xtuner.v1.ops_core.comm import causal_halo_exchange


def worker(rank, world_size, port):
    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    try:
        mesh = init_device_mesh("cpu", (world_size,))
        k = 5
        global_cu = torch.tensor([0, 5, 9, 16], dtype=torch.int64)
        torch.manual_seed(909)
        x_full = torch.randn(1, 16, 16, dtype=torch.float32, requires_grad=True)
        w = torch.randn(16, k, dtype=torch.float32) * 0.2
        y_full = TORCH_CAUSAL_CONV1D(x_full, w, cu_seqlens=global_cu, activation="silu")
        y_full.backward(torch.ones_like(y_full))

        mid = 8
        x_local = x_full.detach()[:, rank * mid : (rank + 1) * mid, :].clone().requires_grad_(True)
        halo = causal_halo_exchange(x_local, global_cu, kernel_size=k, sp_mesh=mesh, shard_start=rank * mid)
        cu_local = torch.tensor([0, 5, 8], dtype=torch.int64) if rank == 0 else torch.tensor([0, 1, 8], dtype=torch.int64)
        y_local = TORCH_CAUSAL_CONV1D(x_local, w, cu_seqlens=cu_local, activation="silu", halo_prefix=halo)
        y_local.backward(torch.ones_like(y_local))

        ref_slice = y_full.detach()[:, rank * mid : (rank + 1) * mid, :]
        fwd_err = (y_local - ref_slice).abs().max().item()
        bwd_err = (x_local.grad - x_full.grad[:, rank * mid : (rank + 1) * mid, :]).abs().max().item()
        assert fwd_err < 1e-5 and bwd_err < 1e-5, f"rank {rank} mismatch fwd={fwd_err} bwd={bwd_err}"
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(worker, args=(2, port), nprocs=2, join=True)
"""
        script_path = tmp_path / "halo_gloo_spawn.py"
        script_path.write_text(script, encoding="utf-8")
        import os
        import subprocess
        import sys

        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        proc = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=90,
            env=env,
        )
        assert proc.returncode == 0, f"halo spawn failed:\n{proc.stdout}\n{proc.stderr}"


class TestTorchCausalConv1dConformance(OpConformanceSuite):
    """TorchCausalConv1dOp(k=7) 在 CPU 上的 O1b FP64 锚点与 Gate 1~7 门禁。"""

    SPEC = OpConformanceSpec(
        name="torch_causal_conv1d_k7_cpu",
        op=TORCH_CAUSAL_CONV1D,
        make_inputs=_make_conv_inputs(7, 12),
        call_op=_conv_call(7),
        fp64_math_gold_fn=lambda x, w, b, cu: _conv_unfold_gold(x, w, b, cu, "silu"),
        fp64_rel_l2_tol=2e-2,
        oracle_atol=1e-4,
        oracle_rtol=1e-4,
        packed_op_fn=lambda x, cu: TORCH_CAUSAL_CONV1D(x, torch.ones(8, 4) * 0.1, cu_seqlens=cu, activation="silu"),
        packed_dim=8,
        make_edge_inputs=lambda dev: _conv_edge_inputs(7, dev, torch.float32),
        resolve_with_env_fn=lambda: resolve_causal_conv1d_op("torch", device="cpu"),
        sp_check_fn=lambda spec: _sp_conv_check(TORCH_CAUSAL_CONV1D, 7),
    )


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not FLA_CAUSAL_CONV1D.is_available("cuda"), reason="FLA triton conv unavailable"
)
class TestFLACausalConv1dConformance(OpConformanceSuite):
    """FLACausalConv1dOp(k=7) 的 GPU 候选核 vs Torch Oracle 一致性门禁。"""

    SPEC = OpConformanceSpec(
        name="fla_causal_conv1d_k7_gpu",
        op=FLA_CAUSAL_CONV1D,
        make_inputs=_make_conv_inputs(7, 32),
        call_op=_conv_call(7),
        fp64_math_gold_fn=lambda x, w, b, cu: _conv_unfold_gold(x, w, b, cu, "silu"),
        fp64_rel_l2_tol=3e-2,
        device="cuda",
        oracle_atol=3e-2,
        oracle_rtol=3e-2,
        make_edge_inputs=lambda dev: _conv_edge_inputs(7, dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_causal_conv1d_op("fla_triton", device="cuda"),
        sp_check_fn=lambda spec: _sp_conv_check(FLA_CAUSAL_CONV1D, 7, "cuda"),
        run_determinism=False,
    )

    def test_fp32_master_param_gradients_preserved(self) -> None:
        # 验证 FLA 薄壳在 BF16 前向下仍向 FP32 master weight/bias 回传 FP32 精度梯度
        x = torch.randn(1, 32, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w = (torch.randn(32, 7, device="cuda") * 0.1).requires_grad_(True)
        b = (torch.randn(32, device="cuda") * 0.1).requires_grad_(True)
        cu = torch.tensor([0, 32], device="cuda", dtype=torch.int32)
        y = FLA_CAUSAL_CONV1D(x, w, cu_seqlens=cu, bias=b, activation="silu")
        y.sum().backward()
        assert w.grad is not None and w.grad.dtype == torch.float32 and torch.isfinite(w.grad).all()
        assert b.grad is not None and b.grad.dtype == torch.float32


@pytest.mark.gpu
@pytest.mark.skipif(
    not torch.cuda.is_available() or not DAO_CAUSAL_CONV1D.is_available("cuda"), reason="dao causal_conv1d unavailable"
)
class TestDaoCausalConv1dConformance(OpConformanceSuite):
    """DaoCausalConv1dOp(k=4) 的 GPU 候选核 vs Torch Oracle 一致性门禁（含 halo_prefix 零内核拼接）。"""

    SPEC = OpConformanceSpec(
        name="dao_causal_conv1d_k4_gpu",
        op=DAO_CAUSAL_CONV1D,
        make_inputs=_make_conv_inputs(4, 32),
        call_op=_conv_call(4),
        fp64_math_gold_fn=lambda x, w, b, cu: _conv_unfold_gold(x, w, b, cu, "silu"),
        fp64_rel_l2_tol=3e-2,
        device="cuda",
        dtypes=(torch.bfloat16,),
        oracle_atol=3e-2,
        oracle_rtol=3e-2,
        make_edge_inputs=lambda dev: _conv_edge_inputs(4, dev, torch.bfloat16),
        resolve_with_env_fn=lambda: resolve_causal_conv1d_op("dao_cuda", device="cuda"),
        sp_check_fn=lambda spec: _sp_conv_check(DAO_CAUSAL_CONV1D, 4, "cuda"),
        run_determinism=False,
    )
