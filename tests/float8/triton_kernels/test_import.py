"""``xtuner.v1.float8.triton_kernels`` 懒导入隔离、同名子模块导入顺序保护与编译预热测试。

- TestCpuActorImport
  - test_cpu_actor_triton_kernels_import  CPU Ray Actor 正常导入 triton_kernels 公共符号
- TestFloat8TritonKernelsLazyImportAndCompile
  - test_submodule_import_order_preserves_callable_package_exports  先导全部 5 个同名子模块再导包级核函数仍为可调用对象而非模块
  - test_blocked_triton_import_stays_lazy  屏蔽 triton 后导入 triton_kernels 与全部 FP8 消费模块均不触发 triton 导入
  - test_build_time_warmup_enables_fullgraph_compile  构建期预热接线使 per_tile_quant 在 fullgraph=True 编译下零图中断通过
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import unittest

import ray
import torch


def _run_py_snippet(code: str, *, env_overrides: dict[str, str] | None = None) -> None:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(f"Subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")


class TestCpuActorImport(unittest.TestCase):
    """测试 xtuner.v1.float8.triton_kernels 在 CPU Ray Actor 上的导入行为。"""

    @classmethod
    def setUpClass(cls):
        """测试前设置 Ray 环境。"""
        if not ray.is_initialized():
            ray.init(ignore_reinit_error=True)

    @classmethod
    def tearDownClass(cls):
        """测试后关闭 Ray 环境。"""
        if ray.is_initialized():
            ray.shutdown()

    def test_cpu_actor_triton_kernels_import(self):
        # 在 0 GPU CPU Ray Actor 中导入 triton_kernels 公共符号且保持可调用
        def _import_triton_kernels():
            from xtuner.v1.float8.triton_kernels import (
                per_block_dequant_gemm,
                per_block_quant_gemm,
                per_tile_quant,
            )

            assert callable(per_block_dequant_gemm)
            assert callable(per_block_quant_gemm)
            assert callable(per_tile_quant)
            return 0

        return_code = ray.get(
            ray.remote(_import_triton_kernels).options(num_gpus=0, num_cpus=1).remote(),
            timeout=30,
        )
        self.assertTrue(return_code == 0, "导入 xtuner.v1.float8.triton_kernels 失败")


class TestFloat8TritonKernelsLazyImportAndCompile(unittest.TestCase):
    """测试同名子模块导入顺序保护、无 triton 懒导入安全与构建期预热后的全图编译。"""

    def test_submodule_import_order_preserves_callable_package_exports(self) -> None:
        # 先导 per_block_quant_gemm.per_block_quant_torch 及全部 5 个同名子模块，再导包级核函数均保持可调用
        _run_py_snippet(
            """
            import importlib, types

            # 1. 复现生产路径：先从同名子模块导入辅助函数，再从包级导入同名核函数
            from xtuner.v1.float8.triton_kernels.per_block_quant_gemm import per_block_quant_torch
            from xtuner.v1.float8.triton_kernels import per_block_quant_gemm

            assert callable(per_block_quant_torch)
            assert callable(per_block_quant_gemm), f"expected callable, got {type(per_block_quant_gemm)}"
            assert not isinstance(per_block_quant_gemm, types.ModuleType)

            # 2. 全部 5 个同名子模块逐一先导入后，包级导出均不被模块对象覆盖且子模块仍可通过 sys.modules 导入
            same_named = (
                "per_block_dequant_gemm",
                "per_block_quant_gemm",
                "per_tile_quant",
                "trans_per_block_quant_gemm",
                "trans_per_tile_quant_gemm",
            )
            pkg = importlib.import_module("xtuner.v1.float8.triton_kernels")
            for name in same_named:
                sub = importlib.import_module(f"xtuner.v1.float8.triton_kernels.{name}")
                assert isinstance(sub, types.ModuleType)
                exported = getattr(pkg, name)
                assert callable(exported), f"{name} was shadowed by {type(exported)}"
                assert not isinstance(exported, types.ModuleType)
            """
        )

    def test_blocked_triton_import_stays_lazy(self) -> None:
        # 屏蔽 triton 后导入 triton_kernels 及所有接线模块均不触发顶层 triton 导入
        _run_py_snippet(
            """
            import sys
            sys.modules["triton"] = None

            import xtuner.v1.float8.triton_kernels as tk
            import xtuner.v1.float8.float8_linear_tile_wise  # noqa: F401
            import xtuner.v1.float8.float8_gmm_tile_wise  # noqa: F401
            import xtuner.v1.ops.moe.fp8_group_gemm  # noqa: F401
            import xtuner.v1.ops.quant.fp8_block128  # noqa: F401

            for name in (
                "per_block_dequant_gemm",
                "per_block_quant_gemm",
                "per_tile_quant",
                "trans_per_block_quant_gemm",
                "trans_per_tile_quant_gemm",
                "trans_per_block_quant_expand_128x",
                "trans_per_tile_quant_expand_128x",
                "warmup_triton_kernels",
            ):
                assert callable(getattr(tk, name)), f"{name} is not callable"
            assert sys.modules["triton"] is None
            """,
            # 关闭 tests/conftest.py 注入的 XTUNER_DETERMINISTIC，避免 xtuner/v1/__init__.py 主动导入 triton.runtime
            env_overrides={"XTUNER_DETERMINISTIC": "false"},
        )

    def test_build_time_warmup_enables_fullgraph_compile(self) -> None:
        # 经由构建期预热（TileWiseFloat8Linear/TileWiseFloat8GroupedLinear/AdaptiveGemm/FP8Block128）后 fullgraph=True 零图中断
        if not torch.cuda.is_available():
            from xtuner.v1.ops.moe import TORCH_FP8_GROUP_GEMM

            assert TORCH_FP8_GROUP_GEMM.is_available("cpu") is True
            return

        _run_py_snippet(
            """
            import torch
            from xtuner.v1.float8.float8_linear_tile_wise import TileWiseFloat8Linear
            from xtuner.v1.float8.triton_kernels import per_tile_quant, _KERNEL_CACHE
            from xtuner.v1.ops.quant.fp8_block128 import FP8_BLOCK128_DEQUANTIZER

            assert not _KERNEL_CACHE, "kernels should remain cold before construction"
            # 构建 TileWiseFloat8Linear 应自动预热 float8 triton 核（无需手动调用 warmup_triton_kernels）
            _ = TileWiseFloat8Linear(128, 128)
            assert "per_tile_quant" in _KERNEL_CACHE

            # FP8Block128Dequantizer.require_available("cuda") 同样走预热路径且幂等
            FP8_BLOCK128_DEQUANTIZER.require_available("cuda")

            x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)

            # 1. 预热前绑定的包装函数在 fullgraph=True 下零图中断
            compiled_pre = torch.compile(lambda t: per_tile_quant(t), fullgraph=True)
            q_c, s_c = compiled_pre(x)
            q_e, s_e = per_tile_quant(x)
            assert torch.equal(q_c, q_e) and torch.equal(s_c, s_e)

            # 2. 预热后重新导入的直接可调用对象同样支持 fullgraph=True
            from xtuner.v1.float8.triton_kernels import per_tile_quant as per_tile_quant_post

            compiled_post = torch.compile(lambda t: per_tile_quant_post(t), fullgraph=True)
            q_p, s_p = compiled_post(x)
            assert torch.equal(q_p, q_e) and torch.equal(s_p, s_e)
            """
        )

        _run_py_snippet(
            """
            from xtuner.v1.float8.float8_gmm_tile_wise import TileWiseFloat8GroupedLinear
            from xtuner.v1.float8.triton_kernels import _KERNEL_CACHE
            from xtuner.v1.ops.moe.fp8_group_gemm import ADAPTIVE_GEMM_FP8_GROUP_GEMM

            assert not _KERNEL_CACHE
            if ADAPTIVE_GEMM_FP8_GROUP_GEMM.is_available("cuda"):
                _ = TileWiseFloat8GroupedLinear(128, 128, num_routed_experts=2, group_gemm_backend="auto")
                assert "per_tile_quant" in _KERNEL_CACHE
                ADAPTIVE_GEMM_FP8_GROUP_GEMM.require_available("cuda")
            """
        )


if __name__ == "__main__":
    unittest.main()
