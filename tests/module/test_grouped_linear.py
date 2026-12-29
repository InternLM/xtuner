"""GroupedLinear 的 FP8 配置选择、Torch 回退与构建期静态校验行为测试。

- TestGroupedLinearFactory
  - test_grouped_gemm_switch_selects_implementation  grouped-GEMM 开关独立决定是否使用 tilewise FP8（无需 adaptive_gemm 也可构建）
  - test_tilewise_fp8_grouped_linear_cpu_torch_fallback_and_live_oracle  无 adaptive_gemm / CPU 环境下走 TorchFloat8BlockGroupGemmOp 前反向并响应实时 XTUNER_HF_IMPL
  - test_tilewise_fp8_grouped_linear_rejects_unwired_deep_gemm_at_init  显式指定 deep_gemm 在构造期即抛 RuntimeError
  - test_float8_modules_import_safe_under_meta_path_blocker  sys.meta_path Blocker 抛 ModuleNotFoundError 时 float8 模块仍安全导入
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.float8.config import Float8Config, ScalingGranularity
from xtuner.v1.float8.float8_gmm_tile_wise import TileWiseFloat8GroupedLinear
from xtuner.v1.module_core.grouped_linear.moe_group_linear import GroupedLinear, build_grouped_linear
from xtuner.v1.ops.moe import ADAPTIVE_GEMM_DEP, TORCH_FP8_GROUP_GEMM, Float8GroupGemmOp


class TestGroupedLinearFactory:
    """验证 build_grouped_linear 工厂分发与 TileWiseFloat8GroupedLinear 后端解析契约。"""

    @pytest.mark.parametrize(
        ("gemm_granularity", "grouped_gemm_granularity", "expected_type"),
        [
            (ScalingGranularity.TILEWISE, None, GroupedLinear),
            (None, ScalingGranularity.TILEWISE, TileWiseFloat8GroupedLinear),
        ],
    )
    def test_grouped_gemm_switch_selects_implementation(
        self,
        gemm_granularity,
        grouped_gemm_granularity,
        expected_type,
    ):
        # 验证 dense GEMM 开关不会误启用 grouped FP8，而 grouped-GEMM 开关会启用它（即使缺 adaptive_gemm 也可回退 torch）
        layer = build_grouped_linear(
            in_features=128,
            out_features=128,
            num_routed_experts=2,
            float8_cfg=Float8Config(
                scaling_granularity_gemm=gemm_granularity,
                scaling_granularity_grouped_gemm=grouped_gemm_granularity,
            ),
        )

        assert type(layer) is expected_type

    def test_tilewise_fp8_grouped_linear_cpu_torch_fallback_and_live_oracle(self) -> None:
        # 验证缺失 adaptive_gemm 时 TileWiseFloat8GroupedLinear("auto") 落回 TorchFloat8BlockGroupGemmOp，CPU 前反向正常且响应实时 XTUNER_HF_IMPL
        # 示例:
        #   adaptive_gemm 不可用 -> TileWiseFloat8GroupedLinear(..., group_gemm_backend="auto").fp8_group_gemm_op is TORCH_FP8_GROUP_GEMM
        #   CPU 输入 x:[10, 128], counts:[4, 6] -> 输出 [10, 128]，x.grad 与 weight.grad 均有限非零
        with patch.object(ADAPTIVE_GEMM_DEP, "_loaded", True), patch.object(ADAPTIVE_GEMM_DEP, "_module", None):
            layer = TileWiseFloat8GroupedLinear(
                in_features=128,
                out_features=128,
                num_routed_experts=2,
                group_gemm_backend="auto",
            )
        assert layer.fp8_group_gemm_op is TORCH_FP8_GROUP_GEMM

        torch.manual_seed(42)
        x = torch.randn(10, 128, dtype=torch.bfloat16, requires_grad=True)
        counts = torch.tensor([4, 6], dtype=torch.int64)
        out = layer(x, counts)
        assert out.shape == (10, 128) and out.dtype == torch.bfloat16 and torch.isfinite(out).all()
        out.float().sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()

        # 注入独立计数的生产/Oracle Float8GroupGemmOp，验证构造期不烘焙 XTUNER_HF_IMPL 且前向实时切换
        class _CountingOracleOp(Float8GroupGemmOp):
            name = "counting_oracle"

            def __init__(self) -> None:
                self.calls = 0

            def oracle_op(self) -> "_CountingOracleOp":
                return self

            def __call__(
                self,
                x_in: torch.Tensor,
                w_in: torch.Tensor,
                tpe: torch.Tensor,
                *,
                block_size: int = 128,
                w_scale: torch.Tensor | None = None,
            ) -> torch.Tensor:
                self.calls += 1
                return TORCH_FP8_GROUP_GEMM(x_in, w_in, tpe, block_size=block_size, w_scale=w_scale)

        class _CountingProdOp(Float8GroupGemmOp):
            name = "counting_prod"

            def __init__(self) -> None:
                self.calls = 0
                self._oracle = _CountingOracleOp()

            def oracle_op(self) -> _CountingOracleOp:
                return self._oracle

            def __call__(
                self,
                x_in: torch.Tensor,
                w_in: torch.Tensor,
                tpe: torch.Tensor,
                *,
                block_size: int = 128,
                w_scale: torch.Tensor | None = None,
            ) -> torch.Tensor:
                self.calls += 1
                return TORCH_FP8_GROUP_GEMM(x_in, w_in, tpe, block_size=block_size, w_scale=w_scale)

        custom_op = _CountingProdOp()
        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true"}):
            layer_live = TileWiseFloat8GroupedLinear(
                in_features=128,
                out_features=128,
                num_routed_experts=2,
                group_gemm_backend=custom_op,
            )
            assert layer_live.fp8_group_gemm_op is custom_op
            out_oracle = layer_live(x.detach(), counts)
            assert out_oracle.shape == (10, 128) and torch.isfinite(out_oracle).all()
            assert custom_op._oracle.calls == 1 and custom_op.calls == 0

        with patch.dict(os.environ, {"XTUNER_HF_IMPL": "false"}):
            out_prod = layer_live(x.detach(), counts)
            assert out_prod.shape == (10, 128) and torch.isfinite(out_prod).all()
            assert custom_op.calls == 1 and custom_op._oracle.calls == 1

    def test_tilewise_fp8_grouped_linear_rejects_unwired_deep_gemm_at_init(self) -> None:
        # 验证显式指定未接入的 deep_gemm 后端在构造期立即抛 RuntimeError
        with pytest.raises(RuntimeError, match="Stage 3"):
            TileWiseFloat8GroupedLinear(
                in_features=128,
                out_features=128,
                num_routed_experts=2,
                group_gemm_backend="deep_gemm",
            )

    def test_float8_modules_import_safe_under_meta_path_blocker(self) -> None:
        # 验证 sys.meta_path Blocker 对 adaptive_gemm 抛 ModuleNotFoundError 时 float8_gmm/linear 仍可干净导入且标志为 False
        repo_root = Path(__file__).resolve().parents[2]
        script = (
            "import sys\n"
            "class _Blocker:\n"
            "    def find_spec(self, fullname, path=None, target=None):\n"
            "        if fullname.split('.', 1)[0] == 'adaptive_gemm':\n"
            "            raise ModuleNotFoundError('Blocked: ' + fullname)\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Blocker())\n"
            "import xtuner.v1.float8.float8_gmm_tile_wise as gmm\n"
            "import xtuner.v1.float8.float8_linear_tile_wise as lin\n"
            "assert gmm.ADAPTIVEGEMM_INSTALLED is False\n"
            "assert lin.ADAPTIVEGEMM_INSTALLED is False\n"
            "print('FLOAT8_BLOCKED_IMPORT_OK')\n"
        )
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(repo_root), XTUNER_DETERMINISTIC="0")
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=60, env=env)
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
        assert "FLOAT8_BLOCKED_IMPORT_OK" in proc.stdout
