"""Two-stage (prepare + materialize) HF loading tests.

Coverage map:
- TestPreparedHFLoading
  - test_prepared_cpu_load_matches_direct_cpu_load
"""

import os
import unittest
from pathlib import Path

import torch

from xtuner.v1.model.qwen3_vl import Qwen3VLDense2BConfig


QWEN3_VL_2B_PATH = os.environ.get("QWEN3_VL_2B_PATH")


def _build_cpu_model() -> torch.nn.Module:
    with torch.device("meta"):
        return Qwen3VLDense2BConfig().build()


@unittest.skipUnless(QWEN3_VL_2B_PATH, "requires QWEN3_VL_2B_PATH from the CI environment")
class TestPreparedHFLoading(unittest.TestCase):
    """BaseModel 两阶段加载(prepare_hf + materialize_prepared_hf)与直接加载的等价性。"""

    def test_prepared_cpu_load_matches_direct_cpu_load(self):
        # 行为:compose 模型的 prepare_hf + materialize 两阶段加载与直接
        # from_hf 加载数值等价。
        direct = _build_cpu_model()
        staged = _build_cpu_model()
        model_path = Path(QWEN3_VL_2B_PATH)  # type: ignore[arg-type]

        direct.from_hf(model_path, strict=True, load_device="cpu")
        prepared = staged.prepare_hf(model_path, strict=True)
        staged.materialize_prepared_hf(prepared, device="cpu")

        self.assertEqual(direct.state_dict().keys(), staged.state_dict().keys())
        for name, direct_tensor in direct.state_dict().items():
            torch.testing.assert_close(staged.state_dict()[name], direct_tensor)
