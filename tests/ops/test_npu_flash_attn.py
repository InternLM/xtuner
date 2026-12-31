"""昇腾变长注意力的缩放测试。

TestNPUFlashAttention
    test_softmax_scale: 验证因果和非因果注意力的显式缩放与默认缩放。
"""

import sys
from unittest.mock import Mock

import pytest
import torch


class TestNPUFlashAttention:
    """昇腾变长注意力的缩放行为。"""

    @pytest.mark.parametrize("causal", [False, True])
    @pytest.mark.parametrize("softmax_scale", [None, 0.375, 0.0])
    def test_softmax_scale(self, monkeypatch, causal, softmax_scale):
        # 只有未指定缩放系数时才根据头维度计算默认值。
        torch_npu = Mock()
        monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
        from xtuner.v1.ops.flash_attn.npu import npu_flash_varlen_attn

        q = torch.zeros(2, 1, 64)
        cu = torch.tensor([0, 2], dtype=torch.int32)
        torch_npu.npu_fusion_attention.return_value = (q,)
        npu_flash_varlen_attn(q, q, q, cu, cu, 2, 2, softmax_scale=softmax_scale, causal=causal)

        expected = 0.125 if softmax_scale is None else softmax_scale
        assert torch_npu.npu_fusion_attention.call_args.kwargs["scale"] == expected
