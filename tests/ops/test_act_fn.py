"""The float32 clamped SwiGLU of DeepSeek-V4.1 and the switch that selects it.

TestClampedSwigluFP32
    test_keeps_the_input_dtype_and_the_float32_result_in_bfloat16  bfloat16 输出是 float32 结果舍入一次
    test_clamps_the_gate_and_the_up                                  截断上下限
    test_is_the_native_formula_in_float32                            float32 输入下与原实现逐位相同
    test_differs_from_the_native_formula_in_bfloat16                 bfloat16 下与原实现不同
    test_router_weights_go_into_the_float32_product                  路由权重乘在 float32 的乘积里，梯度流到权重
    test_without_router_weights_nothing_changes                      不给路由权重时结果不变

TestActFnSelection
    test_gated_act_fn_in_fp32_matches_the_fused_function             分开的两路投影与拼接版本逐位相同
    test_gated_act_fn_default_is_unchanged                           不开开关时保持原实现
    test_moe_act_fn_config_builds_the_fp32_variant                   路由专家的配置能选出 float32 版本
    test_moe_act_fn_config_requires_the_limit                        缺 clip_limit 时报错
    test_gated_act_fn_fp32_needs_the_limit                           分开投影的入口缺 clip_limit 时同样报错
"""

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError

from xtuner.v1.module_core.decoder_layer.moe_components import MoEActFnConfig
from xtuner.v1.ops.act_fn import get_gated_act_fn, native_clamped_swiglu, native_clamped_swiglu_fp32


LIMIT = 10.0


def _reference(fused_x: torch.Tensor) -> torch.Tensor:
    """The float32 computation written out: clamp, ``x * sigmoid(x)``, multiply, round once."""
    gate, up = torch.chunk(fused_x, 2, dim=-1)
    gate = gate.float().clamp(max=LIMIT)
    up = up.float().clamp(min=-LIMIT, max=LIMIT)
    return (gate * torch.sigmoid(gate) * up).to(fused_x.dtype)


class TestClampedSwigluFP32:
    """Float32 版本的 clamped SwiGLU：结果等于 float32 算完再舍入一次，截断生效。"""

    def test_keeps_the_input_dtype_and_the_float32_result_in_bfloat16(self):
        torch.manual_seed(11)
        fused_x = (torch.randn(65, 2 * 48) * 4).to(torch.bfloat16)
        out = native_clamped_swiglu_fp32(fused_x, split_dim=-1, limit=LIMIT)
        assert out.dtype == torch.bfloat16
        # One unit in the last place of bfloat16 at most: ``F.silu`` and ``x * sigmoid(x)`` may differ
        # in the last bit of float32, which a bfloat16 rounding boundary can turn into one ulp.
        torch.testing.assert_close(out.float(), _reference(fused_x).float(), rtol=2**-8, atol=0)

    def test_clamps_the_gate_and_the_up(self):
        fused_x = torch.tensor([[20.0, 20.0, -20.0, -20.0, 20.0, 3.0]])
        out = native_clamped_swiglu_fp32(fused_x, limit=LIMIT)
        gate, up = torch.chunk(fused_x, 2, dim=-1)
        expected = F.silu(gate.clamp(max=LIMIT)) * up.clamp(min=-LIMIT, max=LIMIT)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_is_the_native_formula_in_float32(self):
        torch.manual_seed(5)
        fused_x = torch.randn(33, 2 * 16) * 6
        out = native_clamped_swiglu_fp32(fused_x, limit=LIMIT)
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, native_clamped_swiglu(fused_x, limit=LIMIT), rtol=0, atol=0)

    def test_differs_from_the_native_formula_in_bfloat16(self):
        # In bfloat16 the native formula rounds ``silu`` and the product to eight mantissa bits each;
        # over a few thousand elements the two results are not the same tensor.
        torch.manual_seed(23)
        fused_x = (torch.randn(257, 2 * 64) * 3).to(torch.bfloat16)
        out = native_clamped_swiglu_fp32(fused_x, limit=LIMIT)
        assert not torch.equal(out, native_clamped_swiglu(fused_x, limit=LIMIT))

    def test_router_weights_go_into_the_float32_product(self):
        torch.manual_seed(7)
        fused_x = (torch.randn(9, 2 * 16) * 3).to(torch.bfloat16)
        # A leaf tensor, so the gradient lands on it.
        router_weights = (torch.rand(9, dtype=torch.float32) * 2).requires_grad_(True)
        out = native_clamped_swiglu_fp32(fused_x, limit=LIMIT, router_weights=router_weights)
        gate, up = torch.chunk(fused_x, 2, dim=-1)
        unweighted = F.silu(gate.float().clamp(max=LIMIT)) * up.float().clamp(min=-LIMIT, max=LIMIT)
        torch.testing.assert_close(out, (unweighted * router_weights[:, None]).to(torch.bfloat16), rtol=0, atol=0)
        # The gradient of the weights is the unweighted activation, summed over the intermediate dimension.
        out.float().sum().backward()
        torch.testing.assert_close(router_weights.grad, unweighted.detach().sum(dim=-1), rtol=1e-5, atol=0)

    def test_without_router_weights_nothing_changes(self):
        torch.manual_seed(7)
        fused_x = (torch.randn(9, 2 * 16) * 3).to(torch.bfloat16)
        without = native_clamped_swiglu_fp32(fused_x, limit=LIMIT)
        torch.testing.assert_close(
            native_clamped_swiglu_fp32(fused_x, limit=LIMIT, router_weights=None), without, rtol=0, atol=0
        )


class TestActFnSelection:
    """选出 float32 版本的三个入口：分开投影的激活函数、路由专家的配置。"""

    def test_gated_act_fn_in_fp32_matches_the_fused_function(self):
        torch.manual_seed(3)
        gate = (torch.randn(19, 24) * 5).to(torch.bfloat16)
        up = (torch.randn(19, 24) * 5).to(torch.bfloat16)
        out = get_gated_act_fn("silu", LIMIT, act_in_fp32=True)(gate, up)
        fused = native_clamped_swiglu_fp32(torch.cat([gate, up], dim=-1), limit=LIMIT)
        torch.testing.assert_close(out, fused, rtol=0, atol=0)

    def test_gated_act_fn_default_is_unchanged(self):
        torch.manual_seed(3)
        gate = (torch.randn(19, 24) * 5).to(torch.bfloat16)
        up = (torch.randn(19, 24) * 5).to(torch.bfloat16)
        out = get_gated_act_fn("silu", LIMIT)(gate, up)
        fused = native_clamped_swiglu(torch.cat([gate, up], dim=-1), limit=LIMIT)
        torch.testing.assert_close(out, fused, rtol=0, atol=0)

    def test_moe_act_fn_config_builds_the_fp32_variant(self):
        torch.manual_seed(3)
        fused_x = (torch.randn(19, 2 * 24) * 5).to(torch.bfloat16)
        out = MoEActFnConfig(act_type="clamped_swiglu_fp32", clip_limit=LIMIT).build()(fused_x, split_dim=-1)
        torch.testing.assert_close(out, native_clamped_swiglu_fp32(fused_x, limit=LIMIT), rtol=0, atol=0)

    def test_moe_act_fn_config_requires_the_limit(self):
        with pytest.raises(ValidationError):
            MoEActFnConfig(act_type="clamped_swiglu_fp32")

    def test_gated_act_fn_fp32_needs_the_limit(self):
        # Without a limit there is nothing to compute in float32: an error, not a silently ignored flag.
        with pytest.raises(ValueError, match="act_in_fp32 needs a swiglu_limit"):
            get_gated_act_fn("silu", None, act_in_fp32=True)
        assert get_gated_act_fn("silu", None) is not None
