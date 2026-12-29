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

TestClampedSwigluFP32Chunked
    test_chunked_path_matches_the_whole_tensor_expression            超过分块行数时前向与梯度同整张量表达式一致
    test_chunked_path_respects_clamps_and_router_weights             分块路径的截断边界和无权重分支同样一致
    test_chunked_separate_gate_up_matches_the_whole_tensor           分开投影的分块前向与梯度一致
    test_chunked_path_stays_fullgraph_compile_compatible             fullgraph 编译下仍走整张量分支且结果一致
    test_chunk_rows_env_override_and_disable                         环境变量覆盖分块行数、0/none 关闭、非法值报错
"""

import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError

from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig
from xtuner.v1.ops.act_fn import (
    CLAMPED_SWIGLU_FP32_CHUNK_ROWS,
    get_gated_act_fn,
    native_clamped_swiglu,
    native_clamped_swiglu_fp32,
)


LIMIT = 10.0


def _reference(fused_x: torch.Tensor) -> torch.Tensor:
    """The float32 computation written out: clamp, ``x * sigmoid(x)``, multiply, round once."""
    gate, up = torch.chunk(fused_x, 2, dim=-1)
    gate = gate.float().clamp(max=LIMIT)
    up = up.float().clamp(min=-LIMIT, max=LIMIT)
    return (gate * torch.sigmoid(gate) * up).to(fused_x.dtype)


def _weighted_reference(fused_x: torch.Tensor, router_weights: torch.Tensor | None = None) -> torch.Tensor:
    """The same computation with the routing weight multiplied in float32 before one rounding."""
    gate, up = torch.chunk(fused_x, 2, dim=-1)
    gate = gate.float().clamp(max=LIMIT)
    up = up.float().clamp(min=-LIMIT, max=LIMIT)
    activated = F.silu(gate) * up
    if router_weights is not None:
        activated = activated * router_weights.to(torch.float32).unsqueeze(-1)
    return activated.to(fused_x.dtype)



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


class TestClampedSwigluFP32Chunked:
    """超过分块行数的 float32 clamped SwiGLU：分块只省临时量，前向和梯度与整张量表达式一致。"""

    @staticmethod
    def _rows():
        # 刚好跨过分块阈值：第一块满，第二块只有几行。
        return CLAMPED_SWIGLU_FP32_CHUNK_ROWS + 17

    def test_chunked_path_matches_the_whole_tensor_expression(self):
        # 行数超过阈值时走分块路径：前向、输入梯度和路由权重梯度都与整张量表达式逐位相同
        torch.manual_seed(17)
        rows = self._rows()
        fused_x = (torch.randn(rows, 2 * 8) * 4).to(torch.bfloat16)
        router_weights = torch.rand(rows, dtype=torch.float32) * 2
        x_chunk = fused_x.clone().requires_grad_(True)
        w_chunk = router_weights.clone().requires_grad_(True)
        x_ref = fused_x.clone().requires_grad_(True)
        w_ref = router_weights.clone().requires_grad_(True)
        out_chunk = native_clamped_swiglu_fp32(x_chunk, limit=LIMIT, router_weights=w_chunk)
        out_ref = _weighted_reference(x_ref, w_ref)
        torch.testing.assert_close(out_chunk, out_ref, rtol=0, atol=0)
        grad = torch.randn_like(out_chunk)
        d_x_chunk, d_w_chunk = torch.autograd.grad(out_chunk, (x_chunk, w_chunk), grad)
        d_x_ref, d_w_ref = torch.autograd.grad(out_ref, (x_ref, w_ref), grad)
        torch.testing.assert_close(d_x_chunk, d_x_ref, rtol=0, atol=0)
        torch.testing.assert_close(d_w_chunk, d_w_ref, rtol=0, atol=0)

    def test_chunked_path_respects_clamps_and_router_weights(self):
        # 两块的首行放恰好等于和超过上下限的值；有权重和无权重分支的前向、梯度都与整张量表达式一致
        rows = self._rows()
        fused_x = torch.zeros(rows, 2 * 4, dtype=torch.bfloat16)
        boundary = torch.tensor(
            [LIMIT, -LIMIT, LIMIT + 5.0, -LIMIT - 5.0, LIMIT, -LIMIT, LIMIT + 5.0, -LIMIT - 5.0],
            dtype=torch.bfloat16,
        )
        fused_x[0] = boundary
        fused_x[CLAMPED_SWIGLU_FP32_CHUNK_ROWS] = boundary
        for router_weights in (None, torch.linspace(0.5, 1.5, rows, dtype=torch.float32)):
            x_chunk = fused_x.clone().requires_grad_(True)
            w_chunk = router_weights.clone().requires_grad_(True) if router_weights is not None else None
            x_ref = fused_x.clone().requires_grad_(True)
            w_ref = router_weights.clone().requires_grad_(True) if router_weights is not None else None
            out = native_clamped_swiglu_fp32(x_chunk, limit=LIMIT, router_weights=w_chunk)
            ref = _weighted_reference(x_ref, w_ref)
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            grad = torch.randn_like(out)
            inputs_chunk = (x_chunk, w_chunk) if w_chunk is not None else (x_chunk,)
            inputs_ref = (x_ref, w_ref) if w_ref is not None else (x_ref,)
            d_chunk = torch.autograd.grad(out, inputs_chunk, grad)
            d_ref = torch.autograd.grad(ref, inputs_ref, grad)
            for actual, expected in zip(d_chunk, d_ref, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_chunked_separate_gate_up_matches_the_whole_tensor(self):
        # 分开投影的分块实现与整张量表达式前向、两路输入梯度一致
        torch.manual_seed(19)
        rows = self._rows()
        gate = (torch.randn(rows, 8) * 4).to(torch.bfloat16)
        up = (torch.randn(rows, 8) * 4).to(torch.bfloat16)
        fn = get_gated_act_fn("silu", LIMIT, act_in_fp32=True)
        g_chunk = gate.clone().requires_grad_(True)
        u_chunk = up.clone().requires_grad_(True)
        g_ref = gate.clone().requires_grad_(True)
        u_ref = up.clone().requires_grad_(True)
        out = fn(g_chunk, u_chunk)
        ref = (F.silu(g_ref.float().clamp(max=LIMIT)) * u_ref.float().clamp(min=-LIMIT, max=LIMIT)).to(gate.dtype)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        grad = torch.randn_like(out)
        d_gate, d_up = torch.autograd.grad(out, (g_chunk, u_chunk), grad)
        d_gate_ref, d_up_ref = torch.autograd.grad(ref, (g_ref, u_ref), grad)
        torch.testing.assert_close(d_gate, d_gate_ref, rtol=0, atol=0)
        torch.testing.assert_close(d_up, d_up_ref, rtol=0, atol=0)

    def test_chunked_path_stays_fullgraph_compile_compatible(self):
        # fullgraph=True 编译时走整张量分支、不出现 graph break，结果与 eager 相同
        torch.manual_seed(23)
        fused_x = (torch.randn(self._rows(), 2 * 4) * 4).to(torch.bfloat16)
        eager = native_clamped_swiglu_fp32(fused_x, limit=LIMIT)
        compiled = torch.compile(native_clamped_swiglu_fp32, fullgraph=True)
        actual = compiled(fused_x, limit=LIMIT)
        torch.testing.assert_close(actual, eager, rtol=0, atol=0)

    def test_chunk_rows_env_override_and_disable(self, monkeypatch):
        # XTUNER_FP32_SWIGLU_CHUNK_ROWS 覆盖分块行数；0/none 关闭分块；非法值报错；前后结果逐位一致
        torch.manual_seed(29)
        fused_x = (torch.randn(11, 2 * 4) * 4).to(torch.bfloat16)
        router_weights = torch.linspace(0.5, 1.5, 11, dtype=torch.float32)
        ref = _weighted_reference(fused_x, router_weights)
        monkeypatch.setenv("XTUNER_FP32_SWIGLU_CHUNK_ROWS", "4")
        out = native_clamped_swiglu_fp32(fused_x, limit=LIMIT, router_weights=router_weights)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        for raw in ("0", "none"):
            monkeypatch.setenv("XTUNER_FP32_SWIGLU_CHUNK_ROWS", raw)
            out = native_clamped_swiglu_fp32(fused_x, limit=LIMIT, router_weights=router_weights)
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
        for raw in ("-3", "abc"):
            monkeypatch.setenv("XTUNER_FP32_SWIGLU_CHUNK_ROWS", raw)
            with pytest.raises(ValueError, match="XTUNER_FP32_SWIGLU_CHUNK_ROWS"):
                native_clamped_swiglu_fp32(fused_x, limit=LIMIT, router_weights=router_weights)
