"""xtuner's l2norm calls FLA's kernels behind custom ops, so torch.compile must not break at it.

TestL2Norm
    test_matches_fla: forward and backward return FLA's own results, bitwise.
    test_output_contract: ``y`` keeps the shape and dtype of ``x``; ``rstd`` is fp32 with the leading shape.
    test_fake_outputs_match_real_ones: what torch.compile plans with is what the kernel returns.
    test_functions_do_not_break_the_graph: both functions compile under ``fullgraph=True``.
"""

import pytest
import torch
from fla.modules import l2norm as fla_l2norm
from torch._subclasses.fake_tensor import FakeTensorMode

from xtuner.v1.ops import l2norm


SHAPE = (2, 64, 8, 128)


class TestL2Norm:
    @pytest.mark.gpu
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
    def test_matches_fla(self, dtype):
        x = torch.randn(SHAPE, device="cuda", dtype=dtype)
        y, rstd = l2norm.l2norm_fwd(x)
        y_fla, rstd_fla = fla_l2norm.l2norm_fwd(x)
        assert torch.equal(y, y_fla)
        assert torch.equal(rstd, rstd_fla)

        dy = torch.randn_like(y)
        assert torch.equal(l2norm.l2norm_bwd(y, rstd, dy), fla_l2norm.l2norm_bwd(y_fla, rstd_fla, dy))

    @pytest.mark.gpu
    def test_output_contract(self):
        x = torch.randn(SHAPE, device="cuda", dtype=torch.bfloat16)
        y, rstd = l2norm.l2norm_fwd(x)
        assert y.shape == x.shape and y.dtype == x.dtype
        assert rstd.shape == x.shape[:-1] and rstd.dtype == torch.float32
        y_fp32, _ = l2norm.l2norm_fwd(x, output_dtype=torch.float32)
        assert y_fp32.dtype == torch.float32

    @pytest.mark.gpu
    def test_fake_outputs_match_real_ones(self):
        # torch.compile plans the graph from the fake outputs. If they differed from what the kernel
        # really returns in shape, dtype or strides, that plan would be wrong.
        def run(x):
            y, rstd = l2norm.l2norm_fwd(x)
            dy = torch.randn_like(x)
            return y, rstd, l2norm.l2norm_fwd(x, output_dtype=torch.float32)[0], l2norm.l2norm_bwd(y, rstd, dy)

        def same_layout(fake_tensor, real_tensor):
            return (
                fake_tensor.shape == real_tensor.shape
                and fake_tensor.dtype == real_tensor.dtype
                and fake_tensor.stride() == real_tensor.stride()
            )

        with torch.no_grad():
            real = run(torch.randn(SHAPE, device="cuda", dtype=torch.bfloat16))
        with FakeTensorMode():
            fake = run(torch.randn(SHAPE, device="cuda", dtype=torch.bfloat16))

        assert all(same_layout(f, r) for f, r in zip(fake, real, strict=True))

    @pytest.mark.gpu
    def test_functions_do_not_break_the_graph(self):
        # The point of the custom ops: FLA's own functions are ``torch.compiler.disable``-ed.
        x = torch.randn(1, 8, 4, 64, device="cuda", dtype=torch.bfloat16)
        y, rstd = torch.compile(lambda t: l2norm.l2norm_fwd(t), fullgraph=True)(x)
        dx = torch.compile(lambda a, b, c: l2norm.l2norm_bwd(a, b, c), fullgraph=True)(y, rstd, y)
        assert torch.equal(y, l2norm.l2norm_fwd(x)[0])
        assert torch.equal(dx, l2norm.l2norm_bwd(y, rstd, y))
