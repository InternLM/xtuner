# Copyright (c) OpenMMLab. All rights reserved.
from collections.abc import Callable
from unittest.mock import patch

import pytest
import torch

from xtuner.model.modules.dispatch.triton_kernels.rms_norm import rms_norm


def _run_rms_norm_case(
    op: Callable[[torch.Tensor, torch.Tensor, float], torch.Tensor],
    m: int,
    n: int,
    dtype: torch.dtype,
    layout: str,
    poison_value: float = 1000.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(4321)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)

    if layout == "transpose_3d":
        x = rand(4, 2, n).transpose(0, 1)
        dy = rand(4, 2, n).transpose(0, 1)
    elif layout == "transpose_x_contig_dy":
        x = rand(4, 2, n).transpose(0, 1)
        dy = rand(2, 4, n)
    elif layout == "contig_x_transpose_dy":
        x = rand(2, 4, n)
        dy = rand(4, 2, n).transpose(0, 1)
    elif layout == "slice_2d":
        x = rand(m, 2 * n)[:, ::2]
        dy = rand(m, 2 * n)[:, 1::2]
    else:
        x = rand(m, n)
        dy = rand(m, n)

    x.requires_grad_()
    w = rand(n).requires_grad_()
    eps = 1e-5

    xf = x.detach().float().requires_grad_()
    wf = w.detach().float().requires_grad_()
    expected_y = xf * (xf.square().mean(-1, keepdim=True) + eps).rsqrt() * wf
    expected_dx, expected_dw = torch.autograd.grad(expected_y, (xf, wf), dy.float())

    orig_empty = torch.empty

    def poisoned_empty(shape: object, *args: object, **kwargs: object) -> torch.Tensor:
        out = orig_empty(shape, *args, **kwargs)
        if isinstance(shape, tuple) and len(shape) == 2 and shape[-1] == n:
            out.fill_(poison_value)
        return out

    with patch.object(torch, "empty", poisoned_empty):
        y = op(x, w, eps)
        dx, dw = torch.autograd.grad(y, (x, w), dy)

    return y, dx, dw, expected_y, expected_dx, expected_dw


def _assert_matches_reference(
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    dtype: torch.dtype,
) -> None:
    for name, actual, expected in zip(("y", "dx", "dw"), outputs[:3], outputs[3:]):
        assert actual.shape == expected.shape
        atol = {"y": 0.008, "dx": 0.008, "dw": 0.025}[name] if dtype == torch.float16 else 0.0001
        torch.testing.assert_close(actual.float(), expected, rtol=0.002, atol=atol)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestTritonRMSNorm:
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize("m", [1, 16, 63, 64, 65, 128, 129])
    @pytest.mark.parametrize("n", [300, 1024, 4096])
    def test_small_m_dw_does_not_read_uninitialized_memory(self, m: int, n: int, dtype: torch.dtype) -> None:
        outputs = _run_rms_norm_case(rms_norm, m, n, dtype, "contiguous", poison_value=1000.0)
        _assert_matches_reference(outputs, dtype)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    def test_small_m_dw_ignores_nan_poisoned_scratch(self, dtype: torch.dtype) -> None:
        outputs = _run_rms_norm_case(rms_norm, 16, 4096, dtype, "contiguous", poison_value=float("nan"))
        assert not torch.isnan(outputs[2]).any()
        _assert_matches_reference(outputs, dtype)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize(
        "layout,m,n",
        [
            ("transpose_3d", 8, 64),
            ("transpose_x_contig_dy", 8, 64),
            ("contig_x_transpose_dy", 8, 64),
            ("slice_2d", 16, 300),
        ],
    )
    def test_non_contiguous_inputs_and_grad_output(self, layout: str, m: int, n: int, dtype: torch.dtype) -> None:
        outputs = _run_rms_norm_case(rms_norm, m, n, dtype, layout, poison_value=1000.0)
        _assert_matches_reference(outputs, dtype)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    def test_empty_batch_m_zero(self, dtype: torch.dtype) -> None:
        x = torch.empty((0, 4096), device="cuda", dtype=dtype, requires_grad=True)
        w = torch.ones((4096,), device="cuda", dtype=dtype, requires_grad=True)
        dy = torch.empty_like(x)
        y = rms_norm(x, w, 1e-5)
        dx, dw = torch.autograd.grad(y, (x, w), dy)
        assert y.shape == x.shape
        assert dx.shape == x.shape
        assert dw.shape == w.shape
        assert torch.all(dw == 0)
