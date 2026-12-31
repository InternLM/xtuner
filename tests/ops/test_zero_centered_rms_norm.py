# Copyright (c) OpenMMLab. All rights reserved.
"""The zero-centered RMSNorm can follow LMDeploy's inference kernel instead of HF's rounding.

TestZeroCenteredRMSNormDispatch
    test_triton_kernel_is_selected_only_on_cuda_when_enabled: `XTUNER_USE_NATIVE_RMSNORM=0` selects the Triton kernel.
    test_native_path_is_kept_by_default: without the switch the native path stays.
    test_triton_entry_passes_zero_centered_weight: the entry hands `zero_centered_weight=True` to the kernel.

TestRMSNormTriton
    test_zero_centered_forward_is_bitwise_equal_to_lmdeploy: the zero-centered forward matches inference.
    test_zero_centered_gradients_match_native_path: its backward stays close to the native path.
    test_default_forward_matches_native_path: the standard Triton RMSNorm stays close to the native path.
    test_zero_centered_launch_pins_lmdeploy_warps: the zero-centered forward fixes the warp count of inference.
"""

import sys
from types import ModuleType

import pytest
import torch

from xtuner.v1.ops.rms_norm import (
    _triton_rms_norm,
    _triton_zero_centered_rms_norm,
    get_rms_norm_fn,
    get_zero_centered_rms_norm_fn,
    native_rms_norm,
    native_zero_centered_rms_norm,
)


EPS = 1e-6


def _set_switches(monkeypatch, native_rmsnorm: str | None, hf_impl: str | None) -> None:
    for name, value in (("XTUNER_USE_NATIVE_RMSNORM", native_rmsnorm), ("XTUNER_HF_IMPL", hf_impl)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)


class TestZeroCenteredRMSNormDispatch:
    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    @pytest.mark.parametrize("hf_impl", [None, "true"])
    def test_triton_kernel_is_selected_only_on_cuda_when_enabled(self, monkeypatch, device: str, hf_impl: str | None):
        monkeypatch.setattr("xtuner.v1.utils.device._DEVICE", device)
        _set_switches(monkeypatch, native_rmsnorm="0", hf_impl=hf_impl)

        expected = (
            _triton_zero_centered_rms_norm if (device == "cuda" and hf_impl is None) else native_zero_centered_rms_norm
        )
        assert get_zero_centered_rms_norm_fn() is expected
        assert get_rms_norm_fn() is (_triton_rms_norm if (device == "cuda" and hf_impl is None) else native_rms_norm)

    @pytest.mark.parametrize("device", ["cpu", "cuda"])
    def test_native_path_is_kept_by_default(self, monkeypatch, device: str):
        monkeypatch.setattr("xtuner.v1.utils.device._DEVICE", device)
        _set_switches(monkeypatch, native_rmsnorm=None, hf_impl=None)

        assert get_zero_centered_rms_norm_fn() is native_zero_centered_rms_norm
        assert get_rms_norm_fn() is native_rms_norm

    def test_triton_entry_passes_zero_centered_weight(self, monkeypatch):
        calls = []
        # The kernel module needs a GPU to import; a stub keeps the entry's call visible.
        stub = ModuleType("xtuner.v1.ops.rms_norm.gpu")
        stub.rms_norm_fn = lambda *args, **kwargs: calls.append((args, kwargs)) or torch.zeros(1)
        monkeypatch.setitem(sys.modules, "xtuner.v1.ops.rms_norm.gpu", stub)
        x, weight = torch.randn(4, 256), torch.randn(256)

        assert _triton_zero_centered_rms_norm(x, weight, EPS).shape == (1,)
        args, kwargs = calls[0]
        assert len(args) == 2 and args[0] is x and args[1] is weight
        assert kwargs == {"bias": None, "eps": EPS, "zero_centered_weight": True}

        _triton_rms_norm(x, weight, EPS)
        args, kwargs = calls[1]
        assert len(args) == 2 and args[0] is x and args[1] is weight
        assert kwargs == {"bias": None, "eps": EPS}


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestRMSNormTriton:
    @pytest.mark.parametrize("shape", [(1, 314, 256), (2048, 256), (1, 314, 5120), (2048, 5120), (1, 8192, 5120)])
    def test_zero_centered_forward_is_bitwise_equal_to_lmdeploy(self, shape: tuple[int, ...]):
        lmdeploy_rms_norm = pytest.importorskip("lmdeploy.pytorch.kernels.cuda.rms_norm").rms_norm
        hidden = shape[-1]
        torch.manual_seed(0)
        x = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 3
        weight = torch.randn(hidden, device="cuda", dtype=torch.bfloat16) * 0.1

        expected = lmdeploy_rms_norm(x, weight.float() + 1.0, EPS)
        torch.testing.assert_close(_triton_zero_centered_rms_norm(x, weight, EPS), expected, atol=0, rtol=0)

    @pytest.mark.parametrize("hidden", [256, 5120])
    def test_zero_centered_gradients_match_native_path(self, hidden: int):
        torch.manual_seed(0)
        x0 = torch.randn(314, hidden, device="cuda") * 3
        weight0 = torch.randn(hidden, device="cuda") * 0.1
        dy = torch.randn(314, hidden, device="cuda")
        grads = {}
        for name, fn in (("triton", _triton_zero_centered_rms_norm), ("native", native_zero_centered_rms_norm)):
            x = x0.clone().requires_grad_()
            weight = weight0.clone().requires_grad_()
            (fn(x, weight, EPS) * dy).sum().backward()
            grads[name] = (x.grad, weight.grad)

        for triton, native in zip(grads["triton"], grads["native"]):
            torch.testing.assert_close(triton, native, rtol=1e-4, atol=1e-5)

    def test_default_forward_matches_native_path(self):
        torch.manual_seed(0)
        x = torch.randn(2048, 5120, device="cuda") * 3
        weight = torch.randn(5120, device="cuda") * 0.1

        torch.testing.assert_close(
            _triton_rms_norm(x, weight, EPS), native_rms_norm(x, weight, EPS), rtol=1e-5, atol=1e-6
        )

    @pytest.mark.parametrize("block_n,warps", [(256, 1), (4096, 2), (8192, 4), (16384, 4)])
    def test_zero_centered_launch_pins_lmdeploy_warps(self, block_n: int, warps: int):
        gpu = pytest.importorskip("xtuner.v1.ops.rms_norm.gpu")

        kernel, launch_kwargs = gpu._fwd_launch(True, block_n)
        assert kernel is gpu._layer_norm_fwd_1pass_kernel
        assert launch_kwargs == {"num_warps": warps}

        kernel, launch_kwargs = gpu._fwd_launch(False, block_n)
        assert kernel is gpu._layer_norm_fwd_1pass_kernel_autotune
        assert launch_kwargs == {}
