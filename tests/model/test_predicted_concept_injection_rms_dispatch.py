"""Regression for the ``PredictedConceptInjection`` concept-read RMSNorm
dispatch.

``PredictedConceptInjection`` (the per-decoder-layer concept read of the
ConceptLM NCP Dense 9B tower) was at one point dispatched through ``MuddRMSNorm``
on every device, so ``NCP_DENSE_9B_MUDD_RMS=0`` silently swapped the site's
backward implementation on non-NPU devices; the base code pins this read to
``rms_norm_native_backward``. The fix re-routes only NPU through ``MuddRMSNorm``
and keeps the base chain everywhere else.

Contract pinned here:

- Non-NPU (CPU tensors here, CUDA in CI): the site output and every gradient
  (input, norm weight, final diag) are bitwise-equal to the base chain
  ``rms_norm_native_backward(concept, weight + 1, eps) * final_diag`` for both
  ``NCP_DENSE_9B_MUDD_RMS`` values -- the env must not change this site off NPU.
  The two faces' backward input gradients differ elementwise even on CPU, so
  the parametrized pair is a genuine numeric regression, not just a routing
  check; a companion routing test additionally asserts the non-NPU site never
  consults the MUDD dispatch at all.
- NPU: the site follows the ``MuddRMSNorm`` dispatch. ``MUDD_RMS=1`` engages
  the NPU fused zero-centered arm, bitwise-equal to the ``F.rms_norm``
  composite in the output and input gradient at admitted widths (the fused
  dgamma is order-grade by kernel contract, so the weight gradient is guarded
  by tolerance); ``MUDD_RMS=0`` takes the eager ``eager_zero_rms_norm`` chain
  and matches it bitwise everywhere.

``NCP_DENSE_9B_MUDD_RMS`` is a live runtime read inside ``mudd_rms_norm``, so each
case pins it with MonkeyPatch. ``NCP_DENSE_9B_NATIVE_RMS_BACKWARD`` is left
untouched: its fused backward is CUDA-gated, so CPU and NPU always take the
``F.rms_norm`` composite. Tensors are bf16 as in production; the NPU width 4096
is both the 9B ``hidden_size`` and an admitted fused-arm width (the fused arm
only admits {512, 1024, 1536, 2048, 4096}), while the CPU width 128 keeps the
pair cheap.
"""

import pytest
import torch
from torch import nn

from xtuner.v1.model.dense.conceptlm_ncp_dense_9b import PredictedConceptInjection
from xtuner.v1.module.rms_norm.concept_ncp_dense_9b import eager_zero_rms_norm
from xtuner.v1.ops.rms_norm.native_backward import rms_norm_native_backward


try:
    import torch_npu  # noqa: F401

    _NPU_AVAILABLE = torch.npu.is_available()
except ImportError:
    _NPU_AVAILABLE = False

_SEED = 1234
_EPS = 1e-6
_CPU_SHAPE = (2, 5, 128)
_NPU_SHAPE = (1, 101, 4096)
_QUANTITIES = ("output", "input grad", "norm weight grad", "final diag grad")


def _assert_bitwise(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    """Assert exact equality, reporting a diff census on failure."""
    if torch.equal(actual, expected):
        return
    diff = (actual.float() - expected.float()).abs()
    differing = int((diff > 0).sum()) + int((torch.isnan(actual) != torch.isnan(expected)).sum())
    max_abs = float(diff.max())
    raise AssertionError(f"{label}: {differing}/{actual.numel()} elements differ, max|diff|={max_abs:.6e}")


def _case_tensors(shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic bf16 norm weight, final diag, input, and upstream
    gradient."""
    gen = torch.Generator().manual_seed(_SEED)
    weight = (torch.randn(shape[-1], generator=gen) * 0.1).to(torch.bfloat16)
    diag = (torch.randn(shape[-1], generator=gen) * 0.1).to(torch.bfloat16)
    x0 = torch.randn(*shape, generator=gen).to(torch.bfloat16)
    grad = torch.randn(*shape, generator=gen).to(torch.bfloat16)
    return weight, diag, x0, grad


def _run_site(
    monkeypatch: pytest.MonkeyPatch, mudd_rms: str, shape: tuple[int, ...], device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the site forward/backward under one MUDD_RMS value; return grads.

    The norm weight and final diag are re-created as bf16 parameters so the site matches the FSDP bf16 param contract
    at this read.
    """
    monkeypatch.setenv("NCP_DENSE_9B_MUDD_RMS", mudd_rms)
    weight, diag, x0, grad = _case_tensors(shape)
    site = PredictedConceptInjection(shape[-1], _EPS)
    site.norm.weight = nn.Parameter(weight.clone())
    site.final_diag = nn.Parameter(diag.clone())
    site = site.to(device)
    x = x0.to(device).clone().requires_grad_(True)
    y = site(x)
    y.backward(grad.to(device).clone())
    return y.detach(), x.grad, site.norm.weight.grad, site.final_diag.grad


def _run_base_reference(
    shape: tuple[int, ...], device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The base chain: ``rms_norm_native_backward(concept, weight + 1) * diag``.

    On non-CUDA devices ``rms_norm_native_backward`` is the ``F.rms_norm``
    composite, which is also the face the NPU fused arm must match bitwise.
    """
    weight, diag, x0, grad = _case_tensors(shape)
    x = x0.to(device).clone().requires_grad_(True)
    w = weight.to(device).clone().requires_grad_(True)
    d = diag.to(device).clone().requires_grad_(True)
    y = rms_norm_native_backward(x, w + 1.0, _EPS) * d
    y.backward(grad.to(device).clone())
    return y.detach(), x.grad, w.grad, d.grad


def _run_eager_reference(
    shape: tuple[int, ...], device: str
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The eager zero-centered chain the MUDD_RMS=0 arm must reproduce."""
    weight, diag, x0, grad = _case_tensors(shape)
    x = x0.to(device).clone().requires_grad_(True)
    w = weight.to(device).clone().requires_grad_(True)
    d = diag.to(device).clone().requires_grad_(True)
    y = eager_zero_rms_norm(x, w, _EPS) * d
    y.backward(grad.to(device).clone())
    return y.detach(), x.grad, w.grad, d.grad


def _compare(actuals: tuple, expecteds: tuple, prefix: str) -> None:
    """Assert every (output, gradient) pair is bitwise equal."""
    for label, actual, expected in zip(_QUANTITIES, actuals, expecteds, strict=True):
        _assert_bitwise(actual, expected, f"{prefix} {label}")


class TestPredictedConceptInjectionNonNpuBaseChain:
    """Non-NPU devices keep the base numeric face at the concept read.

    The site must ignore ``NCP_DENSE_9B_MUDD_RMS`` off NPU: the pre-fix dispatch
    swapped this read to the eager face (and its backward) under MUDD_RMS=0,
    which changes the backward input gradient elementwise.
    """

    @pytest.mark.parametrize("mudd_rms", ["0", "1"])
    def test_non_npu_concept_read_matches_base_chain(self, monkeypatch: pytest.MonkeyPatch, mudd_rms: str) -> None:
        """Output and all three gradients are bitwise-equal to the base
        chain."""
        site = _run_site(monkeypatch, mudd_rms, _CPU_SHAPE, "cpu")
        reference = _run_base_reference(_CPU_SHAPE, "cpu")
        _compare(site, reference, f"[cpu MUDD_RMS={mudd_rms}]")

    def test_non_npu_concept_read_bypasses_mudd_dispatch(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The non-NPU site must never route through ``mudd_rms_norm``.

        This routing assertion fails immediately if the site is re-routed
        through ``MuddRMSNorm``, independent of the numeric faces.
        """

        def _forbid(*args: object, **kwargs: object) -> torch.Tensor:
            raise AssertionError("mudd_rms_norm must not be consulted off NPU")

        monkeypatch.setattr("xtuner.v1.module.rms_norm.concept_ncp_dense_9b.mudd_rms_norm", _forbid)
        _run_site(monkeypatch, "0", _CPU_SHAPE, "cpu")


@pytest.mark.gpu
@pytest.mark.skipif(not _NPU_AVAILABLE, reason="NPU is not available on this host")
class TestPredictedConceptInjectionNpuMuddDispatch:
    """NPU keeps the ``MuddRMSNorm`` dispatch at the concept read.

    ``MUDD_RMS=1`` must engage the fused zero-centered arm through
    ``MuddRMSNorm`` and stay bitwise-equal to the composite reference in the
    output, input, and final-diag gradients (the fused dgamma is order-grade by
    kernel contract, so the weight gradient uses a tolerance guard).
    ``MUDD_RMS=0`` must take the eager chain and match it bitwise everywhere.
    """

    def test_npu_concept_read_mudd_rms_on_matches_composite(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Fused-arm output and input/final-diag gradients are bitwise vs the
        composite."""
        site = _run_site(monkeypatch, "1", _NPU_SHAPE, "npu")
        reference = _run_base_reference(_NPU_SHAPE, "npu")
        output, input_grad, weight_grad, diag_grad = site
        _assert_bitwise(output, reference[0], "[npu MUDD_RMS=1] output")
        _assert_bitwise(input_grad, reference[1], "[npu MUDD_RMS=1] input grad")
        _assert_bitwise(diag_grad, reference[3], "[npu MUDD_RMS=1] final diag grad")
        # The fused dgamma reduces per-program fp32 partials; the kernel
        # contract guarantees order-grade (not bitwise) equality with the
        # composite reduction, so this is a tolerance guard, not a bit test.
        torch.testing.assert_close(weight_grad, reference[2], rtol=1e-1, atol=1e-1)

    def test_npu_concept_read_mudd_rms_off_matches_eager_chain(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Eager-arm output and all three gradients are bitwise vs the eager
        chain."""
        site = _run_site(monkeypatch, "0", _NPU_SHAPE, "npu")
        reference = _run_eager_reference(_NPU_SHAPE, "npu")
        _compare(site, reference, "[npu MUDD_RMS=0]")
