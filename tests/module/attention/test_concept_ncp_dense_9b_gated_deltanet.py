"""NCP Dense 9B GDN merged projection preserves outputs, gradients and parameter layout."""

import copy
import os
from unittest.mock import patch

import pytest
import torch


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestNCPDense9BGDNMergedProjection:
    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    def test_checkpoint_layout_and_all_input_parameter_gradients(self, dtype: torch.dtype) -> None:
        from xtuner.v1.model.dense.conceptlm_ncp_dense_9b import _context_from_lengths
        from xtuner.v1.module.attention.concept_ncp_dense_9b import NCPDense9BGatedDeltaNet

        torch.manual_seed(618)
        model = NCPDense9BGatedDeltaNet(128, 4, 2, 32, 32, 4, "silu", 1e-6).cuda().to(dtype)
        other = copy.deepcopy(model)
        inputs = [torch.randn(1, 256, 128, device="cuda", dtype=dtype, requires_grad=True) for _ in range(3)]
        copies = [x.detach().clone().requires_grad_() for x in inputs]
        ctx = _context_from_lengths(None, inputs[0], [128, 128], torch.device("cuda"))
        with patch.dict(os.environ, {"NCP_DENSE_9B_GDN_MERGED_Q_PROJ": "0"}):
            ref = model(inputs[0], None, ctx, tuple(inputs))["projected_output"]
            upstream = torch.randn_like(ref)
            ref.backward(upstream)
        with patch.dict(os.environ, {"NCP_DENSE_9B_GDN_MERGED_Q_PROJ": "1"}):
            got = other(copies[0], None, ctx, tuple(copies))["projected_output"]
            got.backward(upstream)
        assert list(model.state_dict()) == list(other.state_dict())
        tol = dict(rtol=5e-4, atol=5e-4) if dtype == torch.float32 else dict(rtol=0.05, atol=0.05)
        torch.testing.assert_close(got, ref, **tol)
        for a, b in zip(copies + list(other.parameters()), inputs + list(model.parameters())):
            # Different GEMM widths perturb a recurrent chain. The independent
            # FP32 diagnostic measured 0.054% L2 error in A_log (repeat: zero).
            _assert_relative_error(a.grad, b.grad, 0.001 if dtype == torch.float32 else 0.02)


def _assert_relative_error(
    actual: torch.Tensor | None,
    reference: torch.Tensor | None,
    limit: float,
) -> None:
    if actual is None or reference is None:
        assert actual is None and reference is None
        return
    assert torch.isfinite(actual).all() and torch.isfinite(reference).all()
    error = (actual.float() - reference.float()).norm()
    scale = reference.float().norm()
    assert error <= limit * scale + 1e-6, (error.item(), scale.item(), limit)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_hf_packed_conv_matches_independent_documents_in_model() -> None:
    pytest.importorskip("fla")
    from xtuner.v1.model.dense.conceptlm_ncp_dense_9b import _context_from_lengths
    from xtuner.v1.module.attention.concept_ncp_dense_9b import NCPDense9BGatedDeltaNet

    torch.manual_seed(619)
    with patch.dict(os.environ, {"XTUNER_HF_IMPL": "true", "NCP_DENSE_9B_GDN_MERGED_Q_PROJ": "0"}):
        model = NCPDense9BGatedDeltaNet(128, 4, 2, 32, 32, 4, "silu", 1e-6).cuda().to(torch.bfloat16)
        reference_model = copy.deepcopy(model)
        x = torch.randn(1, 32, 128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        reference_x = x.detach().clone().requires_grad_()
        packed_ctx = _context_from_lengths(None, x, [16, 16], torch.device("cuda"))
        packed = model(x, None, packed_ctx)["projected_output"]
        reference_parts = []
        for start, end in ((0, 16), (16, 32)):
            reference_ctx = _context_from_lengths(None, reference_x, [end - start], torch.device("cuda"))
            part = reference_model(reference_x[:, start:end], None, reference_ctx)["projected_output"]
            reference_parts.append(part)
        reference = torch.cat(reference_parts, dim=1)
        torch.testing.assert_close(packed, reference, rtol=0, atol=0)

        upstream = torch.randn_like(packed)
        gradients = torch.autograd.grad(packed, (x, model.conv1d.weight), upstream)
        reference_gradients = torch.autograd.grad(reference, (reference_x, reference_model.conv1d.weight), upstream)
        torch.testing.assert_close(gradients[0], reference_gradients[0], rtol=0, atol=0)
        _assert_relative_error(gradients[1], reference_gradients[1], 0.01)
