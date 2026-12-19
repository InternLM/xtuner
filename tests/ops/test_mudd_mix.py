"""MUDD weighted mixing, fused normalization and shared RMS statistics regressions."""

import pytest
import torch

from xtuner.v1.module.rms_norm.concept_ncp_dense_9b import effective_weight
from xtuner.v1.ops.mudd.normalized_mix import normalized_weighted_mix
from xtuner.v1.ops.mudd.rms_stats import rms_norm_with_statistics, rms_statistics, rms_with_statistics
from xtuner.v1.ops.mudd.weighted_mix import weighted_mix
from xtuner.v1.ops.rms_norm.native_backward import rms_norm_native_backward


class TestMUDDStatistics:
    def test_exported_statistics_are_detached_but_output_has_full_derivative(self) -> None:
        x = torch.randn(2, 5, 7, dtype=torch.float64, requires_grad=True)
        gamma = torch.randn(7, dtype=torch.float64, requires_grad=True)
        _, inv = rms_norm_with_statistics(x, gamma, 1e-6)
        assert not inv.requires_grad
        assert torch.autograd.gradcheck(lambda a, b: rms_norm_with_statistics(a, b, 1e-6)[0], (x, gamma))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestMUDDMix:
    def setup_method(self) -> None:
        # Parameterized tests must not exhaust a shared fullgraph frame's cache.
        torch._dynamo.reset()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("compiled", [False, True])
    @pytest.mark.parametrize("cached", [False, True])
    @pytest.mark.parametrize("rows,width,count,roles", [(19, 127, 3, 4), (257, 4096, 5, 4), (131, 128, 2, 1)])
    def test_normalized_mix_gradients(
        self,
        dtype: torch.dtype,
        compiled: bool,
        cached: bool,
        rows: int,
        width: int,
        count: int,
        roles: int,
    ) -> None:
        torch.manual_seed(620)
        sources = tuple(
            torch.randn(1, rows, width, device="cuda", dtype=dtype, requires_grad=True) for _ in range(count)
        )
        # A transposed leaf exercises non-contiguous router weights in both backward paths.
        weights = torch.randn(1, rows, count, roles, device="cuda", dtype=dtype).transpose(-1, -2).requires_grad_()
        scale = torch.randn(width, device="cuda", dtype=dtype).requires_grad_()
        copies = tuple(x.detach().clone().requires_grad_() for x in sources)
        wc, sc = (x.detach().clone().requires_grad_() for x in (weights, scale))
        normalized = tuple(rms_norm_native_backward(x, scale, 1e-6) for x in sources)
        ref = tuple(sum(x * weights[..., r, i : i + 1] for i, x in enumerate(normalized)) for r in range(roles))
        stats = tuple(rms_statistics(x, 1e-6) for x in copies[:2]) if cached else ()
        fn = torch.compile(normalized_weighted_mix, fullgraph=True) if compiled else normalized_weighted_mix
        got = fn(copies, wc, sc, 1e-6, stats)
        upstream = tuple(torch.randn_like(y) for y in ref)
        torch.autograd.backward(ref, upstream)
        torch.autograd.backward(got, upstream)
        for a, b in zip(got, ref):
            torch.testing.assert_close(
                a, b, rtol=3e-5 if dtype == torch.float32 else 0.02, atol=3e-5 if dtype == torch.float32 else 0.03
            )
        for a, b in zip((*copies, wc, sc), (*sources, weights, scale)):
            _assert_relative_error(a.grad, b.grad, 3e-5 if dtype == torch.float32 else 0.02)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("compiled", [False, True])
    def test_router_statistics_reused_by_mix(self, dtype: torch.dtype, compiled: bool) -> None:
        torch.manual_seed(621)
        inputs = [
            torch.randn(1, 131, 127, device="cuda", dtype=dtype, requires_grad=True),
            torch.randn(127, device="cuda", dtype=dtype, requires_grad=True),
            torch.randn(127, device="cuda", dtype=dtype, requires_grad=True),
            torch.randn(1, 131, 4, 1, device="cuda", dtype=dtype, requires_grad=True),
        ]
        copies = [x.detach().clone().requires_grad_() for x in inputs]

        def run(
            x: torch.Tensor, router_gamma: torch.Tensor, source_gamma: torch.Tensor, weights: torch.Tensor
        ) -> tuple[torch.Tensor, ...]:
            router, inv = rms_norm_with_statistics(x, router_gamma, 1e-6)
            mixed = normalized_weighted_mix((x,), weights, source_gamma, 1e-6, (inv,))
            return router, *mixed, inv

        fn = torch.compile(run, fullgraph=True) if compiled else run
        *got, inv = fn(*copies)
        assert not inv.requires_grad
        x, rg, sg, w = inputs
        source = rms_norm_native_backward(x, sg, 1e-6)
        ref = (rms_norm_native_backward(x, rg, 1e-6), *(source * w[..., r, :] for r in range(4)))
        upstream = tuple(torch.randn_like(y) for y in ref)
        torch.autograd.backward(ref, upstream)
        torch.autograd.backward(got, upstream)
        for a, b in zip(got, ref, strict=True):
            _assert_relative_error(a, b, 3e-5 if dtype == torch.float32 else 0.02)
        for a, b in zip(copies, inputs, strict=True):
            _assert_relative_error(a.grad, b.grad, 3e-5 if dtype == torch.float32 else 0.02)

    def test_normalized_mix_saves_raw_source_storage(self) -> None:
        sources = tuple(torch.randn(1, 19, 128, device="cuda", requires_grad=True) for _ in range(3))
        weights = torch.randn(1, 19, 4, 3, device="cuda", requires_grad=True)
        scale = torch.ones(128, device="cuda", requires_grad=True)
        saved = []

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            saved.append(tensor)
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            normalized_weighted_mix(sources, weights, scale, 1e-6)
        full_sources = [x for x in saved if x.shape == sources[0].shape]
        assert len(full_sources) == len(sources)
        assert {x.data_ptr() for x in full_sources} == {x.data_ptr() for x in sources}
        assert sum(x.numel() for x in saved) == sum(x.numel() for x in sources) + weights.numel() + 128 + 3 * 19

    def test_noncontiguous_mix_weights_backward(self) -> None:
        sources = tuple(torch.randn(1, 19, 127, device="cuda", requires_grad=True) for _ in range(3))
        weights = torch.randn(1, 19, 3, 4, device="cuda").transpose(-1, -2).requires_grad_()
        ref = tuple(sum(x * weights[..., r, i : i + 1] for i, x in enumerate(sources)) for r in range(4))
        got = weighted_mix(sources, weights)
        upstream = tuple(torch.randn_like(y) for y in ref)
        inputs = (*sources, weights)
        a = torch.autograd.grad(ref, inputs, upstream)
        b = torch.autograd.grad(got, inputs, upstream)
        for actual, expected in zip(a, b):
            torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-5)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("compiled", [False, True])
    @pytest.mark.parametrize("count,roles,width", [(2, 1, 127), (3, 4, 128), (5, 4, 4096)])
    def test_mix_forward_backward(
        self,
        dtype: torch.dtype,
        compiled: bool,
        count: int,
        roles: int,
        width: int,
    ) -> None:
        torch.manual_seed(614)
        sources = tuple(
            torch.randn(1, 19, width, device="cuda", dtype=dtype, requires_grad=True) for _ in range(count)
        )
        weights = torch.randn(1, 19, roles, count, device="cuda", dtype=dtype).softmax(-1).requires_grad_()
        copies = tuple(x.detach().clone().requires_grad_() for x in sources)
        wc = weights.detach().clone().requires_grad_()
        ref = tuple(sum(x * weights[..., r, i : i + 1] for i, x in enumerate(sources)) for r in range(roles))
        run = torch.compile(weighted_mix, fullgraph=True) if compiled else weighted_mix
        got = run(copies, wc)
        upstream = tuple(torch.randn_like(x) for x in ref)
        torch.autograd.backward(ref, upstream)
        torch.autograd.backward(got, upstream)
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        tol = dict(rtol=3e-5, atol=3e-5) if dtype == torch.float32 else dict(rtol=0.02, atol=0.02)
        for a, b in zip((*copies, wc), (*sources, weights)):
            torch.testing.assert_close(a.grad, b.grad, **tol)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("compiled", [False, True])
    def test_shared_stats_multiple_gammas_and_backward(self, dtype: torch.dtype, compiled: bool) -> None:
        torch.manual_seed(615)
        x = torch.randn(1, 37, 4096, device="cuda", dtype=dtype, requires_grad=True)
        xc = x.detach().clone().requires_grad_()
        # Include values for which BF16 (gamma + 1) rounding is observable.
        weights = [torch.randn(4096, device="cuda", dtype=dtype).mul_(0.1).requires_grad_() for _ in range(3)]
        copies = [w.detach().clone().requires_grad_() for w in weights]

        def run(value: torch.Tensor, scales: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
            stats = rms_statistics(value, 1e-6)
            return tuple(rms_with_statistics(value, effective_weight(w), stats) for w in scales)

        ref = tuple(rms_norm_native_backward(x, effective_weight(w), 1e-6) for w in weights)
        fn = torch.compile(run, fullgraph=True) if compiled else run
        got = fn(xc, copies)
        upstream = tuple(torch.randn_like(y) for y in ref)
        torch.autograd.backward(ref, upstream)
        torch.autograd.backward(got, upstream)
        tol = dict(rtol=3e-5, atol=3e-5) if dtype == torch.float32 else dict(rtol=0.02, atol=0.02)
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b, **tol)
        for a, b in zip((xc, *copies), (x, *weights)):
            torch.testing.assert_close(a.grad, b.grad, **tol)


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
