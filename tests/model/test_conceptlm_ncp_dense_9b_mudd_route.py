"""ConceptLM NCP Dense 9B Self/Cross-MUDD switches and compiled route regressions."""

import copy
import os
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.model.dense import conceptlm_ncp_dense_9b as model_module
from xtuner.v1.model.dense.conceptlm_ncp_dense_9b import CrossMUDDRoute, SelfMUDDRoute, _mudd_optimization_flags
from xtuner.v1.ops.mudd.rms_stats import rms_statistics


class TestMUDDOptimizationFlags:
    @pytest.mark.parametrize("fused,statistics", [("0", "0"), ("1", "0"), ("1", "1"), ("0", "1"), (None, "1")])
    def test_switch_matrix_and_no_environment_mutation(
        self, monkeypatch: pytest.MonkeyPatch, fused: str | None, statistics: str
    ) -> None:
        monkeypatch.setenv("NCP_DENSE_9B_SELF_RMS_STATS", statistics)
        if fused is None:
            monkeypatch.delenv("NCP_DENSE_9B_FUSED_MUDD_MIX", raising=False)
        else:
            monkeypatch.setenv("NCP_DENSE_9B_FUSED_MUDD_MIX", fused)
        before = dict(os.environ)
        invalid = statistics == "1" and fused != "1"
        if invalid:
            with pytest.raises(ValueError, match="SELF_RMS_STATS=1 requires NCP_DENSE_9B_FUSED_MUDD_MIX=1"):
                _mudd_optimization_flags()
        else:
            assert _mudd_optimization_flags() == (fused == "1", statistics == "1")
        assert dict(os.environ) == before


class TestConceptLMNCPDense9BMUDDRoute:
    def test_stats_only_rejected_by_direct_route(self) -> None:
        with patch.dict(os.environ, {"NCP_DENSE_9B_SELF_RMS_STATS": "1", "NCP_DENSE_9B_FUSED_MUDD_MIX": "0"}):
            route = SelfMUDDRoute(24, 1, 4, 2, 1e-6)
            x = torch.randn(1, 13, 24)
            message = "NCP_DENSE_9B_SELF_RMS_STATS=1 requires NCP_DENSE_9B_FUSED_MUDD_MIX=1"
            with pytest.raises(ValueError, match=message):
                route(x, (x,))

    def test_cached_argument_does_not_implicitly_enable_optimizations(self) -> None:
        with patch.dict(os.environ, {"NCP_DENSE_9B_SELF_RMS_STATS": "0", "NCP_DENSE_9B_FUSED_MUDD_MIX": "0"}):
            route = SelfMUDDRoute(24, 1, 4, 2, 1e-6)
            x, history = torch.randn(1, 13, 24), torch.randn(1, 13, 24)
            stats = rms_statistics(history, 1e-6)
            with (
                patch.object(model_module, "normalized_weighted_mix", side_effect=AssertionError("implicit fusion")),
                patch.object(model_module, "rms_norm_with_statistics", side_effect=AssertionError("implicit cache")),
            ):
                ref = route(x, (history,))
                got = route(x, (history,), (stats,))
                for a, b in zip(got, ref, strict=True):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestConceptLMNCPDense9BMUDDRouteCUDA:
    def setup_method(self) -> None:
        # Parameterized tests must not exhaust a shared fullgraph frame's cache.
        torch._dynamo.reset()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("kind", ["self", "cross"])
    @pytest.mark.parametrize("flag", ["NCP_DENSE_9B_FUSED_MUDD_MIX", "NCP_DENSE_9B_SELF_RMS_STATS"])
    def test_actual_route_compiled(self, dtype: torch.dtype, kind: str, flag: str) -> None:
        if kind == "cross" and flag.endswith("STATS"):
            pytest.skip("Self statistics do not alter cross routes")
        torch.manual_seed(616)
        route = SelfMUDDRoute(128, 5, 8, 4, 1e-6) if kind == "self" else CrossMUDDRoute(128, 3, 1e-6)
        route = route.cuda().to(dtype)
        with torch.no_grad():
            for p in route.parameters():
                p.add_(torch.randn_like(p) * 0.1)
        other = copy.deepcopy(route)
        inputs = [torch.randn(1, 17, 128, device="cuda", dtype=dtype, requires_grad=True) for _ in range(8)]
        copies = [x.detach().clone().requires_grad_() for x in inputs]

        def run(
            module: torch.nn.Module,
            values: list[torch.Tensor],
            cached: bool,
        ) -> tuple[torch.Tensor, ...]:
            if kind == "self":
                bank = tuple(values[1:3])
                stats = tuple(rms_statistics(x, module.eps) for x in bank) if cached else None
                return module(values[0], bank, stats)
            return module(values[0], tuple(values[1:4]), tuple(values[4:8]))

        compiled = torch.compile(run, fullgraph=True)
        off = {"NCP_DENSE_9B_FUSED_MUDD_MIX": "1" if flag.endswith("STATS") else "0", "NCP_DENSE_9B_SELF_RMS_STATS": "0"}
        on = {**off, "NCP_DENSE_9B_FUSED_MUDD_MIX": "1", flag: "1"}
        with patch.dict(os.environ, off):
            ref = compiled(route, inputs, False)
            upstream = tuple(torch.randn_like(y) for y in ref)
            torch.autograd.backward(ref, upstream)
        with patch.dict(os.environ, on):
            got = compiled(other, copies, flag.endswith("STATS"))
            torch.autograd.backward(got, upstream)
        tol = dict(rtol=1e-4, atol=1e-4) if dtype == torch.float32 else dict(rtol=0.05, atol=0.03)
        for a, b in zip(got, ref):
            torch.testing.assert_close(a, b, **tol)
        candidates = copies + list(other.parameters())
        references = inputs + list(route.parameters())
        if dtype == torch.float32:
            for a, b in zip(candidates, references):
                torch.testing.assert_close(a.grad, b.grad, **tol)
        else:
            # Inductor fuses intermediate BF16 arithmetic; the explicit mix
            # rounds as eager does. Compare both paths to an FP32 route too.
            oracle = copy.deepcopy(route).float()
            oracle.zero_grad(set_to_none=True)
            oracle_inputs = [x.detach().float().requires_grad_() for x in inputs]
            with patch.dict(os.environ, {"NCP_DENSE_9B_FUSED_MUDD_MIX": "0", "NCP_DENSE_9B_SELF_RMS_STATS": "0"}):
                oracle_outputs = run(oracle, oracle_inputs, False)
                torch.autograd.backward(oracle_outputs, [g.float() for g in upstream])
            for a, b, c in zip(candidates, references, oracle_inputs + list(oracle.parameters())):
                _assert_relative_error(a.grad, b.grad, 0.02)
                _assert_relative_error(a.grad, c.grad, 0.02)
                _assert_relative_error(b.grad, c.grad, 0.02)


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
