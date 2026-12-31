"""MHC hc_post 的 Triton 融合实现，见 doc/xtuner_glm5p3flash_design.md F4。

TestHCPostFused
    test_forward_matches_reference                前向与 eager 参考一致
    test_forward_no_worse_than_old_bf16_rounding_vs_fp32  相对 fp32 真值不劣于旧 BF16 舍入策略
    test_backward_matches_reference               反向四个梯度与 eager 参考一致
    test_compile_fullgraph                        可在 fullgraph 编译区内使用
TestHCPostPrewarm
    test_resolve_hc_post_fused_prewarms_and_reuses_cache  冷态编译中调用报可操作预热错误且预热后缓存复用
    test_compile_cold_hc_post_fails_fast_with_prewarm_hint  未预热 fullgraph 编译快速失败并提示预热
    test_compile_prewarmed_hc_post_fullgraph_succeeds  预热后 fullgraph 编译可追踪
TestHCPostHFOrPrimitive
    test_oracle_branch_uses_fp32_broadcast_sum_and_bypasses_fused  XTUNER_HF_IMPL=true 下 FP32 广播求和并绕过 hc_post_fused
"""

import importlib
from unittest.mock import Mock

import pytest
import torch


def _hc_post_ref(x, residual, post, comb):
    # Keep coefficients and the contraction in FP32, then cast only the output.
    out = post.float().unsqueeze(-1) * x.float().unsqueeze(-2)
    for hi in range(residual.size(-2)):
        out = out + comb[..., hi, :].float().unsqueeze(-1) * residual[..., hi, :].float().unsqueeze(-2)
    return out.to(residual.dtype)


def _make_inputs(B, S, H, D, device, requires_grad):
    x = torch.randn(B, S, D, device=device, dtype=torch.bfloat16, requires_grad=requires_grad)
    residual = torch.randn(B, S, H, D, device=device, dtype=torch.bfloat16, requires_grad=requires_grad)
    # post / comb arrive from the fp32 Sinkhorn output in the real model.
    post = torch.rand(B, S, H, device=device, dtype=torch.float32, requires_grad=requires_grad)
    comb = torch.softmax(torch.randn(B, S, H, H, device=device, dtype=torch.float32), dim=-1).requires_grad_(
        requires_grad
    )
    return x, residual, post, comb


class TestHCPostFused:
    @pytest.mark.gpu
    @pytest.mark.parametrize("S", [1000, 2048, 4096])
    def test_forward_matches_reference(self, S):
        # 融合 kernel 的前向与 eager 参考在 bf16 容差内一致。
        from xtuner.v1.ops.hc_post import hc_post_fused

        torch.manual_seed(0)
        x, residual, post, comb = _make_inputs(1, S, 4, 4096, "cuda", requires_grad=False)
        ref = _hc_post_ref(x, residual, post, comb)
        out = hc_post_fused(x, residual, post, comb)

        # FMA contraction may differ from the separate eager multiply/add operations.
        diff = (ref.float() - out.float()).abs()
        assert diff.max().item() < 6e-2, f"max abs diff {diff.max().item():.3e}"
        assert diff.mean().item() < 3e-3, f"mean abs diff {diff.mean().item():.3e}"

    @pytest.mark.gpu
    def test_forward_no_worse_than_old_bf16_rounding_vs_fp32(self):
        # Compare mean error against the previous BF16 intermediate-rounding policy.
        from xtuner.v1.ops.hc_post import hc_post_fused

        torch.manual_seed(1)
        x, residual, post, comb = _make_inputs(1, 4096, 4, 4096, "cuda", requires_grad=False)
        gt = (comb.float().transpose(-1, -2).unsqueeze(-1) * residual.float().unsqueeze(-3)).sum(-2)
        gt = post.float().unsqueeze(-1) * x.float().unsqueeze(-2) + gt

        mixed_bf16 = (
            (comb.to(residual.dtype).float().transpose(-1, -2).unsqueeze(-1) * residual.float().unsqueeze(-3))
            .sum(-2)
            .to(residual.dtype)
        )
        old_out = post.to(x.dtype).unsqueeze(-1) * x.unsqueeze(-2) + mixed_bf16
        err_old = (gt - old_out.float()).abs().mean()
        err_fused = (gt - hc_post_fused(x, residual, post, comb).float()).abs().mean()
        assert err_fused <= err_old * 1.05

    @pytest.mark.gpu
    def test_backward_matches_reference(self):
        # 四个梯度（x/residual/post/comb）都要与 eager 参考一致。
        from xtuner.v1.ops.hc_post import hc_post_fused

        torch.manual_seed(2)
        ref_inputs = _make_inputs(1, 1024, 4, 4096, "cuda", requires_grad=True)
        fused_inputs = [t.detach().clone().requires_grad_(True) for t in ref_inputs]

        out_ref = _hc_post_ref(*ref_inputs)
        out_fused = hc_post_fused(*fused_inputs)
        grad_out = torch.randn_like(out_ref)
        out_ref.backward(grad_out)
        out_fused.backward(grad_out)

        names = ["grad_x", "grad_residual", "grad_post", "grad_comb"]
        for name, ref_t, fused_t in zip(names, ref_inputs, fused_inputs):
            assert ref_t.grad.dtype == fused_t.grad.dtype, f"{name} dtype mismatch"
            denom = ref_t.grad.float().abs().max().item() + 1e-9
            rel = (ref_t.grad.float() - fused_t.grad.float()).abs().max().item() / denom
            assert rel < 1e-2, f"{name} rel diff {rel:.3e} too large"

    @pytest.mark.gpu
    def test_compile_fullgraph(self):
        # 自定义算子要能进 fullgraph 编译区，否则调用方会整块回退。
        from xtuner.v1.ops.hc_post import hc_post_fused

        torch.manual_seed(3)
        x, residual, post, comb = _make_inputs(1, 1024, 4, 4096, "cuda", requires_grad=True)
        grad_out = torch.randn(1, 1024, 4, 4096, device="cuda", dtype=torch.bfloat16)

        eager = hc_post_fused(x, residual, post, comb)

        compiled_fn = torch.compile(hc_post_fused, fullgraph=True)
        x2, residual2, post2, comb2 = (t.detach().clone().requires_grad_(True) for t in (x, residual, post, comb))
        compiled = compiled_fn(x2, residual2, post2, comb2)
        # custom_op is opaque to dynamo → forward must be bit-identical to eager.
        assert torch.equal(eager, compiled)
        expected_grads = torch.autograd.grad(eager, (x, residual, post, comb), grad_out)
        actual_grads = torch.autograd.grad(compiled, (x2, residual2, post2, comb2), grad_out)
        for actual, expected in zip(actual_grads, expected_grads):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


class TestHCPostFP32Precision:
    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    def test_coefficients_survive_cancellation(self, device: str, monkeypatch: pytest.MonkeyPatch) -> None:
        from xtuner.v1.module.residual.mhc import hc_post

        if device == "cuda":
            from xtuner.v1.ops.hc_post import is_available

            if not is_available():
                pytest.skip("Fused hc_post requires Triton")
            monkeypatch.setattr(
                "xtuner.v1.module.residual.mhc._hc_post_eager",
                Mock(side_effect=AssertionError("CUDA BF16 hc_post must use the fused kernel")),
            )

        # All coefficients are positive; rounding them to BF16 loses this signal.
        x = torch.ones(1, 1, 3, device=device, dtype=torch.bfloat16, requires_grad=True)
        residual = -torch.ones(1, 1, 2, 3, device=device, dtype=torch.bfloat16, requires_grad=True)
        residual = residual.detach().requires_grad_(True)
        post = torch.tensor([[[1.003, 1.0]]], device=device, requires_grad=True)
        comb = torch.tensor([[[[0.5, 0.5], [0.5, 0.5]]]], device=device, requires_grad=True)
        out = hc_post(x, residual, post, comb)
        expected = torch.tensor([[[[0.003] * 3, [0.0] * 3]]], device=device, dtype=torch.bfloat16)
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        grad_out = torch.tensor([[[[1.0] * 3, [-1.0] * 3]]], device=device, dtype=torch.bfloat16)
        grads = torch.autograd.grad(out, (x, residual, post, comb), grad_out)
        torch.testing.assert_close(grads[0], torch.full_like(x, 0.003), atol=0, rtol=0)
        torch.testing.assert_close(grads[1], torch.zeros_like(residual), atol=0, rtol=0)
        torch.testing.assert_close(grads[2], torch.tensor([[[3.0, -3.0]]], device=device), atol=0, rtol=0)
        torch.testing.assert_close(
            grads[3], torch.tensor([[[[-3.0, 3.0], [-3.0, 3.0]]]], device=device), atol=0, rtol=0
        )

    @pytest.mark.gpu
    @pytest.mark.parametrize("H,D", [(1, 31), (2, 257), (4, 4096), (8, 2053)])
    @pytest.mark.parametrize("noncontiguous", [False, True])
    @pytest.mark.parametrize("impl", ["fused", "eager"])
    def test_forward_and_all_gradients_against_fp64(self, H: int, D: int, noncontiguous: bool, impl: str) -> None:
        from xtuner.v1.module.residual.mhc import _hc_post_eager
        from xtuner.v1.ops.hc_post import hc_post_fused, is_available

        if impl == "fused" and not is_available():
            pytest.skip("Fused hc_post requires Triton")
        fn = hc_post_fused if impl == "fused" else _hc_post_eager

        torch.manual_seed(42)
        inputs = _make_inputs(2, 3, H, D, "cuda", requires_grad=False)
        if noncontiguous:
            inputs = [t.transpose(0, 1).contiguous().transpose(0, 1) for t in inputs]
            assert all(not t.is_contiguous() for t in inputs)
        x, residual, post, comb = (t.double() for t in inputs)
        grad = torch.randn_like(inputs[1])
        g = grad.double()
        truth = post.unsqueeze(-1) * x.unsqueeze(-2) + torch.einsum("...ij,...id->...jd", comb, residual)
        # Independent analytic VJP, not the autograd of the implementation under test.
        expected_grads = (
            (post.unsqueeze(-1) * g).sum(-2),
            torch.einsum("...ij,...jd->...id", comb, g),
            (x.unsqueeze(-2) * g).sum(-1),
            torch.einsum("...id,...jd->...ij", residual, g),
        )
        values = [t.detach().requires_grad_(True) for t in inputs]
        out = fn(*values)
        assert out.dtype == inputs[1].dtype
        torch.testing.assert_close(out, truth.to(out.dtype), atol=2e-5, rtol=8e-3)
        grads = torch.autograd.grad(out, values, grad)
        for actual, expected, value in zip(grads, expected_grads, values):
            assert actual.dtype == value.dtype
            assert torch.isfinite(actual).all()
            tol = 8e-3 if actual.dtype == torch.bfloat16 else 2e-5
            torch.testing.assert_close(actual, expected.to(actual.dtype), atol=2e-5, rtol=tol)

    @pytest.mark.gpu
    @pytest.mark.parametrize("compiled", [False, True])
    def test_hc_pre_post_parameter_gradients(self, compiled: bool) -> None:
        from xtuner.v1.module.residual.mhc import hc_post, hc_pre

        torch.manual_seed(29)
        H, D = 4, 64
        mix_dim = (H + 2) * H
        inputs = (
            torch.randn(1, 17, H, D, device="cuda", dtype=torch.bfloat16),
            0.02 * torch.randn(mix_dim, H * D, device="cuda"),
            torch.tensor([0.7, 0.6, 0.5], device="cuda"),
            0.1 * torch.randn(mix_dim, device="cuda"),
            0.02 * torch.randn(D, D, device="cuda", dtype=torch.bfloat16),
        )

        def forward(
            streams: torch.Tensor,
            fn: torch.Tensor,
            scale: torch.Tensor,
            base: torch.Tensor,
            block_weight: torch.Tensor,
        ) -> torch.Tensor:
            collapsed, post, comb = hc_pre(streams, fn, scale, base, H, 20, 1e-6, 1e-6)
            x = torch.nn.functional.linear(collapsed, block_weight)
            return hc_post(x, streams, post, comb)

        def reference(
            streams: torch.Tensor,
            fn: torch.Tensor,
            scale: torch.Tensor,
            base: torch.Tensor,
            block_weight: torch.Tensor,
        ) -> torch.Tensor:
            collapsed, post, comb = hc_pre(streams, fn, scale, base, H, 20, 1e-6, 1e-6)
            x = torch.nn.functional.linear(collapsed, block_weight)
            # Independent contraction; checks coefficient orientation and chain rule.
            out = post.unsqueeze(-1) * x.float().unsqueeze(-2)
            return (out + torch.einsum("...ij,...id->...jd", comb, streams.float())).to(streams.dtype)

        values = [t.detach().requires_grad_(True) for t in inputs]
        refs = [t.detach().clone().requires_grad_(True) for t in inputs]
        fn = torch.compile(forward, fullgraph=True) if compiled else forward
        actual = fn(*values)
        reference_fn = torch.compile(reference, fullgraph=True) if compiled else reference
        expected = reference_fn(*refs)
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=8e-3)
        grad = torch.randn_like(actual)
        actual_grads = torch.autograd.grad(actual, values, grad)
        expected_grads = torch.autograd.grad(expected, refs, grad)
        for actual, expected in zip(actual_grads, expected_grads):
            assert torch.isfinite(actual).all()
            if actual.dtype == torch.bfloat16:
                # Compiled pre/post chains can fuse BF16 gradient additions differently.
                # Use normwise bounds near cancellation; the isolated VJP test above
                # checks all four post gradients against independent FP64 formulas.
                error = (actual.float() - expected.float()).abs()
                assert error.norm() <= 5e-3 * expected.float().norm()
                assert error.max() <= 1e-2 * expected.float().abs().max()
            else:
                torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-2)


class TestHCPostHFOrPrimitive:
    """验证 XTUNER_HF_IMPL=true 下 hc_post 走 FP32 广播求和并绕过融合核。"""

    @pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
    def test_oracle_branch_uses_fp32_broadcast_sum_and_bypasses_fused(
        self, device: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # 验证 oracle 分支在 CPU/CUDA 上精确等于 FP32 广播求和，且 CUDA BF16 也不调用 hc_post_fused
        import xtuner.v1.ops.hc_post as hc_post_ops
        from xtuner.v1.module.residual.mhc import hc_post

        monkeypatch.setenv("XTUNER_HF_IMPL", "true")

        def _forbidden_fused(*args, **kwargs):
            raise AssertionError("hc_post_fused must be bypassed under XTUNER_HF_IMPL=true")

        monkeypatch.setattr(hc_post_ops, "hc_post_fused", _forbidden_fused)

        torch.manual_seed(4)
        x = torch.randn(2, 3, 8, device=device, dtype=torch.bfloat16, requires_grad=True)
        residual = torch.randn(2, 3, 4, 8, device=device, dtype=torch.bfloat16, requires_grad=True)
        post = torch.rand(2, 3, 4, device=device, dtype=torch.float32, requires_grad=True)
        comb = torch.softmax(torch.randn(2, 3, 4, 4, device=device, dtype=torch.float32), dim=-1).requires_grad_(True)
        out = hc_post(x, residual, post, comb)
        mixed = (comb.float().unsqueeze(-1) * residual.float().unsqueeze(-2)).sum(dim=-3)
        expected = (post.float().unsqueeze(-1) * x.float().unsqueeze(-2) + mixed).to(residual.dtype)
        assert torch.equal(out, expected)

        grad_out = torch.randn_like(out)
        grads = torch.autograd.grad(out, (x, residual, post, comb), grad_out)
        ref_inputs = [t.detach().clone().requires_grad_(True) for t in (x, residual, post, comb)]
        ref_out = (
            ref_inputs[2].float().unsqueeze(-1) * ref_inputs[0].float().unsqueeze(-2)
            + (ref_inputs[3].float().unsqueeze(-1) * ref_inputs[1].float().unsqueeze(-2)).sum(dim=-3)
        ).to(residual.dtype)
        ref_grads = torch.autograd.grad(ref_out, ref_inputs, grad_out)
        for actual, ref_grad in zip(grads, ref_grads, strict=True):
            torch.testing.assert_close(actual, ref_grad, atol=0, rtol=0)


class TestHCPostPrewarm:
    """验证 hc_post_fused 预热缓存与冷态 fullgraph 编译保护契约。"""

    def test_resolve_hc_post_fused_prewarms_and_reuses_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证冷态编译中调用报可操作预热错误，编译外预热后缓存复用且再次在编译态调用不再报错
        hc_post_module = importlib.import_module("xtuner.v1.ops.hc_post")
        monkeypatch.setattr(hc_post_module, "_hc_post_fused_impl", None)
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        with pytest.raises(RuntimeError, match="resolve_hc_post_fused"):
            hc_post_module.resolve_hc_post_fused()
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: False)
        impl = hc_post_module.resolve_hc_post_fused()
        assert callable(impl)
        assert hc_post_module._hc_post_fused_impl is impl
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        assert hc_post_module.resolve_hc_post_fused() is impl

    def test_compile_cold_hc_post_fails_fast_with_prewarm_hint(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证未预热时 torch.compile(fullgraph=True) 追踪 hc_post_fused 快速失败并提示预热
        hc_post_module = importlib.import_module("xtuner.v1.ops.hc_post")
        monkeypatch.setattr(hc_post_module, "_hc_post_fused_impl", None)
        x = torch.randn(1, 1, 4)
        residual = torch.randn(1, 1, 2, 4)
        post = torch.randn(1, 1, 2)
        comb = torch.randn(1, 1, 2, 2)

        def cold_call(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
            return hc_post_module.hc_post_fused(x, residual, post, comb)

        with pytest.raises(Exception, match="resolve_hc_post_fused"):
            torch.compile(cold_call, fullgraph=True)(x, residual, post, comb)

    def test_compile_prewarmed_hc_post_fullgraph_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # 验证预热缓存后 hc_post_fused 在 fullgraph=True 编译区内可正常追踪执行
        hc_post_module = importlib.import_module("xtuner.v1.ops.hc_post")

        def fake_impl(x, residual, post, comb):
            return residual + post.unsqueeze(-1) * x.unsqueeze(-2)

        monkeypatch.setattr(hc_post_module, "_hc_post_fused_impl", fake_impl)
        x = torch.randn(1, 1, 4)
        residual = torch.randn(1, 1, 2, 4)
        post = torch.randn(1, 1, 2)
        comb = torch.randn(1, 1, 2, 2)

        def warm_call(x: torch.Tensor, residual: torch.Tensor, post: torch.Tensor, comb: torch.Tensor) -> torch.Tensor:
            return hc_post_module.hc_post_fused(x, residual, post, comb)

        compiled = torch.compile(warm_call, fullgraph=True)
        torch.testing.assert_close(compiled(x, residual, post, comb), fake_impl(x, residual, post, comb))
