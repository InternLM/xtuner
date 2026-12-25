# Copyright (c) OpenMMLab. All rights reserved.
"""GatedDeltaNet keeps the recurrent state value-first, the layout of LMDeploy's inference kernel.

TestGatedDeltaRuleDispatch
    test_xtuner_kernel_forwards_value_first_layout: the default entry hands `transpose_state_layout` to the kernel.
    test_hf_impl_keeps_hf_key_first_call: under `XTUNER_HF_IMPL` the fla call carries no layout flag.
    test_module_passes_value_first_layout: `GatedDeltaNet.forward` asks for the value-first layout.

TestGatedDeltaRuleLayout
    test_value_first_layout_matches_key_first_within_tolerance: on CUDA both layouts agree to rounding.
"""

import pytest
import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.module.attention.gated_deltanet import GatedDeltaNet
from xtuner.v1.ops.gated_deltanet import get_chunk_gated_delta_rule_fn
from xtuner.v1.ops.gated_deltanet.chunk_gated_delta_rule import ChunkGatedDeltaRuleFunction


def _capture_apply(monkeypatch: pytest.MonkeyPatch, captured: list) -> None:
    # Stand-in for the CUDA kernels: keep the arguments and return an output shaped like `q`.
    monkeypatch.setattr(
        ChunkGatedDeltaRuleFunction, "apply", lambda *args: captured.append(args) or (torch.zeros_like(args[0]), None)
    )


def _inputs() -> dict[str, torch.Tensor]:
    torch.manual_seed(0)
    shape = (1, 7, 2, 4)
    return {
        "q": torch.randn(shape),
        "k": torch.randn(shape),
        "v": torch.randn(shape),
        "g": torch.randn(shape[:-1]),
        "beta": torch.rand(shape[:-1]),
    }


class TestGatedDeltaRuleDispatch:
    def test_xtuner_kernel_forwards_value_first_layout(self, monkeypatch):
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        captured = []
        _capture_apply(monkeypatch, captured)

        get_chunk_gated_delta_rule_fn()(**_inputs(), transpose_state_layout=True)

        assert len(captured[0]) == 13 and captured[0][-1] is True

    def test_hf_impl_keeps_hf_key_first_call(self, monkeypatch):
        monkeypatch.setenv("XTUNER_HF_IMPL", "true")
        captured = []

        def fla_chunk_gated_delta_rule(*args, **kwargs):
            captured.append((args, kwargs))
            return torch.zeros(1), None

        monkeypatch.setattr("fla.ops.gated_delta_rule.chunk_gated_delta_rule", fla_chunk_gated_delta_rule)
        inputs = _inputs()

        get_chunk_gated_delta_rule_fn()(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            g=inputs["g"],
            beta=inputs["beta"],
            use_qk_l2norm_in_kernel=True,
            transpose_state_layout=True,
        )

        args, kwargs = captured[0]
        assert len(args) == 3 and kwargs["use_qk_l2norm_in_kernel"] is True
        assert "transpose_state_layout" not in kwargs and "state_v_first" not in kwargs

    def test_module_passes_value_first_layout(self, monkeypatch):
        monkeypatch.delenv("XTUNER_HF_IMPL", raising=False)
        captured = []
        _capture_apply(monkeypatch, captured)
        module = GatedDeltaNet(
            hidden_size=8,
            num_value_heads=2,
            num_key_heads=2,
            key_head_dim=4,
            value_head_dim=4,
            conv_kernel_dim=4,
            hidden_act="silu",
            rms_norm_eps=1e-6,
        )
        # The convolution and gated norm around the chunk op are CUDA kernels; pass the tensors through.
        monkeypatch.setattr(module, "causal_conv1d_fn", lambda **kwargs: kwargs["x"])
        monkeypatch.setattr(module.norm, "forward", lambda out, z: out)
        seq_ctx = SequenceContext.from_input_ids((torch.zeros(1, 7, dtype=torch.long),), device="cpu")

        module(torch.randn(1, 7, 8), seq_ctx)

        assert len(captured) == 1 and captured[0][-1] is True


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestGatedDeltaRuleLayout:
    @pytest.mark.parametrize("lengths", [(37,), (769, 1279)])
    def test_value_first_layout_matches_key_first_within_tolerance(self, lengths: tuple[int, ...]):
        from xtuner.v1.ops.gated_deltanet.chunk_gated_delta_rule import chunk_gated_delta_rule

        torch.manual_seed(0)
        length = sum(lengths)
        shape = (1, length, 4, 128)
        q, k, v = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        g = -torch.rand(shape[:-1], device="cuda", dtype=torch.float32)
        beta = torch.rand(shape[:-1], device="cuda", dtype=torch.bfloat16)
        cu_seqlens = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
        outputs = {}
        upstream = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        for value_first in (False, True):
            leaves = [t.detach().clone().requires_grad_() for t in (q, k, v, g, beta)]
            out = chunk_gated_delta_rule(
                *leaves,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=cu_seqlens,
                transpose_state_layout=value_first,
            )[0]
            grads = torch.autograd.grad(out, leaves, upstream)
            outputs[value_first] = (out.detach(), *grads)

        for key_first, value_first in zip(outputs[False], outputs[True]):
            if key_first.dtype == torch.float32:
                torch.testing.assert_close(value_first, key_first, rtol=5e-2, atol=1e-3)
            else:
                torch.testing.assert_close(value_first, key_first, rtol=5e-2, atol=1e-2)
