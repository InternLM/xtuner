"""_ROUTE_RECOMPUTE (the XTUNER_NCP_ROUTER_RECOMPUTE knob, read once at
import): whole-route-step checkpoint equivalence.

Builds a real decoder-tower ``ConceptLMNCPDense9BStack`` through its own
``__init__`` (meta device), swaps the attention/MLP layers for cheap
deterministic stand-ins, and asserts that with the knob on the tower output,
every raw output, every parameter grad and every input grad are bitwise-equal
to the knob-off run. The loss consumes both the tower output and the raw
outputs so the route step's boundary tensors have several grad consumers.
CPU only; no NPU or optional dependency required.
"""

import pytest
import torch
from torch import nn

from xtuner.v1.model.dense import conceptlm_ncp_dense_9b as _model_mod
from xtuner.v1.model.dense.conceptlm_ncp_dense_9b import (
    ConceptLMNCPDense9BConfig,
    ConceptLMNCPDense9BStack,
    SelfMUDDRoute,
)


DEPTH = 4
CROSS_COUNTS = (3, 5)
SEQ = 65
SEED = 11


class _CheapLayer(nn.Module):
    """Deterministic stand-in consuming all four MUDD streams."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.empty(4, hidden))

    def forward(self, x, position_embeddings=None, seq_ctx=None, mudd_streams=None):
        out = x
        for index, stream in enumerate(mudd_streams):
            out = out + stream * torch.tanh(self.w[index])
        return out + 0.1 * torch.tanh(out)


def _build_stack(dtype: torch.dtype) -> nn.Module:
    config = ConceptLMNCPDense9BConfig()
    hidden = config.hidden_size
    with torch.device("meta"):
        routes = nn.ModuleList(
            SelfMUDDRoute(hidden, index + 1, DEPTH, config.self_mudd_block_size, config.mudd_epsilon)
            for index in range(DEPTH)
        )
        stack = ConceptLMNCPDense9BStack(config, DEPTH, routes, cross_source_counts=CROSS_COUNTS, inject_concept=True)
    stack.layers = nn.ModuleDict({str(index): _CheapLayer(hidden) for index in range(DEPTH)})
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    # _self_routes is attached with object.__setattr__, not a registered submodule.
    for tree in (stack, stack._self_routes):
        tree.to_empty(device="cpu")
        with torch.no_grad():
            for name, param in tree.named_parameters():
                if param.dim() == 0:
                    param.copy_(torch.tensor(0.02))
                else:
                    param.copy_(0.1 * torch.randn(param.shape, generator=gen))
        tree.to(dtype)
    return stack


def _inputs(dtype: torch.dtype):
    hidden = ConceptLMNCPDense9BConfig().hidden_size
    gen = torch.Generator(device="cpu").manual_seed(SEED + 1)

    def leaf(*shape):
        return (torch.randn(*shape, generator=gen) * 0.5).to(dtype).requires_grad_()

    x = leaf(1, SEQ, hidden)
    banks = tuple(tuple(leaf(1, SEQ, hidden) for _ in range(n)) for n in CROSS_COUNTS)
    concept = leaf(1, SEQ, hidden)
    out_g = torch.randn(1, SEQ, hidden, generator=gen).to(dtype)
    raw_gs = [torch.randn(1, SEQ, hidden, generator=gen).to(dtype) for _ in range(DEPTH)]
    return x, banks, concept, out_g, raw_gs


def _run(dtype: torch.dtype, knob: bool | None):
    saved = _model_mod._ROUTE_RECOMPUTE
    if knob is not None:
        _model_mod._ROUTE_RECOMPUTE = knob
    try:
        stack = _build_stack(dtype)
        hidden, banks, concept, out_g, raw_gs = _inputs(dtype)
        out, raws = stack(hidden, None, cross_banks=banks, aligned_predicted_concept=concept)
        loss = (out.float() * out_g).sum()
        for raw, g in zip(raws, raw_gs):
            loss = loss + (raw.float() * g).sum()
        tensors = [hidden, *sum((list(bank) for bank in banks), []), concept]
        params = [param for param in stack.parameters() if param.requires_grad]
        grads = torch.autograd.grad(loss, [*tensors, *params], allow_unused=False)
        n = len(tensors)
        return out.detach(), tuple(r.detach() for r in raws), grads[n:], grads[:n]
    finally:
        _model_mod._ROUTE_RECOMPUTE = saved


def _assert_bitwise(a, b) -> None:
    outs_a, raws_a, params_a, inputs_a = a
    outs_b, raws_b, params_b, inputs_b = b
    pairs = [(outs_a, outs_b), *zip(raws_a, raws_b), *zip(params_a, params_b), *zip(inputs_a, inputs_b)]
    for index, (x, y) in enumerate(pairs):
        assert torch.equal(x, y), f"tensor #{index} differs ({x.shape} {x.dtype})"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_recompute_on_matches_off(dtype: torch.dtype) -> None:
    _assert_bitwise(_run(dtype, True), _run(dtype, False))


def test_default_is_off() -> None:
    # The gate is read once at import; with no env exported in the test
    # process the module default is off and matches an explicit off run.
    assert _model_mod._ROUTE_RECOMPUTE is False
    _assert_bitwise(_run(torch.bfloat16, None), _run(torch.bfloat16, False))
