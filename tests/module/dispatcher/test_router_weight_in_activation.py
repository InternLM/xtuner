"""The routing weights travel with the rows to the experts and into the activation; the experts' outputs
come back and are added in float32.

TestRouterWeightInActivation
    test_all2all_applies_the_weights_to_the_right_rows     两张卡、专家并行：每个 token 的结果等于它的四个专家各自乘上权重后的和
    test_naive_without_expert_parallelism                  不切分专家时同样
"""

import os

import torch
import torch.distributed as dist

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.module.dispatcher.base import NaiveDispatcher
from xtuner.v1.module.dispatcher.torch_all2all import TorchAll2AllDispatcher

EXPERTS, TOKENS, TOPK, HIDDEN = 8, 37, 4, 64


def _inputs(device):
    torch.manual_seed(19)
    hidden_states = (torch.randn(TOKENS, HIDDEN) * 0.7).to(device=device, dtype=torch.bfloat16).requires_grad_()
    topk_ids = torch.randint(0, EXPERTS, (TOKENS, TOPK), device=device).to(torch.int32)
    topk_weights = torch.softmax(torch.randn(TOKENS, TOPK, device=device), dim=-1).requires_grad_(True)
    return hidden_states, topk_ids, topk_weights


def _reference(hidden_states, topk_weights):
    """What the experts compute here: the row times its routing weight, rounded to bfloat16, then added."""
    rows = (hidden_states.detach().float().unsqueeze(1) * topk_weights.detach().unsqueeze(-1)).to(torch.bfloat16)
    return rows.double().sum(dim=1)


def _run(dispatcher, hidden_states, topk_ids, topk_weights, weights_in_activation):
    pre_dispatched = dispatcher.dispatch_preprocess(
        hidden_states=hidden_states, topk_ids=topk_ids, topk_weights=topk_weights
    )
    dispatched = dispatcher.dispatch(pre_dispatched=pre_dispatched, topk_weights=topk_weights, decoding=False)
    post_dispatched = dispatcher.dispatch_postprocess(pre_dispatched=pre_dispatched, dispatched=dispatched)
    assert (post_dispatched.get("router_weights") is not None) == weights_in_activation
    experts_out = post_dispatched["hidden_states"]
    if weights_in_activation:
        # The experts' activation: the row times its routing weight in float32, rounded once.
        experts_out = (experts_out.float() * post_dispatched["router_weights"].unsqueeze(-1)).to(experts_out.dtype)
    common = {"pre_dispatched": pre_dispatched, "dispatched": dispatched, "post_dispatched": post_dispatched}
    pre_combined = dispatcher.combine_preprocess(hidden_states=experts_out, **common)
    combined = dispatcher.combine(**common, pre_combined=pre_combined, decoding=False)
    return dispatcher.combine_postprocess(
        pre_dispatched=pre_dispatched, dispatched=dispatched, post_dispatched=post_dispatched, pre_combined=pre_combined, combined=combined
    )["hidden_states"]


class TestRouterWeightInActivation(DeterministicDDPTestCase):
    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def test_all2all_applies_the_weights_to_the_right_rows(self):
        self.create_pg("cuda")
        hidden_states, topk_ids, topk_weights = _inputs("cuda")
        dispatcher = TorchAll2AllDispatcher(
            n_routed_experts=EXPERTS, process_group=dist.group.WORLD, router_weight_in_activation=True
        )
        out = _run(dispatcher, hidden_states, topk_ids, topk_weights, weights_in_activation=True)
        reference = _reference(hidden_states, topk_weights)
        # A float32 sum of bfloat16 values, rounded once: within one bfloat16 ulp of the exact sum.
        torch.testing.assert_close(out.float(), reference.float(), rtol=2**-8, atol=0)
        # The routing weight of every token's expert gets the gradient of that expert's row.
        (out.float() * torch.ones_like(out, dtype=torch.float32)).sum().backward()
        expected = hidden_states.detach().float().sum(dim=-1, keepdim=True).expand(TOKENS, TOPK)
        torch.testing.assert_close(topk_weights.grad, expected, rtol=1e-5, atol=0)

    def test_naive_without_expert_parallelism(self):
        self.create_pg("cuda")
        hidden_states, topk_ids, topk_weights = _inputs("cuda")
        dispatcher = NaiveDispatcher(n_routed_experts=EXPERTS, router_weight_in_activation=True)
        out = _run(dispatcher, hidden_states, topk_ids, topk_weights, weights_in_activation=True)
        torch.testing.assert_close(out.float(), _reference(hidden_states, topk_weights).float(), rtol=2**-8, atol=0)
