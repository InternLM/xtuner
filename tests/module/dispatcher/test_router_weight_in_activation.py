"""The routing weights travel with the rows to the experts and into the
activation; the experts' outputs come back and are added in float32.

``TestRouterWeightInActivation``:

- ``test_all2all_applies_the_weights_to_the_right_rows``：两张卡、专家并行，每个 token 的结果等于它的四个专家各自乘上权重后的和。
- ``test_replicated_experts_preserve_gradients``：只对完全相同的副本合并计算，并把梯度还给每个来源。
- ``test_replicated_experts_reject_drift``：任一来源的行数、输入或路由权重不同都拒绝合并。
- ``test_naive_without_expert_parallelism``：不切分专家时同样。
- ``test_the_post_dispatch_result_can_be_compiled``：开着 ``torch.compile`` 时派发的收尾这一步在两种模式下都能被完整追踪，结果和逐行执行逐位相同。
- ``test_async_op_is_refused``：异步派发不带路由权重。

- ``test_routing_weights_by_row_follows_permutes_order``：helper 给每一行的权重和逆映射，顺序和 ``permute`` 一致。
- ``test_build_dispatcher_refuses_deepep``：DeepEP 派发器不支持这个开关，建的时候就说。
- ``test_build_dispatcher_refuses_expert_tensor_parallelism``：专家张量并行也不支持。
- ``test_the_layer_refuses_the_routing_weight_in_an_activation_that_cannot_take_it``：层在构造时检查这个配对。
- ``test_the_layer_refuses_a_list_of_hidden_states``：多微批的路径不带路由权重。
"""

import os
import unittest

import pytest
import torch
import torch.distributed as dist

from xtuner._testing import DeterministicDDPTestCase
from xtuner.v1.module.attention.mha import MHAConfig
from xtuner.v1.module.decoder_layer.moe_decoder_layer import MoEActFnConfig, MoEDecoderLayer
from xtuner.v1.module.dispatcher import build_dispatcher
from xtuner.v1.module.dispatcher.base import NaiveDispatcher
from xtuner.v1.module.dispatcher.torch_all2all import TorchAll2AllDispatcher
from xtuner.v1.module.router.noaux_router import NoAuxRouterConfig
from xtuner.v1.ops.moe.cuda.permute_unpermute import routing_weights_by_row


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
        pre_dispatched=pre_dispatched,
        dispatched=dispatched,
        post_dispatched=post_dispatched,
        pre_combined=pre_combined,
        combined=combined,
    )["hidden_states"]


@pytest.mark.gpu
@unittest.skipUnless(
    torch.cuda.device_count() >= int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2")),
    "needs the GPUs of XTUNER_TEST_WORLD_SIZE",
)
class TestRouterWeightInActivation(DeterministicDDPTestCase):
    """验证跨设备路由、专家权重和输入副本之间的对应关系。"""

    @property
    def world_size(self) -> int:
        return int(os.getenv("XTUNER_TEST_WORLD_SIZE", "2"))

    def test_all2all_applies_the_weights_to_the_right_rows(self):
        # 直接对比路由权重在专家激活中生效后的真实输出和梯度。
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

    def test_replicated_experts_preserve_gradients(self):
        # 各来源使用相同的 token 和专家分配，合并计算后每份输入仍应拿到完整梯度。
        self.create_pg("cuda")
        x, ids, weights = _inputs("cuda")
        with torch.no_grad():
            weights.fill_(1 / TOPK)
        dispatcher = TorchAll2AllDispatcher(
            n_routed_experts=EXPERTS, process_group=dist.group.WORLD, router_weight_in_activation=True
        )
        dispatcher.replicated_inputs = True
        dispatcher.sum_in_expert_order = True
        out = _run(dispatcher, x, ids, weights, weights_in_activation=True)
        torch.testing.assert_close(out, x, atol=0, rtol=0)
        out.float().sum().backward()
        torch.testing.assert_close(x.grad, torch.ones_like(x), atol=0, rtol=0)
        expected = x.detach().float().sum(dim=-1, keepdim=True).expand_as(weights)
        torch.testing.assert_close(weights.grad, expected, atol=0, rtol=0)

    def test_replicated_experts_reject_drift(self):
        # 行数、输入和权重分别变化，不能让任何一个来源的值代表其他来源。
        self.create_pg("cuda")
        dispatcher = TorchAll2AllDispatcher(
            n_routed_experts=EXPERTS, process_group=dist.group.WORLD, router_weight_in_activation=True
        )
        dispatcher.replicated_inputs = True
        for what in ("count", "hidden", "weight"):
            x, ids, weights = _inputs("cuda")
            with torch.no_grad():
                ids.copy_(torch.arange(ids.numel(), device=ids.device).view_as(ids) % EXPERTS)
                if dist.get_rank() == 0:
                    if what == "count":
                        ids.zero_()
                    elif what == "hidden":
                        x.add_(1.0)
                    else:
                        weights.mul_(0.5)
            with pytest.raises(ValueError, match="replicated EP sources"):
                _run(dispatcher, x, ids, weights, weights_in_activation=True)

    def test_naive_without_expert_parallelism(self):
        # 无专家分片的原始路径保留相同的权重语义。
        self.create_pg("cuda")
        hidden_states, topk_ids, topk_weights = _inputs("cuda")
        dispatcher = NaiveDispatcher(n_routed_experts=EXPERTS, router_weight_in_activation=True)
        out = _run(dispatcher, hidden_states, topk_ids, topk_weights, weights_in_activation=True)
        torch.testing.assert_close(out.float(), _reference(hidden_states, topk_weights).float(), rtol=2**-8, atol=0)

    def test_the_post_dispatch_result_can_be_compiled(self):
        # 开着 torch.compile 时派发的收尾这一步能被完整追踪、不留断点：结果里的键要一直在，带可选键的 TypedDict 会被编译器拒绝。
        self.create_pg("cuda")
        for weights_in_activation in (False, True):
            hidden_states, topk_ids, topk_weights = _inputs("cuda")
            dispatcher = NaiveDispatcher(n_routed_experts=EXPERTS, router_weight_in_activation=weights_in_activation)
            pre_dispatched = dispatcher.dispatch_preprocess(
                hidden_states=hidden_states, topk_ids=topk_ids, topk_weights=topk_weights
            )
            dispatched = dispatcher.dispatch(pre_dispatched=pre_dispatched, topk_weights=topk_weights, decoding=False)
            eager = dispatcher.dispatch_postprocess(pre_dispatched=pre_dispatched, dispatched=dispatched)
            compiled = torch.compile(dispatcher.dispatch_postprocess, fullgraph=True)(
                pre_dispatched=pre_dispatched, dispatched=dispatched
            )
            for key in ("hidden_states", "row_ids_map", "tokens_per_expert"):
                torch.testing.assert_close(compiled[key], eager[key], rtol=0, atol=0)
            assert (compiled["router_weights"] is None) == (not weights_in_activation)

    def test_async_op_is_refused(self):
        """The asynchronous dispatch does not carry the routing weights."""
        self.create_pg("cuda")
        dispatcher = TorchAll2AllDispatcher(
            n_routed_experts=EXPERTS, process_group=dist.group.WORLD, router_weight_in_activation=True
        )
        with pytest.raises(NotImplementedError, match="not implemented with async_op"):
            dispatcher.dispatch(pre_dispatched={}, topk_weights=torch.zeros(1), async_op=True)


def test_routing_weights_by_row_follows_permutes_order():
    """The weight of every row ``permute`` produces, in its order: experts
    ascending, and within an expert the (token, slot) pairs in the order of the
    flat slot index, token first."""
    torch.manual_seed(23)
    tokens, topk, experts = TOKENS, TOPK, EXPERTS
    topk_ids = torch.randint(0, experts, (tokens, topk), dtype=torch.int32)
    topk_weights = torch.softmax(torch.randn(tokens, topk), dim=-1)
    weights, row_of_slot = routing_weights_by_row(topk_ids, topk_weights)
    expected_weights, expected_row_of_slot = [], torch.empty(tokens * topk, dtype=torch.long)
    for expert in range(experts):
        for token in range(tokens):
            for slot in range(topk):
                if int(topk_ids[token, slot]) == expert:
                    expected_row_of_slot[token * topk + slot] = len(expected_weights)
                    expected_weights.append(topk_weights[token, slot])
    torch.testing.assert_close(weights, torch.stack(expected_weights), rtol=0, atol=0)
    assert torch.equal(row_of_slot, expected_row_of_slot)


def _layer_kwargs(act_type):
    return {
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 64,
        "hidden_act": "silu",
        "num_experts_per_tok": 2,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "attention_config": MHAConfig(num_attention_heads=4, num_key_value_heads=4, head_dim=16),
        "router_config": NoAuxRouterConfig(
            n_group=1, topk_group=1, scoring_func="sigmoid", router_scaling_factor=1.0, norm_topk_prob=True
        ),
        "moe_act_fn_cfg": MoEActFnConfig(
            act_type=act_type, **({"clip_limit": 7.0} if act_type.startswith("clamped") else {})
        ),
        "dispatcher": None,
        "ep_mesh": None,
        "layer_idx": 0,
    }


def test_the_layer_refuses_the_routing_weight_in_an_activation_that_cannot_take_it():
    """The switch lives on the layer, so the layer checks it: only the float32
    clamped SwiGLU takes the routing weight, and the failure comes at
    construction rather than inside the experts' forward."""
    with torch.device("meta"):
        with pytest.raises(ValueError, match="only act_type='clamped_swiglu_fp32' takes"):
            MoEDecoderLayer(**_layer_kwargs("swiglu"), router_weight_in_activation=True)
        layer = MoEDecoderLayer(**_layer_kwargs("clamped_swiglu_fp32"), router_weight_in_activation=True)
        assert layer.router_weight_in_activation
        MoEDecoderLayer(**_layer_kwargs("swiglu"))


def test_build_dispatcher_refuses_deepep():
    """Only the all2all dispatcher, and the naive one without expert parallelism, carries the
    routing weights; the builder says so before it builds anything."""
    with pytest.raises(NotImplementedError, match="needs the all2all dispatcher"):
        build_dispatcher("deepep", n_routed_experts=EXPERTS, ep_group=_TwoRanks(), router_weight_in_activation=True)
    # Without expert parallelism the builder does not build DeepEP at all, with or without the weights.
    dispatcher = build_dispatcher("deepep", n_routed_experts=EXPERTS, router_weight_in_activation=True)
    assert isinstance(dispatcher, NaiveDispatcher) and dispatcher._router_weight_in_activation


class _TwoRanks:
    """替身：两个 rank 的进程组，建派发器时只问它的大小。"""

    def size(self):
        return 2


@pytest.mark.gpu
def test_permute_and_routing_weights_by_row_agree_on_the_order_of_the_rows():
    """``permute`` sorts in C++ and ``routing_weights_by_row`` with torch's stable argsort: the
    (token, slot) pairs of an expert come in the same order from both, so that each row gets its
    own weight. Checked against the kernel on one card."""
    from xtuner.v1.ops import permute
    from xtuner.v1.ops.moe.cuda.permute_unpermute import permuted_rows_of

    torch.manual_seed(29)
    tokens, topk, experts = 2048, TOPK, EXPERTS
    hidden_states = torch.randn(tokens, HIDDEN, device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.randint(0, experts, (tokens, topk), device="cuda", dtype=torch.int32)
    permuted, _ = permute(hidden_states, topk_ids)
    rows_in_order = permuted_rows_of(topk_ids).to(hidden_states.device)
    torch.testing.assert_close(permuted, hidden_states[rows_in_order // topk], rtol=0, atol=0)


def test_build_dispatcher_refuses_expert_tensor_parallelism():
    # 带路由权重时专家的张量也不并行：建派发器时就报错。
    with pytest.raises(NotImplementedError, match="expert tensor parallelism"):
        build_dispatcher(None, n_routed_experts=EXPERTS, tp_group=_TwoRanks(), router_weight_in_activation=True)


def test_the_layer_refuses_a_list_of_hidden_states():
    """Several micro-batches in one call go through the asynchronous dispatch."""
    with torch.device("meta"):
        layer = MoEDecoderLayer(**_layer_kwargs("clamped_swiglu_fp32"), router_weight_in_activation=True)
    hidden = [torch.zeros(2, 64, device="meta")]
    with pytest.raises(NotImplementedError, match="not implemented for a list of hidden states"):
        layer(hidden_states=hidden, seq_ctx=[None], position_embeddings=[None])
