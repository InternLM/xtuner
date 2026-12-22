# Copyright (c) OpenMMLab. All rights reserved.
"""``sqrtsoftplus`` scoring of the NoAux router, used by DeepSeek-V4."""

import math

import pytest
import torch

from xtuner.v1.module.router.noaux_router import NoAuxGroupedRouter, NoAuxRouterConfig, _sqrt_softplus


def build(scoring_func="sqrtsoftplus", **overrides):
    values = {
        "n_group": 1,
        "topk_group": 1,
        "scoring_func": scoring_func,
        "router_scaling_factor": 1.5,
        "norm_topk_prob": True,
        "router_bias_update_speed": 0.0,
    }
    values.update(overrides)
    config = NoAuxRouterConfig(**values)
    router = config.build(n_routed_experts=6, num_experts_per_tok=2)
    # The router puts its bias on the current device; the inputs of these tests are built on the CPU.
    router.cpu()
    with torch.no_grad():
        router.e_score_correction_bias.copy_(torch.tensor([0.0, 0.3, -0.2, 0.0, 0.1, 0.0]))
    return router


def test_sqrtsoftplus_matches_the_formula_and_selects_with_the_bias():
    torch.manual_seed(0)
    logits = torch.randn(5, 6)
    results = build()(logits)
    scores = torch.sqrt(torch.log1p(torch.exp(logits)))
    expected_choice = scores + torch.tensor([0.0, 0.3, -0.2, 0.0, 0.1, 0.0])
    expected_ids = expected_choice.topk(2, dim=-1).indices
    assert torch.equal(results["topk_ids"], expected_ids)
    weights = scores.gather(1, expected_ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * 1.5
    torch.testing.assert_close(results["topk_weights"], weights, rtol=1e-6, atol=1e-7)


def test_the_grouped_router_scores_with_the_same_sqrt_softplus():
    # 分组路由器（16 个专家分两组、每组取 4 个）打分同样是 sqrt-softplus：选谁看加偏置的分数，权重是不加偏置的分数。
    torch.manual_seed(3)
    logits = torch.randn(6, 16)
    scores = torch.sqrt(torch.log1p(torch.exp(logits)))
    bias = torch.tensor([0.0, 0.3, -0.2] + [0.0] * 13)
    per_group = (scores + bias).view(6, 2, 8).topk(4, dim=-1).indices
    expected_ids = torch.cat([per_group[:, 0], per_group[:, 1] + 8], dim=-1)
    router = NoAuxGroupedRouter(
        n_routed_experts=16,
        num_experts_per_tok=8,
        router_scaling_factor=1.5,
        router_n_groups=2,
        scoring_func="sqrtsoftplus",
        n_group=1,
        topk_group=1,
        norm_topk_prob=True,
        router_bias_update_speed=0.0,
    )
    router.cpu()
    with torch.no_grad():
        router.e_score_correction_bias.copy_(bias)
    results = router(logits)
    assert torch.equal(results["topk_ids"], expected_ids)
    weights = scores.gather(1, expected_ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * 1.5
    torch.testing.assert_close(results["topk_weights"], weights, rtol=1e-6, atol=1e-7)


def test_extreme_negative_logits_keep_a_finite_accurate_gradient():
    # 极端负 logits：softplus 下溢成 0 后 sqrt 的反向是除以 0，经掩码的 0 × inf 变 NaN；稳定分支换成渐近式 exp(x/2)。
    logits = torch.tensor([[-21.0, -30.0, -90.0, -120.0, -150.0, -40.0]], requires_grad=True)
    config = NoAuxRouterConfig(
        n_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        router_scaling_factor=1.0,
        norm_topk_prob=False,
        router_bias_update_speed=0.0,
    )
    router = config.build(n_routed_experts=6, num_experts_per_tok=1)
    router.cpu()
    with torch.no_grad():
        router.e_score_correction_bias.zero_()
    router(logits)["topk_weights"].sum().backward()
    assert bool(torch.isfinite(logits.grad).all())
    # 选中者是最不负的 -21；sqrt(softplus) 的导数 sigmoid(x) / (2 * score) 在负区就是 exp(x/2) / 2。
    expected = torch.zeros_like(logits)
    expected[0, 0] = math.exp(-21.0 / 2) / 2
    torch.testing.assert_close(logits.grad, expected, rtol=1e-4, atol=1e-12)
    # 阈值之下的渐近式和朴素式仍然一致（softplus 未下溢处相对差约 1e-9）。
    xs = torch.tensor([-25.0, -40.0, -60.0])
    torch.testing.assert_close(_sqrt_softplus(xs), torch.nn.functional.softplus(xs).sqrt(), rtol=1e-6, atol=0.0)


def test_extreme_positive_logits_keep_a_finite_accurate_gradient():
    # 极端正 logits：渐近式 exp(x/2) 在 177 之上溢出成 inf，未选中的这一支反向 0 × inf 变 NaN；两支先限幅后求值。
    logits = torch.tensor([[1e4, 178.0, 0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    config = NoAuxRouterConfig(
        n_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        router_scaling_factor=1.0,
        norm_topk_prob=False,
        router_bias_update_speed=0.0,
    )
    router = config.build(n_routed_experts=6, num_experts_per_tok=1)
    router.cpu()
    with torch.no_grad():
        router.e_score_correction_bias.zero_()
    router(logits)["topk_weights"].sum().backward()
    assert bool(torch.isfinite(logits.grad).all())
    # sqrt(softplus(1e4)) = 100，导数 1 / (2 · 100)。
    expected = torch.zeros_like(logits)
    expected[0, 0] = 1 / 200
    torch.testing.assert_close(logits.grad, expected, rtol=1e-5, atol=1e-12)


def test_the_gradient_is_continuous_at_the_threshold():
    # 两支在阈值点相接：这一点的梯度就是解析值 exp(-10) / 2，和两侧一致。
    logits = torch.full((1, 1), -20.0, requires_grad=True)
    _sqrt_softplus(logits).sum().backward()
    torch.testing.assert_close(logits.grad, torch.full_like(logits, math.exp(-10.0) / 2), rtol=1e-5, atol=0.0)


def test_the_bias_only_changes_the_selection():
    torch.manual_seed(1)
    logits = torch.randn(64, 6)
    plain = build()(logits)
    biased = build()
    with torch.no_grad():
        biased.e_score_correction_bias[2] = 5.0
    shifted = biased(logits)
    # Expert 2 is always selected once its bias is large, but every selected weight stays the
    # sqrt-softplus score of the expert, free of the bias.
    assert bool((shifted["topk_ids"] == 2).any(dim=-1).all())
    scores = torch.sqrt(torch.log1p(torch.exp(logits)))
    expected = scores.gather(1, shifted["topk_ids"])
    expected = expected / expected.sum(dim=-1, keepdim=True) * 1.5
    torch.testing.assert_close(shifted["topk_weights"], expected, rtol=1e-6, atol=1e-7)
    assert not torch.equal(plain["topk_ids"], shifted["topk_ids"])


def test_score_is_finite_for_extreme_logits():
    # softplus(-1e4) underflows to 0 and softplus(1e4) stays 1e4: no NaN from sqrt or overflow.
    logits = torch.tensor([[-1e4, 1e4, 0.0, 0.0, 0.0, 0.0]])
    results = build()(logits)
    assert bool(torch.isfinite(results["topk_weights"]).all())
    assert set(results["topk_ids"][0].tolist()) == {1, 4}  # the huge logit, then the +0.1 bias
    scores = torch.tensor([100.0, torch.log(torch.tensor(2.0)).sqrt()])  # sqrt(softplus(1e4)), sqrt(softplus(0))
    expected = scores / scores.sum() * 1.5
    torch.testing.assert_close(results["topk_weights"][0], expected, rtol=1e-5, atol=1e-7)


def test_sigmoid_scoring_is_unchanged():
    torch.manual_seed(2)
    logits = torch.randn(4, 6)
    results = build("sigmoid")(logits)
    scores = torch.sigmoid(logits)
    expected_ids = (scores + torch.tensor([0.0, 0.3, -0.2, 0.0, 0.1, 0.0])).topk(2, dim=-1).indices
    assert torch.equal(results["topk_ids"], expected_ids)


def test_softmax_is_still_rejected():
    with pytest.raises(NotImplementedError):
        build("softmax")(torch.randn(2, 6))
