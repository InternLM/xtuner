import torch

from xtuner.v1.rl.advantage.passk import PassKEstimator


def test_all_incorrect_group_returns_zero_advantage():
    e = PassKEstimator(k=4)
    out = e.compute(torch.zeros(8), [None] * 8)
    assert torch.all(out == 0)


def test_all_correct_group_returns_zero_advantage():
    e = PassKEstimator(k=4)
    out = e.compute(torch.ones(8), [None] * 8)
    assert torch.all(out == 0)


def test_group_smaller_than_k_falls_back_to_pass_at_1():
    e = PassKEstimator(k=4)
    out = e.compute(torch.tensor([1.0, 0.0, 0.0]), [None] * 3)
    assert torch.allclose(out, torch.tensor([1.4142, -0.7071, -0.7071]), atol=1e-3)
