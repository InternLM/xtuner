"""ChunkLoss 的冻结输入与梯度行为。

TestFrozenChunkLoss
    test_frozen_inputs_preserve_loss_and_metrics
    test_trainable_head_with_frozen_inputs
"""

import traceback
from unittest.mock import patch

import pytest
import torch

from xtuner.v1.loss.chunk_loss import ChunkLoss


def _loss_forward(hidden_states, head_weight, head_bias, scale):
    assert head_bias is None
    logits = hidden_states @ head_weight.T
    loss = logits.square().sum() * scale
    return loss, (None, {"logits_max": logits.detach().max()})


def _reference_loss(hidden_states, head_weight, scales, chunk_size):
    hidden_states_chunks = torch.split(hidden_states, chunk_size, dim=1)
    return sum(
        _loss_forward(hidden_states_chunk, head_weight, None, scale)[0]
        for hidden_states_chunk, scale in zip(hidden_states_chunks, scales, strict=True)
    )


class TestFrozenChunkLoss:
    """验证冻结主干时只在需要的路径上计算梯度。"""

    @pytest.mark.parametrize("inference", [False, True])
    def test_frozen_inputs_preserve_loss_and_metrics(self, inference):
        # 主干和词表头均冻结时，尾块仍要计入损失和逐块统计，且无需构造反向图。
        hidden = torch.arange(28, dtype=torch.float32).view(1, 7, 4)
        weight = torch.arange(20, dtype=torch.float32).view(5, 4)
        scales = [0.5, 1.25, 0.75]

        def frozen_loss(states, head, bias, scale):
            assert not states.requires_grad and not torch.is_grad_enabled()
            return _loss_forward(states, head, bias, scale)

        with torch.inference_mode(inference):
            loss, metrics = ChunkLoss.apply(hidden, weight, None, frozen_loss, scales, 3)
        expected_max = torch.stack([(part @ weight.T).max() for part in hidden.split(3, dim=1)])
        torch.testing.assert_close(loss, _reference_loss(hidden, weight, scales, 3))
        torch.testing.assert_close(metrics["logits_max"], expected_max[:, None])
        assert not loss.requires_grad

    def test_trainable_head_with_frozen_inputs(self):
        # 单独训练词表头时，不能因为输入冻结而丢失词表头梯度。
        hidden = torch.arange(20, dtype=torch.float32).view(1, 5, 4)
        weight = torch.arange(12, dtype=torch.float32).view(3, 4).requires_grad_()
        scales = [0.25, 0.5, 0.75]
        loss, _ = ChunkLoss.apply(hidden, weight, None, _loss_forward, scales, 2)
        expected = _reference_loss(hidden, weight, scales, 2)
        torch.testing.assert_close(loss, expected)
        torch.testing.assert_close(torch.autograd.grad(loss, weight)[0], torch.autograd.grad(expected, weight)[0])
        assert hidden.grad is None


@pytest.mark.parametrize("upstream_gradient", [1.0, 0.37])
def test_chunk_loss_matches_reference_with_trainable_head(upstream_gradient):
    torch.manual_seed(0)
    chunk_size = 3
    scales = [0.5, 1.25, 0.75]
    hidden_states = torch.randn(2, 7, 4, dtype=torch.float32)
    head_weight = torch.randn(6, 4, dtype=torch.float32)

    reference_hidden_states = hidden_states.clone().requires_grad_()
    reference_head_weight = head_weight.clone().requires_grad_()
    reference_loss = _reference_loss(reference_hidden_states, reference_head_weight, scales, chunk_size)
    reference_loss.backward(gradient=torch.tensor(upstream_gradient, dtype=torch.float32))

    chunk_hidden_states = hidden_states.clone().requires_grad_()
    chunk_head_weight = head_weight.clone().requires_grad_()
    chunk_loss, _ = ChunkLoss.apply(
        chunk_hidden_states,
        chunk_head_weight,
        None,
        _loss_forward,
        scales,
        chunk_size,
    )
    chunk_loss.backward(gradient=torch.tensor(upstream_gradient, dtype=torch.float32))

    torch.testing.assert_close(chunk_loss, reference_loss)
    torch.testing.assert_close(chunk_hidden_states.grad, reference_hidden_states.grad)
    torch.testing.assert_close(chunk_head_weight.grad, reference_head_weight.grad)


def test_chunk_loss_skips_weight_grad_allocation_for_detached_head():
    torch.manual_seed(1)
    chunk_size = 2
    scales = [0.25, 1.5, 0.75]
    upstream_gradient = 0.41
    hidden_states = torch.randn(1, 5, 3, dtype=torch.float32)
    head_weight = torch.randn(8, 3, dtype=torch.float32)

    reference_hidden_states = hidden_states.clone().requires_grad_()
    reference_loss = _reference_loss(reference_hidden_states, head_weight, scales, chunk_size)
    reference_loss.backward(gradient=torch.tensor(upstream_gradient, dtype=torch.float32))

    chunk_hidden_states = hidden_states.clone().requires_grad_()
    direct_zeros_like_calls = []
    original_zeros_like = torch.zeros_like

    def track_zeros_like(*args, **kwargs):
        caller = traceback.extract_stack(limit=2)[0]
        if caller.filename.endswith("xtuner/v1/loss/chunk_loss.py"):
            direct_zeros_like_calls.append(caller)
        return original_zeros_like(*args, **kwargs)

    with patch("xtuner.v1.loss.chunk_loss.torch.zeros_like", new=track_zeros_like):
        chunk_loss, _ = ChunkLoss.apply(
            chunk_hidden_states,
            head_weight,
            None,
            _loss_forward,
            scales,
            chunk_size,
        )
        chunk_loss.backward(gradient=torch.tensor(upstream_gradient, dtype=torch.float32))

    torch.testing.assert_close(chunk_loss, reference_loss)
    torch.testing.assert_close(chunk_hidden_states.grad, reference_hidden_states.grad)
    assert head_weight.grad is None
    assert direct_zeros_like_calls == []
