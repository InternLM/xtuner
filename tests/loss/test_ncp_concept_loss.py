"""NCP MoE VQ/HLM normalization and differentiable rank reduction."""

import tempfile
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from xtuner.v1.loss.hlm_loss import hlm_loss, hlm_loss_numerator
from xtuner.v1.loss.vq_loss import vq_loss
from xtuner.v1.module.concept_quantizer import ConceptQuantizer


def _components(rank: int, predictor: nn.Linear):
    inputs = (torch.arange(32, dtype=torch.float32).reshape(4, 1, 8) / 11 + rank / 7).requires_grad_()
    valid = torch.tensor([[True], [rank == 1], [True], [False]])
    features = (torch.arange(32, dtype=torch.float32).reshape(1, 4, 8) / 13 + rank / 5).requires_grad_()
    target = (torch.arange(32, dtype=torch.float32).reshape(1, 4, 8) / 17 + rank / 3).requires_grad_()
    predicted = predictor(features)
    lengths = [2, 2] if rank == 0 else [3, 1]
    return inputs, valid, features, predicted, target, lengths


def _check_distributed_concept_losses(rank: int, init_file: str) -> None:
    world_size = 2
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(13)
        quantizer = ConceptQuantizer(8, num_codebooks=2, codebook_size=4)
        predictor = nn.Linear(8, 8, bias=False)
        inputs, valid, features, predicted, target, lengths = _components(rank, predictor)
        token_weight = torch.tensor(1 / 24)
        quantized, _ = quantizer(inputs, quantize_only=True)
        result_vq, _ = vq_loss(
            quantized,
            inputs,
            valid,
            commitment_cost=quantizer.commitment_cost,
            chunk_size=4,
            loss_weight=0.7,
            token_weight=token_weight,
        )
        result_hlm, _ = hlm_loss(
            [predicted],
            [target],
            [lengths],
            [valid.transpose(0, 1)],
            nn.RMSNorm(8, elementwise_affine=False),
            detach_target=True,
            chunk_size=4,
            loss_weight=1.3,
            token_weight=token_weight,
        )
        (result_vq + result_hlm).backward()

        torch.manual_seed(13)
        ref_quantizer = ConceptQuantizer(8, num_codebooks=2, codebook_size=4)
        ref_predictor = nn.Linear(8, 8, bias=False)
        reference_components = [_components(r, ref_predictor) for r in range(world_size)]
        expected_vq = sum(ref_quantizer(item[0], item[1]).numerator for item in reference_components) * (4 * 0.7 / 24)
        expected_hlm = sum(
            hlm_loss_numerator(
                item[3],
                item[4],
                item[5],
                item[1].transpose(0, 1),
                nn.RMSNorm(8, elementwise_affine=False),
                detach_target=True,
            )
            for item in reference_components
        ) * (4 * 1.3 / 24)
        (expected_vq + expected_hlm).backward()

        torch.testing.assert_close(result_vq, expected_vq, rtol=1e-6, atol=1e-6)
        torch.testing.assert_close(result_hlm, expected_hlm, rtol=1e-6, atol=1e-6)
        for param, reference in zip(quantizer.parameters(), ref_quantizer.parameters(), strict=True):
            grad = param.grad.clone()
            dist.all_reduce(grad)
            torch.testing.assert_close(grad / world_size, reference.grad, rtol=1e-5, atol=1e-6)
        head_grad = predictor.weight.grad.clone()
        dist.all_reduce(head_grad)
        torch.testing.assert_close(head_grad / world_size, ref_predictor.weight.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(inputs.grad / world_size, reference_components[rank][0].grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(
            features.grad / world_size, reference_components[rank][2].grad, rtol=1e-5, atol=1e-6
        )
        assert target.grad is None
    finally:
        dist.destroy_process_group()


def test_vq_hlm_global_loss_and_gradients():
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(_check_distributed_concept_losses, args=(str(Path(directory) / "process_group"),), nprocs=2)


@pytest.mark.parametrize("group_size", [1, 2, 8])
def test_hlm_packed_grouping_and_masks(group_size: int):
    torch.manual_seed(27)
    norm = nn.RMSNorm(8, elementwise_affine=False)
    predicted = torch.randn(group_size, 1, 4, 8, requires_grad=True)
    targets = torch.randn(group_size, 1, 4, 8, requires_grad=True)
    lengths = [[2, 2] if index % 2 == 0 else [3, 1] for index in range(group_size)]
    masks = [torch.tensor([[True, index % 2 == 0, True, index % 3 == 0]]) for index in range(group_size)]
    numerator = sum(
        hlm_loss_numerator(predicted[index], targets[index], lengths[index], masks[index], norm, detach_target=True)
        for index in range(group_size)
    )
    expected = predicted.new_zeros(())
    for index in range(group_size):
        offset = 0
        for length in lengths[index]:
            for position in range(length - 1):
                if masks[index][0, offset + position + 1]:
                    error = (
                        norm(predicted[index, 0, offset + position]).float()
                        - targets[index, 0, offset + position + 1].detach().float()
                    )
                    expected = expected + error.square().mean()
            offset += length
    torch.testing.assert_close(numerator, expected)
    numerator.backward()
    assert predicted.grad is not None
    assert targets.grad is None


def test_hlm_empty_successors_and_attached_target():
    predicted = torch.randn(1, 3, 4, requires_grad=True)
    target = torch.randn(1, 3, 4, requires_grad=True)
    mask = torch.zeros((1, 3), dtype=torch.bool)
    empty = hlm_loss_numerator(predicted, target, [3], mask, nn.Identity(), detach_target=False)
    torch.testing.assert_close(empty, torch.zeros(()))
    mask[0, 2] = True
    active = hlm_loss_numerator(predicted, target, [3], mask, nn.Identity(), detach_target=False)
    active.backward()
    assert predicted.grad is not None and predicted.grad[0, 1].abs().sum() > 0
    assert target.grad is not None and target.grad[0, 2].abs().sum() > 0


@pytest.mark.parametrize("group_size", [2, 8])
def test_vq_hlm_group_loss_matches_single_sequences(group_size: int):
    torch.manual_seed(31)
    grouped_quantizer = ConceptQuantizer(8, num_codebooks=2, codebook_size=4)
    reference_quantizer = ConceptQuantizer(8, num_codebooks=2, codebook_size=4)
    reference_quantizer.load_state_dict(grouped_quantizer.state_dict())
    grouped_input = torch.randn(4, group_size, 8, requires_grad=True)
    reference_input = grouped_input.detach().clone().requires_grad_()
    masks = torch.tensor([[index % 3 != 0 for index in range(group_size)] for _ in range(4)])
    masks[1] = False
    grouped_vectors, _ = grouped_quantizer(grouped_input, quantize_only=True)
    grouped_vq, _ = vq_loss(
        grouped_vectors,
        grouped_input,
        masks,
        commitment_cost=0.25,
        chunk_size=4,
        loss_weight=0.7,
        token_weight=torch.tensor(1 / 32),
    )
    reference_vq = torch.zeros(())
    for index in range(group_size):
        reference_vectors, _ = reference_quantizer(reference_input[:, index : index + 1], quantize_only=True)
        component, _ = vq_loss(
            reference_vectors,
            reference_input[:, index : index + 1],
            masks[:, index : index + 1],
            commitment_cost=0.25,
            chunk_size=4,
            loss_weight=0.7,
            token_weight=torch.tensor(1 / 32),
        )
        reference_vq = reference_vq + component
    torch.testing.assert_close(grouped_vq, reference_vq)
    grouped_vq.backward()
    reference_vq.backward()
    torch.testing.assert_close(grouped_input.grad, reference_input.grad)
    for grouped_param, reference_param in zip(
        grouped_quantizer.parameters(), reference_quantizer.parameters(), strict=True
    ):
        torch.testing.assert_close(grouped_param.grad, reference_param.grad)

    grouped_predicted = torch.randn(group_size, 1, 4, 8, requires_grad=True)
    reference_predicted = grouped_predicted.detach().clone().requires_grad_()
    targets = [torch.randn(1, 4, 8) for _ in range(group_size)]
    lengths = [[2, 2] if index % 2 == 0 else [3, 1] for index in range(group_size)]
    valid = [masks[:, index].unsqueeze(0) for index in range(group_size)]
    grouped_hlm, _ = hlm_loss(
        list(grouped_predicted),
        targets,
        lengths,
        valid,
        nn.RMSNorm(8, elementwise_affine=False),
        detach_target=True,
        chunk_size=4,
        loss_weight=1.3,
        token_weight=torch.tensor(1 / 32),
    )
    reference_hlm = torch.zeros(())
    for index in range(group_size):
        component, _ = hlm_loss(
            [reference_predicted[index]],
            [targets[index]],
            [lengths[index]],
            [valid[index]],
            nn.RMSNorm(8, elementwise_affine=False),
            detach_target=True,
            chunk_size=4,
            loss_weight=1.3,
            token_weight=torch.tensor(1 / 32),
        )
        reference_hlm = reference_hlm + component
    torch.testing.assert_close(grouped_hlm, reference_hlm)
    grouped_hlm.backward()
    reference_hlm.backward()
    torch.testing.assert_close(grouped_predicted.grad, reference_predicted.grad)


@pytest.mark.parametrize("group_size", [1, 2, 8])
def test_vq_empty_mask_has_finite_zero_loss_and_gradients(group_size):
    x = torch.randn(3, group_size, 4, requires_grad=True)
    quantized = torch.randn_like(x, requires_grad=True)
    mask = torch.zeros(3, group_size, dtype=torch.bool)
    loss, numerator = vq_loss(
        quantized, x, mask, commitment_cost=0.25, chunk_size=4, loss_weight=1.0, token_weight=torch.tensor(1 / 37)
    )
    assert loss.item() == numerator.item() == 0
    loss.backward()
    torch.testing.assert_close(x.grad, torch.zeros_like(x))
    torch.testing.assert_close(quantized.grad, torch.zeros_like(quantized))


def test_concept_losses_share_calibrated_token_denominator_across_accumulation():
    from xtuner.v1.loss.utils import global_token_loss_weight

    lengths = (2, 5, 3)
    total = sum(lengths)
    components = [torch.randn(n, 1, 4, requires_grad=True) for n in lengths]
    targets = [torch.randn_like(x) for x in components]
    sums = []
    for x, target in zip(components, targets):
        valid = torch.ones(x.shape[:2], dtype=torch.bool)
        weight = global_token_loss_weight(torch.full(valid.shape, 1 / total), valid)
        loss, _ = vq_loss(target, x, valid, commitment_cost=0.25, chunk_size=4, loss_weight=0.7, token_weight=weight)
        sums.append(loss)
    actual = sum(sums)
    expected = sum(
        ((target - x.detach()).square().mean(-1).sum() + 0.25 * (target.detach() - x).square().mean(-1).sum())
        for x, target in zip(components, targets)
    ) * (4 * 0.7 / total)
    torch.testing.assert_close(actual, expected)
    actual_grads = torch.autograd.grad(actual, components, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, components)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)
