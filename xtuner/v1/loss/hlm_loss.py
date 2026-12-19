# Copyright (c) OpenMMLab. All rights reserved.
"""Next-concept prediction objective for ConceptLM."""

from collections.abc import Sequence

import torch.nn.functional as F
from torch import Tensor, nn

from xtuner.v1.module.concept.sequence import shift_concepts_left, successor_mask

from .utils import reduce_weighted_concept_loss


def hlm_loss_numerator(
    predicted: Tensor,
    target: Tensor,
    concept_lengths: list[int],
    valid_concepts: Tensor,
    prediction_norm: nn.Module,
    *,
    detach_target: bool,
) -> Tensor:
    """Sum valid next-concept MSE without crossing packed document
    boundaries."""

    successor = shift_concepts_left(target, concept_lengths)
    if detach_target:
        successor = successor.detach()
    mask = successor_mask(concept_lengths, predicted.shape[0], predicted.device)
    mask &= shift_concepts_left(valid_concepts, concept_lengths)
    per_concept = F.mse_loss(prediction_norm(predicted).float(), successor.float(), reduction="none").mean(dim=-1)
    return per_concept.masked_select(mask).sum()


def hlm_loss(
    predicted: Sequence[Tensor],
    targets: Sequence[Tensor],
    concept_lengths: Sequence[list[int]],
    valid_concepts: Sequence[Tensor],
    prediction_norm: nn.Module,
    *,
    detach_target: bool,
    chunk_size: int,
    loss_weight: float,
    token_weight: Tensor,
) -> tuple[Tensor, Tensor]:
    """Evaluate a group of packed sequences and reduce one scalar per rank."""

    if not predicted or not (len(predicted) == len(targets) == len(concept_lengths) == len(valid_concepts)):
        raise ValueError("HLM inputs must be nonempty sequences of equal length")
    numerator = predicted[0].new_zeros((), dtype=token_weight.dtype)
    for pred, target, lengths, mask in zip(predicted, targets, concept_lengths, valid_concepts, strict=True):
        numerator = numerator + hlm_loss_numerator(
            pred, target, lengths, mask, prediction_norm, detach_target=detach_target
        )
    loss = reduce_weighted_concept_loss(
        numerator, chunk_size=chunk_size, loss_weight=loss_weight, token_weight=token_weight
    )
    return loss, numerator
