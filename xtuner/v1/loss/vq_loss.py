# Copyright (c) OpenMMLab. All rights reserved.
"""VQ objective for the ConceptLM concept stream."""

import torch
import torch.nn.functional as F
from torch import Tensor

from .utils import reduce_weighted_concept_loss


def vq_loss_stats(
    quantized: Tensor, concept_hidden: Tensor, concept_mask: Tensor | None, commitment_cost: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Return the per-concept VQ sum, valid count and local mean.

    The codebook and commitment terms retain their separate stop-gradient paths.
    This local mean remains part of ``ConceptQuantizer``'s public result for
    callers such as dense ConceptLM; NCP MoE trains from the numerator.
    """

    per_concept = F.mse_loss(quantized.float(), concept_hidden.detach().float(), reduction="none").mean(dim=-1)
    per_concept = per_concept + commitment_cost * F.mse_loss(
        quantized.detach().float(), concept_hidden.float(), reduction="none"
    ).mean(dim=-1)
    if concept_mask is None:
        numerator = per_concept.sum()
        count = concept_hidden.new_tensor(per_concept.numel(), dtype=torch.float32)
    else:
        if concept_mask.dtype != torch.bool or concept_mask.shape != per_concept.shape:
            raise ValueError("concept_mask must be a bool tensor shaped [concept_seq, batch]")
        numerator = per_concept.masked_select(concept_mask).sum()
        count = concept_mask.sum().to(dtype=torch.float32)
    return numerator, count, numerator / count.clamp_min(1.0)


def vq_loss(
    quantized: Tensor,
    concept_hidden: Tensor,
    concept_mask: Tensor,
    *,
    commitment_cost: float,
    chunk_size: int,
    loss_weight: float,
    token_weight: Tensor,
) -> tuple[Tensor, Tensor]:
    """Evaluate quantized concepts and sum the weighted loss across ranks."""

    numerator, _, _ = vq_loss_stats(quantized, concept_hidden, concept_mask, commitment_cost)
    loss = reduce_weighted_concept_loss(
        numerator, chunk_size=chunk_size, loss_weight=loss_weight, token_weight=token_weight
    )
    return loss, numerator
