from __future__ import annotations

import torch
from torch import Tensor


def permuted_rows_of(expert_ids: Tensor) -> Tensor:
    """The order ``permute`` gives the rows: expert ascending, then the flat
    (token, slot) index.

    Args:
        expert_ids: Expert ids of shape ``[tokens, topk]``, or already flat.

    Returns:
        Tensor: For every row of ``permute``, the flat (token, slot) it comes from.
    """
    return torch.argsort(expert_ids.reshape(-1).long(), stable=True)


def routing_weights_by_row(topk_ids: Tensor, topk_weights: Tensor) -> tuple[Tensor, Tensor]:
    """The routing weight of every row ``permute`` produces, and the row of
    every (token, slot).

    ``permute`` orders the rows by expert and, within an expert, keeps the (token, slot) pairs in
    their order, which ``cuda_token_permute_torch`` spells out as a stable sort of the expert ids.
    The same order gives every row its routing weight; its inverse gives every (token, slot) the row
    that carries it, which is what ``token_unpermute_sum_fp32`` adds. The dispatchers that apply the
    routing weights inside the experts' activation both take both from here, so the order is known
    in one place.

    Args:
        topk_ids: Expert ids of shape ``[tokens, topk]``.
        topk_weights: Routing weights of the same shape.

    Returns:
        tuple[Tensor, Tensor]: ``router_weights`` of shape ``[tokens * topk]``, the weight of each
        row in ``permute``'s order; ``row_of_slot`` of shape ``[tokens * topk]``, its inverse.
    """
    rows_in_order = permuted_rows_of(topk_ids)
    return topk_weights.reshape(-1)[rows_in_order], rows_in_order.argsort()


__all__ = ["permuted_rows_of", "routing_weights_by_row"]
