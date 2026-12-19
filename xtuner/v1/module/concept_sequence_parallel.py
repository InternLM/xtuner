"""Chunk-aligned token/concept transforms on local sequence-parallel shards."""

from itertools import accumulate
from typing import Literal

import torch
import torch.distributed.nn.functional as distF
from torch import Tensor
from torch.distributed.device_mesh import DeviceMesh

from xtuner.v1.module.concept_sequence import merge_chunks


def merge_local_chunks(
    hidden: Tensor,
    doc_lengths: list[int],
    chunk_size: int,
    mesh: DeviceMesh,
    method: Literal["meanpooling", "first", "last"],
) -> tuple[Tensor, list[int]]:
    """Pool aligned local tokens without gathering the global activation.

    Args:
        hidden (Tensor): Equal contiguous token shard.
        doc_lengths (list[int]): Global, chunk-aligned document lengths, including padding.
        chunk_size (int): Tokens per concept.
        mesh (DeviceMesh): Sequence-parallel mesh.
        method (Literal["meanpooling", "first", "last"]): Pooling method.

    Returns:
        tuple[Tensor, list[int]]: Local concepts and global concept lengths.
    """
    if chunk_size <= 0 or hidden.shape[1] % chunk_size or any(n % chunk_size for n in doc_lengths):
        raise ValueError("Local concept conversion requires chunk-aligned shards and documents")
    if sum(doc_lengths) != hidden.shape[1] * mesh.size():
        raise ValueError("Document lengths must cover the equal SP shards")
    pooled, _ = merge_chunks(hidden, [hidden.shape[1]], chunk_size, method)
    return pooled, [n // chunk_size for n in doc_lengths]


def expand_local_concepts(
    concepts: Tensor,
    doc_lengths: list[int],
    chunk_size: int,
    mesh: DeviceMesh,
    shift_feature: bool,
) -> Tensor:
    """Expand a concept shard, exchanging only one boundary concept per rank.

    Args:
        concepts (Tensor): Equal contiguous concept shard.
        doc_lengths (list[int]): Global chunk-aligned token lengths, including padding.
        chunk_size (int): Tokens per concept.
        mesh (DeviceMesh): Sequence-parallel mesh.
        shift_feature (bool): Shift each document by chunk_size minus one tokens.

    Returns:
        Tensor: Local expanded token shard; document starts remain zero after shifting.
    """
    local_tokens = concepts.shape[1] * chunk_size
    if chunk_size <= 0 or any(n % chunk_size for n in doc_lengths):
        raise ValueError("Local concept expansion requires chunk-aligned documents")
    if sum(doc_lengths) != local_tokens * mesh.size():
        raise ValueError("Document lengths must cover the equal SP shards")
    repeated = concepts.repeat_interleave(chunk_size, dim=1)
    if not shift_feature or chunk_size == 1:
        return repeated
    shift = chunk_size - 1
    rank = mesh.get_local_rank()
    if mesh.size() > 1:
        boundaries = distF.all_gather(concepts[:, -1:].contiguous(), group=mesh.get_group())
        # Rank zero also consumes the collective result (with zero upstream grad)
        # so all ranks participate in the differentiable collective's backward.
        previous = boundaries[(rank - 1) % mesh.size()]
    else:
        previous = concepts[:, -1:]
    expanded = torch.cat((previous.expand(-1, shift, -1), repeated[:, :-shift]), dim=1)
    start = rank * local_tokens
    mask = torch.ones((1, local_tokens, 1), device=concepts.device, dtype=torch.bool)
    for boundary in (0, *accumulate(doc_lengths[:-1])):
        lo, hi = max(0, boundary - start), min(local_tokens, boundary + shift - start)
        if lo < hi:
            mask[:, lo:hi] = False
    return expanded.masked_fill(~mask, 0)
