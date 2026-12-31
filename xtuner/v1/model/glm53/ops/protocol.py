# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal, Protocol

import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.ops.base import OpBackend


KPoolIndexerBackend = Literal[
    "torch", "tilelang", "tilelang_deepselect", "tilelang_cooperative", "lmdeploy_fp8", "lmdeploy_bf16"
]


class KPoolTopKIndicesProtocol(Protocol):
    """Computes GLM-5.3 KPool DSA sparse token indices.

    Returns an ``int32`` tensor of shape ``(seq_len, 1, kpool_output_width(...))`` with ``-1`` padding.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        gate_scores: torch.Tensor,
        weights: torch.Tensor,
        kpool_ape: torch.Tensor,
        seq_ctx: SequenceContext,
        *,
        index_head_dim: int,
        index_topk: int,
        index_kpool: int = 4,
        always_select_tail: bool = True,
        alignment: int = 512,
        query_chunk_size: int | None = None,
        balance_sp: bool = False,
        sp_full_pool_work_ratio: float = 0.5,
    ) -> torch.Tensor: ...


class KPoolOp(OpBackend, ABC):
    """L2 KPool backend contract (``OpBackend`` + callable top-k signature)."""

    @abstractmethod
    def oracle_op(self) -> KPoolOp: ...

    @abstractmethod
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        gate_scores: torch.Tensor,
        weights: torch.Tensor,
        kpool_ape: torch.Tensor,
        seq_ctx: SequenceContext,
        *,
        index_head_dim: int,
        index_topk: int,
        index_kpool: int = 4,
        always_select_tail: bool = True,
        alignment: int = 512,
        query_chunk_size: int | None = None,
        balance_sp: bool = False,
        sp_full_pool_work_ratio: float = 0.5,
    ) -> torch.Tensor: ...


__all__ = ["KPoolIndexerBackend", "KPoolOp", "KPoolTopKIndicesProtocol"]
