# Copyright (c) OpenMMLab. All rights reserved.
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Literal, NamedTuple, Protocol

import torch

from xtuner.v1.data_proto import SequenceContext
from xtuner.v1.ops.base import OpBackend


SparseMLABackend = Literal["torch", "tilelang", "cudnn_dsa", "flash_mla", "flash_mla_cudnn"]
# ``deep_gemm_fp8`` names the runtime dependency and its FP8 MQA score path.
# ``tilelang_deepselect`` keeps TileLang scoring and replaces ``torch.topk`` with DeepSelect.
DSAIndexerBackend = Literal[
    "torch", "tilelang", "cudnn_dsa", "flash_mla", "deep_gemm_fp8", "cute_dsl", "tilelang_deepselect"
]


class SparseMLAOutputs(NamedTuple):
    """SparseMLA op outputs.

    Attributes:
        raw_output: Sparse attention output before GLM-5.2's final value
            projection, shaped ``(seq_len, num_heads, value_dim)``.
        softmax_lse: Natural-log logsumexp of the sparse attention scores,
            shaped ``(seq_len, num_heads)``.
    """

    raw_output: torch.Tensor
    softmax_lse: torch.Tensor


class SparseMLAProtocol(Protocol):
    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        scaling: float | None,
        value_dim: int | None = None,
    ) -> SparseMLAOutputs: ...


class DSATopKIndicesProtocol(Protocol):
    """Computes GLM-5.2 DSA sparse source indices.

    Inputs use logical tensors: ``q`` is shaped ``(bsz, S, Ni, Di)``, ``k`` is
    shaped ``(bsz, T, Di)``, and ``weights`` contain raw gates shaped
    ``(bsz, S, Ni)``. Implementations own the full Indexer score scaling,
    including ``Ni**-0.5`` and ``Di**-0.5``.

    Returns:
        ``torch.int32`` tensor shaped ``(seq_len, kv_group, topk)``. Invalid
        slots are padded with ``-1``. For packed inputs, every valid index stays
        inside its sequence and respects causal order.
    """

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        seq_ctx: SequenceContext,
        *,
        index_head_dim: int,
        index_topk: int,
        query_chunk_size: int | None = None,
    ) -> torch.Tensor: ...


class SparseMLAOp(OpBackend, ABC):
    """L1 SparseMLA backend contract (``OpBackend`` + callable sparse
    attention)."""

    supports_attn_sink: ClassVar[bool] = False

    @abstractmethod
    def oracle_op(self) -> SparseMLAOp: ...

    def is_available(self, device: str = "cuda", *, attn_sink: bool = False) -> bool:
        if attn_sink and not self.supports_attn_sink:
            return False
        return super().is_available(device)

    def require_available(self, device: str = "cuda", *, attn_sink: bool = False) -> None:
        if attn_sink and not self.supports_attn_sink:
            raise RuntimeError(
                f"{type(self).__name__} ({self.name!r}) does not support attn_sink; use 'flash_mla_cudnn' or 'torch'."
            )
        super().require_available(device)

    @abstractmethod
    def __call__(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        scaling: float | None,
        value_dim: int | None = None,
        *,
        attn_sink: torch.Tensor | None = None,
    ) -> SparseMLAOutputs: ...


class DSAIndexerOp(OpBackend, ABC):
    """L1 per-token DSA top-k indexer contract (``OpBackend`` + callable
    indexer)."""

    @abstractmethod
    def oracle_op(self) -> DSAIndexerOp: ...

    @abstractmethod
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        seq_ctx: SequenceContext,
        *,
        index_head_dim: int,
        index_topk: int,
        query_chunk_size: int | None = None,
    ) -> torch.Tensor: ...
