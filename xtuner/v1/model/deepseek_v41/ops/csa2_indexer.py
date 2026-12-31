# Copyright (c) OpenMMLab. All rights reserved.
"""L2 DeepSeek-V4.1 CSA² indexer MQA scoring contract (bound to
``OpBackendConfig.sparse_indexer``)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar, assert_never

import torch
import torch.nn.functional as F
from torch import Tensor

from xtuner.v1.ops.base import OpBackend, OptionalDep, SparseIndexerBackendName, use_hf_oracle


_TRITON_DEP = OptionalDep("triton", install_hint="pip install triton")
_VALID_INDEXER_HEADS = (16, 32, 64)
_VALID_INDEXER_DIMS = (64, 128)
_triton_bf16_mqa_logits_impl: Callable[..., Tensor] | None = None


def resolve_triton_bf16_mqa_logits() -> Callable[..., Tensor]:
    """Pre-warm and cache the Triton ``bf16_mqa_logits`` launcher outside
    ``torch.compile``."""
    global _triton_bf16_mqa_logits_impl
    _TRITON_DEP.require()
    if _triton_bf16_mqa_logits_impl is not None:
        return _triton_bf16_mqa_logits_impl
    if torch.compiler.is_compiling():
        raise RuntimeError(
            "TritonCSA2IndexerScoreOp was accessed cold inside torch.compile(fullgraph=True). "
            "Call `TRITON_CSA2_INDEXER_SCORE.require_available('cuda')` outside compiled forward."
        )
    from . import _csa2_indexer_triton

    _triton_bf16_mqa_logits_impl = _csa2_indexer_triton.bf16_mqa_logits
    return _triton_bf16_mqa_logits_impl


def _fused_head_sum(per_head: Tensor) -> Tensor:
    groups = per_head.split(8, dim=2)
    lanes = torch.zeros_like(groups[0][:, :, ::2], dtype=torch.float32)
    for offset in (0, 1):
        for group in groups:
            lanes.add_(group[:, :, offset::2])
    a, b, c, d = lanes.unbind(dim=2)
    return ((a + c) + (b + d)).to(per_head.dtype)


def _reference_indexer_scores(
    queries: Tensor,
    keys: Tensor,
    weights: Tensor,
    allowed: Tensor,
    *,
    match_fused_indexer: bool = False,
) -> Tensor:
    fused = (
        match_fused_indexer
        and queries.dtype == keys.dtype == weights.dtype == torch.bfloat16
        and queries.size(2) in (8, 16, 32, 64)
    )
    width = keys.size(1)
    if fused and width % 128:
        keys = F.pad(keys, (0, 0, 0, -width % 128))
    scores = torch.einsum("bshd,btd->bsht", queries, keys)
    if keys.size(1) != width:
        scores = scores[..., :width]
    scores = scores.relu() * weights.unsqueeze(-1)
    scores = _fused_head_sum(scores) if fused else scores.sum(dim=2)
    return scores.masked_fill(~allowed, float("-inf"))


class CSA2IndexerScoreOp(OpBackend, ABC):
    """L2 DeepSeek-V4.1 CSA² MQA logits scorer contract (bound to
    ``OpBackendConfig.sparse_indexer``)."""

    supports_fullgraph_compile: ClassVar[bool] = False
    is_non_differentiable_selection: ClassVar[bool] = True

    @abstractmethod
    def oracle_op(self) -> CSA2IndexerScoreOp: ...

    @abstractmethod
    def can_score(
        self, queries: Tensor, keys: Tensor, weights: Tensor, *, match_fused_indexer: bool = False
    ) -> bool: ...

    @abstractmethod
    def preferred_query_tile(self, key_width: int) -> int: ...

    @abstractmethod
    def __call__(
        self,
        queries: Tensor,  # [1, Q, H, D]
        keys: Tensor,  # [1, K, D]
        weights: Tensor,  # [1, Q, H]
        *,
        visible_rel: Tensor,  # [Q] int32/int64, relative to key_begin
        doc_valid: Tensor | None = None,  # [1, K] or [K] bool
        candidates: Tensor | None = None,  # [Q, num_blocks] bool (document-local blocks)
        candidate_block_size: int = 8,
        match_fused_indexer: bool = False,
    ) -> Tensor: ...  # [1, Q, K], -inf where masked


class TorchCSA2IndexerScoreOp(CSA2IndexerScoreOp):
    """Pure PyTorch CSA² indexer scorer (oracle backend)."""

    name = "torch_csa2_indexer_score"

    def oracle_op(self) -> TorchCSA2IndexerScoreOp:
        return self

    def can_score(self, queries: Tensor, keys: Tensor, weights: Tensor, *, match_fused_indexer: bool = False) -> bool:
        del queries, keys, weights, match_fused_indexer
        return True

    def preferred_query_tile(self, key_width: int) -> int:
        return max(128, 1024 * 1024 // max(key_width, 1))

    def __call__(
        self,
        queries: Tensor,
        keys: Tensor,
        weights: Tensor,
        *,
        visible_rel: Tensor,
        doc_valid: Tensor | None = None,
        candidates: Tensor | None = None,
        candidate_block_size: int = 8,
        match_fused_indexer: bool = False,
    ) -> Tensor:
        n_q, n_k = queries.shape[1], keys.shape[1]
        if n_q == 0 or n_k == 0:
            return torch.empty((1, n_q, n_k), dtype=queries.dtype, device=queries.device)
        offs_k = torch.arange(n_k, device=queries.device)
        allowed = offs_k.unsqueeze(0) < visible_rel.reshape(-1).unsqueeze(1)
        if doc_valid is not None:
            allowed = allowed & doc_valid.reshape(1, n_k).to(torch.bool)
        if candidates is not None:
            cand_blocks = offs_k // candidate_block_size
            num_blocks = candidates.shape[1]
            in_range = cand_blocks < num_blocks
            if num_blocks > 0:
                safe_cb = cand_blocks.clamp(max=num_blocks - 1)
                cand_mask = torch.where(
                    in_range.unsqueeze(0), candidates[:, safe_cb].to(torch.bool), torch.zeros_like(allowed)
                )
            else:
                cand_mask = torch.zeros_like(allowed)
            allowed = allowed & cand_mask
        return _reference_indexer_scores(queries, keys, weights, allowed, match_fused_indexer=match_fused_indexer)


TORCH_CSA2_INDEXER_SCORE = TorchCSA2IndexerScoreOp()


class TritonCSA2IndexerScoreOp(CSA2IndexerScoreOp):
    """Single-pass fused Triton ``bf16_mqa_logits`` scorer with live oracle
    fallback."""

    name = "triton_csa2_indexer_score"

    def is_available(self, device: str = "cuda") -> bool:
        return str(device).split(":", 1)[0] == "cuda" and _TRITON_DEP.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if str(device).split(":", 1)[0] != "cuda":
            raise RuntimeError(f"TritonCSA2IndexerScoreOp requires cuda, got {device!r}")
        resolve_triton_bf16_mqa_logits()

    def oracle_op(self) -> TorchCSA2IndexerScoreOp:
        return TORCH_CSA2_INDEXER_SCORE

    def can_score(self, queries: Tensor, keys: Tensor, weights: Tensor, *, match_fused_indexer: bool = False) -> bool:
        if match_fused_indexer or use_hf_oracle():
            return False
        if not _TRITON_DEP.is_available():
            return False
        if not (queries.is_cuda and keys.is_cuda and weights.is_cuda):
            return False
        if not (queries.device == keys.device == weights.device):
            return False
        # 重入 AC 会把跨层 index_keys 标为 requires_grad=True；_csa2_select_indices 处于 no_grad 下仍允许打分。
        if torch.is_grad_enabled() and (queries.requires_grad or keys.requires_grad or weights.requires_grad):
            return False
        if not (queries.dtype == keys.dtype == weights.dtype == torch.bfloat16):
            return False
        if queries.ndim != 4 or keys.ndim != 3 or weights.ndim != 3:
            return False
        if not (queries.shape[0] == keys.shape[0] == weights.shape[0] == 1):
            return False
        _, n_q, n_h, d_head = queries.shape
        if weights.shape[1] != n_q or weights.shape[2] != n_h or keys.shape[2] != d_head:
            return False
        return n_h in _VALID_INDEXER_HEADS and d_head in _VALID_INDEXER_DIMS

    def preferred_query_tile(self, key_width: int) -> int:
        return max(256, min(1024, 32 * 1024 * 1024 // max(key_width, 1)))

    def __call__(
        self,
        queries: Tensor,
        keys: Tensor,
        weights: Tensor,
        *,
        visible_rel: Tensor,
        doc_valid: Tensor | None = None,
        candidates: Tensor | None = None,
        candidate_block_size: int = 8,
        match_fused_indexer: bool = False,
    ) -> Tensor:
        if not self.can_score(queries, keys, weights, match_fused_indexer=match_fused_indexer):
            return TORCH_CSA2_INDEXER_SCORE(
                queries,
                keys,
                weights,
                visible_rel=visible_rel,
                doc_valid=doc_valid,
                candidates=candidates,
                candidate_block_size=candidate_block_size,
                match_fused_indexer=match_fused_indexer,
            )
        impl = _triton_bf16_mqa_logits_impl or resolve_triton_bf16_mqa_logits()
        return impl(
            queries,
            keys,
            weights,
            visible_rel,
            doc_valid=doc_valid,
            candidates=candidates,
            candidate_block_size=candidate_block_size,
        )


TRITON_CSA2_INDEXER_SCORE = TritonCSA2IndexerScoreOp()


def resolve_csa2_indexer_score_op(
    backend: SparseIndexerBackendName | CSA2IndexerScoreOp = "auto",
    *,
    device: str = "cuda",
    respect_hf_oracle: bool = True,
) -> CSA2IndexerScoreOp:
    """Static ``match`` resolver bound to ``OpBackendConfig.sparse_indexer``
    (Stage 3 reserved names fail fast)."""
    hf_oracle = respect_hf_oracle and use_hf_oracle()
    if not isinstance(backend, str):
        backend.require_available(device)
        return backend.oracle_op() if hf_oracle else backend
    if hf_oracle:
        return TORCH_CSA2_INDEXER_SCORE
    match backend:
        case "torch":
            return TORCH_CSA2_INDEXER_SCORE
        case "triton":
            TRITON_CSA2_INDEXER_SCORE.require_available(device)
            return TRITON_CSA2_INDEXER_SCORE
        case "auto":
            if device == "cuda" and TRITON_CSA2_INDEXER_SCORE.is_available(device):
                return TRITON_CSA2_INDEXER_SCORE
            return TORCH_CSA2_INDEXER_SCORE
        case "tilelang" | "deep_gemm_fp8" | "cute_dsl" | "tilelang_deepselect":
            raise NotImplementedError(
                f"CSA² sparse_indexer backend {backend!r} is reserved for Stage 3 block-sparse kernels; "
                "use 'auto', 'triton', or 'torch'."
            )
        case _ as unreachable:
            assert_never(unreachable)
