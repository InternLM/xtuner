from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TypedDict

import torch

from xtuner.v1.ops_core.base import OpBackend


class AttnOpOutputs(TypedDict):
    # 必填三键 TypedDict：避免 optional-key 在 torch.compile(fullgraph=True) 下报错
    raw_output: torch.Tensor
    softmax_lse: torch.Tensor | None
    attn_logits: torch.Tensor | None


def _doc_ids_from_cu_seqlens(cu_seqlens: torch.Tensor, total_tokens: int) -> torch.Tensor:
    """Vectorized, compile-safe document IDs for packed tokens (1D `[total_tokens]`)."""
    pos = torch.arange(total_tokens, device=cu_seqlens.device)
    # 对完整 cu_seqlens 计数减 1（首项为 0）等价于 searchsorted(cu_seqlens[1:-1], right=True)，
    # 且避免负索引切片 1:-1 在动态维下将 size(0) 特化为常量 2 触发 ConstraintViolationError。
    cu = cu_seqlens.to(device=pos.device, dtype=pos.dtype).unsqueeze(1)
    return (pos.unsqueeze(0) >= cu).sum(dim=0) - 1


def _as_seqlen_tensor(value: int | torch.Tensor) -> torch.Tensor:
    if isinstance(value, int):
        return torch.tensor(value, dtype=torch.int32, device="cpu")
    return value if value.dtype in (torch.int32, torch.int64) else value.to(torch.int32)


class AttnOp(OpBackend, ABC):
    @abstractmethod
    def oracle_op(self) -> AttnOp: ...

    @abstractmethod
    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int | torch.Tensor,
        max_seqlen_k: int | torch.Tensor,
        softmax_scale: float | None = None,
        window_size: tuple[int, int] = (-1, -1),
        dropout_p: float = 0.0,
        causal: bool = True,
        deterministic: bool = False,
        s_aux: torch.Tensor | None = None,
        cu_seqlens_q_cpu: torch.Tensor | None = None,
    ) -> AttnOpOutputs: ...
