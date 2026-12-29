from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Protocol, Tuple

import torch

from xtuner.v1.ops_core.base import OpBackend, OptionalDep


GROUPED_GEMM_BACKEND_DEP = OptionalDep(
    "grouped_gemm.backend",
    install_hint="Install grouped_gemm from https://github.com/fanshiqing/grouped_gemm",
)
NPU_EXT = OptionalDep("torch_npu", install_hint="Install Ascend torch_npu matching the PyTorch version")
MINDSPEED_GMM_EXT = OptionalDep(
    "mindspeed.core.fusions.grouped_matmul",
    install_hint="Install MindSpeed for Ascend NPU grouped matmul",
)


class GroupGemmProtocol(Protocol):
    def __call__(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        split_sizes: torch.Tensor,
    ) -> torch.Tensor: ...


class MoePermuteProtocol(Protocol):
    def __call__(
        self,
        input_act: torch.Tensor,
        indices: torch.Tensor,
        num_topK: int | None = None,
        num_out_tokens: int | None = None,
        num_negative_one_in_indices: int | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...


class MoeUnpermuteProtocol(Protocol):
    def __call__(
        self, input_act: torch.Tensor, row_id_map: torch.Tensor, probs: torch.Tensor | None = None
    ) -> torch.Tensor: ...


MoEPermuteHandle = torch.Tensor


class MoEPermuteOp(OpBackend, ABC):
    """L1 MoE token permute/unpermute backend contract."""

    @abstractmethod
    def oracle_op(self) -> MoEPermuteOp: ...

    @abstractmethod
    def permute(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        topk_weights: torch.Tensor | None = None,
        num_out_tokens: int | None = None,
        num_negative_one_in_indices: int | None = None,
        expert_ordered_backward: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, MoEPermuteHandle | None]: ...

    @abstractmethod
    def unpermute(
        self,
        expert_out: torch.Tensor,
        row_id_map: MoEPermuteHandle | None,
        *,
        num_tokens: int,
        topk: int,
        probs: torch.Tensor | None = None,
        sum_fp32: bool = False,
        expert_order: bool = False,
    ) -> torch.Tensor: ...


class GroupGemmOp(OpBackend, ABC):
    """L1 grouped GEMM backend contract."""

    @abstractmethod
    def oracle_op(self) -> GroupGemmOp: ...

    @abstractmethod
    def __call__(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        split_sizes: torch.Tensor,
    ) -> torch.Tensor: ...


class Float8GroupGemmOp(OpBackend, ABC):
    """L1 FP8 `1xB` activation x `BxB` weight grouped GEMM backend contract."""

    @abstractmethod
    def oracle_op(self) -> Float8GroupGemmOp: ...

    @abstractmethod
    def __call__(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        tokens_per_expert: torch.Tensor,
        *,
        block_size: int = 128,
        w_scale: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


def cpu_group_gemm(
    x: torch.Tensor,
    weights: torch.Tensor,
    split_sizes: torch.Tensor,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return torch.matmul(x, weights[0].T)
    outs: list[torch.Tensor] = []
    start = 0
    for size in split_sizes.tolist():
        end = start + int(size)
        outs.append(torch.matmul(x[start:end], weights[len(outs)].T))
        start = end
    return torch.cat(outs, dim=0)


def cpu_permute(
    input_act: torch.Tensor,
    indices: torch.Tensor,
    num_topK: int | None = None,
    num_out_tokens: int | None = None,
    num_negative_one_in_indices: int | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    topk = indices.size(1) if indices.dim() == 2 else 1
    flat = indices.reshape(-1).long()
    keys = flat.clamp(min=0)
    order = torch.argsort(keys, stable=True)
    valid_count = int((flat >= 0).sum().item())
    dst_to_src = order[:valid_count]
    return input_act.index_select(0, dst_to_src // topk), dst_to_src


def cpu_unpermute(
    input_act: torch.Tensor, row_id_map: torch.Tensor | None, probs: torch.Tensor | None = None
) -> torch.Tensor:
    topk = probs.size(1) if probs is not None else 1
    num_tokens = probs.size(0) if probs is not None else input_act.size(0)
    out = torch.zeros((num_tokens * topk, input_act.size(-1)), dtype=torch.float32, device=input_act.device)
    if row_id_map is not None and row_id_map.numel() > 0 and input_act.size(0) > 0:
        out.index_add_(0, row_id_map.long(), input_act.float()[: row_id_map.numel()])
    out = out.view(num_tokens, topk, -1)
    if probs is not None:
        out = out * probs.float().unsqueeze(-1)
    return out.sum(dim=1).to(input_act.dtype)
