from __future__ import annotations

import torch

from .cuda.permute_unpermute import (
    _TRITON_DEP as _UNPERMUTE_TRITON_DEP,
)
from .cuda.permute_unpermute import (
    PermuteMoE_topK,
    cuda_token_unpermute,
    resolve_triton_unpermute_sum,
    try_triton_unpermute_sum_fp32,
)
from .protocol import (
    GROUPED_GEMM_BACKEND_DEP,
    NPU_EXT,
    MoEPermuteHandle,
    MoEPermuteOp,
    permuted_rows_of,
    routing_weights_by_row,
)


__all__ = [
    "CUDA_GROUPED_GEMM_PERMUTE",
    "CudaGroupedGemmPermuteOp",
    "NPU_MOE_PERMUTE",
    "NPUMoEPermuteOp",
    "TORCH_MOE_PERMUTE",
    "TorchMoEPermuteOp",
    "permuted_rows_of",
    "routing_weights_by_row",
]


class TorchMoEPermuteOp(MoEPermuteOp):
    """Reference `MoEPermuteOp` oracle using `[T, K]` `dst -> src` map with
    `-1` EP drop filtering."""

    name = "torch"

    def oracle_op(self) -> TorchMoEPermuteOp:
        return self

    def permute(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        topk_weights: torch.Tensor | None = None,
        num_out_tokens: int | None = None,
        num_negative_one_in_indices: int | None = None,
        expert_ordered_backward: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, MoEPermuteHandle | None]:
        if hidden_states.shape[0] == 0:
            empty_map = torch.empty(0, dtype=torch.long, device=hidden_states.device)
            pw = topk_weights.reshape(-1)[:0] if topk_weights is not None else None
            return hidden_states[:0], pw, empty_map

        topk = topk_ids.shape[-1] if topk_ids.dim() == 2 else 1
        flat_ids = topk_ids.reshape(-1).long()
        # 将 -1 排到末尾再按有效槽位数截断：始终过滤 EP 丢弃槽位，且显式计数时不触发 .item()
        sort_keys = flat_ids.masked_fill(flat_ids < 0, flat_ids.max() + 1)
        order = torch.argsort(sort_keys, stable=True)
        if num_out_tokens is not None:
            n_valid = num_out_tokens
        elif num_negative_one_in_indices is not None:
            n_valid = flat_ids.numel() - num_negative_one_in_indices
        else:
            n_valid = int((flat_ids >= 0).sum().item())
        dst_to_src = order[:n_valid]
        src_rows = dst_to_src // topk
        permuted_x = hidden_states[src_rows] if expert_ordered_backward else hidden_states.index_select(0, src_rows)
        permuted_w = topk_weights.reshape(-1).index_select(0, dst_to_src) if topk_weights is not None else None
        return permuted_x, permuted_w, dst_to_src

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
    ) -> torch.Tensor:
        _ = sum_fp32
        if num_tokens == 0 or row_id_map is None or row_id_map.numel() == 0 or expert_out.size(0) == 0:
            # 空行/0-token 早退同时连接 expert_out 与 probs 的计算图，避免 probs.grad 丢失
            n_rows = 0 if num_tokens == 0 else num_tokens
            out = expert_out.new_zeros((n_rows, expert_out.size(-1))) + expert_out.sum() * 0
            if probs is not None:
                out = out + (probs.sum() * 0).to(expert_out.dtype)
            return out
        slot_to_row = torch.full((num_tokens * topk,), -1, dtype=torch.long, device=expert_out.device)
        arange_rows = torch.arange(expert_out.size(0), device=expert_out.device, dtype=torch.long)
        slot_to_row.scatter_(0, row_id_map.long(), arange_rows[: row_id_map.numel()])
        return _sum_rows_fp32(expert_out, slot_to_row.view(num_tokens, topk), probs, expert_order)


class CudaGroupedGemmPermuteOp(MoEPermuteOp):
    """Thin wrapper over `grouped_gemm` C++ permute/unpermute (`[K, T]` `src ->
    dst` opaque map)."""

    name = "cuda_grouped_gemm"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "cuda" and _GROUPED_GEMM_BACKEND.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise RuntimeError(f"CudaGroupedGemmPermuteOp requires cuda, got {device}")
        _GROUPED_GEMM_BACKEND.require()
        if _UNPERMUTE_TRITON_DEP.is_available():
            resolve_triton_unpermute_sum()

    def oracle_op(self) -> TorchMoEPermuteOp:
        return TORCH_MOE_PERMUTE

    def permute(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        topk_weights: torch.Tensor | None = None,
        num_out_tokens: int | None = None,
        num_negative_one_in_indices: int | None = None,
        expert_ordered_backward: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, MoEPermuteHandle | None]:
        self.require_available(hidden_states.device.type)
        if hidden_states.shape[0] == 0 or topk_ids.numel() == 0:
            empty_map = torch.empty(0, dtype=torch.int32, device=hidden_states.device)
            pw = topk_weights.reshape(-1)[:0] if topk_weights is not None else None
            return hidden_states[:0], pw, empty_map

        if num_negative_one_in_indices is not None:
            num_neg = num_negative_one_in_indices
        elif num_out_tokens is not None:
            num_neg = int(topk_ids.numel()) - num_out_tokens
        else:
            num_neg = int((topk_ids < 0).sum().item())
        num_out = num_out_tokens if num_out_tokens is not None else int(topk_ids.numel()) - num_neg
        if num_out == 0:
            # grouped_gemm 将 num_out_tokens=0 视为不截断，全丢弃批次必须直接短路返回 0 行与全 -1 map
            rm_empty = torch.full((topk_ids.numel(),), -1, dtype=torch.int32, device=hidden_states.device)
            pw = topk_weights.reshape(-1)[:0] if topk_weights is not None else None
            return hidden_states[:0], pw, rm_empty
        if expert_ordered_backward:
            # 参考数值路径：保留 cuda_token_permute_torch 高级索引前反向，同时把 row_id_map 归一为 [K,T] src->dst
            topk = topk_ids.shape[-1] if topk_ids.dim() == 2 else 1
            flat_ids = topk_ids.reshape(-1).long()
            if num_neg == 0:
                selected = torch.argsort(flat_ids, stable=True)[:num_out]
            else:
                sort_keys = flat_ids.masked_fill(flat_ids < 0, flat_ids.max() + 1)
                selected = torch.argsort(sort_keys, stable=True)[:num_out]
            src_rows = selected // topk
            permuted_x = hidden_states[src_rows]
            dst_of_slot = torch.full((flat_ids.numel(),), -1, dtype=torch.int32, device=hidden_states.device)
            dst_of_slot.scatter_(0, selected, torch.arange(num_out, dtype=torch.int32, device=hidden_states.device))
            row_id_map = dst_of_slot.view(-1, topk).t().reshape(-1).contiguous()
            if topk_weights is None:
                return permuted_x, None, row_id_map
            permuted_w = topk_weights.reshape(-1).index_select(0, selected)
            return permuted_x, permuted_w, row_id_map
        permuted_x, row_ids_map = PermuteMoE_topK.apply(hidden_states, topk_ids.to(torch.int32), num_out, num_neg)
        if topk_weights is None:
            return permuted_x, None, row_ids_map

        # k-major w_km[m] 与 grouped_gemm 的 src 顺序一致；row_ids_map[m] 给出目标行号（-1 为丢弃槽位）。
        # 2D weights 需转置为 [K, T] 再展平；1D weights 仅对应 topk=1，顺序与 k-major 展平一致。
        w_km = (topk_weights.t() if topk_weights.dim() == 2 else topk_weights).contiguous().reshape(-1)
        rm = row_ids_map.long()
        if num_neg == 0:
            permuted_w = torch.index_copy(w_km.new_zeros(num_out), 0, rm, w_km)
        else:
            # 用 argsort 静态切掉前 num_neg 个 -1 即得按目标行号升序的源槽位，避免布尔索引触发 nonzero 动态形状。
            dst_to_src_slot = torch.argsort(rm, stable=True)[num_neg:].to(w_km.device)
            permuted_w = w_km.index_select(0, dst_to_src_slot)
        return permuted_x, permuted_w, row_ids_map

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
    ) -> torch.Tensor:
        if num_tokens == 0 or row_id_map is None or row_id_map.numel() == 0 or expert_out.size(0) == 0:
            # 空行/0-token 早退同时连接 expert_out 与 probs，保留 grad_fn
            n_rows = 0 if num_tokens == 0 else num_tokens
            out = expert_out.new_zeros((n_rows, expert_out.size(-1))) + expert_out.sum() * 0
            if probs is not None:
                out = out + (probs.sum() * 0).to(expert_out.dtype)
            return out
        if probs is None:
            if topk == 1 and not sum_fp32 and row_id_map.numel() == num_tokens == expert_out.size(0):
                # topk=1 且无丢弃槽时直接走 UnpermuteMoE_topK，避免 FP32 upcast 与 where 临时张量
                return cuda_token_unpermute(expert_out, row_id_map, None)
            if not expert_order:
                triton_out = try_triton_unpermute_sum_fp32(expert_out, row_id_map, num_tokens, topk, k_major=True)
                if triton_out is not None:
                    return triton_out
            rows = row_id_map.reshape(topk, num_tokens).t()
            return _sum_rows_fp32(expert_out, rows, None, expert_order)
        if not sum_fp32 and not expert_order:
            return cuda_token_unpermute(expert_out, row_id_map, probs)
        rows = row_id_map.reshape(topk, num_tokens).t()
        return _sum_rows_fp32(expert_out, rows, probs, expert_order)


class NPUMoEPermuteOp(MoEPermuteOp):
    """Thin wrapper over `torch_npu` MoE token permute/unpermute."""

    name = "npu"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "npu" and _NPU_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "npu":
            raise RuntimeError(f"NPUMoEPermuteOp requires npu, got {device}")
        _NPU_EXT.require()

    def oracle_op(self) -> TorchMoEPermuteOp:
        return TORCH_MOE_PERMUTE

    def permute(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        topk_weights: torch.Tensor | None = None,
        num_out_tokens: int | None = None,
        num_negative_one_in_indices: int | None = None,
        expert_ordered_backward: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, MoEPermuteHandle | None]:
        _ = (num_out_tokens, num_negative_one_in_indices, expert_ordered_backward)
        self.require_available(hidden_states.device.type)
        from .npu.permute_unpermute import npu_token_permute

        permuted_x, row_id_map = npu_token_permute(hidden_states, topk_ids)
        permuted_w = (
            topk_weights.reshape(-1).index_select(0, row_id_map.long().reshape(-1))
            if topk_weights is not None
            else None
        )
        return permuted_x, permuted_w, row_id_map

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
    ) -> torch.Tensor:
        _ = (num_tokens, topk, sum_fp32, expert_order)
        self.require_available(expert_out.device.type)
        from .npu.permute_unpermute import npu_token_unpermute

        if row_id_map is None:
            raise ValueError("NPUMoEPermuteOp.unpermute requires non-None row_id_map")
        return npu_token_unpermute(expert_out, row_id_map, probs)


TORCH_MOE_PERMUTE = TorchMoEPermuteOp()
CUDA_GROUPED_GEMM_PERMUTE = CudaGroupedGemmPermuteOp()
NPU_MOE_PERMUTE = NPUMoEPermuteOp()
_GROUPED_GEMM_BACKEND = GROUPED_GEMM_BACKEND_DEP
_NPU_EXT = NPU_EXT


def _sum_rows_fp32(
    expert_out: torch.Tensor,
    rows: torch.Tensor,
    probs: torch.Tensor | None,
    expert_order: bool,
) -> torch.Tensor:
    if probs is None and rows.numel() == expert_out.size(0):
        # 无 probs 且槽位数等于有效行数时必无 -1 丢弃槽（任一 -1 都会让有效行数严格小于槽位数），
        # 直接按 token_unpermute_sum_fp32 的固定顺序在 FP32 求和，省去 [T, K, H] 的 torch.where 拷贝。
        if expert_order:
            first, *others = expert_out[rows.long().sort(dim=-1).values].float().unbind(1)
            total = first
            for term in others:
                total = total + term
            return total.to(expert_out.dtype)
        return expert_out[rows.long()].float().sum(dim=1).to(expert_out.dtype)
    # rows: [num_tokens, topk]，-1 表示丢弃槽位
    valid = rows >= 0
    safe_rows = rows.clamp(min=0).long()
    if expert_order:
        perm = safe_rows.sort(dim=-1).indices
        sorted_rows = safe_rows.gather(1, perm)
        sorted_valid = valid.gather(1, perm)
        gathered = torch.where(sorted_valid.unsqueeze(-1), expert_out[sorted_rows].float(), 0.0)
        if probs is not None:
            sorted_p = probs.gather(1, perm).float().unsqueeze(-1)
            gathered = gathered * sorted_p
        first, *others = gathered.unbind(1)
        total = first
        for term in others:
            total = total + term
        return total.to(expert_out.dtype)
    gathered = torch.where(valid.unsqueeze(-1), expert_out[safe_rows].float(), 0.0)
    if probs is not None:
        gathered = gathered * probs.float().unsqueeze(-1)
        first, *others = gathered.unbind(1)
        total = first
        for term in others:
            total = total + term
        return total.to(expert_out.dtype)
    return gathered.sum(dim=1).to(expert_out.dtype)
