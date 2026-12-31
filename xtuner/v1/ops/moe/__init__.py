from __future__ import annotations

import os
from typing import assert_never

import torch

from xtuner.v1.ops.base import (
    GroupGemmBackendName,
    MoEPermuteBackendName,
    resolve_device_type,
    use_hf_oracle,
)

from .fp8_group_gemm import (
    ADAPTIVE_GEMM_DEP,
    ADAPTIVE_GEMM_FP8_GROUP_GEMM,
    DEEP_GEMM_FP8_GROUP_GEMM,
    TORCH_FP8_GROUP_GEMM,
    AdaptiveGemmFloat8GroupGemmOp,
    DeepGemmFloat8GroupGemmOp,
    TorchFloat8BlockGroupGemmOp,
    resolve_fp8_group_gemm_op,
)
from .group_gemm import (
    CUTLASS_GROUP_GEMM,
    NPU_GROUP_GEMM,
    TORCH_GROUP_GEMM,
    TRITON_GROUP_GEMM,
    CutlassGroupGemmOp,
    NPUGroupGemmOp,
    TorchGroupGemmOp,
    TritonGroupGemmOp,
)
from .permute import (
    CUDA_GROUPED_GEMM_PERMUTE,
    NPU_MOE_PERMUTE,
    TORCH_MOE_PERMUTE,
    CudaGroupedGemmPermuteOp,
    NPUMoEPermuteOp,
    TorchMoEPermuteOp,
)
from .protocol import (
    GROUPED_GEMM_BACKEND_DEP,
    Float8GroupGemmOp,
    GroupGemmOp,
    GroupGemmProtocol,
    MoEPermuteHandle,
    MoEPermuteOp,
    MoePermuteProtocol,
    MoeUnpermuteProtocol,
    permuted_rows_of,
    routing_weights_by_row,
)


_GROUPED_GEMM_EXT = GROUPED_GEMM_BACKEND_DEP


def resolve_moe_permute_op(
    backend: MoEPermuteBackendName | MoEPermuteOp = "auto",
    *,
    device: str | torch.device | None = "auto",
    respect_hf_oracle: bool = True,
) -> MoEPermuteOp:
    dev = resolve_device_type(device)
    hf_oracle = respect_hf_oracle and use_hf_oracle()
    if not isinstance(backend, str):
        backend.require_available(dev)
        return backend.oracle_op() if hf_oracle else backend
    if hf_oracle:
        return TORCH_MOE_PERMUTE
    match backend:
        case "torch":
            return TORCH_MOE_PERMUTE
        case "cuda_grouped_gemm":
            CUDA_GROUPED_GEMM_PERMUTE.require_available(dev)
            return CUDA_GROUPED_GEMM_PERMUTE
        case "npu":
            NPU_MOE_PERMUTE.require_available(dev)
            return NPU_MOE_PERMUTE
        case "auto":
            if dev == "cuda" and CUDA_GROUPED_GEMM_PERMUTE.is_available(dev):
                return CUDA_GROUPED_GEMM_PERMUTE
            if dev == "npu" and NPU_MOE_PERMUTE.is_available(dev):
                return NPU_MOE_PERMUTE
            return TORCH_MOE_PERMUTE
        case _:
            assert_never(backend)


def resolve_group_gemm_op(
    backend: GroupGemmBackendName | GroupGemmOp = "auto",
    *,
    device: str | torch.device | None = "auto",
    respect_hf_oracle: bool = True,
) -> GroupGemmOp:
    dev = resolve_device_type(device)
    hf_oracle = respect_hf_oracle and use_hf_oracle()
    if not isinstance(backend, str):
        backend.require_available(dev)
        return backend.oracle_op() if hf_oracle else backend
    if hf_oracle and backend not in ("adaptive_gemm", "deep_gemm"):
        return TORCH_GROUP_GEMM
    match backend:
        case "torch":
            return TORCH_GROUP_GEMM
        case "triton":
            TRITON_GROUP_GEMM.require_available(dev)
            return TRITON_GROUP_GEMM
        case "cutlass":
            CUTLASS_GROUP_GEMM.require_available(dev)
            return CUTLASS_GROUP_GEMM
        case "npu":
            NPU_GROUP_GEMM.require_available(dev)
            return NPU_GROUP_GEMM
        case "adaptive_gemm" | "deep_gemm":
            raise RuntimeError(
                f"BF16 GroupedLinear does not support FP8/Stage-3 backend {backend!r}; "
                "use resolve_fp8_group_gemm_op for TileWiseFloat8GroupedLinear or choose "
                "'auto', 'torch', 'triton', 'cutlass', or 'npu'."
            )
        case "auto":
            # XTUNER_USE_CUTLASS_GROUP_GEMM 仅在 auto 分支实时读取
            if dev == "cuda":
                if os.getenv("XTUNER_USE_CUTLASS_GROUP_GEMM", "0") == "1" and CUTLASS_GROUP_GEMM.is_available(dev):
                    return CUTLASS_GROUP_GEMM
                if TRITON_GROUP_GEMM.is_available(dev):
                    if not torch.compiler.is_compiling():
                        from .cuda.triton_kernels import warmup_triton_kernels

                        warmup_triton_kernels()
                    return TRITON_GROUP_GEMM
            if dev == "npu" and NPU_GROUP_GEMM.is_available(dev):
                return NPU_GROUP_GEMM
            return TORCH_GROUP_GEMM
        case _:
            assert_never(backend)


class _LegacyAutoPermute:
    """Legacy `permute` proxy for external callers of
    `xtuner.v1.ops.permute`."""

    @property
    def __name__(self) -> str:
        dev = resolve_device_type(None)
        if dev == "npu":
            return "npu_token_permute"
        if dev == "cuda" and not use_hf_oracle() and _GROUPED_GEMM_EXT.is_available():
            return "cuda_token_permute"
        return "cpu_permute" if dev == "cpu" else "cuda_token_permute_torch"

    def __call__(
        self,
        input_act: torch.Tensor,
        indices: torch.Tensor,
        num_topK: int | None = None,
        num_out_tokens: int | None = None,
        num_negative_one_in_indices: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from .cuda.permute_unpermute import cuda_token_permute, cuda_token_permute_torch

        in_dev = input_act.device.type
        if in_dev == "npu":
            from .npu.permute_unpermute import npu_token_permute

            return npu_token_permute(input_act, indices)
        if in_dev == "cuda" and self.__name__ == "cuda_token_permute":
            return cuda_token_permute(
                input_act,
                indices,
                num_topK,
                num_out_tokens or 0,
                num_negative_one_in_indices or 0,
            )
        # 纯 torch 路径（CPU / grouped_gemm 缺失回退）：仅在显式传入丢弃统计时走 TORCH_MOE_PERMUTE，避免 .item() 断图
        if num_out_tokens is not None or num_negative_one_in_indices is not None:
            px, _, rm = TORCH_MOE_PERMUTE.permute(
                input_act,
                indices,
                num_out_tokens=num_out_tokens,
                num_negative_one_in_indices=num_negative_one_in_indices,
            )
            return px, rm
        return cuda_token_permute_torch(input_act, indices, num_topK=None)


permute = _LegacyAutoPermute()


def unpermute(
    input_act: torch.Tensor, row_id_map: torch.Tensor | None, probs: torch.Tensor | None = None
) -> torch.Tensor:
    from .cuda.permute_unpermute import cuda_token_unpermute, cuda_token_unpermute_torch

    in_dev = input_act.device.type
    if in_dev == "npu":
        from .npu.permute_unpermute import npu_token_unpermute

        if row_id_map is None:
            raise ValueError("NPU unpermute requires row_id_map")
        return npu_token_unpermute(input_act, row_id_map, probs)
    if (
        in_dev == "cuda"
        and permute.__name__ == "cuda_token_permute"
        and row_id_map is not None
        and input_act.shape[0] > 0
    ):
        return cuda_token_unpermute(input_act, row_id_map, probs)
    if row_id_map is None:
        num_tokens = probs.size(0) if probs is not None else 0
        return input_act.new_zeros((num_tokens, input_act.size(-1))) + input_act.sum() * 0
    return cuda_token_unpermute_torch(input_act, row_id_map, probs)


def group_gemm(x: torch.Tensor, weights: torch.Tensor, split_sizes: torch.Tensor) -> torch.Tensor:
    return resolve_group_gemm_op("auto", device=x.device.type)(x, weights, split_sizes)


def get_group_gemm() -> GroupGemmProtocol:
    return group_gemm


def get_token_permute() -> MoePermuteProtocol:
    return permute  # type: ignore[return-value]


def get_token_unpermute() -> MoeUnpermuteProtocol:
    return unpermute  # type: ignore[return-value]


__all__ = [
    "ADAPTIVE_GEMM_DEP",
    "MoEPermuteHandle",
    "MoEPermuteOp",
    "GroupGemmOp",
    "Float8GroupGemmOp",
    "TorchMoEPermuteOp",
    "CudaGroupedGemmPermuteOp",
    "NPUMoEPermuteOp",
    "TorchGroupGemmOp",
    "TritonGroupGemmOp",
    "CutlassGroupGemmOp",
    "NPUGroupGemmOp",
    "TorchFloat8BlockGroupGemmOp",
    "AdaptiveGemmFloat8GroupGemmOp",
    "DeepGemmFloat8GroupGemmOp",
    "TORCH_MOE_PERMUTE",
    "CUDA_GROUPED_GEMM_PERMUTE",
    "NPU_MOE_PERMUTE",
    "TORCH_GROUP_GEMM",
    "TRITON_GROUP_GEMM",
    "CUTLASS_GROUP_GEMM",
    "NPU_GROUP_GEMM",
    "TORCH_FP8_GROUP_GEMM",
    "ADAPTIVE_GEMM_FP8_GROUP_GEMM",
    "DEEP_GEMM_FP8_GROUP_GEMM",
    "resolve_moe_permute_op",
    "resolve_group_gemm_op",
    "resolve_fp8_group_gemm_op",
    "permute",
    "permuted_rows_of",
    "routing_weights_by_row",
    "unpermute",
    "group_gemm",
    "get_token_permute",
    "get_token_unpermute",
    "get_group_gemm",
]
