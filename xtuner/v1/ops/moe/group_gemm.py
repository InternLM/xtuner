from __future__ import annotations

import torch
import torch.nn.functional as F

from xtuner.v1.ops.base import OptionalDep

from .protocol import GROUPED_GEMM_BACKEND_DEP, MINDSPEED_GMM_EXT, GroupGemmOp


_TRITON_EXT = OptionalDep("triton", install_hint="pip install triton")
_GROUPED_GEMM_EXT = GROUPED_GEMM_BACKEND_DEP
_MINDSPEED_GMM_EXT = MINDSPEED_GMM_EXT


class TorchGroupGemmOp(GroupGemmOp):
    """Pure-PyTorch GroupGEMM oracle (CPU & CUDA, FP64 gradcheck friendly)."""

    name = "torch"
    # split_sizes.tolist() 会触发主机同步并断开全图捕获，如实声明不支持 fullgraph
    supports_fullgraph_compile = False

    def oracle_op(self) -> TorchGroupGemmOp:
        return self

    def __call__(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        split_sizes: torch.Tensor | list[int] | tuple[int, ...],
    ) -> torch.Tensor:
        if x.shape[0] == 0:
            return torch.matmul(x, weights[0].T)
        outs = []
        start = 0
        sizes = split_sizes.tolist() if isinstance(split_sizes, torch.Tensor) else list(split_sizes)
        for idx, size in enumerate(sizes):
            end = start + int(size)
            outs.append(F.linear(x[start:end], weights[idx]))
            start = end
        return torch.cat(outs, dim=0)


class TritonGroupGemmOp(GroupGemmOp):
    """Thin wrapper over existing Triton `triton_group_gemm` (lazy OptionalDep
    pre-warm)."""

    name = "triton"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "cuda" and _TRITON_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise RuntimeError(f"TritonGroupGemmOp requires cuda, got {device}")
        _TRITON_EXT.require()
        self.warmup()
        from .cuda.group_gemm import triton_group_gemm as _fn  # noqa: F401

    def warmup(self) -> None:
        if not torch.compiler.is_compiling():
            from .cuda.triton_kernels import warmup_triton_kernels

            warmup_triton_kernels()

    def oracle_op(self) -> TorchGroupGemmOp:
        return TORCH_GROUP_GEMM

    def __call__(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        split_sizes: torch.Tensor,
    ) -> torch.Tensor:
        self.require_available(x.device.type)
        from .cuda.group_gemm import triton_group_gemm

        return triton_group_gemm(x, weights, split_sizes)


class CutlassGroupGemmOp(GroupGemmOp):
    """Thin wrapper over `grouped_gemm.backend` CUTLASS grouped GEMM (no noisy
    print)."""

    name = "cutlass"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "cuda" and _GROUPED_GEMM_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise RuntimeError(f"CutlassGroupGemmOp requires cuda, got {device}")
        _GROUPED_GEMM_EXT.require()
        from .cuda.group_gemm_cutlass import cutlass_group_gemm as _fn  # noqa: F401

    def oracle_op(self) -> TorchGroupGemmOp:
        return TORCH_GROUP_GEMM

    def __call__(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        split_sizes: torch.Tensor,
    ) -> torch.Tensor:
        self.require_available(x.device.type)
        from .cuda.group_gemm_cutlass import cutlass_group_gemm

        return cutlass_group_gemm(x, weights, split_sizes)


class NPUGroupGemmOp(GroupGemmOp):
    """Thin lazy wrapper over MindSpeed `Ops.gmm`."""

    name = "npu"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "npu" and _MINDSPEED_GMM_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "npu":
            raise RuntimeError(f"NPUGroupGemmOp requires npu, got {device}")
        _MINDSPEED_GMM_EXT.require()

    def oracle_op(self) -> TorchGroupGemmOp:
        return TORCH_GROUP_GEMM

    def __call__(
        self,
        x: torch.Tensor,
        weights: torch.Tensor,
        split_sizes: torch.Tensor,
    ) -> torch.Tensor:
        self.require_available(x.device.type)
        from .npu.group_gemm import npu_group_gemm

        return npu_group_gemm(x, weights, split_sizes)


TORCH_GROUP_GEMM = TorchGroupGemmOp()
TRITON_GROUP_GEMM = TritonGroupGemmOp()
CUTLASS_GROUP_GEMM = CutlassGroupGemmOp()
NPU_GROUP_GEMM = NPUGroupGemmOp()
