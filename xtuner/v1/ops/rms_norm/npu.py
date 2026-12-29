from __future__ import annotations

import torch

from xtuner.v1.ops_core.base import OptionalDep

from .protocol import RMSNormOp
from .torch import TORCH_RMS_NORM, TorchRMSNormOp


_NPU_EXT = OptionalDep(
    "torch_npu",
    install_hint="Install Ascend torch_npu matching the PyTorch version",
)


class NPURMSNormOp(RMSNormOp):
    name = "npu"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "npu" and _NPU_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "npu":
            raise RuntimeError(f"NPURMSNormOp requires npu, got {device}")
        _NPU_EXT.require()

    def oracle_op(self) -> TorchRMSNormOp:
        return TORCH_RMS_NORM

    def __call__(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-6,
        *,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        out = _NPU_EXT.require().npu_rms_norm(x, weight, epsilon=eps)[0]
        return out.to(out_dtype) if out_dtype is not None else out
