from __future__ import annotations

import torch

from xtuner.v1.ops_core.base import OptionalDep

from .protocol import RMSNormOp
from .torch import TORCH_RMS_NORM, TorchRMSNormOp


_TRITON_EXT = OptionalDep(
    "triton",
    install_hint="pip install triton",
)


class TritonRMSNormOp(RMSNormOp):
    """Thin lazy wrapper over existing `rms_norm/gpu.py` Triton kernel (zero kernel math changes)."""

    name = "triton"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "cuda" and _TRITON_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "cuda":
            raise RuntimeError(f"TritonRMSNormOp requires cuda, got {device}")
        _TRITON_EXT.require()
        from ._gpu import rms_norm_fn as _fn  # noqa: F401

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
        self.require_available(x.device.type)
        from ._gpu import rms_norm_fn

        return rms_norm_fn(x, weight, bias=None, eps=eps, out_dtype=out_dtype)
