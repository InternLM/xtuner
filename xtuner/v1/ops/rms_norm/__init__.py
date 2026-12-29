from __future__ import annotations

import os
from typing import assert_never

import torch

from xtuner.v1.ops_core.base import RMSNormBackendName, resolve_device_type, use_hf_oracle

from .npu import NPURMSNormOp
from .protocol import RMSNormOp, RMSNormProtocol
from .torch import TORCH_RMS_NORM, ZERO_CENTERED_RMS_NORM, TorchRMSNormOp, ZeroCenteredRMSNormOp
from .triton import TritonRMSNormOp


TRITON_RMS_NORM = TritonRMSNormOp()
NPU_RMS_NORM = NPURMSNormOp()


def resolve_rms_norm_op(
    backend: RMSNormBackendName | RMSNormOp = "auto",
    *,
    device: str | torch.device | None = "auto",
    respect_hf_oracle: bool = True,
) -> RMSNormOp:
    dev = resolve_device_type(device)
    hf_oracle = respect_hf_oracle and use_hf_oracle()
    if not isinstance(backend, str):
        backend.require_available(dev)
        return backend.oracle_op() if hf_oracle else backend
    # zero_centered 自身即 Oracle，不能被 XTUNER_HF_IMPL 切回标准 RMSNorm
    if backend == "zero_centered":
        return ZERO_CENTERED_RMS_NORM
    if hf_oracle:
        return TORCH_RMS_NORM
    match backend:
        case "torch":
            return TORCH_RMS_NORM
        case "triton":
            TRITON_RMS_NORM.require_available(dev)
            return TRITON_RMS_NORM
        case "npu":
            NPU_RMS_NORM.require_available(dev)
            return NPU_RMS_NORM
        case "auto":
            if dev == "npu":
                return NPU_RMS_NORM if NPU_RMS_NORM.is_available(dev) else TORCH_RMS_NORM
            # XTUNER_USE_NATIVE_RMSNORM 仅在 auto 分支实时读取
            if (
                dev == "cuda"
                and os.getenv("XTUNER_USE_NATIVE_RMSNORM", "1") == "0"
                and TRITON_RMS_NORM.is_available(dev)
            ):
                return TRITON_RMS_NORM
            return TORCH_RMS_NORM
        case _:
            assert_never(backend)


def native_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    return TORCH_RMS_NORM(x, weight, epsilon)


def npu_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    return NPU_RMS_NORM(x, weight, epsilon)


def native_zero_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    return ZERO_CENTERED_RMS_NORM(x, weight, epsilon)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    return resolve_rms_norm_op("auto", device=x.device.type)(x, weight, epsilon)


def zero_centered_rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    return ZERO_CENTERED_RMS_NORM(x, weight, epsilon)


def get_rms_norm_fn() -> RMSNormProtocol:
    device = resolve_device_type(None)
    if device == "npu":
        return npu_rms_norm
    if device == "cuda":
        return rms_norm
    if device == "cpu":
        return native_rms_norm
    raise NotImplementedError(f"RMSNorm is not implemented on {device}")


def get_zero_centered_rms_norm_fn() -> RMSNormProtocol:
    device = resolve_device_type(None)
    if device in ("cpu", "cuda"):
        return native_zero_centered_rms_norm
    if device == "npu":

        def _not_implemented(*args, **kwargs):
            raise NotImplementedError("Zero-centered RMSNorm is not implemented on NPU")

        return _not_implemented
    raise NotImplementedError(f"RMSNorm is not implemented on {device}")


__all__ = [
    "RMSNormOp",
    "RMSNormProtocol",
    "TorchRMSNormOp",
    "ZeroCenteredRMSNormOp",
    "TritonRMSNormOp",
    "NPURMSNormOp",
    "TORCH_RMS_NORM",
    "ZERO_CENTERED_RMS_NORM",
    "TRITON_RMS_NORM",
    "NPU_RMS_NORM",
    "resolve_rms_norm_op",
    "rms_norm",
    "zero_centered_rms_norm",
    "native_rms_norm",
    "native_zero_centered_rms_norm",
    "npu_rms_norm",
    "get_rms_norm_fn",
    "get_zero_centered_rms_norm_fn",
]
