from __future__ import annotations

import os
from typing import Any

import torch

from ..attn.fa2 import _FA2_EXT
from ..attn.fa3 import _FA3_EXT
from .protocol import FlashAttnVarlenProtocol, cpu_flash_varlen_attn


def _resolve_cuda_varlen(use_fa3: bool) -> FlashAttnVarlenProtocol:
    if use_fa3:
        _FA3_EXT.require()
        from ._gpu import gpu_flash_varlen_attn_v3

        if gpu_flash_varlen_attn_v3 is None:
            raise RuntimeError("FlashAttention 3 is not available. Install via: FlashAttention-3 for Hopper/Blackwell")
        return gpu_flash_varlen_attn_v3
    _FA2_EXT.require()
    from ._gpu import flash_attn_varlen_func_v2

    if flash_attn_varlen_func_v2 is None:
        raise RuntimeError(
            "FlashAttention 2 is not available. Install via: pip install flash-attn --no-build-isolation"
        )
    return flash_attn_varlen_func_v2


def _varlen_for_device(device: str) -> FlashAttnVarlenProtocol:
    if device == "cpu":
        return cpu_flash_varlen_attn
    if device == "npu":
        from .npu import npu_flash_varlen_attn

        return npu_flash_varlen_attn
    if device == "cuda":
        # XTUNER_USE_FA3 仅在解析时实时读取，显式后端调用不走本入口
        return _resolve_cuda_varlen(os.environ.get("XTUNER_USE_FA3", "0") == "1")
    raise RuntimeError(f"FlashAttention varlen is not supported on device {device!r}")


def get_flash_attn_varlen() -> FlashAttnVarlenProtocol:
    """Resolve legacy varlen callable from `get_device()` and live
    `XTUNER_USE_FA3`."""
    from xtuner.v1.utils import get_device

    return _varlen_for_device(get_device())


def flash_attn_varlen_func(*args: Any, **kwargs: Any) -> Any:
    """Live forwarding function (no import-time `XTUNER_USE_FA3` lock-in)."""
    q_arg = args[0] if args else kwargs.get("q")
    device = q_arg.device.type if isinstance(q_arg, torch.Tensor) else "cuda"
    return _varlen_for_device(device)(*args, **kwargs)


__all__ = ["flash_attn_varlen_func", "get_flash_attn_varlen", "FlashAttnVarlenProtocol"]
