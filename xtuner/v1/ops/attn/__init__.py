from __future__ import annotations

import os
from typing import assert_never

import torch

from xtuner.v1.ops_core.base import AttnBackendName, resolve_device_type, use_hf_oracle

from ..rotary_emb import QueryScaleOp, SSMaxQueryScaleOp
from .fa2 import FlashAttnV2Op
from .fa3 import FlashAttnV3Op
from .fa4 import FlashAttnV4Op
from .flex import FlexAttnOp
from .npu import NPUPromptFlashAttnOp
from .protocol import AttnOp, AttnOpOutputs
from .torch_eager import TORCH_EAGER_ATTN, TorchEagerAttnOp


FLASH_ATTN_V2 = FlashAttnV2Op()
FLASH_ATTN_V3 = FlashAttnV3Op()
FLASH_ATTN_V4 = FlashAttnV4Op()
FLEX_ATTN = FlexAttnOp()
NPU_PROMPT_FLASH_ATTN = NPUPromptFlashAttnOp()


def slice_sinks_for_sp(sinks: torch.Tensor, *, sp_rank: int, sp_size: int) -> torch.Tensor:
    """Slice `[num_q_heads]` sinks to this SP rank's local Q heads."""
    if sp_size <= 1:
        return sinks
    assert sinks.numel() % sp_size == 0, f"sinks ({sinks.numel()}) must be divisible by sp_size ({sp_size})"
    assert 0 <= sp_rank < sp_size, f"sp_rank ({sp_rank}) must be in [0, {sp_size})"
    local_q = sinks.numel() // sp_size
    return sinks[sp_rank * local_q : (sp_rank + 1) * local_q]


def resolve_attn_op(
    backend: AttnBackendName | AttnOp = "auto",
    *,
    device: str | torch.device | None = "auto",
    respect_hf_oracle: bool = True,
) -> AttnOp:
    """Static `match` resolver for attention backends; pre-warms optional deps outside compiled forward."""
    dev = resolve_device_type(device)
    hf_oracle = respect_hf_oracle and use_hf_oracle()
    if not isinstance(backend, str):
        backend.require_available(dev)
        return backend.oracle_op() if hf_oracle else backend
    if hf_oracle and backend != "flash_v4":
        return TORCH_EAGER_ATTN
    match backend:
        case "torch":
            return TORCH_EAGER_ATTN
        case "flash_v2":
            FLASH_ATTN_V2.require_available(dev)
            return FLASH_ATTN_V2
        case "flash_v3":
            FLASH_ATTN_V3.require_available(dev)
            return FLASH_ATTN_V3
        case "flash_v4":
            FLASH_ATTN_V4.require_available(dev)
            return FLASH_ATTN_V4
        case "flex":
            FLEX_ATTN.require_available(dev)
            return FLEX_ATTN
        case "npu":
            NPU_PROMPT_FLASH_ATTN.require_available(dev)
            return NPU_PROMPT_FLASH_ATTN
        case "auto":
            # 旧环境变量仅在 "auto" 分支内实时读取，显式后端名完全忽略它
            if dev == "npu" and NPU_PROMPT_FLASH_ATTN.is_available(dev):
                return NPU_PROMPT_FLASH_ATTN
            if dev == "cuda":
                if os.getenv("XTUNER_USE_FA3", "0") == "1" and FLASH_ATTN_V3.is_available(dev):
                    return FLASH_ATTN_V3
                if FLASH_ATTN_V2.is_available(dev):
                    return FLASH_ATTN_V2
            return TORCH_EAGER_ATTN
        case _:
            assert_never(backend)


__all__ = [
    "AttnOp",
    "AttnOpOutputs",
    "TorchEagerAttnOp",
    "FlashAttnV2Op",
    "FlashAttnV3Op",
    "FlashAttnV4Op",
    "FlexAttnOp",
    "NPUPromptFlashAttnOp",
    "TORCH_EAGER_ATTN",
    "FLASH_ATTN_V2",
    "FLASH_ATTN_V3",
    "FLASH_ATTN_V4",
    "FLEX_ATTN",
    "NPU_PROMPT_FLASH_ATTN",
    "QueryScaleOp",
    "SSMaxQueryScaleOp",
    "resolve_attn_op",
    "slice_sinks_for_sp",
]
