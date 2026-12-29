from __future__ import annotations

from typing import Any

import torch

from xtuner.v1.ops_core.base import OptionalDep

from .protocol import RoPEOp
from .torch import FOPE_SEP_HEAD_ROPE, SPLIT_HALF_ROPE, repeat_kv


_NPU_EXT = OptionalDep(
    "torch_npu",
    install_hint="Install Ascend torch_npu matching the PyTorch version",
)


class NPURoPEOp(RoPEOp):
    name = "npu_split_half"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "npu" and _NPU_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "npu":
            raise RuntimeError(f"NPURoPEOp requires npu, got {device}")
        _NPU_EXT.require()

    def oracle_op(self) -> Any:
        return SPLIT_HALF_ROPE

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = position_ids
        torch_npu = _NPU_EXT.require()
        c, s = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
        q_out = torch_npu.npu_rotary_mul(q, c, s)
        k_out = torch_npu.npu_rotary_mul(k, c, s) if k is not None else None
        return q_out, k_out


class NPUSepHeadRoPEOp(RoPEOp):
    name = "npu_fope_sep_head"

    def is_available(self, device: str = "cuda") -> bool:
        return device == "npu" and _NPU_EXT.is_available()

    def require_available(self, device: str = "cuda") -> None:
        if device != "npu":
            raise RuntimeError(f"NPUSepHeadRoPEOp requires npu, got {device}")
        _NPU_EXT.require()

    def oracle_op(self) -> Any:
        return FOPE_SEP_HEAD_ROPE

    def __call__(
        self,
        q: torch.Tensor,
        k: torch.Tensor | None,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        unsqueeze_dim: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _ = position_ids
        torch_npu = _NPU_EXT.require()
        num_groups = int(q.shape[unsqueeze_dim] // cos.shape[unsqueeze_dim])
        cos_rep = repeat_kv(cos, num_groups)
        sin_rep = repeat_kv(sin, num_groups)
        q_out = torch_npu.npu_rotary_mul(q, cos_rep, sin_rep)
        k_out = torch_npu.npu_rotary_mul(k, cos, sin) if k is not None else None
        return q_out, k_out
